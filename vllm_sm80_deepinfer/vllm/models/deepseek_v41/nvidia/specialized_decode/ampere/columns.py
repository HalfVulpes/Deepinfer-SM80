# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The SM80 and SM90 TP all-gathers along the last dimension: logits and
Engram.

Some of a decode step's tensors are split by columns across the TP ranks and
all-gathered side by side, every rank's columns of a row next to each other:

* the vocabulary-parallel logits of the target and the DSpark draft model:
  each rank's LM head computes every row over its slice of the vocabulary
  (16,160 BF16 values at TP8) and sampling needs all of it;
* the two Engram layers' embedded hash heads (split by heads) and their
  `wkv` output (split by output columns).

vLLM gathers them with NCCL's ring into rank-major blocks and then copies the
blocks side by side: at 96 rows on 8x A100 about 170 + 60 us for a step's
logits and 35 + 70 us (with their copies) for an Engram layer. Here they go
through the Lamport all-gather of `all_gather.py` laid out side by side,
which writes the gathered rows in place. The kernel uses SM80 instructions
only, so H100 (SM90) takes it too.

`init_column_gathers` builds one `AmpereAllGather` per row size in use
(a mailbox each), collectively, where `supports_column_gathers` holds.
`all_gather_columns` picks the one for a tensor's row size and falls back to
the TP group's all-gather for shapes it does not take (more than
`MAX_ROWS` rows, another row size, or before `init_column_gathers`).
Every rank makes the same calls, so all take the same path.
"""

import os
from weakref import WeakKeyDictionary

import torch

from vllm.config import VllmConfig
from vllm.distributed import get_tp_group, tensor_model_parallel_all_gather
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.platforms import current_platform

from .all_gather import AmpereAllGather
from .all_reduce import (
    FRAGMENT_BYTES,
    MAX_ROWS,
    ampere_peer_topology,
    supports_ampere_all_gather,
    default_ampere_ag_capacity,
)

# Key by the coordinator, not the ProcessGroup held by the mailbox itself.
# A new TP coordinator always starts empty, even on the same CUDA device.
_gathers = WeakKeyDictionary()


def _mailboxes(group):
    return _gathers.setdefault(group, {}).setdefault(group.device, {})


def _agree_gather_plan(group, plan):
    """Vote before any rank enters a collective mailbox constructor."""
    plans = [None] * group.world_size
    torch.distributed.all_gather_object(plans, plan, group=group.cpu_group)
    if any(other != plan for other in plans):
        raise RuntimeError(f"Inconsistent TP gather plans {plans}")


def supports_column_gathers(vllm_config: VllmConfig) -> bool:
    """Whether the model gathers its logits and Engram columns with the
    Lamport kernel: on SM80 and SM90 at TP4 over full NVLink or
    opted-in PCIe P2P (`VLLM_DSV41_AMPERE_PCIE_COLLECTIVES=1`)."""
    if vllm_config.parallel_config.tensor_parallel_size != 4 or not (
        current_platform.is_device_capability(80)
        or current_platform.is_device_capability(90)
    ):
        return False
    topo = ampere_peer_topology()
    return supports_ampere_all_gather(topo)


def column_gathers_ready() -> bool:
    """Whether `init_column_gathers` has built any gather: the target model
    builds them before its DSpark draft model, whose head then shares the
    logits gather (a row size without a gather keeps the TP group's)."""
    return bool(_mailboxes(get_tp_group()))


def _column_gather_max_row_bytes() -> int | None:
    """Optional row byte limit on eligible topologies. Zero means uncapped."""
    raw = os.environ.get("VLLM_DSV41_AMPERE_COLUMN_GATHER_MAX_ROW_BYTES", "").strip()
    limit = int(raw or 0)
    return limit if limit > 0 else None


def init_column_gathers(row_bytes: list[int]) -> None:
    """Build the side-by-side all-gathers for rows of these sizes, up to
    topology-appropriate rows a call; sizes that are not whole 16-byte fragments
    keep the TP group's all-gather. Collective over the TP group: every rank
    calls it with the same sizes."""
    group = get_tp_group()
    boxes = _mailboxes(group)
    topo = ampere_peer_topology()
    if not supports_ampere_all_gather(topo):
        boxes.clear()
        return
    assert topo is not None
    # Preserve previously requested sizes (target and draft share columns),
    # but re-evaluate their limits and capacities on every initialization.
    sizes = tuple(dict.fromkeys([*boxes, *row_bytes]))
    try:
        limit = _column_gather_max_row_bytes()
        plan = tuple(
            (size, default_ampere_ag_capacity(topo, size, MAX_ROWS))
            for size in sizes
            if size % FRAGMENT_BYTES == 0 and (limit is None or size <= limit)
        )
    except Exception:
        # A malformed rank-local override must still join its peers' vote.
        boxes.clear()
        _agree_gather_plan(group, ("columns", "invalid settings"))
        raise
    previous = tuple((size, cap) for size, (cap, _) in boxes.items())
    try:
        _agree_gather_plan(group, ("columns", tuple(row_bytes), limit, plan, previous))
    except RuntimeError:
        boxes.clear()
        raise
    for size in list(boxes):
        if (size, boxes[size][0]) not in plan:
            del boxes[size]
    for size, cap in plan:
        if size not in boxes:
            boxes[size] = cap, AmpereAllGather(
                group.device_group, size, cap, group.device, side_by_side=True
            )


def all_gather_columns(x: torch.Tensor) -> torch.Tensor:
    """The TP all-gather of a 2-D `x` along its last dimension, `[rows,
    world * columns]`.

    Args:
        x: This rank's columns of every row.

    """
    box = None
    if x.dim() == 2:
        box = _mailboxes(get_tp_group()).get(x.shape[-1] * x.element_size())
    if box is not None:
        _, gather = box
        out = gather.gather_columns(x)
        if out is not None:
            return out
    return tensor_model_parallel_all_gather(x)


class AmpereLogitsProcessor(LogitsProcessor):
    """`LogitsProcessor` gathering the vocabulary shards with
    `all_gather_columns`."""

    def _gather_logits(self, logits: torch.Tensor) -> torch.Tensor:
        """The logits over the whole vocabulary, on every rank."""
        if self.use_all_gather and logits.dim() == 2:
            return all_gather_columns(logits)
        return super()._gather_logits(logits)
