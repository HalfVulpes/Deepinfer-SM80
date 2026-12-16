# SPDX-License-Identifier: Apache-2.0
"""Enable expandable transient allocations after KV registration.

Legacy CUDA IPC requires ordinary segments for exported KV storage.
Switching the allocator after registration keeps those allocations intact.
"""

from __future__ import annotations

import os

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_GiB = float(1 << 30)


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "0").strip().lower() in ("1", "true", "yes", "on")


def expandable_after_kv_enabled() -> bool:
    return _env_flag("VLLM_DSV41_EXPANDABLE_AFTER_KV")


def _env_requests_expandable() -> bool:
    return "expandable_segments:true" in os.environ.get(
        "PYTORCH_CUDA_ALLOC_CONF", ""
    ).replace(" ", "").lower()


def maybe_enable_expandable_after_kv() -> bool:
    """Call once the KV cache is allocated and registered with the connector.

    Returns True when expandable segments were switched on.
    """
    if not expandable_after_kv_enabled() or not torch.cuda.is_available():
        return False
    if _env_requests_expandable():
        # Already expandable for every allocation; nothing to do (and vLLM
        # would have rejected this together with a KV connector anyway).
        return False
    before = torch.cuda.memory_reserved()
    # Release the cached free blocks the profile/warmup runs left in ordinary
    # segments; the KV cache, weights and workspaces are live and unaffected.
    torch.cuda.empty_cache()
    setter = getattr(torch._C, "_accelerator_setAllocatorSettings", None)
    if setter is None:
        setter = torch.cuda.memory._set_allocator_settings
    setter("expandable_segments:True")
    logger.info(
        "DSV41 memory: expandable segments enabled after KV allocation "
        "(reserved %.2f -> %.2f GiB; KV/weights stay in ordinary segments).",
        before / _GiB,
        torch.cuda.memory_reserved() / _GiB,
    )
    return True
