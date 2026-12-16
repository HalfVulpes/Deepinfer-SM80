# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Weight-streaming MXFP4 MoE decode for DeepSeek V4.1 Flash on SM80/SM86.

VLLM_DSV4_MXFP4_DECODE=1 (default 0 = unchanged). For small decode batches,
replaces the two ``moe_wna16_marlin_gemm`` calls of ``fused_marlin_moe`` with
the ``_dsv4_moe_C`` / ``_dsv4_moe2`` / ``_dsv41_r2_C`` kernels, which read the
same Marlin-packed MXFP4 weights and e8m0 scales. The weights are dequantised
exactly; only the fp32 accumulation order differs from Marlin.

Eligible calls: SM80/SM86, bf16 activations, float4_e2m1f weights, no bias /
zero points / global scales / 8-bit activations, router weight applied on the
output, block-8 alignment, at most VLLM_DSV4_MXFP4_DECODE_MAX_TOKENS (default
192) tokens, the compiled shapes (hidden 5120, intermediate 2304, including
TP4 NI=576), and e8m0 scale bounds checked once per weight tensor
outside CUDA-graph capture. Anything else uses the unchanged Marlin path.
"""

from __future__ import annotations

import os
import weakref
from functools import lru_cache

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

_K, _NI = 5120, 2304
_NI_SUPPORTED = (2304, 576)
_OPS = None
_LOAD_ERROR: str | None = None
_SCALE_OK = {}
_LOGGED = False
_OPS2 = None
_OPS_R2 = None
_OPS_R2_FAILED = False
_SYNC_SIZE = 131072  # 128 w2 tile counters + w13 (block, tile pair) counters (supports M<=384 NI=2304 topk=6)
_PENDING_MHC_COEFF: dict[tuple[int | None, int], list] = {}


def register_pending_mhc_coeff(dev: torch.device, fn) -> None:
    key = (dev.index, torch.cuda.current_stream(dev).cuda_stream)
    _PENDING_MHC_COEFF[key] = [fn, None]


def fire_pending_mhc_coeff(dev: torch.device) -> None:
    key = (dev.index, torch.cuda.current_stream(dev).cuda_stream)
    entry = _PENDING_MHC_COEFF.get(key)
    if entry is not None and entry[1] is None:
        entry[1] = entry[0]()


def finish_pending_mhc_coeff(dev: torch.device):
    key = (dev.index, torch.cuda.current_stream(dev).cuda_stream)
    entry = _PENDING_MHC_COEFF.pop(key, None)
    assert entry is not None, "pending mhc_coefficients missing"
    if entry[1] is None:
        entry[1] = entry[0]()
    return entry[1]


_DEFER_W2_SUM: dict[tuple[int | None, int], bool] = {}
_DEFERRED_W2_SPLITK: dict[tuple[int | None, int], tuple] = {}


def model_supported() -> bool:
    from vllm.config import get_current_vllm_config_or_none

    config = get_current_vllm_config_or_none()
    if config is None:
        return False
    hf = getattr(getattr(config, "model_config", None), "hf_config", None)
    return getattr(hf, "model_type", None) in ("deepseek_v4", "deepseek_v41")


def enabled() -> bool:
    return os.environ.get("VLLM_DSV4_MXFP4_DECODE", "0") == "1" and model_supported()


def _max_tokens() -> int:
    return int(os.environ.get("VLLM_DSV4_MXFP4_DECODE_MAX_TOKENS", "192"))


def _dq() -> int:
    return int(os.environ.get("VLLM_DSV4_MXFP4_DQ", "0"))


def _fused_act() -> bool:
    return os.environ.get("VLLM_DSV4_MXFP4_FUSED_ACT", "0") == "1"


def _tp4_w13_cfg(M: int, dq: int, fused_act: bool) -> tuple[int, int]:
    """Dispatch (cfg, part_ks) for Pure TP4 NI=576 W13 on SM80.

    Use dynamic split counts for short fused batches, then two or one split.
    """
    env = os.environ.get("VLLM_DSV4_MXFP4_TP4_W13_CFG")
    if env is not None and fused_act and dq in (0, 3):
        c = int(env)
        return c, (5 if c == 11 else 2 if c == 1 else 4)
    if dq not in (0, 3):
        return 4, 4
    if M == 1:
        return 4, 4
    if M <= 48:
        # dynks3 (c11): GPU-side nblk-aware KS=5 (<28) / KS=4 (28..44) / KS=2 (>=45)
        # with zero-atomic static warp scheduling; beats c10 across M=2..48 on 126 SMs.
        return (11, 5) if fused_act else (0, 4)
    if M <= 127:
        # c1 (KS=2, CR=4, TW=1, occ=5): beats c10 across M=49..127 (nblk=60..295)
        # by halving partial traffic & sync atomics in the nblk=60..129 regime.
        return (1, 2) if fused_act else (2, 4)
    # Pure PAIRED_GU KS=1 (c13) for M >= 128 (c=32 code/count/k>=3): eliminates
    # 840 MB/step FP32 partial traffic (-1.99ms @ c=32 code, -0.70ms @ c=32 count!).
    return (13, 1) if fused_act else (2, 4)


def _tp4_w2_cfg(M: int) -> int:
    """Select a static W2 schedule for the TP4 partition."""
    env = os.environ.get("VLLM_DSV4_MXFP4_TP4_W2_CFG")
    if env is not None:
        return int(env)
    if M in (4, 6, 7, 8):
        return 11
    if M in (5, 10, 24) or M >= 33:
        return 12
    return 13


def cuda_align_enabled() -> bool:
    return os.environ.get("VLLM_DSV4_CUDA_DET_ALIGN", "0") == "1"


def _ops2():
    global _OPS2
    if _OPS2 is None:
        if _ops() is None:
            raise RuntimeError(_LOAD_ERROR)
        ops2 = torch.ops._dsv4_moe2
        if int(ops2.abi()) != 1:
            raise RuntimeError("unexpected _dsv4_moe2 ABI")
        _OPS2 = ops2
    return _OPS2


def _ops_r2():
    global _OPS_R2, _OPS_R2_FAILED
    if _OPS_R2 is not None or _OPS_R2_FAILED:
        return _OPS_R2
    try:
        path = os.environ.get("VLLM_DSV41_R2_LIB")
        if not path:
            path = os.path.join(
                os.path.dirname(
                    os.path.dirname(
                        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                    )
                ),
                "_dsv41_r2_C.abi3.so",
            )
        if not os.path.exists(path):
            _OPS_R2_FAILED = True
            return None
        if not os.path.isabs(path) or not os.path.isfile(path):
            raise ValueError("extension must be an absolute local file")
        torch.ops.load_library(path)
        _OPS_R2 = torch.ops._dsv41_r2_C
    except Exception as e:  # noqa: BLE001
        _OPS_R2_FAILED = True
        logger.warning("Failed to load _dsv41_r2_C: %s", e)
    return _OPS_R2


def set_defer_w2_sum(dev: torch.device, active: bool) -> None:
    key = (dev.index, torch.cuda.current_stream(dev).cuda_stream)
    if active:
        _DEFER_W2_SUM[key] = True
    else:
        _DEFER_W2_SUM.pop(key, None)


def pop_deferred_w2_splitk(x: torch.Tensor):
    dev = x.device
    key = (dev.index, torch.cuda.current_stream(dev).cuda_stream)
    entry = _DEFERRED_W2_SPLITK.pop(key, None)
    if entry is not None and entry[0] == x.data_ptr():
        return entry[1:]
    return None


def warmup_device(dev: torch.device) -> None:
    if torch.cuda.is_current_stream_capturing():
        return
    _sync(dev)
    _counters(dev)


@lru_cache(maxsize=16)
def _eager_zeros(dev, stream, size):
    # Allocate and consume on the same stream. The caching allocator orders
    # reuse after queued work even if the LRU retires this entry immediately.
    with torch.cuda.stream(stream):
        return torch.zeros(size, dtype=torch.int32, device=dev)


def _zeros(dev, size):
    with torch.cuda.device(dev):
        if torch.cuda.is_current_stream_capturing():
            return torch.zeros(size, dtype=torch.int32, device=dev)
        stream = torch.cuda.current_stream(dev)
        return _eager_zeros(stream.device, stream, size)


def _sync(dev):
    return _zeros(dev, _SYNC_SIZE)


def _plain_clamp_limit(activation, activation_func, activation_config) -> float | None:
    """clamp limit if the activation is exactly _C.silu_and_mul_with_clamp."""
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation

    if activation != MoEActivation.SILU:
        return None
    if activation_func is None:
        cfg = activation_config
    else:
        f = getattr(activation_func, "__func__", None)
        if f is None or f.__qualname__ != "FusedMoEExpertsModular.activation":
            return None
        cfg = getattr(activation_func.__self__, "activation_config", None)
    if cfg is None or cfg.clamp_limit is None:
        return None
    return float(cfg.clamp_limit)


def try_det_align(
    topk_ids,
    num_experts,
    block_size,
    sorted_ids,
    expert_ids,
    num_tokens_post_pad,
    expert_map,
    local_num_experts=None,
) -> bool:
    """CUDA deterministic align; False keeps the caller's path."""
    if not topk_ids.is_cuda or not topk_ids.is_contiguous():
        return False
    if topk_ids.dtype not in (torch.int32, torch.int64):
        return False
    s = topk_ids.numel()
    local_e = num_experts if local_num_experts is None else local_num_experts
    r2 = _ops_r2()
    max_s = 4096 if r2 is not None else 1024
    if s == 0 or s > max_s or num_experts <= 0 or not 0 < local_e <= 1024:
        return False
    if expert_map is not None and (
        not expert_map.is_cuda
        or not expert_map.is_contiguous()
        or expert_map.dtype != torch.int32
        or expert_map.numel() < num_experts
    ):
        return False
    if not (
        sorted_ids.is_contiguous()
        and expert_ids.is_contiguous()
        and sorted_ids.dtype
        == expert_ids.dtype
        == num_tokens_post_pad.dtype
        == torch.int32
    ):
        return False
    if r2 is not None:
        r2.det_align_v2(
            topk_ids.view(-1),
            expert_map,
            num_experts,
            local_e,
            block_size,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
        )
        return True
    if _ops() is None:
        return False
    _ops2().align_ep(
        topk_ids.view(-1), expert_map, num_experts, local_e, block_size,
        sorted_ids, expert_ids, num_tokens_post_pad,
    )
    return True


def _ops():
    global _OPS, _LOAD_ERROR
    if _LOAD_ERROR is not None:
        return None
    if _OPS is not None:
        return _OPS
    try:
        path = os.environ.get("VLLM_DSV4_MXFP4_DECODE_LIB")
        if not path:
            path = os.path.join(
                os.path.dirname(
                    os.path.dirname(
                        os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
                    )
                ),
                "_dsv4_moe_C.abi3.so",
            )
        if not os.path.isabs(path) or not os.path.isfile(path):
            raise ValueError("extension must be an absolute local file")
        torch.ops.load_library(path)
        ops = torch.ops._dsv4_moe_C
        if int(ops.abi()) != 1:
            raise RuntimeError("unexpected _dsv4_moe_C ABI")
        _OPS = ops
    except Exception as e:  # noqa: BLE001
        _LOAD_ERROR = repr(e)
        logger.warning("MXFP4 extension unavailable, using Marlin: %s", e)
    return _OPS


def _scales_ok(s: torch.Tensor, limit: int = 128) -> bool | None:
    key = s.data_ptr() if limit == 128 else (s.data_ptr(), limit)
    entry = _SCALE_OK.get(key)
    version = None if s.is_inference() else s._version
    if entry is not None and entry[0]() is s and entry[2] == version:
        return entry[1]
    if s.numel():
        if torch.cuda.is_current_stream_capturing():
            return None
        raw = s.view(torch.uint8)
        # DQ1-3 use IEEE exponent bits directly. Byte zero needs Marlin.
        ok = bool(((raw >= int(limit != 128)) & (raw <= limit)).all().item())
        _SCALE_OK[key] = (weakref.ref(s, lambda _: _SCALE_OK.pop(key, None)), ok, version)
        if not ok:
            logger.warning(
                "VLLM_DSV4_MXFP4_DECODE: a layer has unsupported e8m0 scales (limit %d); "
                "it keeps the Marlin path",
                limit,
            )
        return ok
    return False


def _counters(dev):
    return _zeros(dev, 2)


def _masked_slots(out, ids, experts):
    # Direct callers can provide a routing list with remapped padding.
    valid = (ids >= 0) & (ids < experts)
    out.masked_fill_(~valid.reshape(-1, 1), 0)
    return out, False


def try_run(
    *,
    hidden_states,
    w1,
    w2,
    w1_scale,
    w2_scale,
    topk_weights,
    topk_ids,
    quant_type,
    bias1,
    bias2,
    global_scale1,
    global_scale2,
    input_global_scale1=None,
    input_global_scale2=None,
    w1_zeros=None,
    w2_zeros=None,
    expert_map=None,
    apply_router_weight_on_input=False,
    block_size_m=8,
    input_dtype=None,
    activation=None,
    activation_func=None,
    activation_config=None,
    sorted_token_ids=None,
    expert_ids=None,
    num_tokens_post_padded=None,
    intermediate_cache13=None,
    intermediate_cache2=None,
    moe_sum=None,
    output=None,
    global_num_experts=-1,
    mul_topk_weights_in_gemm2=True,
    workspace=None,
):
    """Return (tensor, summed) or None to keep the Marlin path.

    summed=False: tensor is the [M*topk, K] w2 output (caller runs moe_sum);
    DQ1-3 require finite |x| < 2**29 for both GEMMs (including the
    intermediate activation). The BF16 prescale is 2**99, so 2**28 is safe.
    Use DQ0 with compatible scales or Marlin outside this range.
    This TP path leaves the top-k reduction to the caller.
    """
    from vllm.scalar_type import scalar_types

    M, K = hidden_states.shape
    topk = topk_ids.size(1)
    ni = w2.size(1) * 16
    if (
        not enabled()
        or quant_type != scalar_types.float4_e2m1f
        or K != _K
        or ni not in _NI_SUPPORTED
        or not 1 <= M <= min(192, _max_tokens())
        or expert_map is not None
        or topk not in (3, 6)
        or w1.shape != (w2.size(0), 320, 4 * ni)
        or w2.shape != (w1.size(0), ni // 16, 2 * K)
        or w1_scale.numel() != w1.size(0) * K * ni // 16
        or w2_scale.numel() != w2.size(0) * K * ni // 32
        or topk_weights.shape != topk_ids.shape
        or topk_ids.size(0) != M
        or topk_weights.dtype != torch.float32
        or w1.dtype != torch.int32 or w2.dtype != torch.int32
        or any(t.device != hidden_states.device or not t.is_contiguous()
               for t in (w1, w2, w1_scale, w2_scale, topk_ids, topk_weights))
        or block_size_m != 8
        or hidden_states.dtype != torch.bfloat16
        or not hidden_states.is_cuda
        or input_dtype is not None
        or apply_router_weight_on_input
        or any(
            t is not None
            for t in (
                bias1,
                bias2,
                global_scale1,
                global_scale2,
                input_global_scale1,
                input_global_scale2,
                w1_zeros,
                w2_zeros,
            )
        )
        or activation is None
        or not activation.is_gated
        or w1_scale.element_size() != 1
        or w2_scale.element_size() != 1
        or torch.cuda.get_device_capability(hidden_states.device) not in ((8, 0), (8, 6))
    ):
        return None
    if (
        not topk_ids.is_cuda
        or not topk_ids.is_contiguous()
        or topk_ids.dtype not in (torch.int32, torch.int64)
    ):
        return None
    global_e = (
        global_num_experts
        if global_num_experts > 0
        else (expert_map.numel() if expert_map is not None else w1.size(0))
    )
    if global_e != w1.size(0) or any(
        t is None or t.device != hidden_states.device or not t.is_contiguous()
        for t in (sorted_token_ids, expert_ids, num_tokens_post_padded,
                  intermediate_cache13, intermediate_cache2)
    ) or any(t.dtype != torch.bfloat16 for t in (intermediate_cache13, intermediate_cache2)):
        return None
    ops = _ops()
    if ops is None:
        return None
    dq = _dq()
    limit = (
        _plain_clamp_limit(activation, activation_func, activation_config)
        if _fused_act()
        else None
    )
    if (
        dq != 0
        or limit is not None
        or expert_map is not None
        or ni != _NI
        or not mul_topk_weights_in_gemm2
    ):
        return _try_run_v2(
            ops,
            dq,
            limit,
            ni,
            mul_topk_weights_in_gemm2,
            hidden_states,
            w1,
            w2,
            w1_scale,
            w2_scale,
            topk_weights,
            topk_ids,
            expert_map,
            global_e,
            moe_sum,
            activation,
            activation_func,
            activation_config,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            intermediate_cache13,
            intermediate_cache2,
            output,
            workspace,
        )
    if not (_scales_ok(w1_scale) and _scales_ok(w2_scale)):
        return None
    slots = M * topk
    ctr = _counters(hidden_states.device)
    if ctr is None:
        return None
    if (
        intermediate_cache13.numel() < slots * max(2 * _NI, _K)
        or intermediate_cache2.numel() < slots * _NI
        or not intermediate_cache13.is_contiguous()
        or not intermediate_cache2.is_contiguous()
    ):
        return None
    global _LOGGED
    if not _LOGGED:
        _LOGGED = True
        logger.info(
            "VLLM_DSV4_MXFP4_DECODE: weight-streaming MXFP4 MoE decode active "
            "(<= %d tokens)",
            _max_tokens(),
        )
    dev = hidden_states.device
    cfg = 2 if M <= 6 else 5
    part = torch.zeros(4 * slots * 2 * _NI, dtype=torch.float32, device=dev)
    act_in = intermediate_cache13.reshape(-1)[: slots * 2 * _NI].view(slots, 2 * _NI)
    h = intermediate_cache2.reshape(-1)[: slots * _NI].view(slots, _NI)
    tw = topk_weights.view(-1)
    ks = ops.gemm(
        hidden_states,
        w1,
        w1_scale.view(torch.uint8),
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        tw,
        topk,
        slots,
        _K,
        2 * _NI,
        True,
        cfg,
        ctr,
        part,
    )
    ops.sum(part, ks, slots, 2 * _NI, act_in)
    if activation_func is None:
        from vllm.model_executor.layers.fused_moe.activation import (
            ApplyMoEActivationConfig,
            apply_moe_activation,
        )

        apply_moe_activation(
            activation,
            h,
            act_in,
            activation_config=activation_config or ApplyMoEActivationConfig(),
            topk_ids=topk_ids,
            expert_map=None,
        )
    else:
        activation_func(activation, h, act_in, topk_ids=topk_ids, expert_map=None)
    out = intermediate_cache13.reshape(-1)[: slots * _K].view(slots, _K)
    out.zero_()
    ops.gemm(
        h,
        w2,
        w2_scale.view(torch.uint8),
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        tw,
        topk,
        slots,
        _NI,
        _K,
        False,
        cfg,
        ctr,
        out,
    )
    return _masked_slots(out, topk_ids, global_e)


def _try_run_v2(
    ops,
    dq,
    limit,
    ni,
    mul_topk_weights_in_gemm2,
    hidden_states,
    w1,
    w2,
    w1_scale,
    w2_scale,
    topk_weights,
    topk_ids,
    expert_map,
    global_e,
    moe_sum,
    activation,
    activation_func,
    activation_config,
    sorted_token_ids,
    expert_ids,
    num_tokens_post_padded,
    intermediate_cache13,
    intermediate_cache2,
    output,
    workspace=None,
):
    if dq not in (0, 1, 2, 3):
        return None
    smax = 128 if dq == 0 else 254
    if not (_scales_ok(w1_scale, smax) and _scales_ok(w2_scale, smax)):
        return None
    M = hidden_states.size(0)
    topk = topk_ids.size(1)
    slots = M * topk
    dev = hidden_states.device
    ctr = _counters(dev)
    sync = _sync(dev)
    if ctr is None or sync is None:
        return None
    if (
        intermediate_cache13.numel() < slots * max(2 * ni, _K)
        or intermediate_cache2.numel() < slots * ni
        or not intermediate_cache13.is_contiguous()
        or not intermediate_cache2.is_contiguous()
    ):
        return None
    hp = ni // 64
    if 128 + slots * hp > _SYNC_SIZE:
        return None
    ops2 = _ops2()
    h = intermediate_cache2.reshape(-1)[: slots * ni].view(slots, ni)
    h.zero_()
    out = intermediate_cache13.reshape(-1)[: slots * _K].view(slots, _K)
    tw = topk_weights.view(-1)
    dummy = h.new_empty(0)
    w1s, w2s = w1_scale.view(torch.uint8), w2_scale.view(torch.uint8)
    threshold = int(os.getenv("VLLM_DSV4_MXFP4_BM16_MIN_TOKENS", "64"))
    if (ni == 576 and dq == 3 and limit is not None and 0 < threshold <= M
            and w1.size(0) <= 512 and mul_topk_weights_in_gemm2):
        blocks = (slots + 15 * global_e + 15) // 16
        sorted_bm = torch.empty(blocks * 16, device=dev, dtype=torch.int32)
        eids = sorted_bm.new_empty(blocks)
        count = sorted_bm.new_empty(1)
        ids = topk_ids
        if ids.dtype == torch.int64:
            ids = ids.masked_fill((ids < 0) | (ids >= global_e), -1).int()
        ids = ids.flatten()
        ops2.align_bm_ep(ids, None, global_e, global_e, 16, sorted_bm, eids, count)
        route = (sorted_bm, eids, count, tw, topk, slots)
        ops2.gemm_bm_ep(hidden_states, w1, w1s, *route, _K, 2 * ni, True,
                        16, 20, True, limit, 0, ctr, sync, tw.new_empty(1), h,
                        ids, None, global_e)
        out.zero_()
        ops2.gemm_bm_ep(h, w2, w2s, *route, ni, _K, False,
                        16, 14, False, 0.0, 0, ctr, sync, out, dummy,
                        ids, None, global_e)
        return _masked_slots(out, topk_ids, global_e)

    if ni == 576:
        cfg, splits = _tp4_w13_cfg(M, dq, limit is not None)
        cfg2 = _tp4_w2_cfg(M) if dq in (0, 3) else 2
    else:
        cfg, splits, cfg2 = 2, 4, 2
    # Paired gate/up with a single split writes h directly.
    part_size = 1 if cfg in (13, 14) and limit is not None else splits * slots * 2 * ni
    part = torch.zeros(part_size, dtype=torch.float32, device=dev)
    route = (sorted_token_ids, expert_ids, num_tokens_post_padded)
    ks = ops2.gemm(hidden_states, w1, w1s, *route, tw, topk, slots,
                   _K, 2 * ni, True, cfg, dq, limit is not None, limit or 0.0,
                   0, ctr, sync, part, h if limit is not None else dummy)
    if limit is None:
        act_in = intermediate_cache13.reshape(-1)[: slots * 2 * ni].view(slots, 2 * ni)
        ops.sum(part, ks, slots, 2 * ni, act_in)
        if activation_func is None:
            from vllm.model_executor.layers.fused_moe.activation import (
                ApplyMoEActivationConfig,
                apply_moe_activation,
            )

            apply_moe_activation(
                activation,
                h,
                act_in,
                activation_config=activation_config or ApplyMoEActivationConfig(),
                topk_ids=topk_ids,
                expert_map=expert_map,
            )
        else:
            activation_func(activation, h, act_in, topk_ids=topk_ids, expert_map=expert_map)
    out.zero_()
    ops2.gemm(h, w2, w2s, *route, tw if mul_topk_weights_in_gemm2 else tw.new_empty(0),
              topk, slots, ni, _K, False, cfg2, dq, False, 0.0, 0, ctr, sync, out, dummy)
    return _masked_slots(out, topk_ids, global_e)
