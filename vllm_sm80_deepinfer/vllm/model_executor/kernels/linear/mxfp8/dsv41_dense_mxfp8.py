# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""stream-K/split-K/wide split-K dense MXFP8 decode GEMMs (Marlin 8-bit layout, e8m0 group-32), M <= 192.

Default OFF.  Enable with VLLM_DSV41_DENSE_MXFP8_DECODE=1 (or VLLM_DSV41_DENSE_MXFP8=1;
and VLLM_DSV41_DENSE_MXFP8_LIB=/path/_dsv41_dense_mxfp8.so if the op is not in an
already-loaded extension).

Dispatch (tables in dispatch_table.py, generated from the final per-M cold-L2
A/B scan on one GPU by gen_dispatch.py):
  * M <= 8      : stream-K  (warp stream-K, per-warp activations)  -- unchanged since v1
  * 9 .. 64     : split-K  (CTA-shared activations, static split-K + fixed-order reduce)
  * 65 .. 192   : wide split-K  (two warps per 64-col tile -> one dequantisation serves up
                       to 128 tokens; balanced row chunks; split-K + reduce)
  Our kernel is used only for M inside RANGES[(K, N)] -- intervals whose scanned
  end points were both >= 1.03x Marlin; every other M (and M > 192) uses Marlin.
Common preconditions: bf16 input (row stride % 8 == 0, 16 B aligned), no bias,
a tuned (K, N), and the load-time check (all e8m0 scale bytes in [1, 134] ->
folded scale 2^(S-7) is a normal bf16, dequantised weights bit-identical to
Marlin's).

CUDA-graph & multi-stream safety: scratch is allocated per `(device.index, cuda_stream)`
OUTSIDE capture (in `prepare`, including `aux_stream()` so SharedExperts on `aux_stream()`
never shares scratch with concurrent default-stream kernels). Capture always creates
graph-private buffers before consulting any eager cache.  stream-K's scratch is
sentinel-filled and re-armed by the kernel; the split-K/wide split-K partial buffer is
fully rewritten every call.  Deterministic: all reductions run in a fixed order.
"""

import os
from functools import lru_cache

import torch

from . import dispatch_table as _T

_HERE = os.path.dirname(os.path.abspath(__file__))
_CANDIDATE_LIBS = (
    os.path.join(_HERE, "..", "..", "..", "..", "_dsv41_dense_mxfp8.so"),
    os.path.join(_HERE, "_dsv41_dense_mxfp8.so"),
)
_loaded = False

# ---- M <= 8: stream-K (K, N) -> (cfg, ctas)
TUNED = {
    (5120, 1792): (3, 108),   # qkv_a (replicated across TP; tuned for 108-SM GA100)
    (1280, 32768): (3, 64),   # q_b
    (1280, 4096): (3, 64),    # indexer.wq_b (ShadowSource / unfused)
    (1280, 36864): (3, 72),   # fused wq_b + indexer.wq_b
    (8192, 5120): (3, 70),    # o
    (5120, 4608): (3, 72),    # shared w13
    (2304, 5120): (3, 70),    # shared w2
    # TP=4 shapes (tuned for 108-SM bottleneck rank GPU 3)
    (1280, 8192): (3, 96),    # q_b (TP=4)
    (1280, 12288): (3, 96),   # fused wq_b + indexer.wq_b (TP=4; streamk_split takes cfg 3 only)
    (2048, 5120): (3, 108),   # o (TP=4)
    (5120, 1152): (2, 72),    # shared w13 (TP=4; N/64=18 requires W=2)
    (576, 5120): (2, 64),     # shared w2 (TP=4)
    # DSpark draft projections (replicated on TP=4)
    (15360, 5120): (1, 108),  # DSpark main_proj
    (5120, 1536): (3, 72),    # DSpark context_wkv_proj
    (6144, 6400): (1, 100),   # Engram wkv (TP=4)
    # TP=2 shapes (tuned for 108-SM GA100, cold-L2)
    (1280, 16384): (1, 64),   # q_b (TP=2)
    (1280, 20480): (1, 80),   # fused wq_b + indexer.wq_b (TP=2)
    (4096, 5120): (1, 80),    # o (TP=2)
    (5120, 2304): (1, 64),    # DSpark shared w13 (TP=2)
    (1152, 5120): (2, 80),    # DSpark shared w2 (TP=2)
    (6144, 12800): (1, 96),   # Engram wkv (TP=2)
}
# Shapes where static split-K beats stream-K even at M <= 8 (cold-L2 on 108-SM GA100):
SPLITK_M8 = {
    (5120, 1792): (21, 10),   # 12.24 vs 13.23 us (-1.0 us x 43 layers!)
    (15360, 5120): (22, 10),  # 47.13 vs 50.10 us
    (5120, 1536): (21, 10),   # 11.85 vs 12.28 us
}
# Round 8 no-barrier warp K-split (M <= 8, 16-layer cold-L2 CUDA Graph on 108-SM GA100):
#   qkv_a 15.26->10.11us, wo_b 13.75->9.05us, wq_b+idx 14.75->12.10us,
#   shared_w13 12.43->7.39us, shared_w2 7.05->4.80us (-0.63ms/step, 0 extra HBM!)
KSPLIT_NOBAR_M8 = {
    (5120, 1792): 0,   # qkv_a: W8 TP1 ST3 GPU1 S=2 (56 CTAs)
    (5120, 1536): 8,   # context_wkv_proj: W8 TP1 ST3 GPU1 S=5 (120 CTAs on 126 SMs)
    (2048, 5120): 5,   # wo_b: W8 TP1 ST3 GPU1 S=1 (80 CTAs, 0-part, -0.60us vs c1)
    (1280, 12288): 2,  # wq_b+idx: W4 TP2 ST3 GPU2 S=1 (96 CTAs, 0-part, supports SPLIT)
    (1280, 8192): 1,   # wq_b: W4 TP1 ST4 GPU1 S=1 (128 CTAs on 126 SMs, 0-part; M<=4 uses cfg=9)
    (5120, 1152): 7,   # shared_w13: W4 TP1 ST4 GPU1 S=2 (36 CTAs, low W13 contention)
    (576, 5120): 1,    # shared_w2: W4 TP1 ST4 GPU1 S=1 (80 CTAs, 0-part)
    (6144, 6400): 5,   # engram_wkv: W8 TP1 ST3 GPU1 S=1 (100 CTAs, 0-part, 1685 GB/s!)
    (15360, 5120): 5,  # main_proj: W8 TP1 ST3 GPU1 S=1 (80 CTAs, 0-part)
    # TP=2 / SP=True shapes (cold-L2 GA100: 2.8x-5.9x vs Marlin)
    (1280, 16384): 2,  # wq_b (TP=2): 25.6us vs 81.9us Marlin
    (1280, 20480): 2,  # wq_b+idx (TP=2, supports SPLIT): 29.7us vs 81.9us Marlin
    (4096, 5120): 5,   # wo_b (TP=2): 25.6us vs 79.9us Marlin
    (5120, 4608): 5,   # shared_w13 (SP=True): 28.7us vs 79.9us Marlin
    (2304, 5120): 1,   # shared_w2 (SP=True): 17.4us vs 82.9us Marlin
    (5120, 2304): 3,   # DSpark shared_w13 (TP=2): 19.5us vs 78.9us Marlin
    (1152, 5120): 1,   # DSpark shared_w2 (TP=2): 13.3us vs 78.9us Marlin
    (6144, 12800): 2,  # engram_wkv (TP=2): 60.4us vs 85.0us Marlin
}
# Round 12 TB=2 no-barrier warp K-split (M = 9..16, cold-L2 A/B on 126-SM GA100):
#   qkv_a 16.3->11.6us, wo_b 15.5->11.2us, wq_b+idx 19.5->14.7us,
#   wq_b 16.8->13.3us, shared_w2 9.9->6.6us, shared_w13 15.6->12.6us (-0.95ms/step!)
KSPLIT_NOBAR_M16 = {
    (5120, 1792): 14,   # qkv_a: W8 TP1 ST3 GPU1 S=4 TB=2 (112 CTAs)
    (5120, 1536): 15,   # context_wkv_proj: W8 TP1 ST3 GPU1 S=5 TB=2 (120 CTAs)
    (2048, 5120): 13,   # wo_b: W8 TP1 ST3 GPU1 S=1 TB=2 (80 CTAs, 0-part)
    (1280, 12288): 12,  # wq_b+idx: W4 TP2 ST3 GPU2 S=1 TB=2 (96 CTAs, 0-part, supports SPLIT)
    (1280, 8192): 17,   # wq_b: W4 TP1 ST3 GPU1 S=1 TB=2 (128 CTAs, 0-part)
    (576, 5120): 17,    # shared_w2: W4 TP1 ST3 GPU1 S=1 TB=2 (80 CTAs, 0-part)
    (6144, 6400): 13,   # engram_wkv: W8 TP1 ST3 GPU1 S=1 TB=2 (100 CTAs, 0-part)
    (15360, 5120): 13,  # main_proj: W8 TP1 ST3 GPU1 S=1 TB=2 (80 CTAs, 0-part)
    # TP=2 / SP=True shapes (M=9..16)
    (1280, 16384): 17,  # wq_b (TP=2): 20.68us
    (1280, 20480): 19,  # wq_b+idx (TP=2, supports SPLIT): 25.01us
    (4096, 5120): 13,   # wo_b (TP=2, 8W S=1): 16.55us (-3.62us!)
    (2304, 5120): 13,   # shared_w2 (SP=True, 8W S=1 lock-free!): 13.36us (-4.84us!)
    (5120, 2304): 10,   # DSpark shared_w13 (TP=2): 19.5us
    (1152, 5120): 17,   # DSpark shared_w2 (TP=2, S=1): 8.85us
    (6144, 12800): 12,  # engram_wkv (TP=2): 60.4us
}
# Wave 39 TB=3/4/6/8 no-barrier warp K-split (M=17..64, cold-L2 tuned on 126-SM GA100):
# Eliminates 130x/step splitk_reduce + FP32 partial HBM roundtrips (-0.5 to -1.1ms/step!).
# Note: shared_w2 (2304, 5120) uses S=1 (0-part, 100% lock-free on aux_stream()).
KSPLIT_NOBAR_M24 = {
    (5120, 1792): 35,   # qkv_a: 11.86us vs 16.64us splitk (-4.78us!)
    (4096, 5120): 39,   # wo_b (8W S=1): 18.39us vs 21.26us (-2.87us!)
    (1280, 16384): 36,  # wq_b (4W ST4 S=1): 23.52us vs 32.01us (-8.48us!)
    (1280, 20480): 38,  # wq_b+idx (4W TP2 S=1, supports SPLIT): 26.04us vs 30.90us (-4.86us!)
    (2304, 5120): 39,   # shared_w2 (8W S=1 lock-free): 13.92us vs 20.80us (-6.88us!)
    (5120, 1536): 37,   # DSpark ctx (S=5): 13.06us vs 20.76us (-7.70us!)
    (1152, 5120): 36,   # DSpark w2 (S=1): 8.79us vs 14.28us (-5.49us!)
}
KSPLIT_NOBAR_M32 = {
    (5120, 1792): 40,   # qkv_a: 14.72us vs 18.65us (-3.93us!)
    (4096, 5120): 49,   # wo_b (8W S=1): 22.98us vs 26.21us (-3.24us!)
    (1280, 16384): 44,  # wq_b (4W ST4 S=1): 28.4us vs 29.2us c46
    (1280, 20480): 48,  # wq_b+idx (4W TP2 S=1 split): 28.2us vs 37.4us (-9.2us!)
    (2304, 5120): 49,   # shared_w2 (8W S=1 lock-free): 15.14us vs 19.84us (-4.70us!)
    (15360, 5120): 49,  # DSpark main (8W S=1): 85.62us vs 90.16us (-4.54us!)
    (5120, 1536): 47,   # DSpark ctx (S=5): 15.01us vs 20.72us (-5.71us!)
    (1152, 5120): 41,   # DSpark w2 (S=1): 10.16us vs 15.30us (-5.14us!)
}
KSPLIT_NOBAR_M48 = {
    (5120, 1792): 60,   # qkv_a: 17.02us vs 19.77us (-2.76us!)
    (4096, 5120): 64,   # wo_b (8W S=1): 29.14us vs 31.24us (-2.10us!)
    (1280, 16384): 61,  # wq_b (4W S=1): 28.96us vs 37.25us (-8.29us!)
    (2304, 5120): 64,   # shared_w2 (8W S=1 lock-free): 18.89us vs 23.88us (-4.98us!)
}
KSPLIT_NOBAR_M64 = {
    (5120, 1792): 80,   # qkv_a: 20.55us vs 20.66us (1 kernel)
    (4096, 5120): 84,   # wo_b (8W S=1): 32.46us vs 36.58us (-4.13us!)
    (1280, 16384): 81,  # wq_b (4W S=1): 37.74us vs 38.63us (-0.89us!)
    (2304, 5120): 84,   # shared_w2 (8W S=1 lock-free): 20.45us vs 25.03us (-4.58us!)
    (5120, 1536): 87,   # DSpark ctx (S=5): 20.17us
    (1152, 5120): 81,   # DSpark w2 (S=1): 12.42us vs 16.74us (-4.33us!)
}
MAX_WARPS = 128 * 2 * 4
_SM_COUNTS: dict[int, int] = {}

# Spin-wait (S > 1) no-barrier K-split configs: cfg -> (S, min_resident_ctas_per_sm).
# Co-residency requires (N // 64) * S <= min_resident_ctas_per_sm * sm_count;
# otherwise select() falls back to lock-free splitk / SM-clamped streamk so GPUs
# with fewer SMs (e.g. 70-SM CMP 170HX or <108-SM GA100-ROM) can never deadlock.
_KSPLIT_NOBAR_SPIN: dict[int, tuple[int, int]] = {
    0: (4, 3),
    3: (6, 3),
    6: (4, 3),
    7: (2, 3),
    8: (5, 2),
    9: (2, 4),
    10: (4, 3),
    14: (4, 2),
    15: (5, 2),
    16: (4, 3),
    18: (2, 3),
    30: (4, 2),
    33: (2, 2),
    35: (4, 2),
    37: (5, 2),
    40: (4, 2),
    43: (2, 2),
    45: (4, 2),
    47: (5, 2),
    60: (4, 2),
    63: (2, 2),
    65: (4, 2),
    67: (5, 2),
    68: (2, 2),
    80: (4, 2),
    83: (2, 2),
    85: (4, 2),
    87: (5, 2),
    88: (2, 2),
}

_KSPLIT_NOBAR_SWIGLU_SPIN: dict[int, tuple[int, int]] = {
    0: (4, 2),
    1: (2, 2),
    2: (8, 4),
    3: (4, 2),
    10: (4, 2),
    11: (2, 2),
    12: (8, 4),
    13: (4, 2),
    14: (4, 2),
    17: (2, 2),
    32: (2, 2),
    33: (4, 2),
    42: (2, 2),
    43: (4, 2),
    62: (2, 2),
    63: (4, 2),
    82: (2, 2),
    83: (4, 2),
}


def _sm_count(device: torch.device | None) -> int:
    if device is None or device.type != "cuda":
        return 0
    idx = device.index if device.index is not None else torch.cuda.current_device()
    n = _SM_COUNTS.get(idx)
    if n is None:
        n = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_COUNTS[idx] = n
    return n


# (warps, stages, groups per update, token blocks) in launch_ksplit_nobarrier.
# Unknown specializations must opt in explicitly.
_NOBAR_LAYOUT = {
    **dict.fromkeys((0, 1, 3, 7), (4, 4, 1, 1)),
    2: (4, 3, 2, 1), 5: (8, 3, 1, 1), 8: (8, 3, 1, 1), 9: (4, 3, 1, 1),
    10: (4, 4, 1, 2), 12: (4, 3, 2, 2), 17: (4, 3, 1, 2), 19: (4, 4, 1, 2),
    **dict.fromkeys((13, 14, 15), (8, 3, 1, 2)),
    35: (4, 4, 1, 3), 36: (4, 4, 1, 3), 37: (4, 3, 1, 3),
    38: (4, 3, 1, 3), 39: (8, 3, 1, 3),
    **dict.fromkeys((40, 41, 47, 48), (4, 3, 1, 4)),
    44: (8, 2, 1, 4), 49: (8, 3, 1, 4),
    60: (4, 3, 1, 6), 61: (4, 3, 1, 6), 64: (8, 2, 1, 6),
    80: (4, 3, 1, 8), 81: (4, 3, 1, 8), 84: (8, 2, 1, 8), 87: (4, 3, 1, 8),
}


def _smem_limit(device):
    props = torch.cuda.get_device_properties(device)
    limit = getattr(props, "shared_memory_per_block_optin", None)
    if limit is None:
        limit = getattr(props, "max_shared_memory_per_block_optin", None)
    if limit is not None:
        return int(limit)
    return 163840 if torch.cuda.get_device_capability(device) == (8, 0) else 101376


def _ksplit_nobar_fits(cfg: int, size_n: int, sm_count: int, smem_limit=101376) -> bool:
    layout = _NOBAR_LAYOUT.get(cfg)
    if layout is None:
        return False
    w, st, gpu, tb = layout
    staging = w * st * gpu * (132 + 32 * tb) * 16
    reduction = w * tb * 8 * 68 * 4
    required = max(staging, reduction)
    if required > smem_limit:
        return False
    if sm_count <= 0:
        return True
    spin = _KSPLIT_NOBAR_SPIN.get(cfg)
    if spin is None:
        return True  # S == 1: lock-free
    s_slices, min_occ = spin
    # The tuned residency is for GA100. Bound it conservatively on SM86.
    min_occ = min(min_occ, smem_limit // required)
    return (size_n // 64) * s_slices <= min_occ * sm_count


# SwiGLU uses a separate native cfg namespace. These are the layouts in
# _sw_cfgs below, with a single group per update.
_SWIGLU_LAYOUT = {
    0: (4, 4, 1), 2: (4, 3, 1), 3: (8, 3, 1), 13: (8, 3, 2),
    33: (4, 3, 3), 43: (4, 3, 4),
}


def _ksplit_nobar_swiglu_fits(cfg, size_n, sm_count, smem_limit=101376):
    if cfg not in _SWIGLU_LAYOUT:
        return False
    w, st, tb = _SWIGLU_LAYOUT[cfg]
    required = max(w * st * (132 + 32 * tb) * 16, w * tb * 8 * 68 * 4)
    if required > smem_limit:
        return False
    if sm_count <= 0:
        return True
    spin = _KSPLIT_NOBAR_SWIGLU_SPIN.get(cfg)
    if spin is None:
        return True  # S == 1: lock-free
    s_slices, min_occ = spin
    min_occ = min(min_occ, smem_limit // required)
    return (size_n // 128) * s_slices <= min_occ * sm_count


def enabled() -> bool:
    if "VLLM_DSV41_DENSE_MXFP8_DECODE" in os.environ:
        return os.environ["VLLM_DSV41_DENSE_MXFP8_DECODE"] == "1"
    return os.environ.get("VLLM_DSV41_DENSE_MXFP8", "0") == "1"


def _ops():
    global _loaded
    if not _loaded:
        env_lib = os.environ.get("VLLM_DSV41_DENSE_MXFP8_LIB", "")
        candidates = (env_lib,) + _CANDIDATE_LIBS if env_lib else _CANDIDATE_LIBS
        for lib in candidates:
            if lib and os.path.isabs(lib) and os.path.isfile(lib):
                try:
                    torch.ops.load_library(lib)
                except OSError:
                    continue
                break
        _loaded = True
    return torch.ops._dsv41_dense_mxfp8


def layer_ok(weight_scale: torch.Tensor) -> bool:
    """Load-time check (host sync allowed here, never during capture)."""
    if weight_scale.element_size() != 1 or not weight_scale.numel():
        return False
    s = weight_scale.view(torch.uint8)
    return bool(((s >= 1) & (s <= 134)).all().item())


def _make_scratch_buffers(device: torch.device, stream: torch.cuda.Stream):
    with torch.cuda.stream(stream):
        part = torch.empty(max(MAX_WARPS * 32 * 16, 1048576), dtype=torch.float32, device=device)
        part.view(torch.int32).fill_(-1)  # stream-K sentinel; re-armed by the kernel after use
        cnt = torch.zeros(1024, dtype=torch.int32, device=device)  # reserved
        part4 = torch.empty(max(_T.SCRATCH_FLOATS, 1), dtype=torch.float32, device=device)
    return (part, cnt, part4)


@lru_cache(maxsize=8)
def _eager_scratch(stream):
    return _make_scratch_buffers(stream.device, stream)


def _alloc_scratch_on_stream(device, stream):
    with torch.cuda.stream(stream):
        if torch.cuda.is_current_stream_capturing():
            return _make_scratch_buffers(device, stream)
        return _eager_scratch(stream)


def scratch(device: torch.device):
    return _alloc_scratch_on_stream(device, torch.cuda.current_stream(device))


def select(M: int, K: int, N: int, sm_count: int = 0, smem_limit: int = 101376):
    """-> ("ksplit_nobar"|"streamk"|"splitk"|"splitk_wide", cfg, arg) or None (use Marlin)."""
    if not 1 <= M <= 192 or not any(lo <= M <= hi for lo, hi in _T.RANGES.get((K, N), ())):
        return None
    if M <= 8:
        kn = KSPLIT_NOBAR_M8.get((K, N))
        if kn is not None and os.environ.get("VLLM_DSV41_DENSE_KSPLIT_NOBAR", "0") == "1":
            if K == 1280 and N == 8192 and M <= 4:
                kn = 9
            if _ksplit_nobar_fits(kn, N, sm_count, smem_limit):
                return ("ksplit_nobar", kn, 0)
        sp8 = SPLITK_M8.get((K, N))
        if sp8 is not None and os.environ.get("VLLM_DSV41_DENSE_SPLITK_M8", "1") == "1":
            return ("splitk",) + sp8
        e = TUNED.get((K, N))
        if e:
            cfg, ctas = e
            if sm_count > 0 and ctas > sm_count:
                ctas = sm_count
            return ("streamk", cfg, ctas)
        return None
    if M <= 64 and os.environ.get("VLLM_DSV41_DENSE_KSPLIT_NOBAR", "0") == "1":
        if M <= 16:
            kn = KSPLIT_NOBAR_M16.get((K, N))
        elif M <= 24:
            kn = KSPLIT_NOBAR_M24.get((K, N))
        elif M <= 32:
            kn = KSPLIT_NOBAR_M32.get((K, N))
        elif M <= 48:
            kn = KSPLIT_NOBAR_M48.get((K, N))
        else:
            kn = KSPLIT_NOBAR_M64.get((K, N))
        if kn is not None and _ksplit_nobar_fits(kn, N, sm_count, smem_limit):
            return ("ksplit_nobar", kn, 0)
    tab, kind = (_T.SPLITK_TIERS, "splitk") if M <= 64 else (_T.SPLITK_WIDE_TIERS, "splitk_wide")
    for t in sorted(tab):
        if M <= t:
            e = tab[t].get((K, N))
            if not e:
                return None
            return tuple(e) if len(e) == 3 else (kind,) + tuple(e)
    return None


def _packed_pair(weight, scale, k, n):
    # Inference tensors are immutable by contract and have no version counter.
    version = None if scale.is_inference() else scale._version
    return (id(weight), id(scale), weight.data_ptr(), scale.data_ptr(), version, k, n)


def eligible(layer, x, weight, scale, k, n):
    """Only accept the immutable packed pair validated together at load time."""
    if not enabled() or not getattr(layer, "_dense_mxfp8_ok", False) or not x.is_cuda:
        return False
    from vllm.model_executor.layers.fused_moe import dsv4_mxfp4_decode

    return (
        x.device == weight.device == scale.device
        and weight is layer.weight and scale is layer.weight_scale
        and getattr(layer, "_dense_mxfp8_pair", None) == _packed_pair(weight, scale, k, n)
        and weight.dtype == torch.int32 and weight.shape == (k // 16, n * 4)
        and scale.element_size() == 1 and scale.shape == (k // 32, n)
        and weight.is_contiguous() and scale.is_contiguous()
        and weight.data_ptr() % 16 == 0 and scale.data_ptr() % 4 == 0
        and torch.cuda.get_device_capability(x.device) in ((8, 0), (8, 6))
        and dsv4_mxfp4_decode.model_supported()
    )


def prepare(layer) -> None:
    """Call once after prepare_mxfp8_layer_for_marlin(layer)."""
    if (
        not enabled()
        or not layer.weight.is_cuda
        or torch.cuda.get_device_capability(layer.weight.device) not in ((8, 0), (8, 6))
    ):
        layer._dense_mxfp8_ok = False
        return
    K, N = layer.input_size_per_partition, layer.output_size_per_partition
    from vllm.model_executor.layers.fused_moe import dsv4_mxfp4_decode

    layer._dense_mxfp8_ok = (
        (K, N) in _T.RANGES
        and dsv4_mxfp4_decode.model_supported()
        and layer_ok(layer.weight_scale)
        and hasattr(_ops(), "streamk")
    )
    if layer._dense_mxfp8_ok:
        layer._dense_mxfp8_pair = _packed_pair(layer.weight, layer.weight_scale, K, N)
        dev = layer.weight.device
        dsv4_mxfp4_decode.warmup_device(dev)
        cur = torch.cuda.current_stream(dev)
        _alloc_scratch_on_stream(dev, cur)
        # Pre-allocate on vLLM's global aux_stream() as well so SharedExperts
        # (MULTI_STREAM_OVERLAPPED) has its own race-free scratch before graph capture.
        try:
            from vllm.utils.torch_utils import aux_stream

            aux = aux_stream()
            if aux is not None and aux.device == dev:
                _alloc_scratch_on_stream(dev, aux)
        except Exception:
            pass


def try_apply(x: torch.Tensor, layer, size_n: int, size_k: int, bias):
    """Returns the output or None (caller falls back to Marlin)."""
    if bias is not None or not eligible(layer, x, layer.weight, layer.weight_scale, size_k, size_n):
        return None
    x2 = x.reshape(-1, x.shape[-1])
    M = x2.size(0)
    if (
        M < 1
        or x2.size(1) != size_k
        or not x2.is_cuda
        or x2.dtype != torch.bfloat16
        or x2.stride(1) != 1
        or x2.stride(0) % 8
        or x2.data_ptr() % 16
    ):
        return None
    sel = select(M, size_k, size_n, _sm_count(x2.device), _smem_limit(x2.device))
    if sel is None:
        return None
    kind, cfg, arg = sel
    scr = scratch(x2.device)
    if scr is None:
        return None
    part, cnt, part4 = scr
    if kind != "streamk" and arg > 1 and part4.numel() < arg * M * size_n:
        return None
    ops = _ops()
    if kind == "ksplit_nobar" and not hasattr(ops, "ksplit_nobarrier"):
        return None
    if not hasattr(ops, "streamk"):
        return None
    out = torch.empty(M, size_n, dtype=torch.bfloat16, device=x2.device)
    w, s = layer.weight, layer.weight_scale.view(torch.uint8)
    if kind == "ksplit_nobar" and hasattr(ops, "ksplit_nobarrier"):
        ops.ksplit_nobarrier(x2, w, s, out, part, cfg)
    elif kind == "streamk":
        ops.streamk(x2, w, s, out, part, cnt, cfg, arg)
    elif kind == "splitk":
        ops.splitk(x2, w, s, out, part4, cfg, arg)
    else:
        ops.splitk_wide(x2, w, s, out, part4, cfg, arg)
    return out.reshape(*x.shape[:-1], size_n)




def try_apply_swiglu(x: torch.Tensor, layer, limit: float = 0.0) -> torch.Tensor | None:
    """Fused gate_up_proj + SiluAndMul(WithClamp) writing [..., N//2] directly."""
    if (
        not getattr(layer, "_dense_mxfp8_ok", False)
        or getattr(layer, "bias", None) is not None
        or getattr(layer, "gather_output", False)
    ):
        return None
    size_k = layer.input_size_per_partition
    size_n = layer.output_size_per_partition
    if size_n % 128 or not eligible(layer, x, layer.weight, layer.weight_scale, size_k, size_n):
        return None
    x2 = x.reshape(-1, x.shape[-1])
    M = x2.size(0)
    if (
        M < 1
        or x2.size(1) != size_k
        or not x2.is_cuda
        or M > 192
        or x2.dtype != torch.bfloat16
        or x2.stride(1) != 1
        or x2.stride(0) % 8
        or x2.data_ptr() % 16
    ):
        return None
    ops = _ops()
    scr = scratch(x2.device)
    if scr is None:
        return None
    part, _cnt, part4 = scr
    w, s = layer.weight, layer.weight_scale.view(torch.uint8)
    half_n = size_n // 2
    if M <= 32:
        # On SP=True backbone (5120, 4608), shared_w13 runs on aux_stream()
        # concurrently with mxfp4_dec2; at M > 8 fall through to lock-free
        # splitk_swiglu. For DSpark (5120, 2304) on main stream, ksplit_nobarrier
        # swiglu wins up to M=32.
        _sw_cfgs = {
            (5120, 1152): (0, 13, None, None),  # TP=4 shared_w13
            (5120, 2304): (3, 13, 33, 43),      # TP=2 DSpark shared_w13 (M<=32)
            (5120, 4608): (2, None, None, None),  # SP=True backbone shared_w13 (M<=8 only)
        }
        sw_quad = _sw_cfgs.get((size_k, size_n))
        if sw_quad is not None and hasattr(ops, "ksplit_nobarrier_swiglu"):
            idx = 0 if M <= 8 else (1 if M <= 16 else (2 if M <= 24 else 3))
            cfg_sw = sw_quad[idx]
            if cfg_sw is not None and _ksplit_nobar_swiglu_fits(
                cfg_sw, size_n, _sm_count(x2.device), _smem_limit(x2.device)
            ):
                out = torch.empty(M, half_n, dtype=torch.bfloat16, device=x2.device)
                ops.ksplit_nobarrier_swiglu(x2, w, s, out, part, cfg_sw, float(limit))
                return out.reshape(*x.shape[:-1], half_n)
        if M <= 8:
            return None
    sel = select(M, size_k, size_n, _sm_count(x2.device), _smem_limit(x2.device))
    if sel is None:
        return None
    kind, cfg, arg = sel
    if arg < 2 or part4.numel() < arg * M * size_n:
        return None
    if kind == "splitk" and hasattr(ops, "splitk_swiglu"):
        out = torch.empty(M, half_n, dtype=torch.bfloat16, device=x2.device)
        ops.splitk_swiglu(x2, w, s, out, part4, cfg, arg, float(limit))
        return out.reshape(*x.shape[:-1], half_n)
    if kind == "splitk_wide" and hasattr(ops, "splitk_wide_swiglu"):
        out = torch.empty(M, half_n, dtype=torch.bfloat16, device=x2.device)
        ops.splitk_wide_swiglu(x2, w, s, out, part4, cfg, arg, float(limit))
        return out.reshape(*x.shape[:-1], half_n)
    return None


def try_apply_split(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    size_n0: int,
    size_n1: int,
    size_k: int,
    *,
    prepared_layer=None,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Fused GEMM writing two contiguous outputs ([..., size_n0], [..., size_n1]) directly."""
    size_n = size_n0 + size_n1
    # prepare() scans the entire fused scale tensor, including both projections.
    if (size_k != 1280 or size_n0 not in (8192, 16384, 32768) or size_n1 != 4096
            or not eligible(prepared_layer, x, weight, weight_scale, size_k, size_n)):
        return None
    x2 = x.reshape(-1, x.shape[-1])
    M = x2.size(0)
    if (
        M < 1
        or x2.size(1) != size_k
        or not x2.is_cuda
        or x2.dtype != torch.bfloat16
        or x2.stride(1) != 1
        or x2.stride(0) % 8
        or x2.data_ptr() % 16
        or weight.device != x.device or weight_scale.device != x.device
        or min(size_n0, size_n1) <= 0
        or size_n0 % 64 != 0
        or size_n1 % 64 != 0
    ):
        return None
    sel = select(M, size_k, size_n, _sm_count(x2.device), _smem_limit(x2.device))
    if sel is None:
        return None
    kind, cfg, arg = sel
    scr = scratch(x2.device)
    if scr is None:
        return None
    part, cnt, part4 = scr
    if kind != "streamk" and arg > 1 and part4.numel() < arg * M * size_n:
        return None
    ops = _ops()
    if kind == "ksplit_nobar" and not hasattr(ops, "ksplit_nobarrier"):
        return None
    if not hasattr(ops, "streamk"):
        return None
    s = weight_scale.view(torch.uint8)
    lead = x.shape[:-1]
    if (M == 1 or not hasattr(ops, "streamk_split")
            or (kind == "streamk" and cfg not in (2, 3, 8))
            or (kind == "ksplit_nobar" and not hasattr(ops, "ksplit_nobarrier_split"))):
        out = torch.empty(M, size_n, dtype=torch.bfloat16, device=x2.device)
        if kind == "ksplit_nobar" and hasattr(ops, "ksplit_nobarrier"):
            ops.ksplit_nobarrier(x2, weight, s, out, part, cfg)
        elif kind == "streamk":
            ops.streamk(x2, weight, s, out, part, cnt, cfg, arg)
        elif kind == "splitk":
            ops.splitk(x2, weight, s, out, part4, cfg, arg)
        else:
            ops.splitk_wide(x2, weight, s, out, part4, cfg, arg)
        o0 = out[:, :size_n0].contiguous().reshape(*lead, size_n0)
        o1 = out[:, size_n0:].contiguous().reshape(*lead, size_n1)
        return o0, o1
    out0 = torch.empty(M, size_n0, dtype=torch.bfloat16, device=x2.device)
    out1 = torch.empty(M, size_n1, dtype=torch.bfloat16, device=x2.device)
    if kind == "ksplit_nobar" and hasattr(ops, "ksplit_nobarrier_split"):
        ops.ksplit_nobarrier_split(x2, weight, s, out0, out1, part, cfg)
    elif kind == "streamk":
        ops.streamk_split(x2, weight, s, out0, out1, part, cnt, cfg, arg)
    elif kind == "splitk":
        ops.splitk_split(x2, weight, s, out0, out1, part4, cfg, arg)
    else:
        ops.splitk_wide_split(x2, weight, s, out0, out1, part4, cfg, arg)
    return out0.reshape(*lead, size_n0), out1.reshape(*lead, size_n1)


# ---- Optional bitwise-identical MoE router fast path (VLLM_DSV41_FAST_GATE_TOPK=1, default off)
def fast_gate_topk_enabled() -> bool:
    return os.environ.get("VLLM_DSV41_FAST_GATE_TOPK", "0") == "1"


def try_gate_gemv(x: torch.Tensor, weight: torch.Tensor, out_dtype: torch.dtype | None):
    """Bitwise-identical CUDA replacement for Triton bf16_gemv on M=1..6."""
    if not fast_gate_topk_enabled() or out_dtype != torch.float32:
        return None
    if x.ndim != 2 or weight.ndim != 2 or not x.is_cuda or not weight.is_cuda:
        return None
    M, K = x.shape
    E, Kw = weight.shape
    if (
        M < 1
        or M > 6
        or K < 8
        or K % 8 != 0
        or Kw != K
        or E < 1
        or x.device != weight.device
        or x.dtype != torch.bfloat16
        or weight.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not weight.is_contiguous()
        or x.data_ptr() % 16 != 0
        or weight.data_ptr() % 16 != 0
    ):
        return None
    ops = _ops()
    if not hasattr(ops, "gate_gemv"):
        return None
    out = torch.empty(M, E, dtype=torch.float32, device=x.device)
    ops.gate_gemv(x, weight, out)
    return out


def try_dsv4_topk(
    gating_output: torch.Tensor,
    correction_bias: torch.Tensor,
    indices_dtype: torch.dtype,
    routed_scaling_factor: float,
    input_ids: torch.Tensor | None = None,
    bias_vl: torch.Tensor | None = None,
    image_sentinel_lo: int = 0,
):
    """Bitwise-identical CUDA replacement for Triton dsv4_topk."""
    if not fast_gate_topk_enabled():
        return None
    if (
        gating_output.ndim != 2
        or not gating_output.is_cuda
        or not correction_bias.is_cuda
        or gating_output.device != correction_bias.device
        or gating_output.dtype != torch.float32
        or correction_bias.dtype != torch.float32
        or not gating_output.is_contiguous()
        or not correction_bias.is_contiguous()
        or indices_dtype not in (torch.int32, torch.uint32, torch.int64)
    ):
        return None
    M, E = gating_output.shape
    if (
        M < 1
        or E not in (256, 384)
        or correction_bias.shape != (E,)
        or gating_output.data_ptr() % 16 != 0
        or correction_bias.data_ptr() % 16 != 0
    ):
        return None
    if bias_vl is not None and image_sentinel_lo > 0:
        if (
            input_ids is None
            or not input_ids.is_cuda
            or not bias_vl.is_cuda
            or input_ids.device != gating_output.device
            or bias_vl.device != gating_output.device
            or input_ids.dtype not in (torch.int32, torch.int64)
            or not input_ids.is_contiguous()
            or input_ids.numel() < M
            or bias_vl.dtype != torch.float32
            or not bias_vl.is_contiguous()
            or bias_vl.shape != (E,)
            or bias_vl.data_ptr() % 16 != 0
        ):
            return None
    ops = _ops()
    if not hasattr(ops, "dsv4_topk"):
        return None
    topk_weights = gating_output.new_empty((M, 6), dtype=torch.float32)
    topk_ids = gating_output.new_empty((M, 6), dtype=indices_dtype)
    ops.dsv4_topk(
        gating_output,
        correction_bias,
        topk_weights,
        topk_ids,
        float(routed_scaling_factor),
        input_ids,
        bias_vl,
        int(image_sentinel_lo),
    )
    return topk_weights, topk_ids
