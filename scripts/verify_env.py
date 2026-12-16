#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify installed DeepInfer-SM80 v0.2 environment, 4 custom native libs, stock _C SWA ops, and FlashInfer."""

from __future__ import annotations

import argparse
import ctypes
import importlib
import pathlib
import sys


BLOCKED_MODULES = (
    "vllm.models.deepseek_v41.common.host_kv_offload",
    "vllm.models.deepseek_v41.common.engram_ssd",
    "vllm.models.deepseek_v41.nvidia.ops.ep_collectives",
)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--allow-no-gpu", action="store_true", help="Pass inside CPU docker build without /dev/nvidia*")
    args = ap.parse_args()

    import torch
    import vllm

    vllm_dir = pathlib.Path(vllm.__file__).resolve().parent
    print(f"python : {sys.version.split()[0]}")
    print(f"torch  : {torch.__version__}")
    print(f"vllm   : {getattr(vllm, '__version__', 'unknown')} ({vllm_dir})")

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"gpu0   : {props.name} (sm_{props.major}{props.minor}, SMs={props.multi_processor_count})")
        assert props.major == 8 and props.minor in (0, 6), f"Unsupported SM capability: sm_{props.major}{props.minor}"
    elif not args.allow_no_gpu:
        print("error: CUDA GPU not visible (pass --allow-no-gpu for CPU build verification)", file=sys.stderr)
        return 2

    # 1. Verify the 4 custom native C++/CUDA extensions compiled in v0.2
    torch_libs = (
        ("_dsv4_moe_C", (("_dsv4_moe_C", "abi"), ("_dsv4_moe2", "abi"))),
        ("_dsv41_dense_mxfp8", (("_dsv41_dense_mxfp8", "streamk"), ("_dsv41_dense_mxfp8", "fused_gate_topk"))),
        ("_dsv41_r2_C", (("_dsv41_r2_C", "woa_mxfp8_splitk"), ("_dsv41_r2_C", "fast_qrope_kv_mxfp8_insert"))),
    )
    for stem, checks in torch_libs:
        matches = sorted(vllm_dir.glob(f"{stem}*.so"))
        assert matches, f"Missing native extension matching {stem}*.so under {vllm_dir}"
        torch.ops.load_library(str(matches[0]))
        for ns_name, op_name in checks:
            ns = getattr(torch.ops, ns_name)
            assert hasattr(ns, op_name), f"Missing torch.ops.{ns_name}.{op_name} from {matches[0].name}"
        print(f"ext ok : {matches[0].name}")

    engram_so = vllm_dir / "models" / "deepseek_v41" / "common" / "_dsv41_engram_cpu.so"
    assert engram_so.is_file(), f"Missing Engram CPU extension: {engram_so}"
    lib = ctypes.CDLL(str(engram_so))
    for sym in ("engram_cpu_gather_bf16", "engram_cpu_gather_fp8"):
        assert hasattr(lib, sym), f"Missing symbol {sym} in {engram_so.name}"
    print(f"ext ok : {engram_so.relative_to(vllm_dir)}")

    # Ensure dropped indexer/swa native extensions were NOT unnecessarily built
    for dropped in ("_dsv41_indexer_C", "_dsv41_swa_C"):
        leftover = list(vllm_dir.glob(f"{dropped}*.so"))
        assert not leftover, f"Unexpected dropped extension present: {leftover}"

    # 2. Verify stock vLLM _C SWA fused op & FlashInfer causal bidirectional wrapper
    STOCK_SWA_OPS = (
        "fused_deepseek_v4_kv_rope_insert",
        "fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert",
        "fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_bf16_insert",
        "fused_deepseek_v4_qnorm_rope_kv_rope_full_cache_fp8_insert",
    )
    if torch.cuda.is_available():
        from vllm.platforms import current_platform

        current_platform.import_kernels()
        for op in STOCK_SWA_OPS:
            assert getattr(torch.ops._C, op).default is not None, f"Missing torch.ops._C.{op}"
        print(f"_C SWA : {len(STOCK_SWA_OPS)} stock op(s) registered ({', '.join(STOCK_SWA_OPS[:2])}, ...)")
    else:
        c_lib = vllm_dir / "_C_stable_libtorch.abi3.so"
        assert c_lib.is_file(), f"Missing stock vLLM _C library: {c_lib}"
        blob = c_lib.read_bytes()
        for op in STOCK_SWA_OPS:
            assert op.encode("ascii") in blob, f"Missing symbol {op} in {c_lib.name}"
        print(f"_C SWA : {len(STOCK_SWA_OPS)} stock op(s) verified in {c_lib.name} (no-GPU build)")

    import flashinfer
    assert hasattr(flashinfer, "BatchPrefillWithCausalBidirectionalRangesWrapper"), (
        "FlashInfer BatchPrefillWithCausalBidirectionalRangesWrapper missing"
    )
    print("flashinfer: BatchPrefillWithCausalBidirectionalRangesWrapper OK")

    # 3. Verify opt profile & zero blacklisted modules
    import vllm.dsv41_opt_profile as opt_profile
    assert hasattr(opt_profile, "apply"), "vllm.dsv41_opt_profile.apply missing"
    for blocked in BLOCKED_MODULES:
        try:
            importlib.import_module(blocked)
            raise AssertionError(f"Blacklisted module unexpectedly importable: {blocked}")
        except ModuleNotFoundError:
            pass
    print("ALL_VERIFY_ENV_CHECKS_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
