# Changelog

Notable changes to DeepInfer-SM80. Releases are tagged from v0.1.1 on; the untagged
history before it (2026-10-20 to 2026-10-28, up to `e32bbfe`) counts as 0.1.0, and
its entries are dated and name the commits.

## v0.2.0 (2026-12-16)

Rebased onto upstream [`vllm@87d2ad0e7e80d84105cc927efe0e1af77fd1c70c`](https://github.com/vllm-project/vllm/commit/87d2ad0e7e80d84105cc927efe0e1af77fd1c70c) (`v0.34.1rc1.dev337+g87d2ad0e7`) and retargeted for `4× 80G` NVIDIA Ampere (`SM80`/`SM86`, Pure `TP=4, EP=1, PP=1`) serving `DeepSeek-V4.1-Flash-1214` with strict exclusion of unverified/unstable downstream experimental paths.

### Added

- **Six ordered topic patches (`patches/01..06`) + `77` matching drop-in modules** under [`vllm_sm80_deepinfer/`](vllm_sm80_deepinfer/):
  - `01-core-profile-and-safety.patch`: `dsv41_opt_profile.py` (`tp4` optimization profile), `env_override.py`, `dsv41_memory.py`, `VLLM_DSV41_EXPANDABLE_AFTER_KV=1`, `61145df9` scheduler KV abort race fix (`_freed_aborted_kv_loads`), `2400a1e` `GrammarOutput.num_acceptable_drafts` speculative alignment fix, Zanooda `0007` DeepSeek-V4.1 streaming tool-call parser recovery, and top-level `thinking: {"type": "enabled" | "disabled"}` API support.
  - `02-sm80-moe-and-dense-mxfp8.patch`: `native/dsv4_moe` (MXFP4 `w13`/`w2` decode kernels, `dec2_bm16`, `moe_split_align`, `moe_prefill` without memory leaks) and `native/dsv41_dense_mxfp8` (`1×-HBM` GEMV/Split-K + fused `wq_b+idx` SM80/SM86 kernels).
  - `03-sm80-r2-and-engram-cpu.patch`: `native/dsv41_r2` (`fused_gate_topk_align`, `dsv4_topk_v2`, `woa_mxfp8_splitk`, `dequant_marlin_mxfp8`) and `native/dsv41_engram_cpu` (`_dsv41_engram_cpu.so` AVX2/FMA `264 B` packed THP NUMA gather).
  - `04-sm80-attention-indexer-swa-mhc.patch`: SM80 Sparse MLA (`flashmla_sparse.py`, `sparse_swa.py`), `ampere/attention.py`, `ampere/indexer.py`, `dsv41_thin_woa.py`, `mhc.py` (`>256` rows), `VLLM_DSV41_OFFLOAD_VISION_EMBED=1`, and stock `_C.fused_deepseek_v4_*` SWA integration.
  - `05-sm80-tp4-collectives.patch`: `ampere/all_reduce.py` + `cuda_communicator.py` custom TP4 decode collectives (`VLLM_DSV41_TP4_TOPO=auto|pcie_node|nccl` with hybrid `NV12 + NODE` / `pcie_node` safety gate that skips `AmpereAllGather` when unsafe).
  - `06-vllm-upstream-tests.patch`: `tests/v1/` and `tests/models/deepseek_v41/nvidia/specialized_decode/ampere/test_all_reduce.py` regression tests.
- **`scripts/build_native.sh` & updated `docker/Dockerfile.sm80`**: compiles all `4` native extensions targeting `SM80/SM86` inside the official `vllm/vllm-openai:nightly-87d2ad0e7` base image with automated `check_dropin_sync.py`, `verify_env.py --allow-no-gpu`, and M1 `pytest` checks.
- **Full M0–M6 verification & benchmark suite**: `tests/test_static_guards.py`, `tests/test_unit_core.py`, `tests/gpu/`, `tests/e2e/`, `scripts/run_tp4_dev.sh`, [`docs/TEST-MATRIX-v0.2.md`](docs/TEST-MATRIX-v0.2.md), and [`docs/AUDIT-REPORT-v0.2.md`](docs/AUDIT-REPORT-v0.2.md).

### Fixed (Cross-Audit & Real-Hardware Bugs)

- **Crash in `all_reduce.py:2866`**: `_detect_topology` passed an unhashable `list` (`votes.tolist()`) into `@lru_cache`-backed `logger.info_once(...)`, raising `TypeError: unhashable type: 'list'` across all topology modes (`auto`, `pcie_node`, `nccl`). Fixed to `tuple(values)` in both drop-in and patch `05`.
- **`docker/Dockerfile.sm80` multi-arch `ENV` shadowing**: base image `ENV TORCH_CUDA_ARCH_LIST="7.5 ... 12.0"` shadowed `ARG TORCH_CUDA_ARCH_LIST="8.0 8.6"`; fixed with `ARG SM80_CUDA_ARCH_LIST="8.0 8.6"` + explicit `ENV TORCH_CUDA_ARCH_LIST="${SM80_CUDA_ARCH_LIST}"`.
- **`scripts/verify_env.py`**: updated for pure `TORCH_LIBRARY` `.so` loading, exported `engram_cpu_gather_bf16`/`engram_cpu_gather_fp8` symbols, lazy `torch.ops._C` SWA lookup (`_C_stable_libtorch.abi3.so` when offline), and removed upstream `ampere.quantize` from the blocked module list.
- **`scripts/run_tp4_dev.sh` memory & long-prefill defaults**: sized container limits (`--memory=218g --memory-swap=228g --cpuset-mems=0,1` with `MPOL_PREFERRED` NUMA 0 Engram binding) for `188.8 GiB` packed THP Engram across 4 ranks, and matched `--long-prefill-token-threshold 1536 --long-prefill-token-threshold-adaptive` after `--topo nccl` `M=3072` `engram.wkv` peak-VRAM allocation hit `79.28 GiB` OOM without it.
- **M2/M3/M4 test-harness bugs**: fixed heterogeneous SM-count (`128/128/124/122`) CUDA Philox RNG divergence in `check_vision_tp4` via CPU RNG init, `packed_dense` post-repack reference bug, `marlin` FP8 `float8_e8m0fnu` synthetic scale bug, `5-sigma` BF16 ULP tolerance, Prometheus `_created`/`_per_pos` metric matching in `check_dspark_metrics`, and `"EXACT_STREAM_OK"` checkpoint BPE quirk (`"STREAM_TEST_OK"`).

### Security & Blacklist Exclusions

- Strictly excluded all unverified/risky experimental toggles and files (`host_kv_offload`, `VLLM_DSV41_HOST_KV_OFFLOAD`, downstream edits to `ampere/quantize.py`, `METADATA_SHARE_PADDED`, `YOCO_PREFILL_*`, `TOPK_RAGGED_REUSE`, `RELAY_SHADOW_CANDIDATES`, `DECODE_P2P`, `ep_collectives`, `engram_ssd`, `pcie_dma_ring`, `dsv41_{measured,fixed}_policy`, `markov_*`, `dspark_fp8_head`, `DEFER_FINALIZE`, `dsv41_{indexer,swa}`, `uses_gpu_adaptive_verification`). Enforced automatically by `tests/test_static_guards.py` and `scripts/verify_env.py`.


## v0.1.1 (2026-11-06)

### Fixed

- **Some layers could use another index source's top-k** (`e2b585f`).
  `amd/rocm.py` memoised the ragged top-k indices on the sliding-window metadata
  that vLLM shares between the layers of a KV-cache group, keyed by the shared
  buffer's address instead of the layer's index source. Layers that follow
  different index sources could then use an earlier source's top-512 on contexts
  longer than about 512 tokens (ratio-1 layers) or 1K tokens (ratio-2 layers).
  Found by code review and reproduced by the CPU regression test; a before/after
  A/B on 8× GA100 64GB showed no measurable change in long-context copy fidelity
  or speed. The fix restores DeepSeek's reference behaviour. Every commit from
  `2a828fc` to `e32bbfe` has the old code; see
  [docs/KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md).
- The fix's comments in `amd/rocm.py` now fit vLLM's 88-column lint limit.

### Added

- `tests/test_topk_source_reuse.py`: a GPU-free regression test for the per-layer
  top-k rule, run by the new `tests` workflow on CPU-only PyTorch.
- `docs/KNOWN_ISSUES.md` and this changelog.

### Changed

- `docs/ARCHITECTURE.md` now describes how layers reuse their index source's top-k
  (the old section described a forward-context cache that the code does not have)
  and gives the right compression ratios in the forward-pass diagram.
- `docs/BENCHMARKS.md` notes that its end-to-end numbers predate the fix and
  that the A/B showed no measurable change.
- The microbenchmark suite descriptions in `ARCHITECTURE.md` and `REPRODUCTION.md`
  match what the scripts run; `REPRODUCTION.md` lists the unit tests.

## 2026-10-28

- `e32bbfe` Slimmer README; details moved to `docs/`.
- `f41fd64` Build-step corrections found while testing PR #3 on an A100.
- `3fc77ce` PR #3 by Louie0806: reproducible SM80 build and verify scripts,
  `docker/Dockerfile.sm80`, `docs/REPRODUCTION.md`, independent A800-80GB
  microbenchmarks and the GPU-free `patch-stack` CI.

## 2026-10-24

- `8895510` Add the missing `pp_share.py` and complete the `TP2 × PP3` /
  `TP4 × PP2`, DSpark and 1M-context indexer modules (issue #2).

## 2026-10-22

- `e375de2` Link the vLLM base (PR #56201, `79a7108d9a`) and the `haosdent/vllm` SM80
  fork; add `patches/00-vllm-pr56201-sm80-base.patch` (issue #1).
- `a11809d` 8-GPU `TP4 × PP2` decode and prefill scaling benchmarks and charts.

## 2026-10-20

- `2a828fc` Initial release: kernels, vLLM patch, benchmarks and 1M-context
  architecture docs.
