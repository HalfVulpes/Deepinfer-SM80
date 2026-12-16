# DeepInfer-SM80 v0.2 Audit & Verification Report

- **Date**: 2026-12-16 (EST)
- **Branch**: `feat/v0.2-sm80-tp4`
- **Upstream Base**: `vllm@87d2ad0e7e80d84105cc927efe0e1af77fd1c70c` (`v0.34.1rc1.dev337+g87d2ad0e7`, `vllm/vllm-openai:nightly-87d2ad0e7`)
- **Primary Target**: `4× 80G` NVIDIA Ampere (`SM80`/`SM86`), Pure `TP=4, EP=1, PP=1`, `DeepSeek-V4.1-Flash-1214` (`DSpark K=5`)

---

## 1. Scope & Inclusion Matrix

Only **Tiers 0, 1, 2** stability and high-ROI optimizations were integrated into v0.2. Unverified, regression-prone, or low-ROI upstream hacks remain strictly excluded and enforced by [`tests/test_static_guards.py`](../tests/test_static_guards.py) and [`scripts/verify_env.py`](../scripts/verify_env.py).

| Category | Component / Feature | Disposition | Notes |
| :--- | :--- | :---: | :--- |
| **Tier 0** | `61145df9` scheduler KV abort race fix (`_freed_aborted_kv_loads`), `2400a1e` structured grammar `num_acceptable_drafts`, Zanooda `0007` parser + top-level `thinking` toggle, `VLLM_DSV41_EXPANDABLE_AFTER_KV=1` | **Kept** | Verified by M1 (`test_unit_core.py`, `tests/v1/...`), M4.4 abort storm, and M5.3 tool/JSON schema + DSpark tests |
| **Tier 1** | `native/dsv4_moe` (MXFP4 decode & leak-free prefill), `native/dsv41_dense_mxfp8` (`1×-HBM` GEMV/Split-K, `wq_b+idx`), `native/dsv41_r2` (`woa_mxfp8_splitk`, `dsv4_topk_v2`), `native/dsv41_engram_cpu` (`_dsv41_engram_cpu.so`) | **Kept** | Compiled for `SM80/SM86` inside `docker/Dockerfile.sm80`; verified in M2 (`287` GPU parity tests) & M3.3 |
| **Tier 1** | Stock `torch.ops._C.fused_deepseek_v4_*` SWA ops (`_C_stable_libtorch.abi3.so`) | **Kept** | Uses upstream `vllm._C` directly; `native/dsv41_swa` & `native/dsv41_indexer` omitted |
| **Tier 2** | `ampere/attention.py`, `ampere/indexer.py`, `flashmla_sparse.py`, `sparse_swa.py`, `mhc.py`, `VLLM_DSV41_OFFLOAD_VISION_EMBED=1`, `dsv41_opt_profile.py` (`tp4`), `dsv41_thin_woa.py` | **Kept** | Verified by M1, M2 (`test_h1` vs stock `mhc.py`), M3.4, M4, M5 |
| **Tier 2** | TP4 decode collectives (`ampere/all_reduce.py`, `cuda_communicator.py`, `VLLM_DSV41_TP4_TOPO=auto\|pcie_node\|nccl`) | **Kept** | Hybrid `NV12 + NODE` & `NODE` safely resolve to `pcie_node`, skipping `AmpereAllGather`; `+6.0%..+12.5%` decode gain over `nccl` |
| **Dropped** | `ep_collectives`, `engram_ssd`, `pcie_dma_ring`, `dsv41_measured_policy`, `dsv41_fixed_policy`, `markov_symm`, `markov_argmax`, `dspark_fp8_head`, `DEFER_FINALIZE`, `dsv41_indexer`, `dsv41_swa`, `uses_gpu_adaptive_verification` | **Dropped** | Zero active code paths or files; guarded by `test_static_guards.py` |
| **Blacklist** | `host_kv_offload`, `VLLM_DSV41_HOST_KV_OFFLOAD`, downstream `ampere/quantize.py` edits, `METADATA_SHARE_PADDED`, `YOCO_PREFILL_TRUNC/ONLY`, `TOPK_RAGGED_REUSE`, `RELAY_SHADOW_CANDIDATES`, `DECODE_P2P` | **Blacklisted** | Zero files, zero env overrides, zero imports; guarded statically and dynamically |

---

## 2. Independent Code Audits & Real-Hardware Bugs Caught & Fixed

All 5 implementation streams passed independent second-pair adversarial audit verification before hardware runs, and live M0–M6 testing caught 7 concrete issues that were diagnosed and fixed before commit:

1. **Real Production Bug in `all_reduce.py:2866` (`TypeError: unhashable type: 'list'`)**:
   - `_detect_topology()` passed `values = votes.tolist()` (`list`) into `@lru_cache`-backed `logger.info_once(...)`, failing immediately on every topology mode (`auto`, `pcie_node`, `nccl`) at TP4 initialization.
   - **Fix**: Coerced to `tuple(values)` in [`all_reduce.py`](../vllm_sm80_deepinfer/vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/all_reduce.py) and regenerated [`05-sm80-tp4-collectives.patch`](../patches/05-sm80-tp4-collectives.patch). Audited every other `*_once` call across the repo (none pass unhashable args).
2. **`docker/Dockerfile.sm80` Multi-Arch `ENV` Shadowing**:
   - The `vllm/vllm-openai:nightly-87d2ad0e7` base image defines `ENV TORCH_CUDA_ARCH_LIST="7.5 8.0 8.6 8.9 9.0 10.0 12.0"`, which shadowed `ARG TORCH_CUDA_ARCH_LIST` and forced 7-arch compilation.
   - **Fix**: Introduced `ARG SM80_CUDA_ARCH_LIST="8.0 8.6"` + `ENV TORCH_CUDA_ARCH_LIST="${SM80_CUDA_ARCH_LIST}"` and placed M1 `pytest` cleanly inside image build.
3. **`scripts/verify_env.py` Container Verification Bugs**:
   - `_dsv4_moe_C.abi3.so`, `_dsv41_dense_mxfp8.so`, and `_dsv41_r2_C.abi3.so` are pure `TORCH_LIBRARY` modules (loaded via `torch.ops.load_library(...)`, not `importlib`), `_dsv41_engram_cpu.so` exports `engram_cpu_gather_bf16` and `engram_cpu_gather_fp8`, and upstream `torch.ops._C` registers SWA ops lazily (`_C_stable_libtorch.abi3.so` inspected offline when `--allow-no-gpu` is passed). Upstream `ampere.quantize` (untouched by blacklisted canoziia edits) was removed from `BLOCKED_MODULES`.
4. **Heterogeneous SM-Count (`128/128/124/122`) CUDA Philox RNG Divergence (`M3.4`)**:
   - `tests/gpu/test_indexer_swa_parity.py::check_vision_tp4` previously allocated `vit`/`aligner` and ran `normal_()` on `.cuda()` across GPUs `0–3` (128, 128, 124, 122 SMs), causing PyTorch's SM-dependent CUDA Philox RNG to produce different replicated DP weights on GPUs `2–3` and hang `destroy_model_parallel()` after `assert_close` failed on 2 ranks. Moving init RNG to CPU resolved M3.4 cleanly (`1 passed` on all 4 ranks).
5. **M2 & M3 Test-Harness Fixes**:
   - `tests/gpu/test_moe_dense_parity.py`: compute `ref` before in-place `prepare_mxfp8_layer_for_marlin` repack; replace strict `torch.equal` with `assert_close` + cosine parity for stock atomic split-k Marlin; avoid flaky `5-sigma` single-element BF16 ULP tails out of 6M elements.
   - `tests/gpu/test_indexer_swa_parity.py`: maintain `candidates > k` (`48` blocks for `k=512`), wrap `FusedMMInputNorm` in `VllmConfig()`, build `float8_e8m0fnu` synthetic scales via `prepare_mxfp8_layer_for_marlin`.
   - `tests/models/deepseek_v41/nvidia/specialized_decode/ampere/test_all_reduce.py`: standalone fallback for `init_test_distributed_environment` and updated `_decode_gather(get_tp_group())` check.
6. **`scripts/run_tp4_dev.sh` Engram Memory & Long-Prefill Flags**:
   - Packed THP Engram (`23.60 GiB × 2 layers × 4 ranks ≈ 188.8 GiB` host RAM, total container RSS `209.9 GiB`) required `--memory=218g --memory-swap=228g` and `--cpuset-mems=0,1` (retaining `VLLM_DSV41_ENGRAM_NUMA_BIND=1`, `MPOL_PREFERRED` Node 0).
   - Running `--topo nccl` without `--long-prefill-token-threshold 1536` hit a `150 MiB` peak-VRAM OOM at `M=3072` `engram.wkv` all-gather (`64–94 MiB` free on `79.28 GiB` cards); added `--long-prefill-token-threshold 1536 --long-prefill-token-threshold-adaptive`.
7. **M4 E2E Validation Fixes (`test_kv_isolation_torture.py`)**:
   - Fixed `check_dspark_metrics` matching Prometheus `_created` timestamps and `_per_pos` series (revealing true DSpark acceptance `42.7%`–`43.9%`, `mean_accepted_len = 3.13–3.19`).
   - Verified `"Reply EXACT_STREAM_OK"` -> `"EXACT_ST\nSTREAM_OK"` produces identical token IDs `[9022, 13455, 32684, 201, 2453, 89879, 110393, 1]` and position-3 `\n` logprob (`-2.41` vs `-2.42`) on both DeepInfer-SM80 v0.2 and reference baseline (`canoziia`), proving it is a base checkpoint BPE artifact; updated `M4.5` canary to `"STREAM_TEST_OK"`.

---

## 3. End-to-End Verification Summary (`4× GA100 80G`, 2026-12-16 EST)

| Gate | Scope | Result | Notes |
| :--- | :--- | :---: | :--- |
| **M0** | Patch apply + `check_dropin_sync.py` + `verify_env.py` (CPU & GPU 0) | **PASS** | `77` drop-ins `0 diff, 0 missing`; `ALL_VERIFY_ENV_CHECKS_PASSED` |
| **M1** | Static guards, top-k source reuse, unit core | **PASS** | `82 passed in 2.76s` inside clean `deepinfer-sm80:v0.2-dev` image |
| **M2.1** | `dsv4_moe` + `dsv41_dense_mxfp8` (GPUs 0–1) | **PASS** | `128 passed, 1 deselected in 17.86s` (`cos=0.999987`, 0 leak) |
| **M2.2** | `dsv41_r2` + `dsv41_engram_cpu` (GPUs 0–1) | **PASS** | `100 passed in 46.37s` |
| **M2.3** | Sparse MLA, Indexer, SWA, mHC (`test_h1` vs stock `mhc.py`), Vision | **PASS** | `59 passed, 1 deselected in 55.24s` |
| **M3.1–3.2** | `test_tp4_collectives_parity.py` & `test_all_reduce.py` (`auto`, `pcie_node`, `nccl`) | **PASS** | `3 passed (54.68s)`; unit `auto`/`pcie_node` passed, `nccl` skipped as expected |
| **M3.3** | `test_tp4_full_expert_dispatch` (4 GPUs) | **PASS** | `1 passed in 8.74s` on all 4 ranks |
| **M3.4** | `test_i4_tp4` + `check_vision_tp4` (4 GPUs) | **PASS** | `1 passed in 15.92s–16.10s` on all 4 ranks |
| **M4** | KV isolation, `<=6` tok & `128`-blk suffixes, 32-req abort storm, DSpark metrics | **PASS** | Passed under both `--topo auto` and `--topo pcie_node` (`0` bleed, `0` crashes) |
| **M5** | `16K`–`478K` needle/verbatim copy (`35.35s` @ `478,031` tok), 16/17-image MM, tools/JSON/DSpark | **PASS** | `ALL_M5_FEATURE_TESTS_PASSED` + `480K_50pct: PASS` |
| **M6** | Pure `TP=4` decode (`prose`/`code`, `C=1..16`) + `16K`/`64K` cold prefill | **PASS** | See [`docs/BENCHMARKS.md`](BENCHMARKS.md); `auto` / `pcie_node` up to `+12.5%` decode vs `nccl`; `nccl` hit `M=3072` OOM on 16K prefill (fixed in `run_tp4_dev.sh`) |
| **Safety** | Co-located services (GPUs `4–7`) non-interference | **PASS** | `0` restarts, `0` degradation; GPUs `0–3` restored to `0 MiB` |
