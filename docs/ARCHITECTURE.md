# Architecture & Engineering Overview (`v0.2`)

How **DeepInfer-SM80 v0.2** targets **`4× 80G` NVIDIA Ampere (`SM80` / `SM86`, Pure `TP=4, EP=1, PP=1`)** on upstream [`vllm@87d2ad0e7e80d84105cc927efe0e1af77fd1c70c`](https://github.com/vllm-project/vllm/commit/87d2ad0e7e80d84105cc927efe0e1af77fd1c70c) while eliminating unverified experimental hacks. Measured numbers are in [BENCHMARKS.md](BENCHMARKS.md); the v0.2 inclusion & audit report is in [AUDIT-REPORT-v0.2.md](AUDIT-REPORT-v0.2.md).

## 1. Execution Stack (`Tiers 0–2` on `vllm@87d2ad0e7`)

```mermaid
flowchart TD
    A["OpenAI API + DeepSeek-V4.1 Parsers<br/>(Zanooda 0007 Tool Parser + Top-Level thinking Switch)"] --> B["V1 AsyncScheduler & Grammar Spec Decode<br/>(61145df9 Abort Race Fix + 2400a1e num_acceptable_drafts)"]
    B --> C["dsv41_opt_profile (tp4) + Vision CPU Offload"]
    C --> D["Specialized Ampere Decode & Prefill"]
    D --> D1["4 Custom Native Extensions (SM80/SM86)<br/>dsv4_moe · dsv41_dense_mxfp8 · dsv41_r2 · dsv41_engram_cpu"]
    D --> D2["Stock vLLM _C SWA Ops + Sparse MLA<br/>ampere/{attention,indexer,topk,mhc} · flashmla_sparse · sparse_swa"]
    D --> D3["TP4 Decode Collectives (ampere/all_reduce.py)<br/>Safety Gate: auto/pcie_node skips AmpereAllGather on PCIe/hybrid"]
```

### Core Subsystems

1. **Four Dedicated Native SM80/SM86 Extensions (`native/`, built by `scripts/build_native.sh`)**:
   - [`native/dsv4_moe/`](../native/dsv4_moe) (`_dsv4_moe_C.abi3.so`): Ampere MXFP4 `w13`/`w2` decode kernels, `dec2_bm16`, `moe_split_align`, and `moe_prefill` (with upstream `acbd828` leak guard).
   - [`native/dsv41_dense_mxfp8/`](../native/dsv41_dense_mxfp8) (`_dsv41_dense_mxfp8.so`): `1×-HBM` decode GEMV / Split-K dense projections + fused `wq_b+idx` projection.
   - [`native/dsv41_r2/`](../native/dsv41_r2) (`_dsv41_r2_C.abi3.so`): `fused_gate_topk_align`, `dsv4_topk_v2`, `woa_mxfp8_splitk`, and `dequant_marlin_mxfp8`.
   - [`native/dsv41_engram_cpu/`](../native/dsv41_engram_cpu) (`models/deepseek_v41/common/_dsv41_engram_cpu.so`): AVX2/FMA `264 B` packed host THP NUMA gather (`engram_cpu_gather_bf16`, `engram_cpu_gather_fp8`) without SSD/DMA complexity.
2. **Stock `_C` SWA Ops & Ampere Sparse MLA / Indexer / mHC**:
   - Uses stock upstream `torch.ops._C.fused_deepseek_v4_*` kernels directly from `_C_stable_libtorch.abi3.so` (custom `dsv41_swa` and `dsv41_indexer` native extensions remain omitted).
   - Integrates `ampere/attention.py`, `ampere/indexer.py`, `dsv41_thin_woa.py`, `ampere/mhc.py` (`>256` row support), and `VLLM_DSV41_OFFLOAD_VISION_EMBED=1` (`deepseek_v4/common/vision.py`).
   - Preserves strict per-layer index source isolation across YOCO consumer layers (`L21–L39` never share stale memoized indices across `L20/24/28/32/36`), enforced by [`tests/test_topk_source_reuse.py`](../tests/test_topk_source_reuse.py).
3. **TP4 Decode Collectives & Topology Safety Gate (`ampere/all_reduce.py`, `cuda_communicator.py`)**:
   - `VLLM_DSV41_TP4_TOPO` (`auto | pcie_node | nccl`) detects peer P2P / NVLink capability across all 4 GPUs.
   - Pure `NODE` and hybrid `NV12 + NODE` systems (e.g., `votes=(1, 1, 1, 1)`) automatically resolve to `pcie_node`, enabling contention-free custom `pcie_node` decode all-reduce while forcing `supports_ampere_all_gather(topo) == False` so `AmpereAllGather` mailboxes are never allocated on cross-RC PCIe links.
   - `dsv41_opt_profile.py` keeps `VLLM_DSV41_TP4_TOPO` unset by default; production/dev scripts (`scripts/run_tp4_dev.sh`) pass `VLLM_DSV41_TP4_TOPO` explicitly.
4. **Scheduler, Grammar Spec-Decode & API Parsers (`Tier 0`)**:
   - `61145df9` KV abort race fix (`_freed_aborted_kv_loads` bounded FIFO preventing late `finished_sending` crashes/double-frees).
   - `2400a1e` `GrammarOutput.num_acceptable_drafts` speculative padding alignment + native fixed `K=5` DSpark.
   - Zanooda `0007` parser (`vllm/parser/deepseek_v41.py`) & `deepseek_thinking.py` top-level `"thinking": {"type": "enabled" | "disabled"}`.
   - `VLLM_DSV41_EXPANDABLE_AFTER_KV=1` defers PyTorch expandable segments until after KV pool allocation so static KV reservations fit tightly inside `79.28 GiB` cards.

## 2. Repository Layout (`v0.2`)

```text
Deepinfer-SM80/
├── README.md                              # Overview, v0.2 results, quick start
├── NOTICE                                 # Upstream attributions
├── CITATION.cff                           # Release metadata (v0.2.0)
├── CHANGELOG.md                           # Changelog (v0.2.0 & historical v0.1.x)
├── patches/
│   ├── 01-core-profile-and-safety.patch   # Opt profile, abort fix, grammar fix, parser, thinking toggle
│   ├── 02-sm80-moe-and-dense-mxfp8.patch  # dsv4_moe & dsv41_dense_mxfp8 integrations
│   ├── 03-sm80-r2-and-engram-cpu.patch    # dsv41_r2 & dsv41_engram_cpu integrations
│   ├── 04-sm80-attention-indexer-swa-mhc.patch # Sparse MLA, indexer, mHC, vision CPU offload
│   ├── 05-sm80-tp4-collectives.patch      # TP4 collectives + topology safety gate
│   └── 06-vllm-upstream-tests.patch       # Upstream unit tests (scheduler, grammar, all_reduce)
├── vllm_sm80_deepinfer/                   # 77 drop-in files matching patched vllm@87d2ad0e7 byte-for-byte
├── native/
│   ├── dsv4_moe/                          # _dsv4_moe_C.abi3.so CUDA extension
│   ├── dsv41_dense_mxfp8/                 # _dsv41_dense_mxfp8.so CUDA extension
│   ├── dsv41_r2/                          # _dsv41_r2_C.abi3.so CUDA extension
│   └── dsv41_engram_cpu/                  # _dsv41_engram_cpu.so C++/OpenMP extension
├── scripts/
│   ├── apply_patches.sh                   # Validates vllm@87d2ad0e7, applies patches/01..06
│   ├── build_native.sh                    # Compiles all 4 native extensions for SM80/SM86
│   ├── check_dropin_sync.py               # Byte-compares vllm_sm80_deepinfer/ vs target vLLM tree
│   ├── verify_env.py                      # Verifies 4 native .so libs, 4 stock _C SWA ops, & blocked modules
│   └── run_tp4_dev.sh                     # Isolated 4×80G NUMA-0 Pure TP4 dev runner
├── docker/
│   └── Dockerfile.sm80                    # Clean image build from vllm/vllm-openai:nightly-87d2ad0e7
├── .github/workflows/
│   ├── patch-stack.yml                    # GPU-free CI: 6-patch apply + 77-file drop-in sync
│   └── tests.yml                          # GPU-free CI: CPU pytest for guards, top-k & unit core
├── tests/
│   ├── test_static_guards.py              # Blacklist, dropped low-ROI & supply-chain scans (M0)
│   ├── test_topk_source_reuse.py          # Per-layer top-k index source isolation (M1.1)
│   ├── test_unit_core.py                  # Profile, abort race, grammar, parser core unit tests (M1)
│   ├── v1/ & models/                      # Upstream unit tests integrated by patch 06
│   ├── gpu/                               # M2 & M3 multi-GPU CUDA kernel/collective parity suites
│   └── e2e/                               # M4–M6 live server isolation, 480K copy, & benchmark suites
└── docs/
    ├── AUDIT-REPORT-v0.2.md               # Decision matrix, audit sign-offs & real-HW bug fixes
    ├── TEST-MATRIX-v0.2.md                # Full M0–M6 verification specification
    ├── BENCHMARKS.md                      # v0.2 Pure TP4 & historical v0.1 numbers
    ├── KNOWN_ISSUES.md                    # Operational notes & fixed issues
    └── REPRODUCTION.md                    # Step-by-step build, verification & serving guide
```

*(Note: Long-form v0.1 architectural notes for 6- and 8-GPU pipeline topologies remain in `docs/01_*.md`–`docs/05_*.md` for historical reference.)*
