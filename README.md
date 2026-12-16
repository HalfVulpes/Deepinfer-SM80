# DeepInfer-SM80

[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![CUDA](https://img.shields.io/badge/CUDA-SM80_%7C_SM86-76B900.svg)](https://developer.nvidia.com/cuda-gpus)
[![Target GPUs](https://img.shields.io/badge/GPUs-A100_%7C_A800_%7C_RTX_3090_%7C_RTX_A6000-success.svg)](#supported-hardware)
[![vLLM](https://img.shields.io/badge/Engine-vLLM_V1-orange.svg)](https://github.com/vllm-project/vllm)

**DeepSeek-V4.1-Flash (`1214`) kernels and 512K–1M engine optimizations for NVIDIA Ampere (`SM80` / `SM86`) on vLLM V1.**

DeepInfer-SM80 v0.2 rebases onto [`vllm@87d2ad0e7e80d84105cc927efe0e1af77fd1c70c`](https://github.com/vllm-project/vllm/commit/87d2ad0e7e80d84105cc927efe0e1af77fd1c70c) (`v0.34.1rc1.dev337+g87d2ad0e7`) and targets **`4× 80G` NVIDIA Ampere (`Pure TP=4, EP=1, PP=1`)** with `DSpark K=5` speculative decoding. It ships as `6` ordered topic patches (`patches/01..06`), `77` matching drop-in modules (`vllm_sm80_deepinfer/`), and `4` native `CUDA` / `C++` extensions (`native/`) compiled cleanly for `SM80/SM86` while strictly excluding unverified downstream hacks.

> **Upgraded in v0.2.0:** Complete audit & hardware-verified integration (`M0–M6` green on `4× GA100 80G`, hybrid `NV12 + NODE`, `DeepSeek-V4.1-Flash-1214`). See [`docs/AUDIT-REPORT-v0.2.md`](docs/AUDIT-REPORT-v0.2.md) and [`docs/TEST-MATRIX-v0.2.md`](docs/TEST-MATRIX-v0.2.md) for the exact inclusion/blacklist matrix and verified bug fixes.

## Results at a glance (`v0.2`, `4× GA100 80G`, Pure `TP=4` + `DSpark K=5`)

Measured on `4× NVIDIA GA100 80G` (`SM80`, hybrid `NV12 + NODE`, `max_model_len=524288`, `2,128,758`-token GPU KV pool, NUMA-0 THP Engram CPU offload). `VLLM_DSV41_TP4_TOPO=auto` safely resolves hybrid `NV12 + NODE` topologies to `pcie_node` and delivers **`+6.0%` to `+12.5%`** decode throughput over PyNCCL (`nccl`); full comparison in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

| Metric (`DeepSeek-V4.1-Flash-1214`, `TP=4`) | `--topo auto` (`pcie_node`) | `--topo nccl` | Change |
| :--- | :---: | :---: | :---: |
| **Decode: Prose (`C = 1`)** | **`157.5 tok/s`** | `145.4 tok/s` | **`+8.3%`** |
| **Decode: Prose (`C = 8` / `C = 16`)** | **`593.7` / `777.9 tok/s`** | `542.9` / `727.6 tok/s` | **`+9.4%` / `+6.9%`** |
| **Decode: Code (`C = 1`)** | **`290.0 tok/s`** | `257.8 tok/s` | **`+12.5%`** |
| **Decode: Code (`C = 8` / `C = 16`)** | **`1,034.3` / `1,520.8 tok/s`** | `999.5` / `1,421.9 tok/s` | **`+3.5%` / `+7.0%`** |
| **16K Cold Prefill (`cached=0`)** | **`11,081.2 tok/s`** (`1.45 s` TTFT) | — | clean completion |
| **64K Cold Prefill (`cached=0`)** | **`11,987.2 tok/s`** (`5.33 s` TTFT) | — | clean completion |
| **Long-Context Verbatim Copy (`478K` tok)** | **`35.35 s` wall** (`478,031` prompt tok) | — | exact needle & verbatim code |

*(Historical `v0.1` results on `6×`/`8×` GA100 64GB `TP2×PP3` / `TP4×PP2` and isolated kernel microbenchmarks are preserved in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).)*

## Quick start (`v0.2`)

The `6`-patch stack targets upstream vLLM commit [`87d2ad0e7e`](https://github.com/vllm-project/vllm/commit/87d2ad0e7e80d84105cc927efe0e1af77fd1c70c) (`vllm/vllm-openai:nightly-87d2ad0e7`).

### Option A: Clean Docker Build (`SM80 / SM86`)

```bash
docker build \
  --build-arg MAX_JOBS=16 \
  -f docker/Dockerfile.sm80 \
  -t deepinfer-sm80:v0.2-dev .

# Verify GPU runtime & all 4 native extensions on card 0
docker run --rm --gpus '"device=0"' --entrypoint python3 \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
  deepinfer-sm80:v0.2-dev /opt/deepinfer-sm80/scripts/verify_env.py
```

### Option B: Patch an Upstream vLLM Source Checkout

```bash
# 1. Check out the exact upstream vLLM base commit
git clone https://github.com/vllm-project/vllm.git && cd vllm
git checkout 87d2ad0e7e80d84105cc927efe0e1af77fd1c70c
cd ..

# 2. Apply all 6 ordered topic patches & verify byte-exact drop-in sync (77 files)
bash Deepinfer-SM80/scripts/apply_patches.sh --vllm-dir vllm
python3 Deepinfer-SM80/scripts/check_dropin_sync.py --vllm-dir vllm

# 3. Build the 4 native Ampere extensions into the target vLLM tree
bash Deepinfer-SM80/scripts/build_native.sh --vllm-dir vllm/vllm --arch "8.0 8.6" --jobs 16

# 4. Run static, CPU unit, and GPU verification checks
python3 Deepinfer-SM80/scripts/verify_env.py
PYTHONDONTWRITEBYTECODE=1 pytest -q tests/test_static_guards.py tests/test_topk_source_reuse.py tests/test_unit_core.py
```

See [docs/REPRODUCTION.md](docs/REPRODUCTION.md) and [`scripts/run_tp4_dev.sh`](scripts/run_tp4_dev.sh) for live serving flags (`VLLM_DSV41_OPT_PROFILE=tp4`, `VLLM_DSV41_TP4_TOPO=auto|pcie_node|nccl`), Engram NUMA THP sizing, and known pitfalls.

## Supported hardware

| Compute capability | GPUs | Notes |
| :---: | :--- | :--- |
| `SM80` | A100 40GB / 80GB, GA100 64GB / 80GB, A800 40GB / 80GB | Primary `4× 80G` Pure `TP=4` target (`164 KB` smem/SM) |
| `SM86` | RTX 3090 / 3090 Ti, RTX A6000, A40, A10 | Supported (`arch 8.6` built in `build_native.sh`) |

## Documentation

| Document | Contents |
| :--- | :--- |
| [AUDIT-REPORT-v0.2.md](docs/AUDIT-REPORT-v0.2.md) | Tier 0–2 inclusion matrix, blacklist enforcement, real-hardware bug fixes, M0–M6 sign-off |
| [TEST-MATRIX-v0.2.md](docs/TEST-MATRIX-v0.2.md) | Edge-case verification matrix (`M0`–`M6`) |
| [KNOWN_ISSUES.md](docs/KNOWN_ISSUES.md) | Operational notes (`v0.2` hybrid NV12/NODE, heterogeneous SM RNG, `nccl` prefill VRAM, `v0.1.1` top-k fix) |
| [CHANGELOG.md](CHANGELOG.md) | Release notes by version (`v0.2.0` & `v0.1.x`) |
| [REPRODUCTION.md](docs/REPRODUCTION.md) | Base commit `87d2ad0e7`, patching, native build, Docker recipe, M0–M6 tests & pitfalls |
| [BENCHMARKS.md](docs/BENCHMARKS.md) | `v0.2` Pure `TP=4` (`auto`/`pcie_node`/`nccl`) & historical `v0.1` scaling/microbenchmark numbers |
| [ARCHITECTURE.md](docs/ARCHITECTURE.md) | `v0.2` pure-TP4 architecture, native extensions, collective safety gate, repository layout |
| [01 YOCO prefill compaction](docs/01_YOCO_PREFILL_COMPACTION_SM80.md) | Historical `v0.1` pillar: Decoder SWA bounded compaction on `TP2 × PP3` |
| [02 DSpark MTP](docs/02_DSPARK_MTP_VARLEN_TOPK_SAMPLING_SM80.md) | Historical `v0.1` pillar: Variable-length verification, confidence head, top-k drafting |
| [03 DeepSelect attention](docs/03_DEEPSELECT_ATTENTION_KV_KERNELS_SM80.md) | Historical `v0.1` pillar: Sparse MLA, indexer and KV compression kernels |
| [04 mHC / Engram / MoE](docs/04_MHC_ENGRAM_MOE_ZOS_SM80.md) | Historical `v0.1` pillar: Lazy mHC fusion, Engram prefetch, Marlin MoE, zero-overhead scheduling |
| [05 Topology & 1M context](docs/05_TOPOLOGY_1M_CONTEXT_ANALYSIS_SM80.md) | Historical `v0.1` pillar: `TP2 × PP3` vs `PP6` vs `TP4 × PP2` capacity and latency analysis |

## Credits

Built on [DeepInfer](https://github.com/deepseek-ai/DeepInfer) (DeepSeek), [vLLM](https://github.com/vllm-project/vllm), [`haosdent/vllm`](https://github.com/haosdent/vllm/tree/dsv4-flash-a100), [TileLang](https://github.com/tile-ai/tilelang), [Triton](https://github.com/triton-lang/triton), [FlashInfer](https://github.com/flashinfer-ai/flashinfer), and [Marlin](https://github.com/IST-DASLab/marlin). Notice files covering upstream attributions are in [NOTICE](NOTICE). To cite this work, use [CITATION.cff](CITATION.cff).

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
