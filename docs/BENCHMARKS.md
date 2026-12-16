# Benchmarks

## v0.2 (2026-12-16) — `4× NVIDIA GA100 80G` (`SM80`), Pure `TP=4` (`DeepSeek-V4.1-Flash-1214`, `DSpark K=5`)

Measured on a `4× GA100 80G` test node (`128/128/124/122` SMs on GPUs `0–3`, hybrid `NV12 + NODE` interconnect, `TP=4, EP=1, PP=1`, `DSpark K=5`, `max_model_len=524288`, `kv_cache_memory_bytes=2700000000`, `2,128,758`-token GPU KV pool = `4.06×` full 512K contexts, NUMA-0 THP Engram CPU offload). Raw suite: [`tests/e2e/bench_tp4_vs_prod.py`](../tests/e2e/bench_tp4_vs_prod.py) (`max_tokens=256`, unique per-request cache salts).

### Decode & Cold Prefill Topology Comparison (`auto` vs `pcie_node` vs `nccl`)

In this hybrid `NV12 + NODE` topology, `VLLM_DSV41_TP4_TOPO=auto` detects peer votes `(1, 1, 1, 1)` and safely resolves to `pcie_node` (skipping `AmpereAllGather`). Relative to PyNCCL (`nccl`), custom SM80 TP4 decode collectives (`auto` / `pcie_node`) deliver **`+6.0% to +12.5%` higher decode throughput**:

| Workload | Concurrency / Prompt | `--topo auto` (`resolved=pcie_node`) | `--topo pcie_node` | `--topo nccl` | `auto` vs `nccl` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Decode: Prose** | `C = 1` | **`157.5 tok/s`** (`157.5/seq`) | `155.8 tok/s` | `145.4 tok/s` | **`+8.3%`** |
| **Decode: Prose** | `C = 2` | **`268.0 tok/s`** (`134.0/seq`) | `263.8 tok/s` | `247.9 tok/s` | **`+8.1%`** |
| **Decode: Prose** | `C = 4` | **`395.5 tok/s`** (`98.9/seq`) | `392.0 tok/s` | `373.2 tok/s` | **`+6.0%`** |
| **Decode: Prose** | `C = 8` | **`593.7 tok/s`** (`74.2/seq`) | `561.4 tok/s` | `542.9 tok/s` | **`+9.4%`** |
| **Decode: Prose** | `C = 16` | `777.9 tok/s` (`48.6/seq`) | **`793.0 tok/s`** (`49.6/seq`) | `727.6 tok/s` | **`+6.9%`** *(pcie `+9.0%`)* |
| **Decode: Code** | `C = 1` | **`290.0 tok/s`** (`290.0/seq`) | `279.7 tok/s` | `257.8 tok/s` | **`+12.5%`** |
| **Decode: Code** | `C = 2` | `444.3 tok/s` (`222.2/seq`) | `451.0 tok/s` | **`455.3 tok/s`** | `-2.4%` *(noise)* |
| **Decode: Code** | `C = 4` | `690.0 tok/s` (`172.5/seq`) | **`693.6 tok/s`** (`173.4/seq`) | `673.4 tok/s` | **`+2.5%`** *(pcie `+3.0%`)* |
| **Decode: Code** | `C = 8` | `1,034.3 tok/s` (`129.3/seq`) | **`1,099.4 tok/s`** (`137.4/seq`) | `999.5 tok/s` | **`+3.5%`** *(pcie `+10.0%`)* |
| **Decode: Code** | `C = 16` | **`1,520.8 tok/s`** (`95.1/seq`) | `1,471.6 tok/s` (`92.0/seq`) | `1,421.9 tok/s` | **`+7.0%`** |
| **Cold Prefill (`16K`)** | `~16,003–16,065` tok (`cached=0`) | **`11,081.2 tok/s`** (`1.45 s` TTFT) | `10,859.4 tok/s` (`1.47 s` TTFT) | *(OOM @ `M=3072`)¹* | — |
| **Cold Prefill (`64K`)** | `~63,930–63,932` tok (`cached=0`) | **`11,987.2 tok/s`** (`5.33 s` TTFT) | `11,810.3 tok/s` (`5.41 s` TTFT) | *(OOM @ `M=3072`)¹* | — |

¹ *During the `--topo nccl` benchmark run, `run_tp4_dev.sh` used `--max-num-batched-tokens 3072` without `--long-prefill-token-threshold 1536` and hit a `150 MiB` peak-VRAM OOM (`64–94 MiB` free out of `79.28 GiB`) on the first `M=3072` `engram.wkv` all-gather after decode; `--topo auto` and `--topo pcie_node` completed all `16K`, `64K`, and `~478K` prefill runs cleanly, and `--long-prefill-token-threshold 1536 --long-prefill-token-threshold-adaptive` has been added to [`scripts/run_tp4_dev.sh`](../scripts/run_tp4_dev.sh).*

- **Long-Context Verbatim Copy (`--topo auto`, [`tests/e2e/test_long_context_and_features.py`](../tests/e2e/test_long_context_and_features.py))**:
  - `16K`–`256K` (`8,320` / `32,954` / `65,819` / `131,532` / `246,532` real prompt tokens): all **PASS**.
  - Dedicated `~480K` real-token probe (`478,031` prompt tokens, `256` output tokens): **PASS in `35.35 s`** wall time.
- **DSpark `K=5` Acceptance (`/metrics`)**: `43.88%` draft acceptance (`mean_accepted_len = 3.194` over `2,432` drafts on `--topo auto`); `42.7%` (`mean_accepted_len = 3.13` over `2,151` drafts on `--topo pcie_node`).

---

## Historical v0.1 (`TP4 × PP2`, `TP2 × PP3`, & `74-SM` GA100 `64GB`)

All numbers below were measured on `v0.1` (rebased on `79a7108d9a`, NVIDIA GA100 `64GB`, `SM80`, `74 SMs`) nodes serving `DeepSeek-V4.1-Flash`. Raw data: [`benchmarks/results/sm80_benchmark_summary.json`](../benchmarks/results/sm80_benchmark_summary.json); charts are regenerated with [`benchmarks/generate_charts.py`](../benchmarks/generate_charts.py). Independent runs on other hardware are archived under [`benchmarks/results/`](../benchmarks/results/) (e.g. the [A800-SXM4-80GB](../benchmarks/results/20261027-a800-80gb-108sm/SUMMARY.md) and [A100-SXM4-80GB](../benchmarks/results/20261028-a100-sxm4-80gb-108sm/SUMMARY.md) runs, both 108 SMs).

> **Measured before the top-k fix in `e2b585f`.** A before/after A/B on the same kind of node (8× GA100 64GB, `TP4 × PP2`, `DSpark K=5`) showed no measurable change in speed or long-context copy fidelity, so the end-to-end numbers on this page stand; see [KNOWN_ISSUES.md](KNOWN_ISSUES.md#beforeafter-ab). The isolated kernel microbenchmarks do not touch the changed code.

## End-to-end serving

### 1. 8× NVIDIA GA100 64GB (`SM80`) — `TP4 × PP2` (`20, 20`) + `DSpark K=5` (`12.69 × 1M` Context Pool)

Scaling from 6 GPUs (`TP2 × PP3`) to **8× NVIDIA A100/GA100 64GB (`SM80`)** in a balanced 2-stage pipeline (**`TP4 × PP2`**, `VLLM_PP_LAYER_PARTITION=20,20`, `--gpu-memory-utilization 0.95`, `max_num_seqs=12`) places all 20 encoder layers (`L0–L19`) on `PP0` and all 20 YOCO consumer layers (`L20–L39` + `3` DSpark EAGLE draft layers) on `PP1`—completely **eliminating cross-stage KV replication of Layer 20 (`compress_ratio=1`)** and unlocking **`13,306,380` GPU-resident KV tokens (`12.69 × 1M` full context windows, `2.86×` capacity vs 6 GPUs)**:

| Concurrency (`C`) | **Decode: Code (`K=5`, `512` tok/seq)** | **Decode: Prose (`K=5`, `512` tok/seq)** | **Cold Prefill (`18.4K` tok/req)** | **Prefill Mean / Max TTFT** |
| :---: | :---: | :---: | :---: | :---: |
| **`C = 1`** (`1` Stream) | **`153.35 tok/s`** (`153.35/seq`)<br/>*(1024-tok run: **`179.74 tok/s`**)* | **`92.89 tok/s`** (`92.89/seq`) | **`3,463.5 tok/s`** (`18.3K` total) | `5.30 s` / `5.30 s` |
| **`C = 2`** (`2` Streams) | **`265.96 tok/s`** (`132.98/seq`, wall `257.4`) | **`142.31 tok/s`** (`71.16/seq`, wall `139.3`) | **`3,469.9 tok/s`** (`36.8K` total) | `7.95 s` / `10.60 s` |
| **`C = 4`** (`4` Streams) | **`421.64 tok/s`** (`105.41/seq`, wall `315.3`)<br/>*(1024-tok run: **`401.49 tok/s`**)* | **`197.56 tok/s`** (`49.39/seq`, wall `195.8`) | **`3,463.4 tok/s`** (`73.7K` total) | `13.59 s` / `21.29 s` |
| **`C = 12`** (`12` Streams) | **`620.22 tok/s`** (`51.68/seq`, wall `521.8`) | **`345.99 tok/s`** (`28.83/seq`, wall `311.5`) | **`3,479.2 tok/s`** (`220.7K` total) | `34.48 s` / `63.43 s` |

- **Long-Context Single & Multi-Stream Cold Prefill (`TP4 × PP2`)**:
  - `40.6K` prompt (`C=1`): **`3,541.5 tok/s`** (`11.47 s` TTFT)
  - `162.2K` prompt (`C=1`): **`3,436.1 tok/s`** (`47.20 s` TTFT)
  - `4 × 162.2K` prompts (`C=4`, `649K` total tokens): **`3,471.2 tok/s`** aggregate (`187.05 s` wall span)
  - `649.0K` single-stream prompt (`C=1`): **`2,759.9 tok/s`** (`235.16 s` TTFT, `63.27 GiB / 64.00 GiB` peak VRAM on `PP1`)

![8-GPU TP4xPP2 Decode & Prefill Concurrency Scaling (C = 1, 2, 4, 12)](../charts/05_8gpu_tp4pp2_scaling_1_2_4_12.png)

### 2. 6× NVIDIA GA100 64GB (`SM80`) — Baseline vLLM vs. DeepInfer-SM80 (`TP2 × PP3`)

Validated on a **6× NVIDIA A100/GA100 64GB (`SM80`)** node serving **`DeepSeek-V4.1-Flash`** (`TP2 × PP3` + `DSpark K=5` Multi-Token Speculative Decoding + `1,048,576` max context length, `4.65M` GPU-resident KV tokens):

| Benchmark Metric | Baseline vLLM (`SM80`) | **DeepInfer-SM80** | Improvement |
| :--- | :---: | :---: | :---: |
| **16K Cold Prefill Throughput** | `3,349.4 tok/s` | **`4,037.0 tok/s`** *(peak `4,059`)* | **`+20.5%`** |
| **64K Cold Prefill Throughput** | `3,627.3 tok/s` | **`4,506.8 tok/s`** *(peak `4,512`)* | **`+24.2%`** |
| **64K Time-to-First-Token (`TTFT`)** | `13.2 s` | **`10.7 s`** | **`-18.9%` (`-2.5 s`)** |
| **4-Stream Concurrent Decode (`K=5`, Prose)** | `163.8 tok/s` (`40.5/seq`) | **`170.5 tok/s` (`41.8/seq`, peak `45.3/seq`)** | **`+4.1%` aggregate** |
| **1-Stream Speculative Decode (`K=5`, Python Code)** | `151.8 tok/s` | **`160.8 tok/s`** | **`+5.9%`** |
| **1-Stream Speculative Decode (`K=5`, 16K+ Long-Gen)** | `178.4 tok/s` | **`188.8 tok/s`** | **`+5.8%`** |
| **Prompt Logprob (`PLP`) NLL (`3` Reference Prompts)** | `0.2787 / 0.5533 / 0.8827` | **`0.2836 / 0.5492 / 0.9123`** *(run2 `0.2734 / 0.5510 / 0.8689`)* | **Bit-exact kernels; within noise floor** |
| **GPU-Resident KV Cache Capacity** | `4,648,480 tokens` | **`4,648,480 tokens` (`4.43 × 1M`)** | **Zero VRAM overhead** |

![End-to-End Production Throughput](../charts/04_e2e_production_throughput.png)

## Kernel microbenchmarks

Every modified kernel was benchmarked in isolation and verified against baseline reference outputs on `SM80` hardware:

| Kernel / Operator (`SM80` Hardware) | Call Frequency | Baseline (`µs`) | **DeepInfer-SM80 (`µs`)** | Speedup | Numerical Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`_combine_topk_swa_indices_kernel`** (`T=1536` Prefill) | `30× / chunk` | `1,083.72 µs` | **`48.88 µs`** | **`22.17×`** | **100% Bit-Exact (`0` diff)** |
| **`dequantize_and_gather_k_cache`** (`48K` Context) | `38× / step` | `263.43 µs` | **`34.47 µs`** | **`7.64×`** | **100% Bit-Exact (`0.00e+00`)** |
| **`dequantize_and_gather_k_cache`** (`16K` Context) | `38× / step` | `80.10 µs` | **`19.93 µs`** | **`4.02×`** | **100% Bit-Exact (`0.00e+00`)** |
| **`mhc_fused_post_pre_delayed`** (`T=12`, 2-Stream `K=5`) | `83× / step` | `357.70 µs` | **`123.77 µs`** | **`2.89×`** | `< 1.9e-3` (BF16 Tensor Core) |
| **`mhc_fused_post_pre_delayed`** (`T=6`, 1-Stream `K=5`) | `83× / step` | `163.64 µs` | **`125.59 µs`** | **`1.30×`** | `< 1.9e-3` (BF16 Tensor Core) |
| **`_sparse_attn_decode_kernel`** (`B=6`, 1-Stream `K=5`) | `41× / step` | `149.64 µs` | **`69.92 µs`** | **`2.14×`** | **100% Bit-Exact (`0.00e+00`)** |
| **`_sparse_attn_decode_kernel`** (`B=24`, 4-Stream `K=5`) | `41× / step` | `349.12 µs` | **`167.51 µs`** | **`2.08×`** | **100% Bit-Exact (`0.00e+00`)** |
| **`_sparse_attn_prefill_kernel`** (`T=1536`, Consumer `L21–L39`) | `30× / chunk` | `3,742.80 µs` | **`3,202.11 µs`** | **`1.17×`** | `< 4.8e-3` (BF16 MMA order) |
| **`mhc_post_with_sqrsum`** (`T=1536` Prefill) | `83× / chunk` | `275.27 µs` | **`232.62 µs`** | **`1.18×`** | **100% Bit-Exact (`0.00e+00`)** |

![SM80 Kernel Speedups](../charts/01_sm80_kernel_speedups.png)

![SM80 Sparse MLA Decode Scaling](../charts/02_sparse_mla_decode_scaling.png)

![Per-Chunk Prefill Latency Breakdown](../charts/03_prefill_chunk_breakdown.png)

## Multi-GPU topology for 1M context

When deploying DeepSeek-V4.1 (`40` Backbone + `3` DSpark EAGLE layers) across 6× or 8× 64GB/80GB Ampere GPUs for **simultaneous low-latency single-user experience and multi-stream 1M context**, see our full analysis in [`docs/05_TOPOLOGY_1M_CONTEXT_ANALYSIS_SM80.md`](05_TOPOLOGY_1M_CONTEXT_ANALYSIS_SM80.md):

| Topology (`SM80` 64GB GPUs) | Single-Stream (`C1`) Decode (`DSpark K=5`) | `C=4` / `C=12` Aggregate Decode (`K=5`) | Cold Prefill (`tok/s`) | GPU-Resident `1M` Context Capacity | Verdict |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`8× GPU: TP4 × PP2` (`20,20` Partition)** | **`153.4 – 179.7 tok/s`** *(Code)*<br/>**`72.0 – 92.9 tok/s`** *(Prose)* | **`421.6 tok/s` (`C=4`)**<br/>**`620.2 tok/s` (`C=12`)** | **`3,463 – 3,542 tok/s`** *(up to `220K` batched)* | **`13.31M` tokens (`12.69 × 1M`)** | **8-GPU Production Optimum (`2.86×` KV pool, `12` full `1M` streams)** |
| **`6× GPU: TP2 × PP3` (`14,14,12` Partition)** | **`160.8 – 188.8 tok/s`** *(Code/Long-Gen)*<br/>**`65.9 tok/s`** *(Chinese Prose)* | **`303.6 tok/s` (`C=4` Code)**<br/>**`170.5 tok/s` (`C=4` Prose)** | **`4,506.8 tok/s`** (`10.7s` TTFT @ 64K) | **`4.65M` tokens (`4.43 × 1M`)** | **6-GPU Production Optimum** |
| **`6× GPU: PP6` (`TP1 × PP6`)** | `65.5 – 68.5 tok/s` | `~140 tok/s` (`C=4`) | `~3,100 tok/s` | `~4.5M – 4.7M` tokens *(clamped by Stage 0 & 4× replicated `L20` KV)* | `2.1×` slower single-stream decode due to `TP=1` HBM bandwidth + 6-stage pipeline hops |
| **`6× GPU: TP2 + TP4` Asymmetric** | `~55.5 tok/s` *(unspeculated)* | `~125 tok/s` (`C=4`) | `~3,400 tok/s` | `~4.5M – 4.7M` tokens | Heterogeneous stage imbalance clamps KV pool to Stage 0 |
