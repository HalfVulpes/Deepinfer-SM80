# DeepInfer-SM80 v0.2 Edge-Case Test Matrix (`4× 80G` Pure `TP=4`)

Every layer of `DeepInfer-SM80 v0.2` must clear the following 7 gates (`M0`–`M6`) before any production cutover or public `HalfVulpes/Deepinfer-SM80` release.

---

## M0: Static Supply-Chain & Blacklist Gate (CI + Pre-Build + Container Image)
| ID | Check | Edge Cases & Invariants | Script / Location |
|---|---|---|---|
| `M0.1` | Blacklist Exclusion | 0 files & 0 active code references to `host_kv_offload`, `quantize.py`, `VLLM_DSV41_HOST_KV_OFFLOAD`, `hisparse_gather_adaptive`, `METADATA_SHARE_PADDED`, `YOCO_PREFILL_TRUNC`, `YOCO_PREFILL_ONLY`, `TOPK_RAGGED_REUSE`, `RELAY_SHADOW_CANDIDATES`, `DECODE_P2P`. | `tests/test_static_guards.py` |
| `M0.2` | Dropped Low-ROI Exclusion | 0 files & 0 imports of `ep_collectives`, `engram_ssd`, `dsv41_pcie_dma`, `pcie_dma_ring`, `dsv41_measured_policy`, `dsv41_fixed_policy`, `markov_symm`, `dspark/markov_argmax`, `DEFER_FINALIZE`. | `tests/test_static_guards.py` |
| `M0.3` | Supply-Chain AST/Regex Scan | 0 credential/secret path reads (`.env`, `.ssh`, `auth.json`, `token.json`), 0 outbound network (`requests`, `urllib`, `socket.connect`), 0 unsafe `eval`/`exec`, 0 hardcoded developer `/home/` paths across `native/` & `vllm_sm80_deepinfer/`. | `tests/test_static_guards.py` |
| `M0.4` | Patch Stack & Drop-In Sync | `apply_patches.sh --dry-run` applies cleanly on `vllm@87d2ad0e7`; `check_dropin_sync.py` reports `0 diff, 0 missing`; `py_compile` passes on 100% of `.py` files. | `scripts/apply_patches.sh`, `scripts/check_dropin_sync.py` |
| `M0.5` | Container Artifact Gate | Inside `deepinfer-sm80:v0.2-dev`: all 4 custom `.so` extensions load cleanly (`_dsv4_moe_C`, `_dsv41_dense_mxfp8`, `_dsv41_r2_C`, `_dsv41_engram_cpu`), stock `torch.ops._C.fused_deepseek_v4_*` SWA ops resolve, and `dsv41_indexer` / `dsv41_swa` native builds remain omitted; base commit label == `87d2ad0e7`. | `docker/Dockerfile.sm80`, `scripts/verify_env.py` |

---

## M1: CPU Unit & Regression Gate (`pytest tests/`)
| ID | Component | Edge Cases & Invariants | Script / Location |
|---|---|---|---|
| `M1.1` | Per-Layer Top-K Index Source Isolation (`v0.1.1` bug class) | Consumer layers `L21–L23` vs `L25–L27` vs `L29–L31` vs `L33–L35` vs `L37–L39` MUST NOT share memoized ragged indices across different index sources (`L20/24/28/32/36`) even when sharing L20 KV cache group. | `tests/test_topk_source_reuse.py` |
| `M1.2` | Optimization Profile (`dsv41_opt_profile.py`) | `auto` activates `tp4` for `DeepseekV41` `-tp 4`; leaves non-DeepSeek (Llama/Qwen) & `-pp 2` untouched; `off` disables overrides; explicit env vars always override defaults; NEVER sets blacklisted toggles. | `tests/test_unit_core.py` |
| `M1.3` | Scheduler KV Abort Race (`61145df9`) | Abort during `WAITING_FOR_REMOTE_KVS` -> `finished_recving` frees blocks & inserts bounded FIFO `_freed_aborted_kv_loads` -> late `finished_sending` ignores cleanly without `AssertionError` or double-free; FIFO evicts cleanly >1024 entries. | `tests/test_unit_core.py` |
| `M1.4` | Structured-Output Spec Alignment (`2400a1e`) | `GrammarOutput.num_acceptable_drafts` with `strip_speculative_padding`; `-1` placeholder wait avoids empty bitmask fail-closed trap; `deferred_step` fetches draft IDs before grammar bitmask. | `tests/test_async_structured_draft_handoff.py`, `tests/test_grammar_invalid_drafts.py` |
| `M1.5` | Zanooda `0007` Tool-Call Parser Recovery | Valid `<｜DSML｜calls>` & all tag variants; truncated/malformed JSON/unclosed tool call rolls back provisional buffer & emits plain text without corrupting state; multi-tool JSON stream chunks; `/think` switch `enabled`/`disabled`. | `tests/test_unit_core.py` |

---

## M2: Single-GPU Kernel Parity & Memory Safety (`4× GA100 80G` GPU 0, `SM80`)
| ID | Kernel / Module | Edge Cases & Invariants | Script / Location |
|---|---|---|---|
| `M2.1` | `dsv4_moe` (MXFP4 `w13`/`w2` decode, `dec2_bm16`, `moe_split_align`, `moe_prefill`) | `M = 0, 1, 2, 3, 5, 6, 7, 8, 9, 15, 16, 17, 32, 64, 128, 192, 193`; `NI=576`; padding `topk_ids=-1`; 0-token experts; extreme UE8M0 scales; 200-call `moe_prefill` CUDA memory growth == `0 B` (`acbd828` leak guard). | `tests/gpu/test_moe_dense_parity.py` |
| `M2.2` | `dsv41_dense_mxfp8` (`1×-HBM` GEMV/Split-K, fused `wq_b+idx`) | TP4 projection shapes at `M = 1, 2, 3, 6, 8, 9, 16, 24, 32, 48, 64, 96, 128, 192`; wide exponent distribution; determinism (`torch.equal`); parity vs Marlin/BF16 ref. | `tests/gpu/test_moe_dense_parity.py` |
| `M2.3` | `dsv41_r2` (`fused_gate_topk_align`, `dsv4_topk_v2`, `woa_mxfp8_splitk`, `dequant_marlin_mxfp8`) | `local_e=384` `EP=1`; tie logits; `bias_vl` precision; padding tokens; `woa_mxfp8_splitk` vs BF16 `M=1..96`; `dequant_marlin_mxfp8` exact parity vs Marlin. | `tests/gpu/test_r2_engram_parity.py` |
| `M2.4` | `dsv41_engram_cpu` + `engram.py` (AVX2/FMA `264 B`, THP/NUMA) | `M = 1, 5, 16, 159, 160, 161, 512` (exact `Local Partial-Dot` boundary at `160`); OpenMP thread determinism; invalid/padding token IDs; graceful NUMA/THP fallback; `0` SSD refs. | `tests/gpu/test_r2_engram_parity.py` |
| `M2.5` | Stock `_C` SWA & Sparse MLA (`v1/attention/backends/mla`, `ampere/indexer.py`, `ampere/attention.py`, `mhc.py`) | `T = 1, 2, 6, 127, 128, 129, 1536, 16384`; forced small chunk `VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=1` seam test; `slot_mapping = -1` canary on KV slot `0` (MUST NOT overwrite slot `0`!); SWA window `W=128` boundary; per-layer index source `L20..36` isolation. | `tests/gpu/test_indexer_swa_parity.py` |

---

## M3: 4-GPU TP4 Collective Parity & Deadlock Torture (`4× GA100 80G` GPUs `0–3`)
| ID | Topology Mode | Edge Cases & Invariants | Script / Location |
|---|---|---|---|
| `M3.1` | Mode A: Native `NV12 + NODE` (`VLLM_DSV41_TP4_TOPO=auto`) | Hybrid `(0<->1, 2<->3 NV12)` + `NODE` cross-RC auto-detected safely (NO cross-RC Lamport hang!); `M = 0 (skip), 1, 2, 3, 5, 6, 7, 8, 15, 16, 31, 32, 64, 96, 192, 1536, 3072`; fused residual `add_in`; FP32 NCCL parity; `500` rapid epochs; CUDA Graph capture (`M=1,6,32,96`) + `100` replays; `15s` deadlock watchdog. | `tests/gpu/test_tp4_collectives_parity.py` |
| `M3.2` | Mode B: Forced Pure `NODE` (`VLLM_DSV41_TP4_TOPO=pcie_node`) | Identical exhaustive matrix simulating production GPUs `4–7`, verifying contention-free `pcie_node` Ring+RecDouble, `sSums` barrier, BF16 ring `add_in`, and `AmpereAllGather` skip in indexer. | `tests/gpu/test_tp4_collectives_parity.py` |
| `M3.3` | Mode C: NCCL Fallback (`VLLM_DSV41_TP4_TOPO=nccl`) | Baseline reference verification & parity anchor. | `tests/gpu/test_tp4_collectives_parity.py` |

---

## M4: End-to-End KV Isolation, Suffix & Scheduler Torture (`127.0.0.1:8010`, GPUs `0–3`)
| ID | Scenario | Edge Cases & Invariants | Script / Location |
|---|---|---|---|
| `M4.1` | 16-User Bilingual Shared-Prefix Interleave | 16 concurrent users share `4K`-tok identical system prefix + distinct CN/EN/JP/Code canaries -> `0` cross-user bleed. | `tests/e2e/test_kv_isolation_torture.py` |
| `M4.2` | Short & Block-Boundary Uncached Suffix Sweep | Shared prefix at `128`, `1024`, `1025`, `1150` tokens followed by `1, 2, 3, 4, 5, 6, 7, 127, 128, 129`-token uncached user suffixes interleaved across users -> `0` bleed (targets `<=6` decode-branch bug & `block_size=128` boundary!). | `tests/e2e/test_kv_isolation_torture.py` |
| `M4.3` | KV Cache Fill + Preemption/Eviction Pressure | Drive KV residency near capacity with long contexts, abort half mid-stream, immediately issue new canaries forcing block reuse across freed physical blocks -> `0` bleed, `0` leaked KV blocks. | `tests/e2e/test_kv_isolation_torture.py` |
| `M4.4` | Mid-Flight Abort / Client Disconnect Storm | 32 concurrent mixed prefill+decode requests; cancel 16 abruptly at random `50–800 ms` delays -> `0` engine crash (`61145df9`), healthy requests unaffected. | `tests/e2e/test_kv_isolation_torture.py` |
| `M4.5` | Degenerate & Unicode Sampling Edge Cases | `max_tokens=1`, empty/whitespace prompt, single-token prompt, multi-byte emoji / CJK surrogate chunks, `stop` sequence at chunk boundary, `temperature=0` vs `1.0`, `logprobs=True`. | `tests/e2e/test_kv_isolation_torture.py` |
| `M4.6` | DSpark Speculative Health | Inspect `/metrics` after suite: DSpark acceptance rate `> 0.40`, `mean_accepted_len > 2.5`, `0` NaN logits errors. | `tests/e2e/test_kv_isolation_torture.py` |

---

## M5: Long Context, YOCO/Indexer, Multimodal & Tool/Schema Gate (`127.0.0.1:8010`)
| ID | Feature | Edge Cases & Invariants | Script / Location |
|---|---|---|---|
| `M5.1` | Long-Context Needle & Verbatim Copy Fidelity | Depth-varied (`10%/50%/90%`) needle + verbatim 64-char alphanumeric code copy at `4K`, `16K`, `64K`, `128K`, `256K` (+ `512K` smoke) -> exact match, `0` misspelling/memory degrade across YOCO `L20–39` & indexers `L20/24/28/32/36`. | `tests/e2e/test_long_context_and_features.py` |
| `M5.2` | Multimodal Image Limit & Interleave | `1`, `4`, `16` (limit!), and `17` (clean 400 rejection, no crash!) images per prompt interleaved across 2 concurrent users -> accurate image color/shape recognition, `0` MM bleed, `0` VRAM OOM. | `tests/e2e/test_long_context_and_features.py` |
| `M5.3` | Tool Calling + Zanooda `0007` + Structured Output | Multi-tool choice, malformed/partial tool call recovery under streaming SSE, `response_format` JSON schema grammar with DSpark active (`2400a1e`), `reasoning_effort` (`low`/`high`), thinking toggle. | `tests/e2e/test_long_context_and_features.py` |
| `M5.4` | Forced `pcie_node` Full Re-Check | Restart `deepinfer-sm80-dev` with `VLLM_DSV41_TP4_TOPO=pcie_node` (simulating production GPUs `4–7`) and re-run `M4` -> 100% pass. | `tests/e2e/test_kv_isolation_torture.py` |

---

## M6: Throughput & Latency Parity Benchmark (`deepinfer-sm80 v0.2` vs `canoziia` on Pure `TP=4`)
| ID | Workload | Invariants & Comparison Targets | Script / Location |
|---|---|---|---|
| `M6.1` | Decode Concurrency Sweep (`prose` & `code`) | `C = 1, 2, 4, 8, 16` decoupled streams (`unique cache_salt`, `max_tokens=256–500`), in both native `auto` and forced `pcie_node` topologies. Target: within `<=20%` of `canoziia` at `C=1..8`. | `tests/e2e/bench_tp4_vs_prod.py` |
| `M6.2` | Cold Prefill Speedup (`16K`, `64K`) | `cached_tokens=0`, unique `cache_salt`. Compare cold `tok/s` and TTFT against `canoziia` (`~10.4K–12.9K tok/s`). | `tests/e2e/bench_tp4_vs_prod.py` |
| `M6.3` | Host RAM & Co-Located Service Non-Interference | Check `free -h`, `numactl --hardware`, host memory guard, and co-located services (GPUs `4–7`) health throughout & after teardown (`0` restarts, baseline RAM restored). | `scripts/run_tp4_dev.sh` |
