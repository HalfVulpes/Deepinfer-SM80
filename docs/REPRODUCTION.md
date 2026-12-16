# Reproducing DeepInfer-SM80 (`v0.2`, `4× 80G` Pure `TP=4`)

This guide reproduces the verified **v0.2** container image, patch stack (`6` patches, `77` drop-in files), `4` native `SM80/SM86` extensions, `M0–M3` kernel/collective suites, and `M4–M6` live serving on `4× 80G` NVIDIA Ampere (`DeepSeek-V4.1-Flash-1214`).

## 0. Requirements

| Item | Verified Baseline |
| :--- | :--- |
| GPUs | `4× 80G` NVIDIA Ampere (`SM80`: A100/GA100/A800; `SM86` also compiled) |
| Base Image / vLLM | `vllm/vllm-openai:nightly-87d2ad0e7` (`vllm@87d2ad0e7e80d84105cc927efe0e1af77fd1c70c`, Python `3.14.10`, PyTorch `2.14.0+cu130`, CUDA `13.2.1`) |
| Architectures | `TORCH_CUDA_ARCH_LIST="8.0 8.6"` |
| Model Checkpoint | `DeepSeek-V4.1-Flash-1214` (`~475 GiB` disk) |
| Host RAM (Engram THP) | `>= 218 GiB` available for `cpu_offload=true, use_thp=true` (`23.60 GiB × 2 layers × 4 ranks ≈ 188.8 GiB` packed THP + workers) |

## 1. Docker Image Build (Recommended)

```bash
docker build \
  --build-arg MAX_JOBS=16 \
  -f docker/Dockerfile.sm80 \
  -t deepinfer-sm80:v0.2-dev .
```

The Dockerfile automatically:
1. Sets `ENV TORCH_CUDA_ARCH_LIST="8.0 8.6"` (overriding the multi-arch `7.5..12.0` `ENV` in upstream `vllm-openai`).
2. Copies all `77` drop-in files into the installed `vllm` package and byte-compiles modified subtrees.
3. Builds all `4` native extensions (`dsv4_moe`, `dsv41_dense_mxfp8`, `dsv41_r2`, `dsv41_engram_cpu`) via `scripts/build_native.sh`.
4. Runs `scripts/check_dropin_sync.py`, `scripts/verify_env.py --allow-no-gpu`, and M1 `pytest` (`82 passed`).

## 2. Source Checkout + Patch Stack Verification (Offline / CI Path)

```bash
git clone https://github.com/vllm-project/vllm.git upstream-vllm
git -C upstream-vllm checkout 87d2ad0e7e80d84105cc927efe0e1af77fd1c70c

bash scripts/apply_patches.sh --vllm-dir upstream-vllm --dry-run
bash scripts/apply_patches.sh --vllm-dir upstream-vllm
python3 scripts/check_dropin_sync.py --vllm-dir upstream-vllm
# Expected: OK: 77 drop-in files matched cleanly (0 diff, 0 missing).
```

To compile the native extensions into that source tree:

```bash
bash scripts/build_native.sh --vllm-dir upstream-vllm/vllm --arch "8.0 8.6" --jobs 16
```

## 3. Running Verification Gates (`M0–M6`)

### M0 & M1 (No GPU or Single GPU `verify_env`)

```bash
# GPU 0 native extension + stock _C SWA verification
docker run --rm --gpus '"device=0"' --entrypoint python3 \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
  deepinfer-sm80:v0.2-dev /opt/deepinfer-sm80/scripts/verify_env.py

# Static blacklist/supply-chain + CPU unit core tests
PYTHONDONTWRITEBYTECODE=1 pytest -q -p no:cacheprovider \
  tests/test_static_guards.py tests/test_topk_source_reuse.py tests/test_unit_core.py
```

### M2 & M3 (1-GPU, 2-GPU & 4-GPU Kernel / Collective Parity)

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
pytest -q tests/gpu/test_moe_dense_parity.py -k "not test_tp4_full_expert_dispatch"
pytest -q tests/gpu/test_r2_engram_parity.py
# Pass VLLM_STOCK_TREE pointing to pristine vllm@87d2ad0e7 checkout to run test_h1 vs stock mhc.py
pytest -q tests/gpu/test_indexer_swa_parity.py -k "not i4_tp4"

# 4-GPU TP4 suites
torchrun --standalone --nproc-per-node=4 -m pytest -q tests/gpu/test_tp4_collectives_parity.py
torchrun --standalone --nproc-per-node=4 -m pytest -q tests/gpu/test_moe_dense_parity.py -k test_tp4_full_expert_dispatch
torchrun --standalone --nproc-per-node=4 -m pytest -q tests/gpu/test_indexer_swa_parity.py -k i4_tp4
```

### M4–M6 (Live Pure `TP=4` Serving on `4× 80G`)

Use [`scripts/run_tp4_dev.sh`](../scripts/run_tp4_dev.sh) (pinning `--cpuset-cpus`, `CUDA_DEVICE_ORDER=PCI_BUS_ID`, `--long-prefill-token-threshold 1536 --long-prefill-token-threshold-adaptive`, and `VLLM_DSV41_TP4_TOPO=auto|pcie_node|nccl`):

```bash
bash scripts/run_tp4_dev.sh start --topo auto --model /path/to/DeepSeek-V4.1-Flash-1214

python3 tests/e2e/test_kv_isolation_torture.py --base-url http://127.0.0.1:8010/v1 --model deepseek-v4.1-flash-1214
python3 tests/e2e/test_long_context_and_features.py --base-url http://127.0.0.1:8010/v1 --model deepseek-v4.1-flash-1214 --include-512k
python3 tests/e2e/bench_tp4_vs_prod.py --base-url http://127.0.0.1:8010/v1 --model deepseek-v4.1-flash-1214

bash scripts/run_tp4_dev.sh stop
```

## 4. Known Pitfalls

1. **Docker `ARG TORCH_CUDA_ARCH_LIST` shadowed by base `ENV`**: Upstream `vllm-openai` exports `ENV TORCH_CUDA_ARCH_LIST="7.5 ... 12.0"`. Override via `ENV` (already handled in `docker/Dockerfile.sm80`).
2. **Container RAM budget for Engram THP (`4× TP4`)**: Packed host Engram consumes `~188.8 GiB` across 4 ranks (`~210 GiB` total container RSS). A `150 GiB` container limit will OOM during weight loading; allow `>= 218 GiB`.
3. **79.28 GiB VRAM headroom during `M=3072` prefill under `--topo nccl`**: Keep `--long-prefill-token-threshold 1536 --long-prefill-token-threshold-adaptive` alongside `VLLM_DSV41_EXPANDABLE_AFTER_KV=1` when pairing `kv_cache_memory_bytes=2700000000` on `79.28 GiB` GPUs.
4. **Always set `torch.cuda.set_device(local_rank)` before importing `vllm.models.deepseek_v41.*`** in custom `torchrun` harnesses to prevent GPU-0 context init before `ncclCommInitRank`.
