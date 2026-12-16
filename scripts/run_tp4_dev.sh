#!/usr/bin/env bash
# Launch or manage isolated DeepInfer-SM80 v0.2 dev container on 4x80G Ampere node GPUs 0-3 (CPU 0, NUMA 0).
#
# Pins container strictly to GPUs 0-3 (CPU 0, NUMA 0, 127.0.0.1:8010) to avoid interfering with GPUs 4-7.
#
# Usage:
#   scripts/run_tp4_dev.sh start [--topo auto|pcie_node|nccl] [--image deepinfer-sm80:v0.2-dev] [--model /path/to/DeepSeek-V4.1-Flash-1214] [--cache-dir /tmp/deepinfer-v02-cache]
#   scripts/run_tp4_dev.sh stop
#   scripts/run_tp4_dev.sh status
#   scripts/run_tp4_dev.sh logs [-f]
set -euo pipefail

CONTAINER_NAME="deepinfer-sm80-dev"
IMAGE="deepinfer-sm80:v0.2-dev"
MODEL="${MODEL:-/path/to/DeepSeek-V4.1-Flash-1214}"
CACHE_DIR="${CACHE_DIR:-/tmp/deepinfer-v02-cache}"
PORT="8010"
TOPO_MODE="auto"
SPEC_CONFIG='{"method":"dspark","num_speculative_tokens":5}'

CMD="${1:-status}"
[ $# -gt 0 ] && shift || true

while [ $# -gt 0 ]; do
  case "$1" in
    --topo)      TOPO_MODE="${2:?--topo needs value}"; shift 2 ;;
    --image)     IMAGE="${2:?--image needs value}"; shift 2 ;;
    --model)     MODEL="${2:?--model needs value}"; shift 2 ;;
    --cache-dir) CACHE_DIR="${2:?--cache-dir needs path}"; shift 2 ;;
    --port)      PORT="${2:?--port needs integer}"; shift 2 ;;
    --no-spec)   SPEC_CONFIG=""; shift ;;
    *) break ;;
  esac
done

case "$CMD" in
  stop)
    docker stop -t 30 "$CONTAINER_NAME" 2>/dev/null || true
    docker rm -f "$CONTAINER_NAME" 2>/dev/null || true
    exit 0
    ;;
  status)
    docker ps -a --filter "name=^/${CONTAINER_NAME}$" --format "table {{.Names}}\t{{.Image}}\t{{.Status}}\t{{.Ports}}"
    numactl --hardware | grep -E "node 0 (size|free)|node 1 (size|free)" || true
    exit 0
    ;;
  logs)
    exec docker logs "$@" "$CONTAINER_NAME"
    ;;
  start)
    ;;
  *)
    echo "Unknown command: $CMD" >&2
    exit 64
    ;;
esac

# Safety pre-flight checks on 4x80G node before allocating CPU 0 / GPUs 0-3
FREE_NODE0_MB=$(numactl --hardware | awk '/node 0 free:/ {print $4}')
echo "==> NUMA node 0 free: ${FREE_NODE0_MB:-unknown} MB"
if [ -n "${FREE_NODE0_MB:-}" ] && [ "$FREE_NODE0_MB" -lt 163840 ]; then
  echo "ERROR: NUMA node 0 has less than 160 GiB free (${FREE_NODE0_MB} MB); aborting!" >&2
  exit 1
fi

GPU03_USED=$(nvidia-smi --id=0,1,2,3 --query-gpu=memory.used --format=csv,noheader,nounits | awk '{s+=$1} END {print s+0}')
echo "==> GPUs 0-3 memory used: ${GPU03_USED} MiB"
if [ "$GPU03_USED" -gt 1024 ]; then
  echo "ERROR: GPUs 0-3 already have ${GPU03_USED} MiB allocated; aborting!" >&2
  exit 1
fi

mkdir -p "$CACHE_DIR"/{tmp,vllm,triton,torchinductor}
docker rm -f "$CONTAINER_NAME" 2>/dev/null || true

EXTRA_SPEC=()
if [ -n "$SPEC_CONFIG" ]; then
  EXTRA_SPEC=(--speculative-config "$SPEC_CONFIG")
fi

TOPO_ENV=(-e "VLLM_DSV41_TP4_TOPO=${TOPO_MODE}")

echo "==> Starting $CONTAINER_NAME on GPUs 0-3 (CPU 0, NUMA 0, 127.0.0.1:${PORT}, TOPO=${TOPO_MODE})"
docker run -d --name "$CONTAINER_NAME" --restart no --init \
  --gpus '"device=0,1,2,3"' \
  --cpuset-cpus=0-55,112-167 \
  --cpuset-mems=0,1 \
  --ipc=private --shm-size=16g \
  --memory=218g --memory-swap=228g --stop-timeout 60 \
  --ulimit memlock=-1:-1 --ulimit nofile=1048576:1048576 \
  --publish "127.0.0.1:${PORT}:8000" \
  --mount "type=bind,src=${MODEL},dst=/model,readonly" \
  --mount "type=bind,src=${CACHE_DIR},dst=/cache" \
  -e CUDA_DEVICE_ORDER=PCI_BUS_ID \
  -e VLLM_DSV41_OPT_PROFILE=tp4 \
  "${TOPO_ENV[@]}" \
  -e VLLM_DSV41_ENGRAM_NUMA_INTERLEAVE=0 -e VLLM_DSV41_ENGRAM_NUMA_BIND=1 -e VLLM_DSV41_ENGRAM_NUMA_STRICT=0 \
  -e VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=64 -e VLLM_DSV4_MXFP4_DECODE_MAX_TOKENS=192 \
  -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False \
  -e NCCL_P2P_LEVEL=SYS -e NCCL_IB_DISABLE=1 \
  -e VLLM_WORKER_MULTIPROC_METHOD=spawn -e OMP_NUM_THREADS=1 \
  -e HF_HUB_OFFLINE=1 -e TRANSFORMERS_OFFLINE=1 -e PYTHONUNBUFFERED=1 \
  -e HOME=/cache -e XDG_CACHE_HOME=/cache -e VLLM_CACHE_ROOT=/cache/vllm \
  -e TRITON_CACHE_DIR=/cache/triton -e TORCHINDUCTOR_CACHE_DIR=/cache/torchinductor -e TMPDIR=/cache/tmp \
  "$IMAGE" /model \
  --served-model-name deepseek-v4.1-flash-1214 --host 0.0.0.0 --port 8000 \
  --trust-remote-code --disable-custom-all-reduce --dtype bfloat16 \
  --tensor-parallel-size 4 --pipeline-parallel-size 1 --decode-context-parallel-size 1 \
  --max-model-len 524288 --max-num-seqs 32 --max-num-batched-tokens 3072 \
  --long-prefill-token-threshold 1536 --long-prefill-token-threshold-adaptive \
  --kv-cache-dtype auto --kv-cache-memory-bytes 2700000000 \
  --enable-prefix-caching --block-size 128 \
  --prefix-cache-retention-interval 1024 \
  --compilation-config '{"cudagraph_mode":"FULL_DECODE_ONLY","max_cudagraph_capture_size":192}' \
  --enable-prompt-tokens-details --sse-keep-alive-interval 15 \
  --per-request-spec-decode-metrics detailed \
  --reasoning-effort-map '{"minimal":"low","medium":"high"}' \
  --engram-config '{"cpu_offload":true,"use_thp":true}' \
  --tokenizer-mode deepseek_v41 --reasoning-parser deepseek_v41 \
  --tool-call-parser deepseek_v41 --enable-auto-tool-choice \
  --mm-encoder-attn-backend TRITON_ATTN --limit-mm-per-prompt '{"image":16}' \
  --override-generation-config '{"temperature":1.0,"top_p":0.95}' \
  "${EXTRA_SPEC[@]}"
