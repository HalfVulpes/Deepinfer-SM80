#!/usr/bin/env bash
# Build all four DeepInfer-SM80 v0.2 native extensions against a target vLLM package directory.
#
# Usage:
#   scripts/build_native.sh --vllm-dir /path/to/vllm_pkg_parent/vllm [--arch "8.0 8.6"] [--jobs 16]
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VLLM_PKG=""
ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.0 8.6}"
JOBS="${MAX_JOBS:-16}"
BUILD_BASE=""

while [ $# -gt 0 ]; do
  case "$1" in
    --vllm-dir)  VLLM_PKG="${2:?--vllm-dir needs a path}"; shift 2 ;;
    --arch)      ARCH_LIST="${2:?--arch needs value}"; shift 2 ;;
    --jobs)      JOBS="${2:?--jobs needs integer}"; shift 2 ;;
    --build-dir) BUILD_BASE="${2:?--build-dir needs path}"; shift 2 ;;
    -h|--help)   sed -n '2,8p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 64 ;;
  esac
done

if [ -z "$VLLM_PKG" ]; then
  VLLM_PKG="$(python3 -c 'import pathlib, vllm; print(pathlib.Path(vllm.__file__).resolve().parent)')"
fi
if [ -d "$VLLM_PKG/vllm" ] && [ -f "$VLLM_PKG/vllm/__init__.py" ]; then
  VLLM_PKG="$VLLM_PKG/vllm"
fi
[ -d "$VLLM_PKG" ] || { echo "error: invalid vLLM package dir: $VLLM_PKG" >&2; exit 2; }

if [ -z "$BUILD_BASE" ]; then
  BUILD_BASE="$(mktemp -d "${TMPDIR:-/tmp}/deepinfer-native-build.XXXXXX")"
  trap 'rm -rf "$BUILD_BASE"' EXIT
else
  mkdir -p "$BUILD_BASE"
fi

export TORCH_CUDA_ARCH_LIST="$ARCH_LIST"
export MAX_JOBS="$JOBS"
export MAX_CONCURRENCY="$JOBS"

echo "==> Building native extensions into $VLLM_PKG"
echo "    TORCH_CUDA_ARCH_LIST=$TORCH_CUDA_ARCH_LIST  MAX_JOBS=$MAX_JOBS"

for ext in dsv4_moe dsv41_dense_mxfp8 dsv41_r2; do
  echo "==> [$ext]"
  bash "$REPO_ROOT/native/$ext/build.sh" "$VLLM_PKG" --build-dir "$BUILD_BASE/$ext"
done

echo "==> [dsv41_engram_cpu]"
ENGRAM_DST="$VLLM_PKG/models/deepseek_v41/common"
ENGRAM_CPP="$ENGRAM_DST/engram_cpu_gather.cpp"
if [ ! -f "$ENGRAM_CPP" ]; then
  ENGRAM_CPP="$REPO_ROOT/vllm_sm80_deepinfer/vllm/models/deepseek_v41/common/engram_cpu_gather.cpp"
fi
bash "$REPO_ROOT/native/dsv41_engram_cpu/build.sh" "$ENGRAM_DST" "$ENGRAM_CPP"

echo "==> All 4 native extensions built successfully."
