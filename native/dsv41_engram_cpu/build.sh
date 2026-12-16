#!/usr/bin/env bash
# Build _dsv41_engram_cpu.so (OpenMP + AVX2 CPU gather/dequant helper for Engram).
# Usage: bash build.sh [OUT_DIR] [SRC_CPP]
set -euo pipefail
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
OUT="${1:-${HERE}/../../vllm/models/deepseek_v41/common}"
SRC="${2:-${HERE}/../../vllm/models/deepseek_v41/common/engram_cpu_gather.cpp}"
mkdir -p "$OUT"
CXX=${CXX:-g++}
"$CXX" -O3 -std=c++17 -fopenmp -shared -fPIC "$SRC" -o "$OUT/_dsv41_engram_cpu.so"
echo "built $OUT/_dsv41_engram_cpu.so"
