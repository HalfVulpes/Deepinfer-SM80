#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Apply the ordered DeepInfer-SM80 v0.2 patch stack to a clean upstream vLLM checkout.
#
# Usage:
#   scripts/apply_patches.sh [--vllm-dir DIR] [--dry-run] [--allow-other-base]
set -euo pipefail

BASE_COMMIT="87d2ad0e7e80d84105cc927efe0e1af77fd1c70c"
BASE_SHORT="87d2ad0e7"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VLLM_DIR="${REPO_ROOT}/vllm"
DRY_RUN=0
ALLOW_OTHER_BASE=0

PATCHES=(
  "01-core-profile-and-safety.patch"
  "02-sm80-moe-and-dense-mxfp8.patch"
  "03-sm80-r2-and-engram-cpu.patch"
  "04-sm80-attention-indexer-swa-mhc.patch"
  "05-sm80-tp4-collectives.patch"
  "06-vllm-upstream-tests.patch"
)

while [ $# -gt 0 ]; do
  case "$1" in
    --vllm-dir)          VLLM_DIR="${2:?--vllm-dir needs a path}"; shift 2 ;;
    --dry-run)           DRY_RUN=1; shift ;;
    --allow-other-base)  ALLOW_OTHER_BASE=1; shift ;;
    -h|--help)           sed -n '2,8p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 64 ;;
  esac
done

[ -d "$VLLM_DIR/vllm" ] || { echo "error: $VLLM_DIR does not look like a vLLM checkout" >&2; exit 2; }

if [ -d "$VLLM_DIR/.git" ] && command -v git >/dev/null 2>&1; then
  HEAD_SHA="$(git -C "$VLLM_DIR" rev-parse HEAD 2>/dev/null || echo unknown)"
  if [ "$HEAD_SHA" != "$BASE_COMMIT" ] && [ "$ALLOW_OTHER_BASE" -ne 1 ]; then
    echo "error: expected vLLM HEAD $BASE_COMMIT ($BASE_SHORT), got $HEAD_SHA (pass --allow-other-base to override)" >&2
    exit 3
  fi
  if [ "$DRY_RUN" -eq 0 ] && [ -n "$(git -C "$VLLM_DIR" status --porcelain)" ] && [ "$ALLOW_OTHER_BASE" -ne 1 ]; then
    echo "error: target vLLM git tree is dirty; clean it or pass --allow-other-base" >&2
    exit 4
  fi
fi

PATCH_PATHS=()
for p in "${PATCHES[@]}"; do
  full="$REPO_ROOT/patches/$p"
  [ -f "$full" ] || { echo "error: missing patch $full" >&2; exit 5; }
  PATCH_PATHS+=("$full")
done

if [ "$DRY_RUN" -eq 1 ]; then
  echo "==> Dry-run check of ${#PATCH_PATHS[@]} patches against $VLLM_DIR"
  if [ -d "$VLLM_DIR/.git" ]; then
    git -C "$VLLM_DIR" apply --check "${PATCH_PATHS[@]}"
  else
    TMP_TREE="$(mktemp -d "${TMPDIR:-/tmp}/deepinfer-dryrun.XXXXXX")"
    trap 'rm -rf "$TMP_TREE"' EXIT
    cp -a "$VLLM_DIR/." "$TMP_TREE/"
    for full in "${PATCH_PATHS[@]}"; do
      patch -d "$TMP_TREE" -p1 -s --dry-run < "$full" || exit 6
    done
  fi
  echo "==> Dry-run succeeded (${#PATCH_PATHS[@]} patches clean)."
  exit 0
fi

echo "==> Applying ${#PATCH_PATHS[@]} DeepInfer-SM80 v0.2 patches to $VLLM_DIR"
for full in "${PATCH_PATHS[@]}"; do
  echo "  -> $(basename "$full")"
  if [ -d "$VLLM_DIR/.git" ]; then
    git -C "$VLLM_DIR" apply "$full"
  else
    patch -d "$VLLM_DIR" -p1 -s < "$full"
  fi
done

REQUIRED=(
  "vllm/dsv41_opt_profile.py"
  "vllm/models/deepseek_v41/attention.py"
  "vllm/models/deepseek_v41/common/engram.py"
  "vllm/models/deepseek_v41/nvidia/model.py"
  "vllm/models/deepseek_v41/nvidia/specialized_decode/ampere/all_reduce.py"
  "vllm/model_executor/layers/fused_moe/dsv4_mxfp4_decode.py"
  "vllm/model_executor/kernels/linear/mxfp8/dsv41_dense_mxfp8.py"
)
for rel in "${REQUIRED[@]}"; do
  [ -f "$VLLM_DIR/$rel" ] || { echo "error: missing required module after patching: $rel" >&2; exit 7; }
done

echo "==> All ${#PATCH_PATHS[@]} patches applied cleanly and verified."
