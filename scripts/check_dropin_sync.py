#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Verify vllm_sm80_deepinfer/ drop-in files are byte-identical to a patched vLLM tree."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DROPIN_ROOT = REPO_ROOT / "vllm_sm80_deepinfer"


def _resolve_target(raw: str | None) -> tuple[Path, bool]:
    if raw:
        cand = Path(raw).resolve()
    elif os.environ.get("DEEPINFER_VLLM_DIR"):
        cand = Path(os.environ["DEEPINFER_VLLM_DIR"]).resolve()
    else:
        cand = (REPO_ROOT / "vllm").resolve()
    # Allow pointing either at vLLM repo root (containing vllm/) or directly at package dir site-packages/vllm.
    if (cand / "vllm" / "__init__.py").is_file():
        return cand, False
    if (cand / "__init__.py").is_file() and cand.name == "vllm":
        return cand, True
    if (cand / "vllm").is_dir():
        return cand, False
    return cand, False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vllm-dir", default=None, help="Path to patched vLLM repo or installed vllm package dir")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args()

    target, pkg_direct = _resolve_target(args.vllm_dir)
    if not DROPIN_ROOT.is_dir():
        print(f"error: drop-in dir not found: {DROPIN_ROOT}")
        return 2
    if not target.is_dir():
        print(f"error: target vllm dir not found: {target}")
        return 2

    files = [
        p for p in sorted(DROPIN_ROOT.rglob("*"))
        if p.is_file()
        and "__pycache__" not in p.parts
        and p.suffix != ".pyc"
        and not any(part.startswith(".") for part in p.relative_to(DROPIN_ROOT).parts)
    ]
    missing: list[str] = []
    diffs: list[str] = []
    for src in files:
        rel = src.relative_to(DROPIN_ROOT)
        if pkg_direct:
            if rel.parts[0] != "vllm":
                continue
            dst = target / Path(*rel.parts[1:])
        else:
            dst = target / rel
        if not dst.is_file():
            missing.append(rel.as_posix())
        elif src.read_bytes() != dst.read_bytes():
            diffs.append(rel.as_posix())

    if missing or diffs:
        for m in missing:
            print(f"MISSING: {m}")
        for d in diffs:
            print(f"DIFF:    {d}")
        print(f"FAIL: {len(missing)} missing, {len(diffs)} diff across {len(files)} drop-in files")
        return 1

    if not args.quiet:
        print(f"OK: {len(files)} drop-in files matched cleanly ({0} diff, {0} missing).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
