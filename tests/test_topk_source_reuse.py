# SPDX-License-Identifier: Apache-2.0
"""Protect the shared index-source buffer and no-stale-memo invariant across decoder layers."""

from __future__ import annotations

import ast
import os
from pathlib import Path


def _resolve_vllm_pkg() -> Path:
    root = Path(__file__).resolve().parents[1]
    env = os.environ.get("DEEPINFER_VLLM_DIR")
    if env:
        cand = Path(env).resolve()
        return cand / "vllm" if (cand / "vllm" / "__init__.py").is_file() else cand
    for cand in (root / "vllm", root / "vllm_sm80_deepinfer/vllm"):
        if (cand / "models/deepseek_v41/nvidia/model.py").is_file():
            return cand
    import vllm
    return Path(vllm.__file__).resolve().parent


def test_topk_source_reuse():
    vllm_pkg = _resolve_vllm_pkg()
    model = vllm_pkg / "models/deepseek_v41/nvidia/model.py"
    tree = ast.parse(model.read_text())
    classes = {node.name: node for node in tree.body if isinstance(node, ast.ClassDef)}
    backbone = classes["DeepseekV4Model"]
    layer = classes["DeepseekV4DecoderLayer"]
    writes = [
        node for node in ast.walk(backbone)
        if isinstance(node, ast.Attribute)
        and node.attr == "topk_indices_buffer"
        and isinstance(node.ctx, ast.Store)
    ]
    assert len(writes) == 1

    def arguments(cls, key):
        return [
            ast.unparse(node.value)
            for node in ast.walk(cls)
            if isinstance(node, ast.keyword) and node.arg == key
        ]

    for key in ("topk_indices_buffer", "candidate_block_buffer"):
        assert arguments(backbone, key) == ["self." + key]
        assert arguments(layer, key) == [key]


def test_ampere_attention_no_stale_topk_memo():
    vllm_pkg = _resolve_vllm_pkg()
    amp_attn = vllm_pkg / "models/deepseek_v41/nvidia/specialized_decode/ampere/attention.py"
    src = amp_attn.read_text()
    for banned in ("_cached_decode_topk", "_cached_prefill_ragged", "TOPK_RAGGED_REUSE"):
        assert banned not in src, f"Banned stale-memo symbol found in ampere/attention.py: {banned}"
    tree = ast.parse(src)
    # Verify forward_mqa invokes compute_global_topk_indices_and_lens directly without caching wrapper
    fwd_nodes = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "forward_mqa"]
    assert fwd_nodes, "DeepseekV41AmpereAttention.forward_mqa missing"
    calls = {
        node.func.id
        for fn in fwd_nodes
        for node in ast.walk(fn)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    }
    assert "compute_global_topk_indices_and_lens" in calls
