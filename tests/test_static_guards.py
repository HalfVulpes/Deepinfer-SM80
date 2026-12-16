# SPDX-License-Identifier: Apache-2.0
"""Scan staged sources and the assembled native and Python distributions."""

import ast
import difflib
import os
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BLOCKED = (
    "host_kv_offload", "VLLM_DSV41_HOST_KV_OFFLOAD", "hisparse_gather_adaptive",
    "METADATA_SHARE_PADDED", "YOCO_PREFILL_TRUNC", "TOPK_RAGGED_REUSE",
    "ep_collectives", "engram_ssd", "dsv41_pcie_dma", "pcie_dma_ring",
    "dsv41_measured_policy", "dsv41_fixed_policy", "markov_symm", "DEFER_FINALIZE",
    "RELAY_SHADOW_CANDIDATES", "markov_argmax", "dspark_fp8_head",
    "VLLM_DSV41_VERIFICATION", "uses_history_verification", "dsv41_prefill_sched",
    "YOCO_PREFILL_ONLY", "dsv41_spec_k", "uses_gpu_adaptive_verification",
    "_try_tp_local_greedy_sample", "VLLM_PP_DECODE_COHORT", "DECODE_P2P", "dsv41_indexer", "dsv41_swa",
)
SENSITIVE = re.compile(
    r"/home/|(?<![\w.])\.env\b|(?:^|[/\\.'\"])ssh(?:[/\\.'\"]|$)|"
    r"\bid_(?:rsa|ed25519)\b|(?:\b|_)(?:secret|secrets)(?:\b|_)|"
    r"(?:api[_-]?key|access[_-]?token|password)", re.I
)
NETWORK = re.compile(r"(?<![\w.])(?:requests|urllib)(?:\.\w+)+\s*\(")
SOURCES = {".py", ".pyi", ".cu", ".cuh", ".cc", ".cpp", ".c", ".h", ".hpp",
           ".sh", ".cmake", ".rs", ".toml", ".in", ".bash", ".mk", ".js", ".mjs"}


def blocked_tokens(text):
    for token in BLOCKED:
        if token in (text.upper() if token.startswith("YOCO_") else text):
            yield token


def violations(name, source, baseline=""):
    added = source
    if baseline:
        added = "\n".join(line[1:] for line in difflib.unified_diff(
            baseline.splitlines(), source.splitlines(), n=0
        ) if line.startswith("+"))
    yield from blocked_tokens(name)
    yield from blocked_tokens(added)
    if SENSITIVE.search(added):
        yield "sensitive path or credential"
    if NETWORK.search(added):
        yield "network call"
    if name.endswith((".py", ".pyi")):
        tree = ast.parse(source, filename=name)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [x.name for x in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
            elif isinstance(node, ast.Constant) and isinstance(node.value, str):
                if SENSITIVE.search(node.value) and node.value not in baseline:
                    yield f"sensitive literal at {node.lineno}"
                continue
            else:
                continue
            if any(m.split(".")[0] in {"requests", "urllib"} for m in modules):
                yield f"network import at {node.lineno}"


def _upstream_root():
    import os
    env = os.environ.get("UPSTREAM_VLLM_DIR", "").strip()
    if env:
        cand = Path(env).resolve()
        return cand if (cand / "vllm").is_dir() else None
    for cand in (ROOT.parent / "upstream-vllm", Path("/tmp/vllm")):
        if (cand / "vllm").is_dir() and env != "__DISABLED__":
            return cand
    return None


def _patch_added_by_file():
    added = {}
    patch_dir = ROOT / "patches"
    if not patch_dir.is_dir():
        return added
    for pfile in sorted(patch_dir.glob("*.patch")):
        cur = None
        for line in pfile.read_text().splitlines():
            if line.startswith("+++ b/"):
                cur = line[6:]
                added.setdefault(cur, [])
            elif cur and line.startswith("+") and not line.startswith("+++"):
                added[cur].append(line[1:])
    return {k: "\n".join(v) for k, v in added.items()}


def test_sources():
    errors = []
    inspected = 0
    upstream = _upstream_root()
    patch_added = _patch_added_by_file()
    for dirname in ("native", "vllm_sm80_deepinfer", "vllm"):
        base = ROOT / dirname
        if not base.exists():
            continue
        count = 0
        for path in base.rglob("*"):
            name = path.relative_to(ROOT).as_posix()
            if "__pycache__" in path.parts:
                continue
            if path.is_symlink():
                errors.append(f"{name} is a symlink")
                continue
            if any(blocked_tokens(name)):
                errors.append(name)
            if not path.is_file() or (path.suffix not in SOURCES and path.name not in
                                      {"Makefile", "CMakeLists.txt", "Dockerfile"}):
                continue
            count += 1
            rel_vllm = name[len("vllm_sm80_deepinfer/"):] if dirname == "vllm_sm80_deepinfer" else name
            base_file = (upstream / rel_vllm) if upstream is not None else None
            if base_file is not None and base_file.is_file():
                if path.read_bytes() == base_file.read_bytes():
                    continue
                baseline = base_file.read_text()
                scan_text = path.read_text()
            elif dirname != "native" and rel_vllm in patch_added:
                # In standalone CI/Docker without upstream checkout, scan full text for BLOCKED + AST
                # and scan patch '+' lines for added CREDENTIAL/NETWORK additions.
                src = path.read_text()
                errors.extend(f"{name}: {item}" for item in blocked_tokens(src))
                if name.endswith((".py", ".pyi")):
                    ast.parse(src, filename=name)
                errors.extend(f"{rel_vllm}: {item}" for item in violations(rel_vllm + ".added.txt", patch_added[rel_vllm], ""))
                continue
            else:
                baseline = ""
                scan_text = path.read_text()
            if name.endswith(("/ampere/quantize.py", "/runtime/metadata_graphs.py")):
                if upstream is not None or rel_vllm in patch_added:
                    errors.append(f"{name} differs from upstream")
            errors.extend(f"{name}: {item}" for item in violations(name, scan_text, baseline))
        assert count, f"No sources in {base}"
        inspected += count
    assert inspected
    assert not errors, "\n".join(errors)


@pytest.mark.parametrize("source", [
    "yoco_prefill_trunc", "YoCo_Prefill_Only", "import requests as client", "from urllib.request import urlopen as fetch",
    "open('/home/example/data')", "open('.env')", "Path('~/.ssh/id_rsa').read_bytes()",
    "os.getenv('AWS_SECRET_ACCESS_KEY')", "import host_kv_offload", "open('secret')",
])
def test_scanner_rejects(source):
    assert list(violations("example.py", source))


def test_live_parser_identity():
    live = ROOT.parent / "ref-live-deltas/vllm/parser"
    env_live = os.environ.get("DEEPINFER_LIVE_PARSER_DIR", "").strip()
    if env_live:
        live = Path(env_live).resolve()
    if live.exists():
        parser_dir = ROOT / "vllm/parser" if (ROOT / "vllm/parser").is_dir() else ROOT / "vllm_sm80_deepinfer/vllm/parser"
        files = list(live.rglob("*.py"))
        assert len(files) == 6
        for file in files:
            assert file.read_bytes() == (parser_dir / file.relative_to(live)).read_bytes()
