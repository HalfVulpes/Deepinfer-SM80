"""Run CUDA cases in the assembled nightly overlay. Use torchrun --nproc-per-node=4 -m pytest -k i4_tp4 for TP."""
import ast
import itertools
import math
import os
import re
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

try:
    import torch
except ModuleNotFoundError:
    torch = None

gpu = pytest.mark.skipif(torch is None or not torch.cuda.is_available(), reason="CUDA required")
def _resolve_vllm_src(root: Path) -> Path:
    for candidate in (root / "vllm", root / "vllm_sm80_deepinfer" / "vllm"):
        if (candidate / "models/deepseek_v41/attention.py").is_file():
            return candidate
    import importlib.util

    spec = importlib.util.find_spec("vllm")
    if spec is not None and spec.origin is not None:
        return Path(spec.origin).resolve().parent
    return root / "vllm"


ROOT = Path(__file__).resolve().parents[2]
SRC = _resolve_vllm_src(ROOT)
AMP = SRC / "models/deepseek_v41/nvidia/specialized_decode/ampere"
MLA = SRC / "v1/attention/backends/mla"
BAD = 2**31 - 1
DS = SRC / "models/deepseek_v41"
VISION = SRC / "models/deepseek_v4/common/vision.py"
OVERLAYS = (
    *(AMP / f"{name}.py" for name in ("attention", "columns", "indexer",
                                      "indexer_metadata", "mhc", "mqa_logits")),
    DS / "attention.py", DS / "amd/rocm.py", DS / "nvidia/ops/mhc.py",
    DS / "nvidia/quantization.py", VISION, SRC / "models/deepseek_v4/nvidia/model.py",
    MLA / "indexer.py", MLA / "sparse_swa.py", MLA / "flashmla_sparse.py",
    SRC / "model_executor/layers/sparse_attn_indexer.py",
)
STOCK_OPS = tuple("fused_deepseek_v4_" + suffix for suffix in (
    "kv_rope_insert", "qnorm_rope_kv_rope_quant_insert",
    "qnorm_rope_kv_rope_full_cache_bf16_insert",
    "qnorm_rope_kv_rope_full_cache_fp8_insert",
))
CAPS = [(131072, 5, 655360), (524288, 2, 524288), (1048576, 2, 1048576)]


def function(path, name, **scope):
    """Run production Python control flow without importing the CUDA stack."""
    tree = ast.parse(path.read_text())
    node, = [n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name]
    node.decorator_list = []
    exec("from __future__ import annotations\n" + ast.unparse(node), scope)
    return scope[name]


def test_g1():
    # Keep this gate runnable outside staging without the Phase A document.
    patterns = [
        "host_kv_" "offload", "HOST_KV_" "OFFLOAD", "OFF" "LOAD_",
        "hisparse_gather_" "adaptive", "METADATA_SHARE_" "PADDED",
        "YOCO_" "PREFILL_", "RELAY_SHADOW_" "CANDIDATES",
        "TOPK_RAGGED_" "REUSE", "DECODE_" "P2P", "_dsv41_" "topk_(ver|cache)",
        "_dsv41_comp_" "ring_cache", "ep_" "collectives", "uses_gpu_" "adaptive_verification",
        "replicated_" "attn", "fast_qrope_" "kv_mxfp8_insert", "_dsv41_" "swa_ops",
        "defer_" "insert_cache", "defer_" "coeff", "fire_pending_" "mhc_coeff",
        "pop_deferred_" "w2_splitk", "INDEXER_WRITER_" "FAST", "READER_" "COMPACT",
        "tp_" "sliced", "row_" "sharded",
        r"num_" r"mapped\s*<\s*0", r"kernel_" r"mapped\s*=\s*-1",
        "CompressedRecord" "Offload", "record" "s?_offload", "resolve_and_" "fetch_",
        "register_source_" "layer_spec", "use_" "offload", "offload_" "mgr",
    ]
    assert len(set(OVERLAYS)) == 16
    notes = ROOT / "author-notes.md"
    paths = (*OVERLAYS, Path(__file__))
    if notes.is_file():
        paths += (notes,)
    for path in paths:
        source = path.read_text().replace("VLLM_DSV41_OFFLOAD_VISION_EMBED", "")
        assert not re.findall("|".join(f"(?:{p})" for p in patterns), source), path
    assert not (ROOT / "native/dsv41_indexer").exists()
    assert not (ROOT / "native/dsv41_swa").exists()
    for op in STOCK_OPS:
        assert f"torch.ops._C.{op}(" in (DS / "attention.py").read_text()


def test_vision_cleanup():
    run = function(VISION, "_run_stage", _restore_cpu=function(VISION, "_restore_cpu"))
    moves = []

    class Layer:
        def to(self, device):
            moves.append(device)

        def __call__(self, x):
            raise ValueError

    with pytest.raises(ValueError):
        run(True, Layer(), NS(device="cuda:3", is_cuda=False))
    assert moves == ["cuda:3", "cpu"]


@pytest.mark.parametrize("rows,reqs", [(24, 12), (17, 8), (19, 8)])
def test_i4_partition(rows, reqs):
    shard = function(AMP / "indexer.py", "_decode_row_shard", ROW_SHARD_MIN_REQUESTS=2)
    parts = [shard(rows, reqs, 4, rank, rows == 24, 24) for rank in range(4)]
    assert [i for a, b, _ in parts for i in range(a, b)] == list(range(rows))
    if rows % 4:
        assert shard(rows, reqs, 4, 0, False, rows) is None


@pytest.mark.parametrize("length,factor,expected", CAPS)
def test_i6_caps(length, factor, expected):
    cfg = NS(model_config=NS(max_model_len=length),
             attention_config=NS(sparse_mla_prefill_workspace_factor=factor))
    assert function(MLA / "flashmla_sparse.py", "get_prefill_workspace_size")(cfg) == expected
    assert function(MLA / "indexer.py", "get_max_prefill_buffer_size")(cfg) == 8*131072*factor


def test_gather_guards():
    for file, name in [("columns", "init_column_gathers"), ("indexer", "init_ampere_all_gather")]:
        src = (AMP / (file + ".py")).read_text().split("def " + name + "(")[1]
        assert src.index("if not supports_ampere_all_gather(topo):") < src.index("AmpereAllGather(")
        assert 'or "pcie"' not in src
    assert "return supports_ampere_all_gather(topo)" in (AMP / "columns.py").read_text()


def ints(data):
    return torch.tensor(data, device="cuda", dtype=torch.int32)


def poison(*shape):
    return torch.full(shape, BAD, device="cuda", dtype=torch.int32)


def capture(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        result = fn()
    return graph, result


@gpu
@pytest.mark.parametrize("mapping,n", [([5, -1, 7, -1], 4), ([0, -1, 63, -1], 4), ([2, 5, 7, 11, 13], 8)])
def test_k1_k2_k3_k4(mapping, n):
    from vllm.models.deepseek_v41.attention import DeepseekV4Attention

    q = torch.randn(n, 16, 512, device="cuda", dtype=torch.bfloat16)
    kv = torch.randn(n, 512, device="cuda", dtype=q.dtype)
    pos = torch.arange(n, device="cuda")
    rope = torch.randn(n, 64, device="cuda") * 0.1
    # Keep padding canaries in bounds for short mappings, then a large sentinel.
    storage = torch.tensor(mapping + [61, 62, 63][:n-len(mapping)] + [BAD], device="cuda")
    slots = storage[:len(mapping)]
    cache = torch.full((2, 32, 528), 165, dtype=torch.uint8, device="cuda")
    before = cache.clone()
    meta = NS(slot_mapping=slots, block_size=32)
    layer = NS(swa_cache_layer=NS(prefix="s", kv_cache=cache), use_pcp=False,
               rotary_emb=NS(cos_sin_cache=rope), accepts_unnormed_unroped_query=False,
               padded_heads=16, n_local_heads=16, _pads_q_by_copy=False,
               eps=1e-6, kv_mxfp8=True)

    def candidate():
        return DeepseekV4Attention._fused_qnorm_rope_kv_insert(layer, q, kv, pos, {"s": meta})

    def stock():
        return torch.ops._C.fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert(
            q, kv, cache.flatten(1), slots, pos, rope, 16, 1e-6, 32, False, True, True, False)

    def kv_only():
        torch.ops._C.fused_deepseek_v4_kv_rope_insert(kv, cache, slots, pos, rope, 32, None, True)

    def verify():
        changed = (cache != before).any(-1).flatten().nonzero().flatten().tolist()
        assert changed == sorted(i for i in slots.tolist() if i >= 0)

    original_q = q.clone()
    ref = stock()
    verify()
    assert torch.isfinite(ref).all() and torch.equal(ref[..., :448], original_q[..., :448])
    x, y = original_q[..., 448:].float().reshape(n, 16, 32, 2).unbind(-1)
    c, sn = rope[:, None, :].chunk(2, -1)
    rotated = torch.stack((x*c - y*sn, y*c + x*sn), -1).flatten(-2)
    torch.testing.assert_close(ref[..., 448:].float(), rotated, rtol=0.01, atol=0.002)
    assert torch.equal(original_q, q)
    assert storage[-1].item() == BAD
    expected = cache.clone()
    for fn in (kv_only, candidate):
        cache.copy_(before)
        result = fn()
        verify()
        assert torch.equal(cache, expected)
        if result is not None:
            assert torch.equal(result.view(torch.int16), ref.view(torch.int16))
    graph, result = capture(candidate)
    slots.copy_(torch.tensor([-1] + list(range(21, 20 + len(mapping))), device="cuda"))
    cache.copy_(before)
    graph.replay()
    verify()
    assert torch.equal(result, ref)


def metadata(widths, cols, lengths=None, pad=2, ratio=1):
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.indexer_metadata import (
        AmpereIndexerMetadataBuilder as Builder,
    )
    n, rows = len(widths), sum(widths) + pad
    loc = torch.tensor([0, *itertools.accumulate(widths)], dtype=torch.int32)
    src = torch.arange(n * (cols + 3), device="cuda", dtype=torch.int32).view(n, -1)[:, :cols]
    m = NS(query_start_loc_cpu=loc, query_start_loc=loc.cuda(), max_query_len=4,
           seq_lens=ints(lengths or [17 + i for i in range(n)]), block_table_tensor=src)
    b = NS(decode_seq_lens_buffer=poison(rows + 259), expanded_block_table_buffer=poison(rows, cols),
           decode_lens_buffer=poison(rows), decode_indices_buffer=poison(rows),
           per_req_decode_lens_buffer=poison(n), compress_ratio=ratio,
           use_adaptive_verification=False, num_speculative_tokens=5, scheduler_metadata_buffer=None)
    return b, m, lambda: Builder._build_decode(b, m, n, rows)


@gpu
@pytest.mark.parametrize("cols", [1, 17, 129, 8192])
def test_m1(cols):
    for n in (1, 2, 4, 8, 16, 32):
        for widths in [[w] * n for w in range(1, 7)] + [[i % 7 for i in range(n)]]:
            b, m, build = metadata(widths, cols)
            d = build()
            owners = [i for i, w in enumerate(widths) for _ in range(w)]
            lens = [18 + i - w + j for i, w in enumerate(widths) for j in range(w)]
            assert d.seq_lens.flatten().tolist() == lens + [0, 0]
            assert d.indices.tolist() == owners + [n, n + 1]
            assert d.per_req_decode_lens.tolist() == widths
            assert (d.decode_lens == 1).all()
            assert not b.decode_seq_lens_buffer[len(owners) + 2:].any()
            assert torch.equal(d.block_table[:-2], m.block_table_tensor[owners])
            assert not d.block_table[-2:].any()


@gpu
@pytest.mark.parametrize("block", [64, 128, 256])
def test_m2(block):
    lengths = [1, block-1, block, block+1, 2*block, 127, 128, 129, 1536, 1048576]
    _, m, build = metadata([1]*len(lengths), (max(lengths)+126+block)//block, lengths)
    d = build()
    for i, length in enumerate(lengths):
        end = (length + 127 + block - 1) // block
        assert torch.equal(d.block_table[i, :end], m.block_table_tensor[i, :end])


def queries(rows, pages=24):
    q = torch.randint(0, 256, (rows, 16, 64), dtype=torch.uint8, device="cuda")
    scales = torch.full((rows, 16, 4), 127, dtype=torch.uint8, device="cuda")
    weights = torch.rand(rows, 16, device="cuda")
    cache = torch.randint(0, 256, (pages, 64, 68), dtype=torch.uint8, device="cuda")
    cache.view(pages, -1)[:, 64*64:] = 127
    return q, scales, cache, weights


def select(logits, lens, out=None):
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.topk import decode_topk
    if out is None:
        out = poison(len(lens), 512)
    decode_topk(logits, lens, out)
    return out


@gpu
def test_m3_m4_i8():
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import mqa_logits as mq
    b, m, build = metadata([1]*6, 16, [800]*6)
    args = queries(8)
    m.block_table_tensor.copy_(torch.arange(16, device="cuda"))
    def run():
        d = build()
        lens = d.seq_lens.flatten()
        logits = mq.paged_mqa_logits(*args, lens, d.block_table, 1, 1024)
        return select(logits, lens), d.block_table.clone(), lens.clone(), d.indices.clone()
    d = build()
    assert not d.decode_is_uniform and d.write_max_decode_len == 6
    b.expanded_block_table_buffer.fill_(23)
    first = run()
    b.expanded_block_table_buffer.zero_()
    assert all(torch.equal(x, y) for x, y in zip(first, run()))
    assert not first[1][-2:].any()
    for initial, target in [([1]*6, [3, 1, 2, 0, 0, 0]), ([3, 1, 2, 0, 0, 0], [0, 0, 0, 2, 1, 3])]:
        m.query_start_loc_cpu.copy_(torch.tensor([0, *itertools.accumulate(initial)]))
        m.query_start_loc.copy_(m.query_start_loc_cpu)
        graph, actual = capture(run)
        m.query_start_loc.copy_(ints([0, *itertools.accumulate(target)]))
        m.seq_lens.add_(13)
        m.block_table_tensor.copy_(m.block_table_tensor.flip(1))
        graph.replay()
        m.query_start_loc_cpu.copy_(torch.tensor([0, *itertools.accumulate(target)]))
        assert all(torch.equal(x, y) for x, y in zip(actual, run()))


@gpu
def test_s1_s2_s3(monkeypatch):
    from vllm.v1.attention.backends.mla import sparse_swa as swa
    cls = swa.DeepseekSparseSWAMetadataBuilder
    window, capacity = 128, 16

    def builder():
        return NS(device=torch.device("cuda"), window_size=window, block_size=32,
                  decode_threshold=6, _max_decode_tokens=capacity,
                  is_dspark=True, noncausal_index_width=256, decode_swa_indices_noncausal=None,
                  decode_swa_indices=poison(capacity, 1, window), decode_swa_lens=poison(capacity),
                  prefill_swa_lens=poison(256), token_to_req_indices=poison(256),
                  is_valid_token=torch.empty(256, device="cuda", dtype=torch.bool),
                  max_image_tokens=0, max_model_len=256, max_num_batched_tokens=256,
                  no_replay_start=ints([0]*256), build_tile_scheduler=lambda n: defaultdict(lambda: None),
                  _build_deepseek_v4_metadata=lambda *args: {})

    def build(b, n, prefill=False, non_causal=False):
        split = (0, 1, 0, n) if prefill else (n, 0, n, 0)
        monkeypatch.setattr(swa, "split_decodes_and_prefills", lambda *a, **kw: split)
        loc = ints([0, n] if prefill else list(range(n+1)))
        lens = ints([n] if prefill else [132]*n)
        slots = torch.arange(n, device="cuda")
        if not prefill:
            slots[-1] = -1
        owners = torch.zeros_like(slots) if prefill else slots.clamp_min(0)
        m = NS(seq_lens=lens, seq_lens_cpu_upper_bound=lens.cpu(), query_start_loc=loc,
               query_start_loc_cpu=loc.cpu(), slot_mapping=slots, causal=not non_causal,
               block_table_tensor=ints([list(range(8))]*len(lens)), max_query_len=n if prefill else 1,
               mm_req_doc_ranges=None, token_to_req_indices=lambda buf: buf[:n].copy_(owners))
        return cls.build(b, 0, m)

    b = builder()
    assert build(b, capacity).decode_swa_indices.shape[0] == capacity
    small = build(b, 3)
    fresh = build(builder(), 3)
    assert torch.equal(small.decode_swa_indices, fresh.decode_swa_indices)
    assert torch.equal(small.decode_swa_lens, fresh.decode_swa_lens)
    assert small.decode_swa_lens.tolist() == [128, 128, 0]
    assert not b.decode_swa_lens[3:].any() and (small.decode_swa_indices[-1] == -1).all()
    with pytest.raises(AssertionError):
        build(b, capacity+1)
    nc = build(b, capacity, non_causal=True)
    assert nc.decode_swa_indices.shape == (capacity, 1, 256)
    assert nc.decode_swa_lens[-1].item() == 0
    b.decode_swa_indices_noncausal = poison(capacity-1, 1, 256)
    with pytest.raises(AssertionError):
        build(b, capacity, non_causal=True)
    b.decode_swa_lens.fill_(BAD)
    original_empty = torch.empty
    allocated = []
    def poisoned_empty(shape, *args, **kwargs):
        buf = original_empty(shape, *args, **kwargs)
        if buf.shape == (window+2, 1, window):
            allocated.append(buf.fill_(BAD))
        return buf
    with monkeypatch.context() as patch:
        patch.setattr(torch, "empty", poisoned_empty)
        result = build(b, window+2, True)
    assert not b.decode_swa_lens.any()
    assert len(allocated) == 1 and allocated[0].data_ptr() == result.prefill_swa_indices.data_ptr()
    for pos, row in enumerate(result.prefill_swa_indices[:, 0].tolist()):
        expected = list(range(max(0, pos+1-window), pos+1))
        assert row == expected + [-1]*(window-len(expected))
        assert result.prefill_swa_lens[pos].item() == len(expected)


@gpu
@pytest.mark.parametrize("short", [False, True])
def test_i1(short, monkeypatch):
    from vllm.models.deepseek_v41 import attention as source
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import indexer as ix
    from vllm.models.deepseek_v41.common.ops import compute_global_topk_indices_and_lens
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import mqa_logits as mq

    q, scales, a, weights = queries(1)
    b = a.flip(0)
    shared = poison(1, 512)
    tables = [ints([[(j*5+shift) % 24 for j in range(24)]]) for shift in (3, 11)]
    owner, valid = ints([0]), ints([1]).bool()
    positions = [ints([126]), ints([128])]
    lengths = [ints([n if short else 1536]) for n in (127, 129)]

    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import attention as attn

    swa = NS(num_decode_tokens=1, num_prefill_tokens=0, decode_swa_indices=ints([[0]*128]),
             decode_swa_lens=ints([1]), token_to_req_indices=owner, is_valid_token=valid)
    ctx = NS(attn_metadata={"s": swa}, cudagraph_runtime_mode=ix.CUDAGraphMode.FULL)
    for module in (attn, ix, source):
        monkeypatch.setattr(module, "get_forward_context", lambda: ctx)
    monkeypatch.setattr(ix, "get_tp_group", lambda: NS(world_size=1, rank_in_group=0))
    monkeypatch.setattr(ix, "current_workspace_manager", lambda: NS(fits=lambda *a: False))
    sources = []
    for i, cache in enumerate((a, b)):
        name = f"index{i}"
        decode = NS(seq_lens=lengths[i][:, None], block_table=tables[i],
                    write_max_decode_len=1, decode_is_uniform=False)
        ctx.attn_metadata[name] = ix.DeepseekV32IndexerMetadata(
            seq_lens=lengths[i], max_seq_len=(127+2*i if short else 1536),
            slot_mapping=ints([-1]), num_decodes=1, num_decode_tokens=1,
            num_prefills=0, num_prefill_tokens=0, decode=decode)
        ctx.attn_metadata[f"c{i}"] = NS(block_table=tables[i], block_size=64)
        sources.append(NS(k_cache=NS(prefix=name, kv_cache=cache), owns_k=True,
                          _produce_k=lambda *a: None, compress_ratio=1, topk_tokens=512,
                          topk_indices_buffer=shared, head_dim=128, max_model_len=1536,
                          max_total_seq_len=1536, dense_mha_metadata_layer_name="",
                          candidate_blocks=None, candidate_block_size=0,
                          candidate_write=False, topk_backend="auto",
                          forward_q=lambda *a, **kw: (q, scales.view(torch.int32).squeeze(-1), weights)))
    cmp_cache = torch.zeros(24, 64, 288, dtype=torch.uint8, device="cuda")
    swa_cache = torch.zeros(1, 32, 528, dtype=torch.uint8, device="cuda")
    query = torch.zeros(1, 16, 512, device="cuda", dtype=torch.bfloat16)
    rope = torch.zeros(1536, 64, device="cuda")
    rope[:, :32] = 1
    layers = [NS(swa_cache_layer=NS(prefix="s", kv_cache=swa_cache),
                 compressed_cache_prefix=f"c{i}", topk_indices_buffer=shared, compress_ratio=1,
                 _compressed_kv_cache=lambda: cmp_cache, attn_sink=torch.zeros(16, device="cuda"),
                 n_local_heads=16, scale=512**-0.5, rotary_emb=NS(cos_sin_cache=rope))
              for i in range(2)]
    kernel = attn.sparse_mla
    observed = []
    def observe(*args):
        observed.append(args[5].clone())
        kernel(*args)
    monkeypatch.setattr(attn, "sparse_mla", observe)

    def layer(i, standalone=False):
        shared.fill_(BAD)
        if standalone:
            logits = mq.paged_mqa_logits(q, scales, (a, b)[i], weights, lengths[i],
                                         tables[i], 1, 1536)
            select(logits, lengths[i], shared)
            return compute_global_topk_indices_and_lens(shared, owner, tables[i], 64, valid)[0]
        # Eager short contexts fill directly. Graph capture takes the full
        # source path, which must still publish exactly the live positions.
        values, scale, w = source.DeepseekV4Indexer.forward(
            sources[i], query, None, weights, positions[i], None)
        if values is not None:
            ix.AmpereSparseAttnIndexer.forward_cuda(sources[i], query, (values, scale), None, w)
        attn.DeepseekV41AmpereAttention.forward_mqa(
            layers[i], query, None, positions[i].long(), torch.full_like(query, torch.nan)
        )
        return observed.pop()

    refs = [layer(i, standalone=True) for i in range(2)]
    pair = lambda: (layer(0), layer(1))
    eager = pair()
    graph, replay = capture(pair)
    graph.replay()
    for first, second in (eager, replay):
        assert torch.equal(first, refs[0]) and torch.equal(second, refs[1])
        assert not torch.equal(first, second)
        assert not (second == BAD).any()


@gpu
@pytest.mark.parametrize("ratio", [1, 2])
def test_i2_i7(ratio):
    lens = ints([0, 1, 2, 6, 127, 128, 129, 1536]) // ratio
    scores = torch.randn(len(lens), 1536, device="cuda")
    sparse = scores.clone()
    sparse[:, 11:] = -torch.inf
    for logits in (scores, scores.round(), torch.ones_like(scores), sparse):
        out = select(logits, lens)
        for n, row, values in zip(lens.tolist(), out, logits):
            k = min(512, n)
            assert (row[k:] == -1).all()
            idx = row[:k].long()
            assert ((idx >= 0) & (idx < n)).all() and idx.unique().numel() == k
            assert torch.equal(values[idx].sort(descending=True).values, values[:n].topk(k).values)


@gpu
@pytest.mark.parametrize("group", [1, 2, 6])
@pytest.mark.parametrize("uniform", [True, False])
def test_i3_i5_decode(monkeypatch, group, uniform):
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import indexer as ix

    rows, width = 12, 262144  # one MiB per padded row
    q, s, cache, weights = queries(rows)
    lens = ints([900+i for i in range(rows)])
    table = ints([[(j + 5*(i//group if uniform else i)) % 24 for j in range(24)]
                  for i in range(rows)])
    d = NS(seq_lens=lens[:, None], block_table=table, write_max_decode_len=group,
           decode_is_uniform=uniform)
    ws = torch.empty(rows*width, device="cuda")
    wm = NS(fits=lambda *spec: True, get_simultaneous=lambda *spec: (ws,))
    monkeypatch.setattr(ix, "current_workspace_manager", lambda: wm)
    config = NS(VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=rows)
    monkeypatch.setattr(ix, "envs", config)

    def run(on):
        monkeypatch.setenv("VLLM_DSV41_DECODE_LOGITS_CHUNK", str(int(on)))
        out = poison(rows, 512)
        ix._decode_rows_topk(d, cache, q, s, weights, 512, width, 912, out, None,
                             0, False, "auto", 0, rows, rows//group if uniform else 5)
        assert not (out == BAD).any()
        return out

    ref = run(False)
    original = ix.logits_kernels.paged_mqa_logits
    for cap in {1, group, group+1, rows-1}:
        config.VLLM_SPARSE_INDEXER_MAX_LOGITS_MB = cap
        for sentinel in (float("inf"), float("nan")):
            calls = []
            def checked(*args, **kwargs):
                calls.append(len(args[0]))
                kwargs["out_workspace"].fill_(sentinel)
                return original(*args, **kwargs)
            monkeypatch.setattr(ix.logits_kernels, "paged_mqa_logits", checked)
            assert torch.equal(run(True), ref)
            assert sum(calls) == rows and max(calls) <= cap

    monkeypatch.setattr(ix.logits_kernels, "paged_mqa_logits", original)
    lens.copy_(ints([0, 1, 15, 16, 17, 63, 127, 257, 511, 512, 513, 911]))
    candidates = poison(rows, 48)
    def dispatch(write):
        out = poison(rows, 512)
        ix._decode_rows_topk(d, cache, q, s, weights, 512, width, 912, out, candidates,
                             16, write, "auto", 0, rows, rows//group if uniform else 5)
        return out
    published = dispatch(True)
    assert not (candidates == BAD).any()
    consumed = dispatch(False)
    dense = original(q, s, cache, weights, lens, table, 1, width)
    for n, ids, src, dst, scores in zip(lens.tolist(), candidates, published, consumed, dense, strict=True):
        live = ids[ids >= 0].long()
        assert len(live) == min(48, (n+15)//16)
        assert (live[1:] > live[:-1]).all() and (live*16 < n).all()
        keys = (live[:, None]*16 + torch.arange(16, device="cuda")).flatten()
        keys = keys[keys < n]
        selected = dst[dst >= 0].long()
        k_cand = min(512, len(keys))
        assert len(selected) == k_cand
        assert (dst[k_cand:] == -1).all()
        if k_cand:
            assert (selected < n).all() and torch.isin(selected, keys).all()
            assert torch.equal(scores[selected].sort().values, scores[keys].topk(k_cand).values.sort().values)
        k = min(512, n)
        assert torch.equal(scores[src[:k].long()].sort().values, scores[:n].topk(k).values.sort().values)
    candidates[1::2, 1::2] = -1
    args = (q, s, cache, weights, lens, table, 1, candidates, 16)
    baseline, lengths = ix.logits_kernels.candidate_mqa_logits(*args)
    for sentinel in (float("inf"), float("nan")):
        actual, compact = ix.logits_kernels.candidate_mqa_logits(*args, out_workspace=ws.fill_(sentinel))
        assert compact.dtype == torch.int32 and torch.equal(compact, lengths)
        assert torch.equal(compact, ((lens+15)//16).clamp_max(48)*16)
        written = torch.arange(768, device="cuda")[None, :] < compact[:, None]
        assert torch.equal(actual[written], baseline[written])
        assert compact.data_ptr() == actual.data_ptr() + rows*768*4


@gpu
@pytest.mark.parametrize("length,factor,expected", CAPS)
def test_i3_i5_i6_prefill(monkeypatch, length, factor, expected):
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import indexer as amp
    from vllm.v1.attention.backends.mla import indexer as ix, flashmla_sparse as flash

    cfg = NS(model_config=NS(max_model_len=length),
             attention_config=NS(sparse_mla_prefill_workspace_factor=factor))
    cap = flash.get_prefill_workspace_size(cfg)
    assert cap == expected
    index_cap = ix.get_max_prefill_buffer_size(cfg)
    assert index_cap == 8*131072*factor
    # Nine requests exceed the FlashMLA cap in aggregate. Compare against a single
    # unbounded gather, keeping each request's local score coordinates.
    count, width = 9, 120000
    q, scales, cache, weights = queries(count, count*width//64)
    pages = torch.arange(count*width//64, device="cuda", dtype=torch.int32).view(count, -1)
    split = ix.DeepseekV32IndexerMetadataBuilder._split_indexer_prefill_chunks
    ws = torch.empty(5*1024*1024//4, device="cuda")
    monkeypatch.setattr(amp, "envs", NS(VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=5))
    monkeypatch.setattr(amp.PrefillRowShard, "from_metadata", staticmethod(lambda *a: None))
    original = amp.logits_kernels.mqa_logits

    def run(budget, step, sentinel):
        plan = split(torch.full((count,), width), torch.ones(count, dtype=torch.int32),
                     budget, 4*count*count*width)
        chunks = []
        for requests, queries_in_chunk in plan:
            start, end = requests.start, requests.stop
            assert queries_in_chunk == slice(0, end-start)
            size = (end-start)*width
            assert size <= budget
            offsets = ints(list(range(end-start+1)))*width
            chunks.append(NS(max_local_total_seq_lens=size, local_total_seq_lens=size,
                             skip_kv_gather=False, block_table=pages[requests],
                             local_cu_seq_lens=offsets, token_start=start, token_end=end,
                             cu_seqlen_ks=offsets[:-1], cu_seqlen_ke=offsets[1:], max_seqlen_k=width))
        meta = NS(prefill=NS(chunks=chunks), num_decode_tokens=0, max_seq_len=width)
        def allocate(keys, scales, logits):
            return (torch.empty(keys[0], device="cuda", dtype=keys[1]),
                    torch.empty(scales[0], device="cuda", dtype=scales[1]), ws)
        wm = NS(is_locked=lambda: False, get_simultaneous=allocate)
        monkeypatch.setattr(amp, "current_workspace_manager", lambda: wm)
        monkeypatch.setattr(amp, "dense_logits_rows", lambda k: ix.dense_logits_rows(k, 4*width*step))
        def checked(*args, **kwargs):
            assert len(args[0]) <= step
            kwargs["out_workspace"].fill_(sentinel)
            return original(*args, **kwargs)
        monkeypatch.setattr(amp.logits_kernels, "mqa_logits", checked)
        out = poison(count, 512)
        amp._prefill_topk(meta, cache, q, scales, weights, 512, out, None, 0, False, "auto")
        assert ((out >= 0) & (out < width)).all()
        return out.sort(dim=1).values

    ref = run(count*width, count, float("nan"))
    for budget in (cap, index_cap, count*width):
        for n in (1, 2, 3, 6, 7, count-1):
            step = ix.dense_logits_rows(width, 4*width*n)
            assert step == n and torch.equal(run(budget, step, float("inf")), ref)


@gpu
@pytest.mark.skipif(os.environ.get("WORLD_SIZE") != "4", reason="torchrun --nproc-per-node=4")
def test_i4_tp4(monkeypatch):
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)

    from vllm.distributed import parallel_state as ps
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import indexer as ix
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.all_reduce import (
        ampere_peer_topology, supports_ampere_all_gather,
    )

    from vllm.config import ParallelConfig, VllmConfig, set_current_vllm_config
    config = VllmConfig(parallel_config=ParallelConfig(tensor_parallel_size=4))
    with set_current_vllm_config(config):
        try:
            ps.init_distributed_environment(4, int(os.environ["RANK"]), local_rank=local_rank)
            ps.initialize_model_parallel(4)
            rank = ps.get_tp_group().rank_in_group
            cfg = NS(model_config=NS(hf_config=NS(index_topk=512)),
                     compilation_config=NS(max_cudagraph_capture_size=192))
            group = ps.get_tp_group()
            monkeypatch.delenv("VLLM_DSV41_AMPERE_COLUMN_GATHER_MAX_ROW_BYTES", raising=False)
            ix.init_ampere_all_gather(cfg)
            gather = ix._decode_gather(group)
            eligible = supports_ampere_all_gather(ampere_peer_topology())
            assert (gather is not None) == eligible, (rank, eligible, gather)
            for rows, reqs in [(24, 12), (17, 8), (19, 8)]:
                begin, end, share = ix._decode_row_shard(rows, reqs, 4, rank, rows == 24, 24)
                logits = torch.arange(rows*1536, device="cuda", dtype=torch.float32).view(rows, -1)
                logits = (logits * 37).remainder(1543)
                lens = ints([900+i for i in range(rows)])
                expected = select(logits, lens)
                for mode in ((gather, None) if eligible else (None,)):
                    ix._ampere_all_gathers[group][group.device] = mode
                    buffer = poison(4*share, 512)
                    if mode is not None:
                        assert mode.supports(buffer[rank*share:(rank+1)*share], buffer)
                    ix._gather_topk_shares(buffer, 512, rows, share, end-begin,
                                           lambda out: select(logits[begin:end], lens[begin:end], out))
                    assert torch.equal(buffer[:rows], expected)
                    if rows % 4:
                        assert buffer[rows:].numel() > 0
                        assert (buffer[rows:] == -1).all()
            check_vision_tp4(monkeypatch)
            if eligible:
                monkeypatch.setenv("VLLM_DSV41_AMPERE_COLUMN_GATHER_MAX_ROW_BYTES",
                                   "64" if rank == 0 else "0")
                with pytest.raises(RuntimeError, match="Inconsistent TP gather plans"):
                    ix.init_ampere_all_gather(cfg)
                assert ix._decode_gather(group) is None
        finally:
            try:
                ps.destroy_model_parallel()
            finally:
                ps.destroy_distributed_environment()


def check_vision_tp4(monkeypatch):
    """Exercise the actual TP linears and replicated DP exchange, including empty ranks."""
    from vllm.models.deepseek_v4.common import vision as v

    cfg = NS(vision_patch_size=2, vision_dim=256, vision_n_heads=4, vision_n_layers=1,
             vision_inter_dim=512, vision_rope_theta=10000., vision_downsample_ratio=2,
             hidden_size=128)
    grids = [[2+i%3, 2+i%4] for i in range(16)]
    for dp in (False, True):
        monkeypatch.setattr(v, "is_vit_use_data_parallel", lambda heads: dp)
        # Reproduce the same checkpoint and inputs on every rank via CPU RNG
        # so heterogeneous GPU SM counts do not diverge in CUDA Philox draws.
        torch.manual_seed(839)
        with torch.no_grad():
            vit = v.DeepseekV4ViT(cfg)
            aligner = v.DeepseekV4Aligner(cfg)
            for tower in (vit, aligner):
                for param in tower.parameters():
                    param.normal_(0, 0.02)
                for module in tower.modules():
                    if isinstance(module, v.DeepseekV4RMSNorm):
                        module.weight.fill_(1)
                    elif hasattr(module, "weight") and isinstance(module.weight, torch.Tensor):
                        module.to(dtype=torch.bfloat16)
            vit = vit.cuda()
            aligner = aligner.cuda()
        patches = torch.randn(sum(h*w for h, w in grids), 3, 2, 2,
                              dtype=torch.bfloat16).cuda()
        with torch.inference_mode():
            parts = patches.split([h*w for h, w in grids])
            expected = [aligner(vit(part, h, w), h, w)
                        for part, (h, w) in zip(parts, grids, strict=True)]
            v.offload_vision_to_cpu(vit, aligner)
            encode = v.run_dp_sharded_vision_tower if dp else v.encode_images
            for count in (1, 3, 4, 16):
                size = sum(h*w for h, w in grids[:count])
                out = encode(vit, aligner, patches[:size], grids[:count])
                for got, ref in zip(out, expected[:count], strict=True):
                    assert torch.isfinite(got).all()
                    torch.testing.assert_close(got, ref)
                for tower in (vit, aligner):
                    assert all(t.device.type == "cpu" for t in (*tower.parameters(), *tower.buffers()))


def mhc_data(rows):
    h = 5120
    residual = torch.randn(rows, 4, h, device="cuda", dtype=torch.bfloat16)
    fn = torch.randn(24, h*4, device="cuda") / (h*4)**0.5
    return residual, (fn, torch.ones(3, device="cuda"), torch.randn(24, device="cuda"),
                      1e-6, 1e-6, 1e-6, 2.0, 20)


@gpu
def test_h1(monkeypatch):
    import importlib.util
    import sys
    # The stock module rejects >256 rows. Coefficients are independent by row.
    base = Path(os.environ.get("VLLM_STOCK_TREE", ROOT.parent / "upstream-vllm"))
    path = base / (AMP / "mhc.py").relative_to(SRC.parent)
    if not path.is_file():
        pytest.skip("Set VLLM_STOCK_TREE to a pristine vLLM checkout")
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import mhc
    spec = importlib.util.spec_from_file_location(mhc.__package__ + "._stock_mhc", path)
    stock = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, stock)
    spec.loader.exec_module(stock)
    for rows in (1, 15, 16, 17, 33, 49, 65, 96, 97, 256, 257, 576):
        residual, args = mhc_data(rows)
        parts = [stock.mhc_coefficients(None, r, None, None, *args)
                 for r in residual.split(stock.MAX_ROWS)]
        for _ in range(2):
            actual = mhc.mhc_coefficients(None, residual, None, None, *args)
            assert len(actual) == 3 and all(len(part) == 3 for part in parts)
            assert [tuple(x.shape) for x in actual] == [(rows, 4), (rows, 4, 4), (rows, 4)]
            for result, pieces in zip(actual, zip(*parts, strict=True), strict=True):
                assert result.shape == torch.cat(pieces).shape and result.shape[0] == rows
                assert result.numel() and torch.isfinite(result).all()
                torch.testing.assert_close(result, torch.cat(pieces), rtol=1e-5, atol=1e-6)


@gpu
def test_h2(monkeypatch):
    from vllm.models.deepseek_v41.nvidia.ops import mhc

    rows = 577
    residual, args = mhc_data(rows)
    norm = torch.ones(5120, device="cuda", dtype=torch.bfloat16)
    assert mhc._split_projection(residual, 20480, norm)
    x = torch.randn_like(residual[:, 0]).contiguous()
    post = torch.rand(rows, 4, 1, device="cuda")
    comb = torch.rand(rows, 4, 4, device="cuda")
    pre = torch.rand(rows, 4, device="cuda")
    def run(flag):
        monkeypatch.setenv("VLLM_DSV41_PREFILL_AMPERE_MHC", flag)
        return mhc.mhc_shifted_post_pre(x, residual.clone(), post, comb, *args,
                                         pre_mix=pre, norm_weight=norm, capture_aux=True)
    from unittest.mock import Mock
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import mhc as kernels
    spy = Mock(wraps=kernels.mhc_post_collapse)
    monkeypatch.setattr(kernels, "mhc_post_collapse", spy)
    reference = run("0")
    assert spy.call_count == 0
    optimized = run("1")
    assert spy.call_count == 1 and len(optimized) == len(reference) == 6
    for result, expected in zip(optimized, reference, strict=True):
        torch.testing.assert_close(result, expected, atol=0.04, rtol=0.02)


def test_locked_workspace_and_empty_prefill():
    calls = []
    wm = NS(is_locked=lambda: True, fits=lambda *specs: False,
            get_simultaneous=lambda *specs: calls.append(specs) or (range(8), range(8)))
    run = function(AMP / "indexer.py", "_prefill_topk",
                   current_workspace_manager=lambda: wm, _VALUE_BYTES=64, _SCALE_BYTES=4,
                   envs=NS(VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=4),
                   torch=NS(uint8="u8", float32="f32"),
                   PrefillRowShard=NS(from_metadata=lambda *args: None))
    prefill = NS(chunks=[])
    meta = NS(prefill=prefill, num_decode_tokens=0, max_seq_len=1048576)
    args = (meta, None, None, None, None, 512, None, None, 0, False, "auto")
    run(*args)
    assert not calls
    # Stop at gather to isolate allocation policy.
    prefill.chunks.append(NS(max_local_total_seq_lens=40000, skip_kv_gather=False,
                             local_total_seq_lens=40000, block_table=1, local_cu_seq_lens=1))
    def stop(*args):
        raise StopIteration
    run.__globals__["ops"] = NS(cp_gather_indexer_k_quant_cache=stop)
    with pytest.raises(StopIteration):
        run(*args)
    assert calls == [(((40000, 64), "u8"), ((40000, 4), "u8"))]


def test_s2_capacity_cpu():
    # Execute the builder through its pre-launch guard, even without Triton.
    cls = MLA / "sparse_swa.py"
    writes = []
    def stop(*args, **kwargs):
        raise StopIteration
    class Buffer:
        shape = (4, 1, 128)
        def __getitem__(self, key):
            return self
        def __setitem__(self, key, value):
            writes.append((key, value))
    buf = Buffer()
    m = NS(seq_lens=None, seq_lens_cpu_upper_bound=None, query_start_loc=None,
           query_start_loc_cpu=None, block_table_tensor=None, slot_mapping=buf,
           causal=True, token_to_req_indices=lambda b: b)
    b = NS(decode_threshold=1, token_to_req_indices=buf, is_valid_token=buf,
           no_replay_start=None, window_size=128, decode_swa_indices=buf,
           decode_swa_lens=buf, block_size=32)
    b.noncausal_index_width = 256
    b.decode_swa_indices_noncausal = Buffer()
    b.is_dspark = True
    m.mm_req_doc_ranges = None
    b.max_image_tokens = 0
    b._build_deepseek_v4_metadata = stop
    for causal in (True, False):
        m.causal = causal
        for n, error in [(4, StopIteration), (5, AssertionError), (0, StopIteration)]:
            writes.clear()
            run = function(cls, "build", split_decodes_and_prefills=lambda *a, **kw: (n, 0, n, 0),
                           torch=NS(ge=lambda *a, **kw: None),
                           _COMPUTE_SWA_INDICES_AND_LENS_KERNEL=stop,
                           _COMPUTE_DSPARK_NONCAUSAL_SWA_INDICES_KERNEL=stop)
            with pytest.raises(error):
                run(b, 0, m)
            assert writes == ([] if n == 5 else [(slice(n, None), 0)])
        if not m.causal:
            b.decode_swa_indices_noncausal.shape = (3, 1, 256)
            n = 4
            with pytest.raises(AssertionError):
                run(b, 0, m)


@gpu
def test_g2_import_overlay():
    import importlib.util
    import subprocess
    import sys
    # A fresh interpreter cannot satisfy imports from pytest's module cache.
    # Allow only the selected package root and isolated interpreter site paths.
    root = Path(importlib.util.find_spec("vllm").origin).resolve().parents[1]
    modules = {".".join(path.relative_to(SRC.parent).with_suffix("").parts): str(path)
               for path in OVERLAYS}
    dropped = ("host_kv_" "offload", "ep_" "collectives", "_dsv41_" "swa_ops")
    script = """
import importlib, sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
class Absent:
    def find_spec(self, fullname, *args):
        if fullname.split('.')[-1] in dropped:
            raise ModuleNotFoundError(fullname)
sys.meta_path.insert(0, Absent())
import torch
for name, path in modules.items():
    loaded = importlib.import_module(name)
    assert Path(loaded.__file__).read_bytes() == Path(path).read_bytes(), name
for op in stock:
    assert getattr(torch.ops._C, op).default is not None
"""
    prelude = f"modules={modules!r}\ndropped={dropped!r}\nstock={STOCK_OPS!r}\n"
    subprocess.run([sys.executable, "-I", "-B", "-c", prelude + script, str(root)], check=True)


def test_gather_lifetime_and_agreement(monkeypatch):
    import builtins
    import gc
    from weakref import WeakKeyDictionary

    class Group:
        world_size = 4
        device = "cuda:0"
        def __init__(self):
            self.device_group = object()
            self.cpu_group = object()

    columns, indexer = AMP / "columns.py", AMP / "indexer.py"
    group = Group()
    topology = "pcie"
    mismatch = False
    built = []
    def construct(pg, size, cap, device, **kwargs):
        assert pg is group.device_group and device == group.device
        built.append((pg, size, cap))
        return object()

    def vote(plans, plan, group):
        plans[:] = [plan] * 4
        if mismatch:
            plans[3] = (*plan[:-1], "different capacity")

    boxes, decode = WeakKeyDictionary(), WeakKeyDictionary()
    common = dict(get_tp_group=lambda: group, MAX_ROWS=192, FRAGMENT_BYTES=16,
                  ampere_peer_topology=lambda: topology,
                  supports_ampere_all_gather=lambda t: t in ("pcie", "nvlink"),
                  default_ampere_ag_capacity=lambda t, size, rows: rows,
                  AmpereAllGather=construct,
                  current_platform=NS(is_device_capability=lambda n: n == 80),
                  _mailboxes=function(columns, "_mailboxes", _gathers=boxes),
                  _column_gather_max_row_bytes=function(columns, "_column_gather_max_row_bytes", os=os),
                  _agree_gather_plan=function(columns, "_agree_gather_plan",
                                              torch=NS(distributed=NS(all_gather_object=vote))))
    supported = function(columns, "supports_column_gathers", **common)
    init = function(columns, "init_column_gathers", **common)
    ready = function(columns, "column_gathers_ready", **common)
    lookup = function(indexer, "_decode_gather", _ampere_all_gathers=decode)
    def imports(name, *args):
        if name == "__future__":
            return builtins.__import__(name, *args)
        assert name in ("all_gather", "all_reduce", "columns")
        return NS(**common)
    init_decode = function(indexer, "init_ampere_all_gather",
                           get_tp_group=lambda: group, _ampere_all_gathers=decode,
                           __builtins__=dict(vars(builtins), __import__=imports))
    cfg = NS(parallel_config=NS(tensor_parallel_size=4),
             model_config=NS(hf_config=NS(index_topk=512)),
             compilation_config=NS(max_cudagraph_capture_size=192))
    key = "VLLM_DSV41_AMPERE_COLUMN_GATHER_MAX_ROW_BYTES"
    monkeypatch.delenv(key, raising=False)
    for topology in ("pcie", "pcie_node", None, "nvlink"):
        group = Group()
        gc.collect()
        assert not boxes and not decode
        assert not ready() and lookup(group) is None
        eligible = topology in ("pcie", "nvlink")
        assert supported(cfg) == eligible
        built.clear()
        init([64, 2048, 17])
        init_decode(cfg)
        assert [size for _, size, _ in built] == ([64, 2048, 2048] if eligible else [])
        assert ready() == eligible and (lookup(group) is not None) == eligible
    monkeypatch.setenv(key, "64")
    init([2048])
    init_decode(cfg)
    assert list(common["_mailboxes"](group)) == [64] and lookup(group) is None
    topology = "pcie_node"
    init([64])
    init_decode(cfg)
    assert not ready() and lookup(group) is None
    topology = "nvlink"
    monkeypatch.setenv(key, "invalid")
    for call, arg in ((init, [2048]), (init_decode, cfg)):
        with pytest.raises(ValueError):
            call(arg)
    monkeypatch.delenv(key)
    mismatch = True
    built.clear()
    for call, arg in ((init, [2048]), (init_decode, cfg)):
        with pytest.raises(RuntimeError, match="Inconsistent TP gather plans"):
            call(arg)
    assert not built and not ready() and lookup(group) is None


@pytest.mark.parametrize("backend", ["auto", "persistent"])
def test_decode_workspace_policy(backend):
    # Stop at the score producer, before any CUDA calls.
    lane = object()
    def score(*args, **kwargs):
        assert kwargs["out_workspace"] is (lane if backend == "auto" else None)
        raise StopIteration
    run = function(AMP / "indexer.py", "_decode_rows_topk", os=os,
                   torch=NS(float32="fp32"), envs=NS(VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=1),
                   current_workspace_manager=lambda: NS(fits=lambda *a: True,
                                                       get_simultaneous=lambda *a: (lane,)),
                   logits_kernels=NS(paged_mqa_logits=score))
    class View:
        def __getitem__(self, key):
            return self
        def reshape(self, *a):
            return self
        def contiguous(self):
            return self
    t = View()
    d = NS(seq_lens=t, block_table=t, write_max_decode_len=1, decode_is_uniform=False)
    with pytest.raises(StopIteration):
        run(d, t, t, t, t, 512, 8192, 8192, t, None, 0, False, backend, 0, 1, 1)


@gpu
@pytest.mark.parametrize("backend", ["auto", "persistent"])
@pytest.mark.parametrize("rows", [1, 17, 32, 33])
def test_decode_selector_bytes(monkeypatch, backend, rows):
    from vllm.model_executor.layers import indexer_topk
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import indexer as ix
    from vllm.v1.worker import workspace

    width = 8192
    # One MiB holds exactly 32 rows. A 33rd row enters the small-batch path.
    lane = torch.empty(max(1 << 20, ix.RADIX_TOPK_WORKSPACE_SIZE),
                       dtype=torch.uint8, device="cuda")
    requests = []
    def acquire(*specs):
        (shape, dtype), = specs
        requests.append(dtype)
        return (lane.view(dtype)[:math.prod(shape)].view(shape),)
    manager = NS(fits=lambda *specs: True, get_simultaneous=acquire)
    for module in (ix, workspace, indexer_topk):
        monkeypatch.setattr(module, "current_workspace_manager", lambda: manager, raising=False)
    monkeypatch.setenv("VLLM_DSV41_DECODE_LOGITS_CHUNK", "1")
    monkeypatch.setattr(ix, "envs", NS(VLLM_SPARSE_INDEXER_MAX_LOGITS_MB=1))
    q, scales, cache, weights = queries(rows, width//64)
    d = NS(seq_lens=ints([[width]]*rows), write_max_decode_len=1, decode_is_uniform=False,
           block_table=ints([list(range(width//64))]*rows))
    maxima = torch.arange(width, 0, -1, dtype=torch.float32, device="cuda")
    original = ix.logits_kernels.paged_mqa_logits
    sizes = []
    def scored(*args, **kwargs):
        logits = original(*args, **kwargs)
        sizes.append(len(logits))
        start, end = logits.data_ptr(), logits.data_ptr() + logits.nbytes
        base = lane.data_ptr()
        if backend == "persistent":
            assert end <= base or start >= base + lane.nbytes
        else:
            assert start == base
        return logits.copy_(maxima)
    monkeypatch.setattr(ix.logits_kernels, "paged_mqa_logits", scored)
    def run():
        out = poison(rows, 512)
        ix._decode_rows_topk(d, cache, q, scales, weights, 512, width, width,
                             out, None, 0, False, backend, 0, rows, rows)
        return out
    expected = maxima.topk(512).indices.int().sort().values.expand(rows, -1)
    assert torch.equal(run().sort(1).values, expected)
    assert sizes == ([32, 1] if rows == 33 else [rows])
    if backend == "persistent" and rows in (1, 33):
        assert torch.uint8 in requests, "radix scratch path was not exercised"
    graph, out = capture(run)
    out.fill_(BAD)
    graph.replay()
    assert torch.equal(out.sort(1).values, expected)


@gpu
@pytest.mark.parametrize("length", [262144, 262145, 524288, 1048576])
def test_i6_separate_forward(monkeypatch, length):
    """Run the real planner, remapping and forward loop with scalar KV records."""
    from vllm.v1.attention.backends.mla import flashmla_sparse as flash

    lengths = torch.tensor([length, 33, 65], dtype=torch.int32)
    n = len(lengths)
    cols = (int(lengths.max()) + 63) // 64
    table = torch.zeros((n, cols), dtype=torch.int32, device="cuda")
    table[:, 0] = ints(range(n))
    common = NS(num_actual_tokens=n, seq_lens_cpu_upper_bound=lengths,
                seq_lens=lengths.cuda(), query_start_loc_cpu=torch.arange(n+1),
                block_table_tensor=table)
    meta = NS(num_decodes=0, num_decode_tokens=0, num_prefills=n, block_size=64,
              req_id_per_token=ints(range(n)), block_table=table)
    cfg = NS(model_config=NS(max_model_len=length),
             attention_config=NS(sparse_mla_prefill_workspace_factor=2))
    builder = NS(vllm_config=cfg, device=torch.device("cuda"), pcp_dcp_kv_gather=False)
    def gather(cache, dst, pages, offsets, count):
        for page, offset in zip(pages[:, 0].tolist(), offsets.tolist(), strict=True):
            size = int(lengths[page])
            assert offset + size <= len(dst)
            dst[offset:offset+size, 0] = torch.arange(size, device="cuda") + page*2000000
    monkeypatch.setattr(flash.ops, "cp_gather_and_upconvert_fp8_kv_cache", gather)
    def read(q, kv, ids, counts, out):
        assert (ids >= 0).all()
        return kv[ids[:, 0].long()], None
    impl = NS(index_group=None, pcp_dcp_kv_gather=False, kv_cache_dtype="fp8_ds_mla",
              workspace_specs=(), _bf16_flash_mla_kernel=read)
    def run():
        cap = flash.get_prefill_workspace_size(cfg)
        meta.fp8_extra_metadata = flash.FlashMLASparseMetadataBuilder._build_fp8_separate_prefill_decode(
            builder, common, meta)
        ws = torch.empty((cap, 1), device="cuda")
        q = torch.empty((n, 1), device="cuda")
        wm = NS(get_simultaneous=lambda: (None, ws, q, torch.empty_like(q)))
        monkeypatch.setattr(flash, "current_workspace_manager", lambda: wm)
        ids = (lengths.cuda()[:, None]-1).expand(n, 512).contiguous()
        return flash.FlashMLASparseImpl._forward_fp8_kv_separate_prefill_decode(
            impl, q, table, ids, meta)[0]
    actual = run()
    assert len(meta.fp8_extra_metadata.prefill.chunks) == 2
    cfg.model_config.max_model_len = int(lengths.sum())
    assert torch.equal(actual, run())
    assert actual.flatten().tolist() == [length-1, 2000032, 4000064]


def test_vision_partial_migration():
    restore = function(VISION, "_restore_cpu")
    run = function(VISION, "_run_stage", _restore_cpu=restore)
    moves = []
    def transfer(device):
        moves.append(device)
        raise RuntimeError("partial move")
    stage = NS(to=transfer, cpu=lambda: moves.append("retry"))
    with pytest.raises(RuntimeError, match="partial move"):
        run(True, stage, NS(device="cuda:0", is_cuda=False))
    assert moves == ["cuda:0", "cpu", "retry"]
    offload = function(VISION, "offload_vision_to_cpu")
    for failing in ("vit", "aligner"):
        moves.clear()
        def move(name):
            moves.append(name)
            if name == failing:
                raise RuntimeError(name)
        with pytest.raises(RuntimeError, match=failing):
            offload(NS(offload_to_cpu=lambda: move("vit")), NS(offload_to_cpu=lambda: move("aligner")))
        assert moves == ["vit", "aligner"]


def vision_pair(monkeypatch):
    """Use small registered CUDA stages without requiring a distributed launcher."""
    from vllm.models.deepseek_v4.common import vision as v
    nn = torch.nn

    class Linear(nn.Linear):
        def __init__(self, inputs, outputs, bias, **kwargs):
            super().__init__(inputs, outputs, bias)
        def forward(self, x):
            return super().forward(x), None

    class Block(nn.Module):
        def __init__(self, config, **kwargs):
            super().__init__()
            self.attn = NS(attn=NS(attn_backend=None))
            self.scale = nn.Parameter(torch.randn(config.vision_dim))
            self.register_buffer("shift", torch.randn(config.vision_dim))
        def forward(self, x, cos, sin):
            assert cos.device == sin.device == self.shift.device == x.device
            return x*self.scale + self.shift

    for name in ("ReplicatedLinear", "ColumnParallelLinear", "RowParallelLinear"):
        monkeypatch.setattr(v, name, Linear)
    monkeypatch.setattr(v, "DeepseekV4VisionBlock", Block)
    monkeypatch.setattr(v, "is_vit_use_data_parallel", lambda n: True)
    cfg = NS(vision_patch_size=2, vision_dim=128, vision_n_heads=2, vision_n_layers=1,
             vision_rope_theta=10000., vision_downsample_ratio=2, hidden_size=64)
    vit, aligner = v.DeepseekV4ViT(cfg), v.DeepseekV4Aligner(cfg)
    return v, vit.cuda(), aligner.cuda()


@gpu
@pytest.mark.parametrize("normalize", [False, True])
def test_vision_residency(monkeypatch, normalize):
    import gc
    monkeypatch.setenv("VLLM_DSV41_OFFLOAD_VISION_EMBED", "1")
    v, vit, aligner = vision_pair(monkeypatch)
    if normalize:
        from vllm.config import VllmConfig, set_current_vllm_config

        with set_current_vllm_config(VllmConfig()):
            vit.enable_mm_device_normalize()
        vit.cuda()
    grids = [[2+i%3, 2+i%4] for i in range(16)]
    patches = torch.randint(0, 256, (sum(h*w for h, w in grids), 3, 2, 2),
                            device="cuda", dtype=torch.uint8)
    if not normalize:
        patches = patches.float()/127.5 - 1

    def encode(n):
        return v.encode_images(vit, aligner, patches[:sum(h*w for h, w in grids[:n])], grids[:n])
    def resident_cpu():
        for tower in (vit, aligner):
            assert all(t.device.type == "cpu" for t in (*tower.parameters(), *tower.buffers()))
    def allocated():
        gc.collect()
        torch.cuda.synchronize()
        return torch.cuda.memory_allocated()
    def compare(n):
        for actual, ref in zip(encode(n), expected[:n], strict=True):
            assert actual.is_cuda and torch.isfinite(actual).all()
            torch.testing.assert_close(actual.cpu(), ref)
        resident_cpu()

    with torch.inference_mode():
        expected = [x.cpu() for x in encode(16)]
        with monkeypatch.context() as patch:
            def fail_cpu(device):
                aligner.w1.cpu()
                raise RuntimeError("partial CPU move")
            patch.setattr(aligner, "to", fail_cpu)
            with pytest.raises(RuntimeError, match="partial CPU move"):
                v.offload_vision_to_cpu(vit, aligner)
            resident_cpu()
        v.offload_vision_to_cpu(vit, aligner)
        compare(16)
        baseline = allocated()
        for n in range(1, 17):
            compare(n)
        assert allocated() == baseline
        for stage in (vit.patch_embed, vit.blocks[0], vit.norm, aligner.w1, aligner.w2):
            with monkeypatch.context() as patch:
                original = stage.forward
                calls = 0
                def fail_last(*args):
                    nonlocal calls
                    calls += 1
                    if calls == 16:
                        raise RuntimeError("image 16")
                    return original(*args)
                patch.setattr(stage, "forward", fail_last)
                with pytest.raises(RuntimeError, match="image 16"):
                    encode(16)
                resident_cpu()
            compare(1)
        with monkeypatch.context() as patch:
            block = vit.blocks[0]
            move = block.to
            def partial(device):
                if device != "cpu":
                    block.shift = block.shift.to(device)
                    raise RuntimeError("partial H2D")
                return move(device)
            patch.setattr(block, "to", partial)
            with pytest.raises(RuntimeError, match="partial H2D"):
                encode(1)
        compare(16)
        assert allocated() == baseline

        # Reject capture before the first weight transfer of either tower.
        hidden = torch.randn(4, 128, device="cuda")
        for tower, data, first in ((vit, patches[:4], vit.patch_embed), (aligner, hidden, aligner.w1)):
            with monkeypatch.context() as patch:
                patch.setattr(first, "to", lambda *a: pytest.fail("transfer during capture"))
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    hidden.add_(1)
                    with pytest.raises(RuntimeError, match="eager encoder"):
                        tower(data, 2, 2)
            resident_cpu()


@gpu
def test_thin_woa(monkeypatch):
    from unittest.mock import Mock
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.attention import (
        DeepseekV41AmpereAttention as Attention,
    )
    from vllm.v1.attention.ops import dsv41_thin_woa as ops
    groups, rank, k = 2, 1024, 4096
    weight = torch.randn(groups*rank, k, dtype=torch.bfloat16, device="cuda") / k**0.5
    layer = NS(wo_a=NS(weight=weight), n_local_groups=groups, o_lora_rank=rank,
               _wo_b_proj=lambda z, out: out.copy_(z))
    spy = Mock(wraps=ops.thin_woa)
    monkeypatch.setattr(ops, "thin_woa", spy)
    for rows in (1, 7, 16):
        x = torch.randn(rows, groups, k, dtype=weight.dtype, device="cuda")
        ref = torch.einsum("mgk,gnk->mgn", x.float(), weight.view(groups, rank, k).float())
        for enabled in ("0", "1"):
            monkeypatch.setenv("VLLM_DSV41_THIN_WOA", enabled)
            out = torch.full((rows, groups*rank), torch.nan, dtype=x.dtype, device=x.device)
            actual = Attention._o_proj(layer, x, None, out=out)
            assert actual.data_ptr() == out.data_ptr()
            torch.testing.assert_close(actual.float(), ref.flatten(1), atol=0.025, rtol=0.015)
    assert spy.call_count == 3


@gpu
def test_fused_wqb_idx(monkeypatch):
    from vllm.models.deepseek_v41 import attention as a
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
        apply_mxfp8_marlin_linear,
        prepare_mxfp8_layer_for_marlin,
    )
    from vllm.model_executor.kernels.linear.mxfp8.marlin import MarlinMxfp8LinearKernel
    from vllm.model_executor.kernels.linear.mxfp8 import dsv41_dense_mxfp8
    from vllm.model_executor import utils

    monkeypatch.setenv("VLLM_DSV41_FUSED_WQB_IDX", "1")
    monkeypatch.setattr(utils, "is_weights_pre_processed", lambda: False)
    k, n1, n2 = 512, 512, 256
    workspace = torch.zeros(1 << 20, dtype=torch.int32, device="cuda")
    def projection(n, byte):
        mod = torch.nn.Module()
        mod.quant_method = NS(kernel=object.__new__(MarlinMxfp8LinearKernel))
        mod.input_size_per_partition, mod.output_size_per_partition = k, n
        mod.workspace = workspace
        mod.weight = torch.nn.Parameter(
            torch.full((n, k), byte, device="cuda", dtype=torch.uint8).view(torch.float8_e4m3fn),
            requires_grad=False,
        )
        mod.weight_scale = torch.nn.Parameter(
            torch.full((n, k // 32), 127, device="cuda", dtype=torch.uint8),
            requires_grad=False,
        )
        prepare_mxfp8_layer_for_marlin(mod)
        return mod
    main, index = projection(n1, 0x28), projection(n2, 0x38)
    layer = NS(wq_b=main, indexer=NS(wq_b=index), _wq_b_idx_fused=False)
    x = torch.randn(7, k, device="cuda", dtype=torch.bfloat16)
    def separate(mod):
        return apply_mxfp8_marlin_linear(input=x, weight=mod.weight, weight_scale=mod.weight_scale,
                                         workspace=workspace, size_n=mod.output_size_per_partition,
                                         size_k=k, bias=None)
    refs = separate(main), separate(index)
    # Isolate the Marlin path from optional dense-kernel autotuning.
    monkeypatch.setattr(dsv41_dense_mxfp8, "prepare", lambda holder: None)
    a.DeepseekV4Attention.process_weights_after_loading(layer)
    assert layer._wq_b_idx_fused and main.weight.numel() == index.weight.numel() == 0
    outputs = a.DeepseekV4Attention._wq_b_idx_proj(layer, x)
    for actual, ref in zip(outputs, refs, strict=True):
        assert actual.is_contiguous() and torch.isfinite(actual).all() and actual.any()
        torch.testing.assert_close(actual, ref, rtol=0.02, atol=0.02)
