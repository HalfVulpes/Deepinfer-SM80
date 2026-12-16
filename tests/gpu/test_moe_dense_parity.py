# SPDX-License-Identifier: Apache-2.0
"""Run with python3 -m pytest -v tests/gpu/test_moe_dense_parity.py.

Requires the patched vLLM container and both local extensions. A missing
extension on an Ampere worker is a failure. No model downloads are needed.
"""
import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ampere = torch.cuda.is_available() and torch.cuda.get_device_capability() in ((8, 0), (8, 6))
if os.getenv("DSV41_REQUIRE_AMPERE") == "1" and not ampere:
    raise RuntimeError("Ampere CI requires a visible SM80 or SM86 device")
gpu = pytest.mark.skipif(
    not ampere,
    reason="requires SM80 or SM86",
)
BF = torch.bfloat16
K = 5120
MOE_M = (0, 1, 2, 3, 5, 6, 7, 8, 9, 15, 16, 17, 32, 48, 49, 63, 64, 65, 127, 128, 192, 193)
DENSE_M = (1, 2, 3, 4, 5, 6, 7, 8, 9, 16, 17, 24, 25, 32, 33, 48, 49, 63, 64, 65, 96, 127, 128, 192)
TP4 = (
    (5120, 1792), (1280, 8192), (1280, 4096), (1280, 12288),
    (2048, 5120), (5120, 1152), (576, 5120), (15360, 5120),
    (5120, 1536), (6144, 6400),
)
ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "vllm" if (ROOT / "vllm/model_executor").is_dir() else ROOT / "vllm_sm80_deepinfer/vllm"


@pytest.fixture(autouse=True)
def configure(monkeypatch, request):
    if request.node.get_closest_marker("skipif"):
        if "LOCAL_RANK" in os.environ:
            torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        import vllm.config as config

        engine = SimpleNamespace(model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="deepseek_v41")))
        monkeypatch.setattr(config, "get_current_vllm_config_or_none", lambda: engine)
    for key in ("DSV4_MXFP4_DQ", "DSV4_MXFP4_FUSED_ACT", "DSV41_FAST_GATE_TOPK",
                "DSV41_MOE_PREFILL_SPLIT", "DSV41_PREFILL_MXFP8_CUBLAS",
                "DSV41_MARLIN_CLEAN_REPACK", "DSV4_CUDA_DET_ALIGN", "DSV4_FAST_DET_MOE_ALIGN"):
        monkeypatch.setenv("VLLM_" + key, "0")
    monkeypatch.setenv("VLLM_DSV41_DENSE_SPLITK_M8", "1")
    monkeypatch.setenv("VLLM_DSV4_MXFP4_BM16_MIN_TOKENS", "64")
    monkeypatch.setenv("VLLM_DSV4_MXFP4_DECODE", "1")
    monkeypatch.setenv("VLLM_DSV41_DENSE_MXFP8_DECODE", "1")
    monkeypatch.setenv("VLLM_MXFP8_EMULATION_DEQUANT_AT_LOAD", "0")
    monkeypatch.setenv("VLLM_DSV41_MOE_SPLIT_ALIGN_CUDA", "1")
    monkeypatch.setenv("VLLM_DSV41_DENSE_KSPLIT_NOBAR", "0")
    monkeypatch.setenv("VLLM_DSV4_MXFP4_DECODE_MAX_TOKENS", "192")
    for key in ("W13_CFG", "W2_CFG"):
        monkeypatch.delenv("VLLM_DSV4_MXFP4_TP4_" + key, raising=False)
    torch.manual_seed(1729)


def parity(got, ref):
    assert got.shape == ref.shape
    assert torch.isfinite(got).all() and torch.isfinite(ref).all()
    if not got.numel():
        return
    a, b = got.float(), ref.float()
    # Scale the absolute bound by signal RMS for near-zero cancellation.
    rms = b.square().mean().sqrt().item()
    assert ((a - b).abs() <= max(1e-7, 0.04 * rms) + 0.035 * b.abs()).float().mean().item() >= 0.999
    torch.testing.assert_close(a, b, rtol=0.05, atol=max(1e-7, 0.15 * rms))
    if rms:
        assert torch.nn.functional.cosine_similarity(a.flatten(), b.flatten(), dim=0) > 0.9995
    else:
        assert not a.count_nonzero()


@pytest.fixture(scope="module", params=(576, 2304))
def experts(request):
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
        rand_marlin_weight_mxfp4_like,
    )

    torch.manual_seed(431)
    ni = request.param

    def pack(n, k):
        raw = torch.empty(n, k, device="cuda", dtype=BF)
        triples = [rand_marlin_weight_mxfp4_like(raw, 32) for _ in range(8)]
        return tuple(torch.stack(items).contiguous() for items in zip(*triples))

    r1, w1, s1 = pack(2 * ni, K)
    r2, w2, s2 = pack(K, ni)
    return SimpleNamespace(ni=ni, r1=r1, w1=w1, s1=s1, r2=r2, w2=w2, s2=s2)


def reference(x, weights, ids, p):
    out = x.new_zeros((*ids.shape, K))
    hidden = x.new_zeros((*ids.shape, p.ni))
    for e in range(8):
        rows, slots = torch.where(ids == e)
        if not rows.numel():
            continue
        gate, up = (x[rows] @ p.r1[e]).float().chunk(2, dim=-1)
        h = torch.nn.functional.silu(gate.clamp(max=10)).to(BF) * up.clamp(-10, 10).to(BF)
        hidden[rows, slots] = h
        out[rows, slots] = ((h @ p.r2[e]).float() * weights[rows, slots, None]).to(BF)
    return hidden, out


@pytest.mark.parametrize("m", MOE_M)
@gpu
def test_decode(experts, m, monkeypatch):
    from vllm.model_executor.layers.fused_moe import dsv4_mxfp4_decode as dec
    from vllm.model_executor.layers.fused_moe.activation import (
        ApplyMoEActivationConfig, MoEActivation,
    )
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        _moe_align_block_size_deterministic,
    )
    from vllm.scalar_type import scalar_types

    p = experts
    x = torch.randn(m, K, device="cuda", dtype=BF)
    ids = torch.arange(6, device="cuda", dtype=torch.int32).repeat(m, 1)
    ids[::2, -2:] = ids.new_tensor([-1, 8])
    ids[2::5] = -1
    weights = torch.rand(m, 6, device="cuda").softmax(-1)
    valid = (ids >= 0) & (ids < 8)
    cfg = ApplyMoEActivationConfig(clamp_limit=10.0)
    qt = scalar_types.float4_e2m1f
    h_ref, y_ref = reference(x, weights, ids, p)
    slots = ids.numel()
    order = ids.new_empty(slots + 8 * 8)
    blocks = ids.new_empty(order.numel() // 8)
    count = ids.new_empty(1)
    _moe_align_block_size_deterministic(ids, 8, 8, order, blocks, count, None)
    h = x.new_empty(slots, p.ni)
    buf = x.new_empty(slots, max(K, 2 * p.ni))

    def run():
        h.fill_(float("nan"))
        buf.fill_(float("nan"))
        return dec.try_run(
            hidden_states=x, w1=p.w1, w2=p.w2, w1_scale=p.s1, w2_scale=p.s2,
            topk_ids=ids, topk_weights=weights, quant_type=qt, bias1=None, bias2=None,
            global_scale1=None, global_scale2=None, activation=MoEActivation.SILU,
            activation_config=cfg, sorted_token_ids=order, expert_ids=blocks,
            num_tokens_post_padded=count, intermediate_cache13=buf, intermediate_cache2=h,
        )

    if m in (0, 193):
        assert run() is None

        def fallback():
            return fused_marlin_moe(
                x, p.w1, p.w2, None, None, p.s1, p.s2, weights, ids, qt.id,
                activation_config=cfg,
            )

        y = fallback().clone()
        parity(y, y_ref.sum(1))
        y2 = fallback()
        parity(y2, y_ref.sum(1))
        torch.testing.assert_close(
            y.float(),
            y2.float(),
            rtol=0.01,
            atol=max(1e-4, 0.02 * y_ref.sum(1).float().square().mean().sqrt().item()),
        )
        return

    if p.ni == 576:
        native = dec._ops2()
        calls = []

        class Trace:
            def __getattr__(self, name):
                calls.append(name)
                return getattr(native, name)

        monkeypatch.setattr(dec, "_ops2", lambda: Trace())

    # Exercise BM8 dynamic splitting and forced BM16 even for M=1.
    for threshold in ((-1, 0, 1) if p.ni == 576 else (-1,)):
        monkeypatch.setenv("VLLM_DSV4_MXFP4_BM16_MIN_TOKENS", str(threshold))
        monkeypatch.setenv("VLLM_DSV4_MXFP4_DQ", "3" if threshold >= 0 else "0")
        monkeypatch.setenv("VLLM_DSV4_MXFP4_FUSED_ACT", "1" if threshold >= 0 else "0")
        if p.ni == 576:
            calls.clear()
        result = run()
        if p.ni == 576:
            assert calls.count("gemm_bm_ep" if threshold == 1 else "gemm") == 2
        assert result is not None and not result[1]
        y = result[0].view_as(y_ref).clone()
        active = h.view_as(h_ref)[valid].clone()
        parity(active, h_ref[valid])
        parity(y, y_ref)
        parity(y.sum(1), y_ref.sum(1))
        assert not y[~valid].count_nonzero()
        assert torch.equal(y, run()[0].view_as(y))
        assert torch.equal(active, h.view_as(h_ref)[valid])


@pytest.mark.parametrize("m", (1, 17, 128, 192))
@gpu
def test_padding_and_alignment(m, monkeypatch):
    from vllm.model_executor.layers.fused_moe import fast_det_align
    from vllm.model_executor.layers.fused_moe import dsv4_mxfp4_decode as dec
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        _moe_align_block_size_deterministic,
    )
    from vllm.model_executor.layers.fused_moe.router.dsv4_topk import dsv4_topk

    monkeypatch.setenv("VLLM_DSV41_FAST_GATE_TOPK", "0")
    mask = torch.arange(m, device="cuda") % 3 == 0
    logits = torch.randn(m, 384, device="cuda")
    w, ids = dsv4_topk(logits, logits.new_zeros(384), torch.int32, 1.0, is_padding=mask)
    assert (ids[mask] == -1).all() and not w[mask].count_nonzero()
    ids[1::4, 0] = 384
    ids[1::4, 1] = -9

    def buffers():
        return tuple(ids.new_empty(n) for n in (ids.numel() + 384 * 8, ids.numel() // 8 + 384, 1))

    ref, actual = buffers(), buffers()
    _moe_align_block_size_deterministic(ids, 384, 8, *ref, None)
    assert fast_det_align.try_align(ids, 384, 8, *actual, None)
    assert all(torch.equal(a, b) for a, b in zip(actual, ref))
    if ids.numel() <= 1024:
        actual = buffers()
        dec._ops2().align_ep(ids, None, 384, 384, 8, *actual)
        assert all(torch.equal(a, b) for a, b in zip(actual, ref))


@gpu
def test_split_lists_memory():
    from vllm.model_executor.layers.fused_moe import dsv4_mxfp4_decode as dec
    from vllm.model_executor.layers.fused_moe import moe_prefill as pp

    dec._ops()
    assert pp._get_split_align_op() is not None
    ids = torch.randint(-1, 386, (8192, 6), device="cuda", dtype=torch.int32)
    ids[:, 0] = 0
    pp.lists(ids)
    table = pp._TABLES[ids.device]
    for m in (0, 512, 682, 683, 8192):
        batch = ids[:m].flatten()
        seen = []
        for bs, order, experts, count in pp.lists(batch):
            n = int(count)
            assert 0 <= n <= order.numel() and n % bs == 0
            rows = order[:n]
            assert ((rows >= 0) & (rows <= batch.numel())).all()
            keep = rows < batch.numel()
            expected = experts[:n // bs].repeat_interleave(bs)
            assert torch.equal(batch[rows[keep]], expected[keep])
            seen.append(rows[keep])
        valid = torch.where((batch >= 0) & (batch < 384))[0].int()
        assert torch.equal(torch.cat(seen).sort().values, valid)

    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    samples = []
    for i in range(200):
        pp.lists(ids[:512 + (i * 37) % 7681])
        torch.cuda.synchronize()
        samples.append(torch.cuda.memory_allocated())
        assert pp._TABLES[ids.device] is table
    assert max(samples) <= baseline, (baseline, samples[::20])


@pytest.mark.parametrize("k,n", (*TP4, (1280, 20480)))
@gpu
def test_dense(k, n):
    from vllm.model_executor.kernels.linear.mxfp8 import dsv41_dense_mxfp8 as dense
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
        prepare_mxfp8_layer_for_marlin,
    )

    raw = torch.randint(0, 256, (n, k), device="cuda", dtype=torch.uint8)
    raw[(raw & 127) == 127] = 0
    scales = torch.randint(96, 135, (n, k // 32), device="cuda", dtype=torch.uint8)
    layer = torch.nn.Module()
    layer.input_size_per_partition, layer.output_size_per_partition = k, n
    layer.weight = torch.nn.Parameter(raw.view(torch.float8_e4m3fn), requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(scales, requires_grad=False)
    ref = (layer.weight.float().view(n, -1, 32) *
           torch.exp2(scales.float() - 127).unsqueeze(-1)).reshape(n, k).to(BF)
    prepare_mxfp8_layer_for_marlin(layer)
    dense.prepare(layer)
    assert layer._dense_mxfp8_ok
    assert layer.weight.nbytes == n * k
    for m in (0, *DENSE_M, 193):
        x = torch.randn(m, k, device="cuda", dtype=BF)

        def run():
            if k == 1280 and n in (12288, 20480):
                pair = dense.try_apply_split(x, layer.weight, layer.weight_scale, n - 4096, 4096, k, prepared_layer=layer)
                if pair is None:
                    return None
                assert [t.shape for t in pair] == [(m, n - 4096), (m, 4096)]
                return torch.cat(pair, dim=-1)
            return dense.try_apply(x, layer, n, k, None)

        y = run()
        if m in (0, 193):
            assert y is None
            if m == 193:
                from vllm.model_executor.kernels.linear.mxfp8.marlin import MarlinMxfp8LinearKernel
                fallback = MarlinMxfp8LinearKernel.apply_weights(None, layer, x)
                parity(fallback, x @ ref.T)
            continue
        assert y is not None, (m, k, n)
        saved = y.clone()
        assert torch.equal(saved, run())
        parity(saved, x @ ref.T)


@pytest.mark.parametrize("exponent", (0, 1, 127, 128, 129, 134, 135, 254, 255))
@gpu
def test_scale_guards(exponent):
    from vllm.model_executor.kernels.linear.mxfp8 import dsv41_dense_mxfp8 as dense
    from vllm.model_executor.layers.fused_moe import dsv4_mxfp4_decode as dec

    s = torch.full((8,), exponent, dtype=torch.uint8, device="cuda")
    assert dense.layer_ok(s) == (1 <= exponent <= 134)
    assert dec._scales_ok(s, 128) == (exponent <= 128)
    assert dec._scales_ok(s, 254) == (1 <= exponent <= 254)
    if exponent == 255:
        # Exercise the production loader as well as the isolated predicates.
        layer, _ = packed_dense(1280, 8192, exponent)
        assert not layer._dense_mxfp8_ok
        return
    # All E2M1 nibbles 0x2 encode +1. Scale the one-hot input inversely
    # at the upper endpoint so the mathematical output stays finite.
    ops = dec._ops2()
    ids = torch.zeros(1, dtype=torch.int32, device="cuda")
    order, blocks, count = (ids.new_empty(n) for n in (8, 1, 1))
    ops.align(ids, 1, 8, order, blocks, count)
    x = torch.zeros((1, K), device="cuda", dtype=BF)
    x[0, 0] = 2.0 ** ({0: 100, 1: 28, 127: 28, 254: -20}.get(exponent, 0))
    packed = ids.new_full((1, 320, 2304), 0x22222222)
    scale = s.new_full((1, 160, 1152), exponent)
    part = torch.full((4, 1, 1152), float("nan"), device="cuda", dtype=torch.float32)
    ctr, sync = ids.new_zeros(2), ids.new_zeros(256)
    splits = ops.gemm(x, packed, scale, order, blocks, count, x.new_ones(1, dtype=torch.float32),
                      1, 1, K, 1152, True, 2, 0 if exponent == 0 else 3, False,
                      0.0, 0, ctr, sync, part, x.new_empty(0))
    assert splits == 4 and torch.isfinite(part).all()
    expected = float(x[0, 0]) * 2.0 ** (exponent - 127)
    assert (part.sum(0) == expected).all()


@gpu
def test_other_model(monkeypatch):
    import vllm.config as config
    from vllm.model_executor.layers.fused_moe import dsv4_mxfp4_decode as dec

    hf = SimpleNamespace(model_type="gpt_oss")
    other = SimpleNamespace(model_config=SimpleNamespace(hf_config=hf))
    monkeypatch.setattr(config, "get_current_vllm_config_or_none", lambda: other)
    assert not dec.enabled()


@pytest.mark.parametrize("model,tp,ep,flag,expected", [
    ("deepseek_v41", 4, 1, "1", 576), ("other", 4, 1, "1", 640),
    ("deepseek_v41", 2, 1, "1", 640), ("deepseek_v41", 4, 2, "1", 640),
    ("deepseek_v41", 4, 1, "0", 640),
])
@gpu
def test_marlin_partition_size(monkeypatch, model, tp, ep, flag, expected):
    monkeypatch.setenv("VLLM_DSV4_MXFP4_DECODE", flag)
    import vllm.config as config
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.quantization.mxfp4 import (
        Mxfp4MoEMethod, Mxfp4MoeBackend,
    )

    hf = SimpleNamespace(model_type=model)
    engine = SimpleNamespace(model_config=SimpleNamespace(hf_config=hf))
    monkeypatch.setattr(config, "get_current_vllm_config_or_none", lambda: engine)
    method = object.__new__(Mxfp4MoEMethod)
    method.mxfp4_backend = Mxfp4MoeBackend.MARLIN
    method.moe = SimpleNamespace(activation=MoEActivation.SILU)
    parallel = SimpleNamespace(
        tp_size=tp, ep_size=ep, use_ep=ep > 1, use_deepep_ht_kernels=False,
        use_deepep_ll_kernels=False, use_deepep_v2_kernels=False, use_nixl_ep_kernels=False,
    )
    assert method.maybe_roundup_sizes(K, 576, BF, parallel) == (K, expected)


@gpu
def test_tp4_full_expert_dispatch(monkeypatch):
    """Real 384-expert indexing, dynamic splits, BM16 and both split-list GEMMs."""
    from vllm.model_executor.layers.fused_moe import moe_prefill as pp
    from vllm.model_executor.layers.fused_moe.activation import ApplyMoEActivationConfig
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp4 import (
        rand_marlin_weight_mxfp4_like,
    )
    from vllm.scalar_type import scalar_types

    from vllm.model_executor.layers.fused_moe import dsv4_mxfp4_decode as dec
    from vllm.model_executor.layers.fused_moe.experts import marlin_moe as mm

    import torch.distributed as dist

    tp4 = int(os.getenv("WORLD_SIZE", "1")) == 4
    if tp4 and not dist.is_initialized():
        dist.init_process_group("nccl")
    rank = int(os.getenv("LOCAL_RANK", "0"))
    torch.manual_seed(1729 + rank)

    def pack(n, k):
        r, w, s = rand_marlin_weight_mxfp4_like(torch.empty(n, k, device="cuda", dtype=BF), 32)
        # XOR the sign nibble for entire K tiles. Each expert has a distinct
        # 9-bit code, repeated across K. Reference signs act on inputs instead.
        codes = torch.arange(384, device="cuda", dtype=torch.int32)[:, None]
        bits = (codes >> (torch.arange(k // 16, device="cuda") % 9)) & 1
        packed = w[None] ^ (bits.int() * -2004318072)[:, :, None]  # 0x88888888
        scales = s.view(torch.uint8)[None].repeat(384, 1, 1).view(torch.float8_e8m0fnu)
        return r, packed, scales, (1 - 2 * bits).to(BF).repeat_interleave(16, 1)

    r1, w1, s1, sign1 = pack(1152, K)
    r2, w2, s2, sign2 = pack(K, 576)
    monkeypatch.setenv("VLLM_DSV41_MOE_PREFILL_SPLIT", "1")
    monkeypatch.setenv("VLLM_DSV4_MXFP4_FUSED_ACT", "1")
    monkeypatch.setenv("VLLM_DSV4_MXFP4_DQ", "3")
    calls = []
    native = dec._ops2()

    def trace(fn, label):
        def record(*args, **kwargs):
            calls.append((label, kwargs.get("size_k")))
            return fn(*args, **kwargs)
        return record

    proxy = SimpleNamespace(align_bm_ep=native.align_bm_ep,
                            gemm=trace(native.gemm, "bm8"),
                            gemm_bm_ep=trace(native.gemm_bm_ep, "bm16"))
    monkeypatch.setattr(dec, "_ops2", lambda: proxy)
    monkeypatch.setattr(pp, "split_gemm", trace(pp.split_gemm, "split"))
    monkeypatch.setattr(mm, "_fused_marlin_moe", trace(mm._fused_marlin_moe, "marlin"))
    torch.manual_seed(1729)  # Replicated activations and routes across TP ranks.
    for m, blocks in ((6, 27), (6, 28), (9, 44), (9, 45), (192, 0),
                      (193, 0), (512, 0), (1024, 0)):
        x = torch.randn(m, K, device="cuda", dtype=BF)
        ids = torch.arange(m * 6, dtype=torch.int32, device="cuda").view(m, 6)
        ids = (ids % (blocks or 384) + 383) % 384
        weights = torch.rand(m, 6, device="cuda").softmax(1)
        calls.clear()
        out = fused_marlin_moe(
            x, w1, w2, None, None, s1, s2, weights, ids,
            scalar_types.float4_e2m1f.id,
            activation_config=ApplyMoEActivationConfig(clamp_limit=10.0),
        )
        if m <= 192:
            assert calls == [("bm8" if m < 64 else "bm16", None)] * 2
        else:
            assert calls == [("marlin", None)] + ([("split", K), ("split", 576)] if m >= 512 else [])
        gate, up = ((x[:, None] * sign1[ids]) @ r1).chunk(2, dim=-1)
        h = torch.nn.functional.silu(gate.clamp(max=10)) * up.clamp(-10, 10)
        slots = (h * sign2[ids]) @ r2
        rounded = (slots * weights.to(BF).unsqueeze(-1)).sum(1)
        parity(out, rounded)
        parity(out, (slots.float() * weights.unsqueeze(-1)).sum(1).to(BF))
        if tp4:
            dist.all_reduce(out)
            dist.all_reduce(rounded)
            parity(out, rounded)


@pytest.fixture
def host_dense(monkeypatch):
    """Load the actual selector without importing the vLLM CUDA runtime."""
    import importlib
    import sys
    from types import ModuleType

    pkg = ModuleType("_host_mxfp8")
    pkg.__path__ = [str(SRC / "model_executor/kernels/linear/mxfp8")]
    monkeypatch.setitem(sys.modules, pkg.__name__, pkg)
    return importlib.import_module("_host_mxfp8.dsv41_dense_mxfp8")


@pytest.mark.parametrize("k", (4096, 2304))
def test_host_no_barrier(host_dense, monkeypatch, k):
    d = host_dense
    monkeypatch.setenv("VLLM_DSV41_DENSE_KSPLIT_NOBAR", "1")
    for m in range(33, 65):
        cfg, need = (64, 104448) if m <= 48 else (84, 139264)
        assert d.select(m, k, K, 108, need) == ("ksplit_nobar", cfg, 0)
        assert d.select(m, k, K, 108, need - 1)[0] != "ksplit_nobar"
        assert d.select(m, k, K, 84, 101376)[0] != "ksplit_nobar"
    assert d.select(32, k, K, 84, 101376)[0] == "ksplit_nobar"
    assert not d._ksplit_nobar_swiglu_fits(13, 1152, 84, 75263)
    assert d._ksplit_nobar_swiglu_fits(13, 1152, 84, 75264)
    for shape in TP4:
        assert all(d.select(m, *shape, 84, 101376) for m in range(1, 193))
        assert not d.select(193, *shape)


def test_host_tp2_streamk(host_dense, monkeypatch):
    d = host_dense
    calls = []

    def streamk(x, w, s, out, part, cnt, cfg, ctas):
        calls.append((cfg, ctas))
        out[:, :16384].fill_(1)
        out[:, 16384:].fill_(2)

    monkeypatch.setattr(d, "_ops", lambda: SimpleNamespace(
        streamk=streamk, streamk_split=lambda *a: pytest.fail("cfg 1 split")))
    monkeypatch.setattr(d, "_sm_count", lambda dev: 108)
    monkeypatch.setattr(d, "_smem_limit", lambda dev: 163840)
    monkeypatch.setattr(d, "scratch", lambda dev: (None, None, None))
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    w = torch.empty(1, dtype=torch.int32)
    s = torch.ones(1, dtype=torch.uint8)
    x = torch.ones((8, 1280), dtype=BF)
    assert d.try_apply_split(x, w, s, 16384, 4096, 1280) is None
    monkeypatch.setattr(d, "eligible", lambda *a: True)
    for m in range(1, 9):
        a, b = d.try_apply_split(x[:m], w, s, 16384, 4096, 1280)
        assert a.is_contiguous() and b.is_contiguous()
        assert a.shape == (m, 16384) and b.shape == (m, 4096)
        assert (a == 1).all() and (b == 2).all()
    assert calls == [(1, 80)] * 8


@pytest.mark.parametrize("byte", (0, 1, 127, 128, 129, 134, 135, 255))
def test_host_scale_bounds(host_dense, byte):
    assert host_dense.layer_ok(torch.tensor([127, byte], dtype=torch.uint8)) == (1 <= byte <= 134)


def test_host_capture_before_cache(host_dense, monkeypatch):
    from contextlib import nullcontext

    d = host_dense
    monkeypatch.setattr(torch.cuda, "stream", lambda stream: nullcontext())
    monkeypatch.setattr(d, "_make_scratch_buffers", lambda *args: object())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    class Stream:
        device = torch.device("cuda:0")

    streams = [Stream() for _ in range(24)]
    for stream in streams:
        eager = d._alloc_scratch_on_stream(stream.device, stream)
    assert d._eager_scratch.cache_info().currsize == 8
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    for stream in (streams[-1], Stream()):
        a, b = (d._alloc_scratch_on_stream(stream.device, stream) for _ in range(2))
        assert a is not b and a is not eager and b is not eager
    d._eager_scratch.cache_clear()


@gpu
@pytest.mark.parametrize("weighted", (False, True))
@pytest.mark.parametrize("m", (1, 192, 193))
def test_invalid_deferred(experts, weighted, m):
    from vllm.model_executor.layers.fused_moe.activation import ApplyMoEActivationConfig
    from vllm.model_executor.layers.fused_moe.experts.marlin_moe import fused_marlin_moe
    from vllm.scalar_type import scalar_types

    p = experts
    x = torch.randn(m, K, device="cuda", dtype=BF)
    ids = torch.tensor([0, -1, 8], device="cuda", dtype=torch.int64).repeat(m, 1)
    weights = torch.rand(m, 3, device="cuda")
    for all_invalid in (False, True):
        if all_invalid:
            ids[::2, 0] = 2**32
            x[::2] = float("nan")
        _, ref = reference(x, weights if weighted else torch.ones_like(weights), ids, p)

        def callback(slots, output, routed, expert_map):
            assert torch.equal(routed, ids)
            parity(slots, ref)
            assert not slots[(ids < 0) | (ids >= 8)].count_nonzero()
            return slots.sum(1)

        for fn in (callback, None):
            y = fused_marlin_moe(
                x, p.w1, p.w2, None, None, p.s1, p.s2, weights, ids,
                scalar_types.float4_e2m1f.id, moe_sum=fn,
                activation_config=ApplyMoEActivationConfig(clamp_limit=10.0),
                mul_topk_weights_in_gemm2=weighted)
            parity(y, ref.sum(1))


@gpu
@pytest.mark.parametrize("cuda", ("0", "1"))
@pytest.mark.parametrize("tokens", (4095, 4096, 4097))
def test_split_boundaries(monkeypatch, tokens, cuda):
    from vllm.model_executor.layers.fused_moe import moe_prefill as pp

    monkeypatch.setenv("VLLM_DSV41_MOE_SPLIT_ALIGN_CUDA", cuda)
    monkeypatch.setattr(pp, "_SPLIT_ALIGN_TRIED", False)
    monkeypatch.setattr(pp, "_SPLIT_ALIGN_OP", None)
    assert (pp._get_split_align_op() is not None) == (cuda == "1")
    ids = torch.randint(-2, 386, (tokens, 2), device="cuda", dtype=torch.int32)[:, :1]
    assert not ids.is_contiguous()
    for mapping in (None, torch.arange(383, -1, -1, device="cuda", dtype=torch.int32)):
        for data in (ids, ids.long().fill_(2**32)):
            raw = data.flatten()
            keep = (raw >= 0) & (raw < 384)
            seen = []
            for bs, order, experts, count in pp.lists(data, 384, mapping):
                n = int(count)
                assert 0 <= n <= order.numel() and n % bs == 0
                rows = order[:n]
                assert ((rows >= 0) & (rows <= tokens)).all()
                valid = rows < tokens
                found = raw[rows[valid]]
                if mapping is not None:
                    found = mapping[found.long()]
                assert torch.equal(found, experts[:n // bs].repeat_interleave(bs)[valid])
                seen.append(rows[valid])
            assert torch.equal(torch.cat(seen).sort().values, torch.where(keep)[0].int())


@gpu
@pytest.mark.parametrize("slots", (1024, 1025, 2048, 2049))
def test_deterministic_cutoffs(slots, monkeypatch):
    from vllm.model_executor.layers.fused_moe import dsv4_mxfp4_decode as dec, fast_det_align
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        _moe_align_block_size_deterministic,
    )

    monkeypatch.setattr(dec, "_ops_r2", lambda: None)
    ids = torch.arange(slots, device="cuda") % 384
    ids[::4] = 2**32
    mapping = torch.arange(383, -1, -1, device="cuda", dtype=torch.int32)
    ref = [torch.empty(n, device="cuda", dtype=torch.int32)
           for n in (slots + 384 * 8, slots // 8 + 384, 1)]
    _moe_align_block_size_deterministic(ids, 384, 8, *ref, mapping)
    for fn, limit in ((dec.try_det_align, 1024), (fast_det_align.try_align, 2048)):
        dst = [torch.empty_like(t) for t in ref]
        assert fn(ids, 384, 8, *dst, mapping) == (slots <= limit)
        if slots <= limit:
            assert all(torch.equal(a, b) for a, b in zip(dst, ref))


def packed_dense(k, n, byte=120):
    from vllm.model_executor.kernels.linear.mxfp8 import dsv41_dense_mxfp8 as dense
    from vllm.model_executor.layers.quantization.utils.marlin_utils_fp8 import (
        prepare_mxfp8_layer_for_marlin,
    )

    layer = torch.nn.Module()
    layer.input_size_per_partition, layer.output_size_per_partition = k, n
    w = torch.randn(n, k, device="cuda").to(torch.float8_e4m3fn)
    scales = torch.full((n, k // 32), byte, dtype=torch.uint8, device="cuda")
    layer.weight = torch.nn.Parameter(w, requires_grad=False)
    layer.weight_scale = torch.nn.Parameter(scales, requires_grad=False)
    ref = w.to(BF) * (2.0 ** (byte - 127)) if byte < 135 else None
    prepare_mxfp8_layer_for_marlin(layer)
    dense.prepare(layer)
    return layer, ref


@gpu
@pytest.mark.parametrize("reason", ("disabled", "foreign", "missing", 135, 255))
def test_production_fallback(monkeypatch, reason):
    import vllm.config as config
    from vllm.model_executor.kernels.linear.mxfp8 import dsv41_dense_mxfp8 as d
    from vllm.model_executor.kernels.linear.mxfp8.marlin import MarlinMxfp8LinearKernel
    from vllm.model_executor.layers.fused_moe import dsv4_mxfp4_decode as dec

    if reason == "disabled":
        monkeypatch.setenv("VLLM_DSV41_DENSE_MXFP8_DECODE", "0")
    if reason in ("foreign", "missing"):
        engine = SimpleNamespace(model_config=SimpleNamespace(
            hf_config=SimpleNamespace(model_type="other")))
        monkeypatch.setattr(config, "get_current_vllm_config_or_none",
                            lambda: None if reason == "missing" else engine)
    monkeypatch.setenv("VLLM_DSV41_PREFILL_MXFP8_CUBLAS", "1")
    monkeypatch.setattr(dec, "_ops_r2", lambda: pytest.fail("ineligible cuBLAS override"))
    layer, _ = packed_dense(1280, 12288, reason if isinstance(reason, int) else 127)
    assert not layer._dense_mxfp8_ok
    original = torch.ops.vllm.marlin_gemm
    calls = []

    def trace(**kwargs):
        calls.append(kwargs["size_m"])
        return original(**kwargs)

    monkeypatch.setattr(torch.ops.vllm, "marlin_gemm", trace)
    for m in (2, 768):
        x = torch.randn(m, 1280, device="cuda", dtype=BF)
        assert d.try_apply_split(x, layer.weight, layer.weight_scale, 8192, 4096, 1280,
                                 prepared_layer=layer) is None
        assert d.try_apply_swiglu(x, layer) is None
        y = MarlinMxfp8LinearKernel.apply_weights(None, layer, x)
        assert y.shape == (m, 12288)
    assert calls == [2, 768]


@gpu
def test_swiglu_and_nobar(monkeypatch):
    from vllm.model_executor.kernels.linear.mxfp8 import dsv41_dense_mxfp8 as d

    layer, ref = packed_dense(K, 1152)
    for m in (1, 8, 9, 16, 17, 48, 64, 65, 127, 128, 192):
        x = torch.randn(m, K, device="cuda", dtype=BF)
        gate, up = (x @ ref.T).chunk(2, -1)
        y = d.try_apply_swiglu(x, layer, 10.0)
        if y is None:
            assert m <= 8 and not d._ksplit_nobar_swiglu_fits(0, 1152, d._sm_count(x.device))
        else:
            parity(y, torch.nn.functional.silu(gate.clamp(max=10)) * up.clamp(-10, 10))
    monkeypatch.setenv("VLLM_DSV41_DENSE_KSPLIT_NOBAR", "1")
    for k in (2304, 4096):
        layer, ref = packed_dense(k, K)
        for m in (8, 16, 24, 32, 33, 48, 49, 63, 64):
            x = torch.randn(m, k, device="cuda", dtype=BF)
            choice = d.select(m, k, K, d._sm_count(x.device), d._smem_limit(x.device))
            assert (choice[0] == "ksplit_nobar") == (
                m <= 32 or torch.cuda.get_device_capability() == (8, 0))
            parity(d.try_apply(x, layer, K, k, None), x @ ref.T)


@gpu
def test_gate_topk(monkeypatch):
    from vllm.model_executor.kernels.linear.mxfp8 import dsv41_dense_mxfp8 as d
    from vllm.model_executor.layers.fused_moe.router.dsv4_topk import dsv4_topk

    bias = torch.randn(384, device="cuda")
    for m in (0, 1, 6):
        logits = torch.randn(m, 384, device="cuda")
        monkeypatch.setenv("VLLM_DSV41_FAST_GATE_TOPK", "0")
        ref = dsv4_topk(logits, bias, torch.int32, 1.0)
        monkeypatch.setenv("VLLM_DSV41_FAST_GATE_TOPK", "1")
        actual = dsv4_topk(logits, bias, torch.int32, 1.0)
        assert all(torch.equal(a, b) for a, b in zip(actual, ref))
        if m:
            assert d.try_dsv4_topk(logits, bias, torch.int32, 1.0) is not None
            x = torch.randn(m, K, dtype=BF, device="cuda")
            w = torch.randn(384, K, dtype=BF, device="cuda")
            torch.testing.assert_close(d.try_gate_gemv(x, w, torch.float32),
                                       x.float() @ w.float().T, rtol=2e-4, atol=2e-4)


@gpu
def test_clean_repack(monkeypatch):
    from vllm.model_executor.layers.fused_moe.activation import MoEActivation
    from vllm.model_executor.layers.quantization.mxfp4 import Mxfp4MoEMethod, Mxfp4MoeBackend
    from vllm.model_executor.layers.quantization.utils import marlin_utils_fp4 as fp4

    monkeypatch.setenv("VLLM_DSV41_MARLIN_CLEAN_REPACK", "1")
    layer = torch.nn.Module()
    layer.params_dtype = BF
    names = ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")
    for name, shape in zip(names, ((1152, 2560), (K, 288), (1152, 160), (K, 18))):
        t = torch.randint(110, 120, (2, *shape), device="cuda", dtype=torch.uint8)
        setattr(layer, name, torch.nn.Parameter(t, requires_grad=False))
    ref = fp4.prepare_moe_mxfp4_layer_for_marlin(
        layer, *(getattr(layer, n).clone() for n in names), None, None)
    ptrs = [getattr(layer, n).data_ptr() for n in names[:2]]
    method = object.__new__(Mxfp4MoEMethod)
    method.num_experts, method.intermediate_size, method.hidden_size = 2, 576, K
    method.mxfp4_backend = Mxfp4MoeBackend.MARLIN
    method.moe = SimpleNamespace(activation=MoEActivation.SILU, w13_num_shards=2)
    monkeypatch.setattr(method, "_build_moe_kernel", lambda layer: None)
    method._setup_kernel(layer, *(getattr(layer, n) for n in names))
    assert ptrs == [getattr(layer, n).data_ptr() for n in names[:2]]
    for name, expected in zip(names, ref):
        assert torch.equal(getattr(layer, name).view(torch.uint8), expected.view(torch.uint8))


@gpu
def test_concurrent_graph_replay():
    from vllm.model_executor.kernels.linear.mxfp8 import dsv41_dense_mxfp8 as d
    from vllm.model_executor.layers.fused_moe import dsv4_mxfp4_decode as dec

    layer, ref = packed_dense(1280, 8192)
    dev = layer.weight.device
    streams = [torch.cuda.Stream() for _ in range(16)]
    x = [torch.randn(6, 1280, device=dev, dtype=BF) for _ in range(3)]
    expected = [a @ ref.T for a in x]

    def run(i):
        ctr, sync = dec._counters(dev), dec._sync(dev)
        ctr.fill_(i + 1)
        sync.fill_(i + 1)
        y = d.try_apply(x[i], layer, 8192, 1280, None)
        return y, ctr.clone(), sync.clone()

    torch.cuda.synchronize()
    for stream in streams[:-1]:
        with torch.cuda.stream(stream):
            run(2)
    assert d._eager_scratch.cache_info().currsize <= 8
    assert dec._eager_zeros.cache_info().currsize <= 16
    torch.cuda.synchronize()
    graphs = [torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()]
    captured = []
    for i, graph in enumerate(graphs):
        with torch.cuda.graph(graph, stream=streams[-2 + i]):
            captured.append(run(i))
    for _ in range(10):
        for stream, graph in zip(streams, graphs):
            with torch.cuda.stream(stream):
                graph.replay()
        with torch.cuda.stream(streams[-2]):
            eager = run(2)
        torch.cuda.synchronize()
        for i, (y, ctr, sync) in enumerate([*captured, eager]):
            parity(y, expected[i])
            assert (ctr == i + 1).all() and (sync == i + 1).all()
    d._eager_scratch.cache_clear()
    dec._eager_zeros.cache_clear()


@gpu
def test_alternating_devices():
    from vllm.model_executor.kernels.linear.mxfp8 import dsv41_dense_mxfp8 as d

    devices = [i for i in range(torch.cuda.device_count())
               if torch.cuda.get_device_capability(i) in ((8, 0), (8, 6))]
    if len(devices) < 2:
        pytest.skip("requires two Ampere devices")
    for dev in (devices[0], devices[1], devices[0]):
        with torch.cuda.device(dev):
            layer, ref = packed_dense(1280, 8192)
            x = torch.randn(6, 1280, device="cuda", dtype=BF)
            parity(d.try_apply(x, layer, 8192, 1280, None), x @ ref.T)


@pytest.fixture
def host_decode(monkeypatch):
    import importlib.util
    import logging
    import sys

    path = SRC / "model_executor/layers/fused_moe/dsv4_mxfp4_decode.py"
    monkeypatch.setitem(sys.modules, "vllm.logger", SimpleNamespace(init_logger=logging.getLogger))
    spec = importlib.util.spec_from_file_location("_host_decode", path)
    dec = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dec)
    return dec


@pytest.mark.parametrize("weighted", (True, False))
def test_host_invalid_slots(host_decode, weighted):
    ids = torch.tensor([[0, -1, 8], [2**32, 7, 3], [-1, 8, -3]])
    valid = (ids >= 0) & (ids < 8)
    slots = torch.arange(1, 19, dtype=BF).view(9, 2)
    slots[-3:] = float("nan")
    if weighted:
        slots.mul_(valid.reshape(-1, 1))
    expected = slots[valid.flatten()].clone()
    result, summed = host_decode._masked_slots(slots, ids, 8)
    assert not summed and torch.equal(result[valid.flatten()], expected)
    assert not result[~valid.flatten()].count_nonzero()
    assert torch.isfinite(result.view(3, 3, 2).sum(1)).all()


def test_host_eligibility(host_decode, host_dense, monkeypatch):
    import sys

    d = host_dense
    engine = SimpleNamespace(model_config=SimpleNamespace(
        hf_config=SimpleNamespace(model_type="deepseek_v41")))
    config = SimpleNamespace(get_current_vllm_config_or_none=lambda: engine)
    monkeypatch.setitem(sys.modules, "vllm.config", config)
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.fused_moe",
                        SimpleNamespace(dsv4_mxfp4_decode=host_decode))
    monkeypatch.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (8, 6))
    w = torch.empty(36, 4 * K, dtype=torch.int32)
    scale = torch.full((18, K), 134, dtype=torch.uint8)
    x = torch.empty(1, 576, dtype=BF)
    layer = SimpleNamespace(weight=w, weight_scale=scale, _dense_mxfp8_ok=True,
                            _dense_mxfp8_pair=d._packed_pair(w, scale, 576, K))

    def allowed():
        return d.eligible(layer, x, w, scale, 576, K)

    assert allowed()
    monkeypatch.setenv("VLLM_DSV41_DENSE_MXFP8_DECODE", "0")
    assert not allowed()
    monkeypatch.setenv("VLLM_DSV41_DENSE_MXFP8_DECODE", "1")
    engine.model_config.hf_config.model_type = "other"
    assert not allowed()
    engine.model_config.hf_config.model_type = "deepseek_v4"
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (9, 0))
    assert not allowed()
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev: (8, 0))
    assert allowed()
    scale[-1, -1] = 255
    assert not allowed()
    config.get_current_vllm_config_or_none = lambda: None
    assert not host_decode.enabled()


@gpu
def test_raw_bm_counter_and_bounds():
    from vllm.model_executor.layers.fused_moe import dsv4_mxfp4_decode as dec

    ops = dec._ops2()
    ids = torch.zeros(1, dtype=torch.int32, device="cuda")
    order, experts, count = (ids.new_empty(n) for n in (16, 1, 1))
    with pytest.raises(RuntimeError):
        ops.align_bm_ep(ids, None, 1, 1, 16, order[:15], experts, count)
    with pytest.raises(RuntimeError):
        ops.align_bm_ep(ids, ids.new_empty(0), 1, 1, 16, order, experts, count)
    ops.align_bm_ep(ids, None, 1, 1, 16, order, experts, count)
    ctr, sync = ids.new_full((2,), 1000000), ids.new_empty(0)
    weights = ids.new_ones(1, dtype=torch.float32)
    route = order, experts, count, weights, 1, 1
    x = torch.zeros(1, 576, device="cuda", dtype=BF)
    x[0, 0] = 1
    w = ids.new_full((1, 36, K * 2), 0x22222222)
    s = ids.new_full((1, 18, K), 127, dtype=torch.uint8)
    out = x.new_full((1, K), float("nan"))

    def down(a):
        ops.gemm_bm_ep(a, w, s, *route, 576, K, False, 16, 14, False, 0.0, 0,
                       ctr, sync, out, x.new_empty(0), ids, None, 1)

    with pytest.raises(RuntimeError):
        down(x.float())
    with pytest.raises(RuntimeError):
        down(x.new_empty(1, 1152)[:, ::2])
    down(x)
    assert (out == 1).all()
    # cfg 20 needs neither partial storage nor sync counters.
    up = x.new_zeros((1, K))
    up[0, 0] = 1
    ops.gemm_bm_ep(up, ids.new_full((1, 320, 2304), 0x22222222),
                   s.new_full((1, 160, 1152), 127), *route, K, 1152, True,
                   16, 20, True, 10.0, 0, ctr, sync, weights.new_empty(0), x,
                   ids, None, 1)
    down(x)
    parity(out, x.sum(1, keepdim=True).expand_as(out))


def test_host_moe_capture(host_decode, monkeypatch):
    from contextlib import nullcontext

    d = host_decode
    dev = torch.device("cpu")
    monkeypatch.setattr(torch.cuda, "device", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "stream", lambda _: nullcontext())
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)

    class Stream:
        device = dev

    streams = [Stream() for _ in range(20)]
    for stream in streams:
        monkeypatch.setattr(torch.cuda, "current_stream", lambda _, s=stream: s)
        eager = (d._counters(dev), d._sync(dev))
    assert d._eager_zeros.cache_info().currsize == 16
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _: pytest.fail("eager stream lookup"))
    for buf, fn in zip(eager, (d._counters, d._sync)):
        buf.fill_(7)
        a, b = fn(dev), fn(dev)
        assert len({buf.data_ptr(), a.data_ptr(), b.data_ptr()}) == 3
        assert not a.count_nonzero() and not b.count_nonzero()
    d._eager_zeros.cache_clear()


@gpu
def test_moe_concurrent_graphs(experts, monkeypatch):
    from vllm.model_executor.layers.fused_moe.activation import (
        ApplyMoEActivationConfig, MoEActivation,
    )
    from vllm.model_executor.layers.fused_moe import dsv4_mxfp4_decode as dec
    from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
        _moe_align_block_size_deterministic,
    )
    from vllm.scalar_type import scalar_types

    monkeypatch.setenv("VLLM_DSV4_MXFP4_DQ", "3")
    monkeypatch.setenv("VLLM_DSV4_MXFP4_FUSED_ACT", "1")
    p = experts
    ids = torch.arange(6, dtype=torch.int32, device="cuda").repeat(6, 1)
    weights = torch.rand(6, 6, device="cuda").softmax(-1)
    order, blocks, count = (ids.new_empty(n) for n in (104, 13, 1))
    _moe_align_block_size_deterministic(ids, 8, 8, order, blocks, count, None)
    inputs = [torch.randn(6, K, dtype=BF, device="cuda") for _ in range(3)]

    def run(i):
        x = inputs[i]
        out, summed = dec.try_run(
            hidden_states=x, w1=p.w1, w2=p.w2, w1_scale=p.s1, w2_scale=p.s2,
            topk_ids=ids, topk_weights=weights, quant_type=scalar_types.float4_e2m1f,
            bias1=None, bias2=None, global_scale1=None, global_scale2=None,
            activation=MoEActivation.SILU, activation_config=ApplyMoEActivationConfig(clamp_limit=10.0),
            sorted_token_ids=order, expert_ids=blocks, num_tokens_post_padded=count,
            intermediate_cache13=x.new_empty(ids.numel(), max(K, 2 * p.ni)),
            intermediate_cache2=x.new_empty(ids.numel(), p.ni))
        assert not summed
        return out

    expected = [run(i).clone() for i in range(3)]
    streams = [torch.cuda.Stream() for _ in range(4)]
    torch.cuda.synchronize()
    with torch.cuda.stream(streams[0]):
        run(2)
    torch.cuda.synchronize()
    graphs = [torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()]
    outputs = []
    for i, graph in enumerate(graphs):
        with torch.cuda.graph(graph, stream=streams[i]):
            outputs.append(run(i))
    for _ in range(5):
        for stream, graph in zip(streams[2:], graphs):
            with torch.cuda.stream(stream):
                graph.replay()
        with torch.cuda.stream(streams[0]):
            eager = run(2)
        torch.cuda.synchronize()
        for actual, isolated in zip([*outputs, eager], expected):
            assert torch.equal(actual, isolated)


@gpu
def test_moe_255_falls_back(monkeypatch, experts):
    from vllm.model_executor.layers.fused_moe.experts import marlin_moe as mm
    from vllm.scalar_type import scalar_types

    p = experts
    invalid = p.s1.clone()
    invalid.view(torch.uint8).flatten()[-1] = 255
    x = torch.randn(1, K, device="cuda", dtype=BF)
    ids = torch.arange(3, device="cuda", dtype=torch.int32)[None]
    weights = torch.ones_like(ids, dtype=torch.float32)
    calls = []
    original = mm._fused_marlin_moe

    def fallback(**kwargs):
        calls.append(kwargs["w1_scale"])
        return original(**kwargs)

    monkeypatch.setattr(mm, "_fused_marlin_moe", fallback)
    # The invalid exponent belongs to the inactive final expert.
    y = mm.fused_marlin_moe(x, p.w1, p.w2, None, None, invalid, p.s2, weights, ids,
                            scalar_types.float4_e2m1f.id)
    assert len(calls) == 1 and calls[0] is invalid
    assert torch.isfinite(y).all()
