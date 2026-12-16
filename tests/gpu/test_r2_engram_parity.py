# SPDX-License-Identifier: Apache-2.0
"""Standalone CPU checks and SM80 integration tests for the staged sources."""

import ast
import ctypes
import importlib.util
import logging
import mmap
import os
import platform
import queue
import threading
import subprocess
import sys
import weakref
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
SRC = (
    ROOT / "vllm"
    if (ROOT / "vllm/models/deepseek_v41/common/engram.py").is_file()
    else ROOT / "vllm_sm80_deepinfer/vllm"
)
COMMON = SRC / "models/deepseek_v41/common"


@pytest.fixture(scope="module")
def cpu(tmp_path_factory):
    out = tmp_path_factory.mktemp("engram")
    subprocess.run(["bash", str(ROOT / "native/dsv41_engram_cpu/build.sh"),
                    str(out), str(COMMON / "engram_cpu_gather.cpp")], check=True)
    lib = ctypes.CDLL(str(out / "_dsv41_engram_cpu.so"))
    p, i = ctypes.c_void_p, ctypes.c_int64
    for name, outputs in (("bf16", 1), ("fp8", 2)):
        fn = getattr(lib, "engram_cpu_gather_" + name)
        fn.argtypes = [p, i, p, i, p] + [p] * outputs + [i] * 7 + [ctypes.c_int]
        fn.restype = None
    return lib


@pytest.mark.parametrize("m", [0, 1, 5, 16, 159, 160, 161, 512])
def test_packed_gather(cpu, m):
    gen = torch.Generator().manual_seed(71)
    table = torch.randint(0, 256, (37, 264), dtype=torch.uint8, generator=gen)
    table[:, :256].masked_fill_((table[:, :256] & 127) == 127, 0)
    table[:, 256:] = torch.randint(117, 136, (37, 8), generator=gen)
    ids = torch.randint(0, 37, (m, 3), generator=gen)
    if m:
        ids[0] = torch.tensor([-1, 37, 36])
    if m > 1:
        ids[1] = torch.tensor([0, 2**40, 1])
    ref = torch.zeros(m, 4, 264, dtype=torch.uint8)
    valid = (ids >= 0) & (ids < len(table))
    ref[:, :3][valid] = table[ids[valid]]
    scales = (ref[..., 256:].int() << 23).view(torch.float32)
    expected = (ref[..., :256].view(torch.float8_e4m3fn).float()
                * scales.repeat_interleave(32, -1)).bfloat16()
    args = (table.data_ptr(), 264, table.data_ptr() + 256, 264, ids.data_ptr())
    for threads in (1, 4, 4):
        tail = (0, len(table), m, 4, 3, 256, 32, threads)
        out = torch.full((m + 1, 4, 256), -99, dtype=torch.bfloat16)
        w = torch.full_like(out, 77, dtype=torch.uint8)
        s = torch.full((m + 1, 4, 8), 77, dtype=torch.uint8)
        cpu.engram_cpu_gather_bf16(*args, out.data_ptr(), *tail)
        cpu.engram_cpu_gather_fp8(*args, w.data_ptr(), s.data_ptr(), *tail)
        assert torch.equal(out[:m].view(torch.int16), expected.view(torch.int16))
        assert torch.equal(torch.cat((w[:m], s[:m]), -1), ref)
        assert (out[m] == -99).all() and (w[m] == 77).all() and (s[m] == 77).all()


@pytest.fixture
def helpers():
    # Compile only these definitions from the local file. The full module needs
    # vLLM distributed initialization and Triton even for CPU-only tests.
    path = COMMON / "engram.py"
    tree = ast.parse(path.read_text())
    names = {"_probe_engram_cpu_lib", "_file_backed_shard", "_stream_copy_engram",
             "_node_free_bytes", "_numa_bind_current_gpu", "_allocate_huge_page_storage",
             "_engram_packed_stride", "_exact_pinned_tensor"}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "Engram")
    nodes.extend(n for n in tree.body if isinstance(n, ast.ClassDef)
                 and n.name in {"_AsyncPrefetchTask", "_EngramAsyncWorker"})
    nodes.append(next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == "forward"))
    embed = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                 and n.name == "ParallelEngramEmbedding")
    nodes.extend(n for n in embed.body if isinstance(n, ast.FunctionDef)
                 and n.name in {"should_use_cpu_prefetch", "_storage"})
    ns = dict(globals(), _CPU_PROBE_LOCK=threading.Lock(), _cpu_lib_available=None,
              logger=logging.getLogger(__name__),
              get_tensor_model_parallel_world_size=lambda: 4,
              _engram_numa_bind_enabled=lambda: True)
    exec(compile(ast.Module(nodes, []), str(path), "exec"), ns)
    return ns


@pytest.mark.parametrize("m,sharded", [(159, False), (160, True), (161, True)])
def test_local_dot_dispatch(helpers, monkeypatch, m, sharded):
    monkeypatch.setenv("VLLM_DSV41_ENGRAM_LOCAL_DOT", "1")
    model = SimpleNamespace(
        _batch=None, embed=lambda ids: ids, wkv=lambda x: torch.empty(m, 5),
        _gather_columns=lambda x: x, use_sequence_parallel=False, hc_mult=4, dim=4,
        _post_wkv=lambda *args: False, _post_wkv_sharded=lambda *args: True,
    )
    assert helpers["forward"](model, None, torch.empty(m, 3, 4)) is sharded


@pytest.mark.parametrize("preferred", [0, -1])
@pytest.mark.parametrize("free", [0, 4095, 8192])
def test_restricted_numa_thp(helpers, monkeypatch, preferred, free, caplog):
    caplog.set_level(logging.INFO)
    monkeypatch.delenv("VLLM_DSV41_ENGRAM_PACKED_STRIDE", raising=False)
    assert helpers["_engram_packed_stride"](264) == 264
    modes = []

    def syscall(number, mode, *args):
        if number.value == 239:
            return 0
        modes.append(mode.value)
        return {2: -1, 1: preferred, 0: 0}[mode.value]

    def denied(*args, **kwargs):
        raise PermissionError

    helpers.update(
        _node_free_bytes=lambda _: free,
        _get_cuda_device_numa_info=lambda _: ("pci", 1, {1}),
        platform=SimpleNamespace(system=lambda: "Linux", machine=lambda: "x86_64"),
        os=SimpleNamespace(sched_getaffinity=lambda _: {1}, sched_setaffinity=denied),
        mmap=SimpleNamespace(mmap=denied, MAP_PRIVATE=2, MAP_ANONYMOUS=32),
        ctypes=SimpleNamespace(**{**vars(ctypes), "CDLL": lambda *a, **k: SimpleNamespace(syscall=syscall)}),
    )
    with helpers["_numa_bind_current_gpu"](0, strict_bind=True, total_bytes=4096) as binding:
        assert binding == (("pci", 1) if preferred == 0 else None)
        assert helpers["_allocate_huge_page_storage"](4096) is None
    assert modes == ([2] if free >= 4096 else []) + ([1, 0] if preferred == 0 else [1])
    assert ("MPOL_PREFERRED" if preferred == 0 else "unchanged") in caplog.text


@pytest.fixture(scope="module")
def woa():
    pytest.importorskip("triton")
    path = SRC / "v1/attention/ops/dsv41_thin_woa.py"
    spec = importlib.util.spec_from_file_location("thin_woa_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_other_shape(woa):
    x, w = torch.randn(5, 3, 24), torch.randn(3, 11, 24)
    assert torch.equal(woa.thin_woa(x, w), torch.einsum("mgk,gnk->mgn", x, w))


@pytest.fixture(scope="module")
def r2(tmp_path_factory):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (8, 0):
        pytest.skip("requires SM80")
    out = tmp_path_factory.mktemp("r2")
    subprocess.run(["bash", str(ROOT / "native/dsv41_r2/build.sh"), str(out)],
                   env=dict(os.environ, PYTHON=sys.executable), check=True)
    torch.ops.load_library(str(out / "_dsv41_r2_C.abi3.so"))
    return torch.ops._dsv41_r2_C


@pytest.mark.parametrize("m", [0, 1, 2, 6, 16, 17, 64])
@pytest.mark.parametrize("e,k", [(384, 6), (128, 3)])
@pytest.mark.parametrize("dtype", [torch.int32, torch.int64, torch.uint32])
def test_router(r2, m, e, k, dtype):
    rows = torch.arange(m, device="cuda")
    logits = ((rows[:, None] % 3) * (torch.arange(e, device="cuda") % 8)).float()
    bias = torch.zeros(e, device="cuda")
    vl = bias.clone()
    vl[-k:] = 10
    tokens = rows + 99
    pad = None if dtype == torch.uint32 else rows == 3
    score = torch.nn.functional.softplus(logits).sqrt()
    visual = ((tokens >= 100) & (tokens < 105))[:, None]
    rank = score + torch.where(visual, vl, bias)
    ids = rank.argsort(dim=1, descending=True, stable=True)[:, :k]
    ref = score.gather(1, ids)
    ref = 1.5 * ref / ref.sum(1, keepdim=True)
    if pad is not None:
        ids[pad], ref[pad] = -1, 0
    tw = torch.empty_like(ref)
    ti = torch.empty_like(ids, dtype=dtype, memory_format=torch.contiguous_format)
    r2.dsv4_topk_v2(logits, bias, tw, ti, 1.5, tokens, vl, 100, pad)
    assert torch.equal(ti.long(), ids)
    torch.testing.assert_close(tw, ref, atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("m", [1, 2, 3, 6, 8, 16, 32, 48, 64, 96, 128, 129, 513])
def test_splitk(r2, woa, monkeypatch, m):
    calls = []

    def launch(*args):
        calls.append(args[4])
        r2.woa_mxfp8_splitk(*args)

    ops = SimpleNamespace(woa_mxfp8_splitk=launch, dequant_row_mxfp8=r2.dequant_row_mxfp8)
    def scratch(device, n, k, *args):
        return torch.empty(n, k, device=device, dtype=torch.bfloat16), False
    monkeypatch.setitem(sys.modules,
                        "vllm.model_executor.layers.quantization.utils.marlin_utils_fp8",
                        SimpleNamespace(get_dequant_mxfp8_scratch=scratch))
    monkeypatch.setitem(sys.modules, "vllm.model_executor.layers.fused_moe.dsv4_mxfp4_decode",
                        SimpleNamespace(_ops_r2=lambda: ops))
    monkeypatch.setenv("VLLM_DSV41_WOA_CPP", "1")
    gen = torch.Generator(device="cuda").manual_seed(m)
    x = torch.randn(m, 2, 4096, device="cuda", generator=gen).bfloat16()
    w = torch.randn(2048, 4096, device="cuda", generator=gen).to(torch.float8_e4m3fn)
    s = torch.randint(119, 123, (2048, 128), dtype=torch.uint8, device="cuda", generator=gen)
    got = woa.thin_woa_mxfp8(x, w, s)
    assert calls == ([woa._cpp_woa_split(m)] if m <= 128 else [])
    weight = (w.float() * torch.exp2(s.float() - 127).repeat_interleave(32, 1)).bfloat16()
    ref = torch.einsum("mgk,gnk->mgn", x, weight.view(2, 1024, 4096))
    torch.testing.assert_close(got, ref, atol=2e-4, rtol=0.008)
    if m == 48:
        woa._READY.clear()
        bf = woa.thin_woa(x, weight.view(2, 1024, 4096))
        assert woa._READY
        torch.testing.assert_close(bf, ref, atol=2e-4, rtol=0.008)


def pack_marlin(raw, scales):
    n, k = raw.shape
    packed = (raw.view(n // 64, 8, 8, k // 16, 2, 4, 2)
              .permute(3, 0, 2, 5, 1, 6, 4).contiguous().reshape(k // 16, n * 16)
              .view(torch.int32))
    sp = scales.T.reshape(k // 32, -1, 8, 8).transpose(2, 3).reshape(-1, 4)
    sp = sp[:, [0, 2, 1, 3]].reshape(k // 32, n)
    return packed, sp


@pytest.mark.parametrize("row_major", [False, True])
def test_all_exponents(r2, row_major):
    # Construct Marlin's 16x64 tiles independently from logical [N,K] bytes.
    n, k = 128, 128
    raw = (torch.arange(n * k).reshape(n, k) * 17 % 126 + 1).byte()
    raw[1::2] |= 128
    scales = torch.arange(n * (k // 32)).byte().reshape(n, -1)
    packed, sp = pack_marlin(raw, scales)
    out = torch.empty(n, k, dtype=torch.bfloat16, device="cuda")
    if row_major:
        r2.dequant_row_mxfp8(raw.cuda(), scales.cuda(), out)
    else:
        r2.dequant_marlin_mxfp8(packed.cuda(), sp.cuda(), out, n, k)
    factor = torch.ldexp(torch.ones_like(scales, dtype=torch.float64), scales.int() - 127).float()
    factor[scales == 255] = float("nan")
    ref = (raw.view(torch.float8_e4m3fn).float() * factor.repeat_interleave(32, 1)).bfloat16()
    torch.testing.assert_close(out.cpu(), ref, atol=0, rtol=0, equal_nan=True)


def test_many_medium_experts(r2):
    ids = torch.arange(384, device="cuda", dtype=torch.int32).repeat(9)
    slots = torch.empty(384 * 16, device="cuda", dtype=torch.int32)
    experts = torch.empty(384 * 2, device="cuda", dtype=torch.int32)
    count = torch.empty(1, device="cuda", dtype=torch.int32)
    r2.det_align_v2(ids, None, 384, 384, 8, slots, experts, count)
    assert count.item() == slots.numel()
    assert torch.equal(experts, ids[:384].repeat_interleave(2))
    assert torch.equal(slots.view(384, 16)[:, :9], torch.arange(ids.numel(), device="cuda").view(9, 384).T)
    assert (slots.view(384, 16)[:, 9:] == ids.numel()).all()


def test_thp_lifetime(helpers, monkeypatch):
    import gc

    freed = []
    runtime = SimpleNamespace(cudaHostRegister=lambda *a: SimpleNamespace(value=0))
    helpers["DPSharedEngramStorage"] = SimpleNamespace(
        _unregister=lambda mapping, ptr: freed.append((mapping.closed, ptr)))
    monkeypatch.setattr(torch.cuda, "cudart", lambda: runtime)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: True)
    table = helpers["_allocate_huge_page_storage"](4096)
    if table is None:
        pytest.skip("anonymous hugepage advice unavailable")
    ptr = table.data_ptr()
    view = torch.nn.Parameter(table[1:], requires_grad=False)
    del table
    gc.collect()
    assert not freed
    del view
    gc.collect()
    assert freed == [(False, ptr)]


def test_exact_pin_lifetime(helpers, monkeypatch):
    import gc
    from contextlib import nullcontext

    buf = ctypes.create_string_buffer(264)
    ptr = ctypes.addressof(buf)
    freed = []
    runtime = SimpleNamespace(
        cudaHostAllocMapped=2, cudaHostAlloc=lambda n, flags: (0, ptr),
        cudaHostGetDevicePointer=lambda p, flags: (0, p),
        cudaPointerGetAttributes=lambda p: (0, SimpleNamespace(type=1)),
        cudaMemoryType=SimpleNamespace(cudaMemoryTypeHost=1),
        cudaFreeHost=freed.append,
    )
    monkeypatch.setitem(sys.modules, "cuda.bindings", SimpleNamespace(runtime=runtime))
    monkeypatch.setattr(torch.cuda, "init", lambda: None)
    monkeypatch.setattr(torch.Tensor, "is_pinned", lambda self: True)
    helpers["_numa_bind_current_gpu"] = lambda *a, **kw: nullcontext()
    tensor = helpers["_exact_pinned_tensor"]((1, 264), torch.uint8, 0)
    view = torch.nn.Parameter(tensor[:, 256:], requires_grad=False)
    del tensor
    gc.collect()
    assert not freed
    del view
    gc.collect()
    assert freed == [ptr]


def test_local_dot_math():
    # Four column shards on one device, or the Triton CPU interpreter.
    triton = pytest.importorskip("triton")
    import triton.language as tl

    interpret = os.environ.get("TRITON_INTERPRET") == "1"
    if not interpret and not torch.cuda.is_available():
        pytest.skip("requires CUDA or TRITON_INTERPRET=1")
    device = "cpu" if interpret else "cuda"
    path = COMMON / "engram.py"
    names = {"_engram_partial_dot_kernel", "_engram_apply_gate_v_kernel"}
    nodes = [n for n in ast.parse(path.read_text()).body
             if isinstance(n, ast.FunctionDef) and n.name in names]
    ns = dict(triton=triton, tl=tl, __name__=__name__)
    exec(compile(ast.Module(nodes, []), str(path), "exec"), ns)
    m, h, d = 160, 4, 64
    gen = torch.Generator(device=device).manual_seed(920)

    def rand(*shape):
        return torch.randn(*shape, device=device, generator=gen)

    x, kv, q, k = rand(m, h, d), rand(m, h + 1, d), rand(h, d), rand(h, d)
    mask = torch.arange(m, device=device) % 5 != 0
    partials = torch.empty(4, m, h, 2, device=device)
    for rank, shard in enumerate(kv.flatten(1).chunk(4, dim=1)):
        ns["_engram_partial_dot_kernel"][(m * h,)](
            x, shard, q, k, partials[rank], m, *x.stride(), *shard.stride(),
            *q.stride(), *k.stride(), TP_RANK=rank, C_PART=shard.size(1),
            DIM=d, HC_MULT=h, BLOCK_SIZE=d)
    stats = partials.sum(0)
    key, value = kv[:, :h], kv[:, h].contiguous()
    dot = (x * q * k * key).sum(-1)
    torch.testing.assert_close(stats[..., 0], key.square().sum(-1))
    torch.testing.assert_close(stats[..., 1], dot, atol=1e-5, rtol=1e-5)
    out = torch.empty_like(x)
    ns["_engram_apply_gate_v_kernel"][(m * h,)](
        x, value, stats, mask, out, m, *x.stride(), *value.stride(), 1,
        *out.stride(), 1e-6, 1e-6, DIM=d, HC_MULT=h, BLOCK_SIZE=d, HAS_MASK=True)
    dot *= torch.rsqrt(x.square().mean(-1) + 1e-6) * torch.rsqrt(key.square().mean(-1) + 1e-6) / d**0.5
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(1e-6).sqrt(), dot))
    ref = x + (gate * mask[:, None])[..., None] * value[:, None, :]
    torch.testing.assert_close(out, ref, atol=2e-5, rtol=1e-5)


@pytest.mark.parametrize("block", [16, 32])
def test_all_gather_byte_pairs(cpu, block):
    # block=16 forces the scalar path even on AVX2 hosts.
    table = torch.empty(256, 256 + 256 // block, dtype=torch.uint8)
    table[:, :256] = torch.arange(256, dtype=torch.uint8)
    table[:, 256:] = torch.arange(256, dtype=torch.uint8)[:, None]
    ids = torch.arange(256, dtype=torch.int64) + 1000
    out = torch.empty(256, 256, dtype=torch.bfloat16)
    stride = table.stride(0)
    cpu.engram_cpu_gather_bf16(
        table.data_ptr(), stride, table.data_ptr() + 256, stride,
        ids.data_ptr(), out.data_ptr(), 1000, 1256, 256, 1, 1, 256, block, 4)
    values = table[:, :256].view(torch.float8_e4m3fn).float()
    scales = (table[:, 256:257].int() << 23).view(torch.float32)
    ref = (values * scales).bfloat16()
    bits = ref.view(torch.int16)
    bits[ref.isnan()] = 0x7FFF
    assert torch.equal(out.view(torch.int16), bits)


def test_worker_error_and_teardown(helpers, monkeypatch):
    import gc

    events = []

    def fail(device):
        raise RuntimeError("no CUDA context")

    monkeypatch.setattr(torch.cuda, "set_device", fail)
    worker = helpers["_EngramAsyncWorker"](2)
    task = worker.submit(lambda: events.append("unexpected"))
    assert task.done.wait(5)
    with pytest.raises(RuntimeError, match="no CUDA context"):
        task.wait()
    monkeypatch.setattr(torch.cuda, "set_device", events.append)
    task = worker.submit(lambda: events.append("done"))
    assert task.done.wait(5)
    task.wait()
    assert events == [2, "done"]
    thread = worker._thread
    del worker
    gc.collect()
    thread.join(5)
    assert not thread.is_alive()


def test_missing_helper(helpers, caplog):
    calls = []

    def missing():
        calls.append(1)
        raise OSError("unloadable")

    helpers["_load_engram_cpu_lib"] = missing
    for _ in range(2):
        obj = SimpleNamespace(cpu_offload=True, packed_fp4=False, dp_size=1,
                              peer_rows=0, _shared_memory=None,
                              _cpu_lib_available=helpers["_probe_engram_cpu_lib"]())
        assert not helpers["should_use_cpu_prefetch"](obj, 256)
    assert calls == [1]
    assert caplog.text.count("using GPU UVA") == 1


def test_file_advice(helpers, tmp_path):
    data = torch.arange(4 * mmap.PAGESIZE).byte()
    path = tmp_path / "shard"
    path.write_bytes(data.numpy().tobytes())
    mapped = torch.from_file(str(path), size=data.numel(), dtype=torch.uint8)
    assert helpers["_file_backed_shard"](mapped)
    calls = []
    advise = ctypes.CDLL(None).madvise

    def record(ptr, n, mode):
        calls.append(mode)
        return advise(ptr, n, mode)

    helpers["ctypes"] = SimpleNamespace(**{**vars(ctypes), "CDLL": lambda _: SimpleNamespace(madvise=record)})
    for src in (data, mapped):
        out = torch.empty_like(src)
        helpers["_stream_copy_engram"](out, src)
        assert torch.equal(out, data) and torch.equal(src, data)
        if src is data:
            assert not calls
    assert calls == [mmap.MADV_SEQUENTIAL, mmap.MADV_DONTNEED]
    mapped[0] = 99
    assert not helpers["_file_backed_shard"](mapped)


def staged_kernel(name):
    triton = pytest.importorskip("triton")
    import triton.language as tl
    path = COMMON / "engram.py"
    node = next(n for n in ast.parse(path.read_text()).body
                if isinstance(n, ast.FunctionDef) and n.name == name)
    ns = dict(triton=triton, tl=tl, __name__=__name__, _SORTED_IS_CONSTEXPR=tl.constexpr(False))
    exec(compile(ast.Module([node], []), str(path), "exec"), ns)
    return ns[name]


@pytest.fixture
def kernel_device():
    if os.getenv("TRITON_INTERPRET") == "1":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    pytest.skip("requires CUDA or TRITON_INTERPRET=1")


def test_lookup_264(cpu, kernel_device, monkeypatch):
    if kernel_device == "cpu":
        # NumPy 2.4 rejects int(array([x])) in Triton's tl.range interpreter.
        from triton.runtime import interpreter

        def scalar_range(*args):
            return range(*(v.handle.data.item() if hasattr(v, "handle") else v for v in args))

        monkeypatch.setattr(interpreter, "range", scalar_range, raising=False)
    table = torch.zeros(4, 264, dtype=torch.uint8)
    table[:, :256] = torch.arange(256, dtype=torch.uint8)
    table[:, [127, 255]] = 128
    table[:, 256:] = torch.arange(123, 131, dtype=torch.uint8) + torch.arange(4)[:, None]
    ids = torch.tensor([[10, 11, 13], [-1, 14, 2**40], [9, 12, 10]])
    ref = torch.empty(3, 4, 256, dtype=torch.bfloat16)
    cpu.engram_cpu_gather_bf16(table.data_ptr(), 264, table.data_ptr()+256, 264,
                              ids.data_ptr(), ref.data_ptr(), 10, 14, 3, 4, 3, 256, 32, 1)
    weights = torch.empty_like(ref, dtype=torch.uint8)
    scales = torch.empty(3, 4, 8, dtype=torch.uint8)
    cpu.engram_cpu_gather_fp8(table.data_ptr(), 264, table.data_ptr()+256, 264,
                             ids.data_ptr(), weights.data_ptr(), scales.data_ptr(),
                             10, 14, 3, 4, 3, 256, 32, 1)
    table, ids = table.to(kernel_device), ids.to(kernel_device)
    out = torch.full_like(ref, 99, device=kernel_device)
    staged_kernel("_engram_lookup_kernel")[(1,)](
        table[:, :256], table[:, 256:], ids, ids, out, 10, 14, 12, *ids.stride(),
        HEAD_START=0, LOCAL_HEADS=4, TOTAL_HEADS=3, DIM=256, QUANT_BLOCK=32,
        BLOCK_R=16, GRID=1, SORTED=0, PACKED=False, OUT_STRIDE=1024,
        SOFTWARE_FP8=True, W_STRIDE_R=264, S_STRIDE_R=264)
    assert torch.equal(out.cpu().view(torch.int16), ref.view(torch.int16))
    import triton.language as tl
    packed = torch.empty(3, 4, 264, dtype=torch.uint8, device=kernel_device)
    staged_kernel("_engram_lookup_kernel")[(1,)](
        table[:, :256], table[:, 256:], ids, ids, packed, 10, 14, 12, *ids.stride(),
        HEAD_START=0, LOCAL_HEADS=4, TOTAL_HEADS=3, DIM=256, QUANT_BLOCK=32,
        BLOCK_R=16, GRID=1, SORTED=0, PACKED=True, OUT_STRIDE=1056,
        WORD=tl.uint64, SOFTWARE_FP8=True, W_STRIDE_R=264, S_STRIDE_R=264)
    assert torch.equal(packed.cpu(), torch.cat((weights, scales), -1))
    out.fill_(99)
    staged_kernel("_engram_dequant_staged_kernel")[(1,)](
        weights.to(kernel_device), scales.to(kernel_device), out, 12,
        DIM=256, QUANT_BLOCK=32, BLOCK_R=16, GRID=1)
    assert torch.equal(out.cpu().view(torch.int16), ref.view(torch.int16))


def test_vl_id_boundary(kernel_device):
    def tensor(values):
        return torch.tensor(values, device=kernel_device)
    out = torch.empty(3, 2, dtype=torch.int32, device=kernel_device)
    staged_kernel("_hash_ids_kernel")[(1, 1)](
        tensor([2, 3, 1]), tensor([0, 5, 7]), tensor([False]*3), tensor([0, 1, 2]),
        tensor([0, 3]), tensor([1, 2, 4]), tensor([101, 101]), tensor([0, 0]),
        tensor([[-1, -1]]), tensor([[False, False]]), out, 3, 0, 1, 1, 1, 1,
        1, 3, 3, 1, 32, 1, -1, 2, 2, 1, 2, 1)
    assert out.tolist() == [[7, 7], [0, 0], [5, 5]]
    # The same out-of-map token in the preceding chunk blocks the older 7.
    staged_kernel("_hash_ids_kernel")[(1, 1)](
        tensor([1]), tensor([0, 5, 7]), tensor([False]), tensor([2]),
        tensor([0, 1]), tensor([1, 2, 4]), tensor([101, 101]), tensor([0, 0]),
        tensor([[3, 2]]), tensor([[False, False]]), out, 1, 0, 1, 1, 1, 1,
        1, 3, 3, 1, 32, 1, -1, 2, 2, 1, 2, 1)
    assert out[0].tolist() == [5, 5]


@pytest.mark.parametrize("m", [1, 8, 16, 32, 48, 64, 96, 128, 129, 192])
def test_marlin_ksplit(r2, m):
    for groups in ([2, 4] if m == 64 else [2]):
        gen = torch.Generator(device="cuda").manual_seed(m)
        x = torch.randint(-2, 3, (m, groups, 4096), device="cuda", generator=gen).bfloat16()
        raw = torch.randint(-3, 4, (groups, 1024, 4096), device="cuda",
                            generator=gen).float().to(torch.float8_e4m3fn).view(torch.uint8)
        scales = torch.randint(125, 129, (groups, 1024, 128), device="cuda",
                               dtype=torch.uint8, generator=gen)
        packed, sp = (torch.stack(items) for items in zip(
            *(pack_marlin(w, s) for w, s in zip(raw, scales))))
        part = torch.empty(groups * 16 * 2 * 32 * 64, device="cuda")
        part.view(torch.int32).fill_(-1)
        out = torch.empty(m, groups, 1024, dtype=x.dtype, device="cuda")
        if groups == 2:
            r2.woa_marlin_ksplit(x, packed, sp, part, out)
        else:
            r2.woa_marlin_ksplit_cfg(x, packed, sp, part, out, 80)
        weight = raw.view(torch.float8_e4m3fn).float() * torch.exp2(
            scales.float() - 127).repeat_interleave(32, -1)
        ref = torch.einsum("mgk,gnk->mgn", x.float(), weight).bfloat16()
        assert torch.equal(out, ref)
        assert (part.view(torch.int32) == -1).all()


def test_kv_insert(r2):
    q = torch.ones(5, 16, 512, device="cuda", dtype=torch.bfloat16)
    kv = torch.ones(5, 512, device="cuda", dtype=q.dtype)
    cache = torch.full((2, 2 * 528 + 16), 73, device="cuda", dtype=torch.uint8)
    slots = torch.tensor([2, -1, 0, 3, 4], device="cuda")
    pos = torch.tensor([0, 0, -1, 1, 1], device="cuda")
    cs = torch.zeros(1, 64, device="cuda")
    cs[:, 32:] = 1
    for index, name in enumerate(("slot_mapping", "positions")):
        for bad in (slots[:-1], slots.view(1, 5), slots.repeat_interleave(2)[::2], slots.cpu()):
            args = [slots, pos]
            args[index] = bad
            with pytest.raises(RuntimeError, match=name):
                r2.fast_qrope_kv_mxfp8_insert(q, kv, cache, *args, cs, 2)
    r2.fast_qrope_kv_mxfp8_insert(q, kv, cache, slots, pos, cs, 2)
    expected = torch.ones_like(q)
    expected[:2, :, 448::2] = -1
    assert torch.equal(q, expected)
    ref = torch.full_like(cache, 73)
    ref[0, :528] = 0
    ref[1, 528:1056] = 0
    ref[1, :512] = 0x78  # 1 / 2^-8 = 256
    ref[1, 448:512:2] = 0xF8
    ref[1, 512:528] = 119
    assert torch.equal(cache, ref)


def test_uva_alias_owner(helpers):
    import gc

    helpers["get_accelerator_view_from_cpu_tensor"] = torch.empty_like
    data = np.zeros((2, 264), dtype=np.uint8)
    owner = weakref.ref(data)
    packed = torch.from_numpy(data)
    obj = SimpleNamespace(cpu_offload=True, _shared_memory=None, _view_src=None,
                          dim=256, block_size=32, row_bytes=256, _packed_host=packed,
                          weight=packed[:, :256], weight_scale_inv=packed[:, 256:])
    alias = helpers["_storage"](obj)[0][:1]
    del obj, packed, data
    gc.collect()
    assert owner() is not None
    del alias
    gc.collect()
    assert owner() is None


def test_stride_warning(helpers, monkeypatch, caplog):
    monkeypatch.setenv("VLLM_DSV41_ENGRAM_PACKED_STRIDE", "265")
    assert helpers["_engram_packed_stride"](264) == 265
    assert "using byte copies" in caplog.text


def test_scale_bounds(woa, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    for byte, ok in [(0, False), (1, True), (134, True), (135, False), (255, False)]:
        assert woa._scale_bf16_ok(torch.tensor([byte, 127], dtype=torch.uint8)) is ok
