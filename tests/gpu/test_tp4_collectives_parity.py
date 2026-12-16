# SPDX-License-Identifier: Apache-2.0
"""Run on a single node with four visible GPUs, directly or via pytest."""

import faulthandler
import os
import random
import tempfile
from datetime import timedelta
from pathlib import Path

import pytest

MODES = ("auto", "pcie_node", "nccl")
ROWS = (
    0,
    1,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    10,
    15,
    16,
    31,
    32,
    39,
    40,
    64,
    96,
    191,
    192,
    193,
    1536,
    3072,
)
H = 5120


def _watch(rank, phase, timeout=15):
    # A Python signal handler cannot interrupt a blocked CUDA driver call.
    # The native watchdog dumps all threads and exits the worker instead.
    print(f"TP4 rank={rank} {phase}", flush=True)
    faulthandler.dump_traceback_later(timeout, exit=True)


def _check_topologies(ar):
    node = [(False, False)] * 12
    hybrid = [(i ^ j == 1, False) for i in range(4) for j in range(4) if i != j]
    for links in (node, hybrid, [(True, True)] * 11 + [(False, False)]):
        for mode in ("auto", "pix", "nvlink", "pcie_node"):
            assert ar._classify_links(links, mode) == "pcie_node"
    for fast, expected in (((True, False), "nvlink"), ((False, True), "pcie")):
        assert ar._classify_links([fast] * 12, "auto") == expected
        assert ar._classify_links([fast] * 12, "pcie_node") == "pcie_node"
        assert ar._classify_links([fast] * 12, "nccl") is None
    assert not ar.supports_ampere_all_gather("pcie_node")
    assert not ar.supports_ampere_all_gather(None)
    assert ar.default_ampere_ag_capacity("pcie_node", 64) == 0
    switch = [(False, True)] * 12
    assert ar._classify_links(switch, "pix") == "pcie"
    assert ar._classify_links(switch, "nvlink") == "pcie_node"
    assert ar._classify_links(switch[:-1], "auto") is None
    assert ar._classify_links([(True, False)] * 12, "legacy") == "nvlink"


def _check_votes(ar, group, device, rank):
    key = "VLLM_DSV41_TP4_TOPO"
    with pytest.MonkeyPatch.context() as patch:
        for mode in ("invalid", "nccl" if rank == 0 else "auto"):
            patch.setenv(key, mode)
            with pytest.raises(ValueError, match="inconsistent"):
                ar._detect_topology(group, device)
        patch.setenv(key, "auto")

        def unavailable(_):
            raise RuntimeError("NVML unavailable")

        patch.setattr(ar, "_probe_links", unavailable)
        assert ar._detect_topology(group, device) == "pcie_node"
        patch.setattr(ar, "_probe_links", lambda _: [(False, True)] * 12)
        patch.setenv(key, "pcie")
        assert ar._detect_topology(group, device) == "pcie"
        patch.delenv(key)
        for legacy, expected in (
            ("0", None),
            ("1", "pcie"),
            ("force", "pcie"),
            ("ring", "pcie_node"),
        ):
            patch.setenv("VLLM_DSV41_AMPERE_PCIE_COLLECTIVES", legacy)
            assert ar._detect_topology(group, device) == expected
        patch.setenv(key, "auto")
        if rank == 0:

            def broken(*args):
                raise ValueError("injected peer failure")

            patch.setattr(ar.torch.cuda, "can_device_access_peer", broken)
        assert ar._detect_topology(group, device) is None


def _worker(rank, mode, url):
    os.environ["VLLM_DSV41_TP4_TOPO"] = mode
    import torch
    import torch.distributed as dist

    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    from vllm.distributed.device_communicators.cuda_communicator import CudaCommunicator
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere import (
        all_reduce as ar,
    )
    from vllm.models.deepseek_v41.nvidia.specialized_decode.ampere.all_gather import (
        AmpereAllGather,
    )

    _watch(rank, "setup", 300)
    _check_topologies(ar)
    dist.init_process_group(
        "nccl", init_method=url, rank=rank, world_size=4, timeout=timedelta(seconds=300)
    )
    group = dist.group.WORLD
    cpu = dist.new_group(backend="gloo")
    if mode == "auto":
        with pytest.MonkeyPatch.context() as patch:
            if rank == 0:
                patch.setenv("VLLM_DSV41_TP4_TOPO", "nccl")
            with pytest.raises(ValueError, match="inconsistent TP4 NCCL"):
                CudaCommunicator(cpu, device, group, unique_name="tp:0")
    comm = CudaCommunicator(cpu, device, group, unique_name="tp:0")
    _watch(rank, mode + " topology")
    if mode == "auto":
        _check_votes(ar, group, device, rank)
    topo = ar._resolved_topology(group, device)
    assert comm._tp4_nccl == (mode == "nccl")
    if mode == "nccl":
        assert topo is None
    elif mode == "pcie_node":
        assert topo == "pcie_node", (
            "forced ring requires four mutually accessible peers"
        )
    else:
        assert topo in ("pcie_node", "pcie", "nvlink"), "auto did not exercise P2P"
    if rank == 0:
        print(f"{mode} selected {topo}", flush=True)
    _watch(rank, "compile and rendezvous", 300)
    capacity = ar.default_ampere_ar_capacity(topo)
    reduce = gather = None
    if topo:
        reduce = ar.AmpereAllReduce(
            group,
            H,
            device,
            capacity=capacity,
            topology=topo,
            top_k=2,
            oneshot_capacity=ar.default_ampere_ar_oneshot_max_rows(topo),
            ring_min_rows=ar.default_ampere_ar_ring_min_rows(topo),
            use_recdouble_oneshot=topo == "pcie_node",
        )
        if not ar.supports_ampere_all_gather(topo):
            assert topo == "pcie_node" and reduce.kernel is None
            assert reduce.ring_min_rows == 1 and reduce.use_recdouble_oneshot
        else:
            gather = AmpereAllGather(group, 128, 192, device, side_by_side=True)
    if topo is None:
        assert reduce is None
        assert comm.pynccl_comm is not None and not comm.pynccl_comm.disabled
    if topo == "pcie_node":
        assert gather is None
    dist.barrier()
    _watch(rank, "warmup")
    bf = torch.bfloat16
    weight = torch.ones(H, device=device, dtype=bf)
    torch.manual_seed(42 + rank)

    def reference(x):
        ref = x.float().clone()
        dist.all_reduce(ref)
        return ref

    def run(x):
        if not x.numel():
            return x.clone()
        if reduce is not None and reduce.supports(x):
            return reduce(x)
        return comm.all_reduce(x)

    def mixes(m):
        residual = torch.randint(-4, 5, (m, 4, H), device=device).to(bf)
        post = torch.ones(m, 4, device=device)
        comb = torch.eye(4, device=device).expand(m, 4, 4).contiguous()
        return residual, post, comb, None, weight, 1e-6

    def fused(x, args):
        if reduce is not None and reduce.supports(x):
            return reduce.post_collapse(x, *args, write_aux=True)
        streams = args[0] + run(x)[:, None, :]
        first = streams[:, 0].float()
        return (
            streams,
            (first * torch.rsqrt(first.square().mean(-1, True) + 1e-6)).to(bf),
            streams.float().mean(1).to(bf),
        )

    def check_fused(result, ref, original):
        streams, layer, aux = result
        expected = (original.float() + ref[:, None, :]).to(bf)
        assert streams.data_ptr() != original.data_ptr()
        torch.testing.assert_close(streams, expected, atol=0, rtol=0)
        first = expected[:, 0].float()
        norm = first * torch.rsqrt(first.square().mean(-1, True) + 1e-6)
        torch.testing.assert_close(layer.float(), norm, atol=0.001, rtol=0.008)
        torch.testing.assert_close(aux, expected.float().mean(1).to(bf), atol=0, rtol=0)

    def finalize(op, x, args):
        m = x.shape[0]
        routes = torch.stack((x, -x), dim=1).flatten(0, 1)
        weights = torch.full((m, 2), 0.5, device=device)
        weights[:, 1] = -0.5
        return op.finalize_post_collapse(
            routes, weights, torch.zeros_like(x), *args, write_aux=True
        )

    if mode == "auto":
        for family, sizes in (
            ("twoshot", range(1, 10)),
            ("oneshot", range(1, 3)),
            ("hdb", range(10, 40)),
        ):
            _watch(rank, f"compile {family}", 300)
            op = ar.AmpereAllReduce(
                group, H, device, capacity=40, top_k=2, _force_family=family
            )
            _watch(rank, family)
            for m in sizes:
                x = torch.randint(-8, 9, (m, H), device=device).to(bf)
                ref = reference(x)
                torch.testing.assert_close(op(x).float(), ref, atol=0, rtol=0)
                args = mixes(m)
                check_fused(op.post_collapse(x, *args, write_aux=True), ref, args[0])
                check_fused(finalize(op, x, args), ref, args[0])
            torch.cuda.synchronize()
            dist.barrier()
            del op

    rows = ROWS + ((383, 384, 385) if capacity == 384 else ())
    for m in rows:
        _watch(rank, f"{mode} M={m}")
        x = torch.randint(-8, 9, (m, H), device=device).to(bf)
        if reduce is not None:
            assert reduce.supports(x) == (0 < m <= capacity)
        if m == 0:
            assert run(x).shape == x.shape
            continue
        ref = reference(x)
        torch.testing.assert_close(run(x).float(), ref, atol=0, rtol=0)
        args = mixes(m)
        saved = args[0].clone()
        result = fused(x, args)
        assert result[0].data_ptr() != args[0].data_ptr()
        check_fused(result, ref, saved)
        assert torch.equal(saved, args[0])
        if reduce is not None and reduce.supports(x):
            weights = torch.ones(m, 2, device=device)
            routes = torch.stack((x, -x), 1).flatten(0, 1)
            result = reduce.finalize_post_collapse(
                routes, weights, x, *args, write_aux=True
            )
            check_fused(result, ref, saved)
        local = x[:, :64].contiguous()
        parts = [torch.empty_like(local) for _ in range(4)]
        dist.all_gather(parts, local)
        got = (
            gather.gather_columns(local)
            if gather is not None and m <= 192
            else comm.all_gather(local, -1)
        )
        assert torch.equal(got, torch.cat(parts, dim=1))
        packed = x[:, :256].contiguous().reshape(m * 4, 64)
        rs = comm.reduce_scatter(packed, 0)
        torch.testing.assert_close(
            rs.float(), reference(packed).chunk(4)[rank], atol=0, rtol=0
        )
        del result, args, saved, ref
    _watch(rank, "alignment and sentinel")
    if reduce is not None:
        with pytest.raises(ValueError):
            ar.AmpereAllReduce(group, H + 1, device, topology=topo)
        for invalid in (
            torch.empty(1, 2, H, device=device, dtype=bf),
            torch.empty(2, H, device=device, dtype=torch.float32),
            torch.empty(2, H, device="cpu", dtype=bf),
            torch.empty(H, 2, device=device, dtype=bf).t(),
        ):
            assert not reduce.supports(invalid)
            with pytest.raises(ValueError):
                reduce(invalid)

        def fail_compile(*args):
            raise RuntimeError("injected finalize compiler failure")

        for failure in ("environment", "compiler"):
            _watch(rank, f"asymmetric {failure} failure")
            with pytest.MonkeyPatch.context() as patch:
                if rank == 0:
                    if failure == "environment":
                        patch.setenv("VLLM_DSV41_AMPERE_AR_HDB_MIN_ROWS", "bad")
                    else:
                        compiler = (
                            "_ring_finalize_kernel"
                            if reduce.ring_min_rows
                            else "_finalize_kernel"
                        )
                        patch.setattr(ar, compiler, fail_compile)
                with pytest.raises(ValueError, match=r"setup failed on ranks \[0\]"):
                    ar.AmpereAllReduce(
                        group,
                        H,
                        device,
                        capacity=capacity,
                        top_k=2,
                        topology=topo,
                        oneshot_capacity=reduce.oneshot_capacity,
                        ring_min_rows=reduce.ring_min_rows,
                    )
    for x in (
        torch.ones(2, H + 1, device=device, dtype=bf),
        torch.ones(2 * H + 1, device=device, dtype=bf)[1:].view(2, H),
    ):
        if reduce is not None:
            assert not reduce.supports(x)
        torch.testing.assert_close(run(x).float(), reference(x))
    for m in (1, 2, 3):
        _watch(rank, f"sentinel M={m}")
        x = torch.full((m, H), -0.0, device=device, dtype=bf)
        x[:, 0] = float("inf")
        x[:, 1] = float("nan")
        x[:, 2] = -float("inf")
        x[:, 3] = (1024.0, 1.0, 2.0, 3.0)[rank]
        ref = reference(x)

        def check_special(actual, expected):
            torch.testing.assert_close(
                actual.float(), expected, equal_nan=True, atol=0, rtol=0.016
            )

        check_special(run(x), ref)
        if reduce is not None and reduce.supports(x):
            args = mixes(m)
            args[0].fill_(-0.0)
            args[0][:, :, 4] = float("nan")
            ref[:, 4] = float("nan")
            routes = torch.zeros(m * 2, H, device=device, dtype=bf)
            routes[:, 5] = -0.0
            routes[:, 6] = float("nan")
            weights = torch.full((m, 2), -1.0, device=device)
            for final in (False, True):
                if final:
                    ref[:, 6] = float("nan")
                    result = reduce.finalize_post_collapse(
                        routes, weights, x, *args, write_aux=True
                    )
                else:
                    result = fused(x, args)
                check_special(result[0], ref[:, None, :].expand(-1, 4, -1))
                check_special(result[2], ref)
                assert result[1].isnan().all().item()

    # Fractional inputs exercise BF16 hop rounding, including cancellation.
    x = torch.randn(31, H, device=device).to(bf)
    bound = reference(x.abs()) * 0.016
    assert ((run(x).float() - reference(x)).abs() <= bound).all().item()

    _watch(rank, "500 mixed epochs")
    # No reference collective or host synchronization between launches.
    pending = []
    for epoch in range(500):
        m = (1, 2, 3, 6, 9, 10, 32, 40)[epoch % 8]
        value = epoch % 41 - 20 + rank
        x = torch.full((m, H), value, device=device, dtype=bf)
        if epoch % 3 == 0 or reduce is None or not reduce.supports(x):
            pending.append(run(x))
        else:
            args = mixes(m)
            args[0].zero_()
            result = fused(x, args) if epoch % 3 == 1 else finalize(reduce, x, args)
            pending.append(result[2])
    torch.cuda.synchronize()
    for epoch, out in enumerate(pending):
        assert (out == 4 * (epoch % 41 - 20) + 6).all().item(), epoch
    del pending

    def graph_ops(x, args):
        local = x[:, :64].contiguous()
        if reduce is None:
            packed = x[:, :256].contiguous().reshape(-1, 64)
            return (
                comm.all_reduce(x),
                comm.all_gather(local, 0),
                comm.reduce_scatter(packed, 0),
            )
        columns = gather.gather_columns(local) if gather is not None else None
        return reduce(x), fused(x, args), columns

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        graphs = []
        for m in (1, 6, 32, 96):
            if reduce is not None and m > capacity:
                continue
            _watch(rank, f"capture M={m}")
            args = mixes(m)
            x = torch.ones(m, H, device=device, dtype=bf)
            for _ in range(3):
                graph_ops(x, args)
            stream.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                outputs = graph_ops(x, args)
            graphs.append((graph, x, args, outputs))
        order = list(range(len(graphs))) * 100
        random.Random(42).shuffle(order)
        for epoch, idx in enumerate(order):
            if epoch % 20 == 0:
                _watch(rank, f"interleaved replay {epoch}")
            graph, x, args, outputs = graphs[idx]
            value = epoch % 101 - 50
            x.fill_(value + rank)
            graph.replay()
            ref = torch.full_like(x, 4 * value + 6, dtype=torch.float32)
            torch.testing.assert_close(outputs[0].float(), ref, atol=0, rtol=0)
            if reduce is None:
                columns = outputs[1].reshape(4, -1, 64)
                torch.testing.assert_close(
                    outputs[2].float(), ref[:, :64], atol=0, rtol=0
                )
            else:
                check_fused(outputs[1], ref, args[0])
                columns = outputs[2]
                if columns is not None:
                    columns = columns.reshape(-1, 4, 64).transpose(0, 1)
            if columns is not None:
                for peer, part in enumerate(columns):
                    assert (part == value + peer).all().item()
        stream.synchronize()
        del graphs, graph, outputs, columns
    _watch(rank, "teardown")
    torch.cuda.synchronize()
    dist.barrier()
    reduce = gather = None
    comm.destroy()
    dist.destroy_process_group(cpu)
    dist.destroy_process_group()
    faulthandler.cancel_dump_traceback_later()


def _spawn(mode):
    import torch.multiprocessing as mp

    with tempfile.TemporaryDirectory() as directory:
        url = (Path(directory) / "rdzv").as_uri()
        mp.spawn(_worker, args=(mode, url), nprocs=4)


@pytest.mark.parametrize("mode", MODES)
def test_tp4_collectives_parity(mode):
    torch = pytest.importorskip("torch")
    if torch.cuda.device_count() < 4:
        pytest.skip("requires four visible CUDA devices")
    _spawn(mode)


if __name__ == "__main__":
    for mode in MODES:
        _spawn(mode)
