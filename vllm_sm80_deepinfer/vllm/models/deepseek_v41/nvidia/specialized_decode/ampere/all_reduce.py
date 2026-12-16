# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The TP all-reduce of DeepSeek-V4.1's decode boundaries on SM80, in CuTe DSL.

TP4 reduces a BF16 attention or MoE partial at each decode boundary.
The switch path scatters contiguous 16-byte fragments to their owners.
Each owner combines the local slice and three peer slices in shared memory
using the FP32 tree (0 + 1) + (2 + 3), then pushes rounded BF16 fragments
back to the other ranks. NODE uses a six-hop ring or two-hop recursive
doubling for tiny fused rows.

The payload is the readiness signal. A receiver polls all eight BF16 lanes
of a fragment until none is negative zero. Senders sanitize negative zero
to positive zero, including after rounding intermediate sums.

A reader resets the slots it consumed to the sentinel. The mailbox has three
generations, and each row (CTA) keeps the generation its next call uses,
advanced modulo three by every call: a peer writes the same generation of a
row again three calls later, which needs this rank's push of two calls later,
issued after this call completed. All ranks run the same sequence of calls
with the same row counts, so a row's generation agrees across ranks; it is
per row because a call of fewer rows leaves the other rows' generations
alone. The mailbox starts as sentinels and the generations at zero, so the
kernel needs no per-launch initialization and is CUDA-graph safe.

A row's CTA waits for the same row's CTA on every peer, so all of a call's
CTAs must be resident at once on every rank. A call therefore launches at
most one CTA per SM, whatever the kernel's registers, and above that many
rows each CTA takes rows `ctas` apart in increasing order: the lowest
unfinished row is then in progress on every rank, so every call completes.
This also needs every kernel that runs beside a call to finish without
waiting on it, which holds for the only one, the side-stream mHC
coefficients.

`TwoShotAllReducePostCollapse` is the same all-reduce followed, in the
same CTA, by the mHC boundary's post-mix, collapse and RMSNorm
(`mhc.PostCollapse`, whose CTAs have the same shape: a row per CTA, eight
values per thread). The loads that do not depend on the sum (the row's
streams, mixes and norm weight) are issued before polling, so they
overlap the waits, and the reduced row never goes back to memory: the
boundary saves a launch and a round trip of the sublayer output.

`TwoShotAllReduceFinalizePostCollapse` takes a MoE output whose top-k
reduction is still open (`UnfinalizedMoEOutput` with one unweighted GEMM2
row per route, routes of a token adjacent): before the scatter, each thread
forms its fragment of the rank's partial row from the token's `top_k`
route rows, their routing weights and the shared expert's row. The MoE's
top-k sum and shared-expert add then need no kernels of their own, as on
SM90, whose fused all-reduce does the same.

Ring rounds to BF16 at each hop. HDB and RecDouble round pair sums.
Numerics for TwoShot: each rank's slice sums the `world` partials in FP32 in a fixed
butterfly order and rounds once to BF16, so every rank gets the same bits;
the order differs from vLLM's kernels, so results differ from theirs by FP32
rounding of the sum. The fused variant's results are bitwise those of the
all-reduce followed by `PostCollapse`. The finalize variant forms the
partial row in FP32, a fused multiply-add per route in route order plus the
shared row, rounded once to BF16 (as SM90's kernel), so it differs from
vLLM's own top-k sum by rounding.
"""

import os
from functools import cache
from weakref import WeakKeyDictionary

import cuda.bindings.driver as cuda
import cutlass
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
from cutlass import Float32, Int32, Int64, Uint32, cute
from cutlass._mlir.dialects import llvm
from cutlass.cute.runtime import make_fake_stream
from cutlass.cutlass_dsl import T, dsl_user_op

from vllm.logger import init_logger
from vllm.models.common.ops.moe_tail_fusion.primitives import (
    LAMPORT_GENERATIONS,
    NEGATIVE_ZERO_BF16_PAIR,
    current_cu_stream,
    fragment_has_negative_zero,
    sanitize_negative_zero_u32,
    store_global_u32x4,
)
from vllm.platforms import current_platform

from .codecs import f32_from_bits, load_s32, load_u32, store_u32
from .mhc import (
    HC,
    PostCollapse,
    _select_first_stream,
    bf16_high,
    bf16_low,
    fma,
    pack,
    pack_bf16x2,
    unpack,
)

logger = init_logger(__name__)

# BF16 values per fragment (one 16-byte store) and bytes per fragment.
VEC = 8
FRAGMENT_BYTES = 16
# Decode defaults to 32 requests with six rows each.
MAX_ROWS = 192
HARD_MAX_ROWS = 384


def _asm(result, operands, text, constraints, side_effects, loc, ip):
    """One inline PTX statement."""
    return llvm.inline_asm(
        result,
        operands,
        text,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def load_u64(address: Int64, *, loc=None, ip=None) -> Int64:
    """One 64-bit word that the kernel only reads (a mailbox base)."""
    return Int64(
        _asm(
            T.i64(),
            [Int64(address).ir_value(loc=loc, ip=ip)],
            "ld.global.nc.u64 $0, [$1];",
            "=l,l",
            False,
            loc,
            ip,
        )
    )


@dsl_user_op
def load_fragment(address: Int64, *, volatile: bool = False, loc=None, ip=None):
    """A 16-byte fragment as four words; `volatile` for polling a slot that
    peers store into."""
    opcode = "ld.volatile.global.v4.u32" if volatile else "ld.global.v4.u32"
    loaded = _asm(
        llvm.StructType.get_literal([T.i32()] * 4),
        [Int64(address).ir_value(loc=loc, ip=ip)],
        f"{opcode} {{$0, $1, $2, $3}}, [$4];",
        "=r,=r,=r,=r,l",
        volatile,
        loc,
        ip,
    )
    return [
        Uint32(llvm.extractvalue(T.i32(), loaded, [i], loc=loc, ip=ip))
        for i in range(4)
    ]


def store_fragment(address: Int64, words: list) -> None:
    """Store a 16-byte fragment, to this rank's memory or a peer's."""
    store_global_u32x4(Int64(address), [Uint32(word) for word in words], volatile=True)


@dsl_user_op
def _store_rel_sys_v4(
    address: Int64,
    w0: Uint32,
    w1: Uint32,
    w2: Uint32,
    w3: Uint32,
    *,
    loc=None,
    ip=None,
) -> None:
    _asm(
        None,
        [
            Int64(address).ir_value(loc=loc, ip=ip),
            Uint32(w0).ir_value(loc=loc, ip=ip),
            Uint32(w1).ir_value(loc=loc, ip=ip),
            Uint32(w2).ir_value(loc=loc, ip=ip),
            Uint32(w3).ir_value(loc=loc, ip=ip),
        ],
        "st.relaxed.sys.global.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        True,
        loc,
        ip,
    )


def store_fragment_ring(address: Int64, words: list) -> None:
    """System-scope relaxed 16-byte P2P store for coalesced push-ring."""
    _store_rel_sys_v4(
        Int64(address),
        Uint32(words[0]),
        Uint32(words[1]),
        Uint32(words[2]),
        Uint32(words[3]),
    )


@cute.jit
def poll(address: Int64, words: cute.Tensor):
    """Wait until the slot at `address` holds no sentinel, read it into
    `words` and reset it to the sentinel."""
    fragment = load_fragment(address, volatile=True)
    for i in cutlass.range_constexpr(4):
        words[i] = fragment[i]
    dirty = fragment_has_negative_zero(words)
    while dirty:
        fragment = load_fragment(address, volatile=True)
        for i in cutlass.range_constexpr(4):
            words[i] = fragment[i]
        dirty = fragment_has_negative_zero(words)
    sentinel = Uint32(NEGATIVE_ZERO_BF16_PAIR)
    store_fragment(address, [sentinel] * 4)


@cute.jit
def poll_no_reset(address: Int64, words: cute.Tensor):
    """Wait until the slot at `address` holds no sentinel and read it into
    `words`, deferring the sentinel reset off the critical path."""
    fragment = load_fragment(address, volatile=True)
    for i in cutlass.range_constexpr(4):
        words[i] = fragment[i]
    dirty = fragment_has_negative_zero(words)
    while dirty:
        fragment = load_fragment(address, volatile=True)
        for i in cutlass.range_constexpr(4):
            words[i] = fragment[i]
        dirty = fragment_has_negative_zero(words)


class TwoShotAllReduce:
    """The push-based two-shot Lamport all-reduce; see the module docstring.

    `world` ranks, rows of `hidden` BF16 values, at most `capacity`
    rows a call.
    """

    def __init__(self, hidden: int, world: int, capacity: int):
        assert world == 4 and hidden % (VEC * world) == 0
        self.hidden = hidden
        self.world = world
        self.capacity = capacity
        # Fragments of a row (threads per CTA) and of a rank's slice.
        self.fragments = hidden // VEC
        self.slice_fragments = self.fragments // world
        # Byte offset of the gather slots after the scatter slots.
        self.gather_base = LAMPORT_GENERATIONS * capacity * hidden * 2

    def mailbox_bytes(self) -> int:
        """Bytes of a rank's mailbox: scatter and gather slots, three
        generations each."""
        return 2 * self.gather_base

    @cute.jit
    def __call__(
        self,
        x: Int64,
        out: Int64,
        peers: Int64,
        generations: Int64,
        rank: Int32,
        rows: Int32,
        ctas: Int32,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class Storage:
            sc: cute.struct.MemRange[Uint32, self.fragments * 4]

        self.kernel(x, out, peers, generations, rank, rows, Storage).launch(
            grid=(ctas, 1, 1), block=[self.fragments, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        x: Int64,
        out: Int64,
        peers: Int64,
        generations: Int64,
        rank: Int32,
        rows: Int32,
        Storage: cutlass.Constexpr,
    ):
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(Storage)
        sSc = storage.sc.get_tensor(cute.make_layout(self.fragments * 4))
        ctas, _, _ = cute.arch.grid_dim()
        local = load_u64(peers + Int64(rank) * 8)
        owner = tid // self.slice_fragments
        owner_peer = load_u64(peers + Int64(owner) * 8)
        frag_c = tid % self.slice_fragments
        sentinel = Uint32(NEGATIVE_ZERO_BF16_PAIR)
        # Rows in increasing order, ``ctas`` apart (see the module docstring).
        while row < rows:
            generation_address = generations + Int64(row) * 4
            generation = load_s32(generation_address)
            words = cute.make_rmem_tensor(cute.make_layout(4), Uint32)
            partial = load_fragment(
                x + (Int64(row) * self.fragments + tid) * FRAGMENT_BYTES
            )
            self.scatter_coalesced(
                partial, owner, owner_peer, rank, generation, row, tid, frag_c, sSc
            )
            ga_addr = self.reduce_gather_coalesced(
                local,
                owner,
                owner_peer,
                rank,
                generation,
                row,
                tid,
                frag_c,
                sSc,
                words,
                sentinel,
            )
            store_fragment(
                out + (Int64(row) * self.fragments + tid) * FRAGMENT_BYTES,
                [words[i] for i in range(4)],
            )
            if owner != rank:
                store_fragment(ga_addr, [sentinel] * 4)
            # Every thread has read the generation; advance it for the next call.
            cute.arch.barrier()
            if tid == 0:
                store_u32(
                    generation_address,
                    Uint32((generation + 1) % LAMPORT_GENERATIONS),
                )
            row += ctas

    @cute.jit
    def scatter_coalesced(
        self,
        partial: list,
        owner: Int32,
        owner_peer: Int64,
        rank: Int32,
        generation: Int32,
        row: Int32,
        tid: Int32,
        frag_c: Int32,
        sSc: cute.Tensor,
    ):
        """Phase 1: 512B coalesced push to peers. Keep the local slice in SMEM."""
        sanitized = [sanitize_negative_zero_u32(word) for word in partial]
        if owner != rank:
            store_fragment_ring(
                owner_peer + self.scatter_slot(generation, rank, row, frag_c),
                sanitized,
            )
        else:
            for i in cutlass.range_constexpr(4):
                sSc[tid * 4 + i] = sanitized[i]

    @cute.jit
    def reduce_gather_coalesced(
        self,
        local: Int64,
        owner: Int32,
        owner_peer: Int64,
        rank: Int32,
        generation: Int32,
        row: Int32,
        tid: Int32,
        frag_c: Int32,
        sSc: cute.Tensor,
        words: cute.Tensor,
        sentinel: Uint32,
    ) -> Int64:
        """Phase 2+3: 512B coalesced poll, exact tree sum and gather (Skip-Local)."""
        sc_addr = local + self.scatter_slot(generation, owner, row, frag_c)
        if owner != rank:
            poll_no_reset(sc_addr, words)
            for i in cutlass.range_constexpr(4):
                sSc[tid * 4 + i] = words[i]
        cute.arch.barrier()
        s0 = unpack(
            [sSc[(0 * self.slice_fragments + frag_c) * 4 + i] for i in range(4)]
        )
        s1 = unpack(
            [sSc[(1 * self.slice_fragments + frag_c) * 4 + i] for i in range(4)]
        )
        s01 = [s0[e] + s1[e] for e in range(VEC)]
        s2 = unpack(
            [sSc[(2 * self.slice_fragments + frag_c) * 4 + i] for i in range(4)]
        )
        s3 = unpack(
            [sSc[(3 * self.slice_fragments + frag_c) * 4 + i] for i in range(4)]
        )
        s23 = [s2[e] + s3[e] for e in range(VEC)]
        sums = [s01[e] + s23[e] for e in range(VEC)]
        reduced = [
            sanitize_negative_zero_u32(pack_bf16x2(sums[2 * i], sums[2 * i + 1]))
            for i in range(4)
        ]
        if owner != rank:
            store_fragment_ring(
                owner_peer
                + self.gather_slot(
                    generation, row, rank * self.slice_fragments + frag_c
                ),
                reduced,
            )
            store_fragment(sc_addr, [sentinel] * 4)
        ga_addr = local + self.gather_slot(generation, row, tid)
        if owner != rank:
            poll_no_reset(ga_addr, words)
        else:
            for i in cutlass.range_constexpr(4):
                words[i] = reduced[i]
        return ga_addr

    @cute.jit
    def scatter_slot(
        self, generation: Int32, source: Int32, row: Int32, fragment: Int32
    ) -> Int64:
        """Byte offset of a scatter slot in a mailbox."""
        return (
            ((Int64(generation) * self.world + source) * self.capacity + row)
            * self.slice_fragments
            + fragment
        ) * FRAGMENT_BYTES

    @cute.jit
    def gather_slot(self, generation: Int32, row: Int32, fragment: Int32) -> Int64:
        """Byte offset of a gather slot in a mailbox."""
        return (
            self.gather_base
            + ((Int64(generation) * self.capacity + row) * self.fragments + fragment)
            * FRAGMENT_BYTES
        )


class TwoShotAllReducePostCollapse(TwoShotAllReduce):
    """`TwoShotAllReduce` followed in the same CTA by `PostCollapse`
    (with the post-mix); see the module docstring."""

    def __init__(self, hidden: int, world: int, capacity: int, write_aux: bool):
        super().__init__(hidden, world, capacity)
        self.collapse = PostCollapse(hidden, has_post=True, write_aux=write_aux)

    @cute.jit
    def __call__(
        self,
        x: Int64,
        peers: Int64,
        generations: Int64,
        rank: Int32,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        weight: Int64,
        residual_out: Int64,
        layer_input: Int64,
        aux: Int64,
        rows: Int32,
        ctas: Int32,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class Storage:
            sums: cute.struct.MemRange[Float32, self.collapse.warps]
            sc: cute.struct.MemRange[Uint32, self.fragments * 4]

        self.kernel(
            x,
            peers,
            generations,
            rank,
            residual,
            post,
            comb,
            pre,
            pre_stride,
            weight,
            residual_out,
            layer_input,
            aux,
            rows,
            eps,
            Storage,
        ).launch(grid=(ctas, 1, 1), block=[self.fragments, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        x: Int64,
        peers: Int64,
        generations: Int64,
        rank: Int32,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        weight: Int64,
        residual_out: Int64,
        layer_input: Int64,
        aux: Int64,
        rows: Int32,
        eps: Float32,
        Storage: cutlass.Constexpr,
    ):
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(Storage)
        sSums = storage.sums.get_tensor(cute.make_layout(self.collapse.warps))
        sSc = storage.sc.get_tensor(cute.make_layout(self.fragments * 4))
        ctas, _, _ = cute.arch.grid_dim()
        local = load_u64(peers + Int64(rank) * 8)
        owner = tid // self.slice_fragments
        owner_peer = load_u64(peers + Int64(owner) * 8)
        frag_c = tid % self.slice_fragments
        sentinel = Uint32(NEGATIVE_ZERO_BF16_PAIR)
        # Rows in increasing order, ``ctas`` apart (see the module docstring).
        while row < rows:
            generation_address = generations + Int64(row) * 4
            generation = load_s32(generation_address)
            partial = load_fragment(
                x + (Int64(row) * self.fragments + tid) * FRAGMENT_BYTES
            )
            # Push 512B to peers now so PCIe traffic overlaps load_row.
            self.scatter_coalesced(
                partial, owner, owner_peer, rank, generation, row, tid, frag_c, sSc
            )
            loaded = self.collapse.load_row(
                residual, post, comb, pre, pre_stride, weight, row, tid
            )
            words = cute.make_rmem_tensor(cute.make_layout(4), Uint32)
            ga_addr = self.reduce_gather_coalesced(
                local,
                owner,
                owner_peer,
                rank,
                generation,
                row,
                tid,
                frag_c,
                sSc,
                words,
                sentinel,
            )
            xs = unpack([words[i] for i in range(4)])
            self.collapse.finish_row(
                xs, loaded, residual_out, layer_input, aux, eps, sSums, row, tid
            )
            if owner != rank:
                store_fragment(ga_addr, [sentinel] * 4)
            # Every thread has read the generation; advance it for the next call.
            cute.arch.barrier()
            if tid == 0:
                store_u32(
                    generation_address,
                    Uint32((generation + 1) % LAMPORT_GENERATIONS),
                )
            row += ctas


class TwoShotAllReduceFinalizePostCollapse(TwoShotAllReducePostCollapse):
    """`TwoShotAllReducePostCollapse` of a MoE output with its top-k
    reduction open, `top_k` routes a token; see the module docstring."""

    def __init__(
        self, hidden: int, world: int, capacity: int, write_aux: bool, top_k: int
    ):
        super().__init__(hidden, world, capacity, write_aux)
        self.top_k = top_k

    @cute.jit
    def __call__(
        self,
        routes: Int64,
        route_weights: Int64,
        shared: Int64,
        peers: Int64,
        generations: Int64,
        rank: Int32,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        weight: Int64,
        residual_out: Int64,
        layer_input: Int64,
        aux: Int64,
        rows: Int32,
        ctas: Int32,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class Storage:
            sums: cute.struct.MemRange[Float32, self.collapse.warps]
            sc: cute.struct.MemRange[Uint32, self.fragments * 4]

        self.kernel(
            routes,
            route_weights,
            shared,
            peers,
            generations,
            rank,
            residual,
            post,
            comb,
            pre,
            pre_stride,
            weight,
            residual_out,
            layer_input,
            aux,
            rows,
            eps,
            Storage,
        ).launch(grid=(ctas, 1, 1), block=[self.fragments, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        routes: Int64,
        route_weights: Int64,
        shared: Int64,
        peers: Int64,
        generations: Int64,
        rank: Int32,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        weight: Int64,
        residual_out: Int64,
        layer_input: Int64,
        aux: Int64,
        rows: Int32,
        eps: Float32,
        Storage: cutlass.Constexpr,
    ):
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(Storage)
        sSums = storage.sums.get_tensor(cute.make_layout(self.collapse.warps))
        sSc = storage.sc.get_tensor(cute.make_layout(self.fragments * 4))
        ctas, _, _ = cute.arch.grid_dim()
        local = load_u64(peers + Int64(rank) * 8)
        owner = tid // self.slice_fragments
        owner_peer = load_u64(peers + Int64(owner) * 8)
        frag_c = tid % self.slice_fragments
        sentinel = Uint32(NEGATIVE_ZERO_BF16_PAIR)
        top_k = self.top_k
        # Rows in increasing order, ``ctas`` apart (see the module docstring).
        while row < rows:
            generation_address = generations + Int64(row) * 4
            generation = load_s32(generation_address)
            # Load only MoE route rows + weights + shared first so we can push
            # scatter ASAP and overlap PCIe flight with local collapse.load_row!
            route_words = [
                load_fragment(
                    routes
                    + ((Int64(row) * top_k + k) * self.fragments + tid) * FRAGMENT_BYTES
                )
                for k in range(top_k)
            ]
            scales = [
                f32_from_bits(load_u32(route_weights + (Int64(row) * top_k + k) * 4))
                for k in range(top_k)
            ]
            shared_words = load_fragment(
                shared + (Int64(row) * self.fragments + tid) * FRAGMENT_BYTES
            )
            sums = unpack(route_words[0])
            sums = [value * scales[0] for value in sums]
            for k in cutlass.range_constexpr(1, top_k):
                values = unpack(route_words[k])
                sums = [fma(values[e], scales[k], sums[e]) for e in range(VEC)]
            shared_values = unpack(shared_words)
            partial = pack([sums[e] + shared_values[e] for e in range(VEC)])
            self.scatter_coalesced(
                partial, owner, owner_peer, rank, generation, row, tid, frag_c, sSc
            )
            loaded = self.collapse.load_row(
                residual, post, comb, pre, pre_stride, weight, row, tid
            )
            words = cute.make_rmem_tensor(cute.make_layout(4), Uint32)
            ga_addr = self.reduce_gather_coalesced(
                local,
                owner,
                owner_peer,
                rank,
                generation,
                row,
                tid,
                frag_c,
                sSc,
                words,
                sentinel,
            )
            xs = unpack([words[i] for i in range(4)])
            self.collapse.finish_row(
                xs, loaded, residual_out, layer_input, aux, eps, sSums, row, tid
            )
            if owner != rank:
                store_fragment(ga_addr, [sentinel] * 4)
            # Every thread has read the generation; advance it for the next call.
            cute.arch.barrier()
            if tid == 0:
                store_u32(
                    generation_address,
                    Uint32((generation + 1) % LAMPORT_GENERATIONS),
                )
            row += ctas


class OneShotAllReducePostCollapse:
    """One-shot push Lamport all-reduce fused with `PostCollapse` for tiny row
    counts (`rows <= 2`) on PCIe P2P, saving one full peer-to-peer PCIe hop
    versus two-shot scatter+gather while preserving bitwise-identical FP32
    butterfly reduction order."""

    def __init__(
        self,
        hidden: int,
        world: int,
        capacity: int,
        write_aux: bool,
        slot_base: int = 0,
    ):
        assert world == 4
        self.hidden = hidden
        self.world = world
        self.capacity = capacity
        self.fragments = hidden // VEC
        self.slot_base = slot_base
        self.collapse = PostCollapse(hidden, has_post=True, write_aux=write_aux)

    def mailbox_bytes(self) -> int:
        return LAMPORT_GENERATIONS * self.world * self.capacity * self.hidden * 2

    @cute.jit
    def slot(
        self, generation: Int32, source: Int32, row: Int32, fragment: Int32
    ) -> Int64:
        return (
            self.slot_base
            + (
                ((Int64(generation) * self.world + source) * self.capacity + row)
                * self.fragments
                + fragment
            )
            * FRAGMENT_BYTES
        )

    @cute.jit
    def __call__(
        self,
        x: Int64,
        peers: Int64,
        generations: Int64,
        rank: Int32,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        weight: Int64,
        residual_out: Int64,
        layer_input: Int64,
        aux: Int64,
        rows: Int32,
        ctas: Int32,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class Storage:
            sums: cute.struct.MemRange[Float32, self.collapse.warps]

        self.kernel(
            x,
            peers,
            generations,
            rank,
            residual,
            post,
            comb,
            pre,
            pre_stride,
            weight,
            residual_out,
            layer_input,
            aux,
            rows,
            eps,
            Storage,
        ).launch(grid=(ctas, 1, 1), block=[self.fragments, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        x: Int64,
        peers: Int64,
        generations: Int64,
        rank: Int32,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        weight: Int64,
        residual_out: Int64,
        layer_input: Int64,
        aux: Int64,
        rows: Int32,
        eps: Float32,
        Storage: cutlass.Constexpr,
    ):
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(Storage)
        sSums = storage.sums.get_tensor(cute.make_layout(self.collapse.warps))
        ctas, _, _ = cute.arch.grid_dim()
        while row < rows:
            generation_address = generations + Int64(row) * 4
            generation = load_s32(generation_address)
            partial = load_fragment(
                x + (Int64(row) * self.fragments + tid) * FRAGMENT_BYTES
            )
            sanitized = [sanitize_negative_zero_u32(word) for word in partial]
            # Issue peer stores first so they overlap local load_row.
            for p_off in cutlass.range_constexpr(1, self.world):
                dst = (rank + p_off) % self.world
                store_fragment(
                    load_u64(peers + Int64(dst) * 8)
                    + self.slot(generation, rank, row, tid),
                    sanitized,
                )
            loaded = self.collapse.load_row(
                residual, post, comb, pre, pre_stride, weight, row, tid
            )
            local = load_u64(peers + Int64(rank) * 8)
            words = cute.make_rmem_tensor(cute.make_layout(4), Uint32)
            s01 = [Float32(0.0)] * VEC
            s23 = [Float32(0.0)] * VEC
            for src in cutlass.range_constexpr(self.world):
                vals = [Float32(0.0)] * VEC
                if src == rank:
                    vals = unpack(sanitized)
                else:
                    poll(local + self.slot(generation, src, row, tid), words)
                    vals = unpack([words[i] for i in range(4)])
                if cutlass.const_expr(src == 0):
                    s01 = vals
                elif cutlass.const_expr(src == 1):
                    s01 = [s01[e] + vals[e] for e in range(VEC)]
                elif cutlass.const_expr(src == 2):
                    s23 = vals
                elif cutlass.const_expr(src == 3):
                    s23 = [s23[e] + vals[e] for e in range(VEC)]
            sums = [s01[e] + s23[e] for e in range(VEC)]
            reduced = [
                sanitize_negative_zero_u32(pack_bf16x2(sums[2 * i], sums[2 * i + 1]))
                for i in range(4)
            ]
            xs = unpack(reduced)
            self.collapse.finish_row(
                xs, loaded, residual_out, layer_input, aux, eps, sSums, row, tid
            )
            cute.arch.barrier()
            if tid == 0:
                store_u32(
                    generation_address,
                    Uint32((generation + 1) % LAMPORT_GENERATIONS),
                )
            row += ctas


class RecDoubleAllReducePostCollapse(OneShotAllReducePostCollapse):
    """2-hop pairwise Recursive Doubling Lamport all-reduce (`rank^1`, then
    `rank^2`) fused with `PostCollapse` for `world == 4` and tiny row counts
    (`M <= 2`) on cross-RC PCIe (`pcie_node`, e.g. AMD EPYC Rome NODE).

    Every hop is strictly 1-to-1 per NBIO (zero many-to-one posted-write
    congestion), uses zero shared memory for data, and overlaps Step 0 PCIe
    flight with `collapse.load_row`.
    """

    @cute.kernel
    def kernel(
        self,
        x: Int64,
        peers: Int64,
        generations: Int64,
        rank: Int32,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        weight: Int64,
        residual_out: Int64,
        layer_input: Int64,
        aux: Int64,
        rows: Int32,
        eps: Float32,
        Storage: cutlass.Constexpr,
    ):
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(Storage)
        sSums = storage.sums.get_tensor(cute.make_layout(self.collapse.warps))
        ctas, _, _ = cute.arch.grid_dim()
        local = load_u64(peers + Int64(rank) * 8)
        peer0 = load_u64(peers + Int64(rank ^ Int32(1)) * 8)
        peer1 = load_u64(peers + Int64(rank ^ Int32(2)) * 8)
        sentinel = Uint32(NEGATIVE_ZERO_BF16_PAIR)
        while row < rows:
            generation_address = generations + Int64(row) * 4
            generation = load_s32(generation_address)
            partial = load_fragment(
                x + (Int64(row) * self.fragments + tid) * FRAGMENT_BYTES
            )
            sanitized = [sanitize_negative_zero_u32(word) for word in partial]
            s0_off = self.slot(generation, Int32(0), row, tid)
            s1_off = self.slot(generation, Int32(1), row, tid)
            # Push Step 0 immediately so PCIe flight overlaps local load_row.
            store_fragment(peer0 + s0_off, sanitized)
            loaded = self.collapse.load_row(
                residual, post, comb, pre, pre_stride, weight, row, tid
            )
            words = cute.make_rmem_tensor(cute.make_layout(4), Uint32)
            poll_no_reset(local + s0_off, words)
            sum01 = []
            for i in cutlass.range_constexpr(4):
                lo = bf16_low(sanitized[i]) + bf16_low(words[i])
                hi = bf16_high(sanitized[i]) + bf16_high(words[i])
                sum01.append(sanitize_negative_zero_u32(pack_bf16x2(lo, hi)))
            store_fragment(peer1 + s1_off, sum01)
            store_fragment(local + s0_off, [sentinel] * 4)
            poll_no_reset(local + s1_off, words)
            xs = []
            for i in cutlass.range_constexpr(4):
                lo = bf16_low(sum01[i]) + bf16_low(words[i])
                hi = bf16_high(sum01[i]) + bf16_high(words[i])
                rounded = sanitize_negative_zero_u32(pack_bf16x2(lo, hi))
                xs.append(bf16_low(rounded))
                xs.append(bf16_high(rounded))
            store_fragment(local + s1_off, [sentinel] * 4)
            self.collapse.finish_row(
                xs, loaded, residual_out, layer_input, aux, eps, sSums, row, tid
            )
            cute.arch.barrier()
            if tid == 0:
                store_u32(
                    generation_address,
                    Uint32((generation + 1) % LAMPORT_GENERATIONS),
                )
            row += ctas


class OneShotAllReduceFinalizePostCollapse(OneShotAllReducePostCollapse):
    """One-shot push Lamport all-reduce fused with MoE top-k finalize, shared-expert
    add, and `PostCollapse` for tiny row counts (`rows <= oneshot_capacity`, e.g.
    `M=1,2`) on PCIe P2P. Saves one full peer-to-peer PCIe hop versus two-shot
    finalize with the route sum and shared expert addition."""

    def __init__(
        self,
        hidden: int,
        world: int,
        capacity: int,
        write_aux: bool,
        top_k: int,
        slot_base: int = 0,
    ):
        super().__init__(hidden, world, capacity, write_aux, slot_base)
        self.top_k = top_k

    @cute.jit
    def __call__(
        self,
        routes: Int64,
        route_weights: Int64,
        shared: Int64,
        peers: Int64,
        generations: Int64,
        rank: Int32,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        weight: Int64,
        residual_out: Int64,
        layer_input: Int64,
        aux: Int64,
        rows: Int32,
        ctas: Int32,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class Storage:
            sums: cute.struct.MemRange[Float32, self.collapse.warps]

        self.kernel(
            routes,
            route_weights,
            shared,
            peers,
            generations,
            rank,
            residual,
            post,
            comb,
            pre,
            pre_stride,
            weight,
            residual_out,
            layer_input,
            aux,
            rows,
            eps,
            Storage,
        ).launch(grid=(ctas, 1, 1), block=[self.fragments, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        routes: Int64,
        route_weights: Int64,
        shared: Int64,
        peers: Int64,
        generations: Int64,
        rank: Int32,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        weight: Int64,
        residual_out: Int64,
        layer_input: Int64,
        aux: Int64,
        rows: Int32,
        eps: Float32,
        Storage: cutlass.Constexpr,
    ):
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(Storage)
        sSums = storage.sums.get_tensor(cute.make_layout(self.collapse.warps))
        ctas, _, _ = cute.arch.grid_dim()
        top_k = self.top_k
        while row < rows:
            generation_address = generations + Int64(row) * 4
            generation = load_s32(generation_address)
            route_words = [
                load_fragment(
                    routes
                    + ((Int64(row) * top_k + k) * self.fragments + tid) * FRAGMENT_BYTES
                )
                for k in range(top_k)
            ]
            scales = [
                f32_from_bits(load_u32(route_weights + (Int64(row) * top_k + k) * 4))
                for k in range(top_k)
            ]
            shared_words = load_fragment(
                shared + (Int64(row) * self.fragments + tid) * FRAGMENT_BYTES
            )
            acc = unpack(route_words[0])
            acc = [value * scales[0] for value in acc]
            for k in cutlass.range_constexpr(1, top_k):
                values = unpack(route_words[k])
                acc = [fma(values[e], scales[k], acc[e]) for e in range(VEC)]
            shared_values = unpack(shared_words)
            partial = pack([acc[e] + shared_values[e] for e in range(VEC)])
            sanitized = [sanitize_negative_zero_u32(word) for word in partial]
            # Issue peer stores first so they overlap local load_row.
            for p_off in cutlass.range_constexpr(1, self.world):
                dst = (rank + p_off) % self.world
                store_fragment(
                    load_u64(peers + Int64(dst) * 8)
                    + self.slot(generation, rank, row, tid),
                    sanitized,
                )
            loaded = self.collapse.load_row(
                residual, post, comb, pre, pre_stride, weight, row, tid
            )
            local = load_u64(peers + Int64(rank) * 8)
            words = cute.make_rmem_tensor(cute.make_layout(4), Uint32)
            s01 = [Float32(0.0)] * VEC
            s23 = [Float32(0.0)] * VEC
            for src in cutlass.range_constexpr(self.world):
                vals = [Float32(0.0)] * VEC
                if src == rank:
                    vals = unpack(sanitized)
                else:
                    poll(local + self.slot(generation, src, row, tid), words)
                    vals = unpack([words[i] for i in range(4)])
                if cutlass.const_expr(src == 0):
                    s01 = vals
                elif cutlass.const_expr(src == 1):
                    s01 = [s01[e] + vals[e] for e in range(VEC)]
                elif cutlass.const_expr(src == 2):
                    s23 = vals
                elif cutlass.const_expr(src == 3):
                    s23 = [s23[e] + vals[e] for e in range(VEC)]
            sums = [s01[e] + s23[e] for e in range(VEC)]
            reduced = [
                sanitize_negative_zero_u32(pack_bf16x2(sums[2 * i], sums[2 * i + 1]))
                for i in range(4)
            ]
            xs = unpack(reduced)
            self.collapse.finish_row(
                xs, loaded, residual_out, layer_input, aux, eps, sSums, row, tid
            )
            cute.arch.barrier()
            if tid == 0:
                store_u32(
                    generation_address,
                    Uint32((generation + 1) % LAMPORT_GENERATIONS),
                )
            row += ctas


class RingAllReduce:
    """Single-kernel coalesced push-ring Lamport all-reduce for PCIe P2P at
    medium/large decode batches (`rows >= ring_min_rows`, e.g. `16..192`).

    Unlike TwoShot (which scatters all-to-all across PCIe switches and suffers
    switch incast above ~12 rows), each rank pushes strictly to
    `next = (rank + 1) % world` in contiguous 16B-vectorized warp strips along
    a unidirectional ring for `W - 1` Reduce-Scatter hops followed by `W - 1`
    All-Gather hops. Every rank gets bitwise-identical BF16 results, and 3
    Lamport generations avoid host-side initialization between replays.
    """

    def __init__(
        self,
        hidden: int,
        world: int,
        capacity: int,
        slot_base: int = 0,
    ):
        assert hidden % (VEC * world) == 0
        assert world == 4
        self.hidden = hidden
        self.world = world
        self.capacity = capacity
        self.slot_base = slot_base
        self.fragments = hidden // VEC
        self.slice_fragments = self.fragments // world
        self.hops = 2 * (world - 1)

    def mailbox_bytes(self) -> int:
        return (
            LAMPORT_GENERATIONS
            * self.hops
            * self.capacity
            * self.slice_fragments
            * FRAGMENT_BYTES
        )

    @cute.jit
    def ring_slot(
        self, generation: Int32, hop: Int32, row: Int32, fragment: Int32
    ) -> Int64:
        return (
            self.slot_base
            + (
                ((Int64(generation) * self.hops + hop) * self.capacity + row)
                * self.slice_fragments
                + fragment
            )
            * FRAGMENT_BYTES
        )

    @cute.jit
    def __call__(
        self,
        x: Int64,
        out: Int64,
        peers: Int64,
        generations: Int64,
        rank: Int32,
        rows: Int32,
        ctas: Int32,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class Storage:
            row_buf: cute.struct.MemRange[Uint32, self.fragments * 4]

        self.kernel(x, out, peers, generations, rank, rows, Storage).launch(
            grid=(ctas, 1, 1), block=[self.fragments, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        x: Int64,
        out: Int64,
        peers: Int64,
        generations: Int64,
        rank: Int32,
        rows: Int32,
        Storage: cutlass.Constexpr,
    ):
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        ctas, _, _ = cute.arch.grid_dim()
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(Storage)
        sRow = storage.row_buf.get_tensor(cute.make_layout(self.fragments * 4))

        local = load_u64(peers + Int64(rank) * 8)
        next_rank = (rank + 1) % self.world
        next_peer = load_u64(peers + Int64(next_rank) * 8)
        sentinel = Uint32(NEGATIVE_ZERO_BF16_PAIR)
        sf = self.slice_fragments
        W = self.world

        while row < rows:
            generation_address = generations + Int64(row) * 4
            generation = load_s32(generation_address)
            partial = load_fragment(
                x + (Int64(row) * self.fragments + tid) * FRAGMENT_BYTES
            )
            sanitized = [sanitize_negative_zero_u32(word) for word in partial]
            for i in cutlass.range_constexpr(4):
                sRow[tid * 4 + i] = sanitized[i]
            cute.arch.barrier()

            if tid < sf:
                words = cute.make_rmem_tensor(cute.make_layout(4), Uint32)
                cur = cute.make_rmem_tensor(cute.make_layout(4), Uint32)
                c0 = (rank + W - 1) % W
                base0 = (c0 * sf + tid) * 4
                for i in cutlass.range_constexpr(4):
                    cur[i] = sRow[base0 + i]
                for h in cutlass.range_constexpr(W - 1):
                    store_fragment_ring(
                        next_peer + self.ring_slot(generation, Int32(h), row, tid),
                        [cur[i] for i in range(4)],
                    )
                    in_addr = local + self.ring_slot(generation, Int32(h), row, tid)
                    poll_no_reset(in_addr, words)
                    rc = (rank + 2 * W - 2 - h) % W
                    rbase = (rc * sf + tid) * 4
                    in_f = unpack([words[i] for i in range(4)])
                    loc_f = unpack([sRow[rbase + i] for i in range(4)])
                    summed = [in_f[i] + loc_f[i] for i in range(VEC)]
                    for i in cutlass.range_constexpr(4):
                        cur[i] = sanitize_negative_zero_u32(
                            pack_bf16x2(summed[2 * i], summed[2 * i + 1])
                        )

                own_base = (rank * sf + tid) * 4
                for i in cutlass.range_constexpr(4):
                    sRow[own_base + i] = cur[i]

                for h in cutlass.range_constexpr(W - 1):
                    hop_idx = (W - 1) + h
                    store_fragment_ring(
                        next_peer
                        + self.ring_slot(generation, Int32(hop_idx), row, tid),
                        [cur[i] for i in range(4)],
                    )
                    in_addr = local + self.ring_slot(
                        generation, Int32(hop_idx), row, tid
                    )
                    poll_no_reset(in_addr, words)
                    rc = (rank + 2 * W - 1 - h) % W
                    rbase = (rc * sf + tid) * 4
                    for i in cutlass.range_constexpr(4):
                        val = words[i]
                        sRow[rbase + i] = val
                        cur[i] = val

            cute.arch.barrier()
            store_fragment(
                out + (Int64(row) * self.fragments + tid) * FRAGMENT_BYTES,
                [sRow[tid * 4 + i] for i in range(4)],
            )
            if tid < sf:
                for h in cutlass.range_constexpr(2 * (W - 1)):
                    store_fragment_ring(
                        local + self.ring_slot(generation, Int32(h), row, tid),
                        [sentinel] * 4,
                    )
            cute.arch.barrier()
            if tid == 0:
                store_u32(
                    generation_address,
                    Uint32((generation + 1) % LAMPORT_GENERATIONS),
                )
            row += ctas


class RingAllReducePostCollapse(RingAllReduce):
    """`RingAllReduce` fused with `PostCollapse` (post-mix, collapse, RMSNorm)
    in one CTA, overlapping Hop 0 PCIe flight with local residual loads."""

    def __init__(
        self,
        hidden: int,
        world: int,
        capacity: int,
        write_aux: bool,
        slot_base: int = 0,
    ):
        super().__init__(hidden, world, capacity, slot_base)
        self.collapse = PostCollapse(hidden, has_post=True, write_aux=write_aux)

    @cute.jit
    def __call__(
        self,
        x: Int64,
        peers: Int64,
        generations: Int64,
        rank: Int32,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        weight: Int64,
        residual_out: Int64,
        layer_input: Int64,
        aux: Int64,
        rows: Int32,
        ctas: Int32,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class Storage:
            sums: cute.struct.MemRange[Float32, self.collapse.warps]
            row_buf: cute.struct.MemRange[Uint32, self.fragments * 4]

        self.kernel(
            x,
            peers,
            generations,
            rank,
            residual,
            post,
            comb,
            pre,
            pre_stride,
            weight,
            residual_out,
            layer_input,
            aux,
            rows,
            eps,
            Storage,
        ).launch(grid=(ctas, 1, 1), block=[self.fragments, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        x: Int64,
        peers: Int64,
        generations: Int64,
        rank: Int32,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        weight: Int64,
        residual_out: Int64,
        layer_input: Int64,
        aux: Int64,
        rows: Int32,
        eps: Float32,
        Storage: cutlass.Constexpr,
    ):
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        ctas, _, _ = cute.arch.grid_dim()
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(Storage)
        sSums = storage.sums.get_tensor(cute.make_layout(self.collapse.warps))
        sRow = storage.row_buf.get_tensor(cute.make_layout(self.fragments * 4))

        local = load_u64(peers + Int64(rank) * 8)
        next_rank = (rank + 1) % self.world
        next_peer = load_u64(peers + Int64(next_rank) * 8)
        sentinel = Uint32(NEGATIVE_ZERO_BF16_PAIR)
        sf = self.slice_fragments
        W = self.world

        while row < rows:
            generation_address = generations + Int64(row) * 4
            generation = load_s32(generation_address)
            partial = load_fragment(
                x + (Int64(row) * self.fragments + tid) * FRAGMENT_BYTES
            )
            sanitized = [sanitize_negative_zero_u32(word) for word in partial]
            for i in cutlass.range_constexpr(4):
                sRow[tid * 4 + i] = sanitized[i]
            cute.arch.barrier()

            words = cute.make_rmem_tensor(cute.make_layout(4), Uint32)
            cur = cute.make_rmem_tensor(cute.make_layout(4), Uint32)
            if tid < sf:
                c0 = (rank + W - 1) % W
                base0 = (c0 * sf + tid) * 4
                for i in cutlass.range_constexpr(4):
                    cur[i] = sRow[base0 + i]
                store_fragment_ring(
                    next_peer + self.ring_slot(generation, Int32(0), row, tid),
                    [cur[i] for i in range(4)],
                )

            loaded = self.collapse.load_row(
                residual, post, comb, pre, pre_stride, weight, row, tid
            )

            if tid < sf:
                for h in cutlass.range_constexpr(W - 1):
                    if cutlass.const_expr(h > 0):
                        store_fragment_ring(
                            next_peer + self.ring_slot(generation, Int32(h), row, tid),
                            [cur[i] for i in range(4)],
                        )
                    in_addr = local + self.ring_slot(generation, Int32(h), row, tid)
                    poll_no_reset(in_addr, words)
                    rc = (rank + 2 * W - 2 - h) % W
                    rbase = (rc * sf + tid) * 4
                    in_f = unpack([words[i] for i in range(4)])
                    loc_f = unpack([sRow[rbase + i] for i in range(4)])
                    summed = [in_f[i] + loc_f[i] for i in range(VEC)]
                    for i in cutlass.range_constexpr(4):
                        cur[i] = sanitize_negative_zero_u32(
                            pack_bf16x2(summed[2 * i], summed[2 * i + 1])
                        )

                own_base = (rank * sf + tid) * 4
                for i in cutlass.range_constexpr(4):
                    sRow[own_base + i] = cur[i]

                for h in cutlass.range_constexpr(W - 1):
                    hop_idx = (W - 1) + h
                    store_fragment_ring(
                        next_peer
                        + self.ring_slot(generation, Int32(hop_idx), row, tid),
                        [cur[i] for i in range(4)],
                    )
                    in_addr = local + self.ring_slot(
                        generation, Int32(hop_idx), row, tid
                    )
                    poll_no_reset(in_addr, words)
                    rc = (rank + 2 * W - 1 - h) % W
                    rbase = (rc * sf + tid) * 4
                    for i in cutlass.range_constexpr(4):
                        val = words[i]
                        sRow[rbase + i] = val
                        cur[i] = val

            cute.arch.barrier()
            xs = unpack([sRow[tid * 4 + i] for i in range(4)])
            self.collapse.finish_row(
                xs, loaded, residual_out, layer_input, aux, eps, sSums, row, tid
            )
            if tid < sf:
                for h in cutlass.range_constexpr(2 * (W - 1)):
                    store_fragment_ring(
                        local + self.ring_slot(generation, Int32(h), row, tid),
                        [sentinel] * 4,
                    )
            cute.arch.barrier()
            if tid == 0:
                store_u32(
                    generation_address,
                    Uint32((generation + 1) % LAMPORT_GENERATIONS),
                )
            row += ctas


class RingAllReduceFinalizePostCollapse(RingAllReducePostCollapse):
    """`RingAllReducePostCollapse` fused with MoE top-k weighting/sum and
    shared-expert add in one CTA (`rows >= ring_min_rows`, e.g. `16..192`)."""

    def __init__(
        self,
        hidden: int,
        world: int,
        capacity: int,
        write_aux: bool,
        top_k: int,
        slot_base: int = 0,
    ):
        super().__init__(hidden, world, capacity, write_aux, slot_base)
        self.top_k = top_k

    @cute.jit
    def __call__(
        self,
        routes: Int64,
        route_weights: Int64,
        shared: Int64,
        peers: Int64,
        generations: Int64,
        rank: Int32,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        weight: Int64,
        residual_out: Int64,
        layer_input: Int64,
        aux: Int64,
        rows: Int32,
        ctas: Int32,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class Storage:
            sums: cute.struct.MemRange[Float32, self.collapse.warps]
            row_buf: cute.struct.MemRange[Uint32, self.fragments * 4]

        self.kernel(
            routes,
            route_weights,
            shared,
            peers,
            generations,
            rank,
            residual,
            post,
            comb,
            pre,
            pre_stride,
            weight,
            residual_out,
            layer_input,
            aux,
            rows,
            eps,
            Storage,
        ).launch(grid=(ctas, 1, 1), block=[self.fragments, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        routes: Int64,
        route_weights: Int64,
        shared: Int64,
        peers: Int64,
        generations: Int64,
        rank: Int32,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        weight: Int64,
        residual_out: Int64,
        layer_input: Int64,
        aux: Int64,
        rows: Int32,
        eps: Float32,
        Storage: cutlass.Constexpr,
    ):
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        ctas, _, _ = cute.arch.grid_dim()
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(Storage)
        sSums = storage.sums.get_tensor(cute.make_layout(self.collapse.warps))
        sRow = storage.row_buf.get_tensor(cute.make_layout(self.fragments * 4))

        local = load_u64(peers + Int64(rank) * 8)
        next_rank = (rank + 1) % self.world
        next_peer = load_u64(peers + Int64(next_rank) * 8)
        sentinel = Uint32(NEGATIVE_ZERO_BF16_PAIR)
        sf = self.slice_fragments
        W = self.world
        top_k = self.top_k

        while row < rows:
            generation_address = generations + Int64(row) * 4
            generation = load_s32(generation_address)

            route_words = [
                load_fragment(
                    routes
                    + ((Int64(row) * top_k + k) * self.fragments + tid) * FRAGMENT_BYTES
                )
                for k in range(top_k)
            ]
            scales = [
                f32_from_bits(load_u32(route_weights + (Int64(row) * top_k + k) * 4))
                for k in range(top_k)
            ]
            shared_words = load_fragment(
                shared + (Int64(row) * self.fragments + tid) * FRAGMENT_BYTES
            )
            acc = unpack(route_words[0])
            acc = [value * scales[0] for value in acc]
            for k in cutlass.range_constexpr(1, top_k):
                values = unpack(route_words[k])
                acc = [fma(values[e], scales[k], acc[e]) for e in range(VEC)]
            shared_values = unpack(shared_words)
            partial = pack([acc[e] + shared_values[e] for e in range(VEC)])
            sanitized = [sanitize_negative_zero_u32(word) for word in partial]
            for i in cutlass.range_constexpr(4):
                sRow[tid * 4 + i] = sanitized[i]
            cute.arch.barrier()

            words = cute.make_rmem_tensor(cute.make_layout(4), Uint32)
            cur = cute.make_rmem_tensor(cute.make_layout(4), Uint32)
            if tid < sf:
                c0 = (rank + W - 1) % W
                base0 = (c0 * sf + tid) * 4
                for i in cutlass.range_constexpr(4):
                    cur[i] = sRow[base0 + i]
                store_fragment_ring(
                    next_peer + self.ring_slot(generation, Int32(0), row, tid),
                    [cur[i] for i in range(4)],
                )

            loaded = self.collapse.load_row(
                residual, post, comb, pre, pre_stride, weight, row, tid
            )

            if tid < sf:
                for h in cutlass.range_constexpr(W - 1):
                    if cutlass.const_expr(h > 0):
                        store_fragment_ring(
                            next_peer + self.ring_slot(generation, Int32(h), row, tid),
                            [cur[i] for i in range(4)],
                        )
                    in_addr = local + self.ring_slot(generation, Int32(h), row, tid)
                    poll_no_reset(in_addr, words)
                    rc = (rank + 2 * W - 2 - h) % W
                    rbase = (rc * sf + tid) * 4
                    in_f = unpack([words[i] for i in range(4)])
                    loc_f = unpack([sRow[rbase + i] for i in range(4)])
                    summed = [in_f[i] + loc_f[i] for i in range(VEC)]
                    for i in cutlass.range_constexpr(4):
                        cur[i] = sanitize_negative_zero_u32(
                            pack_bf16x2(summed[2 * i], summed[2 * i + 1])
                        )

                own_base = (rank * sf + tid) * 4
                for i in cutlass.range_constexpr(4):
                    sRow[own_base + i] = cur[i]

                for h in cutlass.range_constexpr(W - 1):
                    hop_idx = (W - 1) + h
                    store_fragment_ring(
                        next_peer
                        + self.ring_slot(generation, Int32(hop_idx), row, tid),
                        [cur[i] for i in range(4)],
                    )
                    in_addr = local + self.ring_slot(
                        generation, Int32(hop_idx), row, tid
                    )
                    poll_no_reset(in_addr, words)
                    rc = (rank + 2 * W - 1 - h) % W
                    rbase = (rc * sf + tid) * 4
                    for i in cutlass.range_constexpr(4):
                        val = words[i]
                        sRow[rbase + i] = val
                        cur[i] = val

            cute.arch.barrier()
            xs = unpack([sRow[tid * 4 + i] for i in range(4)])
            self.collapse.finish_row(
                xs, loaded, residual_out, layer_input, aux, eps, sSums, row, tid
            )
            if tid < sf:
                for h in cutlass.range_constexpr(2 * (W - 1)):
                    store_fragment_ring(
                        local + self.ring_slot(generation, Int32(h), row, tid),
                        [sentinel] * 4,
                    )
            cute.arch.barrier()
            if tid == 0:
                store_u32(
                    generation_address,
                    Uint32((generation + 1) % LAMPORT_GENERATIONS),
                )
            row += ctas


class HDBAllReduce:
    """Single-kernel 4-hop Recursive Halving-Doubling (Rabenseifner) push-Lamport
    all-reduce for world == 4 on PCIe Gen4 x16:
      - Exact same minimum 1.50x byte volume per rank as RingAllReduce
      - 4 serial hops instead of 6 (-33% hop latency)
      - 320-thread (5 KB) coalesced bursts on Hops 0 & 3
      - 640-thread parallel local mailbox reset (1.5 stores/thread vs 6)
      - Symmetric pairwise tree sum (r0+r1)+(r2+r3), bit-identical across ranks
    """

    def __init__(
        self,
        hidden: int,
        world: int,
        capacity: int,
        slot_base: int = 0,
    ):
        assert world == 4 and hidden % (VEC * 4) == 0
        self.hidden = hidden
        self.world = world
        self.capacity = capacity
        self.slot_base = slot_base
        self.fragments = hidden // VEC
        self.hf = self.fragments // 2
        self.qf = self.fragments // 4
        self.row_slots = 6 * self.qf  # 320 + 160 + 160 + 320 == 960 (same as Ring)

    def mailbox_bytes(self) -> int:
        return LAMPORT_GENERATIONS * self.capacity * self.row_slots * FRAGMENT_BYTES

    @cute.jit
    def hdb_slot(
        self,
        generation: Int32,
        hop_base: Int32,
        hop_width: Int32,
        row: Int32,
        fragment: Int32,
    ) -> Int64:
        return (
            self.slot_base
            + (
                Int64(generation) * self.capacity * self.row_slots
                + Int64(hop_base) * self.capacity
                + Int64(row) * hop_width
                + fragment
            )
            * FRAGMENT_BYTES
        )

    @cute.jit
    def __call__(
        self,
        x: Int64,
        out: Int64,
        peers: Int64,
        generations: Int64,
        rank: Int32,
        rows: Int32,
        ctas: Int32,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class Storage:
            row_buf: cute.struct.MemRange[Uint32, self.fragments * 4]

        self.kernel(x, out, peers, generations, rank, rows, Storage).launch(
            grid=(ctas, 1, 1), block=[self.fragments, 1, 1], stream=stream
        )

    @cute.kernel
    def kernel(
        self,
        x: Int64,
        out: Int64,
        peers: Int64,
        generations: Int64,
        rank: Int32,
        rows: Int32,
        Storage: cutlass.Constexpr,
    ):
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        ctas, _, _ = cute.arch.grid_dim()
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(Storage)
        sRow = storage.row_buf.get_tensor(cute.make_layout(self.fragments * 4))

        r_lo = rank % 2
        r_hi = rank // 2
        peer0_rank = r_hi * 2 + (1 - r_lo)
        peer1_rank = (1 - r_hi) * 2 + r_lo
        keep_half = r_lo
        send_half = 1 - r_lo
        own_q = r_lo * 2 + r_hi
        send_q1 = r_lo * 2 + (1 - r_hi)

        local = load_u64(peers + Int64(rank) * 8)
        peer0 = load_u64(peers + Int64(peer0_rank) * 8)
        peer1 = load_u64(peers + Int64(peer1_rank) * 8)
        sentinel = Uint32(NEGATIVE_ZERO_BF16_PAIR)
        hf = self.hf
        qf = self.qf

        while row < rows:
            generation_address = generations + Int64(row) * 4
            generation = load_s32(generation_address)
            partial = load_fragment(
                x + (Int64(row) * self.fragments + tid) * FRAGMENT_BYTES
            )
            sanitized = [sanitize_negative_zero_u32(word) for word in partial]
            for i in cutlass.range_constexpr(4):
                sRow[tid * 4 + i] = sanitized[i]
            cute.arch.barrier()

            words = cute.make_rmem_tensor(cute.make_layout(4), Uint32)
            cur = cute.make_rmem_tensor(cute.make_layout(4), Uint32)

            # Hop 0: pairwise rank^1 exchange half row (320 threads = 5 KB)
            if tid < hf:
                sbase0 = (send_half * hf + tid) * 4
                store_fragment_ring(
                    peer0 + self.hdb_slot(generation, Int32(0), Int32(hf), row, tid),
                    [sRow[sbase0 + i] for i in range(4)],
                )
                poll_no_reset(
                    local + self.hdb_slot(generation, Int32(0), Int32(hf), row, tid),
                    words,
                )
                kbase0 = (keep_half * hf + tid) * 4
                in_f = unpack([words[i] for i in range(4)])
                loc_f = unpack([sRow[kbase0 + i] for i in range(4)])
                summed = [in_f[i] + loc_f[i] for i in range(VEC)]
                for i in cutlass.range_constexpr(4):
                    sRow[kbase0 + i] = sanitize_negative_zero_u32(
                        pack_bf16x2(summed[2 * i], summed[2 * i + 1])
                    )
            cute.arch.barrier()

            # Hop 1 + Hop 2: pairwise rank^2 exchange quarter row (160 threads = 2.5 KB)
            if tid < qf:
                sbase1 = (send_q1 * qf + tid) * 4
                store_fragment_ring(
                    peer1 + self.hdb_slot(generation, Int32(hf), Int32(qf), row, tid),
                    [sRow[sbase1 + i] for i in range(4)],
                )
                poll_no_reset(
                    local + self.hdb_slot(generation, Int32(hf), Int32(qf), row, tid),
                    words,
                )
                obase1 = (own_q * qf + tid) * 4
                in_f = unpack([words[i] for i in range(4)])
                loc_f = unpack([sRow[obase1 + i] for i in range(4)])
                summed = [in_f[i] + loc_f[i] for i in range(VEC)]
                for i in cutlass.range_constexpr(4):
                    v = sanitize_negative_zero_u32(
                        pack_bf16x2(summed[2 * i], summed[2 * i + 1])
                    )
                    cur[i] = v
                    sRow[obase1 + i] = v

                # Hop 2: AllGather stage 1 with peer1 (no barrier needed!)
                store_fragment_ring(
                    peer1
                    + self.hdb_slot(generation, Int32(hf + qf), Int32(qf), row, tid),
                    [cur[i] for i in range(4)],
                )
                poll_no_reset(
                    local
                    + self.hdb_slot(generation, Int32(hf + qf), Int32(qf), row, tid),
                    words,
                )
                for i in cutlass.range_constexpr(4):
                    sRow[sbase1 + i] = words[i]
            cute.arch.barrier()

            # Hop 3: AllGather stage 2 with peer0 (320 threads = 5 KB)
            if tid < hf:
                kbase3 = (keep_half * hf + tid) * 4
                store_fragment_ring(
                    peer0
                    + self.hdb_slot(
                        generation, Int32(hf + 2 * qf), Int32(hf), row, tid
                    ),
                    [sRow[kbase3 + i] for i in range(4)],
                )
                poll_no_reset(
                    local
                    + self.hdb_slot(
                        generation, Int32(hf + 2 * qf), Int32(hf), row, tid
                    ),
                    words,
                )
                sbase3 = (send_half * hf + tid) * 4
                for i in cutlass.range_constexpr(4):
                    sRow[sbase3 + i] = words[i]
            cute.arch.barrier()

            store_fragment(
                out + (Int64(row) * self.fragments + tid) * FRAGMENT_BYTES,
                [sRow[tid * 4 + i] for i in range(4)],
            )
            if tid < hf:
                store_fragment_ring(
                    local + self.hdb_slot(generation, Int32(0), Int32(hf), row, tid),
                    [sentinel] * 4,
                )
                store_fragment_ring(
                    local
                    + self.hdb_slot(
                        generation, Int32(hf + 2 * qf), Int32(hf), row, tid
                    ),
                    [sentinel] * 4,
                )
            elif tid < hf + qf:
                store_fragment_ring(
                    local
                    + self.hdb_slot(generation, Int32(hf), Int32(qf), row, tid - hf),
                    [sentinel] * 4,
                )
            else:
                store_fragment_ring(
                    local
                    + self.hdb_slot(
                        generation, Int32(hf + qf), Int32(qf), row, tid - (hf + qf)
                    ),
                    [sentinel] * 4,
                )
            cute.arch.barrier()
            if tid == 0:
                store_u32(
                    generation_address,
                    Uint32((generation + 1) % LAMPORT_GENERATIONS),
                )
            row += ctas


class HDBAllReducePostCollapse(HDBAllReduce):
    """4-hop `HDBAllReduce` fused with `PostCollapse` for world == 4."""

    def __init__(
        self,
        hidden: int,
        world: int,
        capacity: int,
        write_aux: bool,
        slot_base: int = 0,
    ):
        super().__init__(hidden, world, capacity, slot_base)
        self.collapse = PostCollapse(hidden, HC, write_aux)
        assert self.fragments == self.collapse.threads

    @cute.jit
    def __call__(
        self,
        x: Int64,
        peers: Int64,
        generations: Int64,
        rank: Int32,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        weight: Int64,
        residual_out: Int64,
        layer_input: Int64,
        aux: Int64,
        rows: Int32,
        ctas: Int32,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class Storage:
            sums: cute.struct.MemRange[Float32, self.collapse.warps]
            row_buf: cute.struct.MemRange[Uint32, self.fragments * 4]

        self.kernel(
            x,
            peers,
            generations,
            rank,
            residual,
            post,
            comb,
            pre,
            pre_stride,
            weight,
            residual_out,
            layer_input,
            aux,
            rows,
            eps,
            Storage,
        ).launch(grid=(ctas, 1, 1), block=[self.fragments, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        x: Int64,
        peers: Int64,
        generations: Int64,
        rank: Int32,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        weight: Int64,
        residual_out: Int64,
        layer_input: Int64,
        aux: Int64,
        rows: Int32,
        eps: Float32,
        Storage: cutlass.Constexpr,
    ):
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        ctas, _, _ = cute.arch.grid_dim()
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(Storage)
        sSums = storage.sums.get_tensor(cute.make_layout(self.collapse.warps))
        sRow = storage.row_buf.get_tensor(cute.make_layout(self.fragments * 4))

        r_lo = rank % 2
        r_hi = rank // 2
        peer0_rank = r_hi * 2 + (1 - r_lo)
        peer1_rank = (1 - r_hi) * 2 + r_lo
        keep_half = r_lo
        send_half = 1 - r_lo
        own_q = r_lo * 2 + r_hi
        send_q1 = r_lo * 2 + (1 - r_hi)

        local = load_u64(peers + Int64(rank) * 8)
        peer0 = load_u64(peers + Int64(peer0_rank) * 8)
        peer1 = load_u64(peers + Int64(peer1_rank) * 8)
        sentinel = Uint32(NEGATIVE_ZERO_BF16_PAIR)
        hf = self.hf
        qf = self.qf

        while row < rows:
            generation_address = generations + Int64(row) * 4
            generation = load_s32(generation_address)
            partial = load_fragment(
                x + (Int64(row) * self.fragments + tid) * FRAGMENT_BYTES
            )
            sanitized = [sanitize_negative_zero_u32(word) for word in partial]
            for i in cutlass.range_constexpr(4):
                sRow[tid * 4 + i] = sanitized[i]
            cute.arch.barrier()

            words = cute.make_rmem_tensor(cute.make_layout(4), Uint32)
            cur = cute.make_rmem_tensor(cute.make_layout(4), Uint32)

            # Issue Hop 0 PCIe burst BEFORE collapse.load_row to overlap flight!
            if tid < hf:
                sbase0 = (send_half * hf + tid) * 4
                store_fragment_ring(
                    peer0 + self.hdb_slot(generation, Int32(0), Int32(hf), row, tid),
                    [sRow[sbase0 + i] for i in range(4)],
                )

            loaded = self.collapse.load_row(
                residual, post, comb, pre, pre_stride, weight, row, tid
            )

            if tid < hf:
                poll_no_reset(
                    local + self.hdb_slot(generation, Int32(0), Int32(hf), row, tid),
                    words,
                )
                kbase0 = (keep_half * hf + tid) * 4
                in_f = unpack([words[i] for i in range(4)])
                loc_f = unpack([sRow[kbase0 + i] for i in range(4)])
                summed = [in_f[i] + loc_f[i] for i in range(VEC)]
                for i in cutlass.range_constexpr(4):
                    sRow[kbase0 + i] = sanitize_negative_zero_u32(
                        pack_bf16x2(summed[2 * i], summed[2 * i + 1])
                    )
            cute.arch.barrier()

            if tid < qf:
                sbase1 = (send_q1 * qf + tid) * 4
                store_fragment_ring(
                    peer1 + self.hdb_slot(generation, Int32(hf), Int32(qf), row, tid),
                    [sRow[sbase1 + i] for i in range(4)],
                )
                poll_no_reset(
                    local + self.hdb_slot(generation, Int32(hf), Int32(qf), row, tid),
                    words,
                )
                obase1 = (own_q * qf + tid) * 4
                in_f = unpack([words[i] for i in range(4)])
                loc_f = unpack([sRow[obase1 + i] for i in range(4)])
                summed = [in_f[i] + loc_f[i] for i in range(VEC)]
                for i in cutlass.range_constexpr(4):
                    v = sanitize_negative_zero_u32(
                        pack_bf16x2(summed[2 * i], summed[2 * i + 1])
                    )
                    cur[i] = v
                    sRow[obase1 + i] = v

                store_fragment_ring(
                    peer1
                    + self.hdb_slot(generation, Int32(hf + qf), Int32(qf), row, tid),
                    [cur[i] for i in range(4)],
                )
                poll_no_reset(
                    local
                    + self.hdb_slot(generation, Int32(hf + qf), Int32(qf), row, tid),
                    words,
                )
                for i in cutlass.range_constexpr(4):
                    sRow[sbase1 + i] = words[i]
            cute.arch.barrier()

            if tid < hf:
                kbase3 = (keep_half * hf + tid) * 4
                store_fragment_ring(
                    peer0
                    + self.hdb_slot(
                        generation, Int32(hf + 2 * qf), Int32(hf), row, tid
                    ),
                    [sRow[kbase3 + i] for i in range(4)],
                )
                poll_no_reset(
                    local
                    + self.hdb_slot(
                        generation, Int32(hf + 2 * qf), Int32(hf), row, tid
                    ),
                    words,
                )
                sbase3 = (send_half * hf + tid) * 4
                for i in cutlass.range_constexpr(4):
                    sRow[sbase3 + i] = words[i]
            cute.arch.barrier()

            xs = unpack([sRow[tid * 4 + i] for i in range(4)])
            self.collapse.finish_row(
                xs, loaded, residual_out, layer_input, aux, eps, sSums, row, tid
            )
            if tid < hf:
                store_fragment_ring(
                    local + self.hdb_slot(generation, Int32(0), Int32(hf), row, tid),
                    [sentinel] * 4,
                )
                store_fragment_ring(
                    local
                    + self.hdb_slot(
                        generation, Int32(hf + 2 * qf), Int32(hf), row, tid
                    ),
                    [sentinel] * 4,
                )
            elif tid < hf + qf:
                store_fragment_ring(
                    local
                    + self.hdb_slot(generation, Int32(hf), Int32(qf), row, tid - hf),
                    [sentinel] * 4,
                )
            else:
                store_fragment_ring(
                    local
                    + self.hdb_slot(
                        generation, Int32(hf + qf), Int32(qf), row, tid - (hf + qf)
                    ),
                    [sentinel] * 4,
                )
            cute.arch.barrier()
            if tid == 0:
                store_u32(
                    generation_address,
                    Uint32((generation + 1) % LAMPORT_GENERATIONS),
                )
            row += ctas


class HDBAllReduceFinalizePostCollapse(HDBAllReducePostCollapse):
    """4-hop `HDBAllReducePostCollapse` fused with MoE top-k finalize + shared add."""

    def __init__(
        self,
        hidden: int,
        world: int,
        capacity: int,
        write_aux: bool,
        top_k: int,
        slot_base: int = 0,
    ):
        super().__init__(hidden, world, capacity, write_aux, slot_base)
        assert top_k > 0
        self.top_k = top_k

    @cute.jit
    def __call__(
        self,
        routes: Int64,
        route_weights: Int64,
        shared: Int64,
        peers: Int64,
        generations: Int64,
        rank: Int32,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        weight: Int64,
        residual_out: Int64,
        layer_input: Int64,
        aux: Int64,
        rows: Int32,
        ctas: Int32,
        eps: Float32,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class Storage:
            sums: cute.struct.MemRange[Float32, self.collapse.warps]
            row_buf: cute.struct.MemRange[Uint32, self.fragments * 4]

        self.kernel(
            routes,
            route_weights,
            shared,
            peers,
            generations,
            rank,
            residual,
            post,
            comb,
            pre,
            pre_stride,
            weight,
            residual_out,
            layer_input,
            aux,
            rows,
            eps,
            Storage,
        ).launch(grid=(ctas, 1, 1), block=[self.fragments, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        routes: Int64,
        route_weights: Int64,
        shared: Int64,
        peers: Int64,
        generations: Int64,
        rank: Int32,
        residual: Int64,
        post: Int64,
        comb: Int64,
        pre: Int64,
        pre_stride: Int32,
        weight: Int64,
        residual_out: Int64,
        layer_input: Int64,
        aux: Int64,
        rows: Int32,
        eps: Float32,
        Storage: cutlass.Constexpr,
    ):
        tid, _, _ = cute.arch.thread_idx()
        row, _, _ = cute.arch.block_idx()
        ctas, _, _ = cute.arch.grid_dim()
        smem = cutlass.utils.SmemAllocator()
        storage = smem.allocate(Storage)
        sSums = storage.sums.get_tensor(cute.make_layout(self.collapse.warps))
        sRow = storage.row_buf.get_tensor(cute.make_layout(self.fragments * 4))

        r_lo = rank % 2
        r_hi = rank // 2
        peer0_rank = r_hi * 2 + (1 - r_lo)
        peer1_rank = (1 - r_hi) * 2 + r_lo
        keep_half = r_lo
        send_half = 1 - r_lo
        own_q = r_lo * 2 + r_hi
        send_q1 = r_lo * 2 + (1 - r_hi)

        local = load_u64(peers + Int64(rank) * 8)
        peer0 = load_u64(peers + Int64(peer0_rank) * 8)
        peer1 = load_u64(peers + Int64(peer1_rank) * 8)
        sentinel = Uint32(NEGATIVE_ZERO_BF16_PAIR)
        hf = self.hf
        qf = self.qf
        top_k = self.top_k

        while row < rows:
            generation_address = generations + Int64(row) * 4
            generation = load_s32(generation_address)

            route_words = [
                load_fragment(
                    routes
                    + ((Int64(row) * top_k + k) * self.fragments + tid) * FRAGMENT_BYTES
                )
                for k in range(top_k)
            ]
            scales = [
                f32_from_bits(load_u32(route_weights + (Int64(row) * top_k + k) * 4))
                for k in range(top_k)
            ]
            shared_words = load_fragment(
                shared + (Int64(row) * self.fragments + tid) * FRAGMENT_BYTES
            )
            acc = unpack(route_words[0])
            acc = [value * scales[0] for value in acc]
            for k in cutlass.range_constexpr(1, top_k):
                values = unpack(route_words[k])
                acc = [fma(values[e], scales[k], acc[e]) for e in range(VEC)]
            shared_values = unpack(shared_words)
            partial = pack([acc[e] + shared_values[e] for e in range(VEC)])
            sanitized = [sanitize_negative_zero_u32(word) for word in partial]
            for i in cutlass.range_constexpr(4):
                sRow[tid * 4 + i] = sanitized[i]
            cute.arch.barrier()

            words = cute.make_rmem_tensor(cute.make_layout(4), Uint32)
            cur = cute.make_rmem_tensor(cute.make_layout(4), Uint32)

            if tid < hf:
                sbase0 = (send_half * hf + tid) * 4
                store_fragment_ring(
                    peer0 + self.hdb_slot(generation, Int32(0), Int32(hf), row, tid),
                    [sRow[sbase0 + i] for i in range(4)],
                )

            loaded = self.collapse.load_row(
                residual, post, comb, pre, pre_stride, weight, row, tid
            )

            if tid < hf:
                poll_no_reset(
                    local + self.hdb_slot(generation, Int32(0), Int32(hf), row, tid),
                    words,
                )
                kbase0 = (keep_half * hf + tid) * 4
                in_f = unpack([words[i] for i in range(4)])
                loc_f = unpack([sRow[kbase0 + i] for i in range(4)])
                summed = [in_f[i] + loc_f[i] for i in range(VEC)]
                for i in cutlass.range_constexpr(4):
                    sRow[kbase0 + i] = sanitize_negative_zero_u32(
                        pack_bf16x2(summed[2 * i], summed[2 * i + 1])
                    )
            cute.arch.barrier()

            if tid < qf:
                sbase1 = (send_q1 * qf + tid) * 4
                store_fragment_ring(
                    peer1 + self.hdb_slot(generation, Int32(hf), Int32(qf), row, tid),
                    [sRow[sbase1 + i] for i in range(4)],
                )
                poll_no_reset(
                    local + self.hdb_slot(generation, Int32(hf), Int32(qf), row, tid),
                    words,
                )
                obase1 = (own_q * qf + tid) * 4
                in_f = unpack([words[i] for i in range(4)])
                loc_f = unpack([sRow[obase1 + i] for i in range(4)])
                summed = [in_f[i] + loc_f[i] for i in range(VEC)]
                for i in cutlass.range_constexpr(4):
                    v = sanitize_negative_zero_u32(
                        pack_bf16x2(summed[2 * i], summed[2 * i + 1])
                    )
                    cur[i] = v
                    sRow[obase1 + i] = v

                store_fragment_ring(
                    peer1
                    + self.hdb_slot(generation, Int32(hf + qf), Int32(qf), row, tid),
                    [cur[i] for i in range(4)],
                )
                poll_no_reset(
                    local
                    + self.hdb_slot(generation, Int32(hf + qf), Int32(qf), row, tid),
                    words,
                )
                for i in cutlass.range_constexpr(4):
                    sRow[sbase1 + i] = words[i]
            cute.arch.barrier()

            if tid < hf:
                kbase3 = (keep_half * hf + tid) * 4
                store_fragment_ring(
                    peer0
                    + self.hdb_slot(
                        generation, Int32(hf + 2 * qf), Int32(hf), row, tid
                    ),
                    [sRow[kbase3 + i] for i in range(4)],
                )
                poll_no_reset(
                    local
                    + self.hdb_slot(
                        generation, Int32(hf + 2 * qf), Int32(hf), row, tid
                    ),
                    words,
                )
                sbase3 = (send_half * hf + tid) * 4
                for i in cutlass.range_constexpr(4):
                    sRow[sbase3 + i] = words[i]
            cute.arch.barrier()

            xs = unpack([sRow[tid * 4 + i] for i in range(4)])
            self.collapse.finish_row(
                xs, loaded, residual_out, layer_input, aux, eps, sSums, row, tid
            )
            if tid < hf:
                store_fragment_ring(
                    local + self.hdb_slot(generation, Int32(0), Int32(hf), row, tid),
                    [sentinel] * 4,
                )
                store_fragment_ring(
                    local
                    + self.hdb_slot(
                        generation, Int32(hf + 2 * qf), Int32(hf), row, tid
                    ),
                    [sentinel] * 4,
                )
            elif tid < hf + qf:
                store_fragment_ring(
                    local
                    + self.hdb_slot(generation, Int32(hf), Int32(qf), row, tid - hf),
                    [sentinel] * 4,
                )
            else:
                store_fragment_ring(
                    local
                    + self.hdb_slot(
                        generation, Int32(hf + qf), Int32(qf), row, tid - (hf + qf)
                    ),
                    [sentinel] * 4,
                )
            cute.arch.barrier()
            if tid == 0:
                store_u32(
                    generation_address,
                    Uint32((generation + 1) % LAMPORT_GENERATIONS),
                )
            row += ctas


@cache
def _hdb_kernel(
    device_index: int, hidden: int, world: int, capacity: int, slot_base: int
):
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            HDBAllReduce(hidden, world, capacity, slot_base),
            *(Int64(0),) * 4,
            Int32(0),
            Int32(1),
            Int32(1),
            make_fake_stream(),
        )


@cache
def _hdb_collapse_kernel(
    device_index: int,
    hidden: int,
    world: int,
    capacity: int,
    write_aux: bool,
    slot_base: int,
):
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            HDBAllReducePostCollapse(hidden, world, capacity, write_aux, slot_base),
            *(Int64(0),) * 3,
            Int32(0),
            *(Int64(0),) * 4,
            Int32(4),
            *(Int64(0),) * 4,
            Int32(1),
            Int32(1),
            Float32(1e-6),
            make_fake_stream(),
        )


@cache
def _hdb_finalize_kernel(
    device_index: int,
    hidden: int,
    world: int,
    capacity: int,
    write_aux: bool,
    top_k: int,
    slot_base: int,
):
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            HDBAllReduceFinalizePostCollapse(
                hidden, world, capacity, write_aux, top_k, slot_base
            ),
            *(Int64(0),) * 5,
            Int32(0),
            *(Int64(0),) * 4,
            Int32(4),
            *(Int64(0),) * 4,
            Int32(1),
            Int32(1),
            Float32(1e-6),
            make_fake_stream(),
        )


@cache
def _ring_kernel(
    device_index: int, hidden: int, world: int, capacity: int, slot_base: int
):
    """`RingAllReduce` compiled for a device and shape."""
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            RingAllReduce(hidden, world, capacity, slot_base),
            *(Int64(0),) * 4,
            Int32(0),
            Int32(1),
            Int32(1),
            make_fake_stream(),
        )


@cache
def _ring_collapse_kernel(
    device_index: int,
    hidden: int,
    world: int,
    capacity: int,
    write_aux: bool,
    slot_base: int,
):
    """`RingAllReducePostCollapse` compiled for a device and variant."""
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            RingAllReducePostCollapse(hidden, world, capacity, write_aux, slot_base),
            *(Int64(0),) * 3,
            Int32(0),
            *(Int64(0),) * 4,
            Int32(4),
            *(Int64(0),) * 4,
            Int32(1),
            Int32(1),
            Float32(1e-6),
            make_fake_stream(),
        )


@cache
def _ring_finalize_kernel(
    device_index: int,
    hidden: int,
    world: int,
    capacity: int,
    write_aux: bool,
    top_k: int,
    slot_base: int,
):
    """`RingAllReduceFinalizePostCollapse` compiled for a device and variant."""
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            RingAllReduceFinalizePostCollapse(
                hidden, world, capacity, write_aux, top_k, slot_base
            ),
            *(Int64(0),) * 5,
            Int32(0),
            *(Int64(0),) * 4,
            Int32(4),
            *(Int64(0),) * 4,
            Int32(1),
            Int32(1),
            Float32(1e-6),
            make_fake_stream(),
        )


@cache
def _oneshot_finalize_kernel(
    device_index: int,
    hidden: int,
    world: int,
    capacity: int,
    write_aux: bool,
    top_k: int,
    slot_base: int,
):
    """`OneShotAllReduceFinalizePostCollapse` compiled for a device and variant."""
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            OneShotAllReduceFinalizePostCollapse(
                hidden, world, capacity, write_aux, top_k, slot_base
            ),
            *(Int64(0),) * 5,
            Int32(0),
            *(Int64(0),) * 4,
            Int32(4),
            *(Int64(0),) * 4,
            Int32(1),
            Int32(1),
            Float32(1e-6),
            make_fake_stream(),
        )


@cache
def _oneshot_collapse_kernel(
    device_index: int,
    hidden: int,
    world: int,
    capacity: int,
    write_aux: bool,
    slot_base: int,
):
    """`OneShotAllReducePostCollapse` compiled for a device and variant."""
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            OneShotAllReducePostCollapse(hidden, world, capacity, write_aux, slot_base),
            *(Int64(0),) * 3,
            Int32(0),
            *(Int64(0),) * 4,
            Int32(4),
            *(Int64(0),) * 4,
            Int32(1),
            Int32(1),
            Float32(1e-6),
            make_fake_stream(),
        )


@cache
def _recdouble_collapse_kernel(
    device_index: int,
    hidden: int,
    world: int,
    capacity: int,
    write_aux: bool,
    slot_base: int,
):
    """`RecDoubleAllReducePostCollapse` compiled for a device and variant."""
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            RecDoubleAllReducePostCollapse(
                hidden, world, capacity, write_aux, slot_base
            ),
            *(Int64(0),) * 3,
            Int32(0),
            *(Int64(0),) * 4,
            Int32(4),
            *(Int64(0),) * 4,
            Int32(1),
            Int32(1),
            Float32(1e-6),
            make_fake_stream(),
        )


@cache
def _kernel(device_index: int, hidden: int, world: int, capacity: int):
    """`TwoShotAllReduce` compiled for a device and shape."""
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            TwoShotAllReduce(hidden, world, capacity),
            *(Int64(0),) * 4,
            Int32(0),
            Int32(1),
            Int32(1),
            make_fake_stream(),
        )


@cache
def _collapse_kernel(
    device_index: int, hidden: int, world: int, capacity: int, write_aux: bool
):
    """`TwoShotAllReducePostCollapse` compiled for a device and variant."""
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            TwoShotAllReducePostCollapse(hidden, world, capacity, write_aux),
            *(Int64(0),) * 3,
            Int32(0),
            *(Int64(0),) * 4,
            Int32(4),
            *(Int64(0),) * 4,
            Int32(1),
            Int32(1),
            Float32(1e-6),
            make_fake_stream(),
        )


@cache
def _finalize_kernel(
    device_index: int,
    hidden: int,
    world: int,
    capacity: int,
    write_aux: bool,
    top_k: int,
):
    """`TwoShotAllReduceFinalizePostCollapse` compiled for a device and
    variant."""
    with torch.accelerator.device_index(device_index):
        return cute.compile(
            TwoShotAllReduceFinalizePostCollapse(
                hidden, world, capacity, write_aux, top_k
            ),
            *(Int64(0),) * 5,
            Int32(0),
            *(Int64(0),) * 4,
            Int32(4),
            *(Int64(0),) * 4,
            Int32(1),
            Int32(1),
            Float32(1e-6),
            make_fake_stream(),
        )


def _classify_links(links, mode):
    """Each directed edge reports (NVLink capable, PIX/PXB ancestor)."""
    if mode == "nccl" or len(links) != 12:
        return None
    if mode == "pcie_node":
        return "pcie_node"
    if all(nv for nv, _ in links) and mode != "pix":
        return "nvlink"
    if all(switch for _, switch in links) and mode != "nvlink":
        return "pcie"
    # Mixed fabrics, unknown edges, or an unproven fast-path request.
    return "pcie_node"


def _probe_links(uuids):
    from vllm.utils.import_utils import import_pynvml

    nv = import_pynvml()
    try:
        return _nvml_links(nv, uuids)
    except nv.NVMLError as error:
        raise RuntimeError("NVML topology unavailable") from error


def _nvml_links(nv, uuids):
    nv.nvmlInit()
    try:
        handles = [nv.nvmlDeviceGetHandleByUUID(u) for u in uuids]
        links = []
        for i, a in enumerate(handles):
            for j, b in enumerate(handles):
                if i == j:
                    continue
                try:
                    linked = (
                        nv.nvmlDeviceGetP2PStatus(a, b, nv.NVML_P2P_CAPS_INDEX_NVLINK)
                        == nv.NVML_P2P_STATUS_OK
                    )
                except nv.NVMLError:
                    linked = False
                level = nv.nvmlDeviceGetTopologyCommonAncestor(a, b)
                links.append(
                    (
                        linked,
                        level in (nv.NVML_TOPOLOGY_SINGLE, nv.NVML_TOPOLOGY_MULTIPLE),
                    )
                )
        return links
    finally:
        nv.nvmlShutdown()


def _gpu_uuid(index):
    value = str(torch.cuda.get_device_properties(index).uuid)
    return "GPU-" + value.removeprefix("GPU-")


def _detect_topology(group, device):
    """Initialization only. Exchange fixed-size UUIDs, never pickled objects."""
    if dist.get_world_size(group) != 4:
        return None
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("TP topology must be resolved before graph capture")
    legacy = os.getenv("VLLM_DSV41_AMPERE_PCIE_COLLECTIVES", "0").strip().lower()
    mode = os.getenv("VLLM_DSV41_TP4_TOPO", "").strip().lower()
    requested = mode or f"legacy({legacy})"
    if mode == "pcie":
        mode = "pix"
    explicit = bool(mode)
    if not explicit:
        mode = {"1": "auto", "force": "auto", "ring": "pcie_node"}.get(legacy, "legacy")
    modes = ("legacy", "auto", "pcie_node", "pix", "nvlink", "nccl")
    code = (
        modes.index(mode)
        if mode in modes and not (explicit and mode == "legacy")
        else -1
    )
    local = None
    try:
        local = torch.cuda.current_device()
        uid = _gpu_uuid(local).encode("ascii")
        if len(uid) != 40:
            uid = bytes(40)
    except Exception as exc:
        logger.warning_once("TP4 UUID probe failed: %s", exc)
        uid = bytes(40)
    info = torch.tensor([code, *uid], dtype=torch.int32, device=device)
    gathered = torch.empty(4 * info.numel(), dtype=info.dtype, device=device)
    dist.all_gather_into_tensor(gathered, info, group=group)
    records = gathered.view(4, -1).tolist()
    if code < 0 or any(r[0] != code for r in records):
        raise ValueError("invalid or inconsistent VLLM_DSV41_TP4_TOPO across TP ranks")
    uuids = [bytes(r[1:]).decode("ascii") for r in records]
    result = None
    try:
        visible = (
            {_gpu_uuid(i): i for i in range(torch.cuda.device_count())}
            if mode != "nccl" and local is not None
            else {}
        )
        if len(set(uuids)) == 4 and all(
            u in visible
            and (
                visible[u] == local
                or torch.cuda.can_device_access_peer(local, visible[u])
            )
            for u in uuids
        ):
            try:
                links = _probe_links(uuids)
            except (RuntimeError, ImportError, OSError, AttributeError) as exc:
                logger.warning_once("TP4 NVML unavailable: %s", exc)
                # No evidence for a switch or mesh. CUDA P2P was verified.
                links = [(False, False)] * 12
            result = _classify_links(links, mode)
    except Exception as exc:
        logger.warning_once("TP4 peer probe failed: %s", exc)
        result = None
    # Never vote a faster fabric into existence. A failed peer check vetoes IPC.
    options = (None, "pcie_node", "pcie", "nvlink")
    vote = torch.tensor([options.index(result)], dtype=torch.int32, device=device)
    votes = gathered[:4]
    dist.all_gather_into_tensor(votes, vote, group=group)
    values = votes.tolist()
    result = None
    if 0 not in values:
        result = options[values[0]] if len(set(values)) == 1 else "pcie_node"
        if mode == "legacy" and result != "nvlink":
            result = None
    logger.info_once(
        "TP4 topology requested=%s legacy=%s votes=%s resolved=%s",
        requested,
        legacy,
        tuple(values),
        "nccl" if mode == "nccl" else result or "none",
    )
    return result


# Group identity scopes cached vetoes too. Do not retain destroyed groups.
_topologies = WeakKeyDictionary()


def _resolved_topology(group, device):
    if not dist.is_initialized():
        return None
    if group not in _topologies:
        _topologies[group] = _detect_topology(group, device)
    return _topologies[group]


def ampere_peer_topology() -> str | None:
    """Collective on first use per TP group, including a negative result."""
    from vllm.distributed import get_tp_group

    if not dist.is_initialized():
        return None
    tp = get_tp_group()
    return _resolved_topology(tp.device_group, tp.device)


def _env_int(name, default, *, strict=False):
    raw = os.getenv(name, "").strip()
    try:
        return int(raw) if raw else default
    except ValueError as exc:
        if strict:
            raise ValueError(f"Invalid {name}={raw!r}") from exc
        logger.warning_once("Invalid %s=%r, using %d", name, raw, default)
        return default


def default_ampere_ar_capacity(topology: str) -> int:
    """Default max rows for `AmpereAllReduce`: full `MAX_ROWS` (192) on both
    NVLink (TwoShot) and PCIe Gen4 x16 (3-regime OneShot -> TwoShot -> Ring).
    Overridable via `VLLM_DSV41_AMPERE_AR_MAX_ROWS` (up to `HARD_MAX_ROWS`)."""
    rows = _env_int("VLLM_DSV41_AMPERE_AR_MAX_ROWS", MAX_ROWS)
    return max(1, min(HARD_MAX_ROWS, rows))


def supports_ampere_all_gather(topology: str | None) -> bool:
    """Check before constructing an all-to-all Lamport gather, including indexers."""
    return topology in ("pcie", "nvlink")


def default_ampere_ag_capacity(
    topology: str, row_bytes: int, max_rows: int = MAX_ROWS
) -> int:
    """Default max rows for `AmpereAllGather`: full `max_rows` on NVLink (or
    tiny <=64B control/argmax rows on PCIe), else bounded by
    `VLLM_DSV41_AMPERE_AG_MAX_BYTES` (default 1 MiB/rank) on PCIe."""
    if not supports_ampere_all_gather(topology):
        return 0
    if topology == "nvlink" or row_bytes <= 64:
        return max_rows
    max_bytes = _env_int("VLLM_DSV41_AMPERE_AG_MAX_BYTES", 1048576)
    pcie_row_cap = _env_int("VLLM_DSV41_AMPERE_AG_MAX_ROWS", 192)
    return max(1, min(max_rows, pcie_row_cap, max_bytes // max(1, row_bytes)))


def default_ampere_ar_oneshot_max_rows(topology: str) -> int:
    """Default max rows for 1-hop `OneShotAllReducePostCollapse` (or 2-hop
    `RecDoubleAllReducePostCollapse` on `pcie_node`): 2 on `pcie_node`
    and 0 on NVLink and PIX PCIe."""
    rows = _env_int(
        "VLLM_DSV41_AMPERE_AR_ONESHOT_ROWS", 2 if topology == "pcie_node" else 0
    )
    return max(0, min(MAX_ROWS, rows))


def default_ampere_ar_ring_min_rows(topology: str) -> int:
    """Default min rows for single-kernel push-ring `RingAllReduce*`: 1 on
    `pcie_node` (all rows >= 3 in post_collapse and all rows in standalone/
    finalize use contention-free 1-to-1 Ring), 40 on PIX PCIe,
    0 on NVLink."""
    if topology == "pcie_node":
        return 1
    rows = _env_int(
        "VLLM_DSV41_AMPERE_AR_RING_MIN_ROWS", 40 if topology == "pcie" else 0
    )
    return max(0, min(MAX_ROWS, rows))


class AmpereAllReduce:
    """The mailbox and per-row generations of SM80 push-Lamport all-reduce for
    one TP group; construction is collective over the group.

    NODE uses Ring for every reduction except tiny RecDouble post-collapse.
    On a switch, HDB can replace the upper part of the TwoShot range.
    The basic dispatch regimes are:
      - `rows <= oneshot_capacity`: 1-hop `OneShotAllReduce*`
      - `oneshot_capacity < rows < ring_min_rows`: 2-hop `TwoShotAllReduce*`
      - `rows >= ring_min_rows`: coalesced push-ring `RingAllReduce*`

    Args:
        group: The TP group's device process group.
        hidden: Values per row.
        device: This rank's device.
        capacity: The most rows a call takes (`MAX_ROWS` by default).
        top_k: Routes a token of the MoE outputs `finalize_post_collapse`
            takes; None compiles no finalize kernels.
        oneshot_capacity: Optional tiny-row threshold (`<= capacity`) routed to
            1-hop `OneShotAllReduce*`.
        ring_min_rows: Optional min-row threshold (`<= capacity`) routed to
            coalesced push-ring `RingAllReduce*`; 0 disables ring.
        topology: Result already resolved collectively for this group. Omit
            to resolve it once or reuse the cached decision.
        _force_family: Test only. Requires verified P2P even on NODE.

    """

    def __init__(
        self,
        group: dist.ProcessGroup,
        hidden: int,
        device: torch.device,
        capacity: int = MAX_ROWS,
        top_k: int | None = None,
        oneshot_capacity: int = 0,
        ring_min_rows: int = 0,
        use_recdouble_oneshot: bool = False,
        topology: str | None = None,
        _force_family: str | None = None,
    ):
        self.world = dist.get_world_size(group)
        if self.world != 4:
            raise ValueError("expected TP4")
        current = torch.device("cuda", torch.cuda.current_device())
        if topology is None or _force_family is not None:
            topology = _resolved_topology(group, current)

        # Reserve the vote before compiling or allocating large mailboxes.
        layout = torch.zeros(9, device=current, dtype=torch.int64)
        layouts = torch.empty(4 * layout.numel(), device=current, dtype=layout.dtype)
        error = None
        try:
            self._prepare(
                group,
                hidden,
                device,
                capacity,
                top_k,
                oneshot_capacity,
                ring_min_rows,
                use_recdouble_oneshot,
                topology,
                _force_family,
            )
            layout.copy_(
                torch.tensor(
                    [
                        1,
                        hidden,
                        capacity,
                        top_k or 0,
                        self.oneshot_capacity,
                        self.ring_min_rows,
                        self.hdb_min_rows,
                        int(self.use_recdouble_oneshot),
                        self.mailbox.numel(),
                    ],
                    device=current,
                    dtype=layout.dtype,
                )
            )
        except Exception as exc:
            error = exc
            layout.zero_()
        dist.all_gather_into_tensor(layouts, layout, group=group)
        records = layouts.view(4, -1).tolist()
        failed = [rank for rank, row in enumerate(records) if not row[0]]
        if failed:
            raise ValueError(f"TP4 setup failed on ranks {failed}") from error
        if len(set(map(tuple, records))) != 1:
            raise ValueError("inconsistent TP4 kernel configuration")

        self.handle = symm_mem.rendezvous(self.mailbox, group)
        try:
            self.peers = torch.tensor(
                self.handle.buffer_ptrs, dtype=torch.int64, device=device
            )
            torch.accelerator.synchronize()
        except Exception as exc:
            error = exc
            layout.zero_()
        dist.all_gather_into_tensor(layouts, layout, group=group)
        if not layouts.view(4, -1)[:, 0].all().item():
            raise ValueError("TP4 peer mapping failed") from error

    def _prepare(
        self,
        group,
        hidden,
        device,
        capacity,
        top_k,
        oneshot_capacity,
        ring_min_rows,
        use_recdouble_oneshot,
        topology,
        force_family,
    ):
        """Rank-local validation, compilation and storage before rendezvous."""
        if not 1 <= capacity <= HARD_MAX_ROWS:
            raise ValueError("expected capacity in [1, 384]")
        if hidden <= 0 or hidden % 256 or hidden > 8192:
            raise ValueError("mHC requires whole warps of 8 BF16 values per lane")
        if top_k is not None and top_k <= 0:
            raise ValueError("top_k must be positive")
        if device != torch.device("cuda", torch.cuda.current_device()):
            raise ValueError("expected the current indexed CUDA device")
        if topology not in ("pcie_node", "pcie", "nvlink"):
            raise ValueError("TP4 peer kernels unavailable, use NCCL")
        if force_family is not None:
            # Test only, after collective P2P verification above.
            if force_family not in ("twoshot", "oneshot", "hdb"):
                raise ValueError("unknown TP4 test family")
            topology = "pcie"
            use_recdouble_oneshot = False
            oneshot_capacity = 2 if force_family == "oneshot" else 0
            ring_min_rows = 40 if force_family == "hdb" else 0
            if ring_min_rows > capacity:
                raise ValueError("HDB test requires capacity >= 40")
        self.device = device
        self.rank = dist.get_rank(group)
        self.hidden = hidden
        self.capacity = capacity
        self.top_k = top_k
        self.use_recdouble_oneshot = topology == "pcie_node" or use_recdouble_oneshot
        self.oneshot_capacity = max(0, min(capacity, oneshot_capacity))
        if self.use_recdouble_oneshot:
            # Standalone and finalize need Ring even below the RecDouble cutoff.
            self.ring_min_rows = 1
        else:
            threshold = max(self.oneshot_capacity + 1, ring_min_rows)
            self.ring_min_rows = (
                threshold if ring_min_rows > 0 and threshold <= capacity else 0
            )
        self.first_stream = _select_first_stream(device.index)
        # The most CTAs a call launches, one per SM (see the module docstring).
        self.ctas = current_platform.num_compute_units(device.index)
        two_shot_capacity = (
            capacity if (self.ring_min_rows == 0) else max(1, self.ring_min_rows - 1)
        )
        self.two_shot_capacity = two_shot_capacity
        self.kernel = (
            None
            if self.use_recdouble_oneshot
            else _kernel(device.index, hidden, self.world, two_shot_capacity)
        )
        self.collapse_kernels = (
            []
            if self.use_recdouble_oneshot
            else [
                _collapse_kernel(
                    device.index, hidden, self.world, two_shot_capacity, write_aux
                )
                for write_aux in (False, True)
            ]
        )
        two_shot_bytes = TwoShotAllReduce(
            hidden, self.world, two_shot_capacity
        ).mailbox_bytes()
        if self.oneshot_capacity > 0:
            oneshot_fn = (
                _recdouble_collapse_kernel
                if self.use_recdouble_oneshot
                else _oneshot_collapse_kernel
            )
            self.oneshot_collapse_kernels = [
                oneshot_fn(
                    device.index,
                    hidden,
                    self.world,
                    self.oneshot_capacity,
                    write_aux,
                    two_shot_bytes,
                )
                for write_aux in (False, True)
            ]
            oneshot_bytes = OneShotAllReducePostCollapse(
                hidden, self.world, self.oneshot_capacity, False, two_shot_bytes
            ).mailbox_bytes()
        else:
            self.oneshot_collapse_kernels = []
            oneshot_bytes = 0
        ring_base = two_shot_bytes + oneshot_bytes
        # 4-hop HDB band [hdb_min_rows .. ring_min_rows - 1] for world==4 PCIe
        hdb_min_env = _env_int("VLLM_DSV41_AMPERE_AR_HDB_MIN_ROWS", 10, strict=True)
        self.hdb_min_rows = (
            hdb_min_env
            if (
                self.world == 4
                and self.ring_min_rows > hdb_min_env
                and os.environ.get("VLLM_DSV41_AMPERE_AR_HDB", "1") == "1"
            )
            else 0
        )
        if force_family == "hdb":
            self.hdb_min_rows = 10
        self.hdb_capacity = (self.ring_min_rows - 1) if self.hdb_min_rows > 0 else 0
        if self.ring_min_rows > 0:
            self.ring_kernel = _ring_kernel(
                device.index, hidden, self.world, capacity, ring_base
            )
            self.ring_collapse_kernels = [
                _ring_collapse_kernel(
                    device.index, hidden, self.world, capacity, write_aux, ring_base
                )
                for write_aux in (False, True)
            ]
            ring_bytes = RingAllReduce(
                hidden, self.world, capacity, ring_base
            ).mailbox_bytes()
        else:
            self.ring_kernel = None
            self.ring_collapse_kernels = []
            ring_bytes = 0
        hdb_base = ring_base + ring_bytes
        if self.hdb_min_rows > 0:
            self.hdb_kernel = _hdb_kernel(
                device.index, hidden, self.world, self.hdb_capacity, hdb_base
            )
            self.hdb_collapse_kernels = [
                _hdb_collapse_kernel(
                    device.index,
                    hidden,
                    self.world,
                    self.hdb_capacity,
                    write_aux,
                    hdb_base,
                )
                for write_aux in (False, True)
            ]
            hdb_bytes = HDBAllReduce(
                hidden, self.world, self.hdb_capacity, hdb_base
            ).mailbox_bytes()
        else:
            self.hdb_kernel = None
            self.hdb_collapse_kernels = []
            hdb_bytes = 0
        # Compiled here: the first finalize may come while a CUDA graph is
        # being captured.
        self.finalize_kernels = (
            []
            if top_k is None or self.use_recdouble_oneshot
            else [
                _finalize_kernel(
                    device.index,
                    hidden,
                    self.world,
                    two_shot_capacity,
                    write_aux,
                    top_k,
                )
                for write_aux in (False, True)
            ]
        )
        self.oneshot_finalize_kernels = (
            []
            if top_k is None or self.oneshot_capacity <= 0 or self.use_recdouble_oneshot
            else [
                _oneshot_finalize_kernel(
                    device.index,
                    hidden,
                    self.world,
                    self.oneshot_capacity,
                    write_aux,
                    top_k,
                    two_shot_bytes,
                )
                for write_aux in (False, True)
            ]
        )
        self.ring_finalize_kernels = (
            []
            if top_k is None or self.ring_min_rows <= 0
            else [
                _ring_finalize_kernel(
                    device.index,
                    hidden,
                    self.world,
                    capacity,
                    write_aux,
                    top_k,
                    ring_base,
                )
                for write_aux in (False, True)
            ]
        )
        self.hdb_finalize_kernels = (
            []
            if top_k is None or self.hdb_min_rows <= 0
            else [
                _hdb_finalize_kernel(
                    device.index,
                    hidden,
                    self.world,
                    self.hdb_capacity,
                    write_aux,
                    top_k,
                    hdb_base,
                )
                for write_aux in (False, True)
            ]
        )
        nbytes = two_shot_bytes + oneshot_bytes + ring_bytes + hdb_bytes
        self.mailbox = symm_mem.empty(nbytes // 2, dtype=torch.bfloat16, device=device)
        # Every slot starts as the sentinel, BF16 negative zero.
        self.mailbox.view(torch.int16).fill_(-32768)
        ring_gen_len = capacity if self.ring_min_rows > 0 else 0
        hdb_gen_len = self.hdb_capacity if self.hdb_min_rows > 0 else 0
        self.generations_all = torch.zeros(
            two_shot_capacity + self.oneshot_capacity + ring_gen_len + hdb_gen_len,
            dtype=torch.int32,
            device=device,
        )
        o1 = two_shot_capacity
        o2 = o1 + self.oneshot_capacity
        o3 = o2 + ring_gen_len
        self.generations = self.generations_all[:o1]
        self.oneshot_generations = self.generations_all[o1:o2]
        self.ring_generations = self.generations_all[o2:o3]
        self.hdb_generations = self.generations_all[o3:]
        torch.accelerator.synchronize()

    def supports(self, x: torch.Tensor) -> bool:
        """Whether a call takes `x`: up to `capacity` contiguous BF16
        rows of `hidden` values, 16-byte aligned."""
        return (
            x.device == self.device
            and torch.cuda.current_device() == self.device.index
            and x.dim() == 2
            and 0 < x.shape[0] <= self.capacity
            and x.shape[1] == self.hidden
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
            and x.data_ptr() % FRAGMENT_BYTES == 0
        )

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        """The sum of `x` over the TP group, as a new tensor."""
        if not self.supports(x):
            raise ValueError("unsupported TP4 input")
        out = torch.empty_like(x)
        rows = x.shape[0]
        if self.ring_min_rows > 0 and rows >= self.ring_min_rows:
            kern = self.ring_kernel
            gens = self.ring_generations
        elif self.hdb_min_rows > 0 and rows >= self.hdb_min_rows:
            kern = self.hdb_kernel
            gens = self.hdb_generations
        else:
            kern = self.kernel
            gens = self.generations
        kern(
            Int64(x.data_ptr()),
            Int64(out.data_ptr()),
            Int64(self.peers.data_ptr()),
            Int64(gens.data_ptr()),
            Int32(self.rank),
            Int32(x.shape[0]),
            Int32(min(x.shape[0], self.ctas)),
            current_cu_stream(),
        )
        return out

    def post_collapse(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
        post_mix: torch.Tensor,
        comb_mix: torch.Tensor,
        pre_mix: torch.Tensor | None,
        norm_weight: torch.Tensor,
        norm_eps: float,
        write_aux: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The sum of `x` over the TP group, post-mixed into the streams,
        collapsed and normalized as `mhc.mhc_post_collapse` does with the
        sum: the new streams, the layer input and the stream mean (empty
        without `write_aux`). `post_mix` is `[rows, 4]` or
        `[rows, 4, 1]`, `comb_mix` `[rows, 4, 4]`; `pre_mix` None
        selects stream zero."""
        if not self.supports(x):
            raise ValueError("unsupported TP4 input")
        rows = x.shape[0]
        if rows <= self.oneshot_capacity:
            kern = self.oneshot_collapse_kernels[int(write_aux)]
            gens = self.oneshot_generations
        elif self.ring_min_rows > 0 and rows >= self.ring_min_rows:
            kern = self.ring_collapse_kernels[int(write_aux)]
            gens = self.ring_generations
        elif self.hdb_min_rows > 0 and rows >= self.hdb_min_rows:
            kern = self.hdb_collapse_kernels[int(write_aux)]
            gens = self.hdb_generations
        else:
            kern = self.collapse_kernels[int(write_aux)]
            gens = self.generations
        streams, layer_input, aux, args, _inputs = self._collapse_args(
            rows,
            residual,
            post_mix,
            comb_mix,
            pre_mix,
            norm_weight,
            write_aux,
            generations=gens,
        )
        kern(
            Int64(x.data_ptr()),
            *args,
            Float32(norm_eps),
            current_cu_stream(),
        )
        return streams, layer_input, aux

    def finalize_post_collapse(
        self,
        routes: torch.Tensor,
        route_weights: torch.Tensor,
        shared: torch.Tensor,
        residual: torch.Tensor,
        post_mix: torch.Tensor,
        comb_mix: torch.Tensor,
        pre_mix: torch.Tensor | None,
        norm_weight: torch.Tensor,
        norm_eps: float,
        write_aux: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """`post_collapse` of a MoE output with its top-k reduction open:
        the sublayer output of token `t` is `shared[t]` plus the sum over
        `k` of `route_weights[t, k] * routes[t * top_k + k]`. `routes`
        holds the unweighted GEMM2 rows, `route_weights` the FP32 routing
        weights `[rows, top_k]`, `shared` the shared expert's rows."""
        top_k = self.top_k
        if top_k is None:
            raise ValueError("built without finalize kernels")
        rows = shared.shape[0]
        if not self.supports(shared):
            raise ValueError("unsupported TP4 shared input")
        if not (
            routes.device == route_weights.device == self.device
            and route_weights.shape == (rows, top_k)
            and route_weights.dtype == torch.float32
            and route_weights.is_contiguous()
            and routes.dim() == 2
            and routes.shape[0] >= rows * top_k
            and routes.shape[1] == self.hidden
            and routes.dtype == torch.bfloat16
            and routes.is_contiguous()
            and routes.data_ptr() % FRAGMENT_BYTES == 0
        ):
            raise ValueError("invalid TP4 finalize routes or weights")
        if (
            rows <= self.oneshot_capacity
            and self.oneshot_finalize_kernels
            and not self.use_recdouble_oneshot
        ):
            kern = self.oneshot_finalize_kernels[int(write_aux)]
            gens = self.oneshot_generations
        elif self.ring_min_rows > 0 and rows >= self.ring_min_rows:
            kern = self.ring_finalize_kernels[int(write_aux)]
            gens = self.ring_generations
        elif (
            self.hdb_min_rows > 0
            and rows >= self.hdb_min_rows
            and self.hdb_finalize_kernels
        ):
            kern = self.hdb_finalize_kernels[int(write_aux)]
            gens = self.hdb_generations
        else:
            kern = self.finalize_kernels[int(write_aux)]
            gens = self.generations
        streams, layer_input, aux, args, _inputs = self._collapse_args(
            rows,
            residual,
            post_mix,
            comb_mix,
            pre_mix,
            norm_weight,
            write_aux,
            generations=gens,
        )
        kern(
            Int64(routes.data_ptr()),
            Int64(route_weights.data_ptr()),
            Int64(shared.data_ptr()),
            *args,
            Float32(norm_eps),
            current_cu_stream(),
        )
        return streams, layer_input, aux

    def _collapse_args(
        self,
        rows: int,
        residual: torch.Tensor,
        post_mix: torch.Tensor,
        comb_mix: torch.Tensor,
        pre_mix: torch.Tensor | None,
        norm_weight: torch.Tensor,
        write_aux: bool,
        generations: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, tuple, tuple]:
        """The outputs of a collapsing call of `rows` rows, its kernel
        arguments after the sublayer output up to the CTA count, and the
        mixes those point to, which the caller keeps until the launch (they
        may be contiguous copies)."""
        device = residual.device
        gens = self.generations if generations is None else generations
        if any(
            t.device != self.device or t.data_ptr() % 16
            for t in (residual, norm_weight, post_mix, comb_mix, pre_mix)
            if t is not None
        ):
            raise ValueError("expected aligned mHC inputs on the collective device")
        if not (
            norm_weight.numel() == self.hidden
            and comb_mix.shape == (rows, HC, HC)
            and residual.shape == (rows, HC, self.hidden)
            and residual.dtype == torch.bfloat16
            and residual.is_contiguous()
            and norm_weight.dtype == torch.bfloat16
            and norm_weight.is_contiguous()
            and post_mix.dtype == comb_mix.dtype == torch.float32
        ):
            raise ValueError("invalid TP4 residual, norm weight or mixing coefficients")
        post_mix = post_mix.reshape(rows, HC).contiguous()
        comb_mix = comb_mix.contiguous()
        if pre_mix is None:
            pre, pre_stride = self.first_stream, 0
        else:
            if not (
                pre_mix.shape == (rows, HC)
                and pre_mix.dtype == torch.float32
                and pre_mix.is_contiguous()
            ):
                raise ValueError("invalid TP4 pre-mix")
            pre, pre_stride = pre_mix, HC
        streams = torch.empty_like(residual)
        layer_input = torch.empty(
            (rows, self.hidden), dtype=torch.bfloat16, device=device
        )
        aux = torch.empty(
            (rows if write_aux else 0, self.hidden),
            dtype=torch.bfloat16,
            device=device,
        )
        args = (
            Int64(self.peers.data_ptr()),
            Int64(gens.data_ptr()),
            Int32(self.rank),
            Int64(residual.data_ptr()),
            Int64(post_mix.data_ptr()),
            Int64(comb_mix.data_ptr()),
            Int64(pre.data_ptr()),
            Int32(pre_stride),
            Int64(norm_weight.data_ptr()),
            Int64(streams.data_ptr()),
            Int64(layer_input.data_ptr()),
            Int64(aux.data_ptr()),
            Int32(rows),
            Int32(min(rows, self.ctas)),
        )
        return streams, layer_input, aux, args, (post_mix, comb_mix, pre)
