// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
/*
 * MXFP4 MoE decode kernels, v2 (DeepSeek V4.1 Flash, sm_80).  Library
 * _dsv4_moe2 (same .so as _dsv4_moe_C; v1 ops untouched).
 *
 * Same work distribution / Marlin weight layout / cp.async ring as v1
 * (mxfp4_decode.cu). New, each selectable per call:
 *
 *  dq = 0  v1 dequant (nibble as v*2^-126, bf16 HMUL2 by folded scale
 *          2^(S-1); needs S <= 128).  Bitwise identical to v1.
 *  dq = 1  no per-weight multiply. The nibble goes to the tensor core as the
 *          exact bf16 v*2^-126 (+-0.5 is a bf16 subnormal: tensor cores take
 *          subnormal inputs; the GPU test probes this bit-exactly).  The
 *          activations are pre-scaled once per k16 row by 2^99 (exact,
 *          |x| < 2^29), each 32-k scale group is accumulated by two chained
 *          mmas into a fresh fp32 tmp and folded into acc with one FFMA by the
 *          fp32 power of two 2^(S-127) (exact: the product only changes the
 *          exponent), epilogue multiplies by 2^27 (exact).  Per 8 weights:
 *          ~15 int + 2 FFMA (+0.25 HMUL2 on x)  instead of ~17 int + 4 HMUL2.
 *          Valid for 1 <= S <= 254 (S = 0 -> contribution 0 instead of
 *          < 2^-120 relative; S = 255 is NaN in e8m0).
 *          Summation: fp32 tensor-core chains of 32 k, then FFMA in fp32 ->
 *          different (shorter-chain) rounding than v1/Marlin; see fp64 test.
 *  dq = 2  dq 1 with the k-pairs (nib0,nib4) and (nib1,nib5) extracted by
 *          and + multiply-by-constant + and (3 ops) instead of shl + shr +
 *          and + lop3 (4 ops): (Y<<12)+(Y<<6) never carries.  Same values as
 *          dq 1 (bitwise identical outputs); faster only if the compiler's
 *          IMAD/LEA is cheaper than the shift pair on this part (bench it).
 *
 *  fuse (w13): the warp that writes the last of the 2*KS split-K partials of
 *          a (8-slot block, gate tile, matching up tile) pair sums them in the
 *          fixed ks order and applies clamp-silu-mul (code identical to v1
 *          act => bitwise identical h), no separate act/sum kernel.
 *  fuse (w2):  the warp that finishes the last block of a 64*TW column tile
 *          sums the topk rows of every token (moe_sum) for that tile, in one
 *          of three orders (0: fp32 sequential, 1: torch reduce vt0=4
 *          ((x0+x4)+(x1+x5))+x2)+x3, 2: bf16 sequential like the vLLM
 *          moe_sum kernel); the GPU test tells which one is bitwise equal to
 *          the deployed reduction.
 *  Last-arriver detection uses per-tile int counters in a caller-provided
 *  zeroed buffer that the last arriver resets to 0 (CUDA-graph safe,
 *  deterministic: data never goes through atomics; summation order fixed).
 *
 *  align: single-CTA CUDA version of fast_det_align (same outputs).
 */
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <torch/library.h>

#include <cstdint>
#include <c10/cuda/CUDAException.h>
#include <unordered_map>

// Each call-site lambda has a distinct type per kernel specialization.
// Thread-local storage avoids races between concurrent host dispatchers.
template <typename Init>
static int device_launch_state(Init init) {
  static thread_local std::unordered_map<int, int> cache;
  int device;
  C10_CUDA_CHECK(cudaGetDevice(&device));
  auto it = cache.find(device);
  if (it != cache.end()) return it->second;
  const int value = init();
  TORCH_CHECK(value > 0, "no resident blocks for kernel configuration");
  return cache.emplace(device, value).first->second;
}

namespace dsv4_mxfp4_v2 {

__device__ __forceinline__ __nv_bfloat162 u2b(uint32_t v) {
  return *reinterpret_cast<__nv_bfloat162*>(&v);
}
__device__ __forceinline__ uint32_t b2u(__nv_bfloat162 v) {
  return *reinterpret_cast<uint32_t*>(&v);
}

__device__ __forceinline__ void mma_bf16(float* c, uint32_t a0, uint32_t a1, uint32_t a2,
                                         uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
// d = A*B (zero accumulator)
__device__ __forceinline__ void mma_bf16_z(float* d, uint32_t a0, uint32_t a1, uint32_t a2,
                                           uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(0.f));
}

__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n"); }
__device__ __forceinline__ void cp_async_wait0() { asm volatile("cp.async.wait_group 0;\n"); }

// sign -> bit 15/31, e1 e0 m -> bits 8..6 / 24..22 of the nibble at bits 12..15 / 28..31
__device__ __forceinline__ uint32_t pl(uint32_t t) {
  const uint32_t c = (t >> 6) & 0x01C001C0u;
  uint32_t r;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(r) : "r"(t), "r"(0x80008000u), "r"(c));
  return r;
}

// a0 = nib0/nib4 (row g, k 2c..), a1 = nib2/nib6 (row g+8), a2 = nib1/nib5 (row g, k+8),
// a3 = nib3/nib7 (row g+8, k+8); every half = bf16 bits of v * 2^-126.
template <int DQ>
__device__ __forceinline__ void deq_raw(uint32_t q, uint32_t& a0, uint32_t& a1, uint32_t& a2,
                                        uint32_t& a3) {
  if constexpr (DQ == 3) {
    a0 = ((q & 0x000F000Fu) * 0x1040u) & 0x81C081C0u;
    a2 = ((q & 0x00F000F0u) * 0x0104u) & 0x81C081C0u;
    const uint32_t qh = q >> 8;
    a1 = ((qh & 0x000F000Fu) * 0x1040u) & 0x81C081C0u;
    a3 = ((qh & 0x00F000F0u) * 0x0104u) & 0x81C081C0u;
    return;
  }
  if constexpr (DQ == 2) {
    a0 = ((q & 0x000F000Fu) * 0x1040u) & 0x81C081C0u;
    a2 = ((q & 0x00F000F0u) * 0x0104u) & 0x81C081C0u;
  } else {
    a0 = pl(q << 12);
    a2 = pl(q << 8);
  }
  a1 = pl(q << 4);
  a3 = pl(q);
}

constexpr int WARPS = 4;
constexpr uint32_t XPRE = 0x71007100u;  // bf16x2 (2^99, 2^99)
constexpr float EPI = 134217728.0f;       // 2^27 = 2^126 / 2^99
constexpr int SYNC_W2 = 0;               // w2 tile counters  [0, 128)
constexpr int SYNC_W13 = 128;            // w13 pair counters [128, 128 + blocks * pairs)

template <int CR, int TW>
struct Frags {
  uint32_t x[CR][2];
  uint2 s[CR / 2][TW];
};

template <int DQ, int R, int CR, int TW, int K, int N, bool W13, bool STATIC_SCHED = false, bool PAIRED_GU = false>
__device__ __forceinline__ void mxfp4_dec2_body(
    const __nv_bfloat16* __restrict__ A, int64_t a_stride,
    const int4* __restrict__ W, const uint8_t* __restrict__ S,
    const int32_t* __restrict__ sorted, const int32_t* __restrict__ eids,
    const int32_t* __restrict__ ntpp, const float* __restrict__ topk_w,
    int topk, int n_slots, int* __restrict__ ctr, int* __restrict__ ctr_other,
    float* __restrict__ part, __nv_bfloat16* __restrict__ out, int fuse,
    float limit, int sum_order, int* __restrict__ sync,
    __nv_bfloat16* __restrict__ aux, const void* __restrict__ topk_ids_raw,
    bool topk_i64, const int32_t* __restrict__ expert_map, int global_E,
    int local_E) {
  static_assert(CR % 2 == 0 && R % CR == 0, "chunks hold whole 32-k scale groups");
  static_assert(K % (16 * R) == 0 && N % (64 * TW) == 0, "shape");
  constexpr int CH = R / CR;
  constexpr int TG = N / 64 / TW;
  constexpr int KS = K / 16 / R;
  constexpr int SLOT = CR * TW * 32;
  constexpr int NH = N / 2;
  constexpr int HP = PAIRED_GU ? TG : (TG / 2);  // w13: gate/up tile pairs
  constexpr int W_USTRIDE = PAIRED_GU ? (NH >> 1) : 32;
  constexpr int S_USTRIDE = PAIRED_GU ? NH : 64;
  static_assert(!W13 || PAIRED_GU || (NH % (64 * TW) == 0), "w13 gate/up tiles must pair up");
  static_assert(!PAIRED_GU || (W13 && TW == 2 && (NH % 64 == 0)), "paired gate/up shape");
  extern __shared__ int4 smem_raw[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, c = lane & 3;
  int4* const ring0 = smem_raw + warp * (2 * SLOT) + lane;
  int4* const ring1 = ring0 + SLOT;
  if (blockIdx.x == 0 && threadIdx.x == 0) *ctr_other = 0;

  constexpr int krows = K >> 4;
  constexpr int wrow = N >> 1;
  const int nblk = ntpp[0] >> 3;
  if (nblk == 0) {
    if constexpr (!W13) {
      if (fuse) {
        const int64_t total_p2 = ((int64_t)(n_slots / topk) * N) >> 1;
        __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(aux);
        const __nv_bfloat162 z = __floats2bfloat162_rn(0.f, 0.f);
        for (int64_t i = (int64_t)blockIdx.x * (WARPS * 32) + threadIdx.x;
             i < total_p2; i += (int64_t)gridDim.x * (WARPS * 32)) {
          dst[i] = z;
        }
      }
    }
    return;
  }
  const int items = nblk * TG * KS;
  const int total_warps = gridDim.x * WARPS;
  int static_next = blockIdx.x * WARPS + warp;

  auto split = [&](int item, int& b, int& ks, int& t0) {
    t0 = PAIRED_GU ? (item % TG) : ((item % TG) * TW);
    const int rest = item / TG;
    ks = rest % KS;
    b = rest / KS;
  };

  int l_item = 0, l_ch = 0;
  const int4* l_w = W;
  const uint8_t* l_s = S;
  const uint32_t* l_x = reinterpret_cast<const uint32_t*>(A);
  auto grab = [&]() {
    if constexpr (STATIC_SCHED) {
      l_item = static_next;
      static_next += total_warps;
    } else {
      int v = 0;
      if (lane == 0) v = atomicAdd(ctr, 1);
      l_item = __shfl_sync(0xffffffffu, v, 0);
    }
    l_ch = 0;
    if (l_item < items) {
      int b, ks, t0;
      split(l_item, b, ks, t0);
      const int e0 = eids[b];
      const int e = e0 < 0 ? 0 : e0;
      const int r0 = ks * R;
      l_w = W + ((int64_t)e * krows + r0) * wrow + t0 * 32 + lane;
      l_s = S + ((int64_t)e * (K / 32) + (r0 >> 1)) * N + t0 * 64 + 8 * g;
      const int sid = sorted[b * 8 + g];
      const int arow = e0 >= 0 && sid < n_slots ? (W13 ? sid / topk : sid) : 0;
      l_x = reinterpret_cast<const uint32_t*>(A + (int64_t)arow * a_stride + r0 * 16 + 2 * c);
    }
  };
  auto load = [&](int4* dst, Frags<CR, TW>& f) {
    const int4* src = l_w + l_ch * (CR * wrow);
#pragma unroll
    for (int i = 0; i < CR; i++)
#pragma unroll
      for (int u = 0; u < TW; u++) cp_async16(dst + (i * TW + u) * 32, src + i * wrow + u * W_USTRIDE);
    cp_async_commit();
    const uint8_t* sp = l_s + (int64_t)(l_ch * (CR / 2)) * N;
#pragma unroll
    for (int gi = 0; gi < CR / 2; gi++)
#pragma unroll
      for (int u = 0; u < TW; u++)
        f.s[gi][u] = __ldg(reinterpret_cast<const uint2*>(sp + (int64_t)gi * N + u * S_USTRIDE));
    const uint32_t* ap = l_x + l_ch * CR * 8;
#pragma unroll
    for (int i = 0; i < CR; i++) {
      f.x[i][0] = __ldg(ap + i * 8);
      f.x[i][1] = __ldg(ap + i * 8 + 4);
    }
  };

  float acc[TW][4][4];
#pragma unroll
  for (int u = 0; u < TW; u++)
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int v = 0; v < 4; v++) acc[u][j][v] = 0.f;

  // ---- fused w13 tail: fixed-order split-K sum + clamp-silu-mul (== v1 act) ----
  auto act_pair = [&](int b, int pair) {
    constexpr int C4 = PAIRED_GU ? 16 : (16 * TW);  // float4 per slot row in one tile
    const int64_t row = (int64_t)n_slots * N;
    const bool ok = eids[b] >= 0;
    for (int task = lane; task < 8 * C4; task += 32) {
      const int r = task / C4, c4 = task - r * C4;
      const int slot = sorted[b * 8 + r];
      if (!ok || slot >= n_slots) continue;
      const int n = pair * (PAIRED_GU ? 64 : (64 * TW)) + 4 * c4;
      const float* p = part + (int64_t)slot * N + n;
      float4 gv[KS], uv[KS];
#pragma unroll
      for (int ks = 0; ks < KS; ks++) {
        gv[ks] = __ldcg(reinterpret_cast<const float4*>(p + ks * row));
        uv[ks] = __ldcg(reinterpret_cast<const float4*>(p + ks * row + NH));
      }
      float gg[4] = {0.f, 0.f, 0.f, 0.f}, uu[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int ks = 0; ks < KS; ks++) {
        gg[0] += gv[ks].x; gg[1] += gv[ks].y; gg[2] += gv[ks].z; gg[3] += gv[ks].w;
        uu[0] += uv[ks].x; uu[1] += uv[ks].y; uu[2] += uv[ks].z; uu[3] += uv[ks].w;
      }
      __nv_bfloat16 res[4];
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float gf = fminf(__bfloat162float(__float2bfloat16(gg[i])), limit);
        const float uf = fmaxf(fminf(__bfloat162float(__float2bfloat16(uu[i])), limit), -limit);
        const float sl = __bfloat162float(__float2bfloat16(gf / (1.0f + expf(-gf))));
        res[i] = __float2bfloat16(sl * uf);
      }
      *reinterpret_cast<uint2*>(aux + (int64_t)slot * NH + n) =
          *reinterpret_cast<const uint2*>(res);
    }
  };

  // ---- fused w2 tail: per-token sum over the topk rows of one column tile ----
  auto sum_tile = [&](int tg) {
    constexpr int P2 = 32 * TW;  // bf16 pairs per tile row
    const int M = n_slots / topk;
    int prev_m = -1;
    uint32_t own_mask = 0xffu;
    for (int task = lane; task < M * P2; task += 32) {
      const int m = task / P2, pp = task - m * P2;
      if (topk_ids_raw != nullptr && m != prev_m) {
        prev_m = m;
        own_mask = 0u;
#pragma unroll
        for (int k = 0; k < 8; k++) {
          if (k < topk) {
            const int64_t idx = (int64_t)m * topk + k;
            const int64_t eid = topk_i64
                ? __ldg(reinterpret_cast<const int64_t*>(topk_ids_raw) + idx)
                : static_cast<int64_t>(
                      __ldg(reinterpret_cast<const int32_t*>(topk_ids_raw) + idx));
            if (eid >= 0 && eid < global_E) {
              const int le = expert_map != nullptr ? __ldg(expert_map + eid) : (int)eid;
              if (le >= 0 && le < local_E) own_mask |= (1u << k);
            }
          }
        }
      }
      const int n = tg * 64 * TW + 2 * pp;
      const __nv_bfloat16* src = out + (int64_t)m * topk * N + n;
      float2 v[8];
#pragma unroll
      for (int k = 0; k < 8; k++) {
        if (k < topk && ((own_mask >> k) & 1u)) {
          const uint32_t raw = __ldcg(reinterpret_cast<const unsigned int*>(src + (int64_t)k * N));
          v[k] = __bfloat1622float2(u2b(raw));
        } else {
          v[k] = make_float2(0.f, 0.f);
        }
      }
      float rx, ry;
      if (sum_order == 1) {  // torch reduce: 4 accumulators, tail, sequential combine
        float ax[4] = {0.f, 0.f, 0.f, 0.f}, ay[4] = {0.f, 0.f, 0.f, 0.f};
        int i = 0;
#pragma unroll
        for (int blk = 0; blk < 2; blk++) {
          if (i + 3 < topk) {
#pragma unroll
            for (int t = 0; t < 4; t++) { ax[t] += v[blk * 4 + t].x; ay[t] += v[blk * 4 + t].y; }
            i += 4;
          }
        }
#pragma unroll
        for (int t = 0; t < 4; t++) {
          if (i + t < topk) {
            // i is 0 or 4 here (topk <= 8)
            const float2 vv = i == 0 ? v[t] : v[4 + t];
            ax[t] += vv.x; ay[t] += vv.y;
          }
        }
        rx = ax[0]; ry = ay[0];
#pragma unroll
        for (int t = 1; t < 4; t++) { rx = rx + ax[t]; ry = ry + ay[t]; }
      } else if (sum_order == 2) {  // bf16 accumulator, like moe_sum_kernel<bf16>
        rx = 0.f; ry = 0.f;
#pragma unroll
        for (int k = 0; k < 8; k++)
          if (k < topk) {
            rx = __bfloat162float(__float2bfloat16(rx + v[k].x));
            ry = __bfloat162float(__float2bfloat16(ry + v[k].y));
          }
      } else {  // fp32 sequential
        rx = 0.f; ry = 0.f;
#pragma unroll
        for (int k = 0; k < 8; k++)
          if (k < topk) { rx += v[k].x; ry += v[k].y; }
      }
      *reinterpret_cast<__nv_bfloat162*>(aux + (int64_t)m * N + n) =
          __floats2bfloat162_rn(rx, ry);
    }
  };

  // returns true in all lanes of the warp that arrived last (and resets the counter)
  auto arrive = [&](int* cp, int need) {
    asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
    __syncwarp();
    int last = 0;
    if (lane == 0) {
      uint32_t prev;
      asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;\n"
                   : "=r"(prev) : "l"(cp) : "memory");
      last = ((int)prev == need - 1);
      if (last) *cp = 0;
    }
    return __shfl_sync(0xffffffffu, last, 0) != 0;
  };

  auto epilogue = [&](int item) {
    int b, ks, t0;
    split(item, b, ks, t0);
    const bool ok = eids[b] >= 0;
    const int s0 = sorted[b * 8 + 2 * c];
    const int s1 = sorted[b * 8 + 2 * c + 1];
    const bool v0 = ok && s0 < n_slots, v1 = ok && s1 < n_slots;
    if constexpr (DQ != 0) {
#pragma unroll
      for (int u = 0; u < TW; u++)
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
          for (int v = 0; v < 4; v++) acc[u][j][v] *= EPI;
    }
    if constexpr (W13 && PAIRED_GU && KS == 1) {
      __nv_bfloat16* o0 = aux + (int64_t)s0 * NH + t0 * 64 + g;
      __nv_bfloat16* o1 = aux + (int64_t)s1 * NH + t0 * 64 + g;
      auto act = [&](float gv, float uv) {
        const float gf = fminf(__bfloat162float(__float2bfloat16(gv)), limit);
        const float uf = fmaxf(fminf(__bfloat162float(__float2bfloat16(uv)), limit), -limit);
        const float sl = __bfloat162float(__float2bfloat16(gf / (1.0f + expf(-gf))));
        return __float2bfloat16(sl * uf);
      };
#pragma unroll
      for (int j = 0; j < 4; j++)
#pragma unroll
        for (int h = 0; h < 2; h++) {
          if (v0) o0[16 * j + 8 * h] = act(acc[0][j][2 * h], acc[1][j][2 * h]);
          if (v1) o1[16 * j + 8 * h] = act(acc[0][j][2 * h + 1], acc[1][j][2 * h + 1]);
        }
    } else if constexpr (W13) {
      float* p0 = part + ((int64_t)ks * n_slots + s0) * N + t0 * 64 + g;
      float* p1 = part + ((int64_t)ks * n_slots + s1) * N + t0 * 64 + g;
#pragma unroll
      for (int u = 0; u < TW; u++)
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
          for (int h = 0; h < 2; h++) {
            if (v0) p0[S_USTRIDE * u + 16 * j + 8 * h] = acc[u][j][2 * h];
            if (v1) p1[S_USTRIDE * u + 16 * j + 8 * h] = acc[u][j][2 * h + 1];
          }
      if (fuse) {
        const int pair = PAIRED_GU ? t0 : ((t0 / TW) % HP);
        const int need = PAIRED_GU ? KS : (2 * KS);
        if (arrive(sync + SYNC_W13 + b * HP + pair, need)) act_pair(b, pair);
      }
    } else {
      __nv_bfloat16* o0 = out + (int64_t)s0 * N + t0 * 64 + g;
      __nv_bfloat16* o1 = out + (int64_t)s1 * N + t0 * 64 + g;
      if (topk_w != nullptr) {
        const float w0 = v0 ? __bfloat162float(__float2bfloat16(topk_w[s0])) : 0.f;
        const float w1 = v1 ? __bfloat162float(__float2bfloat16(topk_w[s1])) : 0.f;
#pragma unroll
        for (int u = 0; u < TW; u++)
#pragma unroll
          for (int j = 0; j < 4; j++)
#pragma unroll
            for (int h = 0; h < 2; h++) {
              if (v0)
                o0[64 * u + 16 * j + 8 * h] = __float2bfloat16(
                    __bfloat162float(__float2bfloat16(acc[u][j][2 * h])) * w0);
              if (v1)
                o1[64 * u + 16 * j + 8 * h] = __float2bfloat16(
                    __bfloat162float(__float2bfloat16(acc[u][j][2 * h + 1])) * w1);
            }
      } else {
#pragma unroll
        for (int u = 0; u < TW; u++)
#pragma unroll
          for (int j = 0; j < 4; j++)
#pragma unroll
            for (int h = 0; h < 2; h++) {
              if (v0) o0[64 * u + 16 * j + 8 * h] = __float2bfloat16(acc[u][j][2 * h]);
              if (v1) o1[64 * u + 16 * j + 8 * h] = __float2bfloat16(acc[u][j][2 * h + 1]);
            }
      }
      if (fuse) {
        const int tg = t0 / TW;
        if (arrive(sync + SYNC_W2 + tg, nblk * KS)) sum_tile(tg);
      }
    }
#pragma unroll
    for (int u = 0; u < TW; u++)
#pragma unroll
      for (int j = 0; j < 4; j++)
#pragma unroll
        for (int v = 0; v < 4; v++) acc[u][j][v] = 0.f;
  };

  Frags<CR, TW> cur, nxt;
  grab();
  int c_item = l_item, c_ch = 0;
  if (l_item < items) load(ring0, cur);
  int par = 0;
  while (c_item < items) {
    cp_async_wait0();
    if (++l_ch == CH) grab();
    const int4* cs = par ? ring1 : ring0;
    if (l_item < items) load(par ? ring0 : ring1, nxt);
    if constexpr (DQ == 0) {
      // v1 dequant (bitwise identical): v * 2^-126 times folded bf16 scale 2^(S-1).
#pragma unroll
      for (int gi = 0; gi < CR / 2; gi++) {
#pragma unroll
        for (int u = 0; u < TW; u++) {
          const uint32_t w0 = cur.s[gi][u].x, w1 = cur.s[gi][u].y;
          __nv_bfloat162 sc[4];
          sc[0] = u2b(((w0 & 0x00FF00FFu) + 0x007E007Eu) << 7);
          sc[1] = u2b((((w0 >> 8) & 0x00FF00FFu) + 0x007E007Eu) << 7);
          sc[2] = u2b(((w1 & 0x00FF00FFu) + 0x007E007Eu) << 7);
          sc[3] = u2b((((w1 >> 8) & 0x00FF00FFu) + 0x007E007Eu) << 7);
#pragma unroll
          for (int ii = 0; ii < 2; ii++) {
            const int i = gi * 2 + ii;
            const int4 wv = cs[(i * TW + u) * 32];
            const uint32_t* qv = reinterpret_cast<const uint32_t*>(&wv);
#pragma unroll
            for (int j = 0; j < 4; j++) {
              const uint32_t qj = qv[j];
              const __nv_bfloat162 sl = __low2bfloat162(sc[j]);
              const __nv_bfloat162 sh = __high2bfloat162(sc[j]);
              const uint32_t a0 = b2u(__hmul2(u2b(pl(qj << 12)), sl));
              const uint32_t a1 = b2u(__hmul2(u2b(pl(qj << 4)), sh));
              const uint32_t a2 = b2u(__hmul2(u2b(pl(qj << 8)), sl));
              const uint32_t a3 = b2u(__hmul2(u2b(pl(qj)), sh));
              mma_bf16(acc[u][j], a0, a1, a2, a3, cur.x[i][0], cur.x[i][1]);
            }
          }
        }
      }
    } else {
      // Raw nibbles into the tensor core, scale per 32-k group applied in fp32.
      uint32_t xb[CR][2];
#pragma unroll
      for (int i = 0; i < CR; i++) {
        xb[i][0] = b2u(__hmul2(u2b(cur.x[i][0]), u2b(XPRE)));
        xb[i][1] = b2u(__hmul2(u2b(cur.x[i][1]), u2b(XPRE)));
      }
#pragma unroll
      for (int gi = 0; gi < CR / 2; gi++) {
#pragma unroll
        for (int u = 0; u < TW; u++) {
          const uint32_t w0 = cur.s[gi][u].x, w1 = cur.s[gi][u].y;
          // fp32 2^(S-127): row g uses bytes 0/1, row g+8 bytes 2/3 (after [0,2,1,3]).
          float flo[4], fhi[4];
          flo[0] = __uint_as_float((w0 << 23) & 0x7F800000u);
          fhi[0] = __uint_as_float((w0 << 7) & 0x7F800000u);
          flo[1] = __uint_as_float((w0 << 15) & 0x7F800000u);
          fhi[1] = __uint_as_float((w0 >> 1) & 0x7F800000u);
          flo[2] = __uint_as_float((w1 << 23) & 0x7F800000u);
          fhi[2] = __uint_as_float((w1 << 7) & 0x7F800000u);
          flo[3] = __uint_as_float((w1 << 15) & 0x7F800000u);
          fhi[3] = __uint_as_float((w1 >> 1) & 0x7F800000u);
          const int i0 = gi * 2, i1 = gi * 2 + 1;
          const int4 wv0 = cs[(i0 * TW + u) * 32];
          const int4 wv1 = cs[(i1 * TW + u) * 32];
          const uint32_t* q0 = reinterpret_cast<const uint32_t*>(&wv0);
          const uint32_t* q1 = reinterpret_cast<const uint32_t*>(&wv1);
#pragma unroll
          for (int j = 0; j < 4; j++) {
            float t[4];
            uint32_t a0, a1, a2, a3;
            deq_raw<DQ>(q0[j], a0, a1, a2, a3);
            mma_bf16_z(t, a0, a1, a2, a3, xb[i0][0], xb[i0][1]);
            deq_raw<DQ>(q1[j], a0, a1, a2, a3);
            mma_bf16(t, a0, a1, a2, a3, xb[i1][0], xb[i1][1]);
            acc[u][j][0] = fmaf(t[0], flo[j], acc[u][j][0]);
            acc[u][j][1] = fmaf(t[1], flo[j], acc[u][j][1]);
            acc[u][j][2] = fmaf(t[2], fhi[j], acc[u][j][2]);
            acc[u][j][3] = fmaf(t[3], fhi[j], acc[u][j][3]);
          }
        }
      }
    }
    if (++c_ch == CH) {
      epilogue(c_item);
      c_ch = 0;
      c_item = l_item;
    }
    cur = nxt;
    par ^= 1;
  }
  cp_async_wait0();
}

template <int DQ, int R, int CR, int TW, int K, int N, bool W13, bool STATIC_SCHED = false, bool PAIRED_GU = false>
__global__ void __launch_bounds__(
    WARPS * 32,
    (CR * TW <= 2) ? 7 : ((CR * TW <= 4) ? 5 : ((CR * TW <= 8) ? (DQ == 0 ? 5 : 4) : 2)))
    mxfp4_dec2_gemm(const __nv_bfloat16* __restrict__ A, int64_t a_stride,
                    const int4* __restrict__ W, const uint8_t* __restrict__ S,
                    const int32_t* __restrict__ sorted, const int32_t* __restrict__ eids,
                    const int32_t* __restrict__ ntpp, const float* __restrict__ topk_w,
                    int topk, int n_slots, int* __restrict__ ctr, int* __restrict__ ctr_other,
                    float* __restrict__ part, __nv_bfloat16* __restrict__ out, int fuse,
                    float limit, int sum_order, int* __restrict__ sync,
                    __nv_bfloat16* __restrict__ aux, const void* __restrict__ topk_ids_raw,
                    bool topk_i64, const int32_t* __restrict__ expert_map, int global_E,
                    int local_E) {
  mxfp4_dec2_body<DQ, R, CR, TW, K, N, W13, STATIC_SCHED, PAIRED_GU>(
      A, a_stride, W, S, sorted, eids, ntpp, topk_w, topk, n_slots, ctr, ctr_other, part, out,
      fuse, limit, sum_order, sync, aux, topk_ids_raw, topk_i64, expert_map, global_E, local_E);
}

// 3-regime GPU-side dynamic nblk-aware Split-K with zero-atomic static warp scheduling for
// Pure TP4 NI=576 W13 small/medium M (100% CUDA-Graph safe):
//   nblk < 28       -> KS=5 (R=64): fills 1 wave of 2520 warps on 126 SMs (M=1..5)
//   28 <= nblk < 45 -> KS=4 (R=80): fills 1 wave without spilling (M=5..8)
//   nblk >= 45      -> KS=2 (R=160): halves partial traffic on diverse batches
template <int DQ, int CR, int TW, int K, int N, int T_KS5, int T_KS4>
__global__ void __launch_bounds__(WARPS * 32, (CR * TW <= 4) ? 5 : 4)
    mxfp4_dec2_gemm_dynks3(const __nv_bfloat16* __restrict__ A, int64_t a_stride,
                           const int4* __restrict__ W, const uint8_t* __restrict__ S,
                           const int32_t* __restrict__ sorted, const int32_t* __restrict__ eids,
                           const int32_t* __restrict__ ntpp, const float* __restrict__ topk_w,
                           int topk, int n_slots, int* __restrict__ ctr, int* __restrict__ ctr_other,
                           float* __restrict__ part, __nv_bfloat16* __restrict__ out, int fuse,
                           float limit, int sum_order, int* __restrict__ sync,
                           __nv_bfloat16* __restrict__ aux, const void* __restrict__ topk_ids_raw,
                           bool topk_i64, const int32_t* __restrict__ expert_map, int global_E,
                           int local_E) {
  const int nblk = ntpp[0] >> 3;
  if (nblk < T_KS5) {
    mxfp4_dec2_body<DQ, 64, CR, TW, K, N, true, true>(
        A, a_stride, W, S, sorted, eids, ntpp, topk_w, topk, n_slots, ctr, ctr_other, part, out,
        fuse, limit, sum_order, sync, aux, topk_ids_raw, topk_i64, expert_map, global_E, local_E);
  } else if (nblk < T_KS4) {
    mxfp4_dec2_body<DQ, 80, CR, TW, K, N, true, true>(
        A, a_stride, W, S, sorted, eids, ntpp, topk_w, topk, n_slots, ctr, ctr_other, part, out,
        fuse, limit, sum_order, sync, aux, topk_ids_raw, topk_i64, expert_map, global_E, local_E);
  } else {
    mxfp4_dec2_body<DQ, 160, CR, TW, K, N, true, true>(
        A, a_stride, W, S, sorted, eids, ntpp, topk_w, topk, n_slots, ctr, ctr_other, part, out,
        fuse, limit, sum_order, sync, aux, topk_ids_raw, topk_i64, expert_map, global_E, local_E);
  }
}

template <int DQ, int CR, int TW, int KK, int NN, int T_KS5, int T_KS4>
static int64_t launch_dynks3(at::Tensor const& a, at::Tensor const& w, at::Tensor const& s,
                             at::Tensor const& sorted, at::Tensor const& eids,
                             at::Tensor const& ntpp, at::Tensor const& topk_w, int64_t topk,
                             int64_t n_slots, int cap, bool fuse, double limit, int64_t sum_order,
                             at::Tensor& ctr, at::Tensor& sync, at::Tensor& out, at::Tensor& aux,
                             const void* topk_ids_raw, bool topk_i64, const int32_t* expert_map_ptr,
                             int64_t global_E) {
  TORCH_CHECK(fuse, "dynks3 w13 requires fuse=true");
  constexpr int T = WARPS * 32;
  constexpr int SMEM = WARPS * 2 * CR * TW * 32 * (int)sizeof(int4);
  constexpr int TG = NN / 64 / TW;
  auto kern = mxfp4_dec2_gemm_dynks3<DQ, CR, TW, KK, NN, T_KS5, T_KS4>;
  const int occ = device_launch_state([&] {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    int n = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kern, T, SMEM));
    return n;
  });
  const int64_t max_blk = std::min<int64_t>(sorted.numel() / 8, n_slots);
  TORCH_CHECK(out.scalar_type() == at::kFloat && out.numel() >= 5 * n_slots * NN,
              "w13 dynks3 partial buffer");
  TORCH_CHECK(aux.scalar_type() == at::kBFloat16 && aux.is_contiguous() &&
                  aux.numel() >= n_slots * (NN / 2) &&
                  sync.numel() >= SYNC_W13 + max_blk * (TG / 2),
              "fused act: h [n_slots, N/2] bf16 and sync counters");
  const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  const int64_t max_items = max_blk * 5 * TG;
  const int64_t grid = std::min<int64_t>(
      (max_items + WARPS - 1) / WARPS,
      (int64_t)sms * (cap > 0 ? std::min(cap, occ) : occ));
  if (grid > 0)
    kern<<<grid, T, SMEM, at::cuda::getCurrentCUDAStream()>>>(
        (const __nv_bfloat16*)a.data_ptr(), a.stride(0), (const int4*)w.data_ptr(),
        (const uint8_t*)s.data_ptr(), sorted.data_ptr<int32_t>(), eids.data_ptr<int32_t>(),
        ntpp.data_ptr<int32_t>(), topk_w.numel() > 0 ? topk_w.data_ptr<float>() : nullptr,
        (int)topk, (int)n_slots, ctr.data_ptr<int32_t>(), ctr.data_ptr<int32_t>() + 1,
        out.data_ptr<float>(), nullptr, 1, (float)limit, (int)sum_order,
        sync.data_ptr<int32_t>(), (__nv_bfloat16*)aux.data_ptr(), topk_ids_raw, topk_i64,
        expert_map_ptr, (int)global_E, (int)w.size(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return 5;
}

// GPU-side dynamic nblk-aware Split-K for Pure TP4 NI=576 W13 (100% CUDA-Graph safe):
// selects KS=4 (R=80) when active expert blocks nblk < NBLK_THRESH to avoid wave-quantization
// and SM starvation on correlated batches (e.g. counting), and KS=2 (R=160) when nblk >= NBLK_THRESH
// to halve partial-sum memory traffic and sync contention on diverse high-batch workloads.
template <int DQ, int CR, int TW, int K, int N, int NBLK_THRESH>
__global__ void __launch_bounds__(WARPS * 32, (CR * TW <= 4) ? 5 : 4)
    mxfp4_dec2_gemm_dynks(const __nv_bfloat16* __restrict__ A, int64_t a_stride,
                          const int4* __restrict__ W, const uint8_t* __restrict__ S,
                          const int32_t* __restrict__ sorted, const int32_t* __restrict__ eids,
                          const int32_t* __restrict__ ntpp, const float* __restrict__ topk_w,
                          int topk, int n_slots, int* __restrict__ ctr, int* __restrict__ ctr_other,
                          float* __restrict__ part, __nv_bfloat16* __restrict__ out, int fuse,
                          float limit, int sum_order, int* __restrict__ sync,
                          __nv_bfloat16* __restrict__ aux, const void* __restrict__ topk_ids_raw,
                          bool topk_i64, const int32_t* __restrict__ expert_map, int global_E,
                          int local_E) {
  if ((ntpp[0] >> 3) < NBLK_THRESH) {
    mxfp4_dec2_body<DQ, 80, CR, TW, K, N, true>(
        A, a_stride, W, S, sorted, eids, ntpp, topk_w, topk, n_slots, ctr, ctr_other, part, out,
        fuse, limit, sum_order, sync, aux, topk_ids_raw, topk_i64, expert_map, global_E, local_E);
  } else {
    mxfp4_dec2_body<DQ, 160, CR, TW, K, N, true>(
        A, a_stride, W, S, sorted, eids, ntpp, topk_w, topk, n_slots, ctr, ctr_other, part, out,
        fuse, limit, sum_order, sync, aux, topk_ids_raw, topk_i64, expert_map, global_E, local_E);
  }
}

template <int DQ, int CR, int TW, int KK, int NN, int NBLK_THRESH>
static int64_t launch_dynks(at::Tensor const& a, at::Tensor const& w, at::Tensor const& s,
                            at::Tensor const& sorted, at::Tensor const& eids,
                            at::Tensor const& ntpp, at::Tensor const& topk_w, int64_t topk,
                            int64_t n_slots, int cap, bool fuse, double limit, int64_t sum_order,
                            at::Tensor& ctr, at::Tensor& sync, at::Tensor& out, at::Tensor& aux,
                            const void* topk_ids_raw, bool topk_i64, const int32_t* expert_map_ptr,
                            int64_t global_E) {
  TORCH_CHECK(fuse, "dynks w13 requires fuse=true");
  constexpr int T = WARPS * 32;
  constexpr int SMEM = WARPS * 2 * CR * TW * 32 * (int)sizeof(int4);
  constexpr int TG = NN / 64 / TW;
  auto kern = mxfp4_dec2_gemm_dynks<DQ, CR, TW, KK, NN, NBLK_THRESH>;
  const int occ = device_launch_state([&] {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    int n = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kern, T, SMEM));
    return n;
  });
  const int64_t max_blk = std::min<int64_t>(sorted.numel() / 8, n_slots);
  TORCH_CHECK(out.scalar_type() == at::kFloat && out.numel() >= 4 * n_slots * NN,
              "w13 dynks partial buffer");
  TORCH_CHECK(aux.scalar_type() == at::kBFloat16 && aux.is_contiguous() &&
                  aux.numel() >= n_slots * (NN / 2) &&
                  sync.numel() >= SYNC_W13 + max_blk * (TG / 2),
              "fused act: h [n_slots, N/2] bf16 and sync counters");
  const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  const int64_t max_items = max_blk * 4 * TG;
  const int64_t grid = std::min<int64_t>(
      (max_items + WARPS - 1) / WARPS,
      (int64_t)sms * (cap > 0 ? std::min(cap, occ) : occ));
  if (grid > 0)
    kern<<<grid, T, SMEM, at::cuda::getCurrentCUDAStream()>>>(
        (const __nv_bfloat16*)a.data_ptr(), a.stride(0), (const int4*)w.data_ptr(),
        (const uint8_t*)s.data_ptr(), sorted.data_ptr<int32_t>(), eids.data_ptr<int32_t>(),
        ntpp.data_ptr<int32_t>(), topk_w.numel() > 0 ? topk_w.data_ptr<float>() : nullptr,
        (int)topk, (int)n_slots, ctr.data_ptr<int32_t>(), ctr.data_ptr<int32_t>() + 1,
        out.data_ptr<float>(), nullptr, 1, (float)limit, (int)sum_order,
        sync.data_ptr<int32_t>(), (__nv_bfloat16*)aux.data_ptr(), topk_ids_raw, topk_i64,
        expert_map_ptr, (int)global_E, (int)w.size(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return 4;
}

// 3-regime GPU-side dynamic nblk-aware Split-K + PAIRED_GU KS=1 for Pure TP4 NI=576 W13 high-M:
//   nblk >= T_PGU       -> PAIRED_GU KS=1 (R=320, CR=4, TW=2, static, 0 partials, 0 sync atomics!)
//   T_KS2 <= nblk < PGU -> KS=2 (R=160, CR=4, TW=1, static)
//   nblk < T_KS2        -> KS=4 (R=80, CR=4, TW=1, static)
template <int DQ, int K, int N, int T_KS2, int T_PGU>
__global__ void __launch_bounds__(WARPS * 32, 4)
    mxfp4_dec2_gemm_dynks_pgu(const __nv_bfloat16* __restrict__ A, int64_t a_stride,
                              const int4* __restrict__ W, const uint8_t* __restrict__ S,
                              const int32_t* __restrict__ sorted, const int32_t* __restrict__ eids,
                              const int32_t* __restrict__ ntpp, const float* __restrict__ topk_w,
                              int topk, int n_slots, int* __restrict__ ctr,
                              int* __restrict__ ctr_other, float* __restrict__ part,
                              __nv_bfloat16* __restrict__ out, int fuse, float limit,
                              int sum_order, int* __restrict__ sync,
                              __nv_bfloat16* __restrict__ aux, const void* __restrict__ topk_ids_raw,
                              bool topk_i64, const int32_t* __restrict__ expert_map, int global_E,
                              int local_E) {
  const int nblk = ntpp[0] >> 3;
  if (nblk >= T_PGU) {
    mxfp4_dec2_body<DQ, 320, 4, 2, K, N, true, true, true>(
        A, a_stride, W, S, sorted, eids, ntpp, topk_w, topk, n_slots, ctr, ctr_other, part, out,
        fuse, limit, sum_order, sync, aux, topk_ids_raw, topk_i64, expert_map, global_E, local_E);
  } else if (nblk >= T_KS2) {
    mxfp4_dec2_body<DQ, 160, 4, 1, K, N, true, true, false>(
        A, a_stride, W, S, sorted, eids, ntpp, topk_w, topk, n_slots, ctr, ctr_other, part, out,
        fuse, limit, sum_order, sync, aux, topk_ids_raw, topk_i64, expert_map, global_E, local_E);
  } else {
    mxfp4_dec2_body<DQ, 80, 4, 1, K, N, true, true, false>(
        A, a_stride, W, S, sorted, eids, ntpp, topk_w, topk, n_slots, ctr, ctr_other, part, out,
        fuse, limit, sum_order, sync, aux, topk_ids_raw, topk_i64, expert_map, global_E, local_E);
  }
}

template <int DQ, int KK, int NN, int T_KS2, int T_PGU>
static int64_t launch_dynks_pgu(at::Tensor const& a, at::Tensor const& w, at::Tensor const& s,
                                at::Tensor const& sorted, at::Tensor const& eids,
                                at::Tensor const& ntpp, at::Tensor const& topk_w, int64_t topk,
                                int64_t n_slots, int cap, bool fuse, double limit,
                                int64_t sum_order, at::Tensor& ctr, at::Tensor& sync,
                                at::Tensor& out, at::Tensor& aux, const void* topk_ids_raw,
                                bool topk_i64, const int32_t* expert_map_ptr, int64_t global_E) {
  TORCH_CHECK(fuse, "dynks_pgu w13 requires fuse=true");
  constexpr int T = WARPS * 32;
  constexpr int SMEM = WARPS * 2 * 4 * 2 * 32 * (int)sizeof(int4);  // CR=4, TW=2 (32 KB)
  constexpr int TG = NN / 64;  // 18 tiles (TW=1) -> 9 pairs
  auto kern = mxfp4_dec2_gemm_dynks_pgu<DQ, KK, NN, T_KS2, T_PGU>;
  const int occ = device_launch_state([&] {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    int n = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kern, T, SMEM));
    return n;
  });
  const int64_t max_blk = std::min<int64_t>(sorted.numel() / 8, n_slots);
  TORCH_CHECK(out.scalar_type() == at::kFloat && out.numel() >= 4 * n_slots * NN,
              "w13 dynks_pgu partial buffer");
  TORCH_CHECK(aux.scalar_type() == at::kBFloat16 && aux.is_contiguous() &&
                  aux.numel() >= n_slots * (NN / 2) &&
                  sync.numel() >= SYNC_W13 + max_blk * (TG / 2),
              "fused act: h [n_slots, N/2] bf16 and sync counters");
  const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  const int64_t max_items = max_blk * 4 * TG;
  const int64_t grid = std::min<int64_t>(
      (max_items + WARPS - 1) / WARPS,
      (int64_t)sms * (cap > 0 ? std::min(cap, occ) : occ));
  if (grid > 0)
    kern<<<grid, T, SMEM, at::cuda::getCurrentCUDAStream()>>>(
        (const __nv_bfloat16*)a.data_ptr(), a.stride(0), (const int4*)w.data_ptr(),
        (const uint8_t*)s.data_ptr(), sorted.data_ptr<int32_t>(), eids.data_ptr<int32_t>(),
        ntpp.data_ptr<int32_t>(), topk_w.numel() > 0 ? topk_w.data_ptr<float>() : nullptr,
        (int)topk, (int)n_slots, ctr.data_ptr<int32_t>(), ctr.data_ptr<int32_t>() + 1,
        out.data_ptr<float>(), nullptr, 1, (float)limit, (int)sum_order,
        sync.data_ptr<int32_t>(), (__nv_bfloat16*)aux.data_ptr(), topk_ids_raw, topk_i64,
        expert_map_ptr, (int)global_E, (int)w.size(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return 4;
}

template <int DQ, int R, int CR, int TW, int KK, int NN, bool W13, bool STATIC_SCHED = false, bool PAIRED_GU = false>
static int64_t launch(at::Tensor const& a, at::Tensor const& w, at::Tensor const& s,
                      at::Tensor const& sorted, at::Tensor const& eids, at::Tensor const& ntpp,
                      at::Tensor const& topk_w, int64_t topk, int64_t n_slots, int cap,
                      bool fuse, double limit, int64_t sum_order, at::Tensor& ctr,
                      at::Tensor& sync, at::Tensor& out, at::Tensor& aux,
                      const void* topk_ids_raw, bool topk_i64, const int32_t* expert_map_ptr,
                      int64_t global_E) {
  constexpr int T = WARPS * 32;
  constexpr int SMEM = WARPS * 2 * CR * TW * 32 * (int)sizeof(int4);
  constexpr int KS = KK / 16 / R;
  constexpr int TG = NN / 64 / TW;
  auto kern = mxfp4_dec2_gemm<DQ, R, CR, TW, KK, NN, W13, STATIC_SCHED, PAIRED_GU>;
  const int occ = device_launch_state([&] {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    int n = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kern, T, SMEM));
    return n;
  });
  const int64_t max_blk = std::min<int64_t>(sorted.numel() / 8, n_slots);
  if (W13) {
    if constexpr (!(PAIRED_GU && KS == 1)) {
      TORCH_CHECK(out.scalar_type() == at::kFloat && out.numel() >= KS * n_slots * NN,
                  "w13 partial buffer");
    }
    if (fuse)
      TORCH_CHECK(aux.scalar_type() == at::kBFloat16 && aux.is_contiguous() &&
                      aux.numel() >= n_slots * (NN / 2) &&
                      sync.numel() >= SYNC_W13 + max_blk * (PAIRED_GU ? TG : (TG / 2)),
                  "fused act: h [n_slots, N/2] bf16 and sync counters");
  } else {
    TORCH_CHECK(KS == 1 && out.scalar_type() == at::kBFloat16 && out.numel() >= n_slots * NN,
                "w2 output");
    if (fuse)
      TORCH_CHECK(aux.scalar_type() == at::kBFloat16 && aux.is_contiguous() && topk <= 8 &&
                      n_slots % topk == 0 && aux.numel() >= (n_slots / topk) * NN &&
                      TG <= SYNC_W13 - SYNC_W2 && sync.numel() >= SYNC_W13,
                  "fused sum: y [M, N] bf16, topk <= 8, sync counters");
  }
  const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  const int64_t max_items = max_blk * KS * TG;
  const int64_t grid = std::min<int64_t>(
      (max_items + WARPS - 1) / WARPS,
      (int64_t)sms * (cap > 0 ? std::min(cap, occ) : occ));
  if (grid > 0)
    kern<<<grid, T, SMEM, at::cuda::getCurrentCUDAStream()>>>(
        (const __nv_bfloat16*)a.data_ptr(), a.stride(0), (const int4*)w.data_ptr(),
        (const uint8_t*)s.data_ptr(), sorted.data_ptr<int32_t>(), eids.data_ptr<int32_t>(),
        ntpp.data_ptr<int32_t>(), topk_w.numel() > 0 ? topk_w.data_ptr<float>() : nullptr,
        (int)topk, (int)n_slots,
        ctr.data_ptr<int32_t>() + (W13 ? 0 : 1), ctr.data_ptr<int32_t>() + (W13 ? 1 : 0),
        W13 ? out.data_ptr<float>() : nullptr,
        W13 ? nullptr : (__nv_bfloat16*)out.data_ptr(), fuse ? 1 : 0, (float)limit,
        (int)sum_order, fuse ? sync.data_ptr<int32_t>() : nullptr,
        fuse ? (__nv_bfloat16*)aux.data_ptr() : nullptr, topk_ids_raw, topk_i64,
        expert_map_ptr, (int)global_E, (int)w.size(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return KS;
}

// ---------------- deterministic MoE align (== fast_det_align / torch det path) -------------
template <typename IdT>
__global__ void __launch_bounds__(1024)
    det_align_kernel(const IdT* __restrict__ ids, const int32_t* __restrict__ emap, int S,
                     int global_E, int local_E, int BS, int32_t* __restrict__ sorted, int cap,
                     int32_t* __restrict__ eids, int nb, int32_t* __restrict__ ntpp) {
  __shared__ int cnt[1024];
  __shared__ int sblk[1024];
  __shared__ int sid[1024];
  __shared__ int wsum[32];
  const int tid = threadIdx.x;
  cnt[tid] = 0;
  for (int i = tid; i < S; i += blockDim.x) {
    const int64_t raw_e = (int64_t)ids[i];
    int e = -1;
    if (raw_e >= 0 && raw_e < global_E) {
      e = emap != nullptr ? emap[raw_e] : (int)raw_e;
    }
    sid[i] = (e >= 0 && e < local_E) ? e : -1;
  }
  __syncthreads();
  for (int i = tid; i < S; i += blockDim.x)
    if (sid[i] >= 0) atomicAdd(&cnt[sid[i]], 1);
  __syncthreads();
  const int myblk = tid < local_E ? (cnt[tid] + BS - 1) / BS : 0;
  // exclusive block-wide scan of myblk
  const int lane = tid & 31, wid = tid >> 5;
  int inc = myblk;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int t = __shfl_up_sync(0xffffffffu, inc, o);
    if (lane >= o) inc += t;
  }
  if (lane == 31) wsum[wid] = inc;
  __syncthreads();
  if (wid == 0) {
    int v = wsum[lane];
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
      const int t = __shfl_up_sync(0xffffffffu, v, o);
      if (lane >= o) v += t;
    }
    wsum[lane] = v;  // inclusive
  }
  __syncthreads();
  const int excl = inc - myblk + (wid > 0 ? wsum[wid - 1] : 0);
  sblk[tid] = excl;
  const int total_blk = wsum[31];
  const int total = total_blk * BS;
  for (int p = tid; p < cap; p += blockDim.x) sorted[p] = S;
  for (int b = tid; b < nb; b += blockDim.x)
    if (b * BS >= total) eids[b] = -1;
  __syncthreads();
  for (int i = tid; i < S; i += blockDim.x) {
    const int e = sid[i];
    if (e < 0) continue;
    int rank = 0;
    for (int j = 0; j < i; j++) rank += sid[j] == e;
    const int pos = sblk[e] * BS + rank;
    if (pos < cap) sorted[pos] = i;
  }
  if (tid < local_E)
    for (int k = 0; k < myblk; k++)
      if (excl + k < nb) eids[excl + k] = tid;
  if (tid == 0) *ntpp = total;
}



}  // namespace dsv4_mxfp4_v2

using namespace dsv4_mxfp4_v2;

// w13: part [KS, n_slots, N] fp32 (+ fused: aux = h [n_slots, N/2]) -> returns KS.
// w2 : out [n_slots, N] bf16 (+ fused: aux = y [n_slots/topk, N]) -> returns 1.
// cfg & 15: (CR, TW) variant as v1; cfg >> 4: CTA-per-SM cap.  dq: 0 / 1 / 2.
int64_t dsv4_mxfp4_gemm2_ep(at::Tensor const& a, at::Tensor const& w, at::Tensor const& s,
                            at::Tensor const& sorted, at::Tensor const& eids,
                            at::Tensor const& ntpp, at::Tensor const& topk_w, int64_t topk,
                            int64_t n_slots, int64_t K, int64_t N, bool w13, int64_t cfg,
                            int64_t dq, bool fuse, double limit, int64_t sum_order,
                            at::Tensor& ctr, at::Tensor& sync, at::Tensor& out, at::Tensor& aux,
                            c10::optional<at::Tensor> const& topk_ids,
                            c10::optional<at::Tensor> const& expert_map, int64_t global_E) {
  TORCH_CHECK(a.scalar_type() == at::kBFloat16 && a.stride(1) == 1 && a.stride(0) % 2 == 0,
              "a: bf16, unit inner stride, even row stride");
  TORCH_CHECK(w.is_contiguous() && s.is_contiguous() && s.element_size() == 1,
              "weights contiguous, e8m0 byte scales");
  TORCH_CHECK(topk_w.scalar_type() == at::kFloat && sorted.scalar_type() == at::kInt &&
                  eids.scalar_type() == at::kInt && ntpp.scalar_type() == at::kInt,
              "routing dtypes");
  TORCH_CHECK(ctr.scalar_type() == at::kInt && ctr.numel() >= 2 && ctr.is_contiguous(),
              "ctr: 2 int32 work counters");
  TORCH_CHECK(!fuse || (sync.scalar_type() == at::kInt && sync.is_contiguous()),
              "sync: int32 counters (zeroed once)");
  TORCH_CHECK(sum_order >= 0 && sum_order <= 2, "sum_order 0..2");

  const void* topk_ids_raw = nullptr;
  bool topk_i64 = false;
  const int32_t* expert_map_ptr = nullptr;
  const bool has_tids = topk_ids.has_value() && topk_ids->defined();
  const bool has_emap = expert_map.has_value() && expert_map->defined();
  if (has_emap) {
    TORCH_CHECK(has_tids, "gemm_ep: topk_ids required when expert_map is provided");
    TORCH_CHECK(expert_map->is_cuda() && expert_map->is_contiguous() &&
                    expert_map->scalar_type() == at::kInt && global_E > 0 &&
                    expert_map->numel() >= global_E,
                "expert_map: contiguous CUDA int32 with >= global_E elements");
    expert_map_ptr = expert_map->data_ptr<int32_t>();
  }
  if (has_tids) {
    TORCH_CHECK(topk_ids->is_cuda() && topk_ids->is_contiguous() &&
                    (topk_ids->scalar_type() == at::kInt ||
                     topk_ids->scalar_type() == at::kLong) &&
                    topk_ids->numel() >= n_slots && global_E > 0,
                "topk_ids: contiguous CUDA int32/int64 with >= n_slots elements and global_E > 0");
    topk_ids_raw = topk_ids->data_ptr();
    topk_i64 = topk_ids->scalar_type() == at::kLong;
  }

  const at::cuda::OptionalCUDAGuard guard(a.device());
  const int cap = (int)(cfg >> 4);
#define DSV4_CASE2(WW, KK, NN, R, CFG, CR, TW)                                                \
  if (w13 == WW && K == KK && N == NN && (cfg & 15) == CFG) {                                 \
    if (dq == 0)                                                                              \
      return launch<0, R, CR, TW, KK, NN, WW>(a, w, s, sorted, eids, ntpp, topk_w, topk,      \
                                              n_slots, cap, fuse, limit, sum_order, ctr,     \
                                              sync, out, aux, topk_ids_raw, topk_i64,         \
                                              expert_map_ptr, global_E);                      \
    if (dq == 1)                                                                              \
      return launch<1, R, CR, TW, KK, NN, WW>(a, w, s, sorted, eids, ntpp, topk_w, topk,      \
                                              n_slots, cap, fuse, limit, sum_order, ctr,     \
                                              sync, out, aux, topk_ids_raw, topk_i64,         \
                                              expert_map_ptr, global_E);                      \
    if (dq == 2)                                                                              \
      return launch<2, R, CR, TW, KK, NN, WW>(a, w, s, sorted, eids, ntpp, topk_w, topk,      \
                                              n_slots, cap, fuse, limit, sum_order, ctr,     \
                                              sync, out, aux, topk_ids_raw, topk_i64,         \
                                              expert_map_ptr, global_E);                      \
    if (dq == 3)                                                                              \
      return launch<3, R, CR, TW, KK, NN, WW>(a, w, s, sorted, eids, ntpp, topk_w, topk,      \
                                              n_slots, cap, fuse, limit, sum_order, ctr,     \
                                              sync, out, aux, topk_ids_raw, topk_i64,         \
                                              expert_map_ptr, global_E);                      \
  }
  DSV4_CASE2(true, 5120, 4608, 80, 0, 4, 1)
  DSV4_CASE2(true, 5120, 4608, 80, 1, 4, 2)
  DSV4_CASE2(true, 5120, 4608, 80, 2, 8, 1)
  DSV4_CASE2(true, 5120, 4608, 80, 3, 2, 1)
  DSV4_CASE2(true, 5120, 4608, 80, 4, 16, 1)
  DSV4_CASE2(true, 5120, 4608, 80, 5, 8, 2)
  // DeepSeek-V4.1-Flash EP NI=2304 high-throughput / low-latency static & PAIRED_GU configs:
  //   c10: KS=2 static (CR=4, TW=1, occ=5)
  //   c11: dynks3 static (nblk<8?KS5:nblk<16?KS4:KS2)
  //   c12: KS=8 static (R=40, CR=4, TW=1, occ=5) for tiny c=1 batches (nblk=2..6)
  //   c13: PAIRED_GU KS=1 (R=320, CR=4, TW=2, 0 FP32 partials, 0 sync atomics)
  //   c14: PAIRED_GU KS=1 (R=320, CR=2, TW=2, occ=5, 0 FP32 partials)
  //   c15: dynks_pgu (nblk>=32?PGU_KS1:nblk>=16?KS2:KS4)
  // Wave 56: cfg=8/9 DYNAMIC PAIRED_GU KS=1 (CR=2 occ=5 / CR=4 occ=4, TW=2, STATIC_SCHED=false,
  // 0 partials, 0 sync atomics — straggler-proof under concurrent Marlin at M=192 thresh=8!)
  if (w13 == true && K == 5120 && N == 4608 && (cfg & 15) == 8) {
    if (dq == 0)
      return launch<0, 320, 2, 2, 5120, 4608, true, false, true>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
    if (dq == 3)
      return launch<3, 320, 2, 2, 5120, 4608, true, false, true>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
  }
  if (w13 == true && K == 5120 && N == 4608 && (cfg & 15) == 9) {
    if (dq == 0)
      return launch<0, 320, 4, 2, 5120, 4608, true, false, true>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
    if (dq == 3)
      return launch<3, 320, 4, 2, 5120, 4608, true, false, true>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
  }
  if (w13 == true && K == 5120 && N == 4608 && (cfg & 15) == 10) {
    if (dq == 0)
      return launch<0, 160, 4, 1, 5120, 4608, true, true, false>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
    if (dq == 3)
      return launch<3, 160, 4, 1, 5120, 4608, true, true, false>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
  }
  if (w13 == true && K == 5120 && N == 4608 && (cfg & 15) == 11) {
    if (dq == 0)
      return launch_dynks3<0, 4, 1, 5120, 4608, 8, 16>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
    if (dq == 3)
      return launch_dynks3<3, 4, 1, 5120, 4608, 8, 16>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
  }
  if (w13 == true && K == 5120 && N == 4608 && (cfg & 15) == 12) {
    if (dq == 0)
      return launch<0, 40, 4, 1, 5120, 4608, true, true, false>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
    if (dq == 3)
      return launch<3, 40, 4, 1, 5120, 4608, true, true, false>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
  }
  if (w13 == true && K == 5120 && N == 4608 && (cfg & 15) == 13) {
    if (dq == 0)
      return launch<0, 320, 4, 2, 5120, 4608, true, true, true>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
    if (dq == 3)
      return launch<3, 320, 4, 2, 5120, 4608, true, true, true>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
  }
  if (w13 == true && K == 5120 && N == 4608 && (cfg & 15) == 14) {
    if (dq == 0)
      return launch<0, 320, 2, 2, 5120, 4608, true, true, true>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
    if (dq == 3)
      return launch<3, 320, 2, 2, 5120, 4608, true, true, true>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
  }
  if (w13 == true && K == 5120 && N == 4608 && (cfg & 15) == 15) {
    if (dq == 0)
      return launch_dynks_pgu<0, 5120, 4608, 16, 32>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
    if (dq == 3)
      return launch_dynks_pgu<3, 5120, 4608, 16, 32>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
  }
  DSV4_CASE2(false, 2304, 5120, 144, 0, 4, 1)
  DSV4_CASE2(false, 2304, 5120, 144, 1, 4, 2)
  DSV4_CASE2(false, 2304, 5120, 144, 2, 8, 1)
  DSV4_CASE2(false, 2304, 5120, 144, 3, 2, 1)
  DSV4_CASE2(false, 2304, 5120, 144, 4, 16, 1)
  DSV4_CASE2(false, 2304, 5120, 144, 5, 8, 2)
  // Wave 56: cfg=9 DYNAMIC W2 (R=144, CR=6, TW=1, STATIC_SCHED=false — straggler-proof under concurrent Marlin!)
  if (w13 == false && K == 2304 && N == 5120 && (cfg & 15) == 9) {
    if (dq == 0)
      return launch<0, 144, 6, 1, 2304, 5120, false, false, false>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
    if (dq == 3)
      return launch<3, 144, 6, 1, 2304, 5120, false, false, false>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
  }
  if (w13 == false && K == 2304 && N == 5120 && (cfg & 15) == 11) {
    if (dq == 0)
      return launch<0, 144, 4, 2, 2304, 5120, false, true, false>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
    if (dq == 3)
      return launch<3, 144, 4, 2, 2304, 5120, false, true, false>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
  }
  if (w13 == false && K == 2304 && N == 5120 && (cfg & 15) == 12) {
    if (dq == 0)
      return launch<0, 144, 4, 1, 2304, 5120, false, true, false>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
    if (dq == 3)
      return launch<3, 144, 4, 1, 2304, 5120, false, true, false>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
  }
  if (w13 == false && K == 2304 && N == 5120 && (cfg & 15) == 13) {
    if (dq == 0)
      return launch<0, 144, 6, 1, 2304, 5120, false, true, false>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
    if (dq == 3)
      return launch<3, 144, 6, 1, 2304, 5120, false, true, false>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
  }
  // DeepSeek-V4.1-Flash TP=2 experts: hidden 5120, intermediate 1152 (2304/2)
  DSV4_CASE2(true, 5120, 2304, 80, 0, 4, 1)
  DSV4_CASE2(true, 5120, 2304, 80, 1, 4, 2)
  DSV4_CASE2(true, 5120, 2304, 80, 2, 8, 1)
  DSV4_CASE2(true, 5120, 2304, 80, 3, 2, 1)
  DSV4_CASE2(true, 5120, 2304, 80, 4, 16, 1)
  DSV4_CASE2(true, 5120, 2304, 80, 5, 8, 2)
  if (w13 == true && K == 5120 && N == 2304 && (cfg & 15) == 11) {
    if (dq == 0)
      return launch_dynks3<0, 4, 1, 5120, 2304, 14, 24>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
    if (dq == 3)
      return launch_dynks3<3, 4, 1, 5120, 2304, 14, 24>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
  }
  if (w13 == true && K == 5120 && N == 2304 && (cfg & 15) == 13) {
    if (dq == 0)
      return launch<0, 320, 4, 2, 5120, 2304, true, true, true>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
    if (dq == 3)
      return launch<3, 320, 4, 2, 5120, 2304, true, true, true>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
  }
  if (w13 == true && K == 5120 && N == 2304 && (cfg & 15) == 14) {
    if (dq == 0)
      return launch<0, 320, 2, 2, 5120, 2304, true, true, true>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
    if (dq == 3)
      return launch<3, 320, 2, 2, 5120, 2304, true, true, true>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
  }
  DSV4_CASE2(false, 1152, 5120, 72, 0, 4, 1)
  DSV4_CASE2(false, 1152, 5120, 72, 1, 4, 2)
  DSV4_CASE2(false, 1152, 5120, 72, 2, 8, 1)
  DSV4_CASE2(false, 1152, 5120, 72, 3, 2, 1)
  DSV4_CASE2(false, 1152, 5120, 72, 4, 12, 1)
  DSV4_CASE2(false, 1152, 5120, 72, 5, 8, 2)
  if (w13 == false && K == 1152 && N == 5120 && (cfg & 15) == 11) {
    if (dq == 0)
      return launch<0, 72, 4, 2, 1152, 5120, false, true, false>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
    if (dq == 3)
      return launch<3, 72, 4, 2, 1152, 5120, false, true, false>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
  }
  if (w13 == false && K == 1152 && N == 5120 && (cfg & 15) == 12) {
    if (dq == 0)
      return launch<0, 72, 4, 1, 1152, 5120, false, true, false>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
    if (dq == 3)
      return launch<3, 72, 4, 1, 1152, 5120, false, true, false>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
  }
  if (w13 == false && K == 1152 && N == 5120 && (cfg & 15) == 13) {
    if (dq == 0)
      return launch<0, 72, 6, 1, 1152, 5120, false, true, false>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
    if (dq == 3)
      return launch<3, 72, 6, 1, 1152, 5120, false, true, false>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
  }
  // DeepSeek-V4.1-Flash pure TP=4 experts: hidden 5120, intermediate 576 (2304/4)
  // W13: KS=4 (R=80: c0/c2/c3/c4) + KS=2 (R=160: c1 CR=4 occ=5) + dynks (c10: nblk<130?KS4:KS2)
  DSV4_CASE2(true, 5120, 1152, 80, 0, 4, 1)
  DSV4_CASE2(true, 5120, 1152, 160, 1, 4, 1)
  DSV4_CASE2(true, 5120, 1152, 80, 2, 8, 1)
  DSV4_CASE2(true, 5120, 1152, 80, 3, 2, 1)
  DSV4_CASE2(true, 5120, 1152, 80, 4, 16, 1)
  if (w13 == true && K == 5120 && N == 1152 && (cfg & 15) == 10) {
    if (dq == 0)
      return launch_dynks<0, 4, 1, 5120, 1152, 130>(a, w, s, sorted, eids, ntpp, topk_w, topk,
                                                    n_slots, cap, fuse, limit, sum_order, ctr,
                                                    sync, out, aux, topk_ids_raw, topk_i64,
                                                    expert_map_ptr, global_E);
    if (dq == 3)
      return launch_dynks<3, 4, 1, 5120, 1152, 130>(a, w, s, sorted, eids, ntpp, topk_w, topk,
                                                    n_slots, cap, fuse, limit, sum_order, ctr,
                                                    sync, out, aux, topk_ids_raw, topk_i64,
                                                    expert_map_ptr, global_E);
  }
  if (w13 == true && K == 5120 && N == 1152 && (cfg & 15) == 11) {
    if (dq == 0)
      return launch_dynks3<0, 4, 1, 5120, 1152, 28, 45>(a, w, s, sorted, eids, ntpp, topk_w, topk,
                                                        n_slots, cap, fuse, limit, sum_order, ctr,
                                                        sync, out, aux, topk_ids_raw, topk_i64,
                                                        expert_map_ptr, global_E);
    if (dq == 3)
      return launch_dynks3<3, 4, 1, 5120, 1152, 28, 45>(a, w, s, sorted, eids, ntpp, topk_w, topk,
                                                        n_slots, cap, fuse, limit, sum_order, ctr,
                                                        sync, out, aux, topk_ids_raw, topk_i64,
                                                        expert_map_ptr, global_E);
  }
  DSV4_CASE2(false, 576, 5120, 36, 0, 4, 1)
  DSV4_CASE2(false, 576, 5120, 36, 1, 4, 2)
  DSV4_CASE2(false, 576, 5120, 36, 2, 6, 1)
  DSV4_CASE2(false, 576, 5120, 36, 3, 2, 1)
  DSV4_CASE2(false, 576, 5120, 36, 4, 12, 1)
  DSV4_CASE2(false, 576, 5120, 36, 5, 6, 2)
  if (w13 == true && K == 5120 && N == 1152 && (cfg & 15) == 13) {
    if (dq == 0)
      return launch<0, 320, 4, 2, 5120, 1152, true, true, true>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
    if (dq == 1)
      return launch<1, 320, 4, 2, 5120, 1152, true, true, true>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
    if (dq == 2)
      return launch<2, 320, 4, 2, 5120, 1152, true, true, true>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
    if (dq == 3)
      return launch<3, 320, 4, 2, 5120, 1152, true, true, true>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
  }
  if (w13 == true && K == 5120 && N == 1152 && (cfg & 15) == 14) {
    if (dq == 0)
      return launch<0, 320, 2, 2, 5120, 1152, true, true, true>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
    if (dq == 1)
      return launch<1, 320, 2, 2, 5120, 1152, true, true, true>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
    if (dq == 2)
      return launch<2, 320, 2, 2, 5120, 1152, true, true, true>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
    if (dq == 3)
      return launch<3, 320, 2, 2, 5120, 1152, true, true, true>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
  }
  if (w13 == true && K == 5120 && N == 1152 && (cfg & 15) == 15) {
    if (dq == 0)
      return launch_dynks_pgu<0, 5120, 1152, 56, 56>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
    if (dq == 3)
      return launch_dynks_pgu<3, 5120, 1152, 56, 56>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
  }
  if (w13 == false && K == 576 && N == 5120 && (cfg & 15) == 12) {
    if (dq == 0)
      return launch<0, 36, 4, 1, 576, 5120, false, true, false>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
    if (dq == 3)
      return launch<3, 36, 4, 1, 576, 5120, false, true, false>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
  }
  if (w13 == false && K == 576 && N == 5120 && (cfg & 15) == 13) {
    if (dq == 0)
      return launch<0, 36, 6, 1, 576, 5120, false, true, false>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
    if (dq == 3)
      return launch<3, 36, 6, 1, 576, 5120, false, true, false>(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, cap, fuse, limit, sum_order, ctr, sync, out, aux, topk_ids_raw, topk_i64, expert_map_ptr, global_E);
  }
  if (w13 == false && K == 576 && N == 5120 && (cfg & 15) == 11) {
    if (dq == 0)
      return launch<0, 36, 4, 2, 576, 5120, false, true>(a, w, s, sorted, eids, ntpp, topk_w, topk,
                                                         n_slots, cap, fuse, limit, sum_order, ctr,
                                                         sync, out, aux, topk_ids_raw, topk_i64,
                                                         expert_map_ptr, global_E);
    if (dq == 3)
      return launch<3, 36, 4, 2, 576, 5120, false, true>(a, w, s, sorted, eids, ntpp, topk_w, topk,
                                                         n_slots, cap, fuse, limit, sum_order, ctr,
                                                         sync, out, aux, topk_ids_raw, topk_i64,
                                                         expert_map_ptr, global_E);
  }
  // DeepSeek-V4-Flash experts: hidden 4096, intermediate 2048 (R = 64 / 128)
  DSV4_CASE2(true, 4096, 4096, 64, 0, 4, 1)
  DSV4_CASE2(true, 4096, 4096, 64, 1, 4, 2)
  DSV4_CASE2(true, 4096, 4096, 64, 2, 8, 1)
  DSV4_CASE2(true, 4096, 4096, 64, 3, 2, 1)
  DSV4_CASE2(true, 4096, 4096, 64, 4, 16, 1)
  DSV4_CASE2(true, 4096, 4096, 64, 5, 8, 2)
  DSV4_CASE2(false, 2048, 4096, 128, 0, 4, 1)
  DSV4_CASE2(false, 2048, 4096, 128, 1, 4, 2)
  DSV4_CASE2(false, 2048, 4096, 128, 2, 8, 1)
  DSV4_CASE2(false, 2048, 4096, 128, 3, 2, 1)
  DSV4_CASE2(false, 2048, 4096, 128, 4, 16, 1)
  DSV4_CASE2(false, 2048, 4096, 128, 5, 8, 2)
#undef DSV4_CASE2
  TORCH_CHECK(false, "unsupported shape/cfg/dq: w13=", w13, " K=", K, " N=", N, " cfg=", cfg,
              " dq=", dq);
}

int64_t dsv4_mxfp4_gemm2(at::Tensor const& a, at::Tensor const& w, at::Tensor const& s,
                         at::Tensor const& sorted, at::Tensor const& eids, at::Tensor const& ntpp,
                         at::Tensor const& topk_w, int64_t topk, int64_t n_slots, int64_t K,
                         int64_t N, bool w13, int64_t cfg, int64_t dq, bool fuse, double limit,
                         int64_t sum_order, at::Tensor& ctr, at::Tensor& sync, at::Tensor& out,
                         at::Tensor& aux) {
  return dsv4_mxfp4_gemm2_ep(a, w, s, sorted, eids, ntpp, topk_w, topk, n_slots, K, N, w13,
                             cfg, dq, fuse, limit, sum_order, ctr, sync, out, aux,
                             c10::nullopt, c10::nullopt, 0);
}

void dsv4_det_align_ep(at::Tensor const& ids, c10::optional<at::Tensor> const& expert_map,
                       int64_t global_E, int64_t local_E, int64_t BS, at::Tensor& sorted,
                       at::Tensor& eids, at::Tensor& ntpp) {
  TORCH_CHECK(ids.is_cuda() && ids.is_contiguous() &&
                  (ids.scalar_type() == at::kInt || ids.scalar_type() == at::kLong),
              "ids int32/int64 CUDA contiguous");
  TORCH_CHECK(ids.numel() <= 1024 && global_E > 0 && local_E > 0 && local_E <= 1024 && BS > 0,
              "align_ep: S <= 1024, global_E > 0, 0 < local_E <= 1024, BS > 0");
  TORCH_CHECK(sorted.scalar_type() == at::kInt && eids.scalar_type() == at::kInt &&
                  ntpp.scalar_type() == at::kInt && sorted.is_contiguous() &&
                  eids.is_contiguous(),
              "align outputs int32 contiguous");
  const int32_t* emap_ptr = nullptr;
  if (expert_map.has_value() && expert_map->defined()) {
    TORCH_CHECK(expert_map->is_cuda() && expert_map->is_contiguous() &&
                    expert_map->scalar_type() == at::kInt && expert_map->numel() >= global_E,
                "align_ep: expert_map must be int32 CUDA contiguous with numel >= global_E");
    emap_ptr = expert_map->data_ptr<int32_t>();
  }
  const at::cuda::OptionalCUDAGuard guard(ids.device());
  auto st = at::cuda::getCurrentCUDAStream();
  if (ids.scalar_type() == at::kInt)
    det_align_kernel<int32_t><<<1, 1024, 0, st>>>(
        ids.data_ptr<int32_t>(), emap_ptr, (int)ids.numel(), (int)global_E, (int)local_E,
        (int)BS, sorted.data_ptr<int32_t>(), (int)sorted.numel(), eids.data_ptr<int32_t>(),
        (int)eids.numel(), ntpp.data_ptr<int32_t>());
  else
    det_align_kernel<int64_t><<<1, 1024, 0, st>>>(
        ids.data_ptr<int64_t>(), emap_ptr, (int)ids.numel(), (int)global_E, (int)local_E,
        (int)BS, sorted.data_ptr<int32_t>(), (int)sorted.numel(), eids.data_ptr<int32_t>(),
        (int)eids.numel(), ntpp.data_ptr<int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void dsv4_det_align(at::Tensor const& ids, int64_t E, int64_t BS, at::Tensor& sorted,
                    at::Tensor& eids, at::Tensor& ntpp) {
  TORCH_CHECK(ids.is_contiguous() && (ids.scalar_type() == at::kInt ||
                                      ids.scalar_type() == at::kLong), "ids int32/int64");
  TORCH_CHECK(ids.numel() <= 1024 && E > 0 && E <= 1024 && BS > 0, "align: S <= 1024, E <= 1024");
  dsv4_det_align_ep(ids, c10::nullopt, E, E, BS, sorted, eids, ntpp);
}




// ---- Wave 35a v2: Dynamic-Skip BM=16 dec2 + Fast EP moe_sum + Fast BM align ----
template <int CR>
struct FragsBM16 {
  uint2 s[CR / 2];
  uint32_t x0[CR][2];
  uint32_t x1[CR][2];
};

template <int DQ, int R, int CR, int K, int N, bool W13, bool STATIC_SCHED = true, bool BF16_PART = false>
__device__ __forceinline__ void mxfp4_dec2_bm16_body(
    const __nv_bfloat16* __restrict__ A, int64_t a_stride, const int4* __restrict__ W,
    const uint8_t* __restrict__ S, const int32_t* __restrict__ sorted,
    const int32_t* __restrict__ eids, const int32_t* __restrict__ ntpp,
    const float* __restrict__ topk_w, int topk, int n_slots, int* __restrict__ ctr,
    int* __restrict__ ctr_other, float* __restrict__ part, __nv_bfloat16* __restrict__ out,
    int fuse, float limit, int sum_order, int* __restrict__ sync, __nv_bfloat16* __restrict__ aux,
    const void* __restrict__ topk_ids_raw, bool topk_i64, const int32_t* __restrict__ expert_map,
    int global_E, int local_E) {
  static_assert(DQ == 3, "bm16_body uses DQ=3 raw-nibble path");
  static_assert(CR % 2 == 0 && R % CR == 0 && (K / 16) % R == 0 && N % 64 == 0);
  constexpr int KS = (K / 16) / R;
  constexpr int CH = R / CR;
  constexpr int TG = N / 64;
  constexpr int SLOT = CR * 32;
  constexpr int NH = N / 2;
  constexpr int HP = TG / 2;
  extern __shared__ int4 smem_raw[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, c = lane & 3;
  int4* const ring0 = smem_raw + warp * (2 * SLOT) + lane;
  int4* const ring1 = ring0 + SLOT;
  if (blockIdx.x == 0 && threadIdx.x == 0) *ctr_other = 0;

  constexpr int krows = K >> 4;
  constexpr int wrow = N >> 1;
  const int nblk = ntpp[0] >> 4;
  if (nblk == 0) {
    if constexpr (!W13) {
      if (fuse) {
        const int64_t total_p2 = ((int64_t)(n_slots / topk) * N) >> 1;
        __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(aux);
        const __nv_bfloat162 z = __floats2bfloat162_rn(0.f, 0.f);
        for (int64_t i = (int64_t)blockIdx.x * (WARPS * 32) + threadIdx.x;
             i < total_p2; i += (int64_t)gridDim.x * (WARPS * 32)) {
          dst[i] = z;
        }
      }
    }
    return;
  }
  const int items = nblk * TG * KS;
  const int total_warps = gridDim.x * WARPS;
  int static_next = blockIdx.x * WARPS + warp;

  auto split = [&](int item, int& b, int& ks, int& t0) {
    t0 = item % TG;
    const int rest = item / TG;
    ks = rest % KS;
    b = rest / KS;
  };

  int l_item = 0, l_ch = 0;
  bool l_has_m1 = false;
  const int4* l_w = W;
  const uint8_t* l_s = S;
  const uint32_t* l_x0 = reinterpret_cast<const uint32_t*>(A);
  const uint32_t* l_x1 = reinterpret_cast<const uint32_t*>(A);

  auto grab = [&]() {
    if constexpr (STATIC_SCHED) {
      l_item = static_next;
      static_next += total_warps;
    } else {
      int v = 0;
      if (lane == 0) v = atomicAdd(ctr, 1);
      l_item = __shfl_sync(0xffffffffu, v, 0);
    }
    l_ch = 0;
    if (l_item < items) {
      int b, ks, t0;
      split(l_item, b, ks, t0);
      const int e0 = eids[b];
      const int e = e0 < 0 ? 0 : e0;
      const int r0 = ks * R;
      l_w = W + ((int64_t)e * krows + r0) * wrow + t0 * 32 + lane;
      l_s = S + ((int64_t)e * (K / 32) + (r0 >> 1)) * N + t0 * 64 + 8 * g;
      const int sid0 = sorted[b * 16 + g];
      const int arow0 = e0 >= 0 && sid0 < n_slots ? (W13 ? sid0 / topk : sid0) : 0;
      l_x0 = reinterpret_cast<const uint32_t*>(A + (int64_t)arow0 * a_stride + r0 * 16 + 2 * c);
      // Uniform across entire warp: tokens in each BM=16 block are packed contiguously from 0.
      const int sid_mid = sorted[b * 16 + 8];
      l_has_m1 = (e0 >= 0 && sid_mid < n_slots);
      if (l_has_m1) {
        const int sid1 = sorted[b * 16 + 8 + g];
        const int arow1 = sid1 < n_slots ? (W13 ? sid1 / topk : sid1) : 0;
        l_x1 = reinterpret_cast<const uint32_t*>(A + (int64_t)arow1 * a_stride + r0 * 16 + 2 * c);
      }
    }
  };

  auto load = [&](int4* dst, FragsBM16<CR>& f) {
    const int4* src = l_w + l_ch * (CR * wrow);
#pragma unroll
    for (int i = 0; i < CR; i++) cp_async16(dst + i * 32, src + i * wrow);
    cp_async_commit();
    const uint8_t* sp = l_s + (int64_t)(l_ch * (CR / 2)) * N;
#pragma unroll
    for (int gi = 0; gi < CR / 2; gi++)
      f.s[gi] = __ldg(reinterpret_cast<const uint2*>(sp + (int64_t)gi * N));
    const uint32_t* ap0 = l_x0 + l_ch * CR * 8;
#pragma unroll
    for (int i = 0; i < CR; i++) {
      f.x0[i][0] = __ldg(ap0 + i * 8);
      f.x0[i][1] = __ldg(ap0 + i * 8 + 4);
    }
    if (l_has_m1) {
      const uint32_t* ap1 = l_x1 + l_ch * CR * 8;
#pragma unroll
      for (int i = 0; i < CR; i++) {
        f.x1[i][0] = __ldg(ap1 + i * 8);
        f.x1[i][1] = __ldg(ap1 + i * 8 + 4);
      }
    }
  };

  float acc0[4][4];
  float acc1[4][4];
#pragma unroll
  for (int j = 0; j < 4; j++)
#pragma unroll
    for (int v = 0; v < 4; v++) {
      acc0[j][v] = 0.f;
      acc1[j][v] = 0.f;
    }

  auto act_pair = [&](int b, int pair, bool has_m1) {
    constexpr int C4 = 16;
    const int64_t row = (int64_t)n_slots * N;
    const bool ok = eids[b] >= 0;
    const int r_lim = has_m1 ? 16 : 8;
    for (int task = lane; task < r_lim * C4; task += 32) {
      const int r = task / C4, c4 = task - r * C4;
      const int slot = sorted[b * 16 + r];
      if (!ok || slot >= n_slots) continue;
      const int n = pair * 64 + 4 * c4;
      __nv_bfloat16 res[4];
      if constexpr (BF16_PART) {
        const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(part) + (int64_t)slot * N + n;
        const uint2 gv = __ldcg(reinterpret_cast<const uint2*>(p));
        const uint2 uv = __ldcg(reinterpret_cast<const uint2*>(p + NH));
        const float2 g0 = __bfloat1622float2(u2b(gv.x));
        const float2 g1 = __bfloat1622float2(u2b(gv.y));
        const float2 u0 = __bfloat1622float2(u2b(uv.x));
        const float2 u1 = __bfloat1622float2(u2b(uv.y));
        const float gg[4] = {g0.x, g0.y, g1.x, g1.y};
        const float uu[4] = {u0.x, u0.y, u1.x, u1.y};
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const float gf = fminf(gg[i], limit);
          const float uf = fmaxf(fminf(uu[i], limit), -limit);
          const float sl = __bfloat162float(__float2bfloat16(gf / (1.0f + expf(-gf))));
          res[i] = __float2bfloat16(sl * uf);
        }
      } else {
        const float* p = part + (int64_t)slot * N + n;
        float4 gv[KS], uv[KS];
#pragma unroll
        for (int ks = 0; ks < KS; ks++) {
          gv[ks] = __ldcg(reinterpret_cast<const float4*>(p + ks * row));
          uv[ks] = __ldcg(reinterpret_cast<const float4*>(p + ks * row + NH));
        }
        float gg[4] = {0.f, 0.f, 0.f, 0.f}, uu[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ks = 0; ks < KS; ks++) {
          gg[0] += gv[ks].x; gg[1] += gv[ks].y; gg[2] += gv[ks].z; gg[3] += gv[ks].w;
          uu[0] += uv[ks].x; uu[1] += uv[ks].y; uu[2] += uv[ks].z; uu[3] += uv[ks].w;
        }
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const float gf = fminf(__bfloat162float(__float2bfloat16(gg[i])), limit);
          const float uf = fmaxf(fminf(__bfloat162float(__float2bfloat16(uu[i])), limit), -limit);
          const float sl = __bfloat162float(__float2bfloat16(gf / (1.0f + expf(-gf))));
          res[i] = __float2bfloat16(sl * uf);
        }
      }
      *reinterpret_cast<uint2*>(aux + (int64_t)slot * NH + n) =
          *reinterpret_cast<const uint2*>(res);
    }
  };

  auto sum_tile = [&](int tg) {
    constexpr int P2 = 32;
    const int M = n_slots / topk;
    int prev_m = -1;
    uint32_t own_mask = 0xffu;
    for (int task = lane; task < M * P2; task += 32) {
      const int m = task / P2, pp = task - m * P2;
      if (topk_ids_raw != nullptr && m != prev_m) {
        prev_m = m;
        own_mask = 0u;
#pragma unroll
        for (int k = 0; k < 8; k++) {
          if (k < topk) {
            const int64_t idx = (int64_t)m * topk + k;
            const int64_t eid = topk_i64
                ? __ldg(reinterpret_cast<const int64_t*>(topk_ids_raw) + idx)
                : static_cast<int64_t>(
                      __ldg(reinterpret_cast<const int32_t*>(topk_ids_raw) + idx));
            if (eid >= 0 && eid < global_E) {
              const int le = expert_map != nullptr ? __ldg(expert_map + eid) : (int)eid;
              if (le >= 0 && le < local_E) own_mask |= (1u << k);
            }
          }
        }
      }
      const int n = tg * 64 + 2 * pp;
      const __nv_bfloat16* src = out + (int64_t)m * topk * N + n;
      float2 v[8];
#pragma unroll
      for (int k = 0; k < 8; k++) {
        if (k < topk && ((own_mask >> k) & 1u)) {
          const uint32_t raw = __ldcg(reinterpret_cast<const unsigned int*>(src + (int64_t)k * N));
          v[k] = __bfloat1622float2(u2b(raw));
        } else {
          v[k] = make_float2(0.f, 0.f);
        }
      }
      float rx = 0.f, ry = 0.f;
#pragma unroll
      for (int k = 0; k < 8; k++)
        if (k < topk) { rx += v[k].x; ry += v[k].y; }
      *reinterpret_cast<__nv_bfloat162*>(aux + (int64_t)m * N + n) =
          __floats2bfloat162_rn(rx, ry);
    }
  };

  auto arrive = [&](int* cp, int need) {
    asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
    __syncwarp();
    int last = 0;
    if (lane == 0) {
      uint32_t prev;
      asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;\n"
                   : "=r"(prev) : "l"(cp) : "memory");
      last = ((int)prev == need - 1);
      if (last) *cp = 0;
    }
    return __shfl_sync(0xffffffffu, last, 0) != 0;
  };

  auto write_half = [&](int b, int ks, int t0, bool ok, int m_off, float acc[4][4]) {
    const int s0 = sorted[b * 16 + m_off + 2 * c];
    const int s1 = sorted[b * 16 + m_off + 2 * c + 1];
    const bool v0 = ok && s0 < n_slots, v1 = ok && s1 < n_slots;
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int v = 0; v < 4; v++) acc[j][v] *= EPI;
    if constexpr (W13) {
      if constexpr (BF16_PART) {
        __nv_bfloat16* p0 = reinterpret_cast<__nv_bfloat16*>(part) + (int64_t)s0 * N + t0 * 64 + g;
        __nv_bfloat16* p1 = reinterpret_cast<__nv_bfloat16*>(part) + (int64_t)s1 * N + t0 * 64 + g;
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
          for (int h = 0; h < 2; h++) {
            if (v0) p0[16 * j + 8 * h] = __float2bfloat16(acc[j][2 * h]);
            if (v1) p1[16 * j + 8 * h] = __float2bfloat16(acc[j][2 * h + 1]);
          }
      } else {
        float* p0 = part + ((int64_t)ks * n_slots + s0) * N + t0 * 64 + g;
        float* p1 = part + ((int64_t)ks * n_slots + s1) * N + t0 * 64 + g;
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
          for (int h = 0; h < 2; h++) {
            if (v0) p0[16 * j + 8 * h] = acc[j][2 * h];
            if (v1) p1[16 * j + 8 * h] = acc[j][2 * h + 1];
          }
      }
    } else {
      __nv_bfloat16* o0 = out + (int64_t)s0 * N + t0 * 64 + g;
      __nv_bfloat16* o1 = out + (int64_t)s1 * N + t0 * 64 + g;
      if (topk_w != nullptr) {
        const float w0 = v0 ? __bfloat162float(__float2bfloat16(topk_w[s0])) : 0.f;
        const float w1 = v1 ? __bfloat162float(__float2bfloat16(topk_w[s1])) : 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
          for (int h = 0; h < 2; h++) {
            if (v0)
              o0[16 * j + 8 * h] = __float2bfloat16(
                  __bfloat162float(__float2bfloat16(acc[j][2 * h])) * w0);
            if (v1)
              o1[16 * j + 8 * h] = __float2bfloat16(
                  __bfloat162float(__float2bfloat16(acc[j][2 * h + 1])) * w1);
          }
      } else {
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
          for (int h = 0; h < 2; h++) {
            if (v0) o0[16 * j + 8 * h] = __float2bfloat16(acc[j][2 * h]);
            if (v1) o1[16 * j + 8 * h] = __float2bfloat16(acc[j][2 * h + 1]);
          }
      }
    }
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int v = 0; v < 4; v++) acc[j][v] = 0.f;
  };

  auto epilogue = [&](int item, bool has_m1) {
    int b, ks, t0;
    split(item, b, ks, t0);
    const bool ok = eids[b] >= 0;
    write_half(b, ks, t0, ok, 0, acc0);
    if (has_m1) write_half(b, ks, t0, ok, 8, acc1);
    if constexpr (W13) {
      if (fuse) {
        const int pair = t0 % HP;
        if (arrive(sync + SYNC_W13 + b * HP + pair, 2 * KS)) act_pair(b, pair, has_m1);
      }
    } else {
      if (fuse) {
        if (arrive(sync + SYNC_W2 + t0, nblk * KS)) sum_tile(t0);
      }
    }
  };

  FragsBM16<CR> cur, nxt;
  grab();
  int c_item = l_item, c_ch = 0;
  bool c_has_m1 = l_has_m1;
  if (l_item < items) load(ring0, cur);
  int par = 0;
  while (c_item < items) {
    cp_async_wait0();
    if (++l_ch == CH) grab();
    const int4* cs = par ? ring1 : ring0;
    if (l_item < items) load(par ? ring0 : ring1, nxt);
#pragma unroll
    for (int gi = 0; gi < CR / 2; gi++) {
      const uint32_t w0 = cur.s[gi].x, w1 = cur.s[gi].y;
      float flo[4], fhi[4];
      flo[0] = __uint_as_float((w0 << 23) & 0x7F800000u);
      fhi[0] = __uint_as_float((w0 << 7) & 0x7F800000u);
      flo[1] = __uint_as_float((w0 << 15) & 0x7F800000u);
      fhi[1] = __uint_as_float((w0 >> 1) & 0x7F800000u);
      flo[2] = __uint_as_float((w1 << 23) & 0x7F800000u);
      fhi[2] = __uint_as_float((w1 << 7) & 0x7F800000u);
      flo[3] = __uint_as_float((w1 << 15) & 0x7F800000u);
      fhi[3] = __uint_as_float((w1 >> 1) & 0x7F800000u);
      const int i0 = gi * 2, i1 = gi * 2 + 1;
      const uint32_t xb0_00 = b2u(__hmul2(u2b(cur.x0[i0][0]), u2b(XPRE)));
      const uint32_t xb0_01 = b2u(__hmul2(u2b(cur.x0[i0][1]), u2b(XPRE)));
      const uint32_t xb0_10 = b2u(__hmul2(u2b(cur.x0[i1][0]), u2b(XPRE)));
      const uint32_t xb0_11 = b2u(__hmul2(u2b(cur.x0[i1][1]), u2b(XPRE)));
      uint32_t xb1_00 = 0u, xb1_01 = 0u, xb1_10 = 0u, xb1_11 = 0u;
      if (c_has_m1) {
        xb1_00 = b2u(__hmul2(u2b(cur.x1[i0][0]), u2b(XPRE)));
        xb1_01 = b2u(__hmul2(u2b(cur.x1[i0][1]), u2b(XPRE)));
        xb1_10 = b2u(__hmul2(u2b(cur.x1[i1][0]), u2b(XPRE)));
        xb1_11 = b2u(__hmul2(u2b(cur.x1[i1][1]), u2b(XPRE)));
      }
      const int4 wv0 = cs[i0 * 32];
      const int4 wv1 = cs[i1 * 32];
      const uint32_t* q0 = reinterpret_cast<const uint32_t*>(&wv0);
      const uint32_t* q1 = reinterpret_cast<const uint32_t*>(&wv1);
      if (c_has_m1) {
#pragma unroll
        for (int j = 0; j < 4; j++) {
          float t0[4], t1[4];
          uint32_t a0, a1, a2, a3;
          deq_raw<DQ>(q0[j], a0, a1, a2, a3);
          mma_bf16_z(t0, a0, a1, a2, a3, xb0_00, xb0_01);
          mma_bf16_z(t1, a0, a1, a2, a3, xb1_00, xb1_01);
          deq_raw<DQ>(q1[j], a0, a1, a2, a3);
          mma_bf16(t0, a0, a1, a2, a3, xb0_10, xb0_11);
          mma_bf16(t1, a0, a1, a2, a3, xb1_10, xb1_11);
          acc0[j][0] = fmaf(t0[0], flo[j], acc0[j][0]);
          acc0[j][1] = fmaf(t0[1], flo[j], acc0[j][1]);
          acc0[j][2] = fmaf(t0[2], fhi[j], acc0[j][2]);
          acc0[j][3] = fmaf(t0[3], fhi[j], acc0[j][3]);
          acc1[j][0] = fmaf(t1[0], flo[j], acc1[j][0]);
          acc1[j][1] = fmaf(t1[1], flo[j], acc1[j][1]);
          acc1[j][2] = fmaf(t1[2], fhi[j], acc1[j][2]);
          acc1[j][3] = fmaf(t1[3], fhi[j], acc1[j][3]);
        }
      } else {
#pragma unroll
        for (int j = 0; j < 4; j++) {
          float t0[4];
          uint32_t a0, a1, a2, a3;
          deq_raw<DQ>(q0[j], a0, a1, a2, a3);
          mma_bf16_z(t0, a0, a1, a2, a3, xb0_00, xb0_01);
          deq_raw<DQ>(q1[j], a0, a1, a2, a3);
          mma_bf16(t0, a0, a1, a2, a3, xb0_10, xb0_11);
          acc0[j][0] = fmaf(t0[0], flo[j], acc0[j][0]);
          acc0[j][1] = fmaf(t0[1], flo[j], acc0[j][1]);
          acc0[j][2] = fmaf(t0[2], fhi[j], acc0[j][2]);
          acc0[j][3] = fmaf(t0[3], fhi[j], acc0[j][3]);
        }
      }
    }
    if (++c_ch == CH) {
      epilogue(c_item, c_has_m1);
      c_ch = 0;
      c_item = l_item;
      c_has_m1 = l_has_m1;
    }
    cur = nxt;
    par ^= 1;
  }
  cp_async_wait0();
}

template <int DQ, int R, int CR, int K, int N, bool W13, bool STATIC_SCHED = true, int MIN_BLK = 4, bool BF16_PART = false>
__global__ void __launch_bounds__(WARPS * 32, MIN_BLK)
    mxfp4_dec2_bm16_gemm(const __nv_bfloat16* __restrict__ A, int64_t a_stride,
                         const int4* __restrict__ W, const uint8_t* __restrict__ S,
                         const int32_t* __restrict__ sorted, const int32_t* __restrict__ eids,
                         const int32_t* __restrict__ ntpp, const float* __restrict__ topk_w,
                         int topk, int n_slots, int* __restrict__ ctr, int* __restrict__ ctr_other,
                         float* __restrict__ part, __nv_bfloat16* __restrict__ out, int fuse,
                         float limit, int sum_order, int* __restrict__ sync,
                         __nv_bfloat16* __restrict__ aux, const void* __restrict__ topk_ids_raw,
                         bool topk_i64, const int32_t* __restrict__ expert_map, int global_E,
                         int local_E) {
  mxfp4_dec2_bm16_body<DQ, R, CR, K, N, W13, STATIC_SCHED, BF16_PART>(
      A, a_stride, W, S, sorted, eids, ntpp, topk_w, topk, n_slots, ctr, ctr_other, part, out,
      fuse, limit, sum_order, sync, aux, topk_ids_raw, topk_i64, expert_map, global_E, local_E);
}

template <int R, int CR, int KK, int NN, bool W13, bool STATIC_SCHED = true, int MIN_BLK = 4, bool BF16_PART = false>
static int64_t launch_bm16(at::Tensor const& a, at::Tensor const& w, at::Tensor const& s,
                           at::Tensor const& sorted, at::Tensor const& eids,
                           at::Tensor const& ntpp, at::Tensor const& topk_w, int64_t topk,
                           int64_t n_slots, bool fuse, double limit, int64_t sum_order,
                           at::Tensor& ctr, at::Tensor& sync, at::Tensor& out, at::Tensor& aux,
                           const void* topk_ids_raw, bool topk_i64, const int32_t* expert_map_ptr,
                           int64_t global_E) {
  constexpr int T = WARPS * 32;
  constexpr int SMEM = WARPS * 2 * CR * 32 * (int)sizeof(int4);
  constexpr int BM = 16;
  constexpr int KS = (KK / 16) / R;
  constexpr int TG = NN / 64;
  auto kern = mxfp4_dec2_bm16_gemm<3, R, CR, KK, NN, W13, STATIC_SCHED, MIN_BLK, BF16_PART>;
  const int occ = device_launch_state([&] {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    int n = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kern, T, SMEM));
    return n;
  });
  const int64_t max_blk = std::min<int64_t>(sorted.numel() / BM, n_slots);
  if constexpr (W13) {
    TORCH_CHECK(out.scalar_type() == at::kFloat && out.numel() >= KS * n_slots * NN, "bm16 w13 part");
  } else {
    TORCH_CHECK(out.scalar_type() == at::kBFloat16 && out.numel() >= n_slots * NN, "bm16 w2 out");
  }
  const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  static const int max_sms_env = [] {
    const char* e = std::getenv("VLLM_DSV4_MXFP4_BM16_MAX_SMS");
    return (e && *e) ? std::atoi(e) : 0;
  }();
  const int eff_sms = (max_sms_env > 0 && max_sms_env < sms) ? max_sms_env : sms;
  const int64_t max_items = std::max<int64_t>(1, max_blk) * KS * TG;
  const int64_t grid = std::min<int64_t>((max_items + WARPS - 1) / WARPS, (int64_t)eff_sms * occ);
  if (grid > 0)
    kern<<<grid, T, SMEM, at::cuda::getCurrentCUDAStream()>>>(
        (const __nv_bfloat16*)a.data_ptr(), a.stride(0), (const int4*)w.data_ptr(),
        (const uint8_t*)s.data_ptr(), sorted.data_ptr<int32_t>(), eids.data_ptr<int32_t>(),
        ntpp.data_ptr<int32_t>(), topk_w.numel() > 0 ? topk_w.data_ptr<float>() : nullptr,
        (int)topk, (int)n_slots, W13 ? ctr.data_ptr<int32_t>() : ctr.data_ptr<int32_t>() + 1, W13 ? ctr.data_ptr<int32_t>() + 1 : ctr.data_ptr<int32_t>(),
        W13 ? out.data_ptr<float>() : nullptr,
        W13 ? nullptr : (__nv_bfloat16*)out.data_ptr(),
        fuse ? 1 : 0, (float)limit, (int)sum_order, sync.data_ptr<int32_t>(),
        fuse ? (__nv_bfloat16*)aux.data_ptr() : nullptr, topk_ids_raw, topk_i64,
        expert_map_ptr, (int)global_E, (int)w.size(0));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return KS;
}

// ---- Wave 51: Zero-part, zero-atomic PAIRED_GU BM=16 W13 (CR=2, MIN_BLK=3) ----
// Loads A (x0, x1) ONCE for both Gate & Up, keeps acc0_g/acc1_g/acc0_u/acc1_u in
// registers (64 regs), computes clamped SwiGLU directly in registers -> aux (h),
// eliminating 100% of W13 partial HBM writes/reads & global sync atomics!
template <int CR>
struct FragsBM16PGU {
  uint2 sg[CR / 2];
  uint2 su[CR / 2];
  uint32_t x0[CR][2];
  uint32_t x1[CR][2];
};

template <int DQ, int R, int CR, int K, int N, bool STATIC_SCHED = true, int MIN_BLK = 3>
__global__ void __launch_bounds__(WARPS * 32, MIN_BLK)
    mxfp4_dec2_bm16_pgu_gemm(const __nv_bfloat16* __restrict__ A, int64_t a_stride,
                             const int4* __restrict__ W, const uint8_t* __restrict__ S,
                             const int32_t* __restrict__ sorted, const int32_t* __restrict__ eids,
                             const int32_t* __restrict__ ntpp, int topk, int n_slots,
                             int* __restrict__ ctr, int* __restrict__ ctr_other,
                             float limit, __nv_bfloat16* __restrict__ aux) {
  static_assert(DQ == 3 && R == (K / 16) && CR % 2 == 0 && R % CR == 0 && (N % 128) == 0);
  constexpr int BM = 16;
  constexpr int CH = R / CR;
  constexpr int NH = N / 2;
  constexpr int HP = NH / 64;
  constexpr int SLOT = 2 * CR * 32;  // Gate [0..CR-1] + Up [CR..2*CR-1]
  constexpr int W_USTRIDE = NH >> 1;
  extern __shared__ int4 smem_raw[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, c = lane & 3;
  int4* const ring0 = smem_raw + warp * (2 * SLOT) + lane;
  int4* const ring1 = ring0 + SLOT;
  if (blockIdx.x == 0 && threadIdx.x == 0) *ctr_other = 0;

  constexpr int krows = K >> 4;
  constexpr int wrow = N >> 1;
  const int nblk = ntpp[0] >> 4;
  if (nblk == 0) return;
  const int items = nblk * HP;
  const int total_warps = gridDim.x * WARPS;
  int static_next = blockIdx.x * WARPS + warp;

  int l_item = 0, l_ch = 0;
  bool l_has_m1 = false;
  const int4* l_w = W;
  const uint8_t* l_s = S;
  const uint32_t* l_x0 = reinterpret_cast<const uint32_t*>(A);
  const uint32_t* l_x1 = reinterpret_cast<const uint32_t*>(A);

  auto grab = [&]() {
    if constexpr (STATIC_SCHED) {
      l_item = static_next;
      static_next += total_warps;
    } else {
      int v = 0;
      if (lane == 0) v = atomicAdd(ctr, 1);
      l_item = __shfl_sync(0xffffffffu, v, 0);
    }
    l_ch = 0;
    if (l_item < items) {
      const int pair = l_item % HP;
      const int b = l_item / HP;
      const int e0 = eids[b];
      const int e = e0 < 0 ? 0 : e0;
      l_w = W + ((int64_t)e * krows) * wrow + pair * 32 + lane;
      l_s = S + ((int64_t)e * (K / 32)) * N + pair * 64 + 8 * g;
      const int sid0 = sorted[b * BM + g];
      const int arow0 = (e0 >= 0 && sid0 < n_slots) ? (sid0 / topk) : 0;
      l_x0 = reinterpret_cast<const uint32_t*>(A + (int64_t)arow0 * a_stride + 2 * c);
      const int sid_mid = sorted[b * BM + 8];
      l_has_m1 = (e0 >= 0 && sid_mid < n_slots);
      if (l_has_m1) {
        const int sid1 = sorted[b * BM + 8 + g];
        const int arow1 = sid1 < n_slots ? (sid1 / topk) : 0;
        l_x1 = reinterpret_cast<const uint32_t*>(A + (int64_t)arow1 * a_stride + 2 * c);
      }
    }
  };

  auto load = [&](int4* dst, FragsBM16PGU<CR>& f) {
    const int4* src = l_w + l_ch * (CR * wrow);
#pragma unroll
    for (int i = 0; i < CR; i++) {
      cp_async16(dst + i * 32, src + i * wrow);
      cp_async16(dst + (CR + i) * 32, src + i * wrow + W_USTRIDE);
    }
    cp_async_commit();
    const uint8_t* sp = l_s + (int64_t)(l_ch * (CR / 2)) * N;
#pragma unroll
    for (int gi = 0; gi < CR / 2; gi++) {
      f.sg[gi] = __ldg(reinterpret_cast<const uint2*>(sp + (int64_t)gi * N));
      f.su[gi] = __ldg(reinterpret_cast<const uint2*>(sp + (int64_t)gi * N + NH));
    }
    const uint32_t* ap0 = l_x0 + l_ch * CR * 8;
#pragma unroll
    for (int i = 0; i < CR; i++) {
      f.x0[i][0] = __ldg(ap0 + i * 8);
      f.x0[i][1] = __ldg(ap0 + i * 8 + 4);
    }
    if (l_has_m1) {
      const uint32_t* ap1 = l_x1 + l_ch * CR * 8;
#pragma unroll
      for (int i = 0; i < CR; i++) {
        f.x1[i][0] = __ldg(ap1 + i * 8);
        f.x1[i][1] = __ldg(ap1 + i * 8 + 4);
      }
    }
  };

  float acc0_g[4][4], acc1_g[4][4], acc0_u[4][4], acc1_u[4][4];
#pragma unroll
  for (int j = 0; j < 4; j++)
#pragma unroll
    for (int v = 0; v < 4; v++) {
      acc0_g[j][v] = 0.f; acc1_g[j][v] = 0.f;
      acc0_u[j][v] = 0.f; acc1_u[j][v] = 0.f;
    }

  auto write_half = [&](int b, int pair, bool ok, int m_off, float ag[4][4], float au[4][4]) {
    const int s0 = sorted[b * BM + m_off + 2 * c];
    const int s1 = sorted[b * BM + m_off + 2 * c + 1];
    const bool v0 = ok && s0 < n_slots, v1 = ok && s1 < n_slots;
    __nv_bfloat16* o0 = aux + (int64_t)s0 * NH + pair * 64 + g;
    __nv_bfloat16* o1 = aux + (int64_t)s1 * NH + pair * 64 + g;
    auto act = [&](float gv, float uv) {
      const float gf = fminf(__bfloat162float(__float2bfloat16(gv * EPI)), limit);
      const float uf = fmaxf(fminf(__bfloat162float(__float2bfloat16(uv * EPI)), limit), -limit);
      const float sl = __bfloat162float(__float2bfloat16(gf / (1.0f + expf(-gf))));
      return __float2bfloat16(sl * uf);
    };
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int h = 0; h < 2; h++) {
        if (v0) o0[16 * j + 8 * h] = act(ag[j][2 * h], au[j][2 * h]);
        if (v1) o1[16 * j + 8 * h] = act(ag[j][2 * h + 1], au[j][2 * h + 1]);
      }
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int v = 0; v < 4; v++) {
        ag[j][v] = 0.f; au[j][v] = 0.f;
      }
  };

  FragsBM16PGU<CR> cur, nxt;
  grab();
  int c_item = l_item, c_ch = 0;
  bool c_has_m1 = l_has_m1;
  if (l_item < items) load(ring0, cur);
  int par = 0;
  while (c_item < items) {
    cp_async_wait0();
    if (++l_ch == CH) grab();
    const int4* cs = par ? ring1 : ring0;
    if (l_item < items) load(par ? ring0 : ring1, nxt);
#pragma unroll
    for (int gi = 0; gi < CR / 2; gi++) {
      const int i0 = gi * 2, i1 = gi * 2 + 1;
      const uint32_t xb0_00 = b2u(__hmul2(u2b(cur.x0[i0][0]), u2b(XPRE)));
      const uint32_t xb0_01 = b2u(__hmul2(u2b(cur.x0[i0][1]), u2b(XPRE)));
      const uint32_t xb0_10 = b2u(__hmul2(u2b(cur.x0[i1][0]), u2b(XPRE)));
      const uint32_t xb0_11 = b2u(__hmul2(u2b(cur.x0[i1][1]), u2b(XPRE)));
      uint32_t xb1_00 = 0u, xb1_01 = 0u, xb1_10 = 0u, xb1_11 = 0u;
      if (c_has_m1) {
        xb1_00 = b2u(__hmul2(u2b(cur.x1[i0][0]), u2b(XPRE)));
        xb1_01 = b2u(__hmul2(u2b(cur.x1[i0][1]), u2b(XPRE)));
        xb1_10 = b2u(__hmul2(u2b(cur.x1[i1][0]), u2b(XPRE)));
        xb1_11 = b2u(__hmul2(u2b(cur.x1[i1][1]), u2b(XPRE)));
      }
      auto do_half = [&](uint2 sw, int smem_off, float a0[4][4], float a1[4][4]) {
        float flo[4], fhi[4];
        flo[0] = __uint_as_float((sw.x << 23) & 0x7F800000u);
        fhi[0] = __uint_as_float((sw.x << 7) & 0x7F800000u);
        flo[1] = __uint_as_float((sw.x << 15) & 0x7F800000u);
        fhi[1] = __uint_as_float((sw.x >> 1) & 0x7F800000u);
        flo[2] = __uint_as_float((sw.y << 23) & 0x7F800000u);
        fhi[2] = __uint_as_float((sw.y << 7) & 0x7F800000u);
        flo[3] = __uint_as_float((sw.y << 15) & 0x7F800000u);
        fhi[3] = __uint_as_float((sw.y >> 1) & 0x7F800000u);
        const int4 wv0 = cs[(smem_off + i0) * 32];
        const int4 wv1 = cs[(smem_off + i1) * 32];
        const uint32_t* q0 = reinterpret_cast<const uint32_t*>(&wv0);
        const uint32_t* q1 = reinterpret_cast<const uint32_t*>(&wv1);
        if (c_has_m1) {
#pragma unroll
          for (int j = 0; j < 4; j++) {
            float t0[4], t1[4];
            uint32_t r0, r1, r2, r3;
            deq_raw<DQ>(q0[j], r0, r1, r2, r3);
            mma_bf16_z(t0, r0, r1, r2, r3, xb0_00, xb0_01);
            mma_bf16_z(t1, r0, r1, r2, r3, xb1_00, xb1_01);
            deq_raw<DQ>(q1[j], r0, r1, r2, r3);
            mma_bf16(t0, r0, r1, r2, r3, xb0_10, xb0_11);
            mma_bf16(t1, r0, r1, r2, r3, xb1_10, xb1_11);
            a0[j][0] = fmaf(t0[0], flo[j], a0[j][0]);
            a0[j][1] = fmaf(t0[1], flo[j], a0[j][1]);
            a0[j][2] = fmaf(t0[2], fhi[j], a0[j][2]);
            a0[j][3] = fmaf(t0[3], fhi[j], a0[j][3]);
            a1[j][0] = fmaf(t1[0], flo[j], a1[j][0]);
            a1[j][1] = fmaf(t1[1], flo[j], a1[j][1]);
            a1[j][2] = fmaf(t1[2], fhi[j], a1[j][2]);
            a1[j][3] = fmaf(t1[3], fhi[j], a1[j][3]);
          }
        } else {
#pragma unroll
          for (int j = 0; j < 4; j++) {
            float t0[4];
            uint32_t r0, r1, r2, r3;
            deq_raw<DQ>(q0[j], r0, r1, r2, r3);
            mma_bf16_z(t0, r0, r1, r2, r3, xb0_00, xb0_01);
            deq_raw<DQ>(q1[j], r0, r1, r2, r3);
            mma_bf16(t0, r0, r1, r2, r3, xb0_10, xb0_11);
            a0[j][0] = fmaf(t0[0], flo[j], a0[j][0]);
            a0[j][1] = fmaf(t0[1], flo[j], a0[j][1]);
            a0[j][2] = fmaf(t0[2], fhi[j], a0[j][2]);
            a0[j][3] = fmaf(t0[3], fhi[j], a0[j][3]);
          }
        }
      };
      do_half(cur.sg[gi], 0, acc0_g, acc1_g);
      do_half(cur.su[gi], CR, acc0_u, acc1_u);
    }
    if (++c_ch == CH) {
      const int pair = c_item % HP;
      const int b = c_item / HP;
      const bool ok = eids[b] >= 0;
      write_half(b, pair, ok, 0, acc0_g, acc0_u);
      if (c_has_m1) write_half(b, pair, ok, 8, acc1_g, acc1_u);
      c_ch = 0;
      c_item = l_item;
      c_has_m1 = l_has_m1;
    }
    cur = nxt;
    par ^= 1;
  }
  cp_async_wait0();
}

template <int CR, int KK, int NN, bool STATIC_SCHED = true, int MIN_BLK = 3>
static int64_t launch_bm16_pgu(at::Tensor const& a, at::Tensor const& w, at::Tensor const& s,
                               at::Tensor const& sorted, at::Tensor const& eids,
                               at::Tensor const& ntpp, int64_t topk, int64_t n_slots,
                               double limit, at::Tensor& ctr, at::Tensor& aux) {
  constexpr int T = WARPS * 32;
  constexpr int SMEM = WARPS * 2 * (2 * CR) * 32 * (int)sizeof(int4);
  constexpr int BM = 16;
  constexpr int HP = (NN / 2) / 64;
  auto kern = mxfp4_dec2_bm16_pgu_gemm<3, KK / 16, CR, KK, NN, STATIC_SCHED, MIN_BLK>;
  const int occ = device_launch_state([&] {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    int n = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kern, T, SMEM));
    return n;
  });
  const int64_t max_blk = std::min<int64_t>(sorted.numel() / BM, n_slots);
  const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  const int64_t max_items = std::max<int64_t>(1, max_blk) * HP;
  const int64_t grid = std::min<int64_t>((max_items + WARPS - 1) / WARPS, (int64_t)sms * occ);
  if (grid > 0)
    kern<<<grid, T, SMEM, at::cuda::getCurrentCUDAStream()>>>(
        (const __nv_bfloat16*)a.data_ptr(), a.stride(0), (const int4*)w.data_ptr(),
        (const uint8_t*)s.data_ptr(), sorted.data_ptr<int32_t>(), eids.data_ptr<int32_t>(),
        ntpp.data_ptr<int32_t>(), (int)topk, (int)n_slots,
        ctr.data_ptr<int32_t>(), ctr.data_ptr<int32_t>() + 1,
        (float)limit, (__nv_bfloat16*)aux.data_ptr());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return 1;
}

// ---- Wave 51: Dynamic 1/2/3/4 x 8-token BM=32 MXFP4 kernel (zero weight re-read for 1..32 tok!) ----
template <int CR>
struct FragsBM32 {
  uint2 s[CR / 2];
  uint32_t x0[CR][2];
  uint32_t x1[CR][2];
  uint32_t x2[CR][2];
  uint32_t x3[CR][2];
};

template <int DQ, int R, int CR, int K, int N, bool W13, bool STATIC_SCHED = true, int MIN_BLK = 3, bool BF16_PART = true>
__global__ void __launch_bounds__(WARPS * 32, MIN_BLK)
    mxfp4_dec2_bm32_gemm(const __nv_bfloat16* __restrict__ A, int64_t a_stride,
                         const int4* __restrict__ W, const uint8_t* __restrict__ S,
                         const int32_t* __restrict__ sorted, const int32_t* __restrict__ eids,
                         const int32_t* __restrict__ ntpp, const float* __restrict__ topk_w,
                         int topk, int n_slots, int* __restrict__ ctr, int* __restrict__ ctr_other,
                         float* __restrict__ part, __nv_bfloat16* __restrict__ out, int fuse,
                         float limit, int* __restrict__ sync, __nv_bfloat16* __restrict__ aux) {
  static_assert(DQ == 3 && CR % 2 == 0 && R % CR == 0 && (K / 16) % R == 0 && N % 64 == 0);
  constexpr int BM = 32;
  constexpr int KS = (K / 16) / R;
  constexpr int CH = R / CR;
  constexpr int TG = N / 64;
  constexpr int SLOT = CR * 32;
  constexpr int NH = N / 2;
  constexpr int HP = TG / 2;
  extern __shared__ int4 smem_raw[];
  const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
  const int g = lane >> 2, c = lane & 3;
  int4* const ring0 = smem_raw + warp * (2 * SLOT) + lane;
  int4* const ring1 = ring0 + SLOT;
  if (blockIdx.x == 0 && threadIdx.x == 0) *ctr_other = 0;

  constexpr int krows = K >> 4;
  constexpr int wrow = N >> 1;
  const int nblk = ntpp[0] >> 5;
  if (nblk == 0) return;
  const int items = nblk * TG * KS;
  const int total_warps = gridDim.x * WARPS;
  int static_next = blockIdx.x * WARPS + warp;

  auto split = [&](int item, int& b, int& ks, int& t0) {
    t0 = item % TG;
    const int rest = item / TG;
    ks = rest % KS;
    b = rest / KS;
  };

  int l_item = 0, l_ch = 0, l_nb = 1;
  const int4* l_w = W;
  const uint8_t* l_s = S;
  const uint32_t* l_x0 = reinterpret_cast<const uint32_t*>(A);
  const uint32_t* l_x1 = reinterpret_cast<const uint32_t*>(A);
  const uint32_t* l_x2 = reinterpret_cast<const uint32_t*>(A);
  const uint32_t* l_x3 = reinterpret_cast<const uint32_t*>(A);

  auto grab = [&]() {
    if constexpr (STATIC_SCHED) {
      l_item = static_next;
      static_next += total_warps;
    } else {
      int v = 0;
      if (lane == 0) v = atomicAdd(ctr, 1);
      l_item = __shfl_sync(0xffffffffu, v, 0);
    }
    l_ch = 0;
    if (l_item < items) {
      int b, ks, t0;
      split(l_item, b, ks, t0);
      const int e0 = eids[b];
      const int e = e0 < 0 ? 0 : e0;
      const int r0 = ks * R;
      l_w = W + ((int64_t)e * krows + r0) * wrow + t0 * 32 + lane;
      l_s = S + ((int64_t)e * (K / 32) + (r0 >> 1)) * N + t0 * 64 + 8 * g;
      const int base = b * BM;
      const int sid0 = sorted[base + g];
      const int arow0 = (e0 >= 0 && sid0 < n_slots) ? (W13 ? sid0 / topk : sid0) : 0;
      l_x0 = reinterpret_cast<const uint32_t*>(A + (int64_t)arow0 * a_stride + r0 * 16 + 2 * c);
      l_nb = 1;
      if (e0 >= 0 && sorted[base + 8] < n_slots) {
        l_nb = 2;
        const int sid1 = sorted[base + 8 + g];
        const int arow1 = sid1 < n_slots ? (W13 ? sid1 / topk : sid1) : 0;
        l_x1 = reinterpret_cast<const uint32_t*>(A + (int64_t)arow1 * a_stride + r0 * 16 + 2 * c);
        if (sorted[base + 16] < n_slots) {
          l_nb = 3;
          const int sid2 = sorted[base + 16 + g];
          const int arow2 = sid2 < n_slots ? (W13 ? sid2 / topk : sid2) : 0;
          l_x2 = reinterpret_cast<const uint32_t*>(A + (int64_t)arow2 * a_stride + r0 * 16 + 2 * c);
          if (sorted[base + 24] < n_slots) {
            l_nb = 4;
            const int sid3 = sorted[base + 24 + g];
            const int arow3 = sid3 < n_slots ? (W13 ? sid3 / topk : sid3) : 0;
            l_x3 = reinterpret_cast<const uint32_t*>(A + (int64_t)arow3 * a_stride + r0 * 16 + 2 * c);
          }
        }
      }
    }
  };

  auto load = [&](int4* dst, FragsBM32<CR>& f) {
    const int4* src = l_w + l_ch * (CR * wrow);
#pragma unroll
    for (int i = 0; i < CR; i++) cp_async16(dst + i * 32, src + i * wrow);
    cp_async_commit();
    const uint8_t* sp = l_s + (int64_t)(l_ch * (CR / 2)) * N;
#pragma unroll
    for (int gi = 0; gi < CR / 2; gi++)
      f.s[gi] = __ldg(reinterpret_cast<const uint2*>(sp + (int64_t)gi * N));
    const int xoff = l_ch * CR * 8;
#pragma unroll
    for (int i = 0; i < CR; i++) {
      f.x0[i][0] = __ldg(l_x0 + xoff + i * 8);
      f.x0[i][1] = __ldg(l_x0 + xoff + i * 8 + 4);
    }
    if (l_nb >= 2) {
#pragma unroll
      for (int i = 0; i < CR; i++) {
        f.x1[i][0] = __ldg(l_x1 + xoff + i * 8);
        f.x1[i][1] = __ldg(l_x1 + xoff + i * 8 + 4);
      }
    }
    if (l_nb >= 3) {
#pragma unroll
      for (int i = 0; i < CR; i++) {
        f.x2[i][0] = __ldg(l_x2 + xoff + i * 8);
        f.x2[i][1] = __ldg(l_x2 + xoff + i * 8 + 4);
      }
    }
    if (l_nb >= 4) {
#pragma unroll
      for (int i = 0; i < CR; i++) {
        f.x3[i][0] = __ldg(l_x3 + xoff + i * 8);
        f.x3[i][1] = __ldg(l_x3 + xoff + i * 8 + 4);
      }
    }
  };

  float acc0[4][4], acc1[4][4], acc2[4][4], acc3[4][4];
#pragma unroll
  for (int j = 0; j < 4; j++)
#pragma unroll
    for (int v = 0; v < 4; v++) {
      acc0[j][v] = 0.f; acc1[j][v] = 0.f; acc2[j][v] = 0.f; acc3[j][v] = 0.f;
    }

  auto act_pair = [&](int b, int pair, int nb) {
    constexpr int C4 = 16;
    const bool ok = eids[b] >= 0;
    const int r_lim = nb * 8;
    for (int task = lane; task < r_lim * C4; task += 32) {
      const int r = task / C4, c4 = task - r * C4;
      const int slot = sorted[b * BM + r];
      if (!ok || slot >= n_slots) continue;
      const int n = pair * 64 + 4 * c4;
      __nv_bfloat16 res[4];
      const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(part) + (int64_t)slot * N + n;
      const uint2 gv = __ldcg(reinterpret_cast<const uint2*>(p));
      const uint2 uv = __ldcg(reinterpret_cast<const uint2*>(p + NH));
      const float2 g0 = __bfloat1622float2(u2b(gv.x));
      const float2 g1 = __bfloat1622float2(u2b(gv.y));
      const float2 u0 = __bfloat1622float2(u2b(uv.x));
      const float2 u1 = __bfloat1622float2(u2b(uv.y));
      const float gg[4] = {g0.x, g0.y, g1.x, g1.y};
      const float uu[4] = {u0.x, u0.y, u1.x, u1.y};
#pragma unroll
      for (int i = 0; i < 4; i++) {
        const float gf = fminf(gg[i], limit);
        const float uf = fmaxf(fminf(uu[i], limit), -limit);
        const float sl = __bfloat162float(__float2bfloat16(gf / (1.0f + expf(-gf))));
        res[i] = __float2bfloat16(sl * uf);
      }
      *reinterpret_cast<uint2*>(aux + (int64_t)slot * NH + n) = *reinterpret_cast<const uint2*>(res);
    }
  };

  auto arrive = [&](int* cp, int need) {
    asm volatile("fence.acq_rel.gpu;\n" ::: "memory");
    __syncwarp();
    int last = 0;
    if (lane == 0) {
      uint32_t prev;
      asm volatile("atom.add.acq_rel.gpu.global.u32 %0, [%1], 1;\n"
                   : "=r"(prev) : "l"(cp) : "memory");
      last = ((int)prev == need - 1);
      if (last) *cp = 0;
    }
    return __shfl_sync(0xffffffffu, last, 0) != 0;
  };

  auto write_blk = [&](int b, int t0, bool ok, int m_off, float acc[4][4]) {
    const int s0 = sorted[b * BM + m_off + 2 * c];
    const int s1 = sorted[b * BM + m_off + 2 * c + 1];
    const bool v0 = ok && s0 < n_slots, v1 = ok && s1 < n_slots;
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int v = 0; v < 4; v++) acc[j][v] *= EPI;
    if constexpr (W13) {
      __nv_bfloat16* p0 = reinterpret_cast<__nv_bfloat16*>(part) + (int64_t)s0 * N + t0 * 64 + g;
      __nv_bfloat16* p1 = reinterpret_cast<__nv_bfloat16*>(part) + (int64_t)s1 * N + t0 * 64 + g;
#pragma unroll
      for (int j = 0; j < 4; j++)
#pragma unroll
        for (int h = 0; h < 2; h++) {
          if (v0) p0[16 * j + 8 * h] = __float2bfloat16(acc[j][2 * h]);
          if (v1) p1[16 * j + 8 * h] = __float2bfloat16(acc[j][2 * h + 1]);
        }
    } else {
      __nv_bfloat16* o0 = out + (int64_t)s0 * N + t0 * 64 + g;
      __nv_bfloat16* o1 = out + (int64_t)s1 * N + t0 * 64 + g;
      if (topk_w != nullptr) {
        const float w0 = v0 ? __bfloat162float(__float2bfloat16(topk_w[s0])) : 0.f;
        const float w1 = v1 ? __bfloat162float(__float2bfloat16(topk_w[s1])) : 0.f;
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
          for (int h = 0; h < 2; h++) {
            if (v0) o0[16 * j + 8 * h] = __float2bfloat16(__bfloat162float(__float2bfloat16(acc[j][2 * h])) * w0);
            if (v1) o1[16 * j + 8 * h] = __float2bfloat16(__bfloat162float(__float2bfloat16(acc[j][2 * h + 1])) * w1);
          }
      } else {
#pragma unroll
        for (int j = 0; j < 4; j++)
#pragma unroll
          for (int h = 0; h < 2; h++) {
            if (v0) o0[16 * j + 8 * h] = __float2bfloat16(acc[j][2 * h]);
            if (v1) o1[16 * j + 8 * h] = __float2bfloat16(acc[j][2 * h + 1]);
          }
      }
    }
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int v = 0; v < 4; v++) acc[j][v] = 0.f;
  };

  FragsBM32<CR> cur, nxt;
  grab();
  int c_item = l_item, c_ch = 0, c_nb = l_nb;
  if (l_item < items) load(ring0, cur);
  int par = 0;
  while (c_item < items) {
    cp_async_wait0();
    if (++l_ch == CH) grab();
    const int4* cs = par ? ring1 : ring0;
    if (l_item < items) load(par ? ring0 : ring1, nxt);
#pragma unroll
    for (int gi = 0; gi < CR / 2; gi++) {
      const uint32_t w0 = cur.s[gi].x, w1 = cur.s[gi].y;
      float flo[4], fhi[4];
      flo[0] = __uint_as_float((w0 << 23) & 0x7F800000u);
      fhi[0] = __uint_as_float((w0 << 7) & 0x7F800000u);
      flo[1] = __uint_as_float((w0 << 15) & 0x7F800000u);
      fhi[1] = __uint_as_float((w0 >> 1) & 0x7F800000u);
      flo[2] = __uint_as_float((w1 << 23) & 0x7F800000u);
      fhi[2] = __uint_as_float((w1 << 7) & 0x7F800000u);
      flo[3] = __uint_as_float((w1 << 15) & 0x7F800000u);
      fhi[3] = __uint_as_float((w1 >> 1) & 0x7F800000u);
      const int i0 = gi * 2, i1 = gi * 2 + 1;
      const uint32_t xb0_00 = b2u(__hmul2(u2b(cur.x0[i0][0]), u2b(XPRE)));
      const uint32_t xb0_01 = b2u(__hmul2(u2b(cur.x0[i0][1]), u2b(XPRE)));
      const uint32_t xb0_10 = b2u(__hmul2(u2b(cur.x0[i1][0]), u2b(XPRE)));
      const uint32_t xb0_11 = b2u(__hmul2(u2b(cur.x0[i1][1]), u2b(XPRE)));
      uint32_t xb1_00 = 0u, xb1_01 = 0u, xb1_10 = 0u, xb1_11 = 0u;
      uint32_t xb2_00 = 0u, xb2_01 = 0u, xb2_10 = 0u, xb2_11 = 0u;
      uint32_t xb3_00 = 0u, xb3_01 = 0u, xb3_10 = 0u, xb3_11 = 0u;
      if (c_nb >= 2) {
        xb1_00 = b2u(__hmul2(u2b(cur.x1[i0][0]), u2b(XPRE)));
        xb1_01 = b2u(__hmul2(u2b(cur.x1[i0][1]), u2b(XPRE)));
        xb1_10 = b2u(__hmul2(u2b(cur.x1[i1][0]), u2b(XPRE)));
        xb1_11 = b2u(__hmul2(u2b(cur.x1[i1][1]), u2b(XPRE)));
      }
      if (c_nb >= 3) {
        xb2_00 = b2u(__hmul2(u2b(cur.x2[i0][0]), u2b(XPRE)));
        xb2_01 = b2u(__hmul2(u2b(cur.x2[i0][1]), u2b(XPRE)));
        xb2_10 = b2u(__hmul2(u2b(cur.x2[i1][0]), u2b(XPRE)));
        xb2_11 = b2u(__hmul2(u2b(cur.x2[i1][1]), u2b(XPRE)));
      }
      if (c_nb >= 4) {
        xb3_00 = b2u(__hmul2(u2b(cur.x3[i0][0]), u2b(XPRE)));
        xb3_01 = b2u(__hmul2(u2b(cur.x3[i0][1]), u2b(XPRE)));
        xb3_10 = b2u(__hmul2(u2b(cur.x3[i1][0]), u2b(XPRE)));
        xb3_11 = b2u(__hmul2(u2b(cur.x3[i1][1]), u2b(XPRE)));
      }
      const int4 wv0 = cs[i0 * 32];
      const int4 wv1 = cs[i1 * 32];
      const uint32_t* q0 = reinterpret_cast<const uint32_t*>(&wv0);
      const uint32_t* q1 = reinterpret_cast<const uint32_t*>(&wv1);
#pragma unroll
      for (int j = 0; j < 4; j++) {
        float t0[4], t1[4], t2[4], t3[4];
        uint32_t a0, a1, a2, a3;
        deq_raw<DQ>(q0[j], a0, a1, a2, a3);
        mma_bf16_z(t0, a0, a1, a2, a3, xb0_00, xb0_01);
        if (c_nb >= 2) mma_bf16_z(t1, a0, a1, a2, a3, xb1_00, xb1_01);
        if (c_nb >= 3) mma_bf16_z(t2, a0, a1, a2, a3, xb2_00, xb2_01);
        if (c_nb >= 4) mma_bf16_z(t3, a0, a1, a2, a3, xb3_00, xb3_01);
        deq_raw<DQ>(q1[j], a0, a1, a2, a3);
        mma_bf16(t0, a0, a1, a2, a3, xb0_10, xb0_11);
        if (c_nb >= 2) mma_bf16(t1, a0, a1, a2, a3, xb1_10, xb1_11);
        if (c_nb >= 3) mma_bf16(t2, a0, a1, a2, a3, xb2_10, xb2_11);
        if (c_nb >= 4) mma_bf16(t3, a0, a1, a2, a3, xb3_10, xb3_11);
        acc0[j][0] = fmaf(t0[0], flo[j], acc0[j][0]);
        acc0[j][1] = fmaf(t0[1], flo[j], acc0[j][1]);
        acc0[j][2] = fmaf(t0[2], fhi[j], acc0[j][2]);
        acc0[j][3] = fmaf(t0[3], fhi[j], acc0[j][3]);
        if (c_nb >= 2) {
          acc1[j][0] = fmaf(t1[0], flo[j], acc1[j][0]);
          acc1[j][1] = fmaf(t1[1], flo[j], acc1[j][1]);
          acc1[j][2] = fmaf(t1[2], fhi[j], acc1[j][2]);
          acc1[j][3] = fmaf(t1[3], fhi[j], acc1[j][3]);
        }
        if (c_nb >= 3) {
          acc2[j][0] = fmaf(t2[0], flo[j], acc2[j][0]);
          acc2[j][1] = fmaf(t2[1], flo[j], acc2[j][1]);
          acc2[j][2] = fmaf(t2[2], fhi[j], acc2[j][2]);
          acc2[j][3] = fmaf(t2[3], fhi[j], acc2[j][3]);
        }
        if (c_nb >= 4) {
          acc3[j][0] = fmaf(t3[0], flo[j], acc3[j][0]);
          acc3[j][1] = fmaf(t3[1], flo[j], acc3[j][1]);
          acc3[j][2] = fmaf(t3[2], fhi[j], acc3[j][2]);
          acc3[j][3] = fmaf(t3[3], fhi[j], acc3[j][3]);
        }
      }
    }
    if (++c_ch == CH) {
      int b, ks, t0;
      split(c_item, b, ks, t0);
      const bool ok = eids[b] >= 0;
      write_blk(b, t0, ok, 0, acc0);
      if (c_nb >= 2) write_blk(b, t0, ok, 8, acc1);
      if (c_nb >= 3) write_blk(b, t0, ok, 16, acc2);
      if (c_nb >= 4) write_blk(b, t0, ok, 24, acc3);
      if constexpr (W13) {
        if (fuse) {
          const int pair = t0 % HP;
          if (arrive(sync + SYNC_W13 + b * HP + pair, 2 * KS)) act_pair(b, pair, c_nb);
        }
      }
      c_ch = 0;
      c_item = l_item;
      c_nb = l_nb;
    }
    cur = nxt;
    par ^= 1;
  }
  cp_async_wait0();
}

template <int R, int CR, int KK, int NN, bool W13, bool STATIC_SCHED = true, int MIN_BLK = 3>
static int64_t launch_bm32(at::Tensor const& a, at::Tensor const& w, at::Tensor const& s,
                           at::Tensor const& sorted, at::Tensor const& eids,
                           at::Tensor const& ntpp, at::Tensor const& topk_w, int64_t topk,
                           int64_t n_slots, bool fuse, double limit,
                           at::Tensor& ctr, at::Tensor& sync, at::Tensor& out, at::Tensor& aux) {
  constexpr int T = WARPS * 32;
  constexpr int SMEM = WARPS * 2 * CR * 32 * (int)sizeof(int4);
  constexpr int BM = 32;
  constexpr int KS = (KK / 16) / R;
  constexpr int TG = NN / 64;
  auto kern = mxfp4_dec2_bm32_gemm<3, R, CR, KK, NN, W13, STATIC_SCHED, MIN_BLK, true>;
  const int occ = device_launch_state([&] {
    C10_CUDA_CHECK(cudaFuncSetAttribute(kern, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
    int n = 0;
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, kern, T, SMEM));
    return n;
  });
  const int64_t max_blk = std::min<int64_t>(sorted.numel() / BM, n_slots);
  const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
  const int64_t max_items = std::max<int64_t>(1, max_blk) * KS * TG;
  const int64_t grid = std::min<int64_t>((max_items + WARPS - 1) / WARPS, (int64_t)sms * occ);
  if (grid > 0)
    kern<<<grid, T, SMEM, at::cuda::getCurrentCUDAStream()>>>(
        (const __nv_bfloat16*)a.data_ptr(), a.stride(0), (const int4*)w.data_ptr(),
        (const uint8_t*)s.data_ptr(), sorted.data_ptr<int32_t>(), eids.data_ptr<int32_t>(),
        ntpp.data_ptr<int32_t>(), topk_w.numel() > 0 ? topk_w.data_ptr<float>() : nullptr,
        (int)topk, (int)n_slots, W13 ? ctr.data_ptr<int32_t>() : ctr.data_ptr<int32_t>() + 1,
        W13 ? ctr.data_ptr<int32_t>() + 1 : ctr.data_ptr<int32_t>(),
        W13 ? out.data_ptr<float>() : nullptr, W13 ? nullptr : (__nv_bfloat16*)out.data_ptr(),
        fuse ? 1 : 0, (float)limit, sync.data_ptr<int32_t>(),
        fuse ? (__nv_bfloat16*)aux.data_ptr() : nullptr);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return KS;
}

int64_t dsv4_mxfp4_gemm_bm_ep(
    at::Tensor const& a, at::Tensor const& w, at::Tensor const& s,
    at::Tensor const& sorted, at::Tensor const& eids, at::Tensor const& ntpp,
    at::Tensor const& topk_w, int64_t topk, int64_t n_slots, int64_t K, int64_t N,
    bool w13, int64_t bm, int64_t cfg, bool fuse, double limit, int64_t sum_order,
    at::Tensor& ctr, at::Tensor& sync, at::Tensor& out, at::Tensor& aux,
    c10::optional<at::Tensor> const& topk_ids, c10::optional<at::Tensor> const& expert_map,
    int64_t global_E) {
  TORCH_CHECK(a.is_cuda() && a.dim() == 2 && a.scalar_type() == at::kBFloat16 &&
              a.stride(1) == 1 && a.stride(0) >= K && a.stride(0) % 2 == 0 &&
              reinterpret_cast<uintptr_t>(a.data_ptr()) % 4 == 0, "bad BM activations");
  TORCH_CHECK((bm == 16 || bm == 32) && K > 0 && K <= 5120 && N > 0 && N <= 5120 &&
              topk > 0 && n_slots >= topk && n_slots <= INT_MAX / 5120 &&
              sum_order >= 0 && sum_order <= 2, "bad BM dimensions");
  for (const auto* t : {&w, &s, &sorted, &eids, &ntpp, &topk_w})
    TORCH_CHECK(t->device() == a.device() && t->is_contiguous(), "bad BM input layout");
  for (auto* t : {&ctr, &sync, &out, &aux})
    TORCH_CHECK(t->device() == a.device() && t->is_contiguous(), "bad BM output layout");
  TORCH_CHECK(w.dim() == 3 && w.size(0) > 0 && w.scalar_type() == at::kInt &&
              reinterpret_cast<uintptr_t>(w.data_ptr()) % 16 == 0 &&
              s.scalar_type() == at::kByte && topk_w.scalar_type() == at::kFloat &&
              (!topk_w.numel() || topk_w.numel() >= n_slots) &&
              sorted.scalar_type() == at::kInt && eids.scalar_type() == at::kInt &&
              ntpp.scalar_type() == at::kInt && ntpp.numel() >= 1 &&
              sorted.numel() >= ((n_slots + bm - 1) / bm) * bm &&
              eids.numel() >= sorted.numel() / bm &&
              ctr.scalar_type() == at::kInt && sync.scalar_type() == at::kInt &&
              out.scalar_type() == (w13 ? at::kFloat : at::kBFloat16) &&
              (!fuse || aux.scalar_type() == at::kBFloat16), "bad BM tensor type or capacity");
  const bool pgu = bm == 16 && w13 && cfg >= 18 && cfg <= 23;
  TORCH_CHECK(!pgu || fuse, "paired gate/up requires fused output");
  if (topk_ids && topk_ids->defined())
    TORCH_CHECK(topk_ids->device() == a.device() && topk_ids->is_contiguous() &&
                (topk_ids->scalar_type() == at::kInt || topk_ids->scalar_type() == at::kLong) &&
                topk_ids->numel() >= n_slots && global_E > 0 && global_E <= INT_MAX, "bad BM ids");
  if (expert_map && expert_map->defined())
    TORCH_CHECK(topk_ids && topk_ids->defined() && expert_map->device() == a.device() &&
                expert_map->is_contiguous() && expert_map->scalar_type() == at::kInt &&
                expert_map->numel() >= global_E, "bad BM expert map");
  const at::cuda::OptionalCUDAGuard guard(a.device());
  const void* topk_ids_raw = nullptr;
  bool topk_i64 = false;
  if (topk_ids.has_value() && topk_ids->defined()) {
    topk_i64 = topk_ids->scalar_type() == at::kLong;
    topk_ids_raw = topk_ids->data_ptr();
  }
  const int32_t* emap_ptr = nullptr;
  if (expert_map.has_value() && expert_map->defined()) {
    emap_ptr = expert_map->data_ptr<int32_t>();
  }
  TORCH_CHECK(topk > 0 && n_slots >= 0 && n_slots % topk == 0 &&
              a.size(1) == K && a.size(0) == (w13 ? n_slots / topk : n_slots) &&
              w.numel() == w.size(0)*K*N/8 && s.numel() == w.size(0)*K*N/32 &&
              (pgu || out.numel() >= n_slots*N) &&
              ctr.numel() >= 2 && (!fuse || pgu || sync.numel() >= 128 + n_slots*(N/128)) &&
              (!fuse || aux.numel() >= (w13 ? n_slots*N/2 : n_slots/topk*N)),
              "bad BM buffers");
  // Stream-ordered reset also permits standalone dynamic W2 launches.
  C10_CUDA_CHECK(cudaMemsetAsync(ctr.data_ptr<int32_t>() + (w13 ? 0 : 1), 0,
                                 sizeof(int32_t), at::cuda::getCurrentCUDAStream()));
  if (bm == 16 && w13 && K == 5120 && N == 1152) {
    TORCH_CHECK(fuse && cfg == 20, "TP4 BM16 requires fused cfg 20");
    return launch_bm16_pgu<4, 5120, 1152, true, 2>(a,w,s,sorted,eids,ntpp,topk,n_slots,limit,ctr,aux);
  }
  if (bm == 16 && !w13 && K == 576 && N == 5120) {
    TORCH_CHECK(!fuse && cfg == 14, "TP4 BM16 requires separate reduction");
    return launch_bm16<36, 6, 576, 5120, false, false, 3>(a,w,s,sorted,eids,ntpp,topk_w,topk,n_slots,fuse,limit,sum_order,ctr,sync,out,aux,topk_ids_raw,topk_i64,emap_ptr,global_E);
  }
  if (bm == 32) {
    TORCH_CHECK((w13 && K == 5120 && N == 4608) || (!w13 && K == 2304 && N == 5120), "bm32 shape");
    if (w13) {
      if (cfg == 14) return launch_bm32<320, 2, 5120, 4608, true, false, 3>(a,w,s,sorted,eids,ntpp,topk_w,topk,n_slots,fuse,limit,ctr,sync,out,aux);
      if (cfg == 15) return launch_bm32<320, 2, 5120, 4608, true, true, 3>(a,w,s,sorted,eids,ntpp,topk_w,topk,n_slots,fuse,limit,ctr,sync,out,aux);
      return launch_bm32<320, 2, 5120, 4608, true, true, 2>(a,w,s,sorted,eids,ntpp,topk_w,topk,n_slots,fuse,limit,ctr,sync,out,aux);
    } else {
      if (cfg == 13) return launch_bm32<144, 2, 2304, 5120, false, true, 3>(a,w,s,sorted,eids,ntpp,topk_w,topk,n_slots,fuse,limit,ctr,sync,out,aux);
      if (cfg == 14) return launch_bm32<144, 2, 2304, 5120, false, false, 3>(a,w,s,sorted,eids,ntpp,topk_w,topk,n_slots,fuse,limit,ctr,sync,out,aux);
      return launch_bm32<144, 4, 2304, 5120, false, true, 2>(a,w,s,sorted,eids,ntpp,topk_w,topk,n_slots,fuse,limit,ctr,sync,out,aux);
    }
  }
  TORCH_CHECK(bm == 16 && ((w13 && K == 5120 && N == 4608) || (!w13 && K == 2304 && N == 5120)), "bm16 shape");
  if (w13) {
    // cfg 18/19: Zero-part, zero-atomic PAIRED_GU KS=1 (CR=2, static/dynamic)
    if (cfg == 18) return launch_bm16_pgu<2, 5120, 4608, true, 3>(a,w,s,sorted,eids,ntpp,topk,n_slots,limit,ctr,aux);
    if (cfg == 19) return launch_bm16_pgu<2, 5120, 4608, false, 3>(a,w,s,sorted,eids,ntpp,topk,n_slots,limit,ctr,aux);
    // Wave 53: PAIRED_GU CR=4 (0-part, 0-fence, full SM80 HBM latency hiding) & CR=8 BF16_PART
    if (cfg == 20) return launch_bm16_pgu<4, 5120, 4608, true, 2>(a,w,s,sorted,eids,ntpp,topk,n_slots,limit,ctr,aux);
    if (cfg == 21) return launch_bm16_pgu<4, 5120, 4608, false, 2>(a,w,s,sorted,eids,ntpp,topk,n_slots,limit,ctr,aux);
    if (cfg == 22) return launch_bm16_pgu<4, 5120, 4608, true, 3>(a,w,s,sorted,eids,ntpp,topk,n_slots,limit,ctr,aux);
    if (cfg == 23) return launch_bm16_pgu<4, 5120, 4608, false, 3>(a,w,s,sorted,eids,ntpp,topk,n_slots,limit,ctr,aux);
    if (cfg == 24) return launch_bm16<320, 8, 5120, 4608, true, false, 3, true>(a,w,s,sorted,eids,ntpp,topk_w,topk,n_slots,fuse,limit,sum_order,ctr,sync,out,aux,topk_ids_raw,topk_i64,emap_ptr,global_E);
    if (cfg == 25) return launch_bm16<320, 8, 5120, 4608, true, true, 3, true>(a,w,s,sorted,eids,ntpp,topk_w,topk,n_slots,fuse,limit,sum_order,ctr,sync,out,aux,topk_ids_raw,topk_i64,emap_ptr,global_E);
    // cfg 0: KS=2 CR=2 static (occ=5), cfg 1: KS=2 CR=4 static (occ=4),
    // cfg 2: KS=4 CR=2 static (occ=5), cfg 3: KS=4 CR=2 dynamic (occ=5)
    if (cfg == 0) return launch_bm16<160, 2, 5120, 4608, true, true, 5>(a,w,s,sorted,eids,ntpp,topk_w,topk,n_slots,fuse,limit,sum_order,ctr,sync,out,aux,topk_ids_raw,topk_i64,emap_ptr,global_E);
    if (cfg == 1) return launch_bm16<160, 4, 5120, 4608, true, true, 4>(a,w,s,sorted,eids,ntpp,topk_w,topk,n_slots,fuse,limit,sum_order,ctr,sync,out,aux,topk_ids_raw,topk_i64,emap_ptr,global_E);
    if (cfg == 10) return launch_bm16<160, 4, 5120, 4608, true, true, 3, false>(a,w,s,sorted,eids,ntpp,topk_w,topk,n_slots,fuse,limit,sum_order,ctr,sync,out,aux,topk_ids_raw,topk_i64,emap_ptr,global_E);
    if (cfg == 11) return launch_bm16<160, 4, 5120, 4608, true, false, 3, false>(a,w,s,sorted,eids,ntpp,topk_w,topk,n_slots,fuse,limit,sum_order,ctr,sync,out,aux,topk_ids_raw,topk_i64,emap_ptr,global_E);
    if (cfg == 12) return launch_bm16<160, 4, 5120, 4608, true, false, 4, false>(a,w,s,sorted,eids,ntpp,topk_w,topk,n_slots,fuse,limit,sum_order,ctr,sync,out,aux,topk_ids_raw,topk_i64,emap_ptr,global_E);
    if (cfg == 13) return launch_bm16<320, 4, 5120, 4608, true, false, 3, false>(a,w,s,sorted,eids,ntpp,topk_w,topk,n_slots,fuse,limit,sum_order,ctr,sync,out,aux,topk_ids_raw,topk_i64,emap_ptr,global_E);
    if (cfg == 14) return launch_bm16<320, 4, 5120, 4608, true, false, 3, true>(a,w,s,sorted,eids,ntpp,topk_w,topk,n_slots,fuse,limit,sum_order,ctr,sync,out,aux,topk_ids_raw,topk_i64,emap_ptr,global_E);
    if (cfg == 15) return launch_bm16<320, 4, 5120, 4608, true, true, 3, true>(a,w,s,sorted,eids,ntpp,topk_w,topk,n_slots,fuse,limit,sum_order,ctr,sync,out,aux,topk_ids_raw,topk_i64,emap_ptr,global_E);
    if (cfg == 16) return launch_bm16<80, 4, 5120, 4608, true, false, 3, false>(a,w,s,sorted,eids,ntpp,topk_w,topk,n_slots,fuse,limit,sum_order,ctr,sync,out,aux,topk_ids_raw,topk_i64,emap_ptr,global_E);
    if (cfg == 17) return launch_bm16<320, 4, 5120, 4608, true, false, 4, true>(a,w,s,sorted,eids,ntpp,topk_w,topk,n_slots,fuse,limit,sum_order,ctr,sync,out,aux,topk_ids_raw,topk_i64,emap_ptr,global_E);
    if (cfg == 2) return launch_bm16<80, 2, 5120, 4608, true, true, 5>(a,w,s,sorted,eids,ntpp,topk_w,topk,n_slots,fuse,limit,sum_order,ctr,sync,out,aux,topk_ids_raw,topk_i64,emap_ptr,global_E);
    return launch_bm16<80, 2, 5120, 4608, true, false, 5>(a,w,s,sorted,eids,ntpp,topk_w,topk,n_slots,fuse,limit,sum_order,ctr,sync,out,aux,topk_ids_raw,topk_i64,emap_ptr,global_E);
  } else {
    // cfg 0: KS=1 CR=2 static (occ=5), cfg 1: KS=1 CR=4 static (occ=4), cfg 2: KS=1 CR=2 dynamic
    if (cfg == 0) return launch_bm16<144, 2, 2304, 5120, false, true, 5>(a,w,s,sorted,eids,ntpp,topk_w,topk,n_slots,fuse,limit,sum_order,ctr,sync,out,aux,topk_ids_raw,topk_i64,emap_ptr,global_E);
    if (cfg == 1) return launch_bm16<144, 4, 2304, 5120, false, true, 4>(a,w,s,sorted,eids,ntpp,topk_w,topk,n_slots,fuse,limit,sum_order,ctr,sync,out,aux,topk_ids_raw,topk_i64,emap_ptr,global_E);
    if (cfg == 10) return launch_bm16<144, 4, 2304, 5120, false, true, 3, false>(a,w,s,sorted,eids,ntpp,topk_w,topk,n_slots,fuse,limit,sum_order,ctr,sync,out,aux,topk_ids_raw,topk_i64,emap_ptr,global_E);
    if (cfg == 11) return launch_bm16<144, 4, 2304, 5120, false, false, 3, false>(a,w,s,sorted,eids,ntpp,topk_w,topk,n_slots,fuse,limit,sum_order,ctr,sync,out,aux,topk_ids_raw,topk_i64,emap_ptr,global_E);
    if (cfg == 12) return launch_bm16<144, 4, 2304, 5120, false, false, 4, false>(a,w,s,sorted,eids,ntpp,topk_w,topk,n_slots,fuse,limit,sum_order,ctr,sync,out,aux,topk_ids_raw,topk_i64,emap_ptr,global_E);
    if (cfg == 13) return launch_bm16<144, 6, 2304, 5120, false, true, 3, false>(a,w,s,sorted,eids,ntpp,topk_w,topk,n_slots,fuse,limit,sum_order,ctr,sync,out,aux,topk_ids_raw,topk_i64,emap_ptr,global_E);
    if (cfg == 14) return launch_bm16<144, 6, 2304, 5120, false, false, 3, false>(a,w,s,sorted,eids,ntpp,topk_w,topk,n_slots,fuse,limit,sum_order,ctr,sync,out,aux,topk_ids_raw,topk_i64,emap_ptr,global_E);
    return launch_bm16<144, 2, 2304, 5120, false, false, 5>(a,w,s,sorted,eids,ntpp,topk_w,topk,n_slots,fuse,limit,sum_order,ctr,sync,out,aux,topk_ids_raw,topk_i64,emap_ptr,global_E);
  }
}

// ---- Wave 35a: EP-aware fast moe_sum + optional fused shared_output add ----
// Grid = (M, 4), Block = 160 threads (1280 BF16 per CTA = 5120 / 4).
// Reads ONLY local-EP slots (~1.0/6 in EP=6) instead of all 6 topk slots!
__global__ void dsv4_moe_sum_ep_kern(
    const __nv_bfloat16* __restrict__ inp,   // [M * topk, 5120]
    const void* __restrict__ topk_ids_raw,   // [M, topk] int32 or int64
    bool topk_i64,
    const int32_t* __restrict__ expert_map,  // [global_E] or nullptr
    const __nv_bfloat16* __restrict__ bias,  // [M, 5120] or nullptr
    __nv_bfloat16* __restrict__ out,         // [M, 5120]
    int topk, int global_E, int local_E) {
  const int m = blockIdx.x;
  const int chunk = blockIdx.y;  // 0..3 -> 1280 elems each
  const int tid = threadIdx.x;   // 0..159 -> 8 elems (16B) each
  __shared__ int s_ks[8];
  __shared__ int s_nk;
  if (tid == 0) {
    int nk = 0;
#pragma unroll
    for (int k = 0; k < 8; k++) {
      if (k < topk) {
        const int64_t idx = (int64_t)m * topk + k;
        const int64_t eid = topk_i64
            ? __ldg(reinterpret_cast<const int64_t*>(topk_ids_raw) + idx)
            : (int64_t)__ldg(reinterpret_cast<const int32_t*>(topk_ids_raw) + idx);
        if (eid >= 0 && eid < global_E) {
          const int le = expert_map != nullptr ? __ldg(expert_map + eid) : (int)eid;
          if (le >= 0 && le < local_E) s_ks[nk++] = k;
        }
      }
    }
    s_nk = nk;
  }
  __syncthreads();
  const int nk = s_nk;
  const int col8 = chunk * 160 + tid;  // index in units of 8 BF16 (int4)
  float acc[8];
  if (bias != nullptr) {
    const int4 bv = __ldg(reinterpret_cast<const int4*>(bias + (int64_t)m * 5120) + col8);
    const uint32_t* bu = reinterpret_cast<const uint32_t*>(&bv);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float2 f = __bfloat1622float2(u2b(bu[i]));
      acc[2 * i] = f.x;
      acc[2 * i + 1] = f.y;
    }
  } else {
#pragma unroll
    for (int i = 0; i < 8; i++) acc[i] = 0.f;
  }
  const int4* row_base = reinterpret_cast<const int4*>(inp + (int64_t)m * topk * 5120) + col8;
  for (int j = 0; j < nk; j++) {
    const int k = s_ks[j];
    const int4 v = __ldg(row_base + (int64_t)k * 640);
    const uint32_t* vu = reinterpret_cast<const uint32_t*>(&v);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      float2 f = __bfloat1622float2(u2b(vu[i]));
      acc[2 * i] += f.x;
      acc[2 * i + 1] += f.y;
    }
  }
  int4 ov;
  uint32_t* ou = reinterpret_cast<uint32_t*>(&ov);
#pragma unroll
  for (int i = 0; i < 4; i++) {
    ou[i] = b2u(__floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]));
  }
  reinterpret_cast<int4*>(out + (int64_t)m * 5120)[col8] = ov;
}

void dsv4_moe_sum_ep(
    at::Tensor const& inp, at::Tensor const& topk_ids,
    c10::optional<at::Tensor> const& expert_map,
    c10::optional<at::Tensor> const& bias,
    at::Tensor& out, int64_t global_E, int64_t local_E) {
  const at::cuda::OptionalCUDAGuard guard(inp.device());
  const int M = out.size(0);
  const int topk = topk_ids.size(1);
  TORCH_CHECK(out.size(1) == 5120 && topk <= 8, "moe_sum_ep shape");
  const bool topk_i64 = topk_ids.scalar_type() == at::kLong;
  const int32_t* emap = (expert_map.has_value() && expert_map->defined())
      ? expert_map->data_ptr<int32_t>() : nullptr;
  const __nv_bfloat16* bptr = (bias.has_value() && bias->defined())
      ? (const __nv_bfloat16*)bias->data_ptr() : nullptr;
  dim3 grid(M, 4);
  dsv4_moe_sum_ep_kern<<<grid, 160, 0, at::cuda::getCurrentCUDAStream()>>>(
      (const __nv_bfloat16*)inp.data_ptr(), topk_ids.data_ptr(), topk_i64, emap, bptr,
      (__nv_bfloat16*)out.data_ptr(), topk, (int)global_E, (int)local_E);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// ---- Wave 35a: Fast 4us single-CTA deterministic align for BM=8/16/32 (slots <= 4096) ----
__global__ void dsv4_align_bm_ep_kern(
    const int32_t* __restrict__ topk_ids, const int32_t* __restrict__ expert_map,
    int slots, int global_E, int local_E, int bs,
    int32_t* __restrict__ sorted, int32_t* __restrict__ eids, int32_t* __restrict__ ntpp) {
  __shared__ int cnt[512];
  __shared__ int cur[512];
  __shared__ int s_total_pad;
  const int tid = threadIdx.x;
  for (int i = tid; i < local_E; i += blockDim.x) cnt[i] = 0;
  __syncthreads();
  for (int i = tid; i < slots; i += blockDim.x) {
    int g = topk_ids[i];
    if (g >= 0 && g < global_E) {
      int le = expert_map != nullptr ? expert_map[g] : g;
      if (le >= 0 && le < local_E) atomicAdd(&cnt[le], 1);
    }
  }
  __syncthreads();
  if (tid == 0) {
    int pos = 0;
    for (int e = 0; e < local_E; e++) {
      int c = cnt[e];
      if (c > 0) {
        int nb = (c + bs - 1) / bs;
        cur[e] = pos;
        for (int b = 0; b < nb; b++) eids[(pos / bs) + b] = e;
        pos += nb * bs;
      } else {
        cur[e] = -1;
      }
    }
    s_total_pad = pos;
    ntpp[0] = pos;
  }
  __syncthreads();
  const int total_pad = s_total_pad;
  for (int i = tid; i < total_pad; i += blockDim.x) sorted[i] = slots;
  __syncthreads();
  for (int i = tid; i < slots; i += blockDim.x) {
    int g = topk_ids[i];
    if (g >= 0 && g < global_E) {
      int le = expert_map != nullptr ? expert_map[g] : g;
      if (le >= 0 && le < local_E) {
        int p = atomicAdd(&cur[le], 1);
        sorted[p] = i;
      }
    }
  }
}

void dsv4_align_bm_ep(
    at::Tensor const& topk_ids, c10::optional<at::Tensor> const& expert_map,
    int64_t global_E, int64_t local_E, int64_t bs,
    at::Tensor& sorted, at::Tensor& eids, at::Tensor& ntpp) {
  TORCH_CHECK(topk_ids.is_cuda() && topk_ids.is_contiguous() &&
              topk_ids.scalar_type() == at::kInt && topk_ids.numel() <= 4096 &&
              global_E > 0 && global_E <= INT_MAX, "bad align ids");
  for (auto* t : {&sorted, &eids, &ntpp})
    TORCH_CHECK(t->device() == topk_ids.device() && t->is_contiguous() &&
                t->scalar_type() == at::kInt, "bad align output");
  if (expert_map && expert_map->defined())
    TORCH_CHECK(expert_map->device() == topk_ids.device() && expert_map->is_contiguous() &&
                expert_map->scalar_type() == at::kInt && expert_map->numel() >= global_E,
                "bad align expert map");
  const at::cuda::OptionalCUDAGuard guard(topk_ids.device());
  const int slots = topk_ids.numel();
  TORCH_CHECK(local_E > 0 && local_E <= 512 && slots <= 4096 && (bs == 8 || bs == 16 || bs == 32) && sorted.numel() >= slots + local_E * (bs-1) && eids.numel() >= (slots + local_E * (bs-1))/bs && ntpp.numel() >= 1, "align_bm_ep bounds");
  const int32_t* emap = (expert_map.has_value() && expert_map->defined())
      ? expert_map->data_ptr<int32_t>() : nullptr;
  dsv4_align_bm_ep_kern<<<1, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      topk_ids.data_ptr<int32_t>(), emap, slots, (int)global_E, (int)local_E, (int)bs,
      sorted.data_ptr<int32_t>(), eids.data_ptr<int32_t>(), ntpp.data_ptr<int32_t>());
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}



int64_t dsv4_mxfp4_abi2() { return 1; }

TORCH_LIBRARY(_dsv4_moe2, m) {
  m.def(
      "gemm(Tensor a, Tensor w, Tensor s, Tensor sorted, Tensor eids, Tensor ntpp, "
      "Tensor topk_w, int topk, int n_slots, int K, int N, bool w13, int cfg, int dq, "
      "bool fuse, float limit, int sum_order, Tensor(c!) ctr, Tensor(d!) sync, "
      "Tensor(o!) out, Tensor(x!) aux) -> int");
  m.def(
      "gemm_ep(Tensor a, Tensor w, Tensor s, Tensor sorted, Tensor eids, Tensor ntpp, "
      "Tensor topk_w, int topk, int n_slots, int K, int N, bool w13, int cfg, int dq, "
      "bool fuse, float limit, int sum_order, Tensor(c!) ctr, Tensor(d!) sync, "
      "Tensor(o!) out, Tensor(x!) aux, Tensor? topk_ids, Tensor? expert_map, "
      "int global_E) -> int");
  m.def("align(Tensor ids, int E, int BS, Tensor(a!) sorted, Tensor(b!) eids, "
        "Tensor(c!) ntpp) -> ()");
  m.def("align_ep(Tensor ids, Tensor? expert_map, int global_E, int local_E, int BS, "
        "Tensor(a!) sorted, Tensor(b!) eids, Tensor(c!) ntpp) -> ()");
  m.def("gemm_bm_ep(Tensor a, Tensor w, Tensor s, Tensor sorted, Tensor eids, Tensor ntpp, Tensor topk_w, int topk, int n_slots, int K, int N, bool w13, int bm, int cfg, bool fuse, float limit, int sum_order, Tensor(c!) ctr, Tensor(d!) sync, Tensor(o!) out, Tensor(x!) aux, Tensor? topk_ids, Tensor? expert_map, int global_E) -> int");
  m.def("moe_sum_ep(Tensor inp, Tensor topk_ids, Tensor? expert_map, Tensor? bias, Tensor(o!) out, int global_E, int local_E) -> ()");
  m.def("align_bm_ep(Tensor topk_ids, Tensor? expert_map, int global_E, int local_E, int bs, Tensor(s!) sorted, Tensor(e!) eids, Tensor(n!) ntpp) -> ()");
  m.def("abi() -> int");
}

TORCH_LIBRARY_IMPL(_dsv4_moe2, CUDA, m) {
  m.impl("gemm", &dsv4_mxfp4_gemm2);
  m.impl("gemm_ep", &dsv4_mxfp4_gemm2_ep);
  m.impl("align", &dsv4_det_align);
  m.impl("align_ep", &dsv4_det_align_ep);
  m.impl("gemm_bm_ep", &dsv4_mxfp4_gemm_bm_ep);
  m.impl("moe_sum_ep", &dsv4_moe_sum_ep);
  m.impl("align_bm_ep", &dsv4_align_bm_ep);
}
TORCH_LIBRARY_IMPL(_dsv4_moe2, CompositeExplicitAutograd, m) {
  m.impl("abi", &dsv4_mxfp4_abi2);
}
