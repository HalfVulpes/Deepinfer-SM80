// SPDX-License-Identifier: Apache-2.0
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/library.h>

#include <cstdint>
#include <c10/cuda/CUDAException.h>
#include <mutex>
#include <unordered_map>

namespace dsv41_r2 {

// CUDA function attributes and occupancy are device-specific.
template <auto Kernel, int Bytes, int Threads = 0>
int configure_kernel() {
  static std::mutex lock;
  static std::unordered_map<int, int> occupancy;
  const int device = c10::cuda::current_device();
  std::lock_guard<std::mutex> guard(lock);
  auto it = occupancy.find(device);
  if (it != occupancy.end()) return it->second;
  C10_CUDA_CHECK(cudaFuncSetAttribute(Kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, Bytes));
  int n = 0;
  if constexpr (Threads > 0) {
    C10_CUDA_CHECK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&n, Kernel, Threads, Bytes));
  }
  occupancy.emplace(device, n);
  return n;
}

// ============================================================================
// 1. Single-CTA Shared-Memory Deterministic MoE Align (S <= 4096, E <= 1024)
//    Bitwise identical to _moe_align_block_size_deterministic, ~3 us at M=192!
// ============================================================================
template <typename IdT>
__global__ void __launch_bounds__(1024) det_align_v2_kernel(
    const IdT* __restrict__ ids,
    const int32_t* __restrict__ emap,
    int S,
    int global_e,
    int local_e,
    int BS,
    int32_t* __restrict__ sorted,
    int cap,
    int32_t* __restrict__ eids,
    int nb,
    int32_t* __restrict__ ntpp) {
  alignas(16) __shared__ int16_t sid[4096];
  alignas(16) __shared__ int32_t s_sorted[4096];
  __shared__ int cnt[1024];
  __shared__ int sblk[1024];
  __shared__ int s_off[1024];
  __shared__ int wsum[32];
  __shared__ int s_nmed;
  __shared__ int s_nbig;
  __shared__ int med_e[4096 / 9];  // At least nine slots per medium expert.
  __shared__ int big_e[256];
  extern __shared__ int32_t dyn_big_buf[];  // [32][256] = 32 KB dynamic smem

  const int tid = threadIdx.x;
  cnt[tid] = 0;
  s_off[tid] = 0;
  if (tid == 0) {
    s_nmed = 0;
    s_nbig = 0;
  }
  __syncthreads();

  for (int i = tid; i < S; i += 1024) {
    const int64_t raw = static_cast<int64_t>(ids[i]);
    int e = -1;
    if (raw >= 0 && raw < global_e) {
      e = (emap != nullptr) ? emap[raw] : static_cast<int>(raw);
      if (e < 0 || e >= local_e) e = -1;
    }
    sid[i] = static_cast<int16_t>(e);
    if (e >= 0) atomicAdd(&cnt[e], 1);
  }
  const int s_pad = (S + 7) & ~7;
  for (int i = S + tid; i < s_pad; i += 1024) {
    sid[i] = -1;
  }
  __syncthreads();

  const int my_cnt = (tid < local_e) ? cnt[tid] : 0;
  const int myblk = (my_cnt + BS - 1) / BS;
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
    wsum[lane] = v;
  }
  __syncthreads();

  const int excl = inc - myblk + (wid > 0 ? wsum[wid - 1] : 0);
  sblk[tid] = excl;
  const int total_blk = wsum[31];
  const int total = total_blk * BS;

  for (int b = tid; b < nb; b += 1024) {
    if (b >= total_blk) eids[b] = -1;
  }
  if (tid < local_e) {
    for (int k = 0; k < myblk; ++k) {
      if (excl + k < nb) eids[excl + k] = tid;
    }
  }
  if (tid == 0) *ntpp = total;

  const bool use_smem_out = (total <= 4096);
  if (use_smem_out) {
    for (int p = tid; p < total; p += 1024) s_sorted[p] = S;
    const int tail_start4 = (total + 3) >> 2;
    const int cap4 = cap >> 2;
    const int4 fill4 = make_int4(S, S, S, S);
    int4* sorted4 = reinterpret_cast<int4*>(sorted);
    for (int p = total + tid; p < min(cap, tail_start4 << 2); p += 1024) sorted[p] = S;
    for (int p4 = tail_start4 + tid; p4 < cap4; p4 += 1024) sorted4[p4] = fill4;
    for (int p = (cap4 << 2) + tid; p < cap; p += 1024) sorted[p] = S;
  } else {
    const int4 fill4 = make_int4(S, S, S, S);
    int4* sorted4 = reinterpret_cast<int4*>(sorted);
    const int cap4 = cap >> 2;
    for (int p = tid; p < cap4; p += 1024) sorted4[p] = fill4;
    for (int p = (cap4 << 2) + tid; p < cap; p += 1024) sorted[p] = S;
  }
  __syncthreads();

  int32_t* dst_sorted = use_smem_out ? s_sorted : sorted;
  if (S <= 192) {
    for (int i = tid; i < S; i += 1024) {
      const int e = sid[i];
      if (e < 0) continue;
      int rank = 0;
      for (int j = 0; j < i; ++j) rank += (sid[j] == e);
      dst_sorted[sblk[e] * BS + rank] = i;
    }
  } else {
    // O(S) atomic scatter into each expert's padded slice, followed by:
    //  - per-thread in-register insertion sort for cnt <= 8 (all experts in parallel, zero smem swaps)
    //  - 1-warp 32-element register bitonic sort for 9 <= cnt <= 32 (32 warps in parallel!)
    //  - 1-warp smem bitonic sort for 33 <= cnt <= 256 (32 warps in parallel!)
    //  - fallback int4 broadcast scan only if cnt > 256 (impossible for M <= 256)
    for (int i = tid; i < S; i += 1024) {
      const int e = sid[i];
      if (e >= 0) {
        const int pos = atomicAdd(&s_off[e], 1);
        dst_sorted[sblk[e] * BS + pos] = i;
      }
    }
    __syncthreads();
    if (tid < local_e) {
      if (my_cnt > 1 && my_cnt <= 8) {
        int32_t* arr = dst_sorted + excl * BS;
        int32_t reg[8];
#pragma unroll
        for (int a = 0; a < 8; ++a) reg[a] = (a < my_cnt) ? arr[a] : 0x7FFFFFFF;
        // 8-element Batcher odd-even mergesort / sorting network in registers (19 compare-swaps, zero branches!)
        auto cswap = [](int32_t& a, int32_t& b) {
          int32_t lo = min(a, b), hi = max(a, b);
          a = lo; b = hi;
        };
        cswap(reg[0], reg[1]); cswap(reg[2], reg[3]); cswap(reg[4], reg[5]); cswap(reg[6], reg[7]);
        cswap(reg[0], reg[2]); cswap(reg[1], reg[3]); cswap(reg[4], reg[6]); cswap(reg[5], reg[7]);
        cswap(reg[1], reg[2]); cswap(reg[5], reg[6]);
        cswap(reg[0], reg[4]); cswap(reg[1], reg[5]); cswap(reg[2], reg[6]); cswap(reg[3], reg[7]);
        cswap(reg[2], reg[4]); cswap(reg[3], reg[5]);
        cswap(reg[1], reg[2]); cswap(reg[3], reg[4]); cswap(reg[5], reg[6]);
        for (int a = 0; a < my_cnt; ++a) arr[a] = reg[a];
      } else if (my_cnt > 8 && my_cnt <= 64) {
        const int idx = atomicAdd(&s_nmed, 1);
        med_e[idx] = tid;
      } else if (my_cnt > 64 && my_cnt <= 256) {
        const int idx = atomicAdd(&s_nbig, 1);
        if (idx < 256) big_e[idx] = tid;
      } else if (my_cnt > 256) {
        int32_t* arr = dst_sorted + excl * BS;
        int out = 0;
        const int16_t my_e = static_cast<int16_t>(tid);
        const int4* sid4 = reinterpret_cast<const int4*>(sid);
        const int n4 = s_pad >> 3;
        for (int i4 = 0; i4 < n4; ++i4) {
          const int4 v = sid4[i4];
          const int16_t* p = reinterpret_cast<const int16_t*>(&v);
          const int base = i4 << 3;
#pragma unroll
          for (int k = 0; k < 8; ++k) {
            if (p[k] == my_e) arr[out++] = base + k;
          }
        }
      }
    }
    __syncthreads();
    const int nmed = s_nmed;
    if (nmed > 0) {
      for (int mi = wid; mi < nmed; mi += 32) {
        const int e = med_e[mi];
        const int n = cnt[e];
        int32_t* arr = dst_sorted + sblk[e] * BS;
        if (n <= 32) {
          int32_t v = (lane < n) ? arr[lane] : 0x7FFFFFFF;
#pragma unroll
          for (int sz = 2; sz <= 32; sz <<= 1) {
            const bool dir = ((lane & sz) != 0);
#pragma unroll
            for (int st = sz >> 1; st > 0; st >>= 1) {
              const int32_t o = __shfl_xor_sync(0xffffffffu, v, st);
              const bool hi = ((lane & st) != 0);
              if ((hi ^ dir) ? (o > v) : (o < v)) v = o;
            }
          }
          if (lane < n) arr[lane] = v;
        } else {
          // 1-warp 64-element register bitonic sort (2 elements/lane: v0=lane, v1=lane+32)
          int32_t v0 = arr[lane];
          int32_t v1 = (lane + 32 < n) ? arr[lane + 32] : 0x7FFFFFFF;
          // Sort v0 ascending (0..31) and v1 descending (32..63) to form a 64-element bitonic sequence!
#pragma unroll
          for (int sz = 2; sz <= 32; sz <<= 1) {
            const bool dir0 = ((lane & sz) != 0);
            const bool dir1 = !dir0;
#pragma unroll
            for (int st = sz >> 1; st > 0; st >>= 1) {
              const int32_t o0 = __shfl_xor_sync(0xffffffffu, v0, st);
              const int32_t o1 = __shfl_xor_sync(0xffffffffu, v1, st);
              const bool hi = ((lane & st) != 0);
              if ((hi ^ dir0) ? (o0 > v0) : (o0 < v0)) v0 = o0;
              if ((hi ^ dir1) ? (o1 > v1) : (o1 < v1)) v1 = o1;
            }
          }
          // Bitonic merge step st=32 (between v0 and v1 in the same lane)
          if (v0 > v1) { int32_t tmp = v0; v0 = v1; v1 = tmp; }
          // Remaining merge steps st=16,8,4,2,1 (ascending in both halves)
#pragma unroll
          for (int st = 16; st > 0; st >>= 1) {
            const int32_t o0 = __shfl_xor_sync(0xffffffffu, v0, st);
            const int32_t o1 = __shfl_xor_sync(0xffffffffu, v1, st);
            const bool hi = ((lane & st) != 0);
            if (hi ? (o0 > v0) : (o0 < v0)) v0 = o0;
            if (hi ? (o1 > v1) : (o1 < v1)) v1 = o1;
          }
          arr[lane] = v0;
          if (lane + 32 < n) arr[lane + 32] = v1;
        }
      }
    }
    const int nbig = s_nbig;
    if (nbig > 0) {
      int32_t* buf = dyn_big_buf + wid * 256;
      for (int bi = wid; bi < nbig; bi += 32) {
        const int e = big_e[bi];
        const int n = cnt[e];
        int32_t* arr = dst_sorted + sblk[e] * BS;
        int p = 32;
        while (p < n) p <<= 1;
        for (int i = lane; i < p; i += 32) {
          buf[i] = (i < n) ? arr[i] : 0x7FFFFFFF;
        }
        __syncwarp();
        for (int k = 2; k <= p; k <<= 1) {
          for (int j = k >> 1; j > 0; j >>= 1) {
            for (int pair = lane; pair < (p >> 1); pair += 32) {
              const int mask = j - 1;
              const int i0 = ((pair & ~mask) << 1) | (pair & mask);
              const int i1 = i0 | j;
              const int32_t a = buf[i0];
              const int32_t b = buf[i1];
              const bool asc = ((i0 & k) == 0);
              if (asc ? (a > b) : (a < b)) {
                buf[i0] = b;
                buf[i1] = a;
              }
            }
            __syncwarp();
          }
        }
        for (int i = lane; i < n; i += 32) {
          arr[i] = buf[i];
        }
        __syncwarp();
      }
    }
  }
  if (use_smem_out) {
    __syncthreads();
    const int total4 = total >> 2;
    int4* sorted4 = reinterpret_cast<int4*>(sorted);
    const int4* s_sorted4 = reinterpret_cast<const int4*>(s_sorted);
    for (int p4 = tid; p4 < total4; p4 += 1024) sorted4[p4] = s_sorted4[p4];
    for (int p = (total4 << 2) + tid; p < total; p += 1024) sorted[p] = s_sorted[p];
  }
}

void det_align_v2(
    const at::Tensor& ids,
    const c10::optional<at::Tensor>& emap_opt,
    int64_t global_e,
    int64_t local_e,
    int64_t BS,
    at::Tensor& sorted,
    at::Tensor& eids,
    at::Tensor& ntpp) {
  TORCH_CHECK(ids.is_cuda(), "det_align_v2: expected CUDA tensors");
  TORCH_CHECK(!emap_opt || (emap_opt->device() == ids.device() && emap_opt->is_contiguous()), "emap_opt");
  TORCH_CHECK(sorted.device() == ids.device(), "sorted device");
  TORCH_CHECK(eids.device() == ids.device(), "eids device");
  TORCH_CHECK(ntpp.device() == ids.device(), "ntpp device");
  TORCH_CHECK(BS > 0 && BS <= 1024 && global_e > 0 && global_e <= INT32_MAX &&
              ids.is_contiguous() && sorted.is_contiguous() && eids.is_contiguous() &&
              ntpp.is_contiguous() && ntpp.numel() >= 1 && (!emap_opt || emap_opt->numel() >= global_e) &&
              reinterpret_cast<uintptr_t>(sorted.data_ptr()) % 16 == 0, "alignment metadata");
  const int S = static_cast<int>(ids.numel());
  TORCH_CHECK(S > 0 && S <= 4096 && local_e > 0 && local_e <= 1024, "det_align_v2 bounds");
  const int64_t max_blocks = (S + std::min<int64_t>(S, local_e) * (BS - 1)) / BS;
  TORCH_CHECK(ids.numel() <= 4096 && sorted.numel() >= max_blocks * BS &&
              eids.numel() >= max_blocks && sorted.numel() <= INT32_MAX &&
              eids.numel() <= INT32_MAX, "det_align_v2 capacity");
  const at::cuda::OptionalCUDAGuard guard(ids.device());
  auto st = at::cuda::getCurrentCUDAStream();
  const int32_t* emap_ptr =
      (emap_opt.has_value() && emap_opt->defined()) ? emap_opt->data_ptr<int32_t>() : nullptr;
  constexpr int DYN_SMEM = 32 * 256 * (int)sizeof(int32_t);
  if (ids.scalar_type() == at::kInt) {
    configure_kernel<det_align_v2_kernel<int32_t>, DYN_SMEM>();
    det_align_v2_kernel<int32_t><<<1, 1024, DYN_SMEM, st>>>(
        ids.data_ptr<int32_t>(), emap_ptr, S, (int)global_e, (int)local_e, (int)BS,
        sorted.data_ptr<int32_t>(), (int)sorted.numel(),
        eids.data_ptr<int32_t>(), (int)eids.numel(), ntpp.data_ptr<int32_t>());
  } else {
    configure_kernel<det_align_v2_kernel<int64_t>, DYN_SMEM>();
    det_align_v2_kernel<int64_t><<<1, 1024, DYN_SMEM, st>>>(
        ids.data_ptr<int64_t>(), emap_ptr, S, (int)global_e, (int)local_e, (int)BS,
        sorted.data_ptr<int32_t>(), (int)sorted.numel(),
        eids.data_ptr<int32_t>(), (int)eids.numel(), ntpp.data_ptr<int32_t>());
  }
}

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
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
__device__ __forceinline__ int atomic_add_acq_rel_gpu(int* addr, int val) {
  int prev;
  asm volatile("atom.global.acq_rel.gpu.add.s32 %0, [%1], %2;\n"
               : "=r"(prev)
               : "l"(addr), "r"(val)
               : "memory");
  return prev;
}

// ============================================================================
// 4. Single-Kernel C++ Tensor-Core wo_a MXFP8 Split-K + Fused Tile Reduction
//    Replaces 2-kernel Triton wo_mxfp8_splitk + reduce (16.7 us -> ~6 us!)
// ============================================================================
__device__ __forceinline__ float ue8m0_scale(uint32_t sb) {
  if (sb == 0) return __uint_as_float(0x00400000u);  // 2^-127
  if (sb == 255) return __uint_as_float(0x7FC00000u);
  return __uint_as_float(sb << 23);
}

__device__ __forceinline__ uint32_t fp8_u16_to_bf16x2(uint16_t u) {
  const uint32_t p = (static_cast<uint32_t>(u) & 0xFFu) |
                     ((static_cast<uint32_t>(u) & 0xFF00u) << 8);
  uint32_t r;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n"
      : "=r"(r)
      : "r"(p << 8), "r"(0x80008000u), "r"((p << 4) & 0x07F007F0u));
  return r;
}

__device__ __forceinline__ uint32_t hmul2_bf16(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(0x80008000u));
  return r;
}

__device__ __forceinline__ void cp16z_smem(void* smem, const void* gmem, int nbytes) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               ::"r"(s), "l"(gmem), "r"(nbytes)
               : "memory");
}

template <int N_WAIT>
__device__ __forceinline__ void cp_wait_group() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N_WAIT) : "memory");
}

__device__ __forceinline__ void ldsm4_smem(const void* smem, uint32_t* d) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
               : "r"(s)
               : "memory");
}

union WoaSmem {
  struct {
    uint4 w[3][4][16][5];
    uint4 x[3][16][9];
    uint16_t s[3][4][16];
  } pipe;
  struct {
    float tw[4][16][18];
    bool is_last;
  } epi;
};

template <int SPLIT, bool BF16_MUL>
__global__ void __launch_bounds__(128) woa_mxfp8_splitk_kernel(
    const __nv_bfloat16* __restrict__ X,
    int64_t stride_xm,
    int64_t stride_xg,
    const uint8_t* __restrict__ W_u8,
    const uint8_t* __restrict__ S_u8,
    float* __restrict__ part,
    int32_t* __restrict__ tile_cnt,
    __nv_bfloat16* __restrict__ Y,
    int M,
    int G) {
  constexpr int N = 1024;
  constexpr int K = 4096;
  constexpr int KS_ROW = K / 32;  // 128
  constexpr int KPER = K / SPLIT;
  constexpr int NSTEPS = KPER / 64;
  extern __shared__ __align__(128) uint8_t woa_smem_raw[];
  WoaSmem* const smem = reinterpret_cast<WoaSmem*>(woa_smem_raw);

  const int tid = threadIdx.x;
  const int lane = tid & 31, warp = tid >> 5;
  const int g_lane = lane >> 2, c4 = lane & 3;
  const int pid0 = blockIdx.x;
  const int g = blockIdx.y;
  const int ch = blockIdx.z;
  const int ntg = pid0 / SPLIT;
  const int ks = pid0 % SPLIT;

  const int m0 = ch * 16;
  const int M_rem = min(16, M - m0);
  if (M_rem <= 0) return;

  const int gn0 = g * N + ntg * 64 + warp * 16;
  const int k_start = ks * KPER;

  const int xm = tid >> 3;  // 0..15
  const int xc = tid & 7;   // 0..7
  const int xb_n = (xm < M_rem) ? 16 : 0;
  const __nv_bfloat16* const x_row_base =
      X + (int64_t)(m0 + (xm < M_rem ? xm : 0)) * stride_xm + (int64_t)g * stride_xg + xc * 8;
  const uint8_t* const w_row0 = W_u8 + (int64_t)(gn0 + g_lane) * K + c4 * 16;
  const uint8_t* const w_row1 = W_u8 + (int64_t)(gn0 + g_lane + 8) * K + c4 * 16;

  auto issue = [&](int slot, int step) {
    const int k_base = k_start + step * 64;
    cp_async16(&smem->pipe.w[slot][warp][g_lane][c4], w_row0 + k_base);
    cp_async16(&smem->pipe.w[slot][warp][g_lane + 8][c4], w_row1 + k_base);
    cp16z_smem(&smem->pipe.x[slot][xm][xc], x_row_base + k_base, xb_n);
    if (lane < 16) {
      smem->pipe.s[slot][warp][lane] = *reinterpret_cast<const uint16_t*>(
          S_u8 + (int64_t)(gn0 + lane) * KS_ROW + (k_base >> 5));
    }
    cp_async_commit();
  };

  issue(0, 0);
  if constexpr (NSTEPS > 1) {
    issue(1, 1);
  } else {
    cp_async_commit();
  }

  float acc[2][4];
#pragma unroll
  for (int bb = 0; bb < 2; ++bb)
#pragma unroll
    for (int v = 0; v < 4; ++v) acc[bb][v] = 0.f;

  const int ldm_m = ((lane >> 4) << 3) + (lane & 7);

  auto deq_pair = [&](uint16_t u, uint32_t sb) -> uint32_t {
    const uint32_t raw = fp8_u16_to_bf16x2(u);
    if constexpr (BF16_MUL) {
      const uint32_t sbf = ((sb + 120u) << 7) * 0x00010001u;
      return hmul2_bf16(raw, sbf);
    } else {
      const float sf = ue8m0_scale(sb);
      const float2 vf = __bfloat1622float2(u2b(raw));
      return b2u(__floats2bfloat162_rn((vf.x * 1.3292279957849158e36f) * sf,
                                       (vf.y * 1.3292279957849158e36f) * sf));
    }
  };

  int step = 0;
  while (step < NSTEPS) {
#pragma unroll
    for (int slot = 0; slot < 3; ++slot) {
      if (step < NSTEPS) {
        cp_wait_group<1>();
        __syncthreads();
        if (step + 2 < NSTEPS) {
          issue((slot + 2) % 3, step + 2);
        } else {
          cp_async_commit();
        }

        const uint16_t sg0 = smem->pipe.s[slot][warp][g_lane];
        const uint16_t sg1 = smem->pipe.s[slot][warp][g_lane + 8];
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
          const uint32_t sb0 = (kk < 2) ? (sg0 & 0xFFu) : (sg0 >> 8);
          const uint32_t sb1 = (kk < 2) ? (sg1 & 0xFFu) : (sg1 >> 8);
          const uint16_t* w0_u16 = reinterpret_cast<const uint16_t*>(&smem->pipe.w[slot][warp][g_lane][kk]);
          const uint16_t* w1_u16 = reinterpret_cast<const uint16_t*>(&smem->pipe.w[slot][warp][g_lane + 8][kk]);
          const uint32_t a0 = deq_pair(w0_u16[c4], sb0);
          const uint32_t a2 = deq_pair(w0_u16[4 + c4], sb0);
          const uint32_t a1 = deq_pair(w1_u16[c4], sb1);
          const uint32_t a3 = deq_pair(w1_u16[4 + c4], sb1);

          uint32_t xb[4];
          const int ldm_u4 = (kk << 1) + ((lane >> 3) & 1);
          ldsm4_smem(&smem->pipe.x[slot][ldm_m][ldm_u4], xb);
          mma_bf16(acc[0], a0, a1, a2, a3, xb[0], xb[1]);
          if (M_rem > 8) {
            mma_bf16(acc[1], a0, a1, a2, a3, xb[2], xb[3]);
          }
        }
        ++step;
      }
    }
  }
  cp_wait_group<0>();
  __syncthreads();

#pragma unroll
  for (int bb = 0; bb < 2; ++bb) {
#pragma unroll
    for (int v = 0; v < 4; ++v) {
      const int n_loc = (v >> 1) * 8 + g_lane;
      const int m_loc = bb * 8 + 2 * c4 + (v & 1);
      smem->epi.tw[warp][m_loc][n_loc] = acc[bb][v];
    }
  }
  __syncthreads();

  const int col2 = lane * 2;
  const int w_src = col2 >> 4;
  const int n_in_w = col2 & 15;
  const int col_global = ntg * 64 + col2;

  if constexpr (SPLIT == 1) {
    for (int r = warp; r < M_rem; r += 4) {
      const float v0 = smem->epi.tw[w_src][r][n_in_w];
      const float v1 = smem->epi.tw[w_src][r][n_in_w + 1];
      *reinterpret_cast<__nv_bfloat162*>(Y + ((int64_t)(m0 + r) * G + g) * N + col_global) =
          __floats2bfloat162_rn(v0, v1);
    }
    return;
  }

  for (int r = warp; r < M_rem; r += 4) {
    const float2 v = make_float2(smem->epi.tw[w_src][r][n_in_w],
                                 smem->epi.tw[w_src][r][n_in_w + 1]);
    __stcg(reinterpret_cast<float2*>(
               part + (((int64_t)ks * M + m0 + r) * G + g) * N + col_global),
           v);
  }
  __syncthreads();

  if (tid == 0) {
    const int tile_id = (ch * G + g) * 16 + ntg;
    const int prev = atomic_add_acq_rel_gpu(tile_cnt + tile_id, 1);
    if (prev == SPLIT - 1) {
      __stcg(tile_cnt + tile_id, 0);
      smem->epi.is_last = true;
    } else {
      smem->epi.is_last = false;
    }
  }
  __syncthreads();
  if (!smem->epi.is_last) return;

  const int64_t slice_stride = (int64_t)M * G * N;
  for (int r = warp; r < M_rem; r += 4) {
    const float* base_p = part + ((int64_t)(m0 + r) * G + g) * N + col_global;
    float2 sum = __ldcg(reinterpret_cast<const float2*>(base_p));
#pragma unroll
    for (int s = 1; s < SPLIT; ++s) {
      const float2 v = __ldcg(reinterpret_cast<const float2*>(base_p + s * slice_stride));
      sum.x += v.x;
      sum.y += v.y;
    }
    *reinterpret_cast<__nv_bfloat162*>(Y + ((int64_t)(m0 + r) * G + g) * N + col_global) =
        __floats2bfloat162_rn(sum.x, sum.y);
  }
}

void woa_mxfp8_splitk(
    const at::Tensor& x,
    const at::Tensor& w_u8,
    const at::Tensor& s_u8,
    bool bf16_mul,
    int64_t split,
    at::Tensor& part,
    at::Tensor& tile_cnt,
    at::Tensor& y) {
  TORCH_CHECK(x.is_cuda(), "woa_mxfp8_splitk: expected CUDA tensors");
  TORCH_CHECK(w_u8.device() == x.device(), "w_u8 device");
  TORCH_CHECK(s_u8.device() == x.device(), "s_u8 device");
  TORCH_CHECK(part.device() == x.device(), "part device");
  TORCH_CHECK(tile_cnt.device() == x.device(), "tile_cnt device");
  TORCH_CHECK(y.device() == x.device(), "y device");
  const int M = (int)x.size(0);
  const int G = (int)x.size(1);
  if (M == 0) return;
  TORCH_CHECK(x.dim() == 3 && M <= 128 && G > 0 && G <= 16 &&
              x.scalar_type() == at::kBFloat16 && y.scalar_type() == at::kBFloat16 &&
              w_u8.numel() == int64_t(G) * 1024 * 4096 && s_u8.numel() == G * 1024 * 128 &&
              y.numel() == M * G * 1024 && part.is_contiguous() && tile_cnt.is_contiguous() &&
              split >= 1 && split <= 16 && reinterpret_cast<uintptr_t>(w_u8.data_ptr()) % 16 == 0 &&
              reinterpret_cast<uintptr_t>(s_u8.data_ptr()) % 16 == 0 &&
              reinterpret_cast<uintptr_t>(y.data_ptr()) % 16 == 0 &&
              reinterpret_cast<uintptr_t>(part.data_ptr()) % 16 == 0, "woa buffers");
  TORCH_CHECK(x.size(2) == 4096 && x.stride(2) == 1 && x.stride(0) % 8 == 0 && x.stride(1) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
              "woa_mxfp8_splitk: x alignment");
  TORCH_CHECK(w_u8.is_contiguous() && s_u8.is_contiguous() && y.is_contiguous(), "woa contiguous");
  const int NCH = (M + 15) >> 4;
  TORCH_CHECK(tile_cnt.numel() >= NCH * G * 16, "woa tile_cnt too small");
  if (split > 1) {
    TORCH_CHECK(part.numel() >= split * M * G * 1024, "woa part too small");
  }
  const at::cuda::OptionalCUDAGuard guard(x.device());
  auto st = at::cuda::getCurrentCUDAStream();
  constexpr int SMEM = sizeof(WoaSmem);
  dim3 grid((unsigned)(split * 16), (unsigned)G, (unsigned)NCH);

#define LAUNCH_WOA(SP, BF)                                                                    \
  do {                                                                                        \
    auto kern = woa_mxfp8_splitk_kernel<SP, BF>;                                              \
    configure_kernel<woa_mxfp8_splitk_kernel<SP, BF>, SMEM>(); \
    kern<<<grid, 128, SMEM, st>>>(                                                            \
        (const __nv_bfloat16*)x.data_ptr(), x.stride(0), x.stride(1),                         \
        w_u8.data_ptr<uint8_t>(), s_u8.data_ptr<uint8_t>(),                                   \
        part.data_ptr<float>(), tile_cnt.data_ptr<int32_t>(),                                 \
        (__nv_bfloat16*)y.data_ptr(), M, G);                                                  \
  } while (0)

  if (split == 16) {
    if (bf16_mul) LAUNCH_WOA(16, true);
    else LAUNCH_WOA(16, false);
  } else if (split == 8) {
    if (bf16_mul) LAUNCH_WOA(8, true);
    else LAUNCH_WOA(8, false);
  } else if (split == 4) {
    if (bf16_mul) LAUNCH_WOA(4, true);
    else LAUNCH_WOA(4, false);
  } else if (split == 2) {
    if (bf16_mul) LAUNCH_WOA(2, true);
    else LAUNCH_WOA(2, false);
  } else if (split == 1) {
    if (bf16_mul) LAUNCH_WOA(1, true);
    else LAUNCH_WOA(1, false);
  } else {
    TORCH_CHECK(false, "woa_mxfp8_splitk: split must be 1, 2, 4, 8, or 16");
  }
#undef LAUNCH_WOA
}

// ============================================================================
// 4b. WO_A MARLIN-8BIT NO-BARRIER K-SPLIT (K=4096, N=1024, M=1..192)
//     Zero extra HBM (in-place Marlin-8bit repack at load time).
//     M<=8 (TB=1, W=4, ST=4, S=3): 9.72 us cold-L2 on 108-SM GA100!
//     M=9..192 (TB=2, W=4, ST=3, S=3/1): 1 fused launch, 0 copies!
// ============================================================================
namespace woa_marlin {

__device__ __forceinline__ uint32_t lop3_ea(uint32_t a, uint32_t m, uint32_t b) {
  uint32_t r;
  asm("lop3.b32 %0, %1, %2, %3, 0xEA;\n" : "=r"(r) : "r"(a), "r"(m), "r"(b));
  return r;
}
__device__ __forceinline__ uint32_t fp8_lo(uint32_t w) {
  return lop3_ea(w << 8, 0x80008000u, (w << 4) & 0x07F007F0u);
}
__device__ __forceinline__ uint32_t fp8_hi(uint32_t w) {
  return lop3_ea(w, 0x80008000u, (w >> 4) & 0x07F007F0u);
}
__device__ __forceinline__ uint32_t hmul2u(uint32_t a, uint32_t b) {
  uint32_t r;
  asm("fma.rn.bf16x2 %0, %1, %2, %3;\n" : "=r"(r) : "r"(a), "r"(b), "r"(0x80008000u));
  return r;
}
__device__ __forceinline__ void cp16_u32(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cp16z_u32(uint32_t dst, const void* src, int n) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(n) : "memory");
}
template <int N>
__device__ __forceinline__ void cp_wait_g() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}
__device__ __forceinline__ void ldsm4_u32(uint32_t addr, uint32_t* d) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
               : "r"(addr)
               : "memory");
}

template <int TB, int W, int ST, int S>
__global__ void __launch_bounds__(W * 32) woa_marlin_ksplit_kernel(
    const __nv_bfloat16* __restrict__ X,
    int64_t sxm,
    int64_t sxg,
    int M,
    int G,
    const uint4* __restrict__ Pw,
    const uint8_t* __restrict__ Ps,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ part) {
  constexpr int K = 4096, N = 1024;
  constexpr int TOK = TB * 8;
  constexpr int SW = 132 + 32 * TB;
  constexpr int OFF_S = 128, OFF_X = 132;
  extern __shared__ __align__(128) uint4 smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int g_lane = lane >> 2, c4 = lane & 3;
  const int cs = blockIdx.x;       // 0..S-1
  const int tile_g = blockIdx.y;   // 0..G*16-1
  const int m_blk = blockIdx.z;    // 0..ceil(M/TOK)-1
  const int grp = tile_g >> 4;
  const int tile = tile_g & 15;
  const int m_base = m_blk * TOK;
  const int m_rem = min(TOK, M - m_base);
  if (m_rem <= 0) return;

  constexpr int GU = K >> 5;  // 128
  const int tot_k = S * W;
  const int my_k = cs * W + warp;
  const int u0 = (my_k * GU) / tot_k;
  const int u1 = ((my_k + 1) * GU) / tot_k;
  int l_left = u1 - u0;

  uint4* const wring = smem + warp * ST * SW;
  const uint32_t ring = (uint32_t)__cvta_generic_to_shared(wring);

  const int q0 = lane, q1 = 32 + lane;
  const uint32_t d_w0 = (q0 ^ ((q0 >> 3) & 1)) * 16, d_w1 = (q1 ^ ((q1 >> 3) & 1)) * 16;
  const uint32_t d_s = (OFF_S + lane) * 16;
  const uint32_t d_x = (OFF_X + g_lane * 4 + (c4 ^ ((g_lane >> 1) & 3))) * 16;
  const int sw = (lane >> 2) & 1;
  const int r_w0 = (2 * lane) ^ sw, r_w1 = (2 * lane + 1) ^ sw;
  const uint32_t r_x = (OFF_X + (lane & 7) * 4 + ((lane >> 3) ^ (((lane & 7) >> 1) & 3))) * 16;

  constexpr int64_t rowN = N;
  const uint4* Pw_g = Pw + (int64_t)grp * (K / 16) * rowN;
  const uint8_t* Ps_g = Ps + (int64_t)grp * (K / 32) * N;
  const uint4* l_pw = Pw_g + (int64_t)u0 * 2 * rowN + tile * 64 + lane;
  const uint8_t* l_ps = Ps_g + (int64_t)u0 * N + tile * 64 + lane * 16;
  int xb_n[TB];
  const __nv_bfloat16* l_px[TB];
#pragma unroll
  for (int bb = 0; bb < TB; bb++) {
    const int r = bb * 8 + g_lane;
    xb_n[bb] = (r < m_rem) ? 16 : 0;
    l_px[bb] = X + (int64_t)(m_base + (r < m_rem ? r : 0)) * sxm + (int64_t)grp * sxg + u0 * 32 + c4 * 8;
  }

  auto issue = [&](const int slot) {
    if (l_left > 0) {
      const uint32_t dst = ring + slot * SW * 16;
#pragma unroll
      for (int r = 0; r < 2; r++) {
        cp16_u32(dst + r * 1024 + d_w0, l_pw + r * rowN);
        cp16_u32(dst + r * 1024 + d_w1, l_pw + r * rowN + 32);
      }
      if (lane < 4) cp16_u32(dst + d_s, l_ps);
#pragma unroll
      for (int bb = 0; bb < TB; bb++) cp16z_u32(dst + d_x + bb * 512, l_px[bb], xb_n[bb]);
      l_left--;
      l_pw += 2 * rowN;
      l_ps += N;
#pragma unroll
      for (int bb = 0; bb < TB; bb++) l_px[bb] += 32;
    }
    cp_async_commit();
  };
#pragma unroll
  for (int s = 0; s < ST - 1; s++) issue(s);

  float acc[TB][4][4];
#pragma unroll
  for (int bb = 0; bb < TB; bb++)
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int v = 0; v < 4; v++) acc[bb][j][v] = 0.f;

  int n = u1 - u0;
  while (n > 0) {
#pragma unroll
    for (int s = 0; s < ST; s++) {
      if (n > 0) {
        cp_wait_g<ST - 2>();
        __syncwarp();
        issue((s + ST - 1) % ST);
        const uint4* stp = wring + s * SW;
        const uint32_t st = ring + s * SW * 16;
        const uint2 sv = reinterpret_cast<const uint2*>(stp + OFF_S)[g_lane];
        uint32_t sd[8];
        const uint32_t e[2] = {sv.x, sv.y};
        constexpr uint32_t sel[4] = {0x4040u, 0x4242u, 0x4141u, 0x4343u};
#pragma unroll
        for (int j = 0; j < 8; j++)
          sd[j] = __byte_perm(e[j >> 2], 0, sel[j & 3]) * 128u + 0x3c003c00u;
        uint32_t xb[TB][4];
#pragma unroll
        for (int bb = 0; bb < TB; bb++) ldsm4_u32(st + r_x + bb * 512, xb[bb]);
        uint4 wv[2][2];
#pragma unroll
        for (int i = 0; i < 2; i++) {
          wv[i][0] = stp[i * 64 + r_w0];
          wv[i][1] = stp[i * 64 + r_w1];
        }
#pragma unroll
        for (int i = 0; i < 2; i++) {
          const uint32_t wd[8] = {wv[i][0].x, wv[i][0].y, wv[i][0].z, wv[i][0].w,
                                  wv[i][1].x, wv[i][1].y, wv[i][1].z, wv[i][1].w};
#pragma unroll
          for (int jj = 0; jj < 4; jj++) {
            const uint32_t qa = wd[2 * jj], qb = wd[2 * jj + 1];
            const uint32_t a0 = hmul2u(fp8_lo(qa), sd[2 * jj]);
            const uint32_t a2 = hmul2u(fp8_hi(qa), sd[2 * jj]);
            const uint32_t a1 = hmul2u(fp8_lo(qb), sd[2 * jj + 1]);
            const uint32_t a3 = hmul2u(fp8_hi(qb), sd[2 * jj + 1]);
#pragma unroll
            for (int bb = 0; bb < TB; bb++)
              mma_bf16(acc[bb][jj], a0, a1, a2, a3, xb[bb][2 * i], xb[bb][2 * i + 1]);
          }
        }
        n--;
      }
    }
  }
  cp_wait_g<0>();
  __syncthreads();

  float* tw = reinterpret_cast<float*>(smem) + warp * TOK * 68;
#pragma unroll
  for (int bb = 0; bb < TB; bb++)
#pragma unroll
    for (int jj = 0; jj < 4; jj++)
#pragma unroll
      for (int v = 0; v < 4; v++) {
        const int col = 16 * jj + 8 * (v >> 1) + g_lane;
        const int tok = bb * 8 + 2 * c4 + (v & 1);
        tw[tok * 68 + col] = acc[bb][jj][v];
      }
  __syncthreads();

  float* tile_base = reinterpret_cast<float*>(smem);
  if constexpr (S == 1) {
    for (int row = warp; row < m_rem; row += W) {
      float2 sum = *reinterpret_cast<const float2*>(tile_base + row * 68 + 2 * lane);
#pragma unroll
      for (int w = 1; w < W; w++) {
        const float2 v = *reinterpret_cast<const float2*>(tile_base + (w * TOK + row) * 68 + 2 * lane);
        sum.x += v.x;
        sum.y += v.y;
      }
      *reinterpret_cast<__nv_bfloat162*>(
          out + ((int64_t)(m_base + row) * G + grp) * N + tile * 64 + 2 * lane) =
          __floats2bfloat162_rn(sum.x, sum.y);
    }
  } else {
    if (cs > 0) {
      float* p_dst = part + (int64_t)(tile_g * (S - 1) + (cs - 1)) * (TOK * 64);
      for (int row = warp; row < m_rem; row += W) {
        float2 sum = *reinterpret_cast<const float2*>(tile_base + row * 68 + 2 * lane);
#pragma unroll
        for (int w = 1; w < W; w++) {
          const float2 v = *reinterpret_cast<const float2*>(tile_base + (w * TOK + row) * 68 + 2 * lane);
          sum.x += v.x;
          sum.y += v.y;
        }
        uint2* dst2 = reinterpret_cast<uint2*>(p_dst + row * 64) + lane;
        const uint32_t sx = __float_as_uint(sum.x), sy = __float_as_uint(sum.y);
        asm volatile("st.relaxed.gpu.global.v2.u32 [%0], {%1,%2};\n"
                     ::"l"(dst2), "r"(sx), "r"(sy) : "memory");
      }
    } else {
      for (int row = warp; row < m_rem; row += W) {
        float2 sum = *reinterpret_cast<const float2*>(tile_base + row * 68 + 2 * lane);
#pragma unroll
        for (int w = 1; w < W; w++) {
          const float2 v = *reinterpret_cast<const float2*>(tile_base + (w * TOK + row) * 68 + 2 * lane);
          sum.x += v.x;
          sum.y += v.y;
        }
        uint2 u[S - 1];
        bool pending;
        do {
          pending = false;
#pragma unroll
          for (int k = 0; k < S - 1; k++) {
            const uint2* src = reinterpret_cast<const uint2*>(
                part + (int64_t)(tile_g * (S - 1) + k) * (TOK * 64) + row * 64) + lane;
            asm volatile("ld.relaxed.gpu.global.v2.u32 {%0,%1}, [%2];\n"
                         : "=r"(u[k].x), "=r"(u[k].y) : "l"(src) : "memory");
            pending |= (u[k].x == 0xFFFFFFFFu) | (u[k].y == 0xFFFFFFFFu);
          }
        } while (pending);
#pragma unroll
        for (int k = 0; k < S - 1; k++) {
          sum.x += __uint_as_float(u[k].x);
          sum.y += __uint_as_float(u[k].y);
          uint2* dst = reinterpret_cast<uint2*>(
              part + (int64_t)(tile_g * (S - 1) + k) * (TOK * 64) + row * 64) + lane;
          constexpr uint32_t SENT = 0xFFFFFFFFu;
          asm volatile("st.relaxed.gpu.global.v2.u32 [%0], {%1,%2};\n"
                       ::"l"(dst), "r"(SENT), "r"(SENT) : "memory");
        }
        *reinterpret_cast<__nv_bfloat162*>(
            out + ((int64_t)(m_base + row) * G + grp) * N + tile * 64 + 2 * lane) =
            __floats2bfloat162_rn(sum.x, sum.y);
      }
    }
  }
}

template <int TB, int W, int ST, int S>
static void launch_woa_marlin(
    const __nv_bfloat16* x, int64_t sxm, int64_t sxg, int M, int G,
    const uint4* w, const uint8_t* s, __nv_bfloat16* out, float* part, cudaStream_t st) {
  constexpr int SW = 132 + 32 * TB;
  constexpr int SM1 = W * ST * SW * 16;
  constexpr int SM2 = W * (TB * 8) * 68 * 4;
  constexpr int SMEM = SM1 > SM2 ? SM1 : SM2;
  auto kern = woa_marlin_ksplit_kernel<TB, W, ST, S>;
  const int occ = configure_kernel<woa_marlin_ksplit_kernel<TB, W, ST, S>, SMEM, W * 32>();
  dim3 grid(S, G * 16, (M + TB * 8 - 1) / (TB * 8));
  if constexpr (S > 1) {
    const int sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    if (occ <= 0 || (int64_t)grid.x * grid.y * grid.z > (int64_t)occ * sms) {
      launch_woa_marlin<TB, W, ST, 1>(x, sxm, sxg, M, G, w, s, out, part, st);
      return;
    }
  }
  kern<<<grid, W * 32, SMEM, st>>>(x, sxm, sxg, M, G, w, s, out, part);
}

}  // namespace woa_marlin

void woa_marlin_ksplit(
    const at::Tensor& x,
    const at::Tensor& w_marlin,
    const at::Tensor& s_marlin,
    at::Tensor& part,
    at::Tensor& out) {
  TORCH_CHECK(x.is_cuda(), "woa_marlin_ksplit: expected CUDA tensors");
  TORCH_CHECK(w_marlin.device() == x.device(), "w_marlin device");
  TORCH_CHECK(s_marlin.device() == x.device(), "s_marlin device");
  TORCH_CHECK(part.device() == x.device(), "part device");
  TORCH_CHECK(out.device() == x.device(), "out device");
  const int M = (int)x.size(0), G = (int)x.size(1), K = (int)x.size(2);
  TORCH_CHECK(M >= 1 && M <= 384 && K == 4096 && G >= 1, "woa_marlin_ksplit shape");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.stride(2) == 1 &&
                  x.stride(0) % 8 == 0 && x.stride(1) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
              "woa_marlin_ksplit x align");
  TORCH_CHECK(w_marlin.is_contiguous() && w_marlin.numel() * w_marlin.element_size() == (int64_t)G * 1024 * 4096,
              "woa_marlin_ksplit w_marlin");
  TORCH_CHECK(s_marlin.is_contiguous() && s_marlin.numel() * s_marlin.element_size() == (int64_t)G * 1024 * 128,
              "woa_marlin_ksplit s_marlin");
  TORCH_CHECK(out.is_contiguous() && out.scalar_type() == at::kBFloat16 &&
                  out.size(0) == M && out.size(1) == G && out.size(2) == 1024,
              "woa_marlin_ksplit out");
  TORCH_CHECK(part.is_contiguous() && reinterpret_cast<uintptr_t>(part.data_ptr()) % 16 == 0 &&
              reinterpret_cast<uintptr_t>(w_marlin.data_ptr()) % 16 == 0 &&
              reinterpret_cast<uintptr_t>(s_marlin.data_ptr()) % 8 == 0 &&
              reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0, "Marlin alignment");
  const at::cuda::OptionalCUDAGuard guard(x.device());
  auto st = at::cuda::getCurrentCUDAStream();
  const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  const auto* wp = reinterpret_cast<const uint4*>(w_marlin.data_ptr());
  const auto* sp = reinterpret_cast<const uint8_t*>(s_marlin.data_ptr());
  auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  float* pp = part.data_ptr<float>();
  if (M <= 8) {
    if (G <= 2 && part.numel() >= (int64_t)G * 16 * 2 * 8 * 64) {
      woa_marlin::launch_woa_marlin<1, 8, 3, 3>(xp, x.stride(0), x.stride(1), M, G, wp, sp, op, pp, st);
    } else if (G == 4 && part.numel() >= (int64_t)G * 16 * 2 * 8 * 64) {
      woa_marlin::launch_woa_marlin<1, 4, 4, 3>(xp, x.stride(0), x.stride(1), M, G, wp, sp, op, pp, st);
    } else {
      woa_marlin::launch_woa_marlin<1, 4, 4, 1>(xp, x.stride(0), x.stride(1), M, G, wp, sp, op, pp, st);
    }
  } else if (M <= 16) {
    if (G <= 2 && part.numel() >= (int64_t)G * 16 * 2 * 16 * 64) {
      woa_marlin::launch_woa_marlin<2, 4, 3, 3>(xp, x.stride(0), x.stride(1), M, G, wp, sp, op, pp, st);
    } else if (G == 4 && part.numel() >= (int64_t)G * 16 * 2 * 16 * 64) {
      woa_marlin::launch_woa_marlin<2, 4, 3, 3>(xp, x.stride(0), x.stride(1), M, G, wp, sp, op, pp, st);
    } else {
      woa_marlin::launch_woa_marlin<2, 4, 3, 1>(xp, x.stride(0), x.stride(1), M, G, wp, sp, op, pp, st);
    }
  } else if (M <= 24) {
    if (G <= 2 && part.numel() >= (int64_t)G * 16 * 2 * 32 * 64) {
      woa_marlin::launch_woa_marlin<4, 4, 3, 3>(xp, x.stride(0), x.stride(1), M, G, wp, sp, op, pp, st);
    } else if (G == 4) {
      woa_marlin::launch_woa_marlin<3, 8, 2, 1>(xp, x.stride(0), x.stride(1), M, G, wp, sp, op, pp, st);
    } else {
      woa_marlin::launch_woa_marlin<3, 4, 3, 1>(xp, x.stride(0), x.stride(1), M, G, wp, sp, op, pp, st);
    }
  } else if (M <= 32) {
    if (G <= 2 && part.numel() >= (int64_t)G * 16 * 2 * 32 * 64) {
      woa_marlin::launch_woa_marlin<4, 4, 3, 3>(xp, x.stride(0), x.stride(1), M, G, wp, sp, op, pp, st);
    } else if (G == 4) {
      woa_marlin::launch_woa_marlin<4, 8, 2, 1>(xp, x.stride(0), x.stride(1), M, G, wp, sp, op, pp, st);
    } else {
      woa_marlin::launch_woa_marlin<4, 4, 3, 1>(xp, x.stride(0), x.stride(1), M, G, wp, sp, op, pp, st);
    }
  } else if (M <= 48) {
    if (G == 4) {
      woa_marlin::launch_woa_marlin<6, 4, 3, 1>(xp, x.stride(0), x.stride(1), M, G, wp, sp, op, pp, st);
    } else {
      woa_marlin::launch_woa_marlin<2, 4, 3, 1>(xp, x.stride(0), x.stride(1), M, G, wp, sp, op, pp, st);
    }
  } else if (M <= 64) {
    if (G == 4) {
      woa_marlin::launch_woa_marlin<8, 4, 3, 1>(xp, x.stride(0), x.stride(1), M, G, wp, sp, op, pp, st);
    } else {
      woa_marlin::launch_woa_marlin<4, 8, 2, 1>(xp, x.stride(0), x.stride(1), M, G, wp, sp, op, pp, st);
    }
  } else if (M <= 96) {
    woa_marlin::launch_woa_marlin<4, 4, 3, 1>(xp, x.stride(0), x.stride(1), M, G, wp, sp, op, pp, st);
  } else {
    if (G == 4) {
      woa_marlin::launch_woa_marlin<6, 4, 3, 1>(xp, x.stride(0), x.stride(1), M, G, wp, sp, op, pp, st);
    } else {
      woa_marlin::launch_woa_marlin<4, 4, 3, 1>(xp, x.stride(0), x.stride(1), M, G, wp, sp, op, pp, st);
    }
  }
}

void woa_marlin_ksplit_cfg(
    const at::Tensor& x,
    const at::Tensor& w_marlin,
    const at::Tensor& s_marlin,
    at::Tensor& part,
    at::Tensor& out,
    int64_t cfg) {
  TORCH_CHECK(x.is_cuda(), "woa_marlin_ksplit_cfg: expected CUDA tensors");
  TORCH_CHECK(w_marlin.device() == x.device(), "w_marlin device");
  TORCH_CHECK(s_marlin.device() == x.device(), "s_marlin device");
  TORCH_CHECK(part.device() == x.device(), "part device");
  TORCH_CHECK(out.device() == x.device(), "out device");
  const int M = (int)x.size(0), G = (int)x.size(1), K = (int)x.size(2);
  TORCH_CHECK(M >= 1 && M <= 384 && K == 4096 && G >= 1, "woa_marlin_ksplit_cfg shape");
  TORCH_CHECK(x.scalar_type() == at::kBFloat16 && x.stride(2) == 1 &&
                  x.stride(0) % 8 == 0 && x.stride(1) % 8 == 0 &&
                  reinterpret_cast<uintptr_t>(x.data_ptr()) % 16 == 0,
              "woa_marlin_ksplit x align");
  TORCH_CHECK(w_marlin.is_contiguous() && w_marlin.numel() * w_marlin.element_size() == (int64_t)G * 1024 * 4096,
              "woa_marlin_ksplit w_marlin");
  TORCH_CHECK(s_marlin.is_contiguous() && s_marlin.numel() * s_marlin.element_size() == (int64_t)G * 1024 * 128,
              "woa_marlin_ksplit s_marlin");
  TORCH_CHECK(out.is_contiguous() && out.scalar_type() == at::kBFloat16 &&
                  out.size(0) == M && out.size(1) == G && out.size(2) == 1024,
              "woa_marlin_ksplit out");
  TORCH_CHECK(part.is_contiguous() && reinterpret_cast<uintptr_t>(part.data_ptr()) % 16 == 0 &&
              reinterpret_cast<uintptr_t>(w_marlin.data_ptr()) % 16 == 0 &&
              reinterpret_cast<uintptr_t>(s_marlin.data_ptr()) % 8 == 0 &&
              reinterpret_cast<uintptr_t>(out.data_ptr()) % 16 == 0, "Marlin alignment");
  const at::cuda::OptionalCUDAGuard guard(x.device());
  auto st = at::cuda::getCurrentCUDAStream();
  const auto* xp = reinterpret_cast<const __nv_bfloat16*>(x.data_ptr());
  const auto* wp = reinterpret_cast<const uint4*>(w_marlin.data_ptr());
  const auto* sp = reinterpret_cast<const uint8_t*>(s_marlin.data_ptr());
  auto* op = reinterpret_cast<__nv_bfloat16*>(out.data_ptr());
  float* pp = part.data_ptr<float>();
  // The only configuration requested by the overlay has no split scratch.
  TORCH_CHECK(cfg == 80, "unsupported woa_marlin_ksplit_cfg");
  woa_marlin::launch_woa_marlin<8, 4, 3, 1>(
      xp, x.stride(0), x.stride(1), M, G, wp, sp, op, pp, st);
}

// ============================================================================
// 6. Fast Marlin-Layout MXFP8 -> Row-Major BF16 Dequantization (~25 us)
//    Enables 260-TFLOPS cuBLAS torch.mm for large-M prefill (0 MiB permanent HBM!)
// ============================================================================
__device__ __forceinline__ float e4m3_byte_to_f32(uint32_t b) {
  const uint32_t sign = (b & 0x80u) << 24;
  const uint32_t em = b & 0x7Fu;
  if (em == 0x7Fu) return __uint_as_float(0x7FC00000u);
  if (em >= 8u) {
    return __uint_as_float(sign | ((em + (120u << 3)) << 20));
  }
  return __uint_as_float(sign | __float_as_uint(static_cast<float>(em) * 0.001953125f));
}

__global__ void __launch_bounds__(64) dequant_marlin_mxfp8_kernel(
    const uint4* __restrict__ w_u4,
    const uint8_t* __restrict__ s_u8,
    __nv_bfloat16* __restrict__ out,
    int padded_n,
    int padded_k,
    int size_n,
    int size_k) {
  __shared__ __align__(16) __nv_bfloat16 smem[64][40];
  const int t = blockIdx.x;   // 64-col tile [0 .. padded_n/64)
  const int kg = blockIdx.y;  // 32-k group  [0 .. padded_k/32)
  const int tid = threadIdx.x;
  const int warp = tid >> 5;  // 0 or 1 (selects k16 row 2*kg + warp)
  const int lane = tid & 31;
  const int g = lane >> 2;    // 0..7
  const int c = lane & 3;     // 0..3

  const uint8_t* sb = s_u8 + (int64_t)kg * padded_n + t * 64 + 8 * g;
  const uint2 sv = *reinterpret_cast<const uint2*>(sb);
  const uint8_t sbytes[8] = {
      static_cast<uint8_t>(sv.x & 0xFFu),
      static_cast<uint8_t>((sv.x >> 16) & 0xFFu),
      static_cast<uint8_t>((sv.x >> 8) & 0xFFu),
      static_cast<uint8_t>((sv.x >> 24) & 0xFFu),
      static_cast<uint8_t>(sv.y & 0xFFu),
      static_cast<uint8_t>((sv.y >> 16) & 0xFFu),
      static_cast<uint8_t>((sv.y >> 8) & 0xFFu),
      static_cast<uint8_t>((sv.y >> 24) & 0xFFu),
  };

  const int kr = 2 * kg + warp;
  const uint4* w_tile = w_u4 + (int64_t)kr * padded_n + t * 64;
  const uint4 u0 = w_tile[2 * lane];
  const uint4 u1 = w_tile[2 * lane + 1];
  const uint32_t wd[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};

  const int k_lo = warp * 16 + 2 * c;
  const int k_hi = k_lo + 8;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const uint8_t e8 = sbytes[j];
    const float sc = ue8m0_scale(e8);
    const uint32_t w = wd[j];
    const float v0 = e4m3_byte_to_f32(w & 0xFFu) * sc;
    const float v1 = e4m3_byte_to_f32((w >> 8) & 0xFFu) * sc;
    const float v2 = e4m3_byte_to_f32((w >> 16) & 0xFFu) * sc;
    const float v3 = e4m3_byte_to_f32((w >> 24) & 0xFFu) * sc;
    const int col = g + 8 * j;
    *reinterpret_cast<__nv_bfloat162*>(&smem[col][k_lo]) = __floats2bfloat162_rn(v0, v2);
    *reinterpret_cast<__nv_bfloat162*>(&smem[col][k_hi]) = __floats2bfloat162_rn(v1, v3);
  }
  __syncthreads();

  const int r_sub = tid >> 2;  // 0..15
  const int k_vec = tid & 3;   // 0..3 (8 bf16s = 1 uint4 each)
  const int gk = kg * 32 + k_vec * 8;
  if (gk >= size_k) return;
  const bool vec_ok = ((size_k & 7) == 0) && (gk + 8 <= size_k);
#pragma unroll
  for (int step = 0; step < 4; ++step) {
    const int row = step * 16 + r_sub;
    const int gn = t * 64 + row;
    if (gn < size_n) {
      if (vec_ok) {
        *reinterpret_cast<uint4*>(out + (int64_t)gn * size_k + gk) =
            *reinterpret_cast<const uint4*>(&smem[row][k_vec * 8]);
      } else {
        for (int i = 0; i < 8 && gk + i < size_k; ++i) {
          out[(int64_t)gn * size_k + gk + i] = smem[row][k_vec * 8 + i];
        }
      }
    }
  }
}

void dequant_marlin_mxfp8(
    const at::Tensor& w_marlin,
    const at::Tensor& s_marlin,
    at::Tensor& out_bf16,
    int64_t size_n,
    int64_t size_k) {
  TORCH_CHECK(w_marlin.is_cuda(), "dequant_marlin_mxfp8: expected CUDA tensors");
  TORCH_CHECK(s_marlin.device() == w_marlin.device(), "s_marlin device");
  TORCH_CHECK(out_bf16.device() == w_marlin.device(), "out_bf16 device");
  TORCH_CHECK(w_marlin.is_cuda() && s_marlin.is_cuda() && out_bf16.is_cuda(), "cuda");
  TORCH_CHECK(w_marlin.is_contiguous() && s_marlin.is_contiguous() && out_bf16.is_contiguous(),
              "contiguous");
  TORCH_CHECK(out_bf16.scalar_type() == at::kBFloat16, "out_bf16 dtype");
  TORCH_CHECK(w_marlin.dim() == 2 && s_marlin.dim() == 2 && out_bf16.dim() == 2 &&
              w_marlin.element_size() == 4 && s_marlin.element_size() == 1 &&
              w_marlin.size(1) % 256 == 0 && size_k > 0 && size_n > 0 &&
              size_k <= w_marlin.size(0) * 16 && size_n <= w_marlin.size(1) / 4 &&
              reinterpret_cast<uintptr_t>(w_marlin.data_ptr()) % 16 == 0 &&
              reinterpret_cast<uintptr_t>(s_marlin.data_ptr()) % 8 == 0 &&
              reinterpret_cast<uintptr_t>(out_bf16.data_ptr()) % 16 == 0, "marlin bounds");
  const int padded_k = static_cast<int>(w_marlin.size(0)) * 16;
  const int padded_n = static_cast<int>(w_marlin.size(1)) / 4;
  TORCH_CHECK((padded_n % 64 == 0) && (padded_k % 32 == 0), "marlin tile shape");
  TORCH_CHECK(s_marlin.size(0) == padded_k / 32 && s_marlin.size(1) == padded_n, "scale shape");
  TORCH_CHECK(out_bf16.size(0) == size_n && out_bf16.size(1) == size_k, "out shape");
  const at::cuda::OptionalCUDAGuard guard(w_marlin.device());
  auto st = at::cuda::getCurrentCUDAStream();
  dim3 grid(padded_n / 64, padded_k / 32);
  dequant_marlin_mxfp8_kernel<<<grid, 64, 0, st>>>(
      reinterpret_cast<const uint4*>(w_marlin.data_ptr()),
      reinterpret_cast<const uint8_t*>(s_marlin.data_ptr()),
      reinterpret_cast<__nv_bfloat16*>(out_bf16.data_ptr()),
      padded_n, padded_k, static_cast<int>(size_n), static_cast<int>(size_k));
}

__global__ void __launch_bounds__(256, 4) dequant_row_mxfp8_kernel(
    const uint4* __restrict__ w_vec,
    const uint8_t* __restrict__ s_u8,
    uint4* __restrict__ out_vec,
    int total_vec16) {
  const int idx = blockIdx.x * 256 + threadIdx.x;
  if (idx >= total_vec16) return;
  const uint32_t sb = static_cast<uint32_t>(__ldg(s_u8 + (idx >> 1)));
  const float sf = ue8m0_scale(sb);
  const uint4 w16 = __ldcs(w_vec + idx);
  const uint8_t* bytes = reinterpret_cast<const uint8_t*>(&w16);
  uint32_t out_u32[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    const float f0 = e4m3_byte_to_f32(bytes[2 * i]) * sf;
    const float f1 = e4m3_byte_to_f32(bytes[2 * i + 1]) * sf;
    out_u32[i] = b2u(__floats2bfloat162_rn(f0, f1));
  }
  out_vec[2 * idx] = make_uint4(out_u32[0], out_u32[1], out_u32[2], out_u32[3]);
  out_vec[2 * idx + 1] = make_uint4(out_u32[4], out_u32[5], out_u32[6], out_u32[7]);
}

void dequant_row_mxfp8(
    const at::Tensor& w_u8,
    const at::Tensor& s_u8,
    at::Tensor& out_bf16) {
  TORCH_CHECK(w_u8.is_cuda(), "dequant_row_mxfp8: expected CUDA tensors");
  TORCH_CHECK(s_u8.device() == w_u8.device(), "s_u8 device");
  TORCH_CHECK(out_bf16.device() == w_u8.device(), "out_bf16 device");
  TORCH_CHECK(w_u8.is_cuda() && s_u8.is_cuda() && out_bf16.is_cuda(), "cuda");
  TORCH_CHECK(w_u8.is_contiguous() && s_u8.is_contiguous() && out_bf16.is_contiguous(), "contiguous");
  TORCH_CHECK(out_bf16.scalar_type() == at::kBFloat16, "out_bf16 dtype");
  TORCH_CHECK(w_u8.element_size() == 1 && s_u8.element_size() == 1, "byte inputs");
  const int64_t numel = w_u8.numel();
  TORCH_CHECK(numel == out_bf16.numel() && (numel % 32 == 0) && s_u8.numel() * 32 == numel, "shape");
  TORCH_CHECK((reinterpret_cast<uintptr_t>(w_u8.data_ptr()) % 16 == 0) &&
                  (reinterpret_cast<uintptr_t>(out_bf16.data_ptr()) % 16 == 0),
              "align16");
  if (numel == 0) return;
  const int total_vec16 = static_cast<int>(numel >> 4);
  const at::cuda::OptionalCUDAGuard guard(w_u8.device());
  auto st = at::cuda::getCurrentCUDAStream();
  dequant_row_mxfp8_kernel<<<(total_vec16 + 255) / 256, 256, 0, st>>>(
      reinterpret_cast<const uint4*>(w_u8.data_ptr()),
      reinterpret_cast<const uint8_t*>(s_u8.data_ptr()),
      reinterpret_cast<uint4*>(out_bf16.data_ptr()),
      total_vec16);
}

// ============================================================================
// 7. Bitwise-Identical MoE Router + TopK
//    Covers BOTH Backbone (E=384, TOPK=6) AND DSpark (E=128, TOPK=3) + bias_vl!
// ============================================================================
namespace r2_router {

__device__ __forceinline__ float r_fmax_ptx(float a, float b) {
  float r;
  asm("max.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
  return r;
}

__device__ __forceinline__ float r_triton_softplus_sqrt(float x) {
  float t;
  asm("{\n\t"
      ".reg .f32 %%e, %%y, %%y_scaled, %%y_norm, %%bias, %%m_f, %%f, %%p, %%t1, %%t2, %%ln, %%sel;\n\t"
      ".reg .s32 %%yi, %%tmp, %%exp_i, %%mant_i;\n\t"
      ".reg .pred %%p_sub, %%p_fin, %%p_zero, %%p_gt20;\n\t"
      "mul.f32 %%e, %1, 0f3FB8AA3B;\n\t"
      "ex2.approx.f32 %%e, %%e;\n\t"
      "add.f32 %%y, %%e, 0f3F800000;\n\t"
      "setp.lt.f32 %%p_sub, %%y, 0f00800000;\n\t"
      "mul.f32 %%y_scaled, %%y, 0f4B000000;\n\t"
      "selp.f32 %%y_norm, %%y_scaled, %%y, %%p_sub;\n\t"
      "selp.f32 %%bias, 0fC1B80000, 0f00000000, %%p_sub;\n\t"
      "mov.b32 %%yi, %%y_norm;\n\t"
      "add.s32 %%tmp, %%yi, -1059760811;\n\t"
      "and.b32 %%exp_i, %%tmp, -8388608;\n\t"
      "sub.s32 %%mant_i, %%yi, %%exp_i;\n\t"
      "cvt.rn.f32.s32 %%m_f, %%exp_i;\n\t"
      "fma.rn.ftz.f32 %%t1, %%m_f, 0f34000000, %%bias;\n\t"
      "mov.b32 %%f, %%mant_i;\n\t"
      "add.f32 %%f, %%f, 0fBF800000;\n\t"
      "fma.rn.ftz.f32 %%p, 0fBE055027, %%f, 0f3E1039F6;\n\t"
      "fma.rn.ftz.f32 %%p, %%p, %%f, 0fBDF8CDCC;\n\t"
      "fma.rn.ftz.f32 %%p, %%p, %%f, 0f3E0F2955;\n\t"
      "fma.rn.ftz.f32 %%p, %%p, %%f, 0fBE2AD8B9;\n\t"
      "fma.rn.ftz.f32 %%p, %%p, %%f, 0f3E4CED0B;\n\t"
      "fma.rn.ftz.f32 %%p, %%p, %%f, 0fBE7FFF22;\n\t"
      "fma.rn.ftz.f32 %%p, %%p, %%f, 0f3EAAAA78;\n\t"
      "fma.rn.ftz.f32 %%p, %%p, %%f, 0fBF000000;\n\t"
      "mul.f32 %%t2, %%f, %%p;\n\t"
      "fma.rn.ftz.f32 %%t2, %%t2, %%f, %%f;\n\t"
      "fma.rn.ftz.f32 %%ln, %%t1, 0f3F317218, %%t2;\n\t"
      "setp.lt.u32 %%p_fin, %%yi, 2139095040;\n\t"
      "@!%%p_fin fma.rn.ftz.f32 %%ln, %%y_norm, 0f7F800000, 0f7F800000;\n\t"
      "setp.eq.f32 %%p_zero, %%y_norm, 0f00000000;\n\t"
      "selp.f32 %%ln, 0fFF800000, %%ln, %%p_zero;\n\t"
      "setp.gt.f32 %%p_gt20, %1, 0f41A00000;\n\t"
      "selp.f32 %%sel, %1, %%ln, %%p_gt20;\n\t"
      "sqrt.approx.ftz.f32 %0, %%sel;\n\t"
      "}"
      : "=f"(t)
      : "f"(x));
  return t;
}

template <int E, int TOPK, typename IdxT, bool CG_LOAD, bool PRECOMPUTED_W = false, int SK = 1>
__device__ __forceinline__ void r_topk_warp_row(
    const float* __restrict__ row_logits,
    const float* __restrict__ corr_bias,
    float* __restrict__ row_weights,
    IdxT* __restrict__ row_ids,
    int32_t* __restrict__ smem_ids_row,
    float routed_scaling_factor,
    const void* __restrict__ input_ids_ptr,
    bool ids_is_i32,
    const float* __restrict__ bias_vl,
    int64_t image_sentinel_lo,
    const bool* __restrict__ is_padding_ptr,
    int row,
    int lane,
    int64_t split_stride = 0) {
  if (is_padding_ptr != nullptr && is_padding_ptr[row]) {
    if (lane < TOPK) {
      row_weights[lane] = 0.0f;
      row_ids[lane] = static_cast<IdxT>(-1);
      if (smem_ids_row != nullptr) {
        smem_ids_row[lane] = -1;
      }
    }
    return;
  }
  constexpr int NE = E / 32;  // 4 for 128, 8 for 256, 12 for 384
  bool use_vl = false;
  if (bias_vl != nullptr && input_ids_ptr != nullptr && image_sentinel_lo > 0) {
    const int64_t tok = ids_is_i32
        ? static_cast<int64_t>(static_cast<const int32_t*>(input_ids_ptr)[row])
        : static_cast<const int64_t*>(input_ids_ptr)[row];
    use_vl = (tok >= image_sentinel_lo) && (tok < image_sentinel_lo + 5);
  }
  const float* const bptr = use_vl ? bias_vl : corr_bias;

  float w[NE];
  float cur[NE];
#pragma unroll
  for (int k = 0; k < NE; ++k) {
    const int idx = k * 32 + lane;
    float lf = CG_LOAD ? __ldcg(row_logits + idx) : row_logits[idx];
    if constexpr (SK > 1) {
#pragma unroll
      for (int sk = 1; sk < SK; ++sk) {
        lf += CG_LOAD ? __ldcg(row_logits + (int64_t)sk * split_stride + idx)
                      : row_logits[(int64_t)sk * split_stride + idx];
      }
    }
    const float bf = bptr[idx];
    const float wi = PRECOMPUTED_W ? lf : r_triton_softplus_sqrt(lf);
    float ci = wi + bf;
    asm("{\n\t"
        ".reg .pred %%p;\n\t"
        "setp.num.f32 %%p, %0, %0;\n\t"
        "selp.f32 %0, %0, 0fF149F2CA, %%p;\n\t"
        "}"
        : "+f"(ci));
    w[k] = wi;
    cur[k] = ci;
  }

  float sel_w[TOPK];
  uint32_t sel_id[TOPK];
#pragma unroll
  for (int slot = 0; slot < TOPK; ++slot) {
    float bv = cur[0];
    uint32_t bi = static_cast<uint32_t>(lane);
    int bj = 0;
#pragma unroll
    for (int k = 1; k < NE; ++k) {
      if (cur[k] > bv) {
        bv = cur[k];
        bi = static_cast<uint32_t>(k * 32 + lane);
        bj = k;
      }
    }
    float wv = bv;
    uint32_t wi = bi;
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, wv, mask);
      const uint32_t oi = __shfl_xor_sync(0xffffffffu, wi, mask);
      if (ov > wv || (ov == wv && oi < wi)) {
        wv = ov;
        wi = oi;
      }
    }
    float my_w = 0.0f;
    if (bi == wi) {
#pragma unroll
      for (int k = 0; k < NE; ++k) {
        if (k == bj) {
          my_w = w[k] + 0.0f;
          cur[k] = __uint_as_float(0xFF800000u);
        }
      }
    }
    sel_w[slot] = __shfl_sync(0xffffffffu, my_w, static_cast<int>(wi & 31u));
    sel_id[slot] = wi;
  }

  float wsum;
  if constexpr (TOPK == 6) {
    // Exact Triton tree-sum order over 8 padded slots [w0,w1,w2,w3,w4,w5,0,0]
    wsum = ((sel_w[0] + sel_w[4]) + sel_w[2]) + ((sel_w[1] + sel_w[5]) + sel_w[3]);
  } else {
    // Exact Triton tree-sum order over 4 padded slots [w0,w1,w2,0]
    wsum = (sel_w[0] + sel_w[2]) + (sel_w[1] + 0.0f);
  }
  const float denom = (wsum > 0.0f) ? wsum : 1.0f;
  float scale;
  asm("div.full.f32 %0, %1, %2;" : "=f"(scale) : "f"(routed_scaling_factor), "f"(denom));

  if (lane < TOPK) {
    float sw = 0.0f;
    uint32_t sid = 0;
#pragma unroll
    for (int s = 0; s < TOPK; ++s) {
      if (lane == s) {
        sw = sel_w[s];
        sid = sel_id[s];
      }
    }
    row_weights[lane] = scale * sw;
    row_ids[lane] = static_cast<IdxT>(sid);
    if (smem_ids_row != nullptr) {
      smem_ids_row[lane] = static_cast<int32_t>(sid);
    }
  }
}

template <int E, int TOPK, typename IdxT>
__global__ void __launch_bounds__(32) dsv4_topk_v2_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ corr_bias,
    float* __restrict__ topk_weights,
    IdxT* __restrict__ topk_ids,
    float routed_scaling_factor,
    const void* __restrict__ input_ids_ptr,
    bool ids_is_i32,
    const float* __restrict__ bias_vl,
    int64_t image_sentinel_lo,
    const bool* __restrict__ is_padding_ptr) {
  const int row = blockIdx.x;
  const int lane = threadIdx.x;
  r_topk_warp_row<E, TOPK, IdxT, false>(
      logits + (int64_t)row * E, corr_bias,
      topk_weights + (int64_t)row * TOPK, topk_ids + (int64_t)row * TOPK,
      nullptr, routed_scaling_factor, input_ids_ptr, ids_is_i32,
      bias_vl, image_sentinel_lo, is_padding_ptr, row, lane);
}

// 4-warp (128-thread) per-token top-k for E=384, TOPK=6:
// Each thread processes only 3 experts (384/128) instead of 12 -> 4x fewer expf/logf/sqrtf!
// 100% bitwise-identical tie-breaking and tree-sum order vs dsv4_topk_v2_kernel.
template <typename IdxT>
__global__ void __launch_bounds__(128) dsv4_topk_v2_4w_384_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ corr_bias,
    float* __restrict__ topk_weights,
    IdxT* __restrict__ topk_ids,
    float routed_scaling_factor,
    const void* __restrict__ input_ids_ptr,
    bool ids_is_i32,
    const float* __restrict__ bias_vl,
    int64_t image_sentinel_lo,
    const bool* __restrict__ is_padding_ptr) {
  const int row = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  float* row_w = topk_weights + (int64_t)row * 6;
  IdxT* row_i = topk_ids + (int64_t)row * 6;

  if (is_padding_ptr != nullptr && is_padding_ptr[row]) {
    if (tid < 6) {
      row_w[tid] = 0.0f;
      row_i[tid] = static_cast<IdxT>(-1);
    }
    return;
  }

  bool use_vl = false;
  if (bias_vl != nullptr && input_ids_ptr != nullptr && image_sentinel_lo > 0) {
    const int64_t tok = ids_is_i32
        ? static_cast<int64_t>(static_cast<const int32_t*>(input_ids_ptr)[row])
        : static_cast<const int64_t*>(input_ids_ptr)[row];
    use_vl = (tok >= image_sentinel_lo) && (tok < image_sentinel_lo + 5);
  }
  const float* bias_ptr = use_vl ? bias_vl : corr_bias;
  const float* row_logits = logits + (int64_t)row * 384;

  float w[3], cur[3];
#pragma unroll
  for (int k = 0; k < 3; ++k) {
    const int idx = k * 128 + tid;
    const float wi = r_triton_softplus_sqrt(row_logits[idx]);
    float ci = wi + bias_ptr[idx];
    asm("{\n\t"
        ".reg .pred %%p;\n\t"
        "setp.num.f32 %%p, %0, %0;\n\t"
        "selp.f32 %0, %0, 0fF149F2CA, %%p;\n\t"
        "}"
        : "+f"(ci));
    w[k] = wi;
    cur[k] = ci;
  }

  __shared__ float s_v[4];
  __shared__ uint32_t s_i[4];
  __shared__ float s_w[4];

  float sel_w[6];
  uint32_t sel_id[6];
#pragma unroll
  for (int slot = 0; slot < 6; ++slot) {
    float bv = cur[0];
    uint32_t bi = static_cast<uint32_t>(tid);
    int bj = 0;
#pragma unroll
    for (int k = 1; k < 3; ++k) {
      if (cur[k] > bv) {
        bv = cur[k];
        bi = static_cast<uint32_t>(k * 128 + tid);
        bj = k;
      }
    }
    float wv = bv;
    uint32_t wi = bi;
#pragma unroll
    for (int mask = 16; mask >= 1; mask >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, wv, mask);
      const uint32_t oi = __shfl_xor_sync(0xffffffffu, wi, mask);
      if (ov > wv || (ov == wv && oi < wi)) {
        wv = ov;
        wi = oi;
      }
    }
    float my_w = 0.0f;
    if (bi == wi) {
      my_w = (bj == 0 ? w[0] : (bj == 1 ? w[1] : w[2])) + 0.0f;
    }
    const float win_w = __shfl_sync(0xffffffffu, my_w, static_cast<int>(wi & 31u));
    if (lane == 0) {
      s_v[warp] = wv;
      s_i[warp] = wi;
      s_w[warp] = win_w;
    }
    __syncthreads();
    float gv = s_v[0];
    uint32_t gi = s_i[0];
    float gw = s_w[0];
#pragma unroll
    for (int ww = 1; ww < 4; ++ww) {
      const float ov = s_v[ww];
      const uint32_t oi = s_i[ww];
      if (ov > gv || (ov == gv && oi < gi)) {
        gv = ov;
        gi = oi;
        gw = s_w[ww];
      }
    }
    if (bi == gi) {
      if (bj == 0) cur[0] = __uint_as_float(0xFF800000u);
      else if (bj == 1) cur[1] = __uint_as_float(0xFF800000u);
      else cur[2] = __uint_as_float(0xFF800000u);
    }
    sel_w[slot] = gw;
    sel_id[slot] = gi;
    __syncthreads();
  }

  if (tid < 6) {
    const float wsum = ((sel_w[0] + sel_w[4]) + sel_w[2]) + ((sel_w[1] + sel_w[5]) + sel_w[3]);
    const float denom = (wsum > 0.0f) ? wsum : 1.0f;
    float scale;
    asm("div.full.f32 %0, %1, %2;" : "=f"(scale) : "f"(routed_scaling_factor), "f"(denom));
    float sw = 0.0f;
    uint32_t sid = 0;
#pragma unroll
    for (int s = 0; s < 6; ++s) {
      if (tid == s) { sw = sel_w[s]; sid = sel_id[s]; }
    }
    row_w[tid] = scale * sw;
    row_i[tid] = static_cast<IdxT>(sid);
  }
}

}  // namespace r2_router

void dsv4_topk_v2(
    const at::Tensor& logits,
    const at::Tensor& corr_bias,
    at::Tensor& topk_weights,
    at::Tensor& topk_ids,
    double routed_scaling_factor,
    const c10::optional<at::Tensor>& input_ids_opt,
    const c10::optional<at::Tensor>& bias_vl_opt,
    int64_t image_sentinel_lo,
    const c10::optional<at::Tensor>& is_padding_opt) {
  TORCH_CHECK(logits.is_cuda(), "dsv4_topk_v2: expected CUDA tensors");
  TORCH_CHECK(corr_bias.device() == logits.device(), "corr_bias device");
  TORCH_CHECK(topk_weights.device() == logits.device(), "topk_weights device");
  TORCH_CHECK(topk_ids.device() == logits.device(), "topk_ids device");
  TORCH_CHECK(!input_ids_opt || (input_ids_opt->device() == logits.device() && input_ids_opt->is_contiguous()), "input_ids_opt");
  TORCH_CHECK(!bias_vl_opt || (bias_vl_opt->device() == logits.device() && bias_vl_opt->is_contiguous()), "bias_vl_opt");
  TORCH_CHECK(!is_padding_opt || (is_padding_opt->device() == logits.device() && is_padding_opt->is_contiguous()), "is_padding_opt");
  const int M = static_cast<int>(logits.size(0));
  const int E = static_cast<int>(logits.size(1));
  const int topk = static_cast<int>(topk_ids.size(1));
  if (M == 0) return;
  TORCH_CHECK(logits.is_contiguous() && logits.scalar_type() == at::kFloat, "logits");
  TORCH_CHECK(corr_bias.is_contiguous() && corr_bias.scalar_type() == at::kFloat && corr_bias.numel() == E,
              "corr_bias");
  TORCH_CHECK(topk_weights.is_contiguous() && topk_weights.scalar_type() == at::kFloat && topk_ids.is_contiguous(),
              "outputs");
  TORCH_CHECK(topk_weights.is_contiguous() && topk_ids.is_contiguous() &&
              topk_weights.numel() == int64_t(M) * topk && topk_ids.numel() == int64_t(M) * topk &&
              corr_bias.is_contiguous() && corr_bias.numel() == E, "router outputs/bias");
  const bool* pad_ptr = nullptr;
  if (is_padding_opt.has_value() && is_padding_opt->defined()) {
    TORCH_CHECK(
        is_padding_opt->is_contiguous() && is_padding_opt->scalar_type() == at::kBool &&
            is_padding_opt->numel() >= M &&
            (topk_ids.scalar_type() == at::kInt || topk_ids.scalar_type() == at::kLong),
        "is_padding");
    pad_ptr = is_padding_opt->data_ptr<bool>();
  }
  const void* ids_ptr = nullptr;
  bool ids_is_i32 = true;
  const float* bvl_ptr = nullptr;
  if (bias_vl_opt.has_value() && bias_vl_opt->defined() && image_sentinel_lo > 0) {
    TORCH_CHECK(input_ids_opt.has_value() && input_ids_opt->defined() && input_ids_opt->is_contiguous(), "input_ids");
    TORCH_CHECK(bias_vl_opt->is_contiguous() && bias_vl_opt->scalar_type() == at::kFloat, "bias_vl");
    TORCH_CHECK(input_ids_opt->numel() >= M && bias_vl_opt->numel() >= E &&
                image_sentinel_lo <= INT64_MAX - 5, "VL metadata bounds");
    ids_ptr = input_ids_opt->data_ptr();
    ids_is_i32 = (input_ids_opt->scalar_type() == at::kInt);
    TORCH_CHECK(ids_is_i32 || input_ids_opt->scalar_type() == at::kLong, "input_ids dtype");
    bvl_ptr = bias_vl_opt->data_ptr<float>();
  }
  const at::cuda::OptionalCUDAGuard guard(logits.device());
  auto st = at::cuda::getCurrentCUDAStream();
  const float rsf = static_cast<float>(routed_scaling_factor);

#define LAUNCH_TV2(E_VAL, TOPK_VAL, IDX_T)                                                        \
  r2_router::dsv4_topk_v2_kernel<E_VAL, TOPK_VAL, IDX_T><<<M, 32, 0, st>>>(                       \
      logits.data_ptr<float>(), corr_bias.data_ptr<float>(),                                      \
      topk_weights.data_ptr<float>(), reinterpret_cast<IDX_T*>(topk_ids.data_ptr()),              \
      rsf, ids_ptr, ids_is_i32, bvl_ptr, image_sentinel_lo, pad_ptr)

  if (E == 384 && topk == 6) {
#define LAUNCH_TV2_4W(IDX_T)                                                                      \
  r2_router::dsv4_topk_v2_4w_384_kernel<IDX_T><<<M, 128, 0, st>>>(                                \
      logits.data_ptr<float>(), corr_bias.data_ptr<float>(),                                      \
      topk_weights.data_ptr<float>(), reinterpret_cast<IDX_T*>(topk_ids.data_ptr()),              \
      rsf, ids_ptr, ids_is_i32, bvl_ptr, image_sentinel_lo, pad_ptr)
    if (topk_ids.scalar_type() == at::kInt) LAUNCH_TV2_4W(int32_t);
    else if (topk_ids.scalar_type() == at::kUInt32) LAUNCH_TV2_4W(uint32_t);
    else { TORCH_CHECK(topk_ids.scalar_type() == at::kLong, "ids dtype"); LAUNCH_TV2_4W(int64_t); }
#undef LAUNCH_TV2_4W
  } else if (E == 256 && topk == 6) {
    if (topk_ids.scalar_type() == at::kInt) LAUNCH_TV2(256, 6, int32_t);
    else if (topk_ids.scalar_type() == at::kUInt32) LAUNCH_TV2(256, 6, uint32_t);
    else { TORCH_CHECK(topk_ids.scalar_type() == at::kLong, "ids dtype"); LAUNCH_TV2(256, 6, int64_t); }
  } else if (E == 128 && topk == 3) {
    if (topk_ids.scalar_type() == at::kInt) LAUNCH_TV2(128, 3, int32_t);
    else if (topk_ids.scalar_type() == at::kUInt32) LAUNCH_TV2(128, 3, uint32_t);
    else { TORCH_CHECK(topk_ids.scalar_type() == at::kLong, "ids dtype"); LAUNCH_TV2(128, 3, int64_t); }
  } else {
    TORCH_CHECK(false, "unsupported (E, topk) in dsv4_topk_v2");
  }
#undef LAUNCH_TV2
}

// ============================================================================
// 8. Ultra-Fast In-Place Q GPT-J RoPE + KV GPT-J RoPE + MXFP8 Paged Insert
//    Replaces fused_deepseek_v4_qnorm_rope_kv_rope_quant_insert when
//    apply_q_norm=False, kv_mxfp8=True, apply_q_rope=True, pad_to==H (16).
//    Eliminates [M, 16, 512] allocation + 448-dim NOPE copy (~2.2 us vs 11.3 us!)
// ============================================================================
__global__ void __launch_bounds__(256) fast_qrope_kv_mxfp8_insert_kernel(
    __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ kv,
    uint8_t* __restrict__ swa_kv_cache,
    int64_t kv_blk_stride,
    const int64_t* __restrict__ slot_mapping,
    const int64_t* __restrict__ positions,
    const float* __restrict__ cos_sin_cache,
    int H,
    int block_size, int64_t blocks, int64_t num_positions) {
  const int m = blockIdx.x;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int64_t pos = positions[m];
  const bool valid = pos >= 0 && pos < num_positions;
  const float* cs = valid ? cos_sin_cache + pos * 64 : nullptr;

  if (blockIdx.y == 0) {
    if (!valid) return;
    // In-place GPT-J RoPE on Q[..., 448:512] across all H heads (2 heads/warp for H=16)
    const float c = __ldg(cs + lane);
    const float s = __ldg(cs + 32 + lane);
    for (int h = warp; h < H; h += 8) {
      __nv_bfloat162* qp = reinterpret_cast<__nv_bfloat162*>(
          q + ((int64_t)m * H + h) * 512 + 448 + 2 * lane);
      const float2 v = __bfloat1622float2(*qp);
      const float y0 = v.x * c - v.y * s;
      const float y1 = v.y * c + v.x * s;
      *qp = __floats2bfloat162_rn(y0, y1);
    }
    return;
  }

  // KV GPT-J RoPE on [448:512] + 16x32 MXFP8 (E4M3 + UE8M0) quant + 528B paged insert
  const int64_t slot = slot_mapping[m];
  if (slot < 0) return;
  const int64_t blk = slot / block_size;
  if (blk >= blocks) return;
  const int64_t off = slot - blk * block_size;
  uint8_t* dst = swa_kv_cache + blk * kv_blk_stride + off * 528;
  if (!valid) {
    for (int i = tid; i < 528; i += blockDim.x) dst[i] = 0;
    return;
  }
  const __nv_bfloat16* kv_row = kv + (int64_t)m * 512;

#pragma unroll
  for (int it = 0; it < 2; ++it) {
    const int g = warp + it * 8;
    const int col = g * 32 + lane;
    float v = __bfloat162float(__ldg(kv_row + col));
    if (g >= 14) {
      const float partner = __shfl_xor_sync(0xffffffffu, v, 1);
      const int pair = ((g - 14) << 4) + (lane >> 1);
      const float c = __ldg(cs + pair);
      const float s = __ldg(cs + 32 + pair);
      const float even = (lane & 1) ? partner : v;
      const float odd = (lane & 1) ? v : partner;
      v = (lane & 1) ? (odd * c + even * s) : (even * c - odd * s);
      v = __bfloat162float(__float2bfloat16(v));
    }
    float am = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
    }
    const uint32_t bits = __float_as_uint(fmaxf(am, 1e-4f) * (1.0f / 448.0f));
    const uint32_t ue8m0 = ((bits + 0x7FFFFFu) >> 23) & 0xFFu;
    const float inv = __uint_as_float((254u - ue8m0) << 23);
    const uint8_t q8 =
        static_cast<uint8_t>(__nv_cvt_float_to_fp8(v * inv, __NV_SATFINITE, __NV_E4M3));
    dst[col] = q8;
    if (lane == 0) dst[512 + g] = static_cast<uint8_t>(ue8m0);
  }
}

void fast_qrope_kv_mxfp8_insert(
    at::Tensor& q,
    const at::Tensor& kv,
    at::Tensor& swa_kv_cache,
    const at::Tensor& slot_mapping,
    const at::Tensor& positions,
    const at::Tensor& cos_sin_cache,
    int64_t block_size) {
  TORCH_CHECK(q.is_cuda(), "fast_qrope_kv_mxfp8_insert: expected CUDA tensors");
  TORCH_CHECK(kv.device() == q.device(), "kv device");
  TORCH_CHECK(swa_kv_cache.device() == q.device(), "swa_kv_cache device");
  TORCH_CHECK(q.dim() == 3 && q.size(0) <= INT32_MAX && q.size(1) <= INT32_MAX, "q shape");
  const int M = static_cast<int>(q.size(0));
  const int H = static_cast<int>(q.size(1));
  TORCH_CHECK(slot_mapping.is_cuda() && slot_mapping.device() == q.device() &&
              slot_mapping.is_contiguous() && slot_mapping.dim() == 1 &&
              slot_mapping.size(0) >= M, "slot_mapping must be contiguous CUDA [>=M]");
  TORCH_CHECK(positions.is_cuda() && positions.device() == q.device() &&
              positions.is_contiguous() && positions.dim() == 1 &&
              positions.size(0) >= M, "positions must be contiguous CUDA [>=M]");
  TORCH_CHECK(cos_sin_cache.device() == q.device(), "cos_sin_cache device");
  TORCH_CHECK(q.dim() == 3 && q.size(2) == 512 && q.is_contiguous() &&
                  q.scalar_type() == at::kBFloat16,
              "fast_qrope_kv_mxfp8_insert: q [M, H, 512] bf16 contiguous");
  TORCH_CHECK(kv.dim() == 2 && kv.size(0) == M && kv.size(1) == 512 &&
                  kv.is_contiguous() && kv.scalar_type() == at::kBFloat16,
              "fast_qrope_kv_mxfp8_insert: kv [M, 512] bf16 contiguous");
  TORCH_CHECK(swa_kv_cache.dim() == 2 && swa_kv_cache.scalar_type() == at::kByte &&
                  swa_kv_cache.stride(1) == 1,
              "fast_qrope_kv_mxfp8_insert: swa_kv_cache 2d uint8");
  TORCH_CHECK(block_size > 0 && block_size <= INT32_MAX && swa_kv_cache.size(1) >= block_size * 528 &&
              (swa_kv_cache.size(0) <= 1 || swa_kv_cache.stride(0) >= block_size * 528) &&
              cos_sin_cache.dim() == 2 && cos_sin_cache.is_contiguous(), "RoPE metadata");
  TORCH_CHECK(slot_mapping.scalar_type() == at::kLong && positions.scalar_type() == at::kLong &&
                  cos_sin_cache.scalar_type() == at::kFloat && cos_sin_cache.size(1) == 64,
              "fast_qrope_kv_mxfp8_insert: metadata dtypes/shapes");
  if (M == 0) return;
  TORCH_CHECK(reinterpret_cast<uintptr_t>(q.data_ptr()) % 4 == 0, "q alignment");
  const at::cuda::OptionalCUDAGuard guard(q.device());
  auto st = at::cuda::getCurrentCUDAStream();
  dim3 grid(M, 2);
  fast_qrope_kv_mxfp8_insert_kernel<<<grid, 256, 0, st>>>(
      reinterpret_cast<__nv_bfloat16*>(q.data_ptr()),
      reinterpret_cast<const __nv_bfloat16*>(kv.data_ptr()),
      swa_kv_cache.data_ptr<uint8_t>(),
      swa_kv_cache.stride(0),
      slot_mapping.data_ptr<int64_t>(),
      positions.data_ptr<int64_t>(),
      cos_sin_cache.data_ptr<float>(),
      H,
      static_cast<int>(block_size), swa_kv_cache.size(0), cos_sin_cache.size(0));
}

}  // namespace dsv41_r2

TORCH_LIBRARY(_dsv41_r2_C, m) {
  m.def("det_align_v2(Tensor ids, Tensor? emap, int global_e, int local_e, int BS, Tensor(a!) sorted, Tensor(b!) eids, Tensor(c!) ntpp) -> ()");
  m.def("woa_mxfp8_splitk(Tensor x, Tensor w_u8, Tensor s_u8, bool bf16_mul, int split, Tensor(a!) part, Tensor(b!) tile_cnt, Tensor(c!) y) -> ()");
  m.def("woa_marlin_ksplit(Tensor x, Tensor w_marlin, Tensor s_marlin, Tensor(a!) part, Tensor(b!) out) -> ()");
  m.def("woa_marlin_ksplit_cfg(Tensor x, Tensor w_marlin, Tensor s_marlin, Tensor(a!) part, Tensor(b!) out, int cfg) -> ()");
  m.def("dequant_marlin_mxfp8(Tensor w_marlin, Tensor s_marlin, Tensor(a!) out_bf16, int size_n, int size_k) -> ()");
  m.def("dequant_row_mxfp8(Tensor w_u8, Tensor s_u8, Tensor(a!) out_bf16) -> ()");
  m.def("dsv4_topk_v2(Tensor logits, Tensor corr_bias, Tensor(a!) topk_weights, Tensor(b!) topk_ids, float routed_scaling_factor, Tensor? input_ids, Tensor? bias_vl, int image_sentinel_lo, Tensor? is_padding=None) -> ()");
  m.def("fast_qrope_kv_mxfp8_insert(Tensor(a!) q, Tensor kv, Tensor(b!) swa_kv_cache, Tensor slot_mapping, Tensor positions, Tensor cos_sin_cache, int block_size) -> ()");
}

TORCH_LIBRARY_IMPL(_dsv41_r2_C, CUDA, m) {
  m.impl("det_align_v2", &dsv41_r2::det_align_v2);
  m.impl("woa_mxfp8_splitk", &dsv41_r2::woa_mxfp8_splitk);
  m.impl("woa_marlin_ksplit", &dsv41_r2::woa_marlin_ksplit);
  m.impl("woa_marlin_ksplit_cfg", &dsv41_r2::woa_marlin_ksplit_cfg);
  m.impl("dequant_marlin_mxfp8", &dsv41_r2::dequant_marlin_mxfp8);
  m.impl("dequant_row_mxfp8", &dsv41_r2::dequant_row_mxfp8);
  m.impl("dsv4_topk_v2", &dsv41_r2::dsv4_topk_v2);
  m.impl("fast_qrope_kv_mxfp8_insert", &dsv41_r2::fast_qrope_kv_mxfp8_insert);
}
