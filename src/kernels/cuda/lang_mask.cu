// src/kernels/cuda/lang_mask.cu - GPU Margin-Aware MTHR + sentinel guard kernels.
//
// Adapted from Burntgogi/qwen4-35B-lang-output (Apache-2.0).
#include "basalt/kernels/lang_mask.hpp"

#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace basalt::kernels {
namespace {

__device__ __forceinline__ int float_to_ordered_int(float f) {
    const int i = __float_as_int(f);
    return (i >= 0) ? i : (i ^ 0x7fffffff);
}

__device__ __forceinline__ float ordered_int_to_float(int i) {
    const int u = (i >= 0) ? i : (i ^ 0x7fffffff);
    return __int_as_float(u);
}

// d_stats layout: [0]=nonfinite, [1]=has_valid, [2]=max_valid_ord, [3]=max_forbid_ord.
__global__ void lang_mthr_init_stats_kernel(int* __restrict__ stats) {
    const int ninf_ord = (int) (0xff800000u ^ 0x7fffffffu);
    stats[0] = 0;
    stats[1] = 0;
    stats[2] = ninf_ord;
    stats[3] = ninf_ord;
}

// Pass 1: Read-only vectorized float4 scan of src_logits under 1-bit allow_mask.
// Computes nonfinite, has_valid, max_valid_ord, max_forbid_ord via warp + block reduction.
__global__ void lang_mthr_stats_kernel(const float* __restrict__ src_logits, int n_vocab,
                                       const uint32_t* __restrict__ allow_mask, int* __restrict__ stats) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const float ninf = __int_as_float(0xff800000u);

    int local_nf = 0;
    int local_hv = 0;
    float local_mv = ninf;
    float local_mf = ninf;

    auto process_lane = [&](float val, bool ok) {
        if (ok) {
            if (isnan(val) || (isinf(val) && val > 0.0f)) {
                local_nf = 1;
            } else if (!isinf(val)) {
                local_hv = 1;
                if (val > local_mv) local_mv = val;
            }
        } else {
            if (!isnan(val) && !isinf(val) && val > local_mf) local_mf = val;
        }
    };

    const int n_vec4 = n_vocab >> 2;
    const bool aligned4 = ((((uintptr_t) src_logits) & 15u) == 0u);
    if (aligned4) {
        const float4* __restrict__ l4 = reinterpret_cast<const float4*>(src_logits);
        for (int q = tid; q < n_vec4; q += stride) {
            const int v = q << 2;
            const uint32_t m4 = (allow_mask[v >> 5] >> (v & 31)) & 0xFu;
            const float4 val = l4[q];
            if (m4 == 0xFu) {
                const float arr[4] = {val.x, val.y, val.z, val.w};
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float x = arr[k];
                    if (isnan(x) || (isinf(x) && x > 0.0f)) local_nf = 1;
                    else if (!isinf(x)) {
                        local_hv = 1;
                        if (x > local_mv) local_mv = x;
                    }
                }
            } else if (m4 == 0u) {
                const float arr[4] = {val.x, val.y, val.z, val.w};
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float x = arr[k];
                    if (!isnan(x) && !isinf(x) && x > local_mf) local_mf = x;
                }
            } else {
                process_lane(val.x, (m4 & 1u) != 0u);
                process_lane(val.y, (m4 & 2u) != 0u);
                process_lane(val.z, (m4 & 4u) != 0u);
                process_lane(val.w, (m4 & 8u) != 0u);
            }
        }
        for (int v = (n_vec4 << 2) + tid; v < n_vocab; v += stride) {
            const bool ok = ((allow_mask[v >> 5] >> (v & 31)) & 1u) != 0u;
            process_lane(src_logits[v], ok);
        }
    } else {
        for (int v = tid; v < n_vocab; v += stride) {
            const bool ok = ((allow_mask[v >> 5] >> (v & 31)) & 1u) != 0u;
            process_lane(src_logits[v], ok);
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_nf |= __shfl_down_sync(0xFFFFFFFFu, local_nf, off);
        local_hv |= __shfl_down_sync(0xFFFFFFFFu, local_hv, off);
        local_mv = fmaxf(local_mv, __shfl_down_sync(0xFFFFFFFFu, local_mv, off));
        local_mf = fmaxf(local_mf, __shfl_down_sync(0xFFFFFFFFu, local_mf, off));
    }

    __shared__ int s_nf[32];
    __shared__ int s_hv[32];
    __shared__ float s_mv[32];
    __shared__ float s_mf[32];
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (lane == 0) {
        s_nf[warp] = local_nf;
        s_hv[warp] = local_hv;
        s_mv[warp] = local_mv;
        s_mf[warp] = local_mf;
    }
    __syncthreads();

    if (warp == 0) {
        const int nwarps = (blockDim.x + 31) >> 5;
        int w_nf = (lane < nwarps) ? s_nf[lane] : 0;
        int w_hv = (lane < nwarps) ? s_hv[lane] : 0;
        float w_mv = (lane < nwarps) ? s_mv[lane] : ninf;
        float w_mf = (lane < nwarps) ? s_mf[lane] : ninf;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            w_nf |= __shfl_down_sync(0xFFFFFFFFu, w_nf, off);
            w_hv |= __shfl_down_sync(0xFFFFFFFFu, w_hv, off);
            w_mv = fmaxf(w_mv, __shfl_down_sync(0xFFFFFFFFu, w_mv, off));
            w_mf = fmaxf(w_mf, __shfl_down_sync(0xFFFFFFFFu, w_mf, off));
        }
        if (lane == 0) {
            if (w_nf) atomicOr(&stats[0], 1);
            if (w_hv) atomicOr(&stats[1], 1);
            if (w_mv > ninf) atomicMax(&stats[2], float_to_ordered_int(w_mv));
            if (w_mf > ninf) atomicMax(&stats[3], float_to_ordered_int(w_mf));
        }
    }
}

// Pass 2: Copies src_logits -> dst_logits and conditionally boosts allowed target-script logits by +delta
// iff max_forbid > max_valid + margin (Margin-Aware MTHR).
__global__ void lang_mthr_boost_copy_kernel(const float* __restrict__ src_logits, float* __restrict__ dst_logits,
                                            int n_vocab, const uint32_t* __restrict__ allow_mask,
                                            const uint32_t* __restrict__ target_bits, const int* __restrict__ stats,
                                            float delta, float margin) {
    const float mv = ordered_int_to_float(stats[2]);
    const float mf = ordered_int_to_float(stats[3]);
    const bool boost = (delta > 0.0f && target_bits != nullptr && (mf > mv + margin));

    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;

    const int n_vec4 = n_vocab >> 2;
    const bool aligned4 = ((((uintptr_t) src_logits) & 15u) == 0u) && ((((uintptr_t) dst_logits) & 15u) == 0u);
    if (aligned4) {
        const float4* __restrict__ s4 = reinterpret_cast<const float4*>(src_logits);
        float4* __restrict__ d4 = reinterpret_cast<float4*>(dst_logits);
        for (int q = tid; q < n_vec4; q += stride) {
            float4 val = s4[q];
            if (boost) {
                const int v = q << 2;
                const int w = v >> 5;
                const int sh = v & 31;
                const uint32_t t4 = ((allow_mask[w] & target_bits[w]) >> sh) & 0xFu;
                if (t4) {
                    if ((t4 & 1u) && isfinite(val.x)) val.x += delta;
                    if ((t4 & 2u) && isfinite(val.y)) val.y += delta;
                    if ((t4 & 4u) && isfinite(val.z)) val.z += delta;
                    if ((t4 & 8u) && isfinite(val.w)) val.w += delta;
                }
            }
            d4[q] = val;
        }
        for (int v = (n_vec4 << 2) + tid; v < n_vocab; v += stride) {
            float x = src_logits[v];
            if (boost && isfinite(x)) {
                const uint32_t bit = ((allow_mask[v >> 5] & target_bits[v >> 5]) >> (v & 31)) & 1u;
                if (bit) x += delta;
            }
            dst_logits[v] = x;
        }
    } else {
        for (int v = tid; v < n_vocab; v += stride) {
            float x = src_logits[v];
            if (boost && isfinite(x)) {
                const uint32_t bit = ((allow_mask[v >> 5] & target_bits[v >> 5]) >> (v & 31)) & 1u;
                if (bit) x += delta;
            }
            dst_logits[v] = x;
        }
    }
}

// Pass 3: Post-sample_tokens sentinel guard + auto-reset of stats for next hit (zero cudaMemsetAsync!).
__global__ void lang_sentinel_guard_and_reset_kernel(int* __restrict__ out, int* __restrict__ stats) {
    if (stats[0]) out[0] = -2;
    else if (!stats[1]) out[0] = -1;
    const int ninf_ord = (int) (0xff800000u ^ 0x7fffffffu);
    stats[0] = 0;
    stats[1] = 0;
    stats[2] = ninf_ord;
    stats[3] = ninf_ord;
}

}  // namespace

void init_lang_mthr_stats(int* d_stats, void* stream) {
    lang_mthr_init_stats_kernel<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(d_stats);
}

void launch_lang_mthr_row(const float* src_logits, float* dst_logits, int n_vocab,
                          const uint32_t* d_allow_mask, const uint32_t* d_target_bits,
                          int* d_stats, float delta, float margin, void* stream) {
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    constexpr int kThreads = 256;
    const int blocks = ((n_vocab + 3) / 4 + kThreads - 1) / kThreads;
    const int grid = blocks < 128 ? (blocks > 0 ? blocks : 1) : 128;
    lang_mthr_stats_kernel<<<grid, kThreads, 0, s>>>(src_logits, n_vocab, d_allow_mask, d_stats);
    lang_mthr_boost_copy_kernel<<<grid, kThreads, 0, s>>>(src_logits, dst_logits, n_vocab, d_allow_mask,
                                                          d_target_bits, d_stats, delta, margin);
}

void launch_lang_sentinel_guard(int* d_out, int* d_stats, void* stream) {
    lang_sentinel_guard_and_reset_kernel<<<1, 1, 0, static_cast<cudaStream_t>(stream)>>>(d_out, d_stats);
}

}  // namespace basalt::kernels
