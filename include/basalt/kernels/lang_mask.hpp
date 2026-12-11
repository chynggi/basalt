// include/basalt/kernels/lang_mask.hpp - GPU Margin-Aware MTHR + sentinel guard for language-policy resampling.
//
// Adapted from Burntgogi/qwen4-35B-lang-output (Apache-2.0) for Basalt's resample_row() path:
// - Reads `src_logits` read-only (never corrupts head_logits_ for subsequent grammar/logprobs consumers).
// - Uses L2-resident 1-bit `allow_mask` and `target_bits` (~31 KiB each for 248K vocab).
// - Pass 1 computes max_valid, max_forbid, nonfinite, has_valid in a vectorized float4 pass.
// - Pass 2 copies src -> dst while boosting finite allowed target-script logits by +delta IFF
//   max_forbid > max_valid + margin (zero host sync between passes).
// - Pass 3 (after sample_tokens) enforces sentinels (-2 nonfinite, -1 empty support) and resets stats on GPU.
#pragma once

#include <cstdint>

namespace basalt::kernels {

/// Host-side MTHR specification passed into resample_row_mthr().
struct MthrSpec {
    const uint32_t* target_bits = nullptr;  // host packed bitset [(n_vocab + 31) / 32] of target-script tokens
    uint64_t target_key = 0;                // stable cache key to skip redundant H2D upload
    float delta = 0.0f;                     // +delta logit boost when max_forbid > max_valid + margin
    float margin = 0.5f;                    // margin threshold
};

/// Launches Pass 1 (stats over src_logits + d_allow_mask) and Pass 2 (copy src_logits -> dst_logits with
/// conditional +delta boost on allowed target-script tokens when max_forbid > max_valid + margin).
/// `d_stats` must point to 4 device ints initialized via `init_lang_mthr_stats()` (and auto-reset by Pass 3).
/// All pointers except `stream` are device pointers.
void launch_lang_mthr_row(const float* src_logits, float* dst_logits, int n_vocab,
                          const uint32_t* d_allow_mask, const uint32_t* d_target_bits,
                          int* d_stats, float delta, float margin, void* stream);

/// Initializes the 4-int device stats buffer `[nonfinite=0, has_valid=0, max_valid=-inf, max_forbid=-inf]`.
void init_lang_mthr_stats(int* d_stats, void* stream);

/// Pass 3 (post-sample_tokens): overwrites `d_out[0]` with -2 (nonfinite) or -1 (empty support) so token 0
/// can never leak on strict protected paths, and resets `d_stats` on GPU for the next hit.
void launch_lang_sentinel_guard(int* d_out, int* d_stats, void* stream);

}  // namespace basalt::kernels
