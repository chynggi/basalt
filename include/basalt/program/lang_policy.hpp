// include/basalt/program/lang_policy.hpp - UTF-8 byte-level DFA language output policy + CH_TOOL + MTHR guard.
//
// Core ByteDfa / CompiledPolicy (.q4lp v4 format) adapted from Burntgogi/qwen4-35B-lang-output (Apache-2.0).
// Integrated into Basalt's decode_loop / batch_round / resample_row_mthr path for zero-overhead unhit decode.
#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "basalt/kernels/lang_mask.hpp"

namespace basalt::program {

namespace q4lp {

constexpr uint16_t INVALID_STATE = 0xFFFFu;
constexpr uint16_t DIST_INF = 0xFFFFu;
constexpr uint8_t CP_FORBIDDEN = 0, CP_NEUTRAL = 1, CP_BASE_GENERAL = 2, CP_BASE_KANA = 3,
                  CP_BASE_CYRL = 4, CP_COMB_GENERAL = 5, CP_COMB_KANA = 6, CP_COMB_CYRL = 7;

struct Edge {
    uint32_t token;
    uint16_t next;
    uint16_t dist;
};

struct ByteDfa {
    uint16_t num_roots = 2;
    uint16_t num_states = 2;
    std::vector<std::array<uint16_t, 256>> root_trans;
    std::vector<std::array<uint16_t, 64>> mid_trans;

    static inline uint16_t target_root(uint16_t r, uint8_t cls, uint16_t nr) noexcept {
        switch (cls) {
            case CP_NEUTRAL: return 0;
            case CP_BASE_GENERAL: return 1;
            case CP_BASE_KANA: return nr >= 3 ? 2 : INVALID_STATE;
            case CP_BASE_CYRL: return nr >= 4 ? 3 : (nr == 3 ? 2 : INVALID_STATE);
            case CP_COMB_GENERAL: return r == 0 ? INVALID_STATE : r;
            case CP_COMB_KANA: return (nr >= 3 && r == 2) ? 2 : INVALID_STATE;
            case CP_COMB_CYRL: {
                const uint16_t cyrl_r = nr >= 4 ? 3 : (nr == 3 ? 2 : INVALID_STATE);
                return (cyrl_r != INVALID_STATE && r == cyrl_r) ? cyrl_r : INVALID_STATE;
            }
            default: return INVALID_STATE;
        }
    }

    static ByteDfa build(const uint8_t* cp_class, uint16_t nr);

    inline uint16_t step_byte(uint16_t st, uint8_t b) const noexcept {
        if (st < num_roots) return root_trans[st][b];
        if (st >= num_states || b < 0x80u || b >= 0xC0u) return INVALID_STATE;
        return mid_trans[st - num_roots][b - 0x80u];
    }

    inline uint16_t step_bytes(uint16_t st, const uint8_t* p, size_t n) const noexcept {
        for (size_t i = 0; i < n && st != INVALID_STATE; ++i) st = step_byte(st, p[i]);
        return st;
    }
};

struct CompiledPolicy {
    ByteDfa dfa;
    uint32_t vocab_size = 0;
    uint32_t bit_words = 0;
    uint32_t cont_token_count = 0;
    uint16_t max_closing_dist = 0;
    std::vector<uint32_t> eos_ids, tok_offsets, root_partial_offs, mid_offs;
    std::vector<uint8_t> is_eos_flag, tok_bytes, tok_types;
    std::vector<uint16_t> closing_distance;
    std::vector<uint64_t> root_complete_bits;
    std::vector<uint64_t> target_script_bits;
    std::vector<Edge> root_partial_edges, mid_edges;

    // Precomputed 32-bit view of target_script_bits for CUDA MTHR kernel uploads.
    std::vector<uint32_t> target_script_u32;
    uint64_t cache_key = 0;

    static inline bool is_hangul_or_non_ascii_target(const uint8_t* p, size_t n) noexcept {
        const size_t i = (n > 1 && p[0] == ' ') ? 1 : 0;
        if (i >= n) return false;
        return p[i] >= 0xC2u;
    }

    static CompiledPolicy compile(const ByteDfa& dfa_in, uint32_t V, const uint32_t* offs,
                                  const uint8_t* bytes, const uint8_t* types,
                                  const uint32_t* eos, uint32_t eos_n);
    std::vector<uint8_t> serialize() const;
    static CompiledPolicy deserialize(const uint8_t* data, size_t len);

    inline uint16_t advance_token(uint16_t st, uint32_t t) const noexcept {
        if (st >= dfa.num_states || t >= vocab_size) return INVALID_STATE;
        if (is_eos_flag[t]) return st < dfa.num_roots ? st : INVALID_STATE;
        if ((tok_types[t] != 1 && tok_types[t] != 6) || tok_offsets[t + 1] <= tok_offsets[t]) return INVALID_STATE;
        const uint16_t nxt = dfa.step_bytes(st, tok_bytes.data() + tok_offsets[t], tok_offsets[t + 1] - tok_offsets[t]);
        return (nxt != INVALID_STATE && closing_distance[nxt] != DIST_INF) ? nxt : INVALID_STATE;
    }

    inline bool is_allowed(uint16_t st, uint32_t t, uint32_t rem) const noexcept {
        if (st >= dfa.num_states || t >= vocab_size) return false;
        if (st < dfa.num_roots) {
            if ((root_complete_bits[size_t(st) * bit_words + (t >> 6)] >> (t & 63u)) & 1ULL) return true;
            auto b = root_partial_edges.begin() + root_partial_offs[st];
            auto e = root_partial_edges.begin() + root_partial_offs[st + 1];
            auto it = std::lower_bound(b, e, t, [](const Edge& x, uint32_t k) { return x.token < k; });
            return it != e && it->token == t && it->dist <= rem;
        }
        const uint32_t m = st - dfa.num_roots;
        auto b = mid_edges.begin() + mid_offs[m];
        auto e = mid_edges.begin() + mid_offs[m + 1];
        auto it = std::lower_bound(b, e, t, [](const Edge& x, uint32_t k) { return x.token < k; });
        return it != e && it->token == t && it->dist <= rem;
    }

    inline void fill_valid_bitset(uint16_t st, uint32_t rem, uint64_t* out) const noexcept {
        if (st >= dfa.num_states) {
            std::memset(out, 0, size_t(bit_words) * 8);
            return;
        }
        if (st < dfa.num_roots) {
            std::memcpy(out, root_complete_bits.data() + size_t(st) * bit_words, size_t(bit_words) * 8);
            for (uint32_t i = root_partial_offs[st]; i < root_partial_offs[st + 1]; ++i) {
                if (root_partial_edges[i].dist <= rem)
                    out[root_partial_edges[i].token >> 6] |= 1ULL << (root_partial_edges[i].token & 63u);
            }
        } else {
            std::memset(out, 0, size_t(bit_words) * 8);
            const uint32_t m = st - dfa.num_roots;
            for (uint32_t i = mid_offs[m]; i < mid_offs[m + 1]; ++i) {
                if (mid_edges[i].dist <= rem)
                    out[mid_edges[i].token >> 6] |= 1ULL << (mid_edges[i].token & 63u);
            }
        }
    }
};

}  // namespace q4lp

/// Loaded bank of `.q4lp` language policies from `--lang-policy-dir`, shared read-only across slots.
class LangPolicyBank {
public:
    /// Loads all `*.q4lp` files in `dir` matching `expected_vocab`. Returns number loaded (0 on empty/error).
    size_t load_dir(const std::string& dir, uint32_t expected_vocab, std::string& err);

    /// Looks up a loaded profile by name (e.g. "ko", "ko-cjk", "en"). Returns nullptr if not found.
    std::shared_ptr<const q4lp::CompiledPolicy> get(const std::string& profile) const;

    bool empty() const { return policies_.empty(); }
    size_t size() const { return policies_.size(); }
    std::vector<std::string> profile_names() const;

private:
    std::unordered_map<std::string, std::shared_ptr<const q4lp::CompiledPolicy>> policies_;
};

/// Channel separation state for Phase 2 CH_TOOL pass-through.
enum class LangChannel : uint8_t {
    vis = 0,
    tool = 1,
};

struct LangToolTokens {
    uint32_t open_id = UINT32_MAX;
    uint32_t close_id = UINT32_MAX;

    inline bool enabled() const noexcept {
        return open_id != UINT32_MAX && close_id != UINT32_MAX && open_id != close_id;
    }
};

/// Parses comma-separated token IDs (up to 64 unique IDs < vocab_size).
void parse_lang_allow_csv(const std::string& csv, uint32_t vocab_size, std::vector<uint32_t>& out);

/// Parses `open_id,close_id` for CH_TOOL channel separation.
bool parse_lang_tool_csv(const std::string& csv, uint32_t vocab_size, LangToolTokens& out) noexcept;

/// Single source of truth for CH_TOOL token admissibility:
/// - Never permits EOS (unclosed <tool_call> falls back to visible text).
/// - Never permits nested <tool_call> opener.
/// - On final remaining budget token (rem_after == 0), ONLY permits </tool_call> closer.
/// - Otherwise permits </tool_call> and all normal/byte text tokens (any script).
inline bool is_lang_tool_token_allowed(const q4lp::CompiledPolicy& pol, const LangToolTokens& tool,
                                       uint32_t tok, uint32_t rem_after) noexcept {
    if (!tool.enabled() || tok >= pol.vocab_size || pol.is_eos_flag[tok]) return false;
    if (tok == tool.close_id) return true;
    if (rem_after == 0u) return false;
    if (tok == tool.open_id) return false;
    return (pol.tok_types[tok] == 1 || pol.tok_types[tok] == 6) &&
           (pol.tok_offsets[tok + 1] > pol.tok_offsets[tok]);
}

/// Per-request UTF-8 byte DFA + CH_TOOL + MTHR guard.
/// Zero GPU/PCIe overhead on unhit tokens; triggers 1-bit allow_mask + MTHR resample_row_mthr only on hits.
struct LangPolicyGuard {
    bool on = false;
    std::shared_ptr<const q4lp::CompiledPolicy> policy;
    uint16_t state = 0;
    LangChannel chan = LangChannel::vis;
    LangToolTokens tool{};
    std::vector<uint32_t> extra_allow;  // sorted unique root-allowed token IDs (<think>, </think>, preserve)
    float mthr_delta = 2.0f;
    float mthr_margin = 0.5f;

    // Telemetry counters for this request.
    uint64_t rows_checked = 0;
    uint64_t fast_unhit_rows = 0;
    uint64_t masked_hits = 0;
    uint64_t tool_rows = 0;

    void reset() {
        on = false;
        policy.reset();
        state = 0;
        chan = LangChannel::vis;
        tool = {};
        extra_allow.clear();
        mthr_delta = 2.0f;
        mthr_margin = 0.5f;
        rows_checked = fast_unhit_rows = masked_hits = tool_rows = 0;
    }

    void begin(std::shared_ptr<const q4lp::CompiledPolicy> pol, float delta, float margin,
               std::vector<uint32_t> allow_ids, LangToolTokens tool_toks) {
        reset();
        if (!pol) return;
        policy = std::move(pol);
        mthr_delta = delta;
        mthr_margin = margin;
        extra_allow = std::move(allow_ids);
        tool = tool_toks;
        on = true;
    }

    inline bool is_extra_allowed(uint32_t tok) const noexcept {
        return !extra_allow.empty() && std::binary_search(extra_allow.begin(), extra_allow.end(), tok);
    }

    inline bool token_allowed(uint32_t tok, uint32_t rem_after, uint16_t& next_st,
                              LangChannel& next_ch) const noexcept {
        const auto& pol = *policy;
        if (tok >= pol.vocab_size) return false;
        if (chan == LangChannel::tool) {
            if (!is_lang_tool_token_allowed(pol, tool, tok, rem_after)) return false;
            if (tok == tool.close_id) {
                next_ch = LangChannel::vis;
                next_st = 0;
            } else {
                next_ch = LangChannel::tool;
                next_st = 0;
            }
            return true;
        }
        // CHAN_VIS
        if (pol.is_eos_flag[tok]) {
            if (state >= pol.dfa.num_roots) return false;
            next_st = state;
            next_ch = LangChannel::vis;
            return true;
        }
        if (tool.enabled() && tok == tool.open_id) {
            if (state >= pol.dfa.num_roots || rem_after == 0u) return false;
            next_st = 0;
            next_ch = LangChannel::tool;
            return true;
        }
        if (is_extra_allowed(tok)) {
            if (state >= pol.dfa.num_roots) return false;
            next_st = 0;
            next_ch = LangChannel::vis;
            return true;
        }
        if (!pol.is_allowed(state, tok, rem_after)) return false;
        const uint16_t nxt = pol.advance_token(state, tok);
        if (nxt == q4lp::INVALID_STATE || pol.closing_distance[nxt] > rem_after) return false;
        next_st = nxt;
        next_ch = LangChannel::vis;
        return true;
    }

    /// Builds the 1-bit packed allow mask (n_words = (vocab + 31) / 32) for the current (state, chan, rem_after).
    void build_allow_mask_u32(uint32_t rem_after, std::vector<uint32_t>& out_u32) const;

    /// Scans `out[first .. emit_a]` (stopping at `max_emit` or any EOS).
    /// On unhit: advances DFA/channel state in O(1) per token with zero GPU overhead.
    /// On hit at `miss`: builds 1-bit allow_mask + optional MthrSpec, invokes
    /// `resample(miss, mask_ptr, n_words, mthr_ptr, new_tok)`, advances state with `new_tok`,
    /// writes `out[miss] = new_tok`, and truncates `emit_a = a = miss`.
    template <typename ResampleFn>
    bool check_window(int32_t* out, int first, int& emit_a, int& a, int max_emit,
                      const std::vector<int64_t>& eos_ids, ResampleFn&& resample, std::string& err) {
        if (!on || !policy) return true;
        const int limit = std::min(emit_a, max_emit - 1);
        int miss = -1;
        uint32_t miss_rem_after = 0;

        for (int i = first; i <= limit; ++i) {
            ++rows_checked;
            if (chan == LangChannel::tool) ++tool_rows;
            const int32_t tok_i = out[i];
            const uint32_t rem_after = (uint32_t) std::max(0, max_emit - 1 - i);
            uint16_t nxt_st = state;
            LangChannel nxt_ch = chan;
            if (tok_i < 0 || !token_allowed((uint32_t) tok_i, rem_after, nxt_st, nxt_ch)) {
                miss = i;
                miss_rem_after = rem_after;
                break;
            }
            ++fast_unhit_rows;
            state = nxt_st;
            chan = nxt_ch;
            if (std::find(eos_ids.begin(), eos_ids.end(), (int64_t) tok_i) != eos_ids.end()) break;
        }
        if (miss < 0) return true;

        ++masked_hits;
        std::vector<uint32_t> mask_u32;
        build_allow_mask_u32(miss_rem_after, mask_u32);

        basalt::kernels::MthrSpec mthr{};
        const basalt::kernels::MthrSpec* mthr_ptr = nullptr;
        if (chan == LangChannel::vis && mthr_delta > 0.0f && state < policy->dfa.num_roots &&
            !policy->target_script_u32.empty()) {
            mthr.target_bits = policy->target_script_u32.data();
            mthr.target_key = policy->cache_key;
            mthr.delta = mthr_delta;
            mthr.margin = mthr_margin;
            mthr_ptr = &mthr;
        }

        int32_t new_tok = -1;
        if (!resample(miss, mask_u32.data(), mask_u32.size(), mthr_ptr, new_tok)) return false;
        if (new_tok == -2) {
            err = "lang_policy: non-finite logits encountered on protected path";
            return false;
        }
        if (new_tok < 0 || (uint32_t) new_tok >= policy->vocab_size) {
            err = "lang_policy: empty valid token support on protected path";
            return false;
        }
        uint16_t nxt_st = state;
        LangChannel nxt_ch = chan;
        if (!token_allowed((uint32_t) new_tok, miss_rem_after, nxt_st, nxt_ch)) {
            err = "lang_policy: resampled token violated DFA/channel invariant";
            return false;
        }
        state = nxt_st;
        chan = nxt_ch;
        out[miss] = new_tok;
        emit_a = miss;
        a = miss;
        return true;
    }
};

}  // namespace basalt::program
