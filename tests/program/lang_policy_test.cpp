// tests/program/lang_policy_test.cpp - unit tests for UTF-8 byte DFA, CH_TOOL, LangPolicyGuard, and GPU MTHR kernel.
#ifdef NDEBUG
#undef NDEBUG
#endif

#include <cuda_runtime.h>

#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "basalt/kernels/lang_mask.hpp"
#include "basalt/kernels/sampler.hpp"
#include "basalt/program/lang_policy.hpp"

using namespace basalt::program;
using namespace basalt::program::q4lp;

static CompiledPolicy make_tiny_ko_policy() {
    std::vector<uint8_t> cp_class(0x110000, CP_FORBIDDEN);
    // Allow ASCII printable + whitespace
    for (uint32_t c = 0x20; c < 0x7F; ++c) cp_class[c] = CP_BASE_GENERAL;
    cp_class[' '] = CP_NEUTRAL;
    cp_class['\n'] = CP_NEUTRAL;
    // Allow Hangul Syllables U+AC00..U+D7A3
    for (uint32_t c = 0xAC00; c <= 0xD7A3; ++c) cp_class[c] = CP_BASE_GENERAL;
    // Han (U+4E00..U+9FFF) stays CP_FORBIDDEN!

    ByteDfa dfa = ByteDfa::build(cp_class.data(), 2);

    // Tiny vocab (8 tokens):
    // 0: "a" (ASCII Latin, allowed)
    // 1: "\xED\x99" (2-byte Hangul prefix of '홉' U+D649 = ED 99 89, partial!)
    // 2: "\x89" (UTF-8 continuation byte 0x89 -> completes '홉' from mid state, forbidden at root!)
    // 3: "\xE4\xB8\x89" (Han '三' U+4E09, forbidden in CHAN_VIS, allowed in CHAN_TOOL!)
    // 4: "\xEA\xB0\x80" (Hangul '가' U+AC00, allowed & target_script!)
    // 5: "<|im_end|>" (EOS, type 3)
    // 6: "<tool_call>" (control, type 3)
    // 7: "</tool_call>" (control, type 3)
    const std::vector<std::string> pieces = {
        "a",
        "\xED\x99",
        "\x89",
        "\xE4\xB8\x89",
        "\xEA\xB0\x80",
        "",
        "",
        "",
    };
    const std::vector<uint8_t> types = {1, 1, 1, 1, 1, 3, 3, 3};
    std::vector<uint32_t> offs = {0};
    std::vector<uint8_t> bytes;
    for (const auto& s : pieces) {
        bytes.insert(bytes.end(), s.begin(), s.end());
        offs.push_back((uint32_t) bytes.size());
    }
    const uint32_t eos[] = {5};
    return CompiledPolicy::compile(dfa, 8, offs.data(), bytes.data(), types.data(), eos, 1);
}

static void test_dfa_and_ch_tool() {
    auto pol0 = make_tiny_ko_policy();
    // Serialize + deserialize round-trip
    auto blob = pol0.serialize();
    auto pol = std::make_shared<CompiledPolicy>(CompiledPolicy::deserialize(blob.data(), blob.size()));

    assert(pol->vocab_size == 8);
    assert(pol->is_allowed(0, 0, 5));   // "a" allowed at root
    assert(pol->is_allowed(0, 1, 5));   // Hangul 2-byte prefix allowed when rem >= 1
    assert(!pol->is_allowed(0, 1, 0));  // Hangul 2-byte prefix forbidden when rem == 0 (cannot close!)
    assert(!pol->is_allowed(0, 2, 5));  // orphan continuation 0x89 forbidden at root
    assert(!pol->is_allowed(0, 3, 5));  // Han '三' forbidden at root
    assert(pol->is_allowed(0, 4, 5));   // Hangul '가' allowed at root
    assert(pol->is_allowed(0, 5, 0));   // EOS allowed at root even with rem == 0

    // Split-byte Hangul transition: 0 -> token 1 (mid-scalar) -> token 2 (completes '홉' -> root 1)
    uint16_t mid = pol->advance_token(0, 1);
    assert(mid >= pol->dfa.num_roots && mid != INVALID_STATE);
    assert(!pol->is_allowed(mid, 5, 5));  // EOS forbidden mid-scalar!
    assert(pol->is_allowed(mid, 2, 0));   // 0x89 completes '홉' -> dist 0!
    uint16_t done = pol->advance_token(mid, 2);
    assert(done < pol->dfa.num_roots);

    // Target-script bitset: Hangul '가' (token 4) is target_script; ASCII 'a' (token 0) is not
    assert(((pol->target_script_u32[0] >> 4) & 1u) == 1u);
    assert(((pol->target_script_u32[0] >> 0) & 1u) == 0u);

    // CH_TOOL channel separation test via LangPolicyGuard::check_window
    LangPolicyGuard guard;
    LangToolTokens tool{6, 7};
    guard.begin(pol, 2.0f, 0.5f, {6, 7}, tool);
    std::vector<int64_t> eos_ids = {5};
    std::string err;

    // Unhit window: ["가" (4), "<tool_call>" (6), "三" (3, allowed in TOOL!), "</tool_call>" (7), "a" (0)]
    int32_t win1[5] = {4, 6, 3, 7, 0};
    int emit_a = 4, a = 4;
    int resamples = 0;
    bool ok = guard.check_window(
        win1, 0, emit_a, a, 10, eos_ids,
        [&](int, const uint32_t*, size_t, const basalt::kernels::MthrSpec*, int32_t&) {
            ++resamples;
            return true;
        },
        err);
    assert(ok && resamples == 0 && emit_a == 4 && guard.chan == LangChannel::vis);

    // Hit window in CHAN_VIS: ["三" (3)] must trigger resample with Han masked out and MTHR active!
    int32_t win2[2] = {3, 0};
    emit_a = 1;
    a = 1;
    bool saw_mthr = false;
    ok = guard.check_window(
        win2, 0, emit_a, a, 10, eos_ids,
        [&](int miss, const uint32_t* mask, size_t n_words, const basalt::kernels::MthrSpec* mthr, int32_t& tok) {
            assert(miss == 0 && n_words == 1);
            assert(((mask[0] >> 3) & 1u) == 0u);  // Han masked out
            assert(((mask[0] >> 4) & 1u) == 1u);  // Hangul allowed
            assert(mthr != nullptr && mthr->delta == 2.0f && mthr->margin == 0.5f);
            saw_mthr = true;
            tok = 4;  // '가'
            return true;
        },
        err);
    assert(ok && saw_mthr && win2[0] == 4 && emit_a == 0 && a == 0);

    // Hit in CHAN_TOOL: EOS (5) inside <tool_call> must be blocked, and MTHR must be suppressed!
    int32_t win3[2] = {6, 5};  // <tool_call>, EOS
    emit_a = 1;
    a = 1;
    bool tool_mthr_suppressed = false;
    ok = guard.check_window(
        win3, 0, emit_a, a, 10, eos_ids,
        [&](int miss, const uint32_t* mask, size_t, const basalt::kernels::MthrSpec* mthr, int32_t& tok) {
            assert(miss == 1);
            assert(((mask[0] >> 5) & 1u) == 0u);  // EOS blocked in CH_TOOL
            assert(((mask[0] >> 6) & 1u) == 0u);  // nested <tool_call> blocked
            assert(((mask[0] >> 3) & 1u) == 1u);  // Han allowed in CH_TOOL
            assert(((mask[0] >> 7) & 1u) == 1u);  // </tool_call> allowed
            assert(mthr == nullptr);              // MTHR suppressed on CH_TOOL
            tool_mthr_suppressed = true;
            tok = 7;  // </tool_call>
            return true;
        },
        err);
    assert(ok && tool_mthr_suppressed && win3[1] == 7 && guard.chan == LangChannel::vis);
    std::printf("test_dfa_and_ch_tool: PASS\n");
}

static void test_gpu_mthr_and_sentinel() {
    constexpr int V = 256;
    constexpr int n_words = (V + 31) / 32;
    std::vector<float> h_logits(V, -10.0f);
    // Token 10: forbidden Hanja with logit 12.0
    // Token 20: allowed ASCII English with logit 8.0
    // Token 30: allowed Hangul target-script with logit 7.0 (with +2.0 MTHR -> 9.0 > 8.0!)
    h_logits[10] = 12.0f;
    h_logits[20] = 8.0f;
    h_logits[30] = 7.0f;

    std::vector<uint32_t> h_mask(n_words, 0xFFFFFFFFu);
    h_mask[10 >> 5] &= ~(1u << (10 & 31));  // ban token 10

    std::vector<uint32_t> h_target(n_words, 0u);
    h_target[30 >> 5] |= 1u << (30 & 31);   // token 30 is Hangul target-script

    float *d_src = nullptr, *d_dst = nullptr;
    uint32_t *d_mask = nullptr, *d_target = nullptr;
    int *d_stats = nullptr, *d_out = nullptr;
    assert(cudaMalloc(&d_src, V * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&d_dst, V * sizeof(float)) == cudaSuccess);
    assert(cudaMalloc(&d_mask, n_words * sizeof(uint32_t)) == cudaSuccess);
    assert(cudaMalloc(&d_target, n_words * sizeof(uint32_t)) == cudaSuccess);
    assert(cudaMalloc(&d_stats, 4 * sizeof(int)) == cudaSuccess);
    assert(cudaMalloc(&d_out, sizeof(int)) == cudaSuccess);

    cudaStream_t st = nullptr;
    assert(cudaStreamCreate(&st) == cudaSuccess);
    basalt::kernels::init_lang_mthr_stats(d_stats, st);

    assert(cudaMemcpyAsync(d_src, h_logits.data(), V * sizeof(float), cudaMemcpyHostToDevice, st) == cudaSuccess);
    assert(cudaMemcpyAsync(d_mask, h_mask.data(), n_words * sizeof(uint32_t), cudaMemcpyHostToDevice, st) == cudaSuccess);
    assert(cudaMemcpyAsync(d_target, h_target.data(), n_words * sizeof(uint32_t), cudaMemcpyHostToDevice, st) == cudaSuccess);

    // Case 1: max_forbid (12.0) > max_valid (8.0) + margin (0.5) -> MTHR fires! Token 30 boosted to 9.0 -> wins!
    basalt::kernels::launch_lang_mthr_row(d_src, d_dst, V, d_mask, d_target, d_stats, 2.0f, 0.5f, st);
    basalt::kernels::SamplerParams sp{};
    sp.greedy = true;
    sp.temperature = 0.0f;
    sp.allow_mask = d_mask;
    basalt::kernels::sample_tokens(d_dst, 1, V, nullptr, 0, sp, d_out, st);
    basalt::kernels::launch_lang_sentinel_guard(d_out, d_stats, st);

    int h_out = -99;
    assert(cudaMemcpyAsync(&h_out, d_out, sizeof(int), cudaMemcpyDeviceToHost, st) == cudaSuccess);
    assert(cudaStreamSynchronize(st) == cudaSuccess);
    assert(h_out == 30);

    // Verify src_logits was NOT modified!
    std::vector<float> h_src_check(V, 0.0f);
    assert(cudaMemcpy(h_src_check.data(), d_src, V * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess);
    assert(h_src_check[10] == 12.0f && h_src_check[30] == 7.0f);

    // Case 2: max_forbid (8.2) <= max_valid (8.0) + margin (0.5) -> MTHR does NOT fire! Token 20 (8.0) stays winner!
    h_logits[10] = 8.2f;
    assert(cudaMemcpyAsync(d_src, h_logits.data(), V * sizeof(float), cudaMemcpyHostToDevice, st) == cudaSuccess);
    basalt::kernels::launch_lang_mthr_row(d_src, d_dst, V, d_mask, d_target, d_stats, 2.0f, 0.5f, st);
    basalt::kernels::sample_tokens(d_dst, 1, V, nullptr, 0, sp, d_out, st);
    basalt::kernels::launch_lang_sentinel_guard(d_out, d_stats, st);
    assert(cudaMemcpyAsync(&h_out, d_out, sizeof(int), cudaMemcpyDeviceToHost, st) == cudaSuccess);
    assert(cudaStreamSynchronize(st) == cudaSuccess);
    assert(h_out == 20);

    // Case 3: Empty support (all mask bits 0) -> sentinel -1 (never leaks token 0!)
    std::fill(h_mask.begin(), h_mask.end(), 0u);
    assert(cudaMemcpyAsync(d_mask, h_mask.data(), n_words * sizeof(uint32_t), cudaMemcpyHostToDevice, st) == cudaSuccess);
    basalt::kernels::launch_lang_mthr_row(d_src, d_dst, V, d_mask, d_target, d_stats, 2.0f, 0.5f, st);
    basalt::kernels::sample_tokens(d_dst, 1, V, nullptr, 0, sp, d_out, st);
    basalt::kernels::launch_lang_sentinel_guard(d_out, d_stats, st);
    assert(cudaMemcpyAsync(&h_out, d_out, sizeof(int), cudaMemcpyDeviceToHost, st) == cudaSuccess);
    assert(cudaStreamSynchronize(st) == cudaSuccess);
    assert(h_out == -1);

    // Case 4: Non-finite (NaN) on an allowed token -> sentinel -2!
    std::fill(h_mask.begin(), h_mask.end(), 0xFFFFFFFFu);
    h_logits[20] = std::numeric_limits<float>::quiet_NaN();
    assert(cudaMemcpyAsync(d_mask, h_mask.data(), n_words * sizeof(uint32_t), cudaMemcpyHostToDevice, st) == cudaSuccess);
    assert(cudaMemcpyAsync(d_src, h_logits.data(), V * sizeof(float), cudaMemcpyHostToDevice, st) == cudaSuccess);
    basalt::kernels::launch_lang_mthr_row(d_src, d_dst, V, d_mask, d_target, d_stats, 2.0f, 0.5f, st);
    basalt::kernels::sample_tokens(d_dst, 1, V, nullptr, 0, sp, d_out, st);
    basalt::kernels::launch_lang_sentinel_guard(d_out, d_stats, st);
    assert(cudaMemcpyAsync(&h_out, d_out, sizeof(int), cudaMemcpyDeviceToHost, st) == cudaSuccess);
    assert(cudaStreamSynchronize(st) == cudaSuccess);
    assert(h_out == -2);

    cudaStreamDestroy(st);
    cudaFree(d_src);
    cudaFree(d_dst);
    cudaFree(d_mask);
    cudaFree(d_target);
    cudaFree(d_stats);
    cudaFree(d_out);
    std::printf("test_gpu_mthr_and_sentinel: PASS\n");
}

int main() {
    test_dfa_and_ch_tool();
    test_gpu_mthr_and_sentinel();
    return 0;
}
