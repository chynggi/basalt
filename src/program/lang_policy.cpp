// src/program/lang_policy.cpp - UTF-8 byte-level DFA language policy compiler/loader + CH_TOOL mask builder.
//
// Core ByteDfa / CompiledPolicy (.q4lp v4 format) adapted from Burntgogi/qwen4-35B-lang-output (Apache-2.0).
#include "basalt/program/lang_policy.hpp"

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <mutex>

namespace basalt::program {
namespace q4lp {

ByteDfa ByteDfa::build(const uint8_t* cp_class, uint16_t nr) {
    if (!cp_class || nr < 2 || nr > 4) throw std::invalid_argument("ByteDfa::build");
    ByteDfa d;
    d.num_roots = nr;
    d.root_trans.assign(nr, {});
    for (auto& row : d.root_trans) row.fill(INVALID_STATE);

    struct Hash64 {
        size_t operator()(const std::array<uint16_t, 64>& a) const noexcept {
            uint64_t h = 14695981039346656037ULL;
            for (size_t i = 0; i < 16; ++i) {
                uint64_t w = 0;
                std::memcpy(&w, a.data() + i * 4, sizeof(w));
                h = (h ^ w) * 1099511628211ULL;
            }
            return static_cast<size_t>(h);
        }
    };
    std::unordered_map<std::array<uint16_t, 64>, uint16_t, Hash64> intern;
    auto put = [&](const std::array<uint16_t, 64>& row) -> uint16_t {
        if (std::all_of(row.begin(), row.end(), [](uint16_t v) { return v == INVALID_STATE; }))
            return INVALID_STATE;
        if (auto it = intern.find(row); it != intern.end()) return it->second;
        const size_t id = size_t(nr) + d.mid_trans.size();
        if (id >= INVALID_STATE) throw std::runtime_error("state limit exceeded");
        d.mid_trans.push_back(row);
        return intern.emplace(row, static_cast<uint16_t>(id)).first->second;
    };
    auto leaf = [&](uint16_t r, uint32_t base) {
        std::array<uint16_t, 64> row;
        for (uint32_t c = 0; c < 64u; ++c) {
            const uint8_t k = cp_class[base | c];
            row[c] = k ? target_root(r, k, nr) : INVALID_STATE;
        }
        return put(row);
    };

    for (uint32_t cp = 0; cp < 0x80u; ++cp) {
        if (cp_class[cp]) {
            for (uint16_t r = 0; r < nr; ++r) d.root_trans[r][cp] = target_root(r, cp_class[cp], nr);
        }
    }
    for (uint16_t r = 0; r < nr; ++r) {
        for (uint32_t b0 = 0xC2u; b0 <= 0xDFu; ++b0)
            d.root_trans[r][b0] = leaf(r, (b0 & 0x1Fu) << 6);
        for (uint32_t b0 = 0xE0u; b0 <= 0xEFu; ++b0) {
            std::array<uint16_t, 64> r1;
            r1.fill(INVALID_STATE);
            const uint32_t lo = (b0 == 0xE0u) ? 0x20u : 0u;
            const uint32_t hi = (b0 == 0xEDu) ? 0x1Fu : 0x3Fu;
            for (uint32_t c1 = lo; c1 <= hi; ++c1) r1[c1] = leaf(r, ((b0 & 0x0Fu) << 12) | (c1 << 6));
            d.root_trans[r][b0] = put(r1);
        }
        for (uint32_t b0 = 0xF0u; b0 <= 0xF4u; ++b0) {
            std::array<uint16_t, 64> r1;
            r1.fill(INVALID_STATE);
            const uint32_t lo = (b0 == 0xF0u) ? 0x10u : 0u;
            const uint32_t hi = (b0 == 0xF4u) ? 0x0Fu : 0x3Fu;
            for (uint32_t c1 = lo; c1 <= hi; ++c1) {
                std::array<uint16_t, 64> r2;
                r2.fill(INVALID_STATE);
                for (uint32_t c2 = 0; c2 < 64u; ++c2)
                    r2[c2] = leaf(r, ((b0 & 0x07u) << 18) | (c1 << 12) | (c2 << 6));
                r1[c1] = put(r2);
            }
            d.root_trans[r][b0] = put(r1);
        }
    }
    d.num_states = static_cast<uint16_t>(size_t(nr) + d.mid_trans.size());
    return d;
}

static void populate_target_u32(CompiledPolicy& p) {
    const size_t n_words32 = ((size_t) p.vocab_size + 31u) / 32u;
    p.target_script_u32.assign(n_words32, 0u);
    const size_t copy_bytes = std::min(p.target_script_bits.size() * sizeof(uint64_t),
                                       n_words32 * sizeof(uint32_t));
    if (copy_bytes) std::memcpy(p.target_script_u32.data(), p.target_script_bits.data(), copy_bytes);
    uint64_t h = 14695981039346656037ULL ^ uint64_t(p.vocab_size);
    for (uint32_t w : p.target_script_u32) h = (h ^ uint64_t(w)) * 1099511628211ULL;
    p.cache_key = h ? h : 1ULL;
}

CompiledPolicy CompiledPolicy::compile(const ByteDfa& dfa_in, uint32_t V, const uint32_t* offs,
                                       const uint8_t* bytes, const uint8_t* types,
                                       const uint32_t* eos, uint32_t eos_n) {
    if (!V || V > 0x3FFFFFFFu || !offs || !types || !eos || !eos_n)
        throw std::invalid_argument("compile: invalid args");
    for (uint32_t t = 0; t < V; ++t) {
        if (offs[t] > offs[t + 1]) throw std::invalid_argument("compile: non-monotonic offsets");
    }
    if (offs[V] > 0 && !bytes) throw std::invalid_argument("compile: null token bytes");

    CompiledPolicy p;
    p.dfa = dfa_in;
    p.vocab_size = V;
    p.bit_words = uint32_t((uint64_t(V) + 63ULL) >> 6);
    p.tok_offsets.assign(offs, offs + V + 1);
    if (offs[V] > 0) p.tok_bytes.assign(bytes, bytes + offs[V]);
    p.tok_types.assign(types, types + V);
    p.is_eos_flag.assign(V, 0);
    p.eos_ids.assign(eos, eos + eos_n);
    std::sort(p.eos_ids.begin(), p.eos_ids.end());
    p.eos_ids.erase(std::unique(p.eos_ids.begin(), p.eos_ids.end()), p.eos_ids.end());
    for (uint32_t eid : p.eos_ids) {
        if (eid >= V) throw std::invalid_argument("bad EOS");
        p.is_eos_flag[eid] = 1;
    }

    const uint16_t nr = p.dfa.num_roots;
    const uint16_t ns = p.dfa.num_states;
    std::vector<uint32_t> root_toks, cont_toks;
    root_toks.reserve(V);
    cont_toks.reserve(256);
    for (uint32_t t = 0; t < V; ++t) {
        if ((types[t] != 1 && types[t] != 6) || offs[t + 1] <= offs[t]) continue;
        const uint8_t b0 = bytes[offs[t]];
        ((b0 >= 0x80u && b0 < 0xC0u) ? cont_toks : root_toks).push_back(t);
    }
    p.cont_token_count = static_cast<uint32_t>(cont_toks.size());

    const uint32_t n_mid = ns - nr;
    std::vector<std::vector<Edge>> raw_mid(n_mid);
    std::vector<std::vector<uint16_t>> rev(ns);
    for (uint32_t m = 0; m < n_mid; ++m) {
        const uint16_t st = static_cast<uint16_t>(nr + m);
        for (uint32_t t : cont_toks) {
            const uint16_t nxt = p.dfa.step_bytes(st, bytes + offs[t], offs[t + 1] - offs[t]);
            if (nxt != INVALID_STATE) {
                raw_mid[m].push_back({t, nxt, 0});
                rev[nxt].push_back(st);
            }
        }
    }

    p.closing_distance.assign(ns, DIST_INF);
    std::queue<uint16_t> q;
    for (uint16_t r = 0; r < nr; ++r) {
        p.closing_distance[r] = 0;
        q.push(r);
    }
    while (!q.empty()) {
        const uint16_t cur = q.front();
        q.pop();
        const uint16_t nd = static_cast<uint16_t>(p.closing_distance[cur] + 1);
        for (uint16_t prev : rev[cur]) {
            if (p.closing_distance[prev] == DIST_INF) {
                p.closing_distance[prev] = nd;
                p.max_closing_dist = std::max(p.max_closing_dist, nd);
                q.push(prev);
            }
        }
    }

    p.mid_offs.assign(n_mid + 1, 0);
    for (uint32_t m = 0; m < n_mid; ++m) {
        p.mid_offs[m] = static_cast<uint32_t>(p.mid_edges.size());
        if (p.closing_distance[nr + m] == DIST_INF) continue;
        for (const Edge& e : raw_mid[m]) {
            if (const uint16_t d = p.closing_distance[e.next]; d != DIST_INF)
                p.mid_edges.push_back({e.token, e.next, d});
        }
    }
    p.mid_offs[n_mid] = static_cast<uint32_t>(p.mid_edges.size());

    p.root_complete_bits.assign(size_t(nr) * p.bit_words, 0ULL);
    p.target_script_bits.assign(p.bit_words, 0ULL);
    p.root_partial_offs.assign(nr + 1, 0);
    std::vector<uint16_t> r0_next(root_toks.size(), INVALID_STATE);
    uint64_t* bits0 = p.root_complete_bits.data();
    for (size_t i = 0; i < root_toks.size(); ++i) {
        const uint32_t t = root_toks[i];
        const uint8_t* ptr = bytes + offs[t];
        const size_t len = offs[t + 1] - offs[t];
        const uint16_t nxt = p.dfa.step_bytes(0, ptr, len);
        r0_next[i] = nxt;
        if (nxt < nr) {
            bits0[t >> 6] |= 1ULL << (t & 63u);
            if (is_hangul_or_non_ascii_target(ptr, len))
                p.target_script_bits[t >> 6] |= 1ULL << (t & 63u);
        } else if (nxt != INVALID_STATE && p.closing_distance[nxt] != DIST_INF) {
            p.root_partial_edges.push_back({t, nxt, p.closing_distance[nxt]});
        }
    }
    p.root_partial_offs[1] = static_cast<uint32_t>(p.root_partial_edges.size());

    for (uint16_t r = 1; r < nr; ++r) {
        uint64_t* bitsr = p.root_complete_bits.data() + size_t(r) * p.bit_words;
        std::memcpy(bitsr, bits0, size_t(p.bit_words) * sizeof(uint64_t));
        std::array<uint8_t, 256> diff{};
        for (uint32_t b = 0; b < 256u; ++b) diff[b] = p.dfa.root_trans[r][b] != p.dfa.root_trans[0][b];
        for (size_t i = 0; i < root_toks.size(); ++i) {
            const uint32_t t = root_toks[i];
            const uint16_t nxt = diff[bytes[offs[t]]]
                ? p.dfa.step_bytes(r, bytes + offs[t], offs[t + 1] - offs[t])
                : r0_next[i];
            if (diff[bytes[offs[t]]]) {
                bitsr[t >> 6] &= ~(1ULL << (t & 63u));
                if (nxt < nr) bitsr[t >> 6] |= 1ULL << (t & 63u);
            }
            if (nxt >= nr && nxt != INVALID_STATE && p.closing_distance[nxt] != DIST_INF)
                p.root_partial_edges.push_back({t, nxt, p.closing_distance[nxt]});
        }
        p.root_partial_offs[r + 1] = static_cast<uint32_t>(p.root_partial_edges.size());
    }
    for (uint16_t r = 0; r < nr; ++r) {
        for (uint32_t eid : p.eos_ids)
            p.root_complete_bits[size_t(r) * p.bit_words + (eid >> 6)] |= 1ULL << (eid & 63u);
    }
    populate_target_u32(p);
    return p;
}

std::vector<uint8_t> CompiledPolicy::serialize() const {
    std::vector<uint8_t> buf;
    auto put = [&](const void* ptr, size_t n) {
        if (!n) return;
        const auto* b = static_cast<const uint8_t*>(ptr);
        buf.insert(buf.end(), b, b + n);
    };
    const char magic[8] = {'Q', '4', 'L', 'P', '\x04', '\x00', '\x00', '\x00'};
    const uint32_t hdr32[6] = {
        vocab_size, uint32_t(eos_ids.size()), uint32_t(root_partial_edges.size()),
        uint32_t(mid_edges.size()), uint32_t(tok_bytes.size()), cont_token_count,
    };
    const uint16_t hdr16[4] = {dfa.num_roots, dfa.num_states, max_closing_dist, 0};
    put(magic, 8);
    put(hdr32, sizeof(hdr32));
    put(hdr16, sizeof(hdr16));
    put(eos_ids.data(), eos_ids.size() * 4);
    put(closing_distance.data(), closing_distance.size() * 2);
    for (const auto& row : dfa.root_trans) put(row.data(), 512);
    for (const auto& row : dfa.mid_trans) put(row.data(), 128);
    put(root_complete_bits.data(), root_complete_bits.size() * 8);
    put(target_script_bits.data(), target_script_bits.size() * 8);
    put(root_partial_offs.data(), root_partial_offs.size() * 4);
    put(root_partial_edges.data(), root_partial_edges.size() * sizeof(Edge));
    put(mid_offs.data(), mid_offs.size() * 4);
    put(mid_edges.data(), mid_edges.size() * sizeof(Edge));
    put(tok_offsets.data(), tok_offsets.size() * 4);
    put(tok_bytes.data(), tok_bytes.size());
    put(tok_types.data(), tok_types.size());
    uint64_t csum = 14695981039346656037ULL;
    for (uint8_t b : buf) csum = (csum ^ b) * 1099511628211ULL;
    put(&csum, sizeof(csum));
    return buf;
}

CompiledPolicy CompiledPolicy::deserialize(const uint8_t* data, size_t len) {
    if (!data || len < 48) throw std::invalid_argument("truncated Q4LP blob");
    uint64_t expected_csum = 0;
    std::memcpy(&expected_csum, data + len - 8, 8);
    uint64_t got_csum = 14695981039346656037ULL;
    for (size_t i = 0; i < len - 8; ++i) got_csum = (got_csum ^ data[i]) * 1099511628211ULL;
    if (got_csum != expected_csum) throw std::invalid_argument("Q4LP checksum mismatch");

    size_t pos = 0;
    const size_t payload_len = len - 8;
    auto get = [&](void* dst, size_t n) {
        if (pos + n > payload_len) throw std::invalid_argument("truncated Q4LP section");
        if (n) std::memcpy(dst, data + pos, n);
        pos += n;
    };
    char magic[8];
    get(magic, 8);
    if (std::memcmp(magic, "Q4LP\x04\x00\x00\x00", 8) != 0) throw std::invalid_argument("bad Q4LP magic");
    uint32_t hdr32[6];
    uint16_t hdr16[4];
    get(hdr32, sizeof(hdr32));
    get(hdr16, sizeof(hdr16));
    CompiledPolicy p;
    p.vocab_size = hdr32[0];
    p.bit_words = uint32_t((uint64_t(p.vocab_size) + 63ULL) >> 6);
    const uint32_t eos_n = hdr32[1], rpe_n = hdr32[2], me_n = hdr32[3], tb_n = hdr32[4];
    p.cont_token_count = hdr32[5];
    p.dfa.num_roots = hdr16[0];
    p.dfa.num_states = hdr16[1];
    p.max_closing_dist = hdr16[2];
    if (!p.vocab_size || p.dfa.num_roots < 2 || p.dfa.num_roots > 4 || p.dfa.num_states < p.dfa.num_roots)
        throw std::invalid_argument("invalid Q4LP header");
    const uint32_t n_mid = p.dfa.num_states - p.dfa.num_roots;
    p.eos_ids.resize(eos_n);
    get(p.eos_ids.data(), eos_n * 4);
    p.is_eos_flag.assign(p.vocab_size, 0);
    for (uint32_t eid : p.eos_ids) {
        if (eid >= p.vocab_size) throw std::invalid_argument("invalid EOS id");
        p.is_eos_flag[eid] = 1;
    }
    p.closing_distance.resize(p.dfa.num_states);
    get(p.closing_distance.data(), size_t(p.dfa.num_states) * 2);
    p.dfa.root_trans.resize(p.dfa.num_roots);
    for (auto& row : p.dfa.root_trans) get(row.data(), 512);
    p.dfa.mid_trans.resize(n_mid);
    for (auto& row : p.dfa.mid_trans) get(row.data(), 128);
    p.root_complete_bits.resize(size_t(p.dfa.num_roots) * p.bit_words);
    get(p.root_complete_bits.data(), p.root_complete_bits.size() * 8);
    p.target_script_bits.resize(p.bit_words);
    get(p.target_script_bits.data(), p.target_script_bits.size() * 8);
    p.root_partial_offs.resize(p.dfa.num_roots + 1);
    get(p.root_partial_offs.data(), p.root_partial_offs.size() * 4);
    p.root_partial_edges.resize(rpe_n);
    get(p.root_partial_edges.data(), size_t(rpe_n) * sizeof(Edge));
    p.mid_offs.resize(n_mid + 1);
    get(p.mid_offs.data(), p.mid_offs.size() * 4);
    p.mid_edges.resize(me_n);
    get(p.mid_edges.data(), size_t(me_n) * sizeof(Edge));
    p.tok_offsets.resize(p.vocab_size + 1);
    get(p.tok_offsets.data(), p.tok_offsets.size() * 4);
    p.tok_bytes.resize(tb_n);
    get(p.tok_bytes.data(), tb_n);
    p.tok_types.resize(p.vocab_size);
    get(p.tok_types.data(), p.vocab_size);
    if (pos != payload_len || p.tok_offsets[p.vocab_size] != tb_n)
        throw std::invalid_argument("trailing bytes or bad offsets in Q4LP blob");
    populate_target_u32(p);
    return p;
}

}  // namespace q4lp

size_t LangPolicyBank::load_dir(const std::string& dir, uint32_t expected_vocab, std::string& err) {
    policies_.clear();
    err.clear();
    if (dir.empty()) return 0;
    std::error_code ec;
    if (!std::filesystem::is_directory(dir, ec)) {
        err = "lang-policy-dir is not a directory: " + dir;
        return 0;
    }
    for (const auto& entry : std::filesystem::directory_iterator(dir, ec)) {
        if (!entry.is_regular_file()) continue;
        const auto& path = entry.path();
        if (path.extension() != ".q4lp") continue;
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f) {
            err = "cannot open " + path.string();
            return 0;
        }
        const auto sz = f.tellg();
        if (sz <= 0) {
            err = "empty q4lp file: " + path.string();
            return 0;
        }
        std::vector<uint8_t> buf(static_cast<size_t>(sz));
        f.seekg(0);
        if (!f.read(reinterpret_cast<char*>(buf.data()), sz)) {
            err = "failed reading " + path.string();
            return 0;
        }
        try {
            auto pol = std::make_shared<q4lp::CompiledPolicy>(
                q4lp::CompiledPolicy::deserialize(buf.data(), buf.size()));
            if (expected_vocab != 0 && pol->vocab_size != expected_vocab) {
                err = path.filename().string() + ": vocab_size mismatch (" +
                      std::to_string(pol->vocab_size) + " vs " + std::to_string(expected_vocab) + ")";
                return 0;
            }
            policies_.emplace(path.stem().string(), std::move(pol));
        } catch (const std::exception& ex) {
            err = path.filename().string() + ": " + ex.what();
            return 0;
        }
    }
    return policies_.size();
}

std::shared_ptr<const q4lp::CompiledPolicy> LangPolicyBank::get(const std::string& profile) const {
    auto it = policies_.find(profile);
    return it == policies_.end() ? nullptr : it->second;
}

std::vector<std::string> LangPolicyBank::profile_names() const {
    std::vector<std::string> names;
    names.reserve(policies_.size());
    for (const auto& kv : policies_) names.push_back(kv.first);
    std::sort(names.begin(), names.end());
    return names;
}

void parse_lang_allow_csv(const std::string& csv, uint32_t vocab_size, std::vector<uint32_t>& out) {
    out.clear();
    size_t pos = 0;
    while (pos < csv.size() && out.size() < 64) {
        const size_t comma = csv.find(',', pos);
        const std::string part = (comma == std::string::npos) ? csv.substr(pos) : csv.substr(pos, comma - pos);
        if (!part.empty()) {
            char* endp = nullptr;
            const unsigned long val = std::strtoul(part.c_str(), &endp, 10);
            if (endp != part.c_str() && *endp == '\0' && val < vocab_size)
                out.push_back(static_cast<uint32_t>(val));
        }
        if (comma == std::string::npos) break;
        pos = comma + 1;
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
}

bool parse_lang_tool_csv(const std::string& csv, uint32_t vocab_size, LangToolTokens& out) noexcept {
    out = LangToolTokens{};
    const size_t comma = csv.find(',');
    if (comma == std::string::npos || csv.find(',', comma + 1) != std::string::npos) return false;
    const std::string a = csv.substr(0, comma);
    const std::string b = csv.substr(comma + 1);
    if (a.empty() || b.empty()) return false;
    char* e1 = nullptr;
    char* e2 = nullptr;
    const unsigned long v1 = std::strtoul(a.c_str(), &e1, 10);
    const unsigned long v2 = std::strtoul(b.c_str(), &e2, 10);
    if (e1 == a.c_str() || *e1 != '\0' || e2 == b.c_str() || *e2 != '\0') return false;
    if (v1 >= vocab_size || v2 >= vocab_size || v1 == v2) return false;
    out.open_id = static_cast<uint32_t>(v1);
    out.close_id = static_cast<uint32_t>(v2);
    return true;
}

namespace {

const std::vector<uint32_t>& cached_tool_full_mask_u32(const q4lp::CompiledPolicy& pol,
                                                       const LangToolTokens& tool) {
    uint64_t key = 14695981039346656037ULL ^ reinterpret_cast<uintptr_t>(&pol);
    key = (key ^ uint64_t(tool.open_id)) * 1099511628211ULL;
    key = (key ^ uint64_t(tool.close_id)) * 1099511628211ULL;
    static std::mutex mu;
    static std::unordered_map<uint64_t, std::vector<uint32_t>> cache;
    std::lock_guard<std::mutex> lock(mu);
    if (auto it = cache.find(key); it != cache.end()) return it->second;
    if (cache.size() > 32) cache.clear();
    const size_t n_words32 = ((size_t) pol.vocab_size + 31u) / 32u;
    std::vector<uint32_t> mask(n_words32, 0u);
    for (uint32_t t = 0; t < pol.vocab_size; ++t) {
        if (is_lang_tool_token_allowed(pol, tool, t, 1u))
            mask[t >> 5] |= 1u << (t & 31u);
    }
    auto [it, _] = cache.emplace(key, std::move(mask));
    return it->second;
}

}  // namespace

void LangPolicyGuard::build_allow_mask_u32(uint32_t rem_after, std::vector<uint32_t>& out_u32) const {
    const auto& pol = *policy;
    const size_t n_words32 = ((size_t) pol.vocab_size + 31u) / 32u;
    if (chan == LangChannel::tool) {
        if (rem_after == 0u) {
            out_u32.assign(n_words32, 0u);
            if (tool.enabled()) out_u32[tool.close_id >> 5] |= 1u << (tool.close_id & 31u);
        } else {
            out_u32 = cached_tool_full_mask_u32(pol, tool);
        }
        return;
    }
    std::vector<uint64_t> bits64(pol.bit_words, 0ULL);
    pol.fill_valid_bitset(state, rem_after, bits64.data());
    if (state < pol.dfa.num_roots) {
        for (uint32_t t : extra_allow) {
            if (t < pol.vocab_size) bits64[t >> 6] |= 1ULL << (t & 63u);
        }
        if (tool.enabled()) {
            if (rem_after >= 1u) bits64[tool.open_id >> 6] |= 1ULL << (tool.open_id & 63u);
            else bits64[tool.open_id >> 6] &= ~(1ULL << (tool.open_id & 63u));
        }
    }
    out_u32.assign(n_words32, 0u);
    const size_t copy_bytes = std::min(bits64.size() * sizeof(uint64_t), n_words32 * sizeof(uint32_t));
    if (copy_bytes) std::memcpy(out_u32.data(), bits64.data(), copy_bytes);
}

}  // namespace basalt::program
