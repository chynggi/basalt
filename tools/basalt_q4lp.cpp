// tools/basalt_q4lp.cpp - fast .q4lp v4 UTF-8 byte-DFA table compiler driven by tools/compile_q4lp.py.
//
// Input binary blob format (little-endian):
//   uint32_t vocab_size, eos_count, total_bytes, num_roots
//   uint8_t  cp_class[0x110000]
//   uint32_t eos_ids[eos_count]
//   uint32_t tok_offsets[vocab_size + 1]
//   uint8_t  tok_bytes[total_bytes]
//   uint8_t  tok_types[vocab_size]
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "basalt/program/lang_policy.hpp"

int main(int argc, char** argv) {
    if (argc != 3) {
        std::fprintf(stderr, "usage: %s <input.bin> <output.q4lp>\n", argv[0]);
        return 2;
    }
    std::ifstream in(argv[1], std::ios::binary | std::ios::ate);
    if (!in) {
        std::fprintf(stderr, "basalt-q4lp: cannot open %s\n", argv[1]);
        return 1;
    }
    const auto sz = in.tellg();
    if (sz < 16 + 0x110000) {
        std::fprintf(stderr, "basalt-q4lp: input too small\n");
        return 1;
    }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    in.seekg(0);
    if (!in.read(reinterpret_cast<char*>(buf.data()), sz)) {
        std::fprintf(stderr, "basalt-q4lp: read failed\n");
        return 1;
    }

    size_t pos = 0;
    auto need = [&](size_t n) -> const uint8_t* {
        if (pos + n > buf.size()) {
            std::fprintf(stderr, "basalt-q4lp: truncated input\n");
            std::exit(1);
        }
        const uint8_t* p = buf.data() + pos;
        pos += n;
        return p;
    };

    uint32_t hdr[4];
    std::memcpy(hdr, need(16), 16);
    const uint32_t V = hdr[0];
    const uint32_t eos_n = hdr[1];
    const uint32_t total_bytes = hdr[2];
    const uint16_t nr = static_cast<uint16_t>(hdr[3]);

    const uint8_t* cp_class = need(0x110000);
    std::vector<uint32_t> eos_ids(eos_n);
    if (eos_n) std::memcpy(eos_ids.data(), need(size_t(eos_n) * 4), size_t(eos_n) * 4);
    std::vector<uint32_t> offs(size_t(V) + 1);
    std::memcpy(offs.data(), need((size_t(V) + 1) * 4), (size_t(V) + 1) * 4);
    const uint8_t* tok_bytes = need(total_bytes);
    const uint8_t* tok_types = need(V);

    try {
        const auto dfa = basalt::program::q4lp::ByteDfa::build(cp_class, nr);
        const auto pol = basalt::program::q4lp::CompiledPolicy::compile(
            dfa, V, offs.data(), tok_bytes, tok_types, eos_ids.data(), eos_n);
        const auto blob = pol.serialize();
        std::ofstream out(argv[2], std::ios::binary | std::ios::trunc);
        if (!out || !out.write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(blob.size()))) {
            std::fprintf(stderr, "basalt-q4lp: write failed: %s\n", argv[2]);
            return 1;
        }
        std::fprintf(stderr, "basalt-q4lp: %s -> %zu bytes (V=%u, states=%u, roots=%u, cont=%u, max_dist=%u)\n",
                     argv[2], blob.size(), V, pol.dfa.num_states, pol.dfa.num_roots,
                     pol.cont_token_count, pol.max_closing_dist);
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "basalt-q4lp: error: %s\n", ex.what());
        return 1;
    }
    return 0;
}
