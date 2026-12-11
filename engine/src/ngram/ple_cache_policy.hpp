#pragma once
// SRP: replacement policy for the PLE row cache (idea #5, 11.12.2026).
// The cache is 8-way set-associative; the stock policy is round-robin inside a set. Frequency matters more
// than recency for a prompt's recurring n-gram rows (20-34 % recur within one prompt), so with
// STRATA_PLE_CACHE_LFU=1 the victim is the way with the lowest hit counter (ties: the oldest by a small
// per-way stamp), and every 64 insertions the counters halve so old popularity fades.
#include <cstdint>
#include <cstdlib>
#include <vector>

namespace strata::ngram::cache_policy {

inline bool lfu_enabled() {
    static const bool v = [] {
        const char* e = std::getenv("STRATA_PLE_CACHE_LFU");
        return e != nullptr && e[0] != '0';
    }();
    return v;
}

struct Lfu {
    std::vector<uint8_t> hits;   // sets * ways
    std::vector<uint32_t> stamp; // sets * ways: insertion order (aging tiebreak)
    uint32_t ways = 8;
    uint32_t tick = 0;

    void init(uint64_t sets, uint32_t w) {
        ways = w;
        hits.assign((size_t) sets * w, 0);
        stamp.assign((size_t) sets * w, 0);
        tick = 0;
    }
    void touch(uint64_t s, uint32_t row_in_set) {
        const uint64_t slot = s * ways + row_in_set;
        if (hits[slot] < 255) ++hits[slot];
    }
    // Called on a miss inside set `s`; `rr` is the stock round-robin pointer, used until the set is full.
    uint32_t victim(uint64_t s, uint32_t rr, const uint32_t* keys) {
        const uint64_t base = s * ways;
        for (uint32_t w = 0; w < ways; ++w)
            if (keys[base + w] == 0xFFFFFFFFu) { stamp[base + w] = ++tick; return w; }
        if ((++tick & 63u) == 0)
            for (uint32_t w = 0; w < ways; ++w) hits[base + w] >>= 1;
        uint32_t best = rr;
        for (uint32_t w = 0; w < ways; ++w) {
            const uint64_t a = base + w, b = base + best;
            if (hits[a] < hits[b] || (hits[a] == hits[b] && stamp[a] < stamp[b])) best = w;
        }
        stamp[base + best] = ++tick;
        return best;
    }
};

}  // namespace strata::ngram::cache_policy
