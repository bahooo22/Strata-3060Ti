// q4lite: adapter from the ElasticExperts usage profiles to core::BlockStats/StatsProvider.
//
// S3 step 7 (owner plan 2026-12-20, bold-meadow-rudd.md): engine adapter for server-level
// reuse/indexer. Converts q4lite's decayed per-key usage profiles (score: half-life 32 tokens,
// longterm: half-life ~20000 tokens) into core::BlockStats (global key = layer*n_expert+expert)
// without modifying q4lite core.
#pragma once

#include <cstdint>
#include <limits>
#include <vector>

#include "strata/core/block_stats.hpp"

namespace strata::q4lite {

/// Adapter: converts q4lite usage profiles to core::StatsProvider.
/// Key mapping: (layer, expert) -> global key layer*n_expert+expert.
/// score[k] = decayed picks (half-life 32 tokens), longterm[k] = decayed picks (half-life ~20000 tokens).
/// hits/misses/last_used = 0 (q4lite tracks usage, not explicit hit/miss per key).
class Q4StatsProvider : public strata::core::StatsProvider {
public:
    const std::vector<float>* score = nullptr;
    const std::vector<float>* longterm = nullptr;
    int64_t n_layers = 0;
    int64_t n_expert = 0;

    Q4StatsProvider() = default;
    Q4StatsProvider(const std::vector<float>* s, const std::vector<float>* lt, int64_t layers, int64_t experts)
        : score(s), longterm(lt), n_layers(layers), n_expert(experts) {}

    bool get_stats(int64_t key, strata::core::BlockStats& out) const override {
        if (!score) return false;
        out.key = key;
        out.hits = 0;      // q4lite doesn't track per-key hits
        out.misses = 0;    // q4lite doesn't track per-key misses
        out.last_used = 0; // q4lite doesn't track per-key last_used
        // Convert decayed float score to uint16 heat (scale by 16, cap at max)
        const float s = (*score)[static_cast<size_t>(key)];
        out.heat = s >= 4095.0f ? std::numeric_limits<uint16_t>::max()
                                : static_cast<uint16_t>(s * 16.0f);
        return true;
    }

    void get_all_keys(std::vector<int64_t>& keys_out) const override {
        keys_out.clear();
        keys_out.reserve(static_cast<size_t>(n_layers * n_expert));
        for (int64_t layer = 0; layer < n_layers; ++layer) {
            for (int64_t expert = 0; expert < n_expert; ++expert) {
                keys_out.push_back(layer * n_expert + expert);
            }
        }
    }
};

}  // namespace strata::q4lite