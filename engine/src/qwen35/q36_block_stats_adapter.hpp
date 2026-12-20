// qwen35: adapter from the per-layer routing scores to core::BlockStats/StatsProvider.
//
// S3 step 8 (owner plan 2026-12-20, bold-meadow-rudd.md): engine adapter for server-level
// reuse/indexer. Converts qwen35's per-layer routing scores (Hy::score: doubles halved at each
// rebalance) into core::BlockStats (global key = layer*n_expert+expert) without modifying qwen35 core.
//
// NOTE: qwen35's Engine struct is in an anonymous namespace (src/qwen35/q36_engine.cu).
// Integration requires a public accessor to expose the per-layer score vectors.
#pragma once

#include <cstdint>
#include <limits>
#include <vector>

#include "strata/core/block_stats.hpp"

namespace strata::qwen35 {

/// Adapter: converts qwen35 per-layer routing scores to core::StatsProvider.
/// Key mapping: (layer, expert) -> global key layer*n_expert+expert.
/// scores[layer] = per-layer routing counts (doubles, halved at each rebalance).
/// hits/misses/last_used = 0 (qwen35 tracks h_miss/d_miss per batch, not persistent per-key counters).
class Qwen35StatsProvider : public strata::core::StatsProvider {
public:
    const std::vector<std::vector<double>>* scores = nullptr;
    int64_t n_layers = 0;
    int64_t n_expert = 0;

    Qwen35StatsProvider() = default;
    Qwen35StatsProvider(const std::vector<std::vector<double>>* s, int64_t layers, int64_t experts)
        : scores(s), n_layers(layers), n_expert(experts) {}

    bool get_stats(int64_t key, strata::core::BlockStats& out) const override {
        if (!scores) return false;
        out.key = key;
        out.hits = 0;      // qwen35 doesn't track persistent per-key hits
        out.misses = 0;    // qwen35 doesn't track persistent per-key misses
        out.last_used = 0; // qwen35 doesn't track per-key last_used
        // Extract layer and expert from global key
        const int64_t layer = key / n_expert;
        const int64_t expert = key % n_expert;
        // Convert routing score (double) to uint16 heat (scale by 16, cap at max)
        if (layer >= 0 && layer < static_cast<int64_t>(scores->size()) &&
            expert >= 0 && expert < static_cast<int64_t>((*scores)[layer].size())) {
            const double s = (*scores)[layer][static_cast<size_t>(expert)];
            out.heat = s >= 4095.0 ? std::numeric_limits<uint16_t>::max()
                                   : static_cast<uint16_t>(s * 16.0);
        } else {
            out.heat = 0;
        }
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

}  // namespace strata::qwen35