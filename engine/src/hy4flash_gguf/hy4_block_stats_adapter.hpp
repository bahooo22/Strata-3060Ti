// hy4flash: adapter from hy4_flash::ExpertHeat to core::BlockStats/StatsProvider.
//
// S3 step 6 (owner plan 2026-12-20, bold-meadow-rudd.md): engine adapter for server-level
// reuse/indexer. Converts hy4flash's ExpertHeat (per-key score with decay) into
// core::BlockStats (global key = layer*n_expert+expert) without modifying hy4flash core.
#pragma once

#include <vector>

#include "strata/core/block_stats.hpp"
#include "strata/hy4flash_gguf/expert_heat.hpp"

namespace strata::hy4flash {

/// Adapter: converts hy4_flash::ExpertHeat (per-key heat) to core::StatsProvider.
/// Key mapping: (layer, expert) -> global key layer*n_expert+expert.
/// ExpertHeat tracks per-key score with decay (100 tokens per epoch).
class Hy4StatsProvider : public strata::core::StatsProvider {
public:
    hy4_flash::ExpertHeat* heat = nullptr;
    int64_t n_layers = 0;
    int64_t n_expert = 0;

    Hy4StatsProvider() = default;
    Hy4StatsProvider(hy4_flash::ExpertHeat* h, int64_t layers, int64_t experts)
        : heat(h), n_layers(layers), n_expert(experts) {}

    bool get_stats(int64_t key, strata::core::BlockStats& out) const override {
        if (!heat) return false;
        out.key = key;
        out.hits = 0;  // hy4flash doesn't track per-key hits in ExpertHeat
        out.misses = 0;  // hy4flash doesn't track per-key misses in ExpertHeat
        out.heat = heat->score(static_cast<size_t>(key));
        out.last_used = 0;  // hy4flash doesn't track per-key last_used in ExpertHeat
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

}  // namespace strata::hy4flash