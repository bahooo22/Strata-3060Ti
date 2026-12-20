// ling32: adapter from ling32::TierStats to core::BlockStats/StatsProvider.
//
// S3 step 5 (owner plan 2026-12-20, bold-meadow-rudd.md): engine adapter for server-level
// reuse/indexer. Converts ling32's aggregated TierStats (hit_vram, miss_zc_host, etc.) into
// core::BlockStats (global key = layer*n_expert+expert) without modifying ling32 core.
#pragma once

#include <vector>

#include "strata/core/block_stats.hpp"
#include "strata/ling32/ling32_tier.hpp"

namespace strata::ling32 {

/// Adapter: converts ling32::TierStats (aggregated) to core::StatsProvider.
/// Key mapping: (layer, expert) -> global key layer*n_expert+expert.
/// TierStats is aggregated (not per-key), so this adapter provides a simplified view:
/// hit_vram and miss_zc_host are used as proxy counters for all keys.
class Ling32StatsProvider : public strata::core::StatsProvider {
public:
    const TierStats* stats = nullptr;
    int64_t n_layers = 0;
    int64_t n_expert = 0;

    Ling32StatsProvider() = default;
    Ling32StatsProvider(const TierStats* s, int64_t layers, int64_t experts)
        : stats(s), n_layers(layers), n_expert(experts) {}

    bool get_stats(int64_t key, strata::core::BlockStats& out) const override {
        if (!stats) return false;
        out.key = key;
        // TierStats is aggregated, not per-key. Use aggregate hit/miss as proxy.
        // This is a simplification; real per-key stats would require engine instrumentation.
        out.hits = stats->hit_vram + stats->hit_dyn_pf + stats->hit_dyn_late + stats->hit_dyn_reuse;
        out.misses = stats->miss_zc_host + stats->miss_zc_ssd + stats->miss_stage_host + stats->miss_stage_ssd;
        out.heat = 0;  // ling32 doesn't track per-expert heat in TierStats
        out.last_used = 0;  // ling32 doesn't track per-expert last_used in TierStats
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

}  // namespace strata::ling32