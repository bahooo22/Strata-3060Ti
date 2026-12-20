// engine: block_stats_adapter.hpp - nemochonk: adapter from nemochonk::live::Policy to core::BlockStats/StatsProvider.
// nemochonk: adapter from nemochonk::live::Policy to core::BlockStats/StatsProvider.
//
// S3 step 4 (owner plan 2026-12-20, bold-meadow-rudd.md): engine adapter for server-level
// reuse/indexer. Converts nemochonk's flat 512-expert Policy (heat/prompt/last) into
// core::BlockStats (global key = layer*n_expert+expert) without modifying nemochonk core.
#pragma once

#include <vector>

#include "strata/core/block_stats.hpp"
#include "live_cache.hpp"

namespace strata::nemochonk {

/// Adapter: converts nemochonk::live::Policy (flat 512 expert-id) to core::StatsProvider.
/// Key mapping: expert_id -> global key (layer*n_expert+expert). For nemochonk, layer is
/// implicit (single-layer MoE), so key = expert_id. Heat = Policy.heat[expert_id].
class NemochonkStatsProvider : public strata::core::StatsProvider {
public:
    const strata::nemochonk::live::Policy* policy = nullptr;
    int64_t n_expert = 0;

    NemochonkStatsProvider() = default;
    NemochonkStatsProvider(const strata::nemochonk::live::Policy* p, int64_t n)
        : policy(p), n_expert(n) {}

    bool get_stats(int64_t key, strata::core::BlockStats& out) const override {
        if (!policy || key < 0 || key >= n_expert) return false;
        out.key = key;
        out.hits = 0;  // nemochonk doesn't track per-expert hits separately
        out.misses = 0;  // nemochonk doesn't track per-expert misses separately
        out.heat = policy->heat[static_cast<size_t>(key)];
        out.last_used = policy->last[static_cast<size_t>(key)];
        return true;
    }

    void get_all_keys(std::vector<int64_t>& keys_out) const override {
        keys_out.clear();
        keys_out.reserve(static_cast<size_t>(n_expert));
        for (int64_t i = 0; i < n_expert; ++i) {
            keys_out.push_back(i);
        }
    }
};

}  // namespace strata::nemochonk