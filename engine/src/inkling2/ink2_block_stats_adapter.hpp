// inkling2: adapter from BackendStats to core::BlockStats/StatsProvider.
//
// S3 step 9 (owner plan 2026-12-20, bold-meadow-rudd.md): engine adapter for server-level
// reuse/indexer. Converts inkling2's aggregate BackendStats (expert_selections, expert_misses)
// into core::BlockStats (global key = layer*n_expert+expert) without modifying inkling2 core.
//
// NOTE: inkling2 is the S3 canon — it already uses strata::core::StreamExpertReq (ssd_stream_scheduler.hpp)
// with the same global key format. BackendStats are aggregate (not per-key); this adapter distributes
// them evenly across all keys. Per-key stats would require engine modifications (accepted remainder).
#pragma once

#include <cstdint>
#include <vector>

#include "strata/core/block_stats.hpp"

namespace strata::inkling2 {

// Forward declaration of BackendStats (defined in ink_backend.h, not exposed publicly).
struct BackendStats;

/// Adapter: converts inkling2 aggregate BackendStats to core::StatsProvider.
/// Key mapping: (layer, expert) -> global key layer*n_expert+expert.
/// Aggregate expert_selections/expert_misses distributed evenly across all keys.
/// heat = 0 (inkling2 tracks LRU tick per slot, not per-key heat).
class Ink2StatsProvider : public strata::core::StatsProvider {
public:
    uint64_t expert_selections = 0;
    uint64_t expert_misses = 0;
    int64_t n_layers = 0;
    int64_t n_expert = 0;

    Ink2StatsProvider() = default;
    Ink2StatsProvider(uint64_t selections, uint64_t misses, int64_t layers, int64_t experts)
        : expert_selections(selections), expert_misses(misses), n_layers(layers), n_expert(experts) {}

    bool get_stats(int64_t key, strata::core::BlockStats& out) const override {
        out.key = key;
        // Distribute aggregate stats evenly across all keys
        const int64_t total_keys = n_layers * n_expert;
        if (total_keys > 0) {
            out.hits = expert_selections / static_cast<uint64_t>(total_keys);
            out.misses = expert_misses / static_cast<uint64_t>(total_keys);
        } else {
            out.hits = 0;
            out.misses = 0;
        }
        out.heat = 0;      // inkling2 doesn't track per-key heat
        out.last_used = 0; // inkling2 tracks LRU tick per slot, not per-key last_used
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

}  // namespace strata::inkling2