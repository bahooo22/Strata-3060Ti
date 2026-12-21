// inkling2: adapter from BackendStats to core::BlockStats/StatsProvider.
//
// S3 step 9 (owner plan 2026-12-20, bold-meadow-rudd.md): engine adapter for server-level
// reuse/indexer. Converts inkling2's aggregate BackendStats (expert_selections, expert_misses)
// into core::BlockStats (global key = layer*n_expert+expert) without modifying inkling2 core.
//
// NOTE: inkling2 is the S3 canon — it already uses strata::core::StreamExpertReq (ssd_stream_scheduler.hpp)
// with the same global key format. BackendStats are aggregate (not per-key); this adapter distributes
// them evenly across all keys. W6 S3-LEFT (S3 step 9) added the per-key mode: the engine keeps real
// per-key sel/miss counters (InkHybridEngine::stats_per_key, env STRATA_INK_SCORER_INDEXER=1); when the
// per-key vectors are set they win over the even distribution below (the aggregate mode stays for tests).
#pragma once

#include <cstdint>
#include <vector>

#include "strata/core/block_stats.hpp"

namespace strata::inkling2 {

// Forward declaration of BackendStats (defined in ink_backend.h, not exposed publicly).
struct BackendStats;

/// Tag for the per-key constructor (W6 S3-LEFT): without it, integer-literal calls like
/// Ink2StatsProvider(0, 0, 32, 8) in the adapter unit test would be ambiguous between
/// (uint64_t, uint64_t, int64_t, int64_t) and (const std::vector<uint64_t>*, ...) - a literal 0
/// converts to a null pointer as well as to an integer.
struct Ink2PerKeyTag {};

/// Adapter: converts inkling2 aggregate BackendStats (or W6 per-key counters) to core::StatsProvider.
/// Key mapping: (layer, expert) -> global key layer*n_expert+expert.
/// Aggregate expert_selections/expert_misses distributed evenly across all keys; per-key mode (W6 S3-LEFT)
/// reads the engine's real per-key sel/miss vectors when set.
/// heat = 0 (inkling2 tracks LRU tick per slot, not per-key heat).
class Ink2StatsProvider : public strata::core::StatsProvider {
public:
    uint64_t expert_selections = 0;
    uint64_t expert_misses = 0;
    int64_t n_layers = 0;
    int64_t n_expert = 0;
    const std::vector<uint64_t>* per_key_sel = nullptr;   // W6 S3-LEFT: real per-key selections (n_layers*n_expert)
    const std::vector<uint64_t>* per_key_miss = nullptr;  // W6 S3-LEFT: real per-key misses (n_layers*n_expert)

    Ink2StatsProvider() = default;
    Ink2StatsProvider(uint64_t selections, uint64_t misses, int64_t layers, int64_t experts)
        : expert_selections(selections), expert_misses(misses), n_layers(layers), n_expert(experts) {}
    Ink2StatsProvider(Ink2PerKeyTag, const std::vector<uint64_t>* sel, const std::vector<uint64_t>* miss,
                      int64_t layers, int64_t experts)
        : n_layers(layers), n_expert(experts), per_key_sel(sel), per_key_miss(miss) {}

    bool get_stats(int64_t key, strata::core::BlockStats& out) const override {
        out.key = key;
        const int64_t total_keys = n_layers * n_expert;
        if (per_key_sel && per_key_miss) {
            // W6 S3-LEFT: real per-key counters from the engine
            if (total_keys > 0 && key >= 0 && key < total_keys) {
                out.hits = (*per_key_sel)[static_cast<size_t>(key)];
                out.misses = (*per_key_miss)[static_cast<size_t>(key)];
            } else {
                out.hits = 0;
                out.misses = 0;
            }
        } else if (total_keys > 0) {
            // Distribute aggregate stats evenly across all keys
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