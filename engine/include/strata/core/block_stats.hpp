// core: unified block statistics interface for S3 server-level reuse/indexer.
//
// Pull-interface for per-key statistics that all engines can provide through a thin adapter
// without modifying their core (AGENTS.md rule after #67). Key = (layer, expert) global space,
// matching StreamExpertReq.key and GlobalPolicy's vector-sized key space.
//
// S3 step 2 (owner plan 2026-12-20, bold-meadow-rudd.md): BlockStats/StatsProvider Pull-interface
// for server-level block pool / prefix-cache and sparse SSD indexer. Engines export {hits, misses,
// heat, last_used} per global key; indexer consumes priority-ranked load list.
#pragma once

#include <cstdint>
#include <vector>

namespace strata::core {

/// Per-key block statistics: the minimal contract for server-level reuse/indexer.
/// Engines fill this via their own stats (TierStats, ExpertHeat, d_usage, Hy::score, etc.)
/// through a thin adapter; the indexer consumes a ranked list without knowing engine internals.
struct BlockStats {
    int64_t key = -1;           ///< global key: layer * n_expert + expert (matches StreamExpertReq.key)
    uint64_t hits = 0;          ///< cache hits (VRAM/RAM resident, served without disk I/O)
    uint64_t misses = 0;        ///< cache misses (required disk I/O or staging)
    unsigned heat = 0;          ///< heat score from Policy/ExpertHeat/usage-decay (engine-specific scale)
    uint64_t last_used = 0;     ///< monotonic tick/token counter of last access (for LRU/tie-breaking)

    BlockStats() = default;
    BlockStats(int64_t k, uint64_t h, uint64_t m, unsigned ht, uint64_t lu)
        : key(k), hits(h), misses(m), heat(ht), last_used(lu) {}
};

/// Pull-interface: engines implement this to expose their block statistics.
/// The indexer calls get_stats() to retrieve per-key {hits, misses, heat, last_used} and builds
/// a priority-ranked load list. Adapters convert engine-specific stats (TierStats, ExpertHeat,
/// d_usage, Hy::score) into BlockStats without changing engine core logic.
struct StatsProvider {
    virtual ~StatsProvider() = default;

    /// Retrieve statistics for a single key. Returns false if key is not tracked (not an error).
    virtual bool get_stats(int64_t key, BlockStats& out) const = 0;

    /// Retrieve all tracked keys (for batch processing / full-table indexing).
    /// Implementations may return an empty vector if stats are not available (lazy pull).
    virtual void get_all_keys(std::vector<int64_t>& keys_out) const = 0;

    /// Optional: bulk retrieval for a batch of keys (fewer virtual calls, same semantics as get_stats).
    virtual void get_stats_batch(const int64_t* keys, int count, BlockStats* out) const {
        for (int i = 0; i < count; ++i) {
            out[i] = BlockStats{};  // default-zeroed
            out[i].key = keys[i];
            get_stats(keys[i], out[i]);
        }
    }
};

}  // namespace strata::core