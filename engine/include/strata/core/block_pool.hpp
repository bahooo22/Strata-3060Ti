// core: server-level block pool for S3 reuse/indexer.
//
// Prefix-cache over unified block format (BlockStats), coordinating with ssd_stream_scheduler
// for SSD-backed expert loading. Engines provide block boundaries and load/unload primitives;
// the pool manages residency, eviction, and priority-ranked load requests.
//
// S3 step 3 (owner plan 2026-12-20, bold-meadow-rudd.md): server block pool / prefix-cache.
// Integrates with StreamExpertReq (ssd_stream_scheduler.hpp) for async SSD loads and
// BlockStats (block_stats.hpp) for per-key statistics. Engines adapt their slot/tier management
// to BlockPool without modifying core logic (AGENTS.md rule after #67).
#pragma once

#include <cstdint>
#include <vector>
#include <unordered_map>
#include <mutex>

#include "strata/core/block_stats.hpp"
#include "strata/core/scorer_indexer.hpp"

namespace strata::core {

/// Block residency state: tracks which blocks are currently loaded and their metadata.
struct BlockSlot {
    int64_t key = -1;           ///< global key: layer * n_expert + expert
    int slot_idx = -1;          ///< slot index in engine's slot table (-1 if not loaded)
    uint64_t last_used = 0;     ///< monotonic tick/token counter of last access
    uint64_t hits = 0;          ///< cache hits (for BlockStats integration)
    uint64_t misses = 0;        ///< cache misses (for BlockStats integration)
    unsigned heat = 0;          ///< heat score (for BlockStats integration)
    bool pinned = false;        ///< true if block is pinned (cannot be evicted)

    BlockSlot() = default;
    BlockSlot(int64_t k, int s, uint64_t lu, bool p)
        : key(k), slot_idx(s), last_used(lu), hits(0), misses(0), heat(0), pinned(p) {}
};

/// Server-level block pool: manages block residency and coordinates with SSD scheduler.
/// Engines implement BlockPoolProvider to expose their slot/tier management; the pool
/// tracks which blocks are resident, evicts cold blocks, and requests loads via BlockStats.
class BlockPool {
public:
    BlockPool() = default;
    virtual ~BlockPool() = default;

    BlockPool(const BlockPool&) = delete;
    BlockPool& operator=(const BlockPool&) = delete;

    /// Initialize the pool with a maximum number of resident blocks.
    void init(int64_t max_blocks) {
        max_blocks_ = max_blocks;
        resident_.clear();
        resident_.reserve(static_cast<size_t>(max_blocks));
    }

    /// Check if a block is currently resident. Returns slot index or -1 if not loaded.
    int is_resident(int64_t key) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = key_to_slot_.find(key);
        return it != key_to_slot_.end() ? it->second : -1;
    }

    /// Bind the trained scorer (optional). Call once during setup, before concurrent use: the pointer is
    /// read under mu_ but never changes afterwards, so no synchronization is needed for the bind itself.
    void attach_scorer(const ScorerIndexer* indexer) { indexer_ = indexer; }

    /// The request shape the scorer ranks against (evict_order inputs). Stored under mu_; default 0/0.
    void set_request_context(int request_type, int context_pos) {
        std::lock_guard<std::mutex> lk(mu_);
        request_type_ = request_type;
        context_pos_ = context_pos;
    }

    /// Mark a block as resident (called by engine after successful load).
    /// With an attached scorer the eviction victim is the lowest P(hit) resident key (evict_order,
    /// stable); without one the coldest by last_used (the pre-scorer default, bit-identical).
    void mark_resident(int64_t key, int slot_idx, bool pinned = false) {
        std::unique_lock<std::mutex> lk(mu_);
        auto it = key_to_slot_.find(key);
        if (it != key_to_slot_.end()) {
            // Update existing slot
            resident_[it->second].last_used = next_tick_++;
            resident_[it->second].pinned = pinned;
            return;
        }
        // Evict if full (unless pinned)
        if (static_cast<int64_t>(resident_.size()) >= max_blocks_) {
            if (indexer_) {
                // Trap (owner plan 2026-12-20, W2): get_resident_keys() takes the same mu_ and the mutex is
                // not recursive - the keys are copied here and the scoring runs after the lock is released.
                std::vector<int64_t> keys;
                std::unordered_map<int64_t, char> pin_of;
                keys.reserve(resident_.size());
                pin_of.reserve(resident_.size());
                for (const auto& slot : resident_) {
                    keys.push_back(slot.key);
                    pin_of[slot.key] = slot.pinned ? 1 : 0;
                }
                const int request_type = request_type_;
                const int context_pos = context_pos_;
                lk.unlock();
                const std::vector<int64_t> order = indexer_->evict_order(keys, request_type, context_pos);
                int64_t victim = -1;
                for (int64_t k : order) {
                    auto pit = pin_of.find(k);
                    if (pit != pin_of.end() && pit->second) continue;  // pinned blocks survive any ranking
                    victim = k;
                    break;
                }
                lk.lock();
                if (victim >= 0) evict_key_locked(victim);
            } else {
                evict_coldest_locked();
            }
        }
        int slot = static_cast<int>(resident_.size());
        resident_.push_back(BlockSlot(key, slot_idx, next_tick_++, pinned));
        key_to_slot_[key] = slot;
    }

    /// Mark a block as evicted (called by engine after eviction).
    void mark_evicted(int64_t key) {
        std::lock_guard<std::mutex> lk(mu_);
        evict_key_locked(key);
    }

    /// Update last_used tick for a resident block (called on cache hit).
    void touch(int64_t key) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = key_to_slot_.find(key);
        if (it != key_to_slot_.end()) {
            resident_[it->second].last_used = next_tick_++;
        }
    }

    /// Get statistics for a block (delegates to StatsProvider if available).
    bool get_stats(int64_t key, BlockStats& out) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = key_to_slot_.find(key);
        if (it == key_to_slot_.end()) return false;
        const BlockSlot& slot = resident_[it->second];
        out.key = key;
        out.hits = slot.hits;
        out.misses = slot.misses;
        out.heat = slot.heat;
        out.last_used = slot.last_used;
        return true;
    }

    /// Get all resident block keys (for batch processing / indexer).
    void get_resident_keys(std::vector<int64_t>& keys_out) const {
        std::lock_guard<std::mutex> lk(mu_);
        keys_out.clear();
        keys_out.reserve(resident_.size());
        for (const auto& slot : resident_) {
            keys_out.push_back(slot.key);
        }
    }

protected:
    int64_t max_blocks_ = 0;
    uint64_t next_tick_ = 0;
    std::vector<BlockSlot> resident_;
    std::unordered_map<int64_t, int> key_to_slot_;  ///< key -> index in resident_
    mutable std::mutex mu_;
    const ScorerIndexer* indexer_ = nullptr;  ///< optional trained scorer; set once via attach_scorer
    int request_type_ = 0;                    ///< scorer input: 0 decode / 1 prefill / 2 verify
    int context_pos_ = 0;                     ///< scorer input: token index in the request

private:
    /// Remove a resident key (mu_ held): erase the map entry and compact the vector by moving the last
    /// element into the freed slot. Shared by mark_evicted, the coldest rule and the scorer victim.
    bool evict_key_locked(int64_t key) {
        auto it = key_to_slot_.find(key);
        if (it == key_to_slot_.end()) return false;
        int slot = it->second;
        key_to_slot_.erase(it);
        // Compact: move last element into freed slot
        if (slot < static_cast<int>(resident_.size()) - 1) {
            resident_[slot] = resident_.back();
            key_to_slot_[resident_[slot].key] = slot;
        }
        resident_.pop_back();
        return true;
    }

    /// Evict the coldest unpinned block (lowest last_used). Returns true if evicted.
    bool evict_coldest_locked() {
        if (resident_.empty()) return false;
        int coldest_idx = -1;
        uint64_t coldest_tick = UINT64_MAX;
        for (int i = 0; i < static_cast<int>(resident_.size()); ++i) {
            if (resident_[i].pinned) continue;
            if (resident_[i].last_used < coldest_tick) {
                coldest_tick = resident_[i].last_used;
                coldest_idx = i;
            }
        }
        if (coldest_idx < 0) return false;  // all pinned
        return evict_key_locked(resident_[coldest_idx].key);
    }
};

/// Adapter interface: engines implement this to integrate with BlockPool.
/// Provides block boundaries (key, bytes, spans) and load/unload primitives.
struct BlockPoolProvider {
    virtual ~BlockPoolProvider() = default;

    /// Get the global key for a (layer, expert) pair. Default: layer * n_expert + expert.
    virtual int64_t make_key(int64_t layer, int64_t expert, int64_t n_expert) const {
        return layer * n_expert + expert;
    }

    /// Load a block (engine-specific: SSD read, staging, etc.). Returns slot index or -1 on failure.
    virtual int load_block(int64_t key, uint8_t* dst, size_t bytes) = 0;

    /// Unload/evict a block (engine-specific: free slot, mark dirty, etc.).
    virtual void unload_block(int64_t key, int slot_idx) = 0;

    /// Get StatsProvider for this engine's blocks (for indexer consumption).
    virtual const StatsProvider* get_stats_provider() const = 0;
};

}  // namespace strata::core