// engine: disk_experts.hpp - Disk-backed routed experts: one global LRU RAM cache over the GGUF shard files.
// engine/src/nemochonk/nc_disk_experts.hpp - Disk-backed routed experts: one global LRU RAM cache over the GGUF shard files.
// Lets a model whose expert bytes exceed RAM+V RAM run at all: experts stay on the SSD and are read (and MXFP4_BLK ->
// MXFP4_OCP converted) on demand into the pooled cache slots; host_arena is not allocated in this mode.
#pragma once

#include "gguf/gguf.hpp"

#include <cstdint>
#include <cstring>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::nemochonk {

// One MoE layer's view of the disk pool: which GGUF tensors hold its experts and how a cached blob is laid out
// (same offsets the in-RAM host_arena used: w1_packed | w1_scale | w2_packed | w2_scale).
struct DiskExpertSource {
    const NcGgufDir* src = nullptr;
    std::string up_name, down_name;
    size_t raw_w1 = 0, raw_w2 = 0;        // GGUF bytes per expert (up / down)
    size_t w1_packed = 0, w1_scale = 0;
    size_t w2_packed = 0, w2_scale = 0;
    size_t expert_bytes = 0;              // total blob bytes (ExpertBytes::total())
    int64_t inter = 0, latent = 0;        // expert_hidden_dim, expert_latent_dim
    bool is_kquant = false;               // raw K-quant bytes (no conversion; w1/w2 padded to w1_packed/w2_packed)
    int num_experts = 0;
};

class DiskExpertPool {
public:
    // slot_bytes: one expert blob; max_slots: number of experts per layer (E) — the pool never keeps fewer slots
    // than one whole layer, so every pointer handed out for a layer stays valid for the layer's dispatch.
    DiskExpertPool(size_t cache_bytes, size_t slot_bytes, int max_slots)
        : slot_bytes_(slot_bytes) {
        size_t n = slot_bytes ? cache_bytes / slot_bytes : 0;
        const size_t min_layer = (size_t)(max_slots > 0 ? max_slots : 1);
        if (n < min_layer) n = min_layer;
        if (n > 8192) n = 8192;
        n_slots_ = n;
        slots_.reserve(n);
        for (size_t i = 0; i < n; ++i) slots_.emplace_back(slot_bytes, 0);
        slot_use_.assign(n, 0);
        slot_key_.assign(n, UINT64_MAX);
    }

    size_t slot_bytes() const { return slot_bytes_; }
    size_t slots() const { return n_slots_; }
    size_t cache_bytes() const { return n_slots_ * slot_bytes_; }

    size_t hits() const { return hits_; }
    size_t misses() const { return misses_; }
    size_t bytes_read() const { return bytes_read_; }

    // Pointer to the cached blob for (tag, e); a miss reads the GGUF slices and converts MXFP4_BLK -> OCP into
    // the least-recently-used slot. Throws std::runtime_error on I/O or geometry errors.
    const uint8_t* ensure(const DiskExpertSource& s, int tag, int e) {
        if (!s.src || s.expert_bytes == 0 || e < 0 || e >= s.num_experts) {
            throw std::runtime_error("disk experts: invalid expert request");
        }
        if (s.expert_bytes > slot_bytes_) {
            throw std::runtime_error("disk experts: expert blob exceeds the pool slot");
        }
        const uint64_t key = (uint64_t(uint32_t(tag)) << 32) | uint32_t(e);
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(key);
        if (it != map_.end()) {
            slot_use_[it->second] = ++clock_;
            ++hits_;
            return slots_[it->second].data();
        }
        ++misses_;
        size_t sl = 0;
        for (size_t i = 0; i < n_slots_; ++i) {
            if (slot_key_[i] == UINT64_MAX) { sl = i; break; }
            if (slot_use_[i] < slot_use_[sl]) sl = i;
        }
        if (slot_key_[sl] != UINT64_MAX) {
            auto old = map_.find(slot_key_[sl]);
            if (old != map_.end()) map_.erase(old);
        }
        uint8_t* dst = slots_[sl].data();
        std::string err;
        if (s.is_kquant) {
            if (!s.src->read_slice(s.up_name, (uint64_t)e * s.raw_w1, dst, s.raw_w1, err) ||
                !s.src->read_slice(s.down_name, (uint64_t)e * s.raw_w2, dst + s.w1_packed, s.raw_w2, err)) {
                throw std::runtime_error("disk experts: " + err);
            }
        } else {
            if (scratch_.size() < s.raw_w1 + s.raw_w2) scratch_.resize(s.raw_w1 + s.raw_w2);
            uint8_t* r1 = scratch_.data();
            uint8_t* r2 = r1 + s.raw_w1;
            if (!s.src->read_slice(s.up_name, (uint64_t)e * s.raw_w1, r1, s.raw_w1, err) ||
                !s.src->read_slice(s.down_name, (uint64_t)e * s.raw_w2, r2, s.raw_w2, err)) {
                throw std::runtime_error("disk experts: " + err);
            }
            nc_dq::convert_mxfp4_blk_to_ocp(r1, dst, dst + s.w1_packed, s.inter, s.latent);
            nc_dq::convert_mxfp4_blk_to_ocp(r2,
                                            dst + s.w1_packed + s.w1_scale,
                                            dst + s.w1_packed + s.w1_scale + s.w2_packed,
                                            s.latent, s.inter);
        }
        bytes_read_ += s.raw_w1 + s.raw_w2;
        slot_key_[sl] = key;
        slot_use_[sl] = ++clock_;
        map_[key] = sl;
        return dst;
    }

private:
    size_t slot_bytes_ = 0;
    size_t n_slots_ = 0;
    std::vector<std::vector<uint8_t>> slots_;
    std::vector<uint64_t> slot_use_;
    std::vector<uint64_t> slot_key_;
    std::unordered_map<uint64_t, size_t> map_;
    std::vector<uint8_t> scratch_;
    mutable std::mutex mu_;
    uint64_t clock_ = 0;
    mutable size_t hits_ = 0, misses_ = 0, bytes_read_ = 0;
};

}  // namespace strata::nemochonk
