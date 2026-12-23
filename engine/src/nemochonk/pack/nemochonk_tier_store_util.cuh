// pack: nemochonk_tier_store_util.cuh - part 01 of the nemochonk_tier_store split. tier store utils: locked buffers, profile records, KV pool tokens
// =============================================================================
// engine/src/nemochonk/nemochonk_tier_store.cu
//
// Adaptive Multi-Tier Expert Residency Store, Elastic 2 MiB VMM Pool,
// 1M-Token Pinned Host KV Ring, K=2 Router Lookahead + Non-Evicting Scratch,
// Peer GPU Duplicate Fallback, Page-Locked Parked Conversation Cache, and
// Atomic "STPROF31" Learned Profile Persistence for `strata-nemochonk`.
//
// Clean C++20 implementation compiling identically under g++ -x c++ -std=c++20,
// nvcc, and hipcc.
// =============================================================================

#include "strata/nemochonk/nemochonk_tier_store.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <numeric>
#include <utility>

#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace strata::nemochonk {

namespace {

constexpr uintptr_t kSyntheticVramVirtualBase    = 0x10000000000ULL;
constexpr uintptr_t kSyntheticScratchVirtualBase = 0x20000000000ULL;
constexpr uintptr_t kSyntheticPeerVirtualBase    = 0x30000000000ULL;
constexpr uint64_t  kMaxSimulatedBackingBytes    = 128ull << 20;

void* alloc_page_locked_buffer(size_t bytes, size_t& out_alloc_sz, bool& out_locked) noexcept {
    out_alloc_sz = 0u;
    out_locked = false;
    if (bytes == 0u) return nullptr;

    const size_t aligned = static_cast<size_t>(align_up_u64(bytes, 4096ull));
#if defined(_WIN32)
    void* ptr = ::VirtualAlloc(nullptr, aligned, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    if (!ptr) return nullptr;
    out_alloc_sz = aligned;
    out_locked = (::VirtualLock(ptr, aligned) != FALSE);
    return ptr;
#else
    void* ptr = ::mmap(nullptr, aligned, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ptr == MAP_FAILED) {
        return nullptr;
    }
    out_alloc_sz = aligned;
    out_locked = (::mlock(ptr, aligned) == 0);
    return ptr;
#endif
}

void free_page_locked_buffer(void* ptr, size_t alloc_sz, bool locked) noexcept {
    if (!ptr || alloc_sz == 0u) return;
#if defined(_WIN32)
    if (locked) {
        (void) ::VirtualUnlock(ptr, alloc_sz);
    }
    (void) ::VirtualFree(ptr, 0u, MEM_RELEASE);
#else
    if (locked) {
        (void) ::munlock(ptr, alloc_sz);
    }
    (void) ::munmap(ptr, alloc_sz);
#endif
}

bool read_learned_profile_records(
    const std::string&                     path,
    uint32_t                               expected_layers,
    uint32_t                               expected_experts,
    std::vector<LearnedProfileRecordV31>&  out_records,
    LearnedProfileHeaderV31&               out_header,
    std::string&                           err) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs.is_open()) {
        err = "cannot open learned profile: " + path;
        return false;
    }

    LearnedProfileHeaderV31 hdr{};
    ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (!ifs || ifs.gcount() != static_cast<std::streamsize>(sizeof(hdr))) {
        err = "truncated learned profile header: " + path;
        return false;
    }
    if (std::memcmp(hdr.magic, kLearnedProfileMagic, sizeof(kLearnedProfileMagic)) != 0) {
        err = "invalid learned profile magic (expected STPROF31): " + path;
        return false;
    }
    if (hdr.version != kLearnedProfileVersion) {
        err = "unsupported learned profile version: " + std::to_string(hdr.version);
        return false;
    }
    if (expected_layers > 0u && hdr.n_moe_layers != expected_layers) {
        err = "learned profile n_moe_layers mismatch";
        return false;
    }
    if (expected_experts > 0u && hdr.n_experts != expected_experts) {
        err = "learned profile n_experts mismatch";
        return false;
    }

    const uint64_t expected_total = static_cast<uint64_t>(hdr.n_moe_layers) * hdr.n_experts;
    if (hdr.num_records != expected_total || hdr.num_records == 0ull) {
        err = "invalid learned profile record count";
        return false;
    }

    out_records.resize(static_cast<size_t>(hdr.num_records));
    const std::streamsize payload_bytes =
        static_cast<std::streamsize>(hdr.num_records * sizeof(LearnedProfileRecordV31));
    ifs.read(reinterpret_cast<char*>(out_records.data()), payload_bytes);
    if (!ifs || ifs.gcount() != payload_bytes) {
        err = "truncated learned profile payload: " + path;
        out_records.clear();
        return false;
    }

    for (const auto& rec : out_records) {
        if (rec.moe_slot >= hdr.n_moe_layers || rec.expert_id >= hdr.n_experts) {
            err = "out-of-bounds expert index in learned profile";
            out_records.clear();
            return false;
        }
    }

    out_header = hdr;
    return true;
}

std::string sanitize_conv_id_for_filename(std::string_view conv_id) {
    uint64_t fnv = 14695981039346656037ull;
    for (unsigned char ch : conv_id) {
        fnv ^= ch;
        fnv *= 1099511628211ull;
    }
    char buf[32];
    std::snprintf(buf, sizeof(buf), "conv_%016llx", static_cast<unsigned long long>(fnv));
    return std::string(buf);
}

} // namespace

uint64_t resolve_kv_pool_tokens(std::string_view flag, uint64_t max_context) noexcept {
    if (flag.empty()) return 0ull;
    std::string lower;
    lower.reserve(flag.size());
    for (char ch : flag) {
        lower.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(ch))));
    }
    if (lower == "off" || lower == "0" || lower == "false" || lower == "no") {
        return 0ull;
    }
    if (lower == "full") {
        return max_context;
    }
    if (lower == "on" || lower == "true" || lower == "yes") {
        return std::min<uint64_t>(max_context, 32768ull);
    }
    char* end_ptr = nullptr;
    const unsigned long long parsed = std::strtoull(lower.c_str(), &end_ptr, 10);
    if (end_ptr == lower.c_str() || *end_ptr != '\0') return 0ull;
    return std::min<uint64_t>(static_cast<uint64_t>(parsed), max_context);
}

bool is_dynamic_tier_pool_enabled(const TierStoreOptions& opts) noexcept {
    if (is_uma_target(opts.target_arch)) {
        return false;
    }
    if (opts.tier_pool_mode == 1) return true;
    if (opts.tier_pool_mode == 0) return false;
    // -1 auto: 100% dynamic slot pool when discrete VRAM <= 32.5 GiB
    return opts.vram_budget_bytes > 0ull && opts.vram_budget_bytes <= kTierPoolAutoMaxDiscreteVramBytes;
}

AdaptiveExpertTierStore::~AdaptiveExpertTierStore() {
    reset();
}

void AdaptiveExpertTierStore::set_hooks(const TierDeviceHooks& hooks) noexcept {
    std::lock_guard<std::mutex> lk(tier_mu_);
    hooks_ = hooks;
}

void AdaptiveExpertTierStore::set_layer_weights(const std::vector<float>& weights) {
    std::lock_guard<std::mutex> lk(tier_mu_);
    opts_.layer_weights = weights;
    for (uint32_t l = 0; l < n_moe_layers_; ++l) {
        layer_weights_[l] = (l < weights.size() && std::isfinite(weights[l]) && weights[l] > 0.0f)
            ? weights[l] : 1.0f;
    }
}

void AdaptiveExpertTierStore::release_vram_backing_locked() noexcept {
    if (vram_va_from_hook_ && vram_virtual_base_ != 0u) {
        if (hooks_.vmm_unmap_granule) {
            for (uint64_t g = 0; g < mapped_vmm_granules_; ++g) {
                (void) hooks_.vmm_unmap_granule(
                    hooks_.user_ctx, vram_virtual_base_, g * kVmmGranuleBytes, kVmmGranuleBytes);
            }
        }
        if (hooks_.vmm_release) {
            hooks_.vmm_release(hooks_.user_ctx, vram_virtual_base_, vram_virtual_span_bytes_);
        }
    }
    vram_virtual_base_ = 0u;
    vram_va_from_hook_ = false;
    vram_virtual_span_bytes_ = 0ull;
    total_vmm_granules_ = 0ull;
    mapped_vmm_granules_ = 0ull;
    live_main_slots_ = 0u;
    vram_slots_.clear();
    sim_vram_backing_.clear();

    scratch_virtual_base_ = 0u;
    scratch_slots_.clear();
    sim_scratch_backing_.clear();
    lookahead_inflight_bytes_ = 0ull;

    peer_virtual_base_ = 0u;
    peer_slots_.clear();
    sim_peer_backing_.clear();
}

void AdaptiveExpertTierStore::free_parked_entry_resources(ParkedConversationEntry& entry) noexcept {
    if (entry.in_ram && entry.locked_buf != nullptr) {
        free_page_locked_buffer(entry.locked_buf, entry.locked_alloc_sz, entry.page_locked);
        entry.locked_buf = nullptr;
        entry.locked_alloc_sz = 0u;
        entry.page_locked = false;
        entry.in_ram = false;
    }
    if (entry.spilled_to_disk && !entry.disk_spill_path.empty()) {
        std::error_code ec;
        std::filesystem::remove(entry.disk_spill_path, ec);
        entry.disk_spill_path.clear();
        entry.spilled_to_disk = false;
    }
}

void AdaptiveExpertTierStore::reset() {
    {
        std::lock_guard<std::mutex> lk(tier_mu_);
        release_vram_backing_locked();
        initialized_ = false;
        section4_host_base_ = nullptr;
        n_moe_layers_ = 0u;
        n_experts_ = 0u;
        layer_weights_.clear();
        experts_.clear();
        last_selected_per_layer_.clear();
        uma_mode_ = false;
        dynamic_pool_active_ = false;
        vram_reserve_bytes_ = 0ull;
        kv_bytes_per_token_ = 0ull;
        kv_vram_floor_bytes_ = 0ull;
        kv_elastic_borrowed_bytes_ = 0ull;
        host_kv_ring_cap_bytes_ = 0ull;
        host_kv_ring_cap_tokens_ = 0ull;
        host_kv_ring_used_tokens_ = 0ull;
        prefill_roof_bytes_ = 0ull;
        prefill_workspace_bytes_ = 0ull;
        odirect_ring_cursor_ = 0u;
        scratch_lru_counter_ = 0ull;
        total_tokens_processed_ = 0ull;
        total_promotions_queued_ = 0ull;
        total_lookahead_shields_ = 0ull;
        total_lookahead_stages_ = 0ull;
    }
    {
        std::lock_guard<std::mutex> clk(conv_mu_);
        for (auto& kv : parked_convs_) {
            free_parked_entry_resources(kv.second);
        }
        parked_convs_.clear();
        conv_ram_used_bytes_ = 0ull;
        conv_disk_used_bytes_ = 0ull;
        conv_lru_counter_ = 0ull;
    }
}

bool AdaptiveExpertTierStore::init(
    const ModelConfig&                       model_cfg,
    const TierStoreOptions&                  opts,
    const std::vector<StrataExpertEntryV11>& expert_entries,
    const std::vector<StrpProfileRecord>&    strp_records,
    const uint8_t*                           section4_host_base,
    std::string&                             err) {
    return init(model_cfg, opts, expert_entries, strp_records, section4_host_base, "", err);
}

bool AdaptiveExpertTierStore::init(
    const ModelConfig&                       model_cfg,
    const TierStoreOptions&                  opts,
    const std::vector<StrataExpertEntryV11>& expert_entries,
    const std::vector<StrpProfileRecord>&    strp_records,
    const uint8_t*                           section4_host_base,
    const std::string&                       learned_profile_path,
    std::string&                             err) {
    reset();

    std::lock_guard<std::mutex> lk(tier_mu_);
    err.clear();

    if (model_cfg.n_moe_layers == 0u || model_cfg.n_experts == 0u) {
        err = "ModelConfig must specify non-zero n_moe_layers and n_experts";
        return false;
    }
    if (expert_entries.empty()) {
        err = "expert_entries cannot be empty";
        return false;
    }

    model_cfg_ = model_cfg;
    opts_ = opts;
    section4_host_base_ = section4_host_base;
    n_moe_layers_ = model_cfg.n_moe_layers;
    n_experts_ = model_cfg.n_experts;

    const size_t total_experts = static_cast<size_t>(n_moe_layers_) * n_experts_;
    experts_.assign(total_experts, ExpertState{});
    last_selected_per_layer_.assign(n_moe_layers_, 0u);
    layer_weights_.assign(n_moe_layers_, 1.0f);
    for (uint32_t l = 0; l < n_moe_layers_; ++l) {
        if (l < opts_.layer_weights.size() &&
            std::isfinite(opts_.layer_weights[l]) &&
            opts_.layer_weights[l] > 0.0f) {
            layer_weights_[l] = opts_.layer_weights[l];
        }
    }

    for (uint32_t l = 0; l < n_moe_layers_; ++l) {
        for (uint32_t e = 0; e < n_experts_; ++e) {
            auto& st = experts_[static_cast<size_t>(l) * n_experts_ + e];
            st.moe_slot = l;
            st.expert_id = e;
        }
    }

    // Build Megatron physical layer ID (`lid`) -> `ShortcutMoE` ffn_slot map
    uint16_t max_lid = 0u;
    for (const auto& blk : model_cfg.blocks) {
        if (blk.lid > max_lid) max_lid = blk.lid;
    }
    std::vector<int32_t> lid_to_moe(static_cast<size_t>(max_lid) + 1u, -1);
    for (const auto& blk : model_cfg.blocks) {
        if (blk.ffn == FfnKind::ShortcutMoE && blk.ffn_slot >= 0) {
            lid_to_moe[blk.lid] = blk.ffn_slot;
        }
    }

    std::vector<uint8_t> populated(total_experts, 0u);
    uint32_t max_slab_bytes = 0u;
    for (size_t idx = 0; idx < expert_entries.size(); ++idx) {
        const auto& ent = expert_entries[idx];
        uint32_t moe_slot = 0u;
        bool slot_valid = false;
        if (ent.aux0 < lid_to_moe.size() && lid_to_moe[ent.aux0] >= 0) {
            moe_slot = static_cast<uint32_t>(lid_to_moe[ent.aux0]);
            slot_valid = (moe_slot < n_moe_layers_);
        } else if (ent.aux0 < n_moe_layers_) {
            moe_slot = ent.aux0;
            slot_valid = true;
        } else if (expert_entries.size() == total_experts) {
            moe_slot = static_cast<uint32_t>(idx / n_experts_);
            slot_valid = (moe_slot < n_moe_layers_);
        }
        if (!slot_valid || ent.expert_id >= n_experts_) {
            err = "expert_entry index out of model MoE topology bounds";
            return false;
        }
        const size_t gidx = static_cast<size_t>(moe_slot) * n_experts_ + ent.expert_id;
        auto& st = experts_[gidx];
        st.moe_slot = moe_slot;
        st.expert_id = ent.expert_id;
        st.body_offset = ent.body_offset;
        st.body_bytes = ent.body_bytes;
        const float p = ent.empirical_p_hit();
        st.strp_prior = (std::isfinite(p) && p > 0.0f) ? p : 0.0f;
        st.host_ptr = section4_host_base_ ? (section4_host_base_ + ent.body_offset) : nullptr;
        populated[gidx] = 1u;
        if (ent.body_bytes > max_slab_bytes) {
            max_slab_bytes = ent.body_bytes;
        }
    }

    // Apply Section-2 STRP profile records (takes precedence over raw entry aux1 when present)
    for (const auto& rec : strp_records) {
        if (rec.moe_slot >= n_moe_layers_ || rec.expert_id >= n_experts_) continue;
        const size_t gidx = static_cast<size_t>(rec.moe_slot) * n_experts_ + rec.expert_id;
        if (std::isfinite(rec.p_hit) && rec.p_hit >= 0.0f) {
            experts_[gidx].strp_prior = rec.p_hit;
        }
        if (experts_[gidx].body_bytes == 0u && rec.slab_bytes > 0u) {
            experts_[gidx].body_bytes = rec.slab_bytes;
            if (rec.slab_bytes > max_slab_bytes) max_slab_bytes = rec.slab_bytes;
        }
    }

    // Optionally apply persisted learned profile ("STPROF31")
    bool has_learned_profile = false;
    std::vector<LearnedProfileRecordV31> learned_recs;
    LearnedProfileHeaderV31 learned_hdr{};
    if (!learned_profile_path.empty()) {
        std::error_code ec;
        if (std::filesystem::exists(learned_profile_path, ec)) {
            if (!read_learned_profile_records(
                    learned_profile_path, n_moe_layers_, n_experts_, learned_recs, learned_hdr, err)) {
                return false;
            }
            has_learned_profile = true;
            total_tokens_processed_ = learned_hdr.total_tokens_seen;
            for (const auto& rec : learned_recs) {
                const size_t gidx = static_cast<size_t>(rec.moe_slot) * n_experts_ + rec.expert_id;
                experts_[gidx].learned_rank = rec.rank_index;
                experts_[gidx].decayed_heat = std::isfinite(rec.decayed_heat) ? rec.decayed_heat : 0.0f;
                if (std::isfinite(rec.strp_prior) && rec.strp_prior >= 0.0f) {
                    experts_[gidx].strp_prior = rec.strp_prior;
                }
            }
        }
    }

    // Configure spill directory for parked conversations
    if (!opts_.conversation_spill_dir.empty()) {
        spill_dir_path_ = opts_.conversation_spill_dir;
    } else {
        std::error_code ec;
        std::filesystem::path tmp = std::filesystem::temp_directory_path(ec);
        if (ec || tmp.empty()) tmp = std::filesystem::path("/tmp");
        spill_dir_path_ = (tmp / "strata_nemochonk_spill").string();
    }

    // Hardware & KV budgeting
    uma_mode_ = is_uma_target(opts_.target_arch);
    dynamic_pool_active_ = is_dynamic_tier_pool_enabled(opts_);
    vram_reserve_bytes_ = compute_vram_reserve_bytes(opts_.target_arch, opts_.is_windows_wddm);

    const uint32_t dsa_layers = std::max<uint32_t>(1u, model_cfg_.n_dsa_layers);
    kv_bytes_per_token_ = static_cast<uint64_t>(dsa_layers) *
        dsa_layer_bytes_per_token(opts_.kv_format, model_cfg_.dsa_head_dim, model_cfg_.dsa_idx_dim);

    const uint64_t total_kv_floor_bytes = opts_.kv_floor_tokens * kv_bytes_per_token_;
    host_kv_ring_cap_bytes_ = opts_.kv_host_ring_bytes;
    host_kv_ring_cap_tokens_ = (kv_bytes_per_token_ > 0ull)
        ? (host_kv_ring_cap_bytes_ / kv_bytes_per_token_) : 0ull;

    if (host_kv_ring_cap_bytes_ > 0ull) {
        kv_vram_floor_bytes_ = (total_kv_floor_bytes > host_kv_ring_cap_bytes_)
            ? (total_kv_floor_bytes - host_kv_ring_cap_bytes_) : 0ull;
    } else {
        kv_vram_floor_bytes_ = total_kv_floor_bytes;
    }

    // Non-borrowing prefill workspace bounded strictly <= 45% host pinned roof
    const uint64_t pinned_total = opts_.host_pinned_total_bytes > 0ull
        ? opts_.host_pinned_total_bytes : opts_.ram_budget_bytes;
    prefill_roof_bytes_ = (pinned_total * kPrefillHostPinnedRoofPct) / 100ull;
    if (opts_.non_borrowing_prefill && prefill_roof_bytes_ > 0ull) {
        const uint64_t desired_ws = std::max<uint64_t>(
            kPageAlignBytes, static_cast<uint64_t>(std::max<uint32_t>(max_slab_bytes, kPageAlignBytes)) * 4ull);
        prefill_workspace_bytes_ = std::min(prefill_roof_bytes_, desired_ws);
    } else {
        prefill_workspace_bytes_ = 0ull;
    }

    // Build priority ordering across all experts
    std::vector<uint32_t> sorted_indices;
    sorted_indices.reserve(total_experts);
    for (size_t i = 0; i < total_experts; ++i) {
        if (populated[i]) {
            sorted_indices.push_back(static_cast<uint32_t>(i));
        }
    }

    if (has_learned_profile) {
        std::sort(sorted_indices.begin(), sorted_indices.end(), [&](uint32_t a, uint32_t b) {
            const auto& ea = experts_[a];
            const auto& eb = experts_[b];
            if (ea.learned_rank != eb.learned_rank) return ea.learned_rank < eb.learned_rank;
            if (ea.decayed_heat != eb.decayed_heat) return ea.decayed_heat > eb.decayed_heat;
            if (ea.strp_prior != eb.strp_prior) return ea.strp_prior > eb.strp_prior;
            return a < b;
        });
    } else {
        std::sort(sorted_indices.begin(), sorted_indices.end(), [&](uint32_t a, uint32_t b) {
            const auto& ea = experts_[a];
            const auto& eb = experts_[b];
            if (ea.strp_prior != eb.strp_prior) return ea.strp_prior > eb.strp_prior;
            return a < b;
        });
    }

    if (uma_mode_) {
        // Unified Memory Architecture (Strix Halo gfx1151, DGX Spark sm_121, Apple Metal, Xe3 UMA):
        // Map 100% of slabs directly as UmaZeroCopy with zero duplication.
        for (uint32_t gidx : sorted_indices) {
            auto& st = experts_[gidx];
            st.uma_slot = static_cast<int32_t>(gidx);
            st.vram_slot = -1;
            st.peer_slot = -1;
            st.in_ram = true;
            st.on_ssd = false;
            if (!has_learned_profile) {
                st.decayed_heat = 1.0f + 0.5f * std::clamp(st.strp_prior, 0.0f, 1.0f);
            }
        }
        initialized_ = true;
        return true;
    }

    if (!rebalance_from_ranks_locked(sorted_indices, err)) {
        return false;
    }

    if (!has_learned_profile) {
        for (uint32_t gidx : sorted_indices) {
            auto& st = experts_[gidx];
            if (st.vram_slot >= 0) {
                st.decayed_heat = 1.0f + 0.5f * std::clamp(st.strp_prior, 0.0f, 1.0f);
            }
        }
    }

    initialized_ = true;
    return true;
}

bool AdaptiveExpertTierStore::rebalance_from_ranks_locked(
    const std::vector<uint32_t>& sorted_global_indices, std::string& err) {
    release_vram_backing_locked();

    for (auto& st : experts_) {
        st.uma_slot = -1;
        st.vram_slot = -1;
        st.scratch_slot = -1;
        st.peer_slot = -1;
        st.in_ram = false;
        st.on_ssd = false;
    }

    // 1. Compute expert VRAM budget on GPU0 after optional hardware reserve & KV floor
    uint64_t avail_vram = opts_.vram_budget_bytes;
    if (opts_.vram_budget_is_total_device_vram) {
        avail_vram = (avail_vram > vram_reserve_bytes_) ? (avail_vram - vram_reserve_bytes_) : 0ull;
    }
    avail_vram = (avail_vram > kv_vram_floor_bytes_) ? (avail_vram - kv_vram_floor_bytes_) : 0ull;

    // 2. Pack hottest experts into GPU0 VRAM slots (hottest at low index, coldest at tail)
    uint64_t vram_used = 0ull;
    uint32_t max_slot_stride = kTensorAlignBytes;
    for (uint32_t gidx : sorted_global_indices) {
        const auto& st = experts_[gidx];
        const uint32_t stride = static_cast<uint32_t>(
            align_up_u64(std::max<uint32_t>(st.body_bytes, kTensorAlignBytes), kTensorAlignBytes));
        if (stride > max_slot_stride) max_slot_stride = stride;
        if (vram_used + stride <= avail_vram) {
            VramSlotState slot{};
            slot.capacity_bytes = stride;
            slot.byte_offset = vram_used;
            slot.byte_end = vram_used + stride;
            slot.resident_global_idx = static_cast<int32_t>(gidx);
            slot.mapped = true;
            const int32_t sidx = static_cast<int32_t>(vram_slots_.size());
            vram_slots_.push_back(slot);
            experts_[gidx].vram_slot = sidx;
            vram_used += stride;
        }
    }

