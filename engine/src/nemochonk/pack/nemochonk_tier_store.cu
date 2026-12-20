// pack: nemochonk_tier_store.cu
#include "nemochonk_tier_store_part01.cuh"
#include "nemochonk_tier_store_part02.cuh"
#include "nemochonk_tier_store_part03.cuh"
bool AdaptiveExpertTierStore::restore_conversation(
    const std::string& conv_id,
    void*              out_kv_data,
    size_t             max_bytes,
    size_t&            out_bytes,
    bool               erase_on_restore) {
    out_bytes = 0u;
    std::lock_guard<std::mutex> clk(conv_mu_);
    auto it = parked_convs_.find(conv_id);
    if (it == parked_convs_.end()) return false;

    auto& entry = it->second;
    if (entry.byte_size > max_bytes) return false;
    if (entry.byte_size > 0u && out_kv_data == nullptr) return false;

    if (entry.in_ram) {
        if (entry.byte_size > 0u) {
            std::memcpy(out_kv_data, entry.locked_buf, static_cast<size_t>(entry.byte_size));
        }
    } else if (entry.spilled_to_disk) {
        std::ifstream ifs(entry.disk_spill_path, std::ios::binary);
        if (!ifs.is_open()) return false;
        if (entry.byte_size > 0u) {
            ifs.read(static_cast<char*>(out_kv_data), static_cast<std::streamsize>(entry.byte_size));
            if (!ifs || ifs.gcount() != static_cast<std::streamsize>(entry.byte_size)) {
                return false;
            }
        }
    } else {
        return false;
    }

    out_bytes = static_cast<size_t>(entry.byte_size);
    entry.lru_seq = ++conv_lru_counter_;

    if (erase_on_restore && !entry.in_flight) {
        if (entry.in_ram) {
            conv_ram_used_bytes_ = (conv_ram_used_bytes_ > entry.byte_size)
                ? (conv_ram_used_bytes_ - entry.byte_size) : 0ull;
        }
        if (entry.spilled_to_disk) {
            conv_disk_used_bytes_ = (conv_disk_used_bytes_ > entry.byte_size)
                ? (conv_disk_used_bytes_ - entry.byte_size) : 0ull;
        }
        free_parked_entry_resources(entry);
        parked_convs_.erase(it);
    }
    return true;
}

bool AdaptiveExpertTierStore::restore_conversation(
    const std::string&    conv_id,
    std::vector<uint8_t>& out_kv_data,
    bool                  erase_on_restore) {
    size_t sz = 0u;
    {
        std::lock_guard<std::mutex> clk(conv_mu_);
        auto it = parked_convs_.find(conv_id);
        if (it == parked_convs_.end()) return false;
        sz = static_cast<size_t>(it->second.byte_size);
    }
    out_kv_data.resize(sz);
    size_t actual = 0u;
    if (!restore_conversation(conv_id, out_kv_data.data(), sz, actual, erase_on_restore)) {
        out_kv_data.clear();
        return false;
    }
    out_kv_data.resize(actual);
    return true;
}

bool AdaptiveExpertTierStore::mark_conversation_in_flight(const std::string& conv_id, bool in_flight) {
    std::lock_guard<std::mutex> clk(conv_mu_);
    auto it = parked_convs_.find(conv_id);
    if (it == parked_convs_.end()) return false;
    it->second.in_flight = in_flight;
    return true;
}

ClearConversationCacheResult AdaptiveExpertTierStore::clear_conversation_cache() {
    ClearConversationCacheResult res{};
    std::lock_guard<std::mutex> clk(conv_mu_);
    for (auto it = parked_convs_.begin(); it != parked_convs_.end(); ) {
        if (it->second.in_flight) {
            ++res.skipped_in_flight;
            ++it;
            continue;
        }
        if (it->second.in_ram) {
            res.freed_ram_bytes += it->second.byte_size;
            conv_ram_used_bytes_ = (conv_ram_used_bytes_ > it->second.byte_size)
                ? (conv_ram_used_bytes_ - it->second.byte_size) : 0ull;
        }
        if (it->second.spilled_to_disk) {
            res.freed_disk_bytes += it->second.byte_size;
            conv_disk_used_bytes_ = (conv_disk_used_bytes_ > it->second.byte_size)
                ? (conv_disk_used_bytes_ - it->second.byte_size) : 0ull;
        }
        free_parked_entry_resources(it->second);
        it = parked_convs_.erase(it);
        ++res.cleared_entries;
    }
    return res;
}

bool AdaptiveExpertTierStore::save_learned_profile(const std::string& path, std::string& err) const {
    err.clear();
    if (path.empty()) {
        err = "empty profile output path";
        return false;
    }

    std::vector<LearnedProfileRecordV31> records;
    LearnedProfileHeaderV31 hdr{};
    {
        std::lock_guard<std::mutex> lk(tier_mu_);
        if (!initialized_) {
            err = "tier store is not initialized";
            return false;
        }

        std::memcpy(hdr.magic, kLearnedProfileMagic, sizeof(kLearnedProfileMagic));
        hdr.version = kLearnedProfileVersion;
        hdr.n_moe_layers = n_moe_layers_;
        hdr.n_experts = n_experts_;
        hdr.num_records = static_cast<uint64_t>(experts_.size());
        hdr.total_tokens_seen = total_tokens_processed_;

        records.reserve(experts_.size());
        uint64_t res_count = 0ull;
        for (const auto& st : experts_) {
            const ExpertLocationKind loc = resolve_effective_location_locked(st);
            const bool is_res = (loc == ExpertLocationKind::VramResident || loc == ExpertLocationKind::UmaZeroCopy);
            if (is_res) ++res_count;
            LearnedProfileRecordV31 rec{};
            rec.moe_slot = static_cast<uint16_t>(st.moe_slot);
            rec.expert_id = static_cast<uint16_t>(st.expert_id);
            rec.resident = is_res ? 1u : 0u;
            rec.decayed_heat = st.decayed_heat;
            rec.strp_prior = st.strp_prior;
            records.push_back(rec);
        }
        hdr.resident_count = res_count;

        // Sort strictly by: resident > decayed_heat > strp_prior > (moe_slot, expert_id)
        std::sort(records.begin(), records.end(), [](const auto& a, const auto& b) {
            if (a.resident != b.resident) return a.resident > b.resident;
            if (a.decayed_heat != b.decayed_heat) return a.decayed_heat > b.decayed_heat;
            if (a.strp_prior != b.strp_prior) return a.strp_prior > b.strp_prior;
            if (a.moe_slot != b.moe_slot) return a.moe_slot < b.moe_slot;
            return a.expert_id < b.expert_id;
        });

        for (size_t i = 0; i < records.size(); ++i) {
            records[i].rank_index = static_cast<uint32_t>(i);
        }
    }

    const std::filesystem::path dst_path(path);
    std::error_code ec;
    if (dst_path.has_parent_path()) {
        std::filesystem::create_directories(dst_path.parent_path(), ec);
    }

    const std::filesystem::path tmp_path(path + ".tmp");
    {
        std::ofstream ofs(tmp_path, std::ios::binary | std::ios::trunc);
        if (!ofs.is_open()) {
            err = "failed to open temp profile path: " + tmp_path.string();
            return false;
        }
        ofs.write(reinterpret_cast<const char*>(&hdr), sizeof(hdr));
        if (!records.empty()) {
            ofs.write(reinterpret_cast<const char*>(records.data()),
                      static_cast<std::streamsize>(records.size() * sizeof(LearnedProfileRecordV31)));
        }
        ofs.flush();
        if (!ofs.good()) {
            ofs.close();
            std::filesystem::remove(tmp_path, ec);
            err = "failed writing temp profile path: " + tmp_path.string();
            return false;
        }
    }

    std::filesystem::rename(tmp_path, dst_path, ec);
    if (ec) {
        std::filesystem::remove(tmp_path, ec);
        err = "atomic rename failed for profile: " + ec.message();
        return false;
    }
    return true;
}

bool AdaptiveExpertTierStore::load_learned_profile(
    const std::string& path, std::string& err, bool rebalance_resident_tiers) {
    err.clear();
    std::lock_guard<std::mutex> lk(tier_mu_);
    if (!initialized_) {
        err = "tier store must be initialized before load_learned_profile";
        return false;
    }

    std::vector<LearnedProfileRecordV31> recs;
    LearnedProfileHeaderV31 hdr{};
    if (!read_learned_profile_records(path, n_moe_layers_, n_experts_, recs, hdr, err)) {
        return false;
    }

    total_tokens_processed_ = hdr.total_tokens_seen;
    for (const auto& rec : recs) {
        const size_t gidx = static_cast<size_t>(rec.moe_slot) * n_experts_ + rec.expert_id;
        experts_[gidx].learned_rank = rec.rank_index;
        experts_[gidx].decayed_heat = std::isfinite(rec.decayed_heat) ? rec.decayed_heat : 0.0f;
        if (std::isfinite(rec.strp_prior) && rec.strp_prior >= 0.0f) {
            experts_[gidx].strp_prior = rec.strp_prior;
        }
    }

    if (rebalance_resident_tiers && !uma_mode_) {
        std::vector<uint32_t> sorted_indices(experts_.size());
        std::iota(sorted_indices.begin(), sorted_indices.end(), 0u);
        std::sort(sorted_indices.begin(), sorted_indices.end(), [&](uint32_t a, uint32_t b) {
            const auto& ea = experts_[a];
            const auto& eb = experts_[b];
            if (ea.learned_rank != eb.learned_rank) return ea.learned_rank < eb.learned_rank;
            if (ea.decayed_heat != eb.decayed_heat) return ea.decayed_heat > eb.decayed_heat;
            if (ea.strp_prior != eb.strp_prior) return ea.strp_prior > eb.strp_prior;
            return a < b;
        });
        if (!rebalance_from_ranks_locked(sorted_indices, err)) {
            return false;
        }
    }
    return true;
}

ExpertLocationKind AdaptiveExpertTierStore::expert_location(uint32_t moe_slot, uint32_t expert_id) const noexcept {
    std::lock_guard<std::mutex> lk(tier_mu_);
    if (!initialized_ || moe_slot >= n_moe_layers_ || expert_id >= n_experts_) {
        return ExpertLocationKind::SsdODirectRing;
    }
    return resolve_effective_location_locked(experts_[static_cast<size_t>(moe_slot) * n_experts_ + expert_id]);
}

int32_t AdaptiveExpertTierStore::expert_vram_slot(uint32_t moe_slot, uint32_t expert_id) const noexcept {
    std::lock_guard<std::mutex> lk(tier_mu_);
    if (!initialized_ || moe_slot >= n_moe_layers_ || expert_id >= n_experts_) return -1;
    const auto& st = experts_[static_cast<size_t>(moe_slot) * n_experts_ + expert_id];
    if (st.vram_slot >= 0 && static_cast<size_t>(st.vram_slot) < vram_slots_.size() &&
        vram_slots_[static_cast<size_t>(st.vram_slot)].mapped) {
        return st.vram_slot;
    }
    return -1;
}

int32_t AdaptiveExpertTierStore::expert_peer_slot(uint32_t moe_slot, uint32_t expert_id) const noexcept {
    std::lock_guard<std::mutex> lk(tier_mu_);
    if (!initialized_ || moe_slot >= n_moe_layers_ || expert_id >= n_experts_) return -1;
    return experts_[static_cast<size_t>(moe_slot) * n_experts_ + expert_id].peer_slot;
}

bool AdaptiveExpertTierStore::is_slot_lookahead_shielded(int32_t vram_slot) const noexcept {
    std::lock_guard<std::mutex> lk(tier_mu_);
    if (vram_slot < 0 || static_cast<size_t>(vram_slot) >= vram_slots_.size()) return false;
    return vram_slots_[static_cast<size_t>(vram_slot)].lookahead_shielded;
}

const uint8_t* AdaptiveExpertTierStore::vram_slot_virtual_ptr(int32_t vram_slot) const noexcept {
    std::lock_guard<std::mutex> lk(tier_mu_);
    if (vram_slot < 0 || static_cast<size_t>(vram_slot) >= vram_slots_.size()) return nullptr;
    return reinterpret_cast<const uint8_t*>(
        vram_virtual_base_ + vram_slots_[static_cast<size_t>(vram_slot)].byte_offset);
}

TierStoreStats AdaptiveExpertTierStore::stats() const noexcept {
    TierStoreStats s{};
    {
        std::lock_guard<std::mutex> lk(tier_mu_);
        s.initialized = initialized_;
        s.uma_mode = uma_mode_;
        s.dynamic_tier_pool_active = dynamic_pool_active_;
        s.vram_elastic_active = opts_.vram_elastic_vmm && !uma_mode_;
        s.non_borrowing_prefill = opts_.non_borrowing_prefill;
        s.prefill_borrows_expert_slots = false;

        s.n_moe_layers = n_moe_layers_;
        s.n_experts_per_layer = n_experts_;
        s.total_experts = static_cast<uint32_t>(experts_.size());

        s.full_main_vram_slots = static_cast<uint32_t>(vram_slots_.size());
        s.live_main_vram_slots = live_main_slots_;
        s.scratch_slots_total = static_cast<uint32_t>(scratch_slots_.size());
        for (const auto& ss : scratch_slots_) {
            if (ss.staged_global_idx >= 0) ++s.scratch_slots_used;
        }
        s.peer_slots_total = static_cast<uint32_t>(peer_slots_.size());
        for (const auto& ps : peer_slots_) {
            if (ps.resident_global_idx >= 0) {
                if (ps.is_duplicate_of_gpu0) ++s.peer_duplicate_experts;
                else ++s.peer_unique_experts;
            }
        }

        for (const auto& st : experts_) {
            const ExpertLocationKind loc = resolve_effective_location_locked(st);
            switch (loc) {
                case ExpertLocationKind::UmaZeroCopy:      ++s.uma_resident_experts; break;
                case ExpertLocationKind::VramResident:     ++s.main_vram_resident_experts; break;
                case ExpertLocationKind::PeerCardResident: break;
                case ExpertLocationKind::RamPinnedInPlace: ++s.ram_resident_experts; break;
                case ExpertLocationKind::SsdODirectRing:   ++s.ssd_resident_experts; break;
                case ExpertLocationKind::SkippedTurbo:     break;
            }
        }

        s.vram_reserve_bytes = vram_reserve_bytes_;
        s.kv_bytes_per_token = kv_bytes_per_token_;
        s.kv_vram_floor_bytes = kv_vram_floor_bytes_;
        s.kv_elastic_borrowed_bytes = kv_elastic_borrowed_bytes_;
        s.host_kv_ring_capacity_bytes = host_kv_ring_cap_bytes_;
        s.host_kv_ring_capacity_tokens = host_kv_ring_cap_tokens_;
        s.host_kv_ring_used_tokens = host_kv_ring_used_tokens_;
        s.prefill_host_pinned_roof_bytes = prefill_roof_bytes_;
        s.prefill_workspace_bytes = prefill_workspace_bytes_;
        s.mapped_vmm_granules = mapped_vmm_granules_;
        s.total_vmm_granules = total_vmm_granules_;
        s.vram_virtual_base = static_cast<uint64_t>(vram_virtual_base_);
        s.total_tokens_processed = total_tokens_processed_;
        s.total_promotions_queued = total_promotions_queued_;
        s.total_lookahead_shields = total_lookahead_shields_;
        s.total_lookahead_stages = total_lookahead_stages_;
    }
    {
        std::lock_guard<std::mutex> clk(conv_mu_);
        s.parked_conversations = parked_convs_.size();
        s.parked_ram_bytes = conv_ram_used_bytes_;
        s.parked_disk_bytes = conv_disk_used_bytes_;
    }
    return s;
}

} // namespace strata::nemochonk
