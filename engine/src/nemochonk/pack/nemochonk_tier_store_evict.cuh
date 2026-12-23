// pack: nemochonk_tier_store_evict.cuh - part 03 of the nemochonk_tier_store split. tier store eviction, lookahead, KV elastic grow/shrink, host KV ring
            copy_to_vram_slot_locked(chosen_slot, cand);

            BackgroundPromotionOp op{};
            op.moe_slot = cand.moe_slot;
            op.admit_expert_id = cand.expert_id;
            op.evict_expert_id = evicted_eid;
            op.target_slot_index = chosen_slot;
            op.src_host_ptr = cand.host_ptr;
            op.dst_device_ptr = reinterpret_cast<uint8_t*>(vram_virtual_base_ + target_vs.byte_offset);
            op.bytes = cand.body_bytes;
            op.use_scratch_slot = false;
            op.admit_heat = cand_heat;
            op.victim_heat = victim_heat;
            plan.background_promotions.push_back(op);

            ++total_promotions_queued_;
            ++swaps_done;
        }
    }

    // Clear shields targeting <= this finished layer after promotion evaluation
    clear_expired_shields_locked(moe_slot);

    return plan;
}

LookaheadK2Result AdaptiveExpertTierStore::apply_lookahead_k2(
    uint32_t        current_moe_slot,
    const float*    latent_768,
    const float*    lookahead_router_w,
    const uint16_t* coactivation_top16) {
    LookaheadK2Result res{};
    const uint32_t target_slot = current_moe_slot + opts_.lookahead_k;
    res.target_moe_slot = target_slot;

    std::lock_guard<std::mutex> lk(tier_mu_);
    if (!initialized_ || target_slot >= n_moe_layers_) {
        return res;
    }
    res.valid = true;

    // Reclaim stale inflight scratch capacity for layers already reached or passed
    for (auto& ss : scratch_slots_) {
        if (ss.staged_global_idx >= 0 && ss.target_moe_slot <= current_moe_slot) {
            if (lookahead_inflight_bytes_ >= ss.staged_bytes) {
                lookahead_inflight_bytes_ -= ss.staged_bytes;
            } else {
                lookahead_inflight_bytes_ = 0ull;
            }
            ss.staged_bytes = 0u;
        }
    }

    const size_t target_base = static_cast<size_t>(target_slot) * n_experts_;
    const uint32_t hint_rank = std::min<uint32_t>(opts_.lookahead_hint_rank, n_experts_);
    const uint32_t ldim = std::max<uint32_t>(1u, model_cfg_.latent_dim);

    std::vector<std::pair<float, uint32_t>> scored(n_experts_);
    if (latent_768 != nullptr && lookahead_router_w != nullptr) {
        float max_abs = 1e-6f;
        for (uint32_t e = 0; e < n_experts_; ++e) {
            const float* w = lookahead_router_w + static_cast<size_t>(e) * ldim;
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            uint32_t d = 0u;
            for (; d + 4u <= ldim; d += 4u) {
                s0 += w[d + 0u] * latent_768[d + 0u];
                s1 += w[d + 1u] * latent_768[d + 1u];
                s2 += w[d + 2u] * latent_768[d + 2u];
                s3 += w[d + 3u] * latent_768[d + 3u];
            }
            float acc = (s0 + s1) + (s2 + s3);
            for (; d < ldim; ++d) {
                acc += w[d] * latent_768[d];
            }
            scored[e] = {acc, e};
            const float ab = std::fabs(acc);
            if (ab > max_abs) max_abs = ab;
        }

        if (coactivation_top16 != nullptr) {
            // Find top router seed and combine with current layer's last selected expert
            uint32_t top_router_eid = 0u;
            float top_router_sc = -std::numeric_limits<float>::infinity();
            for (uint32_t e = 0; e < n_experts_; ++e) {
                if (scored[e].first > top_router_sc) {
                    top_router_sc = scored[e].first;
                    top_router_eid = e;
                }
            }
            const float boost = 0.15f * max_abs;
            const uint32_t seeds[2] = {
                top_router_eid,
                (current_moe_slot < last_selected_per_layer_.size()) ? last_selected_per_layer_[current_moe_slot] : 0u
            };
            for (uint32_t seed : seeds) {
                if (seed >= n_experts_) continue;
                const uint16_t* row = coactivation_top16 + static_cast<size_t>(seed) * 16u;
                for (uint32_t j = 0; j < 16u; ++j) {
                    const uint16_t co = row[j];
                    if (co < n_experts_) {
                        scored[co].first += boost * static_cast<float>(16u - j) / 16.0f;
                    }
                }
            }
        }
    } else if (coactivation_top16 != nullptr) {
        for (uint32_t e = 0; e < n_experts_; ++e) {
            scored[e] = {experts_[target_base + e].decayed_heat * 1e-3f, e};
        }
        const uint32_t seed = (current_moe_slot < last_selected_per_layer_.size())
            ? last_selected_per_layer_[current_moe_slot] : 0u;
        if (seed < n_experts_) {
            const uint16_t* row = coactivation_top16 + static_cast<size_t>(seed) * 16u;
            for (uint32_t j = 0; j < 16u; ++j) {
                const uint16_t co = row[j];
                if (co < n_experts_) {
                    scored[co].first += static_cast<float>(16u - j);
                }
            }
        }
    } else {
        for (uint32_t e = 0; e < n_experts_; ++e) {
            const auto& st = experts_[target_base + e];
            scored[e] = {st.decayed_heat + st.strp_prior, e};
        }
    }

    std::partial_sort(scored.begin(), scored.begin() + hint_rank, scored.end(),
                      [](const auto& a, const auto& b) {
                          if (a.first != b.first) return a.first > b.first;
                          return a.second < b.second;
                      });

    res.predicted_experts.reserve(hint_rank);
    for (uint32_t i = 0; i < hint_rank; ++i) {
        const uint32_t eid = scored[i].second;
        res.predicted_experts.push_back(eid);
        if (uma_mode_) continue;

        const size_t gidx = target_base + eid;
        auto& st = experts_[gidx];

        // 1. Resident hit -> shield from eviction until target_slot finishes
        if (st.vram_slot >= 0 && static_cast<size_t>(st.vram_slot) < vram_slots_.size() &&
            vram_slots_[static_cast<size_t>(st.vram_slot)].mapped) {
            auto& vs = vram_slots_[static_cast<size_t>(st.vram_slot)];
            vs.lookahead_shielded = true;
            if (vs.shield_until_moe_slot < target_slot) {
                vs.shield_until_moe_slot = target_slot;
            }
            res.shielded_vram_slots.push_back(st.vram_slot);
            ++total_lookahead_shields_;
            continue;
        }

        // 2. Cold miss -> stage into non-evicting fetch_scratch slot within inflight cap
        if (scratch_slots_.empty()) continue;

        // Already staged in scratch?
        if (st.scratch_slot >= 0 && static_cast<size_t>(st.scratch_slot) < scratch_slots_.size() &&
            scratch_slots_[static_cast<size_t>(st.scratch_slot)].staged_global_idx == static_cast<int32_t>(gidx)) {
            auto& ss = scratch_slots_[static_cast<size_t>(st.scratch_slot)];
            ss.target_moe_slot = target_slot;
            ss.lru_seq = ++scratch_lru_counter_;
            continue;
        }

        const uint32_t stage_bytes = st.body_bytes;
        if (lookahead_inflight_bytes_ + stage_bytes > opts_.lookahead_inflight_cap_bytes) {
            continue;
        }

        // Pick free scratch slot first, else oldest LRU scratch slot (never evicting main VRAM!)
        int32_t chosen_scratch = -1;
        uint64_t best_lru = std::numeric_limits<uint64_t>::max();
        for (size_t s = 0; s < scratch_slots_.size(); ++s) {
            const auto& ss = scratch_slots_[s];
            if (ss.capacity_bytes < stage_bytes) continue;
            if (ss.staged_global_idx < 0) {
                chosen_scratch = static_cast<int32_t>(s);
                break;
            }
            if (ss.lru_seq < best_lru) {
                best_lru = ss.lru_seq;
                chosen_scratch = static_cast<int32_t>(s);
            }
        }
        if (chosen_scratch < 0) continue;

        auto& target_ss = scratch_slots_[static_cast<size_t>(chosen_scratch)];
        if (target_ss.staged_global_idx >= 0) {
            const size_t old_gidx = static_cast<size_t>(target_ss.staged_global_idx);
            if (old_gidx < experts_.size()) {
                experts_[old_gidx].scratch_slot = -1;
            }
            if (lookahead_inflight_bytes_ >= target_ss.staged_bytes) {
                lookahead_inflight_bytes_ -= target_ss.staged_bytes;
            } else {
                lookahead_inflight_bytes_ = 0ull;
            }
        }

        target_ss.staged_global_idx = static_cast<int32_t>(gidx);
        target_ss.target_moe_slot = target_slot;
        target_ss.lru_seq = ++scratch_lru_counter_;
        target_ss.staged_bytes = stage_bytes;
        target_ss.ready = true;
        st.scratch_slot = chosen_scratch;

        lookahead_inflight_bytes_ += stage_bytes;
        copy_to_scratch_slot_locked(chosen_scratch, st);

        BackgroundPromotionOp stage_op{};
        stage_op.moe_slot = target_slot;
        stage_op.admit_expert_id = eid;
        stage_op.evict_expert_id = 0xFFFFFFFFu;
        stage_op.target_slot_index = static_cast<int32_t>(vram_slots_.size()) + chosen_scratch;
        stage_op.src_host_ptr = st.host_ptr;
        stage_op.dst_device_ptr = reinterpret_cast<uint8_t*>(scratch_virtual_base_ + target_ss.byte_offset);
        stage_op.bytes = stage_bytes;
        stage_op.use_scratch_slot = true;
        stage_op.admit_heat = effective_heat_locked(st);
        res.staged_scratch_ops.push_back(stage_op);
        ++total_lookahead_stages_;
    }

    res.inflight_bytes_used = lookahead_inflight_bytes_;
    return res;
}

bool AdaptiveExpertTierStore::evict_tail_slots_past_locked(
    uint32_t new_live_slots, ElasticVmmResizeResult& res) {
    if (new_live_slots >= live_main_slots_) return true;

    // Ensure coldest resident experts sit in the tail slots [new_live_slots, live_main_slots_)
    // by swapping any hotter tail resident with a colder prefix resident of compatible capacity.
    for (uint32_t t = new_live_slots; t < live_main_slots_; ++t) {
        auto& tail_vs = vram_slots_[t];
        if (!tail_vs.mapped || tail_vs.resident_global_idx < 0) continue;

        const uint32_t tail_gidx = static_cast<uint32_t>(tail_vs.resident_global_idx);
        const float tail_heat = effective_heat_locked(experts_[tail_gidx]);

        int32_t best_prefix = -1;
        float min_prefix_heat = tail_heat;
        for (uint32_t p = 0; p < new_live_slots; ++p) {
            const auto& pref_vs = vram_slots_[p];
            if (!pref_vs.mapped) continue;
            if (pref_vs.resident_global_idx < 0) {
                if (pref_vs.capacity_bytes >= experts_[tail_gidx].body_bytes) {
                    best_prefix = static_cast<int32_t>(p);
                    break;
                }
                continue;
            }
            if (pref_vs.lookahead_shielded) continue;
            const uint32_t pref_gidx = static_cast<uint32_t>(pref_vs.resident_global_idx);
            if (pref_vs.capacity_bytes < experts_[tail_gidx].body_bytes ||
                tail_vs.capacity_bytes < experts_[pref_gidx].body_bytes) {
                continue;
            }
            const float ph = effective_heat_locked(experts_[pref_gidx]);
            if (ph < min_prefix_heat) {
                min_prefix_heat = ph;
                best_prefix = static_cast<int32_t>(p);
            }
        }

        if (best_prefix >= 0) {
            auto& pref_vs = vram_slots_[static_cast<size_t>(best_prefix)];
            const int32_t pref_gidx = pref_vs.resident_global_idx;

            pref_vs.resident_global_idx = static_cast<int32_t>(tail_gidx);
            experts_[tail_gidx].vram_slot = best_prefix;
            copy_to_vram_slot_locked(best_prefix, experts_[tail_gidx]);

            tail_vs.resident_global_idx = pref_gidx;
            if (pref_gidx >= 0) {
                experts_[static_cast<size_t>(pref_gidx)].vram_slot = static_cast<int32_t>(t);
                copy_to_vram_slot_locked(static_cast<int32_t>(t), experts_[static_cast<size_t>(pref_gidx)]);
            }
        }
    }

    for (uint32_t s = new_live_slots; s < live_main_slots_; ++s) {
        auto& vs = vram_slots_[s];
        vs.mapped = false;
        vs.lookahead_shielded = false;
        if (vs.resident_global_idx >= 0) {
            const uint32_t gidx = static_cast<uint32_t>(vs.resident_global_idx);
            auto& st = experts_[gidx];
            st.vram_slot = -1;
            vs.resident_global_idx = -1;
            ++res.retired_expert_count;
            res.retired_expert_global_ids.push_back(gidx);

            const ExpertLocationKind fb = resolve_effective_location_locked(st);
            if (fb == ExpertLocationKind::PeerCardResident) {
                ++res.peer_fallback_count;
            } else if (fb == ExpertLocationKind::RamPinnedInPlace) {
                ++res.ram_fallback_count;
            } else {
                ++res.ssd_fallback_count;
            }
        }
    }

    live_main_slots_ = new_live_slots;
    return true;
}

ElasticVmmResizeResult AdaptiveExpertTierStore::grow_kv_elastic(uint64_t extra_kv_bytes) {
    ElasticVmmResizeResult res{};
    std::lock_guard<std::mutex> lk(tier_mu_);
    if (!initialized_ || uma_mode_ || !opts_.vram_elastic_vmm || total_vmm_granules_ == 0ull) {
        return res;
    }

    const uint64_t need_granules = (extra_kv_bytes + kVmmGranuleBytes - 1ull) / kVmmGranuleBytes;
    const uint64_t reclaim = std::min(need_granules, mapped_vmm_granules_);
    const uint64_t new_mapped = mapped_vmm_granules_ - reclaim;
    const uint64_t keep_bytes = new_mapped * kVmmGranuleBytes;

    uint32_t new_live_slots = 0u;
    for (uint32_t s = 0u; s < static_cast<uint32_t>(vram_slots_.size()); ++s) {
        if (vram_slots_[s].byte_end <= keep_bytes) {
            new_live_slots = s + 1u;
        } else {
            break;
        }
    }

    (void) evict_tail_slots_past_locked(new_live_slots, res);

    if (vram_va_from_hook_ && hooks_.vmm_unmap_granule) {
        for (uint64_t g = new_mapped; g < mapped_vmm_granules_; ++g) {
            (void) hooks_.vmm_unmap_granule(
                hooks_.user_ctx, vram_virtual_base_, g * kVmmGranuleBytes, kVmmGranuleBytes);
        }
    }

    mapped_vmm_granules_ = new_mapped;
    kv_elastic_borrowed_bytes_ += reclaim * kVmmGranuleBytes;

    res.ok = true;
    res.granules_changed = reclaim;
    res.bytes_changed = reclaim * kVmmGranuleBytes;
    res.mapped_granules = mapped_vmm_granules_;
    res.total_granules = total_vmm_granules_;
    res.live_main_vram_slots = live_main_slots_;
    return res;
}

ElasticVmmResizeResult AdaptiveExpertTierStore::shrink_kv_elastic(uint64_t freed_kv_bytes) {
    ElasticVmmResizeResult res{};
    std::lock_guard<std::mutex> lk(tier_mu_);
    if (!initialized_ || uma_mode_ || !opts_.vram_elastic_vmm || total_vmm_granules_ == 0ull) {
        return res;
    }

    const uint64_t release_bytes = std::min(freed_kv_bytes, kv_elastic_borrowed_bytes_);
    const uint64_t new_borrowed = kv_elastic_borrowed_bytes_ - release_bytes;
    const uint64_t unmapped_granules = (new_borrowed + kVmmGranuleBytes - 1ull) / kVmmGranuleBytes;
    const uint64_t target_mapped = (total_vmm_granules_ > unmapped_granules)
        ? (total_vmm_granules_ - unmapped_granules) : 0ull;

    const uint64_t restore_granules = (target_mapped > mapped_vmm_granules_)
        ? (target_mapped - mapped_vmm_granules_) : 0ull;

    uint64_t actual_mapped = mapped_vmm_granules_;
    if (vram_va_from_hook_ && hooks_.vmm_map_granule) {
        for (uint64_t g = mapped_vmm_granules_; g < target_mapped; ++g) {
            if (!hooks_.vmm_map_granule(
                    hooks_.user_ctx, vram_virtual_base_, g * kVmmGranuleBytes, kVmmGranuleBytes)) {
                break;
            }
            ++actual_mapped;
        }
    } else {
        actual_mapped = target_mapped;
    }

    const uint64_t actual_restored = (actual_mapped > mapped_vmm_granules_)
        ? (actual_mapped - mapped_vmm_granules_) : 0ull;
    mapped_vmm_granules_ = actual_mapped;
    kv_elastic_borrowed_bytes_ = (total_vmm_granules_ - mapped_vmm_granules_) * kVmmGranuleBytes;
    (void) restore_granules;

    const uint64_t live_bytes = mapped_vmm_granules_ * kVmmGranuleBytes;
    uint32_t new_live_slots = 0u;
    for (uint32_t s = 0u; s < static_cast<uint32_t>(vram_slots_.size()); ++s) {
        if (vram_slots_[s].byte_end <= live_bytes) {
            vram_slots_[s].mapped = true;
            new_live_slots = s + 1u;
        } else {
            break;
        }
    }
    live_main_slots_ = new_live_slots;

    res.ok = true;
    res.granules_changed = actual_restored;
    res.bytes_changed = actual_restored * kVmmGranuleBytes;
    res.mapped_granules = mapped_vmm_granules_;
    res.total_granules = total_vmm_granules_;
    res.live_main_vram_slots = live_main_slots_;
    return res;
}

bool AdaptiveExpertTierStore::allocate_host_kv_ring_tokens(uint64_t tokens) noexcept {
    std::lock_guard<std::mutex> lk(tier_mu_);
    if (!initialized_ || tokens > host_kv_ring_cap_tokens_ - host_kv_ring_used_tokens_) {
        return false;
    }
    host_kv_ring_used_tokens_ += tokens;
    return true;
}

void AdaptiveExpertTierStore::free_host_kv_ring_tokens(uint64_t tokens) noexcept {
    std::lock_guard<std::mutex> lk(tier_mu_);
    host_kv_ring_used_tokens_ = (host_kv_ring_used_tokens_ > tokens)
        ? (host_kv_ring_used_tokens_ - tokens) : 0ull;
}

bool AdaptiveExpertTierStore::evict_one_parked_ram_entry_locked(bool allow_disk_spill) {
    auto victim_it = parked_convs_.end();
    uint64_t oldest = std::numeric_limits<uint64_t>::max();
    for (auto it = parked_convs_.begin(); it != parked_convs_.end(); ++it) {
        if (it->second.in_ram && !it->second.in_flight && it->second.lru_seq < oldest) {
            oldest = it->second.lru_seq;
            victim_it = it;
        }
    }
    if (victim_it == parked_convs_.end()) return false;

    auto& victim = victim_it->second;
    const uint64_t bytes = victim.byte_size;

    // Optionally spill RAM victim to disk queue before freeing RAM buffer
    if (allow_disk_spill && !spill_dir_path_.empty() &&
        bytes <= opts_.conversation_cache_disk_queue_bytes) {
        while (conv_disk_used_bytes_ + bytes > opts_.conversation_cache_disk_queue_bytes) {
            if (!evict_one_parked_disk_entry_locked()) break;
        }
        if (conv_disk_used_bytes_ + bytes <= opts_.conversation_cache_disk_queue_bytes) {
            std::error_code ec;
            std::filesystem::create_directories(spill_dir_path_, ec);
            const std::filesystem::path fpath = std::filesystem::path(spill_dir_path_) /
                (sanitize_conv_id_for_filename(victim.conv_id) + "_" + std::to_string(victim.lru_seq) + ".kvbin");
            std::ofstream ofs(fpath, std::ios::binary | std::ios::trunc);
            if (ofs.is_open()) {
                ofs.write(static_cast<const char*>(victim.locked_buf), static_cast<std::streamsize>(bytes));
                ofs.flush();
                if (ofs.good()) {
                    ofs.close();
                    if (victim.locked_buf) {
                        free_page_locked_buffer(victim.locked_buf, victim.locked_alloc_sz, victim.page_locked);
                        victim.locked_buf = nullptr;
                        victim.locked_alloc_sz = 0u;
                        victim.page_locked = false;
                        victim.in_ram = false;
                    }
                    conv_ram_used_bytes_ = (conv_ram_used_bytes_ > bytes) ? (conv_ram_used_bytes_ - bytes) : 0ull;
                    victim.spilled_to_disk = true;
                    victim.disk_spill_path = fpath.string();
                    conv_disk_used_bytes_ += bytes;
                    return true;
                }
            }
        }
    }

    free_parked_entry_resources(victim);
    conv_ram_used_bytes_ = (conv_ram_used_bytes_ > bytes) ? (conv_ram_used_bytes_ - bytes) : 0ull;
    parked_convs_.erase(victim_it);
    return true;
}

bool AdaptiveExpertTierStore::evict_one_parked_disk_entry_locked() {
    auto victim_it = parked_convs_.end();
    uint64_t oldest = std::numeric_limits<uint64_t>::max();
    for (auto it = parked_convs_.begin(); it != parked_convs_.end(); ++it) {
        if (it->second.spilled_to_disk && !it->second.in_flight && it->second.lru_seq < oldest) {
            oldest = it->second.lru_seq;
            victim_it = it;
        }
    }
    if (victim_it == parked_convs_.end()) return false;

    const uint64_t bytes = victim_it->second.byte_size;
    free_parked_entry_resources(victim_it->second);
    conv_disk_used_bytes_ = (conv_disk_used_bytes_ > bytes) ? (conv_disk_used_bytes_ - bytes) : 0ull;
    parked_convs_.erase(victim_it);
    return true;
}

bool AdaptiveExpertTierStore::park_conversation(
    const std::string& conv_id,
    const void*        kv_data,
    size_t             bytes,
    bool               allow_disk_spill) {
    if (conv_id.empty() || (bytes > 0u && kv_data == nullptr)) return false;

    std::lock_guard<std::mutex> clk(conv_mu_);

    // Replace existing non-in-flight entry with the same conv_id
    if (auto existing = parked_convs_.find(conv_id); existing != parked_convs_.end()) {
        if (existing->second.in_flight) return false;
        if (existing->second.in_ram) {
            conv_ram_used_bytes_ = (conv_ram_used_bytes_ > existing->second.byte_size)
                ? (conv_ram_used_bytes_ - existing->second.byte_size) : 0ull;
        }
        if (existing->second.spilled_to_disk) {
            conv_disk_used_bytes_ = (conv_disk_used_bytes_ > existing->second.byte_size)
                ? (conv_disk_used_bytes_ - existing->second.byte_size) : 0ull;
        }
        free_parked_entry_resources(existing->second);
        parked_convs_.erase(existing);
    }

    const uint64_t ubytes = static_cast<uint64_t>(bytes);

    // Try page-locked RAM cache first
    if (ubytes <= opts_.conversation_cache_ram_bytes) {
        while (conv_ram_used_bytes_ + ubytes > opts_.conversation_cache_ram_bytes) {
            if (!evict_one_parked_ram_entry_locked(allow_disk_spill)) break;
        }
        if (conv_ram_used_bytes_ + ubytes <= opts_.conversation_cache_ram_bytes) {
            size_t alloc_sz = 0u;
            bool locked = false;
            void* buf = (bytes > 0u) ? alloc_page_locked_buffer(bytes, alloc_sz, locked) : nullptr;
            if (bytes == 0u || buf != nullptr) {
                if (bytes > 0u) {
                    std::memcpy(buf, kv_data, bytes);
                }
                ParkedConversationEntry entry{};
                entry.conv_id = conv_id;
                entry.byte_size = ubytes;
                entry.lru_seq = ++conv_lru_counter_;
                entry.in_ram = true;
                entry.page_locked = locked;
                entry.locked_buf = buf;
                entry.locked_alloc_sz = alloc_sz;
                parked_convs_.emplace(conv_id, std::move(entry));
                conv_ram_used_bytes_ += ubytes;
                return true;
            }
        }
    }

    // Fallback to LRU disk spill queue if allowed
    if (!allow_disk_spill || ubytes > opts_.conversation_cache_disk_queue_bytes) {
        return false;
    }
    while (conv_disk_used_bytes_ + ubytes > opts_.conversation_cache_disk_queue_bytes) {
        if (!evict_one_parked_disk_entry_locked()) return false;
    }

    std::error_code ec;
    std::filesystem::create_directories(spill_dir_path_, ec);
    const uint64_t seq = ++conv_lru_counter_;
    const std::filesystem::path fpath = std::filesystem::path(spill_dir_path_) /
        (sanitize_conv_id_for_filename(conv_id) + "_" + std::to_string(seq) + ".kvbin");
    std::ofstream ofs(fpath, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) return false;
    if (bytes > 0u) {
        ofs.write(static_cast<const char*>(kv_data), static_cast<std::streamsize>(bytes));
    }
    ofs.flush();
    if (!ofs.good()) {
        ofs.close();
        std::filesystem::remove(fpath, ec);
        return false;
    }
    ofs.close();

    ParkedConversationEntry entry{};
    entry.conv_id = conv_id;
    entry.byte_size = ubytes;
    entry.lru_seq = seq;
    entry.spilled_to_disk = true;
    entry.disk_spill_path = fpath.string();
    parked_convs_.emplace(conv_id, std::move(entry));
    conv_disk_used_bytes_ += ubytes;
    return true;
}

