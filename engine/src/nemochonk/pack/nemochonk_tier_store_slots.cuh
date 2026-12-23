// pack: nemochonk_tier_store_slots.cuh - part 02 of the nemochonk_tier_store split. AdaptiveExpertTierStore slot copies and location/heat resolution
    live_main_slots_ = static_cast<uint32_t>(vram_slots_.size());
    if (vram_used > 0ull) {
        vram_virtual_span_bytes_ = opts_.vram_elastic_vmm
            ? align_up_u64(vram_used, kVmmGranuleBytes)
            : align_up_u64(vram_used, kTensorAlignBytes);
        total_vmm_granules_ = opts_.vram_elastic_vmm
            ? (vram_virtual_span_bytes_ / kVmmGranuleBytes)
            : 0ull;
        mapped_vmm_granules_ = total_vmm_granules_;

        if (opts_.vram_elastic_vmm && hooks_.vmm_reserve) {
            uintptr_t va = 0u;
            if (!hooks_.vmm_reserve(hooks_.user_ctx, vram_virtual_span_bytes_, kVmmGranuleBytes, &va) || va == 0u) {
                err = "vmm_reserve hook failed for elastic VRAM expert pool";
                return false;
            }
            vram_virtual_base_ = va;
            vram_va_from_hook_ = true;
            if (hooks_.vmm_map_granule) {
                for (uint64_t g = 0; g < mapped_vmm_granules_; ++g) {
                    if (!hooks_.vmm_map_granule(
                            hooks_.user_ctx, vram_virtual_base_, g * kVmmGranuleBytes, kVmmGranuleBytes)) {
                        err = "vmm_map_granule hook failed during init";
                        return false;
                    }
                }
            }
        } else if (section4_host_base_ != nullptr && vram_virtual_span_bytes_ <= kMaxSimulatedBackingBytes) {
            sim_vram_backing_.assign(static_cast<size_t>(vram_virtual_span_bytes_), 0u);
            vram_virtual_base_ = reinterpret_cast<uintptr_t>(sim_vram_backing_.data());
        } else {
            vram_virtual_base_ = kSyntheticVramVirtualBase;
        }

        for (size_t s = 0; s < vram_slots_.size(); ++s) {
            const int32_t gidx = vram_slots_[s].resident_global_idx;
            if (gidx >= 0) {
                copy_to_vram_slot_locked(static_cast<int32_t>(s), experts_[static_cast<size_t>(gidx)]);
            }
        }
    }

    // 3. Allocate non-evicting single-miss fetch_scratch_slots
    if (opts_.fetch_scratch_slots > 0u) {
        scratch_slots_.resize(opts_.fetch_scratch_slots);
        uint64_t sc_off = 0ull;
        for (uint32_t i = 0; i < opts_.fetch_scratch_slots; ++i) {
            scratch_slots_[i].capacity_bytes = max_slot_stride;
            scratch_slots_[i].byte_offset = sc_off;
            sc_off += max_slot_stride;
        }
        if (section4_host_base_ != nullptr && sc_off <= kMaxSimulatedBackingBytes) {
            sim_scratch_backing_.assign(static_cast<size_t>(sc_off), 0u);
            scratch_virtual_base_ = reinterpret_cast<uintptr_t>(sim_scratch_backing_.data());
        } else {
            scratch_virtual_base_ = kSyntheticScratchVirtualBase;
        }
    }

    // 4. Multi-GPU Peer VRAM (--peer-ampere / peer mode):
    //    Pass A: missing experts (not in GPU0 VRAM) in descending priority order.
    //    Pass B: coldest-first duplicate copies of GPU0's resident experts (highest tail slot first)
    //            so elastic KV eviction on GPU0 falls back instantaneously to GPU1.
    if (opts_.peer_card_enabled && opts_.peer_vram_bytes > 0ull) {
        uint64_t peer_used = 0ull;
        // Pass A: missing experts
        for (uint32_t gidx : sorted_global_indices) {
            auto& st = experts_[gidx];
            if (st.vram_slot >= 0) continue;
            const uint32_t stride = static_cast<uint32_t>(
                align_up_u64(std::max<uint32_t>(st.body_bytes, kTensorAlignBytes), kTensorAlignBytes));
            if (peer_used + stride <= opts_.peer_vram_bytes) {
                PeerSlotState ps{};
                ps.capacity_bytes = stride;
                ps.byte_offset = peer_used;
                ps.resident_global_idx = static_cast<int32_t>(gidx);
                ps.is_duplicate_of_gpu0 = false;
                const int32_t pidx = static_cast<int32_t>(peer_slots_.size());
                peer_slots_.push_back(ps);
                st.peer_slot = pidx;
                peer_used += stride;
            }
        }
        // Pass B: coldest-first duplicate copies of GPU0's resident experts
        for (int32_t s = static_cast<int32_t>(vram_slots_.size()) - 1; s >= 0; --s) {
            const int32_t gidx = vram_slots_[static_cast<size_t>(s)].resident_global_idx;
            if (gidx < 0) continue;
            auto& st = experts_[static_cast<size_t>(gidx)];
            const uint32_t stride = static_cast<uint32_t>(
                align_up_u64(std::max<uint32_t>(st.body_bytes, kTensorAlignBytes), kTensorAlignBytes));
            if (peer_used + stride <= opts_.peer_vram_bytes) {
                PeerSlotState ps{};
                ps.capacity_bytes = stride;
                ps.byte_offset = peer_used;
                ps.resident_global_idx = gidx;
                ps.is_duplicate_of_gpu0 = true;
                const int32_t pidx = static_cast<int32_t>(peer_slots_.size());
                peer_slots_.push_back(ps);
                st.peer_slot = pidx;
                peer_used += stride;
            }
        }

        if (section4_host_base_ != nullptr && peer_used > 0ull && peer_used <= kMaxSimulatedBackingBytes) {
            sim_peer_backing_.assign(static_cast<size_t>(peer_used), 0u);
            peer_virtual_base_ = reinterpret_cast<uintptr_t>(sim_peer_backing_.data());
        } else if (peer_used > 0ull) {
            peer_virtual_base_ = kSyntheticPeerVirtualBase;
        }
        for (size_t p = 0; p < peer_slots_.size(); ++p) {
            const int32_t gidx = peer_slots_[p].resident_global_idx;
            if (gidx >= 0) {
                copy_to_peer_slot_locked(static_cast<int32_t>(p), experts_[static_cast<size_t>(gidx)]);
            }
        }
    }

    // 5. Place non-VRAM/non-peer complement into Pinned RAM vs SSD O_DIRECT
    if (opts_.ram_budget_bytes > 0ull) {
        uint64_t ram_used = 0ull;
        for (uint32_t gidx : sorted_global_indices) {
            auto& st = experts_[gidx];
            const uint64_t sz = std::max<uint32_t>(st.body_bytes, kTensorAlignBytes);
            if (st.vram_slot >= 0 || st.peer_slot >= 0) {
                // Keep SSD fallback flag accurate if evicted later under strict RAM budget
                st.in_ram = false;
                st.on_ssd = true;
                continue;
            }
            if (ram_used + sz <= opts_.ram_budget_bytes) {
                st.in_ram = true;
                st.on_ssd = false;
                ram_used += sz;
            } else {
                st.in_ram = false;
                st.on_ssd = true;
            }
        }
        // If RAM budget still has spare headroom, allow GPU0 tail experts to stay backed in RAM too
        for (int32_t s = static_cast<int32_t>(vram_slots_.size()) - 1; s >= 0; --s) {
            const int32_t gidx = vram_slots_[static_cast<size_t>(s)].resident_global_idx;
            if (gidx < 0) continue;
            auto& st = experts_[static_cast<size_t>(gidx)];
            const uint64_t sz = std::max<uint32_t>(st.body_bytes, kTensorAlignBytes);
            if (ram_used + sz <= opts_.ram_budget_bytes) {
                st.in_ram = true;
                st.on_ssd = false;
                ram_used += sz;
            }
        }
    } else if (opts_.turbo_ssd) {
        // With ram_budget_bytes == 0 and turbo_ssd enabled, cold non-VRAM/non-peer misses reside on SSD
        for (uint32_t gidx : sorted_global_indices) {
            auto& st = experts_[gidx];
            if (st.vram_slot >= 0 || st.peer_slot >= 0) {
                st.in_ram = (st.host_ptr != nullptr);
                st.on_ssd = !st.in_ram;
            } else {
                st.in_ram = false;
                st.on_ssd = true;
            }
        }
    } else {
        // Default: full host RAM arena available
        for (uint32_t gidx : sorted_global_indices) {
            auto& st = experts_[gidx];
            st.in_ram = true;
            st.on_ssd = false;
        }
    }

    return true;
}

void AdaptiveExpertTierStore::copy_to_vram_slot_locked(int32_t slot_idx, const ExpertState& src) noexcept {
    if (slot_idx < 0 || static_cast<size_t>(slot_idx) >= vram_slots_.size()) return;
    const auto& slot = vram_slots_[static_cast<size_t>(slot_idx)];
    if (!slot.mapped || src.body_bytes == 0u) return;

    uint8_t* dst = reinterpret_cast<uint8_t*>(vram_virtual_base_ + slot.byte_offset);
    if (hooks_.h2d_copy_async && src.host_ptr != nullptr) {
        (void) hooks_.h2d_copy_async(hooks_.user_ctx, dst, src.host_ptr, src.body_bytes);
    } else if (!sim_vram_backing_.empty() && src.host_ptr != nullptr) {
        if (slot.byte_offset + src.body_bytes <= sim_vram_backing_.size()) {
            std::memcpy(sim_vram_backing_.data() + slot.byte_offset, src.host_ptr, src.body_bytes);
        }
    }
}

void AdaptiveExpertTierStore::copy_to_scratch_slot_locked(int32_t scratch_idx, const ExpertState& src) noexcept {
    if (scratch_idx < 0 || static_cast<size_t>(scratch_idx) >= scratch_slots_.size()) return;
    const auto& slot = scratch_slots_[static_cast<size_t>(scratch_idx)];
    if (src.body_bytes == 0u) return;

    uint8_t* dst = reinterpret_cast<uint8_t*>(scratch_virtual_base_ + slot.byte_offset);
    if (hooks_.h2d_copy_async && src.host_ptr != nullptr) {
        (void) hooks_.h2d_copy_async(hooks_.user_ctx, dst, src.host_ptr, src.body_bytes);
    } else if (!sim_scratch_backing_.empty() && src.host_ptr != nullptr) {
        if (slot.byte_offset + src.body_bytes <= sim_scratch_backing_.size()) {
            std::memcpy(sim_scratch_backing_.data() + slot.byte_offset, src.host_ptr, src.body_bytes);
        }
    }
}

void AdaptiveExpertTierStore::copy_to_peer_slot_locked(int32_t peer_idx, const ExpertState& src) noexcept {
    if (peer_idx < 0 || static_cast<size_t>(peer_idx) >= peer_slots_.size()) return;
    const auto& slot = peer_slots_[static_cast<size_t>(peer_idx)];
    if (src.body_bytes == 0u) return;

    uint8_t* dst = reinterpret_cast<uint8_t*>(peer_virtual_base_ + slot.byte_offset);
    if (hooks_.h2d_peer_copy_async && src.host_ptr != nullptr) {
        (void) hooks_.h2d_peer_copy_async(hooks_.user_ctx, dst, src.host_ptr, src.body_bytes);
    } else if (!sim_peer_backing_.empty() && src.host_ptr != nullptr) {
        if (slot.byte_offset + src.body_bytes <= sim_peer_backing_.size()) {
            std::memcpy(sim_peer_backing_.data() + slot.byte_offset, src.host_ptr, src.body_bytes);
        }
    }
}

ExpertLocationKind AdaptiveExpertTierStore::resolve_effective_location_locked(const ExpertState& e) const noexcept {
    if (uma_mode_ && e.uma_slot >= 0) {
        return ExpertLocationKind::UmaZeroCopy;
    }
    if (e.vram_slot >= 0 && static_cast<size_t>(e.vram_slot) < vram_slots_.size() &&
        vram_slots_[static_cast<size_t>(e.vram_slot)].mapped) {
        return ExpertLocationKind::VramResident;
    }
    if (e.scratch_slot >= 0 && static_cast<size_t>(e.scratch_slot) < scratch_slots_.size() &&
        scratch_slots_[static_cast<size_t>(e.scratch_slot)].ready) {
        return ExpertLocationKind::VramResident;
    }
    if (opts_.peer_card_enabled && e.peer_slot >= 0 &&
        static_cast<size_t>(e.peer_slot) < peer_slots_.size()) {
        return ExpertLocationKind::PeerCardResident;
    }
    if (e.in_ram) {
        return ExpertLocationKind::RamPinnedInPlace;
    }
    return ExpertLocationKind::SsdODirectRing;
}

const uint8_t* AdaptiveExpertTierStore::resolve_effective_ptr_locked(
    const ExpertState& e, ExpertLocationKind loc) const noexcept {
    switch (loc) {
        case ExpertLocationKind::UmaZeroCopy:
        case ExpertLocationKind::RamPinnedInPlace:
            return e.host_ptr;
        case ExpertLocationKind::VramResident:
            if (e.vram_slot >= 0 && static_cast<size_t>(e.vram_slot) < vram_slots_.size() &&
                vram_slots_[static_cast<size_t>(e.vram_slot)].mapped) {
                return reinterpret_cast<const uint8_t*>(
                    vram_virtual_base_ + vram_slots_[static_cast<size_t>(e.vram_slot)].byte_offset);
            }
            if (e.scratch_slot >= 0 && static_cast<size_t>(e.scratch_slot) < scratch_slots_.size() &&
                scratch_slots_[static_cast<size_t>(e.scratch_slot)].ready) {
                return reinterpret_cast<const uint8_t*>(
                    scratch_virtual_base_ + scratch_slots_[static_cast<size_t>(e.scratch_slot)].byte_offset);
            }
            return nullptr;
        case ExpertLocationKind::PeerCardResident:
            if (e.peer_slot >= 0 && static_cast<size_t>(e.peer_slot) < peer_slots_.size()) {
                return reinterpret_cast<const uint8_t*>(
                    peer_virtual_base_ + peer_slots_[static_cast<size_t>(e.peer_slot)].byte_offset);
            }
            return nullptr;
        case ExpertLocationKind::SsdODirectRing:
        case ExpertLocationKind::SkippedTurbo:
            return nullptr;
    }
    return nullptr;
}

float AdaptiveExpertTierStore::effective_heat_locked(const ExpertState& e) const noexcept {
    const float lw = (e.moe_slot < layer_weights_.size()) ? layer_weights_[e.moe_slot] : 1.0f;
    return lw * e.decayed_heat;
}

void AdaptiveExpertTierStore::clear_expired_shields_locked(uint32_t finished_moe_slot) noexcept {
    for (auto& vs : vram_slots_) {
        if (vs.lookahead_shielded && vs.shield_until_moe_slot <= finished_moe_slot) {
            vs.lookahead_shielded = false;
        }
    }
}

LayerDispatchPlan AdaptiveExpertTierStore::plan_and_learn_layer(
    uint32_t        moe_slot,
    const uint32_t* selected_experts,
    const float*    selected_weights,
    uint32_t        batch_rows,
    uint32_t        top_k) {
    LayerDispatchPlan plan{};
    plan.moe_slot = moe_slot;
    plan.batch_rows = batch_rows;
    plan.top_k = top_k;

    std::lock_guard<std::mutex> lk(tier_mu_);
    if (!initialized_ || moe_slot >= n_moe_layers_ || selected_experts == nullptr ||
        batch_rows == 0u || top_k == 0u) {
        return plan;
    }

    const size_t layer_base = static_cast<size_t>(moe_slot) * n_experts_;

    // 1. Exponential decay on per-(moe_slot, expert_id) heat
    const double half_life = static_cast<double>(opts_.victim_half_life_tokens);
    const float decay = (half_life > 0.0)
        ? static_cast<float>(std::exp2(-static_cast<double>(batch_rows) / half_life))
        : 1.0f;
    for (uint32_t e = 0; e < n_experts_; ++e) {
        experts_[layer_base + e].decayed_heat *= decay;
    }

    // 2. Tally usage counts and determine per-row TurboSSD tail cutoffs
    const size_t total_sel = static_cast<size_t>(batch_rows) * top_k;
    plan.total_routed_selections = static_cast<uint32_t>(total_sel);
    std::vector<uint8_t> skip_turbo_mask(total_sel, 0u);
    std::vector<uint8_t> used_in_layer(n_experts_, 0u);

    const float default_w = 1.0f / static_cast<float>(top_k);
    uint32_t best_eid_for_layer = 0u;
    float best_w_for_layer = -1.0f;

    struct RowSel {
        uint32_t k_idx;
        uint32_t eid;
        float    weight;
        ExpertLocationKind loc;
    };
    std::vector<RowSel> row_items(top_k);

    for (uint32_t r = 0; r < batch_rows; ++r) {
        float row_mass = 0.0f;
        for (uint32_t k = 0; k < top_k; ++k) {
            const size_t idx = static_cast<size_t>(r) * top_k + k;
            const uint32_t eid = selected_experts[idx];
            const float w = (selected_weights != nullptr && std::isfinite(selected_weights[idx]))
                ? std::max(0.0f, selected_weights[idx]) : default_w;
            row_mass += w;

            ExpertLocationKind loc = ExpertLocationKind::SsdODirectRing;
            if (eid < n_experts_) {
                auto& st = experts_[layer_base + eid];
                st.decayed_heat += 1.0f;
                st.recent_uses += 1u;
                used_in_layer[eid] = 1u;
                loc = resolve_effective_location_locked(st);
                if (w > best_w_for_layer) {
                    best_w_for_layer = w;
                    best_eid_for_layer = eid;
                }
            }
            row_items[k] = {k, eid, w, loc};
        }

        if (opts_.turbo_ssd && !uma_mode_ && row_mass > 0.0f) {
            std::sort(row_items.begin(), row_items.end(), [](const RowSel& a, const RowSel& b) {
                if (a.weight != b.weight) return a.weight > b.weight;
                return a.k_idx < b.k_idx;
            });
            float cum_mass = 0.0f;
            for (uint32_t j = 0; j < top_k; ++j) {
                const auto& item = row_items[j];
                const float frac_before = cum_mass / row_mass;
                if (j > 0u && frac_before >= opts_.turbo_mass_cutoff &&
                    item.loc == ExpertLocationKind::SsdODirectRing) {
                    skip_turbo_mask[static_cast<size_t>(r) * top_k + item.k_idx] = 1u;
                } else {
                    cum_mass += item.weight;
                }
            }
        }
    }

    last_selected_per_layer_[moe_slot] = best_eid_for_layer;
    total_tokens_processed_ += batch_rows;

    // 3. Group token selections by expert_id and assign strictly to one tier
    //    CRITICAL INVARIANT: On single-GPU, 100% of RamPinnedInPlace misses go to
    //    cpu_ram_in_place_assignments (NEVER split critical-path misses across PCIe + CPU).
    struct GroupedExpert {
        bool               active = false;
        ExpertLocationKind loc = ExpertLocationKind::RamPinnedInPlace;
        int32_t            slot_idx = -1;
        bool               is_scratch_hit = false;
        const uint8_t*     ptr = nullptr;
        std::vector<uint32_t> rows;
        std::vector<float>    weights;
    };
    std::vector<GroupedExpert> grouped(n_experts_);
    std::vector<GroupedExpert> grouped_skipped(n_experts_);

    for (uint32_t r = 0; r < batch_rows; ++r) {
        for (uint32_t k = 0; k < top_k; ++k) {
            const size_t idx = static_cast<size_t>(r) * top_k + k;
            const uint32_t eid = selected_experts[idx];
            if (eid >= n_experts_) continue;
            const float w = (selected_weights != nullptr && std::isfinite(selected_weights[idx]))
                ? selected_weights[idx] : default_w;

            if (skip_turbo_mask[idx] != 0u) {
                auto& gs = grouped_skipped[eid];
                gs.active = true;
                gs.loc = ExpertLocationKind::SkippedTurbo;
                gs.slot_idx = -1;
                gs.ptr = nullptr;
                gs.rows.push_back(r);
                gs.weights.push_back(w);
                continue;
            }

            auto& g = grouped[eid];
            if (!g.active) {
                const auto& st = experts_[layer_base + eid];
                const ExpertLocationKind loc = resolve_effective_location_locked(st);
                g.active = true;
                g.loc = loc;
                g.ptr = resolve_effective_ptr_locked(st, loc);
                if (loc == ExpertLocationKind::UmaZeroCopy) {
                    g.slot_idx = st.uma_slot;
                } else if (loc == ExpertLocationKind::VramResident) {
                    if (st.vram_slot >= 0 && static_cast<size_t>(st.vram_slot) < vram_slots_.size() &&
                        vram_slots_[static_cast<size_t>(st.vram_slot)].mapped) {
                        g.slot_idx = st.vram_slot;
                    } else {
                        g.slot_idx = static_cast<int32_t>(vram_slots_.size()) + st.scratch_slot;
                        g.is_scratch_hit = true;
                    }
                } else if (loc == ExpertLocationKind::PeerCardResident) {
                    g.slot_idx = st.peer_slot;
                } else if (loc == ExpertLocationKind::SsdODirectRing) {
                    const uint32_t ring_sz = std::max<uint32_t>(1u, opts_.odirect_ring_slots);
                    g.slot_idx = static_cast<int32_t>(odirect_ring_cursor_ % ring_sz);
                    ++odirect_ring_cursor_;
                } else {
                    g.slot_idx = -1;
                }
            }
            g.rows.push_back(r);
            g.weights.push_back(w);
        }
    }

    for (uint32_t eid = 0; eid < n_experts_; ++eid) {
        if (grouped[eid].active) {
            auto& g = grouped[eid];
            RoutedExpertAssignment assign{};
            assign.expert_id = eid;
            assign.location = g.loc;
            assign.slot_index = g.slot_idx;
            assign.data_ptr = g.ptr;
            assign.token_rows = std::move(g.rows);
            assign.gate_weights = std::move(g.weights);
            const uint32_t row_cnt = static_cast<uint32_t>(assign.token_rows.size());

            switch (g.loc) {
                case ExpertLocationKind::UmaZeroCopy:
                case ExpertLocationKind::VramResident:
                    plan.vram_hits += row_cnt;
                    if (g.is_scratch_hit) plan.scratch_hits += row_cnt;
                    plan.vram_gpu_assignments.push_back(std::move(assign));
                    break;
                case ExpertLocationKind::PeerCardResident:
                    plan.peer_hits += row_cnt;
                    plan.peer_gpu_assignments.push_back(std::move(assign));
                    break;
                case ExpertLocationKind::RamPinnedInPlace:
                    plan.cpu_ram_misses += row_cnt;
                    plan.cpu_ram_in_place_assignments.push_back(std::move(assign));
                    break;
                case ExpertLocationKind::SsdODirectRing:
                    plan.ssd_misses += row_cnt;
                    plan.ssd_ring_assignments.push_back(std::move(assign));
                    break;
                case ExpertLocationKind::SkippedTurbo:
                    plan.skipped_turbo += row_cnt;
                    plan.skipped_turbo_assignments.push_back(std::move(assign));
                    break;
            }
        }
        if (grouped_skipped[eid].active) {
            auto& gs = grouped_skipped[eid];
            RoutedExpertAssignment assign{};
            assign.expert_id = eid;
            assign.location = ExpertLocationKind::SkippedTurbo;
            assign.slot_index = -1;
            assign.data_ptr = nullptr;
            assign.token_rows = std::move(gs.rows);
            assign.gate_weights = std::move(gs.weights);
            plan.skipped_turbo += static_cast<uint32_t>(assign.token_rows.size());
            plan.skipped_turbo_assignments.push_back(std::move(assign));
        }
    }

    // 4. Adaptive background promotion evaluation (only on discrete dynamic pool)
    //    Swaps are queued asynchronously in plan.background_promotions AFTER current token's
    //    assignments are locked in, so current token never stalls on H2D PCIe copies.
    if (!uma_mode_ && dynamic_pool_active_ && opts_.adapt_swaps_per_step > 0u && !vram_slots_.empty()) {
        std::vector<uint32_t> candidates;
        for (uint32_t eid = 0; eid < n_experts_; ++eid) {
            if (!used_in_layer[eid]) continue;
            const auto& st = experts_[layer_base + eid];
            const bool main_vram_resident =
                st.vram_slot >= 0 && static_cast<size_t>(st.vram_slot) < vram_slots_.size() &&
                vram_slots_[static_cast<size_t>(st.vram_slot)].mapped;
            if (!main_vram_resident && st.recent_uses >= opts_.admit_min_uses) {
                candidates.push_back(static_cast<uint32_t>(layer_base + eid));
            }
        }

        std::sort(candidates.begin(), candidates.end(), [&](uint32_t a, uint32_t b) {
            const float ha = effective_heat_locked(experts_[a]);
            const float hb = effective_heat_locked(experts_[b]);
            if (ha != hb) return ha > hb;
            return a < b;
        });

        uint32_t swaps_done = 0u;
        for (uint32_t cand_gidx : candidates) {
            if (swaps_done >= opts_.adapt_swaps_per_step) break;
            auto& cand = experts_[cand_gidx];
            const uint32_t need_bytes = std::max<uint32_t>(cand.body_bytes, kTensorAlignBytes);
            const float cand_heat = effective_heat_locked(cand);

            // Prefer an empty mapped slot first
            int32_t chosen_slot = -1;
            float victim_heat = 0.0f;
            for (uint32_t s = 0; s < live_main_slots_; ++s) {
                const auto& vs = vram_slots_[s];
                if (vs.mapped && vs.resident_global_idx < 0 && vs.capacity_bytes >= need_bytes) {
                    chosen_slot = static_cast<int32_t>(s);
                    break;
                }
            }

            // Otherwise find lowest-heat unshielded victim not active in current batch
            if (chosen_slot < 0) {
                float min_victim_heat = std::numeric_limits<float>::max();
                for (uint32_t s = 0; s < live_main_slots_; ++s) {
                    const auto& vs = vram_slots_[s];
                    if (!vs.mapped || vs.resident_global_idx < 0) continue;
                    if (vs.lookahead_shielded) continue; // skip lookahead-shielded slots
                    if (vs.capacity_bytes < need_bytes) continue;

                    const uint32_t vgidx = static_cast<uint32_t>(vs.resident_global_idx);
                    const auto& vest = experts_[vgidx];
                    if (vest.moe_slot == moe_slot && used_in_layer[vest.expert_id]) continue;

                    const float vh = effective_heat_locked(vest);
                    // Tie-break toward highest slot index so coldest residents cluster toward the tail
                    if (vh < min_victim_heat || (vh == min_victim_heat && static_cast<int32_t>(s) > chosen_slot)) {
                        min_victim_heat = vh;
                        chosen_slot = static_cast<int32_t>(s);
                    }
                }
                if (chosen_slot >= 0) {
                    victim_heat = min_victim_heat;
                    if (cand_heat < victim_heat * opts_.admit_margin) {
                        chosen_slot = -1; // hysteresis gate rejects swap
                    }
                }
            }

            if (chosen_slot < 0) continue;

            auto& target_vs = vram_slots_[static_cast<size_t>(chosen_slot)];
            uint32_t evicted_eid = 0xFFFFFFFFu;
            if (target_vs.resident_global_idx >= 0) {
                auto& victim = experts_[static_cast<size_t>(target_vs.resident_global_idx)];
                evicted_eid = victim.expert_id;
                victim.vram_slot = -1;
                victim.recent_uses = 0u;
            }

            target_vs.resident_global_idx = static_cast<int32_t>(cand_gidx);
            cand.vram_slot = chosen_slot;
            if (cand.scratch_slot >= 0 && static_cast<size_t>(cand.scratch_slot) < scratch_slots_.size()) {
                scratch_slots_[static_cast<size_t>(cand.scratch_slot)].staged_global_idx = -1;
                scratch_slots_[static_cast<size_t>(cand.scratch_slot)].ready = false;
                cand.scratch_slot = -1;
            }

