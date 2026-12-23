// pack: nemochonk_ep_cluster_plan.cuh - part 03 of the nemochonk_ep_multigpu split. EpClusterPlan summary, EpDisjointPlanner plan
// -----------------------------------------------------------------------------
std::string EpClusterPlan::to_summary() const {
    std::ostringstream oss;
    oss << "EP-" << world_size
        << " (" << n_moe_layers << "x" << n_experts << "=" << total_assigned_experts() << " experts)"
        << " resident=" << vram_resident_expert_count() << "/" << total_assigned_experts()
        << " zero_pcie_miss=" << (zero_pcie_miss_all_vram ? "true" : "false")
        << " max_strp_skew=" << max_strp_heat_skew_pct << "%"
        << " max_byte_skew=" << max_byte_skew_pct << "%";
    return oss.str();
}

EpClusterPlan EpDisjointPlanner::plan_ep_cluster(
    const ModelConfig&                       cfg,
    uint32_t                                 world_size,
    uint64_t                                 per_gpu_vram_bytes,
    uint64_t                                 trunk_bytes,
    uint64_t                                 kv_per_gpu_bytes,
    const std::vector<StrataExpertEntryV11>& experts,
    const std::vector<StrpProfileRecord>&    strp
) {
    return plan_ep_cluster(
        world_size,
        per_gpu_vram_bytes,
        trunk_bytes,
        kv_per_gpu_bytes,
        experts,
        strp,
        cfg.n_moe_layers,
        cfg.n_experts
    );
}

EpClusterPlan EpDisjointPlanner::plan_ep_cluster(
    uint32_t                                 world_size,
    uint64_t                                 per_gpu_vram_bytes,
    uint64_t                                 trunk_bytes,
    uint64_t                                 kv_per_gpu_bytes,
    const std::vector<StrataExpertEntryV11>& experts,
    const std::vector<StrpProfileRecord>&    strp,
    uint32_t                                 n_moe_layers_hint,
    uint32_t                                 n_experts_hint
) {
    EpClusterPlan plan{};
    plan.world_size          = world_size;
    plan.per_gpu_vram_bytes  = per_gpu_vram_bytes;
    plan.trunk_bytes_per_gpu = trunk_bytes;
    plan.kv_bytes_per_gpu    = kv_per_gpu_bytes;

    if (world_size != 1u && world_size != 2u && world_size != 4u) {
        plan.error = "EpDisjointPlanner requires world_size in {1, 2, 4}";
        return plan;
    }

    const auto blocks = make_production_44_blocks();
    uint32_t n_layers = 0u;
    uint32_t n_exp    = 0u;
    std::vector<uint32_t> entry_slots;
    if (!infer_moe_dimensions(
            experts, strp, blocks, n_moe_layers_hint, n_experts_hint,
            n_layers, n_exp, entry_slots, plan.error)) {
        return plan;
    }

    plan.n_moe_layers = n_layers;
    plan.n_experts    = n_exp;

    const uint64_t fixed_gpu_bytes = trunk_bytes + kv_per_gpu_bytes;
    const uint64_t cap_per_gpu = (per_gpu_vram_bytes > fixed_gpu_bytes)
        ? (per_gpu_vram_bytes - fixed_gpu_bytes) : 0ull;
    plan.available_expert_vram_per_gpu = cap_per_gpu;

    // Build canonical [n_layers][n_exp] table
    std::vector<PlannerExpertItem> grid(static_cast<size_t>(n_layers) * n_exp);
    for (uint32_t m = 0u; m < n_layers; ++m) {
        for (uint32_t e = 0u; e < n_exp; ++e) {
            auto& item = grid[static_cast<size_t>(m) * n_exp + e];
            item.moe_slot  = m;
            item.expert_id = e;
        }
    }

    for (size_t i = 0; i < experts.size(); ++i) {
        const uint32_t m   = entry_slots[i];
        const uint32_t eid = experts[i].expert_id;
        auto& item = grid[static_cast<size_t>(m) * n_exp + eid];
        item.body_bytes = experts[i].body_bytes;
        item.present    = true;
        const float emp = experts[i].empirical_p_hit();
        if (std::isfinite(emp) && emp > 0.0f) {
            item.heat = static_cast<double>(emp);
        }
    }

    // Apply explicit STRP records (taking precedence when present)
    std::vector<uint8_t> has_strp_layer(n_layers, 0u);
    for (const auto& rec : strp) {
        if (rec.moe_slot >= n_layers || rec.expert_id >= n_exp) {
            continue;
        }
        auto& item = grid[static_cast<size_t>(rec.moe_slot) * n_exp + rec.expert_id];
        if (std::isfinite(rec.p_hit) && rec.p_hit >= 0.0f) {
            item.heat = static_cast<double>(rec.p_hit);
            if (rec.p_hit > 0.0f) {
                has_strp_layer[rec.moe_slot] = 1u;
            }
        }
        if (item.body_bytes == 0ull && rec.slab_bytes > 0u) {
            item.body_bytes = rec.slab_bytes;
        }
    }

    // Fallback to body_bytes / uniform prior on any layer lacking positive STRP heat
    uint64_t total_exp_bytes = 0ull;
    for (uint32_t m = 0u; m < n_layers; ++m) {
        double max_h = 0.0;
        for (uint32_t e = 0u; e < n_exp; ++e) {
            const auto& it = grid[static_cast<size_t>(m) * n_exp + e];
            total_exp_bytes += it.body_bytes;
            max_h = std::max(max_h, it.heat);
        }
        if (max_h <= 0.0) {
            for (uint32_t e = 0u; e < n_exp; ++e) {
                auto& it = grid[static_cast<size_t>(m) * n_exp + e];
                it.heat = (it.body_bytes > 0ull) ? static_cast<double>(it.body_bytes) : 1.0;
            }
        }
    }
    plan.total_expert_bytes = total_exp_bytes;

    plan.owner_rank.assign(n_layers, std::vector<uint8_t>(n_exp, 0u));
    plan.resident_in_vram.assign(n_layers, std::vector<uint8_t>(n_exp, 0u));
    plan.rank_expert_counts.assign(world_size, 0u);
    plan.rank_vram_resident_counts.assign(world_size, 0u);
    plan.rank_host_spill_counts.assign(world_size, 0u);
    plan.rank_expert_bytes.assign(world_size, 0ull);
    plan.rank_vram_expert_bytes.assign(world_size, 0ull);
    plan.rank_total_vram_used_bytes.assign(world_size, fixed_gpu_bytes);
    plan.rank_heat_sums.assign(world_size, 0.0);

    std::vector<std::vector<double>>   layer_rank_heat(n_layers, std::vector<double>(world_size, 0.0));
    std::vector<std::vector<uint64_t>> layer_rank_bytes(n_layers, std::vector<uint64_t>(world_size, 0ull));

    if (world_size > 1u) {
        std::vector<uint64_t> global_bytes(world_size, 0ull);
        const double mean_global_bytes = std::max(1.0, static_cast<double>(total_exp_bytes) / world_size);

        for (uint32_t m = 0u; m < n_layers; ++m) {
            std::vector<uint32_t> order(n_exp);
            std::iota(order.begin(), order.end(), 0u);
            std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
                const auto& ia = grid[static_cast<size_t>(m) * n_exp + a];
                const auto& ib = grid[static_cast<size_t>(m) * n_exp + b];
                if (ia.heat != ib.heat) return ia.heat > ib.heat;
                if (ia.body_bytes != ib.body_bytes) return ia.body_bytes > ib.body_bytes;
                return a < b;
            });

            double   layer_heat_sum  = 0.0;
            uint64_t layer_bytes_sum = 0ull;
            for (uint32_t e = 0u; e < n_exp; ++e) {
                const auto& it = grid[static_cast<size_t>(m) * n_exp + e];
                layer_heat_sum  += it.heat;
                layer_bytes_sum += it.body_bytes;
            }
            const double mean_lh = std::max(1e-12, layer_heat_sum / world_size);
            const double mean_lb = std::max(1.0, static_cast<double>(layer_bytes_sum) / world_size);

            auto& lh = layer_rank_heat[m];
            auto& lb = layer_rank_bytes[m];

            // Phase 1: Capacity-bounded min-load greedy placement
            for (uint32_t e : order) {
                const auto& it = grid[static_cast<size_t>(m) * n_exp + e];

                bool any_fits = false;
                for (uint32_t r = 0u; r < world_size; ++r) {
                    if (global_bytes[r] + it.body_bytes <= cap_per_gpu) {
                        any_fits = true;
                        break;
                    }
                }

                uint32_t best_r     = 0u;
                double   best_score = std::numeric_limits<double>::infinity();
                for (uint32_t r = 0u; r < world_size; ++r) {
                    if (any_fits && (global_bytes[r] + it.body_bytes > cap_per_gpu)) {
                        continue;
                    }
                    const double h_ratio  = (lh[r] + it.heat) / mean_lh;
                    const double b_ratio  = static_cast<double>(lb[r] + it.body_bytes) / mean_lb;
                    const double gb_ratio = static_cast<double>(global_bytes[r] + it.body_bytes) / mean_global_bytes;
                    const double score    = 0.70 * h_ratio + 0.25 * b_ratio + 0.05 * gb_ratio;
                    if (score < best_score - 1e-15 ||
                        (std::fabs(score - best_score) <= 1e-15 &&
                         (lh[r] < lh[best_r] || (lh[r] == lh[best_r] && global_bytes[r] < global_bytes[best_r])))) {
                        best_score = score;
                        best_r     = r;
                    }
                }

                plan.owner_rank[m][e] = static_cast<uint8_t>(best_r);
                lh[best_r]           += it.heat;
                lb[best_r]           += it.body_bytes;
                global_bytes[best_r] += it.body_bytes;
            }

            // Phase 2: Per-layer capacity-bounded 1-opt move + 2-opt swap refinement
            uint64_t sum_gb = 0ull;
            for (uint32_t r = 0u; r < world_size; ++r) {
                sum_gb += global_bytes[r];
            }
            const double mean_gb_so_far = std::max(1.0, static_cast<double>(sum_gb) / world_size);

            auto eval_layer_cost = [&](const std::vector<double>& c_lh,
                                       const std::vector<uint64_t>& c_lb,
                                       const std::vector<uint64_t>& c_gb) noexcept -> double {
                double overflow = 0.0;
                double h_var    = 0.0;
                double b_var    = 0.0;
                double gb_var   = 0.0;
                double h_max    = 0.0;
                const double cap_d = std::max(1.0, static_cast<double>(cap_per_gpu));
                for (uint32_t r = 0u; r < world_size; ++r) {
                    if (cap_per_gpu > 0ull && c_gb[r] > cap_per_gpu) {
                        overflow += static_cast<double>(c_gb[r] - cap_per_gpu) / cap_d;
                    }
                    const double dh = (c_lh[r] - mean_lh) / mean_lh;
                    const double db = (static_cast<double>(c_lb[r]) - mean_lb) / mean_lb;
                    const double dg = (static_cast<double>(c_gb[r]) - mean_gb_so_far) / mean_gb_so_far;
                    h_max   = std::max(h_max, std::fabs(dh));
                    h_var  += dh * dh;
                    b_var  += db * db;
                    gb_var += dg * dg;
                }
                return 1e6 * overflow + 2.0 * h_max + h_var + 0.35 * b_var + 0.50 * gb_var;
            };

            double cur_cost = eval_layer_cost(lh, lb, global_bytes);
            for (int pass = 0; pass < 16; ++pass) {
                bool improved = false;

                // 1-opt single-expert moves
                for (uint32_t e = 0u; e < n_exp; ++e) {
                    const uint32_t ra = plan.owner_rank[m][e];
                    const auto& it = grid[static_cast<size_t>(m) * n_exp + e];
                    for (uint32_t rb = 0u; rb < world_size; ++rb) {
                        if (rb == ra) continue;
                        if (global_bytes[ra] <= cap_per_gpu && cap_per_gpu > 0ull &&
                            global_bytes[rb] + it.body_bytes > cap_per_gpu) {
                            continue;
                        }
                        lh[ra] -= it.heat;       lh[rb] += it.heat;
                        lb[ra] -= it.body_bytes; lb[rb] += it.body_bytes;
                        global_bytes[ra] -= it.body_bytes;
                        global_bytes[rb] += it.body_bytes;

                        const double cand_cost = eval_layer_cost(lh, lb, global_bytes);
                        if (cand_cost + 1e-12 < cur_cost) {
                            plan.owner_rank[m][e] = static_cast<uint8_t>(rb);
                            cur_cost = cand_cost;
                            improved = true;
                            break;
                        }
                        lh[ra] += it.heat;       lh[rb] -= it.heat;
                        lb[ra] += it.body_bytes; lb[rb] -= it.body_bytes;
                        global_bytes[ra] += it.body_bytes;
                        global_bytes[rb] -= it.body_bytes;
                    }
                }

                // 2-opt pairwise swaps across distinct ranks
                for (uint32_t e1 = 0u; e1 < n_exp; ++e1) {
                    uint32_t ra = plan.owner_rank[m][e1];
                    const auto& it1 = grid[static_cast<size_t>(m) * n_exp + e1];
                    for (uint32_t e2 = e1 + 1u; e2 < n_exp; ++e2) {
                        const uint32_t rb = plan.owner_rank[m][e2];
                        if (ra == rb) continue;
                        const auto& it2 = grid[static_cast<size_t>(m) * n_exp + e2];

                        const uint64_t new_ga = global_bytes[ra] - it1.body_bytes + it2.body_bytes;
                        const uint64_t new_gb = global_bytes[rb] - it2.body_bytes + it1.body_bytes;
                        if (cap_per_gpu > 0ull &&
                            global_bytes[ra] <= cap_per_gpu && global_bytes[rb] <= cap_per_gpu &&
                            (new_ga > cap_per_gpu || new_gb > cap_per_gpu)) {
                            continue;
                        }

                        lh[ra] = lh[ra] - it1.heat + it2.heat;
                        lh[rb] = lh[rb] - it2.heat + it1.heat;
                        lb[ra] = lb[ra] - it1.body_bytes + it2.body_bytes;
                        lb[rb] = lb[rb] - it2.body_bytes + it1.body_bytes;
                        global_bytes[ra] = new_ga;
                        global_bytes[rb] = new_gb;

                        const double cand_cost = eval_layer_cost(lh, lb, global_bytes);
                        if (cand_cost + 1e-12 < cur_cost) {
                            plan.owner_rank[m][e1] = static_cast<uint8_t>(rb);
                            plan.owner_rank[m][e2] = static_cast<uint8_t>(ra);
                            ra       = rb; // Keep `ra` synchronized with e1's updated rank!
                            cur_cost = cand_cost;
                            improved = true;
                        } else {
                            lh[ra] = lh[ra] + it1.heat - it2.heat;
                            lh[rb] = lh[rb] + it2.heat - it1.heat;
                            lb[ra] = lb[ra] + it1.body_bytes - it2.body_bytes;
                            lb[rb] = lb[rb] + it2.body_bytes - it1.body_bytes;
                            global_bytes[ra] = global_bytes[ra] - it2.body_bytes + it1.body_bytes;
                            global_bytes[rb] = global_bytes[rb] - it1.body_bytes + it2.body_bytes;
                        }
                    }
                }

                if (!improved) {
                    break;
                }
            }
        }

        // Phase 3: Global cross-layer byte & heat balance polish
        // Drives `max(global_bytes) <= cap_per_gpu` (when aggregate fits) and tightens
        // global byte skew below 0.25% while maintaining < 1.8% layer/global STRP skew.
        {
            for (int iter = 0; iter < 4096; ++iter) {
                uint32_t r_max = 0u;
                uint32_t r_min = 0u;
                for (uint32_t r = 1u; r < world_size; ++r) {
                    if (global_bytes[r] > global_bytes[r_max]) r_max = r;
                    if (global_bytes[r] < global_bytes[r_min]) r_min = r;
                }
                const bool need_cap_fix =
                    (cap_per_gpu > 0ull) &&
                    (total_exp_bytes <= static_cast<uint64_t>(world_size) * cap_per_gpu) &&
                    (global_bytes[r_max] > cap_per_gpu) &&
                    (global_bytes[r_min] < cap_per_gpu);
                const bool need_skew_polish =
                    compute_max_rel_skew_pct_u64(global_bytes) > 0.25;
                if (!need_cap_fix && !need_skew_polish) {
                    break;
                }

                const uint64_t cur_gap = global_bytes[r_max] - global_bytes[r_min];
                if (cur_gap == 0ull) {
                    break;
                }

                double   best_skew    = 1e9;
                int32_t  best_m       = -1;
                uint32_t best_e1      = 0u;
                uint32_t best_e2      = 0u;
                bool     best_is_move = false;

                for (uint32_t m = 0u; m < n_layers; ++m) {
                    for (uint32_t e = 0u; e < n_exp; ++e) {
                        if (plan.owner_rank[m][e] != r_max) continue;
                        const auto& it = grid[static_cast<size_t>(m) * n_exp + e];
                        if (it.body_bytes == 0ull || it.body_bytes >= cur_gap) continue;
                        if (!need_cap_fix && cap_per_gpu > 0ull &&
                            global_bytes[r_min] + it.body_bytes > cap_per_gpu) {
                            continue;
                        }
                        if (need_cap_fix && global_bytes[r_min] + it.body_bytes > cap_per_gpu) {
                            continue;
                        }
                        auto cand_lh = layer_rank_heat[m];
                        cand_lh[r_max] -= it.heat;
                        cand_lh[r_min] += it.heat;
                        const double sk = compute_max_rel_skew_pct(cand_lh);
                        if (sk < 1.8 && sk < best_skew) {
                            best_skew    = sk;
                            best_m       = static_cast<int32_t>(m);
                            best_e1      = e;
                            best_is_move = true;
                        }
                    }
                    for (uint32_t e1 = 0u; e1 < n_exp; ++e1) {
                        if (plan.owner_rank[m][e1] != r_max) continue;
                        const auto& it1 = grid[static_cast<size_t>(m) * n_exp + e1];
                        for (uint32_t e2 = 0u; e2 < n_exp; ++e2) {
                            if (plan.owner_rank[m][e2] != r_min) continue;
                            const auto& it2 = grid[static_cast<size_t>(m) * n_exp + e2];
                            if (it1.body_bytes <= it2.body_bytes) continue;
                            const uint64_t delta = it1.body_bytes - it2.body_bytes;
                            if (delta >= cur_gap) continue;
                            if (cap_per_gpu > 0ull && global_bytes[r_min] + delta > cap_per_gpu &&
                                (need_cap_fix || global_bytes[r_min] <= cap_per_gpu)) {
                                continue;
                            }
                            auto cand_lh = layer_rank_heat[m];
                            cand_lh[r_max] = cand_lh[r_max] - it1.heat + it2.heat;
                            cand_lh[r_min] = cand_lh[r_min] - it2.heat + it1.heat;
                            const double sk = compute_max_rel_skew_pct(cand_lh);
                            if (sk < 1.8 && sk < best_skew) {
                                best_skew    = sk;
                                best_m       = static_cast<int32_t>(m);
                                best_e1      = e1;
                                best_e2      = e2;
                                best_is_move = false;
                            }
                        }
                    }
                }

                if (best_m < 0) {
                    break;
                }
                const uint32_t m = static_cast<uint32_t>(best_m);
                if (best_is_move) {
                    const auto& it = grid[static_cast<size_t>(m) * n_exp + best_e1];
                    plan.owner_rank[m][best_e1] = static_cast<uint8_t>(r_min);
                    layer_rank_heat[m][r_max]  -= it.heat;
                    layer_rank_heat[m][r_min]  += it.heat;
                    layer_rank_bytes[m][r_max] -= it.body_bytes;
                    layer_rank_bytes[m][r_min] += it.body_bytes;
                    global_bytes[r_max]        -= it.body_bytes;
                    global_bytes[r_min]        += it.body_bytes;
                } else {
                    const auto& it1 = grid[static_cast<size_t>(m) * n_exp + best_e1];
                    const auto& it2 = grid[static_cast<size_t>(m) * n_exp + best_e2];
                    plan.owner_rank[m][best_e1] = static_cast<uint8_t>(r_min);
                    plan.owner_rank[m][best_e2] = static_cast<uint8_t>(r_max);
                    layer_rank_heat[m][r_max]   = layer_rank_heat[m][r_max] - it1.heat + it2.heat;
                    layer_rank_heat[m][r_min]   = layer_rank_heat[m][r_min] - it2.heat + it1.heat;
                    layer_rank_bytes[m][r_max]  = layer_rank_bytes[m][r_max] - it1.body_bytes + it2.body_bytes;
                    layer_rank_bytes[m][r_min]  = layer_rank_bytes[m][r_min] - it2.body_bytes + it1.body_bytes;
                    global_bytes[r_max]         = global_bytes[r_max] - it1.body_bytes + it2.body_bytes;
                    global_bytes[r_min]         = global_bytes[r_min] - it2.body_bytes + it1.body_bytes;
                }
            }
        }
    } else {
        for (uint32_t m = 0u; m < n_layers; ++m) {
            for (uint32_t e = 0u; e < n_exp; ++e) {
                const auto& it = grid[static_cast<size_t>(m) * n_exp + e];
                layer_rank_heat[m][0]  += it.heat;
                layer_rank_bytes[m][0] += it.body_bytes;
            }
        }
    }

    // Populate rank summaries & exact per-rank VRAM residency
    std::vector<std::vector<size_t>> owned_by_rank(world_size);
    for (uint32_t m = 0u; m < n_layers; ++m) {
        for (uint32_t e = 0u; e < n_exp; ++e) {
            const uint32_t r = plan.owner_rank[m][e];
            const size_t gidx = static_cast<size_t>(m) * n_exp + e;
            const auto& it = grid[gidx];
            owned_by_rank[r].push_back(gidx);
            ++plan.rank_expert_counts[r];
            plan.rank_expert_bytes[r] += it.body_bytes;
            plan.rank_heat_sums[r]    += it.heat;
        }
        plan.max_layer_heat_skew_pct = std::max(
            plan.max_layer_heat_skew_pct, compute_max_rel_skew_pct(layer_rank_heat[m])
        );
        plan.max_layer_byte_skew_pct = std::max(
            plan.max_layer_byte_skew_pct, compute_max_rel_skew_pct_u64(layer_rank_bytes[m])
        );
    }

    plan.global_heat_skew_pct  = compute_max_rel_skew_pct(plan.rank_heat_sums);
    plan.max_strp_heat_skew_pct = std::max(plan.global_heat_skew_pct, plan.max_layer_heat_skew_pct);
    plan.max_byte_skew_pct     = compute_max_rel_skew_pct_u64(plan.rank_expert_bytes);

    bool all_resident = true;
    for (uint32_t r = 0u; r < world_size; ++r) {
        auto& vec = owned_by_rank[r];
        std::sort(vec.begin(), vec.end(), [&](size_t a, size_t b) {
            if (grid[a].heat != grid[b].heat) return grid[a].heat > grid[b].heat;
            if (grid[a].body_bytes != grid[b].body_bytes) return grid[a].body_bytes < grid[b].body_bytes;
            return a < b;
        });

        uint64_t used_exp_vram = 0ull;
        for (size_t gidx : vec) {
            const auto& it = grid[gidx];
            if (used_exp_vram + it.body_bytes <= cap_per_gpu) {
                plan.resident_in_vram[it.moe_slot][it.expert_id] = 1u;
                used_exp_vram += it.body_bytes;
                ++plan.rank_vram_resident_counts[r];
            } else {
                plan.resident_in_vram[it.moe_slot][it.expert_id] = 0u;
                ++plan.rank_host_spill_counts[r];
                all_resident = false;
            }
        }
        plan.rank_vram_expert_bytes[r]     = used_exp_vram;
        plan.rank_total_vram_used_bytes[r] = fixed_gpu_bytes + used_exp_vram;
    }

    plan.zero_pcie_miss_all_vram = all_resident;
    plan.fits_100pct_vram        = all_resident;
    plan.ok                      = true;
    return plan;
}

// -----------------------------------------------------------------------------
// 2. `LatentEpTransport`
