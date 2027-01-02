// iq: moe_tc_kq_w64_launch.cuh - launch_moe_w64_tc_kq

#pragma once

static int launch_moe_w64_tc_kq(
    const NativeExpertLayout& L, const unsigned long long* grp_ptr, const int32_t* grp_start,
    const int32_t* n_groups, const int32_t* ent_dst, const int32_t* ent_tok,
    int64_t cap_groups, int64_t cap_entries, const block_q8_1* X, void* scratch, float* out,
    bool hot_cold_ok, cudaStream_t s,
    const int32_t** cold_count_out = nullptr, const int32_t** cold_idx_out = nullptr,
    bool* kqp_bucketed_out = nullptr) {
    if (kqp_bucketed_out != nullptr) *kqp_bucketed_out = false;
    if (cap_entries < 32 || cap_entries > 4095 || cap_groups <= 0 || cap_groups > 1024) return 0;   // KQP-TAKE: the tile builder keeps at most 1024 groups (ng_ovf); more would leave experts uncomputed while this returns 1
    if (L.had_block != 0 || L.tail_off != 0 || (L.n_embd % 256) != 0 || (L.n_ff % 256) != 0) return 0;
    if ((L.up_off & 15u) != 0 || (L.down_off & 15u) != 0) return 0;
    int sm_cnt = 1;
    // STRATA_SM120_PERF=1 sets STRATA_EXP_MODE=8 at startup; allow default auto-dispatch when exp_mode() == 8!
    int mode = moe_w64_tc_mode(sm_cnt, exp_mode() == 8);
    (void) sm_cnt;
    if (mode <= 0) return 0;
    // Mode 10 (0-ULP exact multiplicity-bucketed INT8 TC) targets Qwen4's N=2048, I=512 geometry; on other geometries
    // fall back cleanly to mode 1 (wide All-TC for Q4_K/Q5_K/Q6_K) when hot_cold_ok or non-2048/512.
    if (mode == 10 && (L.n_embd != 2048 || L.n_ff != 512)) mode = 1;
    const bool exact_0ulp = (mode == 10 || mode == 11);
    const bool kqp_ext = (mode == 8 || mode == 9 || exact_0ulp);
    if (!moe_w64_tc_type_ok(L.gu_type, kqp_ext) || !moe_w64_tc_type_ok(L.d_type, kqp_ext)) return 0;
    if (exact_0ulp && (L.n_embd != 2048 || L.n_ff != 512)) return 0;
    // mode=1/2: 1-launch All-TC (Q4_K/Q5_K/Q6_K) at T>=32/48;
    // mode=3/4: all-TC GU + hybQ6 Down at T>=32/48;
    // mode=5/6: Hot/Cold cnt>=9 disjoint split (hot TC + compact cold-group descriptor DP4A) at T>=32/48;
    // mode=7:   Hot/Cold cnt>=9 disjoint split at T>=32 with hybQ6;
    // mode=8:   KQP fast multiplicity-bucketed (m=1..tc_min-1 DP4A / m>=tc_min TC) for T>=8 across 10,11,12,13,14,23,42;
    // mode=9:   KQP fast All-TC (m>=1 TC) for T>=8 across 10,11,12,13,14,23,42;
    // mode=10:  KQP EXACT 0-ULP multiplicity-bucketed (tc_min=4 default) for T>=4..128 across 10,11,12,13,14,23,42;
    // mode=11:  KQP EXACT 0-ULP All-TC (m>=1 TC) for T>=4..128 across 10,11,12,13,14,23,42.
    const char* tc_min_env = std::getenv("STRATA_KQP_PARALLEL_MOE_TC_MIN");
    const bool tc_min_set = (tc_min_env != nullptr && tc_min_env[0] != '\0');
    // In fast auto mode, Q3_K (type 11) stays on compact DP4A (measured -2.2% faster than Q3_K TC at U=211, T=64),
    // while Q2_K/Q2_0/IQ4_XS/Q4_K/Q5_K/Q6_K take Swap-AB INT8 TC (-4.5% to -20.0%).
    const bool q3k_auto_dp4a = (mode == 8) && (L.gu_type == 11 || L.d_type == 11) && !tc_min_set;
    const auto is_fast_g8 = [](int t) { return t == kW64TcIQ4XS || t == kW64TcQ2K || t == kW64TcQ2_0; };
    const bool exact_all_tc = (mode == 10) && !tc_min_set && is_fast_g8(L.gu_type) && is_fast_g8(L.d_type);
    const bool exact_gu_dp4a = (mode == 10) && !tc_min_set &&
                               (L.gu_type == kW64TcQ4K || L.gu_type == kW64TcQ5K || L.gu_type == kW64TcQ6K);
    const bool hot_only = (mode >= 5 && mode != 9 && mode != 11) && !exact_all_tc;
    if (hot_only && !hot_cold_ok) return 0;
    const int min_ent = exact_0ulp ? (tc_min_set ? 32 : 192) : (kqp_ext ? 64 : ((mode == 2 || mode == 4 || mode == 6) ? 384 : 256));
    if (cap_entries < min_ent) return 0;

    const size_t f = (size_t) cap_entries * (size_t) L.n_ff * sizeof(float);
    const size_t fa = (f + 255u) & ~(size_t) 255u;
    int min_cnt = 1;
    if (mode == 10) {
        if (tc_min_set) {
            min_cnt = std::atoi(tc_min_env) < 1 ? 1 : std::atoi(tc_min_env);
        } else if (exact_all_tc) {
            min_cnt = 1;      // IQ4_XS/Q2_K/Q2_0 pairs (23/40 GSQ-RCO-Q4_K_S layers): single-launch 0-ULP All-TC (-12%..-14%)
        } else if (exact_gu_dp4a) {
            min_cnt = 9999;   // Q4_K/Q5_K/Q6_K GU (3/40 layers): compact DP4A stays faster than 32-MMA m16n8k16 GU
        } else {
            min_cnt = 4;      // (IQ4_XS, Q4_K) 10/40 & (Q3_K, IQ4_XS) 4/40: bucketed 0-ULP TC at cnt>=4 (-7%..-12%)
        }
    } else if (mode == 8) {
        min_cnt = q3k_auto_dp4a ? 9999 : strata::core::kqp_parallel_moe_tc_min();
    } else {
        min_cnt = hot_only ? 9 : 1;
    }
    // Phase 2C safety fix: always size max_tiles = cap_entries so lowering min_cnt (e.g., 256 groups of 2 at T=64)
    // can NEVER overflow tile_desc[].
    const int max_tiles = (int) cap_entries;
    const size_t desc_bytes = ((size_t) max_tiles * sizeof(uint32_t) + 15u) & ~(size_t) 15u;
    const size_t cold_bytes = hot_only ? ((size_t) cap_groups * sizeof(int32_t)) : 0u;
    if (16u + desc_bytes + cold_bytes > 3u * fa) return 0;

    int32_t* total_ntiles = reinterpret_cast<int32_t*>(scratch);
    int32_t* total_ncold = hot_only ? (total_ntiles + 1) : nullptr;
    int32_t* overflow_flag = total_ntiles + 2;
    uint32_t* tile_desc = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(scratch) + 16u);
    int32_t* cold_grp_idx = hot_only ? reinterpret_cast<int32_t*>(static_cast<uint8_t*>(scratch) + 16u + desc_bytes) : nullptr;
    block_q8_1* hq = reinterpret_cast<block_q8_1*>(static_cast<uint8_t*>(scratch) + 3u * fa);

    if (cold_count_out != nullptr) *cold_count_out = total_ncold;
    if (cold_idx_out != nullptr) *cold_idx_out = cold_grp_idx;
    if (kqp_bucketed_out != nullptr) *kqp_bucketed_out = (mode == 8 || mode == 10);

    // CUDA-Graph-safe compact persistent grid.y (bounded <= 256 for All-TC, <= 128 for bucketed/hot):
    // handles any total_ntiles up to max_tiles via grid-strided loop while slashing empty CTAs!
    const int grid_y = hot_only ? (max_tiles < 128 ? max_tiles : 128)
                                : (max_tiles < 256 ? max_tiles : 256);
    const dim3 grid_gu((unsigned) (L.n_ff >> 5), (unsigned) grid_y);
    const dim3 grid_dn((unsigned) (L.n_embd >> 6), (unsigned) grid_y);

    const int tile_n = exact_0ulp ? kW64TcExactBN : kW64TcBN;
    launch_pdl(moe_tc_kq_build_tiles_kernel, dim3(1), dim3(512), 0, s,
               grp_start, n_groups, total_ntiles, tile_desc, total_ncold, cold_grp_idx, overflow_flag,
               (int) cap_groups, max_tiles, min_cnt, tile_n);

    // If min_cnt > cap_entries (e.g. STRATA_KQP_PARALLEL_MOE_TC_MIN=9999 for DP4A-only exact), skip launching empty TC grids!
    const bool skip_tc = (hot_only && min_cnt > (int) cap_entries);
    if (!skip_tc) {
        if (exact_0ulp) {
            switch (L.gu_type) {
                case kW64TcQ2K:
                    launch_pdl(moe_tc_kq_gu_exact_g8_kernel<kW64TcQ2K>, grid_gu, dim3(128), 0, s,
                               grp_ptr, ent_tok, total_ntiles, tile_desc, X, L, hq);
                    break;
                case kW64TcQ3K:
                    launch_pdl(moe_tc_kq_gu_exact_g8_kernel<kW64TcQ3K>, grid_gu, dim3(128), 0, s,
                               grp_ptr, ent_tok, total_ntiles, tile_desc, X, L, hq);
                    break;
                case kW64TcQ4K:
                    launch_pdl(moe_tc_kq_gu_exact_kernel<kW64TcQ4K>, grid_gu, dim3(128), 0, s,
                               grp_ptr, ent_tok, total_ntiles, tile_desc, X, L, hq);
                    break;
                case kW64TcQ5K:
                    launch_pdl(moe_tc_kq_gu_exact_kernel<kW64TcQ5K>, grid_gu, dim3(128), 0, s,
                               grp_ptr, ent_tok, total_ntiles, tile_desc, X, L, hq);
                    break;
#ifdef STRATA_Q6K_EXPERTS
                case kW64TcQ6K:
                    launch_pdl(moe_tc_kq_gu_exact_kernel<kW64TcQ6K>, grid_gu, dim3(128), 0, s,
                               grp_ptr, ent_tok, total_ntiles, tile_desc, X, L, hq);
                    break;
#endif
                case kW64TcIQ4XS:
                    launch_pdl(moe_tc_kq_gu_exact_g8_kernel<kW64TcIQ4XS>, grid_gu, dim3(128), 0, s,
                               grp_ptr, ent_tok, total_ntiles, tile_desc, X, L, hq);
                    break;
                case kW64TcQ2_0:
                    launch_pdl(moe_tc_kq_gu_exact_g8_kernel<kW64TcQ2_0>, grid_gu, dim3(128), 0, s,
                               grp_ptr, ent_tok, total_ntiles, tile_desc, X, L, hq);
                    break;
                default: return 0;
            }
        } else {
            switch (L.gu_type) {
                case kW64TcQ2K:
                    launch_pdl(moe_tc_kq_gu_kernel<kW64TcQ2K>, grid_gu, dim3(128), 0, s,
                               grp_ptr, ent_tok, total_ntiles, tile_desc, X, L, hq);
                    break;
                case kW64TcQ3K:
                    launch_pdl(moe_tc_kq_gu_kernel<kW64TcQ3K>, grid_gu, dim3(128), 0, s,
                               grp_ptr, ent_tok, total_ntiles, tile_desc, X, L, hq);
                    break;
                case kW64TcQ4K:
                    launch_pdl(moe_tc_kq_gu_kernel<kW64TcQ4K>, grid_gu, dim3(128), 0, s,
                               grp_ptr, ent_tok, total_ntiles, tile_desc, X, L, hq);
                    break;
                case kW64TcQ5K:
                    launch_pdl(moe_tc_kq_gu_kernel<kW64TcQ5K>, grid_gu, dim3(128), 0, s,
                               grp_ptr, ent_tok, total_ntiles, tile_desc, X, L, hq);
                    break;
#ifdef STRATA_Q6K_EXPERTS
                case kW64TcQ6K:
                    launch_pdl(moe_tc_kq_gu_kernel<kW64TcQ6K>, grid_gu, dim3(128), 0, s,
                               grp_ptr, ent_tok, total_ntiles, tile_desc, X, L, hq);
                    break;
#endif
                case kW64TcIQ4XS:
                    launch_pdl(moe_tc_kq_gu_kernel<kW64TcIQ4XS>, grid_gu, dim3(128), 0, s,
                               grp_ptr, ent_tok, total_ntiles, tile_desc, X, L, hq);
                    break;
                case kW64TcQ2_0:
                    launch_pdl(moe_tc_kq_gu_kernel<kW64TcQ2_0>, grid_gu, dim3(128), 0, s,
                               grp_ptr, ent_tok, total_ntiles, tile_desc, X, L, hq);
                    break;
                default: return 0;
            }
        }
    }

    if ((mode == 3 || mode == 4 || mode == 7) && L.d_type == kW64TcQ6K) return hot_only ? 4 : 2;

    if (!skip_tc) {
        if (exact_0ulp) {
            switch (L.d_type) {
                case kW64TcQ2K:
                    launch_pdl(moe_tc_kq_down_exact_g8_kernel<kW64TcQ2K>, grid_dn, dim3(128), 0, s,
                               grp_ptr, ent_dst, total_ntiles, tile_desc, hq, L, out);
                    break;
                case kW64TcQ3K:
                    launch_pdl(moe_tc_kq_down_exact_g8_kernel<kW64TcQ3K>, grid_dn, dim3(128), 0, s,
                               grp_ptr, ent_dst, total_ntiles, tile_desc, hq, L, out);
                    break;
                case kW64TcQ4K:
                    launch_pdl(moe_tc_kq_down_exact_kernel<kW64TcQ4K>, grid_dn, dim3(128), 0, s,
                               grp_ptr, ent_dst, total_ntiles, tile_desc, hq, L, out);
                    break;
                case kW64TcQ5K:
                    launch_pdl(moe_tc_kq_down_exact_kernel<kW64TcQ5K>, grid_dn, dim3(128), 0, s,
                               grp_ptr, ent_dst, total_ntiles, tile_desc, hq, L, out);
                    break;
#ifdef STRATA_Q6K_EXPERTS
                case kW64TcQ6K:
                    launch_pdl(moe_tc_kq_down_exact_kernel<kW64TcQ6K>, grid_dn, dim3(128), 0, s,
                               grp_ptr, ent_dst, total_ntiles, tile_desc, hq, L, out);
                    break;
#endif
                case kW64TcIQ4XS:
                    launch_pdl(moe_tc_kq_down_exact_g8_kernel<kW64TcIQ4XS>, grid_dn, dim3(128), 0, s,
                               grp_ptr, ent_dst, total_ntiles, tile_desc, hq, L, out);
                    break;
                case kW64TcQ2_0:
                    launch_pdl(moe_tc_kq_down_exact_g8_kernel<kW64TcQ2_0>, grid_dn, dim3(128), 0, s,
                               grp_ptr, ent_dst, total_ntiles, tile_desc, hq, L, out);
                    break;
                default: return 0;
            }
        } else {
            switch (L.d_type) {
                case kW64TcQ2K:
                    launch_pdl(moe_tc_kq_down_kernel<kW64TcQ2K>, grid_dn, dim3(128), 0, s,
                               grp_ptr, ent_dst, total_ntiles, tile_desc, hq, L, out);
                    break;
                case kW64TcQ3K:
                    launch_pdl(moe_tc_kq_down_kernel<kW64TcQ3K>, grid_dn, dim3(128), 0, s,
                               grp_ptr, ent_dst, total_ntiles, tile_desc, hq, L, out);
                    break;
                case kW64TcQ4K:
                    launch_pdl(moe_tc_kq_down_kernel<kW64TcQ4K>, grid_dn, dim3(128), 0, s,
                               grp_ptr, ent_dst, total_ntiles, tile_desc, hq, L, out);
                    break;
                case kW64TcQ5K:
                    launch_pdl(moe_tc_kq_down_kernel<kW64TcQ5K>, grid_dn, dim3(128), 0, s,
                               grp_ptr, ent_dst, total_ntiles, tile_desc, hq, L, out);
                    break;
#ifdef STRATA_Q6K_EXPERTS
                case kW64TcQ6K:
                    launch_pdl(moe_tc_kq_down_kernel<kW64TcQ6K>, grid_dn, dim3(128), 0, s,
                               grp_ptr, ent_dst, total_ntiles, tile_desc, hq, L, out);
                    break;
#endif
                case kW64TcIQ4XS:
                    launch_pdl(moe_tc_kq_down_kernel<kW64TcIQ4XS>, grid_dn, dim3(128), 0, s,
                               grp_ptr, ent_dst, total_ntiles, tile_desc, hq, L, out);
                    break;
                case kW64TcQ2_0:
                    launch_pdl(moe_tc_kq_down_kernel<kW64TcQ2_0>, grid_dn, dim3(128), 0, s,
                               grp_ptr, ent_dst, total_ntiles, tile_desc, hq, L, out);
                    break;
                default: return 0;
            }
        }
    }
    return hot_only ? 3 : 1;
}

}  // namespace
