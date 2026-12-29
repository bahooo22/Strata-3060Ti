// qsa: qsa_decode_attn - the public qsa_decode_attn_slots.

#pragma once

bool qsa_decode_attn_slots(const float* q, const QsaAttnSlotPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return true;
    if (n_q > kQsaAttnMaxSlots) return false;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !steps) {
        std::fprintf(stderr, "qsa_decode_attn_slots: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    static const bool batch64 = [] {
        const char* v = std::getenv("STRATA_QSA_ATTN_BATCH64");
        if (!v || !*v) {
            if (strata::core::r9700_q4_active() || strata::core::kqp_parallel_active() || strata::core::kqp_amd_batch())
                return true;
        }
        return strata::program::batch_window_planner::qsa_attn_batch64_wanted(
            v && v[0] == '1' && v[1] == '\0', strata::program::batch_window_planner::planner_enabled());
    }();
    // The compact descriptor does not carry upstream's optional FP8 flag.
    bool fp8 = false;
    for (int64_t z = 0; z < n_q; ++z) fp8 |= qsa_pools_fp8(pools.p[z]);
    const int group = batch64 && !fp8 ? 64 : kLegacyAttnSlots;
    if (n_q > group) {
        const size_t stride = (size_t) qsa_decode_attn_scratch_floats(cap, s);
        for (int64_t base = 0; base < n_q; base += group) {
            const int count = (int) std::min<int64_t>(group, n_q - base);
            QsaAttnSlotPools sub{};
            for (int i = 0; i < count; ++i) sub.p[i] = pools.p[base + i];
            if (!qsa_decode_attn_slots(q + (size_t)base * s.n_head * HD, sub, ids + (size_t)base * cap,
                    steps + (size_t)base * kStepCount, cap, s, scratch + (size_t)base * stride,
                    attn + (size_t)base * s.n_head * HD, count, stream)) {
                for (int i = 0; i < count; ++i) {
                    const size_t row = (size_t)base + i;
                    qsa_decode_attn_batch(q + row * s.n_head * HD, pools.p[row], ids + row * cap,
                        steps + row * kStepCount, cap, s, scratch + row * stride, attn + row * s.n_head * HD, 1, stream);
                }
            }
        }
        return true;
    }
    const int kv_mode = attn_kernel_mode(pools.p[0]);
    for (int64_t z = 0; z < n_q; ++z) {
        if (!pools.p[z].page_table) {
            std::fprintf(stderr, "qsa_decode_attn_slots: missing page table\n");
            std::exit(1);
        }
        if (attn_kernel_mode(pools.p[z]) != kv_mode) return false;
    }
    const bool lane_cell = lane_cell_attn() && kv_mode != kKvModeFp8 && kv_mode != kKvModeBf16;   // fp8/bf16: warp scoring (see launch_chunks_batch)
#if defined(STRATA_ATTN_PRE75_BUILT)
    bool use_pre75 = false;
    if (!lane_cell && pre75_attn()) {
        if (!pre75_slots_on()) return false;
        use_pre75 = true;
    }
#endif
#if defined(STRATA_HIP_GFX906)
    static const bool query_swizzle = [] {
        const char* v = std::getenv("STRATA_GFX906_ATTN_QUERY_SWIZZLE"); return v && v[0] == '1';
    }();
    if (query_swizzle && !lane_cell && kv_mode == 1 && query_swizzle_gfx906_device()) return false;
#endif
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    static const bool r97_r12_use = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_ATTN_R12", true);
    const bool use64 = batch64 && (n_q > kLegacyAttnSlots || (r97_r12_use && strata::core::r9700_q4_active() && n_q >= 8));
#else
    const bool use64 = batch64 && n_q > kLegacyAttnSlots;
#endif
    QsaAttnLegacySlots legacy{};
    QsaAttnSlotPtrs64 compact{};
    compact.storage=pools.p[0].storage;
    for(int64_t i=1;i<n_q;++i)if(pools.p[i].storage!=compact.storage)return false;
    for (int64_t z = 0; z < n_q; ++z) {
        const auto& p = pools.p[z];
        if (!use64) { legacy.p[z] = p; continue; }
        auto& d = compact.p[z];
        d.k = (kv_mode == 0 || kv_mode == kKvModeBf16) ? (const void*)p.k_pool : kv_mode == 2 ? (const void*)p.k_q4 : (const void*)p.k_q;
        d.v = (kv_mode == 0 || kv_mode == kKvModeBf16) ? (const void*)p.v_pool
            : (kv_mode == 1 || kv_mode == kKvModeFp8) ? (const void*)p.v_q : (const void*)p.v_q4;
        d.ks = p.k_scale; d.vs = p.v_scale; d.pages = p.page_table;
    }
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
    cudaStream_t st = (cudaStream_t) stream;
#if defined(STRATA_ATTN_PRE75_BUILT)
    if (use_pre75) {
        const int pm = attn_pre75_pipe_mode();
        bool all_fp8 = fp8;
        if (fp8) {
            for (int64_t z = 0; z < n_q; ++z) all_fp8 &= qsa_pools_fp8(pools.p[z]);
        }
        if (pm != 0 && (!fp8 || (all_fp8 && !use64))) {
            launch_pre75_pipe_slots(kv_mode, use64, all_fp8, attn_pre75_pipe_use_lookahead(pm),
                                    attn_pre75_pipe_skip_dead_writes(pm, attn_merge_v2() != 0) ? 1 : 0, grid, st, q,
                                    legacy, compact, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc,
                                    part_m, part_l, n_chunks, (int) cap, stride);
        } else {
#if defined(__HIPCC__)
#define STRATA_ATTN_SLOTS_PRE75(M) do { if (use64) launch_pdl(attn_chunk_slots64_pre75_kernel<M, 8, true>, grid, dim3(THREADS), 0, st, q, compact, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride); else launch_pdl(attn_chunk_slots_pre75_kernel<M, 8, true>, grid, dim3(THREADS), 0, st, q, legacy, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride); } while (0)
#else
#define STRATA_ATTN_SLOTS_PRE75(M) do { if (use64) launch_pdl(attn_chunk_slots64_pre75_kernel<M, 2, false>, grid, dim3(THREADS), 0, st, q, compact, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride); else launch_pdl(attn_chunk_slots_pre75_kernel<M, 2, false>, grid, dim3(THREADS), 0, st, q, legacy, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride); } while (0)
#endif
        if (kv_mode == 3) STRATA_ATTN_SLOTS_PRE75(3);
        else if (kv_mode == 2) STRATA_ATTN_SLOTS_PRE75(2);
        else if (kv_mode == 1) STRATA_ATTN_SLOTS_PRE75(1);
#if defined(STRATA_KV_FP8)
        else if (kv_mode == kKvModeFp8) STRATA_ATTN_SLOTS_PRE75(kKvModeFp8);
#endif
        else if (kv_mode == kKvModeBf16) STRATA_ATTN_SLOTS_PRE75(kKvModeBf16);
        else STRATA_ATTN_SLOTS_PRE75(0);
#undef STRATA_ATTN_SLOTS_PRE75
        }
    } else
#endif
    {
#define STRATA_ATTN_SLOTS(M, LC) do { if (use64) launch_pdl(attn_chunk_slots64_kernel<M, LC>, grid, dim3(THREADS), 0, st, q, compact, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride); else launch_pdl(attn_chunk_slots_kernel<M, LC>, grid, dim3(THREADS), 0, st, q, legacy, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride); } while (0)
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
        static const bool r97_slots_wmma = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_ATTN_SLOTS_WMMA", false);
        static const int r97_slots_splits_env = strata::core::r9700_q4_env_int("STRATA_R9700_Q4_ATTN_SLOTS_SPLITS", 0);
        if (use64 && r97_slots_wmma && kv_mode != kKvModeFp8 && kv_mode != kKvModeBf16 && strata::core::r9700_q4_active() && !strata::core::r9700_q4_exact() &&
            n_q >= 8 && cap >= 256) {
            const int want_sp = (r97_slots_splits_env > 0) ? r97_slots_splits_env
                                : (n_q >= 32 ? 4 : (n_q >= 16 ? 8 : 16));
            const int n_splits = std::max(1, std::min(want_sp, n_chunks));
            float* sp_acc = scratch;
            float* sp_m = scratch + (size_t) n_splits * s.n_head * HD;
            float* sp_l = sp_m + (size_t) n_splits * s.n_head;
            const dim3 wgrid((unsigned) n_q, (unsigned) s.n_head_kv, (unsigned) n_splits);
            if (kv_mode == 3)      attn_flash_wmma_slots64_r97_kernel<3><<<wgrid, dim3(THREADS), 0, st>>>(q, compact, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, sp_acc, sp_m, sp_l, n_splits, (int) cap, stride);
            else if (kv_mode == 2) attn_flash_wmma_slots64_r97_kernel<2><<<wgrid, dim3(THREADS), 0, st>>>(q, compact, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, sp_acc, sp_m, sp_l, n_splits, (int) cap, stride);
            else if (kv_mode == 1) attn_flash_wmma_slots64_r97_kernel<1><<<wgrid, dim3(THREADS), 0, st>>>(q, compact, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, sp_acc, sp_m, sp_l, n_splits, (int) cap, stride);
            else                   attn_flash_wmma_slots64_r97_kernel<0><<<wgrid, dim3(THREADS), 0, st>>>(q, compact, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, sp_acc, sp_m, sp_l, n_splits, (int) cap, stride);
            attn_merge_splits_slots64_r97_kernel<<<dim3((unsigned) s.n_head, (unsigned) n_q), dim3(HD), 0, st>>>(
                sp_acc, sp_m, sp_l, n_splits, attn, stride);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) {
                std::fprintf(stderr, "qsa_decode_attn_slots(wmma): %s\n", cudaGetErrorString(e));
                std::exit(1);
            }
            return true;
        }
        static const bool r97_r12 = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_ATTN_R12", true);
        if (use64 && r97_r12 && kv_mode != kKvModeFp8 && kv_mode != kKvModeBf16 && strata::core::r9700_q4_active() && n_q >= 8) {
            if (kv_mode == 3)      attn_chunk_slots64_r97_kernel<3><<<grid, dim3(THREADS), 0, st>>>(q, compact, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            else if (kv_mode == 2) attn_chunk_slots64_r97_kernel<2><<<grid, dim3(THREADS), 0, st>>>(q, compact, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            else if (kv_mode == 1) attn_chunk_slots64_r97_kernel<1><<<grid, dim3(THREADS), 0, st>>>(q, compact, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
            else                   attn_chunk_slots64_r97_kernel<0><<<grid, dim3(THREADS), 0, st>>>(q, compact, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        } else
#endif
        if (lane_cell) {
            if (kv_mode == 3) STRATA_ATTN_SLOTS(3, true);
            else if (kv_mode == 2) STRATA_ATTN_SLOTS(2, true);
            else if (kv_mode == 1) STRATA_ATTN_SLOTS(1, true);
            else STRATA_ATTN_SLOTS(0, true);
        } else {
            if (kv_mode == 3) STRATA_ATTN_SLOTS(3, false);
            else if (kv_mode == 2) STRATA_ATTN_SLOTS(2, false);
            else if (kv_mode == 1) STRATA_ATTN_SLOTS(1, false);
#if defined(STRATA_KV_FP8)
            else if (kv_mode == kKvModeFp8) STRATA_ATTN_SLOTS(kKvModeFp8, false);
#endif
            else if (kv_mode == kKvModeBf16) STRATA_ATTN_SLOTS(kKvModeBf16, false);
            else STRATA_ATTN_SLOTS(0, false);
        }
#undef STRATA_ATTN_SLOTS
    }
    launch_merge(attn_merge_v2(), part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head,
                 (unsigned) n_q, st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_slots: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

bool qsa_decode_attn_slots_indirect(const float* q, const QsaAttnPools* pools_d, int kv_mode, bool fp8,
                                    const int32_t* ids, const int32_t* steps, int64_t cap, const QsaShapes& s,
                                    float* scratch, float* attn, int64_t n_q, void* stream) {
#if defined(STRATA_HIP_GFX906)
    (void) q; (void) pools_d; (void) kv_mode; (void) fp8; (void) ids; (void) steps;
    (void) cap; (void) s; (void) scratch; (void) attn; (void) n_q; (void) stream;
    return false;
#else
    if (n_q <= 0) return true;
    if (fp8 || kv_mode == kKvModeFp8) return false;
    if (pools_d == nullptr || n_q > kQsaAttnMaxSlots || kv_mode < 0 || kv_mode > 3) return false;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !steps) {
        return false;
    }
    const bool lane_cell = lane_cell_attn();
#if defined(STRATA_ATTN_PRE75_BUILT)
    bool use_pre75 = false;
    if (!lane_cell && pre75_attn()) {
        use_pre75 = true;
    }
#endif
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
    cudaStream_t st = (cudaStream_t) stream;
#if defined(STRATA_ATTN_PRE75_BUILT)
    if (use_pre75) {
#if defined(__HIPCC__)
#define STRATA_ATTN_INDIRECT_PRE75(M) \
    launch_pdl(attn_chunk_slots_indirect_pre75_kernel<M, 8, true>, grid, dim3(THREADS), 0, st, q, pools_d, ids, \
               steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, \
               stride)
#else
#define STRATA_ATTN_INDIRECT_PRE75(M) \
    launch_pdl(attn_chunk_slots_indirect_pre75_kernel<M, 2, false>, grid, dim3(THREADS), 0, st, q, pools_d, ids, \
               steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, \
               stride)
#endif
        if (kv_mode == 3) STRATA_ATTN_INDIRECT_PRE75(3);
        else if (kv_mode == 2) STRATA_ATTN_INDIRECT_PRE75(2);
        else if (kv_mode == 1) STRATA_ATTN_INDIRECT_PRE75(1);
        else STRATA_ATTN_INDIRECT_PRE75(0);
#undef STRATA_ATTN_INDIRECT_PRE75
    } else
#endif
    {
#define STRATA_ATTN_INDIRECT(M, LC) \
    launch_pdl(attn_chunk_slots_indirect_kernel<M, LC>, grid, dim3(THREADS), 0, st, q, pools_d, ids, steps, \
               (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
        if (lane_cell) {
            if (kv_mode == 3) STRATA_ATTN_INDIRECT(3, true);
            else if (kv_mode == 2) STRATA_ATTN_INDIRECT(2, true);
            else if (kv_mode == 1) STRATA_ATTN_INDIRECT(1, true);
            else STRATA_ATTN_INDIRECT(0, true);
        } else {
            if (kv_mode == 3) STRATA_ATTN_INDIRECT(3, false);
            else if (kv_mode == 2) STRATA_ATTN_INDIRECT(2, false);
            else if (kv_mode == 1) STRATA_ATTN_INDIRECT(1, false);
            else STRATA_ATTN_INDIRECT(0, false);
        }
#undef STRATA_ATTN_INDIRECT
    }
    launch_merge(attn_merge_v2(), part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head,
                 (unsigned) n_q, st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_slots_indirect: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
#endif
}

