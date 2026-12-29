// qsa: qsa_decode_attn - the public qsa_decode_attn_batch and qsa_decode_attn_batch_gated_q8.

#pragma once

void qsa_decode_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !steps ||
        !pools.page_table || n_q > 65535) {
        std::fprintf(stderr, "qsa_decode_attn_batch: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    cudaStream_t st = (cudaStream_t) stream;
    strata::dispatch::Stats::get().note(pools.k_q?"kv_decode_int8":
        pools.storage==memory::KvFormat::Bf16?"kv_decode_bf16":"kv_decode_fp16");
#if defined(STRATA_HIP_GFX906)
    // STRATA_GFX906_QSA_PA=1: INT8 prompt attention without chunk partials/merge (e/w/v kernels, gfx906_qsa_pa.cuh).
    if (gfx906_qsa_pa::try_launch(q, pools, ids, steps, cap, s, scratch, attn, n_q, st)) {
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            std::fprintf(stderr, "qsa_decode_attn_batch (gfx906_pa): %s\n", cudaGetErrorString(e));
            std::exit(1);
        }
        return;
    }
#endif
#if !defined(__HIPCC__)
    // Pascal GP100 (sm_60): HFMA2 FlashDecoding Split-K decode attention, opt-in STRATA_ATTN_SM60_HFMA2=1 (int8 K/V)
    // and STRATA_ATTN_SM60_HYBRID=1 (int8 K + Q4 V, implies HFMA2).  The geometry this was written and measured for
    // is G == 8, HD == 256, KV_Q8_GROUP == 64 (Qwen4-35B-A3B); every other shape keeps the chunk kernel below.
    if constexpr (G == 8 && HD == 256 && KV_Q8_GROUP == 64) {
        const int km = attn_kernel_mode(pools);
        const bool sm60_ok = (km == 1 && sm60_attn::sm60_hfma2_attn_enabled()) ||
                             (km == 3 && sm60_attn::sm60_hfma2_hybrid_enabled());
        if (sm60_ok && !lane_cell_attn()) {
            sm60_attn::launch_sm60_hfma2_batch(q, pools, ids, steps, cap, s, scratch, attn, n_q, st, km == 3);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) {
                std::fprintf(stderr, "qsa_decode_attn_batch (sm60_hfma2): %s\n", cudaGetErrorString(e));
                std::exit(1);
            }
            return;
        }
    }
#endif
    launch_chunks_batch(q, pools, ids, steps, cap, s, scratch, n_q, st, -1);
    launch_merge_batch(steps, cap, s, scratch, attn, n_q, attn_merge_v2(), st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_batch: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void qsa_decode_attn_batch_gated_q8(const float* q, const QsaAttnPools& pools, const int32_t* ids,
                                    const int32_t* steps, int64_t cap, const QsaShapes& s, float* scratch,
                                    const float* q_full, void* x_q8_1, int64_t n_q, void* stream) {
    if (n_q <= 0) return;
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !steps ||
        !pools.page_table || !q_full || !x_q8_1 || n_q > 65535) {
        std::fprintf(stderr, "qsa_decode_attn_batch_gated_q8: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    cudaStream_t st = (cudaStream_t) stream;
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && defined(STRATA_ATTN_PRE75_BUILT)
    static const bool wmma_flash_on = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_ATTN_WMMA_FLASH", true);
    static const bool flash_on = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_ATTN_FLASH", false);
    static const int flash_splits_env = strata::core::r9700_q4_env_int("STRATA_R9700_Q4_ATTN_FLASH_SPLITS", 0);
    if (wmma_flash_on && strata::core::r9700_q4_active() && !strata::core::r9700_q4_exact() &&
        !qsa_pools_fp8(pools) &&
        n_q >= 8 && cap >= 256 && !lane_cell_attn() && !strata::core::r9700_q4_attn_wmma()) {
        const int kv_mode = attn_kv_mode(pools);
        const int max_splits = std::max(1, (int) ((cap + CHUNK - 1) / CHUNK));
        const int raw_splits = (flash_splits_env > 0) ? flash_splits_env : (n_q <= 16 ? 16 : 8);
        const int n_splits = std::min(raw_splits, max_splits);
        const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
        float* part_acc = scratch;
        float* part_m = scratch + (size_t) n_splits * s.n_head * HD;
        float* part_l = part_m + (size_t) n_splits * s.n_head;
        const float scale = 1.0f / sqrtf((float) HD);
        const dim3 grid((unsigned) n_q, (unsigned) s.n_head_kv, (unsigned) n_splits);
        if (kv_mode == 3)
            attn_flash_wmma_split8_r97_kernel<3><<<grid, dim3(THREADS), 0, st>>>(
                q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_splits, (int) cap, stride);
        else if (kv_mode == 2)
            attn_flash_wmma_split8_r97_kernel<2><<<grid, dim3(THREADS), 0, st>>>(
                q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_splits, (int) cap, stride);
        else if (kv_mode == 1)
            attn_flash_wmma_split8_r97_kernel<1><<<grid, dim3(THREADS), 0, st>>>(
                q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_splits, (int) cap, stride);
        else
            attn_flash_wmma_split8_r97_kernel<0><<<grid, dim3(THREADS), 0, st>>>(
                q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_splits, (int) cap, stride);
        attn_merge_v2_gate_q8_r97_kernel<kMergeU, 0><<<dim3((unsigned) s.n_head, (unsigned) n_q), dim3(HD), 0, st>>>(
            part_acc, part_m, part_l, n_splits, steps, q_full, static_cast<QsaQ81Block*>(x_q8_1), stride);
    } else if (flash_on && strata::core::r9700_q4_active() && !strata::core::r9700_q4_exact() &&
        !qsa_pools_fp8(pools) &&
        n_q >= 8 && cap >= 256 && !lane_cell_attn() && !strata::core::r9700_q4_attn_wmma()) {
        const int kv_mode = attn_kv_mode(pools);
        const int max_splits = std::max(1, (int) ((cap + CHUNK - 1) / CHUNK));
        const int raw_splits = (flash_splits_env > 0) ? flash_splits_env : (n_q <= 16 ? 4 : 2);
        const int n_splits = std::min(raw_splits, max_splits);
        const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
        float* part_acc = scratch;
        float* part_m = scratch + (size_t) n_splits * s.n_head * HD;
        float* part_l = part_m + (size_t) n_splits * s.n_head;
        const float scale = 1.0f / sqrtf((float) HD);
        const dim3 grid((unsigned) n_q, (unsigned) s.n_head_kv, (unsigned) n_splits);
        if (kv_mode == 3)
            attn_flash_split_r97_kernel<3><<<grid, dim3(THREADS), 0, st>>>(
                q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_splits, (int) cap, stride);
        else if (kv_mode == 2)
            attn_flash_split_r97_kernel<2><<<grid, dim3(THREADS), 0, st>>>(
                q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_splits, (int) cap, stride);
        else if (kv_mode == 1)
            attn_flash_split_r97_kernel<1><<<grid, dim3(THREADS), 0, st>>>(
                q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_splits, (int) cap, stride);
        else
            attn_flash_split_r97_kernel<0><<<grid, dim3(THREADS), 0, st>>>(
                q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_splits, (int) cap, stride);
        attn_merge_v2_gate_q8_r97_kernel<kMergeU, 0><<<dim3((unsigned) s.n_head, (unsigned) n_q), dim3(HD), 0, st>>>(
            part_acc, part_m, part_l, n_splits, steps, q_full, static_cast<QsaQ81Block*>(x_q8_1), stride);
    } else if (strata::core::r9700_q4_attn_c128() && !qsa_pools_fp8(pools) &&
               cap >= 128 && !lane_cell_attn() && !strata::core::r9700_q4_attn_wmma()) {
        const int kv_mode = attn_kv_mode(pools);
        const int n_chunks = (int) ((cap + 127) / 128);
        const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
        float* part_acc = scratch;
        float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
        float* part_l = part_m + (size_t) n_chunks * s.n_head;
        const float scale = 1.0f / sqrtf((float) HD);
        const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
        if (kv_mode == 3)
            attn_chunk_pre75_c128_r97_kernel<3><<<grid, dim3(THREADS), 0, st>>>(
                q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        else if (kv_mode == 2)
            attn_chunk_pre75_c128_r97_kernel<2><<<grid, dim3(THREADS), 0, st>>>(
                q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        else if (kv_mode == 1)
            attn_chunk_pre75_c128_r97_kernel<1><<<grid, dim3(THREADS), 0, st>>>(
                q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        else
            attn_chunk_pre75_c128_r97_kernel<0><<<grid, dim3(THREADS), 0, st>>>(
                q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride);
        attn_merge_v2_gate_q8_r97_kernel<kMergeU, 128><<<dim3((unsigned) s.n_head, (unsigned) n_q), dim3(HD), 0, st>>>(
            part_acc, part_m, part_l, n_chunks, steps, q_full, static_cast<QsaQ81Block*>(x_q8_1), stride);
    } else {
        strata::dispatch::Stats::get().note(pools.k_q?"kv_decode_int8":
            pools.storage==memory::KvFormat::Bf16?"kv_decode_bf16":"kv_decode_fp16");
        launch_chunks_batch(q, pools, ids, steps, cap, s, scratch, n_q, st, -1);
        const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
        const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
        const float* part_acc = scratch;
        const float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
        const float* part_l = part_m + (size_t) n_chunks * s.n_head;
        attn_merge_v2_gate_q8_r97_kernel<kMergeU, CHUNK><<<dim3((unsigned) s.n_head, (unsigned) n_q), dim3(HD), 0, st>>>(
            part_acc, part_m, part_l, n_chunks, steps, q_full, static_cast<QsaQ81Block*>(x_q8_1), stride);
    }
#else
    strata::dispatch::Stats::get().note(pools.k_q?"kv_decode_int8":
        pools.storage==memory::KvFormat::Bf16?"kv_decode_bf16":"kv_decode_fp16");
    launch_chunks_batch(q, pools, ids, steps, cap, s, scratch, n_q, st, -1);
    (void) q_full; (void) x_q8_1;
#endif
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_batch_gated_q8: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

