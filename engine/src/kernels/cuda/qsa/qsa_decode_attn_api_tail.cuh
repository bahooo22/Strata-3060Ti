// qsa: qsa_decode_attn - the public qsa_decode_attn_batch_rows, qsa_decode_attn_step, qsa_decode_attn_chunks_only and qsa_decode_attn_merge_only.

#pragma once

void qsa_decode_attn_batch_rows(const float* q, const QsaAttnPoolsRows& rows, const int32_t* ids, const int32_t* steps,
                                int64_t cap, const QsaShapes& s, float* scratch, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return;
    const QsaAttnPools& pools = rows.p[0];
    if (rows.n != n_q || n_q > kAttnRowsMax || s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 ||
        !scratch || !ids || !steps) {
        std::fprintf(stderr, "qsa_decode_attn_batch_rows: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int kv_mode = attn_kernel_mode(pools);
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) n_q);
    cudaStream_t st = (cudaStream_t) stream;
    // The plain kernel is what qsa_decode_attn_batch runs unless one of its variants is on (lane-cell scoring, the
    // pre-sm_75 / gfx103x kernel, the gfx906 swizzle): there each row goes through that call, one launch per row.
    static const bool lane_cell_rows = [] { const char* v = std::getenv("STRATA_ATTN_LANECELL"); return v && v[0] == '1'; }();
    bool per_row = lane_cell_rows;
#if !defined(__HIPCC__)
    // The sm60 HFMA2 launcher takes one pool set per call: with it on, every row goes through qsa_decode_attn_batch
    // (n_q 1) below, whose own sm60 hook covers the launch.
    if constexpr (G == 8 && HD == 256 && KV_Q8_GROUP == 64) {
        if ((kv_mode == 1 && sm60_attn::sm60_hfma2_attn_enabled()) ||
            (kv_mode == 3 && sm60_attn::sm60_hfma2_hybrid_enabled())) per_row = true;
    }
#endif
    for (int64_t r = 0; !per_row && r < n_q; ++r) {
        if (!rows.p[r].page_table || attn_kernel_mode(rows.p[r]) != kv_mode) per_row = true;
    }
#if defined(STRATA_ATTN_PRE75_BUILT)
    bool use_pre75 = false;
    if (!per_row && pre75_attn()) {
        if (pre75_slots_on()) use_pre75 = true;
        else per_row = true;
    }
#endif
#if defined(STRATA_HIP_GFX906)
    per_row = true;
#if defined(STRATA_ATTN_PRE75_BUILT)
    use_pre75 = false;
#endif
#endif
    if (per_row) {
        for (int64_t r = 0; r < n_q; ++r)
            qsa_decode_attn_batch(q + (size_t) r * s.n_head * HD, rows.p[r], ids + (size_t) r * cap,
                                  steps + (size_t) r * kStepCount, cap, s, scratch + (size_t) r * stride,
                                  attn + (size_t) r * s.n_head * HD, 1, stream);
        return;
    }
#if defined(STRATA_ATTN_PRE75_BUILT)
    if (use_pre75) {
        const int pm = attn_pre75_pipe_mode();
        bool any_fp8 = false;
        bool all_fp8 = true;
        if (pm != 0) {
            for (int64_t r = 0; r < n_q; ++r) {
                const bool f = qsa_pools_fp8(rows.p[r]);
                any_fp8 |= f;
                all_fp8 &= f;
            }
        }
        if (pm != 0 && (!any_fp8 || all_fp8)) {
            launch_pre75_pipe_rows(kv_mode, all_fp8, attn_pre75_pipe_use_lookahead(pm),
                                   attn_pre75_pipe_skip_dead_writes(pm, attn_merge_v2() != 0) ? 1 : 0, grid, st, q,
                                   rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m,
                                   part_l, n_chunks, (int) cap, stride);
        } else {
#if defined(__HIPCC__)
#define STRATA_ATTN_ROWS_PRE75(M) launch_pdl(attn_chunk_rows_pre75_kernel<M, 8, true>, grid, dim3(THREADS), 0, st, q, rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
#else
#define STRATA_ATTN_ROWS_PRE75(M) launch_pdl(attn_chunk_rows_pre75_kernel<M, 2, false>, grid, dim3(THREADS), 0, st, q, rows, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
#endif
        if (kv_mode == 3) STRATA_ATTN_ROWS_PRE75(3);
        else if (kv_mode == 2) STRATA_ATTN_ROWS_PRE75(2);
        else if (kv_mode == 1) STRATA_ATTN_ROWS_PRE75(1);
#if defined(STRATA_KV_FP8)
        else if (kv_mode == kKvModeFp8) STRATA_ATTN_ROWS_PRE75(kKvModeFp8);
#endif
        else if (kv_mode == kKvModeBf16) STRATA_ATTN_ROWS_PRE75(kKvModeBf16);
        else STRATA_ATTN_ROWS_PRE75(0);
#undef STRATA_ATTN_ROWS_PRE75
        }
    } else
#endif
    {
#define STRATA_ATTN_ROWS(M) launch_pdl(attn_chunk_rows_kernel<M>, grid, dim3(THREADS), 0, st, q, rows, ids, steps, (int) s.n_head_kv, \
        (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) cap, stride)
        if (kv_mode == 3) STRATA_ATTN_ROWS(3);
        else if (kv_mode == 2) STRATA_ATTN_ROWS(2);
        else if (kv_mode == 1) STRATA_ATTN_ROWS(1);
#if defined(STRATA_KV_FP8)
        else if (kv_mode == kKvModeFp8) STRATA_ATTN_ROWS(kKvModeFp8);
#endif
        else if (kv_mode == kKvModeBf16) STRATA_ATTN_ROWS(kKvModeBf16);
        else STRATA_ATTN_ROWS(0);
#undef STRATA_ATTN_ROWS
    }
    launch_merge(attn_merge_v2(), part_acc, part_m, part_l, n_chunks, steps, attn, stride, (unsigned) s.n_head,
                 (unsigned) n_q, st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_batch_rows: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

uint64_t qsa_decode_attn_scratch_floats(int64_t cap, const QsaShapes& s) {
    const int64_t chunks = (cap + CHUNK - 1) / CHUNK;
    return (uint64_t) chunks * (uint64_t) s.n_head * (HD + 2) + 64;
}

void qsa_decode_attn_step(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* step,
                          int64_t cap, const QsaShapes& s, float* scratch, float* attn, void* stream) {
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch || !ids || !step ||
        !pools.page_table) {
        std::fprintf(stderr, "qsa_decode_attn: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    const int kv_mode = attn_kv_mode(pools);
    if (kv_mode == 3 ? (!pools.k_scale || !pools.v_q4)
                     : (kv_mode == 2 ? (!pools.v_q4) : (kv_mode == 1 ? (!pools.v_q || !pools.k_scale || !pools.v_scale)
                                                                     : (!pools.k_pool || !pools.v_pool)))) {
        std::fprintf(stderr, "qsa_decode_attn: incomplete KV pools\n");
        std::exit(1);
    }
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv);
    cudaStream_t st = (cudaStream_t) stream;
    const int kmode = attn_kernel_mode(pools);   // kKvModeFp8 for fp8 pools (never the INT8-only q8_v3 kernel)
#if !defined(__HIPCC__)
    // The sm60 HFMA2 kernels (see qsa_decode_attn_batch above); one query here.
    if constexpr (G == 8 && HD == 256 && KV_Q8_GROUP == 64) {
        const bool sm60_ok = (kmode == 1 && sm60_attn::sm60_hfma2_attn_enabled()) ||
                             (kmode == 3 && sm60_attn::sm60_hfma2_hybrid_enabled());
        if (sm60_ok && !lane_cell_attn()) {
            sm60_attn::launch_sm60_hfma2_batch(q, pools, ids, step, cap, s, scratch, attn, 1, st, kmode == 3);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) {
                std::fprintf(stderr, "qsa_decode_attn (sm60_hfma2): %s\n", cudaGetErrorString(e));
                std::exit(1);
            }
            return;
        }
    }
#endif
#if !defined(STRATA_HIP_GFX906)
    if (kmode == 1 && attn_v3_on())
        launch_pdl(attn_chunk_q8_v3_kernel, grid, dim3(THREADS), 0, st, q, pools, ids, step, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    else
#endif
#if defined(STRATA_ATTN_PRE75_BUILT)
    if (pre75_attn() && attn_pre75_pipe_mode() != 0) {
        const int pm = attn_pre75_pipe_mode();
        launch_pre75_pipe_batch(kv_mode, qsa_pools_fp8(pools), attn_pre75_pipe_use_lookahead(pm),
                                attn_pre75_pipe_skip_dead_writes(pm, attn_merge_v2() != 0) ? 1 : 0, grid, st, q, pools,
                                ids, step, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l,
                                n_chunks, 0, 0);
    } else
#endif
    if (kv_mode == 3)
        launch_pdl(STRATA_ATTN_CHUNK(3), grid, dim3(THREADS), 0, st, q, pools, ids, step, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    else if (kv_mode == 2)
        launch_pdl(STRATA_ATTN_CHUNK(2), grid, dim3(THREADS), 0, st, q, pools, ids, step, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    else if (kmode == 1)
        launch_pdl(STRATA_ATTN_CHUNK(1), grid, dim3(THREADS), 0, st, q, pools, ids, step, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, 0, 0);
#if defined(STRATA_KV_FP8)
    else if (kmode == kKvModeFp8)
        launch_pdl(STRATA_ATTN_CHUNK(kKvModeFp8), grid, dim3(THREADS), 0, st, q, pools, ids, step, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, 0, 0);
#endif
    else if (kmode == kKvModeBf16)
        launch_pdl(STRATA_ATTN_CHUNK(kKvModeBf16), grid, dim3(THREADS), 0, st, q, pools, ids, step, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    else
        launch_pdl(STRATA_ATTN_CHUNK(0), grid, dim3(THREADS), 0, st, q, pools, ids, step, (int) s.n_head_kv,
                   (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, 0, 0);
    launch_merge(attn_merge_v2(), part_acc, part_m, part_l, n_chunks, step, attn, 0, (unsigned) s.n_head, 1u, st);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

bool qsa_decode_attn_pf_built() {
#if defined(STRATA_ATTN_PRE75_BUILT)
    return attn_pf_dev();
#else
    return false;
#endif
}
// qsa_merge_daily_parity: qsa_decode_attn_batch's two passes apart, the chunk kernel and the merge named by the
// arguments (never the environment), so the Daily's kernels and upstream's can be run on the same inputs and the
// outputs compared bit for bit.  The engine never calls these.
void qsa_decode_attn_chunks_only(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                 int64_t cap, const QsaShapes& s, float* scratch, int64_t n_q, int daily_chunk,
                                 void* stream) {
    if (n_q <= 0 || n_q > 65535 || s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch ||
        !q || !ids || !steps || !pools.page_table || daily_chunk < 0 || daily_chunk > 2 ||
        (daily_chunk == 2 && (!qsa_decode_attn_pf_built() || pools.k_q == nullptr || pools.k_q4 != nullptr || pools.v_q4 != nullptr))) {
        std::fprintf(stderr, "qsa_decode_attn_chunks_only: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    launch_chunks_batch(q, pools, ids, steps, cap, s, scratch, n_q, (cudaStream_t) stream, daily_chunk);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_chunks_only: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

void qsa_decode_attn_merge_only(const int32_t* steps, int64_t cap, const QsaShapes& s, const float* scratch,
                                float* attn, int64_t n_q, int v2, void* stream) {
    if (n_q <= 0 || n_q > 65535 || s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !scratch ||
        (v2 != 0 && v2 != 1) || !steps || !attn) {
        std::fprintf(stderr, "qsa_decode_attn_merge_only: unsupported geometry or missing buffers\n");
        std::exit(1);
    }
    launch_merge_batch(steps, cap, s, scratch, attn, n_q, v2, (cudaStream_t) stream);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_merge_only: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}

