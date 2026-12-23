// qsa: the SM60 dx / multi-CTA select API and the STRATA_SELECT_LONG decode top-k / scores

#pragma once

#if !defined(__HIPCC__)
static bool legacy_sm70_default_on(int major, int minor) {
    return strata::cc_of(major, minor)==70 && ::strata::execution::PolicyBinding::get().selector.sm70_perf;
}
#endif

#if STRATA_SELECT_LONG_BUILT
// STRATA_SCORES_DX: 0 off, 1 on for any CUDA/HIP card; unset: on for compute capability 6.x (off on HIP so SELECT_WMMA stays active).
// `sms`: the device's multiprocessors (the grid: as many CTAs as fit on each).
static bool scores_dx_device(int& sms) {
    static const int env = [] {
        const char* v = std::getenv("STRATA_SCORES_DX");
        return v == nullptr || *v == '\0' ? -1 : std::atoi(v);
    }();
    if (env == 0) return false;
#if defined(__HIPCC__)
    if (env <= 0) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
    static thread_local int cached_device = -1, cached_sms = 0;
    if (dev != cached_device) {
        if (cudaDeviceGetAttribute(&cached_sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) cached_sms = 0;
        cudaGetLastError();
        cached_device = dev;
    }
    sms = cached_sms;
    return sms > 0;
#else
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
    static thread_local int cached_device = -1, cached_sms = 0;
    static thread_local bool pascal = false;
    if (dev != cached_device) {
        int major = 0, minor = 0;
        pascal = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                 cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                 (strata::cc_major_of(major) == 6 || legacy_sm70_default_on(major, minor));
        if (cudaDeviceGetAttribute(&cached_sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) cached_sms = 0;
        cudaGetLastError();
        cached_device = dev;
    }
    sms = cached_sms;
    return sms > 0 && (env > 0 || pascal);
#endif
}

template <int NQ>
static bool scores_dx_launch(const float* pooled, const float* q_idx, const int32_t* steps, int64_t max_blocks,
                             float* scores, int sms, cudaStream_t st) {
    const size_t smem = (size_t) (DX_NB * DX_KS + NQ * IDX_HEADS * IDX_DIM + NQ * IDX_HEADS * DX_NB) * sizeof(float);
    static thread_local int per_sm[64][17] = {};          // CTAs per multiprocessor, by device and NQ (1..8, 16)
    int dev = 0;
    cudaGetDevice(&dev);
    int& occ = per_sm[dev & 63][NQ];
    if (occ == 0) {
        // The 48 KB launch limit counts the kernel's static shared memory (s_nbid) too.  Past it the launch needs the
        // opt-in, which a pre-Volta card does not keep: an sm_60 answers 65536 and accepts the cudaFuncSetAttribute,
        // then fails the LAUNCH with "invalid argument" (fused_gr.cu) - so below cc 7 such an NQ is refused (occ -1).
#if defined(__HIPCC__)
        hipFuncAttributes fa{};
        const bool fa_ok = hipFuncGetAttributes(&fa, reinterpret_cast<const void*>(block_scores_dx_kernel<NQ>)) == hipSuccess;
#else
        cudaFuncAttributes fa{};
        const bool fa_ok = cudaFuncGetAttributes(&fa, block_scores_dx_kernel<NQ>) == cudaSuccess;
#endif
        const size_t total = smem + (fa_ok ? fa.sharedSizeBytes : 0);
        const bool big = !fa_ok || total > 48 * 1024;
        if (big) {
            int cc = 0, optin = 0;
            const bool ok = fa_ok && cudaDeviceGetAttribute(&cc, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                            strata::cc_major_of(cc) >= 7 &&
                            cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
                            (size_t) optin >= total &&
                            cudaFuncSetAttribute(block_scores_dx_kernel<NQ>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem) == cudaSuccess;
            if (!ok) {
                cudaGetLastError();
                occ = -1;
            }
        }
        if (occ == 0 && (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ, block_scores_dx_kernel<NQ>, DX_T, smem) !=
                             cudaSuccess || occ < 1)) {
            cudaGetLastError();
            occ = big ? -1 : 2;   // an opt-in launch whose occupancy cannot be read is not risked
        }
    }
    if (occ < 0) return false;
    const int64_t tiles = (max_blocks + DX_NB - 1) / DX_NB, want = (int64_t) occ * sms;
    const unsigned grid = (unsigned) (want < tiles ? want : tiles);
    block_scores_dx_kernel<NQ><<<grid, DX_T, smem, st>>>(pooled, q_idx, steps, max_blocks, scores);
    return true;
}

static bool qsa_block_scores_dx(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                                int64_t nq, int64_t max_blocks, float* scores, void* stream) {
    int sms = 0;
    if (nq < 1 || (nq > MQ && nq != 2 * MQ) || !scores_dx_device(sms)) return false;
    const cudaStream_t st = (cudaStream_t) stream;
    bool launched = false;
    switch (nq) {
        case 1: launched = scores_dx_launch<1>(pooled, q_idx, steps, max_blocks, scores, sms, st); break;
        case 2: launched = scores_dx_launch<2>(pooled, q_idx, steps, max_blocks, scores, sms, st); break;
        case 3: launched = scores_dx_launch<3>(pooled, q_idx, steps, max_blocks, scores, sms, st); break;
        case 4: launched = scores_dx_launch<4>(pooled, q_idx, steps, max_blocks, scores, sms, st); break;
        case 5: launched = scores_dx_launch<5>(pooled, q_idx, steps, max_blocks, scores, sms, st); break;
        case 6: launched = scores_dx_launch<6>(pooled, q_idx, steps, max_blocks, scores, sms, st); break;
        case 7: launched = scores_dx_launch<7>(pooled, q_idx, steps, max_blocks, scores, sms, st); break;
        case 8: launched = scores_dx_launch<8>(pooled, q_idx, steps, max_blocks, scores, sms, st); break;
        case 16: launched = scores_dx_launch<16>(pooled, q_idx, steps, max_blocks, scores, sms, st); break;
        default: return false;
    }
    if (!launched) return false;
    block_scores_tail_kernel<<<(unsigned) nq, 32, 0, st>>>(dead, q_idx, steps, max_blocks, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_scores (dx): %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}
#endif

#if STRATA_SELECT_LONG_BUILT
// STRATA_TOPK_MULTI: 0 off, 1 on for any CUDA/HIP card and capacity; unset: on for HIP (under opt-in STRATA_SELECT_LONG=1) and sm_6x.
// On HIP qsa_block_topk_long is only entered past verify.cpp's STRATA_SELECT_LONG_AT (default 64K, tunable to 16K), so short
// contexts already stay on the single-CTA graph; mode 1 ensures multi-CTA runs across 16K-135K (below TK_T*TK_PER = 33,792 blocks)
// where 1 CTA/query severely under-occupies wide RDNA3 GPUs.
static int topk_multi_mode() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_TOPK_MULTI");
        return v == nullptr || *v == '\0' ? -1 : std::atoi(v);
    }();
    if (env >= 0) return env != 0 ? 1 : 0;
#if defined(__HIPCC__)
    return 1;
#else
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return 0; }
    static thread_local int cached_device = -1;
    static thread_local int mode = 0;
    if (dev != cached_device) {
        int major = 0, minor = 0;
        mode = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
               cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
               (strata::cc_major_of(major) == 6 || legacy_sm70_default_on(major, minor)) ? 2 : 0;
        cudaGetLastError();
        cached_device = dev;
    }
    return mode;
#endif
}

static bool qsa_block_topk_multi(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                                 int32_t* ids, void* stream, int32_t* scratch) {
    // CTAs per query from the capacity (the grid is fixed in a captured graph; each CTA's share follows n_bid): one per
    // 2,048 blocks, at most MT_NMAX. STRATA_TOPK_MULTI_N: a fixed count (tests)
    static const int n_env = [] { const char* v = std::getenv("STRATA_TOPK_MULTI_N"); return v ? std::atoi(v) : 0; }();
    int64_t n = n_env > 0 ? n_env : (max_blocks + 2047) / 2048;
    n = n < 1 ? 1 : n > MT_NMAX ? MT_NMAX : n;
    const dim3 grid((unsigned) n, (unsigned) nq);
    const cudaStream_t st = (cudaStream_t) stream;
    block_topk_multi_hist_kernel<0><<<grid, MT_T, 0, st>>>(scores, steps, max_blocks, scratch);
    block_topk_multi_hist_kernel<1><<<grid, MT_T, 0, st>>>(scores, steps, max_blocks, scratch);
    block_topk_multi_hist_kernel<2><<<grid, MT_T, 0, st>>>(scores, steps, max_blocks, scratch);
    block_topk_multi_hist_kernel<3><<<grid, MT_T, 0, st>>>(scores, steps, max_blocks, scratch);
    block_topk_multi_count_kernel<<<grid, MT_T, 0, st>>>(scores, steps, max_blocks, scratch);
    block_topk_multi_emit_kernel<<<grid, MT_T, 0, st>>>(scores, steps, max_blocks, cap, ids, scratch);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_topk multi: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}
#endif

// ---- STRATA_SELECT_LONG (verify.cpp, opt-in): the decode select past ~64K cells.  On HIP these are the plain calls;
// the scratch is never asked for.
int64_t qsa_topk_multi_scratch_ints(int64_t nq) {
#if STRATA_SELECT_LONG_BUILT
    return (nq < MT_MAXQ ? nq : MT_MAXQ) * (int64_t) MT_Q_INTS;
#else
    (void) nq;
    return 0;
#endif
}

void qsa_block_topk_long(const float* scores, const int32_t* steps, int64_t nq, int64_t max_blocks, int64_t cap,
                         const QsaShapes& s, int32_t* ids, void* stream, int64_t active_blocks, int32_t* multi_scratch) {
#if STRATA_SELECT_LONG_BUILT
    // several CTAs per query through the caller's scratch (decode calls: no active count, a few queries)
    static const bool old = std::getenv("STRATA_TOPK_OLD") != nullptr;
    if (nq > 0 && multi_scratch != nullptr && !old && active_blocks <= 0 && nq <= MT_MAXQ && s.idx_block == R &&
        cap >= qsa_selection_width(kTopkMaxCells, s)) {
        const int mode = topk_multi_mode();
        if ((mode == 1 || (mode == 2 && max_blocks > (int64_t) TK_T * TK_PER)) &&
            qsa_block_topk_multi(scores, steps, nq, max_blocks, cap, ids, stream, multi_scratch))
            return;
    }
#else
    (void) multi_scratch;
#endif
    qsa_block_topk(scores, steps, nq, max_blocks, cap, s, ids, stream, active_blocks);
}

void qsa_block_scores_long(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps, int64_t nq,
                           int64_t max_blocks, const QsaShapes& s, float* scores, void* stream, int64_t active_blocks) {
#if STRATA_SELECT_LONG_BUILT
#if !defined(__HIPCC__)
    if (nq > 0 && s.idx_dim == IDX_DIM && s.idx_n_head == IDX_HEADS && s.idx_block == R &&
        active_blocks <= 0 && nq <= kScoreMaxGroups && e12_decode::e12_decode_enabled() &&
        qsa_block_scores_e12_single(pooled, dead, q_idx, steps, nq, max_blocks, s, scores, stream))
        return;
#endif
    if (nq > 0 && s.idx_dim == IDX_DIM && s.idx_n_head == IDX_HEADS && s.idx_block == R && scores_multi_on() &&
        (nq <= MQ || nq == 2 * MQ) && active_blocks <= 0 &&
        qsa_block_scores_dx(pooled, dead, q_idx, steps, nq, max_blocks, scores, stream))
        return;
#endif
    qsa_block_scores(pooled, dead, q_idx, steps, nq, max_blocks, s, scores, stream, active_blocks);
}
