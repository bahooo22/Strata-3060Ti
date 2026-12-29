// qsa: qsa_decode_attn - the public qsa_decode_attn_verify_shared.

#pragma once


bool qsa_decode_attn_verify_shared(const float* q, const QsaAttnPools& pools, const int32_t* shared_ids,
                                   const int32_t* d_shared_n, const int32_t* steps, int64_t cap, const QsaShapes& s,
                                   float* scratch, float* attn, int64_t n_q, void* stream) {
    if (n_q < 2 || n_q > kVerifyShareMax || s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv ||
        cap <= 0 || !q || !shared_ids || !d_shared_n || !steps || !pools.page_table || !scratch || !attn) {
        return false;
    }
    const int kv_mode = attn_kv_mode(pools);
    if (kv_mode == 3 ? (!pools.k_scale || !pools.v_q4)
                     : (kv_mode == 2 ? (!pools.v_q4) : (kv_mode == 1 ? (!pools.v_q || !pools.k_scale || !pools.v_scale)
                                                                     : (!pools.k_pool || !pools.v_pool)))) {
        return false;
    }
    const int kmode = attn_kernel_mode(pools);   // kKvModeFp8 for fp8 pools: the int8 kernel has no FP8 code (#8089)
    const int64_t cap_shared = cap + 16;
    const int n_chunks = (int) ((cap_shared + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap_shared, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const unsigned m_groups = (unsigned) ((n_q + kVerifyMGrp - 1) / kVerifyMGrp);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, m_groups);
    cudaStream_t st = (cudaStream_t) stream;
    if (kv_mode == 3)
        launch_pdl(attn_verify_shared_chunk_kernel<3>, grid, dim3(THREADS), 0, st, q, pools, shared_ids, d_shared_n,
                   steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) n_q,
                   stride);
    else if (kv_mode == 2)
        launch_pdl(attn_verify_shared_chunk_kernel<2>, grid, dim3(THREADS), 0, st, q, pools, shared_ids, d_shared_n,
                   steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) n_q,
                   stride);
    else if (kmode == 1) {
#if !defined(__HIPCC__)
        bool tc_launched = false;
        if (G == 8 && HD == 256 && KV_Q8_GROUP == 64 && attn_dec_fp16tc_on()) {
            static int smem_ok[64] = {};
            int dev = 0;
            if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
                if (smem_ok[dev] == 0) {
                    cudaStreamCaptureMode prev = cudaStreamCaptureModeRelaxed;
                    const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev) == cudaSuccess);
                    const bool ok = cudaFuncSetAttribute(attn_verify_shared_tc_i8_chunk_kernel,
                                                         cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                         (int) sizeof(VerifySharedTcSmem)) == cudaSuccess;
                    if (ok) {
                        cudaFuncSetAttribute(attn_verify_shared_tc_i8_chunk_kernel,
                                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                    }
                    if (!ok) (void) cudaGetLastError();
                    if (swapped) cudaThreadExchangeStreamCaptureMode(&prev);
                    smem_ok[dev] = ok ? 1 : -1;
                }
                if (smem_ok[dev] > 0) {
                    const unsigned m_groups_tc = (unsigned) ((n_q + kVerifyTcMGrp - 1) / kVerifyTcMGrp);
                    const dim3 grid_tc((unsigned) n_chunks, (unsigned) s.n_head_kv, m_groups_tc);
                    launch_pdl(attn_verify_shared_tc_i8_chunk_kernel, grid_tc, dim3(THREADS),
                               sizeof(VerifySharedTcSmem), st, q, pools, shared_ids, d_shared_n, steps,
                               (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks,
                               (int) n_q, stride);
                    tc_launched = true;
                }
            }
        }
        if (!tc_launched)
#endif
        launch_pdl(attn_verify_shared_chunk_kernel<1>, grid, dim3(THREADS), 0, st, q, pools, shared_ids, d_shared_n,
                   steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) n_q,
                   stride);
    }
#if defined(STRATA_KV_FP8)
    else if (kmode == kKvModeFp8)
        launch_pdl(attn_verify_shared_chunk_kernel<kKvModeFp8>, grid, dim3(THREADS), 0, st, q, pools, shared_ids,
                   d_shared_n, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks,
                   (int) n_q, stride);
#endif
    else if (kmode == kKvModeBf16)
        launch_pdl(attn_verify_shared_chunk_kernel<kKvModeBf16>, grid, dim3(THREADS), 0, st, q, pools, shared_ids,
                   d_shared_n, steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks,
                   (int) n_q, stride);
    else
        launch_pdl(attn_verify_shared_chunk_kernel<0>, grid, dim3(THREADS), 0, st, q, pools, shared_ids, d_shared_n,
                   steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) n_q,
                   stride);
    launch_pdl(attn_verify_shared_merge_kernel, dim3((unsigned) s.n_head, (unsigned) n_q), dim3(HD), 0, st,
               part_acc, part_m, part_l, d_shared_n, n_chunks, attn, stride);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_verify_shared: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

namespace {

// 4 slots/CTA on q4_lite (G=8 -> 40.5 KiB SMEM, 32 acc regs, STACK:0); 2 slots/CTA on Flash-Next (G=12 -> 30.5 KiB).
constexpr int kCascadeMGrp = (G <= 8) ? 4 : 2;

template <int KV_MODE>
__global__ void __launch_bounds__(THREADS)
attn_cascade_prefix_chunk_kernel(const float* q_, QsaAttnPools p_shared,
                                 const QsaCascadeDesc* d_cascade_,
                                 int n_kv_heads, int page_size, float scale,
                                 float* part_acc_, float* part_m_, float* part_l_,
                                 int n_chunks, int g0, int g_n, long long scratch_stride) {
    pdl_trigger();
    pdl_wait();
    const QsaCascadeDesc* STRATA_PDL_RESTRICT_SM90 d_cascade = d_cascade_;
    const int chunk = blockIdx.x;
    if (!d_cascade->active || chunk >= d_cascade->n_shared_chunks) return;

    const int m_local0 = (int) blockIdx.z * kCascadeMGrp;
    const int nm = min(kCascadeMGrp, g_n - m_local0);
    if (nm <= 0) return;

    const float* STRATA_PDL_RESTRICT_SM90 q = q_;
    float* STRATA_PDL_RESTRICT_SM90 part_acc = part_acc_;
    float* STRATA_PDL_RESTRICT_SM90 part_m = part_m_;
    float* STRATA_PDL_RESTRICT_SM90 part_l = part_l_;
    const int kvh = blockIdx.y;
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int n_head = n_kv_heads * G;
    const int slot = kvh * n_chunks + chunk;
    const int shared_lo = d_cascade->shared_lo;
    const int c0 = shared_lo + chunk * CHUNK;

    __shared__ __align__(16) float sq[kCascadeMGrp][G][HD];
    __shared__ float sp[kCascadeMGrp][G][CHUNK];
    __shared__ long long srow[CHUNK];
    static_assert(sizeof(float) * kCascadeMGrp * CHUNK * G <= sizeof(float) * kCascadeMGrp * G * HD,
                  "cascade spt fits inside sq");

    // Stage nm slot queries for this KV head into SMEM (0 global Q reads inside score loop).
    for (int mi = 0; mi < nm; ++mi) {
        const int m_glob = g0 + m_local0 + mi;
        const float* qm = q + (size_t) m_glob * (size_t) n_head * HD + (size_t) (kvh * G) * HD;
        for (int i = t; i < G * HD; i += THREADS) sq[mi][i / HD][i % HD] = qm[i];
    }
    if (t < CHUNK) {
        long long r = -1;
        const int cell = c0 + t;
        const long long page = (long long) __ldg(p_shared.page_table + cell / page_size);
        if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        srow[t] = r;
    }
    __syncthreads();

    // Score pass: load each shared K cell ONCE and score all nm slots with exact XOR 16,8,4,2,1 pairing.
    const int hd = verify_head_of_lane(lane);
    for (int c = warp; c < CHUNK; c += WARPS) {
        if (srow[c] < 0) {
            if (lane < G) {
                for (int mi = 0; mi < nm; ++mi) sp[mi][lane][c] = -FLT_MAX;
            }
            continue;
        }
        float k8[8];
        load8<KV_MODE>(p_shared, false, srow[c], lane * 8, k8);
        for (int mi = 0; mi < nm; ++mi) {
            float part[16];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[mi][h][lane * 8]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[mi][h][lane * 8 + 4]);
                part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                          k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
            }
#pragma unroll
            for (int h = G; h < 16; ++h) part[h] = 0.0f;
            const float s = verify_reduce_g(part, lane);
            if ((lane & 1) == 0 && hd < G) sp[mi][hd][c] = s * scale;
        }
    }
    __syncthreads();

    // Per-(slot, head) chunk softmax; reuse sq for cell-major probabilities spt[mi][c][h].
    float (*const spt)[CHUNK][G] = reinterpret_cast<float (*)[CHUNK][G]>(&sq[0][0][0]);
    const int total_mh = nm * G;
    for (int mh = warp; mh < total_mh; mh += WARPS) {
        const int mi = mh / G;
        const int h = mh % G;
        const int m_loc = m_local0 + mi;
        const float a = sp[mi][h][lane];
        const float b = sp[mi][h][lane + 32];
        const float mx = warp_max(fmaxf(a, b));
        const float ea = (srow[lane] >= 0) ? __expf(a - mx) : 0.0f;
        const float eb = (srow[lane + 32] >= 0) ? __expf(b - mx) : 0.0f;
        spt[mi][lane][h] = ea;
        spt[mi][lane + 32][h] = eb;
        const float l = warp_sum(ea + eb);
        if (lane == 0) {
            part_m[(size_t) m_loc * scratch_stride + slot * G + h] = mx;
            part_l[(size_t) m_loc * scratch_stride + slot * G + h] = l;
        }
    }
    __syncthreads();

    // Value accumulation: load each shared V element ONCE across nm slots (4-cell ILP, ascending cell order).
    float acc[kCascadeMGrp][G];
#pragma unroll
    for (int mi = 0; mi < kCascadeMGrp; ++mi)
#pragma unroll
        for (int h = 0; h < G; ++h) acc[mi][h] = 0.0f;
    int c = 0;
    for (; c + 4 <= CHUNK; c += 4) {
        const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
        if ((r0 | r1 | r2 | r3) < 0) break;
        const float v0 = load_v1_shared<KV_MODE>(p_shared, r0, t);
        const float v1 = load_v1_shared<KV_MODE>(p_shared, r1, t);
        const float v2 = load_v1_shared<KV_MODE>(p_shared, r2, t);
        const float v3 = load_v1_shared<KV_MODE>(p_shared, r3, t);
        for (int mi = 0; mi < nm; ++mi) {
            fold_cell<G>(acc[mi], spt[mi][c + 0], v0);
            fold_cell<G>(acc[mi], spt[mi][c + 1], v1);
            fold_cell<G>(acc[mi], spt[mi][c + 2], v2);
            fold_cell<G>(acc[mi], spt[mi][c + 3], v3);
        }
    }
    for (; c < CHUNK; ++c) {
        if (srow[c] < 0) continue;
        const float v = load_v1_shared<KV_MODE>(p_shared, srow[c], t);
        for (int mi = 0; mi < nm; ++mi) fold_cell<G>(acc[mi], spt[mi][c], v);
    }
    for (int mi = 0; mi < nm; ++mi) {
        float* dst = part_acc + (size_t) (m_local0 + mi) * scratch_stride;
#pragma unroll
        for (int h = 0; h < G; ++h) dst[((size_t) slot * G + h) * HD + t] = acc[mi][h];
    }
}

template <int KV_MODE>
__global__ void __launch_bounds__(THREADS)
attn_cascade_suffix_chunk_kernel(const float* q_, QsaAttnLegacySlots ps,
                                 const int32_t* ids_, const int32_t* steps_,
                                 const QsaCascadeDesc* d_cascade_,
                                 int n_kv_heads, int page_size, float scale,
                                 float* part_acc_, float* part_m_, float* part_l_,
                                 int n_chunks, int cap, int g0, long long scratch_stride) {
    pdl_trigger();
    pdl_wait();
    const QsaCascadeDesc* STRATA_PDL_RESTRICT_SM90 d_cascade = d_cascade_;
    const int chunk = blockIdx.x;
    const int active = d_cascade->active;
    const int n_sh = active ? d_cascade->n_shared_chunks : 0;
    if (active && chunk < n_sh) return;

    const int kvh = blockIdx.y;
    const int m_loc = blockIdx.z;
    const int m = g0 + m_loc;
    const int t = threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int n_head = n_kv_heads * G;
    const int slot = kvh * n_chunks + chunk;

    const float* STRATA_PDL_RESTRICT_SM90 q = q_ + (size_t) m * (size_t) n_head * HD;
    const int32_t* STRATA_PDL_RESTRICT_SM90 ids = ids_ + (size_t) m * (size_t) cap;
    const int32_t* STRATA_PDL_RESTRICT_SM90 step = steps_ + (size_t) m * kStepCount;
    float* STRATA_PDL_RESTRICT_SM90 part_acc = part_acc_ + (size_t) m_loc * scratch_stride;
    float* STRATA_PDL_RESTRICT_SM90 part_m = part_m_ + (size_t) m_loc * scratch_stride;
    float* STRATA_PDL_RESTRICT_SM90 part_l = part_l_ + (size_t) m_loc * scratch_stride;
    const QsaAttnPools p = ps.p[m];

    const int n_ids = min(cap, step[kStepWidth]);
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    if (n_here <= 0) {
        if (t < G) {
            part_m[slot * G + t] = -FLT_MAX;
            part_l[slot * G + t] = 0.0f;
        }
        return;
    }

    __shared__ __align__(16) float sq[G][HD];
    __shared__ float sp[G][CHUNK];
    __shared__ long long srow[CHUNK];

    const float* qk = q + (size_t) (kvh * G) * HD;
    for (int i = t; i < G * HD; i += THREADS) sq[i / HD][i % HD] = qk[i];
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            int cell = 0;
            if (!active) {
                cell = __ldg(ids + c0 + t);
            } else {
                const int k_rem = (chunk - n_sh) * CHUNK + t;
                const int left_len = d_cascade->left_len[m];
                cell = (k_rem < left_len) ? (d_cascade->win_start[m] + k_rem)
                                          : (d_cascade->shared_hi + (k_rem - left_len));
            }
            const long long page = (long long) __ldg(p.page_table + cell / page_size);
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();

    const int hd = verify_head_of_lane(lane);
    for (int c = warp; c < CHUNK; c += WARPS) {
        if (c >= n_here || srow[c] < 0) {
            if (lane < G) sp[lane][c] = -FLT_MAX;
            continue;
        }
        float k8[8];
        load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
        float part[16];
#pragma unroll
        for (int h = 0; h < G; ++h) {
            const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
            const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
            part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                      k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
        }
#pragma unroll
        for (int h = G; h < 16; ++h) part[h] = 0.0f;
        const float s = verify_reduce_g(part, lane);
        if ((lane & 1) == 0 && hd < G) sp[hd][c] = s * scale;
    }
    __syncthreads();

    float (*const spt)[G] = reinterpret_cast<float (*)[G]>(&sq[0][0]);
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane];
        const float b = sp[h][lane + 32];
        const float mx = warp_max(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - mx) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - mx) : 0.0f;
        spt[lane][h] = ea;
        spt[lane + 32][h] = eb;
        const float l = warp_sum(ea + eb);
        if (lane == 0) {
            part_m[slot * G + h] = mx;
            part_l[slot * G + h] = l;
        }
    }
    __syncthreads();

    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    int c = 0;
    for (; c + 4 <= n_here; c += 4) {
        const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
        if ((r0 | r1 | r2 | r3) < 0) break;
        fold_cell<G>(acc, spt[c + 0], load_v1_shared<KV_MODE>(p, r0, t));
        fold_cell<G>(acc, spt[c + 1], load_v1_shared<KV_MODE>(p, r1, t));
        fold_cell<G>(acc, spt[c + 2], load_v1_shared<KV_MODE>(p, r2, t));
        fold_cell<G>(acc, spt[c + 3], load_v1_shared<KV_MODE>(p, r3, t));
    }
    for (; c < n_here; ++c) {
        if (srow[c] < 0) continue;
        fold_cell<G>(acc, spt[c], load_v1_shared<KV_MODE>(p, srow[c], t));
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}

}  // namespace

bool qsa_decode_attn_slots_cascade(const float* q, const QsaAttnSlotPools& pools, const int32_t* ids,
                                   const int32_t* steps, int64_t cap, const QsaShapes& s, float* scratch,
                                   int scratch_slots, float* attn, int64_t n_q, const QsaCascadeDesc* d_cascade,
                                   void* stream) {
    if (n_q < 2 || n_q > kQsaCascadeMaxSlots || scratch_slots < 1 || s.head_dim != HD ||
        s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !q || !ids || !steps || !scratch || !attn || !d_cascade) {
        return false;
    }
    const int kv_mode = attn_kv_mode(pools.p[0]);
    for (int64_t z = 0; z < n_q; ++z) {
        const auto& p = pools.p[z];
        if (qsa_pools_fp8(p) || !p.page_table || attn_kv_mode(p) != kv_mode) return false;
        if (kv_mode == 3 ? (!p.k_scale || !p.v_q4)
                         : (kv_mode == 2 ? (!p.v_q4) : (kv_mode == 1 ? (!p.v_q || !p.k_scale || !p.v_scale)
                                                                     : (!p.k_pool || !p.v_pool)))) {
            return false;
        }
    }
    const int n_chunks = (int) ((cap + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    QsaAttnLegacySlots legacy{};
    for (int64_t z = 0; z < n_q; ++z) legacy.p[z] = pools.p[z];
    cudaStream_t st = (cudaStream_t) stream;
    const int grp_cap = scratch_slots < (int) n_q ? scratch_slots : (int) n_q;
    for (int g0 = 0; g0 < (int) n_q; g0 += grp_cap) {
        const int g_n = (g0 + grp_cap <= (int) n_q) ? grp_cap : ((int) n_q - g0);
        const unsigned m_groups = (unsigned) ((g_n + kCascadeMGrp - 1) / kCascadeMGrp);
        const dim3 pgrid((unsigned) n_chunks, (unsigned) s.n_head_kv, m_groups);
        const dim3 sgrid((unsigned) n_chunks, (unsigned) s.n_head_kv, (unsigned) g_n);
#define STRATA_ATTN_CASCADE_LAUNCH(M)                                                                                  \
    do {                                                                                                               \
        launch_pdl(attn_cascade_prefix_chunk_kernel<M>, pgrid, dim3(THREADS), 0, st, q, pools.p[0], d_cascade,        \
                   (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, g0, g_n, stride); \
        launch_pdl(attn_cascade_suffix_chunk_kernel<M>, sgrid, dim3(THREADS), 0, st, q, legacy, ids, steps,           \
                   d_cascade, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks,        \
                   (int) cap, g0, stride);                                                                             \
    } while (0)
        if (kv_mode == 3) STRATA_ATTN_CASCADE_LAUNCH(3);
        else if (kv_mode == 2) STRATA_ATTN_CASCADE_LAUNCH(2);
        else if (kv_mode == 1) STRATA_ATTN_CASCADE_LAUNCH(1);
        else STRATA_ATTN_CASCADE_LAUNCH(0);
#undef STRATA_ATTN_CASCADE_LAUNCH
        launch_merge(attn_merge_v2(), part_acc, part_m, part_l, n_chunks, steps + (size_t) g0 * kStepCount,
                     attn + (size_t) g0 * (size_t) s.n_head * HD, stride, (unsigned) s.n_head, (unsigned) g_n, st);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_slots_cascade: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

