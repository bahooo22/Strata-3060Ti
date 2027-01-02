// ncx: ncx_dsa_prefill_dsa_coarse_hip_wmma.cuh - k_dsa_coarse_scores_hip_wmma

#pragma once

#if defined(STRATA_USE_HIP)
// ---- #11642 Exact Stride-16 Filtered Deep-Context WMMA Indexer + Ordered Top-K (gfx11 & gfx12) ----
// Stage 1: Score every 16th key (j = 0, 16, 32, ...) into coarse_scores[t, c] (16x less work).
__global__ void __launch_bounds__(128, 2) k_dsa_coarse_scores_hip_wmma(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ w_idx,
    const __nv_bfloat16* __restrict__ idx_k_cache,
    float* __restrict__ coarse_scores,
    int pos_start, int T, int n_coarse, int idx_heads, float w_scale) {
#if NCX_DSA_HAS_WMMA != 0
    constexpr int KSTR = 136;
    const int t0 = static_cast<int>(blockIdx.x) * 32;
    const int c0 = static_cast<int>(blockIdx.y) * 64;
    const int tc = min(32, T - t0);
    if (tc <= 0 || c0 >= n_coarse) return;
    const int cc = min(64, n_coarse - c0);

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int wq = wid >> 1;
    const int wk = wid & 1;
    const int q_m0 = wq * 16;
    const int k_n0 = wk * 32;

    __shared__ __align__(16) uint16_t sK[64][KSTR];
    __shared__ __align__(16) uint16_t sQ[32][KSTR];
    __shared__ float sW[32][8];

    if (tid < 32) {
        for (int h = 0; h < idx_heads; ++h) {
            sW[tid][h] = (tid < tc)
                ? (__bfloat162float(w_idx[(size_t)(t0 + tid) * idx_heads + h]) * w_scale)
                : 0.0f;
        }
    }
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int idx = tid + it * 128;
        const int jr = idx >> 4;
        const int kc = (idx & 15) << 3;
        const int key_pos = (c0 + jr) * 16;
        const uint4 v = (jr < cc)
            ? *reinterpret_cast<const uint4*>(idx_k_cache + (size_t)key_pos * 128 + kc)
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sK[jr][kc]) = v;
    }

    dsa_f8 tot0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    dsa_f8 tot1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int h = 0; h < idx_heads; ++h) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * 128;
            const int qr = idx >> 4;
            const int kc = (idx & 15) << 3;
            const uint4 v = (qr < tc)
                ? *reinterpret_cast<const uint4*>(q_idx + ((size_t)(t0 + qr) * idx_heads + h) * 128 + kc)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sQ[qr][kc]) = v;
        }
        __syncthreads();
        dsa_f8 d0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        dsa_f8 d1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
#if NCX_DSA_HAS_WMMA == 12
            const int kh = k0 + hi * 8;
            const dsa_b8 aq = dsa_load_b8(&sQ[q_m0 + l16][kh]);
            const dsa_b8 bk0 = dsa_load_b8(&sK[k_n0 + l16][kh]);
            const dsa_b8 bk1 = dsa_load_b8(&sK[k_n0 + 16 + l16][kh]);
            d0 = dsa_wmma_bf16(aq, bk0, d0);
            d1 = dsa_wmma_bf16(aq, bk1, d1);
#else
            const dsa_b16 aq = dsa_load_b16(&sQ[q_m0 + l16][k0]);
            const dsa_b16 bk0 = dsa_load_b16(&sK[k_n0 + l16][k0]);
            const dsa_b16 bk1 = dsa_load_b16(&sK[k_n0 + 16 + l16][k0]);
            d0 = dsa_wmma_bf16(aq, bk0, d0);
            d1 = dsa_wmma_bf16(aq, bk1, d1);
#endif
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float wh = sW[q_m0 + dsa_wmma_row(hi, i)][h];
            tot0[i] = fmaf(wh, fmaxf(0.0f, d0[i]), tot0[i]);
            tot1[i] = fmaf(wh, fmaxf(0.0f, d1[i]), tot1[i]);
        }
        if (h + 1 < idx_heads) __syncthreads();
    }
    const int col0 = c0 + k_n0 + l16;
    const int col1 = col0 + 16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int qr = q_m0 + dsa_wmma_row(hi, i);
        if (qr < tc) {
            const int lim = pos_start + t0 + qr;
            float* srow = coarse_scores + (size_t)(t0 + qr) * n_coarse;
            if (col0 < n_coarse) srow[col0] = (col0 * 16 <= lim) ? tot0[i] : -3.402823466e+38f;
            if (col1 < n_coarse) srow[col1] = (col1 * 16 <= lim) ? tot1[i] : -3.402823466e+38f;
        }
    }
#else
    (void)q_idx; (void)w_idx; (void)idx_k_cache; (void)coarse_scores;
    (void)pos_start; (void)T; (void)n_coarse; (void)idx_heads; (void)w_scale;
#endif
}

// Stage 2: Full WMMA score scan emitting ONLY keys with ord_u32(score) >= tau_ord[t] into compact candidate lists.
// Eliminates writing 98%+ of the score matrix to DRAM at 128K-1M context!
__global__ void __launch_bounds__(128, 2) k_dsa_scores_filter_hip_wmma(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ w_idx,
    const __nv_bfloat16* __restrict__ idx_k_cache,
    const uint32_t* __restrict__ tau_ord,
    uint32_t* __restrict__ cand_idx,
    uint32_t* __restrict__ cand_ord,
    uint32_t* __restrict__ cand_cnts,
    int cand_cap, int pos_start, int T, int idx_heads, float w_scale) {
#if NCX_DSA_HAS_WMMA != 0
    constexpr int KSTR = 136;
    const int t0 = static_cast<int>(blockIdx.x) * 32;
    const int j0 = static_cast<int>(blockIdx.y) * 64;
    const int tc = min(32, T - t0);
    if (tc <= 0 || j0 > pos_start + t0 + tc - 1) return;
    const int jc = min(64, (pos_start + t0 + tc) - j0);

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int wq = wid >> 1;
    const int wk = wid & 1;
    const int q_m0 = wq * 16;
    const int k_n0 = wk * 32;

    __shared__ __align__(16) uint16_t sK[64][KSTR];
    __shared__ __align__(16) uint16_t sQ[32][KSTR];
    __shared__ float sW[32][8];
    __shared__ uint32_t sTau[32];

    if (tid < 32) {
        sTau[tid] = (tid < tc) ? tau_ord[t0 + tid] : 0xFFFFFFFFu;
        for (int h = 0; h < idx_heads; ++h) {
            sW[tid][h] = (tid < tc)
                ? (__bfloat162float(w_idx[(size_t)(t0 + tid) * idx_heads + h]) * w_scale)
                : 0.0f;
        }
    }
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int idx = tid + it * 128;
        const int jr = idx >> 4;
        const int kc = (idx & 15) << 3;
        const uint4 v = (jr < jc)
            ? *reinterpret_cast<const uint4*>(idx_k_cache + (size_t)(j0 + jr) * 128 + kc)
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sK[jr][kc]) = v;
    }

    dsa_f8 tot0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    dsa_f8 tot1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int h = 0; h < idx_heads; ++h) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * 128;
            const int qr = idx >> 4;
            const int kc = (idx & 15) << 3;
            const uint4 v = (qr < tc)
                ? *reinterpret_cast<const uint4*>(q_idx + ((size_t)(t0 + qr) * idx_heads + h) * 128 + kc)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sQ[qr][kc]) = v;
        }
        __syncthreads();
        dsa_f8 d0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        dsa_f8 d1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
#if NCX_DSA_HAS_WMMA == 12
            const int kh = k0 + hi * 8;
            const dsa_b8 aq = dsa_load_b8(&sQ[q_m0 + l16][kh]);
            const dsa_b8 bk0 = dsa_load_b8(&sK[k_n0 + l16][kh]);
            const dsa_b8 bk1 = dsa_load_b8(&sK[k_n0 + 16 + l16][kh]);
            d0 = dsa_wmma_bf16(aq, bk0, d0);
            d1 = dsa_wmma_bf16(aq, bk1, d1);
#else
            const dsa_b16 aq = dsa_load_b16(&sQ[q_m0 + l16][k0]);
            const dsa_b16 bk0 = dsa_load_b16(&sK[k_n0 + l16][k0]);
            const dsa_b16 bk1 = dsa_load_b16(&sK[k_n0 + 16 + l16][k0]);
            d0 = dsa_wmma_bf16(aq, bk0, d0);
            d1 = dsa_wmma_bf16(aq, bk1, d1);
#endif
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float wh = sW[q_m0 + dsa_wmma_row(hi, i)][h];
            tot0[i] = fmaf(wh, fmaxf(0.0f, d0[i]), tot0[i]);
            tot1[i] = fmaf(wh, fmaxf(0.0f, d1[i]), tot1[i]);
        }
        if (h + 1 < idx_heads) __syncthreads();
    }

    const int col0 = j0 + k_n0 + l16;
    const int col1 = col0 + 16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int qr = q_m0 + dsa_wmma_row(hi, i);
        if (qr < tc) {
            const int row_i = t0 + qr;
            const int lim = pos_start + row_i;
            const uint32_t tau = sTau[qr];
            const uint32_t o0 = ord_u32(tot0[i]);
            const uint32_t o1 = ord_u32(tot1[i]);
            if (col0 <= lim && o0 >= tau) {
                const uint32_t p = atomicAdd(&cand_cnts[row_i], 1u);
                if ((int)p < cand_cap) {
                    cand_idx[(size_t)row_i * cand_cap + p] = (uint32_t)col0;
                    cand_ord[(size_t)row_i * cand_cap + p] = o0;
                }
            }
            if (col1 <= lim && o1 >= tau) {
                const uint32_t p = atomicAdd(&cand_cnts[row_i], 1u);
                if ((int)p < cand_cap) {
                    cand_idx[(size_t)row_i * cand_cap + p] = (uint32_t)col1;
                    cand_ord[(size_t)row_i * cand_cap + p] = o1;
                }
            }
        }
    }
#else
    (void)q_idx; (void)w_idx; (void)idx_k_cache; (void)tau_ord;
    (void)cand_idx; (void)cand_ord; (void)cand_cnts; (void)cand_cap;
    (void)pos_start; (void)T; (void)idx_heads; (void)w_scale;
#endif
}
#endif  // STRATA_USE_HIP

// Stage 1b (portable CUDA + HIP): Exact 11+11+10-bit radix lower bound tau[t] = topk-th largest coarse score.
__global__ void __launch_bounds__(256) k_dsa_coarse_bound(
    const float* __restrict__ coarse_scores, int n_coarse, int coarse_stride, int pos_start, int topk,
    uint32_t* __restrict__ tau_ord_out, uint32_t* __restrict__ cand_cnts) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    const int valid = min(n_coarse, (pos_start + t) / coarse_stride + 1);
    if (tid == 0) cand_cnts[t] = 0u;
    if (valid <= topk) {
        if (tid == 0) tau_ord_out[t] = 0u;
        return;
    }
    const float* row = coarse_scores + (size_t)t * n_coarse;
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_grp[256];
    __shared__ uint32_t s_bin, s_rem, s_cnt;

    for (int b = tid; b < 2048; b += 256) s_hist[b] = 0u;
    __syncthreads();
    for (int i = tid; i < valid; i += 256) atomicAdd(&s_hist[ord_u32(row[i]) >> 21], 1u);
    __syncthreads();
    find_bin_desc<2048>(s_hist, s_grp, tid, (uint32_t)topk, s_bin, s_rem, s_cnt);
    uint32_t pref = s_bin << 21;
    uint32_t rem = s_rem;
    if (s_cnt > 1u) {
        for (int b = tid; b < 2048; b += 256) s_hist[b] = 0u;
        __syncthreads();
        for (int i = tid; i < valid; i += 256) {
            const uint32_t o = ord_u32(row[i]);
            if ((o & 0xFFE00000u) == pref) atomicAdd(&s_hist[(o >> 10) & 2047u], 1u);
        }
        __syncthreads();
        find_bin_desc<2048>(s_hist, s_grp, tid, rem, s_bin, s_rem, s_cnt);
        pref |= (s_bin << 10);
        rem = s_rem;
        if (s_cnt > 1u) {
            for (int b = tid; b < 1024; b += 256) s_hist[b] = 0u;
            __syncthreads();
            for (int i = tid; i < valid; i += 256) {
                const uint32_t o = ord_u32(row[i]);
                if ((o & 0xFFFFFC00u) == pref) atomicAdd(&s_hist[o & 1023u], 1u);
            }
            __syncthreads();
            find_bin_desc<1024>(s_hist, s_grp, tid, rem, s_bin, s_rem, s_cnt);
            pref |= s_bin;
        }
    }
    if (tid == 0) tau_ord_out[t] = pref;
}

// Stage 3 (portable CUDA + HIP): Extract exact top-K from compact filtered candidates.
// If cnt > cand_cap (or on CUDA if exact boundary tie exceeds topk, so tie-breaking stays 100% bit-exact),
// sets overflow_flag so caller cleanly falls back to dense radix top-k.
__global__ void __launch_bounds__(256) k_dsa_topk_from_cands(
    const uint32_t* __restrict__ cand_idx,
    const uint32_t* __restrict__ cand_ord,
    const uint32_t* __restrict__ cand_cnts,
    int cand_cap, int topk,
    int32_t* __restrict__ topk_out,
    uint32_t* __restrict__ overflow_flag) {
    const int t = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x;
    const uint32_t n = cand_cnts[t];
    if ((int)n > cand_cap || (int)n < topk) {
        if (tid == 0) atomicOr(overflow_flag, 1u);
        return;
    }
    const uint32_t* ci = cand_idx + (size_t)t * cand_cap;
    const uint32_t* co = cand_ord + (size_t)t * cand_cap;
    int32_t* out = topk_out + (size_t)t * topk;

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_grp[256];
    __shared__ uint32_t s_bin, s_rem, s_cnt, s_wcnt;

    for (int b = tid; b < 2048; b += 256) s_hist[b] = 0u;
    __syncthreads();
    for (uint32_t i = (uint32_t)tid; i < n; i += 256u) atomicAdd(&s_hist[co[i] >> 21], 1u);
    __syncthreads();
    find_bin_desc<2048>(s_hist, s_grp, tid, (uint32_t)topk, s_bin, s_rem, s_cnt);
    uint32_t pref = s_bin << 21;
    uint32_t rem = s_rem;
    if (s_cnt > 1u) {
        for (int b = tid; b < 2048; b += 256) s_hist[b] = 0u;
        __syncthreads();
        for (uint32_t i = (uint32_t)tid; i < n; i += 256u) {
            const uint32_t o = co[i];
            if ((o & 0xFFE00000u) == pref) atomicAdd(&s_hist[(o >> 10) & 2047u], 1u);
        }
        __syncthreads();
        find_bin_desc<2048>(s_hist, s_grp, tid, rem, s_bin, s_rem, s_cnt);
        pref |= (s_bin << 10);
        rem = s_rem;
        if (s_cnt > 1u) {
            for (int b = tid; b < 1024; b += 256) s_hist[b] = 0u;
            __syncthreads();
            for (uint32_t i = (uint32_t)tid; i < n; i += 256u) {
                const uint32_t o = co[i];
                if ((o & 0xFFFFFC00u) == pref) atomicAdd(&s_hist[o & 1023u], 1u);
            }
            __syncthreads();
            find_bin_desc<1024>(s_hist, s_grp, tid, rem, s_bin, s_rem, s_cnt);
            pref |= s_bin;
        }
    }
    const uint32_t thresh = pref;
    if (tid == 0) s_wcnt = 0u;
    __syncthreads();
    // Emit strictly above threshold first
    for (uint32_t i = (uint32_t)tid; i < n; i += 256u) {
        if (co[i] > thresh) {
            const uint32_t p = atomicAdd(&s_wcnt, 1u);
            if ((int)p < topk) out[p] = (int32_t)ci[i];
        }
    }
    __syncthreads();
    // Emit exact threshold ties (on CUDA, if total > topk trigger dense fallback for exact lowest-index tie-breaking)
    for (uint32_t i = (uint32_t)tid; i < n; i += 256u) {
        if (co[i] == thresh) {
            const uint32_t p = atomicAdd(&s_wcnt, 1u);
            if ((int)p < topk) out[p] = (int32_t)ci[i];
        }
    }
    __syncthreads();
#if !defined(STRATA_USE_HIP)
    if ((int)s_wcnt != topk) {
        if (tid == 0) atomicOr(overflow_flag, 1u);
        return;
    }
#endif
    // Bitonic sort out[0..topk-1] in ascending key order (topk == 2048 -> 8 elems/thread in SMEM)
    if (topk == 2048) {
        // Reuse s_hist[0..2047] as int32_t sort buffer in SMEM (8 KiB)
        for (int i = tid; i < 2048; i += 256) s_hist[i] = (uint32_t)out[i];
        __syncthreads();
        for (int k = 2; k <= 2048; k <<= 1) {
            for (int j = k >> 1; j > 0; j >>= 1) {
                for (int i = tid; i < 1024; i += 256) {
                    const int ix = ((i & ~(j - 1)) << 1) | (i & (j - 1));
                    const int iy = ix ^ j;
                    const bool asc = ((ix & k) == 0);
                    const int32_t a = (int32_t)s_hist[ix], b = (int32_t)s_hist[iy];
                    if ((asc && a > b) || (!asc && a < b)) {
                        s_hist[ix] = (uint32_t)b;
                        s_hist[iy] = (uint32_t)a;
                    }
                }
                __syncthreads();
            }
        }
        for (int i = tid; i < 2048; i += 256) out[i] = (int32_t)s_hist[i];
    }
}

struct DsaFilterBuf {
    uint32_t* tau = nullptr;
    uint32_t* cnts = nullptr;
    uint32_t* ovf = nullptr;
    uint32_t* h_ovf = nullptr;
    int cap_t = 0;
    bool ensure(int T) {
        if (T <= cap_t && tau && cnts && ovf && h_ovf) return true;
        if (tau) cudaFree(tau);
        if (cnts) cudaFree(cnts);
        if (ovf) cudaFree(ovf);
        if (h_ovf) cudaFreeHost(h_ovf);
        tau = cnts = ovf = h_ovf = nullptr;
        cap_t = 0;
        const int want = std::max(T, 512);
        if (cudaMalloc(&tau, (size_t)want * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&cnts, (size_t)want * sizeof(uint32_t)) != cudaSuccess ||
            cudaMalloc(&ovf, sizeof(uint32_t)) != cudaSuccess ||
            cudaMallocHost(&h_ovf, sizeof(uint32_t)) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        cap_t = want;
        return true;
    }
};
static DsaFilterBuf g_dsa_flt_devs[16];
inline DsaFilterBuf& cur_dsa_flt() {
    int dev = 0;
#if defined(STRATA_USE_HIP)
    (void)hipGetDevice(&dev);
#else
    (void)cudaGetDevice(&dev);
#endif
    return g_dsa_flt_devs[dev & 15];
}


// RDNA2 (gfx103x) 32x64 packed-FP16 fdot2 DSA Prefill Indexer (#11928: 3.33x vs portable, 100% top-2048 overlap, 0 B extra VRAM)
__global__ void __launch_bounds__(256, 2) k_dsa_idx_scores_fdot2_r2(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ w_idx,
    const __nv_bfloat16* __restrict__ idx_k_cache,
    float* __restrict__ scores,
    int pos_start, int T, int score_stride, int idx_heads, float w_scale) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
    defined(__gfx1033__) || defined(__gfx1034__) || defined(__gfx1035__) || defined(__gfx1036__))
    using h2_t = __fp16 __attribute__((ext_vector_type(2)));
    auto clamp_f16 = [](float v) -> __fp16 { return static_cast<__fp16>(fminf(fmaxf(v, -65504.0f), 65504.0f)); };
    const int t0 = static_cast<int>(blockIdx.x) * 32;
    const int j0 = static_cast<int>(blockIdx.y) * 64;
    const int tc = min(32, T - t0);
    if (tc <= 0 || j0 > pos_start + t0 + tc - 1) return;
    const int jc = min(64, (pos_start + t0 + tc) - j0);

    __shared__ __align__(16) h2_t sK[64][68];
    __shared__ __align__(16) h2_t sQ[64][36];
    __shared__ float sW[32][8];

    const int tid = threadIdx.x;
    const int tq = tid & 15;
    const int tk = tid >> 4;

    if (tid < 32) {
        for (int h = 0; h < idx_heads; ++h) {
            sW[tid][h] = (tid < tc)
                ? (__bfloat162float(w_idx[(size_t)(t0 + tid) * idx_heads + h]) * w_scale)
                : 0.0f;
        }
    }

    #pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * 256;
        const int jr = idx >> 4;
        const int kc = (idx & 15) << 3;
        if (jr < jc) {
            const uint4 v = *reinterpret_cast<const uint4*>(idx_k_cache + (size_t)(j0 + jr) * 128 + kc);
            const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(&v);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                h2_t p = {clamp_f16(__bfloat162float(bp[c * 2])),
                          clamp_f16(__bfloat162float(bp[c * 2 + 1]))};
                sK[(kc >> 1) + c][jr] = p;
            }
        } else {
            const h2_t z = {static_cast<__fp16>(0.0f), static_cast<__fp16>(0.0f)};
            #pragma unroll
            for (int c = 0; c < 4; ++c) sK[(kc >> 1) + c][jr] = z;
        }
    }

    float tot[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) tot[i][j] = 0.0f;

    for (int h = 0; h < idx_heads; ++h) {
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 256;
            const int qr = idx >> 4;
            const int kc = (idx & 15) << 3;
            if (qr < tc) {
                const uint4 v = *reinterpret_cast<const uint4*>(q_idx + ((size_t)(t0 + qr) * idx_heads + h) * 128 + kc);
                const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(&v);
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    h2_t p = {clamp_f16(__bfloat162float(bp[c * 2])),
                              clamp_f16(__bfloat162float(bp[c * 2 + 1]))};
                    sQ[(kc >> 1) + c][qr] = p;
                }
            } else {
                const h2_t z = {static_cast<__fp16>(0.0f), static_cast<__fp16>(0.0f)};
                #pragma unroll
                for (int c = 0; c < 4; ++c) sQ[(kc >> 1) + c][qr] = z;
            }
        }
        __syncthreads();

        float d[2][4];
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j) d[i][j] = 0.0f;

        #pragma unroll 4
        for (int k = 0; k < 64; ++k) {
            const h2_t q0 = sQ[k][tq * 2 + 0];
            const h2_t q1 = sQ[k][tq * 2 + 1];
            const h2_t k0 = sK[k][tk * 4 + 0];
            const h2_t k1 = sK[k][tk * 4 + 1];
            const h2_t k2 = sK[k][tk * 4 + 2];
            const h2_t k3 = sK[k][tk * 4 + 3];
            d[0][0] = __builtin_amdgcn_fdot2(q0, k0, d[0][0], false);
            d[0][1] = __builtin_amdgcn_fdot2(q0, k1, d[0][1], false);
            d[0][2] = __builtin_amdgcn_fdot2(q0, k2, d[0][2], false);
            d[0][3] = __builtin_amdgcn_fdot2(q0, k3, d[0][3], false);
            d[1][0] = __builtin_amdgcn_fdot2(q1, k0, d[1][0], false);
            d[1][1] = __builtin_amdgcn_fdot2(q1, k1, d[1][1], false);
            d[1][2] = __builtin_amdgcn_fdot2(q1, k2, d[1][2], false);
            d[1][3] = __builtin_amdgcn_fdot2(q1, k3, d[1][3], false);
        }

        const float w0 = sW[tq * 2 + 0][h];
        const float w1 = sW[tq * 2 + 1][h];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            tot[0][j] = fmaf(w0, fmaxf(0.0f, d[0][j]), tot[0][j]);
            tot[1][j] = fmaf(w1, fmaxf(0.0f, d[1][j]), tot[1][j]);
        }
        if (h + 1 < idx_heads) __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int qr = tq * 2 + i;
        if (qr < tc) {
            const int lim = pos_start + t0 + qr;
            float* srow = scores + (size_t)(t0 + qr) * score_stride;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = j0 + tk * 4 + j;
                if (col <= lim) srow[col] = tot[i][j];
            }
        }
    }
#else
    (void)q_idx; (void)w_idx; (void)idx_k_cache; (void)scores;
    (void)pos_start; (void)T; (void)score_stride; (void)idx_heads; (void)w_scale;
#endif
}

// Whole-Row Prefill MQA for Q8_0 KV cache (HD=256, #11928: +16.1% 16K prefill on RDNA3, +29.5% on RDNA4)
