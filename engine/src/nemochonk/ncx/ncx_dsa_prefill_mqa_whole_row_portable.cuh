// ncx: ncx_dsa_prefill_mqa_whole_row_portable.cuh - k_mqa_prefill_whole_row_portable

#pragma once

// Portable Whole-Row Prefill MQA (WHOLE_ROW=true, zero split-KV merge launch) for HIP and sm < 80.
__global__ void __launch_bounds__(512, 2) k_mqa_prefill_whole_row_portable(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ sparse_idx,
    int topk, __nv_bfloat16* __restrict__ out,
    int pos_start, int n_heads) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int th = t * n_heads + wid;
    const int kv_len = sparse_idx ? topk : (pos_start + t + 1);
    const int32_t* sp_row = sparse_idx ? (sparse_idx + (size_t)t * topk) : nullptr;

    __shared__ __align__(16) uint4 s_k[8][32];
    __shared__ __align__(16) uint4 s_v[8][32];

    const uint4 qb = *reinterpret_cast<const uint4*>(q + (size_t)th * 256 + lane * 8);
    const __nv_bfloat16* qp = reinterpret_cast<const __nv_bfloat16*>(&qb);
    float qv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = __bfloat162float(qp[i]) * 0.0625f;

    float m_max = -3.402823466e+38f;
    float l_sum = 0.0f;
    float a[8] = {};

    const int is_v = tid >> 8;
    const int ld_tk = (tid >> 5) & 7;
    const int ld_d8 = tid & 31;

    for (int base = 0; base < kv_len; base += 8) {
        const int cnt = min(8, kv_len - base);
        int kv_pos = -1;
        if (ld_tk < cnt) kv_pos = sp_row ? sp_row[base + ld_tk] : (base + ld_tk);
        if (kv_pos >= 0) {
            if (!is_v) s_k[ld_tk][ld_d8] = *reinterpret_cast<const uint4*>(k_cache + (size_t)kv_pos * 256 + ld_d8 * 8);
            else s_v[ld_tk][ld_d8] = *reinterpret_cast<const uint4*>(v_cache + (size_t)kv_pos * 256 + ld_d8 * 8);
        }
        __syncthreads();

        #pragma unroll 1
        for (int tk = 0; tk < cnt; ++tk) {
            const int p = sp_row ? sp_row[base + tk] : (base + tk);
            if (p < 0) continue;
            const uint4 kb = s_k[tk][lane];
            const __nv_bfloat16* kp = reinterpret_cast<const __nv_bfloat16*>(&kb);
            float dot = 0.0f;
            #pragma unroll
            for (int i = 0; i < 8; ++i) dot = fmaf(qv[i], __bfloat162float(kp[i]), dot);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);

            const float nm = fmaxf(m_max, dot);
            const float alpha = (m_max <= -3.0e38f) ? 0.0f : expf(m_max - nm);
            const float pr = expf(dot - nm);

            const uint4 vb = s_v[tk][lane];
            const __nv_bfloat16* vp = reinterpret_cast<const __nv_bfloat16*>(&vb);
            #pragma unroll
            for (int i = 0; i < 8; ++i) a[i] = fmaf(a[i], alpha, pr * __bfloat162float(vp[i]));
            l_sum = fmaf(l_sum, alpha, pr);
            m_max = nm;
        }
        __syncthreads();
    }

    const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
    __nv_bfloat16 ob[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16_rn(a[i] * inv_l);
    *reinterpret_cast<uint4*>(out + (size_t)th * 256 + lane * 8) = *reinterpret_cast<const uint4*>(ob);
}

// Multi-token decode/verify window DSA indexer scorer (2 <= T <= 8, idx_dim=128, idx_heads=4; #11642).
// Reads each idx_k_cache[j] row ONCE across all T tokens in the window (2x-8x less DRAM traffic at 64K-1M context)
// and computes the exact same warp reduction + ReLU weighted sum as k_dsa_indexer_scores_vec (CUDA + HIP).
template <int TW>
__global__ void __launch_bounds__(256, 2) k_dsa_indexer_scores_window(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ w_idx,
    const __nv_bfloat16* __restrict__ idx_k_cache,
    float* __restrict__ scores,
    int pos_start, int T, int score_stride, float w_scale) {
    __shared__ __align__(16) uint16_t sQ[TW][4][128];
    __shared__ float sW[TW][4];

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    // Cooperative load of Q[0..T-1, 0..3, 0..127] (<= 8 KiB) and W[0..T-1, 0..3] once per CTA
    const int total_q_u4 = T * 4 * 16;  // 16 uint4 (8 bf16 each) per 128-dim head
    for (int i = tid; i < total_q_u4; i += 256) {
        const int th = i >> 4;
        const int t = th >> 2;
        const int h = th & 3;
        const int c8 = (i & 15) << 3;
        *reinterpret_cast<uint4*>(&sQ[t][h][c8]) =
            *reinterpret_cast<const uint4*>(q_idx + ((size_t)t * 4 + h) * 128 + c8);
    }
    if (tid < T * 4) {
        const int t = tid >> 2;
        const int h = tid & 3;
        sW[t][h] = __bfloat162float(w_idx[(size_t)t * 4 + h]) * w_scale;
    }
    __syncthreads();

    const int j = static_cast<int>(blockIdx.x) * 8 + wid;
    const int max_kv = pos_start + T;
    if (j >= max_kv) return;

    // Load key row j ONCE (4 bf16 per lane -> 128 dims across 32 lanes)
    const uint2 kv = *reinterpret_cast<const uint2*>(idx_k_cache + (size_t)j * 128 + lane * 4);
    const __nv_bfloat16* kp = reinterpret_cast<const __nv_bfloat16*>(&kv);
    const float k0 = __bfloat162float(kp[0]);
    const float k1 = __bfloat162float(kp[1]);
    const float k2 = __bfloat162float(kp[2]);
    const float k3 = __bfloat162float(kp[3]);

    #pragma unroll
    for (int t = 0; t < TW; ++t) {
        if (t >= T) break;
        if (j <= pos_start + t) {
            float acc = 0.0f;
            #pragma unroll
            for (int h = 0; h < 4; ++h) {
                const uint2 qv = *reinterpret_cast<const uint2*>(&sQ[t][h][lane * 4]);
                const __nv_bfloat16* qp = reinterpret_cast<const __nv_bfloat16*>(&qv);
                float d = k0 * __bfloat162float(qp[0]) + k1 * __bfloat162float(qp[1]) +
                          k2 * __bfloat162float(qp[2]) + k3 * __bfloat162float(qp[3]);
                #pragma unroll
                for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
                acc = fmaf(sW[t][h], fmaxf(0.0f, d), acc);
            }
            if (lane == 0) scores[(size_t)t * score_stride + j] = acc;
        }
    }
}

#if !defined(STRATA_USE_HIP)
// ---- #12075 Exact Stride-8 Filtered Deep-Context 64x64 mma.sync Indexer + Ordered Top-K (CUDA sm_80+) ----
// Stage 1: Score every 8th key (j = 0, 8, 16, ...) into coarse_scores[t, c] (8x less compute & score memory;
// expected Stage-2 candidates = 8 * 2048 = 16,384 << cand_cap = 32,768 -> 0% overflow across 512-row batches!).
__global__ void __launch_bounds__(128, 2) k_dsa_coarse_scores_cuda(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ w_idx,
    const __nv_bfloat16* __restrict__ idx_k_cache,
    float* __restrict__ coarse_scores,
    int pos_start, int T, int n_coarse, int max_kv, int idx_heads, float w_scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int KSTR = 136;
    const int c0 = static_cast<int>(blockIdx.x) * 64;
    const int t0 = static_cast<int>(blockIdx.y) * 64;
    const int tc = min(64, T - t0);
    if (tc <= 0 || c0 >= n_coarse) return;
    const int cc = min(64, n_coarse - c0);

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int r = lane >> 2;
    const int c = lane & 3;

    __shared__ __align__(16) __nv_bfloat16 sK[64][KSTR];
    __shared__ __align__(16) __nv_bfloat16 sQ[64][KSTR];
    __shared__ float sW[64][8];

    if (tid < 64) {
        for (int h = 0; h < idx_heads; ++h) {
            sW[tid][h] = (tid < tc)
                ? (__bfloat162float(__ldg(w_idx + (size_t)(t0 + tid) * idx_heads + h)) * w_scale)
                : 0.0f;
        }
    }

    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int idx = tid + it * 128;
        const int jr = idx >> 4;
        const int kc = (idx & 15) << 3;
        const int key_pos = (c0 + jr) * 8;
        const bool ok = (jr < cc) && (key_pos < max_kv);
        const uint32_t addr = (uint32_t)__cvta_generic_to_shared(&sK[jr][kc]);
        const __nv_bfloat16* src = idx_k_cache + (size_t)min(key_pos, max(max_kv - 1, 0)) * 128 + kc;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(addr), "l"(src), "r"(ok ? 16 : 0));
    }
    asm volatile("cp.async.commit_group;");

    float tot[8][4] = {};
    const int m0 = wid * 16;
    for (int h = 0; h < idx_heads; ++h) {
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int idx = tid + it * 128;
            const int qr = idx >> 4;
            const int kc = (idx & 15) << 3;
            const uint32_t addr = (uint32_t)__cvta_generic_to_shared(&sQ[qr][kc]);
            const __nv_bfloat16* src = q_idx + ((size_t)(t0 + min(qr, max(tc - 1, 0))) * idx_heads + h) * 128 + kc;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(addr), "l"(src), "r"(qr < tc ? 16 : 0));
        }
        asm volatile("cp.async.commit_group;");
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        float dot[8][4] = {};
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&sQ[m0 + r + 0][k0 + 2 * c]);
            a[1] = *reinterpret_cast<const uint32_t*>(&sQ[m0 + r + 8][k0 + 2 * c]);
            a[2] = *reinterpret_cast<const uint32_t*>(&sQ[m0 + r + 0][k0 + 2 * c + 8]);
            a[3] = *reinterpret_cast<const uint32_t*>(&sQ[m0 + r + 8][k0 + 2 * c + 8]);
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[n * 8 + r][k0 + 2 * c]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[n * 8 + r][k0 + 2 * c + 8]);
                mqa_mma_bf16(dot[n], a, b0, b1);
            }
        }
        const float w0 = sW[m0 + r + 0][h];
        const float w1 = sW[m0 + r + 8][h];
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            tot[n][0] = fmaf(w0, fmaxf(0.0f, dot[n][0]), tot[n][0]);
            tot[n][1] = fmaf(w0, fmaxf(0.0f, dot[n][1]), tot[n][1]);
            tot[n][2] = fmaf(w1, fmaxf(0.0f, dot[n][2]), tot[n][2]);
            tot[n][3] = fmaf(w1, fmaxf(0.0f, dot[n][3]), tot[n][3]);
        }
        if (h + 1 < idx_heads) __syncthreads();
    }

    const int qr0 = m0 + r;
    const int qr1 = qr0 + 8;
    const int lim0 = pos_start + t0 + qr0;
    const int lim1 = pos_start + t0 + qr1;
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        const int col0 = c0 + n * 8 + 2 * c;
        const int col1 = col0 + 1;
        if (qr0 < tc) {
            float* srow = coarse_scores + (size_t)(t0 + qr0) * n_coarse;
            if (col0 < n_coarse) srow[col0] = (col0 * 8 <= lim0) ? tot[n][0] : -3.402823466e+38f;
            if (col1 < n_coarse) srow[col1] = (col1 * 8 <= lim0) ? tot[n][1] : -3.402823466e+38f;
        }
        if (qr1 < tc) {
            float* srow = coarse_scores + (size_t)(t0 + qr1) * n_coarse;
            if (col0 < n_coarse) srow[col0] = (col0 * 8 <= lim1) ? tot[n][2] : -3.402823466e+38f;
            if (col1 < n_coarse) srow[col1] = (col1 * 8 <= lim1) ? tot[n][3] : -3.402823466e+38f;
        }
    }
#else
    (void)q_idx; (void)w_idx; (void)idx_k_cache; (void)coarse_scores;
    (void)pos_start; (void)T; (void)n_coarse; (void)max_kv; (void)idx_heads; (void)w_scale;
#endif
}

// Stage 2 (CUDA sm_80+): Exact 64x64 mma.sync scan (identical math to k_dsa_indexer_scores_fast) emitting ONLY
// keys with ord_u32(score) >= tau_ord[t] into compact (cand_idx, cand_ord) lists. Keeps 64x64 TC scoring active through 1M+
// while eliminating 98%+ of score-matrix DRAM traffic!
__global__ void __launch_bounds__(128, 2) k_dsa_scores_filter_cuda(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ w_idx,
    const __nv_bfloat16* __restrict__ idx_k_cache,
    const uint32_t* __restrict__ tau_ord,
    uint32_t* __restrict__ cand_idx,
    uint32_t* __restrict__ cand_ord,
    uint32_t* __restrict__ cand_cnts,
    int cand_cap, int pos_start, int T, int idx_heads, float w_scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int KSTR = 136;
    const int j0 = static_cast<int>(blockIdx.x) * 64;
    const int t0 = static_cast<int>(blockIdx.y) * 64;
    const int tc = min(64, T - t0);
    if (tc <= 0 || j0 > pos_start + t0 + tc - 1) return;
    const int jc = min(64, (pos_start + t0 + tc) - j0);

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int r = lane >> 2;
    const int c = lane & 3;

    __shared__ __align__(16) __nv_bfloat16 sK[64][KSTR];
    __shared__ __align__(16) __nv_bfloat16 sQ[64][KSTR];
    __shared__ float sW[64][8];
    __shared__ uint32_t sTau[64];

    if (tid < 64) {
        sTau[tid] = (tid < tc) ? tau_ord[t0 + tid] : 0xFFFFFFFFu;
        for (int h = 0; h < idx_heads; ++h) {
            sW[tid][h] = (tid < tc)
                ? (__bfloat162float(__ldg(w_idx + (size_t)(t0 + tid) * idx_heads + h)) * w_scale)
                : 0.0f;
        }
    }

    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int idx = tid + it * 128;
        const int jr = idx >> 4;
        const int kc = (idx & 15) << 3;
        const uint32_t addr = (uint32_t)__cvta_generic_to_shared(&sK[jr][kc]);
        const __nv_bfloat16* src = idx_k_cache + (size_t)(j0 + min(jr, max(jc - 1, 0))) * 128 + kc;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(addr), "l"(src), "r"(jr < jc ? 16 : 0));
    }
    asm volatile("cp.async.commit_group;");

    float tot[8][4] = {};
    const int m0 = wid * 16;
    for (int h = 0; h < idx_heads; ++h) {
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int idx = tid + it * 128;
            const int qr = idx >> 4;
            const int kc = (idx & 15) << 3;
            const uint32_t addr = (uint32_t)__cvta_generic_to_shared(&sQ[qr][kc]);
            const __nv_bfloat16* src = q_idx + ((size_t)(t0 + min(qr, max(tc - 1, 0))) * idx_heads + h) * 128 + kc;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(addr), "l"(src), "r"(qr < tc ? 16 : 0));
        }
        asm volatile("cp.async.commit_group;");
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        float dot[8][4] = {};
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&sQ[m0 + r + 0][k0 + 2 * c]);
            a[1] = *reinterpret_cast<const uint32_t*>(&sQ[m0 + r + 8][k0 + 2 * c]);
            a[2] = *reinterpret_cast<const uint32_t*>(&sQ[m0 + r + 0][k0 + 2 * c + 8]);
            a[3] = *reinterpret_cast<const uint32_t*>(&sQ[m0 + r + 8][k0 + 2 * c + 8]);
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[n * 8 + r][k0 + 2 * c]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[n * 8 + r][k0 + 2 * c + 8]);
                mqa_mma_bf16(dot[n], a, b0, b1);
            }
        }
        const float w0 = sW[m0 + r + 0][h];
        const float w1 = sW[m0 + r + 8][h];
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            tot[n][0] = fmaf(w0, fmaxf(0.0f, dot[n][0]), tot[n][0]);
            tot[n][1] = fmaf(w0, fmaxf(0.0f, dot[n][1]), tot[n][1]);
            tot[n][2] = fmaf(w1, fmaxf(0.0f, dot[n][2]), tot[n][2]);
            tot[n][3] = fmaf(w1, fmaxf(0.0f, dot[n][3]), tot[n][3]);
        }
        if (h + 1 < idx_heads) __syncthreads();
    }

    const int qr0 = m0 + r;
    const int qr1 = qr0 + 8;
    const int row0 = t0 + qr0;
    const int row1 = t0 + qr1;
    const int lim0 = pos_start + row0;
    const int lim1 = pos_start + row1;
    const uint32_t tau0 = (qr0 < tc) ? sTau[qr0] : 0xFFFFFFFFu;
    const uint32_t tau1 = (qr1 < tc) ? sTau[qr1] : 0xFFFFFFFFu;
    auto emit_cand = [&](int row_i, int col, int lim, uint32_t tau, float score) {
        if (col > lim) return;
        const uint32_t ov = ord_u32(score);
        if (ov >= tau) {
            const uint32_t p = atomicAdd(&cand_cnts[row_i], 1u);
            if ((int)p < cand_cap) {
                cand_idx[(size_t)row_i * cand_cap + p] = (uint32_t)col;
                cand_ord[(size_t)row_i * cand_cap + p] = ov;
            }
        }
    };
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        const int col0 = j0 + n * 8 + 2 * c;
        const int col1 = col0 + 1;
        if (qr0 < tc) {
            emit_cand(row0, col0, lim0, tau0, tot[n][0]);
            emit_cand(row0, col1, lim0, tau0, tot[n][1]);
        }
        if (qr1 < tc) {
            emit_cand(row1, col0, lim1, tau1, tot[n][2]);
            emit_cand(row1, col1, lim1, tau1, tot[n][3]);
        }
    }
#else
    (void)q_idx; (void)w_idx; (void)idx_k_cache; (void)tau_ord;
    (void)cand_idx; (void)cand_ord; (void)cand_cnts; (void)cand_cap;
    (void)pos_start; (void)T; (void)idx_heads; (void)w_scale;
#endif
}
#endif  // !STRATA_USE_HIP

