// ncx: ncx_dsa_prefill_mqa_whole_row_q8.cuh - k_mqa_prefill_whole_row_q8

#pragma once

__global__ void __launch_bounds__(512, 2) k_mqa_prefill_whole_row_q8(
    const __nv_bfloat16* __restrict__ q,
    const uint8_t* __restrict__ k_cache,
    const uint8_t* __restrict__ v_cache,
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

    __shared__ __align__(16) int2 s_kq[8][32];
    __shared__ float s_ksc[8][8];
    __shared__ __align__(16) float s_v[8][256];

    const uint4 qb = *reinterpret_cast<const uint4*>(q + (size_t)th * 256 + lane * 8);
    const __nv_bfloat16* qp = reinterpret_cast<const __nv_bfloat16*>(&qb);
    float qv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = __bfloat162float(qp[i]) * 0.0625f;

    float qm = fmaxf(fmaxf(fmaxf(fabsf(qv[0]), fabsf(qv[1])), fmaxf(fabsf(qv[2]), fabsf(qv[3]))),
                     fmaxf(fmaxf(fabsf(qv[4]), fabsf(qv[5])), fmaxf(fabsf(qv[6]), fabsf(qv[7]))));
    qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, 1));
    qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, 2));
    const float q_sc = (qm > 0.0f) ? (qm * (1.0f / 127.0f)) : 0.0f;
    const float q_inv = (qm > 0.0f) ? (127.0f / qm) : 0.0f;
    uint32_t qp0 = 0u, qp1 = 0u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int i0 = max(-127, min(127, __float2int_rn(qv[k] * q_inv)));
        int i1 = max(-127, min(127, __float2int_rn(qv[k + 4] * q_inv)));
        qp0 |= (static_cast<uint32_t>(i0 & 0xFF) << (8 * k));
        qp1 |= (static_cast<uint32_t>(i1 & 0xFF) << (8 * k));
    }
    const int2 q_i8 = make_int2(static_cast<int>(qp0), static_cast<int>(qp1));
    const int lane_blk = lane >> 2;

    float m_max = -3.402823466e+38f;
    float l_sum = 0.0f;
    float a[8] = {};

    const int is_v = tid >> 8;
    const int ld_tk = (tid >> 5) & 7;
    const int ld_d8 = tid & 31;
    const int blk = ld_d8 >> 2;
    const int sub = ld_d8 & 3;

    for (int base = 0; base < kv_len; base += 8) {
        const int cnt = min(8, kv_len - base);
        int kv_pos = -1;
        if (ld_tk < cnt) kv_pos = sp_row ? sp_row[base + ld_tk] : (base + ld_tk);
        if (kv_pos >= 0) {
            const uint8_t* src_blk = (is_v ? v_cache : k_cache) + (size_t)kv_pos * 272u + (size_t)blk * 34u;
            const uint16_t d_bits = *reinterpret_cast<const uint16_t*>(src_blk);
            const float d = __half2float(__ushort_as_half(d_bits));
            const uint16_t* qp16 = reinterpret_cast<const uint16_t*>(src_blk + 2 + sub * 8);
            const uint16_t u0 = qp16[0], u1 = qp16[1], u2 = qp16[2], u3 = qp16[3];
            if (!is_v) {
                const uint32_t k0 = static_cast<uint32_t>(u0) | (static_cast<uint32_t>(u1) << 16);
                const uint32_t k1 = static_cast<uint32_t>(u2) | (static_cast<uint32_t>(u3) << 16);
                s_kq[ld_tk][ld_d8] = make_int2(static_cast<int>(k0), static_cast<int>(k1));
                if (sub == 0) s_ksc[ld_tk][blk] = d;
            } else {
                float* dst = s_v[ld_tk] + ld_d8 * 8;
                dst[0] = d * static_cast<float>(static_cast<int8_t>(u0 & 0xFFu));
                dst[1] = d * static_cast<float>(static_cast<int8_t>(u0 >> 8));
                dst[2] = d * static_cast<float>(static_cast<int8_t>(u1 & 0xFFu));
                dst[3] = d * static_cast<float>(static_cast<int8_t>(u1 >> 8));
                dst[4] = d * static_cast<float>(static_cast<int8_t>(u2 & 0xFFu));
                dst[5] = d * static_cast<float>(static_cast<int8_t>(u2 >> 8));
                dst[6] = d * static_cast<float>(static_cast<int8_t>(u3 & 0xFFu));
                dst[7] = d * static_cast<float>(static_cast<int8_t>(u3 >> 8));
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (int tk = 0; tk < cnt; ++tk) {
            const int p = sp_row ? sp_row[base + tk] : (base + tk);
            if (p < 0) continue;
            const int2 kq = s_kq[tk][lane];
            int idot = __dp4a(q_i8.x, kq.x, 0);
            idot = __dp4a(q_i8.y, kq.y, idot);
            float dot = (q_sc * s_ksc[tk][lane_blk]) * static_cast<float>(idot);
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__))
            dot += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(dot), 0x161, 0xf, 0xf, false));
            dot += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(dot), 0x162, 0xf, 0xf, false));
            dot += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(dot), 0x164, 0xf, 0xf, false));
            dot += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(dot), 0x168, 0xf, 0xf, false));
            dot += __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(dot), 0x76543210, 0xfedcba98, false, false));
#else
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) dot += __shfl_xor_sync(0xffffffffu, dot, o);
#endif
            const float nm = fmaxf(m_max, dot);
            const float alpha = (m_max <= -3.0e38f) ? 0.0f : exp2f((m_max - nm) * 1.4426950408889634f);
            const float pr = exp2f((dot - nm) * 1.4426950408889634f);

            const float4 v0 = *reinterpret_cast<const float4*>(&s_v[tk][lane * 8 + 0]);
            const float4 v1 = *reinterpret_cast<const float4*>(&s_v[tk][lane * 8 + 4]);
            a[0] = fmaf(a[0], alpha, pr * v0.x);
            a[1] = fmaf(a[1], alpha, pr * v0.y);
            a[2] = fmaf(a[2], alpha, pr * v0.z);
            a[3] = fmaf(a[3], alpha, pr * v0.w);
            a[4] = fmaf(a[4], alpha, pr * v1.x);
            a[5] = fmaf(a[5], alpha, pr * v1.y);
            a[6] = fmaf(a[6], alpha, pr * v1.z);
            a[7] = fmaf(a[7], alpha, pr * v1.w);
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

static bool launch_mqa_prefill_whole_row_q8_impl(const __nv_bfloat16* q, const uint8_t* k_cache, const uint8_t* v_cache,
                                                 const int32_t* sparse_idx, int topk, __nv_bfloat16* out,
                                                 int pos_start, int T, int n_heads, cudaStream_t st) {
    if (T <= 8 || n_heads != 16) return false;
    static bool logged = false;
    if (!logged) {
        logged = true;
        std::fprintf(stderr, "[ncx] HIP whole-row sdot4 Q8_0 MQA prefill active\n");
    }
    k_mqa_prefill_whole_row_q8<<<T, 512, 0, st>>>(q, k_cache, v_cache, sparse_idx, topk, out, pos_start, n_heads);
    return true;
}

static bool launch_dsa_indexer_topk_filtered_impl(
    const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx, const __nv_bfloat16* idx_k_cache,
    float* score_scratch, size_t score_scratch_elems, int32_t* topk_out,
    int pos_start, int T, int idx_heads, int idx_dim, int topk, int sm_ver, cudaStream_t st) {
    static const int flt_env = std::getenv("NCX_DSA_FILTER") ? std::atoi(std::getenv("NCX_DSA_FILTER")) : 1;
    const int max_kv = pos_start + T;
#if defined(STRATA_USE_HIP)
    constexpr int COARSE_STRIDE = 16;
    const int min_kv = 65536;
#else
    constexpr int COARSE_STRIDE = 8;  // expected Stage-2 candidates = 8 * 2048 = 16,384 << cand_cap = 32,768 (0% overflow!)
    const int min_kv = 131072;
#endif
    const int n_coarse = (max_kv + COARSE_STRIDE - 1) / COARSE_STRIDE;
    if (!flt_env || idx_dim != 128 || idx_heads <= 0 || idx_heads > 8 || topk != 2048 || max_kv < min_kv || n_coarse <= topk) {
        return false;
    }
#if defined(STRATA_USE_HIP)
    (void)sm_ver;
    if (dsa_hip_arch_gen() < 11 || T < 16) return false;
#else
    if (sm_ver < 80 || T < 32) return false;
#endif
    // Reuse score_scratch: cand_cap pairs of (uint32_t idx, uint32_t ord) per query row = 2 * cand_cap uint32_t/row
    const int cand_cap = (int)std::min<size_t>(32768u, score_scratch_elems / (size_t)(2 * T));
#if defined(STRATA_USE_HIP)
    if (cand_cap < 8192 || (size_t)T * (size_t)n_coarse > score_scratch_elems) return false;
#else
    if (cand_cap < 24576 || (size_t)T * (size_t)n_coarse > score_scratch_elems) return false;
#endif
    auto& flt = cur_dsa_flt();
    if (!flt.ensure(T)) return false;

    const float w_scale = 1.0f / sqrtf((float)(idx_dim * idx_heads));
#if defined(STRATA_USE_HIP)
    k_dsa_coarse_scores_hip_wmma<<<dim3((T + 31) / 32, (n_coarse + 63) / 64), 128, 0, st>>>(
        q_idx, w_idx, idx_k_cache, score_scratch, pos_start, T, n_coarse, idx_heads, w_scale);
#else
    k_dsa_coarse_scores_cuda<<<dim3((n_coarse + 63) / 64, (T + 63) / 64), 128, 0, st>>>(
        q_idx, w_idx, idx_k_cache, score_scratch, pos_start, T, n_coarse, max_kv, idx_heads, w_scale);
#endif
    k_dsa_coarse_bound<<<T, 256, 0, st>>>(score_scratch, n_coarse, COARSE_STRIDE, pos_start, topk, flt.tau, flt.cnts);
    uint32_t* cand_idx = reinterpret_cast<uint32_t*>(score_scratch);
    uint32_t* cand_ord = cand_idx + (size_t)T * (size_t)cand_cap;
#if defined(STRATA_USE_HIP)
    k_dsa_scores_filter_hip_wmma<<<dim3((T + 31) / 32, (max_kv + 63) / 64), 128, 0, st>>>(
        q_idx, w_idx, idx_k_cache, flt.tau, cand_idx, cand_ord, flt.cnts,
        cand_cap, pos_start, T, idx_heads, w_scale);
#else
    k_dsa_scores_filter_cuda<<<dim3((max_kv + 63) / 64, (T + 63) / 64), 128, 0, st>>>(
        q_idx, w_idx, idx_k_cache, flt.tau, cand_idx, cand_ord, flt.cnts,
        cand_cap, pos_start, T, idx_heads, w_scale);
#endif
    cudaMemsetAsync(flt.ovf, 0, sizeof(uint32_t), st);
    k_dsa_topk_from_cands<<<T, 256, 0, st>>>(cand_idx, cand_ord, flt.cnts, cand_cap, topk, topk_out, flt.ovf);
    cudaMemcpyAsync(flt.h_ovf, flt.ovf, sizeof(uint32_t), cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
    return (*flt.h_ovf) == 0u;
}

#if !defined(STRATA_USE_HIP)
// sm_70 whole-row MQA on the FP16 tensor cores (wmma 16x16x16, FP32 accumulate): the 16 query heads of a token are one 16-row tile,
// keys in tiles of 16 with a per-tile online softmax; K/V rows bf16 -> FP16 (saturating) in shared memory; O (16 x 256) in FP32 registers.
namespace mqa70 {
constexpr int KT = 16;
constexpr int LDH = 256 + 8;
constexpr int LDS = 16 + 4;
constexpr int LDP = 16 + 8;
constexpr int LDO = 256 + 4;
constexpr int SM_Q = 16 * LDH * 2;
constexpr int SM_K = KT * LDH * 2;
constexpr int SM_V = KT * LDH * 2;
constexpr int SM_S = 4 * 16 * LDS * 4;
constexpr int SM_P = 16 * LDP * 2;
constexpr int SM_O = 16 * LDO * 4;
constexpr int SMEM = SM_Q + SM_K + SM_V + SM_S + SM_P + SM_O;

__device__ __forceinline__ void bf8_to_h8(const uint4& raw, float scale, __half* dst) {
    const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&raw);
    __align__(16) __half hv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) hv[i] = __float2half_rn(fminf(fmaxf(__bfloat162float(b[i]) * scale, -65504.f), 65504.f));
    *reinterpret_cast<uint4*>(dst) = *reinterpret_cast<const uint4*>(hv);
}
}  // namespace mqa70

template <bool SPARSE>
__global__ void __launch_bounds__(128, 2) k_mqa_prefill_wmma_v70(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k_cache,
    const __nv_bfloat16* __restrict__ v_cache,
    const int32_t* __restrict__ sparse_idx,
    int topk, __nv_bfloat16* __restrict__ out, int pos_start) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    (void)q; (void)k_cache; (void)v_cache; (void)sparse_idx; (void)topk; (void)out; (void)pos_start;
#else
    using namespace nvcuda;
    using namespace mqa70;
    extern __shared__ __align__(128) uint8_t smem_raw[];
    __half* sQ = reinterpret_cast<__half*>(smem_raw);
    __half* sK = reinterpret_cast<__half*>(smem_raw + SM_Q);
    __half* sV = reinterpret_cast<__half*>(smem_raw + SM_Q + SM_K);
    float* sS = reinterpret_cast<float*>(smem_raw + SM_Q + SM_K + SM_V);
    __half* sP = reinterpret_cast<__half*>(smem_raw + SM_Q + SM_K + SM_V + SM_S);
    float* sO = reinterpret_cast<float*>(smem_raw + SM_Q + SM_K + SM_V + SM_S + SM_P);
    __shared__ int s_ok[KT];
    __shared__ float s_alpha[16];

    const int t = blockIdx.x;
    const int tid = threadIdx.x, warp = tid >> 5;
    const int kv_len = SPARSE ? topk : (pos_start + t + 1);
    const int32_t* sp_row = SPARSE ? (sparse_idx + (size_t)t * topk) : nullptr;

    for (int i = tid; i < 16 * 32; i += 128) {
        const int r = i >> 5, c = (i & 31) * 8;
        bf8_to_h8(*reinterpret_cast<const uint4*>(q + ((size_t)t * 16 + r) * 256 + c), 0.0625f, sQ + r * LDH + c);
    }
    const int orow = tid >> 3, oc0 = (tid & 7) * 32, k0 = (tid & 7) * 2;
    float o[32];
    #pragma unroll
    for (int j = 0; j < 32; ++j) o[j] = 0.f;
    float m_run = -INFINITY, l_run = 0.f;

    uint4 kraw[4], vraw[4];
    bool okr[4];
    auto fetch = [&](int base) {
        const int cnt = min(KT, kv_len - base);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = tid + 128 * k;
            const int kr = i >> 5, c = (i & 31) * 8;
            int p = -1;
            if (kr < cnt) p = SPARSE ? sp_row[base + kr] : (base + kr);
            okr[k] = p >= 0;
            kraw[k] = make_uint4(0u, 0u, 0u, 0u);
            vraw[k] = make_uint4(0u, 0u, 0u, 0u);
            if (p >= 0) {
                kraw[k] = *reinterpret_cast<const uint4*>(k_cache + (size_t)p * 256 + c);
                vraw[k] = *reinterpret_cast<const uint4*>(v_cache + (size_t)p * 256 + c);
            }
        }
    };
    fetch(0);
    for (int base = 0; base < kv_len; base += KT) {
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int i = tid + 128 * k;
            const int kr = i >> 5, c = (i & 31) * 8;
            bf8_to_h8(kraw[k], 1.0f, sK + kr * LDH + c);
            bf8_to_h8(vraw[k], 1.0f, sV + kr * LDH + c);
            if (c == 0) s_ok[kr] = okr[k];
        }
        __syncthreads();
        if (base + KT < kv_len) fetch(base + KT);
        {
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
            wmma::fill_fragment(acc, 0.f);
            #pragma unroll
            for (int ks = 0; ks < 64; ks += 16) {
                wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fa;
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> fb;
                wmma::load_matrix_sync(fa, sQ + warp * 64 + ks, LDH);
                wmma::load_matrix_sync(fb, sK + warp * 64 + ks, LDH);
                wmma::mma_sync(acc, fa, fb, acc);
            }
            wmma::store_matrix_sync(sS + warp * 16 * LDS, acc, LDS, wmma::mem_row_major);
        }
        __syncthreads();
        {
            float sv[2];
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int k = k0 + j;
                const float x = ((sS[orow * LDS + k] + sS[16 * LDS + orow * LDS + k]) + sS[32 * LDS + orow * LDS + k]) + sS[48 * LDS + orow * LDS + k];
                sv[j] = s_ok[k] ? x : -INFINITY;
            }
            float mx = fmaxf(sv[0], sv[1]);
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, off));
            const float m_new = fmaxf(m_run, mx);
            const float p0 = (sv[0] == -INFINITY) ? 0.f : expf(sv[0] - m_new);
            const float p1 = (sv[1] == -INFINITY) ? 0.f : expf(sv[1] - m_new);
            const float alpha = (m_run == -INFINITY) ? 0.f : expf(m_run - m_new);
            float ps = p0 + p1;
            #pragma unroll
            for (int off = 1; off < 8; off <<= 1) ps += __shfl_xor_sync(0xffffffffu, ps, off);
            l_run = fmaf(l_run, alpha, ps);
            m_run = m_new;
            sP[orow * LDP + k0] = __float2half_rn(p0);
            sP[orow * LDP + k0 + 1] = __float2half_rn(p1);
            if ((tid & 7) == 0) s_alpha[orow] = alpha;
        }
        __syncthreads();
        {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> fp;
            wmma::load_matrix_sync(fp, sP, LDP);
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
                wmma::fill_fragment(acc, 0.f);
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> fv;
                wmma::load_matrix_sync(fv, sV + warp * 64 + n * 16, LDH);
                wmma::mma_sync(acc, fp, fv, acc);
                wmma::store_matrix_sync(sO + warp * 64 + n * 16, acc, LDO, wmma::mem_row_major);
            }
        }
        __syncthreads();
        {
            const float al = s_alpha[orow];
            const float* pv = sO + orow * LDO + oc0;
            #pragma unroll
            for (int j = 0; j < 32; ++j) o[j] = fmaf(o[j], al, pv[j]);
        }
    }
    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    __nv_bfloat16* op = out + ((size_t)t * 16 + orow) * 256 + oc0;
    #pragma unroll
    for (int j = 0; j < 32; j += 8) {
        __align__(16) __nv_bfloat16 ob[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) ob[i] = __float2bfloat16_rn(o[j + i] * inv_l);
        *reinterpret_cast<uint4*>(op + j) = *reinterpret_cast<const uint4*>(ob);
    }
#endif
}

// sm_70 lightning-indexer scores on the FP16 tensor cores: 32 query tokens x 32 keys per block (the tiling of the sm_80 BF16 kernel),
// bf16 -> FP16 (saturating) in shared memory, FP32 accumulation; total = sum_h w_h * relu(q_h . k) in head order.
__global__ void __launch_bounds__(64, 8) k_dsa_indexer_scores_wmma_v70(
    const __nv_bfloat16* __restrict__ q_idx, const __nv_bfloat16* __restrict__ w_idx, const __nv_bfloat16* __restrict__ idx_k_cache,
    float* __restrict__ scores, int pos_start, int T, int score_stride, int idx_heads, float w_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
    (void)q_idx; (void)w_idx; (void)idx_k_cache; (void)scores; (void)pos_start; (void)T; (void)score_stride; (void)idx_heads; (void)w_scale;
#else
    using namespace nvcuda;
    constexpr int LD = 128 + 8;
    const int j0 = blockIdx.x * 32;
    const int t0 = blockIdx.y * 32;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int tc = min(32, T - t0);
    if (tc <= 0 || j0 > pos_start + t0 + tc - 1) return;
    const int jc = min(32, (pos_start + t0 + tc) - j0);

    __shared__ __align__(32) __half s_Q[32 * LD];
    __shared__ __align__(32) __half s_K[32 * LD];
    __shared__ float s_W[32][8];
    __shared__ __align__(32) float s_dot[32][32];
    __shared__ float s_tot[32][32];

    for (int idx = tid; idx < 32 * 32; idx += 64) s_tot[idx >> 5][idx & 31] = 0.0f;
    if (tid < 32) {
        for (int h = 0; h < idx_heads; ++h) {
            s_W[tid][h] = (tid < tc) ? (__bfloat162float(w_idx[(size_t)(t0 + tid) * idx_heads + h]) * w_scale) : 0.0f;
        }
    }
    for (int idx = tid; idx < 512; idx += 64) {
        const int jr = idx >> 4, kc = (idx & 15) << 3;
        const uint4 raw = (jr < jc) ? *reinterpret_cast<const uint4*>(idx_k_cache + (size_t)(j0 + jr) * 128 + kc) : make_uint4(0u, 0u, 0u, 0u);
        mqa70::bf8_to_h8(raw, 1.0f, s_K + jr * LD + kc);
    }
    __syncthreads();

    for (int h = 0; h < idx_heads; ++h) {
        for (int idx = tid; idx < 512; idx += 64) {
            const int qr = idx >> 4, kc = (idx & 15) << 3;
            const uint4 raw = (qr < tc) ? *reinterpret_cast<const uint4*>(q_idx + ((size_t)(t0 + qr) * idx_heads + h) * 128 + kc) : make_uint4(0u, 0u, 0u, 0u);
            mqa70::bf8_to_h8(raw, 1.0f, s_Q + qr * LD + kc);
        }
        __syncthreads();
        wmma::fragment<wmma::accumulator, 16, 16, 16, float> c0, c1;
        wmma::fill_fragment(c0, 0.0f);
        wmma::fill_fragment(c1, 0.0f);
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b0, b1;
            wmma::load_matrix_sync(a, s_Q + wid * 16 * LD + k0, LD);
            wmma::load_matrix_sync(b0, s_K + k0, LD);
            wmma::load_matrix_sync(b1, s_K + 16 * LD + k0, LD);
            wmma::mma_sync(c0, a, b0, c0);
            wmma::mma_sync(c1, a, b1, c1);
        }
        wmma::store_matrix_sync(&s_dot[wid * 16][0], c0, 32, wmma::mem_row_major);
        wmma::store_matrix_sync(&s_dot[wid * 16][16], c1, 32, wmma::mem_row_major);
        __syncthreads();
        for (int idx = tid; idx < 32 * 32; idx += 64) {
            const int qr = idx >> 5, jr = idx & 31;
            s_tot[qr][jr] = fmaf(s_W[qr][h], fmaxf(0.0f, s_dot[qr][jr]), s_tot[qr][jr]);
        }
        __syncthreads();
    }
    for (int idx = tid; idx < 32 * 32; idx += 64) {
        const int qr = idx >> 5, jr = idx & 31;
        if (qr < tc && (j0 + jr) <= (pos_start + t0 + qr)) scores[(size_t)(t0 + qr) * score_stride + (j0 + jr)] = s_tot[qr][jr];
    }
#endif
}
#endif  // !STRATA_USE_HIP

#if defined(STRATA_USE_HIP)
#include "ncx_hip_dsa_wmma.cuh"
#endif

static bool launch_dsa_indexer_scores_fast_impl(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                                                const __nv_bfloat16* idx_k_cache, float* scores,
                                                int pos_start, int T, int idx_heads, int idx_dim, int sm_ver, cudaStream_t st) {
    // Shared-key window scorer for T = 2..8 verify windows (CUDA + HIP, #11642): reads idx_k_cache ONCE!
    static const bool win_on = !std::getenv("NCX_IDX_WIN") || std::atoi(std::getenv("NCX_IDX_WIN")) != 0;
    if (win_on && T >= 2 && T <= 8 && idx_dim == 128 && idx_heads == 4) {
        const int max_kv = pos_start + T;
        const float w_scale = 1.0f / sqrtf((float)(idx_dim * idx_heads));
        const int grid = (max_kv + 7) / 8;
        if (T <= 2)      k_dsa_indexer_scores_window<2><<<grid, 256, 0, st>>>(q_idx, w_idx, idx_k_cache, scores, pos_start, T, max_kv, w_scale);
        else if (T <= 4) k_dsa_indexer_scores_window<4><<<grid, 256, 0, st>>>(q_idx, w_idx, idx_k_cache, scores, pos_start, T, max_kv, w_scale);
        else             k_dsa_indexer_scores_window<8><<<grid, 256, 0, st>>>(q_idx, w_idx, idx_k_cache, scores, pos_start, T, max_kv, w_scale);
        return true;
    }
#if !defined(STRATA_USE_HIP)
    if (sm_ver >= 80 && T >= 32 && idx_dim == 128 && idx_heads <= 8) {
        const int max_kv = pos_start + T;
        const float w_scale = 1.0f / sqrtf((float)(idx_dim * idx_heads));
        dim3 grid((max_kv + 63) / 64, (T + 63) / 64);
        k_dsa_indexer_scores_fast<<<grid, 128, 0, st>>>(q_idx, w_idx, idx_k_cache, scores, pos_start, T, max_kv, idx_heads, w_scale);
        return true;
    }
    static const bool v70_env = !std::getenv("NCX_IDX_V70") || std::atoi(std::getenv("NCX_IDX_V70")) != 0;
    if (v70_env && sm_ver == 70 && T >= 32 && idx_dim == 128 && idx_heads <= 8) {
        const int max_kv = pos_start + T;
        const float w_scale = 1.0f / sqrtf((float)(idx_dim * idx_heads));
        k_dsa_indexer_scores_wmma_v70<<<dim3((max_kv + 31) / 32, (T + 31) / 32), 64, 0, st>>>(q_idx, w_idx, idx_k_cache, scores, pos_start, T, max_kv,
                                                                                                idx_heads, w_scale);
        return true;
    }
#else
    (void)sm_ver;
    static const int dsa_wmma = std::getenv("NCX_DSA_WMMA") ? std::atoi(std::getenv("NCX_DSA_WMMA")) : 1;
    if (dsa_wmma != 0 && dsa_hip_arch_gen() == 12 && idx_dim == 128 && idx_heads <= 8) {
        const int max_kv = pos_start + T;
        const float w_scale = 1.0f / sqrtf((float)(idx_dim * idx_heads));
        if (T >= 32) {
            dim3 grid((T + 63) / 64, (max_kv + 63) / 64);
            k_dsa_indexer_scores_gfx12<<<grid, 128, 0, st>>>(q_idx, w_idx, idx_k_cache, scores, pos_start, T, max_kv, idx_heads, w_scale);
            return true;
        } else if (T >= 1 && idx_heads == 8) {
            dim3 grid((max_kv + 127) / 128, (T + 1) / 2);
            k_dsa_indexer_scores_smallt_gfx12<<<grid, 128, 0, st>>>(q_idx, w_idx, idx_k_cache, scores, pos_start, T, max_kv, w_scale);
            return true;
        }
    }
    if (dsa_hip_arch_gen() >= 11 && T >= 16 && idx_dim == 128 && idx_heads <= 8) {
        const int max_kv = pos_start + T;
        const float w_scale = 1.0f / sqrtf((float)(idx_dim * idx_heads));
        dim3 grid((T + 31) / 32, (max_kv + 63) / 64);
        k_dsa_indexer_scores_hip_wmma<<<grid, 128, 0, st>>>(q_idx, w_idx, idx_k_cache, scores, pos_start, T, max_kv, idx_heads, w_scale);
        return true;
    }
    if (dsa_hip_arch_gen() == 10 && T >= 16 && idx_dim == 128 && idx_heads <= 8) {
        static bool logged_r2 = false;
        if (!logged_r2) {
            logged_r2 = true;
            std::fprintf(stderr, "[ncx] RDNA2 fdot2 DSA prefill indexer active (32x64 LDS)\n");
        }
        const int max_kv = pos_start + T;
        const float w_scale = 1.0f / sqrtf((float)(idx_dim * idx_heads));
        dim3 grid((T + 31) / 32, (max_kv + 63) / 64);
        k_dsa_idx_scores_fdot2_r2<<<grid, 256, 0, st>>>(q_idx, w_idx, idx_k_cache, scores, pos_start, T, max_kv, idx_heads, w_scale);
        return true;
    }
#endif
    return false;
}

static void launch_topk_det_fast_impl(const float* scores, int stride, int32_t* topk_out, int pos_start, int T, int topk, cudaStream_t st) {
#if !defined(STRATA_USE_HIP)
    // NCX_TOPK_NT=512|1024: wider single-block kernel (more warps of MLP per row; helps PREFILL,
    // where the multi-block grid-barrier kernel cannot run because T=2048 rows cannot co-reside).
    static const int nt = []() {
        const char* e = getenv("NCX_TOPK_NT");
        return e ? atoi(e) : 0;
    }();
    if (nt == 512) {
        k_topk_det_fast_nt<512><<<T, 512, 0, st>>>(scores, stride, topk_out, pos_start, topk);
        return;
    }
    if (nt == 1024) {
        k_topk_det_fast_nt<1024><<<T, 1024, 0, st>>>(scores, stride, topk_out, pos_start, topk);
        return;
    }
#endif
    k_topk_det_fast<<<T, 256, 0, st>>>(scores, stride, topk_out, pos_start, topk);
}

// Multi-block top-k (see k_topk_det_fast_mb): G x T grid + hand-rolled grid barrier.
// Only valid for T <= NCX_TOPK_MB_ROWS and pos_start >= topk (every row kv_len > topk).
// Returns false if the scratch alloc failed or the request is out of range -> caller uses the
// single-block kernel.
static bool launch_topk_det_fast_mb_impl(const float* scores, int stride, int32_t* topk_out, int pos_start, int T, int topk, cudaStream_t st) {
#if !defined(STRATA_USE_HIP)
    if (T < 1 || T > NCX_TOPK_MB_ROWS || pos_start < topk) return false;
    static uint32_t* scratch = nullptr;
    if (!scratch) {
        if (cudaMalloc(&scratch, sizeof(uint32_t) * (size_t)(NCX_TOPK_MB_ROWS * NCX_TOPK_MB_ROW_WORDS + 64)) != cudaSuccess) {
            scratch = nullptr;
            return false;
        }
    }
    uint32_t* counter = scratch + (size_t)NCX_TOPK_MB_ROWS * NCX_TOPK_MB_ROW_WORDS;
    if (cudaMemsetAsync(counter, 0, sizeof(uint32_t), st) != cudaSuccess) return false;
    dim3 grid(NCX_TOPK_MB_G, T);
    k_topk_det_fast_mb<<<grid, 256, 0, st>>>(scores, stride, topk_out, pos_start, topk, scratch, T);
    return true;
#else
    (void)scores; (void)stride; (void)topk_out; (void)pos_start; (void)T; (void)topk; (void)st;
    return false;
#endif
}

