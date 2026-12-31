// qsa: the packed-FP16 tiled prompt block scorer for Wave32 HIP (#11153)

#pragma once

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && defined(STRATA_Q4_LITE)
// Packed-FP16 tiled prompt block scorer for Wave32 HIP (#11153):
// 64 queries x 32 key blocks per CTA tile in 8 KiB LDS + 64 VGPRs for qv (half the LDS & VGPRs of FP32),
// using packed v_pk_fma_f16 and 64x less key memory traffic than block_scores_kernel.
__global__ void __launch_bounds__(256, 2) block_scores_thread_f16_kernel(const float* __restrict__ pooled,
                                                                         const float* __restrict__ q_idx,
                                                                         const int32_t* __restrict__ steps, int64_t nq,
                                                                         int64_t max_blocks, int64_t reach,
                                                                         float* __restrict__ out) {
    __shared__ __align__(16) __half2 ks[TS_KB][IDX_DIM / 2];
    __shared__ float so[TS_Q][TS_KB + 1];
    __shared__ int64_t s_nbid[TS_Q];
    const int t = threadIdx.x, lane = t & 31;
    const int ql = (t >> 5) * 8 + (lane >> 2), j4 = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.y * TS_Q, qi = q0 + ql;
    if (t < TS_Q) s_nbid[t] = q0 + t < nq ? steps[(q0 + t) * kStepCount + kStepNBid] : -1;
    __half2 qv0[IDX_HEADS][8], qv1[IDX_HEADS][8];
    {
        const float4* src = reinterpret_cast<const float4*>(q_idx + (qi < nq ? qi : 0) * IDX_HEADS * IDX_DIM);
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const float4 f = src[h * (IDX_DIM / 4) + j4 + 4 * m];
                qv0[h][m] = __floats2half2_rn(f.x, f.y);
                qv1[h][m] = __floats2half2_rn(f.z, f.w);
            }
        }
    }
    __syncthreads();
    int64_t top = -1;
    for (int i = 0; i < TS_Q; ++i) top = s_nbid[i] > top ? s_nbid[i] : top;
    const int64_t b_lo = (int64_t) blockIdx.x * TS_BR;
    int64_t b_hi = b_lo + TS_BR;
    if (b_hi > reach) b_hi = reach;
    if (b_hi > top) b_hi = top;
    if (b_hi > max_blocks) b_hi = max_blocks;
    for (int64_t b0 = b_lo; b0 < b_hi; b0 += TS_KB) {
        const int nb = (int) (b_hi - b0 < TS_KB ? b_hi - b0 : TS_KB);
        __syncthreads();
        for (int i = t; i < nb * (IDX_DIM / 4); i += blockDim.x) {
            const int kb = i / (IDX_DIM / 4), c4 = i % (IDX_DIM / 4);
            const float4 f = reinterpret_cast<const float4*>(pooled + (b0 + kb) * IDX_DIM)[c4];
            ks[kb][2 * c4] = __floats2half2_rn(f.x, f.y);
            ks[kb][2 * c4 + 1] = __floats2half2_rn(f.z, f.w);
        }
        __syncthreads();
        for (int j = 0; j < nb; ++j) {
            __half2 k0[8], k1[8];
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int c4 = j4 + 4 * m;
                k0[m] = ks[j][2 * c4];
                k1[m] = ks[j][2 * c4 + 1];
            }
            float e[IDX_HEADS];
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                __half2 a0 = __hmul2(k0[0], qv0[h][0]);
                __half2 a1 = __hmul2(k1[0], qv1[h][0]);
#pragma unroll
                for (int m = 1; m < 8; ++m) {
                    a0 = __hfma2(k0[m], qv0[h][m], a0);
                    a1 = __hfma2(k1[m], qv1[h][m], a1);
                }
                const float2 f0 = __half22float2(a0);
                const float2 f1 = __half22float2(a1);
                const float c = (f0.x + f0.y) + (f1.x + f1.y);
                const float d = c + __shfl_xor_sync(0xffffffffu, c, 2);
                e[h] = d + __shfl_xor_sync(0xffffffffu, d, 1);
            }
            if (j4 == 0) {
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) score += e[h] > 0.0f ? e[h] : 0.0f;
                so[ql][j] = score;
            }
        }
        __syncthreads();
        for (int i = t; i < TS_Q * nb; i += blockDim.x) {
            const int q = i / nb, j = i % nb;
            if (b0 + j < s_nbid[q]) out[(q0 + q) * max_blocks + b0 + j] = so[q][j];
        }
    }
}
#endif

