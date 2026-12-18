// qsa: the R9700 decode thread scorer (HIP, non-gfx906)

#pragma once


#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
// R9700 (gfx1201) 0-ULP bit-exact decode QSA block scorer for nq in [1, 32] (Tree16/Tree32, 4K..128K):
// Uses exact QG[8] 4-lanes-per-query register tiling (identical binary-tree summation to block_scores_kernel,
// 2 warp shuffles instead of 5, 8 KiB LDS ks[16][32] shared across all nq queries, single scan of 128K pooled).
template <int NQ_MAX>
__global__ void __launch_bounds__(NQ_MAX * 4, 1) block_scores_thread_decode_r97_kernel(
    const float* __restrict__ pooled, const float* __restrict__ q_idx,
    const int32_t* __restrict__ steps, int nq, int64_t max_blocks, float* __restrict__ out) {
    constexpr int KB = 16;
    __shared__ __align__(16) float4 ks[KB][IDX_DIM / 4];
    __shared__ float so[NQ_MAX][KB + 1];
    __shared__ int64_t s_nbid[NQ_MAX];
    constexpr int QG[8] = {0, 16, 8, 24, 4, 20, 12, 28};
    const int t = threadIdx.x, lane = t & 31;
    const int ql = (t >> 5) * 8 + (lane >> 2), j4 = lane & 3;
    if (t < NQ_MAX) s_nbid[t] = (t < nq) ? steps[(int64_t) t * kStepCount + kStepNBid] : -1;
    __syncthreads();
    int64_t top = -1;
#pragma unroll
    for (int i = 0; i < NQ_MAX; ++i) top = s_nbid[i] > top ? s_nbid[i] : top;
    if (top > max_blocks) top = max_blocks;
    const int64_t b_start = (int64_t) blockIdx.x * KB;
    if (b_start >= top) return;

    float4 qv[IDX_HEADS][8];
    {
        const float4* src = reinterpret_cast<const float4*>(q_idx + (int64_t) (ql < nq ? ql : 0) * IDX_HEADS * IDX_DIM);
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h)
#pragma unroll
            for (int m = 0; m < 8; ++m) qv[h][m] = src[h * (IDX_DIM / 4) + j4 + QG[m]];
    }

    const int64_t b_stride = (int64_t) gridDim.x * KB;
    for (int64_t b0 = b_start; b0 < top; b0 += b_stride) {
        const int nb = (int) (top - b0 < KB ? top - b0 : KB);
        for (int i = t; i < nb * (IDX_DIM / 4); i += NQ_MAX * 4) {
            const int jb = i / (IDX_DIM / 4);
            const int c4 = i - jb * (IDX_DIM / 4);
            ks[jb][c4] = reinterpret_cast<const float4*>(pooled + (b0 + jb) * IDX_DIM)[c4];
        }
        __syncthreads();
        for (int j = 0; j < nb; ++j) {
            float4 kk[8];
#pragma unroll
            for (int m = 0; m < 8; ++m) kk[m] = ks[j][j4 + QG[m]];
            float e[IDX_HEADS];
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float c = ((ts_part(kk[0], qv[h][0]) + ts_part(kk[1], qv[h][1])) +
                                 (ts_part(kk[2], qv[h][2]) + ts_part(kk[3], qv[h][3]))) +
                                ((ts_part(kk[4], qv[h][4]) + ts_part(kk[5], qv[h][5])) +
                                 (ts_part(kk[6], qv[h][6]) + ts_part(kk[7], qv[h][7])));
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
        for (int i = t; i < nq * nb; i += NQ_MAX * 4) {
            const int q = i / nb, j = i - q * nb;
            if (b0 + j < s_nbid[q]) out[(int64_t) q * max_blocks + b0 + j] = so[q][j];
        }
        __syncthreads();
    }
}
#endif
