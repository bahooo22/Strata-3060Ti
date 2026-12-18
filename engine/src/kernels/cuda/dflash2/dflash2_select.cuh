// dflash2: the selector's walk - select_kernel, select_pair_kernel and select_walk_kernel.

#pragma once

// ---- the selector's walk: one block of 256 threads (fallback when rows <= 1 or no pair scratch)
template <bool Q4>
__global__ void select_kernel(const float* hp_, const float* unary_, const int32_t* tok_,
                              const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows,
                              const int32_t* anchor_tok_, int32_t* out_tok_, float* out_prob_) {
    const float* DF2_PDL_RESTRICT hp = hp_;
    const float* DF2_PDL_RESTRICT unary = unary_;
    const int32_t* DF2_PDL_RESTRICT tok = tok_;
    const int32_t* DF2_PDL_RESTRICT anchor_tok = anchor_tok_;
    int32_t* DF2_PDL_RESTRICT out_tok = out_tok_;
    float* DF2_PDL_RESTRICT out_prob = out_prob_;
    __shared__ float vp[256];
    __shared__ float sc[kDf2TopK];
    __shared__ int prev;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    pdl_wait();
    if (tid == 0) prev = *anchor_tok;
    __syncthreads();
    for (int i = 0; i < rows; ++i) {
        if (Q4) vp[tid] = q4row_at(reinterpret_cast<const uint8_t*>(pred_cb) + (size_t) prev * (rank / 32 * 18), tid) * hp[(size_t) i * rank + tid];
        else vp[tid] = bf16f(pred_cb[(size_t) prev * rank + tid]) * hp[(size_t) i * rank + tid];
        __syncthreads();
        for (int j = w * 2; j < w * 2 + 2; ++j) {
            const int t = tok[i * kDf2TopK + j];
            float acc = 0.0f;
            if (Q4) {
                const uint8_t* row = reinterpret_cast<const uint8_t*>(succ_cb) + (size_t) t * (rank / 32 * 18);
#pragma unroll
                for (int e = 0; e < 8; ++e) acc = fmaf(q4row_at(row, lane * 8 + e), vp[lane * 8 + e], acc);
            } else {
                const uint4 raw = *reinterpret_cast<const uint4*>(succ_cb + (size_t) t * rank + lane * 8);
                const uint32_t u[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    acc = fmaf(__uint_as_float(u[e] << 16), vp[lane * 8 + e * 2], acc);
                    acc = fmaf(__uint_as_float(u[e] & 0xffff0000u), vp[lane * 8 + e * 2 + 1], acc);
                }
            }
            acc = df2_wave_sum(acc);
            if (lane == 0) sc[j] = unary[i * kDf2TopK + j] + acc;
        }
        __syncthreads();
        if (i == rows - 1) pdl_trigger();
        if (tid == 0) {
            int bj = 0;
            float bv = sc[0];
            for (int j = 1; j < kDf2TopK; ++j)
                if (sc[j] > bv) { bv = sc[j]; bj = j; }
            float z = 0.0f;
            for (int j = 0; j < kDf2TopK; ++j) z += __expf(sc[j] - bv);
            out_tok[i] = tok[i * kDf2TopK + bj];
            out_prob[i] = 1.0f / z;
            prev = out_tok[i];
        }
        __syncthreads();
    }
}

// Parallel pair-score precomputation: 1 + (rows - 1) * kDf2TopK blocks compute every possible (position, predecessor)
// score row concurrently in one DRAM round-trip instead of 7 serial codebook gather chains. Bitwise identical to select_kernel.
template <bool Q4>
__global__ void select_pair_kernel(const float* hp_, const float* unary_, const int32_t* tok_,
                                   const uint16_t* pred_cb, const uint16_t* succ_cb, int rank,
                                   const int32_t* anchor_tok_, float* pair_sc_) {
    const float* DF2_PDL_RESTRICT hp = hp_;
    const float* DF2_PDL_RESTRICT unary = unary_;
    const int32_t* DF2_PDL_RESTRICT tok = tok_;
    const int32_t* DF2_PDL_RESTRICT anchor_tok = anchor_tok_;
    float* DF2_PDL_RESTRICT pair_sc = pair_sc_;
    __shared__ float vp[256];
    const int b = blockIdx.x, tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    pdl_wait();
    const int i = (b == 0) ? 0 : (1 + (b - 1) / kDf2TopK);
    const int prev = (b == 0) ? *anchor_tok : tok[(i - 1) * kDf2TopK + ((b - 1) % kDf2TopK)];
    if (Q4) vp[tid] = q4row_at(reinterpret_cast<const uint8_t*>(pred_cb) + (size_t) prev * (rank / 32 * 18), tid) * hp[(size_t) i * rank + tid];
    else vp[tid] = bf16f(pred_cb[(size_t) prev * rank + tid]) * hp[(size_t) i * rank + tid];
    __syncthreads();
    float out_s[2];
    for (int jj = 0; jj < 2; ++jj) {
        const int j = w * 2 + jj;
        const int t = tok[i * kDf2TopK + j];
        float acc = 0.0f;
        if (Q4) {
            const uint8_t* row = reinterpret_cast<const uint8_t*>(succ_cb) + (size_t) t * (rank / 32 * 18);
#pragma unroll
            for (int e = 0; e < 8; ++e) acc = fmaf(q4row_at(row, lane * 8 + e), vp[lane * 8 + e], acc);
        } else {
            const uint4 raw = *reinterpret_cast<const uint4*>(succ_cb + (size_t) t * rank + lane * 8);
            const uint32_t u[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                acc = fmaf(__uint_as_float(u[e] << 16), vp[lane * 8 + e * 2], acc);
                acc = fmaf(__uint_as_float(u[e] & 0xffff0000u), vp[lane * 8 + e * 2 + 1], acc);
            }
        }
        acc = df2_wave_sum(acc);
        out_s[jj] = unary[i * kDf2TopK + j] + acc;
    }
    pdl_trigger();
    if (lane == 0) {
        pair_sc[b * kDf2TopK + w * 2] = out_s[0];
        pair_sc[b * kDf2TopK + w * 2 + 1] = out_s[1];
    }
}

__global__ void select_walk_kernel(const float* pair_sc_, const int32_t* tok_, int rows, int32_t* out_tok_, float* out_prob_) {
    const float* DF2_PDL_RESTRICT pair_sc = pair_sc_;
    const int32_t* DF2_PDL_RESTRICT tok = tok_;
    int32_t* DF2_PDL_RESTRICT out_tok = out_tok_;
    float* DF2_PDL_RESTRICT out_prob = out_prob_;
    pdl_wait();
    if (threadIdx.x == 0) {
        int b = 0;
        for (int i = 0; i < rows; ++i) {
            const float* sc = pair_sc + b * kDf2TopK;
            int bj = 0;
            float bv = sc[0];
            for (int j = 1; j < kDf2TopK; ++j)
                if (sc[j] > bv) { bv = sc[j]; bj = j; }
            float z = 0.0f;
            for (int j = 0; j < kDf2TopK; ++j) z += __expf(sc[j] - bv);
            out_tok[i] = tok[i * kDf2TopK + bj];
            out_prob[i] = 1.0f / z;
            b = 1 + i * kDf2TopK + bj;
        }
    }
    __syncwarp();
    pdl_trigger();
}

