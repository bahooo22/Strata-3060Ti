// dflash2: tree_verify - the fast 1-CTA exact top-4 + softmax probability extractor (banner 7): mtp_top4_prob_kernel.

#pragma once

// ============================================================================
// 7. Fast 1-CTA Exact Top-4 + Softmax Probability Extractor for MTP Tree Fusion
// ============================================================================
__global__ void __launch_bounds__(256) mtp_top4_prob_kernel(
    const float* __restrict__ logits, int n_vocab, const int32_t* __restrict__ dvocab,
    int32_t* __restrict__ out_tok4, float* __restrict__ out_prob4) {
    __shared__ float s_val[8][4];
    __shared__ int32_t s_idx[8][4];
    __shared__ float s_sum[8];
    __shared__ float s_max;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float v0 = -1e30f, v1 = -1e30f, v2 = -1e30f, v3 = -1e30f;
    int32_t i0 = -1, i1 = -1, i2 = -1, i3 = -1;
    for (int i = tid; i < n_vocab; i += 256) {
        const float v = logits[i];
        if (v > v3) {
            if (v > v0)      { v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = v0; i1 = i0; v0 = v; i0 = i; }
            else if (v > v1) { v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = v; i1 = i; }
            else if (v > v2) { v3 = v2; i3 = i2; v2 = v; i2 = i; }
            else             { v3 = v; i3 = i; }
        }
    }
    // Warp-level top-4 merge (extract best across 32 lanes 4 times)
    float wv[4];
    int32_t wi[4];
    float cur_v = v0; int32_t cur_i = i0;
    int taken = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float bv = cur_v;
        int32_t bi = cur_i;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        wv[k] = bv; wi[k] = bi;
        if (cur_i == bi && bi >= 0) {
            ++taken;
            if (taken == 1)      { cur_v = v1; cur_i = i1; }
            else if (taken == 2) { cur_v = v2; cur_i = i2; }
            else if (taken == 3) { cur_v = v3; cur_i = i3; }
            else                 { cur_v = -1e30f; cur_i = -1; }
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int k = 0; k < 4; ++k) { s_val[warp][k] = wv[k]; s_idx[warp][k] = wi[k]; }
    }
    __syncthreads();

    if (tid == 0) {
        float bv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
        int32_t bi[4] = {0, 0, 0, 0};
        for (int w = 0; w < 8; ++w) {
            for (int k = 0; k < 4; ++k) {
                const float v = s_val[w][k];
                const int32_t idx = s_idx[w][k];
                if (idx < 0) continue;
                if (v > bv[3]) {
                    if (v > bv[0])      { bv[3]=bv[2]; bi[3]=bi[2]; bv[2]=bv[1]; bi[2]=bi[1]; bv[1]=bv[0]; bi[1]=bi[0]; bv[0]=v; bi[0]=idx; }
                    else if (v > bv[1]) { bv[3]=bv[2]; bi[3]=bi[2]; bv[2]=bv[1]; bi[2]=bi[1]; bv[1]=v; bi[1]=idx; }
                    else if (v > bv[2]) { bv[3]=bv[2]; bi[3]=bi[2]; bv[2]=v; bi[2]=idx; }
                    else                { bv[3]=v; bi[3]=idx; }
                }
            }
        }
        s_max = bv[0];
        for (int k = 0; k < 4; ++k) { s_val[0][k] = bv[k]; s_idx[0][k] = bi[k]; }
    }
    __syncthreads();

    const float m = s_max;
    float ls = 0.0f;
    for (int i = tid; i < n_vocab; i += 256) ls += __expf(logits[i] - m);
    ls = warp_sum32(ls);
    if (lane == 0) s_sum[warp] = ls;
    __syncthreads();

    if (tid == 0) {
        float z = 0.0f;
        for (int w = 0; w < 8; ++w) z += s_sum[w];
        const float inv_z = (z > 0.0f) ? (1.0f / z) : 0.0f;
        for (int k = 0; k < 4; ++k) {
            const int32_t idx = s_idx[0][k];
            out_tok4[k] = (dvocab != nullptr) ? dvocab[idx] : idx;
            out_prob4[k] = __expf(s_val[0][k] - m) * inv_z;
        }
    }
}

