// dflash2: tree_verify - the exact logits tail-mass sink (banner 1a): df2_logits_tail_sink_kernel, kTailParts, the part and fin kernels.

#pragma once

// ============================================================================
// 1a. Exact Logits Tail-Mass Sink (crushes out-of-top16 chimeras on tree forks)
// ============================================================================
__global__ void __launch_bounds__(256) df2_logits_tail_sink_kernel(
    const float* __restrict__ logits, int n_vocab, const float* __restrict__ topval,
    float* __restrict__ out_log_z_tail) {
    __shared__ float smax_w[8];
    __shared__ float ssum_w[8];
    const int row = (int) blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* lg = logits + (size_t) row * (size_t) n_vocab;

    float lm = -1e30f;
    for (int i = tid; i < n_vocab; i += 256) {
        const float v = lg[i];
        if (v > lm) lm = v;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, o));
    if (lane == 0) smax_w[warp] = lm;
    __syncthreads();
    if (tid == 0) {
        float m = smax_w[0];
        for (int w = 1; w < 8; ++w) m = fmaxf(m, smax_w[w]);
        smax_w[0] = m;
    }
    __syncthreads();
    const float m_all = smax_w[0];

    float ls = 0.0f;
    for (int i = tid; i < n_vocab; i += 256) ls += __expf(lg[i] - m_all);
    ls = warp_sum32(ls);
    if (lane == 0) ssum_w[warp] = ls;
    __syncthreads();
    if (tid == 0) {
        float s_all = 0.0f;
        for (int w = 0; w < 8; ++w) s_all += ssum_w[w];
        float s_top = 0.0f;
        for (int j = 0; j < kDf2TopK; ++j) s_top += __expf(topval[row * kDf2TopK + j] - m_all);
        const float tail_s = fmaxf(s_all - s_top, 1e-7f * fmaxf(s_all, 1e-30f));
        out_log_z_tail[row] = m_all + __logf(tail_s);
    }
}

constexpr int kTailParts = 16;

__global__ void __launch_bounds__(256) df2_logits_tail_sink_part_kernel(
    const float* __restrict__ logits, int n_vocab, float* __restrict__ part_out) {
    __shared__ float smax_w[8];
    __shared__ float ssum_w[8];
    const int part = (int) blockIdx.x;
    const int row = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int chunk = (n_vocab + kTailParts - 1) / kTailParts;
    const int v0 = part * chunk;
    const int v1 = (v0 + chunk < n_vocab) ? (v0 + chunk) : n_vocab;
    const float* lg = logits + (size_t) row * (size_t) n_vocab;

    float lm = -1e30f;
    for (int i = v0 + tid; i < v1; i += 256) {
        const float v = lg[i];
        if (v > lm) lm = v;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) lm = fmaxf(lm, __shfl_xor_sync(0xffffffffu, lm, o));
    if (lane == 0) smax_w[warp] = lm;
    __syncthreads();
    if (tid == 0) {
        float m = smax_w[0];
        for (int w = 1; w < 8; ++w) m = fmaxf(m, smax_w[w]);
        smax_w[0] = m;
    }
    __syncthreads();
    const float mp = smax_w[0];

    float ls = 0.0f;
    if (v0 < v1) {
        for (int i = v0 + tid; i < v1; i += 256) ls += __expf(lg[i] - mp);
    }
    ls = warp_sum32(ls);
    if (lane == 0) ssum_w[warp] = ls;
    __syncthreads();
    if (tid == 0) {
        float sp = 0.0f;
        for (int w = 0; w < 8; ++w) sp += ssum_w[w];
        const int off = (row * kTailParts + part) * 2;
        part_out[off] = mp;
        part_out[off + 1] = sp;
    }
}

__global__ void __launch_bounds__(32) df2_logits_tail_sink_fin_kernel(
    const float* __restrict__ part_in, const float* __restrict__ topval,
    float* __restrict__ out_log_z_tail) {
    const int row = (int) blockIdx.x;
    const int lane = (int) threadIdx.x;
    float mp = -1e30f, sp = 0.0f;
    if (lane < kTailParts) {
        const int off = (row * kTailParts + lane) * 2;
        mp = part_in[off];
        sp = part_in[off + 1];
    }
    float m_all = mp;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m_all = fmaxf(m_all, __shfl_xor_sync(0xffffffffu, m_all, o));
    const float s_scaled = (lane < kTailParts && sp > 0.0f) ? (sp * __expf(mp - m_all)) : 0.0f;
    const float s_all = warp_sum32(s_scaled);
    const float t_scaled = (lane < kDf2TopK) ? __expf(topval[row * kDf2TopK + lane] - m_all) : 0.0f;
    const float s_top = warp_sum32(t_scaled);
    if (lane == 0) {
        const float tail_s = fmaxf(s_all - s_top, 1e-7f * fmaxf(s_all, 1e-30f));
        out_log_z_tail[row] = m_all + __logf(tail_s);
    }
}

