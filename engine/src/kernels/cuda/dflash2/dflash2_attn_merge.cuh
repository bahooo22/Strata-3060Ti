// dflash2: attn_merge_kernel - the cooperative partial-attention merge with the planar quantization.

#pragma once

template <bool DYN_CHUNK = false>
__global__ void attn_merge_kernel(const float* part_, const int32_t* anchor_pos_, int window, int8_t* xq_, float* xd_) {
    const float* DF2_PDL_RESTRICT part = part_;
    const int32_t* DF2_PDL_RESTRICT anchor_pos = anchor_pos_;
    const int a = blockIdx.x;                      // qgroup * 32 + qi
    const int qgroup = a >> 5, qi = a & 31, d = threadIdx.x;
    pdl_wait();
    const int s = *anchor_pos;
    const int lo = s - (window - 1) > 0 ? s - (window - 1) : 0;
    const int nkeys = (s - lo) + kDf2Rows;
    const int eff_chunk = DYN_CHUNK ? ((nkeys <= 512) ? 32 : (nkeys <= 1024) ? 64 : kDf2Chunk) : kDf2Chunk;
    int nchunks = (nkeys + eff_chunk - 1) / eff_chunk;
    if (nchunks > kDf2MaxChunks) nchunks = kDf2MaxChunks;
    float M = -INFINITY;
    for (int c = 0; c < nchunks; ++c) M = fmaxf(M, part[((size_t) c * gridDim.x + a) * 130]);
    float L = 0.0f, o = 0.0f;
    for (int c = 0; c < nchunks; ++c) {
        const float* p = part + ((size_t) c * gridDim.x + a) * 130;
        const float mc = p[0];
        const float w = (mc == -INFINITY) ? 0.0f : __expf(mc - M);
        L += p[1] * w;
        o = fmaf(p[2 + d], w, o);
    }
    const int row = qi >> 2, g = qi & 3;
    const int q_heads = gridDim.x / kDf2Rows;
    pdl_trigger();
    quant_block(L > 0.0f ? o / L : 0.0f, (qgroup * 4 + g) * (HD / 32) + (d >> 5), row, q_heads * HD, xq_, xd_);
}

