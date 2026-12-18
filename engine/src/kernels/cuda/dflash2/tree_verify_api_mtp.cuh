// dflash2: tree_verify - the MTP top-4 public tail: MtpTop4Part, mtp_top4_stage1/stage2 kernels and the mtp_top4_prob launcher.

#pragma once

struct alignas(16) MtpTop4Part {
    float   val[4];
    int32_t idx[4];
    float   lmax;
    float   lsum;
    float   pad[2];
};

__global__ void __launch_bounds__(256) mtp_top4_stage1_kernel(
    const float* __restrict__ logits, int n_vocab, MtpTop4Part* __restrict__ parts) {
    __shared__ float s_val[8][4];
    __shared__ int32_t s_idx[8][4];
    __shared__ float s_max[8];
    __shared__ float s_sum[8];

    const int bid = (int) blockIdx.x;
    const int nblk = (int) gridDim.x;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int chunk = (n_vocab + nblk - 1) / nblk;
    const int beg = bid * chunk;
    const int end = (beg + chunk < n_vocab) ? (beg + chunk) : n_vocab;

    float v0 = -1e30f, v1 = -1e30f, v2 = -1e30f, v3 = -1e30f;
    int32_t i0 = -1, i1 = -1, i2 = -1, i3 = -1;
    float tmax = -1e30f;
    float tsum = 0.0f;

    for (int i = beg + tid; i < end; i += 256) {
        const float v = logits[i];
        if (v > tmax) {
            tsum = (tmax > -1e29f) ? (tsum * __expf(tmax - v) + 1.0f) : 1.0f;
            tmax = v;
        } else {
            tsum += __expf(v - tmax);
        }
        if (v > v3) {
            if (v > v0)      { v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = v0; i1 = i0; v0 = v; i0 = i; }
            else if (v > v1) { v3 = v2; i3 = i2; v2 = v1; i2 = i1; v1 = v; i1 = i; }
            else if (v > v2) { v3 = v2; i3 = i2; v2 = v; i2 = i; }
            else             { v3 = v; i3 = i; }
        }
    }

    // Warp-level online (tmax, tsum) merge
    float wm = tmax;
    float ws = tsum;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, wm, off);
        const float os = __shfl_xor_sync(0xffffffffu, ws, off);
        if (om > wm) {
            ws = ws * __expf(wm - om) + os;
            wm = om;
        } else if (om > -1e29f) {
            ws += os * __expf(om - wm);
        }
    }

    // Warp-level top-4 merge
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
        s_max[warp] = wm;
        s_sum[warp] = ws;
#pragma unroll
        for (int k = 0; k < 4; ++k) { s_val[warp][k] = wv[k]; s_idx[warp][k] = wi[k]; }
    }
    __syncthreads();

    if (tid == 0) {
        float bm = -1e30f, bs = 0.0f;
        float bv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
        int32_t bi[4] = {-1, -1, -1, -1};
        for (int w = 0; w < 8; ++w) {
            const float om = s_max[w];
            const float os = s_sum[w];
            if (om > bm) {
                bs = (bm > -1e29f) ? (bs * __expf(bm - om) + os) : os;
                bm = om;
            } else if (om > -1e29f) {
                bs += os * __expf(om - bm);
            }
            for (int k = 0; k < 4; ++k) {
                const float v = s_val[w][k];
                const int32_t idx = s_idx[w][k];
                if (idx < 0) continue;
                if (v > bv[3] || (v == bv[3] && idx < bi[3])) {
                    if (v > bv[0] || (v == bv[0] && idx < bi[0]))      { bv[3]=bv[2]; bi[3]=bi[2]; bv[2]=bv[1]; bi[2]=bi[1]; bv[1]=bv[0]; bi[1]=bi[0]; bv[0]=v; bi[0]=idx; }
                    else if (v > bv[1] || (v == bv[1] && idx < bi[1])) { bv[3]=bv[2]; bi[3]=bi[2]; bv[2]=bv[1]; bi[2]=bi[1]; bv[1]=v; bi[1]=idx; }
                    else if (v > bv[2] || (v == bv[2] && idx < bi[2])) { bv[3]=bv[2]; bi[3]=bi[2]; bv[2]=v; bi[2]=idx; }
                    else                                               { bv[3]=v; bi[3]=idx; }
                }
            }
        }
        MtpTop4Part out;
#pragma unroll
        for (int k = 0; k < 4; ++k) { out.val[k] = bv[k]; out.idx[k] = bi[k]; }
        out.lmax = bm;
        out.lsum = bs;
        out.pad[0] = 0.0f; out.pad[1] = 0.0f;
        parts[bid] = out;
    }
}

__global__ void __launch_bounds__(64) mtp_top4_stage2_kernel(
    const MtpTop4Part* __restrict__ parts, int nblk, const int32_t* __restrict__ dvocab,
    int32_t* __restrict__ out_tok4, float* __restrict__ out_prob4) {
    __shared__ float s_val[2][4];
    __shared__ int32_t s_idx[2][4];
    __shared__ float s_max[2];
    __shared__ float s_sum[2];

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    float v0 = -1e30f, v1 = -1e30f, v2 = -1e30f, v3 = -1e30f;
    int32_t i0 = -1, i1 = -1, i2 = -1, i3 = -1;
    float wm = -1e30f, ws = 0.0f;
    if (tid < nblk) {
        const MtpTop4Part p = parts[tid];
        v0 = p.val[0]; v1 = p.val[1]; v2 = p.val[2]; v3 = p.val[3];
        i0 = p.idx[0]; i1 = p.idx[1]; i2 = p.idx[2]; i3 = p.idx[3];
        wm = p.lmax; ws = p.lsum;
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float om = __shfl_xor_sync(0xffffffffu, wm, off);
        const float os = __shfl_xor_sync(0xffffffffu, ws, off);
        if (om > wm) {
            ws = ws * __expf(wm - om) + os;
            wm = om;
        } else if (om > -1e29f) {
            ws += os * __expf(om - wm);
        }
    }

    float wv[4]; int32_t wi[4];
    float cur_v = v0; int32_t cur_i = i0; int taken = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float bv = cur_v; int32_t bi = cur_i;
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
        s_max[warp] = wm; s_sum[warp] = ws;
#pragma unroll
        for (int k = 0; k < 4; ++k) { s_val[warp][k] = wv[k]; s_idx[warp][k] = wi[k]; }
    }
    __syncthreads();

    if (tid == 0) {
        float gm = s_max[0], gs = s_sum[0];
        if (s_max[1] > gm) { gs = gs * __expf(gm - s_max[1]) + s_sum[1]; gm = s_max[1]; }
        else if (s_max[1] > -1e29f) { gs += s_sum[1] * __expf(s_max[1] - gm); }

        float bv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
        int32_t bi[4] = {0, 0, 0, 0};
        for (int w = 0; w < 2; ++w) {
            for (int k = 0; k < 4; ++k) {
                const float v = s_val[w][k];
                const int32_t idx = s_idx[w][k];
                if (idx < 0) continue;
                if (v > bv[3] || (v == bv[3] && idx < bi[3])) {
                    if (v > bv[0] || (v == bv[0] && idx < bi[0]))      { bv[3]=bv[2]; bi[3]=bi[2]; bv[2]=bv[1]; bi[2]=bi[1]; bv[1]=bv[0]; bi[1]=bi[0]; bv[0]=v; bi[0]=idx; }
                    else if (v > bv[1] || (v == bv[1] && idx < bi[1])) { bv[3]=bv[2]; bi[3]=bi[2]; bv[2]=bv[1]; bi[2]=bi[1]; bv[1]=v; bi[1]=idx; }
                    else if (v > bv[2] || (v == bv[2] && idx < bi[2])) { bv[3]=bv[2]; bi[3]=bi[2]; bv[2]=v; bi[2]=idx; }
                    else                                               { bv[3]=v; bi[3]=idx; }
                }
            }
        }
        const float inv = (gs > 0.0f) ? (1.0f / gs) : 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            out_tok4[k] = (dvocab != nullptr) ? dvocab[bi[k]] : bi[k];
            out_prob4[k] = __expf(bv[k] - gm) * inv;
        }
    }
}

void mtp_top4_prob(const float* logits, int n_vocab, const int32_t* dvocab,
                   int32_t* out_tok4, float* out_prob4, void* stream, void* scratch) {
    if (!logits || n_vocab <= 0 || !out_tok4 || !out_prob4) return;
    if (scratch != nullptr && n_vocab >= 4096) {
        auto* parts = static_cast<MtpTop4Part*>(scratch);
        mtp_top4_stage1_kernel<<<64, 256, 0, static_cast<cudaStream_t>(stream)>>>(logits, n_vocab, parts);
        mtp_top4_stage2_kernel<<<1, 64, 0, static_cast<cudaStream_t>(stream)>>>(parts, 64, dvocab, out_tok4, out_prob4);
        check("mtp_top4_prob_64cta");
        return;
    }
    mtp_top4_prob_kernel<<<1, 256, 0, static_cast<cudaStream_t>(stream)>>>(
        logits, n_vocab, dvocab, out_tok4, out_prob4);
    check("mtp_top4_prob");
}

