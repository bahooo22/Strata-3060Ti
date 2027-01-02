// gr: gr_r97_wmma_norm_q8_kernel.cuh - ld64 helpers and the norm_q8 r97 kernel

#pragma once

__device__ __forceinline__ uint2 gr_ld64_u(const uint8_t* p) {
    uint2 v;
    __builtin_memcpy(&v, p, 8);
    return v;
}

__global__ void __launch_bounds__(256) gr_norm_q8_r97_kernel(
    GrContigR97 g, float* __restrict__ xn_f32, WideGrQ81Block* __restrict__ xn_q8) {
    constexpr int NB_N = N / 32;  // 64 blocks per stream
    const int c = (int) blockIdx.x;
    const int k = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool apply = g.a0.apply;
    const float gw = apply ? (2.0f * sigmoidf_(g.a0.inj_prev[(size_t) k * HC + c] / (float) HC)) : 0.0f;

    float rv[8];
    float ss = 0.0f;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int b = warp * 8 + q;
        const int col = b * 32 + lane;
        const int idx = c * N + col;
        float r = g.a0.R[(size_t) k * D + idx];
        if (apply) {
            r = fmaf(g.a0.bo_prev[(size_t) k * N + col], gw, r);
            g.a0.R_out[(size_t) k * D + idx] = r;
        }
        rv[q] = r;
        ss = fmaf(r, r, ss);
    }
    ss = warp_sum(ss);
    __shared__ float wred[8];
    if (lane == 0) wred[warp] = ss;
    __syncthreads();
    const float tot = wred[0] + wred[1] + wred[2] + wred[3] + wred[4] + wred[5] + wred[6] + wred[7];
    const float rs = rsqrtf(tot / (float) N + g.a0.eps);
    if (tid == 0) g.a0.rs[(size_t) k * HC + c] = rs;

#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int b = warp * 8 + q;
        const int col = b * 32 + lane;
        const int idx = c * N + col;
        const float xi = rv[q] * g.a0.w_norm[idx] * rs;
        xn_f32[(size_t) k * D + idx] = xi;
        float amax = fabsf(xi), qsum = xi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t qq = q8_1_quant(xi, d, amax);
        WideGrQ81Block& dst = xn_q8[(size_t) k * (D / 32) + (size_t) c * NB_N + b];
        dst.qs[lane] = qq;
        if (lane == 0) dst.ds = q8_1_ds(d, qsum);
    }
}

// Intra-CTA 4-way sub-block K-split down+inj WMMA: dim3(LR/16 + has_inj, 8) = 136 CTAs x 128 threads.
// Only 4.7 KB LDS (4x smaller than 2D!), 4x L0 cache-line sharing across all 4 waves, native global_load_b64, ks=0..7!
__global__ void __launch_bounds__(128, 4) gr_down_inj_wmma_r97_kernel(
    GrContigR97 g, const WideGrQ81Block* __restrict__ xn_q8, float* __restrict__ down_part, int n_tok) {
#if R97_GR_HAS_WMMA
    constexpr int kPad = 264;
    __shared__ union {
        struct {
            __align__(8) int8_t s_xq[16][kPad];  // 4,224 B shared by all 4 waves!
            float s_xd[16][8];                   //   512 B
        } x;
        float s_red[4][16][16];                  // 4,096 B -> 4.7 KB total LDS!
    } u_gr;

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int ks   = (int) blockIdx.y;  // 0..7 (each ks owns 1024 K-elems = 4 chunks of 256)
    const bool is_inj = ((int) blockIdx.x == (LR / 16));
    const int row0 = is_inj ? 0 : ((int) blockIdx.x * 16);
    const int r_my = row0 + l16;
    const bool r_ok = is_inj ? (l16 < HC) : (r_my < LR);
    const uint8_t* wbase = is_inj ? g.a0.q8_inject : g.a0.q8_down;
    constexpr int NB_D = D / 32;  // 256 blocks/row
    const uint8_t* w_my = r_ok ? (wbase + (size_t) r_my * NB_D * 34u) : nullptr;

    const int tk = tid >> 3;
    const int b_ld = tid & 7;
    if (tk >= n_tok) {
        u_gr.x.s_xd[tk][b_ld] = 0.0f;
        uint2* d2 = reinterpret_cast<uint2*>(&u_gr.x.s_xq[tk][b_ld * 32]);
        d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
        d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
    }

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int c4 = 0; c4 < 4; ++c4) {
        const int kb0 = (ks * 4 + c4) * 8;
        if (tk < n_tok) {
            const WideGrQ81Block& xb = xn_q8[(size_t) tk * NB_D + (kb0 + b_ld)];
            u_gr.x.s_xd[tk][b_ld] = __low2float(xb.ds);
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
            uint2* d2 = reinterpret_cast<uint2*>(&u_gr.x.s_xq[tk][b_ld * 32]);
            d2[0] = make_uint2(s32[0], s32[1]); d2[1] = make_uint2(s32[2], s32[3]);
            d2[2] = make_uint2(s32[4], s32[5]); d2[3] = make_uint2(s32[6], s32[7]);
        }
        __syncthreads();
#pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            const int b = wave * 2 + bi;
            const uint8_t* blk = r_ok ? (w_my + (size_t) (kb0 + b) * 34u) : nullptr;
            const float dw_my = r_ok ? q8_half(q8_ld16(blk)) : 0.0f;
            const uint2 a0 = r_ok ? gr_ld64_u(blk + 2 + hi * 8) : make_uint2(0u, 0u);
            const uint2 a1 = r_ok ? gr_ld64_u(blk + 18 + hi * 8) : make_uint2(0u, 0u);
            const int2 bv0 = *reinterpret_cast<const int2*>(&u_gr.x.s_xq[l16][b * 32 + hi * 8]);
            const int2 bv1 = *reinterpret_cast<const int2*>(&u_gr.x.s_xq[l16][b * 32 + 16 + hi * 8]);
            gr_i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
            dot = gr_wmma_s8(gr_i8x8_t{(int) a0.x, (int) a0.y}, gr_i8x8_t{bv0.x, bv0.y}, dot);
            dot = gr_wmma_s8(gr_i8x8_t{(int) a1.x, (int) a1.y}, gr_i8x8_t{bv1.x, bv1.y}, dot);
            const float dx = u_gr.x.s_xd[l16][b];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float dw = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
                acc[k] = fmaf(dw * dx, (float) dot[k], acc[k]);
            }
        }
        __syncthreads();
    }

    if (l16 < n_tok) {
#pragma unroll
        for (int k = 0; k < 8; ++k) u_gr.s_red[wave][l16][hi * 8 + k] = acc[k];
    }
    __syncthreads();
    const int n_valid = is_inj ? HC : 16;
    for (int idx = tid; idx < n_tok * n_valid; idx += 128) {
        const int tki = idx / n_valid;
        const int rr = idx - tki * n_valid;
        const float sum = (u_gr.s_red[0][tki][rr] + u_gr.s_red[1][tki][rr]) +
                          (u_gr.s_red[2][tki][rr] + u_gr.s_red[3][tki][rr]);
        const int prow = is_inj ? (LR + rr) : (row0 + rr);
        down_part[((size_t) ks * (size_t) n_tok + (size_t) tki) * (size_t) PR + prow] = sum;
    }
#else
    (void) g; (void) xn_q8; (void) down_part; (void) n_tok;
#endif
}

__global__ void __launch_bounds__(256) gr_silu_q8_r97_kernel(
    GrContigR97 g, const float* __restrict__ down_part, WideGrQ81Block* __restrict__ lo_q8, int n_tok) {
    const int tk = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    // tid = 0..255 maps 1-to-1 to LR = 256!
    float raw = 0.0f;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks)
        raw += down_part[((size_t) ks * (size_t) n_tok + (size_t) tk) * (size_t) PR + tid];
    const float x = raw / (float) HC;
    const float v = x / (1.0f + __expf(-x));
    g.a0.lo[(size_t) tk * LR + tid] = v;
    float amax = fabsf(v), qsum = v;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
    const float d = q8_1_finite(q81_div(amax, 127.0f));
    const int8_t qq = q8_1_quant(v, d, amax);
    WideGrQ81Block& dst = lo_q8[(size_t) tk * (LR / 32) + warp];
    dst.qs[lane] = qq;
    if (lane == 0) dst.ds = q8_1_ds(d, qsum);

    if (g.has_inj && tid < HC) {
        float tot = 0.0f;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks)
            tot += down_part[((size_t) ks * (size_t) n_tok + (size_t) tk) * (size_t) PR + LR + tid];
        g.a0.inject_out[(size_t) tk * HC + tid] = tot;
    }
}

__global__ void __launch_bounds__(256) gr_up_mix_wmma_r97_kernel(
    GrContigR97 g, const WideGrQ81Block* __restrict__ lo_q8, const float* __restrict__ xn_f32, int n_tok) {
#if R97_GR_HAS_WMMA
    constexpr int kPad = 264;
    __shared__ union {
        struct {
            __align__(8) int8_t s_xq[16][kPad];      // 4,224 B
            float s_xd[16][8];                       //   512 B
        } x;
        float gout[16][HC][32];                      // 8,192 B -> ONLY 8.2 KB total LDS!
    } u_up;

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;   // 0..7: c = wave >> 1 (0..3), half = wave & 1 (0..1 -> cols 0..15 / 16..31)
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int d0   = (int) blockIdx.x * 32;

    for (int idx = tid; idx < 16 * 8; idx += 256) {
        const int tk = idx >> 3;
        const int b  = idx & 7;
        if (tk < n_tok) {
            const WideGrQ81Block& xb = lo_q8[(size_t) tk * 8 + b];
            u_up.x.s_xd[tk][b] = __low2float(xb.ds);
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
            uint2* d2 = reinterpret_cast<uint2*>(&u_up.x.s_xq[tk][b * 32]);
            d2[0] = make_uint2(s32[0], s32[1]);
            d2[1] = make_uint2(s32[2], s32[3]);
            d2[2] = make_uint2(s32[4], s32[5]);
            d2[3] = make_uint2(s32[6], s32[7]);
        } else {
            u_up.x.s_xd[tk][b] = 0.0f;
            uint2* d2 = reinterpret_cast<uint2*>(&u_up.x.s_xq[tk][b * 32]);
            d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
            d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    const int c = wave >> 1;
    const int half_col = (wave & 1) * 16;
    const int row_my = c * N + d0 + half_col + l16;
    const uint8_t* w_my = g.a0.q8_up + (size_t) row_my * 8u * 34u;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int b = 0; b < 8; ++b) {
        const uint8_t* blk = w_my + (size_t) b * 34u;
        const float dw_my = q8_half(q8_ld16(blk));
        const uint2 a0 = gr_ld64_u(blk + 2 + hi * 8);
        const uint2 a1 = gr_ld64_u(blk + 18 + hi * 8);
        const int2 bv0 = *reinterpret_cast<const int2*>(&u_up.x.s_xq[l16][b * 32 + hi * 8]);
        const int2 bv1 = *reinterpret_cast<const int2*>(&u_up.x.s_xq[l16][b * 32 + 16 + hi * 8]);
        gr_i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
        dot = gr_wmma_s8(gr_i8x8_t{(int) a0.x, (int) a0.y}, gr_i8x8_t{bv0.x, bv0.y}, dot);
        dot = gr_wmma_s8(gr_i8x8_t{(int) a1.x, (int) a1.y}, gr_i8x8_t{bv1.x, bv1.y}, dot);
        const float dx = u_up.x.s_xd[l16][b];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float dw = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
            acc[k] = fmaf(dw * dx, (float) dot[k], acc[k]);
        }
    }
    __syncthreads();
    if (l16 < n_tok) {
        const float* xrow = xn_f32 + (size_t) l16 * D + c * N + d0 + half_col + hi * 8;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            u_up.gout[l16][c][half_col + hi * 8 + k] = xrow[k] * sigmoidf_(acc[k]);
        }
    }
    __syncthreads();
    for (int tk = wave; tk < n_tok; tk += 8) {
        float sum = 0.0f;
#pragma unroll
        for (int sc = 0; sc < HC; ++sc) sum += u_up.gout[tk][sc][lane];
        const float xi = sum / (float) HC;
        g.a0.mixed[(size_t) tk * N + d0 + lane] = xi;
        if (g.want_q8) {
            float amax = fabsf(xi), qsum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
            const float d = q8_1_finite(q81_div(amax, 127.0f));
            const int8_t qq = q8_1_quant(xi, d, amax);
            GrQ81* y = reinterpret_cast<GrQ81*>(g.a0.q8_mixed) + (size_t) tk * (N / 32) + blockIdx.x;
            y->qs[lane] = qq;
            if (lane == 0) y->ds = q8_1_ds(d, qsum);
        }
    }
#else
    (void) g; (void) lo_q8; (void) xn_f32; (void) n_tok;
#endif
}

// ---- R9700 (gfx1201) 2-way FP16-split HC WMMA (22-bit mantissa ~2e-7, 0 INT8 act quantization error!) ----
__global__ void __launch_bounds__(256) gr_norm_f32_r97_kernel(
    GrContigR97 g, float* __restrict__ xn_f32) {
    const int c = (int) blockIdx.x;
    const int k = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool apply = g.a0.apply;
    const float gw = apply ? (2.0f * sigmoidf_(g.a0.inj_prev[(size_t) k * HC + c] / (float) HC)) : 0.0f;

    float rv[8];
    float ss = 0.0f;
#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int b = warp * 8 + q;
        const int col = b * 32 + lane;
        const int idx = c * N + col;
        float r = g.a0.R[(size_t) k * D + idx];
        if (apply) {
            r = fmaf(g.a0.bo_prev[(size_t) k * N + col], gw, r);
            g.a0.R_out[(size_t) k * D + idx] = r;
        }
        rv[q] = r;
        ss = fmaf(r, r, ss);
    }
    ss = warp_sum(ss);
    __shared__ float wred[8];
    if (lane == 0) wred[warp] = ss;
    __syncthreads();
    const float tot = wred[0] + wred[1] + wred[2] + wred[3] + wred[4] + wred[5] + wred[6] + wred[7];
    const float rs = rsqrtf(tot / (float) N + g.a0.eps);
    if (tid == 0) g.a0.rs[(size_t) k * HC + c] = rs;

#pragma unroll
    for (int q = 0; q < 8; ++q) {
        const int b = warp * 8 + q;
        const int col = b * 32 + lane;
        const int idx = c * N + col;
        xn_f32[(size_t) k * D + idx] = rv[q] * g.a0.w_norm[idx] * rs;
    }
}

__global__ void __launch_bounds__(128, 4) gr_down_inj_f16x2_wmma_r97_kernel(
    GrContigR97 g, const float* __restrict__ xn_f32, float* __restrict__ down_part, int n_tok) {
#if R97_GR_HAS_WMMA
    constexpr int kPad = 136;
    __shared__ union {
        struct {
            __align__(16) _Float16 s_hi[16][kPad];   // 4,352 B
            __align__(16) _Float16 s_lo[16][kPad];   // 4,352 B -> 8.7 KB LDS (6 CTAs/CU!)
        } x;
        float s_red[4][16][16];
    } u_gr;

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int ks   = (int) blockIdx.y;
    const bool is_inj = ((int) blockIdx.x == (LR / 16));
    const int row0 = is_inj ? 0 : ((int) blockIdx.x * 16);
    const int r_my = row0 + l16;
    const bool r_ok = is_inj ? (l16 < HC) : (r_my < LR);
    const uint8_t* wbase = is_inj ? g.a0.q8_inject : g.a0.q8_down;
    constexpr int NB_D = D / 32;
    const uint8_t* w_my = r_ok ? (wbase + (size_t) r_my * NB_D * 34u) : nullptr;

    for (int idx = tid; idx < 16 * 16; idx += 128) {
        const int tk = idx >> 4;
        const int c8 = idx & 15;
        if (tk >= n_tok) {
            *reinterpret_cast<uint4*>(&u_gr.x.s_hi[tk][c8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&u_gr.x.s_lo[tk][c8 * 8]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int c8 = 0; c8 < 8; ++c8) {
        const int kb0 = (ks * 8 + c8) * 4;
        const int col0 = kb0 * 32;
        for (int idx = tid; idx < n_tok * 32; idx += 128) {
            const int tk = idx >> 5;
            const int i4 = idx & 31;
            const float4 v = *reinterpret_cast<const float4*>(xn_f32 + (size_t) tk * D + col0 + i4 * 4);
            const _Float16 h0 = (_Float16) v.x, h1 = (_Float16) v.y, h2 = (_Float16) v.z, h3 = (_Float16) v.w;
            u_gr.x.s_hi[tk][i4 * 4 + 0] = h0; u_gr.x.s_lo[tk][i4 * 4 + 0] = (_Float16) (v.x - (float) h0);
            u_gr.x.s_hi[tk][i4 * 4 + 1] = h1; u_gr.x.s_lo[tk][i4 * 4 + 1] = (_Float16) (v.y - (float) h1);
            u_gr.x.s_hi[tk][i4 * 4 + 2] = h2; u_gr.x.s_lo[tk][i4 * 4 + 2] = (_Float16) (v.z - (float) h2);
            u_gr.x.s_hi[tk][i4 * 4 + 3] = h3; u_gr.x.s_lo[tk][i4 * 4 + 3] = (_Float16) (v.w - (float) h3);
        }
        __syncthreads();
        const int b = wave;
        const uint8_t* blk = r_ok ? (w_my + (size_t) (kb0 + b) * 34u) : nullptr;
        const float dw_my = r_ok ? q8_half(q8_ld16(blk)) : 0.0f;
        const gr_f16x8_t a0 = gr_i8x8_to_f16x8(r_ok ? gr_ld64_u(blk + 2 + hi * 8) : make_uint2(0u, 0u));
        const gr_f16x8_t a1 = gr_i8x8_to_f16x8(r_ok ? gr_ld64_u(blk + 18 + hi * 8) : make_uint2(0u, 0u));
        const gr_f16x8_t b0_lo = *reinterpret_cast<const gr_f16x8_t*>(&u_gr.x.s_lo[l16][b * 32 + hi * 8]);
        const gr_f16x8_t b1_lo = *reinterpret_cast<const gr_f16x8_t*>(&u_gr.x.s_lo[l16][b * 32 + 16 + hi * 8]);
        const gr_f16x8_t b0_hi = *reinterpret_cast<const gr_f16x8_t*>(&u_gr.x.s_hi[l16][b * 32 + hi * 8]);
        const gr_f16x8_t b1_hi = *reinterpret_cast<const gr_f16x8_t*>(&u_gr.x.s_hi[l16][b * 32 + 16 + hi * 8]);
        gr_f32x8_t dot = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        dot = gr_wmma_f16(a0, b0_lo, dot);
        dot = gr_wmma_f16(a1, b1_lo, dot);
        dot = gr_wmma_f16(a0, b0_hi, dot);
        dot = gr_wmma_f16(a1, b1_hi, dot);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float dw = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
            acc[k] = fmaf(dw, dot[k], acc[k]);
        }
        __syncthreads();
    }

    if (l16 < n_tok) {
#pragma unroll
        for (int k = 0; k < 8; ++k) u_gr.s_red[wave][l16][hi * 8 + k] = acc[k];
    }
    __syncthreads();
    const int n_valid = is_inj ? HC : 16;
    for (int idx = tid; idx < n_tok * n_valid; idx += 128) {
        const int tki = idx / n_valid;
        const int rr = idx - tki * n_valid;
        const float sum = (u_gr.s_red[0][tki][rr] + u_gr.s_red[1][tki][rr]) +
                          (u_gr.s_red[2][tki][rr] + u_gr.s_red[3][tki][rr]);
        const int prow = is_inj ? (LR + rr) : (row0 + rr);
        down_part[((size_t) ks * (size_t) n_tok + (size_t) tki) * (size_t) PR + prow] = sum;
    }
#else
    (void) g; (void) xn_f32; (void) down_part; (void) n_tok;
#endif
}

__global__ void __launch_bounds__(256) gr_silu_f32_r97_kernel(
    GrContigR97 g, const float* __restrict__ down_part, int n_tok) {
    const int tk = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    float raw = 0.0f;
#pragma unroll
    for (int ks = 0; ks < 8; ++ks)
        raw += down_part[((size_t) ks * (size_t) n_tok + (size_t) tk) * (size_t) PR + tid];
    const float x = raw / (float) HC;
    g.a0.lo[(size_t) tk * LR + tid] = x / (1.0f + __expf(-x));
    if (g.has_inj && tid < HC) {
        float tot = 0.0f;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks)
            tot += down_part[((size_t) ks * (size_t) n_tok + (size_t) tk) * (size_t) PR + LR + tid];
        g.a0.inject_out[(size_t) tk * HC + tid] = tot;
    }
}

__global__ void __launch_bounds__(256, 2) gr_up_mix_f16x2_wmma_r97_kernel(
    GrContigR97 g, const float* __restrict__ xn_f32, int n_tok) {
#if R97_GR_HAS_WMMA
    constexpr int kPad = 264;
    __shared__ union {
        struct {
            __align__(16) _Float16 s_hi[16][kPad];   // 8,448 B
            __align__(16) _Float16 s_lo[16][kPad];   // 8,448 B -> 16.9 KB LDS
        } x;
        float gout[16][HC][32];                      // 8,192 B
    } u_up;

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int d0   = (int) blockIdx.x * 32;

    for (int idx = tid; idx < 16 * 64; idx += 256) {
        const int tk = idx >> 6;
        const int i4 = idx & 63;
        if (tk < n_tok) {
            const float4 v = *reinterpret_cast<const float4*>(g.a0.lo + (size_t) tk * LR + i4 * 4);
            const _Float16 h0 = (_Float16) v.x, h1 = (_Float16) v.y, h2 = (_Float16) v.z, h3 = (_Float16) v.w;
            u_up.x.s_hi[tk][i4 * 4 + 0] = h0; u_up.x.s_lo[tk][i4 * 4 + 0] = (_Float16) (v.x - (float) h0);
            u_up.x.s_hi[tk][i4 * 4 + 1] = h1; u_up.x.s_lo[tk][i4 * 4 + 1] = (_Float16) (v.y - (float) h1);
            u_up.x.s_hi[tk][i4 * 4 + 2] = h2; u_up.x.s_lo[tk][i4 * 4 + 2] = (_Float16) (v.z - (float) h2);
            u_up.x.s_hi[tk][i4 * 4 + 3] = h3; u_up.x.s_lo[tk][i4 * 4 + 3] = (_Float16) (v.w - (float) h3);
        } else {
            *reinterpret_cast<uint2*>(&u_up.x.s_hi[tk][i4 * 4]) = make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(&u_up.x.s_lo[tk][i4 * 4]) = make_uint2(0u, 0u);
        }
    }
    __syncthreads();

    const int c = wave >> 1;
    const int half_col = (wave & 1) * 16;
    const int row_my = c * N + d0 + half_col + l16;
    const uint8_t* w_my = g.a0.q8_up + (size_t) row_my * 8u * 34u;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int b = 0; b < 8; ++b) {
        const uint8_t* blk = w_my + (size_t) b * 34u;
        const float dw_my = q8_half(q8_ld16(blk));
        const gr_f16x8_t a0 = gr_i8x8_to_f16x8(gr_ld64_u(blk + 2 + hi * 8));
        const gr_f16x8_t a1 = gr_i8x8_to_f16x8(gr_ld64_u(blk + 18 + hi * 8));
        const gr_f16x8_t b0_lo = *reinterpret_cast<const gr_f16x8_t*>(&u_up.x.s_lo[l16][b * 32 + hi * 8]);
        const gr_f16x8_t b1_lo = *reinterpret_cast<const gr_f16x8_t*>(&u_up.x.s_lo[l16][b * 32 + 16 + hi * 8]);
        const gr_f16x8_t b0_hi = *reinterpret_cast<const gr_f16x8_t*>(&u_up.x.s_hi[l16][b * 32 + hi * 8]);
        const gr_f16x8_t b1_hi = *reinterpret_cast<const gr_f16x8_t*>(&u_up.x.s_hi[l16][b * 32 + 16 + hi * 8]);
        gr_f32x8_t dot = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        dot = gr_wmma_f16(a0, b0_lo, dot);
        dot = gr_wmma_f16(a1, b1_lo, dot);
        dot = gr_wmma_f16(a0, b0_hi, dot);
        dot = gr_wmma_f16(a1, b1_hi, dot);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float dw = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
            acc[k] = fmaf(dw, dot[k], acc[k]);
        }
    }
    __syncthreads();
    if (l16 < n_tok) {
        const float* xrow = xn_f32 + (size_t) l16 * D + c * N + d0 + half_col + hi * 8;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            u_up.gout[l16][c][half_col + hi * 8 + k] = xrow[k] * sigmoidf_(acc[k]);
        }
    }
    __syncthreads();
    for (int tk = wave; tk < n_tok; tk += 8) {
        float sum = 0.0f;
#pragma unroll
        for (int sc = 0; sc < HC; ++sc) sum += u_up.gout[tk][sc][lane];
        const float xi = sum / (float) HC;
        g.a0.mixed[(size_t) tk * N + d0 + lane] = xi;
        if (g.want_q8) {
            float amax = fabsf(xi), qsum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
            const float d = q8_1_finite(q81_div(amax, 127.0f));
            const int8_t qq = q8_1_quant(xi, d, amax);
            GrQ81* y = reinterpret_cast<GrQ81*>(g.a0.q8_mixed) + (size_t) tk * (N / 32) + blockIdx.x;
            y->qs[lane] = qq;
            if (lane == 0) y->ds = q8_1_ds(d, qsum);
        }
    }
#else
    (void) g; (void) xn_f32; (void) n_tok;
#endif
}

static bool fused_gr_q8_r97_wmma(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream,
                                 unsigned long long* stamp_buf, int stamp_i0, bool* out_q8) {
    if constexpr (!(N == 2048 && HC == 4 && LR == 256)) {
        (void) a; (void) n_tok; (void) xn_scratch; (void) stream; (void) stamp_buf; (void) stamp_i0; (void) out_q8;
        return false;
    }
    if (n_tok < 1 || n_tok > 16 || a == nullptr || xn_scratch == nullptr) return false;
    if (a[0].q8_down == nullptr || a[0].q8_up == nullptr || a[0].lo == nullptr) return false;
    const bool apply = a[0].apply;
    const bool has_inj = (a[0].q8_inject != nullptr || a[0].w_inject != nullptr) && a[0].inject_out != nullptr;
    if (has_inj && a[0].q8_inject == nullptr) return false;   // WMMA down+inj requires Q8_0 inject
    const bool want_q8 = a[0].q8_mixed != nullptr;
    constexpr size_t kQ8RowBytes = (size_t) (N / 32) * 36u;
    for (int t = 0; t < n_tok; ++t) {
        if (a[t].apply != apply || a[t].q8_down != a[0].q8_down || a[t].q8_up != a[0].q8_up ||
            a[t].w_norm != a[0].w_norm || a[t].eps != a[0].eps) return false;
        if (a[t].R != a[0].R + (size_t) t * D || a[t].mixed != a[0].mixed + (size_t) t * N ||
            a[t].lo != a[0].lo + (size_t) t * LR || a[t].rs != a[0].rs + (size_t) t * HC) return false;
        if (apply && (a[t].R_out != a[0].R_out + (size_t) t * D ||
                      a[t].bo_prev != a[0].bo_prev + (size_t) t * N ||
                      a[t].inj_prev != a[0].inj_prev + (size_t) t * HC)) return false;
        if (has_inj && a[t].inject_out != a[0].inject_out + (size_t) t * HC) return false;
        if (want_q8 && a[t].q8_mixed != a[0].q8_mixed + (size_t) t * kQ8RowBytes) return false;
        if (!want_q8 && a[t].q8_mixed != nullptr) return false;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    cudaStream_t st = (cudaStream_t) stream;
    if (g_wide_gr_scr[dev].xn_q8 == nullptr) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone)
            wide_gr_ensure_scratch(dev);
    }
    WideGrScratch& scr = g_wide_gr_scr[dev];
    if (scr.xn_q8 == nullptr || scr.lo_q8 == nullptr || scr.down_part == nullptr) return false;
    auto* xn_q8 = reinterpret_cast<WideGrQ81Block*>(scr.xn_q8);
    auto* lo_q8 = reinterpret_cast<WideGrQ81Block*>(scr.lo_q8);
    GrContigR97 g{a[0], has_inj, want_q8};

    if (strata::core::r9700_q4_hc_fp16x2()) {
        gr_norm_f32_r97_kernel<<<dim3(HC, (unsigned) n_tok), 256, 0, st>>>(g, xn_scratch);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
        const dim3 gd((unsigned) (LR / 16 + (has_inj ? 1 : 0)), 8u);
        gr_down_inj_f16x2_wmma_r97_kernel<<<gd, 128, 0, st>>>(g, xn_scratch, scr.down_part, n_tok);
        gr_silu_f32_r97_kernel<<<(unsigned) n_tok, 256, 0, st>>>(g, scr.down_part, n_tok);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
        gr_up_mix_f16x2_wmma_r97_kernel<<<(unsigned) (N / 32), 256, 0, st>>>(g, xn_scratch, n_tok);
    } else {
        gr_norm_q8_r97_kernel<<<dim3(HC, (unsigned) n_tok), 256, 0, st>>>(g, xn_scratch, xn_q8);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
        const dim3 gd((unsigned) (LR / 16 + (has_inj ? 1 : 0)), 8u);
        gr_down_inj_wmma_r97_kernel<<<gd, 128, 0, st>>>(g, xn_q8, scr.down_part, n_tok);
        gr_silu_q8_r97_kernel<<<(unsigned) n_tok, 256, 0, st>>>(g, scr.down_part, lo_q8, n_tok);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
        gr_up_mix_wmma_r97_kernel<<<(unsigned) (N / 32), 256, 0, st>>>(g, lo_q8, xn_scratch, n_tok);
    }
    if (out_q8) *out_q8 = want_q8;
    return true;
}

// ---- Addition 2 Stage 3A: 64-CTA x 512-thread (16 waves/CU) Persistent Cooperative HC Mega-Kernel ----
// Fuses ALL 4 HC stages (norm+res+q8 -> down+inj -> silu+q8 -> up+mix+q8) into 1 launch per half (320/640 -> 80 nodes!).
// 16 waves/CU (512 threads/CTA) doubles memory latency hiding on 4.46 MB Q8_0 down+up weights, <=19 KB LDS, PRIV=0!
