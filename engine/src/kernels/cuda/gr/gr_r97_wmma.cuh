// gr: R97 WMMA and cooperative single-pass Q8_0 reads (HIP)

#pragma once


#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
// ---- R9700 (gfx1201) 4-kernel fused INT8 WMMA Hyper-Connections (T = 4..16, !EXACT) ----
// Cuts 80 HC ops from 5.25 ms -> ~1.0-1.2 ms:
//   1. gr_norm_q8_r97_kernel:       R+apply -> R_out + rs + xn_f32 + xn_q8 in 1 pass (64 CTAs)
//   2. gr_down_inj_wmma_r97_kernel: wmma_i32_16x16x16_iu8 over q8_down+q8_inject (136 CTAs, split_k=8)
//   3. gr_silu_q8_r97_kernel:       split_k reduce + SiLU + lo_q8 + inject_out (T CTAs)
//   4. gr_up_mix_wmma_r97_kernel:   wmma_i32_16x16x16_iu8 over q8_up + xn*sigmoid + mixed + q8_mixed (64 CTAs, 0 u_buf!)
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
#define R97_GR_HAS_WMMA 1
using gr_i8x8_t  = int __attribute__((ext_vector_type(2)));
using gr_i32x8_t = int __attribute__((ext_vector_type(8)));
__device__ __forceinline__ gr_i32x8_t gr_wmma_s8(gr_i8x8_t a, gr_i8x8_t b, gr_i32x8_t c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}
using gr_f16x8_t = _Float16 __attribute__((ext_vector_type(8)));
using gr_f32x8_t = float    __attribute__((ext_vector_type(8)));
__device__ __forceinline__ gr_f32x8_t gr_wmma_f16(gr_f16x8_t a, gr_f16x8_t b, gr_f32x8_t c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}
__device__ __forceinline__ gr_f16x8_t gr_i8x8_to_f16x8(uint2 u) {
    const int8_t* p = reinterpret_cast<const int8_t*>(&u);
    gr_f16x8_t r;
#pragma unroll
    for (int i = 0; i < 8; ++i) r[i] = (_Float16) (int) p[i];
    return r;
}
#else
#define R97_GR_HAS_WMMA 0
#endif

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
template <int MTILE>
__global__ void __launch_bounds__(512, 1) fused_gr_coop_r97_kernel(
    GrContigR97 g, float* __restrict__ xn_f32, WideGrQ81Block* __restrict__ xn_q8,
    float* __restrict__ down_part, WideGrQ81Block* __restrict__ lo_q8,
    uint32_t* __restrict__ bar, int n_tok) {
#if R97_GR_HAS_WMMA
    constexpr int kRows = MTILE * 16;
    constexpr int kPad  = 520;      // 16 blocks * 32 + 8 padding
    constexpr int NB_N  = N / 32;   // 64
    constexpr int NB_D  = D / 32;   // 256
    constexpr int kInjBase = 4 * 32 * LR;  // 32768 floats

    __shared__ uint32_t s_gen;
    __shared__ union {
        float wred[16];
        struct {
            __align__(8) int8_t s_xq[kRows][kPad];   // 8,320 B / 16,640 B
            float s_xd[kRows][16];                   // 1,024 B /  2,048 B -> 18.7 KB max!
        } x;
        float s_red[8][kRows][16];                   // 8,192 B / 16,384 B
        float gout[kRows][HC][32];                   // 8,192 B / 16,384 B
    } u;

    const int cid  = (int) blockIdx.x;   // 0..63 (1 CTA/CU on R9700!)
    const int tid  = (int) threadIdx.x;  // 0..511 (16 waves/CU!)
    const int wave = tid >> 5;           // 0..15
    const int lane = tid & 31;           // 0..31
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    if (tid == 0) s_gen = __hip_atomic_load(bar + 48, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    const uint32_t gen = s_gen;
    const uint32_t target = (gen + 1u) * 64u;

    auto coop_bar = [&](int slot) {
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_fetch_add(bar + slot * 16, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            while ((int32_t)(__hip_atomic_load(bar + slot * 16, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) - target) < 0) {
                __builtin_amdgcn_s_sleep(0);
            }
        }
        __syncthreads();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    };

    // ==================== PHASE 0: Norm + Residual-Apply + Q8_1 Quantize (16 waves/CTA) ====================
    const int total_norm = n_tok * HC;
    const bool apply = g.a0.apply;
    for (int item = cid; item < total_norm; item += 64) {
        const int k = item / HC;
        const int c = item - k * HC;
        const float gw = apply ? (2.0f * sigmoidf_(g.a0.inj_prev[(size_t) k * HC + c] / (float) HC)) : 0.0f;
        float rv[4];
        float ss = 0.0f;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int b = wave * 4 + q;
            const int d = b * 32 + lane;
            float v = g.a0.R[(size_t) k * D + c * N + d];
            if (apply) {
                v += gw * g.a0.bo_prev[(size_t) k * N + d];
                g.a0.R_out[(size_t) k * D + c * N + d] = v;
            }
            rv[q] = v;
            ss += v * v;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0) u.wred[wave] = ss;
        __syncthreads();
        if (tid < 16) {
            float tot = u.wred[tid];
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
            if (tid == 0) {
                const float inv0 = rsqrtf(tot / (float) N + g.a0.eps);
                u.wred[0] = inv0;
                g.a0.rs[(size_t) k * HC + c] = inv0;
            }
        }
        __syncthreads();
        const float inv = u.wred[0];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int b = wave * 4 + q;
            const int d = b * 32 + lane;
            const float v = rv[q] * inv * g.a0.w_norm[c * N + d];
            float amax = fabsf(v), qsum = v;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
            const float dd = q8_1_finite(q81_div(amax, 127.0f));
            const int8_t qq = q8_1_quant(v, dd, amax);
            WideGrQ81Block& dst = xn_q8[(size_t) k * NB_D + c * NB_N + b];
            dst.qs[lane] = qq;
            if (lane == 0) dst.ds = q8_1_ds(dd, qsum);
        }
        __syncthreads();
    }

    coop_bar(0);

    // ==================== PHASE 1: Down (256 x 8192) + Inject (4 x 8192) — 16 waves/CTA ====================
    {
        const int rt = cid & 15;     // 0..15 -> rows [rt*16 .. rt*16+15]
        const int ks = cid >> 4;     // 0..3  -> 4 K-splits of 2048 dims = 64 blocks = 4 chunks of 16 blocks!
        const int row0 = rt * 16;
        const int row_my = row0 + l16;
        const uint8_t* w_my = g.a0.q8_down + (size_t) row_my * NB_D * 34u;

        // Zero unused token rows once
        for (int idx = tid; idx < kRows * 16; idx += 512) {
            const int tk = idx >> 4;
            const int b  = idx & 15;
            if (tk >= n_tok) {
                u.x.s_xd[tk][b] = 0.0f;
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
                d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        float acc[MTILE][8];
#pragma unroll
        for (int mt = 0; mt < MTILE; ++mt)
#pragma unroll
            for (int k = 0; k < 8; ++k) acc[mt][k] = 0.0f;

        // 4 chunks of 16 Q8_0 blocks (512 dims per chunk) -> 16 waves all reading consecutive 544 B/row!
#pragma unroll 1
        for (int c16 = 0; c16 < 4; ++c16) {
            const int kb0 = (ks * 4 + c16) * 16;
            for (int idx = tid; idx < n_tok * 16; idx += 512) {
                const int tk = idx >> 4;
                const int b  = idx & 15;
                const WideGrQ81Block& xb = xn_q8[(size_t) tk * NB_D + (kb0 + b)];
                u.x.s_xd[tk][b] = __low2float(xb.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                d2[0] = make_uint2(s32[0], s32[1]); d2[1] = make_uint2(s32[2], s32[3]);
                d2[2] = make_uint2(s32[4], s32[5]); d2[3] = make_uint2(s32[6], s32[7]);
            }
            // Prefetch weight block while LDS sync completes? No, load right after sync
            const uint8_t* blk = w_my + (size_t) (kb0 + wave) * 34u;
            const float dw_my = q8_half(q8_ld16(blk));
            const uint2 a0 = gr_ld64_u(blk + 2 + hi * 8);
            const uint2 a1 = gr_ld64_u(blk + 18 + hi * 8);
            __syncthreads();

            float dw_v[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) dw_v[k] = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                const int tk = mt * 16 + l16;
                const int2 bv0 = *reinterpret_cast<const int2*>(&u.x.s_xq[tk][wave * 32 + hi * 8]);
                const int2 bv1 = *reinterpret_cast<const int2*>(&u.x.s_xq[tk][wave * 32 + 16 + hi * 8]);
                gr_i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = gr_wmma_s8(gr_i8x8_t{(int) a0.x, (int) a0.y}, gr_i8x8_t{bv0.x, bv0.y}, dot);
                dot = gr_wmma_s8(gr_i8x8_t{(int) a1.x, (int) a1.y}, gr_i8x8_t{bv1.x, bv1.y}, dot);
                const float dx = u.x.s_xd[tk][wave];
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[mt][k] = fmaf(dw_v[k] * dx, (float) dot[k], acc[mt][k]);
            }
            __syncthreads();
        }

        // 2-step 16-wave -> 8-slot LDS reduction (keeps LDS <= 16 KB!)
        if (wave < 8) {
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                const int tk = mt * 16 + l16;
                if (tk < n_tok) {
#pragma unroll
                    for (int k = 0; k < 8; ++k) u.s_red[wave][tk][hi * 8 + k] = acc[mt][k];
                }
            }
        }
        __syncthreads();
        if (wave >= 8) {
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                const int tk = mt * 16 + l16;
                if (tk < n_tok) {
#pragma unroll
                    for (int k = 0; k < 8; ++k) u.s_red[wave - 8][tk][hi * 8 + k] += acc[mt][k];
                }
            }
        }
        __syncthreads();
        for (int idx = tid; idx < n_tok * 16; idx += 512) {
            const int tk = idx >> 4;
            const int rr = idx & 15;
            const float sum = ((u.s_red[0][tk][rr] + u.s_red[1][tk][rr]) + (u.s_red[2][tk][rr] + u.s_red[3][tk][rr])) +
                              ((u.s_red[4][tk][rr] + u.s_red[5][tk][rr]) + (u.s_red[6][tk][rr] + u.s_red[7][tk][rr]));
            down_part[((size_t) ks * (size_t) n_tok + (size_t) tk) * LR + row0 + rr] = sum;
        }

        // Inject (4 x 8192): balanced across ALL 64 CTAs (64 K-splits x 4 blocks = 4 waves, ZERO 48-CTA wait!)
        if (g.has_inj) {
            __syncthreads();
            const int ks_inj = cid;
            const bool r_ok = (l16 < HC);
            const uint8_t* wi_my = r_ok ? (g.a0.q8_inject + (size_t) l16 * NB_D * 34u) : nullptr;
            const int kb0 = ks_inj * 4;
            for (int idx = tid; idx < kRows * 4; idx += 512) {
                const int tk = idx >> 2;
                const int b  = idx & 3;
                if (tk < n_tok) {
                    const WideGrQ81Block& xb = xn_q8[(size_t) tk * NB_D + (kb0 + b)];
                    u.x.s_xd[tk][b] = __low2float(xb.ds);
                    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                    uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                    d2[0] = make_uint2(s32[0], s32[1]); d2[1] = make_uint2(s32[2], s32[3]);
                    d2[2] = make_uint2(s32[4], s32[5]); d2[3] = make_uint2(s32[6], s32[7]);
                } else {
                    u.x.s_xd[tk][b] = 0.0f;
                    uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                    d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
                    d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
                }
            }
            const bool w_act = (wave < 4);
            const uint8_t* blk = (r_ok && w_act) ? (wi_my + (size_t) (kb0 + wave) * 34u) : nullptr;
            const float dw_my = (r_ok && w_act) ? q8_half(q8_ld16(blk)) : 0.0f;
            const uint2 a0 = (r_ok && w_act) ? gr_ld64_u(blk + 2 + hi * 8) : make_uint2(0u, 0u);
            const uint2 a1 = (r_ok && w_act) ? gr_ld64_u(blk + 18 + hi * 8) : make_uint2(0u, 0u);
            __syncthreads();

            if (w_act) {
                float dw_v[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) dw_v[k] = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
#pragma unroll
                for (int mt = 0; mt < MTILE; ++mt) {
                    const int tk = mt * 16 + l16;
                    const int2 bv0 = *reinterpret_cast<const int2*>(&u.x.s_xq[tk][wave * 32 + hi * 8]);
                    const int2 bv1 = *reinterpret_cast<const int2*>(&u.x.s_xq[tk][wave * 32 + 16 + hi * 8]);
                    gr_i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                    dot = gr_wmma_s8(gr_i8x8_t{(int) a0.x, (int) a0.y}, gr_i8x8_t{bv0.x, bv0.y}, dot);
                    dot = gr_wmma_s8(gr_i8x8_t{(int) a1.x, (int) a1.y}, gr_i8x8_t{bv1.x, bv1.y}, dot);
                    const float dx = u.x.s_xd[tk][wave];
#pragma unroll
                    for (int k = 0; k < 8; ++k) acc[mt][k] = (dw_v[k] * dx) * (float) dot[k];
                }
            }
            __syncthreads();
            if (w_act) {
#pragma unroll
                for (int mt = 0; mt < MTILE; ++mt) {
                    const int tk = mt * 16 + l16;
                    if (tk < n_tok) {
#pragma unroll
                        for (int k = 0; k < 8; ++k) u.s_red[wave][tk][hi * 8 + k] = acc[mt][k];
                    }
                }
            }
            __syncthreads();
            for (int idx = tid; idx < n_tok * HC; idx += 512) {
                const int tk = idx / HC;
                const int rr = idx - tk * HC;
                const float sum = (u.s_red[0][tk][rr] + u.s_red[1][tk][rr]) + (u.s_red[2][tk][rr] + u.s_red[3][tk][rr]);
                down_part[kInjBase + ((size_t) ks_inj * (size_t) n_tok + (size_t) tk) * HC + rr] = sum;
            }
        }
    }

    coop_bar(1);

    // ==================== PHASE 2: Reduce K-splits + SiLU + Q8_1 + Inject Reduce (balanced across ALL 64 CTAs!) ====================
    {
        const int tot_blk = n_tok * (LR / 32);  // T * 8 blocks (128 @ T=16, 256 @ T=32)
        if (wave == 0) {
            for (int gb = cid; gb < tot_blk; gb += 64) {
                const int tk  = gb >> 3;
                const int b   = gb & 7;
                const int col = b * 32 + lane;
                const float raw = (down_part[((size_t) 0 * n_tok + tk) * LR + col] + down_part[((size_t) 1 * n_tok + tk) * LR + col]) +
                                  (down_part[((size_t) 2 * n_tok + tk) * LR + col] + down_part[((size_t) 3 * n_tok + tk) * LR + col]);
                const float x = raw / (float) HC;
                const float v = x / (1.0f + __expf(-x));
                g.a0.lo[(size_t) tk * LR + col] = v;
                float amax = fabsf(v), qsum = v;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
                const float d = q8_1_finite(q81_div(amax, 127.0f));
                const int8_t qq = q8_1_quant(v, d, amax);
                WideGrQ81Block& dst = lo_q8[(size_t) tk * (LR / 32) + b];
                dst.qs[lane] = qq;
                if (lane == 0) dst.ds = q8_1_ds(d, qsum);
            }
        } else if (g.has_inj && wave == 1 && cid < n_tok) {
            // 32 lanes sum 64 K-splits in 2 loads + warp sum -> 4 streams = 128 ops total!
            const int tk = cid;
#pragma unroll
            for (int rr = 0; rr < HC; ++rr) {
                float p = down_part[kInjBase + ((size_t) lane * (size_t) n_tok + (size_t) tk) * HC + rr] +
                          down_part[kInjBase + ((size_t) (lane + 32) * (size_t) n_tok + (size_t) tk) * HC + rr];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
                if (lane == 0) g.a0.inject_out[(size_t) tk * HC + rr] = p;
            }
        }
    }

    coop_bar(2);
    if (cid == 0 && tid == 0) {
        __hip_atomic_store(bar + 48, gen + 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }

    // ==================== PHASE 3: Up (8192 x 256) + Sigmoid Mix + Optional Q8_1 (64 CTAs x 16 waves) ====================
    {
        const int d0 = cid * 32;
        for (int idx = tid; idx < kRows * 8; idx += 512) {
            const int tk = idx >> 3;
            const int b  = idx & 7;
            if (tk < n_tok) {
                const WideGrQ81Block& xb = lo_q8[(size_t) tk * 8 + b];
                u.x.s_xd[tk][b] = __low2float(xb.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                d2[0] = make_uint2(s32[0], s32[1]); d2[1] = make_uint2(s32[2], s32[3]);
                d2[2] = make_uint2(s32[4], s32[5]); d2[3] = make_uint2(s32[6], s32[7]);
            } else {
                u.x.s_xd[tk][b] = 0.0f;
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
                d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
            }
        }
        // 16 waves = 4 streams (c = wave>>2) x 2 col-halves ((wave>>1)&1) x 2 K-halves (kh = wave&1: b=0..3 vs 4..7)!
        const int c = wave >> 2;
        const int half_col = ((wave >> 1) & 1) * 16;
        const int kh = wave & 1;
        const int row_my = c * N + d0 + half_col + l16;
        const uint8_t* w_my = g.a0.q8_up + (size_t) row_my * 8u * 34u;

        // Preload first 2 blocks before __syncthreads() to overlap weight fetch with LDS stage!
        const int b0_init = kh * 4;
        const uint8_t* blk0 = w_my + (size_t) (b0_init + 0) * 34u;
        const uint8_t* blk1 = w_my + (size_t) (b0_init + 1) * 34u;
        float dw0 = q8_half(q8_ld16(blk0));
        uint2 a0_0 = gr_ld64_u(blk0 + 2 + hi * 8), a1_0 = gr_ld64_u(blk0 + 18 + hi * 8);
        float dw1 = q8_half(q8_ld16(blk1));
        uint2 a0_1 = gr_ld64_u(blk1 + 2 + hi * 8), a1_1 = gr_ld64_u(blk1 + 18 + hi * 8);
        __syncthreads();

        float acc[MTILE][8];
#pragma unroll
        for (int mt = 0; mt < MTILE; ++mt)
#pragma unroll
            for (int k = 0; k < 8; ++k) acc[mt][k] = 0.0f;

        auto do_blk = [&](int b_idx, float dw_my, uint2 a0, uint2 a1) {
            float dw_v[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) dw_v[k] = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                const int tk = mt * 16 + l16;
                const int2 bv0 = *reinterpret_cast<const int2*>(&u.x.s_xq[tk][b_idx * 32 + hi * 8]);
                const int2 bv1 = *reinterpret_cast<const int2*>(&u.x.s_xq[tk][b_idx * 32 + 16 + hi * 8]);
                gr_i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = gr_wmma_s8(gr_i8x8_t{(int) a0.x, (int) a0.y}, gr_i8x8_t{bv0.x, bv0.y}, dot);
                dot = gr_wmma_s8(gr_i8x8_t{(int) a1.x, (int) a1.y}, gr_i8x8_t{bv1.x, bv1.y}, dot);
                const float dx = u.x.s_xd[tk][b_idx];
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[mt][k] = fmaf(dw_v[k] * dx, (float) dot[k], acc[mt][k]);
            }
        };

        // Issue loads for blocks 2 & 3 while executing WMMAs for blocks 0 & 1!
        const uint8_t* blk2 = w_my + (size_t) (b0_init + 2) * 34u;
        const uint8_t* blk3 = w_my + (size_t) (b0_init + 3) * 34u;
        float dw2 = q8_half(q8_ld16(blk2));
        uint2 a0_2 = gr_ld64_u(blk2 + 2 + hi * 8), a1_2 = gr_ld64_u(blk2 + 18 + hi * 8);
        float dw3 = q8_half(q8_ld16(blk3));
        uint2 a0_3 = gr_ld64_u(blk3 + 2 + hi * 8), a1_3 = gr_ld64_u(blk3 + 18 + hi * 8);

        do_blk(b0_init + 0, dw0, a0_0, a1_0);
        do_blk(b0_init + 1, dw1, a0_1, a1_1);
        do_blk(b0_init + 2, dw2, a0_2, a1_2);
        do_blk(b0_init + 3, dw3, a0_3, a1_3);

        __syncthreads();
        // Combine K-halves kh=0 and kh=1 in-place via u.gout (zero extra LDS!)
        if (kh == 0) {
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                const int tk = mt * 16 + l16;
                if (tk < n_tok) {
#pragma unroll
                    for (int k = 0; k < 8; ++k) u.gout[tk][c][half_col + hi * 8 + k] = acc[mt][k];
                }
            }
        }
        __syncthreads();
        if (kh == 1) {
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                const int tk = mt * 16 + l16;
                if (tk < n_tok) {
                    const float* rbase = (g.a0.apply ? g.a0.R_out : g.a0.R) + (size_t) tk * D + c * N + d0 + half_col + hi * 8;
                    const float* wnbase = g.a0.w_norm + c * N + d0 + half_col + hi * 8;
                    const float inv_rs = g.a0.rs[(size_t) tk * HC + c];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float tot_up = u.gout[tk][c][half_col + hi * 8 + k] + acc[mt][k];
                        u.gout[tk][c][half_col + hi * 8 + k] = (rbase[k] * inv_rs * wnbase[k]) * sigmoidf_(tot_up);
                    }
                }
            }
        }
        __syncthreads();
        for (int tk = wave; tk < n_tok; tk += 16) {
            float sum = 0.0f;
#pragma unroll
            for (int sc = 0; sc < HC; ++sc) sum += u.gout[tk][sc][lane];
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
                GrQ81* y = reinterpret_cast<GrQ81*>(g.a0.q8_mixed) + (size_t) tk * NB_N + cid;
                y->qs[lane] = qq;
                if (lane == 0) y->ds = q8_1_ds(d, qsum);
            }
        }
    }
#else
    (void) g; (void) xn_f32; (void) xn_q8; (void) down_part; (void) lo_q8; (void) bar; (void) n_tok;
#endif
}

// ---- Phase 3: 0-ULP Exact 64-CTA Cooperative Hyper-Connections (HC0/HC1, T=1..32, PRIV=0) ----
// Replaces 3-kernel (T<=16) / 6-kernel (T=17..32) launch sequence with ONE 64-CTA x 512t cooperative kernel:
//   - Zero 8-CTA wave tail (64 CTAs on 64 CUs instead of 136 CTAs!)
//   - 2.1x less R/w_norm reads in Phase 0 (8 row-groups x 32 rows instead of 17 x 16)
//   - Single-pass w_down & w_up reads for T=17..32 (MTILE=2 -> 2x less weight traffic!)
//   - Exact 0-ULP bit-for-bit identical FP32 arithmetic to gr_down_q8_r97 / gr_mid_q8_r97 / gr_up_q8_r97!
template <int K0, int P, int kRows, int KTILE>
__device__ __forceinline__ void gr_r97_fma4_lds_mt(float* __restrict__ acc, float4 w,
                                                   const float (&xs)[kRows][KTILE], int t0, int v_tile) {
    auto one = [&](int k, float& a) {
        const float4 x = *reinterpret_cast<const float4*>(&xs[t0 + k][v_tile]);
        a = fmaf(w.x, x.x, a); a = fmaf(w.y, x.y, a);
        a = fmaf(w.z, x.z, a); a = fmaf(w.w, x.w, a);
    };
    if constexpr (K0 + 0 < P) one(K0 + 0, acc[K0 + 0]);
    if constexpr (K0 + 1 < P) one(K0 + 1, acc[K0 + 1]);
    if constexpr (K0 + 2 < P) one(K0 + 2, acc[K0 + 2]);
    if constexpr (K0 + 3 < P) one(K0 + 3, acc[K0 + 3]);
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (K0 + 0 < P) asm volatile("" : "+v"(acc[K0 + 0]));
    if constexpr (K0 + 1 < P) asm volatile("" : "+v"(acc[K0 + 1]));
    if constexpr (K0 + 2 < P) asm volatile("" : "+v"(acc[K0 + 2]));
    if constexpr (K0 + 3 < P) asm volatile("" : "+v"(acc[K0 + 3]));
#endif
}

template <int K0, int P, int kRows>
__device__ __forceinline__ void gr_r97_up_fma4_mt(float* __restrict__ acc, const float4* __restrict__ w,
                                                  const float (&lo)[kRows][LR], int t0, int lane) {
    auto one = [&](int k, float& a) {
#pragma unroll
        for (int s = 0; s < Q8_UPS; ++s) {
            const int v = 4 * lane + 128 * s;
            if (v < LR) {
                const float4 x = *reinterpret_cast<const float4*>(&lo[t0 + k][v]);
                a = fmaf(w[s].x, x.x, a); a = fmaf(w[s].y, x.y, a);
                a = fmaf(w[s].z, x.z, a); a = fmaf(w[s].w, x.w, a);
            }
        }
    };
    if constexpr (K0 + 0 < P) one(K0 + 0, acc[K0 + 0]);
    if constexpr (K0 + 1 < P) one(K0 + 1, acc[K0 + 1]);
    if constexpr (K0 + 2 < P) one(K0 + 2, acc[K0 + 2]);
    if constexpr (K0 + 3 < P) one(K0 + 3, acc[K0 + 3]);
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (K0 + 0 < P) asm volatile("" : "+v"(acc[K0 + 0]));
    if constexpr (K0 + 1 < P) asm volatile("" : "+v"(acc[K0 + 1]));
    if constexpr (K0 + 2 < P) asm volatile("" : "+v"(acc[K0 + 2]));
    if constexpr (K0 + 3 < P) asm volatile("" : "+v"(acc[K0 + 3]));
#endif
}

__device__ __forceinline__ float gr_exact_mul_add(float sum, float x, float s) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
    return sum + (x * s);
}

template <int P, int MTILE>
__global__ void __launch_bounds__(512, 1) fused_gr_coop_exact_r97_kernel(
    GrContigR97 g, float* __restrict__ part, float* __restrict__ ssg_w,
    uint32_t* __restrict__ bar, int n_tok) {
    constexpr int kRows = P * MTILE;
    constexpr int KTILE = 256;
    constexpr int NTILES = Q8_KC / KTILE;  // 4
    constexpr int U_THREADS = 512;
    constexpr int U_WARPS = 16;
    constexpr int U_COLS = 32;
    constexpr int RPW_U = HC * U_COLS / U_WARPS;  // 8

    __shared__ uint32_t s_gen;
    __shared__ union {
        __align__(16) float xs[kRows][KTILE];       // 4..32 KB
        float rs_mid[HC];                           // 16 B
        struct {
            __align__(16) float lo[kRows][LR];      // 4..32 KB
            float gout[kRows][HC][U_COLS];          // 2..16 KB
            float rsS[kRows][HC];                   // 64..512 B
        } up;
    } u;

    const int cid  = (int) blockIdx.x;   // 0..63
    const int tid  = (int) threadIdx.x;  // 0..511
    const int warp = tid >> 5;           // 0..15
    const int lane = tid & 31;           // 0..31
    const int sub  = lane & 7;
    const int bl   = lane >> 3;
    const int tk_loc = tsum_token<P>(lane);
    const bool owner_loc = (lane == tsum_lane<P>(tk_loc)) && (tk_loc < P);
    const bool apply = g.a0.apply;

    if (tid == 0) s_gen = __hip_atomic_load(bar + 48, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT);
    __syncthreads();
    const uint32_t gen = s_gen;
    const uint32_t target = (gen + 1u) * 64u;

    auto coop_bar = [&](int slot) {
        __syncthreads();
        if (tid == 0) {
            __hip_atomic_fetch_add(bar + slot * 16, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            while ((int32_t)(__hip_atomic_load(bar + slot * 16, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) - target) < 0) {
                __builtin_amdgcn_s_sleep(0);
            }
        }
        __syncthreads();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
    };

    // ==================== PHASE 0: Exact Down + Inject + SSP (64 CTAs = 8 rg x 8 kc) ====================
    {
        const int kc = cid & 7;          // 0..7
        const int rg = cid >> 3;         // 0..7 (32 rows/CTA: row0 = rg*32+warp, row1 = row0+16)
        const int c  = kc / Q8_CPS;      // 0..3
        const int row0 = rg * 32 + warp;
        const int row1 = row0 + 16;
        const uint8_t* row_base0 = g.a0.q8_down + (size_t) row0 * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B;
        const uint8_t* row_base1 = g.a0.q8_down + (size_t) row1 * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B;
        const bool do_inj = (rg == 0) && g.has_inj && (warp < HC);
        const bool inj_bf16 = do_inj && (g.a0.q8_inject == nullptr);
        const uint8_t* row_inj = (do_inj && !inj_bf16)
            ? (g.a0.q8_inject + (size_t) warp * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B) : nullptr;

        if (n_tok < kRows) {
            for (int idx = tid; idx < kRows * (KTILE / 4); idx += U_THREADS) {
                const int k = idx / (KTILE / 4);
                if (k >= n_tok) {
                    const int i4 = idx - k * (KTILE / 4);
                    *reinterpret_cast<float4*>(&u.xs[k][4 * i4]) = make_float4(0.f, 0.f, 0.f, 0.f);
                }
            }
        }

        float acc0[MTILE][P], acc1[MTILE][P], acc_inj[MTILE][P];
#pragma unroll
        for (int mt = 0; mt < MTILE; ++mt)
#pragma unroll
            for (int k = 0; k < P; ++k) {
                acc0[mt][k] = 0.0f;
                acc1[mt][k] = 0.0f;
                acc_inj[mt][k] = 0.0f;
            }

#pragma unroll 1
        for (int ti = 0; ti < NTILES; ++ti) {
            const int base_off = ti * KTILE;
            const int col0 = kc * Q8_KC + base_off;
            for (int idx = tid; idx < n_tok * (KTILE / 4); idx += U_THREADS) {
                const int k = idx / (KTILE / 4);
                const int i4 = idx - k * (KTILE / 4);
                const int col = col0 + 4 * i4;
                const float4 gn = *reinterpret_cast<const float4*>(g.a0.w_norm + col);
                float4 r = *reinterpret_cast<const float4*>(g.a0.R + (size_t) k * D + col);
                if (apply) {
                    const float gw = 2.0f * sigmoidf_(g.a0.inj_prev[(size_t) k * HC + c] / (float) HC);
                    const float4 b = *reinterpret_cast<const float4*>(g.a0.bo_prev + (size_t) k * N + (col - c * N));
                    r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                    r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
                }
                *reinterpret_cast<float4*>(&u.xs[k][4 * i4]) = make_float4(r.x * gn.x, r.y * gn.y, r.z * gn.z, r.w * gn.w);
            }
            __syncthreads();

#pragma unroll 1
            for (int s = 0; s < 2; ++s) {
                const int s_glob = ti * 2 + s;
                const int v_tile = 32 * (4 * s + bl) + 4 * sub;

                const uint8_t* blk0 = row_base0 + (4 * s_glob + bl) * Q8B;
                const float4 w0 = q8_four(gr_r97_ld32_u(blk0 + 2 + 4 * sub), q8_half(q8_ld16(blk0)));
#pragma unroll
                for (int mt = 0; mt < MTILE; ++mt) {
                    gr_r97_fma4_lds_mt<0,  P, kRows, KTILE>(acc0[mt], w0, u.xs, mt * P, v_tile);
                    gr_r97_fma4_lds_mt<4,  P, kRows, KTILE>(acc0[mt], w0, u.xs, mt * P, v_tile);
                    gr_r97_fma4_lds_mt<8,  P, kRows, KTILE>(acc0[mt], w0, u.xs, mt * P, v_tile);
                    gr_r97_fma4_lds_mt<12, P, kRows, KTILE>(acc0[mt], w0, u.xs, mt * P, v_tile);
                }

                const uint8_t* blk1 = row_base1 + (4 * s_glob + bl) * Q8B;
                const float4 w1 = q8_four(gr_r97_ld32_u(blk1 + 2 + 4 * sub), q8_half(q8_ld16(blk1)));
#pragma unroll
                for (int mt = 0; mt < MTILE; ++mt) {
                    gr_r97_fma4_lds_mt<0,  P, kRows, KTILE>(acc1[mt], w1, u.xs, mt * P, v_tile);
                    gr_r97_fma4_lds_mt<4,  P, kRows, KTILE>(acc1[mt], w1, u.xs, mt * P, v_tile);
                    gr_r97_fma4_lds_mt<8,  P, kRows, KTILE>(acc1[mt], w1, u.xs, mt * P, v_tile);
                    gr_r97_fma4_lds_mt<12, P, kRows, KTILE>(acc1[mt], w1, u.xs, mt * P, v_tile);
                }

                if (do_inj) {
                    float4 wi;
                    if (inj_bf16) {
                        const uint2 b = *reinterpret_cast<const uint2*>(
                            g.a0.w_inject + (size_t) warp * D + (size_t) kc * Q8_KC + base_off + v_tile);
                        wi = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                         __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
                    } else {
                        const uint8_t* blki = row_inj + (4 * s_glob + bl) * Q8B;
                        wi = q8_four(gr_r97_ld32_u(blki + 2 + 4 * sub), q8_half(q8_ld16(blki)));
                    }
#pragma unroll
                    for (int mt = 0; mt < MTILE; ++mt) {
                        gr_r97_fma4_lds_mt<0,  P, kRows, KTILE>(acc_inj[mt], wi, u.xs, mt * P, v_tile);
                        gr_r97_fma4_lds_mt<4,  P, kRows, KTILE>(acc_inj[mt], wi, u.xs, mt * P, v_tile);
                        gr_r97_fma4_lds_mt<8,  P, kRows, KTILE>(acc_inj[mt], wi, u.xs, mt * P, v_tile);
                        gr_r97_fma4_lds_mt<12, P, kRows, KTILE>(acc_inj[mt], wi, u.xs, mt * P, v_tile);
                    }
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int mt = 0; mt < MTILE; ++mt) {
            const int tk_g = mt * P + tk_loc;
            const float v0 = tsum<P>(acc0[mt], lane);
            const float v1 = tsum<P>(acc1[mt], lane);
            if (owner_loc && tk_g < n_tok) {
                part[((size_t) tk_g * Q8_NKC + kc) * PR + row0] = v0;
                part[((size_t) tk_g * Q8_NKC + kc) * PR + row1] = v1;
            }
            if (do_inj) {
                const float vi = tsum<P>(acc_inj[mt], lane);
                if (owner_loc && tk_g < n_tok) {
                    part[((size_t) tk_g * Q8_NKC + kc) * PR + (LR + warp)] = vi;
                }
            }
        }

        // Exact 8-warp SSP matching gr_down_q8_r97_kernel (tid < 256, 1 float4 per thread per token!)
        if (rg == 0 && tid < 256) {
            const int col = kc * Q8_KC + 4 * tid;
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                float ssp_self[P];
#pragma unroll
                for (int k = 0; k < P; ++k) ssp_self[k] = 0.0f;
#pragma unroll
                for (int k = 0; k < P; ++k) {
                    const int tk_g = mt * P + k;
                    if (tk_g < n_tok) {
                        float4 r = *reinterpret_cast<const float4*>(g.a0.R + (size_t) tk_g * D + col);
                        if (apply) {
                            const float gw = 2.0f * sigmoidf_(g.a0.inj_prev[(size_t) tk_g * HC + c] / (float) HC);
                            const float4 b = *reinterpret_cast<const float4*>(g.a0.bo_prev + (size_t) tk_g * N + (col - c * N));
                            r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                            r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
                        }
                        ssp_self[k] += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
                    }
                }
                const float v = tsum<P>(ssp_self, lane);
                const int tk_g = mt * P + tk_loc;
                if (owner_loc && tk_g < n_tok) {
                    ssg_w[((size_t) tk_g * Q8_NKC + kc) * WARPS + warp] = v;
                }
            }
        }
    }

    coop_bar(0);
    if (cid == 0 && tid == 0) {
        __hip_atomic_store(bar + 48, gen + 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }

    // ==================== PHASE 1: Exact Mid (CTAs 0..n_tok-1) ====================
    if (cid < n_tok) {
        const int k = cid;
        if (tid < HC) {
            float ss = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) {
                const size_t base = ((size_t) k * Q8_NKC + (size_t) tid * Q8_CPS + j) * WARPS;
                float s = 0.0f;
#pragma unroll
                for (int w = 0; w < WARPS; ++w) s += ssg_w[base + w];
                ss += s;
            }
            const float r = rsqrtf(ss / (float) N + g.a0.eps);
            u.rs_mid[tid] = r;
            g.a0.rs[(size_t) k * HC + tid] = r;
        }
        __syncthreads();
        if (tid < PR) {
            const int r = tid;
            if (r < LR || g.has_inj) {
                float sum = 0.0f;
#pragma unroll
                for (int c = 0; c < HC; ++c) {
                    float p = 0.0f;
#pragma unroll
                    for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
                    sum = fmaf(u.rs_mid[c], p, sum);
                }
                if (r < LR) {
                    const float x = sum / (float) HC;
                    g.a0.lo[(size_t) k * LR + r] = x / (1.0f + __expf(-x));
                } else {
                    g.a0.inject_out[(size_t) k * HC + (r - LR)] = sum;
                }
            }
        }
    }

    coop_bar(1);

    // ==================== PHASE 2: Exact Up + Apply + Mixed + Q8_1 (64 CTAs x 512t) ====================
    {
        const int d0 = cid * U_COLS;
        for (int i = tid; i < n_tok * HC; i += U_THREADS) {
            const int k = i / HC, c = i - k * HC;
            u.up.rsS[k][c] = g.a0.rs[(size_t) k * HC + c];
        }
        for (int i = tid; i < n_tok * LR; i += U_THREADS) {
            const int k = i / LR, r = i - k * LR;
            u.up.lo[k][r] = g.a0.lo[(size_t) k * LR + r];
        }
        if (n_tok < kRows) {
            for (int i = tid; i < kRows * LR; i += U_THREADS) {
                const int k = i / LR;
                if (k >= n_tok) u.up.lo[k][i - k * LR] = 0.0f;
            }
        }
        __syncthreads();

#pragma unroll 1
        for (int qq = 0; qq < RPW_U; ++qq) {
            const int r = warp + qq * U_WARPS;
            const int c = r / U_COLS, dd = r - c * U_COLS, idx = c * N + d0 + dd;
            const uint8_t* row = g.a0.q8_up + (size_t) idx * (LR / 32) * Q8B;
            float4 w[Q8_UPS];
#pragma unroll
            for (int s = 0; s < Q8_UPS; ++s) {
                const int v = 4 * lane + 128 * s;
                if (v < LR) {
                    const uint8_t* blk = row + (v >> 5) * Q8B;
                    const uint32_t q = gr_r97_ld32_u(blk + 2 + (v & 31));
                    w[s] = q8_four(q, q8_half(q8_ld16(blk)));
                } else {
                    w[s] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                }
            }
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                float acc[P];
#pragma unroll
                for (int k = 0; k < P; ++k) acc[k] = 0.0f;
                gr_r97_up_fma4_mt<0,  P, kRows>(acc, w, u.up.lo, mt * P, lane);
                gr_r97_up_fma4_mt<4,  P, kRows>(acc, w, u.up.lo, mt * P, lane);
                gr_r97_up_fma4_mt<8,  P, kRows>(acc, w, u.up.lo, mt * P, lane);
                gr_r97_up_fma4_mt<12, P, kRows>(acc, w, u.up.lo, mt * P, lane);
                const float mine = tsum<P>(acc, lane);
                const int tk_g = mt * P + tk_loc;
                if (owner_loc && tk_g < n_tok) {
                    u.up.gout[tk_g][c][dd] = mine;
                }
            }
        }
        __syncthreads();

#pragma unroll
        for (int mt = 0; mt < MTILE; ++mt) {
            const int tk_g = mt * 16 + warp;
            if (tk_g < n_tok) {
                const float bo = apply ? g.a0.bo_prev[(size_t) tk_g * N + d0 + lane] : 0.0f;
                float sum = 0.0f;
#pragma unroll
                for (int c = 0; c < HC; ++c) {
                    const int idx = c * N + d0 + lane;
                    float rv = g.a0.R[(size_t) tk_g * D + idx];
                    if (apply) {
                        const float ip = g.a0.inj_prev[(size_t) tk_g * HC + c];
                        rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                        g.a0.R_out[(size_t) tk_g * D + idx] = rv;
                    }
                    const float x = rv * g.a0.w_norm[idx] * u.up.rsS[tk_g][c];
                    sum = gr_exact_mul_add(sum, x, sigmoidf_(u.up.gout[tk_g][c][lane]));
                }
                const float xi = sum / (float) HC;
                g.a0.mixed[(size_t) tk_g * N + d0 + lane] = xi;
                if (g.want_q8) {
                    float amax = fabsf(xi), qsum = xi;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
                    const float d = q8_1_finite(q81_div(amax, 127.0f));
                    const int8_t q = q8_1_quant(xi, d, amax);
                    GrQ81* y = reinterpret_cast<GrQ81*>(g.a0.q8_mixed) + (size_t) tk_g * (N / 32) + cid;
                    y->qs[lane] = q;
                    if (lane == 0) y->ds = q8_1_ds(d, qsum);
                }
            }
        }
    }
}

static bool fused_gr_q8_r97_coop_exact(const FusedGrArgs* a, int n_tok, void* stream,
                                       unsigned long long* stamp_buf, int stamp_i0, bool* out_q8) {
    if constexpr (!(N == 2048 && HC == 4 && LR == 256)) {
        (void) a; (void) n_tok; (void) stream; (void) stamp_buf; (void) stamp_i0; (void) out_q8;
        return false;
    }
    if (!strata::core::r9700_q4_exact() && !strata::core::kqp_r9700_active()) return false;
    static const bool on = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_HC_COOP_EXACT", true);
    if (!on) return false;
    if (n_tok < 1 || n_tok > 32 || a == nullptr) return false;
    if (a[0].q8_down == nullptr || a[0].q8_up == nullptr || a[0].lo == nullptr) return false;
    const bool apply = a[0].apply;
    const bool has_inj = (a[0].q8_inject != nullptr || a[0].w_inject != nullptr) && a[0].inject_out != nullptr;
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
    if (g_wide_gr_scr[dev].u_buf == nullptr || g_wide_gr_scr[dev].bar_exact == nullptr) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone)
            wide_gr_ensure_scratch(dev);
    }
    WideGrScratch& scr = g_wide_gr_scr[dev];
    if (scr.u_buf == nullptr || scr.bar_exact == nullptr) return false;
    float* part  = scr.u_buf;
    float* ssg_w = scr.u_buf + (size_t) 32 * Q8_NKC * PR;
    GrContigR97 g{a[0], has_inj, want_q8};

    if (n_tok <= 4) {
        fused_gr_coop_exact_r97_kernel<4, 1><<<64u, 512u, 0, st>>>(g, part, ssg_w, scr.bar_exact, n_tok);
    } else if (n_tok <= 8) {
        fused_gr_coop_exact_r97_kernel<8, 1><<<64u, 512u, 0, st>>>(g, part, ssg_w, scr.bar_exact, n_tok);
    } else if (n_tok <= 16) {
        fused_gr_coop_exact_r97_kernel<16, 1><<<64u, 512u, 0, st>>>(g, part, ssg_w, scr.bar_exact, n_tok);
    } else {
        fused_gr_coop_exact_r97_kernel<16, 2><<<64u, 512u, 0, st>>>(g, part, ssg_w, scr.bar_exact, n_tok);
    }
    if (stamp_buf) {
        gpu_stamp(stamp_buf, stamp_i0, (void*) st);
        gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
    }
    if (out_q8) *out_q8 = want_q8;
    return cudaGetLastError() == cudaSuccess;
}

static bool fused_gr_q8_r97_coop(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream,
                                 unsigned long long* stamp_buf, int stamp_i0, bool* out_q8) {
    if constexpr (!(N == 2048 && HC == 4 && LR == 256)) {
        (void) a; (void) n_tok; (void) xn_scratch; (void) stream; (void) stamp_buf; (void) stamp_i0; (void) out_q8;
        return false;
    }
    static const bool on = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_HC_COOP", true);
    if (!on) return false;
    if (n_tok < 1 || n_tok > 32 || a == nullptr || xn_scratch == nullptr) return false;
    if (a[0].q8_down == nullptr || a[0].q8_up == nullptr || a[0].lo == nullptr) return false;
    const bool apply = a[0].apply;
    const bool has_inj = (a[0].q8_inject != nullptr || a[0].w_inject != nullptr) && a[0].inject_out != nullptr;
    if (has_inj && a[0].q8_inject == nullptr) return false;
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
    if (scr.xn_q8 == nullptr || scr.lo_q8 == nullptr || scr.down_part == nullptr || scr.bar == nullptr) return false;
    auto* xn_q8 = reinterpret_cast<WideGrQ81Block*>(scr.xn_q8);
    auto* lo_q8 = reinterpret_cast<WideGrQ81Block*>(scr.lo_q8);
    GrContigR97 g{a[0], has_inj, want_q8};

    if (n_tok <= 16) {
        fused_gr_coop_r97_kernel<1><<<64u, 512u, 0, st>>>(g, xn_scratch, xn_q8, scr.down_part, lo_q8, scr.bar, n_tok);
    } else {
        fused_gr_coop_r97_kernel<2><<<64u, 512u, 0, st>>>(g, xn_scratch, xn_q8, scr.down_part, lo_q8, scr.bar, n_tok);
    }
    if (stamp_buf) {
        gpu_stamp(stamp_buf, stamp_i0, (void*) st);
        gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
    }
    if (out_q8) *out_q8 = want_q8;
    return cudaGetLastError() == cudaSuccess;
}


#endif
