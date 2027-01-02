// gr: gr_wide_exact_kernels.cuh - GrWideExactArgs and the exact kernels

#pragma once

#if !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
// ---- CUDA sm_80+ 0-ULP Wide Exact Q8_0 Hyper-Connections (T = 9..128) ----
// Matches stock T<=8 CUDA (gr_down_q8_fast_kernel + gr_up_q8_tc_kernel) to 0.000000 ULP
// (exact FP32 down in Q8_SPB=128-float slices + exact float lo_d mid + INT8 TC up with s_w
// loaded ONCE from HBM and reused across all T tokens, zero extra VRAM via xn_scratch).
struct GrWideExactArgs {
    const float* R;
    float* R_out;
    const float* bo_prev;
    const float* inj_prev;
    const float* w_norm;
    const uint8_t* q8_down;
    const uint8_t* q8_up;
    const uint8_t* q8_inject;
    const uint16_t* w_inject;
    float* lo;
    float* rs;
    float* inject_out;
    float* mixed;
    uint8_t* q8_mixed;
    float eps;
    int n_tok;
    bool apply;
    bool has_inj;
    bool want_q8;
};

// Pre-pass: compute xn = (R + bo_prev * gw) * w_norm and exact ssg ONCE (1.0x R/bo_prev HBM read!).
__global__ void __launch_bounds__(THREADS) gr_wide_exact_norm_kernel(
    GrWideExactArgs args, float* __restrict__ xn, float* __restrict__ ssg) {
#if STRATA_GR_Q8_TC_SM80
    __shared__ float red[WARPS];
    const int t = (int) threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int kc = (int) blockIdx.x;
    const int tk = (int) blockIdx.y;
    if (tk >= args.n_tok) return;
    const int c = kc / Q8_CPS;
    const float gw = args.apply ? (2.0f * sigmoidf_(args.inj_prev[(size_t) tk * HC + c] / (float) HC)) : 0.0f;

    float ssp = 0.0f;
    for (int i = t; i < Q8_KC / 4; i += THREADS) {
        const int col = kc * Q8_KC + 4 * i;
        float4 r = *reinterpret_cast<const float4*>(args.R + (size_t) tk * D + col);
        if (args.apply) {
            const float4 b = *reinterpret_cast<const float4*>(args.bo_prev + (size_t) tk * N + (col - c * N));
            r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
            r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
        }
#if STRATA_GR_FAST_SSP_LOCKED
        ssp += gr_ssp4_locked(r);
#else
        ssp += gr_ssp4_released(r);
#endif
        const float4 gn = __ldg(reinterpret_cast<const float4*>(args.w_norm + col));
        *reinterpret_cast<float4*>(xn + (size_t) tk * D + col) = make_float4(r.x * gn.x, r.y * gn.y, r.z * gn.z, r.w * gn.w);
    }
    const float v = warp_sum(ssp);
    if (lane == 0) red[warp] = v;
    __syncthreads();
    if (t == 0) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < WARPS; ++w) s += red[w];
        ssg[(size_t) tk * Q8_NKC + kc] = s;
    }
#else
    (void) args; (void) xn; (void) ssg;
#endif
}

// Zero-SMEM, zero-barrier, zero-spill NT=32 exact FP32 Q8_0 down kernel reading precomputed L2-resident xn!
__global__ void __launch_bounds__(THREADS, 4) gr_wide_exact_down_xn_kernel(
    GrWideExactArgs args, const float* __restrict__ xn, float* __restrict__ part) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int NT = 32;
    constexpr int RG_ = LR / WARPS;
    const int t = (int) threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int rg = (int) blockIdx.x;
    const int kc = (int) blockIdx.y;
    const int t_base = (int) blockIdx.z * NT;
    const int nt = (args.n_tok - t_base < NT) ? (args.n_tok - t_base) : NT;
    if (nt <= 0) return;

    const bool inj = (rg == RG_);
    if (inj && ((args.q8_inject == nullptr && args.w_inject == nullptr) || warp >= HC)) return;
    const bool inj_bf16 = inj && args.q8_inject == nullptr;
    const int row0 = inj ? warp : (rg * WARPS + warp);
    const uint8_t* wb = inj ? args.q8_inject : args.q8_down;

    float acc[NT];
#pragma unroll
    for (int k = 0; k < NT; ++k) acc[k] = 0.0f;

    const int sub = lane & 7;
    const int bl = lane >> 3;
    const uint8_t* w_row = (!inj_bf16)
        ? (wb + (size_t) row0 * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B)
        : nullptr;

#pragma unroll
    for (int s = 0; s < Q8_SPB; ++s) {
        const int v = 32 * (4 * s + bl) + 4 * sub;
        float4 w;
        if (inj_bf16) {
            const uint2 b = *reinterpret_cast<const uint2*>(args.w_inject + (size_t) row0 * D + (size_t) kc * Q8_KC + v);
            w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                            __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
        } else {
            const uint8_t* blk = w_row + (4 * s + bl) * Q8B;
            const float dq = q8_half(q8_ld16(blk));
            const uint32_t qv = q8_ld16(blk + 2 + 4 * sub) | (q8_ld16(blk + 4 + 4 * sub) << 16);
            w = q8_four(qv, dq);
        }
        const float* x_col = xn + (size_t) kc * Q8_KC + v;
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            if (k < nt) {
                const float4 x = __ldg(reinterpret_cast<const float4*>(x_col + (size_t) (t_base + k) * D));
                acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
            }
        }
    }

    const int tk = tsum_token<NT>(lane);
    const float val = tsum<NT>(acc, lane);
    if (tk < nt) {
        const int prow = inj ? (LR + warp) : row0;
        part[((size_t) (t_base + tk) * Q8_NKC + kc) * PR + prow] = val;
    }
#else
    (void) args; (void) xn; (void) part;
#endif
}

__global__ void __launch_bounds__(THREADS, 4) gr_wide_exact_down_kernel(
    GrWideExactArgs args, float* __restrict__ part, float* __restrict__ ssg) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int NT = 16;
    constexpr int RPW = ((LR % (WARPS * 2)) == 0) ? 2 : 1;
    constexpr int RG_ = LR / (WARPS * RPW);
    union ShDown {
        float xs[NT][128];
        float red[WARPS][NT];
    };
    __shared__ __align__(16) ShDown sh;

    const int t = (int) threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int rg = (int) blockIdx.x;
    const int kc = (int) blockIdx.y;
    const int c = kc / Q8_CPS;
    const int t_base = (int) blockIdx.z * NT;
    const int nt = (args.n_tok - t_base < NT) ? (args.n_tok - t_base) : NT;
    if (nt <= 0) return;

    const bool inj = (rg == RG_);
    if (inj && args.q8_inject == nullptr && args.w_inject == nullptr) return;
    const bool inj_bf16 = inj && args.q8_inject == nullptr;
    const int nrows = inj ? ((warp < HC) ? 1 : 0) : RPW;
    const int row0 = inj ? warp : (rg * WARPS + warp) * RPW;
    const uint8_t* wb = inj ? args.q8_inject : args.q8_down;

    // 1. Exact sum-of-squares on rg == 0 (bitwise identical to gr_down_q8_fast_kernel).
    if (rg == 0) {
        for (int k = 0; k < nt; ++k) {
            const int tk_g = t_base + k;
            float ssp_k = 0.0f;
            for (int i = t; i < Q8_KC / 4; i += THREADS) {
                const int col = kc * Q8_KC + 4 * i;
                float4 r = *reinterpret_cast<const float4*>(args.R + (size_t) tk_g * D + col);
                if (args.apply) {
                    const float4 b = *reinterpret_cast<const float4*>(args.bo_prev + (size_t) tk_g * N + (col - c * N));
                    const float gw = 2.0f * sigmoidf_(args.inj_prev[(size_t) tk_g * HC + c] / (float) HC);
                    r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                    r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
                }
#if STRATA_GR_FAST_SSP_LOCKED
                ssp_k += gr_ssp4_locked(r);
#else
                ssp_k += gr_ssp4_released(r);
#endif
            }
            const float v = warp_sum(ssp_k);
            if (lane == 0) sh.red[warp][k] = v;
        }
        __syncthreads();
        if (t < nt) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) s += sh.red[w][t];
            ssg[(size_t) (t_base + t) * Q8_NKC + kc] = s;
        }
        __syncthreads();
    }

    // Compile-time NT=16 accumulators so NVCC keeps 100% of acc in registers (zero local-memory spills!).
    float acc[RPW][NT];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
#pragma unroll
        for (int k = 0; k < NT; ++k) acc[r][k] = 0.0f;
    }

    const int sub = lane & 7;
    const int bl = lane >> 3;
    const int v_local = 32 * bl + 4 * sub;
    const int col_f4 = t & 31;
    const int k_start = t >> 5;

#pragma unroll
    for (int s = 0; s < Q8_SPB; ++s) {
        const int col_base = kc * Q8_KC + s * 128;
        const float4 gn = __ldg(reinterpret_cast<const float4*>(args.w_norm + col_base + 4 * col_f4));
#pragma unroll
        for (int k = k_start; k < NT; k += WARPS) {
            if (k < nt) {
                const int tk_g = t_base + k;
                float4 r = *reinterpret_cast<const float4*>(args.R + (size_t) tk_g * D + col_base + 4 * col_f4);
                if (args.apply) {
                    const float4 b = *reinterpret_cast<const float4*>(args.bo_prev + (size_t) tk_g * N + (col_base + 4 * col_f4 - c * N));
                    const float gw = 2.0f * sigmoidf_(args.inj_prev[(size_t) tk_g * HC + c] / (float) HC);
                    r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
                    r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
                }
                *reinterpret_cast<float4*>(&sh.xs[k][4 * col_f4]) = make_float4(r.x * gn.x, r.y * gn.y, r.z * gn.z, r.w * gn.w);
            } else {
                *reinterpret_cast<float4*>(&sh.xs[k][4 * col_f4]) = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
        }
        __syncthreads();

#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            if (r < nrows) {
                float4 w;
                if (inj_bf16) {
                    const uint2 b = *reinterpret_cast<const uint2*>(args.w_inject + (size_t) (row0 + r) * D + (size_t) col_base + v_local);
                    w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                    __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
                } else {
                    const uint8_t* blk = wb + (size_t) (row0 + r) * (D / 32) * Q8B + ((size_t) kc * (Q8_KC / 32) + 4 * s + bl) * Q8B;
                    const float dq = q8_half(q8_ld16(blk));
                    const uint32_t qv = q8_ld16(blk + 2 + 4 * sub) | (q8_ld16(blk + 4 + 4 * sub) << 16);
                    w = q8_four(qv, dq);
                }
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    const float4 x = *reinterpret_cast<const float4*>(&sh.xs[k][v_local]);
                    acc[r][k] = fmaf(w.x, x.x, acc[r][k]); acc[r][k] = fmaf(w.y, x.y, acc[r][k]);
                    acc[r][k] = fmaf(w.z, x.z, acc[r][k]); acc[r][k] = fmaf(w.w, x.w, acc[r][k]);
                }
            }
        }
        __syncthreads();
    }

    const int tk = tsum_token<NT>(lane);
    const bool owner = (lane == tsum_lane<NT>(tk)) && (tk < nt);
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        if (r < nrows) {
            const float v = tsum<NT>(acc[r], lane);
            if (owner) {
                const int prow = inj ? (LR + warp) : (row0 + r);
                part[((size_t) (t_base + tk) * Q8_NKC + kc) * PR + prow] = v;
            }
        }
    }
#else
    (void) args; (void) part; (void) ssg;
#endif
}

__global__ void __launch_bounds__(THREADS) gr_wide_exact_mid_kernel(
    GrWideExactArgs args, const float* __restrict__ part, const float* __restrict__ ssg,
    float* __restrict__ mid_rs, float* __restrict__ mid_lod, int8_t* __restrict__ mid_loq) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int NB_UP = LR / 32;
    __shared__ float rsS[HC];
    const int t = (int) threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int k = (int) blockIdx.x;
    if (k >= args.n_tok) return;

    if (t < HC) {
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) ss += ssg[(size_t) k * Q8_NKC + t * Q8_CPS + j];
        const float r = rsqrtf(fmaf(ss, 1.0f / (float) N, args.eps));
        rsS[t] = r;
        args.rs[(size_t) k * HC + t] = r;
        mid_rs[(size_t) k * HC + t] = r;
    }
    __syncthreads();

    for (int b = warp; b < NB_UP; b += WARPS) {
        const int r = b * 32 + lane;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
            sum = fmaf(rsS[c], p, sum);
        }
        const float x = sum / (float) HC;
        const float xv = x / (1.0f + __expf(-x));
        args.lo[(size_t) k * LR + r] = xv;
        float amax = fabsf(xv);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float dx = amax * (1.0f / 127.0f);
        const float inv = dx > 0.0f ? (1.0f / dx) : 0.0f;
        int qv = dx > 0.0f ? __float2int_rn(xv * inv) : 0;
        qv = max(-127, min(127, qv));
        mid_loq[(size_t) k * LR + r] = (int8_t) qv;
        if (lane == 0) mid_lod[(size_t) k * NB_UP + b] = dx;
    }
    if (args.has_inj && t < HC) {
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + LR + t];
            sum = fmaf(rsS[c], p, sum);
        }
        args.inject_out[(size_t) k * HC + t] = sum;
    }
#else
    (void) args; (void) part; (void) ssg; (void) mid_rs; (void) mid_lod; (void) mid_loq;
#endif
}

__global__ void __launch_bounds__(THREADS) gr_wide_exact_up_kernel(
    GrWideExactArgs args, const float* __restrict__ mid_rs, const float* __restrict__ mid_lod,
    const int8_t* __restrict__ mid_loq) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int NB_UP = LR / 32;
    constexpr int STREAM_BYTES = UP8_COLS * NB_UP * Q8B;
    constexpr int STREAM_U4 = STREAM_BYTES / 16;
    __shared__ alignas(16) int8_t lo_q[8][LR];
    __shared__ float lo_d[8][NB_UP];
    __shared__ float rsS[8][HC];
    __shared__ float g_out[8][HC][UP8_COLS];
    __shared__ float p_acc[4][HC][8][UP8_COLS];
    __shared__ alignas(16) uint4 s_w[HC][STREAM_U4];

    const int t = (int) threadIdx.x;
    const int lane = t & 31;
    const int warp = t >> 5;
    const int d0 = (int) blockIdx.x * UP8_COLS;

    const int y_splits = (int) gridDim.y;
    const int chunks = (args.n_tok + 7) / 8;
    const int c_per = (chunks + y_splits - 1) / y_splits;
    const int c_beg = (int) blockIdx.y * c_per;
    const int c_end = (c_beg + c_per < chunks) ? (c_beg + c_per) : chunks;
    if (c_beg >= chunks) return;

    // Load q8_up weights ONCE from HBM and reuse across all assigned chunks (exact same layout as gr_up_q8_tc_kernel).
    {
        const int lc = warp & 3;
        const int lhalf = warp >> 2;
        const uint4* src4 = reinterpret_cast<const uint4*>(args.q8_up + (size_t) (lc * N + d0) * NB_UP * Q8B);
        for (int u = lhalf * 32 + lane; u < STREAM_U4; u += 64) s_w[lc][u] = __ldg(src4 + u);
    }

    const int pair = warp & 1;
    const int kh = warp >> 1;
    const int c0 = pair * 2;
    const int c1 = c0 + 1;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;
    const uint8_t* w0 = reinterpret_cast<const uint8_t*>(s_w[c0]) + (size_t) g * NB_UP * Q8B;
    const uint8_t* w1 = reinterpret_cast<const uint8_t*>(s_w[c1]) + (size_t) g * NB_UP * Q8B;
    const int b_start = (kh * NB_UP) / 4;
    const int b_end = ((kh + 1) * NB_UP) / 4;

    for (int ci = c_beg; ci < c_end; ++ci) {
        const int t_base = ci * 8;
        const int nt = (args.n_tok - t_base < 8) ? (args.n_tok - t_base) : 8;
        if (t < nt * HC) rsS[t / HC][t % HC] = mid_rs[(size_t) t_base * HC + t];
        if (t < nt * NB_UP) lo_d[t / NB_UP][t % NB_UP] = mid_lod[(size_t) t_base * NB_UP + t];
        for (int i = t; i < (nt * LR) / 4; i += THREADS) {
            const int k = i / (LR / 4);
            const int r4 = i - k * (LR / 4);
            *reinterpret_cast<uint32_t*>(&lo_q[k][r4 * 4]) =
                *reinterpret_cast<const uint32_t*>(mid_loq + (size_t) (t_base + k) * LR + r4 * 4);
        }
        __syncthreads();

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int b = b_start; b < b_end; ++b) {
            const uint8_t* blk0 = w0 + b * Q8B;
            const uint8_t* blk1 = w1 + b * Q8B;
            const float dw0 = q8_half(q8_smem_ld16(blk0));
            const float dw1 = q8_half(q8_smem_ld16(blk1));
            const uint32_t a0 = q8_smem_ld16(blk0 + 2 + tig * 4) | (q8_smem_ld16(blk0 + 4 + tig * 4) << 16);
            const uint32_t a2 = q8_smem_ld16(blk0 + 18 + tig * 4) | (q8_smem_ld16(blk0 + 20 + tig * 4) << 16);
            const uint32_t a1 = q8_smem_ld16(blk1 + 2 + tig * 4) | (q8_smem_ld16(blk1 + 4 + tig * 4) << 16);
            const uint32_t a3 = q8_smem_ld16(blk1 + 18 + tig * 4) | (q8_smem_ld16(blk1 + 20 + tig * 4) << 16);
            const uint32_t b0 = (g < nt) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b * 32 + tig * 4]) : 0u;
            const uint32_t b1 = (g < nt) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b * 32 + 16 + tig * 4]) : 0u;
            int32_t d[4] = {0, 0, 0, 0};
            gr_mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
            if (t0 < nt) {
                const float dx0 = lo_d[t0][b];
                acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
                acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
            }
            if (t1 < nt) {
                const float dx1 = lo_d[t1][b];
                acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
                acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
            }
        }

        if (t0 < nt) { p_acc[kh][c0][t0][g] = acc[0]; p_acc[kh][c1][t0][g] = acc[2]; }
        if (t1 < nt) { p_acc[kh][c0][t1][g] = acc[1]; p_acc[kh][c1][t1][g] = acc[3]; }
        __syncthreads();

        if (t < nt * HC * UP8_COLS) {
            const int tk = t >> 5;
            const int sc = (t >> 3) & 3;
            const int dd = t & 7;
            const int r_idx = sc * N + d0 + dd;
            const int tk_g = t_base + tk;
            const float dot = (p_acc[0][sc][tk][dd] + p_acc[1][sc][tk][dd]) +
                              (p_acc[2][sc][tk][dd] + p_acc[3][sc][tk][dd]);
            float rv = args.R[(size_t) tk_g * D + r_idx];
            if (args.apply) {
                const float gw = 2.0f * sigmoidf_(args.inj_prev[(size_t) tk_g * HC + sc] / (float) HC);
                rv = fmaf(args.bo_prev[(size_t) tk_g * N + d0 + dd], gw, rv);
                args.R_out[(size_t) tk_g * D + r_idx] = rv;
            }
            g_out[tk][sc][dd] = (rv * args.w_norm[r_idx] * rsS[tk][sc]) * sigmoidf_(dot);
        }
        __syncthreads();

        if (t < nt * UP8_COLS) {
            const int k = t >> 3;
            const int col = t & 7;
            float sum = 0.0f;
#pragma unroll
            for (int sc = 0; sc < HC; ++sc) sum += g_out[k][sc][col];
            args.mixed[(size_t) (t_base + k) * N + d0 + col] = sum / (float) HC;
        }
        __syncthreads();
    }
#else
    (void) args; (void) mid_rs; (void) mid_lod; (void) mid_loq;
#endif
}

__global__ void __launch_bounds__(256) gr_wide_exact_quant_mixed_kernel(
    const float* __restrict__ mixed_base, WideGrQ81Block* __restrict__ q8_mixed_base, int n_tok) {
    const int tk = (int) blockIdx.y;
    const int warp = (int) threadIdx.x >> 5;
    const int lane = (int) threadIdx.x & 31;
    const int blk = (int) blockIdx.x * 8 + warp;
    constexpr int NB_N = N / 32;
    if (tk >= n_tok || blk >= NB_N) return;
    const float xi = mixed_base[(size_t) tk * N + (size_t) blk * 32 + lane];
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float d = q8_1_finite(q81_div(amax, 127.0f));
    const int8_t q = q8_1_quant(xi, d, amax);
    WideGrQ81Block& dst = q8_mixed_base[(size_t) tk * NB_N + blk];
    dst.qs[lane] = q;
    if (lane == 0) dst.ds = q8_1_ds(d, sum);
}

static bool fused_gr_q8_wide_exact_cuda(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream,
                                        unsigned long long* stamp_buf, int stamp_i0, bool* out_q8) {
    if (n_tok <= kFusedGrMaxT || n_tok > 128 || xn_scratch == nullptr) return false;
    if (hc_q8_tc_mode() != 1 || !dense_i8_tc_supported()) return false;
    if (a[0].q8_down == nullptr || a[0].q8_up == nullptr || a[0].lo == nullptr) return false;
    if ((LR % 32) != 0 || ((Q8_KC / 32) % 2) != 0 || ((LR / 32) % 2) != 0 || (N % 256) != 0) return false;
    if (((UP8_COLS * (LR / 32) * Q8B) % 16) != 0 || (((uintptr_t) a[0].q8_up & 15u) != 0)) return false;
#if defined(STRATA_Q4_OPT)
    if constexpr (N == 2048 && HC == 4 && LR == 256) {
        if (hc_q8_sm120_q4_opt() || hc_q8_fast_mode() > 0 || hc_q8_up_fast_mode() > 0 ||
            hc_soa128_lookup(a[0].q8_down) != 0 || hc_soa128_lookup(a[0].q8_up) != 0)
            return false;
    }
#endif
    constexpr size_t kExactNeedPerTok =
        (size_t) Q8_NKC * PR + (size_t) Q8_NKC + (size_t) HC + (size_t) (LR / 32) + (size_t) (LR / 4) + 16u;
    if constexpr (kExactNeedPerTok > (size_t) D) return false;

    const bool apply = a[0].apply;
    const bool has_inj = (a[0].q8_inject != nullptr || a[0].w_inject != nullptr) && a[0].inject_out != nullptr;
    const bool want_q8 = a[0].q8_mixed != nullptr;
    constexpr size_t kQ8RowBytes = (size_t) (N / 32) * 36u;
    for (int t = 0; t < n_tok; ++t) {
        if (a[t].apply != apply || a[t].q8_down != a[0].q8_down || a[t].q8_up != a[0].q8_up ||
            a[t].w_norm != a[0].w_norm || a[t].eps != a[0].eps ||
            a[t].q8_inject != a[0].q8_inject || a[t].w_inject != a[0].w_inject) return false;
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
    float* u_buf = nullptr;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
        if (g_wide_gr_scr[dev].u_buf == nullptr) {
            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing((cudaStream_t) stream, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone)
                wide_gr_ensure_scratch(dev);
        }
        u_buf = g_wide_gr_scr[dev].u_buf;
    } else {
        (void) cudaGetLastError();
    }

    auto align4 = [](size_t n) -> size_t { return (n + 3u) & ~size_t(3u); };
    const bool use_xn_prepass = (u_buf != nullptr) && (n_tok <= (STRATA_VERIFY_MAX_T > kFusedGrWideT ? STRATA_VERIFY_MAX_T : kFusedGrWideT));
    float* part = use_xn_prepass ? u_buf : xn_scratch;
    float* ssg = part + align4((size_t) n_tok * Q8_NKC * PR);
    float* mid_rs = ssg + align4((size_t) n_tok * Q8_NKC);
    float* mid_lod = mid_rs + align4((size_t) n_tok * HC);
    int8_t* mid_loq = reinterpret_cast<int8_t*>(mid_lod + align4((size_t) n_tok * (LR / 32)));

    GrWideExactArgs wa{};
    wa.R = a[0].R; wa.R_out = a[0].R_out; wa.bo_prev = a[0].bo_prev; wa.inj_prev = a[0].inj_prev;
    wa.w_norm = a[0].w_norm; wa.q8_down = a[0].q8_down; wa.q8_up = a[0].q8_up;
    wa.q8_inject = a[0].q8_inject; wa.w_inject = a[0].w_inject;
    wa.lo = a[0].lo; wa.rs = a[0].rs; wa.inject_out = a[0].inject_out;
    wa.mixed = a[0].mixed; wa.q8_mixed = a[0].q8_mixed;
    wa.eps = a[0].eps; wa.n_tok = n_tok; wa.apply = apply; wa.has_inj = has_inj; wa.want_q8 = want_q8;

    cudaStream_t st = (cudaStream_t) stream;
    if (use_xn_prepass) {
        gr_wide_exact_norm_kernel<<<dim3((unsigned) Q8_NKC, (unsigned) n_tok), THREADS, 0, st>>>(wa, xn_scratch, ssg);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, stream);
        const dim3 gd((unsigned) (LR / WARPS + 1), (unsigned) Q8_NKC, (unsigned) ((n_tok + 31) / 32));
        gr_wide_exact_down_xn_kernel<<<gd, THREADS, 0, st>>>(wa, xn_scratch, part);
    } else {
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, stream);
        constexpr int kDownRpw = ((LR % (WARPS * 2)) == 0) ? 2 : 1;
        const dim3 gd((unsigned) (LR / (WARPS * kDownRpw) + 1), (unsigned) Q8_NKC, (unsigned) ((n_tok + 15) / 16));
        gr_wide_exact_down_kernel<<<gd, THREADS, 0, st>>>(wa, part, ssg);
    }
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
    gr_wide_exact_mid_kernel<<<(unsigned) n_tok, THREADS, 0, st>>>(wa, part, ssg, mid_rs, mid_lod, mid_loq);
    const unsigned up_y = (n_tok >= 64) ? 2u : 1u;
    gr_wide_exact_up_kernel<<<dim3((unsigned) UP8_BLOCKS, up_y), THREADS, 0, st>>>(wa, mid_rs, mid_lod, mid_loq);
    if (want_q8) {
        gr_wide_exact_quant_mixed_kernel<<<dim3((unsigned) (N / 256), (unsigned) n_tok), 256, 0, st>>>(
            wa.mixed, reinterpret_cast<WideGrQ81Block*>(wa.q8_mixed), n_tok);
    }
    if (out_q8) *out_q8 = want_q8;
    return true;
}
#endif
}  // namespace
