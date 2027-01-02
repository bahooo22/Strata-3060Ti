// gr: fused_gr_gr_tok_wide.cuh - GrTokWide

#pragma once

#if !defined(__HIPCC__) && defined(STRATA_VERIFY_MAX_T) && STRATA_VERIFY_MAX_T >= 16
// Single-pass wide BF16 TC hyper-connection read for T = 9..24 (NG=2,3) and opt-in T = 25..32 (NG=4).
// Compact per-token struct keeps kernel params well under the 4 KiB CUDA launch limit (32 * 80 + 56 = 2616 B).
struct GrTokWide {
    const float* R;
    float* R_out;
    const float* bo_prev;
    const float* inj_prev;
    float* lo;
    float* rs;
    float* inject_out;
    float* mixed;
    uint8_t* q8_mixed;
    int apply;
};
struct GrMultiWide {
    GrTokWide a[32];
    const float* w_norm;
    const uint16_t* w_down;
    const uint16_t* w_up;
    const uint16_t* w_inject;
    unsigned* q8_cnt;
    float eps;
    int T;
};
static_assert(sizeof(GrMultiWide) <= 4096u, "GrMultiWide exceeds 4 KiB CUDA launch parameter limit");

template <int NG>
struct alignas(16) GrDownWideSmem {
    alignas(16) uint16_t xs_bf[NG * 8][BF_KC];
    alignas(16) uint32_t s_w[WARPS][16][BF_SW_STRIDE];
    union {
        float red_b[NG * 8][BF_NB];
        float p_acc[WARPS][8][16];
    } scratch;
};
struct GrDownDummySmem {
    uint4 pad;
};

__device__ __forceinline__ void gr_q8_tail_wide(const GrMultiWide& m, int d0) {
    __shared__ bool last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned* c = m.q8_cnt + d0 / 32;
        last = atomicAdd(c, 1u) == 1u;
        if (last) atomicExch(c, 0u);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int c0 = (d0 / 32) * 32;
    for (int k = warp; k < m.T; k += WARPS) {
        const float xi = *reinterpret_cast<const volatile float*>(m.a[k].mixed + c0 + lane);
        float amax = fabsf(xi), sum = xi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t q = q8_1_quant(xi, d, amax);
        GrQ81* y = reinterpret_cast<GrQ81*>(m.a[k].q8_mixed) + c0 / 32;
        y->qs[lane] = q;
        if (lane == 0) y->ds = q8_1_ds(d, sum);
    }
}

template <int NG>
__global__ void __launch_bounds__(THREADS) gr_down_bf16_tc_wide_kernel(GrMultiWide m, float* __restrict__ part,
                                                                       float* __restrict__ ssg) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int MT = NG * 8;
    constexpr bool kUseDynSmem = sizeof(GrDownWideSmem<NG>) > 48u * 1024u;
    __shared__ typename std::conditional<kUseDynSmem, GrDownDummySmem, GrDownWideSmem<NG>>::type static_sm;
    extern __shared__ __align__(16) uint8_t dyn_sm_raw[];
    GrDownWideSmem<NG>* const sm = kUseDynSmem
        ? reinterpret_cast<GrDownWideSmem<NG>*>(dyn_sm_raw)
        : reinterpret_cast<GrDownWideSmem<NG>*>(&static_sm);
    auto& xs_bf = sm->xs_bf;
    auto& s_w = sm->s_w;
    auto& scratch = sm->scratch;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / BF_CPS;
    const bool inj = (rg == BF_RG64);
    const int T = m.T;

    for (int kb = warp; kb < T * BF_NB; kb += WARPS) {
        const int k = kb / BF_NB;
        const int b = kb - k * BF_NB;
        const GrTokWide& a = m.a[k];
        const int col = kc * BF_KC + b * 32 + lane;
        float r = a.R[col];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
            r = fmaf(a.bo_prev[col - c * N], gw, r);
        }
        const float ss_blk = warp_sum(r * r);
        if (rg == 0 && lane == 0) scratch.red_b[k][b] = ss_blk;
        const float xv = r * m.w_norm[col];
        xs_bf[k][b * 32 + lane] = __bfloat16_as_ushort(__float2bfloat16_rn(xv));
    }
    __syncthreads();
    if (rg == 0) {
        for (int k = t; k < T; k += THREADS) {
            float s = 0.0f;
#pragma unroll
            for (int b = 0; b < BF_NB; ++b) s += scratch.red_b[k][b];
            ssg[(size_t) k * BF_NKC + kc] = s;
        }
    }

    if (inj) {
        if (m.w_inject == nullptr || warp >= HC) return;
        const int r = warp;
        const uint16_t* wr = m.w_inject + (size_t) r * D + (size_t) kc * BF_KC;
        float acc[MT];
#pragma unroll
        for (int k = 0; k < MT; ++k) acc[k] = 0.0f;
        for (int b = 0; b < BF_NB; ++b) {
            const float wv = __uint_as_float((uint32_t) __ldg(wr + b * 32 + lane) << 16);
#pragma unroll
            for (int k = 0; k < MT; ++k) {
                if (k < T) {
                    const float xv = __uint_as_float((uint32_t) xs_bf[k][b * 32 + lane] << 16);
                    acc[k] = fmaf(wv, xv, acc[k]);
                }
            }
        }
#pragma unroll
        for (int k = 0; k < MT; ++k) {
            if (k < T) {
                const float v = warp_sum(acc[k]);
                if (lane == 0) part[((size_t) k * BF_NKC + kc) * PR + LR + r] = v;
            }
        }
        return;
    }

    __syncthreads();  // ensure scratch.red_b reads complete before aliasing to scratch.p_acc

    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;
    const int ld_r = lane >> 3;
    const int ld_v = lane & 7;
    constexpr int K_PER_WARP = BF_KC / WARPS;
    const int k_start = warp * K_PER_WARP;
    const uint16_t* w_kc = m.w_down + (size_t) kc * BF_KC + k_start;

    uint4 pref[4];
    {
        const int r_base = rg * 64;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const uint4* src4 = reinterpret_cast<const uint4*>(w_kc + (size_t) (r_base + ri * 4 + ld_r) * D);
            pref[ri] = ldg_v4(src4 + ld_v);
        }
    }

#pragma unroll
    for (int tile = 0; tile < 4; ++tile) {
        const int r_base = rg * 64 + tile * 16;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            *reinterpret_cast<uint4*>(&s_w[warp][ri * 4 + ld_r][ld_v * 4]) = pref[ri];
        }
        __syncwarp();
        if (tile < 3) {
            const int next_base = r_base + 16;
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const uint4* src4 = reinterpret_cast<const uint4*>(w_kc + (size_t) (next_base + ri * 4 + ld_r) * D);
                pref[ri] = ldg_v4(src4 + ld_v);
            }
        }
        float acc[NG][4];
#pragma unroll
        for (int ng = 0; ng < NG; ++ng) {
            acc[ng][0] = 0.0f; acc[ng][1] = 0.0f; acc[ng][2] = 0.0f; acc[ng][3] = 0.0f;
        }
#pragma unroll
        for (int ko = 0; ko < K_PER_WARP; ko += 16) {
            const int u0 = (ko >> 1) + tig;
            const uint32_t a0 = s_w[warp][g][u0];
            const uint32_t a1 = s_w[warp][8 + g][u0];
            const uint32_t a2 = s_w[warp][g][u0 + 4];
            const uint32_t a3 = s_w[warp][8 + g][u0 + 4];
#pragma unroll
            for (int ng = 0; ng < NG; ++ng) {
                const int tg = ng * 8 + g;
                const uint32_t b0 = (tg < T) ? *reinterpret_cast<const uint32_t*>(&xs_bf[tg][k_start + ko + 2 * tig]) : 0u;
                const uint32_t b1 = (tg < T) ? *reinterpret_cast<const uint32_t*>(&xs_bf[tg][k_start + ko + 8 + 2 * tig]) : 0u;
                gr_mma_bf16_m16n8k16(acc[ng], a0, a1, a2, a3, b0, b1);
            }
        }
#pragma unroll
        for (int ng = 0; ng < NG; ++ng) {
            const int base_t = ng * 8;
            if (base_t >= T) break;
            const int nt_g = min(8, T - base_t);
            if (t0 < nt_g) { scratch.p_acc[warp][t0][g] = acc[ng][0]; scratch.p_acc[warp][t0][8 + g] = acc[ng][2]; }
            if (t1 < nt_g) { scratch.p_acc[warp][t1][g] = acc[ng][1]; scratch.p_acc[warp][t1][8 + g] = acc[ng][3]; }
            __syncthreads();
            for (int idx = t; idx < nt_g * 16; idx += THREADS) {
                const int tk = idx >> 4;
                const int lr = idx & 15;
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < WARPS; ++w) sum += scratch.p_acc[w][tk][lr];
                part[((size_t) (base_t + tk) * BF_NKC + kc) * PR + r_base + lr] = sum;
            }
            if (ng + 1 < NG && base_t + 8 < T) __syncthreads();
        }
        if (tile < 3) __syncthreads();
    }
#else
    (void) m; (void) part; (void) ssg;
#endif
}

__global__ void __launch_bounds__(THREADS) gr_part_reduce_bf16_wide_kernel(GrMultiWide m, const float* __restrict__ part,
                                                                           const float* __restrict__ ssg) {
    const int k = blockIdx.x;
    const int t = threadIdx.x;
    __shared__ float rs_s[HC];
    if (t < HC) {
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < BF_CPS; ++j) ss += ssg[(size_t) k * BF_NKC + t * BF_CPS + j];
        const float r = rsqrtf(ss / (float) N + m.eps);
        rs_s[t] = r;
        m.a[k].rs[t] = r;
    }
    __syncthreads();
    for (int r = t; r < PR; r += THREADS) {
        if (r >= LR && m.w_inject == nullptr) continue;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float pv = 0.0f;
#pragma unroll
            for (int j = 0; j < BF_CPS; ++j) pv += part[((size_t) k * BF_NKC + c * BF_CPS + j) * PR + r];
            sum = fmaf(rs_s[c], pv, sum);
        }
        if (r < LR) {
            const float x = sum / (float) HC;
            m.a[k].lo[r] = x / (1.0f + __expf(-x));
        } else {
            m.a[k].inject_out[r - LR] = sum;
        }
    }
}

template <int NG>
__global__ void __launch_bounds__(THREADS) gr_up_bf16_tc_wide_kernel(GrMultiWide m) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int MT = NG * 8;
    __shared__ alignas(16) uint16_t lo_bf[MT][LR];
    __shared__ float rsS[MT][HC];
    __shared__ alignas(16) uint32_t s_w[WARPS][16][BF_SW_STRIDE];
    __shared__ float g_out[8][HC][UPM_COLS];
    __shared__ float p1[HC][8][UPM_COLS];

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UPM_COLS;
    const int c = warp & 3;
    const int kh = warp >> 2;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;
    const int ld_r = lane >> 3;
    const int ld_v = lane & 7;
    const int r_base = c * N + d0;
    const int r0 = r_base + g;
    const int r1 = r0 + 8;
    const int T = m.T;

    constexpr int K_HALF = LR / 2;
    const int k_warp = kh * K_HALF;

    uint4 pref[4];
    {
        const uint16_t* w_stg0 = m.w_up + (size_t) r_base * LR + k_warp;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const uint4* src4 = reinterpret_cast<const uint4*>(w_stg0 + (size_t) (ri * 4 + ld_r) * LR);
            pref[ri] = ldg_v4(src4 + ld_v);
        }
    }
    for (int i = t; i < T * HC; i += THREADS) {
        const int k = i / HC, sc = i - k * HC;
        rsS[k][sc] = m.a[k].rs[sc];
    }
    for (int i = t; i < T * LR; i += THREADS) {
        const int k = i / LR, r = i - k * LR;
        lo_bf[k][r] = __bfloat16_as_ushort(__float2bfloat16_rn(m.a[k].lo[r]));
    }
    __syncthreads();

    float acc[NG][4];
#pragma unroll
    for (int ng = 0; ng < NG; ++ng) {
        acc[ng][0] = 0.0f; acc[ng][1] = 0.0f; acc[ng][2] = 0.0f; acc[ng][3] = 0.0f;
    }

#pragma unroll
    for (int stg = 0; stg < K_HALF; stg += 64) {
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            *reinterpret_cast<uint4*>(&s_w[warp][ri * 4 + ld_r][ld_v * 4]) = pref[ri];
        }
        __syncwarp();
        if (stg + 64 < K_HALF) {
            const uint16_t* w_next = m.w_up + (size_t) r_base * LR + (k_warp + stg + 64);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const uint4* src4 = reinterpret_cast<const uint4*>(w_next + (size_t) (ri * 4 + ld_r) * LR);
                pref[ri] = ldg_v4(src4 + ld_v);
            }
        }
#pragma unroll
        for (int ko = 0; ko < 64; ko += 16) {
            const int u0 = (ko >> 1) + tig;
            const int k = k_warp + stg + ko;
            const uint32_t a0 = s_w[warp][g][u0];
            const uint32_t a1 = s_w[warp][8 + g][u0];
            const uint32_t a2 = s_w[warp][g][u0 + 4];
            const uint32_t a3 = s_w[warp][8 + g][u0 + 4];
#pragma unroll
            for (int ng = 0; ng < NG; ++ng) {
                const int tg = ng * 8 + g;
                const uint32_t b0 = (tg < T) ? *reinterpret_cast<const uint32_t*>(&lo_bf[tg][k + 2 * tig]) : 0u;
                const uint32_t b1 = (tg < T) ? *reinterpret_cast<const uint32_t*>(&lo_bf[tg][k + 8 + 2 * tig]) : 0u;
                gr_mma_bf16_m16n8k16(acc[ng], a0, a1, a2, a3, b0, b1);
            }
        }
    }

#pragma unroll
    for (int ng = 0; ng < NG; ++ng) {
        const int base_t = ng * 8;
        if (base_t >= T) break;
        const int nt_g = min(8, T - base_t);
        if (kh == 1) {
            if (t0 < nt_g) { p1[c][t0][g] = acc[ng][0]; p1[c][t0][8 + g] = acc[ng][2]; }
            if (t1 < nt_g) { p1[c][t1][g] = acc[ng][1]; p1[c][t1][8 + g] = acc[ng][3]; }
        }
        __syncthreads();
        if (kh == 0) {
            const int ts[2] = {t0, t1};
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int lk = ts[s];
                if (lk >= nt_g) continue;
                const int tk = base_t + lk;
                const GrTokWide& a = m.a[tk];
                const float gw = a.apply ? 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC) : 0.0f;
                const float rs = rsS[tk][c];
                float rv0 = a.R[r0];
                if (a.apply) {
                    rv0 = fmaf(a.bo_prev[d0 + g], gw, rv0);
                    a.R_out[r0] = rv0;
                }
                g_out[lk][c][g] = (rv0 * m.w_norm[r0] * rs) * sigmoidf_(acc[ng][s] + p1[c][lk][g]);

                float rv1 = a.R[r1];
                if (a.apply) {
                    rv1 = fmaf(a.bo_prev[d0 + 8 + g], gw, rv1);
                    a.R_out[r1] = rv1;
                }
                g_out[lk][c][8 + g] = (rv1 * m.w_norm[r1] * rs) * sigmoidf_(acc[ng][2 + s] + p1[c][lk][8 + g]);
            }
        }
        __syncthreads();
        for (int i = t; i < nt_g * UPM_COLS; i += THREADS) {
            const int lk = i / UPM_COLS, col = i - lk * UPM_COLS;
            float sum = 0.0f;
#pragma unroll
            for (int sc = 0; sc < HC; ++sc) sum += g_out[lk][sc][col];
            m.a[base_t + lk].mixed[d0 + col] = sum / (float) HC;
        }
        if (ng + 1 < NG && base_t + 8 < T) __syncthreads();
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail_wide(m, d0);
#else
    (void) m;
#endif
}

template <int NG>
__global__ void __launch_bounds__(THREADS) gr_down_bf16_tc_wide_pdl_kernel(GrMultiWide m_, float* part_, float* ssg_) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int MT = NG * 8;
    constexpr bool kUseDynSmem = sizeof(GrDownWideSmem<NG>) > 48u * 1024u;
    __shared__ typename std::conditional<kUseDynSmem, GrDownDummySmem, GrDownWideSmem<NG>>::type static_sm;
    extern __shared__ __align__(16) uint8_t dyn_sm_raw[];
    GrDownWideSmem<NG>* const sm = kUseDynSmem
        ? reinterpret_cast<GrDownWideSmem<NG>*>(dyn_sm_raw)
        : reinterpret_cast<GrDownWideSmem<NG>*>(&static_sm);
    auto& xs_bf = sm->xs_bf;
    auto& s_w = sm->s_w;
    auto& scratch = sm->scratch;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / BF_CPS;
    const bool inj = (rg == BF_RG64);
    const int ld_r = lane >> 3;
    const int ld_v = lane & 7;
    constexpr int K_PER_WARP = BF_KC / WARPS;
    const int k_start = warp * K_PER_WARP;
    const uint16_t* __restrict__ w_kc = m_.w_down + (size_t) kc * BF_KC + k_start;

    uint4 pref[4];
    if (!inj) {
        const int r_base = rg * 64;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const uint4* src4 = reinterpret_cast<const uint4*>(w_kc + (size_t) (r_base + ri * 4 + ld_r) * D);
            pref[ri] = ldg_v4(src4 + ld_v);
        }
    }

    pdl_wait();
    const GrMultiWide m = m_;
    float* __restrict__ part = part_;
    float* __restrict__ ssg = ssg_;
    const int T = m.T;

    for (int kb = warp; kb < T * BF_NB; kb += WARPS) {
        const int k = kb / BF_NB;
        const int b = kb - k * BF_NB;
        const GrTokWide& a = m.a[k];
        const int col = kc * BF_KC + b * 32 + lane;
        float r = a.R[col];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
            r = fmaf(a.bo_prev[col - c * N], gw, r);
        }
        const float ss_blk = warp_sum(r * r);
        if (rg == 0 && lane == 0) scratch.red_b[k][b] = ss_blk;
        const float xv = r * m.w_norm[col];
        xs_bf[k][b * 32 + lane] = __bfloat16_as_ushort(__float2bfloat16_rn(xv));
    }
    __syncthreads();
    if (rg == 0) {
        for (int k = t; k < T; k += THREADS) {
            float s = 0.0f;
#pragma unroll
            for (int b = 0; b < BF_NB; ++b) s += scratch.red_b[k][b];
            ssg[(size_t) k * BF_NKC + kc] = s;
        }
    }

    if (inj) {
        if (m.w_inject != nullptr && warp < HC) {
            const int r = warp;
            const uint16_t* wr = m.w_inject + (size_t) r * D + (size_t) kc * BF_KC;
            float acc[MT];
#pragma unroll
            for (int k = 0; k < MT; ++k) acc[k] = 0.0f;
            for (int b = 0; b < BF_NB; ++b) {
                const float wv = __uint_as_float((uint32_t) __ldg(wr + b * 32 + lane) << 16);
#pragma unroll
                for (int k = 0; k < MT; ++k) {
                    if (k < T) {
                        const float xv = __uint_as_float((uint32_t) xs_bf[k][b * 32 + lane] << 16);
                        acc[k] = fmaf(wv, xv, acc[k]);
                    }
                }
            }
#pragma unroll
            for (int k = 0; k < MT; ++k) {
                if (k < T) {
                    const float v = warp_sum(acc[k]);
                    if (lane == 0) part[((size_t) k * BF_NKC + kc) * PR + LR + r] = v;
                }
            }
        }
        pdl_trigger();
        return;
    }

    __syncthreads();

    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;

#pragma unroll
    for (int tile = 0; tile < 4; ++tile) {
        const int r_base = rg * 64 + tile * 16;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            *reinterpret_cast<uint4*>(&s_w[warp][ri * 4 + ld_r][ld_v * 4]) = pref[ri];
        }
        __syncwarp();
        if (tile < 3) {
            const int next_base = r_base + 16;
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const uint4* src4 = reinterpret_cast<const uint4*>(w_kc + (size_t) (next_base + ri * 4 + ld_r) * D);
                pref[ri] = ldg_v4(src4 + ld_v);
            }
        }
        float acc[NG][4];
#pragma unroll
        for (int ng = 0; ng < NG; ++ng) {
            acc[ng][0] = 0.0f; acc[ng][1] = 0.0f; acc[ng][2] = 0.0f; acc[ng][3] = 0.0f;
        }
#pragma unroll
        for (int ko = 0; ko < K_PER_WARP; ko += 16) {
            const int u0 = (ko >> 1) + tig;
            const uint32_t a0 = s_w[warp][g][u0];
            const uint32_t a1 = s_w[warp][8 + g][u0];
            const uint32_t a2 = s_w[warp][g][u0 + 4];
            const uint32_t a3 = s_w[warp][8 + g][u0 + 4];
#pragma unroll
            for (int ng = 0; ng < NG; ++ng) {
                const int tg = ng * 8 + g;
                const uint32_t b0 = (tg < T) ? *reinterpret_cast<const uint32_t*>(&xs_bf[tg][k_start + ko + 2 * tig]) : 0u;
                const uint32_t b1 = (tg < T) ? *reinterpret_cast<const uint32_t*>(&xs_bf[tg][k_start + ko + 8 + 2 * tig]) : 0u;
                gr_mma_bf16_m16n8k16(acc[ng], a0, a1, a2, a3, b0, b1);
            }
        }
#pragma unroll
        for (int ng = 0; ng < NG; ++ng) {
            const int base_t = ng * 8;
            if (base_t >= T) break;
            const int nt_g = min(8, T - base_t);
            if (t0 < nt_g) { scratch.p_acc[warp][t0][g] = acc[ng][0]; scratch.p_acc[warp][t0][8 + g] = acc[ng][2]; }
            if (t1 < nt_g) { scratch.p_acc[warp][t1][g] = acc[ng][1]; scratch.p_acc[warp][t1][8 + g] = acc[ng][3]; }
            __syncthreads();
            for (int idx = t; idx < nt_g * 16; idx += THREADS) {
                const int tk = idx >> 4;
                const int lr = idx & 15;
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < WARPS; ++w) sum += scratch.p_acc[w][tk][lr];
                part[((size_t) (base_t + tk) * BF_NKC + kc) * PR + r_base + lr] = sum;
            }
            if (ng + 1 < NG && base_t + 8 < T) __syncthreads();
        }
        if (tile < 3) __syncthreads();
    }
    pdl_trigger();
#else
    (void) m_; (void) part_; (void) ssg_;
#endif
}

__global__ void __launch_bounds__(THREADS) gr_part_reduce_bf16_wide_pdl_kernel(GrMultiWide m_, const float* part_,
                                                                               const float* ssg_) {
#if !defined(__HIPCC__)
    pdl_wait();
    const GrMultiWide m = m_;
    const float* STRATA_PDL_RESTRICT part = part_;
    const float* STRATA_PDL_RESTRICT ssg = ssg_;
    const int k = blockIdx.x;
    const int t = threadIdx.x;
    __shared__ float rs_s[HC];
    if (t < HC) {
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < BF_CPS; ++j) ss += ssg[(size_t) k * BF_NKC + t * BF_CPS + j];
        const float r = rsqrtf(ss / (float) N + m.eps);
        rs_s[t] = r;
        m.a[k].rs[t] = r;
    }
    __syncthreads();
    for (int r = t; r < PR; r += THREADS) {
        if (r >= LR && m.w_inject == nullptr) continue;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float pv = 0.0f;
#pragma unroll
            for (int j = 0; j < BF_CPS; ++j) pv += part[((size_t) k * BF_NKC + c * BF_CPS + j) * PR + r];
            sum = fmaf(rs_s[c], pv, sum);
        }
        if (r < LR) {
            const float x = sum / (float) HC;
            m.a[k].lo[r] = x / (1.0f + __expf(-x));
        } else {
            m.a[k].inject_out[r - LR] = sum;
        }
    }
    pdl_trigger();
#else
    (void) m_; (void) part_; (void) ssg_;
#endif
}

template <int NG>
__global__ void __launch_bounds__(THREADS) gr_up_bf16_tc_wide_pdl_kernel(GrMultiWide m_) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int MT = NG * 8;
    __shared__ alignas(16) uint16_t lo_bf[MT][LR];
    __shared__ float rsS[MT][HC];
    __shared__ alignas(16) uint32_t s_w[WARPS][16][BF_SW_STRIDE];
    __shared__ float g_out[8][HC][UPM_COLS];
    __shared__ float p1[HC][8][UPM_COLS];

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UPM_COLS;
    const int c = warp & 3;
    const int kh = warp >> 2;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;
    const int ld_r = lane >> 3;
    const int ld_v = lane & 7;
    const int r_base = c * N + d0;
    constexpr int K_HALF = LR / 2;
    const int k_warp = kh * K_HALF;

    uint4 pref[4];
    {
        const uint16_t* __restrict__ w_stg0 = m_.w_up + (size_t) r_base * LR + k_warp;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const uint4* src4 = reinterpret_cast<const uint4*>(w_stg0 + (size_t) (ri * 4 + ld_r) * LR);
            pref[ri] = ldg_v4(src4 + ld_v);
        }
    }

    pdl_wait();
    const GrMultiWide m = m_;
    const int T = m.T;

    for (int i = t; i < T * HC; i += THREADS) {
        const int k = i / HC, sc = i - k * HC;
        rsS[k][sc] = m.a[k].rs[sc];
    }
    for (int i = t; i < T * LR; i += THREADS) {
        const int k = i / LR, r = i - k * LR;
        lo_bf[k][r] = __bfloat16_as_ushort(__float2bfloat16_rn(m.a[k].lo[r]));
    }
    __syncthreads();

    float acc[NG][4];
#pragma unroll
    for (int ng = 0; ng < NG; ++ng) {
        acc[ng][0] = 0.0f; acc[ng][1] = 0.0f; acc[ng][2] = 0.0f; acc[ng][3] = 0.0f;
    }

#pragma unroll
    for (int stg = 0; stg < K_HALF; stg += 64) {
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            *reinterpret_cast<uint4*>(&s_w[warp][ri * 4 + ld_r][ld_v * 4]) = pref[ri];
        }
        __syncwarp();
        if (stg + 64 < K_HALF) {
            const uint16_t* __restrict__ w_next = m_.w_up + (size_t) r_base * LR + (k_warp + stg + 64);
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const uint4* src4 = reinterpret_cast<const uint4*>(w_next + (size_t) (ri * 4 + ld_r) * LR);
                pref[ri] = ldg_v4(src4 + ld_v);
            }
        }
#pragma unroll
        for (int ko = 0; ko < 64; ko += 16) {
            const int u0 = (ko >> 1) + tig;
            const int k = k_warp + stg + ko;
            const uint32_t a0 = s_w[warp][g][u0];
            const uint32_t a1 = s_w[warp][8 + g][u0];
            const uint32_t a2 = s_w[warp][g][u0 + 4];
            const uint32_t a3 = s_w[warp][8 + g][u0 + 4];
#pragma unroll
            for (int ng = 0; ng < NG; ++ng) {
                const int tg = ng * 8 + g;
                const uint32_t b0 = (tg < T) ? *reinterpret_cast<const uint32_t*>(&lo_bf[tg][k + 2 * tig]) : 0u;
                const uint32_t b1 = (tg < T) ? *reinterpret_cast<const uint32_t*>(&lo_bf[tg][k + 8 + 2 * tig]) : 0u;
                gr_mma_bf16_m16n8k16(acc[ng], a0, a1, a2, a3, b0, b1);
            }
        }
    }

#pragma unroll
    for (int ng = 0; ng < NG; ++ng) {
        const int base_t = ng * 8;
        if (base_t >= T) break;
        const int nt_g = min(8, T - base_t);
        if (kh == 1) {
            if (t0 < nt_g) { p1[c][t0][g] = acc[ng][0]; p1[c][t0][8 + g] = acc[ng][2]; }
            if (t1 < nt_g) { p1[c][t1][g] = acc[ng][1]; p1[c][t1][8 + g] = acc[ng][3]; }
        }
        __syncthreads();
        if (kh == 0) {
            if (t0 < nt_g) {
                g_out[t0][c][g] = acc[ng][0] + p1[c][t0][g];
                g_out[t0][c][8 + g] = acc[ng][2] + p1[c][t0][8 + g];
            }
            if (t1 < nt_g) {
                g_out[t1][c][g] = acc[ng][1] + p1[c][t1][g];
                g_out[t1][c][8 + g] = acc[ng][3] + p1[c][t1][8 + g];
            }
        }
        __syncthreads();
        for (int idx = t; idx < nt_g * HC * UPM_COLS; idx += THREADS) {
            const int col = idx & 15;
            const int sc = (idx >> 4) & 3;
            const int lk = idx >> 6;
            const int tk = base_t + lk;
            const GrTokWide& a = m.a[tk];
            const int rr = sc * N + d0 + col;
            float rv = a.R[rr];
            if (a.apply) {
                const float gw = 2.0f * sigmoidf_(a.inj_prev[sc] / (float) HC);
                rv = fmaf(a.bo_prev[d0 + col], gw, rv);
                a.R_out[rr] = rv;
            }
            g_out[lk][sc][col] = (rv * m.w_norm[rr] * rsS[tk][sc]) * sigmoidf_(g_out[lk][sc][col]);
        }
        __syncthreads();
        for (int i = t; i < nt_g * UPM_COLS; i += THREADS) {
            const int lk = i / UPM_COLS, col = i - lk * UPM_COLS;
            float sum = 0.0f;
#pragma unroll
            for (int sc = 0; sc < HC; ++sc) sum += g_out[lk][sc][col];
            m.a[base_t + lk].mixed[d0 + col] = sum / (float) HC;
        }
        if (ng + 1 < NG && base_t + 8 < T) __syncthreads();
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail_wide(m, d0);
    pdl_trigger();
#else
    (void) m_;
#endif
}

template <int NG, bool PDL>
__global__ void __launch_bounds__(THREADS) gr_down_bf16_tc_wide_fuse_red_kernel(
    GrMultiWide m_, float* part_, float* ssg_, unsigned* done_cnt_) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int MT = NG * 8;
    constexpr bool kUseDynSmem = sizeof(GrDownWideSmem<NG>) > 48u * 1024u;
    __shared__ typename std::conditional<kUseDynSmem, GrDownDummySmem, GrDownWideSmem<NG>>::type static_sm;
    extern __shared__ __align__(16) uint8_t dyn_sm_raw[];
    GrDownWideSmem<NG>* const sm = kUseDynSmem
        ? reinterpret_cast<GrDownWideSmem<NG>*>(dyn_sm_raw)
        : reinterpret_cast<GrDownWideSmem<NG>*>(&static_sm);
    auto& xs_bf = sm->xs_bf;
    auto& s_w = sm->s_w;
    auto& scratch = sm->scratch;
    __shared__ int s_is_last;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / BF_CPS;
    const bool inj = (rg == BF_RG64);
    const int ld_r = lane >> 3;
    const int ld_v = lane & 7;
    constexpr int K_PER_WARP = BF_KC / WARPS;
    const int k_start = warp * K_PER_WARP;
    const uint16_t* __restrict__ w_kc = m_.w_down + (size_t) kc * BF_KC + k_start;

    uint4 pref[4];
    if constexpr (PDL) {
        if (!inj) {
            const int r_base = rg * 64;
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const uint4* src4 = reinterpret_cast<const uint4*>(w_kc + (size_t) (r_base + ri * 4 + ld_r) * D);
                pref[ri] = ldg_v4(src4 + ld_v);
            }
        }
        pdl_wait();
    }

    const GrMultiWide m = m_;
    float* __restrict__ part = part_;
    float* __restrict__ ssg = ssg_;
    unsigned* __restrict__ done_cnt = done_cnt_;
    const int T = m.T;
    float* const ssg_rg = ssg + (size_t) rg * (size_t) T * (size_t) BF_NKC;

    for (int kb = warp; kb < T * BF_NB; kb += WARPS) {
        const int k = kb / BF_NB;
        const int b = kb - k * BF_NB;
        const GrTokWide& a = m.a[k];
        const int col = kc * BF_KC + b * 32 + lane;
        float r = a.R[col];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
            r = fmaf(a.bo_prev[col - c * N], gw, r);
        }
        const float ss_blk = warp_sum(r * r);
        if (lane == 0) scratch.red_b[k][b] = ss_blk;
        const float xv = r * m.w_norm[col];
        xs_bf[k][b * 32 + lane] = __bfloat16_as_ushort(__float2bfloat16_rn(xv));
    }
    __syncthreads();
    for (int k = t; k < T; k += THREADS) {
        float s = 0.0f;
#pragma unroll
        for (int b = 0; b < BF_NB; ++b) s += scratch.red_b[k][b];
        ssg_rg[(size_t) k * BF_NKC + kc] = s;
    }

    if (inj) {
        if (m.w_inject == nullptr) {
            if constexpr (PDL) pdl_trigger();
            return;
        }
        if (warp < HC) {
            const int r = warp;
            const uint16_t* wr = m.w_inject + (size_t) r * D + (size_t) kc * BF_KC;
            float acc[MT];
#pragma unroll
            for (int k = 0; k < MT; ++k) acc[k] = 0.0f;
            for (int b = 0; b < BF_NB; ++b) {
                const float wv = __uint_as_float((uint32_t) __ldg(wr + b * 32 + lane) << 16);
#pragma unroll
                for (int k = 0; k < MT; ++k) {
                    if (k < T) {
                        const float xv = __uint_as_float((uint32_t) xs_bf[k][b * 32 + lane] << 16);
                        acc[k] = fmaf(wv, xv, acc[k]);
                    }
                }
            }
#pragma unroll
            for (int k = 0; k < MT; ++k) {
                if (k < T) {
                    const float v = warp_sum(acc[k]);
                    if (lane == 0) part[((size_t) k * BF_NKC + kc) * PR + LR + r] = v;
                }
            }
        }
    } else {
        __syncthreads();  // ensure scratch.red_b reads complete before aliasing to scratch.p_acc

        const int g = lane >> 2;
        const int tig = lane & 3;
        const int t0 = 2 * tig;
        const int t1 = t0 + 1;

        if constexpr (!PDL) {
            const int r_base = rg * 64;
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const uint4* src4 = reinterpret_cast<const uint4*>(w_kc + (size_t) (r_base + ri * 4 + ld_r) * D);
                pref[ri] = ldg_v4(src4 + ld_v);
            }
        }

#pragma unroll
        for (int tile = 0; tile < 4; ++tile) {
            const int r_base = rg * 64 + tile * 16;
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                *reinterpret_cast<uint4*>(&s_w[warp][ri * 4 + ld_r][ld_v * 4]) = pref[ri];
            }
            __syncwarp();
            if (tile < 3) {
                const int next_base = r_base + 16;
#pragma unroll
                for (int ri = 0; ri < 4; ++ri) {
                    const uint4* src4 = reinterpret_cast<const uint4*>(w_kc + (size_t) (next_base + ri * 4 + ld_r) * D);
                    pref[ri] = ldg_v4(src4 + ld_v);
                }
            }
            float acc[NG][4];
#pragma unroll
            for (int ng = 0; ng < NG; ++ng) {
                acc[ng][0] = 0.0f; acc[ng][1] = 0.0f; acc[ng][2] = 0.0f; acc[ng][3] = 0.0f;
            }
#pragma unroll
            for (int ko = 0; ko < K_PER_WARP; ko += 16) {
                const int u0 = (ko >> 1) + tig;
                const uint32_t a0 = s_w[warp][g][u0];
                const uint32_t a1 = s_w[warp][8 + g][u0];
                const uint32_t a2 = s_w[warp][g][u0 + 4];
                const uint32_t a3 = s_w[warp][8 + g][u0 + 4];
#pragma unroll
                for (int ng = 0; ng < NG; ++ng) {
                    const int tg = ng * 8 + g;
                    const uint32_t b0 = (tg < T) ? *reinterpret_cast<const uint32_t*>(&xs_bf[tg][k_start + ko + 2 * tig]) : 0u;
                    const uint32_t b1 = (tg < T) ? *reinterpret_cast<const uint32_t*>(&xs_bf[tg][k_start + ko + 8 + 2 * tig]) : 0u;
                    gr_mma_bf16_m16n8k16(acc[ng], a0, a1, a2, a3, b0, b1);
                }
            }
#pragma unroll
            for (int ng = 0; ng < NG; ++ng) {
                const int base_t = ng * 8;
                if (base_t >= T) break;
                const int nt_g = min(8, T - base_t);
                if (t0 < nt_g) { scratch.p_acc[warp][t0][g] = acc[ng][0]; scratch.p_acc[warp][t0][8 + g] = acc[ng][2]; }
                if (t1 < nt_g) { scratch.p_acc[warp][t1][g] = acc[ng][1]; scratch.p_acc[warp][t1][8 + g] = acc[ng][3]; }
                __syncthreads();
                for (int idx = t; idx < nt_g * 16; idx += THREADS) {
                    const int tk = idx >> 4;
                    const int lr = idx & 15;
                    float sum = 0.0f;
#pragma unroll
                    for (int w = 0; w < WARPS; ++w) sum += scratch.p_acc[w][tk][lr];
                    part[((size_t) (base_t + tk) * BF_NKC + kc) * PR + r_base + lr] = sum;
                }
                if (ng + 1 < NG && base_t + 8 < T) __syncthreads();
            }
            if (tile < 3) __syncthreads();
        }
    }

    __threadfence();
    __syncthreads();
    if constexpr (PDL) pdl_trigger();
    if (t == 0) {
        const unsigned prev = atomicAdd(&done_cnt[rg * 32], 1u);
        if (prev == (unsigned) (BF_NKC - 1)) {
            atomicExch(&done_cnt[rg * 32], 0u);
            s_is_last = 1;
        } else {
            s_is_last = 0;
        }
    }
    __syncthreads();
    if (!s_is_last) return;
    __threadfence();

    for (int idx = t; idx < T * HC; idx += THREADS) {
        const int k = idx / HC;
        const int sc = idx - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < BF_CPS; ++j) {
            ss += __ldcg(&ssg_rg[(size_t) k * BF_NKC + sc * BF_CPS + j]);
        }
        const float rv = rsqrtf(ss / (float) N + m.eps);
        scratch.red_b[k][sc] = rv;
        if (rg == 0) m.a[k].rs[sc] = rv;
    }
    __syncthreads();

    if (!inj) {
        const int r_base = rg * 64;
        for (int idx = t; idx < T * 64; idx += THREADS) {
            const int k = idx >> 6;
            const int lr = idx & 63;
            const int r = r_base + lr;
            float sum = 0.0f;
#pragma unroll
            for (int cs = 0; cs < HC; ++cs) {
                float pv = 0.0f;
#pragma unroll
                for (int j = 0; j < BF_CPS; ++j) {
                    pv += __ldcg(&part[((size_t) k * BF_NKC + cs * BF_CPS + j) * PR + r]);
                }
                sum = fmaf(scratch.red_b[k][cs], pv, sum);
            }
            const float x = sum / (float) HC;
            m.a[k].lo[r] = x / (1.0f + __expf(-x));
        }
    } else {
        for (int idx = t; idx < T * HC; idx += THREADS) {
            const int k = idx / HC;
            const int ir = idx - k * HC;
            const int r = LR + ir;
            float sum = 0.0f;
#pragma unroll
            for (int cs = 0; cs < HC; ++cs) {
                float pv = 0.0f;
#pragma unroll
                for (int j = 0; j < BF_CPS; ++j) {
                    pv += __ldcg(&part[((size_t) k * BF_NKC + cs * BF_CPS + j) * PR + r]);
                }
                sum = fmaf(scratch.red_b[k][cs], pv, sum);
            }
            m.a[k].inject_out[ir] = sum;
        }
    }
#else
    (void) m_; (void) part_; (void) ssg_; (void) done_cnt_;
#endif
}

template <int NG>
static bool ensure_bf16tc_wide_fuse_red_smem(int dev, bool pdl) {
    constexpr size_t sm_bytes = sizeof(GrDownWideSmem<NG>);
    if constexpr (sm_bytes <= 48u * 1024u) {
        (void) dev; (void) pdl;
        return true;
    } else {
        static std::mutex mu;
        static int ok_dev[64][2] = {};
        if (dev < 0 || dev >= 64) return false;
        const int idx = pdl ? 1 : 0;
        std::lock_guard<std::mutex> lk(mu);
        if (ok_dev[dev][idx] != 0) return ok_dev[dev][idx] > 0;
        cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
        int optin = 0;
        bool good = false;
        if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
            optin >= (int) sm_bytes + 1024) {
            cudaError_t err = cudaSuccess;
            if (pdl) {
                err = cudaFuncSetAttribute(gr_down_bf16_tc_wide_fuse_red_kernel<NG, true>,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm_bytes);
                if (err == cudaSuccess) {
                    (void) cudaFuncSetAttribute(gr_down_bf16_tc_wide_fuse_red_kernel<NG, true>,
                                                cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                }
            } else {
                err = cudaFuncSetAttribute(gr_down_bf16_tc_wide_fuse_red_kernel<NG, false>,
                                           cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm_bytes);
                if (err == cudaSuccess) {
                    (void) cudaFuncSetAttribute(gr_down_bf16_tc_wide_fuse_red_kernel<NG, false>,
                                                cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                }
            }
            good = (err == cudaSuccess);
        }
        if (!good) (void) cudaGetLastError();
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&prev_mode);
        ok_dev[dev][idx] = good ? 1 : -1;
        return good;
    }
}

template <int NG>
static bool ensure_bf16tc_wide_down_smem(int dev, bool pdl) {
    constexpr size_t sm_bytes = sizeof(GrDownWideSmem<NG>);
    if constexpr (sm_bytes <= 48u * 1024u) {
        (void) dev; (void) pdl;
        return true;
    } else {
        static std::mutex mu;
        static int ok_dev[64][2] = {};   // 0=unknown, 1=ok, -1=fail
        if (dev < 0 || dev >= 64) return false;
        const int idx = pdl ? 1 : 0;
        std::lock_guard<std::mutex> lk(mu);
        if (ok_dev[dev][idx] != 0) return ok_dev[dev][idx] > 0;
        int optin = 0;
        if (cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess ||
            optin < (int) sm_bytes + 1024) {
            (void) cudaGetLastError();
            ok_dev[dev][idx] = -1;
            return false;
        }
        cudaError_t err = cudaSuccess;
        if (pdl) {
            err = cudaFuncSetAttribute(gr_down_bf16_tc_wide_pdl_kernel<NG>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm_bytes);
            if (err == cudaSuccess) {
                (void) cudaFuncSetAttribute(gr_down_bf16_tc_wide_pdl_kernel<NG>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            }
        } else {
            err = cudaFuncSetAttribute(gr_down_bf16_tc_wide_kernel<NG>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, (int) sm_bytes);
            if (err == cudaSuccess) {
                (void) cudaFuncSetAttribute(gr_down_bf16_tc_wide_kernel<NG>,
                                            cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            }
        }
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            ok_dev[dev][idx] = -1;
            return false;
        }
        ok_dev[dev][idx] = 1;
        return true;
    }
}

template <int BLOCKS_PER_Q8>
__device__ __forceinline__ void gr_q8_tail_wide_n_4w(const GrMultiWide& m, int d0) {
    __shared__ int last;
    __threadfence();
    __syncthreads();
    if (threadIdx.x == 0) {
        unsigned* c = m.q8_cnt + d0 / 32;
        last = atomicAdd(c, 1u) == (unsigned) (BLOCKS_PER_Q8 - 1);
        if (last) atomicExch(c, 0u);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int c0 = (d0 / 32) * 32;
    for (int k = warp; k < m.T; k += 4) {
        const float xi = *reinterpret_cast<const volatile float*>(m.a[k].mixed + c0 + lane);
        float amax = fabsf(xi), sum = xi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t q = q8_1_quant(xi, d, amax);
        GrQ81* y = reinterpret_cast<GrQ81*>(m.a[k].q8_mixed) + c0 / 32;
        y->qs[lane] = q;
        if (lane == 0) y->ds = q8_1_ds(d, sum);
    }
}

// 170-SM BF16TC wide up kernel (STRATA_HC_BF16TC_SM120=1/2, T=9..32, NG=2..4):
// Grid = 256 CTAs (UP8_COLS=8), Block = 128 threads (4 warps), 16.3-24.5 KiB static SMEM (4-6 CTAs/SM!),
// exact 2-way K-split order (0-ULP bit-exact to gr_up_bf16_tc_wide_kernel), single-barrier 4-CTA DSM cluster Q8_1.
template <int NG, bool USE_CLUSTER, bool PDL>
__global__ void __launch_bounds__(128) gr_up_bf16_tc_sm120_wide_kernel(GrMultiWide m_) {
#if STRATA_GR_Q8_TC_SM80
    if constexpr (N == 2048 && HC == 4 && LR == 256) {
        static_assert(!(N == 2048 && HC == 4 && LR == 256) || (UP8_COLS == 8 && UP8_BLOCKS == 256 && (UP8_BLOCKS % 4) == 0), "sm120 BF16TC wide up geometry");
        constexpr int MT = NG * 8;
        struct Ep {
            float p_kh[2][8][HC][UP8_COLS];    // 2,048 B
            float s_mix[MT][UP8_COLS];         // <= 1,024 B (all T <= 32 tokens for single cluster sync)
        };
        union alignas(16) UpSmem {
            alignas(16) uint32_t s_w[4][16][32];   // 8,192 B (XOR-swizzled)
            Ep ep;                                 // <= 3,072 B
        };
        static_assert(sizeof(Ep) <= sizeof(UpSmem::s_w), "sm120 wide up epilogue exceeds s_w");
        __shared__ alignas(16) uint16_t lo_bf[MT][LR];
        __shared__ float rsS[MT][HC];
        __shared__ UpSmem u;

        const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
        const int d0 = blockIdx.x * UP8_COLS;
        const int pair = warp & 1;
        const int kh = warp >> 1;
        const int c0 = pair * 2;
        const int c1 = c0 + 1;
        const int g = lane >> 2;
        const int tig = lane & 3;
        const int t0 = 2 * tig;
        const int t1 = t0 + 1;
        const int ld_r = lane >> 3;
        const int ld_v = lane & 7;
        constexpr int K_HALF = LR / 2;
        const int k_warp = kh * K_HALF;

        const uint16_t* __restrict__ w_up0 = m_.w_up;
        const uint16_t* __restrict__ w_c0 = w_up0 + (size_t) (c0 * N + d0) * LR + k_warp;
        const uint16_t* __restrict__ w_c1 = w_up0 + (size_t) (c1 * N + d0) * LR + k_warp;

        uint4 pref[4];
        pref[0] = ldg_v4(reinterpret_cast<const uint4*>(w_c0 + (size_t) (0 + ld_r) * LR) + ld_v);
        pref[1] = ldg_v4(reinterpret_cast<const uint4*>(w_c0 + (size_t) (4 + ld_r) * LR) + ld_v);
        pref[2] = ldg_v4(reinterpret_cast<const uint4*>(w_c1 + (size_t) (0 + ld_r) * LR) + ld_v);
        pref[3] = ldg_v4(reinterpret_cast<const uint4*>(w_c1 + (size_t) (4 + ld_r) * LR) + ld_v);

        if constexpr (PDL) pdl_wait();
        const GrMultiWide& m = m_;
        const int T = m.T;

        for (int i = t; i < T * HC; i += 128) {
            const int k = i / HC, sc = i - k * HC;
            rsS[k][sc] = m.a[k].rs[sc];
        }
        for (int i = t; i < T * LR; i += 128) {
            const int k = i >> 8, r = i & 255;
            lo_bf[k][r] = __bfloat16_as_ushort(__float2bfloat16_rn(m.a[k].lo[r]));
        }
        __syncthreads();

        float acc[NG][4];
#pragma unroll
        for (int ng = 0; ng < NG; ++ng) {
            acc[ng][0] = 0.0f; acc[ng][1] = 0.0f; acc[ng][2] = 0.0f; acc[ng][3] = 0.0f;
        }

#pragma unroll
        for (int stg = 0; stg < K_HALF; stg += 64) {
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const int sr = ri * 4 + ld_r;
                const int sv = ld_v ^ (sr & 7);
                *reinterpret_cast<uint4*>(&u.s_w[warp][sr][sv * 4]) = pref[ri];
            }
            __syncwarp();
            if (stg + 64 < K_HALF) {
                const uint16_t* __restrict__ wn0 = w_c0 + (stg + 64);
                const uint16_t* __restrict__ wn1 = w_c1 + (stg + 64);
                pref[0] = ldg_v4(reinterpret_cast<const uint4*>(wn0 + (size_t) (0 + ld_r) * LR) + ld_v);
                pref[1] = ldg_v4(reinterpret_cast<const uint4*>(wn0 + (size_t) (4 + ld_r) * LR) + ld_v);
                pref[2] = ldg_v4(reinterpret_cast<const uint4*>(wn1 + (size_t) (0 + ld_r) * LR) + ld_v);
                pref[3] = ldg_v4(reinterpret_cast<const uint4*>(wn1 + (size_t) (4 + ld_r) * LR) + ld_v);
            }
#pragma unroll
            for (int ko = 0; ko < 64; ko += 16) {
                const int u_vec = ko >> 3;
                const int v0 = (u_vec ^ g) * 4 + tig;
                const int v1 = ((u_vec + 1) ^ g) * 4 + tig;
                const int k = k_warp + stg + ko;
                const uint32_t a0 = u.s_w[warp][g][v0];
                const uint32_t a1 = u.s_w[warp][8 + g][v0];
                const uint32_t a2 = u.s_w[warp][g][v1];
                const uint32_t a3 = u.s_w[warp][8 + g][v1];
#pragma unroll
                for (int ng = 0; ng < NG; ++ng) {
                    const int tg = ng * 8 + g;
                    const uint32_t b0 = (tg < T) ? *reinterpret_cast<const uint32_t*>(&lo_bf[tg][k + 2 * tig]) : 0u;
                    const uint32_t b1 = (tg < T) ? *reinterpret_cast<const uint32_t*>(&lo_bf[tg][k + 8 + 2 * tig]) : 0u;
                    gr_mma_bf16_m16n8k16(acc[ng], a0, a1, a2, a3, b0, b1);
                }
            }
            if (stg + 64 < K_HALF) __syncwarp();
        }
        __syncthreads();   // all 4 warps finished reading u.s_w before writing u.ep

#pragma unroll
        for (int ng = 0; ng < NG; ++ng) {
            const int base_t = ng * 8;
            if (base_t >= T) break;
            const int nt_g = min(8, T - base_t);
            if (t0 < nt_g) { u.ep.p_kh[kh][t0][c0][g] = acc[ng][0]; u.ep.p_kh[kh][t0][c1][g] = acc[ng][2]; }
            if (t1 < nt_g) { u.ep.p_kh[kh][t1][c0][g] = acc[ng][1]; u.ep.p_kh[kh][t1][c1][g] = acc[ng][3]; }
            __syncthreads();
            for (int lk = warp; lk < nt_g; lk += 4) {
                const int tk = base_t + lk;
                const int sc = lane >> 3;
                const int dd = lane & 7;
                const int r_idx = sc * N + d0 + dd;
                const float dot = u.ep.p_kh[0][lk][sc][dd] + u.ep.p_kh[1][lk][sc][dd];
                const GrTokWide& a = m.a[tk];
                float rv = a.R[r_idx];
                if (a.apply) {
                    const float gw = 2.0f * sigmoidf_(a.inj_prev[sc] / (float) HC);
                    rv = fmaf(a.bo_prev[d0 + dd], gw, rv);
                    a.R_out[r_idx] = rv;
                }
                const float g0 = (rv * m.w_norm[r_idx] * rsS[tk][sc]) * sigmoidf_(dot);
                const float g1 = __shfl_down_sync(0xffffffffu, g0, 8);
                const float g2 = __shfl_down_sync(0xffffffffu, g0, 16);
                const float g3 = __shfl_down_sync(0xffffffffu, g0, 24);
                if (sc == 0) {
                    float sum = 0.0f;
                    sum += g0; sum += g1; sum += g2; sum += g3;
                    const float mv = sum / (float) HC;
                    a.mixed[d0 + dd] = mv;
                    if constexpr (USE_CLUSTER) u.ep.s_mix[tk][dd] = mv;
                }
            }
            if (ng + 1 < NG && base_t + 8 < T) __syncthreads();
        }

        if constexpr (PDL) pdl_trigger();
        if constexpr (USE_CLUSTER) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
            gr_cl_arrive();
            gr_cl_wait();
            const unsigned rank = gr_cl_rank();
            float xi[NG * 2];
            if (rank == 0u) {
                const unsigned sr = (unsigned) (lane >> 3);
                const int dd = lane & 7;
#pragma unroll
                for (int ti = 0; ti < NG * 2; ++ti) {
                    const int tk = ti * 4 + warp;
                    if (tk < T) {
                        const float* pm = (sr == 0u) ? &u.ep.s_mix[tk][0] : gr_cl_map(&u.ep.s_mix[tk][0], sr);
                        xi[ti] = pm[dd];
                    }
                }
            }
            gr_cl_arrive();
            gr_cl_wait();
            if (rank == 0u) {
#pragma unroll
                for (int ti = 0; ti < NG * 2; ++ti) {
                    const int tk = ti * 4 + warp;
                    if (tk < T) {
                        const float v = xi[ti];
                        float amax = fabsf(v), sum = v;
#pragma unroll
                        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
                        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                        const float d = q8_1_finite(q81_div(amax, 127.0f));
                        const int8_t q = q8_1_quant(v, d, amax);
                        GrQ81* y = reinterpret_cast<GrQ81*>(m.a[tk].q8_mixed) + (d0 / 32);
                        y->qs[lane] = q;
                        if (lane == 0) y->ds = q8_1_ds(d, sum);
                    }
                }
            }
#else
            __trap();
#endif
        } else {
            if (m.a[0].q8_mixed != nullptr) gr_q8_tail_wide_n_4w<4>(m, d0);
        }
    } else {
        (void) m_;
    }
#else
    (void) m_;
#endif
}

template <int NG, bool PDL>
static bool hc_bf16tc_sm120_wide_up_cluster_ok() {
    static std::atomic<int> ok[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int cur = ok[dev].load(std::memory_order_acquire);
    if (cur == 0) {
        cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
        int major = 0, clusters = 0;
        cudaFuncAttributes fa{};
        cudaLaunchConfig_t probe{};
        cudaLaunchAttribute pat[1];
        pat[0].id = cudaLaunchAttributeClusterDimension;
        pat[0].val.clusterDim.x = 4;
        pat[0].val.clusterDim.y = 1;
        pat[0].val.clusterDim.z = 1;
        probe.gridDim = dim3(UP8_BLOCKS, 1, 1);
        probe.blockDim = dim3(128, 1, 1);
        probe.dynamicSmemBytes = 0;
        probe.attrs = pat;
        probe.numAttrs = 1;
        const bool good = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          strata::cc_major_of(major) >= 9 &&
                          cudaFuncGetAttributes(&fa, gr_up_bf16_tc_sm120_wide_kernel<NG, true, PDL>) == cudaSuccess &&
                          fa.ptxVersion >= 90 && fa.binaryVersion >= 90 &&
                          cudaOccupancyMaxActiveClusters(&clusters, gr_up_bf16_tc_sm120_wide_kernel<NG, true, PDL>,
                                                         &probe) == cudaSuccess &&
                          clusters >= 1;
        if (!good) (void) cudaGetLastError();
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&prev_mode);
        cur = good ? 1 : -1;
        ok[dev].store(cur, std::memory_order_release);
    }
    return cur > 0;
}

template <int NG, bool PDL>
static void launch_bf16tc_sm120_wide_up(const GrMultiWide& mw, cudaStream_t st, bool use_cluster) {
    if (use_cluster && mw.a[0].q8_mixed != nullptr && (UP8_BLOCKS % 4 == 0) &&
        hc_bf16tc_sm120_wide_up_cluster_ok<NG, PDL>()) {
        cudaLaunchConfig_t cfg{};
        cudaLaunchAttribute at[2];
        int n_attr = 0;
        at[n_attr].id = cudaLaunchAttributeClusterDimension;
        at[n_attr].val.clusterDim.x = 4;
        at[n_attr].val.clusterDim.y = 1;
        at[n_attr].val.clusterDim.z = 1;
        ++n_attr;
        if constexpr (PDL) {
            if (pdl_scope() && pdl_launch_ok((const void*) gr_up_bf16_tc_sm120_wide_kernel<NG, true, PDL>, st)) {
                at[n_attr].id = cudaLaunchAttributeProgrammaticStreamSerialization;
                at[n_attr].val.programmaticStreamSerializationAllowed = 1;
                ++n_attr;
            }
        }
        cfg.gridDim = dim3(UP8_BLOCKS, 1, 1);
        cfg.blockDim = dim3(128, 1, 1);
        cfg.dynamicSmemBytes = 0;
        cfg.stream = st;
        cfg.attrs = at;
        cfg.numAttrs = n_attr;
        if (cudaLaunchKernelEx(&cfg, gr_up_bf16_tc_sm120_wide_kernel<NG, true, PDL>, mw) == cudaSuccess) {
            return;
        }
        (void) cudaGetLastError();
    }
    if constexpr (PDL) {
        launch_pdl(gr_up_bf16_tc_sm120_wide_kernel<NG, false, true>, dim3(UP8_BLOCKS), dim3(128), 0, st, mw);
    } else {
        gr_up_bf16_tc_sm120_wide_kernel<NG, false, false><<<UP8_BLOCKS, 128, 0, st>>>(mw);
    }
}

template <int NG>
static bool launch_bf16tc_wide_ng(const GrMultiWide& mw, float* part, float* ssg, cudaStream_t st,
                                  unsigned long long* stamp_buf, int stamp_i0, bool pdl) {
    constexpr size_t dyn_sm = (sizeof(GrDownWideSmem<NG>) > 48u * 1024u) ? sizeof(GrDownWideSmem<NG>) : 0u;
    const int sm120_mode = hc_bf16tc_sm120_mode();
    if (sm120_mode > 0) {
        if (unsigned* done_cnt = hc_bf16tc_fuse_done_ptr(st)) {
            const bool use_cl = (sm120_mode == 1);
            const bool sm120_pdl = pdl || pdl_scope();
            bool smem_ok = true;
            if constexpr (dyn_sm > 0u) {
                int dev = 0;
                if (cudaGetDevice(&dev) != cudaSuccess || !ensure_bf16tc_wide_fuse_red_smem<NG>(dev, sm120_pdl)) {
                    (void) cudaGetLastError();
                    smem_ok = false;
                }
            }
            if (smem_ok) {
                record_hc_bf16tc_sm120_dispatch(sm120_mode);
                if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
                if (sm120_pdl) {
                    launch_pdl(gr_down_bf16_tc_wide_fuse_red_kernel<NG, true>, dim3(BF_RG64 + 1, BF_NKC),
                               dim3(THREADS), dyn_sm, st, mw, part, ssg, done_cnt);
                } else {
                    gr_down_bf16_tc_wide_fuse_red_kernel<NG, false><<<dim3(BF_RG64 + 1, BF_NKC), THREADS, dyn_sm, st>>>(
                        mw, part, ssg, done_cnt);
                }
                if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
                if (sm120_pdl) {
                    launch_bf16tc_sm120_wide_up<NG, true>(mw, st, use_cl);
                } else {
                    launch_bf16tc_sm120_wide_up<NG, false>(mw, st, use_cl);
                }
                return cudaGetLastError() == cudaSuccess;
            }
        }
    }
    if (hc_bf16tc_fuse_red_on()) {
        if (unsigned* done_cnt = hc_bf16tc_fuse_done_ptr(st)) {
            bool smem_ok = true;
            if constexpr (dyn_sm > 0u) {
                int dev = 0;
                if (cudaGetDevice(&dev) != cudaSuccess || !ensure_bf16tc_wide_fuse_red_smem<NG>(dev, pdl)) {
                    (void) cudaGetLastError();
                    smem_ok = false;
                }
            }
            if (smem_ok) {
                if (pdl) {
                    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
                    launch_pdl(gr_down_bf16_tc_wide_fuse_red_kernel<NG, true>, dim3(BF_RG64 + 1, BF_NKC), dim3(THREADS),
                               dyn_sm, st, mw, part, ssg, done_cnt);
                    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
                    launch_pdl(gr_up_bf16_tc_wide_pdl_kernel<NG>, dim3(UPM_BLOCKS), dim3(THREADS), 0, st, mw);
                } else {
                    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
                    gr_down_bf16_tc_wide_fuse_red_kernel<NG, false><<<dim3(BF_RG64 + 1, BF_NKC), THREADS, dyn_sm, st>>>(
                        mw, part, ssg, done_cnt);
                    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
                    gr_up_bf16_tc_wide_kernel<NG><<<UPM_BLOCKS, THREADS, 0, st>>>(mw);
                }
                return cudaGetLastError() == cudaSuccess;
            }
        }
    }
    if constexpr (dyn_sm > 0u) {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || !ensure_bf16tc_wide_down_smem<NG>(dev, pdl)) {
            (void) cudaGetLastError();
            return false;
        }
    }
    if (pdl) {
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
        launch_pdl(gr_down_bf16_tc_wide_pdl_kernel<NG>, dim3(BF_RG64 + 1, BF_NKC), dim3(THREADS), dyn_sm, st, mw, part, ssg);
        launch_pdl(gr_part_reduce_bf16_wide_pdl_kernel, dim3(mw.T), dim3(THREADS), 0, st, mw, part, ssg);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
        launch_pdl(gr_up_bf16_tc_wide_pdl_kernel<NG>, dim3(UPM_BLOCKS), dim3(THREADS), 0, st, mw);
    } else {
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
        gr_down_bf16_tc_wide_kernel<NG><<<dim3(BF_RG64 + 1, BF_NKC), THREADS, dyn_sm, st>>>(mw, part, ssg);
        gr_part_reduce_bf16_wide_kernel<<<mw.T, THREADS, 0, st>>>(mw, part, ssg);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
        gr_up_bf16_tc_wide_kernel<NG><<<UPM_BLOCKS, THREADS, 0, st>>>(mw);
    }
    return cudaGetLastError() == cudaSuccess;
}

static bool bf16tc_wide_args_ok(const FusedGrArgs* a, int n_tok, const float* xn_scratch) {
    if (n_tok <= kFusedGrMaxT || a == nullptr || xn_scratch == nullptr) return false;
    if (a[0].q8_down != nullptr || a[0].q8_up != nullptr ||
        a[0].s_down != nullptr || a[0].s_up != nullptr ||
        a[0].w_norm == nullptr || a[0].w_down == nullptr || a[0].w_up == nullptr) return false;
    if (a[0].q8_mixed != nullptr && a[0].q8_cnt == nullptr) return false;
    for (int k = 0; k < n_tok; ++k) {
        const FusedGrArgs& x = a[k];
        if (x.R == nullptr || x.lo == nullptr || x.rs == nullptr || x.mixed == nullptr ||
            (x.w_inject != nullptr && x.inject_out == nullptr) ||
            (x.apply && (x.bo_prev == nullptr || x.inj_prev == nullptr || x.R_out == nullptr))) {
            return false;
        }
        if (k > 0 && (x.w_norm != a[0].w_norm || x.w_down != a[0].w_down || x.w_up != a[0].w_up ||
            x.w_inject != a[0].w_inject || x.eps != a[0].eps ||
            (x.q8_cnt != nullptr && x.q8_cnt != a[0].q8_cnt) ||
            (x.q8_mixed != nullptr) != (a[0].q8_mixed != nullptr))) {
            return false;
        }
    }
    return true;
}

static bool launch_bf16tc_wide(const FusedGrArgs* a, int n_tok, float* xn_scratch, cudaStream_t st,
                               unsigned long long* stamp_buf, int stamp_i0) {
    const int max_t = (STRATA_VERIFY_MAX_T >= 32 && (hc_bf16tc_ng4_on() || hc_bf16tc_sm120_on())) ? 32 : 24;
    if (n_tok > max_t || !bf16tc_wide_args_ok(a, n_tok, xn_scratch)) return false;
    GrMultiWide mw{};
    mw.w_norm = a[0].w_norm;
    mw.w_down = a[0].w_down;
    mw.w_up = a[0].w_up;
    mw.w_inject = a[0].w_inject;
    mw.q8_cnt = a[0].q8_cnt;
    mw.eps = a[0].eps;
    mw.T = n_tok;
    for (int k = 0; k < n_tok; ++k) {
        mw.a[k] = {a[k].R, a[k].R_out, a[k].bo_prev, a[k].inj_prev, a[k].lo, a[k].rs,
                   a[k].inject_out, a[k].mixed, a[k].q8_mixed, a[k].apply ? 1 : 0};
    }
    float* part = xn_scratch;
    float* ssg = xn_scratch + (size_t) n_tok * BF_NKC * PR;
    strata::dispatch::kernel(strata::dispatch::kHc, 40, 0, N, LR, n_tok);
    const bool pdl = hc_bf16tc_pdl_on();
    if (n_tok <= 16) return launch_bf16tc_wide_ng<2>(mw, part, ssg, st, stamp_buf, stamp_i0, pdl);
    if (n_tok <= 24) return launch_bf16tc_wide_ng<3>(mw, part, ssg, st, stamp_buf, stamp_i0, pdl);
#if STRATA_VERIFY_MAX_T >= 32
    return launch_bf16tc_wide_ng<4>(mw, part, ssg, st, stamp_buf, stamp_i0, pdl);
#else
    return false;
#endif
}
#endif

