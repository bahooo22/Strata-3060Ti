// gr: STRATA_Q4_OPT q4_lite sm_120 Q4 TC kernels and the w4-hc-t8-fast 0-ULP path (STRATA_HC_Q8_FAST)

#pragma once

#if defined(STRATA_Q4_OPT)
static bool hc_q8_sm120_q4_opt() {
#if defined(__HIPCC__)
    return false;
#else
    if constexpr (N != 2048 || HC != 4 || LR != 256) return false;
    if (!strata::core::q4_opt_enabled()) return false;
    static const int env = [] {
        const char* v = std::getenv("STRATA_HC_Q8_Q4");
        return (v && v[0] != '\0') ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env == 0) return false;
    // REVIEW-NV B2b: the q4 down kernel (gr_down_q8_q4_kernel) and its 4-CTA cluster up read round differently from the released
    // gr_down_q8_fast_kernel + gr_up_q8_tc_kernel, so they are opt-in on every card (STRATA_HC_Q8_Q4=1, or STRATA_HC_Q8_FAST=1|2 for the
    // cluster variant) until a KL run against the current default and the owner's yes.  Unset: the released HC-Q8 read, also on sm_120.
    return env > 0;
#endif
}

// Bit-exact Q8_0 down kernel for q4_lite sm_120 (Q8_KC=1024, Q8_NKC=8, Q8_SPB=8):
// - loads w_norm once (m.a[k].w_norm == m.a[0].w_norm) instead of T times
// - stages PFS in <=4-token chunks to eliminate register spills across T=1..8
// - computes ssp/tsum/red only on rg == 0
// - T<=2 uses RPW=1 (264 CTAs) to saturate 170 SMs; T>=3 uses RPW=2 + STREAM_W (136 CTAs, zero spills)
template <int T, int RPW, bool STREAM_W>
__global__ void __launch_bounds__(THREADS, 2)
gr_down_q8_q4_kernel(GrMulti m, float* __restrict__ part, float* __restrict__ ssg) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int P = pow2_ceil(T);
    constexpr int RG_ = LR / (WARPS * RPW);
    __shared__ __align__(16) float xs[T][Q8_KC];
    __shared__ float red[WARPS][T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / Q8_CPS;
    const bool inj = rg == RG_;
    const bool inj_bf16 = inj && m.a[0].q8_inject == nullptr;
    const int nrows = inj ? (((m.a[0].q8_inject != nullptr || m.a[0].w_inject != nullptr) && warp < HC) ? 1 : 0) : RPW;
    const int row0 = inj ? warp : (rg * WARPS + warp) * RPW;
    const uint8_t* wb = inj ? m.a[0].q8_inject : m.a[0].q8_down;
    const int sub = lane & 7, bl = lane >> 3;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;

    uint32_t q[STREAM_W ? 1 : RPW][STREAM_W ? 1 : Q8_SPB];
    float dq[STREAM_W ? 1 : RPW][STREAM_W ? 1 : Q8_SPB];
    if constexpr (!STREAM_W) {
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            if (r >= nrows || inj_bf16) break;
            const uint8_t* row = wb + (size_t) (row0 + r) * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B;
#pragma unroll
            for (int s = 0; s < Q8_SPB; ++s) {
                const uint8_t* blk = row + (4 * s + bl) * Q8B;
                dq[r][s] = q8_half(q8_ld16(blk));
                q[r][s] = q8_ld16(blk + 2 + 4 * sub) | (q8_ld16(blk + 4 + 4 * sub) << 16);
            }
        }
    }

    float ssp[P];
#pragma unroll
    for (int k = 0; k < P; ++k) ssp[k] = 0.0f;
    static_assert(Q8_KC / 4 <= THREADS, "one staging chunk a thread");
    if (t < Q8_KC / 4) {
        const int col = kc * Q8_KC + 4 * t;
        const float4 gn = __ldg(reinterpret_cast<const float4*>(m.a[0].w_norm + col));
#pragma unroll
        for (int k0 = 0; k0 < T; k0 += 4) {
            constexpr int C_MAX = 4;
            float4 rr[C_MAX], bb[C_MAX];
            float gwk[C_MAX];
#pragma unroll
            for (int j = 0; j < C_MAX; ++j) {
                const int k = k0 + j;
                if (k < T) {
                    const FusedGrArgs& a = m.a[k];
                    rr[j] = *reinterpret_cast<const float4*>(a.R + col);
                    gwk[j] = 0.0f;
                    if (a.apply) {
                        bb[j] = *reinterpret_cast<const float4*>(a.bo_prev + (col - c * N));
                        gwk[j] = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < C_MAX; ++j) {
                const int k = k0 + j;
                if (k < T) {
                    float4 r = rr[j];
                    if (m.a[k].apply) {
                        const float4 b = bb[j];
                        r.x = fmaf(b.x, gwk[j], r.x); r.y = fmaf(b.y, gwk[j], r.y);
                        r.z = fmaf(b.z, gwk[j], r.z); r.w = fmaf(b.w, gwk[j], r.w);
                    }
                    if (rg == 0) ssp[k] = gr_ssp4_locked(r, GR_SSP_X_FIRST && T <= 2);   // locked FMA order matching reference RMS (0-ULP)
                    *reinterpret_cast<float4*>(&xs[k][4 * t]) = make_float4(r.x * gn.x, r.y * gn.y, r.z * gn.z, r.w * gn.w);
                }
            }
        }
    }
    if (rg == 0) {
        const float v = tsum<P>(ssp, lane);
        if (owner) red[warp][tk] = v;
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += red[w][t];
        ssg[t * Q8_NKC + kc] = s;
    }
    if (nrows == 0) {
        pdl_trigger();
        return;
    }

#pragma unroll 1
    for (int r = 0; r < RPW; ++r) {
        if (r >= nrows) break;
        uint32_t qs[STREAM_W ? Q8_SPB : 1];
        float dqs[STREAM_W ? Q8_SPB : 1];
        if constexpr (STREAM_W) {
            if (!inj_bf16) {
                const uint8_t* row = wb + (size_t) (row0 + r) * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B;
#pragma unroll
                for (int s = 0; s < Q8_SPB; ++s) {
                    const uint8_t* blk = row + (4 * s + bl) * Q8B;
                    dqs[s] = q8_half(q8_ld16(blk));
                    qs[s] = q8_ld16(blk + 2 + 4 * sub) | (q8_ld16(blk + 4 + 4 * sub) << 16);
                }
            }
        }
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s) {
            const int v = 32 * (4 * s + bl) + 4 * sub;
            float4 w;
            if (inj_bf16) {
                const uint2 b = *reinterpret_cast<const uint2*>(m.a[0].w_inject + (size_t) row0 * D + (size_t) kc * Q8_KC + v);
                w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
            } else if constexpr (STREAM_W) {
                w = q8_four(qs[s], dqs[s]);
            } else {
                w = q8_four(q[r][s], dq[r][s]);
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
            }
        }
        if (r + 1 == nrows) pdl_trigger();
        const int prow = inj ? LR + warp : row0 + r;
        const float v = tsum<P>(acc, lane);
        if (owner) part[((size_t) tk * Q8_NKC + kc) * PR + prow] = v;
    }
#else
    (void) m; (void) part; (void) ssg;
#endif
}

// Mid kernel for T>=3: 1 CTA per token reduces part + ssg once globally -> rsS, lo_q, lo_d, inject_out
template <int T>
__global__ void __launch_bounds__(THREADS) gr_mid_q8_tc_q4_kernel(GrMulti m, const float* __restrict__ part,
                                                                    float* __restrict__ ssg) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int NB_UP = LR / 32;
    __shared__ float rsS[HC];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int k = blockIdx.x;
    float* mid_rs = ssg + (size_t) T * Q8_NKC;
    float* mid_lod = mid_rs + (size_t) T * HC;
    int8_t* mid_loq = reinterpret_cast<int8_t*>(mid_lod + (size_t) T * NB_UP);

    if (t < HC) {
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + t * Q8_CPS + j];
        const float r = rsqrtf(fmaf(ss, 1.0f / (float) N, m.a[k].eps));
        rsS[t] = r;
        m.a[k].rs[t] = r;
        mid_rs[k * HC + t] = r;
    }
    __syncthreads();

    if (warp < NB_UP) {
        const int b = warp;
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
        float amax = fabsf(xv);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float dx = amax * (1.0f / 127.0f);
        const float inv = dx > 0.0f ? (1.0f / dx) : 0.0f;
        int qv = dx > 0.0f ? __float2int_rn(xv * inv) : 0;
        qv = max(-127, min(127, qv));
        mid_loq[(size_t) k * LR + r] = (int8_t) qv;
        if (lane == 0) mid_lod[k * NB_UP + b] = dx;
    }
    if ((m.a[0].w_inject != nullptr || m.a[0].q8_inject != nullptr) && t < HC) {
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + LR + t];
            sum = fmaf(rsS[c], p, sum);
        }
        m.a[k].inject_out[t] = sum;
    }
#else
    (void) m; (void) part; (void) ssg;
#endif
}

// Up 8-col INT8 TC kernel for q4_lite: T-sized smem + warp-shuffle 4-stream reduction (no g_out smem, 1 fewer barrier)
template <int T, bool FROM_MID>
__global__ void __launch_bounds__(THREADS) gr_up_q8_tc_q4_8_kernel(GrMulti m, const float* __restrict__ part,
                                                                   const float* __restrict__ ssg) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int NB_UP = LR / 32;
    constexpr int STREAM_BYTES = UP8_COLS * NB_UP * Q8B;
    constexpr int STREAM_U4 = STREAM_BYTES / 16;
    __shared__ alignas(16) int8_t lo_q[T][LR];
    __shared__ float lo_d[T][NB_UP];
    __shared__ float rsS[T][HC];
    __shared__ float p_acc[4][HC][T][UP8_COLS];
    __shared__ alignas(16) uint4 s_w[HC][STREAM_U4];

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UP8_COLS;

    {
        const int lc = warp & 3;
        const int lhalf = warp >> 2;
        const uint4* src4 = reinterpret_cast<const uint4*>(m.a[0].q8_up + (size_t) (lc * N + d0) * NB_UP * Q8B);
        for (int u = lhalf * 32 + lane; u < STREAM_U4; u += 64) s_w[lc][u] = __ldg(src4 + u);
    }

    if constexpr (FROM_MID) {
        const float* mid_rs = ssg + (size_t) T * Q8_NKC;
        const float* mid_lod = mid_rs + (size_t) T * HC;
        const int8_t* mid_loq = reinterpret_cast<const int8_t*>(mid_lod + (size_t) T * NB_UP);
        if (t < T * HC) rsS[t / HC][t % HC] = mid_rs[t];
        if (t < T * NB_UP) lo_d[t / NB_UP][t % NB_UP] = mid_lod[t];
        for (int i = t; i < (T * LR) / 4; i += THREADS) {
            const int k = i / (LR / 4), r4 = i - k * (LR / 4);
            *reinterpret_cast<uint32_t*>(&lo_q[k][r4 * 4]) =
                *reinterpret_cast<const uint32_t*>(mid_loq + (size_t) k * LR + r4 * 4);
        }
    } else {
        if (t < T * HC) {
            const int k = t / HC, c = t - k * HC;
            float ss = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + c * Q8_CPS + j];
            const float r = rsqrtf(fmaf(ss, 1.0f / (float) N, m.a[k].eps));
            rsS[k][c] = r;
            if (blockIdx.x == 0) m.a[k].rs[c] = r;
        }
        __syncthreads();
        for (int kb = warp; kb < T * NB_UP; kb += WARPS) {
            const int k = kb / NB_UP;
            const int b = kb - k * NB_UP;
            const int r = b * 32 + lane;
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                float p = 0.0f;
#pragma unroll
                for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
                sum = fmaf(rsS[k][c], p, sum);
            }
            const float x = sum / (float) HC;
            const float xv = x / (1.0f + __expf(-x));
            float amax = fabsf(xv);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float dx = amax * (1.0f / 127.0f);
            const float inv = dx > 0.0f ? (1.0f / dx) : 0.0f;
            int qv = dx > 0.0f ? __float2int_rn(xv * inv) : 0;
            qv = max(-127, min(127, qv));
            lo_q[k][r] = (int8_t) qv;
            if (lane == 0) lo_d[k][b] = dx;
        }
        if (blockIdx.x == 0 && (m.a[0].w_inject != nullptr || m.a[0].q8_inject != nullptr) && t < T * HC) {
            const int k = t / HC, ir = t - k * HC;
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                float p = 0.0f;
#pragma unroll
                for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + LR + ir];
                sum = fmaf(rsS[k][c], p, sum);
            }
            m.a[k].inject_out[ir] = sum;
        }
    }
    __syncthreads();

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
        const uint32_t b0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b * 32 + tig * 4]) : 0u;
        const uint32_t b1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b * 32 + 16 + tig * 4]) : 0u;
        int32_t d[4] = {0, 0, 0, 0};
        gr_mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
        if (t0 < T) {
            const float dx0 = lo_d[t0][b];
            acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
            acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
        }
        if (t1 < T) {
            const float dx1 = lo_d[t1][b];
            acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
            acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
        }
    }

    if (t0 < T) { p_acc[kh][c0][t0][g] = acc[0]; p_acc[kh][c1][t0][g] = acc[2]; }
    if (t1 < T) { p_acc[kh][c0][t1][g] = acc[1]; p_acc[kh][c1][t1][g] = acc[3]; }
    __syncthreads();

    if (warp < T) {
        const int tk = warp;
        const int sc = lane >> 3;
        const int dd = lane & 7;
        const int r_idx = sc * N + d0 + dd;
        const float dot = (p_acc[0][sc][tk][dd] + p_acc[1][sc][tk][dd]) +
                          (p_acc[2][sc][tk][dd] + p_acc[3][sc][tk][dd]);
        const FusedGrArgs& a = m.a[tk];
        float rv = a.R[r_idx];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[sc] / (float) HC);
            rv = fmaf(a.bo_prev[d0 + dd], gw, rv);
            a.R_out[r_idx] = rv;
        }
        const float g0 = (rv * a.w_norm[r_idx] * rsS[tk][sc]) * sigmoidf_(dot);
        const float g1 = __shfl_down_sync(0xffffffffu, g0, 8);
        const float g2 = __shfl_down_sync(0xffffffffu, g0, 16);
        const float g3 = __shfl_down_sync(0xffffffffu, g0, 24);
        if (sc == 0) {
            float sum = 0.0f;
            sum += g0; sum += g1; sum += g2; sum += g3;
            a.mixed[d0 + dd] = sum / (float) HC;
        }
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail_n<4>(m, d0);
#else
    (void) m; (void) part; (void) ssg;
#endif
}

// =================================================================================================
// w4-hc-t8-fast: 0-ULP bit-exact q4_lite sm_120 fast Q8_0 HC up/mid path (STRATA_HC_Q8_FAST=1
// default on sm_120, =0 base, =2 fast without DSM cluster). Zero changes on flash_next or HIP.
//   - Keeps base gr_down_q8_q4_kernel untouched (fastest at T=8 and 0-ULP bit-exact ssg/part).
//   - gr_mid_q8_tc_q4_fast_kernel<T>: pdl_trigger() at entry so gr_up's 256 CTAs launch early and
//     hide all 80 gr_mid launches behind GDDR7 cp.async.cg weight DMA.
//   - gr_up_q8_tc_q4_fast_kernel<T, FROM_MID, CLUSTER_Q8>: cp.async.cg weight prefetch BEFORE
//     pdl_wait(), unrolled (b_even, b_odd) 32-bit aligned SMEM + __funnelshift_r INT8 TC MMA,
//     and 4-CTA DSM cluster Q8_1 epilogue unioned into sw (0 extra SMEM <= 16 KiB, 0 atomics,
//     0 __threadfence(), 0 volatile DRAM readback, 0-ULP bitwise identical to gr_up_q8_tc_q4_8_kernel).
//   - Does NOT call pdl_trigger() at gr_up entry (avoids premature GDN/QSA stall on T=8).
// =================================================================================================
#if !defined(__HIPCC__)
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
__device__ __forceinline__ void gr_cl_arrive() {
    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
}
__device__ __forceinline__ void gr_cl_wait() {
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
}
__device__ __forceinline__ unsigned gr_cl_rank() {
    unsigned r;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(r));
    return r;
}
template <typename U>
__device__ __forceinline__ U* gr_cl_map(U* p, unsigned rank) {
    uint64_t o;
    asm volatile("mapa.u64 %0, %1, %2;\n" : "=l"(o) : "l"((uint64_t) p), "r"(rank));
    return reinterpret_cast<U*>(o);
}
#endif

static int hc_q8_fast_mode() {
    const char* v = std::getenv("STRATA_HC_Q8_FAST");
    if (v != nullptr && v[0] != '\0') return std::atoi(v);
    return hc_q8_sm120_q4_opt() ? 1 : 0;
}

template <int T>
__global__ void __launch_bounds__(THREADS) gr_mid_q8_tc_q4_fast_kernel(GrMulti m, const float* part, float* ssg) {
#if STRATA_GR_Q8_TC_SM80
    pdl_wait();
    pdl_trigger();   // REVIEW-NV S4: wait before trigger
    constexpr int NB_UP = LR / 32;
    __shared__ float rsS[HC];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int k = blockIdx.x;
    float* mid_rs = ssg + (size_t) T * Q8_NKC;
    float* mid_lod = mid_rs + (size_t) T * HC;
    int8_t* mid_loq = reinterpret_cast<int8_t*>(mid_lod + (size_t) T * NB_UP);

    if (t < HC) {
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + t * Q8_CPS + j];
        const float r = rsqrtf(fmaf(ss, 1.0f / (float) N, m.a[k].eps));
        rsS[t] = r;
        m.a[k].rs[t] = r;
        mid_rs[k * HC + t] = r;
    }
    __syncthreads();

    if (warp < NB_UP) {
        const int b = warp;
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
        float amax = fabsf(xv);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float dx = amax * (1.0f / 127.0f);
        const float inv = dx > 0.0f ? (1.0f / dx) : 0.0f;
        int qv = dx > 0.0f ? __float2int_rn(xv * inv) : 0;
        qv = max(-127, min(127, qv));
        mid_loq[(size_t) k * LR + r] = (int8_t) qv;
        if (lane == 0) mid_lod[k * NB_UP + b] = dx;
    }
    if ((m.a[0].w_inject != nullptr || m.a[0].q8_inject != nullptr) && t < HC) {
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + LR + t];
            sum = fmaf(rsS[c], p, sum);
        }
        m.a[k].inject_out[t] = sum;
    }
#else
    (void) m; (void) part; (void) ssg;
#endif
}

template <int T, bool FROM_MID, bool CLUSTER_Q8>
__global__ void __launch_bounds__(THREADS) gr_up_q8_tc_q4_fast_kernel(GrMulti m, const float* part, const float* ssg) {
#if STRATA_GR_Q8_TC_SM80
    constexpr int NB_UP = LR / 32;                       // 8
    constexpr int STREAM_BYTES = UP8_COLS * NB_UP * Q8B; // 2176
    constexpr int STREAM_U4 = STREAM_BYTES / 16;         // 136
    union SwMix {
        uint4 w[HC][STREAM_U4];
        float mix[T][UP8_COLS];
    };
    __shared__ alignas(16) int8_t lo_q[T][LR];
    __shared__ float lo_d[T][NB_UP];
    __shared__ float rsS[T][HC];
    __shared__ float p_acc[4][HC][T][UP8_COLS];
    __shared__ alignas(16) SwMix sw;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UP8_COLS;

    // 1. Issue async 16-byte GDDR7 weight DMA BEFORE pdl_wait() (hides gr_mid behind weight DMA!).
    {
        const int lc = warp & 3;
        const int lhalf = warp >> 2;
        const uint4* src4 = reinterpret_cast<const uint4*>(m.a[0].q8_up + (size_t) (lc * N + d0) * NB_UP * Q8B);
        const int u0 = lhalf * 32 + lane;
        cp_async16(&sw.w[lc][u0], src4 + u0);
        cp_async16(&sw.w[lc][u0 + 64], src4 + u0 + 64);
        if (u0 + 128 < STREAM_U4) cp_async16(&sw.w[lc][u0 + 128], src4 + u0 + 128);
        cp_async_commit();
    }

    pdl_wait();

    // 2. Load mid_* (or compute for T<=2) in parallel with in-flight cp.async weight DMA.
    if constexpr (FROM_MID) {
        const float* mid_rs = ssg + (size_t) T * Q8_NKC;
        const float* mid_lod = mid_rs + (size_t) T * HC;
        const int8_t* mid_loq = reinterpret_cast<const int8_t*>(mid_lod + (size_t) T * NB_UP);
        if (t < T * HC) rsS[t / HC][t % HC] = mid_rs[t];
        if (t < T * NB_UP) lo_d[t / NB_UP][t % NB_UP] = mid_lod[t];
        for (int i = t; i < (T * LR) / 4; i += THREADS) {
            const int k = i / (LR / 4), r4 = i - k * (LR / 4);
            *reinterpret_cast<uint32_t*>(&lo_q[k][r4 * 4]) =
                *reinterpret_cast<const uint32_t*>(mid_loq + (size_t) k * LR + r4 * 4);
        }
    } else {
        if (t < T * HC) {
            const int k = t / HC, c = t - k * HC;
            float ss = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + c * Q8_CPS + j];
            const float r = rsqrtf(fmaf(ss, 1.0f / (float) N, m.a[k].eps));
            rsS[k][c] = r;
            if (blockIdx.x == 0) m.a[k].rs[c] = r;
        }
        __syncthreads();
        for (int kb = warp; kb < T * NB_UP; kb += WARPS) {
            const int k = kb / NB_UP;
            const int b = kb - k * NB_UP;
            const int r = b * 32 + lane;
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                float p = 0.0f;
#pragma unroll
                for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
                sum = fmaf(rsS[k][c], p, sum);
            }
            const float x = sum / (float) HC;
            const float xv = x / (1.0f + __expf(-x));
            float amax = fabsf(xv);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float dx = amax * (1.0f / 127.0f);
            const float inv = dx > 0.0f ? (1.0f / dx) : 0.0f;
            int qv = dx > 0.0f ? __float2int_rn(xv * inv) : 0;
            qv = max(-127, min(127, qv));
            lo_q[k][r] = (int8_t) qv;
            if (lane == 0) lo_d[k][b] = dx;
        }
        if (blockIdx.x == 0 && (m.a[0].w_inject != nullptr || m.a[0].q8_inject != nullptr) && t < T * HC) {
            const int k = t / HC, ir = t - k * HC;
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                float p = 0.0f;
#pragma unroll
                for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + LR + ir];
                sum = fmaf(rsS[k][c], p, sum);
            }
            m.a[k].inject_out[ir] = sum;
        }
    }
    cp_async_wait0();
    __syncthreads();

    // 3. Unrolled (b_even, b_odd) 32-bit aligned SMEM loads + __funnelshift_r INT8 TC MMA.
    const int pair = warp & 1;
    const int kh = warp >> 1;
    const int c0 = pair * 2;
    const int c1 = c0 + 1;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;

    const uint8_t* w0 = reinterpret_cast<const uint8_t*>(sw.w[c0]) + (size_t) g * NB_UP * Q8B;
    const uint8_t* w1 = reinterpret_cast<const uint8_t*>(sw.w[c1]) + (size_t) g * NB_UP * Q8B;
    const int b0 = kh * 2;
    const int b1 = b0 + 1;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    // b0 (even): (b0 * 34) % 4 == 0
    {
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w0 + b0 * Q8B);
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w1 + b0 * Q8B);
        const float dw0 = q8_half(p0[0] & 0xffffu);
        const float dw1 = q8_half(p1[0] & 0xffffu);
        const uint32_t a0 = __funnelshift_r(p0[tig], p0[tig + 1], 16);
        const uint32_t a2 = __funnelshift_r(p0[4 + tig], p0[5 + tig], 16);
        const uint32_t a1 = __funnelshift_r(p1[tig], p1[tig + 1], 16);
        const uint32_t a3 = __funnelshift_r(p1[4 + tig], p1[5 + tig], 16);
        const uint32_t bv0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b0 * 32 + tig * 4]) : 0u;
        const uint32_t bv1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b0 * 32 + 16 + tig * 4]) : 0u;
        int32_t d[4] = {0, 0, 0, 0};
        gr_mma_s8_m16n8k32(d, a0, a1, a2, a3, bv0, bv1);
        if (t0 < T) {
            const float dx0 = lo_d[t0][b0];
            acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
            acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
        }
        if (t1 < T) {
            const float dx1 = lo_d[t1][b0];
            acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
            acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
        }
    }
    // b1 (odd): (b1 * 34 - 2) % 4 == 0 -> qs are naturally 32-bit aligned (zero funnelshift!)
    {
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w0 + b1 * Q8B - 2);
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w1 + b1 * Q8B - 2);
        const float dw0 = q8_half(p0[0] >> 16);
        const float dw1 = q8_half(p1[0] >> 16);
        const uint32_t a0 = p0[1 + tig];
        const uint32_t a2 = p0[5 + tig];
        const uint32_t a1 = p1[1 + tig];
        const uint32_t a3 = p1[5 + tig];
        const uint32_t bv0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b1 * 32 + tig * 4]) : 0u;
        const uint32_t bv1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_q[g][b1 * 32 + 16 + tig * 4]) : 0u;
        int32_t d[4] = {0, 0, 0, 0};
        gr_mma_s8_m16n8k32(d, a0, a1, a2, a3, bv0, bv1);
        if (t0 < T) {
            const float dx0 = lo_d[t0][b1];
            acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
            acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
        }
        if (t1 < T) {
            const float dx1 = lo_d[t1][b1];
            acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
            acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
        }
    }

    if (t0 < T) { p_acc[kh][c0][t0][g] = acc[0]; p_acc[kh][c1][t0][g] = acc[2]; }
    if (t1 < T) { p_acc[kh][c0][t1][g] = acc[1]; p_acc[kh][c1][t1][g] = acc[3]; }
    __syncthreads();

    // 4. Epilogue (sw.w is now dead -> sw.mix reuses bytes 0..255 with 0 extra SMEM!)
    if (warp < T) {
        const int tk = warp;
        const int sc = lane >> 3;
        const int dd = lane & 7;
        const int r_idx = sc * N + d0 + dd;
        const float dot = (p_acc[0][sc][tk][dd] + p_acc[1][sc][tk][dd]) +
                          (p_acc[2][sc][tk][dd] + p_acc[3][sc][tk][dd]);
        const FusedGrArgs& a = m.a[tk];
        float rv = a.R[r_idx];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[sc] / (float) HC);
            rv = fmaf(a.bo_prev[d0 + dd], gw, rv);
            a.R_out[r_idx] = rv;
        }
        const float wn = a.w_norm[r_idx];
        const float g0 = (rv * wn * rsS[tk][sc]) * sigmoidf_(dot);
        const float g1 = __shfl_down_sync(0xffffffffu, g0, 8);
        const float g2 = __shfl_down_sync(0xffffffffu, g0, 16);
        const float g3 = __shfl_down_sync(0xffffffffu, g0, 24);
        if (sc == 0) {
            float sum = 0.0f;
            sum += g0; sum += g1; sum += g2; sum += g3;
            const float mv = sum / (float) HC;
            a.mixed[d0 + dd] = mv;
            if constexpr (CLUSTER_Q8) sw.mix[tk][dd] = mv;
        }
    }

    // 5. Q8_1 epilogue: 4-CTA DSM cluster (zero __threadfence, zero atomics, zero DRAM readback).
    // Trigger next kernel (router or dense proj) AFTER weight DMA + INT8 TC MMAs finish, overlapping
    // its launch + weight prefetch with our DSM cluster sync & Q8_1 store.
    pdl_trigger();
    if constexpr (CLUSTER_Q8) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        gr_cl_arrive();
        gr_cl_wait();
        const unsigned rank = gr_cl_rank();
        float xi = 0.0f;
        if (rank == 0u && warp < T) {
            const unsigned sr = (unsigned) (lane >> 3);
            const int dd = lane & 7;
            const float* pm = (sr == 0u) ? &sw.mix[warp][0] : gr_cl_map(&sw.mix[warp][0], sr);
            xi = pm[dd];
        }
        gr_cl_arrive();
        gr_cl_wait();
        if (rank == 0u && warp < T) {
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float d = q8_1_finite(q81_div(amax, 127.0f));
            const int8_t q = q8_1_quant(xi, d, amax);
            GrQ81* y = reinterpret_cast<GrQ81*>(m.a[warp].q8_mixed) + (d0 / 32);
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
#else
        __trap();   // guarded on host by binaryVersion >= 90 && ptxVersion >= 90
#endif
    } else {
        if (m.a[0].q8_mixed != nullptr) gr_q8_tail_n<4>(m, d0);
    }
#else
    (void) m; (void) part; (void) ssg;
#endif
}

template <int T, bool FROM_MID>
static bool gr_up_q4_cluster_ok() {
    static std::atomic<int> ok[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int cur = ok[dev].load(std::memory_order_acquire);
    if (cur == 0) {
        int major = 0, clusters = 0;
        cudaFuncAttributes fa{};
        cudaLaunchConfig_t probe{};
        cudaLaunchAttribute pat[1];
        pat[0].id = cudaLaunchAttributeClusterDimension;
        pat[0].val.clusterDim.x = 4;
        pat[0].val.clusterDim.y = 1;
        pat[0].val.clusterDim.z = 1;
        probe.gridDim = dim3(UP8_BLOCKS, 1, 1);
        probe.blockDim = dim3(THREADS, 1, 1);
        probe.dynamicSmemBytes = 0;
        probe.attrs = pat;
        probe.numAttrs = 1;
        const bool good = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          strata::cc_major_of(major) >= 9 &&
                          cudaFuncGetAttributes(&fa, gr_up_q8_tc_q4_fast_kernel<T, FROM_MID, true>) == cudaSuccess &&
                          fa.ptxVersion >= 90 && fa.binaryVersion >= 90 &&
                          cudaOccupancyMaxActiveClusters(&clusters, gr_up_q8_tc_q4_fast_kernel<T, FROM_MID, true>,
                                                         &probe) == cudaSuccess &&
                          clusters >= 1;
        (void) cudaGetLastError();
        cur = good ? 1 : -1;
        ok[dev].store(cur, std::memory_order_release);
    }
    return cur > 0;
}

template <int T, bool FROM_MID>
static void launch_gr_up_q4_fast(const GrMulti& m, const float* part, const float* ssg, cudaStream_t st,
                                 bool use_cluster) {
    if (use_cluster && m.a[0].q8_mixed != nullptr && (UP8_BLOCKS % 4 == 0) && gr_up_q4_cluster_ok<T, FROM_MID>()) {
        cudaLaunchConfig_t cfg{};
        cudaLaunchAttribute at[2];
        int n_attr = 0;
        at[n_attr].id = cudaLaunchAttributeClusterDimension;
        at[n_attr].val.clusterDim.x = 4;
        at[n_attr].val.clusterDim.y = 1;
        at[n_attr].val.clusterDim.z = 1;
        ++n_attr;
        if (pdl_scope() && pdl_launch_ok((const void*) gr_up_q8_tc_q4_fast_kernel<T, FROM_MID, true>, st)) {
            at[n_attr].id = cudaLaunchAttributeProgrammaticStreamSerialization;
            at[n_attr].val.programmaticStreamSerializationAllowed = 1;
            ++n_attr;
        }
        cfg.gridDim = dim3(UP8_BLOCKS, 1, 1);
        cfg.blockDim = dim3(THREADS, 1, 1);
        cfg.dynamicSmemBytes = 0;
        cfg.stream = st;
        cfg.attrs = at;
        cfg.numAttrs = n_attr;
        if (cudaLaunchKernelEx(&cfg, gr_up_q8_tc_q4_fast_kernel<T, FROM_MID, true>, m, part, ssg) == cudaSuccess) {
            return;
        }
        (void) cudaGetLastError();
    }
    launch_pdl(gr_up_q8_tc_q4_fast_kernel<T, FROM_MID, false>, dim3(UP8_BLOCKS), dim3(THREADS), 0, st, m, part, ssg);
}
#endif
#endif
