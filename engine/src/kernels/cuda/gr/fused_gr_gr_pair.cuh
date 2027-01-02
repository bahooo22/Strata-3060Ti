// gr: fused_gr_gr_pair.cuh - GrPair and the streaming kernels

#pragma once

#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__) && CUDART_VERSION >= 13000
// Down and mid use separate z slices. Up stages one set of weights per pair of slices.
struct GrPair { GrMulti slice[2]; };
static_assert(sizeof(GrPair) + 16 <= 32764);
template <int T, int RPW, bool STREAM_W>
__global__ void __launch_bounds__(THREADS, 2)
gr_down_q8_nospill_kernel_pair16(const __grid_constant__ GrPair group, float* __restrict__ part, float* __restrict__ ssg) {
    static_assert(T == 8);
    const GrMulti& m = group.slice[blockIdx.z];
    part += (size_t) blockIdx.z * T * D;
    ssg += (size_t) blockIdx.z * T * D;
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

    auto load_row_q8 = [&](int r_idx, uint32_t* qr, float* dqr) {
        const uint8_t* row = wb + (size_t) (row0 + r_idx) * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B;
#pragma unroll
        for (int s = 0; s < Q8_SPB; ++s) {
            const uint8_t* blk = row + (4 * s + bl) * Q8B;
            dqr[s] = q8_half(q8_ld16(blk));
            qr[s] = q8_ld16(blk + 2 + 4 * sub) | (q8_ld16(blk + 4 + 4 * sub) << 16);
        }
    };

    [[maybe_unused]] uint32_t q_pf[STREAM_W ? 1 : Q8_SPB];
    [[maybe_unused]] float dq_pf[STREAM_W ? 1 : Q8_SPB];
    if constexpr (!STREAM_W) {
        static_assert(RPW == 1, "STREAM_W=false reserved for RPW=1 to guarantee STACK:0");
        if (nrows > 0 && !inj_bf16) load_row_q8(0, q_pf, dq_pf);
    }

    {
        float ssp[P];
#pragma unroll
        for (int k = 0; k < P; ++k) ssp[k] = 0.0f;
        static_assert(Q8_KC / 4 <= THREADS, "one staging chunk a thread");
        if (t < Q8_KC / 4) {
            const int col = kc * Q8_KC + 4 * t;
            const float4 g = __ldg(reinterpret_cast<const float4*>(m.a[0].w_norm + col));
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
                        if (rg == 0) ssp[k] = gr_ssp4_locked(r, GR_SSP_X_FIRST && T == 2);
                        *reinterpret_cast<float4*>(&xs[k][4 * t]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
                    }
                }
            }
        }
        if (rg == 0) {
            const float v = tsum<P>(ssp, lane);
            if (owner) red[warp][tk] = v;
        }
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += red[w][t];
        ssg[t * Q8_NKC + kc] = s;
    }
    if (nrows == 0) return;

    auto compute_row = [&](int r_idx, const uint32_t* qr, const float* dqr) {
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
            } else {
                w = q8_four(qr[s], dqr[s]);
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
            }
        }
        const int prow = inj ? LR + warp : row0 + r_idx;
        const float v = tsum<P>(acc, lane);
        if (owner) part[((size_t) tk * Q8_NKC + kc) * PR + prow] = v;
    };

    if constexpr (!STREAM_W) {
        compute_row(0, q_pf, dq_pf);
    } else {
#pragma unroll 1
        for (int r = 0; r < RPW; ++r) {
            if (r >= nrows) break;
            uint32_t qs[Q8_SPB];
            float dqs[Q8_SPB];
            if (!inj_bf16) load_row_q8(r, qs, dqs);
            compute_row(r, qs, dqs);
        }
    }
}
template <int T>
__global__ void __launch_bounds__(THREADS) gr_mid_q8_tc_q4_fast_kernel_pair16(const __grid_constant__ GrPair group, const float* part, float* ssg) {
    static_assert(T == 8);
    const GrMulti& m = group.slice[blockIdx.z];
    part += (size_t) blockIdx.z * T * D;
    ssg += (size_t) blockIdx.z * T * D;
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
__global__ void __launch_bounds__(2 * THREADS) gr_up_q8_tc_q4_fast_kernel_shared16(const __grid_constant__ GrPair group, const float* part, const float* ssg) {
    static_assert(T == 8 && FROM_MID && CLUSTER_Q8 && THREADS == 256);
    const unsigned z = threadIdx.y;
    const GrMulti& m = group.slice[z];
    part += (size_t) z * T * D;
    ssg += (size_t) z * T * D;
#if STRATA_GR_Q8_TC_SM80
    constexpr int NB_UP = LR / 32;                       // 8
    constexpr int STREAM_BYTES = UP8_COLS * NB_UP * Q8B; // 2176
    constexpr int STREAM_U4 = STREAM_BYTES / 16;         // 136
    union SwMix {
        uint4 w[HC][STREAM_U4];
        float mix[2][T][UP8_COLS];
    };
    // Offset successive token rows by four banks for the four lanes of each MMA group.
    struct Slice {
        alignas(16) int8_t q[T][LR + 16];
        float d[T][NB_UP];
        float rs[T][HC];
        float acc[4][T][HC][UP8_COLS];
    };
    __shared__ Slice slices[2];
    auto& lo_q = slices[z].q;
    auto& lo_d = slices[z].d;
    auto& rsS = slices[z].rs;
    auto& p_acc = slices[z].acc;
    __shared__ alignas(16) SwMix sw;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UP8_COLS;

    // 1. Issue async 16-byte GDDR7 weight DMA BEFORE pdl_wait() (hides gr_mid behind weight DMA!).
    {
        const int lc = warp & 3;
        const int lhalf = warp >> 2;
        const uint4* src4 = reinterpret_cast<const uint4*>(m.a[0].q8_up + (size_t) (lc * N + d0) * NB_UP * Q8B);
        const int u0 = z * 64 + lhalf * 32 + lane;
        cp_async16(&sw.w[lc][u0], src4 + u0);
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

    // A warp writes four pairs of tokens, then a warp reads all four streams for one token.
    p_acc[kh][t0][c0 ^ tig][g] = acc[0]; p_acc[kh][t0][c1 ^ tig][g] = acc[2];
    p_acc[kh][t1][c0 ^ tig][g] = acc[1]; p_acc[kh][t1][c1 ^ tig][g] = acc[3];
    __syncthreads();

    // 4. Epilogue (sw.w is now dead -> sw.mix reuses bytes 0..255 with 0 extra SMEM!)
    if (warp < T) {
        const int tk = warp;
        const int sc = lane >> 3;
        const int dd = lane & 7;
        const int r_idx = sc * N + d0 + dd;
        const int slot = sc ^ (tk >> 1);
        const float dot = (p_acc[0][tk][slot][dd] + p_acc[1][tk][slot][dd]) +
                          (p_acc[2][tk][slot][dd] + p_acc[3][tk][slot][dd]);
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
            sw.mix[z][tk][dd] = mv;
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
        if (rank == z && warp < T) {
            const unsigned sr = (unsigned) (lane >> 3);
            const int dd = lane & 7;
            const float* pm = (sr == rank) ? &sw.mix[z][warp][0] : gr_cl_map(&sw.mix[z][warp][0], sr);
            xi = pm[dd];
        }
        gr_cl_arrive();
        gr_cl_wait();
        if (rank == z && warp < T) {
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

static bool gr_pair16(const FusedGrArgs* a, float* scratch, cudaStream_t st) {
    if constexpr (N != 2048 || HC != 4 || LR != 256 || kFusedGrMaxT != 8) return false;
    constexpr int t = 8;
    if (!a[0].q8_down || !a[0].q8_up || !a[0].q8_cnt ||
        (reinterpret_cast<uintptr_t>(scratch) & 15u) ||
        (reinterpret_cast<uintptr_t>(a[0].q8_up) & 15u) ||
        hc_q8_tc_mode() != 1 || hc_q8_fast_mode() != 0 || fused_gr_hc_soa128_enabled() ||
        hc_q8_up_fast_mode() != 1 || !hc_q8_up_fast_sm80_ok() || !hc_q8_up_fast_cluster_ok<t, true>())
        return false;
    const char* ns = std::getenv("STRATA_GR_DOWN_NOSPILL");
    if (!ns || ns[0] != '1' || std::getenv("STRATA_GR_DOWN_RPW")) return false;
    GrPair args{};
    for (int z = 0; z < 2; ++z) {
        auto& m = args.slice[z];
        m.T = t; m.xn = scratch + (size_t) z * t * D;
        for (int k = 0; k < t; ++k) {
            auto& x = m.a[k];
            x = a[t * z + k];
            if (!x.R || !x.w_norm || !x.lo || !x.rs || !x.mixed || !x.q8_mixed ||
                (x.apply && (!x.R_out || !x.inj_prev || !x.bo_prev)) ||
                ((x.w_inject || x.q8_inject) && !x.inject_out) ||
                x.w_inject != a[0].w_inject || x.w_norm != a[0].w_norm ||
                x.q8_down != a[0].q8_down || x.q8_up != a[0].q8_up ||
                x.q8_inject != a[0].q8_inject || x.w_down != a[0].w_down || x.w_up != a[0].w_up) return false;
        }
        m.a[0].q8_cnt = a[0].q8_cnt;
    }
    float* ssg = scratch + (size_t) t * Q8_NKC * PR;
    cudaLaunchConfig_t cfg{};
    cudaLaunchAttribute attrs[2]{};
    cfg.gridDim = dim3(UP8_BLOCKS);
    cfg.blockDim = dim3(THREADS, 2);
    cfg.stream = st;
    cfg.attrs = attrs;
    attrs[0].id = cudaLaunchAttributeClusterDimension;
    attrs[0].val.clusterDim.x = 4;
    attrs[0].val.clusterDim.y = 1;
    attrs[0].val.clusterDim.z = 1;
    cfg.numAttrs = 1;
    auto up = gr_up_q8_tc_q4_fast_kernel_shared16<t, true, true>;
    if (pdl_scope() && pdl_launch_ok((const void*) up, st)) {
        attrs[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attrs[1].val.programmaticStreamSerializationAllowed = 1;
        ++cfg.numAttrs;
    }
    gr_down_q8_nospill_kernel_pair16<t, 2, true><<<dim3(LR / (WARPS * 2) + 1, Q8_NKC, 2), THREADS, 0, st>>>(args, scratch, ssg);
    gr_mid_q8_tc_q4_fast_kernel_pair16<t><<<dim3(t, 1, 2), THREADS, 0, st>>>(args, scratch, ssg);
    if (cudaGetLastError() != cudaSuccess || cudaLaunchKernelEx(&cfg, up, args, scratch, ssg) != cudaSuccess)
        throw std::runtime_error("GR paired launch failed after residual update");
    return true;
}
#endif

bool gr_pair_image(int device) {
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__) && CUDART_VERSION >= 13000
    int current=-1,cluster=0;
    if(cudaGetDevice(&current)!=cudaSuccess || device!=current ||
       cudaDeviceGetAttribute(&cluster,cudaDevAttrClusterLaunch,device)!=cudaSuccess || !cluster)return false;
    auto supports=[](auto kernel,int threads) {
        cudaFuncAttributes a{};
        if(cudaFuncGetAttributes(&a,kernel)!=cudaSuccess){(void)cudaGetLastError();return false;}
        return a.binaryVersion==120 && a.maxThreadsPerBlock>=threads;
    };
    return supports(gr_down_q8_nospill_kernel_pair16<8,2,true>,THREADS) &&
           supports(gr_mid_q8_tc_q4_fast_kernel_pair16<8>,THREADS) &&
           supports(gr_up_q8_tc_q4_fast_kernel_shared16<8,true,true>,2*THREADS);
#else
    (void)device;
    return false;
#endif
}

bool fused_gr_read_multi(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream, unsigned long long* stamp_buf,
                         int stamp_i0) {
    return fused_gr_read_planned({},a,n_tok,xn_scratch,stream,stamp_buf,stamp_i0);
}

