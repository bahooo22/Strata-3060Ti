// gr: R97 (HIP) 0-ULP exact-FP32 single-pass Q8_0 read - exact kernels and launchers

#pragma once

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
// ---- R9700 (gfx1201, wave32) 0-ULP single-pass T = 1..16 exact-FP32 Q8_0 Hyper-Connections ----
// Zero-spill, low-VGPR (<=64 VGPRs, 16 KB LDS -> 24 waves/CU) exact-FP32 single-pass T=1..16 Q8_0 HC.
// Tiles Q8_KC (1024) in 256-float LDS slices (xs[T][256] = <=16 KB) inside the same kc chunk so every
// sum and FMA order matches gr_down_q8_kernel / gr_up_q8_kernel bit-for-bit (0.000000 ULP).
struct GrContigR97 {
    FusedGrArgs a0;
    bool has_inj;
    bool want_q8;
};

__device__ __forceinline__ GrContigR97 gr_advance_tok(GrContigR97 g, int t0) {
    constexpr size_t kQ8RowBytes = (size_t) (N / 32) * 36u;
    g.a0.R     += (size_t) t0 * D;
    g.a0.mixed += (size_t) t0 * N;
    g.a0.lo    += (size_t) t0 * LR;
    g.a0.rs    += (size_t) t0 * HC;
    if (g.a0.apply) {
        g.a0.R_out    += (size_t) t0 * D;
        g.a0.bo_prev  += (size_t) t0 * N;
        g.a0.inj_prev += (size_t) t0 * HC;
    }
    if (g.has_inj && g.a0.inject_out != nullptr) g.a0.inject_out += (size_t) t0 * HC;
    if (g.want_q8 && g.a0.q8_mixed != nullptr)
        g.a0.q8_mixed = reinterpret_cast<uint8_t*>(g.a0.q8_mixed) + (size_t) t0 * kQ8RowBytes;
    return g;
}
// The kernels below are for the Qwen4 q4_lite geometry only. In any other geometry (Flash-Next default build,
// HY4, ...) fused_gr_q8_r97_exact returns false before any launch, so they still compile there but never run.
constexpr bool kR97GrGeom = (N == 2048 && HC == 4 && LR == 256);

__device__ __forceinline__ uint32_t gr_r97_ld32_u(const uint8_t* p) {
    uint32_t v;
    __builtin_memcpy(&v, p, 4);
    return v;
}

template <int K0, int T, int KTILE>
__device__ __forceinline__ void gr_r97_fma4_lds(float* __restrict__ acc, float4 w,
                                                const float (&xs)[T][KTILE], int v_tile) {
    auto one = [&](int k, float& a) {
        const float4 x = *reinterpret_cast<const float4*>(&xs[k][v_tile]);
        a = fmaf(w.x, x.x, a); a = fmaf(w.y, x.y, a);
        a = fmaf(w.z, x.z, a); a = fmaf(w.w, x.w, a);
    };
    if constexpr (K0 + 0 < T) one(K0 + 0, acc[K0 + 0]);
    if constexpr (K0 + 1 < T) one(K0 + 1, acc[K0 + 1]);
    if constexpr (K0 + 2 < T) one(K0 + 2, acc[K0 + 2]);
    if constexpr (K0 + 3 < T) one(K0 + 3, acc[K0 + 3]);
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (K0 + 0 < T) asm volatile("" : "+v"(acc[K0 + 0]));
    if constexpr (K0 + 1 < T) asm volatile("" : "+v"(acc[K0 + 1]));
    if constexpr (K0 + 2 < T) asm volatile("" : "+v"(acc[K0 + 2]));
    if constexpr (K0 + 3 < T) asm volatile("" : "+v"(acc[K0 + 3]));
#endif
}

template <int K0, int T>
__device__ __forceinline__ void gr_r97_up_fma4(float* __restrict__ acc, const float4* __restrict__ w,
                                               const float (&lo)[T][LR], int lane) {
    auto one = [&](int k, float& a) {
#pragma unroll
        for (int s = 0; s < Q8_UPS; ++s) {
            const int v = 4 * lane + 128 * s;
            if (v < LR) {
                const float4 x = *reinterpret_cast<const float4*>(&lo[k][v]);
                a = fmaf(w[s].x, x.x, a); a = fmaf(w[s].y, x.y, a);
                a = fmaf(w[s].z, x.z, a); a = fmaf(w[s].w, x.w, a);
            }
        }
    };
    if constexpr (K0 + 0 < T) one(K0 + 0, acc[K0 + 0]);
    if constexpr (K0 + 1 < T) one(K0 + 1, acc[K0 + 1]);
    if constexpr (K0 + 2 < T) one(K0 + 2, acc[K0 + 2]);
    if constexpr (K0 + 3 < T) one(K0 + 3, acc[K0 + 3]);
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (K0 + 0 < T) asm volatile("" : "+v"(acc[K0 + 0]));
    if constexpr (K0 + 1 < T) asm volatile("" : "+v"(acc[K0 + 1]));
    if constexpr (K0 + 2 < T) asm volatile("" : "+v"(acc[K0 + 2]));
    if constexpr (K0 + 3 < T) asm volatile("" : "+v"(acc[K0 + 3]));
#endif
}

template <int K0, int T>
__device__ __forceinline__ void gr_r97_ssp4(float* __restrict__ ssp, const GrContigR97& g,
                                            int c, int col, bool apply) {
    auto one = [&](int k, float& dst) {
        float4 r = *reinterpret_cast<const float4*>(g.a0.R + (size_t) k * D + col);
        if (apply) {
            const float gw = 2.0f * sigmoidf_(g.a0.inj_prev[(size_t) k * HC + c] / (float) HC);
            const float4 b = *reinterpret_cast<const float4*>(g.a0.bo_prev + (size_t) k * N + (col - c * N));
            r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
            r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
        }
        dst += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
    };
    if constexpr (K0 + 0 < T) one(K0 + 0, ssp[K0 + 0]);
    if constexpr (K0 + 1 < T) one(K0 + 1, ssp[K0 + 1]);
    if constexpr (K0 + 2 < T) one(K0 + 2, ssp[K0 + 2]);
    if constexpr (K0 + 3 < T) one(K0 + 3, ssp[K0 + 3]);
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (K0 + 0 < T) asm volatile("" : "+v"(ssp[K0 + 0]));
    if constexpr (K0 + 1 < T) asm volatile("" : "+v"(ssp[K0 + 1]));
    if constexpr (K0 + 2 < T) asm volatile("" : "+v"(ssp[K0 + 2]));
    if constexpr (K0 + 3 < T) asm volatile("" : "+v"(ssp[K0 + 3]));
#endif
}

template <int T, bool WIDE = false>
__global__ void __launch_bounds__(THREADS, 2) gr_down_q8_r97_kernel(GrContigR97 g,
                                                                    float* __restrict__ part,
                                                                    float* __restrict__ ssg_w,
                                                                    int n_chunks = 1) {
    int rg = (int) blockIdx.x;
    if constexpr (WIDE) {
        rg = (int) blockIdx.x / n_chunks;
        const int ch = (int) blockIdx.x - rg * n_chunks;
        const int t0 = ch * 16;
        g = gr_advance_tok(g, t0);
        part  += (size_t) t0 * Q8_NKC * PR;
        ssg_w += (size_t) t0 * Q8_NKC * WARPS;
    } else {
        (void) n_chunks;
    }
    constexpr int P = pow2_ceil(T);
    constexpr int RPW = 2;                   // 2 rows/warp -> 16 rows/CTA -> 17 x 8 = 136 CTAs (~2.1 CTAs/CU, 2x less R+bo+xs traffic!)
    constexpr int RG_ = LR / (WARPS * RPW);  // 256 / 16 = 16 (+ 1 inj = 17)
    constexpr int KTILE = 256;               // 256 floats/tile -> xs[16][256] = 16 KB LDS (fits 3 CTAs/CU!)
    constexpr int NTILES = Q8_KC / KTILE;    // 1024 / 256 = 4 tiles per kc chunk
    static_assert(!kR97GrGeom || (Q8_KC % KTILE == 0 && (KTILE / 4) <= THREADS), "r97 down tile geometry");
    __shared__ __align__(16) float xs[T][KTILE];

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int kc = blockIdx.y, c = kc / Q8_CPS;
    const bool inj = rg == RG_;
    const bool inj_bf16 = inj && g.a0.q8_inject == nullptr;
    const bool active_r0 = inj ? (g.has_inj && warp < HC) : true;
    const bool active_r1 = !inj;
    const int row0 = inj ? warp : (rg * (WARPS * RPW) + warp);
    const int row1 = row0 + WARPS;
    const uint8_t* wb = inj ? g.a0.q8_inject : g.a0.q8_down;
    const uint8_t* row_base0 = (active_r0 && !inj_bf16)
        ? (wb + (size_t) row0 * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B) : nullptr;
    const uint8_t* row_base1 = active_r1
        ? (wb + (size_t) row1 * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B) : nullptr;
    const int sub = lane & 7, bl = lane >> 3;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;
    const bool apply = g.a0.apply;

    float acc0[P], acc1[P];
#pragma unroll
    for (int k = 0; k < P; ++k) { acc0[k] = 0.0f; acc1[k] = 0.0f; }

#pragma unroll 1
    for (int ti = 0; ti < NTILES; ++ti) {
        const int base_off = ti * KTILE;
        const int col0 = kc * Q8_KC + base_off;
        for (int idx = t; idx < T * (KTILE / 4); idx += THREADS) {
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
            *reinterpret_cast<float4*>(&xs[k][4 * i4]) = make_float4(r.x * gn.x, r.y * gn.y, r.z * gn.z, r.w * gn.w);
        }
        __syncthreads();
        if (active_r0) {
#pragma unroll 1
            for (int s = 0; s < 2; ++s) {
                const int s_glob = ti * 2 + s;
                const int v_tile = 32 * (4 * s + bl) + 4 * sub;
                float4 w0;
                if (inj_bf16) {
                    const uint2 b = *reinterpret_cast<const uint2*>(
                        g.a0.w_inject + (size_t) row0 * D + (size_t) kc * Q8_KC + base_off + v_tile);
                    w0 = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                     __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
                } else {
                    const uint8_t* blk = row_base0 + (4 * s_glob + bl) * Q8B;
                    const uint32_t q = gr_r97_ld32_u(blk + 2 + 4 * sub);
                    w0 = q8_four(q, q8_half(q8_ld16(blk)));
                }
                gr_r97_fma4_lds<0,  T, KTILE>(acc0, w0, xs, v_tile);
                gr_r97_fma4_lds<4,  T, KTILE>(acc0, w0, xs, v_tile);
                gr_r97_fma4_lds<8,  T, KTILE>(acc0, w0, xs, v_tile);
                gr_r97_fma4_lds<12, T, KTILE>(acc0, w0, xs, v_tile);
                if (active_r1) {
                    const uint8_t* blk1 = row_base1 + (4 * s_glob + bl) * Q8B;
                    const uint32_t q1 = gr_r97_ld32_u(blk1 + 2 + 4 * sub);
                    const float4 w1 = q8_four(q1, q8_half(q8_ld16(blk1)));
                    gr_r97_fma4_lds<0,  T, KTILE>(acc1, w1, xs, v_tile);
                    gr_r97_fma4_lds<4,  T, KTILE>(acc1, w1, xs, v_tile);
                    gr_r97_fma4_lds<8,  T, KTILE>(acc1, w1, xs, v_tile);
                    gr_r97_fma4_lds<12, T, KTILE>(acc1, w1, xs, v_tile);
                }
            }
        }
        __syncthreads();
    }

    if (active_r0) {
        const int prow0 = inj ? LR + warp : row0;
        const float v0 = tsum<P>(acc0, lane);
        if (owner) part[((size_t) tk * Q8_NKC + kc) * PR + prow0] = v0;
    }
    if (active_r1) {
        const float v1 = tsum<P>(acc1, lane);
        if (owner) part[((size_t) tk * Q8_NKC + kc) * PR + row1] = v1;
    }

    if (rg == 0) {
        float ssp_self[P];
#pragma unroll
        for (int k = 0; k < P; ++k) ssp_self[k] = 0.0f;
        for (int i = t; i < Q8_KC / 4; i += THREADS) {
            const int col = kc * Q8_KC + 4 * i;
            gr_r97_ssp4<0,  T>(ssp_self, g, c, col, apply);
            gr_r97_ssp4<4,  T>(ssp_self, g, c, col, apply);
            gr_r97_ssp4<8,  T>(ssp_self, g, c, col, apply);
            gr_r97_ssp4<12, T>(ssp_self, g, c, col, apply);
        }
        const float v = tsum<P>(ssp_self, lane);
        if (owner) ssg_w[((size_t) tk * Q8_NKC + kc) * WARPS + warp] = v;
    }
}

template <int T>
__global__ void __launch_bounds__(THREADS) gr_mid_q8_r97_kernel(GrContigR97 g,
                                                                const float* __restrict__ part,
                                                                const float* __restrict__ ssg_w) {
    const int t = threadIdx.x, k = blockIdx.x;
    __shared__ float rsS[HC];
    if (t < HC) {
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) {
            const size_t base = ((size_t) k * Q8_NKC + (size_t) t * Q8_CPS + j) * WARPS;
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) s += ssg_w[base + w];
            ss += s;
        }
        const float r = rsqrtf(ss / (float) N + g.a0.eps);
        rsS[t] = r;
        g.a0.rs[(size_t) k * HC + t] = r;
    }
    __syncthreads();
    for (int r = t; r < PR; r += THREADS) {
        if (r >= LR && !g.has_inj) continue;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
            sum = fmaf(rsS[c], p, sum);
        }
        if (r < LR) {
            const float x = sum / (float) HC;
            g.a0.lo[(size_t) k * LR + r] = x / (1.0f + __expf(-x));
        } else {
            g.a0.inject_out[(size_t) k * HC + (r - LR)] = sum;
        }
    }
}

template <int T, bool WIDE = false>
__global__ void __launch_bounds__(512, 1) gr_up_q8_r97_kernel(GrContigR97 g, int n_chunks = 1) {
    constexpr int P = pow2_ceil(T);
    constexpr int U_THREADS = 512;
    constexpr int U_WARPS = 16;
    constexpr int U_COLS = 32;
    constexpr int RPW_U = HC * U_COLS / U_WARPS;  // 4 * 32 / 16 = 8 rows/warp
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float rsS[T][HC];
    __shared__ float gout[T][HC][U_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    int d_blk = (int) blockIdx.x;
    if constexpr (WIDE) {
        d_blk = (int) blockIdx.x / n_chunks;
        const int ch = (int) blockIdx.x - d_blk * n_chunks;
        g = gr_advance_tok(g, ch * 16);
    } else {
        (void) n_chunks;
    }
    const int d0 = d_blk * U_COLS;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;
    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        rsS[k][c] = g.a0.rs[(size_t) k * HC + c];
    }
    for (int i = t; i < T * LR; i += U_THREADS) {
        const int k = i / LR, r = i - k * LR;
        lo[k][r] = g.a0.lo[(size_t) k * LR + r];
    }
    __syncthreads();
    const bool apply = g.a0.apply;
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
        float rv = 0.0f, wn = 0.0f, bo = 0.0f, ip = 0.0f;
        if (owner) {
            rv = g.a0.R[(size_t) tk * D + idx];
            wn = g.a0.w_norm[idx];
            if (apply) {
                bo = g.a0.bo_prev[(size_t) tk * N + d0 + dd];
                ip = g.a0.inj_prev[(size_t) tk * HC + c];
            }
        }
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
        gr_r97_up_fma4<0,  T>(acc, w, lo, lane);
        gr_r97_up_fma4<4,  T>(acc, w, lo, lane);
        gr_r97_up_fma4<8,  T>(acc, w, lo, lane);
        gr_r97_up_fma4<12, T>(acc, w, lo, lane);
        const float mine = tsum<P>(acc, lane);
        if (owner) {
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                g.a0.R_out[(size_t) tk * D + idx] = rv;
            }
            const float x = rv * wn * rsS[tk][c];
            gout[tk][c][dd] = x * sigmoidf_(mine);
        }
    }
    __syncthreads();
    if (warp < T) {
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) sum += gout[warp][c][lane];
        const float xi = sum / (float) HC;
        g.a0.mixed[(size_t) warp * N + d0 + lane] = xi;
        if (g.want_q8) {
            float amax = fabsf(xi), qsum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
            const float d = q8_1_finite(q81_div(amax, 127.0f));
            const int8_t q = q8_1_quant(xi, d, amax);
            GrQ81* y = reinterpret_cast<GrQ81*>(g.a0.q8_mixed) + (size_t) warp * (N / 32) + d_blk;
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, qsum);
        }
    }
}

template <int T>
static void launch_gr_q8_r97_t(const GrContigR97& g, float* part, float* ssg_w, cudaStream_t st,
                               unsigned long long* stamp_buf, int stamp_i0) {
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
    gr_down_q8_r97_kernel<T><<<dim3(LR / (WARPS * 2) + 1, Q8_NKC), THREADS, 0, st>>>(g, part, ssg_w);
    gr_mid_q8_r97_kernel<T><<<T, THREADS, 0, st>>>(g, part, ssg_w);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
    gr_up_q8_r97_kernel<T><<<N / 32, 512, 0, st>>>(g);
}

static bool fused_gr_q8_r97_exact_can_run(const FusedGrArgs* a, int n_tok, void* stream) {
    if constexpr (!kR97GrGeom) {
        (void) a; (void) n_tok; (void) stream;
        return false;
    }
    if (n_tok < 1 || n_tok > kFusedGrWideT || a == nullptr) return false;
    if (a[0].q8_down == nullptr || a[0].q8_up == nullptr || a[0].lo == nullptr) return false;
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
    if (hc_soa128_lookup(a[0].q8_down) != 0 || hc_soa128_lookup(a[0].q8_up) != 0) return false;
#endif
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
    if (g_wide_gr_scr[dev].u_buf == nullptr) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone)
            wide_gr_ensure_scratch(dev);
    }
    return g_wide_gr_scr[dev].u_buf != nullptr;
}

static bool fused_gr_q8_r97_exact(const FusedGrArgs* a, int n_tok, void* stream,
                                  unsigned long long* stamp_buf, int stamp_i0, bool* out_q8) {
    if constexpr (!kR97GrGeom) {
        (void) a; (void) n_tok; (void) stream; (void) stamp_buf; (void) stamp_i0; (void) out_q8;
        return false;
    }
    if (n_tok < 1 || n_tok > 16 || a == nullptr) return false;
    if (!fused_gr_q8_r97_exact_can_run(a, n_tok, stream)) return false;
    const bool has_inj = (a[0].q8_inject != nullptr || a[0].w_inject != nullptr) && a[0].inject_out != nullptr;
    const bool want_q8 = a[0].q8_mixed != nullptr;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    cudaStream_t st = (cudaStream_t) stream;
    WideGrScratch& scr = g_wide_gr_scr[dev];
    if (scr.u_buf == nullptr) return false;
    // u_buf holds kFusedGrWideT * D = 524,288 floats; part (16 * Q8_NKC * PR = 66,560) + ssg_w (16 * Q8_NKC * WARPS = 2,048) fits easily.
    float* part = scr.u_buf;
    float* ssg_w = scr.u_buf + (size_t) 16 * Q8_NKC * PR;
    GrContigR97 g{a[0], has_inj, want_q8};
    switch (n_tok) {
        case 1:  launch_gr_q8_r97_t<1> (g, part, ssg_w, st, stamp_buf, stamp_i0); break;
        case 2:  launch_gr_q8_r97_t<2> (g, part, ssg_w, st, stamp_buf, stamp_i0); break;
        case 3:  launch_gr_q8_r97_t<3> (g, part, ssg_w, st, stamp_buf, stamp_i0); break;
        case 4:  launch_gr_q8_r97_t<4> (g, part, ssg_w, st, stamp_buf, stamp_i0); break;
        case 5:  launch_gr_q8_r97_t<5> (g, part, ssg_w, st, stamp_buf, stamp_i0); break;
        case 6:  launch_gr_q8_r97_t<6> (g, part, ssg_w, st, stamp_buf, stamp_i0); break;
        case 7:  launch_gr_q8_r97_t<7> (g, part, ssg_w, st, stamp_buf, stamp_i0); break;
        case 8:  launch_gr_q8_r97_t<8> (g, part, ssg_w, st, stamp_buf, stamp_i0); break;
        case 9:  launch_gr_q8_r97_t<9> (g, part, ssg_w, st, stamp_buf, stamp_i0); break;
        case 10: launch_gr_q8_r97_t<10>(g, part, ssg_w, st, stamp_buf, stamp_i0); break;
        case 11: launch_gr_q8_r97_t<11>(g, part, ssg_w, st, stamp_buf, stamp_i0); break;
        case 12: launch_gr_q8_r97_t<12>(g, part, ssg_w, st, stamp_buf, stamp_i0); break;
        case 13: launch_gr_q8_r97_t<13>(g, part, ssg_w, st, stamp_buf, stamp_i0); break;
        case 14: launch_gr_q8_r97_t<14>(g, part, ssg_w, st, stamp_buf, stamp_i0); break;
        case 15: launch_gr_q8_r97_t<15>(g, part, ssg_w, st, stamp_buf, stamp_i0); break;
        case 16: launch_gr_q8_r97_t<16>(g, part, ssg_w, st, stamp_buf, stamp_i0); break;
        default: return false;
    }
    if (out_q8) *out_q8 = want_q8;
    return true;
}

static bool fused_gr_q8_r97_exact_wide(const FusedGrArgs* a, int n_tok, void* stream,
                                       unsigned long long* stamp_buf, int stamp_i0, bool* out_q8) {
    if constexpr (!kR97GrGeom) {
        (void) a; (void) n_tok; (void) stream; (void) stamp_buf; (void) stamp_i0; (void) out_q8;
        return false;
    }
    if (n_tok <= 16 || n_tok > kFusedGrWideT || a == nullptr) return false;
    if (!fused_gr_q8_r97_exact_can_run(a, n_tok, stream)) return false;
    const bool has_inj = (a[0].q8_inject != nullptr || a[0].w_inject != nullptr) && a[0].inject_out != nullptr;
    const bool want_q8 = a[0].q8_mixed != nullptr;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    cudaStream_t st = (cudaStream_t) stream;
    WideGrScratch& scr = g_wide_gr_scr[dev];
    if (scr.u_buf == nullptr) return false;
    const int n_chunks = n_tok / 16;
    const int T_full = n_chunks * 16;
    const int rem = n_tok - T_full;
    float* part  = scr.u_buf;
    float* ssg_w = scr.u_buf + (size_t) T_full * Q8_NKC * PR;
    GrContigR97 g{a[0], has_inj, want_q8};
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
    gr_down_q8_r97_kernel<16, true><<<dim3((unsigned) ((LR / (WARPS * 2) + 1) * n_chunks), (unsigned) Q8_NKC), THREADS, 0, st>>>(g, part, ssg_w, n_chunks);
    gr_mid_q8_r97_kernel<16><<<(unsigned) T_full, THREADS, 0, st>>>(g, part, ssg_w);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
    gr_up_q8_r97_kernel<16, true><<<(unsigned) ((N / 32) * n_chunks), 512, 0, st>>>(g, n_chunks);
    if (rem > 0) {
        bool q8_rem = false;
        if (!fused_gr_q8_r97_exact(a + T_full, rem, stream, nullptr, 0, &q8_rem)) return false;
    }
    if (out_q8) *out_q8 = want_q8;
    return cudaGetLastError() == cudaSuccess;
}
#endif
