// gr: gr_r97_wmma_coop_exact_kernel.cuh - fused_gr_coop_exact_r97_kernel

#pragma once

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

