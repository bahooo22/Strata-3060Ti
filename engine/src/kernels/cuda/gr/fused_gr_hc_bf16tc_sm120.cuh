// gr: fused_gr_hc_bf16tc_sm120.cuh - hc_bf16tc_sm120 mode

#pragma once

static int hc_bf16tc_sm120_mode() {
#if defined(__HIPCC__)
    return 0;
#else
    if constexpr (N != 2048 || HC != 4 || LR != 256) return 0;
    int mode = g_bf16tc_sm120_override;
    if (mode < 0) {
        const char* v = std::getenv("STRATA_HC_BF16TC_SM120");
        if (v == nullptr || v[0] == '\0') return 0;
        mode = std::atoi(v);
    }
    if (mode < 1 || mode > 2) return 0;
    if (!hc_bf16tc_native_on()) return 0;
    if ((size_t) BF_NKC * (size_t) (PR + BF_RG64 + 1) > (size_t) D) return 0;
    if ((BF_RG64 + 1) > 32 || HC > BF_NB || (UP8_BLOCKS % 4) != 0) return 0;
    return mode;
#endif
}

static bool hc_bf16tc_sm120_on() { return hc_bf16tc_sm120_mode() > 0; }

#if !defined(__HIPCC__)
static std::atomic<unsigned long long> g_hc_bf16tc_sm120_hits{0};
static std::atomic<int> g_hc_bf16tc_sm120_last_mode{0};
static void record_hc_bf16tc_sm120_dispatch(int mode) noexcept {
    static std::atomic<bool> registered{false};
    if (!registered.exchange(true, std::memory_order_relaxed)) {
        std::atexit([]() {
            const unsigned long long h = g_hc_bf16tc_sm120_hits.load(std::memory_order_relaxed);
            if (h > 0) {
                std::fprintf(stderr, "[fused_gr] hc_bf16tc_sm120 dispatch summary: mode=%d hits=%llu\n",
                             g_hc_bf16tc_sm120_last_mode.load(std::memory_order_relaxed), h);
            }
        });
    }
    g_hc_bf16tc_sm120_last_mode.store(mode, std::memory_order_relaxed);
    g_hc_bf16tc_sm120_hits.fetch_add(1, std::memory_order_relaxed);
}
#endif

#if !defined(__HIPCC__)
static unsigned* hc_bf16tc_fuse_done_ptr(cudaStream_t st) {
    static std::mutex mu;
    static unsigned* g_cnt[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(mu);
    if (g_cnt[dev] != nullptr) return g_cnt[dev];
    cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        return nullptr;
    }
    unsigned* p = nullptr;
    constexpr size_t kDoneCntWords = 1024u;   // 32 cache lines (stride 32), covers rg = 0..31
    if (cudaMalloc((void**) &p, kDoneCntWords * sizeof(unsigned)) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    if (cudaMemset(p, 0, kDoneCntWords * sizeof(unsigned)) != cudaSuccess || cudaStreamSynchronize(0) != cudaSuccess) {
        (void) cudaGetLastError();
        cudaFree(p);
        return nullptr;
    }
    g_cnt[dev] = p;
    return p;
}
#endif

template <int T, bool PDL>
__global__ void __launch_bounds__(THREADS) gr_down_bf16_tc_fuse_red_kernel(
    GrMulti m_, float* part_, float* ssg_, unsigned* done_cnt_) {
#if STRATA_GR_Q8_TC_SM80
    __shared__ alignas(16) uint16_t xs_bf[8][BF_KC];
    __shared__ float red_b[8][BF_NB];
    __shared__ alignas(16) uint32_t s_w[WARPS][16][BF_SW_STRIDE];
    __shared__ float p_acc[WARPS][8][16];
    __shared__ int s_is_last;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / BF_CPS;
    const bool inj = (rg == BF_RG64);
    const int ld_r = lane >> 3;
    const int ld_v = lane & 7;
    constexpr int K_PER_WARP = BF_KC / WARPS;
    const int k_start = warp * K_PER_WARP;
    const uint16_t* __restrict__ w_kc = m_.a[0].w_down + (size_t) kc * BF_KC + k_start;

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

    const GrMulti m = m_;
    float* __restrict__ part = part_;
    float* __restrict__ ssg = ssg_;
    unsigned* __restrict__ done_cnt = done_cnt_;
    float* const ssg_rg = ssg + (size_t) rg * (size_t) T * (size_t) BF_NKC;

    for (int kb = warp; kb < T * BF_NB; kb += WARPS) {
        const int k = kb / BF_NB;
        const int b = kb - k * BF_NB;
        const FusedGrArgs& a = m.a[k];
        const int col = kc * BF_KC + b * 32 + lane;
        float r = a.R[col];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
            r = fmaf(a.bo_prev[col - c * N], gw, r);
        }
        const float ss_blk = warp_sum(r * r);
        if (lane == 0) red_b[k][b] = ss_blk;
        const float xv = r * a.w_norm[col];
        xs_bf[k][b * 32 + lane] = __bfloat16_as_ushort(__float2bfloat16_rn(xv));
    }
    __syncthreads();
    if (t < T) {
        float s = 0.0f;
#pragma unroll
        for (int b = 0; b < BF_NB; ++b) s += red_b[t][b];
        ssg_rg[(size_t) t * BF_NKC + kc] = s;
    }

    if (inj) {
        if (m.a[0].w_inject == nullptr) {
            if constexpr (PDL) pdl_trigger();
            return;
        }
        if (warp < HC) {
            const int r = warp;
            const uint16_t* wr = m.a[0].w_inject + (size_t) r * D + (size_t) kc * BF_KC;
            float acc[T];
#pragma unroll
            for (int k = 0; k < T; ++k) acc[k] = 0.0f;
            for (int b = 0; b < BF_NB; ++b) {
                const float wv = __uint_as_float((uint32_t) __ldg(wr + b * 32 + lane) << 16);
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const float xv = __uint_as_float((uint32_t) xs_bf[k][b * 32 + lane] << 16);
                    acc[k] = fmaf(wv, xv, acc[k]);
                }
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float v = warp_sum(acc[k]);
                if (lane == 0) part[((size_t) k * BF_NKC + kc) * PR + LR + r] = v;
            }
        }
    } else {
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
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int ko = 0; ko < K_PER_WARP; ko += 16) {
                const int u0 = (ko >> 1) + tig;
                const uint32_t a0 = s_w[warp][g][u0];
                const uint32_t a1 = s_w[warp][8 + g][u0];
                const uint32_t a2 = s_w[warp][g][u0 + 4];
                const uint32_t a3 = s_w[warp][8 + g][u0 + 4];
                const uint32_t b0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&xs_bf[g][k_start + ko + 2 * tig]) : 0u;
                const uint32_t b1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&xs_bf[g][k_start + ko + 8 + 2 * tig]) : 0u;
                gr_mma_bf16_m16n8k16(acc, a0, a1, a2, a3, b0, b1);
            }
            if (t0 < T) { p_acc[warp][t0][g] = acc[0]; p_acc[warp][t0][8 + g] = acc[2]; }
            if (t1 < T) { p_acc[warp][t1][g] = acc[1]; p_acc[warp][t1][8 + g] = acc[3]; }
            __syncthreads();
            for (int idx = t; idx < T * 16; idx += THREADS) {
                const int tk = idx >> 4;
                const int lr = idx & 15;
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < WARPS; ++w) sum += p_acc[w][tk][lr];
                part[((size_t) tk * BF_NKC + kc) * PR + r_base + lr] = sum;
            }
            if (tile < 3) __syncthreads();
        }
    }

    // Flush every thread's global writes to L2 before atomic release; last CTA for this rg reduces in exact order.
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
        const float rv = rsqrtf(ss / (float) N + m.a[k].eps);
        red_b[k][sc] = rv;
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
                sum = fmaf(red_b[k][cs], pv, sum);
            }
            const float x = sum / (float) HC;
            m.a[k].lo[r] = x / (1.0f + __expf(-x));
        }
    } else {
        for (int idx = t; idx < T * HC; idx += THREADS) {
            const int k = idx / HC;
            const int ir = idx - k * HC;
            const int r = LR + ir;
            if (m.a[k].w_inject == nullptr) continue;
            float sum = 0.0f;
#pragma unroll
            for (int cs = 0; cs < HC; ++cs) {
                float pv = 0.0f;
#pragma unroll
                for (int j = 0; j < BF_CPS; ++j) {
                    pv += __ldcg(&part[((size_t) k * BF_NKC + cs * BF_CPS + j) * PR + r]);
                }
                sum = fmaf(red_b[k][cs], pv, sum);
            }
            m.a[k].inject_out[ir] = sum;
        }
    }
#else
    (void) m_; (void) part_; (void) ssg_; (void) done_cnt_;
#endif
}

template <int T>
__global__ void __launch_bounds__(THREADS) gr_down_bf16_tc_pdl_kernel(GrMulti m_, float* part_, float* ssg_) {
#if STRATA_GR_Q8_TC_SM80
    __shared__ alignas(16) uint16_t xs_bf[8][BF_KC];
    __shared__ float red_b[8][BF_NB];
    __shared__ alignas(16) uint32_t s_w[WARPS][16][BF_SW_STRIDE];
    __shared__ float p_acc[WARPS][8][16];

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / BF_CPS;
    const bool inj = (rg == BF_RG64);
    const int ld_r = lane >> 3;
    const int ld_v = lane & 7;
    constexpr int K_PER_WARP = BF_KC / WARPS;
    const int k_start = warp * K_PER_WARP;
    const uint16_t* __restrict__ w_kc = m_.a[0].w_down + (size_t) kc * BF_KC + k_start;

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
    const GrMulti m = m_;
    float* __restrict__ part = part_;
    float* __restrict__ ssg = ssg_;

    for (int kb = warp; kb < T * BF_NB; kb += WARPS) {
        const int k = kb / BF_NB;
        const int b = kb - k * BF_NB;
        const FusedGrArgs& a = m.a[k];
        const int col = kc * BF_KC + b * 32 + lane;
        float r = a.R[col];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
            r = fmaf(a.bo_prev[col - c * N], gw, r);
        }
        const float ss_blk = warp_sum(r * r);
        if (rg == 0 && lane == 0) red_b[k][b] = ss_blk;
        const float xv = r * a.w_norm[col];
        xs_bf[k][b * 32 + lane] = __bfloat16_as_ushort(__float2bfloat16_rn(xv));
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
#pragma unroll
        for (int b = 0; b < BF_NB; ++b) s += red_b[t][b];
        ssg[(size_t) t * BF_NKC + kc] = s;
    }

    if (inj) {
        if (m.a[0].w_inject != nullptr && warp < HC) {
            const int r = warp;
            const uint16_t* wr = m.a[0].w_inject + (size_t) r * D + (size_t) kc * BF_KC;
            float acc[T];
#pragma unroll
            for (int k = 0; k < T; ++k) acc[k] = 0.0f;
            for (int b = 0; b < BF_NB; ++b) {
                const float wv = __uint_as_float((uint32_t) __ldg(wr + b * 32 + lane) << 16);
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const float xv = __uint_as_float((uint32_t) xs_bf[k][b * 32 + lane] << 16);
                    acc[k] = fmaf(wv, xv, acc[k]);
                }
            }
#pragma unroll
            for (int k = 0; k < T; ++k) {
                const float v = warp_sum(acc[k]);
                if (lane == 0) part[((size_t) k * BF_NKC + kc) * PR + LR + r] = v;
            }
        }
        pdl_trigger();
        return;
    }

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
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int ko = 0; ko < K_PER_WARP; ko += 16) {
            const int u0 = (ko >> 1) + tig;
            const uint32_t a0 = s_w[warp][g][u0];
            const uint32_t a1 = s_w[warp][8 + g][u0];
            const uint32_t a2 = s_w[warp][g][u0 + 4];
            const uint32_t a3 = s_w[warp][8 + g][u0 + 4];
            const uint32_t b0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&xs_bf[g][k_start + ko + 2 * tig]) : 0u;
            const uint32_t b1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&xs_bf[g][k_start + ko + 8 + 2 * tig]) : 0u;
            gr_mma_bf16_m16n8k16(acc, a0, a1, a2, a3, b0, b1);
        }
        if (t0 < T) { p_acc[warp][t0][g] = acc[0]; p_acc[warp][t0][8 + g] = acc[2]; }
        if (t1 < T) { p_acc[warp][t1][g] = acc[1]; p_acc[warp][t1][8 + g] = acc[3]; }
        __syncthreads();
        for (int idx = t; idx < T * 16; idx += THREADS) {
            const int tk = idx >> 4;
            const int lr = idx & 15;
            float sum = 0.0f;
#pragma unroll
            for (int w = 0; w < WARPS; ++w) sum += p_acc[w][tk][lr];
            part[((size_t) tk * BF_NKC + kc) * PR + r_base + lr] = sum;
        }
        if (tile < 3) __syncthreads();
    }
    pdl_trigger();
#else
    (void) m_; (void) part_; (void) ssg_;
#endif
}

template <int T>
__global__ void __launch_bounds__(THREADS) gr_part_reduce_bf16_pdl_kernel(GrMulti m_, const float* part_,
                                                                          const float* ssg_) {
#if !defined(__HIPCC__)
    pdl_wait();
    const GrMulti m = m_;
    const float* STRATA_PDL_RESTRICT part = part_;
    const float* STRATA_PDL_RESTRICT ssg = ssg_;
    const int k = blockIdx.x;
    const int t = threadIdx.x;
    __shared__ float rs_s[HC];
    if (t < HC) {
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < BF_CPS; ++j) ss += ssg[(size_t) k * BF_NKC + t * BF_CPS + j];
        const float r = rsqrtf(ss / (float) N + m.a[k].eps);
        rs_s[t] = r;
        m.a[k].rs[t] = r;
    }
    __syncthreads();
    for (int r = t; r < PR; r += THREADS) {
        if (r >= LR && m.a[k].w_inject == nullptr) continue;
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

template <int T>
__global__ void __launch_bounds__(THREADS) gr_up_bf16_tc_pdl_kernel(GrMulti m_) {
#if STRATA_GR_Q8_TC_SM80
    __shared__ alignas(16) uint16_t lo_bf[8][LR];
    __shared__ float rsS[T][HC];
    __shared__ alignas(16) uint32_t s_w[WARPS][16][BF_SW_STRIDE];
    __shared__ float g_out[T][HC][UPM_COLS];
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
        const uint16_t* __restrict__ w_stg0 = m_.a[0].w_up + (size_t) r_base * LR + k_warp;
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            const uint4* src4 = reinterpret_cast<const uint4*>(w_stg0 + (size_t) (ri * 4 + ld_r) * LR);
            pref[ri] = ldg_v4(src4 + ld_v);
        }
    }

    pdl_wait();
    const GrMulti m = m_;

    if (t < T * HC) {
        const int k = t / HC, sc = t - k * HC;
        rsS[k][sc] = m.a[k].rs[sc];
    }
    for (int i = t; i < T * LR; i += THREADS) {
        const int k = i / LR, r = i - k * LR;
        lo_bf[k][r] = __bfloat16_as_ushort(__float2bfloat16_rn(m.a[k].lo[r]));
    }
    __syncthreads();

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
    for (int stg = 0; stg < K_HALF; stg += 64) {
#pragma unroll
        for (int ri = 0; ri < 4; ++ri) {
            *reinterpret_cast<uint4*>(&s_w[warp][ri * 4 + ld_r][ld_v * 4]) = pref[ri];
        }
        __syncwarp();
        if (stg + 64 < K_HALF) {
            const uint16_t* __restrict__ w_next = m.a[0].w_up + (size_t) r_base * LR + (k_warp + stg + 64);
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
            const uint32_t b0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_bf[g][k + 2 * tig]) : 0u;
            const uint32_t b1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_bf[g][k + 8 + 2 * tig]) : 0u;
            gr_mma_bf16_m16n8k16(acc, a0, a1, a2, a3, b0, b1);
        }
    }

    if (kh == 1) {
        if (t0 < T) { p1[c][t0][g] = acc[0]; p1[c][t0][8 + g] = acc[2]; }
        if (t1 < T) { p1[c][t1][g] = acc[1]; p1[c][t1][8 + g] = acc[3]; }
    }
    __syncthreads();

    // Stage exact up logit into g_out so all 256 threads can execute 100% coalesced 64B R/R_out/bo_prev/w_norm accesses.
    if (kh == 0) {
        if (t0 < T) {
            g_out[t0][c][g] = acc[0] + p1[c][t0][g];
            g_out[t0][c][8 + g] = acc[2] + p1[c][t0][8 + g];
        }
        if (t1 < T) {
            g_out[t1][c][g] = acc[1] + p1[c][t1][g];
            g_out[t1][c][8 + g] = acc[3] + p1[c][t1][8 + g];
        }
    }
    __syncthreads();

    for (int idx = t; idx < T * HC * UPM_COLS; idx += THREADS) {
        const int col = idx & 15;
        const int sc = (idx >> 4) & 3;
        const int tk = idx >> 6;
        const FusedGrArgs& a = m.a[tk];
        const int rr = sc * N + d0 + col;
        float rv = a.R[rr];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[sc] / (float) HC);
            rv = fmaf(a.bo_prev[d0 + col], gw, rv);
            a.R_out[rr] = rv;
        }
        g_out[tk][sc][col] = (rv * a.w_norm[rr] * rsS[tk][sc]) * sigmoidf_(g_out[tk][sc][col]);
    }
    __syncthreads();

    for (int i = t; i < T * UPM_COLS; i += THREADS) {
        const int k = i / UPM_COLS, col = i - k * UPM_COLS;
        float sum = 0.0f;
#pragma unroll
        for (int sc = 0; sc < HC; ++sc) sum += g_out[k][sc][col];
        m.a[k].mixed[d0 + col] = sum / (float) HC;
    }
    if (m.a[0].q8_mixed != nullptr) gr_q8_tail(m, d0);
    pdl_trigger();
#else
    (void) m_;
#endif
}

