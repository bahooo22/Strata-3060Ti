// dflash2: verify_kernels_ab
// dflash2 verify: the GDN a/b projection - the STRATA_GDN_AB_Q4W macro, gdn_ab_body and gdn_ab_multi/tiled8/wide_kburst_kernel.

#pragma once

__global__ void gdn_conv_commit_groups_kernel(GdnConvCommitGroups gg, const float* __restrict__ qkv, int C) {
    const int g = (int) blockIdx.y;
    if (g >= gg.n) return;
    const int c = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= C) return;
    const int n = *gg.keep[g];
    if (n <= 0) return;
    float* hist = gg.conv[g];
    const float* qkv_g = qkv + (size_t) gg.first[g] * (size_t) C;
    float seq[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = n + j;
        seq[j] = src < 3 ? hist[c * 3 + src] : qkv_g[(size_t) (src - 3) * C + c];
    }
    hist[c * 3] = seq[0];
    hist[c * 3 + 1] = seq[1];
    hist[c * 3 + 2] = seq[2];
}

#if !defined(__HIPCC__)
__global__ void gdn_conv_commit_groups_kernel(GdnGroups groups, long long conv_off, const float* __restrict__ qkv0, int C) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    const int gi = (int) blockIdx.y;
    const int n = *groups.keep[gi];
    if (n <= 0) return;
    float* hist = groups.state[gi] + conv_off;
    const float* qkv = qkv0 + (size_t) groups.first[gi] * C;
    float seq[3];
#pragma unroll
    for (int j = 0; j < 3; ++j) {
        const int src = n + j;          // the last three of [hist(3) | x_0..x_{n-1}]
        seq[j] = src < 3 ? hist[c * 3 + src] : qkv[(size_t) (src - 3) * C + c];
    }
    hist[c * 3] = seq[0];
    hist[c * 3 + 1] = seq[1];
    hist[c * 3 + 2] = seq[2];
}
#endif  // !__HIPCC__

// `fast` of gdn_ab_body: bit 0 = STRATA_SMALL_UNR bit 1 (gdn_ab_fast).  The q4_lite 2048-wide read (STRATA_Q4_OPT) takes it on CUDA, as before.  A
// HIP q4_lite build compiles it only for the STRATA_RDNA23 cards: there it also needs bit 1 (2), which gdn_ab_fast sets when q4_opt_enabled(), so
// every other AMD card reads a 2048-wide row as a build without the macro did.
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
#define STRATA_GDN_AB_Q4W(fast) (((fast) & 2) != 0)
#else
#define STRATA_GDN_AB_Q4W(fast) ((fast) != 0)
#endif

template <int MAX_T = kVerifyNarrowT, bool EXACT_T = false>
__device__ __forceinline__ void gdn_ab_body(const int bx, const float* __restrict__ x, const uint16_t* __restrict__ wa,
                                                          const uint16_t* __restrict__ wb,
                                                          const float* __restrict__ dt,
                                                          const float* __restrict__ ssm_a, float* __restrict__ gate,
                                                          float* __restrict__ beta, int n, int h_v, int T, int fast = 0) {
    const int row = bx * 2 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= 2 * h_v) return;
    const bool is_beta = row >= h_v;
    const int r = is_beta ? row - h_v : row;
    const uint4* w4 = reinterpret_cast<const uint4*>((is_beta ? wb : wa) + (size_t) r * n);
    float acc[MAX_T];
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) acc[t] = 0.0f;
#ifdef STRATA_Q4_OPT   // qwen4-opt: the q4_lite width (2048, eight passes), the same FMAs in the same order as the loop below
    if (STRATA_GDN_AB_Q4W(fast) && n == 2048) {
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) {
            const int j = lane + 32 * jj;
            const uint4 wv = __ldg(w4 + j);
            const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
            const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
            const float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xffff0000u);
            const float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (!EXACT_T && t >= T) break;
                const float* xt = x + (size_t) t * n;
                const float4 xa = __ldg(reinterpret_cast<const float4*>(xt + j * 8));
                const float4 xb = __ldg(reinterpret_cast<const float4*>(xt + j * 8 + 4));
                float a = acc[t];
                a = fmaf(w0, xa.x, a); a = fmaf(w1, xa.y, a);
                a = fmaf(w2, xa.z, a); a = fmaf(w3, xa.w, a);
                a = fmaf(w4f, xb.x, a); a = fmaf(w5, xb.y, a);
                a = fmaf(w6, xb.z, a); a = fmaf(w7, xb.w, a);
                acc[t] = a;
            }
        }
    } else
#endif
    if (fast != 0 && n == 2560) {
        // BW-DENSE (STRATA_SMALL_UNR bit 1): the same ten passes (j = lane + 32 jj, all < n / 8 = 320) with a constant trip count, so the
        // compiler can issue the weight and activation loads of several passes before the first FMA chain; the same FMAs in the same
        // order (pass ascending, token inside): bitwise the loop below.
#pragma unroll
        for (int jj = 0; jj < 10; ++jj) {
            const int j = lane + 32 * jj;
            const uint4 wv = __ldg(w4 + j);
            const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
            const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
            const float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xffff0000u);
            const float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
            for (int t = 0; t < MAX_T; ++t) {
                if (!EXACT_T && t >= T) break;
                const float* xt = x + (size_t) t * n;
                const float4 xa = __ldg(reinterpret_cast<const float4*>(xt + j * 8));
                const float4 xb = __ldg(reinterpret_cast<const float4*>(xt + j * 8 + 4));
                float a = acc[t];
                a = fmaf(w0, xa.x, a); a = fmaf(w1, xa.y, a);
                a = fmaf(w2, xa.z, a); a = fmaf(w3, xa.w, a);
                a = fmaf(w4f, xb.x, a); a = fmaf(w5, xb.y, a);
                a = fmaf(w6, xb.z, a); a = fmaf(w7, xb.w, a);
                acc[t] = a;
            }
        }
    } else
    for (int j = lane; j < n / 8; j += 32) {
        const uint4 wv = __ldg(w4 + j);
        const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
        const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
        const float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xffff0000u);
        const float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
        for (int t = 0; t < MAX_T; ++t) {
            if (!EXACT_T && t >= T) break;
            const float* xt = x + (size_t) t * n;
            const float4 xa = __ldg(reinterpret_cast<const float4*>(xt + j * 8));
            const float4 xb = __ldg(reinterpret_cast<const float4*>(xt + j * 8 + 4));
            float a = acc[t];
            a = fmaf(w0, xa.x, a); a = fmaf(w1, xa.y, a);
            a = fmaf(w2, xa.z, a); a = fmaf(w3, xa.w, a);
            a = fmaf(w4f, xb.x, a); a = fmaf(w5, xb.y, a);
            a = fmaf(w6, xb.z, a); a = fmaf(w7, xb.w, a);
            acc[t] = a;
        }
    }
#pragma unroll
    for (int t = 0; t < MAX_T; ++t) {
        if (!EXACT_T && t >= T) break;
        float a = acc[t];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane != 0) continue;
        if (is_beta) {
            beta[(size_t) t * h_v + r] = 1.0f / (1.0f + __expf(-a));
        } else {
            const float v = a + dt[r];
            const float sp = v > 20.0f ? v : log1pf(__expf(v));
            gate[(size_t) t * h_v + r] = sp * ssm_a[r];
        }
    }
}

template <int MAX_T = kVerifyNarrowT, bool EXACT_T = false>
__global__ void __launch_bounds__(64) gdn_ab_multi_kernel(const float* __restrict__ x, const uint16_t* __restrict__ wa,
                                                          const uint16_t* __restrict__ wb,
                                                          const float* __restrict__ dt,
                                                          const float* __restrict__ ssm_a, float* __restrict__ gate,
                                                          float* __restrict__ beta, int n, int h_v, int T, int fast) {
    gdn_ab_body<MAX_T, EXACT_T>(blockIdx.x, x, wa, wb, dt, ssm_a, gate, beta, n, h_v, T, fast);
}

__global__ void __launch_bounds__(64) gdn_ab_slots_kernel(const float* x, const uint16_t* wa, const uint16_t* wb,
                                                          const float* dt, const float* ssm, float* gate, float* beta, int heads) {
    const int first = blockIdx.y * 2;
    gdn_ab_body<2, true>(blockIdx.x, x + first * 2048, wa, wb, dt, ssm,
                         gate + first * heads, beta + first * heads, 2048, heads, 2, 1);
}

// Wide tiled-8 GDN alpha/beta fallback (n_embd % 256 != 0): blockIdx.y covers 8-token tiles -> ZERO register spill.
__global__ void __launch_bounds__(64) gdn_ab_tiled8_kernel(const float* __restrict__ x, const uint16_t* __restrict__ wa,
                                                           const uint16_t* __restrict__ wb,
                                                           const float* __restrict__ dt,
                                                           const float* __restrict__ ssm_a, float* __restrict__ gate,
                                                           float* __restrict__ beta, int n, int h_v, int T, int fast) {
    const int t0 = (int) blockIdx.y * 8;
    const int nt = min(8, T - t0);
    if (nt <= 0) return;
    gdn_ab_body<8, false>((int) blockIdx.x, x + (size_t) t0 * n, wa, wb, dt, ssm_a,
                          gate + (size_t) t0 * h_v, beta + (size_t) t0 * h_v, n, h_v, nt, fast);
}

// Wide K-burst GDN alpha/beta kernel (T = 9..64, n % 256 == 0): stages 8*256=2048 floats of X per sync across 4 tokens
// (bank-conflict-free xor-4 float4 SMEM, 100% coalesced global loads) and prefetches 8 BF16 uint4 weight chunks per warp
// in parallel before __syncthreads() (1 barrier total for n=2048). Preserves exact lane-order fmaf chain and warp
// butterfly of gdn_ab_body (0-ULP bit-exact, STACK:0 LOCAL:0 on sm_86/sm_120, portable to sm_75..121 and HIP).
__global__ void __launch_bounds__(256) gdn_ab_wide_kburst_kernel(
    const float* __restrict__ x, const uint16_t* __restrict__ wa, const uint16_t* __restrict__ wb,
    const float* __restrict__ dt, const float* __restrict__ ssm_a, float* __restrict__ gate,
    float* __restrict__ beta, int n, int h_v, int T) {
    constexpr int BM = 8;
    constexpr int BN = 4;
    constexpr int K_CHUNKS = 8;
    __shared__ float4 sX[K_CHUNKS][BN][2][32];   // 32 KiB static SMEM

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;   // 0 .. 7 (1 output row per warp)
    const int lane = tid & 31;
    const int r0 = (int) blockIdx.x * BM;
    const int t0 = (int) blockIdx.y * BN;
    const int total_rows = 2 * h_v;
    const int row = r0 + warp;
    const bool valid_row = row < total_rows;
    const bool is_beta = row >= h_v;
    const int r = is_beta ? (row - h_v) : row;
    const uint4* const w_ptr = valid_row
        ? reinterpret_cast<const uint4*>((is_beta ? wb : wa) + (size_t) r * (size_t) n)
        : nullptr;

    const int n_chunks = n >> 8;
    const int lane_b = lane ^ 4;
    float acc[BN];
#pragma unroll
    for (int it = 0; it < BN; ++it) acc[it] = 0.0f;

    for (int j0 = 0; j0 < n_chunks; j0 += K_CHUNKS) {
        const int kc = min(K_CHUNKS, n_chunks - j0);
        const int tot_f4 = kc * BN * 64;
        for (int idx = tid; idx < tot_f4; idx += 256) {
            const int f4 = idx & 63;
            const int rem = idx >> 6;
            const int bt = rem & (BN - 1);
            const int c = rem >> 2;
            const int tg = t0 + bt;
            const size_t k0 = (size_t) (j0 + c) << 8;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (tg < T) {
                v = __ldg(reinterpret_cast<const float4*>(x + (size_t) tg * (size_t) n + k0) + f4);
            }
            sX[c][bt][f4 & 1][(f4 >> 1) ^ ((f4 & 1) << 2)] = v;
        }
        uint4 wbuf[K_CHUNKS];
#pragma unroll
        for (int c = 0; c < K_CHUNKS; ++c) {
            if (c < kc && w_ptr != nullptr) {
                wbuf[c] = __ldg(w_ptr + (((size_t) (j0 + c) << 5) + (size_t) lane));
            } else {
                wbuf[c] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

#pragma unroll
        for (int c = 0; c < K_CHUNKS; ++c) {
            if (c >= kc) break;
            const uint4 wv = wbuf[c];
            const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
            const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
            const float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xffff0000u);
            const float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
            for (int it = 0; it < BN; ++it) {
                const float4 xa = sX[c][it][0][lane];
                const float4 xb = sX[c][it][1][lane_b];
                float a = acc[it];
                a = fmaf(w0, xa.x, a); a = fmaf(w1, xa.y, a);
                a = fmaf(w2, xa.z, a); a = fmaf(w3, xa.w, a);
                a = fmaf(w4f, xb.x, a); a = fmaf(w5, xb.y, a);
                a = fmaf(w6, xb.z, a); a = fmaf(w7, xb.w, a);
                acc[it] = a;
            }
        }
        if (j0 + K_CHUNKS < n_chunks) __syncthreads();
    }

    if (!valid_row) return;
    const float dt_r = is_beta ? 0.0f : dt[r];
    const float sa_r = is_beta ? 0.0f : ssm_a[r];
#pragma unroll
    for (int it = 0; it < BN; ++it) {
        const int tg = t0 + it;
        if (tg >= T) break;
        float a = acc[it];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
        if (lane == 0) {
            if (is_beta) {
                beta[(size_t) tg * (size_t) h_v + r] = 1.0f / (1.0f + __expf(-a));
            } else {
                const float v = a + dt_r;
                const float sp = v > 20.0f ? v : log1pf(__expf(v));
                gate[(size_t) tg * (size_t) h_v + r] = sp * sa_r;
            }
        }
    }
}
