// gr: gr_wide_q8_block_kernels.cuh - WideGrQ81Block, scratch and the q8 down/norm kernels

#pragma once


constexpr int kWideDownKS = 8;

struct WideGrScratch {
    uint8_t* xn_q8 = nullptr;   // kFusedGrWideT * (D / 32) * 36
    uint8_t* lo_q8 = nullptr;   // kFusedGrWideT * (LR / 32) * 36
    float* u_buf = nullptr;     // kFusedGrWideT * D
    float* down_part = nullptr; // kWideDownKS * kFusedGrWideT * LR
    uint32_t* bar = nullptr;    // 64 uint32s (4 cache-line-isolated monotonic barrier counters for fused_gr_coop_r97_kernel)
    uint32_t* bar_exact = nullptr; // 64 uint32s (separate barrier bank for fused_gr_coop_exact_r97_kernel — #10247)
    bool attempted = false;
};
WideGrScratch g_wide_gr_scr[64];

static void wide_gr_ensure_scratch(int dev) {
    if (dev < 0 || dev >= 64) return;
    WideGrScratch& s = g_wide_gr_scr[dev];
    if (s.xn_q8 != nullptr || s.attempted) return;
    s.attempted = true;
    const size_t b_xn = (size_t) kFusedGrWideT * (size_t) (D / 32) * 36u;
    const size_t b_lo = (size_t) kFusedGrWideT * (size_t) (LR / 32) * 36u;
    const size_t b_u  = (size_t) (STRATA_VERIFY_MAX_T > kFusedGrWideT ? STRATA_VERIFY_MAX_T : kFusedGrWideT) * (size_t) D * sizeof(float);
    const size_t b_dp = std::max<size_t>((size_t) kWideDownKS * (size_t) kFusedGrWideT, (size_t) 32u * 16u) * (size_t) (LR + HC) * sizeof(float);
    if (cudaMalloc(&s.xn_q8, b_xn) != cudaSuccess ||
        cudaMalloc(&s.lo_q8, b_lo) != cudaSuccess ||
        cudaMalloc(&s.u_buf, b_u) != cudaSuccess ||
        cudaMalloc(&s.down_part, b_dp) != cudaSuccess ||
        cudaMalloc(&s.bar, 64u * sizeof(uint32_t)) != cudaSuccess ||
        cudaMalloc(&s.bar_exact, 64u * sizeof(uint32_t)) != cudaSuccess) {
        if (s.xn_q8) cudaFree(s.xn_q8);
        if (s.lo_q8) cudaFree(s.lo_q8);
        if (s.u_buf) cudaFree(s.u_buf);
        if (s.down_part) cudaFree(s.down_part);
        if (s.bar) cudaFree(s.bar);
        if (s.bar_exact) cudaFree(s.bar_exact);
        s.xn_q8 = nullptr; s.lo_q8 = nullptr; s.u_buf = nullptr; s.down_part = nullptr; s.bar = nullptr; s.bar_exact = nullptr;
        (void) cudaGetLastError();
    } else {
        (void) cudaMemset(s.bar, 0, 64u * sizeof(uint32_t));
        (void) cudaMemset(s.bar_exact, 0, 64u * sizeof(uint32_t));
        (void) cudaStreamSynchronize(nullptr);
    }
}

// K-split Coalesced uint4 SMEM INT8 Tensor Core GEMM for HC w_down [LR=256, D=8192] (Q8_0) x xn_q8 [T, D] (Q8_1):
// Launches (LR/16) * 8 = 128 CTAs (256 threads) — reads q8_down ONCE coalesced via uint4 for ALL T <= 64 tokens!
template <int KW, int TW, int NTILES>
__global__ void __launch_bounds__(256) gr_wide_down_q8_ksplit_kernel(
    const uint8_t* __restrict__ q8_down, const WideGrQ81Block* __restrict__ xn_q8,
    float* __restrict__ down_part, int n_tok) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(KW * TW == 8, "8 warps per CTA");
    constexpr int B_PER_W = 8 / KW;
    constexpr int BN_W = NTILES * 8;
    constexpr int BN = TW * BN_W;
    constexpr int NB_D = D / 32;  // 256
    constexpr size_t RBYTES = (size_t) NB_D * 34u;  // 8704 (% 256 == 0!)

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int kw = (TW == 2) ? (warp >> 1) : warp;
    const int tw = (TW == 2) ? (warp & 1) : 0;

    const int r_base = (int) blockIdx.x * 16;
    const int ks = (int) blockIdx.y;
    constexpr int B_PER_KS = NB_D / kWideDownKS;  // 32 (4 chunks of 8 blocks!)
    const int b0 = ks * B_PER_KS;
    const int b1 = b0 + B_PER_KS;

    __shared__ alignas(16) uint8_t s_w[16 * 272];
    __shared__ union {
        struct {
            alignas(16) int8_t xq[BN * 256];
            float dx[BN * 8];
        } x;
        float red[KW * BN * 16];
    } u;

    const int tok_base = tw * BN_W;
    const int8_t* my_xq = u.x.xq + tok_base * 256;
    const float* my_dx = u.x.dx + tok_base * 8;
    const int b_start = kw * B_PER_W;

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const int w_row = tid >> 4;
    const int w_vec = tid & 15;
    const bool w_ok = (r_base + w_row) < LR;
    const bool w16_ok = (tid < 16) && ((r_base + tid) < LR);

    for (int bk = b0; bk < b1; bk += 8) {
        if (w_ok) {
            const uint8_t* src = q8_down + (size_t) (r_base + w_row) * RBYTES + (size_t) bk * 34u;
            reinterpret_cast<uint4*>(s_w + w_row * 272)[w_vec] = __ldg(reinterpret_cast<const uint4*>(src) + w_vec);
        }
        if (w16_ok) {
            const uint8_t* src = q8_down + (size_t) (r_base + tid) * RBYTES + (size_t) bk * 34u;
            reinterpret_cast<uint4*>(s_w + tid * 272)[16] = __ldg(reinterpret_cast<const uint4*>(src) + 16);
        }
        for (int idx = tid; idx < BN * 8; idx += 256) {
            const int tk = idx >> 3;
            const int b = idx & 7;
            if (tk < n_tok) {
                const WideGrQ81Block& xb = xn_q8[(size_t) tk * NB_D + (size_t) (bk + b)];
                u.x.dx[idx] = __low2float(xb.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                uint4* d4 = reinterpret_cast<uint4*>(u.x.xq + idx * 32);
                d4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                d4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
            } else {
                u.x.dx[idx] = 0.0f;
                uint4* d4 = reinterpret_cast<uint4*>(u.x.xq + idx * 32);
                d4[0] = make_uint4(0u, 0u, 0u, 0u);
                d4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        if (tok_base < n_tok) {
#pragma unroll
            for (int bi = 0; bi < B_PER_W; ++bi) {
                const int b = b_start + bi;
                const uint8_t* blk0 = s_w + g * 272 + b * 34;
                const uint8_t* blk1 = s_w + (g + 8) * 272 + b * 34;
                const float dw0 = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(blk0)));
                const float dw1 = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(blk1)));
                const uint16_t* p0a = reinterpret_cast<const uint16_t*>(blk0 + 2 + tig * 4);
                const uint16_t* p0b = reinterpret_cast<const uint16_t*>(blk0 + 18 + tig * 4);
                const uint16_t* p1a = reinterpret_cast<const uint16_t*>(blk1 + 2 + tig * 4);
                const uint16_t* p1b = reinterpret_cast<const uint16_t*>(blk1 + 18 + tig * 4);
                const uint32_t a0 = (uint32_t) p0a[0] | ((uint32_t) p0a[1] << 16);
                const uint32_t a2 = (uint32_t) p0b[0] | ((uint32_t) p0b[1] << 16);
                const uint32_t a1 = (uint32_t) p1a[0] | ((uint32_t) p1a[1] << 16);
                const uint32_t a3 = (uint32_t) p1b[0] | ((uint32_t) p1b[1] << 16);
#pragma unroll
                for (int nt = 0; nt < NTILES; ++nt) {
                    const int tg = nt * 8 + g;
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(my_xq + (tg * 8 + b) * 32 + tig * 4);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(my_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                    int32_t d[4] = {0, 0, 0, 0};
                    asm volatile(
                        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
                    const int t0 = nt * 8 + 2 * tig;
                    const int t1 = t0 + 1;
                    acc[nt][0] = fmaf(dw0 * my_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                    acc[nt][1] = fmaf(dw0 * my_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                    acc[nt][2] = fmaf(dw1 * my_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                    acc[nt][3] = fmaf(dw1 * my_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = tok_base + nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        u.red[(kw * BN + t0) * 16 + g] = acc[nt][0];
        u.red[(kw * BN + t1) * 16 + g] = acc[nt][1];
        u.red[(kw * BN + t0) * 16 + 8 + g] = acc[nt][2];
        u.red[(kw * BN + t1) * 16 + 8 + g] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < n_tok * 16; idx += 256) {
        const int tk = idx >> 4;
        const int lr = idx & 15;
        const int r_glob = r_base + lr;
        if (r_glob < LR) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < KW; ++k) sum += u.red[(k * BN + tk) * 16 + lr];
            down_part[((size_t) ks * (size_t) n_tok + (size_t) tk) * LR + r_glob] = sum;
        }
    }
#else
    (void) q8_down; (void) xn_q8; (void) down_part; (void) n_tok;
#if defined(__CUDA_ARCH__)
    __trap();
#endif
#endif
}

__global__ void __launch_bounds__(256) gr_wide_norm_q8_kernel(
    const float* R_base, float* R_out_base,
    const float* __restrict__ bo_base, const float* __restrict__ inj_base, bool apply,
    const float* __restrict__ w_norm, float eps,
    float* __restrict__ rs_base, float* __restrict__ xn_base,
    WideGrQ81Block* __restrict__ xn_q8) {
    // grid = dim3(HC, n_tok), block = 256 threads (8 warps)
    const int c = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float s_wsum[8];
    __shared__ float s_r;

    const float gw = apply ? (2.0f * sigmoidf_(inj_base[t * HC + c] / (float) HC)) : 0.0f;
    const float* Rp = R_base + (size_t) t * D + (size_t) c * N;
    float* Rop = apply ? (R_out_base + (size_t) t * D + (size_t) c * N) : nullptr;
    const float* bop = apply ? (bo_base + (size_t) t * N) : nullptr;
    const float* wnp = w_norm + (size_t) c * N;
    float* xnp = xn_base + (size_t) t * D + (size_t) c * N;

    // Pass 1: apply pending write (if any), compute sum of squares, write R' * w_norm into xnp
    float ss = 0.0f;
    for (int i = tid * 4; i < N; i += 256 * 4) {
        float4 r = *reinterpret_cast<const float4*>(Rp + i);
        if (apply) {
            const float4 b = *reinterpret_cast<const float4*>(bop + i);
            r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
            r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
            *reinterpret_cast<float4*>(Rop + i) = r;
        }
        ss += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
        const float4 g = *reinterpret_cast<const float4*>(wnp + i);
        *reinterpret_cast<float4*>(xnp + i) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
    }
    ss = warp_sum(ss);
    if (lane == 0) s_wsum[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_wsum[w];
        const float r = rsqrtf(tot / (float) N + eps);
        s_r = r;
        rs_base[t * HC + c] = r;
    }
    __syncthreads();
    const float r = s_r;

    // Pass 2: scale xnp by r and quantize each 32-elem group into xn_q8 (1 warp per 32 elems!)
    constexpr int NB_N = N / 32;
    constexpr int NB_D = D / 32;
    for (int b = warp; b < NB_N; b += 8) {
        const int idx = b * 32 + lane;
        const float v = xnp[idx] * r;
        xnp[idx] = v;
        float amax = fabsf(v), sum = v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t q = q8_1_quant(v, d, amax);
        WideGrQ81Block& dst = xn_q8[(size_t) t * NB_D + (size_t) c * NB_N + b];
        dst.qs[lane] = q;
        if (lane == 0) dst.ds = q8_1_ds(d, sum);
    }
}

__global__ void __launch_bounds__(256) gr_wide_inject_kernel(
    const float* __restrict__ xn_base, const uint8_t* __restrict__ q8_inj, const uint16_t* __restrict__ bf_inj,
    float* __restrict__ out_base, int n_tok) {
    (void) n_tok;
    // grid = dim3(HC, n_tok), block = 256 (8 warps)
    const int row = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float s_wsum[8];

    const float* xnp = xn_base + (size_t) t * D;
    float acc = 0.0f;
    if (q8_inj != nullptr) {
        constexpr int NB_D = D / 32;
        const uint8_t* wp = q8_inj + (size_t) row * NB_D * 34u;
        for (int b = warp; b < NB_D; b += 8) {
            const uint8_t* blk = wp + (size_t) b * 34u;
            const unsigned short dh = (unsigned short) blk[0] | ((unsigned short) blk[1] << 8);
            const float dw = __half2float(__ushort_as_half(dh));
            const int8_t wv = (int8_t) blk[2 + lane];
            acc = fmaf(dw * (float) wv, xnp[b * 32 + lane], acc);
        }
    } else {
        const uint16_t* wp = bf_inj + (size_t) row * D;
        for (int i = tid; i < D; i += 256) {
            const float wv = __uint_as_float((uint32_t) wp[i] << 16);
            acc = fmaf(wv, xnp[i], acc);
        }
    }
    acc = warp_sum(acc);
    if (lane == 0) s_wsum[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_wsum[w];
        out_base[t * HC + row] = tot;
    }
}

__global__ void __launch_bounds__(256) gr_wide_silu_q8_kernel(
    float* __restrict__ lo_base, const float* __restrict__ down_part, int n_tok, WideGrQ81Block* __restrict__ lo_q8) {
    // grid = n_tok, block = 256 (8 warps); LR = 256 or 320
    const int t = (int) blockIdx.x;
    const int lane = (int) threadIdx.x & 31;
    const int warp = (int) threadIdx.x >> 5;
    constexpr int NB_LR = LR / 32;
    float* lop = lo_base + (size_t) t * LR;
    for (int b = warp; b < NB_LR; b += 8) {
        const int idx = b * 32 + lane;
        float raw = 0.0f;
        if (down_part != nullptr) {
#pragma unroll
            for (int ks = 0; ks < kWideDownKS; ++ks)
                raw += down_part[((size_t) ks * (size_t) n_tok + (size_t) t) * LR + idx];
        } else {
            raw = lop[idx];
        }
        const float x = raw / (float) HC;
        const float v = x / (1.0f + __expf(-x));
        lop[idx] = v;
        float amax = fabsf(v), sum = v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t q = q8_1_quant(v, d, amax);
        WideGrQ81Block& dst = lo_q8[(size_t) t * NB_LR + b];
        dst.qs[lane] = q;
        if (lane == 0) dst.ds = q8_1_ds(d, sum);
    }
}

__global__ void __launch_bounds__(256) gr_wide_mix_q8_kernel(
    const float* __restrict__ xn_base, const float* __restrict__ u_base,
    float* __restrict__ mixed_base, WideGrQ81Block* __restrict__ q8_mixed_base) {
    // grid = dim3(N / 256, n_tok), block = 256 (8 warps -> 8 Q8_1 blocks of 32 cols!)
    const int blk = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int lane = (int) threadIdx.x & 31;
    const int warp = (int) threadIdx.x >> 5;
    const int b = blk * 8 + warp;
    const int col = b * 32 + lane;
    constexpr int NB_N = N / 32;

    const float* xnp = xn_base + (size_t) t * D + col;
    const float* up = u_base + (size_t) t * D + col;
    float s = 0.0f;
#pragma unroll
    for (int c = 0; c < HC; ++c) {
        s = fmaf(xnp[c * N], sigmoidf_(up[c * N]), s);
    }
    const float m = s / (float) HC;
    mixed_base[(size_t) t * N + col] = m;
    if (q8_mixed_base != nullptr) {
        float amax = fabsf(m), sum = m;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t q = q8_1_quant(m, d, amax);
        WideGrQ81Block& dst = q8_mixed_base[(size_t) t * NB_N + b];
        dst.qs[lane] = q;
        if (lane == 0) dst.ds = q8_1_ds(d, sum);
    }
}

