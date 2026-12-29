// gr: Single-Pass Wide Q8 Hyper-Connection (T = 9..32) and the K11-A fused wide HC pipeline

#pragma once

// ================================ Single-Pass Wide Q8 Hyper-Connection (T = 9..32) ================================
// Avoids 2x-4x repeated reads of w_down & w_up at T=16..32 by running 1 norm+quant pass, 1 dense_i8_tc_mmvq(Q8_0)
// pass for w_down, 1 dense_i8_tc_mmvq(Q8_0) pass for w_up, and 1 fused mix+Q8_1 pass! (STRATA_HC_WIDE=0 disables.)
namespace {
struct WideGrQ81Block {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(WideGrQ81Block) == 36, "Q8_1 block size");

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

#if !defined(__HIPCC__)
#if STRATA_VERIFY_MAX_T >= 16
// ================================ Spec K11-A: Fused Wide-64 HC Pipeline (T = 9..64) ================================
// 1. gr_wide_norm_q8_smem_kernel: stages R_post*w_norm in SMEM (8 KiB for N=2048), eliminating 336 MB xnp DRAM bounce,
//    and emits pdl_trigger() after rsqrtf so gr_wide_down_inj prefetches static weights during Pass 2. (0-ULP exact)
// 2. gr_wide_down_inj_q8_pdl_kernel: double-buffered cp.async.cg + pre-pdl_wait() weight prefetch + folded HC=4 inject
//    (both BF16 w_inject and Q8_0 q8_inject evaluated directly against FP32 xn_scratch once across all 4 rows!).
// 3. gr_wide_silu_inj_q8_pdl_kernel: entry pdl_trigger() + pdl_wait() (hides all 80 silu launches behind up_mix DMA!)
//    reducing both LR lo_q8 (0-ULP exact) and HC inject_out.
// 4. gr_wide_up_mix_q8_pdl_{16,32}_kernel: pre-pdl_wait() cp.async.cg of static q8_up (<= 27.6 KiB <= 32 KiB SMEM,
//    0 carveout cliffs!), unrolled (b_even, b_odd) aligned LDS.32 + __funnelshift_r in exact sequential b=0..7 order
//    (0-ULP bit-exact with dense_i8_tc_mmvq + gr_wide_mix_q8_kernel!), fused HC mix + direct warp Q8_1!

__global__ void __launch_bounds__(256) gr_wide_norm_q8_smem_kernel(
    const float* R_base, float* R_out_base,
    const float* __restrict__ bo_base, const float* __restrict__ inj_base, bool apply,
    const float* __restrict__ w_norm, float eps,
    float* __restrict__ rs_base, float* __restrict__ xn_base,
    WideGrQ81Block* __restrict__ xn_q8) {
    const int c = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ alignas(16) float s_x[N];
    __shared__ float s_wsum[8];
    __shared__ float s_r;

    const float gw = apply ? (2.0f * sigmoidf_(inj_base[t * HC + c] / (float) HC)) : 0.0f;
    const float* Rp = R_base + (size_t) t * D + (size_t) c * N;
    float* Rop = apply ? (R_out_base + (size_t) t * D + (size_t) c * N) : nullptr;
    const float* bop = apply ? (bo_base + (size_t) t * N) : nullptr;
    const float* wnp = w_norm + (size_t) c * N;
    float* xnp = xn_base + (size_t) t * D + (size_t) c * N;

    float ss = 0.0f;
    for (int i = tid * 4; i < N; i += 256 * 4) {
        const float4 g = __ldg(reinterpret_cast<const float4*>(wnp + i));
        float4 r = *reinterpret_cast<const float4*>(Rp + i);
        if (apply) {
            const float4 b = *reinterpret_cast<const float4*>(bop + i);
            r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
            r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
            *reinterpret_cast<float4*>(Rop + i) = r;
        }
        ss += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
        *reinterpret_cast<float4*>(s_x + i) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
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
    pdl_trigger();

    constexpr int NB_N = N / 32;
    constexpr int NB_D = D / 32;
    for (int b = warp; b < NB_N; b += 8) {
        const int idx = b * 32 + lane;
        const float v = s_x[idx] * r;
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

template <int KW, int TW, int NTILES, int KS>
__global__ void __launch_bounds__(256) gr_wide_down_inj_q8_pdl_kernel(
    const uint8_t* q8_down_, const uint8_t* q8_inj_, const uint16_t* bf_inj_,
    const float* xn_base_, const WideGrQ81Block* xn_q8_,
    float* down_part_, int n_tok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (LR == 256 && HC == 4 && (N % 32) == 0 && ((D / 32) % (KS * 8)) == 0) {
        static_assert(KW * TW == 8, "8 warps per CTA");
        static_assert(KS == 4 || KS == 8, "KS must be 4 or 8");
        constexpr int B_PER_W = 8 / KW;
        constexpr int BN_W = NTILES * 8;
        constexpr int BN = TW * BN_W;
        constexpr int NB_D = D / 32;
        constexpr size_t RBYTES = (size_t) NB_D * 34u;
        constexpr int B_PER_KS = NB_D / KS;            // 32 (KS=8) or 64 (KS=4)
        constexpr int CHUNK_B = 32;                    // 1024 cols per BF16/Q8_0 inject chunk (fits 8 KiB ws.bf!)
        constexpr int CHUNK_COLS = CHUNK_B * 32;       // 1024
        constexpr int CHUNK_Q8_BYTES = CHUNK_B * 34;   // 1088 B = 68 x 16 B
        constexpr int DP_STRIDE = LR + HC;

        const int tid = (int) threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int r_base = (int) blockIdx.x * 16;
        const int ks = (int) blockIdx.y;
        const int t_slice = (int) blockIdx.z * BN;     // 0 for single-slice, 0 or 32 for 2-slice KS=4!
        const int n_tok_here = (n_tok > t_slice) ? ((n_tok - t_slice < BN) ? (n_tok - t_slice) : BN) : 0;
        const int b0 = ks * B_PER_KS;
        const int b1 = b0 + B_PER_KS;

        __shared__ union {
            alignas(16) uint8_t sw[2][16 * 272];       // 8,704 B (also holds HC * CHUNK_Q8_BYTES = 4,352 B in sw[0])
            alignas(16) uint16_t bf[HC][CHUNK_COLS];   // 8,192 B (for HC=4, CHUNK_COLS=1024)
        } ws;
        __shared__ union {
            struct {
                alignas(16) int8_t xq[BN * 256];
                float dx[BN * 8];
            } x;
            float red[KW * BN * 16];
        } u;

        // Folded HC=4 inject CTAs (blockIdx.x >= LR/16):
        // Split across ceil(n_tok_here / 16) CTAs per (ks, slice) so each warp handles at most 2 tokens even at T=64
        // (eliminating the 8-CTA straggler tail!). Handles both BF16 w_inject and Q8_0 q8_inject FP32-exact!
        if (r_base >= LR) {
            const int inj_tile = (int) blockIdx.x - (LR / 16);
            const int tk0 = t_slice + inj_tile * 16;
            const int tk1 = (tk0 + 16 < n_tok) ? (tk0 + 16) : n_tok;
            const bool is_q8 = (q8_inj_ != nullptr);
            auto stage_inj_chunk = [&](int cb) {
                if (is_q8) {
                    constexpr int Q8_VECS = (HC * CHUNK_Q8_BYTES) / 16;   // 272 uint4s
                    for (int idx = tid; idx < Q8_VECS; idx += 256) {
                        const int row = idx / (CHUNK_Q8_BYTES / 16);
                        const int v = idx - row * (CHUNK_Q8_BYTES / 16);
                        cp_async16(ws.sw[0] + row * CHUNK_Q8_BYTES + v * 16,
                                   q8_inj_ + (size_t) row * RBYTES + (size_t) cb * 34u + (size_t) v * 16u);
                    }
                } else {
                    constexpr int BF_VECS = (HC * CHUNK_COLS) / 8;        // 512 uint4s
                    for (int idx = tid; idx < BF_VECS; idx += 256) {
                        const int row = idx / (CHUNK_COLS / 8);
                        const int v = idx - row * (CHUNK_COLS / 8);
                        cp_async16(&ws.bf[row][v * 8],
                                   bf_inj_ + (size_t) row * D + (size_t) cb * 32u + (size_t) v * 8u);
                    }
                }
                cp_async_commit();
            };

            stage_inj_chunk(b0);
            pdl_wait();
            const float* STRATA_PDL_RESTRICT xn_base = xn_base_;
            float* STRATA_PDL_RESTRICT down_part = down_part_;
            constexpr int N_CHUNKS = B_PER_KS / CHUNK_B;   // 1 (KS=8) or 2 (KS=4)
            float acc_t[2][HC];
#pragma unroll
            for (int ti = 0; ti < 2; ++ti)
#pragma unroll
                for (int r = 0; r < HC; ++r) acc_t[ti][r] = 0.0f;

#pragma unroll
            for (int ch = 0; ch < N_CHUNKS; ++ch) {
                const int cb = b0 + ch * CHUNK_B;
                if (ch > 0) stage_inj_chunk(cb);
                cp_async_wait0();
                __syncthreads();
#pragma unroll
                for (int ti = 0; ti < 2; ++ti) {
                    const int tk = tk0 + warp + ti * 8;
                    if (tk < tk1) {
                        const float* xnp = xn_base + (size_t) tk * D + (size_t) cb * 32u;
                        if (is_q8) {
                            for (int bi = 0; bi < CHUNK_B; ++bi) {
                                const float xv = xnp[bi * 32 + lane];
#pragma unroll
                                for (int r = 0; r < HC; ++r) {
                                    const uint8_t* blk = ws.sw[0] + r * CHUNK_Q8_BYTES + bi * 34;
                                    const float dw = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(blk)));
                                    const int8_t wv = (int8_t) blk[2 + lane];
                                    acc_t[ti][r] = fmaf(dw * (float) wv, xv, acc_t[ti][r]);
                                }
                            }
                        } else {
                            for (int j = lane * 4; j < CHUNK_COLS; j += 128) {
                                const float4 xv = *reinterpret_cast<const float4*>(xnp + j);
#pragma unroll
                                for (int r = 0; r < HC; ++r) {
                                    const uint2 w2 = *reinterpret_cast<const uint2*>(&ws.bf[r][j]);
                                    acc_t[ti][r] = fmaf(__uint_as_float(w2.x << 16), xv.x, acc_t[ti][r]);
                                    acc_t[ti][r] = fmaf(__uint_as_float(w2.x & 0xffff0000u), xv.y, acc_t[ti][r]);
                                    acc_t[ti][r] = fmaf(__uint_as_float(w2.y << 16), xv.z, acc_t[ti][r]);
                                    acc_t[ti][r] = fmaf(__uint_as_float(w2.y & 0xffff0000u), xv.w, acc_t[ti][r]);
                                }
                            }
                        }
                    }
                }
                if constexpr (N_CHUNKS > 1) {
                    if (ch + 1 < N_CHUNKS) __syncthreads();
                }
            }
            pdl_trigger();
#pragma unroll
            for (int ti = 0; ti < 2; ++ti) {
                const int tk = tk0 + warp + ti * 8;
                if (tk < tk1) {
#pragma unroll
                    for (int r = 0; r < HC; ++r) {
                        const float tot = warp_sum(acc_t[ti][r]);
                        if (lane == 0)
                            down_part[((size_t) ks * (size_t) n_tok + (size_t) tk) * DP_STRIDE + LR + r] = tot;
                    }
                }
            }
            return;
        }

        const int g = lane >> 2;
        const int tig = lane & 3;
        const int kw = (TW == 2) ? (warp >> 1) : warp;
        const int tw = (TW == 2) ? (warp & 1) : 0;
        const uint8_t* w_base = q8_down_ + (size_t) r_base * RBYTES;

        const int w_row = tid >> 4;
        const int w_vec = tid & 15;
        auto stage_w = [&](int slot, int bk) {
            const uint8_t* src0 = w_base + (size_t) w_row * RBYTES + (size_t) bk * 34u;
            cp_async16(ws.sw[slot] + w_row * 272 + w_vec * 16, src0 + w_vec * 16);
            if (tid < 16) {
                const uint8_t* src1 = w_base + (size_t) tid * RBYTES + (size_t) bk * 34u;
                cp_async16(ws.sw[slot] + tid * 272 + 256, src1 + 256);
            }
            cp_async_commit();
        };

        // Issue chunk 0 static weight DMA BEFORE pdl_wait()!
        stage_w(0, b0);
        pdl_wait();
        const WideGrQ81Block* STRATA_PDL_RESTRICT xn_q8 = xn_q8_;
        float* STRATA_PDL_RESTRICT down_part = down_part_;

        const int tok_base = tw * BN_W;
        const int8_t* my_xq = u.x.xq + tok_base * 256;
        const float* my_dx = u.x.dx + tok_base * 8;
        const int b_start = kw * B_PER_W;

        float acc[NTILES][4];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
        }

        int slot = 0;
        for (int bk = b0; bk < b1; bk += 8) {
            const bool has_next = (bk + 8) < b1;
            if (has_next) stage_w(slot ^ 1, bk + 8);
            for (int idx = tid; idx < BN * 8; idx += 256) {
                const int ti = idx >> 3;
                const int b = idx & 7;
                const int tk = t_slice + ti;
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
            if (has_next) cp_async_wait1();
            else cp_async_wait0();
            __syncthreads();

            const uint8_t* sw_cur = ws.sw[slot];
            if (tok_base < n_tok_here) {
                const uint8_t* w0 = sw_cur + g * 272;
                const uint8_t* w1 = sw_cur + (g + 8) * 272;
#pragma unroll
                for (int bi = 0; bi < B_PER_W; ++bi) {
                    const int b = b_start + bi;
                    float dw0, dw1;
                    uint32_t a0, a1, a2, a3;
                    if ((b & 1) == 0) {
                        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w0 + b * 34);
                        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w1 + b * 34);
                        dw0 = __half2float(__ushort_as_half((uint16_t) (p0[0] & 0xffffu)));
                        dw1 = __half2float(__ushort_as_half((uint16_t) (p1[0] & 0xffffu)));
                        a0 = __funnelshift_r(p0[tig], p0[tig + 1], 16);
                        a2 = __funnelshift_r(p0[4 + tig], p0[5 + tig], 16);
                        a1 = __funnelshift_r(p1[tig], p1[tig + 1], 16);
                        a3 = __funnelshift_r(p1[4 + tig], p1[5 + tig], 16);
                    } else {
                        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w0 + b * 34 - 2);
                        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w1 + b * 34 - 2);
                        dw0 = __half2float(__ushort_as_half((uint16_t) (p0[0] >> 16)));
                        dw1 = __half2float(__ushort_as_half((uint16_t) (p1[0] >> 16)));
                        a0 = p0[1 + tig];
                        a2 = p0[5 + tig];
                        a1 = p1[1 + tig];
                        a3 = p1[5 + tig];
                    }
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tg = nt * 8 + g;
                        const uint32_t b0v = *reinterpret_cast<const uint32_t*>(my_xq + (tg * 8 + b) * 32 + tig * 4);
                        const uint32_t b1v = *reinterpret_cast<const uint32_t*>(my_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                        int32_t d[4] = {0, 0, 0, 0};
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0v), "r"(b1v));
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
            slot ^= 1;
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

        pdl_trigger();
        for (int idx = tid; idx < n_tok_here * 16; idx += 256) {
            const int ti = idx >> 4;
            const int lr = idx & 15;
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < KW; ++k) sum += u.red[(k * BN + ti) * 16 + lr];
            down_part[((size_t) ks * (size_t) n_tok + (size_t) (t_slice + ti)) * DP_STRIDE + r_base + lr] = sum;
        }
    }
#else
    (void) q8_down_; (void) q8_inj_; (void) bf_inj_; (void) xn_base_; (void) xn_q8_; (void) down_part_; (void) n_tok;
#if defined(__CUDA_ARCH__)
    __trap();
#endif
#endif
}

template <int KS>
__global__ void __launch_bounds__(256) gr_wide_silu_inj_q8_pdl_kernel(
    float* lo_base_, const float* down_part_, int n_tok, WideGrQ81Block* lo_q8_, float* inj_out_) {
    // Emit pdl_trigger() at entry (12..64 CTAs on 170 SMs): gr_wide_up_mix launches onto idle SMs
    // and prefetches static q8_up via cp.async.cg while silu_inj runs, then waits at pdl_wait()!
    pdl_trigger();
    pdl_wait();
    float* STRATA_PDL_RESTRICT lo_base = lo_base_;
    const float* STRATA_PDL_RESTRICT down_part = down_part_;
    WideGrQ81Block* STRATA_PDL_RESTRICT lo_q8 = lo_q8_;
    float* STRATA_PDL_RESTRICT inj_out = inj_out_;

    const int t = (int) blockIdx.x;
    const int lane = (int) threadIdx.x & 31;
    const int warp = (int) threadIdx.x >> 5;
    constexpr int NB_LR = LR / 32;
    constexpr int DP_STRIDE = LR + HC;
    float* lop = lo_base + (size_t) t * LR;
    for (int b = warp; b < NB_LR; b += 8) {
        const int idx = b * 32 + lane;
        float raw = 0.0f;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks)
            raw += down_part[((size_t) ks * (size_t) n_tok + (size_t) t) * DP_STRIDE + idx];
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
    if (inj_out != nullptr && warp == 0 && lane < HC) {
        float tot = 0.0f;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks)
            tot += down_part[((size_t) ks * (size_t) n_tok + (size_t) t) * DP_STRIDE + LR + lane];
        inj_out[(size_t) t * HC + lane] = tot;
    }
}

// Helper: evaluate 16 rows (w0, w1) x 8 tokens (t_off..t_off+7) across K=LR=256 (b=0..7) in exact sequential
// order (0-ULP bit-exact with dense_i8_tc_mmvq!) using aligned 32-bit SMEM loads + __funnelshift_r.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void gr_wide_up_tile_k256(
    const uint8_t* w0, const uint8_t* w1, const int8_t* sx_q, const float* sx_d,
    int t_off, int g, int tig, float (&acc)[4]) {
    acc[0] = 0.0f; acc[1] = 0.0f; acc[2] = 0.0f; acc[3] = 0.0f;
    const int tg = t_off + g;
    const int t0 = t_off + 2 * tig;
    const int t1 = t0 + 1;
#pragma unroll
    for (int bp = 0; bp < 4; ++bp) {
        // b_even = 2*bp: (b_even * 34) % 4 == 0
        {
            const int b = bp * 2;
            const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w0 + b * 34);
            const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w1 + b * 34);
            const float dw0 = __half2float(__ushort_as_half((uint16_t) (p0[0] & 0xffffu)));
            const float dw1 = __half2float(__ushort_as_half((uint16_t) (p1[0] & 0xffffu)));
            const uint32_t a0 = __funnelshift_r(p0[tig], p0[tig + 1], 16);
            const uint32_t a2 = __funnelshift_r(p0[4 + tig], p0[5 + tig], 16);
            const uint32_t a1 = __funnelshift_r(p1[tig], p1[tig + 1], 16);
            const uint32_t a3 = __funnelshift_r(p1[4 + tig], p1[5 + tig], 16);
            const uint32_t b0v = *reinterpret_cast<const uint32_t*>(sx_q + (tg * 8 + b) * 32 + tig * 4);
            const uint32_t b1v = *reinterpret_cast<const uint32_t*>(sx_q + (tg * 8 + b) * 32 + 16 + tig * 4);
            int32_t d[4] = {0, 0, 0, 0};
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0v), "r"(b1v));
            const float dx0 = sx_d[t0 * 8 + b];
            const float dx1 = sx_d[t1 * 8 + b];
            acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
            acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
            acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
            acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
        }
        // b_odd = 2*bp + 1: (b_odd * 34 - 2) % 4 == 0, qs natively 4-byte aligned at p[1..8]
        {
            const int b = bp * 2 + 1;
            const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w0 + b * 34 - 2);
            const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w1 + b * 34 - 2);
            const float dw0 = __half2float(__ushort_as_half((uint16_t) (p0[0] >> 16)));
            const float dw1 = __half2float(__ushort_as_half((uint16_t) (p1[0] >> 16)));
            const uint32_t a0 = p0[1 + tig];
            const uint32_t a2 = p0[5 + tig];
            const uint32_t a1 = p1[1 + tig];
            const uint32_t a3 = p1[5 + tig];
            const uint32_t b0v = *reinterpret_cast<const uint32_t*>(sx_q + (tg * 8 + b) * 32 + tig * 4);
            const uint32_t b1v = *reinterpret_cast<const uint32_t*>(sx_q + (tg * 8 + b) * 32 + 16 + tig * 4);
            int32_t d[4] = {0, 0, 0, 0};
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0v), "r"(b1v));
            const float dx0 = sx_d[t0 * 8 + b];
            const float dx1 = sx_d[t1 * 8 + b];
            acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
            acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
            acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
            acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
        }
    }
}
#endif

// Fused Q8_0 up + HC mix + direct warp Q8_1 (BN_T = 16, T = 9..32):
// - 8 warps = 2 streams (w_c=0..1) x 2 M-halves (w_h=0..1) x 2 T-tiles (w_t=0..1) -> 0-ULP bit-exact b=0..7 order!
// - SMEM = 22,016 B user (+1 KiB sys = 23,040 B <= 32 KiB carveout, 0 SMEM bucket cliffs, 4 CTAs/SM!).
__global__ void __launch_bounds__(256) gr_wide_up_mix_q8_pdl_16_kernel(
    const uint8_t* q8_up_, const WideGrQ81Block* lo_q8_, const float* xn_base_,
    float* mixed_base_, WideGrQ81Block* q8_mixed_base_, int n_tok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (LR == 256 && HC == 4 && (N % 32) == 0) {
        constexpr int BN_T = 16;
        constexpr int NB_LR = 8;
        constexpr size_t RBYTES_UP = 8u * 34u;   // 272 B = 17 x 16 B

        const int tid = (int) threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int g = lane >> 2;
        const int tig = lane & 3;
        const int d0 = (int) blockIdx.x * 32;
        const int t_base = (int) blockIdx.y * BN_T;

        __shared__ union {
            alignas(16) uint8_t sw[64 * 272];    // 17,408 B: 2 streams x 32 cols x 272 B
            float s_u[4][BN_T][33];              // 8,448 B <= 17,408 B, bank-conflict-free!
        } u;
        __shared__ alignas(16) int8_t sx_q[BN_T * 256];
        __shared__ float sx_d[BN_T * 8];

        auto stage_pair = [&](int c_base) {
            constexpr int VECS = 64 * 17;        // 1,088 uint4s
            for (int idx = tid; idx < VECS; idx += 256) {
                const int row64 = idx / 17;
                const int seg = idx - row64 * 17;
                const int c = c_base + (row64 >> 5);
                const int col = row64 & 31;
                const uint8_t* src = q8_up_ + ((size_t) c * N + (size_t) (d0 + col)) * RBYTES_UP + (size_t) seg * 16u;
                cp_async16(u.sw + row64 * 272 + seg * 16, src);
            }
            cp_async_commit();
        };

        stage_pair(0);
        pdl_wait();
        const WideGrQ81Block* STRATA_PDL_RESTRICT lo_q8 = lo_q8_;
        const float* STRATA_PDL_RESTRICT xn_base = xn_base_;
        float* STRATA_PDL_RESTRICT mixed_base = mixed_base_;
        WideGrQ81Block* STRATA_PDL_RESTRICT q8_mixed_base = q8_mixed_base_;

        if (tid < BN_T * NB_LR) {
            const int ti = tid >> 3;
            const int b = tid & 7;
            const int tk = t_base + ti;
            if (tk < n_tok) {
                const WideGrQ81Block& xb = lo_q8[(size_t) tk * NB_LR + b];
                sx_d[tid] = __low2float(xb.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                uint4* d4 = reinterpret_cast<uint4*>(sx_q + tid * 32);
                d4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                d4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
            } else {
                sx_d[tid] = 0.0f;
                uint4* d4 = reinterpret_cast<uint4*>(sx_q + tid * 32);
                d4[0] = make_uint4(0u, 0u, 0u, 0u);
                d4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_async_wait0();
        __syncthreads();

        const int w_c = warp >> 2;
        const int w_h = (warp >> 1) & 1;
        const int w_t = warp & 1;
        const int t_off = w_t * 8;
        const uint8_t* w0 = u.sw + (w_c * 32 + w_h * 16 + g) * 272;
        const uint8_t* w1 = u.sw + (w_c * 32 + w_h * 16 + g + 8) * 272;

        float acc0[4], acc1[4];
        gr_wide_up_tile_k256(w0, w1, sx_q, sx_d, t_off, g, tig, acc0);
        __syncthreads();

        stage_pair(2);
        cp_async_wait0();
        __syncthreads();
        gr_wide_up_tile_k256(w0, w1, sx_q, sx_d, t_off, g, tig, acc1);
        __syncthreads();

        const int col0 = w_h * 16 + g;
        const int col1 = col0 + 8;
        const int t0 = t_off + 2 * tig;
        const int t1 = t0 + 1;
        u.s_u[w_c][t0][col0] = acc0[0];
        u.s_u[w_c][t1][col0] = acc0[1];
        u.s_u[w_c][t0][col1] = acc0[2];
        u.s_u[w_c][t1][col1] = acc0[3];
        u.s_u[2 + w_c][t0][col0] = acc1[0];
        u.s_u[2 + w_c][t1][col0] = acc1[1];
        u.s_u[2 + w_c][t0][col1] = acc1[2];
        u.s_u[2 + w_c][t1][col1] = acc1[3];
        __syncthreads();

        constexpr int NB_N = N / 32;
        for (int ti = warp; ti < BN_T; ti += 8) {
            const int tk = t_base + ti;
            if (tk >= n_tok) continue;
            const float* xnp = xn_base + (size_t) tk * D + d0 + lane;
            float s = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                s = fmaf(xnp[(size_t) c * N], sigmoidf_(u.s_u[c][ti][lane]), s);
            }
            const float m = s / 4.0f;
            mixed_base[(size_t) tk * N + d0 + lane] = m;
            if (q8_mixed_base != nullptr) {
                float amax = fabsf(m), sum = m;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                const float d = q8_1_finite(q81_div(amax, 127.0f));
                const int8_t q = q8_1_quant(m, d, amax);
                WideGrQ81Block& dst = q8_mixed_base[(size_t) tk * NB_N + (int) blockIdx.x];
                dst.qs[lane] = q;
                if (lane == 0) dst.ds = q8_1_ds(d, sum);
            }
        }
        pdl_trigger();
    }
#else
    (void) q8_up_; (void) lo_q8_; (void) xn_base_; (void) mixed_base_; (void) q8_mixed_base_; (void) n_tok;
#if defined(__CUDA_ARCH__)
    __trap();
#endif
#endif
}

// Double-buffered fused Q8_0 up + HC mix + direct warp Q8_1 (BN_T = 32, T = 33..64 -> 128 CTAs = 1 FULL WAVE!):
// - 8 warps = 2 M-halves (w_h=0..1) x 4 T-tiles (w_t=0..3, 8 tokens/warp) -> 0-ULP bit-exact b=0..7 order!
// - 2-slot double-buffered u.sw[2][32*272] = 17,408 B: prefetches stream 0 BEFORE pdl_wait(), overlaps stream c+1
//   cp.async.cg DMA behind stream c MMA compute -> ZERO mid-kernel DRAM stalls!
// - SMEM = 26,624 B user (+1 KiB sys = 27,648 B <= 32 KiB carveout, 0 SMEM bucket cliffs, 3 CTAs/SM!).
__global__ void __launch_bounds__(256) gr_wide_up_mix_q8_pdl_32_kernel(
    const uint8_t* q8_up_, const WideGrQ81Block* lo_q8_, const float* xn_base_,
    float* mixed_base_, WideGrQ81Block* q8_mixed_base_, int n_tok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (LR == 256 && HC == 4 && (N % 32) == 0) {
        constexpr int BN_T = 32;
        constexpr int NB_LR = 8;
        constexpr size_t RBYTES_UP = 8u * 34u;   // 272 B = 17 x 16 B

        const int tid = (int) threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int g = lane >> 2;
        const int tig = lane & 3;
        const int d0 = (int) blockIdx.x * 32;
        const int t_base = (int) blockIdx.y * BN_T;

        __shared__ union {
            alignas(16) uint8_t sw[2][32 * 272]; // 17,408 B: 2 slots x 32 cols x 272 B (1 stream per slot)
            float s_u[4][BN_T][33];              // 16,896 B <= 17,408 B, bank-conflict-free!
        } u;
        __shared__ alignas(16) int8_t sx_q[BN_T * 256];
        __shared__ float sx_d[BN_T * 8];

        auto stage_stream = [&](int slot, int c) {
            constexpr int VECS = 32 * 17;        // 544 uint4s (2.125 per thread)
            for (int idx = tid; idx < VECS; idx += 256) {
                const int col = idx / 17;
                const int seg = idx - col * 17;
                const uint8_t* src = q8_up_ + ((size_t) c * N + (size_t) (d0 + col)) * RBYTES_UP + (size_t) seg * 16u;
                cp_async16(u.sw[slot] + col * 272 + seg * 16, src);
            }
            cp_async_commit();
        };

        // Pre-pdl_wait(): prefetch stream 0 static q8_up into slot 0!
        stage_stream(0, 0);
        pdl_wait();
        const WideGrQ81Block* STRATA_PDL_RESTRICT lo_q8 = lo_q8_;
        const float* STRATA_PDL_RESTRICT xn_base = xn_base_;
        float* STRATA_PDL_RESTRICT mixed_base = mixed_base_;
        WideGrQ81Block* STRATA_PDL_RESTRICT q8_mixed_base = q8_mixed_base_;

        // BN_T * NB_LR = 32 * 8 = 256 -> exactly 1 Q8_1 block per thread!
        {
            const int ti = tid >> 3;
            const int b = tid & 7;
            const int tk = t_base + ti;
            if (tk < n_tok) {
                const WideGrQ81Block& xb = lo_q8[(size_t) tk * NB_LR + b];
                sx_d[tid] = __low2float(xb.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                uint4* d4 = reinterpret_cast<uint4*>(sx_q + tid * 32);
                d4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                d4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
            } else {
                sx_d[tid] = 0.0f;
                uint4* d4 = reinterpret_cast<uint4*>(sx_q + tid * 32);
                d4[0] = make_uint4(0u, 0u, 0u, 0u);
                d4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        // Kick off stream 1 into slot 1, then wait ONLY for stream 0 (slot 0)!
        stage_stream(1, 1);
        cp_async_wait1();
        __syncthreads();

        const int w_h = warp >> 2;
        const int w_t = warp & 3;
        const int t_off = w_t * 8;
        const int r0_off = (w_h * 16 + g) * 272;
        const int r1_off = (w_h * 16 + g + 8) * 272;

        float acc[4][4];
        // Stream 0 (slot 0), then kick off stream 2 into slot 0 while waiting for stream 1 (slot 1)
        gr_wide_up_tile_k256(u.sw[0] + r0_off, u.sw[0] + r1_off, sx_q, sx_d, t_off, g, tig, acc[0]);
        __syncthreads();
        stage_stream(0, 2);
        cp_async_wait1();
        __syncthreads();

        // Stream 1 (slot 1), then kick off stream 3 into slot 1 while waiting for stream 2 (slot 0)
        gr_wide_up_tile_k256(u.sw[1] + r0_off, u.sw[1] + r1_off, sx_q, sx_d, t_off, g, tig, acc[1]);
        __syncthreads();
        stage_stream(1, 3);
        cp_async_wait1();
        __syncthreads();

        // Stream 2 (slot 0), wait for stream 3 (slot 1)
        gr_wide_up_tile_k256(u.sw[0] + r0_off, u.sw[0] + r1_off, sx_q, sx_d, t_off, g, tig, acc[2]);
        cp_async_wait0();
        __syncthreads();

        // Stream 3 (slot 1), then switch union u.sw -> u.s_u
        gr_wide_up_tile_k256(u.sw[1] + r0_off, u.sw[1] + r1_off, sx_q, sx_d, t_off, g, tig, acc[3]);
        __syncthreads();

        const int col0 = w_h * 16 + g;
        const int col1 = col0 + 8;
        const int t0 = t_off + 2 * tig;
        const int t1 = t0 + 1;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            u.s_u[c][t0][col0] = acc[c][0];
            u.s_u[c][t1][col0] = acc[c][1];
            u.s_u[c][t0][col1] = acc[c][2];
            u.s_u[c][t1][col1] = acc[c][3];
        }
        __syncthreads();

        constexpr int NB_N = N / 32;
        for (int ti = warp; ti < BN_T; ti += 8) {
            const int tk = t_base + ti;
            if (tk >= n_tok) continue;
            const float* xnp = xn_base + (size_t) tk * D + d0 + lane;
            float s = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                s = fmaf(xnp[(size_t) c * N], sigmoidf_(u.s_u[c][ti][lane]), s);
            }
            const float m = s / 4.0f;
            mixed_base[(size_t) tk * N + d0 + lane] = m;
            if (q8_mixed_base != nullptr) {
                float amax = fabsf(m), sum = m;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                const float d = q8_1_finite(q81_div(amax, 127.0f));
                const int8_t q = q8_1_quant(m, d, amax);
                WideGrQ81Block& dst = q8_mixed_base[(size_t) tk * NB_N + (int) blockIdx.x];
                dst.qs[lane] = q;
                if (lane == 0) dst.ds = q8_1_ds(d, sum);
            }
        }
        pdl_trigger();
    }
#else
    (void) q8_up_; (void) lo_q8_; (void) xn_base_; (void) mixed_base_; (void) q8_mixed_base_; (void) n_tok;
#if defined(__CUDA_ARCH__)
    __trap();
#endif
#endif
}

static int hc_wide_fused_mode() {
    const char* v = std::getenv("STRATA_HC_WIDE_FUSED");
    const int env = (v == nullptr || v[0] == '\0') ? -1 : std::atoi(v);
    if (env == 0) return 0;
    static const bool bin_ok = [] {
        cudaFuncAttributes fa{};
        const bool ok = cudaFuncGetAttributes(&fa, gr_wide_up_mix_q8_pdl_16_kernel) == cudaSuccess &&
                        fa.binaryVersion >= 80;
        if (!ok) (void) cudaGetLastError();
        return ok;
    }();
    if (!bin_ok) return 0;
    if (env > 0) return env;
    static int dev_ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return 0; }
    if (dev_ok[dev] == 0) {
        int ma = 0, mi = 0;
        const bool ok = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                        !strata::qwen_defaults_026() &&
                        ((strata::is_sm120(ma, mi) && strata::nv8211_device(dev)) ||
                         (ma == 8 && (mi == 6 || mi == 9)));
        if (!ok) (void) cudaGetLastError();
        dev_ok[dev] = ok ? 1 : -1;
    }
    return dev_ok[dev] > 0 ? 1 : 0;
}
#endif  // STRATA_VERIFY_MAX_T >= 16

static bool hc_wide_enabled() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_HC_WIDE");
        return (v != nullptr && v[0] != '\0') ? std::atoi(v) : 1;
    }();
    return env != 0;
}
#endif  // !defined(__HIPCC__)

static bool fused_gr_q8_wide(const FusedGrArgs* a, int n_tok, float* xn_scratch, void* stream,
                             unsigned long long* stamp_buf, int stamp_i0, bool* out_q8) {
#if defined(__HIPCC__)
    if (!strata::core::r9700_q4_hc_wide() || n_tok < strata::core::r9700_q4_hc_wide_min_t() || n_tok > 64) return false;
#else
    if (!hc_wide_enabled() || n_tok <= kFusedGrMaxT || n_tok > 64) return false;
#endif
    if (a[0].q8_down == nullptr || a[0].q8_up == nullptr || a[0].lo == nullptr ||
        (D % 32) != 0 || (LR % 32) != 0 || (N % 256) != 0 || !dense_i8_tc_supported() || !dense_i8_tc_type_ok(8)) return false;
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)   // hc_soa128_lookup is CUDA-only (the R9700 HIP branch reaches here)
    // Wide AoS kernels (n_tok > 8, e.g. W64 / B >= 9) expect AoS Q8_0 weights; reject SoA128-repacked pointers
    // so fused_gr_read_multi cleanly slices through the 8-token SoA128 path instead of reading SoA bytes as FP16 scales.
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
    if (g_wide_gr_scr[dev].xn_q8 == nullptr) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone)
            wide_gr_ensure_scratch(dev);
    }
    WideGrScratch& scr = g_wide_gr_scr[dev];
    if (scr.xn_q8 == nullptr || scr.lo_q8 == nullptr || scr.u_buf == nullptr) return false;
    if (cudaPeekAtLastError() != cudaSuccess) return false;

    static const int down_ks_env = [] {
        const char* v = std::getenv("STRATA_HC_WIDE_DOWN_KS");
        return (v != nullptr && v[0] != '\0') ? std::atoi(v) : 1;
    }();
#if defined(__HIPCC__)
    (void) down_ks_env;
    const bool use_down_ks = false;
#else
    static const bool down_ks_sm80_bin = [] {
        cudaFuncAttributes fa{};
        const bool ok = cudaFuncGetAttributes(&fa, gr_wide_down_q8_ksplit_kernel<8, 1, 2>) == cudaSuccess && fa.binaryVersion >= 80;
        if (!ok) (void) cudaGetLastError();
        return ok;
    }();
    int dev_cc_maj = 0;
    const bool use_down_ks = down_ks_env != 0 && down_ks_sm80_bin && scr.down_part != nullptr &&
                             (((uintptr_t) a[0].q8_down & 15u) == 0) &&
                             ((D / 32) % (kWideDownKS * 8) == 0) &&
                             cudaDeviceGetAttribute(&dev_cc_maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                             strata::cc_major_of(dev_cc_maj) >= 8;
#endif

    auto* xn_q8 = reinterpret_cast<WideGrQ81Block*>(scr.xn_q8);
    auto* lo_q8 = reinterpret_cast<WideGrQ81Block*>(scr.lo_q8);
#if !defined(__HIPCC__) && STRATA_VERIFY_MAX_T >= 16
    if constexpr (LR == 256 && HC == 4 && (N % 32) == 0) {
        const bool inj_align_ok = !has_inj ||
            (a[0].q8_inject != nullptr ? (((uintptr_t) a[0].q8_inject & 15u) == 0)
                                       : (((uintptr_t) a[0].w_inject & 15u) == 0));
        const bool up_align_ok = (((uintptr_t) a[0].q8_up & 15u) == 0);
        const int fused_mode = (use_down_ks && inj_align_ok && up_align_ok) ? hc_wide_fused_mode() : 0;
        if (fused_mode > 0) {
            gr_wide_norm_q8_smem_kernel<<<dim3(HC, (unsigned) n_tok), 256, 0, st>>>(
                a[0].R, a[0].R_out, a[0].bo_prev, a[0].inj_prev, apply, a[0].w_norm, a[0].eps,
                a[0].rs, xn_scratch, xn_q8);
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, stream);
            const uint8_t* q8_inj_p = has_inj ? a[0].q8_inject : nullptr;
            const uint16_t* bf_inj_p = has_inj ? a[0].w_inject : nullptr;
            // KS=8 across all T=9..64 (0-ULP bit-exact lo vs gr_wide_down_q8_ksplit_kernel!) with multi-CTA
            // folded inject split (ceil(n_tok/16) CTAs/ks -> 160 CTAs = 1 wave at T=64, max 2 tokens/warp!).
            const int inj_ctas = has_inj ? ((n_tok + 15) / 16) : 0;
            const dim3 gd((unsigned) (LR / 16 + inj_ctas), (unsigned) kWideDownKS, 1u);
            if (n_tok <= 16)
                launch_pdl(gr_wide_down_inj_q8_pdl_kernel<8, 1, 2, 8>, gd, dim3(256), 0, st,
                           a[0].q8_down, q8_inj_p, bf_inj_p, xn_scratch, xn_q8, scr.down_part, n_tok);
            else if (n_tok <= 24)
                launch_pdl(gr_wide_down_inj_q8_pdl_kernel<8, 1, 3, 8>, gd, dim3(256), 0, st,
                           a[0].q8_down, q8_inj_p, bf_inj_p, xn_scratch, xn_q8, scr.down_part, n_tok);
            else if (n_tok <= 32)
                launch_pdl(gr_wide_down_inj_q8_pdl_kernel<8, 1, 4, 8>, gd, dim3(256), 0, st,
                           a[0].q8_down, q8_inj_p, bf_inj_p, xn_scratch, xn_q8, scr.down_part, n_tok);
            else
                launch_pdl(gr_wide_down_inj_q8_pdl_kernel<4, 2, 4, 8>, gd, dim3(256), 0, st,
                           a[0].q8_down, q8_inj_p, bf_inj_p, xn_scratch, xn_q8, scr.down_part, n_tok);
            launch_pdl(gr_wide_silu_inj_q8_pdl_kernel<8>, dim3((unsigned) n_tok), dim3(256), 0, st,
                       a[0].lo, scr.down_part, n_tok, lo_q8, has_inj ? a[0].inject_out : nullptr);
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
            auto* q8_dst = want_q8 ? reinterpret_cast<WideGrQ81Block*>(a[0].q8_mixed) : nullptr;
            // T<=16 & T>32: double-buffered up_mix_32 (beat up_mix_16 at T=12/16 by -0.09/-0.02 ms in #376);
            // T=17..32: up_mix_16 (128 CTAs = 1 wave) unless fused_mode==2 forces up_mix_32.
            if (n_tok > 16 && n_tok <= 32 && fused_mode != 2) {
                const dim3 gu((unsigned) (N / 32), (unsigned) ((n_tok + 15) / 16));
                launch_pdl(gr_wide_up_mix_q8_pdl_16_kernel, gu, dim3(256), 0, st,
                           a[0].q8_up, lo_q8, xn_scratch, a[0].mixed, q8_dst, n_tok);
            } else {
                const dim3 gu((unsigned) (N / 32), (unsigned) ((n_tok + 31) / 32));
                launch_pdl(gr_wide_up_mix_q8_pdl_32_kernel, gu, dim3(256), 0, st,
                           a[0].q8_up, lo_q8, xn_scratch, a[0].mixed, q8_dst, n_tok);
            }
            if (out_q8) *out_q8 = want_q8;
            return true;
        }
    }
#endif
    gr_wide_norm_q8_kernel<<<dim3(HC, (unsigned) n_tok), 256, 0, st>>>(
        a[0].R, a[0].R_out, a[0].bo_prev, a[0].inj_prev, apply, a[0].w_norm, a[0].eps,
        a[0].rs, xn_scratch, xn_q8);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, stream);
#if !defined(__HIPCC__)
    if (use_down_ks) {
        const dim3 gd((unsigned) ((LR + 15) / 16), (unsigned) kWideDownKS);
        if (n_tok <= 16) gr_wide_down_q8_ksplit_kernel<8, 1, 2><<<gd, 256, 0, st>>>(a[0].q8_down, xn_q8, scr.down_part, n_tok);
        else if (n_tok <= 24) gr_wide_down_q8_ksplit_kernel<8, 1, 3><<<gd, 256, 0, st>>>(a[0].q8_down, xn_q8, scr.down_part, n_tok);
        else if (n_tok <= 32) gr_wide_down_q8_ksplit_kernel<8, 1, 4><<<gd, 256, 0, st>>>(a[0].q8_down, xn_q8, scr.down_part, n_tok);
        else gr_wide_down_q8_ksplit_kernel<4, 2, 4><<<gd, 256, 0, st>>>(a[0].q8_down, xn_q8, scr.down_part, n_tok);
    } else
#endif
    {
        if (!dense_i8_tc_mmvq(8, a[0].q8_down, scr.xn_q8, a[0].lo, D, LR, n_tok, stream))
            throw std::runtime_error("fused_gr_q8_wide: dense_i8_tc_mmvq(q8_down) failed after residual update");
    }
    if (has_inj) {
        gr_wide_inject_kernel<<<dim3(HC, (unsigned) n_tok), 256, 0, st>>>(
            xn_scratch, a[0].q8_inject, a[0].w_inject, a[0].inject_out, n_tok);
    }
    gr_wide_silu_q8_kernel<<<(unsigned) n_tok, 256, 0, st>>>(a[0].lo, use_down_ks ? scr.down_part : nullptr, n_tok, lo_q8);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, stream);
    if (!dense_i8_tc_mmvq(8, a[0].q8_up, scr.lo_q8, scr.u_buf, LR, D, n_tok, stream))
        throw std::runtime_error("fused_gr_q8_wide: dense_i8_tc_mmvq(q8_up) failed after residual update");
    gr_wide_mix_q8_kernel<<<dim3(N / 256, (unsigned) n_tok), 256, 0, st>>>(
        xn_scratch, scr.u_buf, a[0].mixed, want_q8 ? reinterpret_cast<WideGrQ81Block*>(a[0].q8_mixed) : nullptr);
    if (out_q8) *out_q8 = want_q8;
    return true;
}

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

