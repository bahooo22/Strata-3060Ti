// bf16: native_bf16 - the __HIPCC__ && !STRATA_HIP_GFX906 guard block: bf16_router_wmma_r97_kernel, bf16_gemm_wmma_r97_kernel, bf16_router_wmma_mt_r97_kernel and bf16_gemm_wmma_mt_r97_kernel with their gfx1200 inner guards.

#pragma once

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
// R9700 (gfx1201) 1-launch BF16 WMMA router + shared-expert gate (n_in=2048, n_out=256, T=4..16).
// 17 CTAs (16 router tiles of 16 rows + 1 aux CTA) x 256 threads (8 waves, 8-way K-split = 256 K-elems/wave).
// Cuts 40-layer router GEMV from 1.13 ms -> ~0.15 ms!
__global__ void __launch_bounds__(256) bf16_router_wmma_r97_kernel(
    const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w,
    float* __restrict__ y, int64_t ldy, const uint16_t* __restrict__ w_aux,
    float* __restrict__ y_aux, int64_t ldy_aux, int n_tok) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
    const int tid = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    if (blockIdx.x == 16) {
        // Aux CTA: exact FP32 dot for the 1 shared-expert gate row (w_aux[2048])
        __shared__ float partials[16][8];
        const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(w_aux);
        float acc[16];
#pragma unroll
        for (int k = 0; k < 16; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) {
            const uint32_t wt = __ldg(weights2 + tid + qq * 256);
            const float w0 = f32_from_bf16((uint16_t) wt), w1 = f32_from_bf16((uint16_t) (wt >> 16));
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                if (k < n_tok) {
                    const float2 inp = __ldg(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + (tid + qq * 256));
                    acc[k] = __fmaf_rn(w0, inp.x, acc[k]);
                    acc[k] = __fmaf_rn(w1, inp.y, acc[k]);
                }
            }
        }
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            if (k < n_tok) {
                acc[k] = mmvf_warp_sum(acc[k]);
                if (lane == 0) partials[k][wave] = acc[k];
            }
        }
        __syncthreads();
        if (tid < n_tok) {
            float s = 0.0f;
#pragma unroll
            for (int wv = 0; wv < 8; ++wv) s += partials[tid][wv];
            y_aux[(size_t) tid * ldy_aux] = s;
        }
        return;
    }

    using bf16x8_t = __bf16 __attribute__((ext_vector_type(8)));
    using f32x8_t  = float  __attribute__((ext_vector_type(8)));
    // Each wave handles 256 K-elements (k0 = wave * 256) in 16 steps of 16 -> 16 BF16 WMMAs!
    // Stage X_bf16[16 tokens][256 K] per wave? Better: 16*2048*2 = 64 KB is too big; stream 256 K per CTA?
    // Even cleaner: stage 16 tokens x 16 K per wave in registers directly!
    // Wait: lane (hi, l16) in WMMA needs token l16's K[hi*8 .. hi*8+7]! Every lane reads its OWN 8 floats directly from L2/L1!
    const int l16 = lane & 15;
    const int hi  = lane >> 4;
    const int row0 = (int) blockIdx.x * 16;
    const int r_my = row0 + l16;
    const int k_base = wave * 256;
    const uint16_t* w_row = w + (size_t) r_my * 2048u + k_base;
    const float* x_tok = (l16 < n_tok) ? (x + (size_t) l16 * ldx + k_base) : nullptr;

    f32x8_t c_hi = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32x8_t c_cor = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int ks = 0; ks < 256; ks += 16) {
        // Load 8 BF16 weights for row r_my, K = ks + hi*8 .. +7 (128-bit coalesced load!)
        const uint4 wv = *reinterpret_cast<const uint4*>(w_row + ks + hi * 8);
        const uint32_t wa[4] = {wv.x, wv.y, wv.z, wv.w};
        const bf16x8_t a = __builtin_bit_cast(bf16x8_t, wa);
        // Exact 3-way BF16 split of FP32 x (x = x_hi + x_md + x_lo): FULL 24-bit FP32 mantissa (0 bits lost!)
        uint32_t xb_hi[4] = {0u, 0u, 0u, 0u};
        uint32_t xb_md[4] = {0u, 0u, 0u, 0u};
        uint32_t xb_lo[4] = {0u, 0u, 0u, 0u};
        if (x_tok != nullptr) {
            const float4 x0 = *reinterpret_cast<const float4*>(x_tok + ks + hi * 8);
            const float4 x1 = *reinterpret_cast<const float4*>(x_tok + ks + hi * 8 + 4);
            auto split3 = [](float v, uint32_t& h, uint32_t& m, uint32_t& l) {
                uint32_t u = __float_as_uint(v);
                uint32_t uh = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
                float r1 = v - __uint_as_float(uh);
                uint32_t u1 = __float_as_uint(r1);
                uint32_t um = (u1 + 0x7fffu + ((u1 >> 16) & 1u)) & 0xffff0000u;
                float r2 = r1 - __uint_as_float(um);
                uint32_t u2 = __float_as_uint(r2);
                uint32_t ul = (u2 + 0x7fffu + ((u2 >> 16) & 1u)) >> 16;
                h = uh >> 16; m = um >> 16; l = ul;
            };
            uint32_t h0, m0, l0, h1, m1, l1;
            split3(x0.x, h0, m0, l0); split3(x0.y, h1, m1, l1); xb_hi[0] = h0 | (h1 << 16); xb_md[0] = m0 | (m1 << 16); xb_lo[0] = l0 | (l1 << 16);
            split3(x0.z, h0, m0, l0); split3(x0.w, h1, m1, l1); xb_hi[1] = h0 | (h1 << 16); xb_md[1] = m0 | (m1 << 16); xb_lo[1] = l0 | (l1 << 16);
            split3(x1.x, h0, m0, l0); split3(x1.y, h1, m1, l1); xb_hi[2] = h0 | (h1 << 16); xb_md[2] = m0 | (m1 << 16); xb_lo[2] = l0 | (l1 << 16);
            split3(x1.z, h0, m0, l0); split3(x1.w, h1, m1, l1); xb_hi[3] = h0 | (h1 << 16); xb_md[3] = m0 | (m1 << 16); xb_lo[3] = l0 | (l1 << 16);
        }
        const bf16x8_t b_hi = __builtin_bit_cast(bf16x8_t, xb_hi);
        const bf16x8_t b_md = __builtin_bit_cast(bf16x8_t, xb_md);
        const bf16x8_t b_lo = __builtin_bit_cast(bf16x8_t, xb_lo);
        c_cor = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b_lo, c_cor);
        c_cor = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b_md, c_cor);
        c_hi  = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b_hi, c_hi);
    }
    __shared__ float red[8][16][16];  // 8 KB LDS: [wave][token][row_in_tile]
    if (l16 < n_tok) {
#pragma unroll
        for (int k = 0; k < 8; ++k) red[wave][l16][hi * 8 + k] = c_hi[k] + c_cor[k];
    }
    __syncthreads();
    // 256 threads = 16 tokens x 16 rows -> 1 thread per output!
    const int tk = tid >> 4;
    const int rr = tid & 15;
    if (tk < n_tok) {
        float s = 0.0f;
#pragma unroll
        for (int wv = 0; wv < 8; ++wv) s += red[wv][tk][rr];
        y[(size_t) tk * ldy + row0 + rr] = s;
    }
#else
    (void) x; (void) ldx; (void) w; (void) y; (void) ldy; (void) w_aux; (void) y_aux; (void) ldy_aux; (void) n_tok;
#endif
}

// General R9700 (gfx1201) 2-way BF16 WMMA GEMM for n_in % 256 == 0, n_out % 16 == 0, T <= 16:
// Accelerates ple_key, ple_value, q_idx, k_idx, attn_k, attn_v, and router projections!
__global__ void __launch_bounds__(256) bf16_gemm_wmma_r97_kernel(
    const float* __restrict__ x, int64_t ldx,
    const uint16_t* __restrict__ w, float* __restrict__ y, int64_t ldy,
    int n_in, int n_tok) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
    using bf16x8_t = __bf16 __attribute__((ext_vector_type(8)));
    using f32x8_t  = float  __attribute__((ext_vector_type(8)));
    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int row0 = (int) blockIdx.x * 16;
    const int r_my = row0 + l16;
    const int k_per_wave = n_in >> 3;
    const int k_base = wave * k_per_wave;
    const uint16_t* w_row = w + (size_t) r_my * (size_t) n_in + k_base;
    const float* x_tok = (l16 < n_tok) ? (x + (size_t) l16 * ldx + k_base) : nullptr;

    f32x8_t c_hi = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32x8_t c_cor = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int ks = 0; ks < k_per_wave; ks += 16) {
        const uint4 wv = *reinterpret_cast<const uint4*>(w_row + ks + hi * 8);
        const uint32_t wa[4] = {wv.x, wv.y, wv.z, wv.w};
        const bf16x8_t a = __builtin_bit_cast(bf16x8_t, wa);
        // Exact 3-way BF16 split of FP32 x (x = x_hi + x_md + x_lo): FULL 24-bit FP32 mantissa (0 bits lost!)
        uint32_t xb_hi[4] = {0u, 0u, 0u, 0u};
        uint32_t xb_md[4] = {0u, 0u, 0u, 0u};
        uint32_t xb_lo[4] = {0u, 0u, 0u, 0u};
        if (x_tok != nullptr) {
            const float4 x0 = *reinterpret_cast<const float4*>(x_tok + ks + hi * 8);
            const float4 x1 = *reinterpret_cast<const float4*>(x_tok + ks + hi * 8 + 4);
            auto split3 = [](float v, uint32_t& h, uint32_t& m, uint32_t& l) {
                uint32_t u = __float_as_uint(v);
                uint32_t uh = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
                float r1 = v - __uint_as_float(uh);
                uint32_t u1 = __float_as_uint(r1);
                uint32_t um = (u1 + 0x7fffu + ((u1 >> 16) & 1u)) & 0xffff0000u;
                float r2 = r1 - __uint_as_float(um);
                uint32_t u2 = __float_as_uint(r2);
                uint32_t ul = (u2 + 0x7fffu + ((u2 >> 16) & 1u)) >> 16;
                h = uh >> 16; m = um >> 16; l = ul;
            };
            uint32_t h0, m0, l0, h1, m1, l1;
            split3(x0.x, h0, m0, l0); split3(x0.y, h1, m1, l1); xb_hi[0] = h0 | (h1 << 16); xb_md[0] = m0 | (m1 << 16); xb_lo[0] = l0 | (l1 << 16);
            split3(x0.z, h0, m0, l0); split3(x0.w, h1, m1, l1); xb_hi[1] = h0 | (h1 << 16); xb_md[1] = m0 | (m1 << 16); xb_lo[1] = l0 | (l1 << 16);
            split3(x1.x, h0, m0, l0); split3(x1.y, h1, m1, l1); xb_hi[2] = h0 | (h1 << 16); xb_md[2] = m0 | (m1 << 16); xb_lo[2] = l0 | (l1 << 16);
            split3(x1.z, h0, m0, l0); split3(x1.w, h1, m1, l1); xb_hi[3] = h0 | (h1 << 16); xb_md[3] = m0 | (m1 << 16); xb_lo[3] = l0 | (l1 << 16);
        }
        const bf16x8_t b_hi = __builtin_bit_cast(bf16x8_t, xb_hi);
        const bf16x8_t b_md = __builtin_bit_cast(bf16x8_t, xb_md);
        const bf16x8_t b_lo = __builtin_bit_cast(bf16x8_t, xb_lo);
        c_cor = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b_lo, c_cor);
        c_cor = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b_md, c_cor);
        c_hi  = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b_hi, c_hi);
    }
    __shared__ float red[8][16][16];
    if (l16 < n_tok) {
#pragma unroll
        for (int k = 0; k < 8; ++k) red[wave][l16][hi * 8 + k] = c_hi[k] + c_cor[k];
    }
    __syncthreads();
    const int tk = tid >> 4;
    const int rr = tid & 15;
    if (tk < n_tok) {
        float s = 0.0f;
#pragma unroll
        for (int wv = 0; wv < 8; ++wv) s += red[wv][tk][rr];
        y[(size_t) tk * ldy + row0 + rr] = s;
    }
#else
    (void) x; (void) ldx; (void) w; (void) y; (void) ldy; (void) n_in; (void) n_tok;
#endif
}

template <int MTILE>
__global__ void __launch_bounds__(256) bf16_router_wmma_mt_r97_kernel(
    const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w,
    float* __restrict__ y, int64_t ldy, const uint16_t* __restrict__ w_aux,
    float* __restrict__ y_aux, int64_t ldy_aux, int n_tok) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
    constexpr int kRows = MTILE * 16;
    const int tid = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    if (blockIdx.x == 16) {
        __shared__ float partials[kRows][8];
        const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(w_aux);
        for (int mt = 0; mt < MTILE; ++mt) {
            const int t0 = mt * 16;
            const int nt = min(16, max(0, n_tok - t0));
            if (nt <= 0) break;
            float acc[16] = {};
#pragma unroll
            for (int qq = 0; qq < 4; ++qq) {
                const uint32_t wt = __ldg(weights2 + tid + qq * 256);
                const float w0 = f32_from_bf16((uint16_t) wt), w1 = f32_from_bf16((uint16_t) (wt >> 16));
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    if (k < nt) {
                        const float2 inp = __ldg(reinterpret_cast<const float2*>(x + (size_t) (t0 + k) * ldx) + (tid + qq * 256));
                        acc[k] = __fmaf_rn(w0, inp.x, acc[k]);
                        acc[k] = __fmaf_rn(w1, inp.y, acc[k]);
                    }
                }
            }
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                if (k < nt) {
                    acc[k] = mmvf_warp_sum(acc[k]);
                    if (lane == 0) partials[t0 + k][wave] = acc[k];
                }
            }
        }
        __syncthreads();
        if (tid < n_tok) {
            float s = 0.0f;
#pragma unroll
            for (int wv = 0; wv < 8; ++wv) s += partials[tid][wv];
            y_aux[(size_t) tid * ldy_aux] = s;
        }
        return;
    }

    using bf16x8_t = __bf16 __attribute__((ext_vector_type(8)));
    using f32x8_t  = float  __attribute__((ext_vector_type(8)));
    const int l16 = lane & 15;
    const int hi  = lane >> 4;
    const int row0 = (int) blockIdx.x * 16;
    const int r_my = row0 + l16;
    const int k_base = wave * 256;
    const uint16_t* w_row = w + (size_t) r_my * 2048u + k_base;

    auto split3 = [](float v, uint32_t& h, uint32_t& m, uint32_t& l) {
        uint32_t u = __float_as_uint(v);
        uint32_t uh = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
        float r1 = v - __uint_as_float(uh);
        uint32_t u1 = __float_as_uint(r1);
        uint32_t um = (u1 + 0x7fffu + ((u1 >> 16) & 1u)) & 0xffff0000u;
        float r2 = r1 - __uint_as_float(um);
        uint32_t u2 = __float_as_uint(r2);
        uint32_t ul = (u2 + 0x7fffu + ((u2 >> 16) & 1u)) >> 16;
        h = uh >> 16; m = um >> 16; l = ul;
    };

    f32x8_t c_hi[MTILE], c_cor[MTILE];
#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt) {
        c_hi[mt]  = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        c_cor[mt] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    }

#pragma unroll 1
    for (int ks = 0; ks < 256; ks += 16) {
        const uint4 wv = *reinterpret_cast<const uint4*>(w_row + ks + hi * 8);
        const uint32_t wa[4] = {wv.x, wv.y, wv.z, wv.w};
        const bf16x8_t a = __builtin_bit_cast(bf16x8_t, wa);
#pragma unroll
        for (int mt = 0; mt < MTILE; ++mt) {
            const int tk = mt * 16 + l16;
            uint32_t xb_hi[4] = {0u, 0u, 0u, 0u};
            uint32_t xb_md[4] = {0u, 0u, 0u, 0u};
            uint32_t xb_lo[4] = {0u, 0u, 0u, 0u};
            if (tk < n_tok) {
                const float* xp = x + (size_t) tk * ldx + k_base + ks + hi * 8;
                const float4 x0 = *reinterpret_cast<const float4*>(xp);
                const float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
                uint32_t h0, m0, l0, h1, m1, l1;
                split3(x0.x, h0, m0, l0); split3(x0.y, h1, m1, l1); xb_hi[0] = h0 | (h1 << 16); xb_md[0] = m0 | (m1 << 16); xb_lo[0] = l0 | (l1 << 16);
                split3(x0.z, h0, m0, l0); split3(x0.w, h1, m1, l1); xb_hi[1] = h0 | (h1 << 16); xb_md[1] = m0 | (m1 << 16); xb_lo[1] = l0 | (l1 << 16);
                split3(x1.x, h0, m0, l0); split3(x1.y, h1, m1, l1); xb_hi[2] = h0 | (h1 << 16); xb_md[2] = m0 | (m1 << 16); xb_lo[2] = l0 | (l1 << 16);
                split3(x1.z, h0, m0, l0); split3(x1.w, h1, m1, l1); xb_hi[3] = h0 | (h1 << 16); xb_md[3] = m0 | (m1 << 16); xb_lo[3] = l0 | (l1 << 16);
            }
            c_cor[mt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, __builtin_bit_cast(bf16x8_t, xb_lo), c_cor[mt]);
            c_cor[mt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, __builtin_bit_cast(bf16x8_t, xb_md), c_cor[mt]);
            c_hi[mt]  = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, __builtin_bit_cast(bf16x8_t, xb_hi), c_hi[mt]);
        }
    }
    __shared__ float red[8][kRows][16];
#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt) {
        const int tk = mt * 16 + l16;
        if (tk < n_tok) {
#pragma unroll
            for (int k = 0; k < 8; ++k) red[wave][tk][hi * 8 + k] = c_hi[mt][k] + c_cor[mt][k];
        }
    }
    __syncthreads();
    for (int idx = tid; idx < n_tok * 16; idx += 256) {
        const int tk = idx >> 4;
        const int rr = idx & 15;
        float s = 0.0f;
#pragma unroll
        for (int wv = 0; wv < 8; ++wv) s += red[wv][tk][rr];
        y[(size_t) tk * ldy + row0 + rr] = s;
    }
#else
    (void) x; (void) ldx; (void) w; (void) y; (void) ldy; (void) w_aux; (void) y_aux; (void) ldy_aux; (void) n_tok;
#endif
}

template <int MTILE>
__global__ void __launch_bounds__(256) bf16_gemm_wmma_mt_r97_kernel(
    const float* __restrict__ x, int64_t ldx,
    const uint16_t* __restrict__ w1, float* __restrict__ y1, int64_t ldy1, int n_out1,
    const uint16_t* __restrict__ w2, float* __restrict__ y2, int64_t ldy2,
    int n_in, int n_tok) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
    constexpr int kRows = MTILE * 16;
    using bf16x8_t = __bf16 __attribute__((ext_vector_type(8)));
    using f32x8_t  = float  __attribute__((ext_vector_type(8)));
    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int b1 = n_out1 >> 4;
    const int bx = (int) blockIdx.x;
    const bool is2 = (w2 != nullptr && bx >= b1);
    const uint16_t* w = is2 ? w2 : w1;
    float* y = is2 ? y2 : y1;
    const int64_t ldy = is2 ? ldy2 : ldy1;
    const int row0 = (is2 ? (bx - b1) : bx) * 16;
    const int r_my = row0 + l16;
    const int k_per_wave = n_in >> 3;
    const int k_base = wave * k_per_wave;
    const uint16_t* w_row = w + (size_t) r_my * (size_t) n_in + k_base;

    auto split3 = [](float v, uint32_t& h, uint32_t& m, uint32_t& l) {
        uint32_t u = __float_as_uint(v);
        uint32_t uh = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u;
        float r1 = v - __uint_as_float(uh);
        uint32_t u1 = __float_as_uint(r1);
        uint32_t um = (u1 + 0x7fffu + ((u1 >> 16) & 1u)) & 0xffff0000u;
        float r2 = r1 - __uint_as_float(um);
        uint32_t u2 = __float_as_uint(r2);
        uint32_t ul = (u2 + 0x7fffu + ((u2 >> 16) & 1u)) >> 16;
        h = uh >> 16; m = um >> 16; l = ul;
    };

    f32x8_t c_hi[MTILE], c_cor[MTILE];
#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt) {
        c_hi[mt]  = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        c_cor[mt] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
    }

#pragma unroll 1
    for (int ks = 0; ks < k_per_wave; ks += 16) {
        const uint4 wv = *reinterpret_cast<const uint4*>(w_row + ks + hi * 8);
        const uint32_t wa[4] = {wv.x, wv.y, wv.z, wv.w};
        const bf16x8_t a = __builtin_bit_cast(bf16x8_t, wa);
#pragma unroll
        for (int mt = 0; mt < MTILE; ++mt) {
            const int tk = mt * 16 + l16;
            uint32_t xb_hi[4] = {0u, 0u, 0u, 0u};
            uint32_t xb_md[4] = {0u, 0u, 0u, 0u};
            uint32_t xb_lo[4] = {0u, 0u, 0u, 0u};
            if (tk < n_tok) {
                const float* xp = x + (size_t) tk * ldx + k_base + ks + hi * 8;
                const float4 x0 = *reinterpret_cast<const float4*>(xp);
                const float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
                uint32_t h0, m0, l0, h1, m1, l1;
                split3(x0.x, h0, m0, l0); split3(x0.y, h1, m1, l1); xb_hi[0] = h0 | (h1 << 16); xb_md[0] = m0 | (m1 << 16); xb_lo[0] = l0 | (l1 << 16);
                split3(x0.z, h0, m0, l0); split3(x0.w, h1, m1, l1); xb_hi[1] = h0 | (h1 << 16); xb_md[1] = m0 | (m1 << 16); xb_lo[1] = l0 | (l1 << 16);
                split3(x1.x, h0, m0, l0); split3(x1.y, h1, m1, l1); xb_hi[2] = h0 | (h1 << 16); xb_md[2] = m0 | (m1 << 16); xb_lo[2] = l0 | (l1 << 16);
                split3(x1.z, h0, m0, l0); split3(x1.w, h1, m1, l1); xb_hi[3] = h0 | (h1 << 16); xb_md[3] = m0 | (m1 << 16); xb_lo[3] = l0 | (l1 << 16);
            }
            c_cor[mt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, __builtin_bit_cast(bf16x8_t, xb_lo), c_cor[mt]);
            c_cor[mt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, __builtin_bit_cast(bf16x8_t, xb_md), c_cor[mt]);
            c_hi[mt]  = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, __builtin_bit_cast(bf16x8_t, xb_hi), c_hi[mt]);
        }
    }
    __shared__ float red[8][kRows][16];
#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt) {
        const int tk = mt * 16 + l16;
        if (tk < n_tok) {
#pragma unroll
            for (int k = 0; k < 8; ++k) red[wave][tk][hi * 8 + k] = c_hi[mt][k] + c_cor[mt][k];
        }
    }
    __syncthreads();
    for (int idx = tid; idx < n_tok * 16; idx += 256) {
        const int tk = idx >> 4;
        const int rr = idx & 15;
        float s = 0.0f;
#pragma unroll
        for (int wv = 0; wv < 8; ++wv) s += red[wv][tk][rr];
        y[(size_t) tk * ldy + row0 + rr] = s;
    }
#else
    (void) x; (void) ldx; (void) w1; (void) y1; (void) ldy1; (void) n_out1;
    (void) w2; (void) y2; (void) ldy2; (void) n_in; (void) n_tok;
#endif
}

#endif
