// dflash2: verify_kernels_r97_wmma
// dflash2 verify: the R9700 (gfx1201, wave32) WMMA kernels (own __HIPCC__ guard) - ab_wmma_r97/t32, step_split8_r97 and out_norm_r97.

#pragma once

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
// R9700 (gfx1201, wave32): 2-way BF16 WMMA GDN alpha+beta gate projection (64 rows x 2048 K, T <= 16).
__global__ void __launch_bounds__(256) gdn_ab_wmma_r97_kernel(
    const float* __restrict__ x, const uint16_t* __restrict__ wa, const uint16_t* __restrict__ wb,
    const float* __restrict__ dt, const float* __restrict__ ssm_a,
    float* __restrict__ gate, float* __restrict__ beta, int n_tok) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
    using bf16x8_t = __bf16 __attribute__((ext_vector_type(8)));
    using f32x8_t  = float  __attribute__((ext_vector_type(8)));
    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int bx   = (int) blockIdx.x;
    const bool is_beta = (bx >= 2);
    const int row0 = (bx & 1) * 16;
    const int r_my = row0 + l16;
    const int k_base = wave * 256;
    const uint16_t* w_row = (is_beta ? wb : wa) + (size_t) r_my * 2048u + k_base;
    const float* x_tok = (l16 < n_tok) ? (x + (size_t) l16 * 2048u + k_base) : nullptr;

    f32x8_t c_hi = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    f32x8_t c_cor = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int ks = 0; ks < 256; ks += 16) {
        const uint4 wv = *reinterpret_cast<const uint4*>(w_row + ks + hi * 8);
        const uint32_t wa4[4] = {wv.x, wv.y, wv.z, wv.w};
        const bf16x8_t a = __builtin_bit_cast(bf16x8_t, wa4);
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
        float a = 0.0f;
#pragma unroll
        for (int wv = 0; wv < 8; ++wv) a += red[wv][tk][rr];
        const int r = row0 + rr;
        if (is_beta) {
            beta[(size_t) tk * 32u + r] = 1.0f / (1.0f + __expf(-a));
        } else {
            const float v = a + dt[r];
            const float sp = v > 20.0f ? v : log1pf(__expf(v));
            gate[(size_t) tk * 32u + r] = sp * ssm_a[r];
        }
    }
#else
    (void) x; (void) wa; (void) wb; (void) dt; (void) ssm_a; (void) gate; (void) beta; (void) n_tok;
#endif
}


__global__ void __launch_bounds__(256) gdn_ab_wmma_t32_r97_kernel(
    const float* __restrict__ x, const uint16_t* __restrict__ wa, const uint16_t* __restrict__ wb,
    const float* __restrict__ dt, const float* __restrict__ ssm_a,
    float* __restrict__ gate, float* __restrict__ beta, int n_tok) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
    using bf16x8_t = __bf16 __attribute__((ext_vector_type(8)));
    using f32x8_t  = float  __attribute__((ext_vector_type(8)));
    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int bx   = (int) blockIdx.x;
    const bool is_beta = (bx >= 2);
    const int row0 = (bx & 1) * 16;
    const int r_my = row0 + l16;
    const int k_base = wave * 256;
    const uint16_t* w_row = (is_beta ? wb : wa) + (size_t) r_my * 2048u + k_base;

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

    f32x8_t c_hi[2]  = {{0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}};
    f32x8_t c_cor[2] = {{0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}};
#pragma unroll 1
    for (int ks = 0; ks < 256; ks += 16) {
        const uint4 wv = *reinterpret_cast<const uint4*>(w_row + ks + hi * 8);
        const uint32_t wa4[4] = {wv.x, wv.y, wv.z, wv.w};
        const bf16x8_t a = __builtin_bit_cast(bf16x8_t, wa4);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int tk = mt * 16 + l16;
            uint32_t xb_hi[4] = {0u, 0u, 0u, 0u};
            uint32_t xb_md[4] = {0u, 0u, 0u, 0u};
            uint32_t xb_lo[4] = {0u, 0u, 0u, 0u};
            if (tk < n_tok) {
                const float* xp = x + (size_t) tk * 2048u + k_base + ks + hi * 8;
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
    __shared__ float red[8][32][16];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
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
        float a = 0.0f;
#pragma unroll
        for (int wv = 0; wv < 8; ++wv) a += red[wv][tk][rr];
        const int r = row0 + rr;
        if (is_beta) {
            beta[(size_t) tk * 32u + r] = 1.0f / (1.0f + __expf(-a));
        } else {
            const float v = a + dt[r];
            const float sp = v > 20.0f ? v : log1pf(__expf(v));
            gate[(size_t) tk * 32u + r] = sp * ssm_a[r];
        }
    }
#else
    (void) x; (void) wa; (void) wb; (void) dt; (void) ssm_a; (void) gate; (void) beta; (void) n_tok;
#endif
}

// R9700 (gfx1201, wave32): 512-CTA, 1-wave32/CTA, 0-barrier, 0-ULP bit-exact GDN recurrence (GS_COLS8 = 8, RG = 4).
template<bool OUT, bool RO_STATE>
__global__ void __launch_bounds__(32) gdn_step_split8_r97_kernel(
    float* __restrict__ state, const float* __restrict__ hbuf, int C,
    const float* __restrict__ gate, const float* __restrict__ beta, float* __restrict__ y,
    int h_k, int h_v, int T, const int32_t* __restrict__ n_keep, int t_out_begin) {
    __shared__ __align__(16) float sk[S], sq[S];
    const int head = (int) blockIdx.x;
    const int c0 = (int) blockIdx.y * 8;
    const int lane = (int) threadIdx.x;
    const int lc = lane & 7;
    const int rg = lane >> 3;
    const int col = c0 + lc;
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    const int qk = S * h_k;
    const int value_dim = S * h_v;
    const size_t row_stride = (size_t) h_v * S;
    const int n = RO_STATE ? T : (n_keep ? *n_keep : T);

    float s[RPG];
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
#pragma unroll
    for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];

    const float inv_sqrt_s = rsqrtf((float) S);
    for (int t = 0; t < n; ++t) {
        const float* ht = hbuf + (size_t) t * C;
        *reinterpret_cast<float4*>(&sk[lane * 4]) = *reinterpret_cast<const float4*>(ht + qk + qh * S + lane * 4);
        *reinterpret_cast<float4*>(&sq[lane * 4]) = *reinterpret_cast<const float4*>(ht + qh * S + lane * 4);
        #if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_wave_barrier();
#endif

        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        const float k0 = __shfl_sync(0xffffffffu, kv, lc + 0);
        const float k1 = __shfl_sync(0xffffffffu, kv, lc + 8);
        const float k2 = __shfl_sync(0xffffffffu, kv, lc + 16);
        const float k3 = __shfl_sync(0xffffffffu, kv, lc + 24);
        const float kv_col = ((k0 + k1) + k2) + k3;

        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        if constexpr (OUT) {
            const float o0 = __shfl_sync(0xffffffffu, o, lc + 0);
            const float o1 = __shfl_sync(0xffffffffu, o, lc + 8);
            const float o2 = __shfl_sync(0xffffffffu, o, lc + 16);
            const float o3 = __shfl_sync(0xffffffffu, o, lc + 24);
            if (rg == 0 && t >= t_out_begin)
                y[(size_t) t * value_dim + head * S + col] = (((o0 + o1) + o2) + o3) * inv_sqrt_s;
        }
    }
    if constexpr (!RO_STATE) {
        if (n_keep != nullptr && n > 0) {
#pragma unroll
            for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
        }
    }
}

template<bool Q>
__global__ void __launch_bounds__(S) gdn_out_norm_r97_kernel(
    const float* __restrict__ z, const float* __restrict__ gamma, float eps,
    float* __restrict__ y, int h_v, int T, const int32_t* __restrict__ n_keep,
    int t_out_begin, GdnQ81* __restrict__ xq) {
    __shared__ float wsum[4];
    const int head = (int) blockIdx.x;
    const int t = (int) blockIdx.y + t_out_begin;
    const int col = (int) threadIdx.x;
    const int n = n_keep ? *n_keep : T;
    if (t >= n) return;
    const int value_dim = S * h_v;
    const float oc = y[(size_t) t * value_dim + head * S + col];
    float sq_part = oc * oc;
#pragma unroll
    for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
    if ((col & 31) == 0) wsum[col >> 5] = sq_part;
    __syncthreads();
    const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
    const float scale = rsqrtf(ss / (float) S + eps);
    const float zz = z[(size_t) t * value_dim + head * S + col];
    const float yv = oc * scale * gamma[col] * (1.0f / (1.0f + __expf(-zz)));
    y[(size_t) t * value_dim + head * S + col] = yv;
    if constexpr (Q) {
        gdn_q8_1_store(xq, (size_t) (t - t_out_begin) * value_dim + head * S + col, yv);
    }
}
#endif
