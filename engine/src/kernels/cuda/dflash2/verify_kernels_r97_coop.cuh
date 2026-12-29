// dflash2: verify_kernels_r97_coop
// dflash2 verify: the R9700 cooperative GDN mixer (own __HIPCC__ guard) - GdnCoopScratchR97, gdn_coop_ensure_scratch and gdn_mixer_coop_r97_kernel.

#pragma once

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
namespace {

struct GdnCoopScratchR97 {
    float*    ab_part = nullptr;   // 64 * 32 * 16 floats = 128 KB
    float*    sq_half = nullptr;   // 32 * 32 * 2  floats =   8 KB
    uint32_t* bar     = nullptr;   // 64 uint32s (4 cache lines)
};
GdnCoopScratchR97 g_gdn_coop_scr[64]{};

void gdn_coop_ensure_scratch(int dev) {
    if (dev < 0 || dev >= 64) return;
    auto& s = g_gdn_coop_scr[dev];
    if (s.ab_part != nullptr) return;
    if (cudaMalloc(&s.ab_part, (size_t) 64 * 32 * 16 * sizeof(float)) != cudaSuccess) { s.ab_part = nullptr; return; }
    if (cudaMalloc(&s.sq_half, (size_t) 32 * 32 * 4  * sizeof(float)) != cudaSuccess) { s.sq_half = nullptr; return; }
    if (cudaMalloc(&s.bar, (size_t) 64 * sizeof(uint32_t)) != cudaSuccess) { s.bar = nullptr; return; }
    (void) cudaMemset(s.bar, 0, (size_t) 64 * sizeof(uint32_t));
    (void) cudaStreamSynchronize(nullptr);
}

// 64-CTA (1 CTA/CU, 256 threads = 8 waves/CTA) Persistent Cooperative GDN Mixer Mega-Kernel!
// Fuses gdn_conv_l2_multi + gdn_ab_wmma + 64-CU split-8 GDN recurrence + gdn_out_norm_q8 into 1 launch (90 -> 30 nodes!).
// Exact 3-way BF16 split for a/b (full FP32 mantissa) + exact sequential 4-way split-8 recurrence, <=16 KB LDS, PRIV=0!
__device__ __forceinline__ float gdn_conv4_exact(float v0, float cw0, float v1, float cw1,
                                                 float v2, float cw2, float x, float cw3) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
    float s = v1 * cw1;
    s = fmaf(v0, cw0, s);
    s = fmaf(v2, cw2, s);
    return fmaf(x, cw3, s);
}

template <int MTILE, bool Q, bool EXACT = false>
__global__ void __launch_bounds__(EXACT ? 256 : 512, 1) gdn_mixer_coop_r97_kernel(
    const float* __restrict__ state, const float* __restrict__ conv_hist, const float* __restrict__ qkv,
    const float* __restrict__ conv_w, float* __restrict__ h_out, const float* __restrict__ xm,
    const uint16_t* __restrict__ wa, const uint16_t* __restrict__ wb,
    const float* __restrict__ dt, const float* __restrict__ ssm_a,
    float* __restrict__ gate_out, float* __restrict__ beta_out,
    const float* __restrict__ z, const float* __restrict__ gamma, float eps,
    float* __restrict__ y_out, GdnQ81* __restrict__ xq,
    float* __restrict__ ab_part, float* __restrict__ sq_half, uint32_t* __restrict__ bar,
    int n_tok) {
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
    using bf16x8_t = __bf16 __attribute__((ext_vector_type(8)));
    using f32x8_t  = float  __attribute__((ext_vector_type(8)));
    constexpr int NT    = EXACT ? 256 : 512;
    constexpr int NW    = NT >> 5;       // 8 (EXACT) or 16 (FAST)
    constexpr int kRows = MTILE * 16;
    constexpr int C_DIM = 8192;
    constexpr int HK = 16;
    constexpr int HV = 32;
    constexpr int QK_DIM = S * HK;     // 2048
    constexpr int VAL_DIM = S * HV;    // 4096

    __shared__ uint32_t s_gen;
    __shared__ union {
        float conv_part[4];
        float ab_red[8][kRows][16];    // 8,192 B / 16,384 B
        struct {
            __align__(16) float sk[kRows][S];   //  8 KB / 16 KB
            __align__(16) float sq[kRows][S];   //  8 KB / 16 KB
            __align__(16) float sv[kRows][64];  //  4 KB /  8 KB
            float s_sq[kRows][64];              //  4 KB /  8 KB  (total 24.25 KB / 48.25 KB <= 64 KB!)
            float s_gate[32];
            float s_beta[32];
        } rec;
    } u;

    const int cid  = (int) blockIdx.x;   // 0..63
    const int tid  = (int) threadIdx.x;  // 0..NT-1
    const int wave = tid >> 5;           // 0..NW-1
    const int lane = tid & 31;           // 0..31
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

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

    // ==================== PHASE 0a: Conv + SiLU + L2 Norm (64 CTAs = 64 channel groups, 1 read/tok!) ====================
    {
        const bool need_l2 = (cid < 2 * HK);
        float v0 = 0.f, v1 = 0.f, v2 = 0.f;
        float cw0 = 0.f, cw1 = 0.f, cw2 = 0.f, cw3 = 0.f;
        const int ch = cid * S + tid;
        if (tid < S) {
            v0 = conv_hist[ch * 3 + 0];
            v1 = conv_hist[ch * 3 + 1];
            v2 = conv_hist[ch * 3 + 2];
            cw0 = conv_w[ch * 4 + 0];
            cw1 = conv_w[ch * 4 + 1];
            cw2 = conv_w[ch * 4 + 2];
            cw3 = conv_w[ch * 4 + 3];
        }
#pragma unroll 1
        for (int t = 0; t < n_tok; ++t) {
            float y = 0.f;
            if (tid < S) {
                const float x = qkv[(size_t) t * C_DIM + ch];
                const float sum = EXACT
                    ? gdn_conv4_exact(v0, cw0, v1, cw1, v2, cw2, x, cw3)
                    : (v0 * cw0 + v1 * cw1 + v2 * cw2 + x * cw3);
                y = sum / (1.0f + __expf(-sum));
                v0 = v1; v1 = v2; v2 = x;
                if (need_l2) {
                    float sq = y * y;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
                    if (lane == 0) u.conv_part[wave] = sq;
                }
            }
            if (need_l2) {
                __syncthreads();
                if (tid < S) {
                    const float ss = EXACT
                        ? (((u.conv_part[0] + u.conv_part[1]) + u.conv_part[2]) + u.conv_part[3])
                        : ((u.conv_part[0] + u.conv_part[1]) + (u.conv_part[2] + u.conv_part[3]));
                    y *= rsqrtf(ss + eps);
                }
                __syncthreads();
            }
            if (tid < S) h_out[(size_t) t * C_DIM + ch] = y;
        }
    }

    // ==================== PHASE 0b: GDN Alpha/Beta (EXACT: 1 CTA/row exact gdn_ab_body; FAST: 4 row-tiles x 16 K-splits) ====================
    if constexpr (EXACT) {
        const bool is_beta = (cid >= 32);
        const int r = cid & 31;
        const uint4* w4 = reinterpret_cast<const uint4*>((is_beta ? wb : wa) + (size_t) r * 2048u);
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int jj = 0; jj < 8; ++jj) {
            const int j = lane + 32 * jj;
            const uint4 wv = __ldg(w4 + j);
            const float w0 = __uint_as_float(wv.x << 16), w1 = __uint_as_float(wv.x & 0xffff0000u);
            const float w2 = __uint_as_float(wv.y << 16), w3 = __uint_as_float(wv.y & 0xffff0000u);
            const float w4f = __uint_as_float(wv.z << 16), w5 = __uint_as_float(wv.z & 0xffff0000u);
            const float w6 = __uint_as_float(wv.w << 16), w7 = __uint_as_float(wv.w & 0xffff0000u);
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int tk = wave + p * 8;
                if (tk >= n_tok) break;
                const float* xt = xm + (size_t) tk * 2048u;
                const float4 xa = __ldg(reinterpret_cast<const float4*>(xt + j * 8));
                const float4 xb = __ldg(reinterpret_cast<const float4*>(xt + j * 8 + 4));
                float a = acc[p];
                a = fmaf(w0, xa.x, a); a = fmaf(w1, xa.y, a);
                a = fmaf(w2, xa.z, a); a = fmaf(w3, xa.w, a);
                a = fmaf(w4f, xb.x, a); a = fmaf(w5, xb.y, a);
                a = fmaf(w6, xb.z, a); a = fmaf(w7, xb.w, a);
                acc[p] = a;
            }
        }
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int tk = wave + p * 8;
            if (tk >= n_tok) break;
            float a = acc[p];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            if (lane == 0) {
                if (is_beta) {
                    beta_out[(size_t) tk * HV + r] = 1.0f / (1.0f + __expf(-a));
                } else {
                    const float vv = a + dt[r];
                    const float sp = vv > 20.0f ? vv : log1pf(__expf(vv));
                    gate_out[(size_t) tk * HV + r] = sp * ssm_a[r];
                }
            }
        }
    } else {
        const int rt = cid & 3;          // 0: wa[0..15], 1: wa[16..31], 2: wb[0..15], 3: wb[16..31]
        const int ks = cid >> 2;         // 0..15 -> 128 dims/CTA = 8 waves x 16 dims!
        const bool is_beta = (rt >= 2);
        const int row0 = (rt & 1) * 16;
        const int r_my = row0 + l16;
        if (wave < 8) {
            const int k_base = ks * 128 + wave * 16;
            const uint16_t* w_row = (is_beta ? wb : wa) + (size_t) r_my * 2048u + k_base;

            const uint4 wv = *reinterpret_cast<const uint4*>(w_row + hi * 8);
            const uint32_t wa4[4] = {wv.x, wv.y, wv.z, wv.w};
            const bf16x8_t a = __builtin_bit_cast(bf16x8_t, wa4);

            auto split3 = [](float v, uint32_t& h, uint32_t& m, uint32_t& l) {
                uint32_t ui = __float_as_uint(v);
                uint32_t uh = (ui + 0x7fffu + ((ui >> 16) & 1u)) & 0xffff0000u;
                float r1 = v - __uint_as_float(uh);
                uint32_t u1 = __float_as_uint(r1);
                uint32_t um = (u1 + 0x7fffu + ((u1 >> 16) & 1u)) & 0xffff0000u;
                float r2 = r1 - __uint_as_float(um);
                uint32_t u2 = __float_as_uint(r2);
                uint32_t ul = (u2 + 0x7fffu + ((u2 >> 16) & 1u)) >> 16;
                h = uh >> 16; m = um >> 16; l = ul;
            };

#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                const int tk = mt * 16 + l16;
                uint32_t xb_hi[4] = {0u, 0u, 0u, 0u};
                uint32_t xb_md[4] = {0u, 0u, 0u, 0u};
                uint32_t xb_lo[4] = {0u, 0u, 0u, 0u};
                if (tk < n_tok) {
                    const float* xt = xm + (size_t) tk * 2048u + k_base + hi * 8;
                    const float4 x0 = *reinterpret_cast<const float4*>(xt);
                    const float4 x1 = *reinterpret_cast<const float4*>(xt + 4);
                    uint32_t h0, m0, l0, h1, m1, l1;
                    split3(x0.x, h0, m0, l0); split3(x0.y, h1, m1, l1); xb_hi[0] = h0 | (h1 << 16); xb_md[0] = m0 | (m1 << 16); xb_lo[0] = l0 | (l1 << 16);
                    split3(x0.z, h0, m0, l0); split3(x0.w, h1, m1, l1); xb_hi[1] = h0 | (h1 << 16); xb_md[1] = m0 | (m1 << 16); xb_lo[1] = l0 | (l1 << 16);
                    split3(x1.x, h0, m0, l0); split3(x1.y, h1, m1, l1); xb_hi[2] = h0 | (h1 << 16); xb_md[2] = m0 | (m1 << 16); xb_lo[2] = l0 | (l1 << 16);
                    split3(x1.z, h0, m0, l0); split3(x1.w, h1, m1, l1); xb_hi[3] = h0 | (h1 << 16); xb_md[3] = m0 | (m1 << 16); xb_lo[3] = l0 | (l1 << 16);
                }
                const bf16x8_t b_hi = __builtin_bit_cast(bf16x8_t, xb_hi);
                const bf16x8_t b_md = __builtin_bit_cast(bf16x8_t, xb_md);
                const bf16x8_t b_lo = __builtin_bit_cast(bf16x8_t, xb_lo);
                f32x8_t c_hi  = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                f32x8_t c_cor = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                c_cor = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b_lo, c_cor);
                c_cor = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b_md, c_cor);
                c_hi  = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b_hi, c_hi);
                if (tk < n_tok) {
#pragma unroll
                    for (int k = 0; k < 8; ++k) u.ab_red[wave][tk][hi * 8 + k] = c_hi[k] + c_cor[k];
                }
            }
        }
        __syncthreads();
        for (int idx = tid; idx < n_tok * 16; idx += NT) {
            const int tk = idx >> 4;
            const int rr = idx & 15;
            const float sum = ((u.ab_red[0][tk][rr] + u.ab_red[1][tk][rr]) + (u.ab_red[2][tk][rr] + u.ab_red[3][tk][rr])) +
                              ((u.ab_red[4][tk][rr] + u.ab_red[5][tk][rr]) + (u.ab_red[6][tk][rr] + u.ab_red[7][tk][rr]));
            ab_part[((size_t) (rt * 16 + ks) * (size_t) n_tok + (size_t) tk) * 16u + rr] = sum;
        }
    }

    coop_bar(0);

    // ==================== PHASE 1: Zero-Barrier 64-CU GDN Recurrence (32 heads x 2 V-halves; 16w/RPG=16 FAST, 8w/RPG=32 EXACT) ====================
    const int head = cid >> 1;    // 0..31
    const int half = cid & 1;     // 0..1 -> cols [half*64 .. half*64+63]
    const int qh = STRATA_GDN_QH(head, HK, HV);
    {
        // Phase 1a: Reduce 16 K-splits of alpha/beta (or load exact) + bulk pre-stage sk/sq/sv for ALL n_tok ONCE!
        if constexpr (EXACT) {
            if (tid < n_tok) {
                u.rec.s_gate[tid] = __expf(gate_out[(size_t) tid * HV + head]);
                u.rec.s_beta[tid] = beta_out[(size_t) tid * HV + head];
            }
        } else if (tid < n_tok) {
            const int tk = tid;
            const int rt_a = head >> 4;
            const int rt_b = 2 + rt_a;
            const int rr = head & 15;
            float sa = 0.0f, sb = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 16; ++ks) {
                sa += ab_part[((size_t) (rt_a * 16 + ks) * (size_t) n_tok + (size_t) tk) * 16u + rr];
                sb += ab_part[((size_t) (rt_b * 16 + ks) * (size_t) n_tok + (size_t) tk) * 16u + rr];
            }
            const float vv = sa + dt[head];
            const float sp = vv > 20.0f ? vv : log1pf(__expf(vv));
            const float g_val = sp * ssm_a[head];
            const float b_val = 1.0f / (1.0f + __expf(-sb));
            u.rec.s_gate[tk] = __expf(g_val);
            u.rec.s_beta[tk] = b_val;
            if (half == 0) {
                gate_out[(size_t) tk * HV + head] = g_val;
                beta_out[(size_t) tk * HV + head] = b_val;
            }
        }
        // Bulk coalesced float4 staging of sk[0..n_tok-1], sq[0..n_tok-1], sv[0..n_tok-1] -> ZERO global loads & ZERO barriers inside t-loop!
        for (int idx = tid; idx < n_tok * 32; idx += NT) {
            const int tk = idx >> 5;
            const int j4 = idx & 31;
            const float* ht = h_out + (size_t) tk * C_DIM;
            *reinterpret_cast<float4*>(&u.rec.sk[tk][j4 * 4]) = *reinterpret_cast<const float4*>(ht + QK_DIM + qh * S + j4 * 4);
            *reinterpret_cast<float4*>(&u.rec.sq[tk][j4 * 4]) = *reinterpret_cast<const float4*>(ht + qh * S + j4 * 4);
        }
        for (int idx = tid; idx < n_tok * 16; idx += NT) {
            const int tk = idx >> 4;
            const int j4 = idx & 15;
            const float* ht = h_out + (size_t) tk * C_DIM;
            *reinterpret_cast<float4*>(&u.rec.sv[tk][j4 * 4]) = *reinterpret_cast<const float4*>(ht + 2 * QK_DIM + head * S + half * 64 + j4 * 4);
        }
        __syncthreads();

        const float inv_sqrt_s = rsqrtf((float) S);
        const size_t row_stride = (size_t) HV * S;

        if constexpr (EXACT) {
            // 0-ULP EXACT: 8 waves x 8 cols, 4 row-groups x RPG=32, ZERO barriers inside t-loop!
            const int lc = lane & 7;
            const int rg = lane >> 3;        // 0..3
            const int col64 = wave * 8 + lc;
            const int col = half * 64 + col64;
            const float* base = state + ((size_t) (rg * RPG) * HV + head) * S + col;

            float s[RPG];
#pragma unroll
            for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];

#pragma unroll 1
            for (int t = 0; t < n_tok; ++t) {
                const float gv = u.rec.s_gate[t];
                const float bv = u.rec.s_beta[t];
                const float* sk_t = &u.rec.sk[t][rg * RPG];
                const float* sq_t = &u.rec.sq[t][rg * RPG];
                float kv = 0.0f;
#pragma unroll
                for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk_t[r], kv);
                const float k0 = __shfl_sync(0xffffffffu, kv, lc + 0);
                const float k1 = __shfl_sync(0xffffffffu, kv, lc + 8);
                const float k2 = __shfl_sync(0xffffffffu, kv, lc + 16);
                const float k3 = __shfl_sync(0xffffffffu, kv, lc + 24);
                const float kv_col = k0 + k1 + k2 + k3;

                const float delta = (u.rec.sv[t][col64] - gv * kv_col) * bv;
                float o = 0.0f;
#pragma unroll
                for (int r = 0; r < RPG; ++r) {
                    s[r] = fmaf(gv, s[r], sk_t[r] * delta);
                    o = fmaf(s[r], sq_t[r], o);
                }
                const float o0 = __shfl_sync(0xffffffffu, o, lc + 0);
                const float o1 = __shfl_sync(0xffffffffu, o, lc + 8);
                const float o2 = __shfl_sync(0xffffffffu, o, lc + 16);
                const float o3 = __shfl_sync(0xffffffffu, o, lc + 24);
                if (rg == 0) {
                    const float oc = (o0 + o1 + o2 + o3) * inv_sqrt_s;
                    y_out[(size_t) t * VAL_DIM + head * S + col] = oc;
                    u.rec.s_sq[t][col64] = oc * oc;
                }
            }
            __syncthreads();
            for (int widx = wave; widx < n_tok * 2; widx += 8) {
                const int tk = widx >> 1;
                const int h32 = widx & 1;
                float p = u.rec.s_sq[tk][h32 * 32 + lane];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) p += __shfl_xor_sync(0xffffffffu, p, off);
                if (lane == 0) sq_half[((size_t) tk * HV + head) * 4u + half * 2 + h32] = p;
            }
        } else {
            // FAST: 16 waves x 4 cols, 8 row-groups x RPG16=16 -> HALF VGPRs, 2x compute, ZERO barriers inside t-loop!
            constexpr int RPG16 = S / 8;     // 16
            const int lc = lane & 3;         // 0..3
            const int rg = lane >> 2;        // 0..7
            const int col64 = wave * 4 + lc; // 0..63
            const int col = half * 64 + col64;
            const float* base = state + ((size_t) (rg * RPG16) * HV + head) * S + col;

            float s[RPG16];
#pragma unroll
            for (int r = 0; r < RPG16; ++r) s[r] = base[r * row_stride];

#pragma unroll 1
            for (int t = 0; t < n_tok; ++t) {
                const float gv = u.rec.s_gate[t];
                const float bv = u.rec.s_beta[t];
                const float* sk_t = &u.rec.sk[t][rg * RPG16];
                const float* sq_t = &u.rec.sq[t][rg * RPG16];
                float kv = 0.0f;
#pragma unroll
                for (int r = 0; r < RPG16; ++r) kv = fmaf(s[r], sk_t[r], kv);
                kv += __shfl_xor_sync(0xffffffffu, kv, 4);
                kv += __shfl_xor_sync(0xffffffffu, kv, 8);
                kv += __shfl_xor_sync(0xffffffffu, kv, 16);

                const float delta = (u.rec.sv[t][col64] - gv * kv) * bv;
                float o = 0.0f;
#pragma unroll
                for (int r = 0; r < RPG16; ++r) {
                    s[r] = fmaf(gv, s[r], sk_t[r] * delta);
                    o = fmaf(s[r], sq_t[r], o);
                }
                o += __shfl_xor_sync(0xffffffffu, o, 4);
                o += __shfl_xor_sync(0xffffffffu, o, 8);
                o += __shfl_xor_sync(0xffffffffu, o, 16);
                if (rg == 0) {
                    const float oc = o * inv_sqrt_s;
                    y_out[(size_t) t * VAL_DIM + head * S + col] = oc;
                    u.rec.s_sq[t][col64] = oc * oc;
                }
            }
            __syncthreads();
            for (int tk = wave; tk < n_tok; tk += 16) {
                float p = u.rec.s_sq[tk][lane] + u.rec.s_sq[tk][lane + 32];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) p += __shfl_xor_sync(0xffffffffu, p, off);
                if (lane == 0) sq_half[((size_t) tk * HV + head) * 2u + half] = p;
            }
        }
    }

    coop_bar(1);
    if (cid == 0 && tid == 0) {
        __hip_atomic_store(bar + 48, gen + 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }

    // ==================== PHASE 2: RMSNorm + Gamma * Sigmoid(Z) + Optional Q8_1 Quantize ====================
    for (int widx = wave; widx < n_tok * 2; widx += NW) {
        const int tk = widx >> 1;
        const int blk2 = widx & 1;
        const int col = half * 64 + blk2 * 32 + lane;
        const float ss = EXACT
            ? (((sq_half[((size_t) tk * HV + head) * 4u + 0] + sq_half[((size_t) tk * HV + head) * 4u + 1]) +
                 sq_half[((size_t) tk * HV + head) * 4u + 2]) + sq_half[((size_t) tk * HV + head) * 4u + 3])
            : (sq_half[((size_t) tk * HV + head) * 2u + 0] + sq_half[((size_t) tk * HV + head) * 2u + 1]);
        const float scale = rsqrtf(ss / (float) S + eps);
        const float oc = y_out[(size_t) tk * VAL_DIM + head * S + col];
        const float zz = z[(size_t) tk * VAL_DIM + head * S + col];
        const float yv = oc * scale * gamma[col] * (1.0f / (1.0f + __expf(-zz)));
        y_out[(size_t) tk * VAL_DIM + head * S + col] = yv;
        if constexpr (Q) {
            gdn_q8_1_store(xq, (size_t) tk * VAL_DIM + head * S + col, yv);
        }
    }
#else
    (void) state; (void) conv_hist; (void) qkv; (void) conv_w; (void) h_out; (void) xm;
    (void) wa; (void) wb; (void) dt; (void) ssm_a; (void) gate_out; (void) beta_out;
    (void) z; (void) gamma; (void) eps; (void) y_out; (void) xq;
    (void) ab_part; (void) sq_half; (void) bar; (void) n_tok;
#endif
}
}  // namespace
#endif
