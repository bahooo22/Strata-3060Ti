// gr: gr_r97_wmma_coop_kernel.cuh - fused_gr_coop_r97_kernel

#pragma once

template <int MTILE>
__global__ void __launch_bounds__(512, 1) fused_gr_coop_r97_kernel(
    GrContigR97 g, float* __restrict__ xn_f32, WideGrQ81Block* __restrict__ xn_q8,
    float* __restrict__ down_part, WideGrQ81Block* __restrict__ lo_q8,
    uint32_t* __restrict__ bar, int n_tok) {
#if R97_GR_HAS_WMMA
    constexpr int kRows = MTILE * 16;
    constexpr int kPad  = 520;      // 16 blocks * 32 + 8 padding
    constexpr int NB_N  = N / 32;   // 64
    constexpr int NB_D  = D / 32;   // 256
    constexpr int kInjBase = 4 * 32 * LR;  // 32768 floats

    __shared__ uint32_t s_gen;
    __shared__ union {
        float wred[16];
        struct {
            __align__(8) int8_t s_xq[kRows][kPad];   // 8,320 B / 16,640 B
            float s_xd[kRows][16];                   // 1,024 B /  2,048 B -> 18.7 KB max!
        } x;
        float s_red[8][kRows][16];                   // 8,192 B / 16,384 B
        float gout[kRows][HC][32];                   // 8,192 B / 16,384 B
    } u;

    const int cid  = (int) blockIdx.x;   // 0..63 (1 CTA/CU on R9700!)
    const int tid  = (int) threadIdx.x;  // 0..511 (16 waves/CU!)
    const int wave = tid >> 5;           // 0..15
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

    // ==================== PHASE 0: Norm + Residual-Apply + Q8_1 Quantize (16 waves/CTA) ====================
    const int total_norm = n_tok * HC;
    const bool apply = g.a0.apply;
    for (int item = cid; item < total_norm; item += 64) {
        const int k = item / HC;
        const int c = item - k * HC;
        const float gw = apply ? (2.0f * sigmoidf_(g.a0.inj_prev[(size_t) k * HC + c] / (float) HC)) : 0.0f;
        float rv[4];
        float ss = 0.0f;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int b = wave * 4 + q;
            const int d = b * 32 + lane;
            float v = g.a0.R[(size_t) k * D + c * N + d];
            if (apply) {
                v += gw * g.a0.bo_prev[(size_t) k * N + d];
                g.a0.R_out[(size_t) k * D + c * N + d] = v;
            }
            rv[q] = v;
            ss += v * v;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0) u.wred[wave] = ss;
        __syncthreads();
        if (tid < 16) {
            float tot = u.wred[tid];
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, o);
            if (tid == 0) {
                const float inv0 = rsqrtf(tot / (float) N + g.a0.eps);
                u.wred[0] = inv0;
                g.a0.rs[(size_t) k * HC + c] = inv0;
            }
        }
        __syncthreads();
        const float inv = u.wred[0];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int b = wave * 4 + q;
            const int d = b * 32 + lane;
            const float v = rv[q] * inv * g.a0.w_norm[c * N + d];
            float amax = fabsf(v), qsum = v;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
            const float dd = q8_1_finite(q81_div(amax, 127.0f));
            const int8_t qq = q8_1_quant(v, dd, amax);
            WideGrQ81Block& dst = xn_q8[(size_t) k * NB_D + c * NB_N + b];
            dst.qs[lane] = qq;
            if (lane == 0) dst.ds = q8_1_ds(dd, qsum);
        }
        __syncthreads();
    }

    coop_bar(0);

    // ==================== PHASE 1: Down (256 x 8192) + Inject (4 x 8192) — 16 waves/CTA ====================
    {
        const int rt = cid & 15;     // 0..15 -> rows [rt*16 .. rt*16+15]
        const int ks = cid >> 4;     // 0..3  -> 4 K-splits of 2048 dims = 64 blocks = 4 chunks of 16 blocks!
        const int row0 = rt * 16;
        const int row_my = row0 + l16;
        const uint8_t* w_my = g.a0.q8_down + (size_t) row_my * NB_D * 34u;

        // Zero unused token rows once
        for (int idx = tid; idx < kRows * 16; idx += 512) {
            const int tk = idx >> 4;
            const int b  = idx & 15;
            if (tk >= n_tok) {
                u.x.s_xd[tk][b] = 0.0f;
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
                d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        float acc[MTILE][8];
#pragma unroll
        for (int mt = 0; mt < MTILE; ++mt)
#pragma unroll
            for (int k = 0; k < 8; ++k) acc[mt][k] = 0.0f;

        // 4 chunks of 16 Q8_0 blocks (512 dims per chunk) -> 16 waves all reading consecutive 544 B/row!
#pragma unroll 1
        for (int c16 = 0; c16 < 4; ++c16) {
            const int kb0 = (ks * 4 + c16) * 16;
            for (int idx = tid; idx < n_tok * 16; idx += 512) {
                const int tk = idx >> 4;
                const int b  = idx & 15;
                const WideGrQ81Block& xb = xn_q8[(size_t) tk * NB_D + (kb0 + b)];
                u.x.s_xd[tk][b] = __low2float(xb.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                d2[0] = make_uint2(s32[0], s32[1]); d2[1] = make_uint2(s32[2], s32[3]);
                d2[2] = make_uint2(s32[4], s32[5]); d2[3] = make_uint2(s32[6], s32[7]);
            }
            // Prefetch weight block while LDS sync completes? No, load right after sync
            const uint8_t* blk = w_my + (size_t) (kb0 + wave) * 34u;
            const float dw_my = q8_half(q8_ld16(blk));
            const uint2 a0 = gr_ld64_u(blk + 2 + hi * 8);
            const uint2 a1 = gr_ld64_u(blk + 18 + hi * 8);
            __syncthreads();

            float dw_v[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) dw_v[k] = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                const int tk = mt * 16 + l16;
                const int2 bv0 = *reinterpret_cast<const int2*>(&u.x.s_xq[tk][wave * 32 + hi * 8]);
                const int2 bv1 = *reinterpret_cast<const int2*>(&u.x.s_xq[tk][wave * 32 + 16 + hi * 8]);
                gr_i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = gr_wmma_s8(gr_i8x8_t{(int) a0.x, (int) a0.y}, gr_i8x8_t{bv0.x, bv0.y}, dot);
                dot = gr_wmma_s8(gr_i8x8_t{(int) a1.x, (int) a1.y}, gr_i8x8_t{bv1.x, bv1.y}, dot);
                const float dx = u.x.s_xd[tk][wave];
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[mt][k] = fmaf(dw_v[k] * dx, (float) dot[k], acc[mt][k]);
            }
            __syncthreads();
        }

        // 2-step 16-wave -> 8-slot LDS reduction (keeps LDS <= 16 KB!)
        if (wave < 8) {
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                const int tk = mt * 16 + l16;
                if (tk < n_tok) {
#pragma unroll
                    for (int k = 0; k < 8; ++k) u.s_red[wave][tk][hi * 8 + k] = acc[mt][k];
                }
            }
        }
        __syncthreads();
        if (wave >= 8) {
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                const int tk = mt * 16 + l16;
                if (tk < n_tok) {
#pragma unroll
                    for (int k = 0; k < 8; ++k) u.s_red[wave - 8][tk][hi * 8 + k] += acc[mt][k];
                }
            }
        }
        __syncthreads();
        for (int idx = tid; idx < n_tok * 16; idx += 512) {
            const int tk = idx >> 4;
            const int rr = idx & 15;
            const float sum = ((u.s_red[0][tk][rr] + u.s_red[1][tk][rr]) + (u.s_red[2][tk][rr] + u.s_red[3][tk][rr])) +
                              ((u.s_red[4][tk][rr] + u.s_red[5][tk][rr]) + (u.s_red[6][tk][rr] + u.s_red[7][tk][rr]));
            down_part[((size_t) ks * (size_t) n_tok + (size_t) tk) * LR + row0 + rr] = sum;
        }

        // Inject (4 x 8192): balanced across ALL 64 CTAs (64 K-splits x 4 blocks = 4 waves, ZERO 48-CTA wait!)
        if (g.has_inj) {
            __syncthreads();
            const int ks_inj = cid;
            const bool r_ok = (l16 < HC);
            const uint8_t* wi_my = r_ok ? (g.a0.q8_inject + (size_t) l16 * NB_D * 34u) : nullptr;
            const int kb0 = ks_inj * 4;
            for (int idx = tid; idx < kRows * 4; idx += 512) {
                const int tk = idx >> 2;
                const int b  = idx & 3;
                if (tk < n_tok) {
                    const WideGrQ81Block& xb = xn_q8[(size_t) tk * NB_D + (kb0 + b)];
                    u.x.s_xd[tk][b] = __low2float(xb.ds);
                    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                    uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                    d2[0] = make_uint2(s32[0], s32[1]); d2[1] = make_uint2(s32[2], s32[3]);
                    d2[2] = make_uint2(s32[4], s32[5]); d2[3] = make_uint2(s32[6], s32[7]);
                } else {
                    u.x.s_xd[tk][b] = 0.0f;
                    uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                    d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
                    d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
                }
            }
            const bool w_act = (wave < 4);
            const uint8_t* blk = (r_ok && w_act) ? (wi_my + (size_t) (kb0 + wave) * 34u) : nullptr;
            const float dw_my = (r_ok && w_act) ? q8_half(q8_ld16(blk)) : 0.0f;
            const uint2 a0 = (r_ok && w_act) ? gr_ld64_u(blk + 2 + hi * 8) : make_uint2(0u, 0u);
            const uint2 a1 = (r_ok && w_act) ? gr_ld64_u(blk + 18 + hi * 8) : make_uint2(0u, 0u);
            __syncthreads();

            if (w_act) {
                float dw_v[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) dw_v[k] = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
#pragma unroll
                for (int mt = 0; mt < MTILE; ++mt) {
                    const int tk = mt * 16 + l16;
                    const int2 bv0 = *reinterpret_cast<const int2*>(&u.x.s_xq[tk][wave * 32 + hi * 8]);
                    const int2 bv1 = *reinterpret_cast<const int2*>(&u.x.s_xq[tk][wave * 32 + 16 + hi * 8]);
                    gr_i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                    dot = gr_wmma_s8(gr_i8x8_t{(int) a0.x, (int) a0.y}, gr_i8x8_t{bv0.x, bv0.y}, dot);
                    dot = gr_wmma_s8(gr_i8x8_t{(int) a1.x, (int) a1.y}, gr_i8x8_t{bv1.x, bv1.y}, dot);
                    const float dx = u.x.s_xd[tk][wave];
#pragma unroll
                    for (int k = 0; k < 8; ++k) acc[mt][k] = (dw_v[k] * dx) * (float) dot[k];
                }
            }
            __syncthreads();
            if (w_act) {
#pragma unroll
                for (int mt = 0; mt < MTILE; ++mt) {
                    const int tk = mt * 16 + l16;
                    if (tk < n_tok) {
#pragma unroll
                        for (int k = 0; k < 8; ++k) u.s_red[wave][tk][hi * 8 + k] = acc[mt][k];
                    }
                }
            }
            __syncthreads();
            for (int idx = tid; idx < n_tok * HC; idx += 512) {
                const int tk = idx / HC;
                const int rr = idx - tk * HC;
                const float sum = (u.s_red[0][tk][rr] + u.s_red[1][tk][rr]) + (u.s_red[2][tk][rr] + u.s_red[3][tk][rr]);
                down_part[kInjBase + ((size_t) ks_inj * (size_t) n_tok + (size_t) tk) * HC + rr] = sum;
            }
        }
    }

    coop_bar(1);

    // ==================== PHASE 2: Reduce K-splits + SiLU + Q8_1 + Inject Reduce (balanced across ALL 64 CTAs!) ====================
    {
        const int tot_blk = n_tok * (LR / 32);  // T * 8 blocks (128 @ T=16, 256 @ T=32)
        if (wave == 0) {
            for (int gb = cid; gb < tot_blk; gb += 64) {
                const int tk  = gb >> 3;
                const int b   = gb & 7;
                const int col = b * 32 + lane;
                const float raw = (down_part[((size_t) 0 * n_tok + tk) * LR + col] + down_part[((size_t) 1 * n_tok + tk) * LR + col]) +
                                  (down_part[((size_t) 2 * n_tok + tk) * LR + col] + down_part[((size_t) 3 * n_tok + tk) * LR + col]);
                const float x = raw / (float) HC;
                const float v = x / (1.0f + __expf(-x));
                g.a0.lo[(size_t) tk * LR + col] = v;
                float amax = fabsf(v), qsum = v;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
                const float d = q8_1_finite(q81_div(amax, 127.0f));
                const int8_t qq = q8_1_quant(v, d, amax);
                WideGrQ81Block& dst = lo_q8[(size_t) tk * (LR / 32) + b];
                dst.qs[lane] = qq;
                if (lane == 0) dst.ds = q8_1_ds(d, qsum);
            }
        } else if (g.has_inj && wave == 1 && cid < n_tok) {
            // 32 lanes sum 64 K-splits in 2 loads + warp sum -> 4 streams = 128 ops total!
            const int tk = cid;
#pragma unroll
            for (int rr = 0; rr < HC; ++rr) {
                float p = down_part[kInjBase + ((size_t) lane * (size_t) n_tok + (size_t) tk) * HC + rr] +
                          down_part[kInjBase + ((size_t) (lane + 32) * (size_t) n_tok + (size_t) tk) * HC + rr];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) p += __shfl_xor_sync(0xffffffffu, p, o);
                if (lane == 0) g.a0.inject_out[(size_t) tk * HC + rr] = p;
            }
        }
    }

    coop_bar(2);
    if (cid == 0 && tid == 0) {
        __hip_atomic_store(bar + 48, gen + 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }

    // ==================== PHASE 3: Up (8192 x 256) + Sigmoid Mix + Optional Q8_1 (64 CTAs x 16 waves) ====================
    {
        const int d0 = cid * 32;
        for (int idx = tid; idx < kRows * 8; idx += 512) {
            const int tk = idx >> 3;
            const int b  = idx & 7;
            if (tk < n_tok) {
                const WideGrQ81Block& xb = lo_q8[(size_t) tk * 8 + b];
                u.x.s_xd[tk][b] = __low2float(xb.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                d2[0] = make_uint2(s32[0], s32[1]); d2[1] = make_uint2(s32[2], s32[3]);
                d2[2] = make_uint2(s32[4], s32[5]); d2[3] = make_uint2(s32[6], s32[7]);
            } else {
                u.x.s_xd[tk][b] = 0.0f;
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
                d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
            }
        }
        // 16 waves = 4 streams (c = wave>>2) x 2 col-halves ((wave>>1)&1) x 2 K-halves (kh = wave&1: b=0..3 vs 4..7)!
        const int c = wave >> 2;
        const int half_col = ((wave >> 1) & 1) * 16;
        const int kh = wave & 1;
        const int row_my = c * N + d0 + half_col + l16;
        const uint8_t* w_my = g.a0.q8_up + (size_t) row_my * 8u * 34u;

        // Preload first 2 blocks before __syncthreads() to overlap weight fetch with LDS stage!
        const int b0_init = kh * 4;
        const uint8_t* blk0 = w_my + (size_t) (b0_init + 0) * 34u;
        const uint8_t* blk1 = w_my + (size_t) (b0_init + 1) * 34u;
        float dw0 = q8_half(q8_ld16(blk0));
        uint2 a0_0 = gr_ld64_u(blk0 + 2 + hi * 8), a1_0 = gr_ld64_u(blk0 + 18 + hi * 8);
        float dw1 = q8_half(q8_ld16(blk1));
        uint2 a0_1 = gr_ld64_u(blk1 + 2 + hi * 8), a1_1 = gr_ld64_u(blk1 + 18 + hi * 8);
        __syncthreads();

        float acc[MTILE][8];
#pragma unroll
        for (int mt = 0; mt < MTILE; ++mt)
#pragma unroll
            for (int k = 0; k < 8; ++k) acc[mt][k] = 0.0f;

        auto do_blk = [&](int b_idx, float dw_my, uint2 a0, uint2 a1) {
            float dw_v[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) dw_v[k] = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                const int tk = mt * 16 + l16;
                const int2 bv0 = *reinterpret_cast<const int2*>(&u.x.s_xq[tk][b_idx * 32 + hi * 8]);
                const int2 bv1 = *reinterpret_cast<const int2*>(&u.x.s_xq[tk][b_idx * 32 + 16 + hi * 8]);
                gr_i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = gr_wmma_s8(gr_i8x8_t{(int) a0.x, (int) a0.y}, gr_i8x8_t{bv0.x, bv0.y}, dot);
                dot = gr_wmma_s8(gr_i8x8_t{(int) a1.x, (int) a1.y}, gr_i8x8_t{bv1.x, bv1.y}, dot);
                const float dx = u.x.s_xd[tk][b_idx];
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[mt][k] = fmaf(dw_v[k] * dx, (float) dot[k], acc[mt][k]);
            }
        };

        // Issue loads for blocks 2 & 3 while executing WMMAs for blocks 0 & 1!
        const uint8_t* blk2 = w_my + (size_t) (b0_init + 2) * 34u;
        const uint8_t* blk3 = w_my + (size_t) (b0_init + 3) * 34u;
        float dw2 = q8_half(q8_ld16(blk2));
        uint2 a0_2 = gr_ld64_u(blk2 + 2 + hi * 8), a1_2 = gr_ld64_u(blk2 + 18 + hi * 8);
        float dw3 = q8_half(q8_ld16(blk3));
        uint2 a0_3 = gr_ld64_u(blk3 + 2 + hi * 8), a1_3 = gr_ld64_u(blk3 + 18 + hi * 8);

        do_blk(b0_init + 0, dw0, a0_0, a1_0);
        do_blk(b0_init + 1, dw1, a0_1, a1_1);
        do_blk(b0_init + 2, dw2, a0_2, a1_2);
        do_blk(b0_init + 3, dw3, a0_3, a1_3);

        __syncthreads();
        // Combine K-halves kh=0 and kh=1 in-place via u.gout (zero extra LDS!)
        if (kh == 0) {
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                const int tk = mt * 16 + l16;
                if (tk < n_tok) {
#pragma unroll
                    for (int k = 0; k < 8; ++k) u.gout[tk][c][half_col + hi * 8 + k] = acc[mt][k];
                }
            }
        }
        __syncthreads();
        if (kh == 1) {
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                const int tk = mt * 16 + l16;
                if (tk < n_tok) {
                    const float* rbase = (g.a0.apply ? g.a0.R_out : g.a0.R) + (size_t) tk * D + c * N + d0 + half_col + hi * 8;
                    const float* wnbase = g.a0.w_norm + c * N + d0 + half_col + hi * 8;
                    const float inv_rs = g.a0.rs[(size_t) tk * HC + c];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float tot_up = u.gout[tk][c][half_col + hi * 8 + k] + acc[mt][k];
                        u.gout[tk][c][half_col + hi * 8 + k] = (rbase[k] * inv_rs * wnbase[k]) * sigmoidf_(tot_up);
                    }
                }
            }
        }
        __syncthreads();
        for (int tk = wave; tk < n_tok; tk += 16) {
            float sum = 0.0f;
#pragma unroll
            for (int sc = 0; sc < HC; ++sc) sum += u.gout[tk][sc][lane];
            const float xi = sum / (float) HC;
            g.a0.mixed[(size_t) tk * N + d0 + lane] = xi;
            if (g.want_q8) {
                float amax = fabsf(xi), qsum = xi;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
                const float d = q8_1_finite(q81_div(amax, 127.0f));
                const int8_t qq = q8_1_quant(xi, d, amax);
                GrQ81* y = reinterpret_cast<GrQ81*>(g.a0.q8_mixed) + (size_t) tk * NB_N + cid;
                y->qs[lane] = qq;
                if (lane == 0) y->ds = q8_1_ds(d, qsum);
            }
        }
    }
#else
    (void) g; (void) xn_f32; (void) xn_q8; (void) down_part; (void) lo_q8; (void) bar; (void) n_tok;
#endif
}

// ---- Phase 3: 0-ULP Exact 64-CTA Cooperative Hyper-Connections (HC0/HC1, T=1..32, PRIV=0) ----
// Replaces 3-kernel (T<=16) / 6-kernel (T=17..32) launch sequence with ONE 64-CTA x 512t cooperative kernel:
//   - Zero 8-CTA wave tail (64 CTAs on 64 CUs instead of 136 CTAs!)
//   - 2.1x less R/w_norm reads in Phase 0 (8 row-groups x 32 rows instead of 17 x 16)
//   - Single-pass w_down & w_up reads for T=17..32 (MTILE=2 -> 2x less weight traffic!)
//   - Exact 0-ULP bit-for-bit identical FP32 arithmetic to gr_down_q8_r97 / gr_mid_q8_r97 / gr_up_q8_r97!
template <int K0, int P, int kRows, int KTILE>
__device__ __forceinline__ void gr_r97_fma4_lds_mt(float* __restrict__ acc, float4 w,
                                                   const float (&xs)[kRows][KTILE], int t0, int v_tile) {
    auto one = [&](int k, float& a) {
        const float4 x = *reinterpret_cast<const float4*>(&xs[t0 + k][v_tile]);
        a = fmaf(w.x, x.x, a); a = fmaf(w.y, x.y, a);
        a = fmaf(w.z, x.z, a); a = fmaf(w.w, x.w, a);
    };
    if constexpr (K0 + 0 < P) one(K0 + 0, acc[K0 + 0]);
    if constexpr (K0 + 1 < P) one(K0 + 1, acc[K0 + 1]);
    if constexpr (K0 + 2 < P) one(K0 + 2, acc[K0 + 2]);
    if constexpr (K0 + 3 < P) one(K0 + 3, acc[K0 + 3]);
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (K0 + 0 < P) asm volatile("" : "+v"(acc[K0 + 0]));
    if constexpr (K0 + 1 < P) asm volatile("" : "+v"(acc[K0 + 1]));
    if constexpr (K0 + 2 < P) asm volatile("" : "+v"(acc[K0 + 2]));
    if constexpr (K0 + 3 < P) asm volatile("" : "+v"(acc[K0 + 3]));
#endif
}

template <int K0, int P, int kRows>
__device__ __forceinline__ void gr_r97_up_fma4_mt(float* __restrict__ acc, const float4* __restrict__ w,
                                                  const float (&lo)[kRows][LR], int t0, int lane) {
    auto one = [&](int k, float& a) {
#pragma unroll
        for (int s = 0; s < Q8_UPS; ++s) {
            const int v = 4 * lane + 128 * s;
            if (v < LR) {
                const float4 x = *reinterpret_cast<const float4*>(&lo[t0 + k][v]);
                a = fmaf(w[s].x, x.x, a); a = fmaf(w[s].y, x.y, a);
                a = fmaf(w[s].z, x.z, a); a = fmaf(w[s].w, x.w, a);
            }
        }
    };
    if constexpr (K0 + 0 < P) one(K0 + 0, acc[K0 + 0]);
    if constexpr (K0 + 1 < P) one(K0 + 1, acc[K0 + 1]);
    if constexpr (K0 + 2 < P) one(K0 + 2, acc[K0 + 2]);
    if constexpr (K0 + 3 < P) one(K0 + 3, acc[K0 + 3]);
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (K0 + 0 < P) asm volatile("" : "+v"(acc[K0 + 0]));
    if constexpr (K0 + 1 < P) asm volatile("" : "+v"(acc[K0 + 1]));
    if constexpr (K0 + 2 < P) asm volatile("" : "+v"(acc[K0 + 2]));
    if constexpr (K0 + 3 < P) asm volatile("" : "+v"(acc[K0 + 3]));
#endif
}

__device__ __forceinline__ float gr_exact_mul_add(float sum, float x, float s) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
    return sum + (x * s);
}

