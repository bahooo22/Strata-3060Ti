// s2: part of the shared_expert monolith: the R9700 cooperative scratch and the router-shared coop kernel template (monolith lines 1225-1783)
// shared_expert_r97_coop.cuh - part of the shared_expert monolith: the R9700 cooperative scratch and the router-shared coop kernel template (monolith lines 1225-1783)

#pragma once

// ---- Addition 2 Stage 3A: 64-CTA Cooperative Persistent Router + ScalarGate + VRAM-Sorted Plan + Shared Expert ----
struct RshCoopScratchR97 {
    float* router_part = nullptr;  // 4 * 32 * 256 floats = 128 KB
    uint32_t* bar = nullptr;       // 64 uint32s (4 cache-line-isolated monotonic barrier counters)
    bool attempted = false;
};
static RshCoopScratchR97 g_rsh_coop_scr[64];

static void rsh_coop_ensure_scratch(int dev) {
    if (dev < 0 || dev >= 64) return;
    RshCoopScratchR97& s = g_rsh_coop_scr[dev];
    if (s.router_part != nullptr || s.attempted) return;
    s.attempted = true;
    if (cudaMalloc(&s.router_part, (size_t) 4u * 32u * 256u * sizeof(float)) != cudaSuccess ||
        cudaMalloc(&s.bar, 64u * sizeof(uint32_t)) != cudaSuccess) {
        if (s.router_part) cudaFree(s.router_part);
        if (s.bar) cudaFree(s.bar);
        s.router_part = nullptr; s.bar = nullptr;
        (void) cudaGetLastError();
    } else {
        (void) cudaMemset(s.bar, 0, 64u * sizeof(uint32_t));
        (void) cudaStreamSynchronize(nullptr);
    }
}

__device__ __forceinline__ float rsh_bf16_to_f32(uint16_t b) {
    return __uint_as_float((uint32_t) b << 16);
}

__device__ __forceinline__ float rsh_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ void rsh_topk_256x8_warp(const float* __restrict__ logits,
                                                    int32_t* __restrict__ ids,
                                                    float* __restrict__ weights,
                                                    int lane) {
    float values[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        float v = logits[lane + i * 32];
        values[i] = __isnanf(v) ? -3.402823466e+38f : v;
    }
    float sel_logit = -3.402823466e+38f;
    float top0_logit = -3.402823466e+38f;
    int32_t sel_eid = -1;
#pragma unroll
    for (int rank = 0; rank < 8; ++rank) {
        float best = values[0];
        int expert = lane;
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            if (values[i] > best) { best = values[i]; expert = lane + i * 32; }
        }
#pragma unroll
        for (int mask = 16; mask; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask, 32);
            const int other_id = __shfl_xor_sync(0xffffffffu, expert, mask, 32);
            if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
        }
        if (rank == 0) top0_logit = best;
        if ((expert & 31) == lane) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (lane + i * 32 == expert) values[i] = -INFINITY;
            }
        }
        if (rank == lane) { sel_logit = best; sel_eid = expert; }
    }
    const float w_raw = (lane < 8) ? expf(sel_logit - top0_logit) : 0.0f;
    float selected_sum = w_raw;
#pragma unroll
    for (int mask = 16; mask; mask >>= 1) selected_sum += __shfl_xor_sync(0xffffffffu, selected_sum, mask, 32);
    selected_sum = fmaxf(selected_sum, 6.103515625e-5f);
    if (lane < 8) {
        ids[lane] = sel_eid;
        weights[lane] = w_raw / selected_sum;
    }
}

template <int MTILE>
__global__ void __launch_bounds__(256, 1) router_shared_coop_r97_kernel(
    RouterSharedCoopArgsR97 a, float* __restrict__ router_part,
    uint32_t* __restrict__ bar, int n_tok, int vsort_mode) {
#if R97_SH_HAS_WMMA
    using bf16x8_t = __bf16 __attribute__((ext_vector_type(8)));
    using f32x8_t  = float  __attribute__((ext_vector_type(8)));
    constexpr int kRows = MTILE * 16;
    constexpr int kPad  = 264;

    __shared__ uint32_t s_gen;
    __shared__ union {
        struct {
            __align__(8) int8_t s_xq[kRows][kPad];   // 4,224 B / 8,448 B
            float s_xd[kRows][8];                    //   512 B / 1,024 B
        } x;
        float s_red[8][kRows][16];                   // 8,192 B / 16,384 B
        struct {
            float s_logits[256];
            float s_wsum[8];
        } rt;
        struct {
            int32_t s_cnt[256];
            int32_t s_grp_start[256];
            uint32_t s_key[256];
            int32_t s_pref[256];
            int32_t s_ids[256];
            int32_t s_rank[256];
            int32_t s_err;
            int32_t s_wsum[8];
        } pl;
    } u;

    const int cid  = (int) blockIdx.x;   // 0..63
    const int tid  = (int) threadIdx.x;  // 0..255
    const int wave = tid >> 5;           // 0..7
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

    // ==================== PHASE 0A: Router (256 x 2048 BF16, 16 tiles x 4 K-splits = 64 CTAs) ====================
    {
        const int row_tile = cid >> 2;  // 0..15
        const int ks       = cid & 3;   // 0..3
        const int row0     = row_tile * 16;
        const int r_my     = row0 + l16;
        const int k_base   = ks * 512 + wave * 64;
        const uint16_t* w_row = a.w_router + (size_t) r_my * 2048u + k_base;

        auto split2 = [](float v, uint32_t& h, uint32_t& m) {
            uint32_t uv = __float_as_uint(v);
            uint32_t uh = (uv + 0x7fffu + ((uv >> 16) & 1u)) & 0xffff0000u;
            float r1 = v - __uint_as_float(uh);
            uint32_t u1 = __float_as_uint(r1);
            uint32_t um = (u1 + 0x7fffu + ((u1 >> 16) & 1u)) >> 16;
            h = uh >> 16; m = um;
        };

        f32x8_t c_hi[MTILE], c_cor[MTILE];
#pragma unroll
        for (int mt = 0; mt < MTILE; ++mt) {
            c_hi[mt]  = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
            c_cor[mt] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
        }
#pragma unroll 1
        for (int k_step = 0; k_step < 64; k_step += 16) {
            const uint4 wv = *reinterpret_cast<const uint4*>(w_row + k_step + hi * 8);
            const uint32_t wa[4] = {wv.x, wv.y, wv.z, wv.w};
            const bf16x8_t aa = __builtin_bit_cast(bf16x8_t, wa);
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                const int tk = mt * 16 + l16;
                uint32_t xb_hi[4] = {0u, 0u, 0u, 0u};
                uint32_t xb_md[4] = {0u, 0u, 0u, 0u};
                if (tk < n_tok) {
                    const float* xp = a.x + (size_t) tk * 2048u + k_base + k_step + hi * 8;
                    const float4 x0 = *reinterpret_cast<const float4*>(xp);
                    const float4 x1 = *reinterpret_cast<const float4*>(xp + 4);
                    uint32_t h0, m0, h1, m1;
                    split2(x0.x, h0, m0); split2(x0.y, h1, m1); xb_hi[0] = h0 | (h1 << 16); xb_md[0] = m0 | (m1 << 16);
                    split2(x0.z, h0, m0); split2(x0.w, h1, m1); xb_hi[1] = h0 | (h1 << 16); xb_md[1] = m0 | (m1 << 16);
                    split2(x1.x, h0, m0); split2(x1.y, h1, m1); xb_hi[2] = h0 | (h1 << 16); xb_md[2] = m0 | (m1 << 16);
                    split2(x1.z, h0, m0); split2(x1.w, h1, m1); xb_hi[3] = h0 | (h1 << 16); xb_md[3] = m0 | (m1 << 16);
                }
                c_cor[mt] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(aa, __builtin_bit_cast(bf16x8_t, xb_md), c_cor[mt]);
                c_hi[mt]  = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(aa, __builtin_bit_cast(bf16x8_t, xb_hi), c_hi[mt]);
            }
        }
#pragma unroll
        for (int mt = 0; mt < MTILE; ++mt) {
            const int tk = mt * 16 + l16;
            if (tk < n_tok) {
#pragma unroll
                for (int k = 0; k < 8; ++k) u.s_red[wave][tk][hi * 8 + k] = c_hi[mt][k] + c_cor[mt][k];
            }
        }
        __syncthreads();
        for (int idx = tid; idx < n_tok * 16; idx += 256) {
            const int tk = idx >> 4;
            const int rr = idx & 15;
            const float sum = ((u.s_red[0][tk][rr] + u.s_red[1][tk][rr]) + (u.s_red[2][tk][rr] + u.s_red[3][tk][rr])) +
                              ((u.s_red[4][tk][rr] + u.s_red[5][tk][rr]) + (u.s_red[6][tk][rr] + u.s_red[7][tk][rr]));
            router_part[((size_t) ks * (size_t) n_tok + (size_t) tk) * 256u + row0 + rr] = sum;
        }
        __syncthreads();
    }

    // ==================== PHASE 0B: Shared Scalar Gate (1 x 2048 BF16, 1 CTA per token!) ====================
    if (cid < n_tok) {
        const uint32_t* w2 = reinterpret_cast<const uint32_t*>(a.w_sgi);
        const float2* x2 = reinterpret_cast<const float2*>(a.x + (size_t) cid * 2048u);
        float s = 0.0f;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int p = tid + q * 256;
            const uint32_t pk = __ldg(w2 + p);
            const float2 xv = x2[p];
            s = __fmaf_rn(rsh_bf16_to_f32((uint16_t) pk), xv.x, s);
            s = __fmaf_rn(rsh_bf16_to_f32((uint16_t) (pk >> 16)), xv.y, s);
        }
        s = rsh_warp_sum(s);
        if (lane == 0) u.rt.s_wsum[wave] = s;
        __syncthreads();
        if (tid == 0) {
            a.sh_g[cid] = (u.rt.s_wsum[0] + u.rt.s_wsum[1] + u.rt.s_wsum[2] + u.rt.s_wsum[3]) +
                          (u.rt.s_wsum[4] + u.rt.s_wsum[5] + u.rt.s_wsum[6] + u.rt.s_wsum[7]);
        }
        __syncthreads();
    }

    // ==================== PHASE 0C: Shared Gate (512) + Shared Up (512) = 64 CTAs ====================
    {
        const bool is_up = (cid >= 32);
        const int row0 = (cid & 31) * 16;
        const uint8_t* w_my = static_cast<const uint8_t*>(is_up ? a.w_sh_up : a.w_sh_gate) + (size_t) (row0 + l16) * 64u * 34u;
        float* dst = is_up ? a.sh_up : a.sh_gate;
        const auto* xq = static_cast<const ShQ81Block*>(a.x_q8_1);

        for (int idx = tid; idx < kRows * 8; idx += 256) {
            const int tk = idx >> 3;
            const int b  = idx & 7;
            if (tk >= n_tok) {
                u.x.s_xd[tk][b] = 0.0f;
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
                d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
            }
        }

        float acc[MTILE][8];
#pragma unroll
        for (int mt = 0; mt < MTILE; ++mt)
#pragma unroll
            for (int k = 0; k < 8; ++k) acc[mt][k] = 0.0f;

#pragma unroll 1
        for (int ch = 0; ch < 8; ++ch) {
            const int kb0 = ch * 8;
            for (int idx = tid; idx < n_tok * 8; idx += 256) {
                const int tk = idx >> 3;
                const int b  = idx & 7;
                const ShQ81Block& xb = xq[(size_t) tk * 64u + (kb0 + b)];
                u.x.s_xd[tk][b] = __low2float(xb.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                d2[0] = make_uint2(s32[0], s32[1]); d2[1] = make_uint2(s32[2], s32[3]);
                d2[2] = make_uint2(s32[4], s32[5]); d2[3] = make_uint2(s32[6], s32[7]);
            }
            __syncthreads();
            const uint8_t* blk = w_my + (size_t) (kb0 + wave) * 34u;
            const float dw_my = ld_fp16_b2(blk);
            const uint2 a0 = sh_ld64_u(blk + 2 + hi * 8);
            const uint2 a1 = sh_ld64_u(blk + 18 + hi * 8);
            float dw_v[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) dw_v[k] = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                const int tk = mt * 16 + l16;
                const int2 bv0 = *reinterpret_cast<const int2*>(&u.x.s_xq[tk][wave * 32 + hi * 8]);
                const int2 bv1 = *reinterpret_cast<const int2*>(&u.x.s_xq[tk][wave * 32 + 16 + hi * 8]);
                i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = wmma_s8(i8x8_t{(int) a0.x, (int) a0.y}, i8x8_t{bv0.x, bv0.y}, dot);
                dot = wmma_s8(i8x8_t{(int) a1.x, (int) a1.y}, i8x8_t{bv1.x, bv1.y}, dot);
                const float dx = u.x.s_xd[tk][wave];
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[mt][k] = fmaf(dw_v[k] * dx, (float) dot[k], acc[mt][k]);
            }
            __syncthreads();
        }
#pragma unroll
        for (int mt = 0; mt < MTILE; ++mt) {
            const int tk = mt * 16 + l16;
            if (tk < n_tok) {
#pragma unroll
                for (int k = 0; k < 8; ++k) u.s_red[wave][tk][hi * 8 + k] = acc[mt][k];
            }
        }
        __syncthreads();
        for (int idx = tid; idx < n_tok * 16; idx += 256) {
            const int tk = idx >> 4;
            const int rr = idx & 15;
            dst[(size_t) tk * 512u + row0 + rr] =
                ((u.s_red[0][tk][rr] + u.s_red[1][tk][rr]) + (u.s_red[2][tk][rr] + u.s_red[3][tk][rr])) +
                ((u.s_red[4][tk][rr] + u.s_red[5][tk][rr]) + (u.s_red[6][tk][rr] + u.s_red[7][tk][rr]));
        }
    }

    coop_bar(0);
    if (cid == 0 && tid == 0) {
        __hip_atomic_store(bar + 48, gen + 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }

    // ==================== PHASE 1 (OVERLAPPED): Router Reduce+TopK (CTAs 0..T-1) + SwiGLU+Q8 (CTAs 32..32+T-1) ====================
    if (cid < n_tok) {
        const int tk = cid;
        const float lv =
            (router_part[((size_t) 0 * n_tok + tk) * 256u + tid] + router_part[((size_t) 1 * n_tok + tk) * 256u + tid]) +
            (router_part[((size_t) 2 * n_tok + tk) * 256u + tid] + router_part[((size_t) 3 * n_tok + tk) * 256u + tid]);
        u.rt.s_logits[tid] = lv;
        a.logits[(size_t) tk * 256u + tid] = lv;
        __syncthreads();
        if (wave == 0) {
            rsh_topk_256x8_warp(u.rt.s_logits, a.ids + (size_t) tk * 8u, a.weights + (size_t) tk * 8u, lane);
        }
    } else if (cid >= 32 && cid < 32 + n_tok) {
        const int tk = cid - 32;
        auto* hq_out = static_cast<ShQ81Block*>(a.sh_hq) + (size_t) tk * 16u;
        const float* gp = a.sh_gate + (size_t) tk * 512u;
        const float* up = a.sh_up   + (size_t) tk * 512u;
#pragma unroll
        for (int p = 0; p < 2; ++p) {
            const int blk_i = p * 8 + wave;
            const int col = blk_i * 32 + lane;
            const float gv = gp[col];
            const float xi = (gv / (1.0f + __expf(-gv))) * up[col];
            float amax = fabsf(xi), qsum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                qsum += __shfl_xor_sync(0xffffffffu, qsum, o);
            }
            const float d = q8_1_finite(amax / 127.0f);
            const int8_t qq = q8_1_quant(xi, d, amax);
            hq_out[blk_i].qs[lane] = qq;
            if (lane == 0) hq_out[blk_i].ds = q8_1_ds(d, qsum);
        }
    }

    coop_bar(1);

    // ==================== PHASE 2A (CTA 0 ONLY, OVERLAPPED WITH SHARED DOWN): Physical-VRAM-Sorted RoutePlan ====================
    if (cid == 0) {
        const int n = n_tok * 8;
        u.pl.s_cnt[tid] = 0;
        if (tid == 0) u.pl.s_err = 0;
        __syncthreads();

        int32_t my_eid = -1;
        int32_t my_rank = 0;
        if (tid < n) {
            my_eid = a.ids[tid];
            u.pl.s_ids[tid] = my_eid;
            const int32_t slot = (my_eid >= 0 && my_eid < 256) ? a.res_layer[my_eid] : -1;
            if (slot < 0) u.pl.s_err = 1;
            else {
                my_rank = atomicAdd(&u.pl.s_cnt[my_eid], 1);
                u.pl.s_rank[tid] = my_rank;
            }
        }
        __syncthreads();

        int32_t* counts = a.plan;
        int32_t* start  = a.plan + 4;
        int32_t* dst    = start + a.capx + 1;
        int32_t* tok    = dst + a.capx;
        const long long ptr_off = ((4 + (a.capx + 1) + 2 * a.capx) + 1) & ~1ll;
        unsigned long long* ptr = reinterpret_cast<unsigned long long*>(a.plan + ptr_off);
        int32_t* start2 = a.plan + ptr_off + 4 * a.capx;

        if (u.pl.s_err != 0) {
            if (tid == 0) {
                counts[0] = 0; counts[1] = 0; counts[2] = 0;
                if (a.plan_err != nullptr) { *a.plan_err = 1; __threadfence_system(); }
            }
        } else {
            const int cnt = u.pl.s_cnt[tid];
            uint32_t key = 0xFFFFFFFFu;
            if (cnt > 0) {
                const uint32_t slot = (uint32_t) a.res_layer[tid];
                uint32_t bkt = 0u;
                if (vsort_mode == 2) bkt = (cnt >= 4) ? 0u : 1u;
                else if (vsort_mode == 0) bkt = (uint32_t) (64 - cnt);
                key = (bkt << 24) | ((slot & 0xFFFFu) << 8) | (uint32_t) tid;
            }
            u.pl.s_key[tid] = key;
            __syncthreads();

            // 256-element parallel Bitonic Sort in shared memory (~0.6 us)
            for (int k = 2; k <= 256; k <<= 1) {
                for (int j = k >> 1; j > 0; j >>= 1) {
                    const int ixj = tid ^ j;
                    if (ixj > tid) {
                        const uint32_t a_k = u.pl.s_key[tid];
                        const uint32_t b_k = u.pl.s_key[ixj];
                        const bool asc = ((tid & k) == 0);
                        if ((a_k > b_k) == asc) {
                            u.pl.s_key[tid] = b_k;
                            u.pl.s_key[ixj] = a_k;
                        }
                    }
                    __syncthreads();
                }
            }

            // Parallel prefix sum over sorted active experts (counts & starts)
            const uint32_t sk = u.pl.s_key[tid];
            const bool active = (sk != 0xFFFFFFFFu);
            const int eid_s = active ? (int) (sk & 0xFFu) : 0;
            const int c_val = active ? u.pl.s_cnt[eid_s] : 0;
            const int g_val = active ? 1 : 0;
            int pack = (c_val << 16) | g_val;
            int pref = pack;
#pragma unroll
            for (int d = 1; d < 32; d <<= 1) {
                const int up = __shfl_up_sync(0xffffffffu, pref, d);
                if (lane >= d) pref += up;
            }
            if (lane == 31) u.pl.s_wsum[wave] = pref;
            __syncthreads();
            if (wave == 0) {
                int wp = (lane < 8) ? u.pl.s_wsum[lane] : 0;
#pragma unroll
                for (int d = 1; d < 8; d <<= 1) {
                    const int up = __shfl_up_sync(0xffffffffu, wp, d);
                    if (lane >= d) wp += up;
                }
                if (lane < 8) u.pl.s_wsum[lane] = wp;
            }
            __syncthreads();
            const int w_off = (wave > 0) ? u.pl.s_wsum[wave - 1] : 0;
            const int excl = (pref + w_off) - pack;
            const int ent_start = excl >> 16;
            if (active) {
                const int32_t slot = a.res_layer[eid_s];
                u.pl.s_grp_start[eid_s] = ent_start;
                ptr[tid] = (unsigned long long) (a.cache_base + (a.slot_off ? (size_t) a.slot_off[slot] : (size_t) slot * (size_t) a.blob));
                start[tid] = ent_start;
            }
            if (tid == 255) {
                const int tot_pack = pref + w_off;
                const int n_grp = tot_pack & 0xFFFF;
                start[n_grp] = n;
                start2[0] = n;
                counts[0] = n_grp;
                counts[1] = n;
                counts[2] = 0;
            }
            __syncthreads();
            if (tid < n) {
                const int out_idx = u.pl.s_grp_start[u.pl.s_ids[tid]] + u.pl.s_rank[tid];
                dst[out_idx] = tid;
                tok[out_idx] = tid >> 3;
            }
        }
        __syncthreads();
    }

    // ==================== PHASE 2B: Shared Down (2048 x 512, 64 CTAs x 32 rows = 2 tiles/CTA) + Sigmoid Scale ====================
    {
        const int row_base  = cid * 32;
        const int half_tile = wave >> 2;   // 0: rows 0..15, 1: rows 16..31
        const int sw        = wave & 3;    // 0..3: 2 blocks per sub-wave
        const int r_my      = row_base + half_tile * 16 + l16;
        const uint8_t* w_my = static_cast<const uint8_t*>(a.w_sh_down) + (size_t) r_my * 16u * 34u;
        const auto* hq      = static_cast<const ShQ81Block*>(a.sh_hq);

        for (int idx = tid; idx < kRows * 8; idx += 256) {
            const int tk = idx >> 3;
            const int b  = idx & 7;
            if (tk >= n_tok) {
                u.x.s_xd[tk][b] = 0.0f;
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
                d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
            }
        }

        float acc[MTILE][8];
#pragma unroll
        for (int mt = 0; mt < MTILE; ++mt)
#pragma unroll
            for (int k = 0; k < 8; ++k) acc[mt][k] = 0.0f;

#pragma unroll 1
        for (int ch = 0; ch < 2; ++ch) {
            const int kb0 = ch * 8;
            for (int idx = tid; idx < n_tok * 8; idx += 256) {
                const int tk = idx >> 3;
                const int b  = idx & 7;
                const ShQ81Block& xb = hq[(size_t) tk * 16u + (kb0 + b)];
                u.x.s_xd[tk][b] = __low2float(xb.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                d2[0] = make_uint2(s32[0], s32[1]); d2[1] = make_uint2(s32[2], s32[3]);
                d2[2] = make_uint2(s32[4], s32[5]); d2[3] = make_uint2(s32[6], s32[7]);
            }
            __syncthreads();
#pragma unroll
            for (int bi = 0; bi < 2; ++bi) {
                const int b = sw * 2 + bi;
                const uint8_t* blk = w_my + (size_t) (kb0 + b) * 34u;
                const float dw_my = ld_fp16_b2(blk);
                const uint2 a0 = sh_ld64_u(blk + 2 + hi * 8);
                const uint2 a1 = sh_ld64_u(blk + 18 + hi * 8);
                float dw_v[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) dw_v[k] = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
#pragma unroll
                for (int mt = 0; mt < MTILE; ++mt) {
                    const int tk = mt * 16 + l16;
                    const int2 bv0 = *reinterpret_cast<const int2*>(&u.x.s_xq[tk][b * 32 + hi * 8]);
                    const int2 bv1 = *reinterpret_cast<const int2*>(&u.x.s_xq[tk][b * 32 + 16 + hi * 8]);
                    i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                    dot = wmma_s8(i8x8_t{(int) a0.x, (int) a0.y}, i8x8_t{bv0.x, bv0.y}, dot);
                    dot = wmma_s8(i8x8_t{(int) a1.x, (int) a1.y}, i8x8_t{bv1.x, bv1.y}, dot);
                    const float dx = u.x.s_xd[tk][b];
#pragma unroll
                    for (int k = 0; k < 8; ++k) acc[mt][k] = fmaf(dw_v[k] * dx, (float) dot[k], acc[mt][k]);
                }
            }
            __syncthreads();
        }

#pragma unroll
        for (int mt = 0; mt < MTILE; ++mt) {
            const int tk = mt * 16 + l16;
            if (tk < n_tok) {
#pragma unroll
                for (int k = 0; k < 8; ++k) u.s_red[wave][tk][hi * 8 + k] = acc[mt][k];
            }
        }
        __syncthreads();

        for (int idx = tid; idx < n_tok * 32; idx += 256) {
            const int tk = idx >> 5;
            const int c32 = idx & 31;
            const int ht = c32 >> 4;
            const int rr = c32 & 15;
            const int w0 = ht * 4;
            const float val = (u.s_red[w0 + 0][tk][rr] + u.s_red[w0 + 1][tk][rr]) +
                              (u.s_red[w0 + 2][tk][rr] + u.s_red[w0 + 3][tk][rr]);
            const float g_sig = 1.0f / (1.0f + __expf(-a.sh_g[tk]));
            a.sh_out[(size_t) tk * 2048u + row_base + c32] = val * g_sig;
        }
    }
#else
    (void) a; (void) router_part; (void) bar; (void) n_tok; (void) vsort_mode;
#endif
}

