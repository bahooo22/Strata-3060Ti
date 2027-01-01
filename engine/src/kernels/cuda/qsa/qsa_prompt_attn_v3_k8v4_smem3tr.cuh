// qsa: qsa_prompt_attn_v3_k8v4_smem3tr.cuh - smem3tr

#pragma once

#if !defined(__HIPCC__)
// R36 (P4, STRATA_PA_I8_TR=1..4, G == 8, sm_80+): transposed native mma.m16n8k32 (129.6 TOPS vs 64.8 TOPS m8n8k16)
// single-query 24-bit INT8 KV prompt attention.
//   - K * Q^T: A = K[16,32] (2 m-tiles) x B = Q[8,32] (all G=8 heads) -> 12 native m16n8k32 instead of 48 m8n8k16.
//   - V^T * P^T: A = V^T[16,32] (4 m-tiles covering 64 dims) x B = P^T[8,32] -> 12 native m16n8k32 instead of 48 m8n8k16.
//   - Unsigned 24-bit split3_u on non-negative P * v_scale (2x finer resolution, half the ALU, s8*u8 MMA).
//   - Non-blocking k_scale / v_scale prefetch into registers overlapped with cp.async + compute.
//   - Power-of-two page_size shift/mask, 32-bit row shuffles, 0-bank-conflict float4 S.part[36] / S.p[48] (4 CTAs/SM).
//   - Mode 1: cp.async.cg no-swz | Mode 2: cp.async.ca + 4-CTA/SM swizzle | Mode 3: cp.async.ca no-swz | Mode 4: cg + swz.
template <bool USE_CA>
__device__ __forceinline__ void cp_async16_tr(void* smem, const void* gmem, bool valid) {
#if !STRATA_PA_SM80
    (void) smem; (void) gmem; (void) valid;
    __trap();
#else
    const unsigned sa = (unsigned) __cvta_generic_to_shared(smem);
    if constexpr (USE_CA) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
    } else {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
    }
#endif
}
[[maybe_unused]] __device__ __forceinline__ void ldmatrix_x4_v3(uint32_t* a, uint32_t smem_addr) {
#if !STRATA_PA_SM80
    (void) a; (void) smem_addr;
    __trap();
#else
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(smem_addr) : "memory");
#endif
}
[[maybe_unused]] __device__ __forceinline__ uint32_t swz_p2t(int row, int c16) {
    return (uint32_t) ((row << 6) | (((c16 ^ ((row >> 1) & 3) ^ ((row >> 3) & 1)) & 3) << 4));
}
__device__ __forceinline__ float pa_rcp_exact(float d) {
#if STRATA_PA_SM80
    float r;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    r = fmaf(r, fmaf(-d, r, 1.0f), r);
    return fmaf(r, fmaf(-d, r, 1.0f), r);
#else
    return 1.0f / d;
#endif
}
__device__ __forceinline__ void split3_u(float x_u24, uint32_t& h, uint32_t& l, uint32_t& m) {
    const uint32_t X = min(__float2uint_rn(x_u24), 0x00ffffffu);
    h = X >> 16;
    l = (X >> 8) & 255u;
    m = X & 255u;
}
__device__ __forceinline__ uint32_t pack4_u(uint32_t a, uint32_t b, uint32_t c, uint32_t d) {
    return a | (b << 8) | (c << 16) | (d << 24);
}
struct Smem3Tr {
    int8_t kv[4][2][CH2][64];   // 16,384 B
    float part[4][8][36];       //  4,608 B (0-bank-conflict STS.32 & float4 LDS.128)
    float p[8][48];             //  1,536 B (0-bank-conflict float4 STS.128 & LDS.128)
    float alpha[8];             //     32 B
    float lsum[8];              //     32 B
    float mrow[8];              //     32 B
};

template <bool GATED = false, bool USE_CA = false>
__global__ void __launch_bounds__(THREADS, 4) prompt_attn_i8v3_tr_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
    int n_kv_heads, int page_size, float scale_log2, float* __restrict__ attn, int cap, int nb, int swz_wave, int n_sms,
    const float* __restrict__ gate_qf = nullptr, uint16_t* __restrict__ gate_o16 = nullptr, int gate_ld = 0,
    const float* __restrict__ gate_ws = nullptr, const float* __restrict__ gate_xs = nullptr) {
#if STRATA_PA_SM80
    if constexpr (G != 8) {
        return;
    } else {
        extern __shared__ __align__(16) unsigned char smem_raw[];
        Smem3Tr& S = *reinterpret_cast<Smem3Tr*>(smem_raw);
        int qi = (int) blockIdx.x;
        if (swz_wave > 0) {
            const int full_end = (nb / swz_wave) * swz_wave;
            if (qi < full_end) {
                const int wave = qi / swz_wave;
                const int rem = qi - wave * swz_wave;
                const int sm = rem % n_sms;
                const int slot = rem / n_sms;
                qi = wave * swz_wave + sm * 4 + slot;
            }
        }
        const int kvh = (int) blockIdx.y;
        const int n_head = n_kv_heads * G;
        q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
        if constexpr (!GATED) attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
        ids += (size_t) qi * cap;
        const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
        const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
        const int gid = lane >> 2, tig = lane & 3;
        const int dim0 = warp * 64;
        if (t < 8) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; S.alpha[t] = 0.0f; }

        // Q: head gid, warp's 64 dims -> B fragments of m16n8k32 for 2 k-steps (3 parts: s8, s8, u8)
        uint32_t qa[3][2][2];
        float qinv;
        {
            float x[2][2][4];
            float mx = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks)
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    const float4 v = *reinterpret_cast<const float4*>(q + (size_t) gid * HD + dim0 + ks * 32 + kh * 16 + tig * 4);
                    x[ks][kh][0] = v.x; x[ks][kh][1] = v.y; x[ks][kh][2] = v.z; x[ks][kh][3] = v.w;
                    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
                }
#pragma unroll
            for (int o = 1; o < 4; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float up = mx > 1e-30f ? 127.0f * pa_rcp_exact(mx) : 0.0f;
            qinv = mx * (1.0f / 127.0f);
#pragma unroll
            for (int ks = 0; ks < 2; ++ks)
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    int hh[4], ll[4], mm[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) split3(x[ks][kh][e] * up, hh[e], ll[e], mm[e]);
                    qa[0][ks][kh] = pack4(hh[0], hh[1], hh[2], hh[3]);
                    qa[1][ks][kh] = pack4(ll[0], ll[1], ll[2], ll[3]);
                    qa[2][ks][kh] = pack4(mm[0], mm[1], mm[2], mm[3]);
                }
        }
        const float qinv_0 = __shfl_sync(0xffffffffu, qinv, (2 * tig) * 4);
        const float qinv_1 = __shfl_sync(0xffffffffu, qinv, (2 * tig + 1) * 4);

        const int n_chunks = (n + CH2 - 1) / CH2;
        const bool pow2_pg = (page_size & (page_size - 1)) == 0;
        const int pg_shift = __ffs(page_size) - 1;
        const int pg_mask = page_size - 1;
        auto cell_of = [&](int c) -> int { return c < n ? __ldg(ids + c) : -1; };
        auto row_of = [&](int cell) -> int32_t {
            if (cell < 0) return -1;
            const int pg_idx = pow2_pg ? (cell >> pg_shift) : (int) ((unsigned) cell / (unsigned) page_size);
            const int pg_off = pow2_pg ? (cell & pg_mask) : (int) ((unsigned) cell % (unsigned) page_size);
            const int page = __ldg(p.page_table + pg_idx);
            return page >= 0 ? (int32_t) ((page * n_kv_heads + kvh) * page_size + pg_off) : -1;
        };
        const uint32_t k_base = (uint32_t) __cvta_generic_to_shared(&S.kv[warp][0][0][0]);
        const int matrix = lane >> 3, mrow = lane & 7;
        auto issue_kv = [&](int32_t r, int kv, uint16_t& sc_pend) {
            const int8_t* pool = kv == 0 ? p.k_q : p.v_q;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int idx = lane + 32 * j, cell = idx >> 2, pc = idx & 3;
                const int32_t rr = __shfl_sync(0xffffffffu, r, cell);
                const bool ok = rr >= 0;
                const size_t off = ok ? (size_t) (uint32_t) rr * HD + dim0 + pc * 16 : 0;
                const uint32_t swz_off = kv == 0 ? swz_p2t(cell, pc) : (uint32_t) swz(cell, pc * 16);
                cp_async16_tr<USE_CA>(&S.kv[warp][kv][0][0] + swz_off, pool + off, ok);
            }
            const uint16_t* sc = kv == 0 ? p.k_scale : p.v_scale;
            sc_pend = r >= 0 ? __ldg(sc + (size_t) (uint32_t) r * (HD / KV_Q8_GROUP) + warp) : (uint16_t) 0;
        };

        uint16_t ksc_pend = 0, vsc_pend = 0;
        int32_t r_nxt = row_of(cell_of(lane));   // chunk 0
        issue_kv(r_nxt, 0, ksc_pend);
        cp_async_commit();
        issue_kv(r_nxt, 1, vsc_pend);
        cp_async_commit();
        r_nxt = row_of(cell_of(CH2 + lane));     // chunk 1
        int cell_nn = cell_of(2 * CH2 + lane);   // chunk 2
        __syncthreads();

        float acc[4][4];
#pragma unroll
        for (int mt = 0; mt < 4; ++mt) acc[mt][0] = acc[mt][1] = acc[mt][2] = acc[mt][3] = 0.0f;
        const int8_t* V = &S.kv[warp][1][0][0];

        for (int ci = 0; ci < n_chunks; ++ci) {
            const int c0 = ci * CH2;
            const bool more = ci + 1 < n_chunks;
            cp_async_wait1();   // K(ci) is in (pending: V(ci))
            const float ksc_f = __half2float(__ushort_as_half(ksc_pend));
            __syncwarp();
            // Transposed K * Q^T: A = K[16,32] (2 m-tiles) x B = Q[8,32] -> 12 native m16n8k32
#pragma unroll
            for (int mt = 0; mt < CH2 / 16; ++mt) {
                int ch[4] = {0, 0, 0, 0}, cl[4] = {0, 0, 0, 0}, cm[4] = {0, 0, 0, 0};
                const int c0_m = mt * 16 + gid;
                const int c1_m = c0_m + 8;
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    uint32_t a[4];
                    const int k_row = mt * 16 + (matrix & 1) * 8 + mrow;
                    const int k_c16 = ks * 2 + (matrix >> 1);
                    ldmatrix_x4_v3(a, k_base + swz_p2t(k_row, k_c16));
                    imma16832(ch, a, qa[0][ks]);
                    imma16832(cl, a, qa[1][ks]);
                    imma16832_su(cm, a, qa[2][ks]);
                }
                const float sc0 = __shfl_sync(0xffffffffu, ksc_f, c0_m);
                const float sc1 = __shfl_sync(0xffffffffu, ksc_f, c1_m);
                const int h0 = 2 * tig, h1 = h0 + 1;
                S.part[warp][h0][c0_m] = join3(ch[0], cl[0], cm[0]) * qinv_0 * sc0;
                S.part[warp][h1][c0_m] = join3(ch[1], cl[1], cm[1]) * qinv_1 * sc0;
                S.part[warp][h0][c1_m] = join3(ch[2], cl[2], cm[2]) * qinv_0 * sc1;
                S.part[warp][h1][c1_m] = join3(ch[3], cl[3], cm[3]) * qinv_1 * sc1;
            }
            __syncwarp();   // every lane has read K(ci)
            if (more) issue_kv(r_nxt, 0, ksc_pend);
            cp_async_commit();
            __syncthreads();
            // Online softmax over the four groups' sum (fixed order): rows 0..7, 8 threads/row, float4 LDS/STS
            if (t < 64) {
                const int r = t >> 3, sub = t & 7, cb = sub * 4;
                const float4 p0 = *reinterpret_cast<const float4*>(&S.part[0][r][cb]);
                const float4 p1 = *reinterpret_cast<const float4*>(&S.part[1][r][cb]);
                const float4 p2 = *reinterpret_cast<const float4*>(&S.part[2][r][cb]);
                const float4 p3 = *reinterpret_cast<const float4*>(&S.part[3][r][cb]);
                float x[4];
                x[0] = c0 + cb + 0 < n ? (((p0.x + p1.x) + p2.x) + p3.x) * scale_log2 : -INFINITY;
                x[1] = c0 + cb + 1 < n ? (((p0.y + p1.y) + p2.y) + p3.y) * scale_log2 : -INFINITY;
                x[2] = c0 + cb + 2 < n ? (((p0.z + p1.z) + p2.z) + p3.z) * scale_log2 : -INFINITY;
                x[3] = c0 + cb + 3 < n ? (((p0.w + p1.w) + p2.w) + p3.w) * scale_log2 : -INFINITY;
                float mx = fmaxf(fmaxf(x[0], x[1]), fmaxf(x[2], x[3]));
#pragma unroll
                for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                const float m_old = S.mrow[r];
                const float m_new = fmaxf(m_old, mx);
                const float e0 = x[0] == -INFINITY ? 0.0f : exp2f(x[0] - m_new);
                const float e1 = x[1] == -INFINITY ? 0.0f : exp2f(x[1] - m_new);
                const float e2 = x[2] == -INFINITY ? 0.0f : exp2f(x[2] - m_new);
                const float e3 = x[3] == -INFINITY ? 0.0f : exp2f(x[3] - m_new);
                *reinterpret_cast<float4*>(&S.p[r][cb]) = make_float4(e0, e1, e2, e3);
                float sum = ((e0 + e1) + e2) + e3;
#pragma unroll
                for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                if (sub == 0) {
                    const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                    S.alpha[r] = a;
                    S.lsum[r] = fmaf(S.lsum[r], a, sum);
                    S.mrow[r] = m_new;
                }
            }
            __syncthreads();
            cp_async_wait1();   // V(ci) is in (pending: K(ci + 1))
            const float vsc_f = __half2float(__ushort_as_half(vsc_pend));
            __syncwarp();
            // Transposed V^T * P^T: A = V^T[16,32] (4 m-tiles covering 64 dims) x B = P^T[8,32] (u8 24-bit)
            {
                uint32_t pa[3][2];
                float pinv;
                {
                    float a[2][4];
                    float mx = 0.0f;
#pragma unroll
                    for (int kh = 0; kh < 2; ++kh) {
                        const int cb = kh * 16 + tig * 4;
                        const float4 pv = *reinterpret_cast<const float4*>(&S.p[gid][cb]);
                        const float sv0 = __shfl_sync(0xffffffffu, vsc_f, cb + 0);
                        const float sv1 = __shfl_sync(0xffffffffu, vsc_f, cb + 1);
                        const float sv2 = __shfl_sync(0xffffffffu, vsc_f, cb + 2);
                        const float sv3 = __shfl_sync(0xffffffffu, vsc_f, cb + 3);
                        a[kh][0] = pv.x * sv0;
                        a[kh][1] = pv.y * sv1;
                        a[kh][2] = pv.z * sv2;
                        a[kh][3] = pv.w * sv3;
                        mx = fmaxf(mx, fmaxf(fmaxf(a[kh][0], a[kh][1]), fmaxf(a[kh][2], a[kh][3])));
                    }
#pragma unroll
                    for (int o = 1; o < 4; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                    const float up_u24 = mx > 1e-30f ? (255.0f * 65536.0f) * pa_rcp_exact(mx) : 0.0f;
                    pinv = mx * (1.0f / 255.0f);
#pragma unroll
                    for (int kh = 0; kh < 2; ++kh) {
                        uint32_t hh[4], ll[4], mm[4];
#pragma unroll
                        for (int e = 0; e < 4; ++e) split3_u(a[kh][e] * up_u24, hh[e], ll[e], mm[e]);
                        pa[0][kh] = pack4_u(hh[0], hh[1], hh[2], hh[3]);
                        pa[1][kh] = pack4_u(ll[0], ll[1], ll[2], ll[3]);
                        pa[2][kh] = pack4_u(mm[0], mm[1], mm[2], mm[3]);
                    }
                }
                uint32_t bv[2][8];
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    uint32_t lo[4], hi[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        const uint2 w = *reinterpret_cast<const uint2*>(V + swz(kh * 16 + tig * 4 + e, gid * 8));
                        lo[e] = w.x;
                        hi[e] = w.y;
                    }
                    tr4x4(lo[0], lo[1], lo[2], lo[3], &bv[kh][0]);
                    tr4x4(hi[0], hi[1], hi[2], hi[3], &bv[kh][4]);
                }
                __syncwarp();   // every lane has read V(ci) and its scales
                if (more) issue_kv(r_nxt, 1, vsc_pend);
                cp_async_commit();
                const float pinv_0 = __shfl_sync(0xffffffffu, pinv, (2 * tig) * 4);
                const float pinv_1 = __shfl_sync(0xffffffffu, pinv, (2 * tig + 1) * 4);
                const float a0 = S.alpha[2 * tig];
                const float a1 = S.alpha[2 * tig + 1];
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    int ch[4] = {0, 0, 0, 0}, cl[4] = {0, 0, 0, 0}, cm[4] = {0, 0, 0, 0};
                    const uint32_t va[4] = {bv[0][2 * mt], bv[0][2 * mt + 1], bv[1][2 * mt], bv[1][2 * mt + 1]};
                    imma16832_su(ch, va, pa[0]);
                    imma16832_su(cl, va, pa[1]);
                    imma16832_su(cm, va, pa[2]);
                    acc[mt][0] = fmaf(acc[mt][0], a0, join3(ch[0], cl[0], cm[0]) * pinv_0);
                    acc[mt][1] = fmaf(acc[mt][1], a1, join3(ch[1], cl[1], cm[1]) * pinv_1);
                    acc[mt][2] = fmaf(acc[mt][2], a0, join3(ch[2], cl[2], cm[2]) * pinv_0);
                    acc[mt][3] = fmaf(acc[mt][3], a1, join3(ch[3], cl[3], cm[3]) * pinv_1);
                }
            }
            r_nxt = row_of(cell_nn);
            cell_nn = cell_of((ci + 3) * CH2 + lane);
        }
        cp_async_wait0();
        __syncthreads();
        const int h0 = 2 * tig, h1 = h0 + 1;
        const float l0 = S.lsum[h0], l1 = S.lsum[h1];
        const float i0 = l0 > 0.0f ? pa_rcp_exact(l0) : 0.0f;
        const float i1 = l1 > 0.0f ? pa_rcp_exact(l1) : 0.0f;
        if constexpr (GATED) {
            // Stage [8 heads][64 dims] through S.kv[warp][0..1] (2,176 B <= 4,096 B), then iterate h = 0..G-1
            // with #pragma unroll 1 and coalesced float2 gate/store ops to match gate_attn_kernel bit-for-bit.
            float (*ep)[68] = reinterpret_cast<float (*)[68]>(&S.kv[warp][0][0][0]);
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const int d0_local = gid * 8 + 2 * mt;
                *reinterpret_cast<float2*>(&ep[h0][d0_local]) = make_float2(acc[mt][0] * i0, acc[mt][2] * i0);
                *reinterpret_cast<float2*>(&ep[h1][d0_local]) = make_float2(acc[mt][1] * i1, acc[mt][3] * i1);
            }
            __syncwarp();
            const int d_abs = dim0 + 2 * lane;
            const size_t qf_base = ((size_t) qi * (n_kv_heads * G) + (size_t) kvh * G) * (size_t) (2 * HD);
            const size_t col_base = (size_t) kvh * G * (size_t) (2 * HD);
            const size_t o_base = (size_t) qi * (size_t) gate_ld + (size_t) kvh * (G * HD);
            const float g_xs = gate_xs ? gate_xs[qi] : 1.0f;
#pragma unroll 1
            for (int h = 0; h < G; ++h) {
                const float2 av = *reinterpret_cast<const float2*>(&ep[h][2 * lane]);
                const size_t g_off = (size_t) h * (2 * HD) + HD + d_abs;
                float2 g2;
                if (gate_ws) {
                    const int2 q2 = *reinterpret_cast<const int2*>(reinterpret_cast<const int32_t*>(gate_qf) + qf_base + g_off);
                    const float2 ws2 = *reinterpret_cast<const float2*>(gate_ws + col_base + g_off);
                    g2 = make_float2((float) q2.x * ws2.x * g_xs, (float) q2.y * ws2.y * g_xs);
                } else {
                    g2 = *reinterpret_cast<const float2*>(gate_qf + qf_base + g_off);
                }
                const float sig0 = 1.0f / (1.0f + expf(-g2.x));
                const float sig1 = 1.0f / (1.0f + expf(-g2.y));
                const uint32_t out32 = (uint32_t) __half_as_ushort(__float2half_rn(av.x * sig0)) |
                                       ((uint32_t) __half_as_ushort(__float2half_rn(av.y * sig1)) << 16);
                *reinterpret_cast<uint32_t*>(gate_o16 + o_base + (size_t) h * HD + d_abs) = out32;
            }
        } else {
#pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const int d0 = dim0 + gid * 8 + 2 * mt;
                *reinterpret_cast<float2*>(attn + (size_t) h0 * HD + d0) = make_float2(acc[mt][0] * i0, acc[mt][2] * i0);
                *reinterpret_cast<float2*>(attn + (size_t) h1 * HD + d0) = make_float2(acc[mt][1] * i1, acc[mt][3] * i1);
            }
        }
    }
#else
    (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) page_size; (void) scale_log2;
    (void) attn; (void) cap; (void) nb; (void) swz_wave; (void) n_sms;
    (void) gate_qf; (void) gate_o16; (void) gate_ld; (void) gate_ws; (void) gate_xs;
    __trap();
#endif
}

template <bool GATED, bool USE_CA>
bool launch_i8v3_tr_impl(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                         const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st, bool use_swz,
                         const float* gate_qf, uint16_t* gate_o16, int64_t gate_ld,
                         const float* gate_ws, const float* gate_xs) {
    static bool attr[64] = {};
    static int sms[64] = {};
    int dev = 0;
    cudaGetDevice(&dev);
    const int bytes = (int) sizeof(Smem3Tr);
    if (dev < 0 || dev >= 64) return false;
    if (!attr[dev]) {
        if (cudaFuncSetAttribute(prompt_attn_i8v3_tr_kernel<GATED, USE_CA>,
                                 cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
        cudaFuncSetAttribute(prompt_attn_i8v3_tr_kernel<GATED, USE_CA>,
                             cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaGetLastError();
        cudaDeviceGetAttribute(&sms[dev], cudaDevAttrMultiProcessorCount, dev);
        attr[dev] = true;
    }
    const int n_sms = sms[dev] > 0 ? sms[dev] : 1;
    const int swz_wave = use_swz ? (n_sms * 4) : 0;
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        prompt_attn_i8v3_tr_kernel<GATED, USE_CA><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, GATED ? nullptr : (attn + q0 * s.n_head * HD), (int) cap, (int) nb,
            swz_wave, n_sms,
            GATED ? (gate_qf + (size_t) q0 * s.n_head * 2 * HD) : nullptr,
            GATED ? (gate_o16 + (size_t) q0 * gate_ld) : nullptr, (int) gate_ld,
            GATED ? gate_ws : nullptr,
            (GATED && gate_xs != nullptr) ? (gate_xs + q0) : nullptr);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (v3 tr): %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}
#endif
