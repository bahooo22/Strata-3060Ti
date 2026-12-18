// qsa: R9700 Phase 22 (gfx1201 INT8/UINT8 WMMA) - wmma_iu8, SmemWI8 and the prompt_attn_wmma_iu8_r9700_kernel.

#pragma once

// ---- R9700 Phase 22: gfx1201 INT8/UINT8 WMMA (382 TOPS = 2x FP16 WMMA) QSA Prompt Attention ----
// Q*K: int8 per-head Q (1-slice or 2-slice via Q_SPLIT) x int8 K (ZERO i8_to_h unpacks, exact int32 accum).
// P*V: uint8 per-head P [0..255] x transposed int8 V in LDS (9-stride 0-bank-conflict ds_load_b64, 4x fewer LDS loads,
//      ZERO ds_load_i8, ZERO i8_to_h unpacks, 2x WMMA throughput, 15,040 B LDS -> 4 CTAs/CU!).
// Optional OUT_BF16 epilogue writes BF16 directly into m.attn_h so attn_output.weight runs BF16 145 TFLOPS hipBLASLt.
typedef int pa_i2 __attribute__((ext_vector_type(2)));
typedef int pa_i8 __attribute__((ext_vector_type(8)));

template <bool A_SIGNED, bool B_SIGNED>
__device__ __forceinline__ pa_i8 wmma_iu8(pa_i2 a, pa_i2 b, pa_i8 c) {
#if STRATA_PA_WMMA && !STRATA_PA_GFX11
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(A_SIGNED, a, B_SIGNED, b, c, false);
#else
    (void) a; (void) b;
    __builtin_trap();
    return c;
#endif
}

struct alignas(16) SmemWI8 {
    float part[4][G][WCH];        // 4,096 B
    float p[G][WCH];              // 1,024 B
    float vs[4][WCH];             //   512 B
    uint32_t vt[4][64][9];        // 9,216 B (64 dims x 8 cell-quads, stride 9 = 0 LDS bank conflicts!)
    uint8_t valid[WCH];           //    32 B
    float qinv[G];                //    32 B
    float qsc[G];                 //    32 B
    float qdown[G];               //    32 B
    float alpha[G];               //    32 B
    float lsum[G];                //    32 B
    float mrow[G];                //    32 B
};                                // Total: 15,072 B <= 16,384 B -> 4 CTAs/CU!

template <bool GATE, bool OUT_BF16, bool Q_SPLIT>
__global__ void __launch_bounds__(THREADS, 4)
prompt_attn_wmma_iu8_r9700_kernel(const float* __restrict__ q, QsaAttnPools p,
                                  const int32_t* __restrict__ ids_in, const int32_t* __restrict__ steps,
                                  int n_kv_heads, int page_size, float scale_log2,
                                  float* __restrict__ attn, int cap,
                                  const float* __restrict__ qf, uint16_t* __restrict__ o16, int64_t ld16) {
#if STRATA_PA_WMMA && !STRATA_PA_GFX11
    if constexpr (G != 8) { return; }   // Qwen4 (G == 8) only: the dispatch checks G == 8, so other geometries compile it but never launch it
    __shared__ SmemWI8 S;
    const int qi = (int) blockIdx.x, kvh = (int) blockIdx.y;
    const int n_head = n_kv_heads * G;
    const float* qh0 = q + (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    const int32_t* ids = ids_in + (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int col = lane & 15, half = lane >> 4;
    const int dim0 = warp * 64;
    const int grp = lane >> 2, sub4 = lane & 3;
    const int d_off = ((sub4 & 1) << 1) | (sub4 >> 1);

    // Per-head Q max across all 256 dims (16 threads/head within a half-warp -> zero cross-warp sync!)
    {
        const int hl = t >> 4, hsub = t & 15;
        const float4* q4 = reinterpret_cast<const float4*>(qh0 + (size_t) hl * HD + hsub * 16);
        float qm = 0.0f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float4 a = q4[j];
            qm = fmaxf(qm, fmaxf(fmaxf(fabsf(a.x), fabsf(a.y)), fmaxf(fabsf(a.z), fabsf(a.w))));
        }
#pragma unroll
        for (int o = 1; o < 16; o <<= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
        if (hsub == 0) {
            const float inv = qm > 0.0f ? 127.0f / qm : 0.0f;
            const float sc = qm * (1.0f / 127.0f);
            S.qinv[hl] = inv;
            S.qsc[hl] = sc;
            S.qdown[hl] = sc * scale_log2;
        }
    }
    if (t < G) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; }
    pa_lds_barrier();

    pa_i2 qh_i8[4];
    pa_i2 ql_i8[Q_SPLIT ? 4 : 1];
    {
        const float my_qinv = col < G ? S.qinv[col] : 0.0f;
        const float my_qsc = col < G ? S.qsc[col] : 0.0f;
        const float my_qinv_lo = my_qinv * 127.0f;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            if (col < G) {
                const float4* src = reinterpret_cast<const float4*>(qh0 + (size_t) col * HD + dim0 + kk * 16 + half * 8);
                const float4 a0 = src[0], a1 = src[1];
                const float x[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
                uint32_t w0 = 0, w1 = 0, l0 = 0, l1 = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int q0 = __float2int_rn(x[i]     * my_qinv);
                    const int q1 = __float2int_rn(x[i + 4] * my_qinv);
                    w0 |= ((uint32_t) (uint8_t) (int8_t) q0) << (8 * i);
                    w1 |= ((uint32_t) (uint8_t) (int8_t) q1) << (8 * i);
                    if constexpr (Q_SPLIT) {
                        const int r0 = max(-127, min(127, __float2int_rn(fmaf(-(float) q0, my_qsc, x[i])     * my_qinv_lo)));
                        const int r1 = max(-127, min(127, __float2int_rn(fmaf(-(float) q1, my_qsc, x[i + 4]) * my_qinv_lo)));
                        l0 |= ((uint32_t) (uint8_t) (int8_t) r0) << (8 * i);
                        l1 |= ((uint32_t) (uint8_t) (int8_t) r1) << (8 * i);
                    }
                }
                qh_i8[kk] = pa_i2{(int) w0, (int) w1};
                if constexpr (Q_SPLIT) ql_i8[kk] = pa_i2{(int) l0, (int) l1};
            } else {
                qh_i8[kk] = pa_i2{0, 0};
                if constexpr (Q_SPLIT) ql_i8[kk] = pa_i2{0, 0};
            }
        }
    }

    wf8 acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int n_chunks = (n + WCH - 1) / WCH;
    const bool ps_pow2 = (page_size > 0) && ((page_size & (page_size - 1)) == 0);
    const int ps_shift = ps_pow2 ? (__ffs(page_size) - 1) : 0;
    const int ps_mask = page_size - 1;

    for (int ci = 0; ci < n_chunks; ++ci) {
        const int c0 = ci * WCH;
        long long row = -1;
        if (c0 + lane < n) {
            const int cell = __ldg(ids + c0 + lane);
            const int pg_idx = ps_pow2 ? (cell >> ps_shift) : (cell / page_size);
            const int pg_off = ps_pow2 ? (cell & ps_mask)   : (cell % page_size);
            const long long page = (long long) __ldg(p.page_table + pg_idx);
            if (page >= 0) row = (page * n_kv_heads + kvh) * page_size + pg_off;
        }

        // Fetch V (4 x uint4 = 64 bytes/cell) + vsc
        uint4 vv[4];
        vv[0] = vv[1] = vv[2] = vv[3] = make_uint4(0, 0, 0, 0);
        float vsc = 0.0f;
        if (row >= 0) {
            const uint4* src = reinterpret_cast<const uint4*>(p.v_q + row * HD + dim0);
            vv[0] = __ldg(src); vv[1] = __ldg(src + 1); vv[2] = __ldg(src + 2); vv[3] = __ldg(src + 3);
            vsc = __half2float(__ushort_as_half(__ldg(p.v_scale + row * (HD / KV_Q8_GROUP) + warp)));
        }
        S.vs[warp][lane] = vsc;
        if (warp == 0) S.valid[lane] = row >= 0;

        // Fetch K (2 x uint4 + 1-cycle __shfl_xor(..., 16)) & compute Q*K directly in INT8 WMMA (0 unpacks!)
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const long long rr = __shfl(row, nt * 16 + col);
            float ksc = 0.0f;
            if (rr >= 0) ksc = __half2float(__ushort_as_half(__ldg(p.k_scale + rr * (HD / KV_Q8_GROUP) + warp)));
            const uint4* kbase = rr >= 0 ? reinterpret_cast<const uint4*>(p.k_q + rr * HD + dim0 + half * 16) : nullptr;
            const uint4 v0 = kbase ? __ldg(kbase + 0) : make_uint4(0, 0, 0, 0);
            const uint4 v1 = kbase ? __ldg(kbase + 2) : make_uint4(0, 0, 0, 0);
            const uint32_t s0x = __shfl_xor(half == 0 ? v0.z : v0.x, 16);
            const uint32_t s0y = __shfl_xor(half == 0 ? v0.w : v0.y, 16);
            const uint32_t s1x = __shfl_xor(half == 0 ? v1.z : v1.x, 16);
            const uint32_t s1y = __shfl_xor(half == 0 ? v1.w : v1.y, 16);
            const pa_i2 kb0 = pa_i2{(int) (half == 0 ? v0.x : s0x), (int) (half == 0 ? v0.y : s0y)};
            const pa_i2 kb1 = pa_i2{(int) (half == 0 ? s0x : v0.z), (int) (half == 0 ? s0y : v0.w)};
            const pa_i2 kb2 = pa_i2{(int) (half == 0 ? v1.x : s1x), (int) (half == 0 ? v1.y : s1y)};
            const pa_i2 kb3 = pa_i2{(int) (half == 0 ? s1x : v1.z), (int) (half == 0 ? s1y : v1.w)};

            pa_i8 s_hi = pa_i8{0, 0, 0, 0, 0, 0, 0, 0};
            s_hi = wmma_iu8<true, true>(qh_i8[0], kb0, s_hi);
            s_hi = wmma_iu8<true, true>(qh_i8[1], kb1, s_hi);
            s_hi = wmma_iu8<true, true>(qh_i8[2], kb2, s_hi);
            s_hi = wmma_iu8<true, true>(qh_i8[3], kb3, s_hi);
#pragma unroll
            for (int i = 0; i < 8; ++i) asm volatile("" : "+v"(s_hi[i]));
            if constexpr (Q_SPLIT) {
                pa_i8 s_lo = pa_i8{0, 0, 0, 0, 0, 0, 0, 0};
                s_lo = wmma_iu8<true, true>(ql_i8[0], kb0, s_lo);
                s_lo = wmma_iu8<true, true>(ql_i8[1], kb1, s_lo);
                s_lo = wmma_iu8<true, true>(ql_i8[2], kb2, s_lo);
                s_lo = wmma_iu8<true, true>(ql_i8[3], kb3, s_lo);
#pragma unroll
                for (int i = 0; i < 8; ++i) asm volatile("" : "+v"(s_lo[i]));
                if (half == 0) {
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        S.part[warp][i][nt * 16 + col] = fmaf((float) s_lo[i], (1.0f / 127.0f), (float) s_hi[i]) * ksc;
                }
            } else {
                if (half == 0) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) S.part[warp][i][nt * 16 + col] = (float) s_hi[i] * ksc;
                }
            }
        }

        // 4x4 in-register byte transpose of V into S.vt[warp][64][9] (0 bank conflicts on P*V ds_load_b64!)
        {
            const uint32_t vu[16] = {
                vv[0].x, vv[0].y, vv[0].z, vv[0].w,
                vv[1].x, vv[1].y, vv[1].z, vv[1].w,
                vv[2].x, vv[2].y, vv[2].z, vv[2].w,
                vv[3].x, vv[3].y, vv[3].z, vv[3].w
            };
#pragma unroll
            for (int m = 0; m < 16; ++m) {
                const uint32_t a = vu[m];
                const uint32_t b = __shfl_xor(a, 1);
                const uint32_t t0 = (sub4 & 1) == 0 ? __builtin_amdgcn_perm(b, a, 0x05010400u)
                                                    : __builtin_amdgcn_perm(a, b, 0x07030602u);
                const uint32_t c = __shfl_xor(t0, 2);
                const uint32_t out = (sub4 & 2) == 0 ? __builtin_amdgcn_perm(c, t0, 0x05040100u)
                                                     : __builtin_amdgcn_perm(t0, c, 0x07060302u);
                S.vt[warp][4 * m + d_off][grp] = out;
            }
        }

        pa_lds_barrier();

        // Online softmax over 4 warps' partial sums (rows 0..7, 8 threads/row -> warps 0..1 active)
        if (t < G * 8) {
            const int r = t >> 3, sub = t & 7;
            const float qdn = S.qdown[r];
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = S.valid[c] ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c]) * qdn
                                  : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                S.p[r][sub * 4 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        pa_lds_barrier();

        // P*V in UINT8 x INT8 WMMA (382 TOPS = 2x FP16 WMMA, 8 x ds_load_b64, 0 unpacks!)
        {
            float pv0[8], pv1[8];
            float pvm = 0.0f;
            if (col < G) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int c0 = half * 8 + i;
                    const int c1 = 16 + half * 8 + i;
                    pv0[i] = S.p[col][c0] * S.vs[warp][c0];
                    pv1[i] = S.p[col][c1] * S.vs[warp][c1];
                    pvm = fmaxf(pvm, fmaxf(pv0[i], pv1[i]));
                }
            }
            pvm = fmaxf(pvm, __shfl_xor(pvm, 16));
            const float inv_pv = pvm > 0.0f ? 255.0f / pvm : 0.0f;
            const float pv_down = pvm * (1.0f / 255.0f);
            pa_i2 p_u8[2];
            if (col < G) {
                uint32_t w0 = 0, w1 = 0, w2 = 0, w3 = 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    w0 |= ((uint32_t) __float2int_rn(pv0[i]     * inv_pv) & 0xffu) << (8 * i);
                    w1 |= ((uint32_t) __float2int_rn(pv0[i + 4] * inv_pv) & 0xffu) << (8 * i);
                    w2 |= ((uint32_t) __float2int_rn(pv1[i]     * inv_pv) & 0xffu) << (8 * i);
                    w3 |= ((uint32_t) __float2int_rn(pv1[i + 4] * inv_pv) & 0xffu) << (8 * i);
                }
                p_u8[0] = pa_i2{(int) w0, (int) w1};
                p_u8[1] = pa_i2{(int) w2, (int) w3};
            } else {
                p_u8[0] = pa_i2{0, 0};
                p_u8[1] = pa_i2{0, 0};
            }
            pa_i8 tmp[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) tmp[j] = pa_i8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t* vp = &S.vt[warp][j * 16 + col][ks * 4 + half * 2];
                    const pa_i2 b_i8 = pa_i2{(int) vp[0], (int) vp[1]};
                    tmp[j] = wmma_iu8<false, true>(p_u8[ks], b_i8, tmp[j]);
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int i = 0; i < 8; ++i) asm volatile("" : "+v"(tmp[j][i]));
            float pvd[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) pvd[i] = __shfl(pv_down, i);
            if (half == 0) {
                float a[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) a[i] = S.alpha[i];
#pragma unroll
                for (int j = 0; j < 4; ++j)
#pragma unroll
                    for (int i = 0; i < 8; ++i) acc[j][i] = fmaf(acc[j][i], a[i], (float) tmp[j][i] * pvd[i]);
            }
        }
    }

    if (half == 0) {
        float inv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float l = S.lsum[i];
            inv[i] = l > 0.0f ? 1.0f / l : 0.0f;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int h = kvh * G + i, d = dim0 + j * 16 + col;
                const float a = acc[j][i] * inv[i];
                if constexpr (GATE) {
                    const float gv = a * (1.0f / (1.0f + expf(-qf[(size_t) qi * n_head * 2 * HD + (size_t) h * 2 * HD + HD + d])));
                    if constexpr (OUT_BF16) {
                        const uint32_t bits = __float_as_uint(gv);
                        o16[(size_t) qi * ld16 + (size_t) h * HD + d] = (uint16_t) ((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
                    } else {
                        o16[(size_t) qi * ld16 + (size_t) h * HD + d] = __half_as_ushort(__float2half_rn(gv));
                    }
                } else {
                    attn[(size_t) qi * n_head * HD + (size_t) h * HD + d] = a;
                }
            }
    }
#else
    (void) q; (void) p; (void) ids_in; (void) steps; (void) n_kv_heads; (void) page_size;
    (void) scale_log2; (void) attn; (void) cap; (void) qf; (void) o16; (void) ld16;
    __builtin_trap();
#endif
}

