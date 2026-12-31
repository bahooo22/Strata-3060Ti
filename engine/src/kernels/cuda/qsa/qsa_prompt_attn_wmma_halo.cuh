// qsa: STRATA_HALO_Q4 (Strix Halo gfx1151) - SmemWHalo, the halo wave32 fp16/k8v4 kernel and launch_wmma_halo_kv.

#pragma once

// STRATA_HALO_Q4 fast form (Strix Halo gfx1151 only): Wave32 WMMA prompt attention for fp16 (KV_MODE=0), q4_0 (KV_MODE=2),
// and k8v4 (KV_MODE=3) KV pools so --kv fp16/q4_0/k8v4 do not fall back to the 32-query decode-kernel loop.
// Unused when STRATA_HALO_Q4 is off, in EXACT=1 mode, or on any non-Strix device.
template <int KV_MODE>
struct alignas(16) SmemWHalo {
    float part[4][G][WCH + 1];
    float p[G][WCH + 1];
    float vs[4][2][WCH];
    int valid[WCH];
    uint16_t vf16[KV_MODE == 0 ? 4 : 1][KV_MODE == 0 ? WCH : 1][KV_MODE == 0 ? 68 : 1];
    uint8_t vq4[KV_MODE != 0 ? 4 : 1][KV_MODE != 0 ? WCH : 1][KV_MODE != 0 ? 36 : 1];
    float qmax[4];
    float alpha[16];
    float lsum[16];
    float mrow[16];
};

template <int KV_MODE, bool SPLIT>
__global__ void __launch_bounds__(THREADS) prompt_attn_wmma_halo_kv_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                           const int32_t* __restrict__ ids,
                                                                           const int32_t* __restrict__ steps, int n_kv_heads,
                                                                           int page_size, float scale_log2,
                                                                           float* __restrict__ attn, int cap) {
#if STRATA_PA_WMMA && STRATA_PA_GFX11
    __shared__ SmemWHalo<KV_MODE> S;
    constexpr int kQ4RowBytes = (HD / QK4_0) * sizeof(block_q4_0);
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int col = lane & 15, half = lane >> 4;
    const int dim0 = warp * 64;

    float qm = 0.0f;
    for (int i = t; i < G * HD; i += THREADS) qm = fmaxf(qm, fabsf(q[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; }
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(scale_log2, qe - 14);
    wh8 qh[4];
    wh8 ql[SPLIT ? 4 : 1];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        float x[16];
        if (col < G) {
            const float4* src = reinterpret_cast<const float4*>(q + (size_t) col * HD + dim0 + kk * 16);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 a = src[j];
                x[4 * j] = a.x; x[4 * j + 1] = a.y; x[4 * j + 2] = a.z; x[4 * j + 3] = a.w;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) x[i] = 0.0f;
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float v = x[i] * qup;
            const _Float16 hi = (_Float16) v;
            qh[kk][i] = hi;
            if constexpr (SPLIT) ql[kk][i] = (_Float16) (v - (float) hi);
        }
    }

    wf8 acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int n_chunks = (n + WCH - 1) / WCH;
    for (int ci = 0; ci < n_chunks; ++ci) {
        const int c0 = ci * WCH;
        long long row = -1;
        if (c0 + lane < n) {
            const int cell = __ldg(ids + c0 + lane);
            const long long page = (long long) __ldg(p.page_table + cell / page_size);
            if (page >= 0) row = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        if (warp == 0) S.valid[lane] = row >= 0;

        // Stage V slice into LDS
        if constexpr (KV_MODE == 0) {
            uint4* dst = reinterpret_cast<uint4*>(&S.vf16[warp][lane][0]);
            if (row >= 0) {
                const uint4* src = reinterpret_cast<const uint4*>(p.v_pool + row * HD + dim0);
#pragma unroll
                for (int w = 0; w < 8; ++w) dst[w] = __ldg(src + w);
            } else {
#pragma unroll
                for (int w = 0; w < 8; ++w) dst[w] = make_uint4(0, 0, 0, 0);
            }
        } else {
            if (row >= 0) {
                const uint8_t* vb0 = p.v_q4 + row * kQ4RowBytes + (size_t) (warp * 2) * sizeof(block_q4_0);
                const uint8_t* vb1 = vb0 + sizeof(block_q4_0);
                const uint16_t d0 = static_cast<uint16_t>(vb0[0]) | (static_cast<uint16_t>(vb0[1]) << 8);
                const uint16_t d1 = static_cast<uint16_t>(vb1[0]) | (static_cast<uint16_t>(vb1[1]) << 8);
                S.vs[warp][0][lane] = __half2float(__ushort_as_half(d0));
                S.vs[warp][1][lane] = __half2float(__ushort_as_half(d1));
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    S.vq4[warp][lane][i] = vb0[2 + i];
                    S.vq4[warp][lane][16 + i] = vb1[2 + i];
                }
            } else {
                S.vs[warp][0][lane] = 0.0f;
                S.vs[warp][1][lane] = 0.0f;
#pragma unroll
                for (int i = 0; i < 32; ++i) S.vq4[warp][lane][i] = 0;
            }
        }

        // q.k over this wave's 64 dims for two 16-cell tiles
#pragma unroll 1
        for (int nt = 0; nt < 2; ++nt) {
            const long long rr = __shfl(row, nt * 16 + col);
            if constexpr (KV_MODE == 0) {
                wf8 s = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    wh8 b;
                    if (rr >= 0) {
                        const uint4* src = reinterpret_cast<const uint4*>(p.k_pool + rr * HD + dim0 + kk * 16);
                        uint4 u[2] = {__ldg(src), __ldg(src + 1)};
                        __builtin_memcpy(&b, u, 32);
                    } else {
#pragma unroll
                        for (int i = 0; i < 16; ++i) b[i] = (_Float16) 0.0f;
                    }
                    s = wmma_f16(qh[kk], b, s);
                    if constexpr (SPLIT) s = wmma_f16(ql[kk], b, s);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) asm volatile("" : "+v"(s[i]));
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    if (PA_ROW(i, half) < G) S.part[warp][PA_ROW(i, half)][nt * 16 + col] = s[i];
            } else if constexpr (KV_MODE == 2) {
                float kd0 = 0.0f, kd1 = 0.0f;
                wf8 s0 = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                wf8 s1 = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                const uint8_t* kb0 = rr >= 0 ? (p.k_q4 + rr * kQ4RowBytes + (size_t) (warp * 2) * sizeof(block_q4_0)) : nullptr;
                const uint8_t* kb1 = kb0 ? (kb0 + sizeof(block_q4_0)) : nullptr;
                if (kb0) {
                    const uint16_t d0 = static_cast<uint16_t>(kb0[0]) | (static_cast<uint16_t>(kb0[1]) << 8);
                    const uint16_t d1 = static_cast<uint16_t>(kb1[0]) | (static_cast<uint16_t>(kb1[1]) << 8);
                    kd0 = __half2float(__ushort_as_half(d0));
                    kd1 = __half2float(__ushort_as_half(d1));
                }
                wh8 bk;
#pragma unroll
                for (int i = 0; i < 16; ++i) bk[i] = kb0 ? (_Float16) ((int) (kb0[2 + i] & 0x0Fu) - 8) : (_Float16) 0.0f;
                s0 = wmma_f16(qh[0], bk, s0); if constexpr (SPLIT) s0 = wmma_f16(ql[0], bk, s0);
#pragma unroll
                for (int i = 0; i < 16; ++i) bk[i] = kb0 ? (_Float16) ((int) (kb0[2 + i] >> 4) - 8) : (_Float16) 0.0f;
                s0 = wmma_f16(qh[1], bk, s0); if constexpr (SPLIT) s0 = wmma_f16(ql[1], bk, s0);
#pragma unroll
                for (int i = 0; i < 16; ++i) bk[i] = kb1 ? (_Float16) ((int) (kb1[2 + i] & 0x0Fu) - 8) : (_Float16) 0.0f;
                s1 = wmma_f16(qh[2], bk, s1); if constexpr (SPLIT) s1 = wmma_f16(ql[2], bk, s1);
#pragma unroll
                for (int i = 0; i < 16; ++i) bk[i] = kb1 ? (_Float16) ((int) (kb1[2 + i] >> 4) - 8) : (_Float16) 0.0f;
                s1 = wmma_f16(qh[3], bk, s1); if constexpr (SPLIT) s1 = wmma_f16(ql[3], bk, s1);
#pragma unroll
                for (int i = 0; i < 8; ++i) { asm volatile("" : "+v"(s0[i])); asm volatile("" : "+v"(s1[i])); }
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    if (PA_ROW(i, half) < G) S.part[warp][PA_ROW(i, half)][nt * 16 + col] = s0[i] * kd0 + s1[i] * kd1;
            } else {   // KV_MODE == 3 (k8v4): int8 K
                const float ksc = rr >= 0 ? __half2float(__ushort_as_half(__ldg(p.k_scale + rr * (HD / KV_Q8_GROUP) + warp))) : 0.0f;
                wf8 s = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    uint32_t kx[4] = {0, 0, 0, 0};
                    if (rr >= 0) {
                        const uint4 v = __ldg(reinterpret_cast<const uint4*>(p.k_q + rr * HD + dim0 + kk * 16));
                        kx[0] = v.x; kx[1] = v.y; kx[2] = v.z; kx[3] = v.w;
                    }
                    const wh8 b = i8_to_h(kx);
                    s = wmma_f16(qh[kk], b, s);
                    if constexpr (SPLIT) s = wmma_f16(ql[kk], b, s);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) asm volatile("" : "+v"(s[i]));
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    if (PA_ROW(i, half) < G) S.part[warp][PA_ROW(i, half)][nt * 16 + col] = s[i] * ksc;
            }
        }
        __syncthreads();

        // Online softmax
        if (t < G * 8) {
            const int r = t >> 3, sub = t & 7;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                x[j] = S.valid[c] ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c]) * qdown : -INFINITY;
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
        __syncthreads();

        // p.v over this wave's 64 dims
        {
            wf8 tmp[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) tmp[j] = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            float vdown = 1.0f;
            if constexpr (KV_MODE == 0) {
                constexpr float kPup = 1024.0f;
                vdown = 1.0f / kPup;
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int cb = ks * 16;
                    wh8 ah, al;
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        const float pv = (col < G ? S.p[col][cb + i] : 0.0f) * kPup;
                        const _Float16 hi = (_Float16) pv;
                        ah[i] = hi;
                        al[i] = (_Float16) (pv - (float) hi);
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int d = j * 16 + col;
                        wh8 b;
#pragma unroll
                        for (int i = 0; i < 16; ++i) {
                            _Float16 h;
                            const uint16_t raw = S.vf16[warp][cb + i][d];
                            __builtin_memcpy(&h, &raw, 2);
                            b[i] = h;
                        }
                        tmp[j] = wmma_f16(ah, b, tmp[j]);
                        if constexpr (SPLIT) tmp[j] = wmma_f16(al, b, tmp[j]);
                    }
                }
            } else {
#ifdef STRATA_Q4_LITE
                // Gate #3 fix: Q4_0 block scales (d = max / -8.0f) are signed; without fabsf(), a chunk
                // with mixed-sign or negative scales makes vmax tiny or <= 0, overflowing (vs * 16384 / vmax)
                // to +-Inf in FP16 and producing NaN in WMMA (caught live on Strix Halo gfx1151 --kv q4_0).
                float vmax = fmaxf(fabsf(S.vs[warp][0][lane]), fabsf(S.vs[warp][1][lane]));
#else
                float vmax = fmaxf(S.vs[warp][0][lane], S.vs[warp][1][lane]);
#endif
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
                const float vup = vmax > 0.0f ? 16384.0f / vmax : 0.0f;
                vdown = vmax * (1.0f / 16384.0f);
#pragma unroll 1
                for (int ks = 0; ks < 2; ++ks) {
                    const int cb = ks * 16;
#pragma unroll 1
                    for (int hb = 0; hb < 2; ++hb) {
                        wh8 ah;
                        wh8 al;
#pragma unroll
                        for (int i = 0; i < 16; ++i) {
                            const float pv = (col < G ? S.p[col][cb + i] : 0.0f) * (S.vs[warp][hb][cb + i] * vup);
                            const _Float16 hi = (_Float16) pv;
                            ah[i] = hi;
                            if constexpr (SPLIT) al[i] = (_Float16) (pv - (float) hi);
                        }
                        const int bidx = hb * 16 + col;
                        wh8 bv;
#pragma unroll
                        for (int i = 0; i < 16; ++i) bv[i] = (_Float16) ((int) (S.vq4[warp][cb + i][bidx] & 0x0Fu) - 8);
                        tmp[hb * 2 + 0] = wmma_f16(ah, bv, tmp[hb * 2 + 0]);
                        if constexpr (SPLIT) tmp[hb * 2 + 0] = wmma_f16(al, bv, tmp[hb * 2 + 0]);
#pragma unroll
                        for (int i = 0; i < 16; ++i) bv[i] = (_Float16) ((int) (S.vq4[warp][cb + i][bidx] >> 4) - 8);
                        tmp[hb * 2 + 1] = wmma_f16(ah, bv, tmp[hb * 2 + 1]);
                        if constexpr (SPLIT) tmp[hb * 2 + 1] = wmma_f16(al, bv, tmp[hb * 2 + 1]);
                    }
                }
            }
            float a[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) a[i] = S.alpha[PA_ROW(i, half)];
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[j][i] = fmaf(acc[j][i], a[i], tmp[j][i] * vdown);
        }
    }
    float inv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float l = S.lsum[PA_ROW(i, half)];
        inv[i] = l > 0.0f ? 1.0f / l : 0.0f;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = PA_ROW(i, half);
            if (row < G) attn[(size_t) row * HD + dim0 + j * 16 + col] = acc[j][i] * inv[i];
        }
#else
    __builtin_trap();
#endif
}

template <int KV_MODE>
bool launch_wmma_halo_kv(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                         const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st) {
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    static const bool halo_pa_fast_sub = [] { const char* e = std::getenv("STRATA_HALO_Q4_PA_FAST"); return !(e != nullptr && e[0] == '0'); }();
    static const int pa_fast_env = [] { const char* e = std::getenv("STRATA_PA_FAST"); return e == nullptr || e[0] == '\0' ? -1 : (e[0] == '1' ? 1 : 0); }();
    const bool fast = pa_fast_env == 1 || (pa_fast_env < 0 && halo_pa_fast_sub);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        const dim3 grid((unsigned) nb, (unsigned) s.n_head_kv);
        const float* qq = q + q0 * s.n_head * HD;
        const int32_t* idq = ids + q0 * cap;
        const int32_t* stq = steps + q0 * kStepCount;
        float* ao = attn + q0 * s.n_head * HD;
        if (fast)
            prompt_attn_wmma_halo_kv_kernel<KV_MODE, false><<<grid, THREADS, 0, st>>>(qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, ao, (int) cap);
        else
            prompt_attn_wmma_halo_kv_kernel<KV_MODE, true><<<grid, THREADS, 0, st>>>(qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, ao, (int) cap);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (halo wmma kv=%d): %s; the FP32 prompt attention runs from here on\n", KV_MODE, cudaGetErrorString(e));
        g_wmma_failed.store(true);
        return false;
    }
    return true;
}
