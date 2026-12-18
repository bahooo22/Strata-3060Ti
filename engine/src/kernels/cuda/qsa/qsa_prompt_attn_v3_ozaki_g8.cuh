// qsa: transposed G == 8 22-bit Ozaki 2xFP16 split-K decode - decode_attn_i8_split_ozaki_g8_kernel.

#pragma once

// Transposed G == 8 22-bit Ozaki 2xFP16 split-K decode kernel (Smem3 = 22.3 KiB, 4 blocks/SM, 32 MMAs/warp/chunk
// instead of 64: half the MMAs, half the registers, 2x SM occupancy, while keeping full 22-bit Ozaki FP32-exact precision!).
__global__ void __launch_bounds__(THREADS, 4)
decode_attn_i8_split_ozaki_g8_kernel(const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
                                     const int32_t* __restrict__ steps, int n_kv_heads, int page_size, float scale_log2,
                                     float* __restrict__ part, int cap) {
#if STRATA_PA_SM80
    if constexpr (G != 8) {
        (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) page_size; (void) scale_log2;
        (void) part; (void) cap;
        return;
    } else {
        extern __shared__ __align__(16) unsigned char smem_raw[];
        Smem3& S = *reinterpret_cast<Smem3*>(smem_raw);
        const int qi = blockIdx.x, kvh = blockIdx.y, sp = blockIdx.z, nsp = gridDim.z;
        const int n_head = n_kv_heads * G;
        q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
        float* pacc = part + (size_t) (qi * nsp + sp) * n_head * (HD + 2) + (size_t) kvh * G * HD;
        float* pml = part + (size_t) (qi * nsp + sp) * n_head * (HD + 2) + (size_t) n_head * HD + (size_t) kvh * G * 2;
        ids += (size_t) qi * cap;
        const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
        const int n_all = (n + CH2 - 1) / CH2, per = (n_all + nsp - 1) / nsp;
        const int ci0 = sp * per, ci1 = min(n_all, ci0 + per);
        const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
        const int gid = lane >> 2, tig = lane & 3;
        const int dim0 = warp * 64;

        if (ci0 >= ci1) {
            pdl_trigger();
            for (int i = t; i < G * HD; i += THREADS) pacc[(size_t) (i / HD) * HD + i % HD] = 0.0f;
            if (t < G) { pml[2 * t] = -INFINITY; pml[2 * t + 1] = 0.0f; }
            return;
        }
        if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; S.alpha[t] = 0.0f; }

        // Per-warp 64-dim power-of-two Ozaki prescale into B-fragments qh[4][2], ql[4][2] (16 regs total!).
        float2 qv[4][2];
        float qm = 0.0f;
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int kb = dim0 + kk * 16 + 2 * tig;
            qv[kk][0] = *reinterpret_cast<const float2*>(q + (size_t) gid * HD + kb);
            qv[kk][1] = *reinterpret_cast<const float2*>(q + (size_t) gid * HD + kb + 8);
            qm = fmaxf(qm, fmaxf(fmaxf(fabsf(qv[kk][0].x), fabsf(qv[kk][0].y)),
                                 fmaxf(fabsf(qv[kk][1].x), fabsf(qv[kk][1].y))));
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
        int qe = 0;
        if (qm > 0.0f) frexpf(qm, &qe);
        const float qup = ldexpf(1.0f, 14 - qe);
        const float qdown = ldexpf(1.0f, qe - 14);
        uint32_t qh[4][2], ql[4][2];
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                const float x0 = qv[kk][r].x * qup, x1 = qv[kk][r].y * qup;
                const __half2 hi = __floats2half2_rn(x0, x1);
                const float2 hf = __half22float2(hi);
                const __half2 lo = __floats2half2_rn(x0 - hf.x, x1 - hf.y);
                qh[kk][r] = *reinterpret_cast<const uint32_t*>(&hi);
                ql[kk][r] = *reinterpret_cast<const uint32_t*>(&lo);
            }
        }

        const bool pow2_pg = (page_size & (page_size - 1)) == 0;
        const int pg_shift = __ffs(page_size) - 1;
        const int pg_mask = page_size - 1;
        auto cell_of = [&](int c) -> int { return c < n ? __ldg(ids + c) : -1; };
        auto row_of = [&](int cell) -> long long {
            if (cell < 0) return -1;
            const int pg_idx = pow2_pg ? (cell >> pg_shift) : (int) ((unsigned) cell / (unsigned) page_size);
            const int pg_off = pow2_pg ? (cell & pg_mask) : (int) ((unsigned) cell % (unsigned) page_size);
            const long long page = (long long) __ldg(p.page_table + pg_idx);
            return page >= 0 ? (page * n_kv_heads + kvh) * page_size + pg_off : -1;
        };
        const uint32_t k_base = (uint32_t) __cvta_generic_to_shared(&S.kv[warp][0][0][0]);
        const uint32_t v_base = (uint32_t) __cvta_generic_to_shared(&S.kv[warp][1][0][0]);
        auto issue = [&](long long r, int kv) {
            const int8_t* pool = (kv == 0 ? p.k_q : p.v_q) + dim0;
            const uint32_t dst_base = kv == 0 ? k_base : v_base;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int idx = lane + 32 * j, cell = idx >> 2, c16 = idx & 3;
                const long long rr = __shfl_sync(0xffffffffu, r, cell);
                const bool ok = rr >= 0;
                const size_t off = ok ? (size_t) rr * HD + c16 * 16 : 0;
                cp_async16_ca(dst_base + (uint32_t) swz(cell, c16 * 16), pool + off, ok);
            }
            const uint16_t* sc = kv == 0 ? p.k_scale : p.v_scale;
            S.sc[warp][kv][lane] = r >= 0 ? __half2float(__ushort_as_half(__ldg(sc + r * (HD / KV_Q8_GROUP) + warp))) : 0.0f;
        };
        long long r_nxt = row_of(cell_of(ci0 * CH2 + lane));
        issue(r_nxt, 0);
        cp_async_commit();
        issue(r_nxt, 1);
        cp_async_commit();
        r_nxt = row_of(cell_of((ci0 + 1) * CH2 + lane));
        int cell_nn = cell_of((ci0 + 2) * CH2 + lane);
        __syncthreads();

        float acc[4][4];
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.0f;
        const int8_t* const K = &S.kv[warp][0][0][0];
        const int8_t* const V = &S.kv[warp][1][0][0];

        for (int ci = ci0; ci < ci1; ++ci) {
            const int c0 = ci * CH2;
            const bool more = ci + 1 < ci1;
            cp_async_wait1();
            __syncwarp();
            // Transposed Q.K: K [16 cells x 16 dims] x Q [16 dims x 8 heads] -> 16 FP16 MMAs/warp/chunk (2x fewer!)
#pragma unroll 1
            for (int nt = 0; nt < 2; ++nt) {
                float tg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                const int cell0 = nt * 16 + gid, cell1 = cell0 + 8;
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int col = kk * 16 + 2 * tig;
                    uint32_t a[4];
                    a[0] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(K + swz(cell0, col)));
                    a[1] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(K + swz(cell1, col)));
                    a[2] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(K + swz(cell0, col + 8)));
                    a[3] = i8x2_to_h2(*reinterpret_cast<const uint16_t*>(K + swz(cell1, col + 8)));
                    mma16816(tg, a, qh[kk]);
                    mma16816(tg, a, ql[kk]);
                }
                const float s0 = S.sc[warp][0][cell0] * qdown;
                const float s1 = S.sc[warp][0][cell1] * qdown;
                const int h0 = 2 * tig, h1 = h0 + 1;
                S.part[warp][h0][cell0] = tg[0] * s0;
                S.part[warp][h1][cell0] = tg[1] * s0;
                S.part[warp][h0][cell1] = tg[2] * s1;
                S.part[warp][h1][cell1] = tg[3] * s1;
            }
            __syncwarp();
            if (more) issue(r_nxt, 0);
            cp_async_commit();
            __syncthreads();
            if (t < G * 8) {
                const int r = t >> 3, sub = t & 7;
                float x[4], mx = -INFINITY;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c = sub * 4 + j;
                    x[j] = c0 + c < n
                               ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c]) * scale_log2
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
                __syncwarp();
                if (sub == 0) {
                    const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                    S.alpha[r] = a;
                    S.lsum[r] = fmaf(S.lsum[r], a, sum);
                    S.mrow[r] = m_new;
                }
            }
            __syncthreads();
            cp_async_wait1();
            __syncwarp();
            // Transposed P.V: V^T [16 dims x 16 cells] x P [16 cells x 8 heads] -> 16 FP16 MMAs/warp/chunk (2x fewer!)
            {
                float vmax = S.sc[warp][1][lane];
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
                const float vup = vmax > 0.0f ? 16384.0f / vmax : 0.0f;
                const float vdown = vmax * (1.0f / 16384.0f);
                float tmp[4][4];
#pragma unroll
                for (int j = 0; j < 4; ++j) tmp[j][0] = tmp[j][1] = tmp[j][2] = tmp[j][3] = 0.0f;
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int cA = ks * 16 + 2 * tig, cB = cA + 8;
                    const float w0 = S.sc[warp][1][cA] * vup, w1 = S.sc[warp][1][cA + 1] * vup;
                    const float w2 = S.sc[warp][1][cB] * vup, w3 = S.sc[warp][1][cB + 1] * vup;
                    const float p0 = S.p[gid][cA] * w0, p1 = S.p[gid][cA + 1] * w1;
                    const float p2 = S.p[gid][cB] * w2, p3 = S.p[gid][cB + 1] * w3;
                    uint32_t ph[2], pl[2];
                    ph[0] = pack_h2(p0, p1);
                    ph[1] = pack_h2(p2, p3);
                    {
                        const __half2* h = reinterpret_cast<const __half2*>(ph);
                        float2 f = __half22float2(h[0]); pl[0] = pack_h2(p0 - f.x, p1 - f.y);
                        f = __half22float2(h[1]); pl[1] = pack_h2(p2 - f.x, p3 - f.y);
                    }
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int d0 = j * 16 + gid, d1 = d0 + 8;
                        uint32_t a[4];
                        a[0] = i8x2_to_h2((uint8_t) V[swz(cA, d0)] | ((uint32_t) (uint8_t) V[swz(cA + 1, d0)] << 8));
                        a[1] = i8x2_to_h2((uint8_t) V[swz(cA, d1)] | ((uint32_t) (uint8_t) V[swz(cA + 1, d1)] << 8));
                        a[2] = i8x2_to_h2((uint8_t) V[swz(cB, d0)] | ((uint32_t) (uint8_t) V[swz(cB + 1, d0)] << 8));
                        a[3] = i8x2_to_h2((uint8_t) V[swz(cB, d1)] | ((uint32_t) (uint8_t) V[swz(cB + 1, d1)] << 8));
                        mma16816(tmp[j], a, ph);
                        mma16816(tmp[j], a, pl);
                    }
                }
                __syncwarp();
                if (more) issue(r_nxt, 1);
                cp_async_commit();
                const float a0 = S.alpha[2 * tig], a1 = S.alpha[2 * tig + 1];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[j][0] = fmaf(acc[j][0], a0, tmp[j][0] * vdown);
                    acc[j][1] = fmaf(acc[j][1], a1, tmp[j][1] * vdown);
                    acc[j][2] = fmaf(acc[j][2], a0, tmp[j][2] * vdown);
                    acc[j][3] = fmaf(acc[j][3], a1, tmp[j][3] * vdown);
                }
            }
            r_nxt = row_of(cell_nn);
            cell_nn = cell_of((ci + 3) * CH2 + lane);
        }
        __syncthreads();
        pdl_trigger();
        float (*ep)[68] = reinterpret_cast<float (*)[68]>(&S.kv[warp][0][0][0]);
        const int h0 = 2 * tig, h1 = h0 + 1;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            ep[h0][j * 16 + gid] = acc[j][0];
            ep[h1][j * 16 + gid] = acc[j][1];
            ep[h0][j * 16 + gid + 8] = acc[j][2];
            ep[h1][j * 16 + gid + 8] = acc[j][3];
        }
        __syncwarp();
        const int d_abs = dim0 + 2 * lane;
#pragma unroll 1
        for (int h = 0; h < G; ++h) {
            *reinterpret_cast<float2*>(pacc + (size_t) h * HD + d_abs) = make_float2(ep[h][2 * lane], ep[h][2 * lane + 1]);
        }
        if (t < G) { pml[2 * t] = S.mrow[t]; pml[2 * t + 1] = S.lsum[t]; }
    }
#else
    (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) page_size; (void) scale_log2;
    (void) part; (void) cap;
    __trap();
#endif
}

[[maybe_unused]] inline int pa_device_cc_v3() {
    static std::atomic<int> cc[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 0; }
    int cur = cc[dev].load(std::memory_order_acquire);
    if (cur == 0) {
        int major = 0, minor = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
            cudaGetLastError();
            return 0;
        }
        const char* w = std::getenv("STRATA_QSA_WARP");
        const int real_cc = strata::cc_of(major, minor);
        cur = w && (!std::strcmp(w, "1") || !std::strcmp(w, "attn")) && real_cc >= 75 ? 75 : real_cc;
        cc[dev].store(cur, std::memory_order_release);
    }
    return cur;
}
