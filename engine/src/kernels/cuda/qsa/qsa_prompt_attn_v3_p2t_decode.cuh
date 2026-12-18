// qsa: i8v3-p2t split-K decode - decode_attn_i8_split_p2t_kernel.

#pragma once

// Split-K decode variant of prompt_attn_i8v3_p2t_kernel (INT8 KV, G == 8, sm_80+, STRATA_QSA_SPLIT_ATTN=2):
// 22.3 KiB SMEM (4 blocks/SM), ldmatrix.x4 transposed Q.K (8 IMMAs/warp/chunk), 1x-read u8 x s8 P.V (8 IMMAs/warp/chunk).
__global__ void __launch_bounds__(THREADS, 4)
decode_attn_i8_split_p2t_kernel(const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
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

        uint32_t qb[3][2][2];
        float qinv0, qinv1;
        {
            float x[2][2][4];
            float mx = 0.0f;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    const float4 v = *reinterpret_cast<const float4*>(q + (size_t) gid * HD + dim0 + ks * 32 + kh * 16 + tig * 4);
                    x[ks][kh][0] = v.x; x[ks][kh][1] = v.y; x[ks][kh][2] = v.z; x[ks][kh][3] = v.w;
                    mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
                }
            }
#pragma unroll
            for (int o = 1; o < 4; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float up = mx > 0.0f ? 127.0f / mx : 0.0f;
            const float qinv_h = mx * (1.0f / 127.0f);
            qinv0 = __shfl_sync(0xffffffffu, qinv_h, (2 * tig) << 2);
            qinv1 = __shfl_sync(0xffffffffu, qinv_h, (2 * tig + 1) << 2);
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    int hh[4], ll[4], mm[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) split3(x[ks][kh][e] * up, hh[e], ll[e], mm[e]);
                    qb[0][ks][kh] = pack4(hh[0], hh[1], hh[2], hh[3]);
                    qb[1][ks][kh] = pack4(ll[0], ll[1], ll[2], ll[3]);
                    qb[2][ks][kh] = pack4(mm[0], mm[1], mm[2], mm[3]);
                }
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
                const uint32_t swz_off = kv == 0 ? swz_p2t(cell, c16) : (uint32_t) swz(cell, c16 * 16);
                cp_async16_ca(dst_base + swz_off, pool + off, ok);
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

        float acc[8][2];
#pragma unroll
        for (int j = 0; j < 8; ++j) { acc[j][0] = 0.0f; acc[j][1] = 0.0f; }
        const int8_t* const V = &S.kv[warp][1][0][0];
        const int matrix = lane >> 3, mrow = lane & 7;

        for (int ci = ci0; ci < ci1; ++ci) {
            const int c0 = ci * CH2;
            const bool more = ci + 1 < ci1;
            cp_async_wait1();
            __syncwarp();
#pragma unroll 1
            for (int nt = 0; nt < 2; ++nt) {
                int sh[4] = {0, 0, 0, 0}, slo[4] = {0, 0, 0, 0}, sm[4] = {0, 0, 0, 0};
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    uint32_t ka[4];
                    const int k_row = nt * 16 + (matrix & 1) * 8 + mrow;
                    const int k_c16 = ks * 2 + (matrix >> 1);
                    ldmatrix_x4_v3(ka, k_base + swz_p2t(k_row, k_c16));
                    imma16832(sh, ka, qb[0][ks]);
                    imma16832(slo, ka, qb[1][ks]);
                    imma16832_su(sm, ka, qb[2][ks]);
                }
                const int cell0 = nt * 16 + gid, cell1 = cell0 + 8;
                const float s0 = S.sc[warp][0][cell0], s1 = S.sc[warp][0][cell1];
                const int h0 = 2 * tig, h1 = h0 + 1;
                S.part[warp][h0][cell0] = join3(sh[0], slo[0], sm[0]) * qinv0 * s0;
                S.part[warp][h1][cell0] = join3(sh[1], slo[1], sm[1]) * qinv1 * s0;
                S.part[warp][h0][cell1] = join3(sh[2], slo[2], sm[2]) * qinv0 * s1;
                S.part[warp][h1][cell1] = join3(sh[3], slo[3], sm[3]) * qinv1 * s1;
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
            {
                float a[2][4];
                float mx = 0.0f;
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    const int cb = kh * 16 + tig * 4;
#pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        a[kh][e] = S.p[gid][cb + e] * S.sc[warp][1][cb + e];
                        mx = fmaxf(mx, a[kh][e]);
                    }
                }
#pragma unroll
                for (int o = 1; o < 4; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
                // Free-Half u16 P.V: pack p_hi in rows 0..7 and p_lo in the unused bottom rows 8..15
                // of the same m16n8k32 u8xs8 MMA (0 extra IMMAs, 256x finer softmax resolution).
                const float up = mx > 0.0f ? 65535.0f / mx : 0.0f;
                const float pinv = mx * (1.0f / 65535.0f);
                uint32_t pa[2], pa_lo[2];
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    const int q0 = min(65535, max(0, __float2int_rn(a[kh][0] * up)));
                    const int q1 = min(65535, max(0, __float2int_rn(a[kh][1] * up)));
                    const int q2 = min(65535, max(0, __float2int_rn(a[kh][2] * up)));
                    const int q3 = min(65535, max(0, __float2int_rn(a[kh][3] * up)));
                    pa[kh] = pack4(q0 >> 8, q1 >> 8, q2 >> 8, q3 >> 8);
                    pa_lo[kh] = pack4(q0 & 255, q1 & 255, q2 & 255, q3 & 255);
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
                __syncwarp();
                if (more) issue(r_nxt, 1);
                cp_async_commit();
                const float a0 = S.alpha[gid];
                const uint32_t au[4] = {pa[0], pa_lo[0], pa[1], pa_lo[1]};
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    int ch[4] = {0, 0, 0, 0};
                    const uint32_t b[2] = {bv[0][j], bv[1][j]};
                    imma16832_us(ch, au, b);
                    acc[j][0] = fmaf(acc[j][0], a0, (float) (ch[0] * 256 + ch[2]) * pinv);
                    acc[j][1] = fmaf(acc[j][1], a0, (float) (ch[1] * 256 + ch[3]) * pinv);
                }
            }
            r_nxt = row_of(cell_nn);
            cell_nn = cell_of((ci + 3) * CH2 + lane);
        }
        __syncthreads();
        pdl_trigger();
        float (*ep)[68] = reinterpret_cast<float (*)[68]>(&S.kv[warp][0][0][0]);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            ep[gid][16 * tig + j] = acc[j][0];
            ep[gid][16 * tig + 8 + j] = acc[j][1];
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

