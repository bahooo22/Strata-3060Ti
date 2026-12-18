// qsa: i8v3-p2t (INT8 KV, G == 8, STRATA_PROMPT_ATTN_P2=3) - swz_p2t, the 4-warp transposed prompt_attn_i8v3_p2t_kernel and launch_i8_v4.

#pragma once

// ---- i8v3-p2t (INT8 KV, G == 8, sm_80+, STRATA_PROMPT_ATTN_P2=3): 4-warp parallel cp.async.ca + transposed M=16xN=8 IMMA + fused gate ----
// Combines 4-warp parallel K/V slice staging (2 global waits per 32 cells, 22.3 KiB SMEM -> 4 blocks/SM) with:
//   - Transposed Q.K (M=16 K cells x N=8 G heads, ldmatrix.m8n8.x4 on K): 3-pass split3(Q) s8x u8 imma16832_su (24-bit Q dynamic range)
//   - Transposed P.V (M=16 V dims x N=8 G heads, Free-Half u16 p_hi/p_lo in imma16832_us): 8 IMMAs/warp/chunk (0 extra IMMAs vs u8)
//   - 0-bank-conflict XOR swizzle for cp.async, ldmatrix.x4, and V^T loads
//   - Coalesced epilogue with fused qsa_gate_apply (GATE=true -> FP16 o16, skipping separate gate_attn + 5.1 GB FP32 attn round-trip).
[[maybe_unused]] __device__ __forceinline__ uint32_t swz_p2t(int row, int c16) {
    return (uint32_t) ((row << 6) | (((c16 ^ ((row >> 1) & 3) ^ ((row >> 3) & 1)) & 3) << 4));
}

template <bool GATE>
__global__ void __launch_bounds__(THREADS, 4)
prompt_attn_i8v3_p2t_kernel(const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
                            const int32_t* __restrict__ steps, int n_kv_heads, int page_size, float scale_log2,
                            float* __restrict__ attn, int cap, const float* __restrict__ qf,
                            uint16_t* __restrict__ o16, int64_t ld16) {
#if STRATA_PA_SM80
    if constexpr (G != 8) {
        (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) page_size; (void) scale_log2;
        (void) attn; (void) cap; (void) qf; (void) o16; (void) ld16;
        return;
    } else {
        extern __shared__ __align__(16) unsigned char smem_raw[];
        Smem3& S = *reinterpret_cast<Smem3*>(smem_raw);
        const int qi = blockIdx.x, kvh = blockIdx.y;
        const int n_head = n_kv_heads * G;
        q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
        ids += (size_t) qi * cap;
        const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
        const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
        const int gid = lane >> 2, tig = lane & 3;
        const int dim0 = warp * 64;
        if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; S.alpha[t] = 0.0f; }

        // Quantize this warp's 64 dims of all G=8 query heads into split2 B-fragments qb[2][2][2] (8 regs total).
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

        const int n_chunks = (n + CH2 - 1) / CH2;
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
        long long r_nxt = -1;
        int cell_nn = -1;
        if (n_chunks > 0) {
            r_nxt = row_of(cell_of(lane));
            issue(r_nxt, 0);
            cp_async_commit();
            issue(r_nxt, 1);
            cp_async_commit();
            r_nxt = row_of(cell_of(CH2 + lane));
            cell_nn = cell_of(2 * CH2 + lane);
        }
        __syncthreads();

        float acc[8][2];
#pragma unroll
        for (int j = 0; j < 8; ++j) { acc[j][0] = 0.0f; acc[j][1] = 0.0f; }
        const int8_t* const V = &S.kv[warp][1][0][0];
        const int matrix = lane >> 3, mrow = lane & 7;

        for (int ci = 0; ci < n_chunks; ++ci) {
            const int c0 = ci * CH2;
            const bool more = ci + 1 < n_chunks;
            cp_async_wait1();
            __syncwarp();
        // Transposed Q.K: K [16 cells x 32 dims] (ldmatrix.x4) x Q [32 dims x 8 heads] -> 8 IMMAs/warp/chunk!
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
                // 1x-read V path (8x LD.SHARED.64 + 2x tr4x4 + 8x u8 x s8 imma16832_us): reads the 2 KiB V tile exactly once!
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

        // Coalesced epilogue staged through warp-private 4 KiB S.kv[warp] (8 x 68 floats = 2,176 B <= 4,096 B).
        const float l0 = S.lsum[gid];
        const float i0 = l0 > 0.0f ? rcp_exact_v3(l0) : 0.0f;
        float (*ep)[68] = reinterpret_cast<float (*)[68]>(&S.kv[warp][0][0][0]);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            ep[gid][16 * tig + j] = acc[j][0] * i0;
            ep[gid][16 * tig + 8 + j] = acc[j][1] * i0;
        }
        __syncwarp();
        const int d_abs = dim0 + 2 * lane;
        float* const attn_row = GATE ? nullptr : (attn + (size_t) qi * n_head * HD + (size_t) kvh * G * HD);
        const float* const qf_base = GATE ? (qf + (size_t) qi * n_head * (2 * HD) + (size_t) kvh * G * (2 * HD) + HD) : nullptr;
        uint16_t* const o16_base = GATE ? (o16 + (size_t) qi * ld16 + (size_t) kvh * G * HD) : nullptr;
#pragma unroll 1
        for (int h = 0; h < G; ++h) {
            const float a0 = ep[h][2 * lane];
            const float a1 = ep[h][2 * lane + 1];
            if constexpr (GATE) {
                const float2 gv = *reinterpret_cast<const float2*>(qf_base + (size_t) h * (2 * HD) + d_abs);
                const uint16_t u0 = __half_as_ushort(__float2half_rn(a0 * sigmoid_gate_v3(gv.x)));
                const uint16_t u1 = __half_as_ushort(__float2half_rn(a1 * sigmoid_gate_v3(gv.y)));
                uint16_t* const op = o16_base + (size_t) h * HD + d_abs;
                op[0] = u0;
                op[1] = u1;
            } else {
                *reinterpret_cast<float2*>(attn_row + (size_t) h * HD + d_abs) = make_float2(a0, a1);
            }
        }
    }
#else
    (void) q; (void) p; (void) ids; (void) steps; (void) n_kv_heads; (void) page_size; (void) scale_log2;
    (void) attn; (void) cap; (void) qf; (void) o16; (void) ld16;
    __trap();
#endif
}

template <bool GATE>
bool launch_i8_v4(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                  const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st, const float* qf = nullptr,
                  uint16_t* o16 = nullptr, int64_t ld16 = 0) {
    if constexpr (G != 8) {
        (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s; (void) attn; (void) n_q; (void) st;
        (void) qf; (void) o16; (void) ld16;
        return false;
    } else {
        static std::atomic<int> ready[64]{};
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
            cudaGetLastError();
            return false;
        }
        const int bytes = (int) sizeof(Smem3);
        int st_dev = ready[dev].load(std::memory_order_acquire);
        if (st_dev == 0) {
            cudaFuncAttributes fa{};
            const bool ok = cudaFuncGetAttributes(&fa, prompt_attn_i8v3_p2t_kernel<GATE>) == cudaSuccess &&
                            fa.binaryVersion >= 80 && fa.ptxVersion >= 80 &&
                            cudaFuncSetAttribute(prompt_attn_i8v3_p2t_kernel<GATE>,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) == cudaSuccess;
            if (ok) {
                cudaFuncSetAttribute(prompt_attn_i8v3_p2t_kernel<GATE>,
                                     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            }
            cudaGetLastError();
            st_dev = ok ? 1 : -1;
            ready[dev].store(st_dev, std::memory_order_release);
        }
        if (st_dev < 0) return false;
        const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
        for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
            const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
            prompt_attn_i8v3_p2t_kernel<GATE><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
                q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
                (int) s.page_size, scale_log2, GATE ? nullptr : (attn + q0 * s.n_head * HD), (int) cap,
                GATE ? (qf + q0 * s.n_head * 2 * HD) : nullptr, GATE ? (o16 + q0 * ld16) : nullptr, ld16);
        }
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) {
            std::fprintf(stderr, "qsa_prompt_attn_batch (i8v3 p2t): %s\n", cudaGetErrorString(e));
            std::exit(1);
        }
        return true;
    }
}

