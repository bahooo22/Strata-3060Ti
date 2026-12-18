// qsa: v3-p2 (STRATA_PROMPT_ATTN_P2=1|2|3, sm_80+) - the 2-pass 16-bit signed prompt_attn_i8v3_p2_kernel with launch_i8v3_p2_inst/launch_i8v3_p2.

#pragma once

// ---- v3-p2 (STRATA_PROMPT_ATTN_P2=1|2|3, sm_80+): 2-pass 16-bit signed Q.K + G<=8 half-register elimination + L1-cached cp.async.ca.
//   PV_U8=false (P2=1): Free-Half fused 16-bit signed P.V (16 IMMAs/chunk vs 32 prior, 3x fewer than i8v3)
//   PV_U8=true  (P2=2): Free-Half 16-bit unsigned u16 (p_hi in rows 0..7, p_lo in idle rows 8..15) x s8 P.V (0 extra IMMAs)
template <bool HALF_ONLY, bool PV_U8 = false, int MIN_BLK = 3>
__global__ void __launch_bounds__(THREADS, MIN_BLK) prompt_attn_i8v3_p2_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
    int n_kv_heads, int page_size, float scale_log2, float* __restrict__ attn, int cap) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem3& S = *reinterpret_cast<Smem3*>(smem_raw);
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, tig = lane & 3;
    const int dim0 = warp * 64;
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; S.alpha[t] = 0.0f; }

    constexpr int NRH = HALF_ONLY ? 1 : 2;
    uint32_t qa[2][2][HALF_ONLY ? 2 : 4];
    float qinv[NRH];
    {
        float x[NRH][2][2][4];
        float mx[NRH];
#pragma unroll
        for (int rh = 0; rh < NRH; ++rh) {
            mx[rh] = 0.0f;
            const int row = gid + rh * 8;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks)
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                    if (row < G)
                        v = *reinterpret_cast<const float4*>(q + (size_t) row * HD + dim0 + ks * 32 + kh * 16 + tig * 4);
                    x[rh][ks][kh][0] = v.x; x[rh][ks][kh][1] = v.y; x[rh][ks][kh][2] = v.z; x[rh][ks][kh][3] = v.w;
                    mx[rh] = fmaxf(mx[rh], fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
                }
#pragma unroll
            for (int o = 1; o < 4; o <<= 1) mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffffu, mx[rh], o));
        }
        float up[NRH];
#pragma unroll
        for (int rh = 0; rh < NRH; ++rh) {
            up[rh] = mx[rh] > 0.0f ? 127.0f / mx[rh] : 0.0f;
            qinv[rh] = mx[rh] * (1.0f / 127.0f);
        }
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            if constexpr (HALF_ONLY) {
#pragma unroll
                for (int kh = 0; kh < 2; ++kh) {
                    int hh[4], ll[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) split2(x[0][ks][kh][e] * up[0], hh[e], ll[e]);
                    qa[0][ks][kh] = pack4(hh[0], hh[1], hh[2], hh[3]);
                    qa[1][ks][kh] = pack4(ll[0], ll[1], ll[2], ll[3]);
                }
            } else {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const int rh = r & 1, kh = r >> 1;
                    int hh[4], ll[4];
#pragma unroll
                    for (int e = 0; e < 4; ++e) split2(x[rh][ks][kh][e] * up[rh], hh[e], ll[e]);
                    qa[0][ks][r] = pack4(hh[0], hh[1], hh[2], hh[3]);
                    qa[1][ks][r] = pack4(ll[0], ll[1], ll[2], ll[3]);
                }
            }
        }
    }

    const int n_chunks = (n + CH2 - 1) / CH2;
    auto cell_of = [&](int c) -> int { return c < n ? __ldg(ids + c) : -1; };
    auto row_of = [&](int cell) -> long long {
        if (cell < 0) return -1;
        const long long page = (long long) __ldg(p.page_table + cell / page_size);
        return page >= 0 ? (page * n_kv_heads + kvh) * page_size + (cell % page_size) : -1;
    };
    auto issue = [&](long long r, int kv) {
        const int8_t* pool = kv == 0 ? p.k_q : p.v_q;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = lane + 32 * j, cell = idx >> 2, pc = idx & 3;
            const long long rr = __shfl_sync(0xffffffffu, r, cell);
            const bool ok = rr >= 0;
            const size_t off = ok ? (size_t) rr * HD + dim0 + pc * 16 : 0;
            cp_async16_i8_ca(&S.kv[warp][kv][0][0] + swz(cell, pc * 16), pool + off, ok);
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

    float acc[8][HALF_ONLY ? 2 : 4];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        acc[j][0] = 0.0f; acc[j][1] = 0.0f;
        if constexpr (!HALF_ONLY) { acc[j][2] = 0.0f; acc[j][3] = 0.0f; }
    }
    const int8_t* K = &S.kv[warp][0][0][0];
    const int8_t* V = &S.kv[warp][1][0][0];

    for (int ci = 0; ci < n_chunks; ++ci) {
        const int c0 = ci * CH2;
        const bool more = ci + 1 < n_chunks;
        cp_async_wait1();
        __syncwarp();
#pragma unroll 1
        for (int nt = 0; nt < CH2 / 8; ++nt) {
            int ch[4] = {0, 0, 0, 0}, cl[4] = {0, 0, 0, 0};
            const int cell = nt * 8 + gid;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                uint32_t b[2];
                b[0] = *reinterpret_cast<const uint32_t*>(K + swz(cell, ks * 32 + tig * 4));
                b[1] = *reinterpret_cast<const uint32_t*>(K + swz(cell, ks * 32 + 16 + tig * 4));
                if constexpr (HALF_ONLY) {
                    const uint32_t ahl[4] = {qa[0][ks][0], qa[1][ks][0], qa[0][ks][1], qa[1][ks][1]};
                    int chl[4] = {0, 0, 0, 0};
                    imma16832(chl, ahl, b);
                    ch[0] += chl[0]; ch[1] += chl[1];
                    cl[0] += chl[2]; cl[1] += chl[3];
                } else {
                    imma16832(ch, qa[0][ks], b);
                    imma16832(cl, qa[1][ks], b);
                }
            }
            const int c = nt * 8 + 2 * tig;
            const float s0 = S.sc[warp][0][c], s1 = S.sc[warp][0][c + 1];
            if (gid < G) {
                S.part[warp][gid][c] = join2(ch[0], cl[0]) * qinv[0] * s0;
                S.part[warp][gid][c + 1] = join2(ch[1], cl[1]) * qinv[0] * s1;
            }
            if constexpr (!HALF_ONLY) {
                if (gid + 8 < G) {
                    S.part[warp][gid + 8][c] = join2(ch[2], cl[2]) * qinv[1] * s0;
                    S.part[warp][gid + 8][c + 1] = join2(ch[3], cl[3]) * qinv[1] * s1;
                }
            }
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
                x[j] = c0 + c < n ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c]) * scale_log2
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
            uint32_t pa[(PV_U8 && !HALF_ONLY) ? 1 : 2][HALF_ONLY ? 2 : 4];
            float pinv[NRH];
            {
                float a[HALF_ONLY ? 2 : 4][4];
                float mx[NRH];
#pragma unroll
                for (int rh = 0; rh < NRH; ++rh) mx[rh] = 0.0f;
                if constexpr (HALF_ONLY) {
#pragma unroll
                    for (int kh = 0; kh < 2; ++kh) {
                        const int cb = kh * 16 + tig * 4;
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            a[kh][e] = gid < G ? S.p[gid][cb + e] * S.sc[warp][1][cb + e] : 0.0f;
                            mx[0] = fmaxf(mx[0], a[kh][e]);
                        }
                    }
                } else {
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        const int row = gid + (r & 1) * 8, cb = (r >> 1) * 16 + tig * 4;
#pragma unroll
                        for (int e = 0; e < 4; ++e) {
                            a[r][e] = row < G ? S.p[row][cb + e] * S.sc[warp][1][cb + e] : 0.0f;
                            mx[r & 1] = fmaxf(mx[r & 1], a[r][e]);
                        }
                    }
                }
                float up[NRH];
#pragma unroll
                for (int rh = 0; rh < NRH; ++rh) {
#pragma unroll
                    for (int o = 1; o < 4; o <<= 1) mx[rh] = fmaxf(mx[rh], __shfl_xor_sync(0xffffffffu, mx[rh], o));
                    if constexpr (PV_U8 && HALF_ONLY) {
                        up[rh] = mx[rh] > 0.0f ? 65535.0f / mx[rh] : 0.0f;
                        pinv[rh] = mx[rh] * (1.0f / 65535.0f);
                    } else if constexpr (PV_U8) {
                        up[rh] = mx[rh] > 0.0f ? 255.0f / mx[rh] : 0.0f;
                        pinv[rh] = mx[rh] * (1.0f / 255.0f);
                    } else {
                        up[rh] = mx[rh] > 0.0f ? 127.0f / mx[rh] : 0.0f;
                        pinv[rh] = mx[rh] * (1.0f / 127.0f);
                    }
                }
                if constexpr (PV_U8) {
                    if constexpr (HALF_ONLY) {
#pragma unroll
                        for (int kh = 0; kh < 2; ++kh) {
                            const int q0 = min(65535, max(0, __float2int_rn(a[kh][0] * up[0])));
                            const int q1 = min(65535, max(0, __float2int_rn(a[kh][1] * up[0])));
                            const int q2 = min(65535, max(0, __float2int_rn(a[kh][2] * up[0])));
                            const int q3 = min(65535, max(0, __float2int_rn(a[kh][3] * up[0])));
                            pa[0][kh] = pack4(q0 >> 8, q1 >> 8, q2 >> 8, q3 >> 8);
                            pa[1][kh] = pack4(q0 & 255, q1 & 255, q2 & 255, q3 & 255);
                        }
                    } else {
#pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            const int u0 = min(255, max(0, __float2int_rn(a[r][0] * up[r & 1])));
                            const int u1 = min(255, max(0, __float2int_rn(a[r][1] * up[r & 1])));
                            const int u2 = min(255, max(0, __float2int_rn(a[r][2] * up[r & 1])));
                            const int u3 = min(255, max(0, __float2int_rn(a[r][3] * up[r & 1])));
                            pa[0][r] = pack4(u0, u1, u2, u3);
                        }
                    }
                } else if constexpr (HALF_ONLY) {
#pragma unroll
                    for (int kh = 0; kh < 2; ++kh) {
                        int hh[4], ll[4];
#pragma unroll
                        for (int e = 0; e < 4; ++e) split2(a[kh][e] * up[0], hh[e], ll[e]);
                        pa[0][kh] = pack4(hh[0], hh[1], hh[2], hh[3]);
                        pa[1][kh] = pack4(ll[0], ll[1], ll[2], ll[3]);
                    }
                } else {
#pragma unroll
                    for (int r = 0; r < 4; ++r) {
                        int hh[4], ll[4];
#pragma unroll
                        for (int e = 0; e < 4; ++e) split2(a[r][e] * up[r & 1], hh[e], ll[e]);
                        pa[0][r] = pack4(hh[0], hh[1], hh[2], hh[3]);
                        pa[1][r] = pack4(ll[0], ll[1], ll[2], ll[3]);
                    }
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
            __syncwarp();
            if (more) issue(r_nxt, 1);
            cp_async_commit();
            const float a0 = gid < G ? S.alpha[gid] : 0.0f;
            [[maybe_unused]] const float a1 = (!HALF_ONLY && gid + 8 < G) ? S.alpha[gid + 8] : 0.0f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                int ch[4] = {0, 0, 0, 0};
                const uint32_t b[2] = {bv[0][j], bv[1][j]};
                if constexpr (PV_U8) {
                    if constexpr (HALF_ONLY) {
                        const uint32_t au[4] = {pa[0][0], pa[1][0], pa[0][1], pa[1][1]};
                        imma16832_us(ch, au, b);
                        acc[j][0] = fmaf(acc[j][0], a0, (float) (ch[0] * 256 + ch[2]) * pinv[0]);
                        acc[j][1] = fmaf(acc[j][1], a0, (float) (ch[1] * 256 + ch[3]) * pinv[0]);
                    } else {
                        imma16832_us(ch, pa[0], b);
                        acc[j][0] = fmaf(acc[j][0], a0, (float) ch[0] * pinv[0]);
                        acc[j][1] = fmaf(acc[j][1], a0, (float) ch[1] * pinv[0]);
                        acc[j][2] = fmaf(acc[j][2], a1, (float) ch[2] * pinv[1]);
                        acc[j][3] = fmaf(acc[j][3], a1, (float) ch[3] * pinv[1]);
                    }
                } else if constexpr (HALF_ONLY) {
                    const uint32_t ahl[4] = {pa[0][0], pa[1][0], pa[0][1], pa[1][1]};
                    imma16832(ch, ahl, b);
                    acc[j][0] = fmaf(acc[j][0], a0, join2(ch[0], ch[2]) * pinv[0]);
                    acc[j][1] = fmaf(acc[j][1], a0, join2(ch[1], ch[3]) * pinv[0]);
                } else {
                    int cl[4] = {0, 0, 0, 0};
                    imma16832(ch, pa[0], b);
                    imma16832(cl, pa[1], b);
                    acc[j][0] = fmaf(acc[j][0], a0, join2(ch[0], cl[0]) * pinv[0]);
                    acc[j][1] = fmaf(acc[j][1], a0, join2(ch[1], cl[1]) * pinv[0]);
                    acc[j][2] = fmaf(acc[j][2], a1, join2(ch[2], cl[2]) * pinv[1]);
                    acc[j][3] = fmaf(acc[j][3], a1, join2(ch[3], cl[3]) * pinv[1]);
                }
            }
        }
        r_nxt = row_of(cell_nn);
        cell_nn = cell_of((ci + 3) * CH2 + lane);
    }
    __syncthreads();
    const float l0 = gid < G ? S.lsum[gid] : 0.0f;
    const float i0 = l0 > 0.0f ? 1.0f / l0 : 0.0f;
    [[maybe_unused]] const float l1 = (!HALF_ONLY && gid + 8 < G) ? S.lsum[gid + 8] : 0.0f;
    [[maybe_unused]] const float i1 = l1 > 0.0f ? 1.0f / l1 : 0.0f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int d0 = dim0 + 16 * tig + j, d1 = d0 + 8;
        if (gid < G) {
            attn[(size_t) gid * HD + d0] = acc[j][0] * i0;
            attn[(size_t) gid * HD + d1] = acc[j][1] * i0;
        }
        if constexpr (!HALF_ONLY) {
            if (gid + 8 < G) {
                attn[(size_t) (gid + 8) * HD + d0] = acc[j][2] * i1;
                attn[(size_t) (gid + 8) * HD + d1] = acc[j][3] * i1;
            }
        }
    }
}

template <bool PV_U8, int MIN_BLK>
bool launch_i8v3_p2_inst(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                         int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st) {
    static std::atomic<int> attr[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    const int bytes = (int) sizeof(Smem3);
    constexpr bool kHalf = (G <= 8);
    int st_dev = attr[dev].load(std::memory_order_acquire);
    if (st_dev == 0) {
        cudaFuncAttributes fa{};
        const bool ok = cudaFuncGetAttributes(&fa, prompt_attn_i8v3_p2_kernel<kHalf, PV_U8, MIN_BLK>) == cudaSuccess &&
                        fa.binaryVersion >= 80 && fa.ptxVersion >= 80 &&
                        cudaFuncSetAttribute(prompt_attn_i8v3_p2_kernel<kHalf, PV_U8, MIN_BLK>,
                                             cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) == cudaSuccess;
        if (ok) {
            cudaFuncSetAttribute(prompt_attn_i8v3_p2_kernel<kHalf, PV_U8, MIN_BLK>,
                                 cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        }
        cudaGetLastError();
        st_dev = ok ? 1 : -1;
        attr[dev].store(st_dev, std::memory_order_release);
    }
    if (st_dev < 0) return false;
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    for (int64_t q0 = 0; q0 < n_q; q0 += 65535) {
        const int64_t nb = n_q - q0 < 65535 ? n_q - q0 : 65535;
        prompt_attn_i8v3_p2_kernel<kHalf, PV_U8, MIN_BLK><<<dim3((unsigned) nb, (unsigned) s.n_head_kv), THREADS, bytes, st>>>(
            q + q0 * s.n_head * HD, pools, ids + q0 * cap, steps + q0 * kStepCount, (int) s.n_head_kv,
            (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (v3-p2): %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

bool launch_i8v3_p2(int mode, const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                    int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st) {
    if (mode >= 2) return launch_i8v3_p2_inst<true, 3>(q, pools, ids, steps, cap, s, attn, n_q, st);
    return launch_i8v3_p2_inst<false, 3>(q, pools, ids, steps, cap, s, attn, n_q, st);
}


