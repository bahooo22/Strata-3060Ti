// qsa: STRATA_R9700_Q4 (gfx1201, G == 8) - SmemWQ2 and the 2-query-per-CTA exact prompt_attn_wmma_q2_r9700_kernel.

#pragma once

// STRATA_R9700_Q4 (gfx1201, G == 8): 2-query-per-CTA exact Wave32 FP16 WMMA prompt attention.
// Packs two consecutive queries (qi0 -> WMMA rows 0..7, qi1 -> WMMA rows 8..15) into ONE 16x16x16 WMMA tile
// (100% WMMA row utilization vs 50% wasted padding!) and merges their sorted ascending top-2048 KV cell lists
// on-the-fly into WCH=32 union chunks with exact per-query bitmasks (um0, um1).
// 100% mathematically identical attention (exact same KV selections, exact same per-query qmax scaling, exact
// same masking and softmax) with ~1.7x-2.0x fewer K/V loads and WMMA ops across 4K..128K!
struct alignas(16) SmemWQ2 {
    float part[4][16][WCH + 1];
    float p[16][WCH + 1];
    int8_t v[4][WCH][72];
    float vs[4][WCH];
    uint8_t valid[WCH];
    float qmax[2][4];
    float alpha[16];
    float lsum[16];
    float mrow[16];
    int32_t ucell[2][WCH];
    int32_t sA[WCH];
    int32_t sB[WCH];
    int32_t ubuf[96];
    uint8_t uflg[96];
    uint32_t um0[2], um1[2];
    int32_t ulen[2];
};

template <bool SPLIT, bool GATE>
__global__ void __launch_bounds__(THREADS)
prompt_attn_wmma_q2_r9700_kernel(const float* __restrict__ q, QsaAttnPools p,
                                 const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
                                 int n_q, int n_kv_heads, int page_size, float scale_log2,
                                 float* __restrict__ attn, int cap,
                                 const float* __restrict__ qf, uint16_t* __restrict__ o16, int64_t ld16) {
#if STRATA_PA_WMMA && !STRATA_PA_GFX11
    if constexpr (G != 8) { return; }   // Qwen4 (G == 8) only: the dispatch checks G == 8, so other geometries compile it but never launch it
    __shared__ SmemWQ2 S;
    const int qi0 = 2 * (int) blockIdx.x;
    const int qi1 = qi0 + 1;
    const bool has_q1 = qi1 < n_q;
    const int kvh = (int) blockIdx.y;
    const int n_head = n_kv_heads * G;
    const float* q0 = q + (size_t) qi0 * n_head * HD + (size_t) kvh * G * HD;
    const float* q1 = has_q1 ? (q + (size_t) qi1 * n_head * HD + (size_t) kvh * G * HD) : q0;
    const int32_t* ids0 = ids + (size_t) qi0 * cap;
    const int32_t* ids1 = has_q1 ? (ids + (size_t) qi1 * cap) : ids0;
    const int n0 = __ldg(steps + (size_t) qi0 * kStepCount + kStepWidth);
    const int n1 = has_q1 ? __ldg(steps + (size_t) qi1 * kStepCount + kStepWidth) : 0;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int col = lane & 15, half = lane >> 4;
    const int dim0 = warp * 64;

    float qm0 = 0.0f, qm1 = 0.0f;
    for (int i = t; i < G * HD; i += THREADS) {
        qm0 = fmaxf(qm0, fabsf(q0[i]));
        if (has_q1) qm1 = fmaxf(qm1, fabsf(q1[i]));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        qm0 = fmaxf(qm0, __shfl_xor_sync(0xffffffffu, qm0, o));
        qm1 = fmaxf(qm1, __shfl_xor_sync(0xffffffffu, qm1, o));
    }
    if (lane == 0) { S.qmax[0][warp] = qm0; S.qmax[1][warp] = qm1; }
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; }
    __syncthreads();

    qm0 = fmaxf(fmaxf(S.qmax[0][0], S.qmax[0][1]), fmaxf(S.qmax[0][2], S.qmax[0][3]));
    qm1 = fmaxf(fmaxf(S.qmax[1][0], S.qmax[1][1]), fmaxf(S.qmax[1][2], S.qmax[1][3]));
    int qe0 = 0, qe1 = 0;
    if (qm0 > 0.0f) frexpf(qm0, &qe0);
    if (qm1 > 0.0f) frexpf(qm1, &qe1);
    const float qup0 = ldexpf(1.0f, 14 - qe0), qdown0 = ldexpf(scale_log2, qe0 - 14);
    const float qup1 = ldexpf(1.0f, 14 - qe1), qdown1 = ldexpf(scale_log2, qe1 - 14);

    wh8 qh[4], ql[4];
    const bool col_q1 = col >= 8;
    const float my_qup = col_q1 ? qup1 : qup0;
    const float* my_q = col_q1 ? q1 : q0;
    const int my_h = col & 7;
    const bool my_live = !col_q1 || has_q1;
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        float x[PA_KL];
        if (my_live) {
            const float4* src = reinterpret_cast<const float4*>(my_q + (size_t) my_h * HD + dim0 + kk * 16 + PA_KOFF(half));
#pragma unroll
            for (int j = 0; j < PA_KL / 4; ++j) {
                const float4 a = src[j];
                x[4 * j] = a.x; x[4 * j + 1] = a.y; x[4 * j + 2] = a.z; x[4 * j + 3] = a.w;
            }
        } else {
#pragma unroll
            for (int i = 0; i < PA_KL; ++i) x[i] = 0.0f;
        }
#pragma unroll
        for (int i = 0; i < PA_KL; ++i) {
            const float v = x[i] * my_qup;
            const _Float16 hi = (_Float16) v;
            qh[kk][i] = hi;
            ql[kk][i] = (_Float16) (v - (float) hi);
        }
    }

    wf8 acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    // Dense-causal fast path: when both queries attend to contiguous [0..n-1] (e.g. 4K / early chunks), zero ids loads!
    const bool dense_causal = (n0 > 0) && (!has_q1 || n1 > 0) &&
                              (__ldg(ids0) == 0 && __ldg(ids0 + n0 - 1) == n0 - 1) &&
                              (!has_q1 || (__ldg(ids1) == 0 && __ldg(ids1 + n1 - 1) == n1 - 1));
    int p0 = 0, p1 = 0, u_head = 0, u_tail = 0;
    const int n_max_dense = has_q1 ? max(n0, n1) : n0;

    auto merge_slot = [&](int sl) {
        if (dense_causal) {
            if (warp == 0) {
                const int ulen = p0 < n_max_dense ? min(WCH, n_max_dense - p0) : 0;
                if (lane < ulen) S.ucell[sl][lane] = p0 + lane;
                if (lane == 0) {
                    S.ulen[sl] = ulen;
                    const int r0 = n0 - p0;
                    const int r1 = has_q1 ? (n1 - p0) : 0;
                    S.um0[sl] = r0 >= WCH ? 0xffffffffu : (r0 > 0 ? ((1u << r0) - 1u) : 0u);
                    S.um1[sl] = r1 >= WCH ? 0xffffffffu : (r1 > 0 ? ((1u << r1) - 1u) : 0u);
                }
            }
            p0 += WCH;
        } else {
            if (warp == 0) {
                if (u_tail - u_head < WCH && (p0 < n0 || p1 < n1)) {
                    const int rem = u_tail - u_head;
                    if (rem > 0) {
                        const int32_t vc = lane < rem ? S.ubuf[u_head + lane] : 0;
                        const uint8_t vf = lane < rem ? S.uflg[u_head + lane] : 0;
                        __syncwarp();
                        if (lane < rem) { S.ubuf[lane] = vc; S.uflg[lane] = vf; }
                    }
                    u_head = 0;
                    u_tail = rem;
                    const int32_t a = (p0 + lane < n0) ? __ldg(ids0 + p0 + lane) : 0x7fffffff;
                    const int32_t b = (has_q1 && p1 + lane < n1) ? __ldg(ids1 + p1 + lane) : 0x7fffffff;
                    S.sA[lane] = a;
                    S.sB[lane] = b;
                    __syncwarp();
                    const int32_t cut = min(S.sA[WCH - 1], S.sB[WCH - 1]);
                    const bool a_in = (a < 0x7fffffff) && (a <= cut);
                    const bool b_in = (b < 0x7fffffff) && (b <= cut);
                    const int na = __popc(__ballot_sync(0xffffffffu, a_in));
                    const int nb = __popc(__ballot_sync(0xffffffffu, b_in));
                    int lo_b = 0;
                    if (S.sB[lo_b + 16] <= a) lo_b += 16;
                    if (S.sB[lo_b + 8]  <= a) lo_b += 8;
                    if (S.sB[lo_b + 4]  <= a) lo_b += 4;
                    if (S.sB[lo_b + 2]  <= a) lo_b += 2;
                    if (S.sB[lo_b + 1]  <= a) lo_b += 1;
                    const bool a_in_b = a_in && (S.sB[lo_b] == a);
                    int lo_a = 0;
                    if (S.sA[lo_a + 16] <= b) lo_a += 16;
                    if (S.sA[lo_a + 8]  <= b) lo_a += 8;
                    if (S.sA[lo_a + 4]  <= b) lo_a += 4;
                    if (S.sA[lo_a + 2]  <= b) lo_a += 2;
                    if (S.sA[lo_a + 1]  <= b) lo_a += 1;
                    const bool b_only = b_in && (S.sA[lo_a] != b);
                    const uint32_t bo_mask = __ballot_sync(0xffffffffu, b_only);
                    const int nb_only = __popc(bo_mask);
                    const int bo_rank = __popc(bo_mask & ((1u << lane) - 1u));
                    if (a_in) {
                        S.ubuf[u_tail + lane] = a;
                        S.uflg[u_tail + lane] = (uint8_t) (a_in_b ? 3 : 1);
                    }
                    if (b_only) {
                        S.ubuf[u_tail + na + bo_rank] = b;
                        S.uflg[u_tail + na + bo_rank] = 2;
                    }
                    u_tail += na + nb_only;
                    p0 += na;
                    p1 += nb;
                    __syncwarp();
                }
                const int ulen = min(WCH, u_tail - u_head);
                const uint8_t f = lane < ulen ? S.uflg[u_head + lane] : 0;
                if (lane < ulen) S.ucell[sl][lane] = S.ubuf[u_head + lane];
                const uint32_t m0 = __ballot_sync(0xffffffffu, (f & 1) != 0);
                const uint32_t m1 = __ballot_sync(0xffffffffu, (f & 2) != 0);
                if (lane == 0) {
                    S.ulen[sl] = ulen;
                    S.um0[sl] = m0;
                    S.um1[sl] = m1;
                }
                u_head += ulen;
            }
        }
    };

    struct Q2Chunk {
        long long row;
        uint4 v[4];
        float vsc, ksc[2];
        uint32_t kx[2][4][PA_KL / 4];
    };
    const bool ps_pow2 = (page_size > 0) && ((page_size & (page_size - 1)) == 0);
    const int ps_shift = ps_pow2 ? (__ffs(page_size) - 1) : 0;
    const int ps_mask = page_size - 1;
    auto fetch_slot = [&](int sl, int ulen, Q2Chunk& d) {
        long long row = -1;
        if (lane < ulen) {
            const int cell = S.ucell[sl][lane];
            const int pg_idx = ps_pow2 ? (cell >> ps_shift) : (cell / page_size);
            const int pg_off = ps_pow2 ? (cell & ps_mask)   : (cell % page_size);
            const long long page = (long long) __ldg(p.page_table + pg_idx);
            if (page >= 0) row = (page * n_kv_heads + kvh) * page_size + pg_off;
        }
        d.row = row;
        d.v[0] = d.v[1] = d.v[2] = d.v[3] = make_uint4(0, 0, 0, 0);
        d.vsc = 0.0f;
        if (row >= 0) {
            const uint4* src = reinterpret_cast<const uint4*>(p.v_q + row * HD + dim0);
            d.v[0] = __ldg(src); d.v[1] = __ldg(src + 1); d.v[2] = __ldg(src + 2); d.v[3] = __ldg(src + 3);
            d.vsc = __half2float(__ushort_as_half(__ldg(p.v_scale + row * (HD / KV_Q8_GROUP) + warp)));
        }
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const long long rr = __shfl(row, nt * 16 + col);
            d.ksc[nt] = 0.0f;
            if (rr >= 0) d.ksc[nt] = __half2float(__ushort_as_half(__ldg(p.k_scale + rr * (HD / KV_Q8_GROUP) + warp)));
            const uint4* kbase = rr >= 0 ? reinterpret_cast<const uint4*>(p.k_q + rr * HD + dim0 + half * 16) : nullptr;
            const uint4 v0 = kbase ? __ldg(kbase + 0) : make_uint4(0, 0, 0, 0);
            const uint4 v1 = kbase ? __ldg(kbase + 2) : make_uint4(0, 0, 0, 0);
            const uint32_t s0x = __shfl_xor(half == 0 ? v0.z : v0.x, 16);
            const uint32_t s0y = __shfl_xor(half == 0 ? v0.w : v0.y, 16);
            const uint32_t s1x = __shfl_xor(half == 0 ? v1.z : v1.x, 16);
            const uint32_t s1y = __shfl_xor(half == 0 ? v1.w : v1.y, 16);
            d.kx[nt][0][0] = half == 0 ? v0.x : s0x; d.kx[nt][0][1] = half == 0 ? v0.y : s0y;
            d.kx[nt][1][0] = half == 0 ? s0x : v0.z; d.kx[nt][1][1] = half == 0 ? s0y : v0.w;
            d.kx[nt][2][0] = half == 0 ? v1.x : s1x; d.kx[nt][2][1] = half == 0 ? v1.y : s1y;
            d.kx[nt][3][0] = half == 0 ? s1x : v1.z; d.kx[nt][3][1] = half == 0 ? s1y : v1.w;
        }
    };

    int slot = 0;
    merge_slot(0);
    pa_lds_barrier();
    int cur_ulen = S.ulen[0];

    while (cur_ulen > 0) {
        {
            Q2Chunk cur;
            fetch_slot(slot, cur_ulen, cur);
            {
                uint2* dst = reinterpret_cast<uint2*>(&S.v[warp][lane][0]);
                dst[0] = make_uint2(cur.v[0].x, cur.v[0].y); dst[1] = make_uint2(cur.v[0].z, cur.v[0].w);
                dst[2] = make_uint2(cur.v[1].x, cur.v[1].y); dst[3] = make_uint2(cur.v[1].z, cur.v[1].w);
                dst[4] = make_uint2(cur.v[2].x, cur.v[2].y); dst[5] = make_uint2(cur.v[2].z, cur.v[2].w);
                dst[6] = make_uint2(cur.v[3].x, cur.v[3].y); dst[7] = make_uint2(cur.v[3].z, cur.v[3].w);
                S.vs[warp][lane] = cur.vsc;
                if (warp == 0) S.valid[lane] = cur.row >= 0;
            }
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                wf8 s = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const wh8 b = i8_to_h(cur.kx[nt][kk]);
                    s = wmma_f16(qh[kk], b, s);
                    if constexpr (SPLIT) s = wmma_f16(ql[kk], b, s);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) S.part[warp][PA_ROW(i, half)][nt * 16 + col] = s[i] * cur.ksc[nt];
            }
        }
        const int next = slot ^ 1;
        merge_slot(next);
        pa_lds_barrier();
        const int next_ulen = S.ulen[next];

        // Online softmax across ALL 16 rows (rows 0..7 = qi0, rows 8..15 = qi1), 8 threads/row
        {
            const int r = t >> 3, sub = t & 7;
            const bool is_q1 = r >= 8;
            const uint32_t um = is_q1 ? S.um1[slot] : S.um0[slot];
            const float qdn = is_q1 ? qdown1 : qdown0;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                const bool ok = S.valid[c] && (((um >> c) & 1u) != 0u);
                x[j] = ok ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c]) * qdn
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

        {
            float vmax = S.vs[warp][lane];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
            const float vup = vmax > 0.0f ? 16384.0f / vmax : 0.0f, vdown = vmax * (1.0f / 16384.0f);
            wf8 tmp[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) tmp[j] = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int cb = ks * 16 + PA_KOFF(half);
                wh8 ah, al;
#pragma unroll
                for (int i = 0; i < PA_KL; ++i) {
                    const float pv = S.p[col][cb + i] * (S.vs[warp][cb + i] * vup);
                    const _Float16 hi = (_Float16) pv;
                    ah[i] = hi;
                    al[i] = (_Float16) (pv - (float) hi);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int d = j * 16 + col;
                    wh8 b;
#pragma unroll
                    for (int i = 0; i < PA_KL; ++i) b[i] = (_Float16) (int) (int8_t) S.v[warp][cb + i][d];
                    tmp[j] = wmma_f16(ah, b, tmp[j]);
                    if constexpr (SPLIT) tmp[j] = wmma_f16(al, b, tmp[j]);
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
        slot = next;
        cur_ulen = next_ulen;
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
            if (row >= 8 && !has_q1) continue;
            const int qi = row < 8 ? qi0 : qi1;
            const int hl = row & 7;
            if constexpr (GATE) {
                const int h = kvh * G + hl, d = dim0 + j * 16 + col;
                const float a = acc[j][i] * inv[i];
                o16[(size_t) qi * ld16 + (size_t) h * HD + d] =
                    __half_as_ushort(__float2half_rn(a * (1.0f / (1.0f + expf(-qf[(size_t) qi * n_head * 2 * HD + (size_t) h * 2 * HD + HD + d])))));
            } else {
                attn[(size_t) qi * n_head * HD + (size_t) (kvh * G + hl) * HD + dim0 + j * 16 + col] = acc[j][i] * inv[i];
            }
        }
#else
    (void) q; (void) p; (void) ids; (void) steps; (void) n_q; (void) n_kv_heads; (void) page_size;
    (void) scale_log2; (void) attn; (void) cap; (void) qf; (void) o16; (void) ld16;
    __builtin_trap();
#endif
}


