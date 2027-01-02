// dense_tc: dense_i8_tc_r97_multi_kernel.cuh - the multi-tile WMMA kernel

#pragma once

template <int GTYPE, int MTILE>
__global__ void __launch_bounds__(128) dense_i8_wmma_multi_same_r97_kernel(
    MultiSegParamR97 p, const Q81Block* __restrict__ xq, int n_in, int T) {
#if R97_DENSE_HAS_WMMA
    constexpr int kRows = MTILE * 16;
    __shared__ union {
        struct {
            __align__(8) int8_t s_xq[kRows][kActPad];
            float s_xd[kRows][8];
            float s_xs[kRows][8];
        } x;
        float s_red[4][kRows][16];
    } u;

    const int bx = (int) blockIdx.x;
    int s = 0;
    int blk_base = 0;
    if (bx >= p.blk_end[0]) {
        s = 1; blk_base = p.blk_end[0];
        if (p.n_segs > 2 && bx >= p.blk_end[1]) { s = 2; blk_base = p.blk_end[1]; }
    }
    const uint8_t* weights = p.w[s];
    float* out = p.out[s];
    const int n_out = p.n_out[s];
    const int row0 = (bx - blk_base) * 16;

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int r_my = row0 + l16;
    const bool r_ok = (r_my < n_out);

    const int nb32    = n_in >> 5;
    const int nchunks = (nb32 + 7) >> 3;

    for (int i = tid; i < kRows * 32; i += 128) {
        const int tk = i >> 5;
        if (tk >= T) *reinterpret_cast<uint2*>(&u.x.s_xq[tk][(i & 31) * 8]) = make_uint2(0u, 0u);
    }
    for (int i = tid; i < kRows * 8; i += 128) {
        const int tk = i >> 3;
        if (tk >= T) { u.x.s_xd[tk][i & 7] = 0.0f; u.x.s_xs[tk][i & 7] = 0.0f; }
    }

    const size_t rbytes = row_bytes_of<GTYPE>(n_in);
    const uint8_t* w_my = r_ok ? (weights + (size_t) r_my * rbytes) : nullptr;

    float acc[MTILE][8];
#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt)
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[mt][k] = 0.0f;

    for (int ch = 0; ch < nchunks; ++ch) {
        const int kb0 = ch << 3;
        const int nb_here = min(8, nb32 - kb0);
        for (int idx = tid; idx < T * 8; idx += 128) {
            const int tk = idx >> 3;
            const int b  = idx & 7;
            if (b < nb_here) {
                const Q81Block& xb = xq[(size_t) tk * nb32 + (size_t) (kb0 + b)];
                const float2 ds = __half22float2(xb.ds);
                u.x.s_xd[tk][b] = ds.x;
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                const uint32_t q0 = s32[0], q1 = s32[1], q2 = s32[2], q3 = s32[3];
                const uint32_t q4 = s32[4], q5 = s32[5], q6 = s32[6], q7 = s32[7];
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                d2[0] = make_uint2(q0, q1); d2[1] = make_uint2(q2, q3);
                d2[2] = make_uint2(q4, q5); d2[3] = make_uint2(q6, q7);
                if constexpr (GTYPE == kTypeQ4_K || GTYPE == kTypeQ5_K) {
                    int qsum = 0;
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q0, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q1, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q2, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q3, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q4, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q5, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q6, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q7, qsum, false);
                    u.x.s_xs[tk][b] = ds.x * (float) qsum;
                } else {
                    u.x.s_xs[tk][b] = ds.y;
                }
            } else {
                u.x.s_xd[tk][b] = 0.0f; u.x.s_xs[tk][b] = 0.0f;
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
                d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();
        ks4_accum_chunk_r97<GTYPE, MTILE>(w_my, r_ok, ch, kb0, nb_here, u.x.s_xq, u.x.s_xd, u.x.s_xs, wave, l16, hi, acc);
        __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt) {
        const int tk = mt * 16 + l16;
        if (tk < T) {
#pragma unroll
            for (int k = 0; k < 8; ++k) u.s_red[wave][tk][hi * 8 + k] = acc[mt][k];
        }
    }
    __syncthreads();
    for (int idx = tid; idx < T * 16; idx += 128) {
        const int tk = idx >> 4;
        const int rr = idx & 15;
        const int r  = row0 + rr;
        if (r < n_out) {
            out[(size_t) tk * n_out + r] =
                (u.s_red[0][tk][rr] + u.s_red[1][tk][rr]) + (u.s_red[2][tk][rr] + u.s_red[3][tk][rr]);
        }
    }
#else
    (void) p; (void) xq; (void) n_in; (void) T;
#endif
}

template <int MTILE>
__global__ void __launch_bounds__(128) dense_i8_wmma_multi_r97_kernel(
    MultiSegParamR97 p, const Q81Block* __restrict__ xq, int n_in, int T) {
#if R97_DENSE_HAS_WMMA
    constexpr int kRows = MTILE * 16;
    __shared__ union {
        struct {
            __align__(8) int8_t s_xq[kRows][kActPad];
            float s_xd[kRows][8];
            float s_xs[kRows][8];
        } x;
        float s_red[4][kRows][16];
    } u;

    const int bx = (int) blockIdx.x;
    int s = 0;
    int blk_base = 0;
    if (bx >= p.blk_end[0]) {
        s = 1; blk_base = p.blk_end[0];
        if (p.n_segs > 2 && bx >= p.blk_end[1]) { s = 2; blk_base = p.blk_end[1]; }
    }
    const int gtype = p.type[s];
    const uint8_t* weights = p.w[s];
    float* out = p.out[s];
    const int n_out = p.n_out[s];
    const int row0 = (bx - blk_base) * 16;

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int r_my = row0 + l16;
    const bool r_ok = (r_my < n_out);

    const int nb32    = n_in >> 5;
    const int nchunks = (nb32 + 7) >> 3;
    const bool need_qsum = (gtype == kTypeQ4_K || gtype == kTypeQ5_K);

    for (int i = tid; i < kRows * 32; i += 128) {
        const int tk = i >> 5;
        if (tk >= T) *reinterpret_cast<uint2*>(&u.x.s_xq[tk][(i & 31) * 8]) = make_uint2(0u, 0u);
    }
    for (int i = tid; i < kRows * 8; i += 128) {
        const int tk = i >> 3;
        if (tk >= T) { u.x.s_xd[tk][i & 7] = 0.0f; u.x.s_xs[tk][i & 7] = 0.0f; }
    }

    size_t rbytes = 0;
    if (gtype == kTypeQ8_0)       rbytes = row_bytes_of<kTypeQ8_0>(n_in);
    else if (gtype == kTypeQ4_K)  rbytes = row_bytes_of<kTypeQ4_K>(n_in);
    else if (gtype == kTypeQ5_K)  rbytes = row_bytes_of<kTypeQ5_K>(n_in);
    else if (gtype == kTypeQ6_K)  rbytes = row_bytes_of<kTypeQ6_K>(n_in);
    else                          rbytes = row_bytes_of<kTypeIQ4_XS>(n_in);
    const uint8_t* w_my = r_ok ? (weights + (size_t) r_my * rbytes) : nullptr;

    float acc[MTILE][8];
#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt)
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[mt][k] = 0.0f;

    auto run_loop = [&](auto gtype_tag) {
        constexpr int GT = decltype(gtype_tag)::value;
        for (int ch = 0; ch < nchunks; ++ch) {
            const int kb0 = ch << 3;
            const int nb_here = min(8, nb32 - kb0);
            for (int idx = tid; idx < T * 8; idx += 128) {
                const int tk = idx >> 3;
                const int b  = idx & 7;
                if (b < nb_here) {
                    const Q81Block& xb = xq[(size_t) tk * nb32 + (size_t) (kb0 + b)];
                    const float2 ds = __half22float2(xb.ds);
                    u.x.s_xd[tk][b] = ds.x;
                    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                    const uint32_t q0 = s32[0], q1 = s32[1], q2 = s32[2], q3 = s32[3];
                    const uint32_t q4 = s32[4], q5 = s32[5], q6 = s32[6], q7 = s32[7];
                    uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                    d2[0] = make_uint2(q0, q1); d2[1] = make_uint2(q2, q3);
                    d2[2] = make_uint2(q4, q5); d2[3] = make_uint2(q6, q7);
                    if constexpr (GT == kTypeQ4_K || GT == kTypeQ5_K) {
                        int qsum = 0;
                        qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q0, qsum, false);
                        qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q1, qsum, false);
                        qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q2, qsum, false);
                        qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q3, qsum, false);
                        qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q4, qsum, false);
                        qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q5, qsum, false);
                        qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q6, qsum, false);
                        qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q7, qsum, false);
                        u.x.s_xs[tk][b] = ds.x * (float) qsum;
                    } else {
                        u.x.s_xs[tk][b] = ds.y;
                    }
                } else {
                    u.x.s_xd[tk][b] = 0.0f; u.x.s_xs[tk][b] = 0.0f;
                    uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                    d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
                    d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
                }
            }
            __syncthreads();
            ks4_accum_chunk_r97<GT, MTILE>(w_my, r_ok, ch, kb0, nb_here, u.x.s_xq, u.x.s_xd, u.x.s_xs, wave, l16, hi, acc);
            __syncthreads();
        }
    };
    (void) need_qsum;
    if (gtype == kTypeQ8_0)       run_loop(std::integral_constant<int, kTypeQ8_0>{});
    else if (gtype == kTypeQ4_K)  run_loop(std::integral_constant<int, kTypeQ4_K>{});
    else if (gtype == kTypeQ5_K)  run_loop(std::integral_constant<int, kTypeQ5_K>{});
    else if (gtype == kTypeQ6_K)  run_loop(std::integral_constant<int, kTypeQ6_K>{});
    else                          run_loop(std::integral_constant<int, kTypeIQ4_XS>{});

#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt) {
        const int tk = mt * 16 + l16;
        if (tk < T) {
#pragma unroll
            for (int k = 0; k < 8; ++k) u.s_red[wave][tk][hi * 8 + k] = acc[mt][k];
        }
    }
    __syncthreads();
    for (int idx = tid; idx < T * 16; idx += 128) {
        const int tk = idx >> 4;
        const int rr = idx & 15;
        if (row0 + rr < n_out) {
            out[(size_t) tk * (size_t) n_out + row0 + rr] =
                (u.s_red[0][tk][rr] + u.s_red[1][tk][rr]) + (u.s_red[2][tk][rr] + u.s_red[3][tk][rr]);
        }
    }
#else
    (void) p; (void) xq; (void) n_in; (void) T;
#endif
}

// Addition 2 Milestone 5: 256-thread (8-wave = 2 wave-groups of 4 waves) INT8 WMMA kernel for out-proj (n_out <= 2048)!
// Doubles occupancy on all 40 GDN/QSA out-proj layers (8 -> 16 waves/CU) with ZERO split_k reduce kernel launch!
template <int GTYPE, int MTILE>
__global__ void __launch_bounds__(256) dense_i8_wmma_ks8_r97_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    float* __restrict__ out, int n_in, int n_out, int T) {
#if R97_DENSE_HAS_WMMA
    constexpr int kRows = MTILE * 16;
    __shared__ union {
        struct {
            __align__(8) int8_t s_xq[2][kRows][kActPad];
            float s_xd[2][kRows][8];
            float s_xs[2][kRows][8];
        } x;
        float s_red[4][kRows][16];
    } u;

    const int tid  = (int) threadIdx.x;  // 0..255
    const int wave = tid >> 5;           // 0..7
    const int wg   = wave >> 2;          // 0 or 1 (2 chunk-groups in parallel!)
    const int lw   = wave & 3;           // 0..3
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    const int row0 = (int) blockIdx.x * 16;
    const int r_my = row0 + l16;
    const bool r_ok = (r_my < n_out);

    const int nb32    = n_in >> 5;
    const int nchunks = (nb32 + 7) >> 3;

    for (int i = tid; i < 2 * kRows * 32; i += 256) {
        const int tmp = i >> 5;
        const int g = tmp / kRows;
        const int tk = tmp - g * kRows;
        if (tk >= T) *reinterpret_cast<uint2*>(&u.x.s_xq[g][tk][(i & 31) * 8]) = make_uint2(0u, 0u);
    }
    for (int i = tid; i < 2 * kRows * 8; i += 256) {
        const int tmp = i >> 3;
        const int g = tmp / kRows;
        const int tk = tmp - g * kRows;
        if (tk >= T) { u.x.s_xd[g][tk][i & 7] = 0.0f; u.x.s_xs[g][tk][i & 7] = 0.0f; }
    }

    const size_t rbytes = row_bytes_of<GTYPE>(n_in);
    const uint8_t* w_my = r_ok ? (weights + (size_t) r_my * rbytes) : nullptr;

    float acc[MTILE][8];
#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt)
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[mt][k] = 0.0f;

    for (int ch0 = 0; ch0 < nchunks; ch0 += 2) {
        // Wave-group wg loads chunk ch0 + wg (128 threads per chunk!)
        const int ch_my = ch0 + wg;
        const int kb0_my = ch_my << 3;
        const int nb_my = (ch_my < nchunks) ? min(8, nb32 - kb0_my) : 0;
        const int ltid = tid & 127;
        for (int idx = ltid; idx < T * 8; idx += 128) {
            const int tk = idx >> 3;
            const int b  = idx & 7;
            if (b < nb_my) {
                const Q81Block& xb = xq[(size_t) tk * nb32 + (size_t) (kb0_my + b)];
                const float2 ds = __half22float2(xb.ds);
                u.x.s_xd[wg][tk][b] = ds.x;
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                const uint32_t q0 = s32[0], q1 = s32[1], q2 = s32[2], q3 = s32[3];
                const uint32_t q4 = s32[4], q5 = s32[5], q6 = s32[6], q7 = s32[7];
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[wg][tk][b * 32]);
                d2[0] = make_uint2(q0, q1); d2[1] = make_uint2(q2, q3);
                d2[2] = make_uint2(q4, q5); d2[3] = make_uint2(q6, q7);
                if constexpr (GTYPE == kTypeQ4_K || GTYPE == kTypeQ5_K) {
                    int qsum = 0;
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q0, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q1, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q2, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q3, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q4, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q5, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q6, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q7, qsum, false);
                    u.x.s_xs[wg][tk][b] = ds.x * (float) qsum;
                } else {
                    u.x.s_xs[wg][tk][b] = ds.y;
                }
            } else {
                u.x.s_xd[wg][tk][b] = 0.0f; u.x.s_xs[wg][tk][b] = 0.0f;
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[wg][tk][b * 32]);
                d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
                d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();
        if (ch_my < nchunks) {
            ks4_accum_chunk_r97<GTYPE, MTILE>(w_my, r_ok, ch_my, kb0_my, nb_my, u.x.s_xq[wg], u.x.s_xd[wg], u.x.s_xs[wg], lw, l16, hi, acc);
        }
        __syncthreads();
    }

    // 2-step 8-wave -> 4-slot LDS reduction (keeps u.s_red tiny!)
    if (wg == 0) {
#pragma unroll
        for (int mt = 0; mt < MTILE; ++mt) {
            const int tk = mt * 16 + l16;
            if (tk < T) {
#pragma unroll
                for (int k = 0; k < 8; ++k) u.s_red[lw][tk][hi * 8 + k] = acc[mt][k];
            }
        }
    }
    __syncthreads();
    if (wg == 1) {
#pragma unroll
        for (int mt = 0; mt < MTILE; ++mt) {
            const int tk = mt * 16 + l16;
            if (tk < T) {
#pragma unroll
                for (int k = 0; k < 8; ++k) u.s_red[lw][tk][hi * 8 + k] += acc[mt][k];
            }
        }
    }
    __syncthreads();
    for (int idx = tid; idx < T * 16; idx += 256) {
        const int tk = idx >> 4;
        const int rr = idx & 15;
        if (row0 + rr < n_out) {
            out[(size_t) tk * (size_t) n_out + row0 + rr] =
                (u.s_red[0][tk][rr] + u.s_red[1][tk][rr]) + (u.s_red[2][tk][rr] + u.s_red[3][tk][rr]);
        }
    }
#else
    (void) weights; (void) xq; (void) out; (void) n_in; (void) n_out; (void) T;
#endif
}

