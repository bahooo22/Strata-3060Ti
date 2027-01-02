// dense_tc: dense_i8_tc_r97_ks4_kernel.cuh - the 4-wave ks4 WMMA kernel (T = 1..16)

#pragma once

template <int GTYPE>
__global__ void __launch_bounds__(128) dense_i8_wmma_ks4_r97_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    float* __restrict__ out, int n_in, int n_out, int T, int split_k) {
#if R97_DENSE_HAS_WMMA
    __shared__ union {
        struct {
            __align__(8) int8_t s_xq[16][kActPad];
            float s_xd[16][8];
            float s_xs[16][8];
        } x;
        float s_red[4][16][16];
    } u;

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    const int row0 = (int) blockIdx.x * 16;
    const int ks   = (int) blockIdx.y;
    const int r_my = row0 + l16;
    const bool r_ok = (r_my < n_out);

    const int nb32    = n_in >> 5;
    const int nchunks = (nb32 + 7) >> 3;
    const int c_per   = (nchunks + split_k - 1) / split_k;
    const int c0      = ks * c_per;
    const int c1      = min(nchunks, c0 + c_per);

    // Zero inactive token slots once
    for (int i = tid; i < 16 * 32; i += 128) {
        const int tk = i >> 5;
        if (tk >= T) *reinterpret_cast<uint2*>(&u.x.s_xq[tk][(i & 31) * 8]) = make_uint2(0u, 0u);
    }
    {
        const int tk = tid >> 3;
        const int b  = tid & 7;
        if (tk >= T) {
            u.x.s_xd[tk][b] = 0.0f;
            u.x.s_xs[tk][b] = 0.0f;
        }
    }

    const size_t rbytes = row_bytes_of<GTYPE>(n_in);
    const uint8_t* w_my = r_ok ? (weights + (size_t) r_my * rbytes) : nullptr;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int ch = c0; ch < c1; ++ch) {
        const int kb0 = ch << 3;
        const int nb_here = min(8, nb32 - kb0);

        {
            const int tk = tid >> 3;
            const int b  = tid & 7;
            if (tk < T) {
                if (b < nb_here) {
                    const Q81Block& xb = xq[(size_t) tk * nb32 + (size_t) (kb0 + b)];
                    const float2 ds = __half22float2(xb.ds);
                    u.x.s_xd[tk][b] = ds.x;
                    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                    const uint32_t q0 = s32[0], q1 = s32[1], q2 = s32[2], q3 = s32[3];
                    const uint32_t q4 = s32[4], q5 = s32[5], q6 = s32[6], q7 = s32[7];
                    uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                    d2[0] = make_uint2(q0, q1);
                    d2[1] = make_uint2(q2, q3);
                    d2[2] = make_uint2(q4, q5);
                    d2[3] = make_uint2(q6, q7);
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
                    u.x.s_xd[tk][b] = 0.0f;
                    u.x.s_xs[tk][b] = 0.0f;
                    uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                    d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
                    d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
                }
            }
        }
        __syncthreads();

        if constexpr (GTYPE == kTypeQ8_0) {
#pragma unroll
            for (int bi = 0; bi < 2; ++bi) {
                const int b = wave * 2 + bi;
                if (b < nb_here) {
                    const uint8_t* blk = r_ok ? (w_my + (size_t) (kb0 + b) * 34u) : nullptr;
                    const float dw_my = r_ok ? ld_fp16_b2(blk) : 0.0f;
                    const uint2 a0 = r_ok ? ld64_u(blk + 2 + hi * 8) : make_uint2(0u, 0u);
                    const uint2 a1 = r_ok ? ld64_u(blk + 18 + hi * 8) : make_uint2(0u, 0u);
                    const int2 bv0 = *reinterpret_cast<const int2*>(&u.x.s_xq[l16][b * 32 + hi * 8]);
                    const int2 bv1 = *reinterpret_cast<const int2*>(&u.x.s_xq[l16][b * 32 + 16 + hi * 8]);
                    i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                    dot = wmma_s8(i8x8_t{(int) a0.x, (int) a0.y}, i8x8_t{bv0.x, bv0.y}, dot);
                    dot = wmma_s8(i8x8_t{(int) a1.x, (int) a1.y}, i8x8_t{bv1.x, bv1.y}, dot);
                    const float dx = u.x.s_xd[l16][b];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float dw = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
                        acc[k] = fmaf(dw * dx, (float) dot[k], acc[k]);
                    }
                }
            }
        } else if constexpr (GTYPE == kTypeQ4_K) {
            const uint8_t* blk = r_ok ? (w_my + (size_t) ch * 144u) : nullptr;
            const half2 dm = r_ok ? *reinterpret_cast<const half2*>(blk) : __floats2half2_rn(0.0f, 0.0f);
            const float d_all = __low2float(dm), m_all = __high2float(dm);
            const uint8_t* sc_p = blk + 4;
            const uint8_t* qs_p = blk + 16;
            const int j = wave;
            const uint2 r0 = r_ok ? ld64_u(qs_p + 32 * j + hi * 8) : make_uint2(0u, 0u);
            const uint2 r1 = r_ok ? ld64_u(qs_p + 32 * j + 16 + hi * 8) : make_uint2(0u, 0u);
#pragma unroll
            for (int hn = 0; hn < 2; ++hn) {
                const int b = 2 * j + hn;
                float sc = 0.0f, mn = 0.0f;
                if (r_ok) decode_k4_scale_min(sc_p, b, sc, mn);
                const float ds_my = d_all * sc, ms_my = m_all * mn;
                const uint32_t a00 = (hn == 0) ? (r0.x & 0x0F0F0F0Fu) : ((r0.x >> 4) & 0x0F0F0F0Fu);
                const uint32_t a01 = (hn == 0) ? (r0.y & 0x0F0F0F0Fu) : ((r0.y >> 4) & 0x0F0F0F0Fu);
                const uint32_t a10 = (hn == 0) ? (r1.x & 0x0F0F0F0Fu) : ((r1.x >> 4) & 0x0F0F0F0Fu);
                const uint32_t a11 = (hn == 0) ? (r1.y & 0x0F0F0F0Fu) : ((r1.y >> 4) & 0x0F0F0F0Fu);
                const int2 bv0 = *reinterpret_cast<const int2*>(&u.x.s_xq[l16][b * 32 + hi * 8]);
                const int2 bv1 = *reinterpret_cast<const int2*>(&u.x.s_xq[l16][b * 32 + 16 + hi * 8]);
                i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = wmma_s8(i8x8_t{(int) a00, (int) a01}, i8x8_t{bv0.x, bv0.y}, dot);
                dot = wmma_s8(i8x8_t{(int) a10, (int) a11}, i8x8_t{bv1.x, bv1.y}, dot);
                const float dx = u.x.s_xd[l16][b], sx = u.x.s_xs[l16][b];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float ds = __shfl_sync(0xFFFFFFFFu, ds_my, hi * 8 + k);
                    const float ms = __shfl_sync(0xFFFFFFFFu, ms_my, hi * 8 + k);
                    acc[k] = fmaf(ds * dx, (float) dot[k], fmaf(-ms, sx, acc[k]));
                }
            }
        } else if constexpr (GTYPE == kTypeQ5_K) {
            const uint8_t* blk = r_ok ? (w_my + (size_t) ch * 176u) : nullptr;
            const half2 dm = r_ok ? *reinterpret_cast<const half2*>(blk) : __floats2half2_rn(0.0f, 0.0f);
            const float d_all = __low2float(dm), m_all = __high2float(dm);
            const uint8_t* sc_p = blk + 4;
            const uint2 qh0 = r_ok ? ld64_u(blk + 16 + hi * 8) : make_uint2(0u, 0u);
            const uint2 qh1 = r_ok ? ld64_u(blk + 32 + hi * 8) : make_uint2(0u, 0u);
            const uint8_t* qs_p = blk + 48;
            const int j = wave;
            const uint2 r0 = r_ok ? ld64_u(qs_p + 32 * j + hi * 8) : make_uint2(0u, 0u);
            const uint2 r1 = r_ok ? ld64_u(qs_p + 32 * j + 16 + hi * 8) : make_uint2(0u, 0u);
#pragma unroll
            for (int hn = 0; hn < 2; ++hn) {
                const int b = 2 * j + hn;
                float sc = 0.0f, mn = 0.0f;
                if (r_ok) decode_k4_scale_min(sc_p, b, sc, mn);
                const float ds_my = d_all * sc, ms_my = m_all * mn;
                const uint32_t a00 = ((hn == 0) ? (r0.x & 0x0F0F0F0Fu) : ((r0.x >> 4) & 0x0F0F0F0Fu)) | (((qh0.x >> b) & 0x01010101u) << 4);
                const uint32_t a01 = ((hn == 0) ? (r0.y & 0x0F0F0F0Fu) : ((r0.y >> 4) & 0x0F0F0F0Fu)) | (((qh0.y >> b) & 0x01010101u) << 4);
                const uint32_t a10 = ((hn == 0) ? (r1.x & 0x0F0F0F0Fu) : ((r1.x >> 4) & 0x0F0F0F0Fu)) | (((qh1.x >> b) & 0x01010101u) << 4);
                const uint32_t a11 = ((hn == 0) ? (r1.y & 0x0F0F0F0Fu) : ((r1.y >> 4) & 0x0F0F0F0Fu)) | (((qh1.y >> b) & 0x01010101u) << 4);
                const int2 bv0 = *reinterpret_cast<const int2*>(&u.x.s_xq[l16][b * 32 + hi * 8]);
                const int2 bv1 = *reinterpret_cast<const int2*>(&u.x.s_xq[l16][b * 32 + 16 + hi * 8]);
                i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = wmma_s8(i8x8_t{(int) a00, (int) a01}, i8x8_t{bv0.x, bv0.y}, dot);
                dot = wmma_s8(i8x8_t{(int) a10, (int) a11}, i8x8_t{bv1.x, bv1.y}, dot);
                const float dx = u.x.s_xd[l16][b], sx = u.x.s_xs[l16][b];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float ds = __shfl_sync(0xFFFFFFFFu, ds_my, hi * 8 + k);
                    const float ms = __shfl_sync(0xFFFFFFFFu, ms_my, hi * 8 + k);
                    acc[k] = fmaf(ds * dx, (float) dot[k], fmaf(-ms, sx, acc[k]));
                }
            }
        } else if constexpr (GTYPE == kTypeQ6_K) {
            const uint8_t* blk = r_ok ? (w_my + (size_t) ch * 210u) : nullptr;
            const float d_all = r_ok ? ld_fp16_b2(blk + 208) : 0.0f;
            const int8_t* sc_p = reinterpret_cast<const int8_t*>(blk + 192);
            const int n = wave >> 1;
            const int half16 = wave & 1;
            const int l0 = half16 * 16;
            const uint2 qh = r_ok ? ld64_u(blk + 128 + 32 * n + l0 + hi * 8) : make_uint2(0u, 0u);
            const uint2 qa = r_ok ? ld64_u(blk + 64 * n + l0 + hi * 8) : make_uint2(0u, 0u);
            const uint2 qb = r_ok ? ld64_u(blk + 64 * n + 32 + l0 + hi * 8) : make_uint2(0u, 0u);
#pragma unroll
            for (int qid = 0; qid < 4; ++qid) {
                const int sub = 8 * n + 2 * qid + half16;
                const int b32 = sub >> 1;
                const float dw_my = r_ok ? (d_all * (float) sc_p[sub]) : 0.0f;
                const uint32_t s0 = (qid & 1) ? qb.x : qa.x;
                const uint32_t s1 = (qid & 1) ? qb.y : qa.y;
                const uint32_t lo0 = (qid < 2) ? (s0 & 0x0F0F0F0Fu) : ((s0 >> 4) & 0x0F0F0F0Fu);
                const uint32_t lo1 = (qid < 2) ? (s1 & 0x0F0F0F0Fu) : ((s1 >> 4) & 0x0F0F0F0Fu);
                const uint32_t u0 = lo0 | (((qh.x >> (2 * qid)) & 0x03030303u) << 4);
                const uint32_t u1 = lo1 | (((qh.y >> (2 * qid)) & 0x03030303u) << 4);
                const uint32_t a0 = ((u0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
                const uint32_t a1 = ((u1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
                const int2 bv = *reinterpret_cast<const int2*>(&u.x.s_xq[l16][b32 * 32 + half16 * 16 + hi * 8]);
                i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = wmma_s8(i8x8_t{(int) a0, (int) a1}, i8x8_t{bv.x, bv.y}, dot);
                const float dx = u.x.s_xd[l16][b32];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float dw = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
                    acc[k] = fmaf(dw * dx, (float) dot[k], acc[k]);
                }
            }
        } else if constexpr (GTYPE == kTypeIQ4_XS) {
            const uint8_t* blk = r_ok ? (w_my + (size_t) ch * 136u) : nullptr;
            const float d_all = r_ok ? ld_fp16_b2(blk) : 0.0f;
            const uint16_t sh = r_ok ? *reinterpret_cast<const uint16_t*>(blk + 2) : (uint16_t) 0u;
            const uint32_t sl = r_ok ? ld32_u(blk + 4) : 0u;
#pragma unroll
            for (int bi = 0; bi < 2; ++bi) {
                const int b = wave * 2 + bi;
                const int ls = (int) (((sl >> (4 * b)) & 0x0Fu) | (((sh >> (2 * b)) & 3u) << 4)) - 32;
                const float dw_my = r_ok ? (d_all * (float) ls) : 0.0f;
                const uint2 r = r_ok ? ld64_u(blk + 8 + b * 16 + hi * 8) : make_uint2(0u, 0u);
                const uint2 w0 = iq4nl_lut8(r.x);
                const uint2 w1 = iq4nl_lut8(r.y);
                const int2 bv0 = *reinterpret_cast<const int2*>(&u.x.s_xq[l16][b * 32 + hi * 8]);
                const int2 bv1 = *reinterpret_cast<const int2*>(&u.x.s_xq[l16][b * 32 + 16 + hi * 8]);
                i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = wmma_s8(i8x8_t{(int) w0.x, (int) w1.x}, i8x8_t{bv0.x, bv0.y}, dot);
                dot = wmma_s8(i8x8_t{(int) w0.y, (int) w1.y}, i8x8_t{bv1.x, bv1.y}, dot);
                const float dx = u.x.s_xd[l16][b];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float dw = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
                    acc[k] = fmaf(dw * dx, (float) dot[k], acc[k]);
                }
            }
        }
        __syncthreads();
    }

    if (l16 < T) {
#pragma unroll
        for (int k = 0; k < 8; ++k) u.s_red[wave][l16][hi * 8 + k] = acc[k];
    }
    __syncthreads();
    for (int idx = tid; idx < T * 16; idx += 128) {
        const int tk = idx >> 4;
        const int rr = idx & 15;
        if (row0 + rr < n_out) {
            out[((size_t) ks * (size_t) T + (size_t) tk) * (size_t) n_out + row0 + rr] =
                (u.s_red[0][tk][rr] + u.s_red[1][tk][rr]) + (u.s_red[2][tk][rr] + u.s_red[3][tk][rr]);
        }
    }
#else
    (void) weights; (void) xq; (void) out; (void) n_in; (void) n_out; (void) T; (void) split_k;
#endif
}


// ---- Addition 2 Stage 1: Native MTILE=2 (T=17..32 single weight-read!) & Multi-Segment Horizontal Fusion ----
template <int GTYPE, int MTILE>
__device__ __forceinline__ void ks4_accum_chunk_r97(
    const uint8_t* __restrict__ w_my, bool r_ok, int ch, int kb0, int nb_here,
    const int8_t (*s_xq)[kActPad], const float (*s_xd)[8], const float (*s_xs)[8],
    int wave, int l16, int hi, float (&acc)[MTILE][8]) {
#if R97_DENSE_HAS_WMMA
    if constexpr (GTYPE == kTypeQ8_0) {
#pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            const int b = wave * 2 + bi;
            if (b < nb_here) {
                const uint8_t* blk = r_ok ? (w_my + (size_t) (kb0 + b) * 34u) : nullptr;
                const float dw_my = r_ok ? ld_fp16_b2(blk) : 0.0f;
                const uint2 a0 = r_ok ? ld64_u(blk + 2 + hi * 8) : make_uint2(0u, 0u);
                const uint2 a1 = r_ok ? ld64_u(blk + 18 + hi * 8) : make_uint2(0u, 0u);
                float dw_v[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) dw_v[k] = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
#pragma unroll
                for (int mt = 0; mt < MTILE; ++mt) {
                    const int tk = mt * 16 + l16;
                    const int2 bv0 = *reinterpret_cast<const int2*>(&s_xq[tk][b * 32 + hi * 8]);
                    const int2 bv1 = *reinterpret_cast<const int2*>(&s_xq[tk][b * 32 + 16 + hi * 8]);
                    i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                    dot = wmma_s8(i8x8_t{(int) a0.x, (int) a0.y}, i8x8_t{bv0.x, bv0.y}, dot);
                    dot = wmma_s8(i8x8_t{(int) a1.x, (int) a1.y}, i8x8_t{bv1.x, bv1.y}, dot);
                    const float dx = s_xd[tk][b];
#pragma unroll
                    for (int k = 0; k < 8; ++k) acc[mt][k] = fmaf(dw_v[k] * dx, (float) dot[k], acc[mt][k]);
                }
            }
        }
    } else if constexpr (GTYPE == kTypeQ4_K) {
        const uint8_t* blk = r_ok ? (w_my + (size_t) ch * 144u) : nullptr;
        const half2 dm = r_ok ? *reinterpret_cast<const half2*>(blk) : __floats2half2_rn(0.0f, 0.0f);
        const float d_all = __low2float(dm), m_all = __high2float(dm);
        const uint8_t* sc_p = blk + 4;
        const uint8_t* qs_p = blk + 16;
        const int j = wave;
        const uint2 r0 = r_ok ? ld64_u(qs_p + 32 * j + hi * 8) : make_uint2(0u, 0u);
        const uint2 r1 = r_ok ? ld64_u(qs_p + 32 * j + 16 + hi * 8) : make_uint2(0u, 0u);
#pragma unroll
        for (int hn = 0; hn < 2; ++hn) {
            const int b = 2 * j + hn;
            float sc = 0.0f, mn = 0.0f;
            if (r_ok) decode_k4_scale_min(sc_p, b, sc, mn);
            const float ds_my = d_all * sc, ms_my = m_all * mn;
            const uint32_t a00 = (hn == 0) ? (r0.x & 0x0F0F0F0Fu) : ((r0.x >> 4) & 0x0F0F0F0Fu);
            const uint32_t a01 = (hn == 0) ? (r0.y & 0x0F0F0F0Fu) : ((r0.y >> 4) & 0x0F0F0F0Fu);
            const uint32_t a10 = (hn == 0) ? (r1.x & 0x0F0F0F0Fu) : ((r1.x >> 4) & 0x0F0F0F0Fu);
            const uint32_t a11 = (hn == 0) ? (r1.y & 0x0F0F0F0Fu) : ((r1.y >> 4) & 0x0F0F0F0Fu);
            float ds_v[8], ms_v[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                ds_v[k] = __shfl_sync(0xFFFFFFFFu, ds_my, hi * 8 + k);
                ms_v[k] = __shfl_sync(0xFFFFFFFFu, ms_my, hi * 8 + k);
            }
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                const int tk = mt * 16 + l16;
                const int2 bv0 = *reinterpret_cast<const int2*>(&s_xq[tk][b * 32 + hi * 8]);
                const int2 bv1 = *reinterpret_cast<const int2*>(&s_xq[tk][b * 32 + 16 + hi * 8]);
                i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = wmma_s8(i8x8_t{(int) a00, (int) a01}, i8x8_t{bv0.x, bv0.y}, dot);
                dot = wmma_s8(i8x8_t{(int) a10, (int) a11}, i8x8_t{bv1.x, bv1.y}, dot);
                const float dx = s_xd[tk][b], sx = s_xs[tk][b];
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[mt][k] = fmaf(ds_v[k] * dx, (float) dot[k], fmaf(-ms_v[k], sx, acc[mt][k]));
            }
        }
    } else if constexpr (GTYPE == kTypeQ5_K) {
        const uint8_t* blk = r_ok ? (w_my + (size_t) ch * 176u) : nullptr;
        const half2 dm = r_ok ? *reinterpret_cast<const half2*>(blk) : __floats2half2_rn(0.0f, 0.0f);
        const float d_all = __low2float(dm), m_all = __high2float(dm);
        const uint8_t* sc_p = blk + 4;
        const uint2 qh0 = r_ok ? ld64_u(blk + 16 + hi * 8) : make_uint2(0u, 0u);
        const uint2 qh1 = r_ok ? ld64_u(blk + 32 + hi * 8) : make_uint2(0u, 0u);
        const uint8_t* qs_p = blk + 48;
        const int j = wave;
        const uint2 r0 = r_ok ? ld64_u(qs_p + 32 * j + hi * 8) : make_uint2(0u, 0u);
        const uint2 r1 = r_ok ? ld64_u(qs_p + 32 * j + 16 + hi * 8) : make_uint2(0u, 0u);
#pragma unroll
        for (int hn = 0; hn < 2; ++hn) {
            const int b = 2 * j + hn;
            float sc = 0.0f, mn = 0.0f;
            if (r_ok) decode_k4_scale_min(sc_p, b, sc, mn);
            const float ds_my = d_all * sc, ms_my = m_all * mn;
            const uint32_t a00 = ((hn == 0) ? (r0.x & 0x0F0F0F0Fu) : ((r0.x >> 4) & 0x0F0F0F0Fu)) | (((qh0.x >> b) & 0x01010101u) << 4);
            const uint32_t a01 = ((hn == 0) ? (r0.y & 0x0F0F0F0Fu) : ((r0.y >> 4) & 0x0F0F0F0Fu)) | (((qh0.y >> b) & 0x01010101u) << 4);
            const uint32_t a10 = ((hn == 0) ? (r1.x & 0x0F0F0F0Fu) : ((r1.x >> 4) & 0x0F0F0F0Fu)) | (((qh1.x >> b) & 0x01010101u) << 4);
            const uint32_t a11 = ((hn == 0) ? (r1.y & 0x0F0F0F0Fu) : ((r1.y >> 4) & 0x0F0F0F0Fu)) | (((qh1.y >> b) & 0x01010101u) << 4);
            float ds_v[8], ms_v[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                ds_v[k] = __shfl_sync(0xFFFFFFFFu, ds_my, hi * 8 + k);
                ms_v[k] = __shfl_sync(0xFFFFFFFFu, ms_my, hi * 8 + k);
            }
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                const int tk = mt * 16 + l16;
                const int2 bv0 = *reinterpret_cast<const int2*>(&s_xq[tk][b * 32 + hi * 8]);
                const int2 bv1 = *reinterpret_cast<const int2*>(&s_xq[tk][b * 32 + 16 + hi * 8]);
                i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = wmma_s8(i8x8_t{(int) a00, (int) a01}, i8x8_t{bv0.x, bv0.y}, dot);
                dot = wmma_s8(i8x8_t{(int) a10, (int) a11}, i8x8_t{bv1.x, bv1.y}, dot);
                const float dx = s_xd[tk][b], sx = s_xs[tk][b];
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[mt][k] = fmaf(ds_v[k] * dx, (float) dot[k], fmaf(-ms_v[k], sx, acc[mt][k]));
            }
        }
    } else if constexpr (GTYPE == kTypeQ6_K) {
        const uint8_t* blk = r_ok ? (w_my + (size_t) ch * 210u) : nullptr;
        const float d_all = r_ok ? ld_fp16_b2(blk + 208) : 0.0f;
        const int8_t* sc_p = reinterpret_cast<const int8_t*>(blk + 192);
        const int n = wave >> 1;
        const int half16 = wave & 1;
        const int l0 = half16 * 16;
        const uint2 qh = r_ok ? ld64_u(blk + 128 + 32 * n + l0 + hi * 8) : make_uint2(0u, 0u);
        const uint2 qa = r_ok ? ld64_u(blk + 64 * n + l0 + hi * 8) : make_uint2(0u, 0u);
        const uint2 qb = r_ok ? ld64_u(blk + 64 * n + 32 + l0 + hi * 8) : make_uint2(0u, 0u);
#pragma unroll
        for (int qid = 0; qid < 4; ++qid) {
            const int sub = 8 * n + 2 * qid + half16;
            const int b32 = sub >> 1;
            const float dw_my = r_ok ? (d_all * (float) sc_p[sub]) : 0.0f;
            const uint32_t s0 = (qid & 1) ? qb.x : qa.x;
            const uint32_t s1 = (qid & 1) ? qb.y : qa.y;
            const uint32_t lo0 = (qid < 2) ? (s0 & 0x0F0F0F0Fu) : ((s0 >> 4) & 0x0F0F0F0Fu);
            const uint32_t lo1 = (qid < 2) ? (s1 & 0x0F0F0F0Fu) : ((s1 >> 4) & 0x0F0F0F0Fu);
            const uint32_t u0 = lo0 | (((qh.x >> (2 * qid)) & 0x03030303u) << 4);
            const uint32_t u1 = lo1 | (((qh.y >> (2 * qid)) & 0x03030303u) << 4);
            const uint32_t a0 = ((u0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
            const uint32_t a1 = ((u1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
            float dw_v[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) dw_v[k] = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                const int tk = mt * 16 + l16;
                const int2 bv = *reinterpret_cast<const int2*>(&s_xq[tk][b32 * 32 + half16 * 16 + hi * 8]);
                i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = wmma_s8(i8x8_t{(int) a0, (int) a1}, i8x8_t{bv.x, bv.y}, dot);
                const float dx = s_xd[tk][b32];
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[mt][k] = fmaf(dw_v[k] * dx, (float) dot[k], acc[mt][k]);
            }
        }
    } else if constexpr (GTYPE == kTypeIQ4_XS) {
        const uint8_t* blk = r_ok ? (w_my + (size_t) ch * 136u) : nullptr;
        const float d_all = r_ok ? ld_fp16_b2(blk) : 0.0f;
        const uint16_t sh = r_ok ? *reinterpret_cast<const uint16_t*>(blk + 2) : (uint16_t) 0u;
        const uint32_t sl = r_ok ? ld32_u(blk + 4) : 0u;
#pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            const int b = wave * 2 + bi;
            const int ls = (int) (((sl >> (4 * b)) & 0x0Fu) | (((sh >> (2 * b)) & 3u) << 4)) - 32;
            const float dw_my = r_ok ? (d_all * (float) ls) : 0.0f;
            const uint2 r = r_ok ? ld64_u(blk + 8 + b * 16 + hi * 8) : make_uint2(0u, 0u);
            const uint2 w0 = iq4nl_lut8(r.x);
            const uint2 w1 = iq4nl_lut8(r.y);
            float dw_v[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) dw_v[k] = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                const int tk = mt * 16 + l16;
                const int2 bv0 = *reinterpret_cast<const int2*>(&s_xq[tk][b * 32 + hi * 8]);
                const int2 bv1 = *reinterpret_cast<const int2*>(&s_xq[tk][b * 32 + 16 + hi * 8]);
                i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = wmma_s8(i8x8_t{(int) w0.x, (int) w1.x}, i8x8_t{bv0.x, bv0.y}, dot);
                dot = wmma_s8(i8x8_t{(int) w0.y, (int) w1.y}, i8x8_t{bv1.x, bv1.y}, dot);
                const float dx = s_xd[tk][b];
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[mt][k] = fmaf(dw_v[k] * dx, (float) dot[k], acc[mt][k]);
            }
        }
    }
#else
    (void) w_my; (void) r_ok; (void) ch; (void) kb0; (void) nb_here;
    (void) s_xq; (void) s_xd; (void) s_xs; (void) wave; (void) l16; (void) hi; (void) acc;
#endif
}

template <int GTYPE>
__global__ void __launch_bounds__(128) dense_i8_wmma_ks4_t32_r97_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    float* __restrict__ out, int n_in, int n_out, int T, int split_k) {
#if R97_DENSE_HAS_WMMA
    constexpr int MTILE = 2;
    constexpr int kRows = 32;
    __shared__ union {
        struct {
            __align__(8) int8_t s_xq[kRows][kActPad];
            float s_xd[kRows][8];
            float s_xs[kRows][8];
        } x;
        float s_red[4][kRows][16];
    } u;

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int row0 = (int) blockIdx.x * 16;
    const int ks   = (int) blockIdx.y;
    const int r_my = row0 + l16;
    const bool r_ok = (r_my < n_out);

    const int nb32    = n_in >> 5;
    const int nchunks = (nb32 + 7) >> 3;
    const int c_per   = (nchunks + split_k - 1) / split_k;
    const int c0      = ks * c_per;
    const int c1      = min(nchunks, c0 + c_per);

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
    float acc[MTILE][8] = {{0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}};

    for (int ch = c0; ch < c1; ++ch) {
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
        ks4_accum_chunk_r97<GTYPE, 2>(w_my, r_ok, ch, kb0, nb_here, u.x.s_xq, u.x.s_xd, u.x.s_xs, wave, l16, hi, acc);
        __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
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
            out[((size_t) ks * (size_t) T + (size_t) tk) * (size_t) n_out + row0 + rr] =
                (u.s_red[0][tk][rr] + u.s_red[1][tk][rr]) + (u.s_red[2][tk][rr] + u.s_red[3][tk][rr]);
        }
    }
#else
    (void) weights; (void) xq; (void) out; (void) n_in; (void) n_out; (void) T; (void) split_k;
#endif
}

struct MultiSegParamR97 {
    int type[3];
    const uint8_t* w[3];
    float* out[3];
    int n_out[3];
    int blk_end[3];
    int n_segs;
};


// Addition 2 Milestone 3: Format-specialized horizontal multi-segment INT8 WMMA kernel!
// Eliminates runtime 5-way gtype switch inside the K-loop -> drops VGPRs from 122/166 to ~75/105 (2x occupancy!).
