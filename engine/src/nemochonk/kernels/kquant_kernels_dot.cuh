// kernels: kquant_kernels_dot.cuh - part 02 of the kquant_kernels split. warp dot q5_0/q5_1 dispatch, row-bytes table
__device__ __forceinline__ void warp_dot_q5_0(const uint8_t* const (&wr)[R], int nb,
                                              const uint8_t* xb, size_t cs, int K, size_t dsz,
                                              int nc, int lane, float (&acc)[R][NC]) {
    const int l = lane & 3;
    const int hi_nib = l >> 1;
    const int sub8 = l & 1;
    const int q_off = (hi_nib << 4) + (sub8 << 3);
    for (int b = (lane >> 2); b < nb; b += 8) {
        const size_t base = (size_t)b * 22u;
        const size_t a_off = (size_t)(b << 5) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)b * 4u;

        int w_lo[R], w_hi[R];
        float d[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            d[r] = ld_f16_f32(wr[r] + base);
            const uint32_t qh = ld_u32_a2(wr[r] + base + 2u);
            const uint8_t* qp = wr[r] + base + 6u + (size_t)(sub8 * 8);
            int wl = 0, wh = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int j0 = sub8 * 8 + k, j1 = j0 + 4;
                const uint8_t b0 = __ldg(qp + k), b1 = __ldg(qp + 4 + k);
                const int q0 = hi_nib ? ((b0 >> 4) | ((qh >> (j0 + 12)) & 0x10u)) : ((b0 & 15u) | (((qh >> j0) << 4) & 0x10u));
                const int q1 = hi_nib ? ((b1 >> 4) | ((qh >> (j1 + 12)) & 0x10u)) : ((b1 & 15u) | (((qh >> j1) << 4) & 0x10u));
                wl |= ((q0 - 16) & 0xFF) << (8 * k);
                wh |= ((q1 - 16) & 0xFF) << (8 * k);
            }
            w_lo[r] = wl; w_hi[r] = wh;
        }
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w_lo[r], a_lo, 0);
                    isum = STRATA_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf((float)isum, d[r] * da, acc[r][j]);
                }
            }
        }
    }
}

template <int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_q5_1(const uint8_t* const (&wr)[R], int nb,
                                              const uint8_t* xb, size_t cs, int K, size_t dsz,
                                              int nc, int lane, float (&acc)[R][NC]) {
    const int l = lane & 3;
    const int hi_nib = l >> 1;
    const int sub8 = l & 1;
    const int q_off = (hi_nib << 4) + (sub8 << 3);
    for (int b = (lane >> 2); b < nb; b += 8) {
        const size_t base = (size_t)b * 24u;
        const size_t a_off = (size_t)(b << 5) + (size_t)q_off;
        const size_t d_off = (size_t)K + (size_t)b * 4u;

        int w_lo[R], w_hi[R];
        float d[R], mn[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            d[r]  = ld_f16_f32(wr[r] + base);
            mn[r] = ld_f16_f32(wr[r] + base + 2u);
            const uint32_t qh = ld_u32_a2(wr[r] + base + 4u);
            const uint8_t* qp = wr[r] + base + 8u + (size_t)(sub8 * 8);
            int wl = 0, wh = 0;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int j0 = sub8 * 8 + k, j1 = j0 + 4;
                const uint8_t b0 = __ldg(qp + k), b1 = __ldg(qp + 4 + k);
                const int q0 = hi_nib ? ((b0 >> 4) | ((qh >> (j0 + 12)) & 0x10u)) : ((b0 & 15u) | (((qh >> j0) << 4) & 0x10u));
                const int q1 = hi_nib ? ((b1 >> 4) | ((qh >> (j1 + 12)) & 0x10u)) : ((b1 & 15u) | (((qh >> j1) << 4) & 0x10u));
                wl |= q0 << (8 * k);
                wh |= q1 << (8 * k);
            }
            w_lo[r] = wl; w_hi[r] = wh;
        }
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < nc) {
                const uint8_t* xj = xb + (size_t)j * cs;
                const int a_lo = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off));
                const int a_hi = (int)kq_ld_act<Smem>(reinterpret_cast<const uint32_t*>(xj + a_off + 4u));
                const float da = kq_ld_act<Smem>(reinterpret_cast<const float*>(xj + d_off));
                int sa = STRATA_DP4A(0x01010101, a_lo, 0);
                sa = STRATA_DP4A(0x01010101, a_hi, sa);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    int isum = STRATA_DP4A(w_lo[r], a_lo, 0);
                    isum = STRATA_DP4A(w_hi[r], a_hi, isum);
                    acc[r][j] = fmaf(da, d[r] * (float)isum + mn[r] * (float)sa, acc[r][j]);
                }
            }
        }
    }
}

template <NcQuantType QT, int NC, int R, bool Smem = false>
__device__ __forceinline__ void warp_dot_dispatch(const uint8_t* const (&wr)[R], int K, size_t dsz,
                                                  const uint8_t* xb, size_t cs, int nc, int lane,
                                                  float (&acc)[R][NC]) {
    if constexpr (QT == NcQuantType::Q4_K)         warp_dot_q4k<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q6_K)    warp_dot_q6k<NC, R, Smem>(wr, K >> 8, xb, cs, K, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q5_K)    warp_dot_q5k<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q3_K)    warp_dot_q3k<NC, R, Smem>(wr, K >> 8, xb, cs, K, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q2_K)    warp_dot_q2k<NC, R, Smem>(wr, K >> 8, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q4_0)    warp_dot_q4_0<NC, R, Smem>(wr, K >> 5, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q4_1)    warp_dot_q4_1<NC, R, Smem>(wr, K >> 5, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q5_0)    warp_dot_q5_0<NC, R, Smem>(wr, K >> 5, xb, cs, K, dsz, nc, lane, acc);
    else if constexpr (QT == NcQuantType::Q5_1)    warp_dot_q5_1<NC, R, Smem>(wr, K >> 5, xb, cs, K, dsz, nc, lane, acc);
    else                                           warp_dot_q8_0<NC, R, Smem>(wr, K >> 5, xb, cs, K, nc, lane, acc);
}

template <NcQuantType QT>
__host__ __device__ constexpr size_t kq_row_bytes_ct(int K) {
    if constexpr (QT == NcQuantType::Q4_K)         return (size_t)(K >> 8) * 144u;
    else if constexpr (QT == NcQuantType::Q6_K)    return (size_t)(K >> 8) * 210u;
    else if constexpr (QT == NcQuantType::Q5_K)    return (size_t)(K >> 8) * 176u;
    else if constexpr (QT == NcQuantType::Q3_K)    return (size_t)(K >> 8) * 110u;
    else if constexpr (QT == NcQuantType::Q2_K)    return (size_t)(K >> 8) * 84u;
    else if constexpr (QT == NcQuantType::Q4_0)    return (size_t)(K >> 5) * 18u;
    else if constexpr (QT == NcQuantType::Q4_1)    return (size_t)(K >> 5) * 20u;
    else if constexpr (QT == NcQuantType::Q5_0)    return (size_t)(K >> 5) * 22u;
    else if constexpr (QT == NcQuantType::Q5_1)    return (size_t)(K >> 5) * 24u;
    else                                           return (size_t)(K >> 5) * 34u;
}

// ============================================================================
// 3. Dense K-Quant GEMV Kernels (M=1 specialized & M=2..4, BF16 or FP32 out)
// ============================================================================
template <NcQuantType QT, int NC, int R, typename OutT, int WPB = 4>
__global__ void __launch_bounds__(WPB * 32, 4)
k_kquant_gemv(const uint8_t* __restrict__ W,
              const uint8_t* __restrict__ act_img,
              OutT* __restrict__ C,
              int M, int N, int K, size_t col_bytes, size_t dsz) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * WPB + warp_id) * R;
    if (row0 >= N) return;

    const size_t rb = kq_row_bytes_ct<QT>(K);
    const uint8_t* wr[R];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        const int rr = (row0 + r < N) ? (row0 + r) : (N - 1);
        wr[r] = W + (size_t)rr * rb;
    }

    float acc[R][NC];
    #pragma unroll
    for (int r = 0; r < R; ++r)
        #pragma unroll
        for (int j = 0; j < NC; ++j) acc[r][j] = 0.0f;

    warp_dot_dispatch<QT, NC, R>(wr, K, dsz, act_img, col_bytes, M, lane, acc);

    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (j < M) acc[r][j] = kq_warp_sum(acc[r][j]);
        }
    }

    if (lane == 0) {
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const int row = row0 + r;
            if (row < N) {
                #pragma unroll
                for (int j = 0; j < NC; ++j) {
                    if (j < M) {
                        if constexpr (sizeof(OutT) == 4) {
                            C[(int64_t)j * N + row] = acc[r][j];
                        } else {
                            C[(int64_t)j * N + row] = kq_f32_to_bf16(acc[r][j]);
                        }
                    }
                }
            }
        }
    }
}

// Vectorized F16 / F32 GEMV for M <= 4 (e.g. ffn_gate_inp F32 [512, 3072] or F16 weights)
template <typename OutT>
__global__ void __launch_bounds__(128, 4)
k_f16_gemv_vec(const __nv_bfloat16* __restrict__ A,
               const __half* __restrict__ W,
               OutT* __restrict__ C, int M, int N, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + warp_id;
    if (row >= N) return;
    const int K8 = K >> 3;
    const uint4* wr = reinterpret_cast<const uint4*>(W + (int64_t)row * K);
    float acc[6] = {0, 0, 0, 0, 0, 0};
    for (int i = lane; i < K8; i += 32) {
        uint4 wv = __ldg(wr + i);
        const __half2* wh = reinterpret_cast<const __half2*>(&wv);
        float2 w0 = __half22float2(wh[0]), w1 = __half22float2(wh[1]);
        float2 w2 = __half22float2(wh[2]), w3 = __half22float2(wh[3]);
        #pragma unroll
        for (int m = 0; m < 6; ++m) {
            if (m < M) {
                uint4 av = __ldg(reinterpret_cast<const uint4*>(A + (int64_t)m * K) + i);
                const __nv_bfloat16* ab = reinterpret_cast<const __nv_bfloat16*>(&av);
                float s = acc[m];
                s = fmaf(kq_bf16_to_f32(ab[0]), w0.x, s); s = fmaf(kq_bf16_to_f32(ab[1]), w0.y, s);
                s = fmaf(kq_bf16_to_f32(ab[2]), w1.x, s); s = fmaf(kq_bf16_to_f32(ab[3]), w1.y, s);
                s = fmaf(kq_bf16_to_f32(ab[4]), w2.x, s); s = fmaf(kq_bf16_to_f32(ab[5]), w2.y, s);
                s = fmaf(kq_bf16_to_f32(ab[6]), w3.x, s); s = fmaf(kq_bf16_to_f32(ab[7]), w3.y, s);
                acc[m] = s;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 6; ++m) {
        if (m < M) {
            float s = kq_warp_sum(acc[m]);
            if (lane == 0) {
                if constexpr (sizeof(OutT) == 4) C[(int64_t)m * N + row] = s;
                else C[(int64_t)m * N + row] = kq_f32_to_bf16(s);
            }
        }
    }
}

template <typename OutT>
__global__ void __launch_bounds__(128, 4)
k_f32_gemv_vec(const __nv_bfloat16* __restrict__ A,
               const float* __restrict__ W,
               OutT* __restrict__ C, int M, int N, int K) {
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + warp_id;
    if (row >= N) return;
    const int K4 = K >> 2;
    const float4* wr = reinterpret_cast<const float4*>(W + (int64_t)row * K);
    float acc[6] = {0, 0, 0, 0, 0, 0};
    for (int i = lane; i < K4; i += 32) {
        float4 wv = __ldg(wr + i);
        #pragma unroll
        for (int m = 0; m < 6; ++m) {
            if (m < M) {
                uint2 av = __ldg(reinterpret_cast<const uint2*>(A + (int64_t)m * K) + i);
                const __nv_bfloat16* ab = reinterpret_cast<const __nv_bfloat16*>(&av);
                float s = acc[m];
                s = fmaf(kq_bf16_to_f32(ab[0]), wv.x, s);
                s = fmaf(kq_bf16_to_f32(ab[1]), wv.y, s);
                s = fmaf(kq_bf16_to_f32(ab[2]), wv.z, s);
                s = fmaf(kq_bf16_to_f32(ab[3]), wv.w, s);
                acc[m] = s;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < 6; ++m) {
        if (m < M) {
            float s = kq_warp_sum(acc[m]);
            if (lane == 0) {
                if constexpr (sizeof(OutT) == 4) C[(int64_t)m * N + row] = s;
                else C[(int64_t)m * N + row] = kq_f32_to_bf16(s);
            }
        }
    }
}

// ============================================================================
// 4. Fast Prefill Dequant Kernels (K-Quant -> BF16 on sm_80+ / FP16 on sm_75)
//    1 warp per superblock (256w) -> 8 outputs/lane, 0 spills, ~700+ GB/s!
// ============================================================================
template <typename DstT>
__device__ __forceinline__ DstT cvt_f32_dst(float v) {
    if constexpr (std::is_same<DstT, __nv_bfloat16>::value) return kq_f32_to_bf16(v);
    else if constexpr (std::is_same<DstT, float>::value) return v;
    else return __float2half(v);
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q4k(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb) {
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 144;
    const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(p));
    const float d    = __half2float(__ushort_as_half((uint16_t)(hdr.x & 0xFFFFu)));
    const float dmin = __half2float(__ushort_as_half((uint16_t)(hdr.x >> 16)));
    DstT* y = dst + sb * 256;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t sh = (uint32_t)(g & 1) * 16u;
        const bool hi = (g >= 2);
        const uint32_t a0 = hdr.y >> sh, a1 = hdr.z >> sh, a2 = hdr.w >> sh;
        const uint32_t scp = hi ? ((a2 & 0x0F0Fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3F3Fu);
        const uint32_t mnp = hi ? (((a2 >> 4) & 0x0F0Fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3F3Fu);
        const float d0 = d * (float)(scp & 0xFFu), n0 = dmin * (float)(mnp & 0xFFu);
        const float d1 = d * (float)((scp >> 8) & 0xFFu), n1 = dmin * (float)((mnp >> 8) & 0xFFu);
        const uint8_t v = __ldg(p + 16 + 32 * g + lane);
        y[64 * g + lane]      = cvt_f32_dst<DstT>(fmaf(d0, (float)(v & 15u), -n0));
        y[64 * g + 32 + lane] = cvt_f32_dst<DstT>(fmaf(d1, (float)(v >> 4),  -n1));
    }
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q5k(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb) {
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 176;
    const uint4 hdr = __ldg(reinterpret_cast<const uint4*>(p));
    const float d    = __half2float(__ushort_as_half((uint16_t)(hdr.x & 0xFFFFu)));
    const float dmin = __half2float(__ushort_as_half((uint16_t)(hdr.x >> 16)));
    const uint8_t hbyte = __ldg(p + 16 + lane);
    DstT* y = dst + sb * 256;
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const uint32_t sh = (uint32_t)(g & 1) * 16u;
        const bool hi = (g >= 2);
        const uint32_t a0 = hdr.y >> sh, a1 = hdr.z >> sh, a2 = hdr.w >> sh;
        const uint32_t scp = hi ? ((a2 & 0x0F0Fu) | (((a0 >> 6) & 0x0303u) << 4)) : (a0 & 0x3F3Fu);
        const uint32_t mnp = hi ? (((a2 >> 4) & 0x0F0Fu) | (((a1 >> 6) & 0x0303u) << 4)) : (a1 & 0x3F3Fu);
        const float d0 = d * (float)(scp & 0xFFu), n0 = dmin * (float)(mnp & 0xFFu);
        const float d1 = d * (float)((scp >> 8) & 0xFFu), n1 = dmin * (float)((mnp >> 8) & 0xFFu);
        const uint8_t v = __ldg(p + 48 + 32 * g + lane);
        const int q0 = (int)(v & 15u) | (int)(((hbyte >> (2 * g)) & 1u) << 4);
        const int q1 = (int)(v >> 4)  | (int)(((hbyte >> (2 * g + 1)) & 1u) << 4);
        y[64 * g + lane]      = cvt_f32_dst<DstT>(fmaf(d0, (float)q0, -n0));
        y[64 * g + 32 + lane] = cvt_f32_dst<DstT>(fmaf(d1, (float)q1, -n1));
    }
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q6k(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb) {
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 210;
    const float d = ld_f16_f32(p + 208);
    const int is = lane >> 4;
    DstT* y = dst + sb * 256;
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        const uint8_t ql0 = __ldg(p + 64 * n + lane);
        const uint8_t ql1 = __ldg(p + 64 * n + 32 + lane);
        const uint8_t qh  = __ldg(p + 128 + 32 * n + lane);
        const int q1 = (int)((ql0 & 15u) | (((qh >> 0) & 3u) << 4)) - 32;
        const int q2 = (int)((ql1 & 15u) | (((qh >> 2) & 3u) << 4)) - 32;
        const int q3 = (int)((ql0 >> 4)  | (((qh >> 4) & 3u) << 4)) - 32;
        const int q4 = (int)((ql1 >> 4)  | (((qh >> 6) & 3u) << 4)) - 32;
        const int s0 = (int)(int8_t)__ldg(p + 192 + 8 * n + is + 0);
        const int s2 = (int)(int8_t)__ldg(p + 192 + 8 * n + is + 2);
        const int s4 = (int)(int8_t)__ldg(p + 192 + 8 * n + is + 4);
        const int s6 = (int)(int8_t)__ldg(p + 192 + 8 * n + is + 6);
        y[128 * n + lane +  0] = cvt_f32_dst<DstT>(d * (float)(s0 * q1));
        y[128 * n + lane + 32] = cvt_f32_dst<DstT>(d * (float)(s2 * q2));
        y[128 * n + lane + 64] = cvt_f32_dst<DstT>(d * (float)(s4 * q3));
        y[128 * n + lane + 96] = cvt_f32_dst<DstT>(d * (float)(s6 * q4));
    }
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q3k(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nsb) {
    const int64_t sb = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (sb >= nsb) return;
    const uint8_t* p = src + sb * 110;
    const float d = ld_f16_f32(p + 108);
    const uint8_t hm = __ldg(p + lane);
    const int sub = lane >> 4;
    DstT* y = dst + sb * 256;
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        const uint8_t qbyte = __ldg(p + 32 + 32 * n + lane);
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int lo = (qbyte >> (2 * s)) & 3;
            const int hb = (hm >> (4 * n + s)) & 1;
            const int q  = hb ? lo : (lo - 4);
            const int t  = 8 * n + 2 * s + sub;
            const uint8_t sb_lo = __ldg(p + 96 + (t & 7));
            const uint8_t sb_hi = __ldg(p + 104 + (t & 3));
            const int lo4 = (t < 8) ? (sb_lo & 15) : (sb_lo >> 4);
            const int hi2 = (sb_hi >> (2 * (t >> 2))) & 3;
            const int sc  = (lo4 | (hi2 << 4)) - 32;
            y[128 * n + 32 * s + lane] = cvt_f32_dst<DstT>(d * (float)(sc * q));
        }
    }
}

template <typename DstT>
__global__ void __launch_bounds__(128, 8)
k_dequant_q8_0(const uint8_t* __restrict__ src, DstT* __restrict__ dst, int64_t nb) {
    const int64_t b = (int64_t)blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (b >= nb) return;
    const uint8_t* p = src + b * 34;
    const float d = ld_f16_f32(p);
    const int8_t q = (int8_t)__ldg(p + 2 + lane);
    dst[b * 32 + lane] = cvt_f32_dst<DstT>(d * (float)q);
}

__global__ void k_kq_bf16_to_f16(const __nv_bfloat16* __restrict__ in, __half* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half(kq_bf16_to_f32(in[i]));
}

__global__ void k_kq_bf16_to_f32(const __nv_bfloat16* __restrict__ in, float* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = kq_bf16_to_f32(in[i]);
}

__global__ void k_kq_f32_to_bf16(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = kq_f32_to_bf16(in[i]);
}

__global__ void k_kq_f16_to_bf16(const __half* __restrict__ in, __nv_bfloat16* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = kq_f32_to_bf16(__half2float(in[i]));
}

__global__ void k_kq_f16_to_f32(const __half* __restrict__ in, float* __restrict__ out, int64_t n) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __half2float(in[i]);
}

// ============================================================================
// 5. Roofline GPU MoE K-Quant Batched (Decode) & Grouped (Prefill) Kernels
