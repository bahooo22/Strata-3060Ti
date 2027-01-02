// mmvq: native_mmvq_variants_r97_q6p.cuh - the r97 Q6 packed apply helpers

#pragma once

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
template<int J0, int NCOLS>
__device__ __forceinline__ void r97_q6p_apply4_lds(float* __restrict__ tmp, int vi0, int vi1, int sc0, int sc1, float d,
                                                   const Q81Block* __restrict__ sx, int local_kby, int bq8_offset, int iqs8) {
    auto one = [&](int j) {
        const Q81Block* xj = sx + j * 32 + local_kby;
        const int u[2] = {
            reinterpret_cast<const int*>(xj[bq8_offset].qs)[iqs8],
            reinterpret_cast<const int*>(xj[bq8_offset + 2].qs)[iqs8]
        };
        const float d8[2] = { __low2float(xj[bq8_offset].ds), __low2float(xj[bq8_offset + 2].ds) };
        const int vi[2] = { vi0, vi1 };
        const int scs[2] = { sc0, sc1 };
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) sumf += d8[i] * (STRATA_DP4A(vi[i], u[i], 0) * scs[i]);
        tmp[j] += d * sumf;
    };
    if constexpr (J0 + 0 < NCOLS) one(J0 + 0);
    if constexpr (J0 + 1 < NCOLS) one(J0 + 1);
    if constexpr (J0 + 2 < NCOLS) one(J0 + 2);
    if constexpr (J0 + 3 < NCOLS) one(J0 + 3);
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (J0 + 0 < NCOLS) asm volatile("" : "+v"(tmp[J0 + 0]));
    if constexpr (J0 + 1 < NCOLS) asm volatile("" : "+v"(tmp[J0 + 1]));
    if constexpr (J0 + 2 < NCOLS) asm volatile("" : "+v"(tmp[J0 + 2]));
    if constexpr (J0 + 3 < NCOLS) asm volatile("" : "+v"(tmp[J0 + 3]));
#endif
}

template<int NCOLS>
__launch_bounds__(WARPS * WARP, 2)
__global__ void native_q6_k_packed_r97_kernel(const int* __restrict__ ql, const int* __restrict__ qh,
                                              const int8_t* __restrict__ sc, const half* __restrict__ dpl,
                                              const Q81Block* __restrict__ x, float* __restrict__ y,
                                              int n_in, int n_out, int row_step) {
    constexpr int P = s26ts::pow2_ceil(NCOLS);
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int nb = n_in / 256;
    const int x_stride = n_in / Q8K;
    const int iqs = tid % 32;
    const int iqs8 = iqs % 8;
    const int my_kbx0 = tid / 32;
    const int local_kby = my_kbx0 * 8;
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    const int qh_word = 8 * (iqs / 16) + iqs8;
    __shared__ union {
        Q81Block sx[NCOLS * 32];
        float partial[WARPS - 1][NCOLS][WARP];
    } sm;
    for (int row0 = int(blockIdx.x) * 2; row0 < n_out; row0 += row_step * 2) {
        const int row1 = row0 + 1;
        const bool r1_ok = (row1 < n_out);
        float tmp0[P], tmp1[P];
#pragma unroll
        for (int j = 0; j < P; ++j) { tmp0[j] = 0.0f; tmp1[j] = 0.0f; }
#pragma unroll 1
        for (int kbase = 0; kbase < nb; kbase += 4) {
            const int x_base = kbase * 8;
            constexpr int TOTAL_B = NCOLS * 32;
            for (int b = tid; b < TOTAL_B; b += WARPS * WARP) {
                const int tok = b >> 5;
                const int lb = b & 31;
                const int gb = x_base + lb;
                if (gb < x_stride) sm.sx[b] = x[std::size_t(tok) * x_stride + gb];
            }
            __syncthreads();
            const int kbx = kbase + my_kbx0;
            if (kbx < nb) {
                {
                    const std::size_t block = std::size_t(row0) * nb + kbx;
                    const int vl = STRATA_Q8P_LOAD(ql + block * 32 + iqs);
                    const int vh = STRATA_Q8P_LOAD(qh + block * 16 + qh_word) >> vh_shift;
                    const int vi0 = __vsubss4((vl & 0x0f0f0f0f) | ((vh << 4) & 0x30303030), 0x20202020);
                    const int vi1 = __vsubss4(((vl >> 4) & 0x0f0f0f0f) | (((vh >> 4) << 4) & 0x30303030), 0x20202020);
                    const int8_t* scales = sc + block * 16 + scale_offset;
                    const int sc0 = scales[0], sc1 = scales[4];
                    const float d = dpl[block];
                    r97_q6p_apply4_lds<0,  NCOLS>(tmp0, vi0, vi1, sc0, sc1, d, sm.sx, local_kby, bq8_offset, iqs8);
                    r97_q6p_apply4_lds<4,  NCOLS>(tmp0, vi0, vi1, sc0, sc1, d, sm.sx, local_kby, bq8_offset, iqs8);
                    r97_q6p_apply4_lds<8,  NCOLS>(tmp0, vi0, vi1, sc0, sc1, d, sm.sx, local_kby, bq8_offset, iqs8);
                    r97_q6p_apply4_lds<12, NCOLS>(tmp0, vi0, vi1, sc0, sc1, d, sm.sx, local_kby, bq8_offset, iqs8);
                }
                if (r1_ok) {
                    const std::size_t block = std::size_t(row1) * nb + kbx;
                    const int vl = STRATA_Q8P_LOAD(ql + block * 32 + iqs);
                    const int vh = STRATA_Q8P_LOAD(qh + block * 16 + qh_word) >> vh_shift;
                    const int vi0 = __vsubss4((vl & 0x0f0f0f0f) | ((vh << 4) & 0x30303030), 0x20202020);
                    const int vi1 = __vsubss4(((vl >> 4) & 0x0f0f0f0f) | (((vh >> 4) << 4) & 0x30303030), 0x20202020);
                    const int8_t* scales = sc + block * 16 + scale_offset;
                    const int sc0 = scales[0], sc1 = scales[4];
                    const float d = dpl[block];
                    r97_q6p_apply4_lds<0,  NCOLS>(tmp1, vi0, vi1, sc0, sc1, d, sm.sx, local_kby, bq8_offset, iqs8);
                    r97_q6p_apply4_lds<4,  NCOLS>(tmp1, vi0, vi1, sc0, sc1, d, sm.sx, local_kby, bq8_offset, iqs8);
                    r97_q6p_apply4_lds<8,  NCOLS>(tmp1, vi0, vi1, sc0, sc1, d, sm.sx, local_kby, bq8_offset, iqs8);
                    r97_q6p_apply4_lds<12, NCOLS>(tmp1, vi0, vi1, sc0, sc1, d, sm.sx, local_kby, bq8_offset, iqs8);
                }
            }
            __syncthreads();
        }
        auto emit_row = [&](float* acc, int row) {
            if (threadIdx.y > 0) {
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) sm.partial[threadIdx.y - 1][j][threadIdx.x] = acc[j];
            }
            __syncthreads();
            if (threadIdx.y == 0) {
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
                    for (int l = 0; l < WARPS - 1; ++l) acc[j] += sm.partial[l][j][threadIdx.x];
                }
                const float sum = s26ts::tsum<P>(acc, int(threadIdx.x));
                const int j = s26ts::tsum_token<P>(int(threadIdx.x));
                if (int(threadIdx.x) == s26ts::tsum_lane<P>(j) && j < NCOLS) y[std::size_t(j) * n_out + row] = sum;
            }
            __syncthreads();
        };
        emit_row(tmp0, row0);
        if (r1_ok) emit_row(tmp1, row1);
    }
}

template<int J0, int NCOLS>
__device__ __forceinline__ void r97_q6p_apply4_dir(float* __restrict__ tmp, int vi0, int vi1, int sc0, int sc1, float d,
                                                   const Q81Block* __restrict__ x, int x_stride, int kby,
                                                   int bq8_offset, int iqs8) {
    auto one = [&](int j) {
        const Q81Block* xj = x + std::size_t(j) * x_stride + kby;
        const int u[2] = {
            reinterpret_cast<const int*>(xj[bq8_offset].qs)[iqs8],
            reinterpret_cast<const int*>(xj[bq8_offset + 2].qs)[iqs8]
        };
        const float d8[2] = { __low2float(xj[bq8_offset].ds), __low2float(xj[bq8_offset + 2].ds) };
        const int vi[2] = { vi0, vi1 };
        const int scs[2] = { sc0, sc1 };
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) sumf += d8[i] * (STRATA_DP4A(vi[i], u[i], 0) * scs[i]);
        tmp[j] += d * sumf;
    };
    if constexpr (J0 + 0 < NCOLS) one(J0 + 0);
    if constexpr (J0 + 1 < NCOLS) one(J0 + 1);
    if constexpr (J0 + 2 < NCOLS) one(J0 + 2);
    if constexpr (J0 + 3 < NCOLS) one(J0 + 3);
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (J0 + 0 < NCOLS) asm volatile("" : "+v"(tmp[J0 + 0]));
    if constexpr (J0 + 1 < NCOLS) asm volatile("" : "+v"(tmp[J0 + 1]));
    if constexpr (J0 + 2 < NCOLS) asm volatile("" : "+v"(tmp[J0 + 2]));
    if constexpr (J0 + 3 < NCOLS) asm volatile("" : "+v"(tmp[J0 + 3]));
#endif
}

template<int NCOLS>
__launch_bounds__(WARPS * WARP, 4)
__global__ void native_q6_k_packed_r97_direct_kernel(const int* __restrict__ ql, const int* __restrict__ qh,
                                                     const int8_t* __restrict__ sc, const half* __restrict__ dpl,
                                                     const Q81Block* __restrict__ x, float* __restrict__ y,
                                                     int n_in, int n_out, int row_step) {
    constexpr int P = s26ts::pow2_ceil(NCOLS);
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int nb = n_in / 256;
    const int x_stride = n_in / Q8K;
    const int iqs = tid % 32;
    const int iqs8 = iqs % 8;
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    const int qh_word = 8 * (iqs / 16) + iqs8;
    __shared__ float partial[WARPS - 1][NCOLS][WARP];
    for (int row = int(blockIdx.x); row < n_out; row += row_step) {
        float tmp[P];
#pragma unroll
        for (int j = 0; j < P; ++j) tmp[j] = 0.0f;
#pragma unroll 1
        for (int kbx = tid / 32; kbx < nb; kbx += WARPS * WARP / 32) {
            const std::size_t block = std::size_t(row) * nb + kbx;
            const int vl = STRATA_Q8P_LOAD(ql + block * 32 + iqs);
            const int vh = STRATA_Q8P_LOAD(qh + block * 16 + qh_word) >> vh_shift;
            const int vi0 = __vsubss4((vl & 0x0f0f0f0f) | ((vh << 4) & 0x30303030), 0x20202020);
            const int vi1 = __vsubss4(((vl >> 4) & 0x0f0f0f0f) | (((vh >> 4) << 4) & 0x30303030), 0x20202020);
            const int8_t* scales = sc + block * 16 + scale_offset;
            const int sc0 = scales[0], sc1 = scales[4];
            const float d = dpl[block];
            const int kby = kbx * 8;
            r97_q6p_apply4_dir<0,  NCOLS>(tmp, vi0, vi1, sc0, sc1, d, x, x_stride, kby, bq8_offset, iqs8);
            r97_q6p_apply4_dir<4,  NCOLS>(tmp, vi0, vi1, sc0, sc1, d, x, x_stride, kby, bq8_offset, iqs8);
            r97_q6p_apply4_dir<8,  NCOLS>(tmp, vi0, vi1, sc0, sc1, d, x, x_stride, kby, bq8_offset, iqs8);
            r97_q6p_apply4_dir<12, NCOLS>(tmp, vi0, vi1, sc0, sc1, d, x, x_stride, kby, bq8_offset, iqs8);
        }
        if (threadIdx.y > 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) partial[threadIdx.y - 1][j][threadIdx.x] = tmp[j];
        }
        __syncthreads();
        if (threadIdx.y == 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
                for (int l = 0; l < WARPS - 1; ++l) tmp[j] += partial[l][j][threadIdx.x];
            }
            const float sum = s26ts::tsum<P>(tmp, int(threadIdx.x));
            const int j = s26ts::tsum_token<P>(int(threadIdx.x));
            if (int(threadIdx.x) == s26ts::tsum_lane<P>(j) && j < NCOLS) y[std::size_t(j) * n_out + row] = sum;
        }
        __syncthreads();
    }
}
__launch_bounds__(WARPS * WARP, 2)
__global__ void native_q6_k_packed_r97_t32_kernel(const int* __restrict__ ql, const int* __restrict__ qh,
                                                  const int8_t* __restrict__ sc, const half* __restrict__ dpl,
                                                  const Q81Block* __restrict__ x, float* __restrict__ y,
                                                  int n_in, int n_out, int ncols, int row_step) {
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int nb = n_in / 256;
    const int x_stride = n_in / Q8K;
    const int iqs = tid % 32;
    const int iqs8 = iqs % 8;
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    const int qh_word = 8 * (iqs / 16) + iqs8;
    const int hi_cols = ncols - 16;
    __shared__ float partial[WARPS - 1][16][WARP];
    for (int row = int(blockIdx.x); row < n_out; row += row_step) {
        float tmp0[16], tmp1[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) { tmp0[j] = 0.0f; tmp1[j] = 0.0f; }
#pragma unroll 1
        for (int kbx = tid / 32; kbx < nb; kbx += WARPS * WARP / 32) {
            const std::size_t block = std::size_t(row) * nb + kbx;
            const int vl = STRATA_Q8P_LOAD(ql + block * 32 + iqs);
            const int vh = STRATA_Q8P_LOAD(qh + block * 16 + qh_word) >> vh_shift;
            const int vi0 = __vsubss4((vl & 0x0f0f0f0f) | ((vh << 4) & 0x30303030), 0x20202020);
            const int vi1 = __vsubss4(((vl >> 4) & 0x0f0f0f0f) | (((vh >> 4) << 4) & 0x30303030), 0x20202020);
            const int8_t* scales = sc + block * 16 + scale_offset;
            const int sc0 = scales[0], sc1 = scales[4];
            const float d = dpl[block];
            const int kby = kbx * 8;
            r97_q6p_apply4_dir<0,  16>(tmp0, vi0, vi1, sc0, sc1, d, x, x_stride, kby, bq8_offset, iqs8);
            r97_q6p_apply4_dir<4,  16>(tmp0, vi0, vi1, sc0, sc1, d, x, x_stride, kby, bq8_offset, iqs8);
            r97_q6p_apply4_dir<8,  16>(tmp0, vi0, vi1, sc0, sc1, d, x, x_stride, kby, bq8_offset, iqs8);
            r97_q6p_apply4_dir<12, 16>(tmp0, vi0, vi1, sc0, sc1, d, x, x_stride, kby, bq8_offset, iqs8);
            const Q81Block* x_hi = x + std::size_t(16) * x_stride;
            if (hi_cols == 16) {
                r97_q6p_apply4_dir<0,  16>(tmp1, vi0, vi1, sc0, sc1, d, x_hi, x_stride, kby, bq8_offset, iqs8);
                r97_q6p_apply4_dir<4,  16>(tmp1, vi0, vi1, sc0, sc1, d, x_hi, x_stride, kby, bq8_offset, iqs8);
                r97_q6p_apply4_dir<8,  16>(tmp1, vi0, vi1, sc0, sc1, d, x_hi, x_stride, kby, bq8_offset, iqs8);
                r97_q6p_apply4_dir<12, 16>(tmp1, vi0, vi1, sc0, sc1, d, x_hi, x_stride, kby, bq8_offset, iqs8);
            } else {
                for (int j = 0; j < hi_cols; ++j) {
                    const Q81Block* xj = x_hi + std::size_t(j) * x_stride + kby;
                    const int u0 = reinterpret_cast<const int*>(xj[bq8_offset].qs)[iqs8];
                    const int u1 = reinterpret_cast<const int*>(xj[bq8_offset + 2].qs)[iqs8];
                    const float d80 = __low2float(xj[bq8_offset].ds);
                    const float d81 = __low2float(xj[bq8_offset + 2].ds);
                    float sumf = 0.0f;
                    sumf += d80 * (STRATA_DP4A(vi0, u0, 0) * sc0);
                    sumf += d81 * (STRATA_DP4A(vi1, u1, 0) * sc1);
                    tmp1[j] += d * sumf;
                }
            }
        }
        auto emit16 = [&](float (&acc)[16], int j_off, int n_valid) {
            if (threadIdx.y > 0) {
#pragma unroll
                for (int j = 0; j < 16; ++j) partial[threadIdx.y - 1][j][threadIdx.x] = acc[j];
            }
            __syncthreads();
            if (threadIdx.y == 0) {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
#pragma unroll
                    for (int l = 0; l < WARPS - 1; ++l) acc[j] += partial[l][j][threadIdx.x];
                }
                const float sum = s26ts::tsum<16>(acc, int(threadIdx.x));
                const int j = s26ts::tsum_token<16>(int(threadIdx.x));
                if (int(threadIdx.x) == s26ts::tsum_lane<16>(j) && j < n_valid)
                    y[std::size_t(j_off + j) * n_out + row] = sum;
            }
            __syncthreads();
        };
        emit16(tmp0, 0, 16);
        emit16(tmp1, 16, hi_cols);
    }
}
#endif

