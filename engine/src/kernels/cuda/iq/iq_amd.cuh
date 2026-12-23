// iq: AMD/RDNA layouts for the grouped native experts - LDS modes 5/7/8 and the r97 kernels

#pragma once

#if STRATA_EXP_LAYOUTS
// ---- AMD layouts for the grouped native experts (STRATA_EXP_MODE; 0 = the CUDA one above).
// 1 (W64): a row per 64-lane wavefront - 4x the wavefronts, ~1-2 calls per lane, a 64-lane butterfly.
// 2 (R2):  a 32-lane logical warp computes TWO rows in one loop - two independent load chains in flight.
// Either way a (row, entry) sum does not depend on the window size.
template<int TY>
__device__ __forceinline__ float row_dot64(const uint8_t* row, const block_q8_1* x, int nb, int lane) {
    using F = Fmt<TY>;
    float s = 0.0f;
    for (int k = lane; k < nb * F::ipb; k += 64) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        s += F::dot(row, x + kbx * (F::qk / 32), kbx, iqs);
    }
#if defined(__HIPCC__)
#pragma unroll
    for (int o = 32; o > 0; o >>= 1) s += __shfl_xor(s, o, 64);
#else
    __trap();   // a 64-lane wavefront: mode 1 is gfx906's only
#endif
    return s;
}
template<int TY>
__device__ __forceinline__ void row_dot2(const uint8_t* r0, const uint8_t* r1, const block_q8_1* x, int nb, int lane,
                                         float& o0, float& o1) {
    using F = Fmt<TY>;
    float s0 = 0.0f, s1 = 0.0f;
    for (int k = lane; k < nb * F::ipb; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const block_q8_1* xk = x + kbx * (F::qk / 32);
        const float a = F::dot(r0, xk, kbx, iqs);
        const float b = F::dot(r1, xk, kbx, iqs);
        s0 += a;
        s1 += b;
    }
    o0 = warp_sum(s0);
    o1 = warp_sum(s1);
}
template<int TY, int NR>
__device__ __forceinline__ void row_dotn(const uint8_t* const* r, const block_q8_1* x, int nb, int lane, float* o) {
    using F = Fmt<TY>;
    float acc[NR];
#pragma unroll
    for (int i = 0; i < NR; ++i) acc[i] = 0.0f;
    for (int k = lane; k < nb * F::ipb; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const block_q8_1* xk = x + kbx * (F::qk / 32);
        float d[NR];
#pragma unroll
        for (int i = 0; i < NR; ++i) d[i] = F::dot(r[i], xk, kbx, iqs);
#pragma unroll
        for (int i = 0; i < NR; ++i) acc[i] += d[i];
    }
#pragma unroll
    for (int i = 0; i < NR; ++i) o[i] = warp_sum(acc[i]);
}
template<int TG, int MODE>
__global__ void __launch_bounds__(256) native_gu_amd_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                            const int32_t* __restrict__ grp_start,
                                                            const int32_t* __restrict__ n_groups,
                                                            const int32_t* __restrict__ ent_tok,
                                                            const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                            float* __restrict__ gate, float* __restrict__ up) {
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int nb = (int) (L.n_embd / Fmt<TG>::qk), xb = (int) (L.n_embd / 32);
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const int nrow = 2 * (int) L.n_ff;
    auto wrow = [&](int row) -> const uint8_t* {
        const bool is_up = row >= L.n_ff;
        return blob + (is_up ? L.up_off : 0) + (size_t) (is_up ? row - (int) L.n_ff : row) * L.gu_row;
    };
    auto put = [&](int row, int e, float v) {
        const bool is_up = row >= L.n_ff;
        (is_up ? up : gate)[(size_t) e * L.n_ff + (is_up ? row - (int) L.n_ff : row)] = v;
    };
    if constexpr (MODE == 1) {
        const int lane = threadIdx.x & 63, row = blockIdx.x * 4 + (threadIdx.x >> 6);
        if (row >= nrow) return;
        const uint8_t* wr = wrow(row);
        for (int e = e0; e < e1; ++e) {
            const float v = row_dot64<TG>(wr, xq + (size_t) ent_tok[e] * xb, nb, lane);
            if (lane == 0) put(row, e, v);
        }
    } else if constexpr (MODE == 4) {
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        const int row0 = blockIdx.x * 32 + warp;
        if (row0 >= nrow) return;
        const uint8_t* w[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) w[i] = wrow(row0 + 8 * i < nrow ? row0 + 8 * i : row0);
        for (int e = e0; e < e1; ++e) {
            float o[4];
            row_dotn<TG, 4>(w, xq + (size_t) ent_tok[e] * xb, nb, lane, o);
            if (lane == 0)
#pragma unroll
                for (int i = 0; i < 4; ++i) if (row0 + 8 * i < nrow) put(row0 + 8 * i, e, o[i]);
        }
    } else {
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        const int row0 = blockIdx.x * 16 + warp, row1 = row0 + 8;
        if (row0 >= nrow) return;
        const bool two = row1 < nrow;
        const uint8_t* w0 = wrow(row0);
        const uint8_t* w1 = wrow(two ? row1 : row0);
        for (int e = e0; e < e1; ++e) {
            float a, b;
            row_dot2<TG>(w0, w1, xq + (size_t) ent_tok[e] * xb, nb, lane, a, b);
            if (lane == 0) { put(row0, e, a); if (two) put(row1, e, b); }
        }
    }
}
template<int TD, int MODE>
__global__ void __launch_bounds__(256) native_down_amd_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                              const int32_t* __restrict__ grp_start,
                                                              const int32_t* __restrict__ n_groups,
                                                              const int32_t* __restrict__ ent_dst,
                                                              const block_q8_1* __restrict__ hq, NativeExpertLayout L,
                                                              float* __restrict__ out) {
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int nb = (int) (L.n_ff / Fmt<TD>::qk), hb = (int) (L.n_ff / 32);
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const int nrow = (int) L.n_embd;
    if constexpr (MODE == 1) {
        const int lane = threadIdx.x & 63, r = blockIdx.x * 4 + (threadIdx.x >> 6);
        if (r >= nrow) return;
        const uint8_t* wr = blob + L.down_off + (size_t) r * L.d_row;
        for (int e = e0; e < e1; ++e) {
            const float v = row_dot64<TD>(wr, hq + (size_t) e * hb, nb, lane);
            if (lane == 0) out[(size_t) ent_dst[e] * L.n_embd + r] = v;
        }
    } else if constexpr (MODE == 4) {
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        const int r0 = blockIdx.x * 32 + warp;
        if (r0 >= nrow) return;
        const uint8_t* w[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) w[i] = blob + L.down_off + (size_t) (r0 + 8 * i < nrow ? r0 + 8 * i : r0) * L.d_row;
        for (int e = e0; e < e1; ++e) {
            float o[4];
            row_dotn<TD, 4>(w, hq + (size_t) e * hb, nb, lane, o);
            if (lane == 0)
#pragma unroll
                for (int i = 0; i < 4; ++i) if (r0 + 8 * i < nrow) out[(size_t) ent_dst[e] * L.n_embd + r0 + 8 * i] = o[i];
        }
    } else {
        const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
        const int r0 = blockIdx.x * 16 + warp, r1 = r0 + 8;
        if (r0 >= nrow) return;
        const bool two = r1 < nrow;
        const uint8_t* w0 = blob + L.down_off + (size_t) r0 * L.d_row;
        const uint8_t* w1 = blob + L.down_off + (size_t) (two ? r1 : r0) * L.d_row;
        for (int e = e0; e < e1; ++e) {
            float a, b;
            row_dot2<TD>(w0, w1, hq + (size_t) e * hb, nb, lane, a, b);
            if (lane == 0) {
                out[(size_t) ent_dst[e] * L.n_embd + r0] = a;
                if (two) out[(size_t) ent_dst[e] * L.n_embd + r1] = b;
            }
        }
    }
}
// ---- 5 (LDS): gate/up of the grid formats (IQ2_S, IQ3_XXS, IQ3_S) with the codebook grid and the group's q8_1
// activations in LDS.  The bench showed gate/up compute-bound, not bandwidth-bound (T = 2 costs ~1.8x T = 1 on the
// same weights, 110-130 GB/s): each call issues its grid lookups and eight activation loads through the vector
// memory path after the weight load.  Same calls, same lane-strided k, same R2 row pairs, same warp_sum: the
// output is bitwise the mode-2 one.
template<int TY> struct GridOf;
template<> struct GridOf<22> { using T = uint64_t; static constexpr int N = 1024; __device__ static const T* src() { return iq2s_grid; } };
template<> struct GridOf<16> { using T = uint64_t; static constexpr int N = 256; __device__ static const T* src() { return iq2xxs_grid; } };
template<> struct GridOf<17> { using T = uint64_t; static constexpr int N = 512; __device__ static const T* src() { return iq2xs_grid; } };
template<> struct GridOf<18> { using T = uint32_t; static constexpr int N = 256; __device__ static const T* src() { return iq3xxs_grid; } };
template<> struct GridOf<21> { using T = uint32_t; static constexpr int N = 512; __device__ static const T* src() { return iq3s_grid; } };
template<> struct GridOf<23> { using T = uint32_t; static constexpr int N = 1; __device__ static const T* src() { return iq3s_grid; } };   // IQ4_XS: no grid
template<> struct GridOf<40> { using T = uint32_t; static constexpr int N = 1; __device__ static const T* src() { return iq3s_grid; } };   // NVFP4: no grid

// SG = 1 (mode 6): the signs without byte-SIMD ops, which gfx906 lacks (strata_vcmpne4 / strata_vsub4 unpack to
// ~12 word ops each).  m = the sign nibble as 0x00/0xff bytes; (g ^ m) is g or -g-1 per byte, so
// dp4a(g ^ m, u) - dp4a(m, u) = sum(s g u) exactly - the same integers, the same floats.
__device__ __forceinline__ int nib_mask(uint32_t n) {
    const uint32_t b = __umul24(n & 0xFu, 0x204081u) & 0x01010101u;
    return (int) ((b << 8) - b);
}
template<int TY, int SG> struct DotG;
template<int SG> struct DotG<22, SG> { __device__ static __forceinline__ float f(const void* vbq, const block_q8_1* bq8_1, int kbx, int iqs,
                                                      const uint64_t* grid) {
    const block_iq2_s* bq2 = (const block_iq2_s*) vbq + kbx;
    const int qs_packed = get_int_b2(bq2->qs, iqs / 2);
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq2->qh[iqs / 2];
    const int signs_packed_32 = get_int_b2(bq2->qs, QK_K / 32 + iqs / 2);
    const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
    const int ls0 = bq2->scales[iqs / 2] & 0x0F;
    const int ls1 = bq2->scales[iqs / 2] >> 4;
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int* grid_pos = (const int*) (grid + (qs[l0 / 2] | ((qh << (8 - l0)) & 0x300)));
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        int& acc = l0 < 4 ? sumi0 : sumi1;
        if constexpr (SG == 1) {
            const int m0 = nib_mask(signs_packed_8[l0 / 2]), m1 = nib_mask(signs_packed_8[l0 / 2] >> 4);
            acc = ggml_cuda_dp4a(grid_pos[0] ^ m0, u0, acc);
            acc = ggml_cuda_dp4a(grid_pos[1] ^ m1, u1, acc);
            acc -= ggml_cuda_dp4a(m1, u1, ggml_cuda_dp4a(m0, u0, 0));
        } else {
            const int signs0 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x03) << 7) | ((signs_packed_8[l0 / 2] & 0x0C) << 21), 0x00000000);
            const int signs1 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x30) << 3) | ((signs_packed_8[l0 / 2] & 0xC0) << 17), 0x00000000);
            const int grid_l = __vsub4(grid_pos[0] ^ signs0, signs0);
            const int grid_h = __vsub4(grid_pos[1] ^ signs1, signs1);
            acc = ggml_cuda_dp4a(grid_l, u0, acc);
            acc = ggml_cuda_dp4a(grid_h, u1, acc);
        }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
} };
template<int SG> struct DotG<18, SG> { __device__ static __forceinline__ float f(const void* vbq, const block_q8_1* bq8_1, int kbx, int iqs,
                                                      const uint32_t* grid) {
    const block_iq3_xxs* bq3 = (const block_iq3_xxs*) vbq + kbx;
    const int2 q3_packed = make_int2(get_int_b2(bq3->qs, iqs), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t* q3 = (const uint8_t*) &q3_packed;
    const uint32_t aux32 = get_int_b2(bq3->qs, QK_K / 16 + iqs / 2);
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(grid[q3[l0 + 0]], grid[q3[l0 + 1]]);
        const uint32_t signs = unpack_ksigns(aux32 >> (7 * l0 / 2));
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        if constexpr (SG == 1) {
            const int m0 = nib_mask(signs), m1 = nib_mask(signs >> 4);
            sumi = ggml_cuda_dp4a(grid_pos.x ^ m0, u0, sumi);
            sumi = ggml_cuda_dp4a(grid_pos.y ^ m1, u1, sumi);
            sumi -= ggml_cuda_dp4a(m1, u1, ggml_cuda_dp4a(m0, u0, 0));
        } else {
            const int signs0 = __vcmpne4(signs & 0x08040201, 0);
            const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
            sumi = ggml_cuda_dp4a(grid_l, u0, sumi);
            sumi = ggml_cuda_dp4a(grid_h, u1, sumi);
        }
    }
    const int ls = aux32 >> 28;
    sumi = (ls * sumi + sumi / 2) / 2;
    const float d = __half2float(bq3->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
} };
template<int SG> struct DotG<21, SG> { __device__ static __forceinline__ float f(const void* vbq, const block_q8_1* bq8_1, int kbx, int iqs,
                                                      const uint32_t* grid) {
    const block_iq3_s* bq3 = (const block_iq3_s*) vbq + kbx;
    const int2 qs_packed = make_int2(get_int_b2(bq3->qs, iqs + 0), get_int_b2(bq3->qs, iqs + 1));
    const uint8_t* qs = (const uint8_t*) &qs_packed;
    const int qh = bq3->qh[iqs / 2];
    const int signs_packed_32 = get_int_b2(bq3->signs, iqs / 2);
    const uint8_t* signs_packed_8 = (const uint8_t*) &signs_packed_32;
    int sumi = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const int2 grid_pos = make_int2(grid[qs[l0 + 0] | ((qh << (8 - l0)) & 0x100)],
                                        grid[qs[l0 + 1] | ((qh << (7 - l0)) & 0x100)]);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        if constexpr (SG == 1) {
            const int m0 = nib_mask(signs_packed_8[l0 / 2]), m1 = nib_mask(signs_packed_8[l0 / 2] >> 4);
            sumi = ggml_cuda_dp4a(grid_pos.x ^ m0, u0, sumi);
            sumi = ggml_cuda_dp4a(grid_pos.y ^ m1, u1, sumi);
            sumi -= ggml_cuda_dp4a(m1, u1, ggml_cuda_dp4a(m0, u0, 0));
        } else {
            const int signs0 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x03) << 7) | ((signs_packed_8[l0 / 2] & 0x0C) << 21), 0x00000000);
            const int signs1 = __vcmpne4(((signs_packed_8[l0 / 2] & 0x30) << 3) | ((signs_packed_8[l0 / 2] & 0xC0) << 17), 0x00000000);
            const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
            const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
            sumi = ggml_cuda_dp4a(grid_l, u0, sumi);
            sumi = ggml_cuda_dp4a(grid_h, u1, sumi);
        }
    }
    sumi *= 1 + 2 * ((bq3->scales[iqs / 4] >> ((iqs << 1) & 0x04)) & 0x0F);
    const float d = __half2float(bq3->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
} };

// IQ2_XXS: vec_dot_iq2_xxs_q8_1 with the grid in LDS - the same integers, the same floats
template<int SG> struct DotG<16, SG> { __device__ static __forceinline__ float f(const void* vbq, const block_q8_1* bq8_1, int kbx, int iqs,
                                                      const uint64_t* grid) {
    const block_iq2_xxs* bq2 = (const block_iq2_xxs*) vbq + kbx;
    const int q2 = get_int_b2(bq2->qs, iqs);
    const uint8_t* aux8 = (const uint8_t*) &q2;
    const uint32_t aux32 = get_int_b2(bq2->qs, iqs + 1);
    int sumi = 0;
#pragma unroll
    for (int k0 = 0; k0 < 8; k0 += 2) {
        const uint2 grid_pos = *(const uint2*) (grid + aux8[k0 / 2]);
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, k0 + 1);
        if constexpr (SG == 1) {
            const uint32_t v = (aux32 >> (7 * k0 / 2)) & 0x7F, sg = v | ((__popc(v) & 1) << 7);
            const int m0 = nib_mask(sg), m1 = nib_mask(sg >> 4);
            sumi = ggml_cuda_dp4a((int) grid_pos.x ^ m0, u0, sumi);
            sumi = ggml_cuda_dp4a((int) grid_pos.y ^ m1, u1, sumi);
            sumi -= ggml_cuda_dp4a(m1, u1, ggml_cuda_dp4a(m0, u0, 0));
        } else {
            const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));
            const int signs0 = __vcmpne4(signs & 0x08040201, 0);
            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            sumi = ggml_cuda_dp4a((int) __vsub4(grid_pos.x ^ signs0, signs0), u0, sumi);
            sumi = ggml_cuda_dp4a((int) __vsub4(grid_pos.y ^ signs1, signs1), u1, sumi);
        }
    }
    const int ls = aux32 >> 27 | 1;
    sumi = sumi * ls / 8;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
} };

// IQ2_XS: vec_dot_iq2_xs_q8_1 with the 512-entry iq2xs_grid in LDS (4 KB) - bitwise equal to mode 0
template<int SG> struct DotG<17, SG> { __device__ static __forceinline__ float f(const void* vbq, const block_q8_1* bq8_1, int kbx, int iqs,
                                                      const uint64_t* grid) {
    const block_iq2_xs* bq2 = (const block_iq2_xs*) vbq + kbx;
    const int2 q2_packed = make_int2(get_int_b2(bq2->qs, iqs + 0), get_int_b2(bq2->qs, iqs + 1));
    const uint16_t* q2 = (const uint16_t*) &q2_packed;
    const int ls0 = bq2->scales[iqs / 2] & 0x0F;
    const int ls1 = bq2->scales[iqs / 2] >> 4;
    int sumi0 = 0, sumi1 = 0;
#pragma unroll
    for (int l0 = 0; l0 < 8; l0 += 2) {
        const uint2 grid_pos = *(const uint2*) (grid + (q2[l0 / 2] & 0x1FF));
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
        int& acc = l0 < 4 ? sumi0 : sumi1;
        if constexpr (SG == 1) {
            const uint32_t v = (q2[l0 / 2] >> 9) & 0x7F, sg = v | ((__popc(v) & 1) << 7);
            const int m0 = nib_mask(sg), m1 = nib_mask(sg >> 4);
            acc = ggml_cuda_dp4a((int) grid_pos.x ^ m0, u0, acc);
            acc = ggml_cuda_dp4a((int) grid_pos.y ^ m1, u1, acc);
            acc -= ggml_cuda_dp4a(m1, u1, ggml_cuda_dp4a(m0, u0, 0));
        } else {
            const uint32_t signs = unpack_ksigns(q2[l0 / 2] >> 9);
            const int signs0 = __vcmpne4(signs & 0x08040201, 0);
            const int signs1 = __vcmpne4(signs & 0x80402010, 0);
            acc = ggml_cuda_dp4a((int) __vsub4(grid_pos.x ^ signs0, signs0), u0, acc);
            acc = ggml_cuda_dp4a((int) __vsub4(grid_pos.y ^ signs1, signs1), u1, acc);
        }
    }
    const int sumi = (sumi0 * ls0 + sumi1 * ls1 + (sumi0 + sumi1) / 2) / 4;
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs / 2].ds);
    return d * sumi;
} };

template<int SG> struct DotG<23, SG> { __device__ static __forceinline__ float f(const void* vbq, const block_q8_1* bq8_1, int kbx, int iqs,
                                                      const uint32_t*) { return vec_dot_iq4_xs_q8_1(vbq, bq8_1, kbx, iqs); } };
template<int SG> struct DotG<40, SG> { __device__ static __forceinline__ float f(const void* vbq, const block_q8_1* bq8_1, int kbx, int iqs,
                                                      const uint32_t*) { return vec_dot_nvfp4_q8_1(vbq, bq8_1, kbx, iqs); } };

constexpr int LDS_RB = 64;    // gate/up rows per block (4 R2 passes of 16)
constexpr int LDS_NT = 4;     // entries whose activations sit in LDS at once

template<int TG, int SG, bool TI = false>
__global__ void __launch_bounds__(256) native_gu_lds_kernel(const unsigned long long* __restrict__ grp_ptr,
                                                            const int32_t* __restrict__ grp_start,
                                                            const int32_t* __restrict__ n_groups,
                                                            const int32_t* __restrict__ ent_tok,
                                                            const block_q8_1* __restrict__ xq, NativeExpertLayout L,
                                                            float* __restrict__ gate, float* __restrict__ up) {
    using GT = typename GridOf<TG>::T;
    using F = Fmt<TG>;
    __shared__ GT sgrid[GridOf<TG>::N];
    extern __shared__ int sx_raw[];   // LDS_NT tokens x xb blocks of q8_1 (36 bytes = 9 ints each)
    const int g = blockIdx.y;
    if (g >= *n_groups) return;       // uniform over the block
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const GT* gsrc = GridOf<TG>::src();
    for (int i = tid; i < GridOf<TG>::N; i += 256) sgrid[i] = gsrc[i];
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int nb = (int) (L.n_embd / F::qk), xb = (int) (L.n_embd / 32);
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const int nrow = 2 * (int) L.n_ff;
    const block_q8_1* sx = (const block_q8_1*) sx_raw;
    auto wrow = [&](int row) -> const uint8_t* {
        const bool is_up = row >= L.n_ff;
        return blob + (is_up ? L.up_off : 0) + (size_t) (is_up ? row - (int) L.n_ff : row) * L.gu_row;
    };
    auto put = [&](int row, int e, float v) {
        const bool is_up = row >= L.n_ff;
        (is_up ? up : gate)[(size_t) e * L.n_ff + (is_up ? row - (int) L.n_ff : row)] = v;
    };
    for (int c0 = e0; c0 < e1; c0 += LDS_NT) {
        const int cn = min(LDS_NT, e1 - c0);
        __syncthreads();
        for (int j = 0; j < cn; ++j) {
            const int* src = (const int*) (xq + (size_t) ent_tok[c0 + j] * xb);
            for (int i = tid; i < xb * 9; i += 256) sx_raw[j * xb * 9 + i] = src[i];
        }
        __syncthreads();
        for (int p = 0; p < LDS_RB / 16; ++p) {
            const int row0 = blockIdx.x * LDS_RB + p * 16 + warp, row1 = row0 + 8;
            if (row0 >= nrow) break;
            const bool two = row1 < nrow;
            const uint8_t* w0 = wrow(row0);
            const uint8_t* w1 = wrow(two ? row1 : row0);
            if constexpr (TI) {   // mode 7: the tokens inside the k loop - one weight load per k for all of them
                auto pass = [&](auto ntc) {
                    constexpr int NTC = decltype(ntc)::value;
                    float s0[NTC], s1[NTC];
#pragma unroll
                    for (int j = 0; j < NTC; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                    for (int k = lane; k < nb * F::ipb; k += 32) {
                        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk = sx + (size_t) j * xb + kbx * (F::qk / 32);
                            const float a = DotG<TG, SG>::f(w0, xk, kbx, iqs, sgrid);
                            const float b = DotG<TG, SG>::f(w1, xk, kbx, iqs, sgrid);
                            s0[j] += a;
                            s1[j] += b;
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const float a = warp_sum(s0[j]), b = warp_sum(s1[j]);
                        if (lane == 0) { put(row0, c0 + j, a); if (two) put(row1, c0 + j, b); }
                    }
                };
                switch (cn) {
                    case 1: pass(std::integral_constant<int, 1>{}); break;
                    case 2: pass(std::integral_constant<int, 2>{}); break;
                    case 3: pass(std::integral_constant<int, 3>{}); break;
                    default: pass(std::integral_constant<int, 4>{}); break;
                }
                continue;
            }
            for (int j = 0; j < cn; ++j) {
                const block_q8_1* x = sx + (size_t) j * xb;
                float s0 = 0.0f, s1 = 0.0f;
                for (int k = lane; k < nb * F::ipb; k += 32) {
                    const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                    const block_q8_1* xk = x + kbx * (F::qk / 32);
                    const float a = DotG<TG, SG>::f(w0, xk, kbx, iqs, sgrid);
                    const float b = DotG<TG, SG>::f(w1, xk, kbx, iqs, sgrid);
                    s0 += a;
                    s1 += b;
                }
                s0 = warp_sum(s0);
                s1 = warp_sum(s1);
                if (lane == 0) { put(row0, c0 + j, s0); if (two) put(row1, c0 + j, s1); }
            }
        }
    }
}

// ---- 7 (down): the group's q8_1 h rows in LDS, the tokens inside the k loop, the R2 row pairs of mode 2 -
// the same per-(row, entry) sums in the same order: bitwise the mode-2 output.
template<int TD, int NT = 256, bool SKIP_HOT = false, bool NV16_SUB8 = false, bool HALO_SUB512 = false, int LNT = LDS_NT, bool R97_SUB8 = false, int MAX_CNT = 99999, bool FIXED_IQ = false>
__global__ void __launch_bounds__(NT) native_down_lds_kernel(const unsigned long long* grp_ptr_,
                                                              const int32_t* grp_start_,
                                                              const int32_t* n_groups_,
                                                              const int32_t* ent_dst_,
                                                              const block_q8_1* hq_, NativeExpertLayout L,
                                                              float* out_,
                                                              const int32_t* cold_idx_ = nullptr) {
    pdl_wait();
    pdl_trigger();   // wait before trigger (REVIEW-NV S4)
    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr = grp_ptr_;
    const int32_t* STRATA_PDL_RESTRICT grp_start = grp_start_;
    const int32_t* STRATA_PDL_RESTRICT n_groups = n_groups_;
    const int32_t* STRATA_PDL_RESTRICT ent_dst = ent_dst_;
    const block_q8_1* STRATA_PDL_RESTRICT hq = hq_;
    float* __restrict__ out = out_;   // write-only after pdl_wait(); keeps TD=20 at STACK:0
    const int32_t* STRATA_PDL_RESTRICT cold_idx = cold_idx_;
    using F = Fmt<TD>;
    static_assert(NT == 256 || (NT == 512 && (TD == 8 || TD == 12 || TD == 13 || TD == 14 || TD == 21)));
    constexpr int kWarps = NT / 32;
    constexpr bool kStageSplit = (TD == 16 || TD == 17 || TD == 18 || TD == 21 || TD == 22);
#if STRATA_IQ_W32
    constexpr int kGridN = (TD == 22) ? 2048 : (TD == 17) ? 1024 : (TD == 16 || TD == 21) ? 512 : (TD == 18) ? 256 : 1;
#else
    constexpr int kGridN = (TD == 22) ? 2048 : (TD == 17 || TD == 21) ? 1024 : (TD == 16 || TD == 18) ? 512 : 1;
#endif
    __shared__ uint32_t sgrid[kGridN];
    constexpr bool kDownQ2u = (TD == 10 && R97_SUB8);
    __shared__ short2 sh_q2u[kDownQ2u ? LNT * 16 : 1];
    extern __shared__ __align__(16) int sh_raw[];   // LDS_NT entries x hb blocks of q8_1 (16-byte aligned: NV16_SUB8's int4 copy)
    const int n_total = *n_groups;
    if ((int) blockIdx.y >= n_total) return;
    if constexpr (!SKIP_HOT) {
        const int g0 = (int) blockIdx.y;
        if (grp_start[g0] >= grp_start[g0 + 1]) return;
    }
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if constexpr (TD == 16) {
        stage_iq2_split<256>(sgrid, iq2xxs_grid, tid, 256);
    } else if constexpr (TD == 17) {
        stage_iq2_split<512>(sgrid, iq2xs_grid, tid, 256);
    } else if constexpr (TD == 22) {
        stage_iq2_split<1024>(sgrid, iq2s_grid, tid, 256);
    } else if constexpr (TD == 18) {
        sgrid[tid] = iq3xxs_grid[tid];
#if !STRATA_IQ_W32
        stage_iq3xxs_masks(sgrid, tid, 256);
#endif
    } else if constexpr (TD == 21) {
        for (int i = tid; i < 512; i += NT) sgrid[i] = iq3s_grid[i];
#if !STRATA_IQ_W32
        if (tid < 256) {
            sgrid[512 + tid] = (uint32_t) nib_mask((uint32_t) tid);
            sgrid[768 + tid] = (uint32_t) nib_mask((uint32_t) tid >> 4);
        }
#endif
    }
    constexpr int fixed_ff = 512;
    const int nb = FIXED_IQ ? fixed_ff / F::qk : (int) (L.n_ff / F::qk);
    const int hb = FIXED_IQ ? fixed_ff / 32 : (int) (L.n_ff / 32);
    const int n_items = nb * F::ipb;
    const int nrow = FIXED_IQ ? 2048 : (int) L.n_embd;
    const block_q8_1* sh = (const block_q8_1*) sh_raw;
    constexpr bool kDownSplit = kSplit<TD> || (TD == 7);
    constexpr bool kCanSub8 = kDownSplit && (TD != 8);
    constexpr bool kCanSub16 = kSplit<TD> && (TD != 40 && TD != 42 && TD != 20);
#if defined(__HIPCC__)
    constexpr bool kSub16Prefetch = true;    // measured on gfx1031
#else
    constexpr bool kSub16Prefetch = false;   // not measured on NVIDIA, where it adds registers (sm_86: 73 -> 82 to 78 -> 97)
#endif
    const bool use_sub8 = NT == 256 && kCanSub8 && (n_items == 40 || n_items == 20 || n_items == 24 ||
                                     (NV16_SUB8 && (TD == 40 || kStageSplit) && n_items == 16) ||
                                     (R97_SUB8 && (TD == 10 || TD == 11 || TD == 21 || TD == 23 || TD == 42) && n_items == 16));
    const bool use_sub16 = (FIXED_IQ || NT == 256) && kCanSub16 && !use_sub8 &&
                           (n_items == 80 || n_items == 16 || n_items == 48 || (HALO_SUB512 && (n_items == 32 || n_items == 64)));
    for (int ci = (int) blockIdx.y; ci < n_total; ci += (int) gridDim.y) {
    const int g = (SKIP_HOT && cold_idx != nullptr) ? cold_idx[ci] : ci;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if constexpr (MAX_CNT < 99999) { if (e0 >= e1 || (e1 - e0) > MAX_CNT) continue; }
    else if (e0 >= e1) { if constexpr (SKIP_HOT) continue; else return; }
    if constexpr (SKIP_HOT) { if (cold_idx == nullptr && e1 - e0 > 8) continue; }
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const float sd = (TD == 40 && L.tail_off) ? ld_tail_f32(blob, L.tail_off, 2) : 1.0f;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1210
    // The sub8 pass reads two consecutive sets of 16 rows; the warp pass reads one.
    auto hint = [&](int p) {
        if constexpr (TD == 20 || TD == 42) {
            const int row = blockIdx.x * LDS_RB + 16 * p;
            if (p >= LDS_RB / 16 || row + 16 > nrow) return;
            const auto* first = blob + L.down_off + (size_t) row * L.d_row;
            for (size_t byte = tid * 128; byte < 16 * L.d_row; byte += NT * 128)
                asm volatile("prefetch.global.L1 [%0];" :: "l"(first + byte));
        }
    };
    hint(0);
    if (use_sub8) hint(1);
#endif
    for (int c0 = e0; c0 < e1; c0 += LNT) {
        const int cn = min(LNT, e1 - c0);
        __syncthreads();
        {
            const int* src = (const int*) (hq + (size_t) c0 * hb);   // the chunk's entries are contiguous
            const int words = cn * hb * 9;
            if constexpr (NV16_SUB8 && kStageSplit) {   // (NVFP4's NV16_SUB8 keeps its word copy)
                // 16-byte copies where both ends allow them (sh_raw is declared 16-byte aligned; the source is checked)
                if ((words & 3) == 0 && ((uintptr_t) src & 15u) == 0 && ((uintptr_t) sh_raw & 15u) == 0) {
                    const int4* src4 = (const int4*) src;
                    int4* dst4 = (int4*) sh_raw;
                    for (int i = tid; i < (words >> 2); i += NT) dst4[i] = src4[i];
                } else {
                    for (int i = tid; i < words; i += NT) sh_raw[i] = src[i];
                }
            } else {
                for (int i = tid; i < words; i += NT) sh_raw[i] = src[i];
            }
        }
        if constexpr (kDownQ2u) {
            if (hb <= 16) {
                for (int b = tid; b < cn * hb; b += NT) {
                    const int* u = (const int*) (hq + (size_t) c0 * hb + b)->qs;
                    int u0 = 0, u1 = 0;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        u0 = ggml_cuda_dp4a(0x01010101, u[k], u0);
                        u1 = ggml_cuda_dp4a(0x01010101, u[k + 4], u1);
                    }
                    sh_q2u[b] = make_short2((short) u0, (short) u1);
                }
            }
        }
        __syncthreads();
        const short2* q2u_ptr = (kDownQ2u && hb <= 16) ? sh_q2u : nullptr;
        if constexpr (kCanSub8) if (use_sub8) {
            // 8-lane sub-warp (4 rows/warp = 32 rows/block in 2 passes of 32 = 64 rows), 100% active lanes + hoisted load!
            const int sub_row = (tid >> 3);   // 0..31 within block
            const int slane = tid & 7;        // 0..7 within sub-warp
            for (int p = 0; p < 2; ++p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1210
                if (c0 == e0 && p == 0) { hint(2); hint(3); }
#endif
                const int r = blockIdx.x * LDS_RB + p * 32 + sub_row;
                if (r >= nrow) break;
                const uint8_t* w = blob + L.down_off + (size_t) r * L.d_row;
                auto pass8 = [&](auto ntc) {
                    constexpr int NTC = decltype(ntc)::value;
                    float s[NTC];
                    if constexpr (NV16_SUB8 && kStageSplit) {   // the IQ down rows of iq_sub64_on (n_ff 512: 16 items)
                        if (n_items == 16) {
                            int off[NTC];
#pragma unroll
                            for (int j = 0; j < NTC; ++j) off[j] = j * hb;
                            row_dot_20_sub8<TD, NTC, true, 16, kStageSplit>(w, sh, off, NTC, slane, s, nullptr, sgrid);
                            if (slane == 0) {
#pragma unroll
                                for (int j = 0; j < NTC; ++j)
                                    out[(size_t) ent_dst[c0 + j] * L.n_embd + r] = s[j];
                            }
                            return;
                        }
                    }
                    if constexpr (kSplit<TD> && (TD == 20)) {
                        if (n_items == 40) {
                            int off[NTC];
#pragma unroll
                            for (int j = 0; j < NTC; ++j) off[j] = j * hb;
                            row_dot_40_sub8<TD, NTC, true, kStageSplit>(w, sh, off, NTC, slane, s, sgrid);
                            if (slane == 0) {
#pragma unroll
                                for (int j = 0; j < NTC; ++j)
                                    out[(size_t) ent_dst[c0 + j] * L.n_embd + r] = s[j];
                            }
                            return;
                        }
                    }
                    if constexpr (kSplit<TD> && (TD == 40 || TD == 42 || (R97_SUB8 && (TD == 10 || TD == 11 || TD == 23)))) {
                        if (n_items == 20 || (((NV16_SUB8 && TD == 40) || (R97_SUB8 && (TD == 10 || TD == 11 || TD == 23 || TD == 42))) && n_items == 16)) {
                            int off[NTC];
#pragma unroll
                            for (int j = 0; j < NTC; ++j) off[j] = j * hb;
                            if constexpr ((NV16_SUB8 && TD == 40) || (R97_SUB8 && (TD == 10 || TD == 11 || TD == 23 || TD == 42))) {
                                if (n_items == 16) row_dot_20_sub8<TD, NTC, true, 16>(w, sh, off, NTC, slane, s, q2u_ptr);
                                else row_dot_20_sub8<TD, NTC, true>(w, sh, off, NTC, slane, s, q2u_ptr);
                            } else {
                                row_dot_20_sub8<TD, NTC, true>(w, sh, off, NTC, slane, s, q2u_ptr);
                            }
                            if (slane == 0) {
#pragma unroll
                                for (int j = 0; j < NTC; ++j) {
                                    float v = s[j];
                                    if constexpr (TD == 40) v *= sd;
                                    out[(size_t) ent_dst[c0 + j] * L.n_embd + r] = v;
                                }
                            }
                            return;
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NTC; ++j) s[j] = 0.0f;
                    for (int k = slane; k < n_items; k += 8) {
                        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                        if constexpr (kSplit<TD>) {
                            const auto rw = Split<TD>::template load<kStageSplit>(w, kbx, iqs, sgrid);
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                const block_q8_1* xk = sh + (size_t) j * hb + kbx * (F::qk / 32);
                                s[j] += Split<TD>::apply(rw, xk, iqs);
                            }
                        } else if constexpr (TD == 7) {
                            const auto rw = S27<7>::load(w, kbx, iqs);
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                const block_q8_1* xk = sh + (size_t) j * hb + kbx * (F::qk / 32);
                                s[j] += S27<7>::apply(rw, xk, iqs);
                            }
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        float v = subwarp_sum<8>(s[j]);
                        if (slane == 0) {
                            if constexpr (TD == 40) v *= sd;
                            out[(size_t) ent_dst[c0 + j] * L.n_embd + r] = v;
                        }
                    }
                };
                if constexpr (LNT == 16) {
                    switch (cn) {
                        case 1:  pass8(std::integral_constant<int, 1>{});  break;
                        case 2:  pass8(std::integral_constant<int, 2>{});  break;
                        case 3:  pass8(std::integral_constant<int, 3>{});  break;
                        case 4:  pass8(std::integral_constant<int, 4>{});  break;
                        case 5:  pass8(std::integral_constant<int, 5>{});  break;
                        case 6:  pass8(std::integral_constant<int, 6>{});  break;
                        case 7:  pass8(std::integral_constant<int, 7>{});  break;
                        case 8:  pass8(std::integral_constant<int, 8>{});  break;
                        case 9:  pass8(std::integral_constant<int, 9>{});  break;
                        case 10: pass8(std::integral_constant<int, 10>{}); break;
                        case 11: pass8(std::integral_constant<int, 11>{}); break;
                        case 12: pass8(std::integral_constant<int, 12>{}); break;
                        case 13: pass8(std::integral_constant<int, 13>{}); break;
                        case 14: pass8(std::integral_constant<int, 14>{}); break;
                        case 15: pass8(std::integral_constant<int, 15>{}); break;
                        default: pass8(std::integral_constant<int, 16>{}); break;
                    }
                } else {
                    switch (cn) {
                        case 1: pass8(std::integral_constant<int, 1>{}); break;
                        case 2: pass8(std::integral_constant<int, 2>{}); break;
                        case 3: pass8(std::integral_constant<int, 3>{}); break;
                        default: pass8(std::integral_constant<int, 4>{}); break;
                    }
                }
            }
            continue;
        }
        if constexpr (kSub16Prefetch && kCanSub16 && (TD == 10 || TD == 11)) if (use_sub16 && n_items == 16) {
            // A 16-item row (Q2_K / Q3_K down of an n_ff 512 expert) is one item per lane, so the 4 passes below
            // were 4 serialized DRAM round trips.  Load all 4 passes' items first, then the same per-row arithmetic
            // (0 + apply, subwarp_sum<16>, one write per row): bitwise the same outputs.
            const int sub_row = tid >> 4, t16 = tid & 15;
            const int kbx = t16 / F::ipb, iqs = F::step * (t16 % F::ipb);
            typename Split<TD>::W rw[4];
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int r = min((int) blockIdx.x * LDS_RB + p * 16 + sub_row, nrow - 1);
                rw[p] = Split<TD>::template load<kStageSplit>(blob + L.down_off + (size_t) r * L.d_row, kbx, iqs, sgrid);
            }
            auto pass16p = [&](auto ntc) {
                constexpr int NTC = decltype(ntc)::value;
#pragma unroll
                for (int p = 0; p < 4; ++p) {
                    const int r = blockIdx.x * LDS_RB + p * 16 + sub_row;
                    float s[NTC];
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        s[j] = 0.0f;
                        s[j] += Split<TD>::apply(rw[p], sh + (size_t) j * hb + kbx * (F::qk / 32), iqs);
                    }
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const float v = subwarp_sum<16>(s[j]);
                        if (t16 == 0 && r < nrow) out[(size_t) ent_dst[c0 + j] * L.n_embd + r] = v;
                    }
                }
            };
            if constexpr (LNT == 8) {
                switch (cn) {
                    case 1: pass16p(std::integral_constant<int, 1>{}); break;
                    case 2: pass16p(std::integral_constant<int, 2>{}); break;
                    case 3: pass16p(std::integral_constant<int, 3>{}); break;
                    case 4: pass16p(std::integral_constant<int, 4>{}); break;
                    case 5: pass16p(std::integral_constant<int, 5>{}); break;
                    case 6: pass16p(std::integral_constant<int, 6>{}); break;
                    case 7: pass16p(std::integral_constant<int, 7>{}); break;
                    default: pass16p(std::integral_constant<int, 8>{}); break;
                }
            } else {
                switch (cn) {
                    case 1: pass16p(std::integral_constant<int, 1>{}); break;
                    case 2: pass16p(std::integral_constant<int, 2>{}); break;
                    case 3: pass16p(std::integral_constant<int, 3>{}); break;
                    default: pass16p(std::integral_constant<int, 4>{}); break;
                }
            }
            continue;
        }
        if constexpr (kCanSub16) if (use_sub16) {
            // 16-lane sub-warp (2 rows/warp = 16 rows/pass x 4 passes = 64 rows), 100% active lanes + hoisted load!
            const int sub_row = (tid >> 4);   // 0..15 within block
            const int t16 = tid & 15;         // 0..15 within sub-warp
            for (int pass_index = 0; pass_index < LDS_RB / (NT / 16); ++pass_index) {
                const int r = blockIdx.x * LDS_RB + pass_index * (NT / 16) + sub_row;
                if (r >= nrow) break;
                const uint8_t* w = blob + L.down_off + (size_t) r * L.d_row;
                auto pass16 = [&](auto ntc) {
                    constexpr int NTC = decltype(ntc)::value;
                    if constexpr (kSplit<TD>) {
                        float s[NTC];
                        if constexpr (TD == 8) {
                            if (n_items == 80) {
                                int off[NTC];
#pragma unroll
                                for (int j = 0; j < NTC; ++j) off[j] = j * hb;
                                row_dot_80_sub16<TD, NTC, true, kStageSplit>(w, sh, off, NTC, t16, s, sgrid);
                                if (t16 == 0) {
#pragma unroll
                                    for (int j = 0; j < NTC; ++j)
                                        out[(size_t) ent_dst[c0 + j] * L.n_embd + r] = s[j];
                                }
                                return;
                            }
                        }
#pragma unroll
                        for (int j = 0; j < NTC; ++j) s[j] = 0.0f;
                        for (int k = t16; k < n_items; k += 16) {
                            const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                            const auto rw = Split<TD>::template load<kStageSplit>(w, kbx, iqs, sgrid);
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                const block_q8_1* xk = sh + (size_t) j * hb + kbx * (F::qk / 32);
                                s[j] += Split<TD>::apply(rw, xk, iqs);
                            }
                        }
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            float v = subwarp_sum<16>(s[j]);
                            if (t16 == 0) {
                                if constexpr (TD == 40) v *= sd;
                                out[(size_t) ent_dst[c0 + j] * L.n_embd + r] = v;
                            }
                        }
                    }
                };
                if constexpr (LNT == 8) {
                    switch (cn) {
                        case 1: pass16(std::integral_constant<int, 1>{}); break;
                        case 2: pass16(std::integral_constant<int, 2>{}); break;
                        case 3: pass16(std::integral_constant<int, 3>{}); break;
                        case 4: pass16(std::integral_constant<int, 4>{}); break;
                        case 5: pass16(std::integral_constant<int, 5>{}); break;
                        case 6: pass16(std::integral_constant<int, 6>{}); break;
                        case 7: pass16(std::integral_constant<int, 7>{}); break;
                        default: pass16(std::integral_constant<int, 8>{}); break;
                    }
                } else {
                    switch (cn) {
                        case 1: pass16(std::integral_constant<int, 1>{}); break;
                        case 2: pass16(std::integral_constant<int, 2>{}); break;
                        case 3: pass16(std::integral_constant<int, 3>{}); break;
                        default: pass16(std::integral_constant<int, 4>{}); break;
                    }
                }
            }
            continue;
        }
        for (int p = 0; p < LDS_RB / (2 * kWarps); ++p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1210
            if (c0 == e0) hint(p + 1);
#endif
            const int r0 = blockIdx.x * LDS_RB + p * (2 * kWarps) + warp, r1 = r0 + kWarps;
            if (r0 >= nrow) break;
            const bool two = r1 < nrow;
            const uint8_t* w0 = blob + L.down_off + (size_t) r0 * L.d_row;
            const uint8_t* w1 = blob + L.down_off + (size_t) (two ? r1 : r0) * L.d_row;
            auto pass = [&](auto ntc) {
                constexpr int NTC = decltype(ntc)::value;
                float s0[NTC], s1[NTC];
#pragma unroll
                for (int j = 0; j < NTC; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                for (int k = lane; k < n_items; k += 32) {
                    const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                    if constexpr (kSplit<TD>) {
                        const auto rw0 = Split<TD>::template load<kStageSplit>(w0, kbx, iqs, sgrid);
                        const auto rw1 = Split<TD>::template load<kStageSplit>(w1, kbx, iqs, sgrid);
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk = sh + (size_t) j * hb + kbx * (F::qk / 32);
                            s0[j] += Split<TD>::apply(rw0, xk, iqs);
                            s1[j] += Split<TD>::apply(rw1, xk, iqs);
                        }
                    } else {
#pragma unroll
                        for (int j = 0; j < NTC; ++j) {
                            const block_q8_1* xk = sh + (size_t) j * hb + kbx * (F::qk / 32);
                            const float a = F::dot(w0, xk, kbx, iqs);
                            const float b = F::dot(w1, xk, kbx, iqs);
                            s0[j] += a;
                            s1[j] += b;
                        }
                    }
                }
#pragma unroll
                for (int j = 0; j < NTC; ++j) {
                    const float a = warp_sum(s0[j]) * sd, b = warp_sum(s1[j]) * sd;
                    if (lane == 0) {
                        out[(size_t) ent_dst[c0 + j] * L.n_embd + r0] = a;
                        if (two) out[(size_t) ent_dst[c0 + j] * L.n_embd + r1] = b;
                    }
                }
            };
            switch (cn) {
                case 1: pass(std::integral_constant<int, 1>{}); break;
                case 2: pass(std::integral_constant<int, 2>{}); break;
                case 3: pass(std::integral_constant<int, 3>{}); break;
                default: pass(std::integral_constant<int, 4>{}); break;
            }
        }
    }
    if constexpr (!SKIP_HOT) break;
    }
}

// ---- 8: mode 7's gate/up with SwiGLU and the q8_1 quantization in the epilogue.  A block takes h rows
// [r0, r0 + 32): gate rows r0.. and up rows r0.. (64 weight rows, the same per-(row, entry) sums as mode 7), so
// one 32-lane warp per entry holds exactly one q8_1 block of h and runs quantize_q8_1_kernel's own code on it -
// bitwise the separate kernels' hq, two launches fewer per call.
// Hoists Split<TG>::load outside the per-entry loop (j = 0..NTC-1) so multi-token verify hits decode weights ONCE
// instead of NTC times, and supports all Unsloth K-quants, Q8_0, IQ*, Q2_0, and NVFP4 with exact tail scales.
// STRATA_GU_NT512: native_gu_fused_kernel and native_down_lds_kernel with 16 warps a block (512 threads) for the K-quant / Q8_0 experts of an n_embd 2048 model (Qwen4-35B-A3B's Unsloth GGUFs):
// the same per-row arithmetic, so the logits are bit-identical; 1 = on, 0 = off, unset = on for compute capability 12.0 and 8.9 (decode, interleaved A/B, 5 pairs each, 5/5 faster: RTX 5090 UD-Q4_K_XL +4.6 %,
// UD-Q6_K_XL +8.4 %; RTX 4090 +1.9 % / +6.1 %), off elsewhere (the other cards are not measured).  Decided per card (the card the calling thread is on).
bool gu_nt512() {
    static const int env = [] { const char* v = std::getenv("STRATA_GU_NT512"); return v == nullptr || v[0] == '\0' ? -1 : (v[0] != '0' ? 1 : 0); }();
    if (env >= 0) return env == 1;
#if defined(__HIPCC__)
    if (strata::core::kqp_amd_dec()) return false;
#endif
    static int per_dev[64];   // 0 unknown, 1 off, 2 on
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        per_dev[dev] = (major == 12 && minor == 0) || (major == 8 && minor == 9) ? 2 : 1;
    }
    return per_dev[dev] == 2;
}

[[maybe_unused]] static bool kqp_sm120_dev() {
#if !defined(__HIPCC__)
    static std::atomic<int> per_dev[64]{};   // 0 unknown, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int cur = per_dev[dev].load(std::memory_order_acquire);
    if (cur == 0) {
        int maj = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && maj >= 12;
        if (!ok) (void) cudaGetLastError();
        cur = ok ? 2 : 1;
        per_dev[dev].store(cur, std::memory_order_release);
    }
    return cur == 2;
#else
    return false;
#endif
}

__device__ __forceinline__ float rdna23_swiglu_prod(float gg, float uu) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
    return (gg / (1.0f + __expf(-gg))) * uu;
#else
    return __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
#endif
}

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
// R9700 (gfx1201) low-VGPR (<=48 VGPRs vs 181 in stock!), single-weight-read IQ3_S down kernel for n_ff=512.
// Exact 16-lane sub-warp reduction (t16 = tid & 15, kbx = t16 >> 3, iqs = 2*(t16 & 7)): 0.000000 ULP bit-identical
// to native_down_lds_kernel<21> use_sub16, with LNT=16 (9.2 KB + 4 KB sgrid = 13.3 KB LDS -> 4 CTAs/CU = 32 waves/CU!)
// and ZERO switch(cn) template explosion (1 float accumulator `v`!).
template<int MIN_CNT = 1, int MAX_CNT = 99999>
__global__ void __launch_bounds__(256, 4) native_down_iq3s_r97_kernel(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups,
    const int32_t* __restrict__ ent_dst,
    const block_q8_1* __restrict__ hq,
    NativeExpertLayout L,
    float* __restrict__ out) {
    constexpr int LNT = 16;
    constexpr int HB = 16;   // n_ff = 512 -> 512 / 32 = 16 Q8_1 blocks
    __shared__ uint32_t sgrid[1024];
    __shared__ int sh_raw[LNT * HB * 9];
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const int cnt = e1 - e0;
    if (cnt < MIN_CNT || cnt > MAX_CNT) return;
    const int tid = threadIdx.x;
    for (int i = tid; i < 512; i += 256) sgrid[i] = iq3s_grid[i];
    sgrid[512 + tid] = (uint32_t) nib_mask((uint32_t) tid);
    sgrid[768 + tid] = (uint32_t) nib_mask((uint32_t) tid >> 4);
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int nrow = (int) L.n_embd;
    const int sub_row = tid >> 4;
    const int t16 = tid & 15;
    const int kbx = t16 >> 3;         // 0 or 1 (since n_ff=512, nb=2, ipb=8 -> 16 items total!)
    const int iqs = 2 * (t16 & 7);    // Fmt<21>::step * (t16 % 8)
    const block_q8_1* sh = (const block_q8_1*) sh_raw;
    for (int c0 = e0; c0 < e1; c0 += LNT) {
        const int cn = min(LNT, e1 - c0);
        __syncthreads();
        const int* src = (const int*) (hq + (size_t) c0 * HB);
        const int nints = cn * HB * 9;
        for (int i = tid; i < nints; i += 256) sh_raw[i] = src[i];
        __syncthreads();
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const int r = blockIdx.x * LDS_RB + p * 16 + sub_row;
            if (r >= nrow) break;
            const uint8_t* w = blob + L.down_off + (size_t) r * L.d_row;
            const auto rw = Split<21>::template load<true>(w, kbx, iqs, sgrid);
#pragma unroll 1
            for (int j = 0; j < cn; ++j) {
                float v = Split<21>::apply(rw, sh + j * HB + kbx * 8, iqs);
                #if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" : "+v"(v));
#endif
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
                if (t16 == 0) out[(size_t) ent_dst[c0 + j] * L.n_embd + r] = v;
            }
        }
    }
}

// R9700 (gfx1201) low-VGPR (<=64 VGPRs vs 170 in stock!), 0-ULP bit-exact IQ3_S gate+up+SwiGLU+Q8_1 kernel for n_embd=2048.
// Exact 32-lane warp_sum addition tree via 16-lane sub-warps: lo = d(t16) + d(t16+32), hi = d(t16+16) + d(t16+48),
// s = lo + hi, then 8/4/2/1 xor-reduce -> 0.000000 ULP bit-identical to native_gu_fused_kernel<21>, LNT=8 with explicit
// scalar accumulators (0 scratch spill, 0 switch(cn) template explosion!).
// Generalized low-VGPR (<=76 VGPR vs 161), low-LDS (LNT=4 -> 14 KB LDS -> 4 CTAs/CU), 0-ULP bit-exact
// gate+up kernel for BOTH IQ3_S (TG=21, 27 layers) AND IQ3_XXS (TG=18, 7 layers).
template<int TG, int MIN_CNT = 1, int MAX_CNT = 99999, int LNT = 4>
__global__ void __launch_bounds__(256, 2) native_gu_iq3_r97_kernel(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups,
    const int32_t* __restrict__ ent_tok,
    const block_q8_1* __restrict__ xq,
    NativeExpertLayout L,
    block_q8_1* __restrict__ hq) {
    constexpr int XB = 64;   // n_embd = 2048 -> 64 Q8_1 blocks
    constexpr int SGRID_N = (TG == 21 || TG == 17) ? 1024 : 512;
    __shared__ uint32_t sgrid[SGRID_N];
    __shared__ float res[LNT][64];
    __shared__ int sx_raw[LNT * XB * 9];
    const int g = blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const int cnt = e1 - e0;
    if (cnt < MIN_CNT || cnt > MAX_CNT) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if constexpr (TG == 21) {
        for (int i = tid; i < 512; i += 256) sgrid[i] = iq3s_grid[i];
        sgrid[512 + tid] = (uint32_t) nib_mask((uint32_t) tid);
        sgrid[768 + tid] = (uint32_t) nib_mask((uint32_t) tid >> 4);
    } else if constexpr (TG == 16) {
        stage_iq2_split<256>(sgrid, iq2xxs_grid, tid, 256);
    } else if constexpr (TG == 17) {
        stage_iq2_split<512>(sgrid, iq2xs_grid, tid, 256);
    } else {
        sgrid[tid] = iq3xxs_grid[tid];
        stage_iq3xxs_masks(sgrid, tid, 256);
    }
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int hb = (int) (L.n_ff / 32);
    const int r0 = (int) blockIdx.x * 32;
    const int sub = tid >> 4;
    const int t16 = tid & 15;
    const block_q8_1* sx = (const block_q8_1*) sx_raw;
    for (int c0 = e0; c0 < e1; c0 += LNT) {
        const int cn = min(LNT, e1 - c0);
        __syncthreads();
        for (int j = 0; j < cn; ++j) {
            const int* src = (const int*) (xq + (size_t) ent_tok[c0 + j] * XB);
            for (int i = tid; i < XB * 9; i += 256) sx_raw[j * XB * 9 + i] = src[i];
        }
        __syncthreads();
#pragma unroll 1
        for (int p = 0; p < 4; ++p) {
            const int idx64 = p * 16 + sub;
            const uint8_t* w = blob + (idx64 < 32 ? (size_t) 0 : L.up_off) + (size_t) (r0 + (idx64 & 31)) * L.gu_row;
            float lo0 = 0.f, lo1 = 0.f, lo2 = 0.f, lo3 = 0.f, lo4 = 0.f, lo5 = 0.f, lo6 = 0.f, lo7 = 0.f;
            float hi0 = 0.f, hi1 = 0.f, hi2 = 0.f, hi3 = 0.f, hi4 = 0.f, hi5 = 0.f, hi6 = 0.f, hi7 = 0.f;
#pragma unroll 1
            for (int it = 0; it < 2; ++it) {
                const int k_lo = t16 + (it << 5);
                const int kbx_lo = k_lo >> 3;
                const int iqs_lo = 2 * (k_lo & 7);
                const auto rw_lo = Split<TG>::template load<true>(w, kbx_lo, iqs_lo, sgrid);
                const int xoff_lo = kbx_lo * 8;
                lo0 += Split<TG>::apply(rw_lo, sx + 0 * XB + xoff_lo, iqs_lo);
                if (cn > 1) lo1 += Split<TG>::apply(rw_lo, sx + 1 * XB + xoff_lo, iqs_lo);
                if (cn > 2) lo2 += Split<TG>::apply(rw_lo, sx + 2 * XB + xoff_lo, iqs_lo);
                if (cn > 3) lo3 += Split<TG>::apply(rw_lo, sx + 3 * XB + xoff_lo, iqs_lo);
                if constexpr (LNT > 4) {
                    if (cn > 4) lo4 += Split<TG>::apply(rw_lo, sx + 4 * XB + xoff_lo, iqs_lo);
                    if (cn > 5) lo5 += Split<TG>::apply(rw_lo, sx + 5 * XB + xoff_lo, iqs_lo);
                    if (cn > 6) lo6 += Split<TG>::apply(rw_lo, sx + 6 * XB + xoff_lo, iqs_lo);
                    if (cn > 7) lo7 += Split<TG>::apply(rw_lo, sx + 7 * XB + xoff_lo, iqs_lo);
                }

                const int k_hi = t16 + 16 + (it << 5);
                const int kbx_hi = k_hi >> 3;
                const int iqs_hi = 2 * (k_hi & 7);
                const auto rw_hi = Split<TG>::template load<true>(w, kbx_hi, iqs_hi, sgrid);
                const int xoff_hi = kbx_hi * 8;
                hi0 += Split<TG>::apply(rw_hi, sx + 0 * XB + xoff_hi, iqs_hi);
                if (cn > 1) hi1 += Split<TG>::apply(rw_hi, sx + 1 * XB + xoff_hi, iqs_hi);
                if (cn > 2) hi2 += Split<TG>::apply(rw_hi, sx + 2 * XB + xoff_hi, iqs_hi);
                if (cn > 3) hi3 += Split<TG>::apply(rw_hi, sx + 3 * XB + xoff_hi, iqs_hi);
                if constexpr (LNT > 4) {
                    if (cn > 4) hi4 += Split<TG>::apply(rw_hi, sx + 4 * XB + xoff_hi, iqs_hi);
                    if (cn > 5) hi5 += Split<TG>::apply(rw_hi, sx + 5 * XB + xoff_hi, iqs_hi);
                    if (cn > 6) hi6 += Split<TG>::apply(rw_hi, sx + 6 * XB + xoff_hi, iqs_hi);
                    if (cn > 7) hi7 += Split<TG>::apply(rw_hi, sx + 7 * XB + xoff_hi, iqs_hi);
                }
            }
            auto finish_one = [&](float lo, float hi, int j) {
                float v = __fadd_rn(lo, hi);
#if defined(__HIP_DEVICE_COMPILE__)
                asm volatile("" : "+v"(v));
#endif
#pragma unroll
                for (int o = 8; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
                if (t16 == 0) res[j][idx64] = v;
            };
            finish_one(lo0, hi0, 0);
            if (cn > 1) finish_one(lo1, hi1, 1);
            if (cn > 2) finish_one(lo2, hi2, 2);
            if (cn > 3) finish_one(lo3, hi3, 3);
            if constexpr (LNT > 4) {
                if (cn > 4) finish_one(lo4, hi4, 4);
                if (cn > 5) finish_one(lo5, hi5, 5);
                if (cn > 6) finish_one(lo6, hi6, 6);
                if (cn > 7) finish_one(lo7, hi7, 7);
            }
        }
        __syncthreads();
        if (warp < cn) {
            const float gg = res[warp][lane], uu = res[warp][32 + lane];
            const float xi = rdna23_swiglu_prod(gg, uu);
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                sum += __shfl_xor_sync(0xffffffffu, sum, o);
            }
            const float d = q8_1_finite(amax / 127.0f);
            const int8_t q = q8_1_quant(xi, d, amax);
            block_q8_1* y = hq + (size_t) (c0 + warp) * hb + blockIdx.x;
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
    }
}


// Addition 2 Milestone 5: 4-CTA/CU (LNT=16) R9700 DOWN kernel for IQ3_S (21), IQ3_XXS (18), IQ2_S (22)
// with zero-weight-reread L1/L2 fast path for hot experts (cnt = 17..32) and fused atomic weighted combine into bo_!
template<int TD, int LNT = 16, bool ATOMIC_COMBINE = false, int MIN_CNT = 1, int MAX_CNT = 99999>
__global__ void __launch_bounds__(256, (TD != 22) ? 4 : 2) native_down_iq_r97_kernel(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups,
    const int32_t* __restrict__ ent_dst,
    const int32_t* __restrict__ ent_tok,
    const float* __restrict__ ent_w,
    const block_q8_1* __restrict__ hq,
    NativeExpertLayout L,
    float* __restrict__ out) {
    constexpr int HB = 16;   // n_ff = 512 -> 16 Q8_1 blocks
    constexpr int SGRID_N = (TD == 22) ? 2048 : (TD == 21) ? 1024 : 512;
    __shared__ uint32_t sgrid[SGRID_N];
    __shared__ int sh_raw[LNT * HB * 9];
    __shared__ float sw_tok[32];
    __shared__ int32_t s_idx[32];
    const int ng = *n_groups;
    if ((int) blockIdx.y >= ng) return;
    const int tid = threadIdx.x;
    if constexpr (TD == 21) {
        for (int i = tid; i < 512; i += 256) sgrid[i] = iq3s_grid[i];
        sgrid[512 + tid] = (uint32_t) nib_mask((uint32_t) tid);
        sgrid[768 + tid] = (uint32_t) nib_mask((uint32_t) tid >> 4);
    } else if constexpr (TD == 18) {
        sgrid[tid] = iq3xxs_grid[tid];
        stage_iq3xxs_masks(sgrid, tid, 256);
    } else if constexpr (TD == 22) {
        stage_iq2_split<1024>(sgrid, iq2s_grid, tid, 256);
    }
    const int nrow = (int) L.n_embd;
    const int sub_row = tid >> 4;
    const int t16 = tid & 15;
    const int kbx = t16 >> 3;
    const int iqs = 2 * (t16 & 7);
    const block_q8_1* sh = (const block_q8_1*) sh_raw;

    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        const int cnt = e1 - e0;
        if (cnt < MIN_CNT || cnt > MAX_CNT) continue;
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        if (cnt <= LNT) {
            const int cn = cnt;
            __syncthreads();
            const int* src = (const int*) (hq + (size_t) e0 * HB);
            const int nints = cn * HB * 9;
            for (int i = tid; i < nints; i += 256) sh_raw[i] = src[i];
            if (tid < cn) {
                const int32_t dst_e = ent_dst[e0 + tid];
                if constexpr (ATOMIC_COMBINE) {
                    s_idx[tid] = ent_tok[e0 + tid];
                    sw_tok[tid] = ent_w[dst_e];
                } else {
                    s_idx[tid] = dst_e;
                }
            }
            __syncthreads();
#pragma unroll 1
            for (int p = 0; p < 4; ++p) {
                const int r = (int) blockIdx.x * LDS_RB + p * 16 + sub_row;
                if (r >= nrow) break;
                const uint8_t* w = blob + L.down_off + (size_t) r * L.d_row;
                const auto rw = Split<TD>::template load<true>(w, kbx, iqs, sgrid);
                if (cn == 1) {
                    float v = Split<TD>::apply(rw, sh + kbx * 8, iqs);
#if defined(__HIP_DEVICE_COMPILE__)
                    asm volatile("" : "+v"(v));
#endif
#pragma unroll
                    for (int o = 8; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
                    if (t16 == 0) {
                        if constexpr (ATOMIC_COMBINE) atomicAdd(&out[(size_t) s_idx[0] * L.n_embd + r], v * sw_tok[0]);
                        else out[(size_t) s_idx[0] * L.n_embd + r] = v;
                    }
                } else if (cn == 2) {
                    float v0 = Split<TD>::apply(rw, sh + 0 * HB + kbx * 8, iqs);
                    float v1 = Split<TD>::apply(rw, sh + 1 * HB + kbx * 8, iqs);
#if defined(__HIP_DEVICE_COMPILE__)
                    asm volatile("" : "+v"(v0), "+v"(v1));
#endif
#pragma unroll
                    for (int o = 8; o > 0; o >>= 1) {
                        v0 = __fadd_rn(v0, __shfl_xor_sync(0xffffffffu, v0, o));
                        v1 = __fadd_rn(v1, __shfl_xor_sync(0xffffffffu, v1, o));
                    }
                    if (t16 == 0) {
                        if constexpr (ATOMIC_COMBINE) {
                            atomicAdd(&out[(size_t) s_idx[0] * L.n_embd + r], v0 * sw_tok[0]);
                            atomicAdd(&out[(size_t) s_idx[1] * L.n_embd + r], v1 * sw_tok[1]);
                        } else {
                            out[(size_t) s_idx[0] * L.n_embd + r] = v0;
                            out[(size_t) s_idx[1] * L.n_embd + r] = v1;
                        }
                    }
                } else {
#pragma unroll 1
                    for (int j = 0; j < cn; ++j) {
                        float v = Split<TD>::apply(rw, sh + j * HB + kbx * 8, iqs);
#if defined(__HIP_DEVICE_COMPILE__)
                        asm volatile("" : "+v"(v));
#endif
#pragma unroll
                        for (int o = 8; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
                        if (t16 == 0) {
                            if constexpr (ATOMIC_COMBINE) atomicAdd(&out[(size_t) s_idx[j] * L.n_embd + r], v * sw_tok[j]);
                            else out[(size_t) s_idx[j] * L.n_embd + r] = v;
                        }
                    }
                }
            }
        } else {
            // Hot expert (cnt = 17..32): single weight read! hq for this expert is <= 18 KB (100% L1/L2 hit!).
            for (int c0 = e0; c0 < e1; c0 += 32) {
                const int cn = min(32, e1 - c0);
                __syncthreads();
                if (tid < cn) {
                    const int32_t dst_e = ent_dst[c0 + tid];
                    if constexpr (ATOMIC_COMBINE) {
                        s_idx[tid] = ent_tok[c0 + tid];
                        sw_tok[tid] = ent_w[dst_e];
                    } else {
                        s_idx[tid] = dst_e;
                    }
                }
                __syncthreads();
#pragma unroll 1
                for (int p = 0; p < 4; ++p) {
                    const int r = (int) blockIdx.x * LDS_RB + p * 16 + sub_row;
                    if (r >= nrow) break;
                    const uint8_t* w = blob + L.down_off + (size_t) r * L.d_row;
                    const auto rw = Split<TD>::template load<true>(w, kbx, iqs, sgrid);
#pragma unroll 1
                    for (int j = 0; j < cn; ++j) {
                        float v = Split<TD>::apply(rw, hq + (size_t) (c0 + j) * HB + kbx * 8, iqs);
#if defined(__HIP_DEVICE_COMPILE__)
                        asm volatile("" : "+v"(v));
#endif
#pragma unroll
                        for (int o = 8; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
                        if (t16 == 0) {
                            if constexpr (ATOMIC_COMBINE) atomicAdd(&out[(size_t) s_idx[j] * L.n_embd + r], v * sw_tok[j]);
                            else out[(size_t) s_idx[j] * L.n_embd + r] = v;
                        }
                    }
                }
            }
        }
    }
}

// Addition 2 Milestone 5: 3-CTA/CU (LNT=6 -> 19.5 KB LDS!) GU kernel with ZERO-weight-reread L1/L2 single-pass
// for ALL hot experts cnt = 7..32! Eliminates 540-900 MB wasted GU weight re-reads at T=24..32 AND lifts cold
// expert occupancy from 2 -> 3 CTAs/CU (+50% waves/CU)!
template<int TG, int LNT = 6, int MIN_CNT = 1, int MAX_CNT = 99999>
__global__ void __launch_bounds__(256, (TG == 22) ? 2 : 3) native_gu_iq_compact_r97_kernel(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups,
    const int32_t* __restrict__ ent_tok,
    const block_q8_1* __restrict__ xq,
    NativeExpertLayout L,
    block_q8_1* __restrict__ hq) {
    constexpr int XB = 64;   // n_embd = 2048 -> 64 Q8_1 blocks
    constexpr int SGRID_N = (TG == 22) ? 2048 : (TG == 21 || TG == 17) ? 1024 : 512;
    __shared__ uint32_t sgrid[SGRID_N];
    __shared__ union {
        struct {
            float res[LNT][64];
            int sx_raw[LNT * XB * 9];
        } small;                 // LNT=6: 1,536 + 13,824 = 15,360 B (+ 4,096 sgrid = 19,456 B -> 3 CTAs/CU!)
        struct {
            float res_big[32][64];  // 8,192 B
            int32_t s_tok[32];      //   128 B -> fits cleanly inside small!
        } big;
    } u;
    const int ng = *n_groups;
    if ((int) blockIdx.y >= ng) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if constexpr (TG == 21) {
        for (int i = tid; i < 512; i += 256) sgrid[i] = iq3s_grid[i];
        sgrid[512 + tid] = (uint32_t) nib_mask((uint32_t) tid);
        sgrid[768 + tid] = (uint32_t) nib_mask((uint32_t) tid >> 4);
    } else if constexpr (TG == 16) {
        stage_iq2_split<256>(sgrid, iq2xxs_grid, tid, 256);
    } else if constexpr (TG == 17) {
        stage_iq2_split<512>(sgrid, iq2xs_grid, tid, 256);
    } else if constexpr (TG == 22) {
        stage_iq2_split<1024>(sgrid, iq2s_grid, tid, 256);
    } else {
        sgrid[tid] = iq3xxs_grid[tid];
        stage_iq3xxs_masks(sgrid, tid, 256);
    }
    const int hb = (int) (L.n_ff / 32);
    const int r0 = (int) blockIdx.x * 32;
    const int sub = tid >> 4;
    const int t16 = tid & 15;
    const block_q8_1* sx = (const block_q8_1*) u.small.sx_raw;

    for (int g = (int) blockIdx.y; g < ng; g += (int) gridDim.y) {
        const int e0 = grp_start[g], e1 = grp_start[g + 1];
        const int cnt = e1 - e0;
        if (cnt < MIN_CNT || cnt > MAX_CNT) continue;
        const uint8_t* blob = (const uint8_t*) grp_ptr[g];
        if (cnt <= LNT) {
            const int cn = cnt;
            __syncthreads();
            for (int j = 0; j < cn; ++j) {
                const int* src = (const int*) (xq + (size_t) ent_tok[e0 + j] * XB);
                for (int i = tid; i < XB * 9; i += 256) u.small.sx_raw[j * XB * 9 + i] = src[i];
            }
            __syncthreads();
            if (cn == 1) {
#pragma unroll 1
                for (int p = 0; p < 4; ++p) {
                    const int idx64 = p * 16 + sub;
                    const uint8_t* w = blob + (idx64 < 32 ? (size_t) 0 : L.up_off) + (size_t) (r0 + (idx64 & 31)) * L.gu_row;
                    float lo0 = 0.f, hi0 = 0.f;
#pragma unroll 1
                    for (int it = 0; it < 2; ++it) {
                        const int k_lo = t16 + (it << 5);
                        const int kbx_lo = k_lo >> 3;
                        const int iqs_lo = 2 * (k_lo & 7);
                        const int k_hi = k_lo + 16;
                        const int kbx_hi = k_hi >> 3;
                        const int iqs_hi = 2 * (k_hi & 7);
                        const auto rw_lo = Split<TG>::template load<true>(w, kbx_lo, iqs_lo, sgrid);
                        const auto rw_hi = Split<TG>::template load<true>(w, kbx_hi, iqs_hi, sgrid);
                        lo0 += Split<TG>::apply(rw_lo, sx + kbx_lo * 8, iqs_lo);
                        hi0 += Split<TG>::apply(rw_hi, sx + kbx_hi * 8, iqs_hi);
                    }
                    float v = __fadd_rn(lo0, hi0);
#if defined(__HIP_DEVICE_COMPILE__)
                    asm volatile("" : "+v"(v));
#endif
#pragma unroll
                    for (int o = 8; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
                    if (t16 == 0) u.small.res[0][idx64] = v;
                }
            } else if (cn == 2) {
#pragma unroll 1
                for (int p = 0; p < 4; ++p) {
                    const int idx64 = p * 16 + sub;
                    const uint8_t* w = blob + (idx64 < 32 ? (size_t) 0 : L.up_off) + (size_t) (r0 + (idx64 & 31)) * L.gu_row;
                    float lo0 = 0.f, lo1 = 0.f, hi0 = 0.f, hi1 = 0.f;
#pragma unroll 1
                    for (int it = 0; it < 2; ++it) {
                        const int k_lo = t16 + (it << 5);
                        const int kbx_lo = k_lo >> 3;
                        const int iqs_lo = 2 * (k_lo & 7);
                        const int k_hi = k_lo + 16;
                        const int kbx_hi = k_hi >> 3;
                        const int iqs_hi = 2 * (k_hi & 7);
                        const auto rw_lo = Split<TG>::template load<true>(w, kbx_lo, iqs_lo, sgrid);
                        const auto rw_hi = Split<TG>::template load<true>(w, kbx_hi, iqs_hi, sgrid);
                        lo0 += Split<TG>::apply(rw_lo, sx + 0 * XB + kbx_lo * 8, iqs_lo);
                        lo1 += Split<TG>::apply(rw_lo, sx + 1 * XB + kbx_lo * 8, iqs_lo);
                        hi0 += Split<TG>::apply(rw_hi, sx + 0 * XB + kbx_hi * 8, iqs_hi);
                        hi1 += Split<TG>::apply(rw_hi, sx + 1 * XB + kbx_hi * 8, iqs_hi);
                    }
                    float v0 = __fadd_rn(lo0, hi0), v1 = __fadd_rn(lo1, hi1);
#if defined(__HIP_DEVICE_COMPILE__)
                    asm volatile("" : "+v"(v0), "+v"(v1));
#endif
#pragma unroll
                    for (int o = 8; o > 0; o >>= 1) {
                        v0 = __fadd_rn(v0, __shfl_xor_sync(0xffffffffu, v0, o));
                        v1 = __fadd_rn(v1, __shfl_xor_sync(0xffffffffu, v1, o));
                    }
                    if (t16 == 0) { u.small.res[0][idx64] = v0; u.small.res[1][idx64] = v1; }
                }
            } else {
#pragma unroll 1
                for (int p = 0; p < 4; ++p) {
                    const int idx64 = p * 16 + sub;
                    const uint8_t* w = blob + (idx64 < 32 ? (size_t) 0 : L.up_off) + (size_t) (r0 + (idx64 & 31)) * L.gu_row;
                    float lo0 = 0.f, lo1 = 0.f, lo2 = 0.f, lo3 = 0.f, lo4 = 0.f, lo5 = 0.f;
                    float hi0 = 0.f, hi1 = 0.f, hi2 = 0.f, hi3 = 0.f, hi4 = 0.f, hi5 = 0.f;
#pragma unroll 1
                    for (int it = 0; it < 2; ++it) {
                        const int k_lo = t16 + (it << 5);
                        const int kbx_lo = k_lo >> 3;
                        const int iqs_lo = 2 * (k_lo & 7);
                        const int k_hi = k_lo + 16;
                        const int kbx_hi = k_hi >> 3;
                        const int iqs_hi = 2 * (k_hi & 7);
                        const auto rw_lo = Split<TG>::template load<true>(w, kbx_lo, iqs_lo, sgrid);
                        const auto rw_hi = Split<TG>::template load<true>(w, kbx_hi, iqs_hi, sgrid);
                        const int xoff_lo = kbx_lo * 8;
                        const int xoff_hi = kbx_hi * 8;
                        lo0 += Split<TG>::apply(rw_lo, sx + 0 * XB + xoff_lo, iqs_lo);
                        lo1 += Split<TG>::apply(rw_lo, sx + 1 * XB + xoff_lo, iqs_lo);
                        lo2 += Split<TG>::apply(rw_lo, sx + 2 * XB + xoff_lo, iqs_lo);
                        if (cn > 3) lo3 += Split<TG>::apply(rw_lo, sx + 3 * XB + xoff_lo, iqs_lo);
                        if (cn > 4) lo4 += Split<TG>::apply(rw_lo, sx + 4 * XB + xoff_lo, iqs_lo);
                        if (cn > 5) lo5 += Split<TG>::apply(rw_lo, sx + 5 * XB + xoff_lo, iqs_lo);
                        hi0 += Split<TG>::apply(rw_hi, sx + 0 * XB + xoff_hi, iqs_hi);
                        hi1 += Split<TG>::apply(rw_hi, sx + 1 * XB + xoff_hi, iqs_hi);
                        hi2 += Split<TG>::apply(rw_hi, sx + 2 * XB + xoff_hi, iqs_hi);
                        if (cn > 3) hi3 += Split<TG>::apply(rw_hi, sx + 3 * XB + xoff_hi, iqs_hi);
                        if (cn > 4) hi4 += Split<TG>::apply(rw_hi, sx + 4 * XB + xoff_hi, iqs_hi);
                        if (cn > 5) hi5 += Split<TG>::apply(rw_hi, sx + 5 * XB + xoff_hi, iqs_hi);
                    }
                    auto finish_one = [&](float lo, float hi, int j) {
                        float v = __fadd_rn(lo, hi);
#if defined(__HIP_DEVICE_COMPILE__)
                        asm volatile("" : "+v"(v));
#endif
#pragma unroll
                        for (int o = 8; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
                        if (t16 == 0) u.small.res[j][idx64] = v;
                    };
                    finish_one(lo0, hi0, 0);
                    finish_one(lo1, hi1, 1);
                    finish_one(lo2, hi2, 2);
                    if (cn > 3) finish_one(lo3, hi3, 3);
                    if (cn > 4) finish_one(lo4, hi4, 4);
                    if (cn > 5) finish_one(lo5, hi5, 5);
                }
            }
            __syncthreads();
            if (warp < cn) {
                const float gg = u.small.res[warp][lane], uu = u.small.res[warp][32 + lane];
                const float xi = rdna23_swiglu_prod(gg, uu);
                float amax = fabsf(xi), sum = xi;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                    sum += __shfl_xor_sync(0xffffffffu, sum, o);
                }
                const float d = q8_1_finite(amax / 127.0f);
                const int8_t q = q8_1_quant(xi, d, amax);
                block_q8_1* y = hq + (size_t) (e0 + warp) * hb + blockIdx.x;
                y->qs[lane] = q;
                if (lane == 0) y->ds = q8_1_ds(d, sum);
            }
        } else {
            // Hot expert (cnt = 7..32): SINGLE WEIGHT READ across ALL cnt tokens!
            // xq for all <=32 tokens is <=73 KB (100% L1/L2 resident on 64 MB Infinity Cache!).
            for (int c0 = e0; c0 < e1; c0 += 32) {
                const int cn = min(32, e1 - c0);
                __syncthreads();
                if (tid < cn) u.big.s_tok[tid] = ent_tok[c0 + tid];
                __syncthreads();
#pragma unroll 1
                for (int p = 0; p < 4; ++p) {
                    const int idx64 = p * 16 + sub;
                    const uint8_t* w = blob + (idx64 < 32 ? (size_t) 0 : L.up_off) + (size_t) (r0 + (idx64 & 31)) * L.gu_row;
#pragma unroll 1
                    for (int it = 0; it < 2; ++it) {
                        const int k_lo = t16 + (it << 5);
                        const int kbx_lo = k_lo >> 3;
                        const int iqs_lo = 2 * (k_lo & 7);
                        const int k_hi = k_lo + 16;
                        const int kbx_hi = k_hi >> 3;
                        const int iqs_hi = 2 * (k_hi & 7);
                        const auto rw_lo = Split<TG>::template load<true>(w, kbx_lo, iqs_lo, sgrid);
                        const auto rw_hi = Split<TG>::template load<true>(w, kbx_hi, iqs_hi, sgrid);
                        const int xoff_lo = kbx_lo * 8;
                        const int xoff_hi = kbx_hi * 8;
#pragma unroll 1
                        for (int j = 0; j < cn; ++j) {
                            const block_q8_1* xj = xq + (size_t) u.big.s_tok[j] * XB;
                            float v = __fadd_rn(Split<TG>::apply(rw_lo, xj + xoff_lo, iqs_lo),
                                                Split<TG>::apply(rw_hi, xj + xoff_hi, iqs_hi));
#if defined(__HIP_DEVICE_COMPILE__)
                            asm volatile("" : "+v"(v));
#endif
#pragma unroll
                            for (int o = 8; o > 0; o >>= 1) v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, o));
                            if (t16 == 0) {
                                if (it == 0) u.big.res_big[j][idx64] = v;
                                else         u.big.res_big[j][idx64] = __fadd_rn(u.big.res_big[j][idx64], v);
                            }
                        }
                    }
                }
                __syncthreads();
                for (int j0 = 0; j0 < cn; j0 += 8) {
                    const int j = j0 + warp;
                    if (j < cn) {
                        const float gg = u.big.res_big[j][lane], uu = u.big.res_big[j][32 + lane];
                        const float xi = rdna23_swiglu_prod(gg, uu);
                        float amax = fabsf(xi), sum = xi;
#pragma unroll
                        for (int o = 16; o > 0; o >>= 1) {
                            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                            sum += __shfl_xor_sync(0xffffffffu, sum, o);
                        }
                        const float d = q8_1_finite(amax / 127.0f);
                        const int8_t q = q8_1_quant(xi, d, amax);
                        block_q8_1* y = hq + (size_t) (c0 + j) * hb + blockIdx.x;
                        y->qs[lane] = q;
                        if (lane == 0) y->ds = q8_1_ds(d, sum);
                    }
                }
            }
        }
    }
}

template<int MIN_CNT = 1, int MAX_CNT = 99999>
__global__ void __launch_bounds__(256, 3) native_gu_iq3s_r97_kernel(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups,
    const int32_t* __restrict__ ent_tok,
    const block_q8_1* __restrict__ xq,
    NativeExpertLayout L,
    block_q8_1* __restrict__ hq) {
    // Thin wrapper preserved for any hybrid callers; main path uses native_gu_iq3_r97_kernel<21/18, ...>.
    (void) grp_ptr; (void) grp_start; (void) n_groups; (void) ent_tok; (void) xq; (void) L; (void) hq;
}

#endif

// SKIP_HOT / NV64_SUB16: the NVIDIA paths of owner/gpu-rtxpro6000; SUB16_64: the STRATA_RDNA23 path of owner/gpu-rdna23
// (only the rdna23_active() launch sets it). Never both in one instantiation.
template<int TG, int NT = 256, bool SKIP_HOT = false, bool NV64_SUB16 = false, bool SUB16_64 = false, int LNT = LDS_NT, int MAX_CNT = 99999>
__global__ void __launch_bounds__(NT) native_gu_fused_kernel(const unsigned long long* grp_ptr_,
                                                              const int32_t* grp_start_,
                                                              const int32_t* n_groups_,
                                                              const int32_t* ent_tok_,
                                                              const block_q8_1* xq_, NativeExpertLayout L,
                                                              block_q8_1* hq_,
                                                              const int32_t* cold_idx_ = nullptr) {
    pdl_wait();
    pdl_trigger();   // wait before trigger (REVIEW-NV S4)
    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr = grp_ptr_;
    const int32_t* STRATA_PDL_RESTRICT grp_start = grp_start_;
    const int32_t* STRATA_PDL_RESTRICT n_groups = n_groups_;
    const int32_t* STRATA_PDL_RESTRICT ent_tok = ent_tok_;
    const block_q8_1* STRATA_PDL_RESTRICT xq = xq_;
    block_q8_1* STRATA_PDL_RESTRICT hq = hq_;
    const int32_t* STRATA_PDL_RESTRICT cold_idx = cold_idx_;
    using F = Fmt<TG>;
    constexpr bool kHasGrid = (TG == 16 || TG == 17 || TG == 18 || TG == 21 || TG == 22);
    static_assert(NT == 256 || (NT == 512 && (!kHasGrid || TG == 21) && TG != 40));
    constexpr int kWarps = NT / 32, kPasses = 32 / kWarps;
    // Split-bank u32 grid (IQ2_XXS=512, IQ2_XS=1024, IQ2_S=2048); IQ3_XXS/IQ3_S omit sign masks on wave32 HIP.
#if STRATA_IQ_W32
    constexpr int kGridN = kHasGrid ? (TG == 22 ? 2048 : (TG == 17) ? 1024 : (TG == 16 || TG == 21) ? 512 : 256) : 1;
#else
    constexpr int kGridN = kHasGrid ? (TG == 22 ? 2048 : (TG == 17 || TG == 21) ? 1024 : 512) : 1;
#endif
    __shared__ uint32_t sgrid[kGridN];
    __shared__ float res[LNT][64];
    constexpr bool kGuQ2u = (TG == 10 && SUB16_64);
    __shared__ short2 sx_q2u[kGuQ2u ? LNT * 64 : 1];
    // 16-byte aligned for NV64_SUB16's int4 copy; its own name, as native_gu_lds_kernel declares sx_raw without the alignment
    extern __shared__ __align__(16) int sx_raw16[];
    int* const sx_raw = sx_raw16;
    const int n_total = *n_groups;
    if ((int) blockIdx.y >= n_total) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if constexpr (!SKIP_HOT) {
        const int g0 = (int) blockIdx.y;
        if (grp_start[g0] >= grp_start[g0 + 1]) return;
    }
    if constexpr (TG == 16) {
        stage_iq2_split<256>(sgrid, iq2xxs_grid, tid, 256);
    } else if constexpr (TG == 17) {
        stage_iq2_split<512>(sgrid, iq2xs_grid, tid, 256);
    } else if constexpr (TG == 22) {
        stage_iq2_split<1024>(sgrid, iq2s_grid, tid, 256);
    } else if constexpr (TG == 18) {
        sgrid[tid] = iq3xxs_grid[tid];
#if !STRATA_IQ_W32
        stage_iq3xxs_masks(sgrid, tid, 256);
#endif
    } else if constexpr (TG == 21) {
        for (int i = tid; i < 512; i += NT) sgrid[i] = iq3s_grid[i];
#if !STRATA_IQ_W32
        if (tid < 256) {
            sgrid[512 + tid] = (uint32_t) nib_mask((uint32_t) tid);
            sgrid[768 + tid] = (uint32_t) nib_mask((uint32_t) tid >> 4);
        }
#endif
    }
    const int nb = (int) (L.n_embd / F::qk), xb = (int) (L.n_embd / 32), hb = (int) (L.n_ff / 32);
    const int r0 = blockIdx.x * 32;
    const block_q8_1* sx = (const block_q8_1*) sx_raw;
    constexpr bool kStageSplit = (TG == 16 || TG == 17 || TG == 18 || TG == 21 || TG == 22);
    for (int ci = (int) blockIdx.y; ci < n_total; ci += (int) gridDim.y) {
    const int g = (SKIP_HOT && cold_idx != nullptr) ? cold_idx[ci] : ci;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if constexpr (MAX_CNT < 99999) { if (e0 >= e1 || (e1 - e0) > MAX_CNT) continue; }
    else if (e0 >= e1) { if constexpr (SKIP_HOT) continue; else return; }
    if constexpr (SKIP_HOT) { if (cold_idx == nullptr && e1 - e0 > 8) continue; }
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const float s_gate = (TG == 40 && L.tail_off) ? ld_tail_f32(blob, L.tail_off, 0) : 1.0f;
    const float s_up   = (TG == 40 && L.tail_off) ? ld_tail_f32(blob, L.tail_off, 1) : 1.0f;
    auto wrow = [&](int i) -> const uint8_t* {   // i < 32: gate row r0 + i, else up row r0 + i - 32
        return blob + (i < 32 ? (size_t) 0 : L.up_off) + (size_t) (r0 + (i & 31)) * L.gu_row;
    };
    const int kitems = nb * F::ipb;
    const bool use_sub16 = NT == 256 && kSplit<TG> && (kitems == 80 || (NV64_SUB16 && (TG == 40 || kSub64Gu<TG>) && kitems == 64) || (SUB16_64 && (kitems == 64 || kitems == 128)));
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1210
    // The sub16 pass pairs 16 gate rows with the corresponding 16 up rows.
    auto hint = [&](int p) {
        if constexpr (TG == 16 || TG == 18 || TG == 21 || TG == 22 || TG == 23) {
            if (p >= 4) return;
            const auto* first = wrow(16 * p);
            for (size_t byte = tid * 128; byte < 16 * L.gu_row; byte += NT * 128)
                asm volatile("prefetch.global.L1 [%0];" :: "l"(first + byte));
        }
    };
    hint(0);
    if (use_sub16) hint(2);
#endif
    for (int c0 = e0; c0 < e1; c0 += LNT) {
        const int cn = min(LNT, e1 - c0);
        iq_sync_lds_w32();
        for (int j = 0; j < cn; ++j) {
            const int* src = (const int*) (xq + (size_t) ent_tok[c0 + j] * xb);
            int* dst = sx_raw + j * xb * 9;
            if constexpr (NV64_SUB16 && TG != 40) {
                // 16-byte copies where both ends allow them (the destination row too: xb * 9 words a row)
                if ((xb & 3) == 0 && ((uintptr_t) src & 15u) == 0 && ((uintptr_t) dst & 15u) == 0) {
                    const int4* src4 = (const int4*) src;
                    int4* dst4 = (int4*) dst;
                    for (int i = tid; i < (xb * 9) >> 2; i += NT) dst4[i] = src4[i];
                } else {
                    for (int i = tid; i < xb * 9; i += NT) dst[i] = src[i];
                }
            } else {
                for (int i = tid; i < xb * 9; i += NT) dst[i] = src[i];
            }
        }
        if constexpr (kGuQ2u) {
            if (xb <= 64) {
                for (int b = tid; b < cn * xb; b += NT) {
                    const int j = b / xb, bi = b % xb;
                    const int* u = (const int*) (xq + (size_t) ent_tok[c0 + j] * xb + bi)->qs;
                    int u0 = 0, u1 = 0;
#pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        u0 = ggml_cuda_dp4a(0x01010101, u[k], u0);
                        u1 = ggml_cuda_dp4a(0x01010101, u[k + 4], u1);
                    }
                    sx_q2u[b] = make_short2((short) u0, (short) u1);
                }
            }
        }
        iq_sync_lds_w32();
        const short2* gu_q2u_ptr = (kGuQ2u && xb <= 64) ? sx_q2u : nullptr;
        if (use_sub16) {
            // 16-lane sub-warp dual-row (gate+up pair): 16 pairs/pass x 2 passes = 64 rows, 100% active lanes (0 idle
            // lanes on k=64..79), halves shared activation reads, bitwise identical addition tree to warp_sum!
            const int sub = tid >> 4;
            const int t16 = tid & 15;
            for (int p = 0; p < 2; ++p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1210
                if (c0 == e0 && p == 0) { hint(1); hint(3); }
#endif
                const int i0 = p * 16 + sub;
                const int i1 = 32 + i0;
                const uint8_t* w0 = wrow(i0);
                const uint8_t* w1 = wrow(i1);
                auto pass16 = [&](auto ntc) {
                    constexpr int NTC = decltype(ntc)::value;
                    if constexpr (kSplit<TG>) {
                        int off[NTC];
#pragma unroll
                        for (int j = 0; j < NTC; ++j) off[j] = j * xb;
                        float s0[NTC], s1[NTC];
                        if constexpr (NV64_SUB16 && TG == 40) {
                            row_dot2_80_sub16<TG, NTC, true, kStageSplit, 64>(w0, w1, sx, off, NTC, t16, s0, s1,
                                                                             (const uint32_t*) sgrid);
                        } else if (kitems == 80) {
                            row_dot2_80_sub16<TG, NTC, true, kStageSplit>(w0, w1, sx, off, NTC, t16, s0, s1,
                                                                          (const uint32_t*) sgrid);
                        } else if constexpr (NV64_SUB16) {   // kSub64Gu<TG>, kitems == 64 (the branch's test)
                            row_dot2_64_sub16<TG, NTC, true, kStageSplit>(w0, w1, sx, off, NTC, t16, s0, s1,
                                                                          (const uint32_t*) sgrid);
                        } else if constexpr (SUB16_64) {
                            if (kitems == 64) {
                                row_dot2_64_sub16<TG, NTC, true, kStageSplit>(w0, w1, sx, off, NTC, t16, s0, s1,
                                                                              (const uint32_t*) sgrid, gu_q2u_ptr);
                            } else {
                                row_dot2_sub16<TG, NTC, 128, true, kStageSplit>(w0, w1, sx, off, NTC, t16, s0, s1,
                                                                                (const uint32_t*) sgrid, gu_q2u_ptr);
                            }
                        }
                        if (t16 == 0) {
#pragma unroll
                            for (int j = 0; j < NTC; ++j) { res[j][i0] = s0[j]; res[j][i1] = s1[j]; }
                        }
                    }
                };
                if constexpr (LNT == 8) {
                    switch (cn) {
                        case 1: pass16(std::integral_constant<int, 1>{}); break;
                        case 2: pass16(std::integral_constant<int, 2>{}); break;
                        case 3: pass16(std::integral_constant<int, 3>{}); break;
                        case 4: pass16(std::integral_constant<int, 4>{}); break;
                        case 5: pass16(std::integral_constant<int, 5>{}); break;
                        case 6: pass16(std::integral_constant<int, 6>{}); break;
                        case 7: pass16(std::integral_constant<int, 7>{}); break;
                        default: pass16(std::integral_constant<int, 8>{}); break;
                    }
                } else {
                    switch (cn) {
                        case 1: pass16(std::integral_constant<int, 1>{}); break;
                        case 2: pass16(std::integral_constant<int, 2>{}); break;
                        case 3: pass16(std::integral_constant<int, 3>{}); break;
                        default: pass16(std::integral_constant<int, 4>{}); break;
                    }
                }
            }
        } else {
            for (int p = 0; p < kPasses; ++p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 1210
                if (c0 == e0) hint(p + 1);
#endif
                const int i0 = p * (2 * kWarps) + warp, i1 = i0 + kWarps;
                const uint8_t* w0 = wrow(i0);
                const uint8_t* w1 = wrow(i1);
                auto pass = [&](auto ntc) {
                    constexpr int NTC = decltype(ntc)::value;
                    float s0[NTC], s1[NTC];
#pragma unroll
                    for (int j = 0; j < NTC; ++j) { s0[j] = 0.0f; s1[j] = 0.0f; }
                    for (int k = lane; k < nb * F::ipb; k += 32) {
                        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
                        if constexpr (kSplit<TG>) {
                            const auto rw0 = Split<TG>::template load<kStageSplit>(w0, kbx, iqs, (const uint32_t*) sgrid);
                            const auto rw1 = Split<TG>::template load<kStageSplit>(w1, kbx, iqs, (const uint32_t*) sgrid);
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                const block_q8_1* xk = sx + (size_t) j * xb + kbx * (F::qk / 32);
                                s0[j] += Split<TG>::apply(rw0, xk, iqs);
                                s1[j] += Split<TG>::apply(rw1, xk, iqs);
                            }
                        } else {
                            // The fallback is also instantiated for K-quant types whose DotG<TG>
                            // has no specialization (e.g. 8/12/13); use the existing Split<TG>
                            // traits, which perform the same dot arithmetic, so nvcc never forms
                            // an incomplete type here.
                            const auto rw0 = Split<TG>::load(w0, kbx, iqs, nullptr);
                            const auto rw1 = Split<TG>::load(w1, kbx, iqs, nullptr);
#pragma unroll
                            for (int j = 0; j < NTC; ++j) {
                                const block_q8_1* xk = sx + (size_t) j * xb + kbx * (F::qk / 32);
                                s0[j] += Split<TG>::apply(rw0, xk, iqs);
                                s1[j] += Split<TG>::apply(rw1, xk, iqs);
                            }
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NTC; ++j) {
                        const float a = warp_sum(s0[j]), b = warp_sum(s1[j]);
                        if (lane == 0) { res[j][i0] = a; res[j][i1] = b; }
                    }
                };
                if constexpr (LNT == 8) {
                    switch (cn) {
                        case 1: pass(std::integral_constant<int, 1>{}); break;
                        case 2: pass(std::integral_constant<int, 2>{}); break;
                        case 3: pass(std::integral_constant<int, 3>{}); break;
                        case 4: pass(std::integral_constant<int, 4>{}); break;
                        case 5: pass(std::integral_constant<int, 5>{}); break;
                        case 6: pass(std::integral_constant<int, 6>{}); break;
                        case 7: pass(std::integral_constant<int, 7>{}); break;
                        default: pass(std::integral_constant<int, 8>{}); break;
                    }
                } else {
                    switch (cn) {
                        case 1: pass(std::integral_constant<int, 1>{}); break;
                        case 2: pass(std::integral_constant<int, 2>{}); break;
                        case 3: pass(std::integral_constant<int, 3>{}); break;
                        default: pass(std::integral_constant<int, 4>{}); break;
                    }
                }
            }
        }
        iq_sync_lds_w32();
        if (warp < cn) {   // swiglu_entries_kernel + quantize_q8_1_kernel, one block of 32 h values per entry
            const float gg = res[warp][lane] * s_gate, uu = res[warp][32 + lane] * s_up;
            float xi;
            if constexpr (SUB16_64) {
                xi = rdna23_swiglu_prod(gg, uu);
            } else {
#if defined(__HIPCC__)
                xi = (gg / (1.0f + __expf(-gg))) * uu;
#else
                xi = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
#endif
            }
            const float amax = warp_max(fabsf(xi));
            const float sum = warp_sum(xi);
            const float d = q8_1_finite(amax / 127.0f);   // #606, as q8_1_store: finite blocks bit for bit
            const int8_t q = q8_1_quant(xi, d, amax);
            block_q8_1* y = hq + (size_t) (c0 + warp) * hb + blockIdx.x;
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
    }
    if constexpr (!SKIP_HOT) break;
    }
}

// dflash2-kern: Strix Halo (gfx1151) & discrete RDNA3 (gfx1100..gfx1102) take mode 8 (gate/up + SwiGLU + q8_1 in one launch,
// the group's activations + codebook grid in LDS) for the IQ/NVFP4 packs' gate/up:
//   - gfx1151 IQ3_S: gate/up -25% (IQ2_S), -8% (IQ3_XXS), -6% (IQ3_S), bitwise equal to mode 0.
//   - gfx1100 RX 7900 XT IQ2_XS: gen128 94.4 -> 96.9 tps (+2.6% decode, 128/128 bit-identical).
// STRATA_GFX1151_EXP8=0 (or STRATA_GFX11_EXP8=0 / STRATA_GFX11_DEFAULTS=0 on discrete gfx11) keeps the old layout.
bool gfx1151_exp8(int dev) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    return strata::kernels::hip_unsloth::hip_exp8_auto_enabled(dev);
#else
    (void) dev;
    return false;
#endif
}
int g_exp_mode = -1;   // native_expert_set_mode (the bench); -1 = STRATA_EXP_MODE, else the card's default
int exp_mode() {
    static const int m = [] { const char* v = std::getenv("STRATA_EXP_MODE"); return v ? std::atoi(v) : -1; }();
    if (g_exp_mode >= 0) return g_exp_mode;
    if (m >= 0) return m;
#if defined(STRATA_HIP_GFX906)
    return kExpModeDefault;
#else
    // Mode 8 keeps the grid and the group's activations in shared memory with SwiGLU + q8_1 fused.  Volta can opt in;
    // GB10 takes it with the sm_121 defaults (IQ3_S, fixed 512-token MTP workload, 8 balanced pairs: decode +11.7%
    // paired median, 6/8 wins, identical output).  Every other CUDA card keeps the CUDA layout.
    static int per_dev[64];   // 0 unknown, else mode + 1
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return kExpModeDefault;
    if (!per_dev[dev] && (gfx1151_exp8(dev) || strata::core::rdna23_active_for(dev) || strata::core::r9700_q4_active())) per_dev[dev] = 1 + 8;
    if (!per_dev[dev]) {
        int major = 0, minor = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        const char* sm70 = std::getenv("STRATA_SM70_TABLE");   // PR 1401: Volta's mode 8 is opt-in until confirmed on a V100
        // Pascal GP100 (sm_60): mode 8 too, on by default (Tesla P100: bitwise equal on the model's layers, the down
        // projection 116 -> 94 us and IQ3_S gate/up 360 -> 229 us in a 28-group VRAM call); STRATA_SM60_TABLE=0 keeps the CUDA layout
        const char* sm60 = std::getenv("STRATA_SM60_TABLE");
        const bool p100 = major == 6 && minor == 0 && (sm60 == nullptr || std::atoi(sm60) != 0);
        // Pascal with dp4a (sm_61): mode 8 as well, on by default (Tesla P40, native_expert_bench on the IQ3_S pack's
        // layers, an 18-group call at 2 tokens: IQ3_S 390 -> 255 us, IQ3_XXS 345 -> 252 us, IQ2_S 290 -> 238 us,
        // IQ4_XS 328 -> 261 us, bitwise equal); STRATA_SM61_TABLE=0 keeps the CUDA layout
        const char* sm61 = std::getenv("STRATA_SM61_TABLE");
        const bool p40 = major == 6 && minor == 1 && (sm61 == nullptr || std::atoi(sm61) != 0);
        const char* sm121 = std::getenv("STRATA_SM121_PERF");
        const bool gb10 = strata::is_sm121(major, minor) && !strata::qwen_defaults_026() &&
                          (sm121 == nullptr || std::atoi(sm121) != 0);
        // Turing (sm_75): mode 4 (native_expert_bench, real Q2_0 rows of Flash-Next, bitwise equal to mode 0 on an RTX
        // 2080 Ti: 10 experts x 1 entry 47.3 -> 41.4 us, 30 x 1 120.2 -> 100.2 us); the down projection keeps the CUDA
        // layout in windows of 4+ tokens (sm75_down_em below).  STRATA_SM75_EXP=0 keeps the CUDA layout.
        // (off unless STRATA_SM75_PERF=1; STRATA_SM75_EXP=0 / 1 forces it off / on)
        const bool turing = strata::sm75_switch("STRATA_SM75_EXP", major, minor);
        const bool kqp_sm80_tc = (major >= 8) && (strata::core::kqp_parallel_active() || strata::core::kqp_cuda_active());
        per_dev[dev] = 1 + ((major == 7 && minor < 5 && sm70 != nullptr && std::atoi(sm70) != 0) || p100 || p40 || gb10 || kqp_sm80_tc ? 8 : turing ? 4 : kExpModeDefault);
    }
    return per_dev[dev] - 1;
#endif
}
#endif
int g_exp_phase = 0;   // the bench: 0 all, 1 gate/up + swiglu + quantize only, 2 down only, 3 gate/up only
#if STRATA_EXP_LAYOUTS && !defined(__HIPCC__)
// The down projection's mode on Turing's default: mode 4 is slower than the CUDA layout once groups have 3+ entries
// (12 x 3: 36.5 -> 40.8 us, 16 x 4: 56.9 -> 68.9) - windows of 4+ tokens (cap_groups > 30) keep mode 0 there.
int sm75_down_em(int em0, int64_t cap_groups) {
    if (em0 != 4 || g_exp_mode >= 0 || std::getenv("STRATA_EXP_MODE") != nullptr || cap_groups <= 30) return em0;
    int dev = 0, major = 0, minor = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return em0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    return strata::is_sm75(major, minor) ? 0 : em0;
}
#else
int sm75_down_em(int em0, int64_t) { return em0; }
#endif

void native_expert_set_mode(int mode, int phase) {
#if STRATA_EXP_LAYOUTS
    g_exp_mode = mode;
#else
    (void) mode;
#endif
    g_exp_phase = phase;
}

