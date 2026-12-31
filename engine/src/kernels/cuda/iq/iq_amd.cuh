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
    if (e0 >= e1) return;
    if (blob == nullptr) {
        iq_record_null_expert();
        const int rpb = (MODE == 1) ? 4 : (MODE == 4) ? 32 : 16;
        iq_zero_gu_rows(gate, up, (int) L.n_ff, (int) blockIdx.x * rpb, rpb, e0, e1, threadIdx.x, 256);
        return;
    }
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
    if (e0 >= e1) return;
    if (blob == nullptr) {
        iq_record_null_expert();
        const int rpb = (MODE == 1) ? 4 : (MODE == 4) ? 32 : 16;
        iq_zero_down_rows(out, ent_dst, (int) L.n_embd, (int) blockIdx.x * rpb, rpb, e0, e1, threadIdx.x, 256);
        return;
    }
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
        const int u0 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 0);
        const int u1 = get_int_b4(bq8_1[iqs / 2].qs, l0 + 1);
#if defined(STRATA_Q4_LITE) && defined(STRATA_HIP_GFX906) && !STRATA_IQ_W32
        if constexpr (SG == 1) {
            // gfx906 (PR #11512): read the two 4-byte sign masks of the 7-bit sign field from grid[256 + v] / grid[384 + v]
            // (stage_iq3xxs_masks, as the down kernel's Split<18>::load<true> does) instead of unpacking them
            // per weight block: 2 lookups + 2 dp4a instead of unpack_ksigns + 2 nib_mask + 4 dp4a. Every
            // iq3xxs_grid byte is >= 4, so (g ^ ml) + (ml & 0x01010101) negates a byte without carrying into
            // the next one: the same bytes as (g ^ m) - m below, the same order, bitwise the same sum.
            const uint32_t v = (aux32 >> (7 * l0 / 2)) & 0x7Fu;
            const uint32_t ml = grid[256 + v], mh = grid[384 + v];
            sumi = STRATA_DP4A((int) ((grid_pos.x ^ ml) + (ml & 0x01010101u)), u0, sumi);
            sumi = STRATA_DP4A((int) ((grid_pos.y ^ mh) + (mh & 0x01010101u)), u1, sumi);
        } else
#endif
        {
            const uint32_t signs = unpack_ksigns(aux32 >> (7 * l0 / 2));
            if constexpr (SG == 1) {
                const int m0 = nib_mask(signs), m1 = nib_mask(signs >> 4);
                sumi = STRATA_DP4A(grid_pos.x ^ m0, u0, sumi);
                sumi = STRATA_DP4A(grid_pos.y ^ m1, u1, sumi);
                sumi -= STRATA_DP4A(m1, u1, STRATA_DP4A(m0, u0, 0));
            } else {
                const int signs0 = __vcmpne4(signs & 0x08040201, 0);
                const int grid_l = __vsub4(grid_pos.x ^ signs0, signs0);
                const int signs1 = __vcmpne4(signs & 0x80402010, 0);
                const int grid_h = __vsub4(grid_pos.y ^ signs1, signs1);
                sumi = STRATA_DP4A(grid_l, u0, sumi);
                sumi = STRATA_DP4A(grid_h, u1, sumi);
            }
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
#if defined(STRATA_Q4_LITE) && defined(STRATA_HIP_GFX906) && !STRATA_IQ_W32
    // IQ3_XXS with one token per lane (SG = 1): DotG<18, 1> reads the sign-mask tables that
    // stage_iq3xxs_masks writes right after the 256 codebook words (the down kernel's Split<18> layout).
    constexpr bool kStageSigns = (TG == 18 && SG == 1);
#else
    constexpr bool kStageSigns = false;
#endif
    __shared__ GT sgrid[GridOf<TG>::N + (kStageSigns ? 256 : 0)];
    extern __shared__ int sx_raw[];   // LDS_NT tokens x xb blocks of q8_1 (36 bytes = 9 ints each)
    const int g = blockIdx.y;
    if (g >= *n_groups) return;       // uniform over the block
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const GT* gsrc = GridOf<TG>::src();
    for (int i = tid; i < GridOf<TG>::N; i += 256) sgrid[i] = gsrc[i];
    if constexpr (kStageSigns) stage_iq3xxs_masks((uint32_t*) sgrid, tid, 256);
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int nb = (int) (L.n_embd / F::qk), xb = (int) (L.n_embd / 32);
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if (e0 >= e1) return;
    if (blob == nullptr) {
        iq_record_null_expert();
        iq_zero_gu_rows(gate, up, (int) L.n_ff, (int) blockIdx.x * LDS_RB, LDS_RB, e0, e1, tid, 256);
        return;
    }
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
template<int TD, int NT = 256, bool SKIP_HOT = false, bool NV16_SUB8 = false, bool HALO_SUB512 = false, int LNT = LDS_NT, bool R97_SUB8 = false, int MAX_CNT = 99999, bool FIXED_IQ = false, bool NVFP4_FAST = false>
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
    constexpr bool kLoadFast = kStageSplit || (TD == 40 && NVFP4_FAST);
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
    if (blob == nullptr) {
        iq_record_null_expert();
        iq_zero_down_rows(out, ent_dst, nrow, (int) blockIdx.x * LDS_RB, LDS_RB, e0, e1, tid, NT);
        continue;
    }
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
                                if (n_items == 16) row_dot_20_sub8<TD, NTC, true, 16, kLoadFast>(w, sh, off, NTC, slane, s, q2u_ptr);
                                else row_dot_20_sub8<TD, NTC, true, 20, kLoadFast>(w, sh, off, NTC, slane, s, q2u_ptr);
                            } else {
                                row_dot_20_sub8<TD, NTC, true, 20, kLoadFast>(w, sh, off, NTC, slane, s, q2u_ptr);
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
                            const auto rw = Split<TD>::template load<kLoadFast>(w, kbx, iqs, sgrid);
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
                            const auto rw = Split<TD>::template load<kLoadFast>(w, kbx, iqs, sgrid);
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
                        const auto rw0 = Split<TD>::template load<kLoadFast>(w0, kbx, iqs, sgrid);
                        const auto rw1 = Split<TD>::template load<kLoadFast>(w1, kbx, iqs, sgrid);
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


// Addition 2 Milestone 5 + X6.3: 4-CTA/CU (LNT=16) R9700 DOWN kernel for IQ3_S (21), IQ3_XXS (18), IQ2_S (22),
// Q2_K (10), Q3_K (11), Q4_K (12), Q5_K (13), IQ4_XS (23) with zero-weight-reread L1/L2 fast path for hot experts
// (cnt = 17..32) and fused atomic weighted combine into bo_!
template<int TD, int LNT = 16, bool ATOMIC_COMBINE = false, int MIN_CNT = 1, int MAX_CNT = 99999>
__global__ void __launch_bounds__(256, (TD != 22 && TD != 12 && TD != 13) ? 4 : 2) native_down_iq_r97_kernel(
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
    constexpr int kIpb = Fmt<TD>::ipb;
    constexpr int kStep = Fmt<TD>::step;
    constexpr int kNK = (2 * kIpb) / 16;   // 1 for ipb=8 (IQ3_S/IQ3_XXS/IQ2_S/Q2_K/Q3_K/IQ4_XS), 2 for ipb=16 (Q4_K/Q5_K)
    static_assert(Fmt<TD>::qk == 256 && (kNK == 1 || kNK == 2), "native_down_iq_r97_kernel supports 256-val super-blocks with ipb 8 or 16");
    constexpr int SGRID_N = (TD == 22) ? 2048 : (TD == 21) ? 1024 : (TD == 18) ? 512 : 1;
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
    const int kbx = (kNK == 1) ? (t16 >> 3) : 0;
    const int iqs = (kNK == 1) ? (kStep * (t16 & 7)) : (kStep * t16);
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
                const auto rw0 = Split<TD>::template load<true>(w, kbx, iqs, sgrid);
                typename Split<TD>::W rw1{};
                if constexpr (kNK == 2) rw1 = Split<TD>::template load<true>(w, 1, iqs, sgrid);
                auto dot_row = [&](const block_q8_1* xrow) -> float {
                    if constexpr (kNK == 1) return Split<TD>::apply(rw0, xrow + kbx * 8, iqs);
                    else return __fadd_rn(Split<TD>::apply(rw0, xrow, iqs), Split<TD>::apply(rw1, xrow + 8, iqs));
                };
                if (cn == 1) {
                    float v = dot_row(sh);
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
                    float v0 = dot_row(sh + 0 * HB);
                    float v1 = dot_row(sh + 1 * HB);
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
                        float v = dot_row(sh + j * HB);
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
                    const auto rw0 = Split<TD>::template load<true>(w, kbx, iqs, sgrid);
                    typename Split<TD>::W rw1{};
                    if constexpr (kNK == 2) rw1 = Split<TD>::template load<true>(w, 1, iqs, sgrid);
#pragma unroll 1
                    for (int j = 0; j < cn; ++j) {
                        const block_q8_1* xrow = hq + (size_t) (c0 + j) * HB;
                        float v;
                        if constexpr (kNK == 1) v = Split<TD>::apply(rw0, xrow + kbx * 8, iqs);
                        else v = __fadd_rn(Split<TD>::apply(rw0, xrow, iqs), Split<TD>::apply(rw1, xrow + 8, iqs));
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
// (only the rdna23_active() launch sets it). Never both in one instantiation. COPY16 (#10584, HIP with SUB16_64):
// 16-byte activation and codebook copies (bitwise identical output).
template<int TG, int NT = 256, bool SKIP_HOT = false, bool NV64_SUB16 = false, bool SUB16_64 = false, int LNT = LDS_NT, int MAX_CNT = 99999, bool NVFP4_FAST = false, bool COPY16 = false>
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
    if constexpr (COPY16 && (TG == 17 || TG == 22)) {
        stage_iq2_split16<(TG == 17 ? 512 : 1024)>(sgrid, TG == 17 ? iq2xs_grid : iq2s_grid, tid, NT);
    } else if constexpr (COPY16 && TG == 21 && STRATA_IQ_W32) {
        if ((((uintptr_t) sgrid | (uintptr_t) iq3s_grid) & 15u) == 0) {
            for (int i = tid; i < 512 / 4; i += NT) ((int4*) sgrid)[i] = ((const int4*) iq3s_grid)[i];
        } else {
            for (int i = tid; i < 512; i += NT) sgrid[i] = iq3s_grid[i];
        }
    } else if constexpr (TG == 16) {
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
    constexpr bool kLoadFast = kStageSplit || (TG == 40 && NVFP4_FAST);
    for (int ci = (int) blockIdx.y; ci < n_total; ci += (int) gridDim.y) {
    const int g = (SKIP_HOT && cold_idx != nullptr) ? cold_idx[ci] : ci;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    if constexpr (MAX_CNT < 99999) { if (e0 >= e1 || (e1 - e0) > MAX_CNT) continue; }
    else if (e0 >= e1) { if constexpr (SKIP_HOT) continue; else return; }
    if constexpr (SKIP_HOT) { if (cold_idx == nullptr && e1 - e0 > 8) continue; }
    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    if (blob == nullptr) {
        iq_record_null_expert();
        iq_zero_hq_tile(hq, hb, (int) blockIdx.x, e0, e1, tid, NT);
        continue;
    }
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
            if constexpr ((NV64_SUB16 && TG != 40) || COPY16) {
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
                            row_dot2_80_sub16<TG, NTC, true, kLoadFast, 64>(w0, w1, sx, off, NTC, t16, s0, s1,
                                                                            (const uint32_t*) sgrid);
                        } else if (kitems == 80) {
                            row_dot2_80_sub16<TG, NTC, true, kLoadFast>(w0, w1, sx, off, NTC, t16, s0, s1,
                                                                        (const uint32_t*) sgrid);
                        } else if constexpr (NV64_SUB16) {   // kSub64Gu<TG>, kitems == 64 (the branch's test)
                            row_dot2_64_sub16<TG, NTC, true, kLoadFast>(w0, w1, sx, off, NTC, t16, s0, s1,
                                                                        (const uint32_t*) sgrid);
                        } else if constexpr (SUB16_64) {
                            if (kitems == 64) {
                                row_dot2_64_sub16<TG, NTC, true, kLoadFast>(w0, w1, sx, off, NTC, t16, s0, s1,
                                                                            (const uint32_t*) sgrid, gu_q2u_ptr);
                            } else {
                                row_dot2_sub16<TG, NTC, 128, true, kLoadFast>(w0, w1, sx, off, NTC, t16, s0, s1,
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
                            const auto rw0 = Split<TG>::template load<kLoadFast>(w0, kbx, iqs, (const uint32_t*) sgrid);
                            const auto rw1 = Split<TG>::template load<kLoadFast>(w1, kbx, iqs, (const uint32_t*) sgrid);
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

#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__)
// Opt-in 0-ULP persistent single-launch GU->SwiGLU->Q8_1->Down for NVFP4 decode (STRATA_IQ_NVFP4_FUSED_GUD=1,
// default 0, STACK:0 LOCAL:0, compatible with STRATA_IQ_NVFP4_FAST_UNPACK=1).
// Eliminates 40 GU->Down grid barriers per window using per-expert atomic completion counters and a
// completion-order ready queue. Provably deadlock-free for any grid size (all GU units are claimed and executed
// unconditionally before any CTA enters the Down phase) AND capped at max resident blocks on the device.
constexpr int kNvfp4FusedGudMaxGroups = 256;

bool iq_nvfp4_fused_gud_on() {
    const char* v = std::getenv("STRATA_IQ_NVFP4_FUSED_GUD");
    return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
}

__device__ __forceinline__ unsigned gud_ld_acq_u32(const unsigned* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    unsigned v;
    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#else
    const unsigned v = *reinterpret_cast<const volatile unsigned*>(p);
    __threadfence();
    return v;
#endif
}

__device__ __forceinline__ void gud_st_rel_u32(unsigned* p, unsigned v) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p), "r"(v) : "memory");
#else
    __threadfence();
    *reinterpret_cast<volatile unsigned*>(p) = v;
#endif
}

__device__ __forceinline__ unsigned gud_atom_add_acq_rel_u32(unsigned* p, unsigned val) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    unsigned old;
    asm volatile("atom.acq_rel.gpu.global.add.u32 %0, [%1], %2;" : "=r"(old) : "l"(p), "r"(val) : "memory");
    return old;
#else
    __threadfence();
    const unsigned old = atomicAdd(p, val);
    __threadfence();
    return old;
#endif
}

template <int XB, int KITEMS_GU, bool NVFP4_FAST, int NTC>
__device__ __forceinline__ void nvfp4_fused_gud_gu_pass(
    const uint8_t* __restrict__ w0, const uint8_t* __restrict__ w1,
    const block_q8_1* __restrict__ sx, int t16, int i0, int i1, float (&res)[LDS_NT][64]) {
    int off[NTC];
#pragma unroll
    for (int j = 0; j < NTC; ++j) off[j] = j * XB;
    float s0[NTC], s1[NTC];
    row_dot2_80_sub16<40, NTC, true, NVFP4_FAST, KITEMS_GU>(w0, w1, sx, off, NTC, t16, s0, s1, nullptr);
    if (t16 == 0) {
#pragma unroll
        for (int j = 0; j < NTC; ++j) { res[j][i0] = s0[j]; res[j][i1] = s1[j]; }
    }
}

template <int N_EMBD, int HB, int KITEMS_DN, bool NVFP4_FAST, int NTC>
__device__ __forceinline__ void nvfp4_fused_gud_dn_pass(
    const uint8_t* __restrict__ w, const block_q8_1* __restrict__ sx,
    const int32_t* __restrict__ ent_dst_c0, int r, int slane, float sd, float* __restrict__ out) {
    int off[NTC];
#pragma unroll
    for (int j = 0; j < NTC; ++j) off[j] = j * HB;
    float s[NTC];
    row_dot_20_sub8<40, NTC, true, KITEMS_DN, NVFP4_FAST>(w, sx, off, NTC, slane, s, nullptr);
    if (slane == 0) {
#pragma unroll
        for (int j = 0; j < NTC; ++j) {
            out[(size_t) ent_dst_c0[j] * N_EMBD + r] = s[j] * sd;
        }
    }
}

template <int N_EMBD, int N_FF, bool NVFP4_FAST>
__global__ void __launch_bounds__(256, 2) native_nvfp4_fused_gud_kernel(
    const unsigned long long* grp_ptr_, const int32_t* grp_start_, const int32_t* n_groups_,
    const int32_t* ent_dst_, const int32_t* ent_tok_, const block_q8_1* xq_, NativeExpertLayout L,
    block_q8_1* hq_, float* out_, unsigned* ctrl_, int cap_g) {
    static_assert((N_EMBD == 2048 && N_FF == 512) || (N_EMBD == 2560 && N_FF == 640),
                  "native_nvfp4_fused_gud_kernel: supported NVFP4 decode geometries");
    constexpr int XB = N_EMBD / 32;
    constexpr int HB = N_FF / 32;
    constexpr int N_GU_TILES = N_FF / 32;
    constexpr int N_DN_TILES = (N_EMBD + LDS_RB - 1) / LDS_RB;
    constexpr int KITEMS_GU = (N_EMBD / 64) * 2;
    constexpr int KITEMS_DN = (N_FF / 64) * 2;

    pdl_wait();
    const int tid = threadIdx.x;

    __shared__ alignas(16) int s_act[LDS_NT * XB * 9];
    __shared__ float res[LDS_NT][64];
    __shared__ int s_n_active;
    __shared__ int s_g;
    __shared__ int s_tile;
    __shared__ int s_e0;
    __shared__ int s_e1;
    __shared__ const uint8_t* s_blob;
    __shared__ float s_sc0;
    __shared__ float s_sc1;
    __shared__ int s_last_cta;

    if (tid == 0) s_n_active = min(*n_groups_, cap_g);
    __syncthreads();
    if (s_n_active <= 0) {
        pdl_trigger();
        return;
    }

    const block_q8_1* const sx = reinterpret_cast<const block_q8_1*>(s_act);

    // Phase 1: Gate/Up + SwiGLU + Q8_1 (unconditional, zero cross-CTA waits -> guarantees forward progress).
    {
        int cached_gu_g = -1;
        for (;;) {
            if (tid == 0) {
                const unsigned u = atomicAdd(&ctrl_[0], 1u);
                const unsigned n_gu = (unsigned) s_n_active * (unsigned) N_GU_TILES;
                if (u >= n_gu) {
                    s_g = -1;
                } else {
                    const int g = (int) (u / (unsigned) N_GU_TILES);
                    const int gx = (int) (u - (unsigned) g * (unsigned) N_GU_TILES);
                    const int e0 = grp_start_[g];
                    const int e1 = grp_start_[g + 1];
                    s_g = g;
                    s_tile = gx;
                    s_e0 = e0;
                    s_e1 = e1;
                    if (e0 < e1) {
                        const uint8_t* b = (const uint8_t*) grp_ptr_[g];
                        s_blob = b;
                        s_sc0 = L.tail_off ? ld_tail_f32(b, L.tail_off, 0) : 1.0f;
                        s_sc1 = L.tail_off ? ld_tail_f32(b, L.tail_off, 1) : 1.0f;
                    }
                }
            }
            __syncthreads();
            if (s_g < 0) break;

            if (s_e0 < s_e1) {
                const int e0 = s_e0;
                const int e1 = s_e1;
                const bool fit_one = (e1 - e0) <= LDS_NT;

                for (int c0 = e0; c0 < e1; c0 += LDS_NT) {
                    const int cn = min(LDS_NT, e1 - c0);
                    if (!(fit_one && cached_gu_g == s_g)) {
                        if (c0 > e0) __syncthreads();
                        const block_q8_1* STRATA_PDL_RESTRICT xq = xq_;
                        const int32_t* STRATA_PDL_RESTRICT ent_tok = ent_tok_;
                        for (int j = 0; j < cn; ++j) {
                            const int* src = (const int*) (xq + (size_t) ent_tok[c0 + j] * XB);
                            int* dst = s_act + j * XB * 9;
                            for (int i = tid; i < XB * 9; i += 256) dst[i] = src[i];
                        }
                        __syncthreads();
                        cached_gu_g = fit_one ? s_g : -1;
                    }
                    const uint8_t* const blob = s_blob;
                    const int r0 = s_tile * 32;
                    const int sub = tid >> 4;
                    const int t16 = tid & 15;
#pragma unroll 1
                    for (int p = 0; p < 2; ++p) {
                        const int i0 = p * 16 + sub;
                        const int i1 = 32 + i0;
                        const uint8_t* w0 = blob + (size_t) (r0 + i0) * L.gu_row;
                        const uint8_t* w1 = blob + L.up_off + (size_t) (r0 + i0) * L.gu_row;
                        switch (cn) {
                            case 1: nvfp4_fused_gud_gu_pass<XB, KITEMS_GU, NVFP4_FAST, 1>(w0, w1, sx, t16, i0, i1, res); break;
                            case 2: nvfp4_fused_gud_gu_pass<XB, KITEMS_GU, NVFP4_FAST, 2>(w0, w1, sx, t16, i0, i1, res); break;
                            case 3: nvfp4_fused_gud_gu_pass<XB, KITEMS_GU, NVFP4_FAST, 3>(w0, w1, sx, t16, i0, i1, res); break;
                            default: nvfp4_fused_gud_gu_pass<XB, KITEMS_GU, NVFP4_FAST, 4>(w0, w1, sx, t16, i0, i1, res); break;
                        }
                    }
                    __syncthreads();
                    const int warp = tid >> 5;
                    if (warp < cn) {
                        const int lane = tid & 31;
                        const float gg = res[warp][lane] * s_sc0;
                        const float uu = res[warp][32 + lane] * s_sc1;
                        const float xi = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
                        const float amax = warp_max(fabsf(xi));
                        const float sum = warp_sum(xi);
                        const float d = q8_1_finite(amax / 127.0f);
                        const int8_t q = q8_1_quant(xi, d, amax);
                        block_q8_1* y = hq_ + (size_t) (c0 + warp) * HB + s_tile;
                        y->qs[lane] = q;
                        if (lane == 0) y->ds = q8_1_ds(d, sum);
                    }
                }
                __threadfence();
            }
            __syncthreads();
            // Release all hq writes of this GU tile; last GU tile for expert g publishes g into ready_grp[].
            if (tid == 0) {
                unsigned* const gu_done = ctrl_ + 4;
                unsigned* const ready_grp = ctrl_ + 4 + kNvfp4FusedGudMaxGroups;
                const unsigned prev = gud_atom_add_acq_rel_u32(&gu_done[s_g], 1u);
                if (prev == (unsigned) (N_GU_TILES - 1)) {
                    const unsigned slot = atomicAdd(&ctrl_[2], 1u);
                    gud_st_rel_u32(&ready_grp[slot], (unsigned) (s_g + 1));
                }
            }
        }
    }
    __syncthreads();

    // Phase 2: Down projection. Reached only once all n_gu GU units are already assigned to resident Phase-1 CTAs.
    {
        int cached_dn_g = -1;
        for (;;) {
            if (tid == 0) {
                const unsigned v = atomicAdd(&ctrl_[1], 1u);
                const unsigned n_dn = (unsigned) s_n_active * (unsigned) N_DN_TILES;
                if (v >= n_dn) {
                    s_g = -1;
                } else {
                    const unsigned slot = v / (unsigned) N_DN_TILES;
                    const int dx = (int) (v - slot * (unsigned) N_DN_TILES);
                    const unsigned* const ready_grp = ctrl_ + 4 + kNvfp4FusedGudMaxGroups;
                    unsigned rg_plus1 = gud_ld_acq_u32(&ready_grp[slot]);
                    while (rg_plus1 == 0u) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
                        __nanosleep(32);
#endif
                        rg_plus1 = gud_ld_acq_u32(&ready_grp[slot]);
                    }
                    const int g = (int) rg_plus1 - 1;
                    const int e0 = grp_start_[g];
                    const int e1 = grp_start_[g + 1];
                    s_g = g;
                    s_tile = dx;
                    s_e0 = e0;
                    s_e1 = e1;
                    if (e0 < e1) {
                        const uint8_t* b = (const uint8_t*) grp_ptr_[g];
                        s_blob = b;
                        s_sc0 = L.tail_off ? ld_tail_f32(b, L.tail_off, 2) : 1.0f;
                    }
                }
            }
            __syncthreads();
            if (s_g < 0) break;

            if (s_e0 < s_e1) {
                const int e0 = s_e0;
                const int e1 = s_e1;
                const bool fit_one = (e1 - e0) <= LDS_NT;

                for (int c0 = e0; c0 < e1; c0 += LDS_NT) {
                    const int cn = min(LDS_NT, e1 - c0);
                    if (!(fit_one && cached_dn_g == s_g)) {
                        if (c0 > e0) __syncthreads();
                        const int* src = (const int*) (hq_ + (size_t) c0 * HB);
                        const int words = cn * HB * 9;
                        for (int i = tid; i < words; i += 256) s_act[i] = __ldcg(src + i);
                        __syncthreads();
                        cached_dn_g = fit_one ? s_g : -1;
                    }
                    const uint8_t* const blob = s_blob;
                    const int dx = s_tile;
                    const int sub_row = tid >> 3;
                    const int slane = tid & 7;
                    const int32_t* const ent_dst_c0 = ent_dst_ + c0;
#pragma unroll 1
                    for (int p = 0; p < 2; ++p) {
                        const int r = dx * LDS_RB + p * 32 + sub_row;
                        if (r >= N_EMBD) break;
                        const uint8_t* w = blob + L.down_off + (size_t) r * L.d_row;
                        switch (cn) {
                            case 1: nvfp4_fused_gud_dn_pass<N_EMBD, HB, KITEMS_DN, NVFP4_FAST, 1>(w, sx, ent_dst_c0, r, slane, s_sc0, out_); break;
                            case 2: nvfp4_fused_gud_dn_pass<N_EMBD, HB, KITEMS_DN, NVFP4_FAST, 2>(w, sx, ent_dst_c0, r, slane, s_sc0, out_); break;
                            case 3: nvfp4_fused_gud_dn_pass<N_EMBD, HB, KITEMS_DN, NVFP4_FAST, 3>(w, sx, ent_dst_c0, r, slane, s_sc0, out_); break;
                            default: nvfp4_fused_gud_dn_pass<N_EMBD, HB, KITEMS_DN, NVFP4_FAST, 4>(w, sx, ent_dst_c0, r, slane, s_sc0, out_); break;
                        }
                    }
                }
            }
            __syncthreads();
        }
    }

    // Last exiting CTA self-resets ctrl[] for the next layer / CUDA Graph replay (zero extra memset node).
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const unsigned prev = gud_atom_add_acq_rel_u32(&ctrl_[3], 1u);
        s_last_cta = (prev == (unsigned) (gridDim.x - 1)) ? 1 : 0;
    }
    __syncthreads();
    if (s_last_cta) {
        unsigned* const gu_done = ctrl_ + 4;
        unsigned* const ready_grp = ctrl_ + 4 + kNvfp4FusedGudMaxGroups;
        for (int i = tid; i < kNvfp4FusedGudMaxGroups; i += 256) {
            gu_done[i] = 0u;
            ready_grp[i] = 0u;
        }
        __syncthreads();
        if (tid == 0) {
            ctrl_[0] = 0u;
            ctrl_[1] = 0u;
            ctrl_[2] = 0u;
            ctrl_[3] = 0u;
        }
        __threadfence();
    }
    pdl_trigger();
}

static unsigned* iq_nvfp4_fused_gud_ctrl(cudaStream_t st) {
    static std::mutex mu;
    static unsigned* g_ctrl[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return nullptr;
    }
    std::lock_guard<std::mutex> lk(mu);
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    dev = strata::core::scratch_slot(dev);   // STRATA_PP_TWIN: one per prompt unit
#endif
    if (g_ctrl[dev] != nullptr) return g_ctrl[dev];
    if (st != nullptr) {
        cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cs) != cudaSuccess || cs != cudaStreamCaptureStatusNone) {
            (void) cudaGetLastError();
            return nullptr;
        }
    }
    unsigned* p = nullptr;
    constexpr size_t kCtrlWords = 1024u;
    if (cudaMalloc((void**) &p, kCtrlWords * sizeof(unsigned)) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    if (cudaMemset(p, 0, kCtrlWords * sizeof(unsigned)) != cudaSuccess || cudaStreamSynchronize(0) != cudaSuccess) {
        (void) cudaGetLastError();
        cudaFree(p);
        return nullptr;
    }
    g_ctrl[dev] = p;
    return p;
}

template <int N_EMBD, int N_FF, bool NVFP4_FAST>
static int iq_nvfp4_fused_gud_max_resident() {
    static std::atomic<int> cached[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return 0;
    }
    int cur = cached[dev].load(std::memory_order_acquire);
    if (cur == 0) {
        cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
        int sm_cnt = 0, occ = 0;
        const bool ok = cudaDeviceGetAttribute(&sm_cnt, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess &&
                        cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                            &occ, native_nvfp4_fused_gud_kernel<N_EMBD, N_FF, NVFP4_FAST>, 256, 0) == cudaSuccess &&
                        sm_cnt > 0 && occ > 0;
        if (!ok) (void) cudaGetLastError();
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&prev_mode);
        cur = ok ? (sm_cnt * occ) : -1;
        cached[dev].store(cur, std::memory_order_release);
    }
    return cur > 0 ? cur : 0;
}

static bool iq_nvfp4_fused_gud_try(const NativeExpertLayout& L, const unsigned long long* grp_ptr,
                                   const int32_t* grp_start, const int32_t* n_groups,
                                   const int32_t* ent_dst, const int32_t* ent_tok,
                                   int64_t cap_groups, int64_t cap_entries,
                                   const block_q8_1* X, block_q8_1* hq, float* out, cudaStream_t s) {
    if (!iq_nvfp4_fused_gud_on()) return false;
    if (L.gu_type != 40 || L.d_type != 40 || L.gu_nib || L.had_block != 0) return false;
    if (cap_groups <= 0 || cap_groups > kNvfp4FusedGudMaxGroups || cap_entries <= 0) return false;
    const bool is_q4l = (L.n_embd == 2048 && L.n_ff == 512);
    const bool is_fn  = (L.n_embd == 2560 && L.n_ff == 640);
    if (!is_q4l && !is_fn) return false;
    static const bool sub16_ok = [] { const char* v = std::getenv("STRATA_NVFP4_GU_SUB16"); return !v || v[0] != '0'; }();
    static const bool sub8_ok  = [] { const char* v = std::getenv("STRATA_NVFP4_DOWN_SUB8"); return !v || v[0] != '0'; }();
    if (!sub16_ok || !sub8_ok) return false;
    unsigned* ctrl = iq_nvfp4_fused_gud_ctrl(s);
    if (ctrl == nullptr) return false;
    const bool fast = iq_nvfp4_fast_unpack_on();
    auto launch_shape = [&](auto n_embd_c, auto n_ff_c, auto fast_c) -> bool {
        constexpr int NE = decltype(n_embd_c)::value;
        constexpr int NF = decltype(n_ff_c)::value;
        constexpr bool FT = decltype(fast_c)::value;
        const int max_res = iq_nvfp4_fused_gud_max_resident<NE, NF, FT>();
        if (max_res <= 0) return false;
        const int max_phase_units = (int) cap_groups * std::max(NF / 32, (NE + LDS_RB - 1) / LDS_RB);
        const int grid_x = std::max(1, std::min(max_phase_units, max_res));
        launch_pdl(native_nvfp4_fused_gud_kernel<NE, NF, FT>, dim3((unsigned) grid_x), dim3(256), 0, s,
                   grp_ptr, grp_start, n_groups, ent_dst, ent_tok, X, L, hq, out, ctrl, (int) cap_groups);
        return cudaGetLastError() == cudaSuccess;
    };
    if (is_q4l) {
        return fast ? launch_shape(std::integral_constant<int, 2048>{}, std::integral_constant<int, 512>{}, std::true_type{})
                    : launch_shape(std::integral_constant<int, 2048>{}, std::integral_constant<int, 512>{}, std::false_type{});
    }
    return fast ? launch_shape(std::integral_constant<int, 2560>{}, std::integral_constant<int, 640>{}, std::true_type{})
                : launch_shape(std::integral_constant<int, 2560>{}, std::integral_constant<int, 640>{}, std::false_type{});
}
#endif

#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
// Opt-in cleanroom Blackwell / sm_80+ wide-window INT8 Tensor Core grouped NVFP4 decode MoE
// (STRATA_NVFP4_DEC_WIDE_TC=1, default 0, observable-op parity rel_err <= 1e-5 with exact
// Split<40> K-reduction tree, zero extra weight VRAM, STACK:0 LOCAL:0, CUDA Graph + PDL safe).
//
// Targets wide decode windows T >= 9 (cap_entries >= 72 for 2048x512, >= 90 for 2560x640);
// T <= 8 and unsupported shapes/arches fall back cleanly to Split<40> / FUSED_GUD.
// Each 256-thread (8-warp) CTA processes 32 output rows x up to 16 entries per weight pass
// using mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 over NVFP4's 16-element UE4M3
// sub-blocks, streaming weights with ld.global.cs into double-buffered conflict-free SMEM
// (GU: 20,544 B <= 24 KiB; Down: 18,496 B <= 24 KiB -> 2+ CTAs/SM on 48 KiB, 3-4 on sm_120).
constexpr int kNvfp4WideTcBn = 16;

bool iq_nvfp4_wide_tc_on() {
    const char* v = std::getenv("STRATA_NVFP4_DEC_WIDE_TC");
    return v != nullptr && v[0] != '\0' && std::atoi(v) != 0;
}

struct Nvfp4WideF4 {
    float x, y, z, w;
};

__device__ __forceinline__ Nvfp4WideF4 nvfp4_wide_f4_zero() {
    return {0.0f, 0.0f, 0.0f, 0.0f};
}

__device__ __forceinline__ Nvfp4WideF4 nvfp4_wide_f4_add(Nvfp4WideF4 a, Nvfp4WideF4 b) {
    return {__fadd_rn(a.x, b.x), __fadd_rn(a.y, b.y), __fadd_rn(a.z, b.z), __fadd_rn(a.w, b.w)};
}

__device__ __forceinline__ uint4 nvfp4_ld_cs_u4(const void* ptr) {
#if defined(__CUDA_ARCH__)
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
        : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const uint4*>(ptr);
#endif
}

__device__ __forceinline__ uint2 nvfp4_ld_cs_u2(const void* ptr) {
#if defined(__CUDA_ARCH__)
    uint2 v;
    asm("ld.global.cs.v2.u32 {%0, %1}, [%2];"
        : "=r"(v.x), "=r"(v.y)
        : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const uint2*>(ptr);
#endif
}

__device__ __forceinline__ uint32_t nvfp4_ld_cs_u32_any(const uint8_t* ptr) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    if ((addr & 3u) == 0u) return nvfp4_ld_cs_u32(ptr);
    if ((addr & 1u) == 0u) {
        const uint16_t lo = nvfp4_ld_cs_u16(ptr);
        const uint16_t hi = nvfp4_ld_cs_u16(ptr + 2);
        return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
    }
    return static_cast<uint32_t>(nvfp4_ld_cs_u8(ptr)) |
           (static_cast<uint32_t>(nvfp4_ld_cs_u8(ptr + 1)) << 8) |
           (static_cast<uint32_t>(nvfp4_ld_cs_u8(ptr + 2)) << 16) |
           (static_cast<uint32_t>(nvfp4_ld_cs_u8(ptr + 3)) << 24);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void nvfp4_wide_mma_m16n8k16(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(b0));
}
#endif

struct Nvfp4WidePref16 {
    uint4 w0;
    uint4 w1;
};

struct Nvfp4WidePref8 {
    uint2 w0;
    uint2 w1;
    uint2 w2;
};

// Prefetch 32 rows x 144 B (288 uint4s across 256 threads) with 128-bit streaming loads (ld.global.cs.v4.u32).
__device__ __forceinline__ void nvfp4_wide_pref_w32_a16(
    const uint8_t* p0, const uint8_t* p1, size_t k_off, int tid, bool aligned16, Nvfp4WidePref16& pf) {
    if (aligned16) {
        pf.w0 = nvfp4_ld_cs_u4(p0 + k_off);
        if (tid < 32) pf.w1 = nvfp4_ld_cs_u4(p1 + k_off);
    }
}

__device__ __forceinline__ void nvfp4_wide_store_w32_a16(
    uint32_t (&sw)[32][36], const uint8_t* w_base, size_t row_stride, size_t k_off,
    int r0, int s0, int r1, int s1, int tid, bool aligned16, const Nvfp4WidePref16& pf) {
    if (aligned16) {
        *reinterpret_cast<uint4*>(&sw[r0][s0 * 4]) = pf.w0;
        if (tid < 32) *reinterpret_cast<uint4*>(&sw[r1][s1 * 4]) = pf.w1;
    } else {
        for (int idx = tid; idx < 32 * 36; idx += 256) {
            const int r = idx / 36;
            const int c = idx - r * 36;
            sw[r][c] = nvfp4_ld_cs_u32_any(w_base + static_cast<size_t>(r) * row_stride + k_off + static_cast<size_t>(c) * 4u);
        }
    }
}

// Prefetch 32 rows x (144 B full or 72 B half) with 64-bit streaming loads (ld.global.cs.v2.u32) for d_row=360.
__device__ __forceinline__ void nvfp4_wide_pref_w32_a8(
    const uint8_t* w_base, size_t row_stride, size_t k_off, int tid,
    bool half_chunk, bool aligned8, Nvfp4WidePref8& pf) {
    if (aligned8) {
        if (!half_chunk) {
            const int r0 = tid / 18;
            const int s0 = tid - r0 * 18;
            pf.w0 = nvfp4_ld_cs_u2(w_base + static_cast<size_t>(r0) * row_stride + k_off + static_cast<size_t>(s0) * 8u);
            const int i1 = tid + 256;
            const int r1 = i1 / 18;
            const int s1 = i1 - r1 * 18;
            pf.w1 = nvfp4_ld_cs_u2(w_base + static_cast<size_t>(r1) * row_stride + k_off + static_cast<size_t>(s1) * 8u);
            if (tid < 64) {
                const int i2 = tid + 512;
                const int r2 = i2 / 18;
                const int s2 = i2 - r2 * 18;
                pf.w2 = nvfp4_ld_cs_u2(w_base + static_cast<size_t>(r2) * row_stride + k_off + static_cast<size_t>(s2) * 8u);
            }
        } else {
            const int r0 = tid / 9;
            const int s0 = tid - r0 * 9;
            pf.w0 = nvfp4_ld_cs_u2(w_base + static_cast<size_t>(r0) * row_stride + k_off + static_cast<size_t>(s0) * 8u);
            if (tid < 32) {
                const int i1 = tid + 256;
                const int r1 = i1 / 9;
                const int s1 = i1 - r1 * 9;
                pf.w1 = nvfp4_ld_cs_u2(w_base + static_cast<size_t>(r1) * row_stride + k_off + static_cast<size_t>(s1) * 8u);
            }
        }
    }
}

__device__ __forceinline__ void nvfp4_wide_store_w32_a8(
    uint32_t (&sw)[32][36], const uint8_t* w_base, size_t row_stride, size_t k_off,
    int tid, bool half_chunk, bool aligned8, const Nvfp4WidePref8& pf) {
    if (aligned8) {
        if (!half_chunk) {
            const int r0 = tid / 18;
            const int s0 = tid - r0 * 18;
            *reinterpret_cast<uint2*>(&sw[r0][s0 * 2]) = pf.w0;
            const int i1 = tid + 256;
            const int r1 = i1 / 18;
            const int s1 = i1 - r1 * 18;
            *reinterpret_cast<uint2*>(&sw[r1][s1 * 2]) = pf.w1;
            if (tid < 64) {
                const int i2 = tid + 512;
                const int r2 = i2 / 18;
                const int s2 = i2 - r2 * 18;
                *reinterpret_cast<uint2*>(&sw[r2][s2 * 2]) = pf.w2;
            }
        } else {
            const int r0 = tid / 9;
            const int s0 = tid - r0 * 9;
            *reinterpret_cast<uint2*>(&sw[r0][s0 * 2]) = pf.w0;
            if (tid < 32) {
                const int i1 = tid + 256;
                const int r1 = i1 / 9;
                const int s1 = i1 - r1 * 9;
                *reinterpret_cast<uint2*>(&sw[r1][s1 * 2]) = pf.w1;
            }
        }
    } else {
        const int n_u32 = half_chunk ? 18 : 36;
        for (int idx = tid; idx < 32 * n_u32; idx += 256) {
            const int r = idx / n_u32;
            const int c = idx - r * n_u32;
            sw[r][c] = nvfp4_ld_cs_u32_any(w_base + static_cast<size_t>(r) * row_stride + k_off + static_cast<size_t>(c) * 4u);
        }
    }
}

// Stage <=16 entries x n_b8 (8 or 4) Q8_1 blocks into bank-conflict-free SMEM xq[b8][h16][tk][w4] + dx[b8][tk].
__device__ __forceinline__ void nvfp4_wide_stage_act_gu(
    uint32_t (&xq)[8][2][kNvfp4WideTcBn][4], __half (&dx)[8][kNvfp4WideTcBn],
    const block_q8_1* X, const int32_t (&s_tok)[kNvfp4WideTcBn],
    int nb_x, int kb, int r_cnt, int tid) {
    if (tid < 128) {
        const int tk = tid >> 3;
        const int b8 = tid & 7;
        if (tk < r_cnt) {
            const block_q8_1* xb = X + static_cast<size_t>(s_tok[tk]) * static_cast<size_t>(nb_x) + kb * 8 + b8;
            dx[b8][tk] = __low2half(xb->ds);
            const uint32_t* sq = reinterpret_cast<const uint32_t*>(xb->qs);
            *reinterpret_cast<uint4*>(&xq[b8][0][tk][0]) = make_uint4(sq[0], sq[1], sq[2], sq[3]);
            *reinterpret_cast<uint4*>(&xq[b8][1][tk][0]) = make_uint4(sq[4], sq[5], sq[6], sq[7]);
        } else {
            dx[b8][tk] = __ushort_as_half(0u);
            *reinterpret_cast<uint4*>(&xq[b8][0][tk][0]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&xq[b8][1][tk][0]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

__device__ __forceinline__ void nvfp4_wide_stage_act_dn(
    uint32_t (&xq)[8][2][kNvfp4WideTcBn][4], __half (&dx)[8][kNvfp4WideTcBn],
    const block_q8_1* hq, int c0, int nb_h, int kb, int n_b8, int r_cnt, int tid) {
    if (tid < 128) {
        const int tk = tid >> 3;
        const int b8 = tid & 7;
        if (tk < r_cnt && b8 < n_b8) {
            const block_q8_1* hb = hq + static_cast<size_t>(c0 + tk) * static_cast<size_t>(nb_h) + kb * 8 + b8;
            dx[b8][tk] = __low2half(hb->ds);
            const uint32_t* sq = reinterpret_cast<const uint32_t*>(hb->qs);
            *reinterpret_cast<uint4*>(&xq[b8][0][tk][0]) = make_uint4(sq[0], sq[1], sq[2], sq[3]);
            *reinterpret_cast<uint4*>(&xq[b8][1][tk][0]) = make_uint4(sq[4], sq[5], sq[6], sq[7]);
        } else {
            dx[b8][tk] = __ushort_as_half(0u);
            *reinterpret_cast<uint4*>(&xq[b8][0][tk][0]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&xq[b8][1][tk][0]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
}

// Evaluate one 16-row x <=16-token tile for one 32-element Q8_1 block (two 16-element NVFP4 sub-blocks).
// Matches Split<40>::apply arithmetic verbatim using exact int32 mma.m16n8k16 sub-block dot products.
__device__ __forceinline__ void nvfp4_wide_eval_row16(
    const uint32_t* w0, const uint32_t* w1,
    const uint32_t (&xq_b)[2][kNvfp4WideTcBn][4], const __half (&dx_b)[kNvfp4WideTcBn],
    int half_blk, int g, int tig, bool has_hi,
    Nvfp4WideF4& v_lo, Nvfp4WideF4& v_hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int s0 = half_blk * 2;
    const int s1 = s0 + 1;
    const int word_off = tig & 1;
    const bool hi_nib = (tig >= 2);

    const uint32_t dp0 = w0[0];
    const uint32_t dp1 = w1[0];
    const float sc0_0 = ue4m3_to_f32_half_fast(static_cast<uint8_t>((dp0 >> (8 * s0)) & 0xFFu));
    const float sc1_0 = ue4m3_to_f32_half_fast(static_cast<uint8_t>((dp1 >> (8 * s0)) & 0xFFu));
    const float sc0_1 = ue4m3_to_f32_half_fast(static_cast<uint8_t>((dp0 >> (8 * s1)) & 0xFFu));
    const float sc1_1 = ue4m3_to_f32_half_fast(static_cast<uint8_t>((dp1 >> (8 * s1)) & 0xFFu));

    const uint32_t a0_0 = nvfp4_unpack_e2m1x2_4(w0[1 + s0 * 2 + word_off], hi_nib);
    const uint32_t a1_0 = nvfp4_unpack_e2m1x2_4(w1[1 + s0 * 2 + word_off], hi_nib);
    const uint32_t a0_1 = nvfp4_unpack_e2m1x2_4(w0[1 + s1 * 2 + word_off], hi_nib);
    const uint32_t a1_1 = nvfp4_unpack_e2m1x2_4(w1[1 + s1 * 2 + word_off], hi_nib);

    {
        const uint32_t bx0 = xq_b[0][g][tig];
        int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        nvfp4_wide_mma_m16n8k16(d0, d1, d2, d3, a0_0, a1_0, bx0);

        const uint32_t bx1 = xq_b[1][g][tig];
        int32_t e0 = 0, e1 = 0, e2 = 0, e3 = 0;
        nvfp4_wide_mma_m16n8k16(e0, e1, e2, e3, a0_1, a1_1, bx1);

        const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&dx_b[2 * tig]));
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        r0 += sc0_0 * dx01.x * static_cast<float>(d0);
        r1 += sc0_0 * dx01.y * static_cast<float>(d1);
        r2 += sc1_0 * dx01.x * static_cast<float>(d2);
        r3 += sc1_0 * dx01.y * static_cast<float>(d3);
        r0 += sc0_1 * dx01.x * static_cast<float>(e0);
        r1 += sc0_1 * dx01.y * static_cast<float>(e1);
        r2 += sc1_1 * dx01.x * static_cast<float>(e2);
        r3 += sc1_1 * dx01.y * static_cast<float>(e3);
        v_lo = {r0, r1, r2, r3};
    }

    if (has_hi) {
        const uint32_t bx0 = xq_b[0][8 + g][tig];
        int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        nvfp4_wide_mma_m16n8k16(d0, d1, d2, d3, a0_0, a1_0, bx0);

        const uint32_t bx1 = xq_b[1][8 + g][tig];
        int32_t e0 = 0, e1 = 0, e2 = 0, e3 = 0;
        nvfp4_wide_mma_m16n8k16(e0, e1, e2, e3, a0_1, a1_1, bx1);

        const float2 dx01 = __half22float2(*reinterpret_cast<const __half2*>(&dx_b[8 + 2 * tig]));
        float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
        r0 += sc0_0 * dx01.x * static_cast<float>(d0);
        r1 += sc0_0 * dx01.y * static_cast<float>(d1);
        r2 += sc1_0 * dx01.x * static_cast<float>(d2);
        r3 += sc1_0 * dx01.y * static_cast<float>(d3);
        r0 += sc0_1 * dx01.x * static_cast<float>(e0);
        r1 += sc0_1 * dx01.y * static_cast<float>(e1);
        r2 += sc1_1 * dx01.x * static_cast<float>(e2);
        r3 += sc1_1 * dx01.y * static_cast<float>(e3);
        v_hi = {r0, r1, r2, r3};
    } else {
        v_hi = nvfp4_wide_f4_zero();
    }
#else
    (void) w0; (void) w1; (void) xq_b; (void) dx_b; (void) half_blk; (void) g; (void) tig; (void) has_hi;
    v_lo = nvfp4_wide_f4_zero();
    v_hi = nvfp4_wide_f4_zero();
#endif
}

template <int N_EMBD>
__device__ __forceinline__ int nvfp4_wide_gu_kb_of(int step) {
    if constexpr (N_EMBD == 2048) {
        return ((step & 1) << 2) | (step & 2) | ((step >> 2) & 1);
    } else {
        const int half = (step >= 5) ? 1 : 0;
        const int rem = half ? (step - 5) : step;
        return ((rem < 3) ? (rem * 4) : ((rem - 3) * 4 + 2)) + half;
    }
}

template <int N_EMBD>
__device__ __forceinline__ void nvfp4_wide_gu_accum(
    int step, Nvfp4WideF4 v, Nvfp4WideF4& a, Nvfp4WideF4& b, Nvfp4WideF4& c) {
    if constexpr (N_EMBD == 2048) {
        switch (step) {
            case 0: a = nvfp4_wide_f4_add(nvfp4_wide_f4_zero(), v); break;
            case 1: a = nvfp4_wide_f4_add(a, v); break;
            case 2: b = nvfp4_wide_f4_add(nvfp4_wide_f4_zero(), v); break;
            case 3: b = nvfp4_wide_f4_add(b, v); a = nvfp4_wide_f4_add(a, b); break;
            case 4: b = nvfp4_wide_f4_add(nvfp4_wide_f4_zero(), v); break;
            case 5: b = nvfp4_wide_f4_add(b, v); break;
            case 6: c = nvfp4_wide_f4_add(nvfp4_wide_f4_zero(), v); break;
            default: c = nvfp4_wide_f4_add(c, v); b = nvfp4_wide_f4_add(b, c); a = nvfp4_wide_f4_add(a, b); break;
        }
    } else {
        switch (step) {
            case 0: a = nvfp4_wide_f4_add(nvfp4_wide_f4_zero(), v); break;
            case 1: a = nvfp4_wide_f4_add(a, v); break;
            case 2: a = nvfp4_wide_f4_add(a, v); break;
            case 3: b = nvfp4_wide_f4_add(nvfp4_wide_f4_zero(), v); break;
            case 4: b = nvfp4_wide_f4_add(b, v); a = nvfp4_wide_f4_add(a, b); break;
            case 5: b = nvfp4_wide_f4_add(nvfp4_wide_f4_zero(), v); break;
            case 6: b = nvfp4_wide_f4_add(b, v); break;
            case 7: b = nvfp4_wide_f4_add(b, v); break;
            case 8: c = nvfp4_wide_f4_add(nvfp4_wide_f4_zero(), v); break;
            default: c = nvfp4_wide_f4_add(c, v); b = nvfp4_wide_f4_add(b, c); a = nvfp4_wide_f4_add(a, b); break;
        }
    }
}

__device__ __forceinline__ void nvfp4_wide_store_red(
    float (&red)[8][kNvfp4WideTcBn][36], int warp, int g, int tig, int r_cnt, bool has_hi,
    Nvfp4WideF4 a00, Nvfp4WideF4 a01, Nvfp4WideF4 a10, Nvfp4WideF4 a11) {
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;
    if (t0 < r_cnt) {
        red[warp][t0][g]      = a00.x;
        red[warp][t0][8 + g]  = a00.z;
        red[warp][t0][16 + g] = a10.x;
        red[warp][t0][24 + g] = a10.z;
    }
    if (t1 < r_cnt) {
        red[warp][t1][g]      = a00.y;
        red[warp][t1][8 + g]  = a00.w;
        red[warp][t1][16 + g] = a10.y;
        red[warp][t1][24 + g] = a10.w;
    }
    if (has_hi) {
        if (8 + t0 < r_cnt) {
            red[warp][8 + t0][g]      = a01.x;
            red[warp][8 + t0][8 + g]  = a01.z;
            red[warp][8 + t0][16 + g] = a11.x;
            red[warp][8 + t0][24 + g] = a11.z;
        }
        if (8 + t1 < r_cnt) {
            red[warp][8 + t1][g]      = a01.y;
            red[warp][8 + t1][8 + g]  = a01.w;
            red[warp][8 + t1][16 + g] = a11.y;
            red[warp][8 + t1][24 + g] = a11.w;
        }
    }
}

__device__ __forceinline__ float nvfp4_wide_reduce8(const float (&red)[8][kNvfp4WideTcBn][36], int t, int r) {
    const float s04 = __fadd_rn(red[0][t][r], red[4][t][r]);
    const float s15 = __fadd_rn(red[1][t][r], red[5][t][r]);
    const float s26 = __fadd_rn(red[2][t][r], red[6][t][r]);
    const float s37 = __fadd_rn(red[3][t][r], red[7][t][r]);
    return __fadd_rn(__fadd_rn(s04, s26), __fadd_rn(s15, s37));
}

// Kernel 1: Wide-window NVFP4 Gate + Up + SwiGLU + Q8_1 quantization (32 gate + 32 up rows x <=16 tokens/pass).
// Grid: (N_FF / 32, gy), Block: 256 (8 warps = 1 warp per 32-elem Q8_1 block in a 256-elem chunk).
// SMEM: 20,544 B (20.06 KiB) -> 2 CTAs/SM on 48 KiB SM, 3-4 CTAs/SM on 100 KiB Blackwell SM.
template <int N_EMBD, int N_FF>
__global__ void __launch_bounds__(256, 2) native_nvfp4_wide_tc_gu_kernel(
    const unsigned long long* grp_ptr_, const int32_t* grp_start_, const int32_t* n_groups_,
    const int32_t* ent_tok_, const block_q8_1* X_, NativeExpertLayout L, block_q8_1* hq_) {
    static_assert((N_EMBD == 2048 && N_FF == 512) || (N_EMBD == 2560 && N_FF == 640),
                  "native_nvfp4_wide_tc_gu_kernel: supported NVFP4 decode geometries");
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    pdl_wait();
    pdl_trigger();
    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr = grp_ptr_;
    const int32_t* STRATA_PDL_RESTRICT grp_start = grp_start_;
    const int32_t* STRATA_PDL_RESTRICT n_groups = n_groups_;
    const int32_t* STRATA_PDL_RESTRICT ent_tok = ent_tok_;
    const block_q8_1* STRATA_PDL_RESTRICT X = X_;
    block_q8_1* STRATA_PDL_RESTRICT hq = hq_;

    constexpr int XB = N_EMBD / 32;
    constexpr int HB = N_FF / 32;
    constexpr int N_STEPS = N_EMBD / 256;

    __shared__ union {
        struct {
            alignas(16) uint32_t sw[2][32][36];
            alignas(16) uint32_t xq[2][8][2][kNvfp4WideTcBn][4];
            alignas(16) __half dx[2][8][kNvfp4WideTcBn];
        } k;
        alignas(16) float red[8][kNvfp4WideTcBn][36];
    } u;
    __shared__ alignas(16) float s_gate[kNvfp4WideTcBn][32];
    __shared__ int32_t s_tok[kNvfp4WideTcBn];
    static_assert(sizeof(u) + sizeof(s_gate) + sizeof(s_tok) <= 24576u,
                  "native_nvfp4_wide_tc_gu_kernel: static SMEM <= 24 KiB");

    const int ng = *n_groups;
    if (static_cast<int>(blockIdx.y) >= ng) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nv_blk_off = (warp >> 1) * 9;
    const int half_blk = warp & 1;

    const int r0_ld = tid / 9;
    const int s0_ld = tid - r0_ld * 9;
    const int i1_ld = (tid < 32) ? (tid + 256) : 0;
    const int r1_ld = i1_ld / 9;
    const int s1_ld = i1_ld - r1_ld * 9;

    const int m_tile = static_cast<int>(blockIdx.x);
    const int m0 = m_tile * 32;

    for (int grp = static_cast<int>(blockIdx.y); grp < ng; grp += static_cast<int>(gridDim.y)) {
        const int e0 = grp_start[grp];
        const int e1 = grp_start[grp + 1];
        if (e0 >= e1) continue;

        const uint8_t* const blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[grp]));
        if (blob == nullptr) {
            iq_record_null_expert();
            iq_zero_hq_tile(hq, HB, m_tile, e0, e1, tid, 256);
            continue;
        }
        const float s_gate_sc = L.tail_off ? ld_tail_f32(blob, L.tail_off, 0) : 1.0f;
        const float s_up_sc   = L.tail_off ? ld_tail_f32(blob, L.tail_off, 1) : 1.0f;
        const uint8_t* const w_gate = blob + static_cast<size_t>(m0) * L.gu_row;
        const uint8_t* const w_up   = blob + L.up_off + static_cast<size_t>(m0) * L.gu_row;
        const bool aligned16_g = ((reinterpret_cast<uintptr_t>(w_gate) & 15u) == 0u) && ((L.gu_row & 15u) == 0u);
        const bool aligned16_u = ((reinterpret_cast<uintptr_t>(w_up) & 15u) == 0u) && ((L.gu_row & 15u) == 0u);

        for (int c0 = e0; c0 < e1; c0 += kNvfp4WideTcBn) {
            const int r_cnt = min(kNvfp4WideTcBn, e1 - c0);
            const bool has_hi = (r_cnt > 8);

            if (tid < kNvfp4WideTcBn) {
                s_tok[tid] = (tid < r_cnt) ? ent_tok[c0 + tid] : 0;
            }
            __syncthreads();

#pragma unroll 1
            for (int pass = 0; pass < 2; ++pass) {
                const uint8_t* const w_base = (pass == 0) ? w_gate : w_up;
                const bool aligned16 = (pass == 0) ? aligned16_g : aligned16_u;
                const uint8_t* const p0_ld = w_base + static_cast<size_t>(r0_ld) * L.gu_row + static_cast<size_t>(s0_ld) * 16u;
                const uint8_t* const p1_ld = w_base + static_cast<size_t>(r1_ld) * L.gu_row + static_cast<size_t>(s1_ld) * 16u;

                Nvfp4WidePref16 pf{};
                const int kb0 = nvfp4_wide_gu_kb_of<N_EMBD>(0);
                nvfp4_wide_pref_w32_a16(p0_ld, p1_ld, static_cast<size_t>(kb0) * 144u, tid, aligned16, pf);
                nvfp4_wide_stage_act_gu(u.k.xq[0], u.k.dx[0], X, s_tok, XB, kb0, r_cnt, tid);
                nvfp4_wide_store_w32_a16(u.k.sw[0], w_base, L.gu_row, static_cast<size_t>(kb0) * 144u,
                                         r0_ld, s0_ld, r1_ld, s1_ld, tid, aligned16, pf);
                __syncthreads();

                Nvfp4WideF4 a00 = nvfp4_wide_f4_zero(), a01 = nvfp4_wide_f4_zero();
                Nvfp4WideF4 a10 = nvfp4_wide_f4_zero(), a11 = nvfp4_wide_f4_zero();
                Nvfp4WideF4 b00 = nvfp4_wide_f4_zero(), b01 = nvfp4_wide_f4_zero();
                Nvfp4WideF4 b10 = nvfp4_wide_f4_zero(), b11 = nvfp4_wide_f4_zero();
                Nvfp4WideF4 c00 = nvfp4_wide_f4_zero(), c01 = nvfp4_wide_f4_zero();
                Nvfp4WideF4 c10 = nvfp4_wide_f4_zero(), c11 = nvfp4_wide_f4_zero();

#pragma unroll 1
                for (int step = 0; step < N_STEPS; ++step) {
                    const int cur = step & 1;
                    const int nxt = cur ^ 1;
                    const int kb_nxt = (step + 1 < N_STEPS) ? nvfp4_wide_gu_kb_of<N_EMBD>(step + 1) : 0;
                    if (step + 1 < N_STEPS) {
                        nvfp4_wide_pref_w32_a16(p0_ld, p1_ld, static_cast<size_t>(kb_nxt) * 144u, tid, aligned16, pf);
                    }

                    Nvfp4WideF4 v00, v01, v10, v11;
                    nvfp4_wide_eval_row16(
                        &u.k.sw[cur][g][nv_blk_off], &u.k.sw[cur][8 + g][nv_blk_off],
                        u.k.xq[cur][warp], u.k.dx[cur][warp], half_blk, g, tig, has_hi, v00, v01);
                    nvfp4_wide_eval_row16(
                        &u.k.sw[cur][16 + g][nv_blk_off], &u.k.sw[cur][24 + g][nv_blk_off],
                        u.k.xq[cur][warp], u.k.dx[cur][warp], half_blk, g, tig, has_hi, v10, v11);

                    nvfp4_wide_gu_accum<N_EMBD>(step, v00, a00, b00, c00);
                    nvfp4_wide_gu_accum<N_EMBD>(step, v10, a10, b10, c10);
                    if (has_hi) {
                        nvfp4_wide_gu_accum<N_EMBD>(step, v01, a01, b01, c01);
                        nvfp4_wide_gu_accum<N_EMBD>(step, v11, a11, b11, c11);
                    }

                    if (step + 1 < N_STEPS) {
                        nvfp4_wide_store_w32_a16(u.k.sw[nxt], w_base, L.gu_row, static_cast<size_t>(kb_nxt) * 144u,
                                                 r0_ld, s0_ld, r1_ld, s1_ld, tid, aligned16, pf);
                        nvfp4_wide_stage_act_gu(u.k.xq[nxt], u.k.dx[nxt], X, s_tok, XB, kb_nxt, r_cnt, tid);
                        __syncthreads();
                    }
                }

                __syncthreads();
                nvfp4_wide_store_red(u.red, warp, g, tig, r_cnt, has_hi, a00, a01, a10, a11);
                __syncthreads();

                if (pass == 0) {
                    for (int t = warp; t < r_cnt; t += 8) {
                        s_gate[t][lane] = nvfp4_wide_reduce8(u.red, t, lane) * s_gate_sc;
                    }
                    __syncthreads();
                } else {
                    for (int t = warp; t < r_cnt; t += 8) {
                        const float uu = nvfp4_wide_reduce8(u.red, t, lane) * s_up_sc;
                        const float gg = s_gate[t][lane];
                        const float xi = __fmul_rn(gg / (1.0f + __expf(-gg)), uu);
                        const float amax = warp_max(fabsf(xi));
                        const float sum = warp_sum(xi);
                        const float d = q8_1_finite(amax / 127.0f);
                        const int8_t q = q8_1_quant(xi, d, amax);
                        block_q8_1* y = hq + static_cast<size_t>(c0 + t) * HB + m_tile;
                        y->qs[lane] = q;
                        if (lane == 0) y->ds = q8_1_ds(d, sum);
                    }
                    __syncthreads();
                }
            }
        }
    }
#else
    (void) grp_ptr_; (void) grp_start_; (void) n_groups_; (void) ent_tok_; (void) X_; (void) L; (void) hq_;
#endif
}

// Kernel 2: Wide-window NVFP4 Down projection (32 output rows x <=16 tokens/pass -> coalesced FP32 scatter).
// Grid: (N_EMBD / 32, gy), Block: 256 (8 warps).
// SMEM: 18,496 B (18.06 KiB) -> 2 CTAs/SM on 48 KiB SM, 4-5 CTAs/SM on 100 KiB Blackwell SM.
template <int N_EMBD, int N_FF>
__global__ void __launch_bounds__(256, 2) native_nvfp4_wide_tc_down_kernel(
    const unsigned long long* grp_ptr_, const int32_t* grp_start_, const int32_t* n_groups_,
    const int32_t* ent_dst_, const block_q8_1* hq_, NativeExpertLayout L, float* out_) {
    static_assert((N_EMBD == 2048 && N_FF == 512) || (N_EMBD == 2560 && N_FF == 640),
                  "native_nvfp4_wide_tc_down_kernel: supported NVFP4 decode geometries");
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    pdl_wait();
    pdl_trigger();
    const unsigned long long* STRATA_PDL_RESTRICT grp_ptr = grp_ptr_;
    const int32_t* STRATA_PDL_RESTRICT grp_start = grp_start_;
    const int32_t* STRATA_PDL_RESTRICT n_groups = n_groups_;
    const int32_t* STRATA_PDL_RESTRICT ent_dst = ent_dst_;
    const block_q8_1* STRATA_PDL_RESTRICT hq = hq_;
    float* __restrict__ out = out_;

    constexpr int HB = N_FF / 32;
    constexpr bool kRowAligned16 = (N_FF == 512);
    constexpr int N_STEPS = (N_FF == 512) ? 2 : 3;

    __shared__ union {
        struct {
            alignas(16) uint32_t sw[2][32][36];
            alignas(16) uint32_t xq[2][8][2][kNvfp4WideTcBn][4];
            alignas(16) __half dx[2][8][kNvfp4WideTcBn];
        } k;
        alignas(16) float red[8][kNvfp4WideTcBn][36];
    } u;
    __shared__ int32_t s_dst[kNvfp4WideTcBn];
    static_assert(sizeof(u) + sizeof(s_dst) <= 24576u,
                  "native_nvfp4_wide_tc_down_kernel: static SMEM <= 24 KiB");

    const int ng = *n_groups;
    if (static_cast<int>(blockIdx.y) >= ng) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nv_blk_off = (warp >> 1) * 9;
    const int half_blk = warp & 1;

    const int m0 = static_cast<int>(blockIdx.x) * 32;

    for (int grp = static_cast<int>(blockIdx.y); grp < ng; grp += static_cast<int>(gridDim.y)) {
        const int e0 = grp_start[grp];
        const int e1 = grp_start[grp + 1];
        if (e0 >= e1) continue;

        const uint8_t* const blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(grp_ptr[grp]));
        if (blob == nullptr) {
            iq_record_null_expert();
            iq_zero_down_rows(out, ent_dst, N_EMBD, m0, 32, e0, e1, tid, 256);
            continue;
        }
        const float s_down = L.tail_off ? ld_tail_f32(blob, L.tail_off, 2) : 1.0f;
        const uint8_t* const w_base = blob + L.down_off + static_cast<size_t>(m0) * L.d_row;

        for (int c0 = e0; c0 < e1; c0 += kNvfp4WideTcBn) {
            const int r_cnt = min(kNvfp4WideTcBn, e1 - c0);
            const bool has_hi = (r_cnt > 8);

            if (tid < kNvfp4WideTcBn) {
                s_dst[tid] = (tid < r_cnt) ? ent_dst[c0 + tid] : 0;
            }

            if constexpr (kRowAligned16) {
                const int r0_ld = tid / 9;
                const int s0_ld = tid - r0_ld * 9;
                const int i1_ld = (tid < 32) ? (tid + 256) : 0;
                const int r1_ld = i1_ld / 9;
                const int s1_ld = i1_ld - r1_ld * 9;
                const bool aligned16 = ((reinterpret_cast<uintptr_t>(w_base) & 15u) == 0u) && ((L.d_row & 15u) == 0u);
                const uint8_t* const p0_ld = w_base + static_cast<size_t>(r0_ld) * L.d_row + static_cast<size_t>(s0_ld) * 16u;
                const uint8_t* const p1_ld = w_base + static_cast<size_t>(r1_ld) * L.d_row + static_cast<size_t>(s1_ld) * 16u;

                Nvfp4WidePref16 pf{};
                nvfp4_wide_pref_w32_a16(p0_ld, p1_ld, 0u, tid, aligned16, pf);
                nvfp4_wide_stage_act_dn(u.k.xq[0], u.k.dx[0], hq, c0, HB, 0, 8, r_cnt, tid);
                nvfp4_wide_store_w32_a16(u.k.sw[0], w_base, L.d_row, 0u,
                                         r0_ld, s0_ld, r1_ld, s1_ld, tid, aligned16, pf);
                __syncthreads();

                Nvfp4WideF4 a00 = nvfp4_wide_f4_zero(), a01 = nvfp4_wide_f4_zero();
                Nvfp4WideF4 a10 = nvfp4_wide_f4_zero(), a11 = nvfp4_wide_f4_zero();

#pragma unroll 1
                for (int step = 0; step < N_STEPS; ++step) {
                    const int cur = step & 1;
                    const int nxt = cur ^ 1;
                    if (step == 0) {
                        nvfp4_wide_pref_w32_a16(p0_ld, p1_ld, 144u, tid, aligned16, pf);
                    }

                    Nvfp4WideF4 v00, v01, v10, v11;
                    nvfp4_wide_eval_row16(
                        &u.k.sw[cur][g][nv_blk_off], &u.k.sw[cur][8 + g][nv_blk_off],
                        u.k.xq[cur][warp], u.k.dx[cur][warp], half_blk, g, tig, has_hi, v00, v01);
                    nvfp4_wide_eval_row16(
                        &u.k.sw[cur][16 + g][nv_blk_off], &u.k.sw[cur][24 + g][nv_blk_off],
                        u.k.xq[cur][warp], u.k.dx[cur][warp], half_blk, g, tig, has_hi, v10, v11);

                    if (step == 0) {
                        a00 = nvfp4_wide_f4_add(nvfp4_wide_f4_zero(), v00);
                        a10 = nvfp4_wide_f4_add(nvfp4_wide_f4_zero(), v10);
                        if (has_hi) {
                            a01 = nvfp4_wide_f4_add(nvfp4_wide_f4_zero(), v01);
                            a11 = nvfp4_wide_f4_add(nvfp4_wide_f4_zero(), v11);
                        }
                        nvfp4_wide_store_w32_a16(u.k.sw[nxt], w_base, L.d_row, 144u,
                                                 r0_ld, s0_ld, r1_ld, s1_ld, tid, aligned16, pf);
                        nvfp4_wide_stage_act_dn(u.k.xq[nxt], u.k.dx[nxt], hq, c0, HB, 1, 8, r_cnt, tid);
                        __syncthreads();
                    } else {
                        const Nvfp4WideF4 z = nvfp4_wide_f4_zero();
                        a00 = nvfp4_wide_f4_add(nvfp4_wide_f4_add(a00, z), nvfp4_wide_f4_add(nvfp4_wide_f4_add(z, v00), z));
                        a10 = nvfp4_wide_f4_add(nvfp4_wide_f4_add(a10, z), nvfp4_wide_f4_add(nvfp4_wide_f4_add(z, v10), z));
                        if (has_hi) {
                            a01 = nvfp4_wide_f4_add(nvfp4_wide_f4_add(a01, z), nvfp4_wide_f4_add(nvfp4_wide_f4_add(z, v01), z));
                            a11 = nvfp4_wide_f4_add(nvfp4_wide_f4_add(a11, z), nvfp4_wide_f4_add(nvfp4_wide_f4_add(z, v11), z));
                        }
                    }
                }

                __syncthreads();
                nvfp4_wide_store_red(u.red, warp, g, tig, r_cnt, has_hi, a00, a01, a10, a11);
            } else {
                // N_FF == 640: step 0 -> kb=0 (full 144B), step 1 -> kb=2 (half 72B, warps 0..3), step 2 -> kb=1 (full 144B).
                const bool aligned8 = ((reinterpret_cast<uintptr_t>(w_base) & 7u) == 0u) && ((L.d_row & 7u) == 0u);
                Nvfp4WidePref8 pf{};
                nvfp4_wide_pref_w32_a8(w_base, L.d_row, 0u, tid, false, aligned8, pf);
                nvfp4_wide_stage_act_dn(u.k.xq[0], u.k.dx[0], hq, c0, HB, 0, 8, r_cnt, tid);
                nvfp4_wide_store_w32_a8(u.k.sw[0], w_base, L.d_row, 0u, tid, false, aligned8, pf);
                __syncthreads();

                Nvfp4WideF4 a00 = nvfp4_wide_f4_zero(), a01 = nvfp4_wide_f4_zero();
                Nvfp4WideF4 a10 = nvfp4_wide_f4_zero(), a11 = nvfp4_wide_f4_zero();

#pragma unroll 1
                for (int step = 0; step < N_STEPS; ++step) {
                    const int cur = step & 1;
                    const int nxt = cur ^ 1;
                    const bool half_cur = (step == 1);
                    if (step == 0) {
                        nvfp4_wide_pref_w32_a8(w_base, L.d_row, 288u, tid, true, aligned8, pf);
                    } else if (step == 1) {
                        nvfp4_wide_pref_w32_a8(w_base, L.d_row, 144u, tid, false, aligned8, pf);
                    }

                    Nvfp4WideF4 v00 = nvfp4_wide_f4_zero(), v01 = nvfp4_wide_f4_zero();
                    Nvfp4WideF4 v10 = nvfp4_wide_f4_zero(), v11 = nvfp4_wide_f4_zero();
                    if (!half_cur || warp < 4) {
                        nvfp4_wide_eval_row16(
                            &u.k.sw[cur][g][nv_blk_off], &u.k.sw[cur][8 + g][nv_blk_off],
                            u.k.xq[cur][warp], u.k.dx[cur][warp], half_blk, g, tig, has_hi, v00, v01);
                        nvfp4_wide_eval_row16(
                            &u.k.sw[cur][16 + g][nv_blk_off], &u.k.sw[cur][24 + g][nv_blk_off],
                            u.k.xq[cur][warp], u.k.dx[cur][warp], half_blk, g, tig, has_hi, v10, v11);
                    }

                    const Nvfp4WideF4 z = nvfp4_wide_f4_zero();
                    if (step == 0) {
                        a00 = nvfp4_wide_f4_add(z, v00);
                        a10 = nvfp4_wide_f4_add(z, v10);
                        if (has_hi) {
                            a01 = nvfp4_wide_f4_add(z, v01);
                            a11 = nvfp4_wide_f4_add(z, v11);
                        }
                        nvfp4_wide_store_w32_a8(u.k.sw[nxt], w_base, L.d_row, 288u, tid, true, aligned8, pf);
                        nvfp4_wide_stage_act_dn(u.k.xq[nxt], u.k.dx[nxt], hq, c0, HB, 2, 4, r_cnt, tid);
                        __syncthreads();
                    } else if (step == 1) {
                        if (warp < 4) {
                            a00 = nvfp4_wide_f4_add(a00, nvfp4_wide_f4_add(z, v00));
                            a10 = nvfp4_wide_f4_add(a10, nvfp4_wide_f4_add(z, v10));
                            if (has_hi) {
                                a01 = nvfp4_wide_f4_add(a01, nvfp4_wide_f4_add(z, v01));
                                a11 = nvfp4_wide_f4_add(a11, nvfp4_wide_f4_add(z, v11));
                            }
                        } else {
                            a00 = nvfp4_wide_f4_add(a00, z);
                            a10 = nvfp4_wide_f4_add(a10, z);
                            if (has_hi) {
                                a01 = nvfp4_wide_f4_add(a01, z);
                                a11 = nvfp4_wide_f4_add(a11, z);
                            }
                        }
                        nvfp4_wide_store_w32_a8(u.k.sw[nxt], w_base, L.d_row, 144u, tid, false, aligned8, pf);
                        nvfp4_wide_stage_act_dn(u.k.xq[nxt], u.k.dx[nxt], hq, c0, HB, 1, 8, r_cnt, tid);
                        __syncthreads();
                    } else {
                        a00 = nvfp4_wide_f4_add(a00, nvfp4_wide_f4_add(nvfp4_wide_f4_add(z, v00), z));
                        a10 = nvfp4_wide_f4_add(a10, nvfp4_wide_f4_add(nvfp4_wide_f4_add(z, v10), z));
                        if (has_hi) {
                            a01 = nvfp4_wide_f4_add(a01, nvfp4_wide_f4_add(nvfp4_wide_f4_add(z, v01), z));
                            a11 = nvfp4_wide_f4_add(a11, nvfp4_wide_f4_add(nvfp4_wide_f4_add(z, v11), z));
                        }
                    }
                }

                __syncthreads();
                nvfp4_wide_store_red(u.red, warp, g, tig, r_cnt, has_hi, a00, a01, a10, a11);
            }
            __syncthreads();

            for (int t = warp; t < r_cnt; t += 8) {
                const float val = nvfp4_wide_reduce8(u.red, t, lane) * s_down;
                out[static_cast<size_t>(s_dst[t]) * N_EMBD + m0 + lane] = val;
            }
            __syncthreads();
        }
    }
#else
    (void) grp_ptr_; (void) grp_start_; (void) n_groups_; (void) ent_dst_; (void) hq_; (void) L; (void) out_;
#endif
}

static bool iq_nvfp4_wide_tc_dev_ok() {
    static std::atomic<int> cached[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int cur = cached[dev].load(std::memory_order_acquire);
    if (cur == 0) {
        cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
        int maj = 0, mnr = 0;
        cudaFuncAttributes fa_gu{}, fa_dn{};
        const bool ok =
            cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
            strata::cc_of(maj, mnr) >= 80 &&
            cudaFuncGetAttributes(&fa_gu, native_nvfp4_wide_tc_gu_kernel<2048, 512>) == cudaSuccess &&
            fa_gu.ptxVersion >= 80 && fa_gu.binaryVersion >= 80 &&
            cudaFuncGetAttributes(&fa_dn, native_nvfp4_wide_tc_down_kernel<2048, 512>) == cudaSuccess &&
            fa_dn.ptxVersion >= 80 && fa_dn.binaryVersion >= 80;
        if (!ok) (void) cudaGetLastError();
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&prev_mode);
        cur = ok ? 1 : -1;
        cached[dev].store(cur, std::memory_order_release);
    }
    return cur > 0;
}

static bool iq_nvfp4_wide_tc_try(const NativeExpertLayout& L, const unsigned long long* grp_ptr,
                                 const int32_t* grp_start, const int32_t* n_groups,
                                 const int32_t* ent_dst, const int32_t* ent_tok,
                                 int64_t cap_groups, int64_t cap_entries, int64_t grid_groups,
                                 const block_q8_1* X, block_q8_1* hq, float* out, cudaStream_t s) {
    if (!iq_nvfp4_wide_tc_on()) return false;
    if (L.gu_type != 40 || L.d_type != 40 || L.gu_nib || L.had_block != 0) return false;
    const bool is_q4l = (L.n_embd == 2048 && L.n_ff == 512);
    const bool is_fn  = (L.n_embd == 2560 && L.n_ff == 640);
    if (!is_q4l && !is_fn) return false;
    if (cap_groups <= 0 || cap_entries <= 0) return false;
    // Target wide windows T >= 9 (K=8 -> cap_entries >= 72 for 2048x512, K=10 -> cap_entries >= 90 for 2560x640);
    // T <= 8 falls back cleanly to Split<40> / FUSED_GUD.
    const int64_t min_entries = is_fn ? 90 : 72;
    if (cap_entries < min_entries) return false;
    if (!iq_nvfp4_wide_tc_dev_ok()) return false;

    const int64_t gy_raw = (grid_groups > 0 && grid_groups < cap_groups) ? grid_groups : cap_groups;
    const int64_t gy = std::min<int64_t>(gy_raw, 65535);
    const dim3 grid_gu(static_cast<unsigned>(L.n_ff / 32), static_cast<unsigned>(gy));
    const dim3 grid_dn(static_cast<unsigned>(L.n_embd / 32), static_cast<unsigned>(gy));
    if (is_q4l) {
        launch_pdl(native_nvfp4_wide_tc_gu_kernel<2048, 512>, grid_gu, dim3(256), 0, s,
                   grp_ptr, grp_start, n_groups, ent_tok, X, L, hq);
        launch_pdl(native_nvfp4_wide_tc_down_kernel<2048, 512>, grid_dn, dim3(256), 0, s,
                   grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    } else {
        launch_pdl(native_nvfp4_wide_tc_gu_kernel<2560, 640>, grid_gu, dim3(256), 0, s,
                   grp_ptr, grp_start, n_groups, ent_tok, X, L, hq);
        launch_pdl(native_nvfp4_wide_tc_down_kernel<2560, 640>, grid_dn, dim3(256), 0, s,
                   grp_ptr, grp_start, n_groups, ent_dst, hq, L, out);
    }
    return cudaGetLastError() == cudaSuccess;
}
#endif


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

