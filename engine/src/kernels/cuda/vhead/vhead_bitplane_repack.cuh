// vhead: part of the vhead_bitplane monolith: the anonymous namespace opening, the Q81Block struct and the three tiled repack kernels (Q8_0, Q6_K, Q4_K/Q5_K) (monolith lines 74-454)
// vhead_bitplane_repack.cuh - part of the vhead_bitplane monolith: the anonymous namespace opening, the Q81Block struct and the three tiled repack kernels (Q8_0, Q6_K, Q4_K/Q5_K) (monolith lines 74-454)

#pragma once

namespace {

constexpr int kTypeQ8_0 = 8;
constexpr int kTypeQ4_K = 12;
constexpr int kTypeQ5_K = 13;
constexpr int kTypeQ6_K = 14;
constexpr float kBoundSafety = 1.005f;
constexpr int kRhoGroups = BitplaneHeadHandle::kRhoGroups;

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36);

#if !defined(__HIPCC__) && (!defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800)
#define STRATA_VHEAD_SM80 1
#else
#define STRATA_VHEAD_SM80 0
#endif

__device__ __forceinline__ int32_t float_to_ordered(float f) {
    const int32_t i = __float_as_int(f);
    return i >= 0 ? i : (i ^ 0x7fffffff);
}

__device__ __forceinline__ float ordered_to_float(int32_t o) {
    return __int_as_float(o >= 0 ? o : (o ^ 0x7fffffff));
}

__device__ __forceinline__ uint32_t float_to_u32_ordered(float f) {
    return (uint32_t) float_to_ordered(f) ^ 0x80000000u;
}

__device__ __forceinline__ unsigned long long pack_val_row(float val, int32_t row) {
    return ((unsigned long long) float_to_u32_ordered(val) << 32) | (unsigned long long) (0xFFFFFFFFu - (uint32_t) row);
}

__device__ __forceinline__ void atomic_max_float(int32_t* addr, float val) {
    atomicMax(addr, float_to_ordered(val));
}

__device__ __forceinline__ uint16_t f32_to_f16_round_up(float v) {
    if (!(v > 0.0f)) return 0u;
    if (v >= 65504.0f) return 0x7C00u;
    uint16_t h = __half_as_ushort(__float2half_rn(v));
    if (__half2float(__ushort_as_half(h)) < v && h < 0x7BFFu) ++h;
    return h;
}

__device__ __forceinline__ uint32_t unpack_s4x4(uint16_t p) {
    const uint32_t v = (uint32_t) (p & 0x000Fu) |
                       ((uint32_t) (p & 0x00F0u) << 4) |
                       ((uint32_t) (p & 0x0F00u) << 8) |
                       ((uint32_t) (p & 0xF000u) << 12);
    return v | ((v & 0x08080808u) * 0x1Eu);
}

#if STRATA_VHEAD_SM80
__device__ __forceinline__ void mma_s8_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

// ---- Load-time lossless tiled repack kernels (ALL types -> 4-bit uint2 hi_tiled + 8-group fp16 rho_sb) ----

__device__ __forceinline__ uint16_t pack_q8_hi4(const int8_t* qs, int k0) {
    const uint16_t h0 = (uint16_t) ((qs[k0 + 0] >> 4) & 0xF);
    const uint16_t h1 = (uint16_t) ((qs[k0 + 1] >> 4) & 0xF);
    const uint16_t h2 = (uint16_t) ((qs[k0 + 2] >> 4) & 0xF);
    const uint16_t h3 = (uint16_t) ((qs[k0 + 3] >> 4) & 0xF);
    return (uint16_t) (h0 | (h1 << 4) | (h2 << 8) | (h3 << 12));
}

__global__ void repack_q8_0_tiled_kernel(const uint8_t* __restrict__ src, uint2* __restrict__ hi_tiled,
                                         uint16_t* __restrict__ d_tiled, uint16_t* __restrict__ rho_sb,
                                         int n_in, int n_out) {
    const int tile = (int) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_tiles = (n_out + 15) >> 4;
    if (tile >= n_tiles) return;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb = n_in >> 5;
    const int bpg = nb / kRhoGroups;
    const int r0 = tile * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const uint8_t* src0 = src + (size_t) (v0 ? r0 : 0) * (size_t) nb * 34u;
    const uint8_t* src1 = src + (size_t) (v1 ? r1 : 0) * (size_t) nb * 34u;

    for (int grp = 0; grp < kRhoGroups; ++grp) {
        double err_sq0 = 0.0, err_sq1 = 0.0;
        const int b_end = (grp + 1) * bpg;
        for (int b = grp * bpg; b < b_end; ++b) {
            uint16_t p00 = 0, p01 = 0, p10 = 0, p11 = 0;
            if (v0) {
                const uint8_t* blk = src0 + (size_t) b * 34u;
                const uint16_t d_bits = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                p00 = pack_q8_hi4(qs, tig * 4);
                p01 = pack_q8_hi4(qs, 16 + tig * 4);
                if (tig == 0) d_tiled[((size_t) tile * nb + b) * 16 + g] = d_bits;
                const float d = __half2float(__ushort_as_half(d_bits));
                int lsq = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c0 = ((int) qs[tig * 4 + j] & 15) - 8;
                    const int c1 = ((int) qs[16 + tig * 4 + j] & 15) - 8;
                    lsq += c0 * c0 + c1 * c1;
                }
                err_sq0 += (double) d * (double) d * (double) lsq;
            } else if (tig == 0) {
                d_tiled[((size_t) tile * nb + b) * 16 + g] = 0;
            }
            if (v1) {
                const uint8_t* blk = src1 + (size_t) b * 34u;
                const uint16_t d_bits = (uint16_t) blk[0] | ((uint16_t) blk[1] << 8);
                const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
                p10 = pack_q8_hi4(qs, tig * 4);
                p11 = pack_q8_hi4(qs, 16 + tig * 4);
                if (tig == 0) d_tiled[((size_t) tile * nb + b) * 16 + 8 + g] = d_bits;
                const float d = __half2float(__ushort_as_half(d_bits));
                int lsq = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c0 = ((int) qs[tig * 4 + j] & 15) - 8;
                    const int c1 = ((int) qs[16 + tig * 4 + j] & 15) - 8;
                    lsq += c0 * c0 + c1 * c1;
                }
                err_sq1 += (double) d * (double) d * (double) lsq;
            } else if (tig == 0) {
                d_tiled[((size_t) tile * nb + b) * 16 + 8 + g] = 0;
            }
            hi_tiled[((size_t) tile * nb + b) * 32 + lane] =
                make_uint2((uint32_t) p00 | ((uint32_t) p10 << 16), (uint32_t) p01 | ((uint32_t) p11 << 16));
        }
        err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 1);
        err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 2);
        err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 1);
        err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 2);
        if (tig == 0) {
            if (v0) rho_sb[(size_t) r0 * kRhoGroups + grp] = f32_to_f16_round_up((float) sqrt(err_sq0) * kBoundSafety);
            if (v1) rho_sb[(size_t) r1 * kRhoGroups + grp] = f32_to_f16_round_up((float) sqrt(err_sq1) * kBoundSafety);
        }
    }
}

__device__ __forceinline__ int decode_q6k_elem(const uint8_t* blk, int sub, int j) {
    const int n = sub >> 3;
    const int rem = sub & 7;
    const int l = (rem & 1) * 16 + j;
    const int qid = rem >> 1;
    const uint8_t* ql_n = blk + 64 * n;
    const uint8_t* qh_n = blk + 128 + 32 * n;
    uint8_t low4 = 0;
    if (qid == 0) low4 = ql_n[l] & 0x0Fu;
    else if (qid == 1) low4 = ql_n[l + 32] & 0x0Fu;
    else if (qid == 2) low4 = ql_n[l] >> 4;
    else low4 = ql_n[l + 32] >> 4;
    const uint8_t hi2 = (qh_n[l] >> (2 * qid)) & 0x03u;
    return (int) (low4 | (hi2 << 4)) - 32;
}

// Q6_K -> 4-bit nibble uint2 hi_tiled (254 MiB) + per-32 fp16 d_tiled (31.8 MiB) for full-rate m16n8k32!
// Zero offset term (centered round-to-nearest hi4 in [-8..7]) with exact FP64 per-group L2 residual norm.
__global__ void repack_q6_k_tiled_kernel(const uint8_t* __restrict__ src, uint2* __restrict__ hi_tiled,
                                         uint16_t* __restrict__ d_tiled, uint16_t* __restrict__ rho_sb,
                                         int n_in, int n_out) {
    const int tile = (int) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_tiles = (n_out + 15) >> 4;
    if (tile >= n_tiles) return;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb = n_in >> 5;
    const int nsb = n_in >> 8;
    const int bpg = nb / kRhoGroups;
    const int r0 = tile * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const uint8_t* src0 = src + (size_t) (v0 ? r0 : 0) * (size_t) nsb * 210u;
    const uint8_t* src1 = src + (size_t) (v1 ? r1 : 0) * (size_t) nsb * 210u;

    for (int grp = 0; grp < kRhoGroups; ++grp) {
        double err_sq0 = 0.0, err_sq1 = 0.0;
        const int b_end = (grp + 1) * bpg;
        for (int b = grp * bpg; b < b_end; ++b) {
            const int sb = b >> 3;
            const int g32 = b & 7;
            const int sub0 = 2 * g32;
            const int sub1 = sub0 + 1;
            uint16_t p00 = 0, p01 = 0, p10 = 0, p11 = 0;

            auto do_row = [&](bool valid, const uint8_t* rsrc, int row_slot, uint16_t& plo, uint16_t& phi, double& esq) {
                float w0[4] = {0.f, 0.f, 0.f, 0.f};
                float w1[4] = {0.f, 0.f, 0.f, 0.f};
                float mn = 0.0f, mx = 0.0f;
                if (valid) {
                    const uint8_t* blk = rsrc + (size_t) sb * 210u;
                    const float d_all = __half2float(__ushort_as_half((uint16_t) blk[208] | ((uint16_t) blk[209] << 8)));
                    const int8_t sc0 = reinterpret_cast<const int8_t*>(blk + 192)[sub0];
                    const int8_t sc1 = reinterpret_cast<const int8_t*>(blk + 192)[sub1];
                    const float ds0 = d_all * (float) sc0;
                    const float ds1 = d_all * (float) sc1;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        w0[j] = ds0 * (float) decode_q6k_elem(blk, sub0, tig * 4 + j);
                        w1[j] = ds1 * (float) decode_q6k_elem(blk, sub1, tig * 4 + j);
                        mn = fminf(mn, fminf(w0[j], w1[j]));
                        mx = fmaxf(mx, fmaxf(w0[j], w1[j]));
                    }
                }
                mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, 1));
                mn = fminf(mn, __shfl_xor_sync(0xffffffffu, mn, 2));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 1));
                mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 2));
                if (!valid) {
                    if (tig == 0) d_tiled[((size_t) tile * nb + b) * 16 + row_slot] = 0;
                    plo = 0;
                    phi = 0;
                    return;
                }
                const float d32 = fmaxf(-mn / 8.0f, mx / 7.0f);
                const __half d_h = __float2half_rn(d32);
                const float d_q = __half2float(d_h);
                if (tig == 0) d_tiled[((size_t) tile * nb + b) * 16 + row_slot] = __half_as_ushort(d_h);
                const float inv_d = (d_q > 0.0f) ? (1.0f / d_q) : 0.0f;
                uint16_t o0 = 0, o1 = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int q0 = (d_q > 0.0f) ? max(-8, min(7, __float2int_rn(w0[j] * inv_d))) : 0;
                    const int q1 = (d_q > 0.0f) ? max(-8, min(7, __float2int_rn(w1[j] * inv_d))) : 0;
                    o0 |= (uint16_t) ((q0 & 0xF) << (4 * j));
                    o1 |= (uint16_t) ((q1 & 0xF) << (4 * j));
                    const double e0 = (double) w0[j] - (double) d_q * (double) q0;
                    const double e1 = (double) w1[j] - (double) d_q * (double) q1;
                    esq += e0 * e0 + e1 * e1;
                }
                plo = o0;
                phi = o1;
            };

            do_row(v0, src0, g, p00, p01, err_sq0);
            do_row(v1, src1, 8 + g, p10, p11, err_sq1);
            hi_tiled[((size_t) tile * nb + b) * 32 + lane] =
                make_uint2((uint32_t) p00 | ((uint32_t) p10 << 16), (uint32_t) p01 | ((uint32_t) p11 << 16));
        }

        err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 1);
        err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 2);
        err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 1);
        err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 2);
        if (tig == 0) {
            if (v0) rho_sb[(size_t) r0 * kRhoGroups + grp] = f32_to_f16_round_up((float) sqrt(err_sq0) * kBoundSafety);
            if (v1) rho_sb[(size_t) r1 * kRhoGroups + grp] = f32_to_f16_round_up((float) sqrt(err_sq1) * kBoundSafety);
        }
    }
}

__device__ __forceinline__ void get_scale_min_k4_u8(int sub, const uint8_t* scales, uint8_t& sc, uint8_t& m) {
    if (sub < 4) {
        sc = scales[sub] & 63u;
        m = scales[sub + 4] & 63u;
    } else {
        sc = (scales[sub + 4] & 0x0Fu) | ((scales[sub - 4] >> 6) << 4);
        m = (scales[sub + 4] >> 4) | ((scales[sub] >> 6) << 4);
    }
}

template <bool IS_Q5K>
__global__ void repack_q45_k_tiled_kernel(const uint8_t* __restrict__ src, uint2* __restrict__ hi_tiled,
                                          uint16_t* __restrict__ d_tiled, uint16_t* __restrict__ m_tiled,
                                          uint16_t* __restrict__ rho_sb, int n_in, int n_out) {
    const int tile = (int) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int n_tiles = (n_out + 15) >> 4;
    if (tile >= n_tiles) return;
    const int lane = threadIdx.x & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int nb = n_in >> 5;
    const int nsb = n_in >> 8;
    const int bpg = nb / kRhoGroups;
    constexpr size_t kBlkBytes = IS_Q5K ? 176u : 144u;
    const int r0 = tile * 16 + g;
    const int r1 = r0 + 8;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    const uint8_t* src0 = src + (size_t) (v0 ? r0 : 0) * (size_t) nsb * kBlkBytes;
    const uint8_t* src1 = src + (size_t) (v1 ? r1 : 0) * (size_t) nsb * kBlkBytes;

    for (int grp = 0; grp < kRhoGroups; ++grp) {
        double err_sq0 = 0.0, err_sq1 = 0.0;
        const int b_end = (grp + 1) * bpg;
        for (int b = grp * bpg; b < b_end; ++b) {
            const int sb = b >> 3;
            const int sub = b & 7;
            const int pair = sub >> 1;
            const int sh = 4 * (sub & 1);
            uint16_t p00 = 0, p01 = 0, p10 = 0, p11 = 0;

            auto do_row = [&](bool valid, const uint8_t* rsrc, int row_slot, uint16_t& plo, uint16_t& phi, double& esq) {
                if (!valid) {
                    if (tig == 0) {
                        d_tiled[((size_t) tile * nb + b) * 16 + row_slot] = 0;
                        m_tiled[((size_t) tile * nb + b) * 16 + row_slot] = 0;
                    }
                    return;
                }
                const uint8_t* blk = rsrc + (size_t) sb * kBlkBytes;
                const float d_all = __half2float(__ushort_as_half((uint16_t) blk[0] | ((uint16_t) blk[1] << 8)));
                const float m_all = __half2float(__ushort_as_half((uint16_t) blk[2] | ((uint16_t) blk[3] << 8)));
                uint8_t sc_u, mn_u;
                get_scale_min_k4_u8(sub, blk + 4, sc_u, mn_u);
                const double d_sub = (double) d_all * (double) sc_u;
                const double m_sub = (double) m_all * (double) mn_u;
                const double d_eff = IS_Q5K ? (2.0 * d_sub) : d_sub;
                const double off_eff = (IS_Q5K ? 16.5 : 8.0) * d_sub - m_sub;
                const __half d_h = __float2half_rn((float) d_eff);
                const __half m_h = __float2half_rn((float) off_eff);
                const double d_q = (double) __half2float(d_h);
                const double off_q = (double) __half2float(m_h);
                if (tig == 0) {
                    d_tiled[((size_t) tile * nb + b) * 16 + row_slot] = __half_as_ushort(d_h);
                    m_tiled[((size_t) tile * nb + b) * 16 + row_slot] = __half_as_ushort(m_h);
                }
                const uint8_t* qs = blk + (IS_Q5K ? 48 : 16) + 32 * pair;
                const uint8_t* qh = blk + 16;
                auto pack4 = [&](int base_k) -> uint16_t {
                    uint16_t out_p = 0;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int k = base_k + j;
                        int q = (qs[k] >> sh) & 0x0F;
                        if constexpr (IS_Q5K) {
                            q |= ((qh[k] >> sub) & 1) << 4;
                            const int v = q - 16;
                            const int hi4 = v >> 1;
                            const double lo = (v & 1) ? 0.5 : -0.5;
                            out_p |= (uint16_t) ((hi4 & 0xF) << (4 * j));
                            const double e = (d_eff - d_q) * (double) hi4 + (off_eff - off_q) + d_sub * lo;
                            esq += e * e;
                        } else {
                            const int hi4 = q - 8;
                            out_p |= (uint16_t) ((hi4 & 0xF) << (4 * j));
                            const double e = (d_eff - d_q) * (double) hi4 + (off_eff - off_q);
                            esq += e * e;
                        }
                    }
                    return out_p;
                };
                plo = pack4(tig * 4);
                phi = pack4(16 + tig * 4);
            };

            do_row(v0, src0, g, p00, p01, err_sq0);
            do_row(v1, src1, 8 + g, p10, p11, err_sq1);
            hi_tiled[((size_t) tile * nb + b) * 32 + lane] =
                make_uint2((uint32_t) p00 | ((uint32_t) p10 << 16), (uint32_t) p01 | ((uint32_t) p11 << 16));
        }

        err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 1);
        err_sq0 += __shfl_xor_sync(0xffffffffu, err_sq0, 2);
        err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 1);
        err_sq1 += __shfl_xor_sync(0xffffffffu, err_sq1, 2);
        if (tig == 0) {
            if (v0) rho_sb[(size_t) r0 * kRhoGroups + grp] = f32_to_f16_round_up((float) sqrt(err_sq0) * kBoundSafety);
            if (v1) rho_sb[(size_t) r1 * kRhoGroups + grp] = f32_to_f16_round_up((float) sqrt(err_sq1) * kBoundSafety);
        }
    }
}
