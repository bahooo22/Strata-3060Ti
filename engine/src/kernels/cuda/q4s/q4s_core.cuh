// q4s: part of the Q4S expert monolith: helpers, using-declarations and the first templates (monolith lines 43-270)
// q4s_core.cuh - part of the Q4S expert monolith: helpers, using-declarations and the first templates (monolith lines 43-270)

#pragma once


using strata::core::Q4sBlobHeader;
using strata::core::kQ4sFlagHasSxd;
using strata::core::kQ4sHeaderBytes;
using strata::q4lite::build_e8p_codebook;
using strata::q4lite::code_signed;
using strata::q4lite::kNorm128;
using strata::q4lite::q4_silu;
using strata::q4lite::sb_bytes;
using strata::q4lite::sk_half;

constexpr unsigned kFullMask = 0xFFFFFFFFu;
constexpr int kMaxDevices = 64;

// -----------------------------------------------------------------------------
// Low-level device arithmetic helpers (scalar registers only, zero local arrays)
// -----------------------------------------------------------------------------

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        v += __shfl_xor_sync(kFullMask, v, off);
    }
    return v;
}

__device__ __forceinline__ uint32_t ld16_u(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 8);
}

__device__ __forceinline__ uint32_t swar_sub4(uint32_t x, uint32_t y) {
    return ((x | 0x80808080u) - (y & 0x7F7F7F7Fu)) ^ ((x ^ ~y) & 0x80808080u);
}

// u / 255.0f correctly rounded for all u in [0, 255], matching q4_moe.cu and q4_moe_cpu.cpp.
__device__ __forceinline__ float div255(uint32_t u) {
    const float uf = __uint_as_float(u | 0x4B000000u) - 8388608.0f;
    const float rcp = 1.0f / 255.0f;
    const float q = uf * rcp;
    const float r = fmaf(-q, 255.0f, uf);
    return fmaf(r, rcp, q);
}

// Cleanroom IEEE-754 zero-I2F conversion for signed |v| <= 4194303 (2^22 - 1):
// 0x4B400000u is 1.5 * 2^23 = 12582912.0f; avoids quarter-rate I2F stalls on GeForce sm_86/89/120.
__device__ __forceinline__ float i2f_fast(int32_t v) {
    return __uint_as_float(0x4B400000u + static_cast<uint32_t>(v)) - 12582912.0f;
}

// One warp = one 128-element FWHT block (4 consecutive elements per lane).
// Scalar references only (zero local array). 0-ULP identical to strata::q4lite::cpu::fwht128.
__device__ __forceinline__ void fwht128_warp(float& v0, float& v1, float& v2, float& v3, int lane) {
    const float a0 = v0 + v1;
    const float a1 = v0 - v1;
    const float a2 = v2 + v3;
    const float a3 = v2 - v3;
    v0 = a0 + a2;
    v1 = a1 + a3;
    v2 = a0 - a2;
    v3 = a1 - a3;
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const bool upper = (lane & mask) != 0;
        const float p0 = __shfl_xor_sync(kFullMask, v0, mask);
        const float p1 = __shfl_xor_sync(kFullMask, v1, mask);
        const float p2 = __shfl_xor_sync(kFullMask, v2, mask);
        const float p3 = __shfl_xor_sync(kFullMask, v3, mask);
        v0 = upper ? (p0 - v0) : (v0 + p0);
        v1 = upper ? (p1 - v1) : (v1 + p1);
        v2 = upper ? (p2 - v2) : (v2 + p2);
        v3 = upper ? (p3 - v3) : (v3 + p3);
    }
    v0 *= kNorm128;
    v1 *= kNorm128;
    v2 *= kNorm128;
    v3 *= kNorm128;
}

// Load shared codebook table for code 1 (S1.5 trits) or code 7 (E8P magnitudes).
__device__ __forceinline__ void ensure_tab_dyn(int code, int& tab_kind, uint32_t* s_tab,
                                               const uint32_t* e8p, const uint32_t* trit,
                                               int tid, int nthreads) {
    const int want = (code == 1) ? 1 : (code == 7) ? 7 : 0;
    if (want != 0 && tab_kind != want) {
        __syncthreads();
        const uint32_t* src = (want == 7) ? e8p : trit;
        for (int i = tid; i < 512; i += nthreads) {
            s_tab[i] = src[i];
        }
        __syncthreads();
        tab_kind = want;
    }
}

template <int C>
__device__ __forceinline__ void fill_tab_static(uint32_t* s_tab, const uint32_t* e8p,
                                                const uint32_t* trit, int tid, int nthreads) {
    if constexpr (C == 7) {
        for (int i = tid; i < 512; i += nthreads) s_tab[i] = e8p[i];
        __syncthreads();
    } else if constexpr (C == 1) {
        for (int i = tid; i < 512; i += nthreads) s_tab[i] = trit[i];
        __syncthreads();
    }
}

// Unpack 8 consecutive weights (8*lane .. 8*lane+7) of a 256-weight superblock into two 4-byte words (w0, w1).
// Signed int8 for codes 1, 7, 8; unsigned raw bits for codes 2..6.
template <int C>
__device__ __forceinline__ void unpack8(const uint8_t* blk, int lane, const uint32_t* tab,
                                        uint32_t& w0, uint32_t& w1) {
    const uint8_t* pl = blk + 6;
    if constexpr (C == 7) {
        const uint32_t v = ld16_u(pl + 2 * lane);
        const uint32_t idx = v & 0xFFu;
        const uint32_t sg = v >> 8;
        const uint32_t m0 = tab[idx * 2];
        const uint32_t m1 = tab[idx * 2 + 1];
        const uint32_t n0 = (((sg & 15u) * 0x00204081u) & 0x01010101u) * 255u;
        const uint32_t n1 = ((((sg >> 4) & 15u) * 0x00204081u) & 0x01010101u) * 255u;
        w0 = swar_sub4(m0 ^ n0, n0);
        w1 = swar_sub4(m1 ^ n1, n1);
    } else if constexpr (C == 1) {
        const int p = 8 * lane;
        const int k0 = p / 5;
        const int o = p - 5 * k0;
        const int b0 = pl[k0], b1 = pl[k0 + 1], b2 = pl[k0 + 2];
        const uint64_t u0 = static_cast<uint64_t>(tab[2 * b0]) | (static_cast<uint64_t>(tab[2 * b0 + 1]) << 32);
        const uint64_t u1 = static_cast<uint64_t>(tab[2 * b1]) | (static_cast<uint64_t>(tab[2 * b1 + 1]) << 32);
        const uint64_t u2 = static_cast<uint64_t>(tab[2 * b2]) | (static_cast<uint64_t>(tab[2 * b2 + 1]) << 32);
        const uint64_t lo = u0 | (u1 << 40);
        const uint64_t hi = (u1 >> 24) | (u2 << 16);
        const uint64_t win = (lo >> (8 * o)) | ((hi << (63 - 8 * o)) << 1);
        w0 = static_cast<uint32_t>(win);
        w1 = static_cast<uint32_t>(win >> 32);
    } else if constexpr (C == 8) {
        const int idx0 = lane * 8;
        w0 = static_cast<uint32_t>(pl[idx0]) | (static_cast<uint32_t>(pl[idx0 + 1]) << 8) |
             (static_cast<uint32_t>(pl[idx0 + 2]) << 16) | (static_cast<uint32_t>(pl[idx0 + 3]) << 24);
        w1 = static_cast<uint32_t>(pl[idx0 + 4]) | (static_cast<uint32_t>(pl[idx0 + 5]) << 8) |
             (static_cast<uint32_t>(pl[idx0 + 6]) << 16) | (static_cast<uint32_t>(pl[idx0 + 7]) << 24);
    } else if constexpr (C == 2 || C == 3) {
        const int nb2 = lane * 2;
        const uint32_t c0 = pl[nb2], c1 = pl[nb2 + 1];
        uint32_t a = (c0 & 3u) | (((c0 >> 2) & 3u) << 8) | (((c0 >> 4) & 3u) << 16) | (((c0 >> 6) & 3u) << 24);
        uint32_t b = (c1 & 3u) | (((c1 >> 2) & 3u) << 8) | (((c1 >> 4) & 3u) << 16) | (((c1 >> 6) & 3u) << 24);
        if constexpr (C == 3) {
            const uint32_t hb = pl[64 + lane];
            a |= ((hb & 1u) << 2) | (((hb >> 1) & 1u) << 10) | (((hb >> 2) & 1u) << 18) | (((hb >> 3) & 1u) << 26);
            b |= (((hb >> 4) & 1u) << 2) | (((hb >> 5) & 1u) << 10) | (((hb >> 6) & 1u) << 18) | (((hb >> 7) & 1u) << 26);
        }
        w0 = a;
        w1 = b;
    } else {
        // C == 4, 5, 6
        const int nb = lane * 4;
        const uint32_t b0 = pl[nb], b1 = pl[nb + 1], b2 = pl[nb + 2], b3 = pl[nb + 3];
        uint32_t a = (b0 & 0xFu) | ((b0 >> 4) << 8) | ((b1 & 0xFu) << 16) | ((b1 >> 4) << 24);
        uint32_t b = (b2 & 0xFu) | ((b2 >> 4) << 8) | ((b3 & 0xFu) << 16) | ((b3 >> 4) << 24);
        if constexpr (C == 5) {
            const uint32_t hb = pl[128 + lane];
            a |= ((hb & 1u) << 4) | (((hb >> 1) & 1u) << 12) | (((hb >> 2) & 1u) << 20) | (((hb >> 3) & 1u) << 28);
            b |= (((hb >> 4) & 1u) << 4) | (((hb >> 5) & 1u) << 12) | (((hb >> 6) & 1u) << 20) | (((hb >> 7) & 1u) << 28);
        } else if constexpr (C == 6) {
            const uint32_t h0 = pl[128 + lane * 2], h1 = pl[128 + lane * 2 + 1];
            a |= ((h0 & 3u) << 4) | (((h0 >> 2) & 3u) << 12) | (((h0 >> 4) & 3u) << 20) | (((h0 >> 6) & 3u) << 28);
            b |= ((h1 & 3u) << 4) | (((h1 >> 2) & 3u) << 12) | (((h1 >> 4) & 3u) << 20) | (((h1 >> 6) & 3u) << 28);
        }
        w0 = a;
        w1 = b;
    }
}

}  // namespace

template <int C>
__device__ __forceinline__ void unpack8_public(const uint8_t* blk, int lane, const uint32_t* tab,
                                               uint32_t& w0, uint32_t& w1) {
    unpack8<C>(blk, lane, tab, w0, w1);
}

namespace {

// Runtime-code unpack8 -> (w0, w1, is_signed, half_offset) so decode/scalar kernels stay tiny in I-cache & registers.
__device__ __forceinline__ void unpack8_dyn(int code, const uint8_t* blk, int lane, const uint32_t* tab,
                                            uint32_t& w0, uint32_t& w1) {
    switch (code) {
    case 1: unpack8<1>(blk, lane, tab, w0, w1); break;
    case 2: unpack8<2>(blk, lane, tab, w0, w1); break;
    case 3: unpack8<3>(blk, lane, tab, w0, w1); break;
    case 4: unpack8<4>(blk, lane, tab, w0, w1); break;
    case 5: unpack8<5>(blk, lane, tab, w0, w1); break;
    case 6: unpack8<6>(blk, lane, tab, w0, w1); break;
    case 7: unpack8<7>(blk, lane, tab, w0, w1); break;
    case 8: unpack8<8>(blk, lane, tab, w0, w1); break;
    default: w0 = 0; w1 = 0; break;
    }
}

__device__ __forceinline__ void decode_q8_f32(uint32_t w0, uint32_t w1, bool is_signed, float half,
                                              float& q0, float& q1, float& q2, float& q3,
                                              float& q4, float& q5, float& q6, float& q7) {
    const uint32_t p0 = is_signed ? (w0 ^ 0x80808080u) : w0;
    const uint32_t p1 = is_signed ? (w1 ^ 0x80808080u) : w1;
    const float bias = is_signed ? 8388736.0f : 8388608.0f;
    if (is_signed) {
        q0 = __uint_as_float((p0 & 0xFFu) | 0x4B000000u) - bias;
        q1 = __uint_as_float(((p0 >> 8) & 0xFFu) | 0x4B000000u) - bias;
        q2 = __uint_as_float(((p0 >> 16) & 0xFFu) | 0x4B000000u) - bias;
        q3 = __uint_as_float(((p0 >> 24) & 0xFFu) | 0x4B000000u) - bias;
        q4 = __uint_as_float((p1 & 0xFFu) | 0x4B000000u) - bias;
        q5 = __uint_as_float(((p1 >> 8) & 0xFFu) | 0x4B000000u) - bias;
        q6 = __uint_as_float(((p1 >> 16) & 0xFFu) | 0x4B000000u) - bias;
        q7 = __uint_as_float(((p1 >> 24) & 0xFFu) | 0x4B000000u) - bias;
    } else {
        q0 = (__uint_as_float((p0 & 0xFFu) | 0x4B000000u) - bias) - half;
        q1 = (__uint_as_float(((p0 >> 8) & 0xFFu) | 0x4B000000u) - bias) - half;
        q2 = (__uint_as_float(((p0 >> 16) & 0xFFu) | 0x4B000000u) - bias) - half;
        q3 = (__uint_as_float(((p0 >> 24) & 0xFFu) | 0x4B000000u) - bias) - half;
        q4 = (__uint_as_float((p1 & 0xFFu) | 0x4B000000u) - bias) - half;
        q5 = (__uint_as_float(((p1 >> 8) & 0xFFu) | 0x4B000000u) - bias) - half;
        q6 = (__uint_as_float(((p1 >> 16) & 0xFFu) | 0x4B000000u) - bias) - half;
        q7 = (__uint_as_float(((p1 >> 24) & 0xFFu) | 0x4B000000u) - bias) - half;
    }
}

__device__ __forceinline__ float dot8_fma(float q0, float q1, float q2, float q3,
                                          float q4, float q5, float q6, float q7,
                                          const float* xptr) {
    const float4* xp = reinterpret_cast<const float4*>(xptr);
    const float4 xa = xp[0];
    const float4 xb = xp[1];
    float s = 0.0f;
    s = fmaf(q0, xa.x, s);
    s = fmaf(q1, xa.y, s);
    s = fmaf(q2, xa.z, s);
    s = fmaf(q3, xa.w, s);
    s = fmaf(q4, xb.x, s);
    s = fmaf(q5, xb.y, s);
    s = fmaf(q6, xb.z, s);
    s = fmaf(q7, xb.w, s);
    return s;
}

