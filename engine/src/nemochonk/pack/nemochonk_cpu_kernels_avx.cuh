// pack: nemochonk_cpu_kernels_avx.cuh - part 01 of the nemochonk_cpu_kernels split. AVX2 unpack kernels (2-bit/nibble/flags) and subgroup unpack
// =============================================================================
// engine/src/nemochonk/nemochonk_cpu_kernels.cpp
//
// Multi-ISA quantized CPU kernels (`AVX-512BW/VNNI`, `AVX2 + AVXVNNI`,
// `ARM64 NEON`, portable scalar), hybrid P-core / E-core topology auto-tuner,
// and persistent `JoinWord`-coupled async expert worker pool.
// =============================================================================

#include "strata/nemochonk/nemochonk_cpu_kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>

#if defined(__AVX512F__) && defined(__AVX512BW__)
#include <immintrin.h>
#define STRATA_NC_AVX512 1
#elif defined(__AVX2__)
#include <immintrin.h>
#define STRATA_NC_AVX2 1
#elif defined(__aarch64__) || defined(__ARM_NEON)
#include <arm_neon.h>
#define STRATA_NC_NEON 1
#endif

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#endif

namespace strata::nemochonk {
namespace {

constexpr uint32_t kTileBatchM = 8u;

#if defined(STRATA_NC_AVX512) || defined(STRATA_NC_AVX2)
inline int32_t hsum256_epi32(__m256i v) noexcept {
    const __m128i lo = _mm256_castsi256_si128(v);
    const __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}
#endif

#if defined(STRATA_NC_AVX2)
inline void avx2_unpack_2bit_16(const uint8_t* p, __m256i& u0, __m256i& u1) noexcept {
    const __m128i v    = _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    const __m128i m3   = _mm_set1_epi8(3);
    const __m128i a0   = _mm_and_si128(v, m3);
    const __m128i a1   = _mm_and_si128(_mm_srli_epi16(v, 2), m3);
    const __m128i a2   = _mm_and_si128(_mm_srli_epi16(v, 4), m3);
    const __m128i a3   = _mm_and_si128(_mm_srli_epi16(v, 6), m3);
    const __m128i p01l = _mm_unpacklo_epi8(a0, a1);
    const __m128i p01h = _mm_unpackhi_epi8(a0, a1);
    const __m128i p23l = _mm_unpacklo_epi8(a2, a3);
    const __m128i p23h = _mm_unpackhi_epi8(a2, a3);
    u0 = _mm256_set_m128i(_mm_unpackhi_epi16(p01l, p23l), _mm_unpacklo_epi16(p01l, p23l));
    u1 = _mm256_set_m128i(_mm_unpackhi_epi16(p01h, p23h), _mm_unpacklo_epi16(p01h, p23h));
}

inline void avx2_unpack_nibbles_32(const uint8_t* p, __m256i& u0, __m256i& u1) noexcept {
    const __m256i v   = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
    const __m256i m0f = _mm256_set1_epi8(0x0F);
    const __m256i lo  = _mm256_and_si256(v, m0f);
    const __m256i hi  = _mm256_and_si256(_mm256_srli_epi16(v, 4), m0f);
    const __m256i ul  = _mm256_unpacklo_epi8(lo, hi);
    const __m256i uh  = _mm256_unpackhi_epi8(lo, hi);
    u0 = _mm256_permute2x128_si256(ul, uh, 0x20);
    u1 = _mm256_permute2x128_si256(ul, uh, 0x31);
}

inline void avx2_unpack_flag_bytes_8(const uint8_t* p8, int value, __m256i& f0, __m256i& f1) noexcept {
    const __m256i t    = _mm256_broadcastsi128_si256(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p8)));
    const __m256i idx0 = _mm256_setr_epi8(
        0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
        2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3);
    const __m256i idx1 = _mm256_setr_epi8(
        4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5,
        6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7);
    const __m256i sel = _mm256_set1_epi64x(static_cast<long long>(0x8040201008040201ull));
    const __m256i val = _mm256_set1_epi8(static_cast<char>(value));
    f0 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(t, idx0), sel), sel), val);
    f1 = _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(_mm256_shuffle_epi8(t, idx1), sel), sel), val);
}
#endif

// Unpack a 64-weight subgroup `g in 0..3` of a superblock payload `pl` into `q_u8[64]`
// for unsigned codecs (`CODEC_S2_K..CODEC_S6_K`), OR `w_s8[64]` for signed codecs (`S2_E8P`, `S8_K`).
inline void unpack_sk_subgroup_u8(
    uint8_t        code_id,
    const uint8_t* pl,
    int            g,
    uint8_t        q_u8[64]
) noexcept {
    if (code_id == CODEC_S2_K) {
        const uint8_t* p = pl + g * 16;
        for (int i = 0; i < 16; ++i) {
            const uint8_t b = p[i];
            q_u8[4 * i + 0] = b & 0x03u;
            q_u8[4 * i + 1] = (b >> 2) & 0x03u;
            q_u8[4 * i + 2] = (b >> 4) & 0x03u;
            q_u8[4 * i + 3] = (b >> 6) & 0x03u;
        }
    } else if (code_id == CODEC_S3_K) {
        const uint8_t* p_lo = pl + g * 16;
        const uint8_t* p_hi = pl + 64 + g * 8;
        for (int i = 0; i < 16; ++i) {
            const uint8_t b = p_lo[i];
            q_u8[4 * i + 0] = b & 0x03u;
            q_u8[4 * i + 1] = (b >> 2) & 0x03u;
            q_u8[4 * i + 2] = (b >> 4) & 0x03u;
            q_u8[4 * i + 3] = (b >> 6) & 0x03u;
        }
        for (int m = 0; m < 8; ++m) {
            const uint8_t h = p_hi[m];
            for (int c = 0; c < 8; ++c) {
                q_u8[8 * m + c] |= static_cast<uint8_t>(((h >> c) & 0x01u) << 2);
            }
        }
    } else if (code_id == CODEC_S4_K) {
        const uint8_t* p = pl + g * 32;
        for (int i = 0; i < 32; ++i) {
            const uint8_t b = p[i];
            q_u8[2 * i + 0] = b & 0x0Fu;
            q_u8[2 * i + 1] = (b >> 4) & 0x0Fu;
        }
    } else if (code_id == CODEC_S5_K) {
        const uint8_t* p_lo = pl + g * 32;
        const uint8_t* p_hi = pl + 128 + g * 8;
        for (int i = 0; i < 32; ++i) {
            const uint8_t b = p_lo[i];
            q_u8[2 * i + 0] = b & 0x0Fu;
            q_u8[2 * i + 1] = (b >> 4) & 0x0Fu;
        }
        for (int m = 0; m < 8; ++m) {
            const uint8_t h = p_hi[m];
            for (int c = 0; c < 8; ++c) {
                q_u8[8 * m + c] |= static_cast<uint8_t>(((h >> c) & 0x01u) << 4);
            }
        }
    } else if (code_id == CODEC_S6_K) {
        const uint8_t* p_lo = pl + g * 32;
        const uint8_t* p_hi = pl + 128 + g * 16;
        for (int i = 0; i < 32; ++i) {
            const uint8_t b = p_lo[i];
            q_u8[2 * i + 0] = b & 0x0Fu;
            q_u8[2 * i + 1] = (b >> 4) & 0x0Fu;
        }
        for (int m = 0; m < 16; ++m) {
            const uint8_t h = p_hi[m];
            q_u8[4 * m + 0] |= static_cast<uint8_t>((h & 0x03u) << 4);
            q_u8[4 * m + 1] |= static_cast<uint8_t>(((h >> 2) & 0x03u) << 4);
            q_u8[4 * m + 2] |= static_cast<uint8_t>(((h >> 4) & 0x03u) << 4);
            q_u8[4 * m + 3] |= static_cast<uint8_t>(((h >> 6) & 0x03u) << 4);
        }
    }
}

inline void unpack_e8p_subgroup_s8(
    const uint8_t* pl,
    int            g,
    const uint8_t  tab[256][8],
    int8_t         w_s8[64]
) noexcept {
    const uint8_t* pg = pl + g * 16;
    for (int b8 = 0; b8 < 8; ++b8) {
        const uint8_t  idx8  = pg[2 * b8 + 0];
        const uint8_t  sgn8  = pg[2 * b8 + 1];
        const uint32_t gx_lo = ld32_u16(&tab[idx8][0]);
        const uint32_t gx_hi = ld32_u16(&tab[idx8][4]);
        const uint32_t sx_lo = signed8_e8p(gx_lo, static_cast<uint32_t>(sgn8 & 0x0Fu));
        const uint32_t sx_hi = signed8_e8p(gx_hi, static_cast<uint32_t>(sgn8 >> 4));
        std::memcpy(w_s8 + b8 * 8 + 0, &sx_lo, sizeof(uint32_t));
        std::memcpy(w_s8 + b8 * 8 + 4, &sx_hi, sizeof(uint32_t));
    }
}

// -----------------------------------------------------------------------------
// MXFP4 (`G32`) Multi-Token Kernels (`m_tile <= 8`)
// -----------------------------------------------------------------------------
void gemm_mxfp4_tile(
    const uint8_t*       weight_plane,
    const uint8_t*       scale_plane,
    const BlockQ8_1_G32* const x_rows[kTileBatchM],
    const uint8_t*       tile128_nz,
    uint32_t             m_tile,
    uint32_t             N_out,
    uint32_t             K_in,
    float*               y_out_base,
    uint32_t             y_stride
) noexcept {
    const uint32_t k_half = K_in / 2u;
    const uint32_t k_blk  = K_in / kMxfp4BlockWeights;

#if defined(STRATA_NC_AVX512)
    const __m256i lut256 = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(kMxfp4DoubledInt8Lut)));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
#if defined(__AVX512VNNI__)
    const __m512i bias12 = _mm512_set1_epi8(12);
#else
    const __m256i ones16 = _mm256_set1_epi16(1);
#endif
#elif defined(STRATA_NC_AVX2)
    const __m256i lut256 = _mm256_broadcastsi128_si256(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(kMxfp4DoubledInt8Lut)));
    const __m128i mask0f = _mm_set1_epi8(0x0F);
#if defined(__AVXVNNI__)
    const __m256i bias12 = _mm256_set1_epi8(12);
#else
    const __m256i ones16 = _mm256_set1_epi16(1);
#endif
#elif defined(STRATA_NC_NEON) && defined(__aarch64__)
    const int8x16_t lut128 = vld1q_s8(kMxfp4DoubledInt8Lut);
    const uint8x16_t mask0f = vdupq_n_u8(0x0F);
#endif

    for (uint32_t r = 0; r < N_out; ++r) {
        const uint8_t* w_row = weight_plane + static_cast<size_t>(r) * k_half;
        const uint8_t* s_row = scale_plane  + static_cast<size_t>(r) * k_blk;
        float acc[kTileBatchM]{};

        for (uint32_t b = 0; b < k_blk; ++b) {
            if (tile128_nz && tile128_nz[b >> 2] == 0u) {
                continue;
            }
            const float half_sc = std::ldexp(1.0f, static_cast<int>(s_row[b]) - 128);
            const uint8_t* wb = w_row + static_cast<size_t>(b) * 16u;

#if defined(STRATA_NC_AVX512)
            const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wb));
            const __m128i lo    = _mm_and_si128(raw16, mask0f);
            const __m128i hi    = _mm_and_si128(_mm_srli_epi16(raw16, 4), mask0f);
            const __m256i idx   = _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi));
            const __m256i w2x   = _mm256_shuffle_epi8(lut256, idx);
#if defined(__AVX512VNNI__)
            const __m512i w_u8  = _mm512_add_epi8(_mm512_zextsi256_si512(w2x), bias12);
            for (uint32_t t = 0; t < m_tile; ++t) {
                const BlockQ8_1_G32& xb = x_rows[t][b];
                if (xb.d == 0.0f) continue;
                const __m256i x256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                const __m512i dp   = _mm512_dpbusd_epi32(
                    _mm512_setzero_si512(), w_u8, _mm512_zextsi256_si512(x256));
                const int32_t isum = _mm512_reduce_add_epi32(dp) - 12 * static_cast<int32_t>(xb.sum_q);
                acc[t] += (half_sc * xb.d) * static_cast<float>(isum);
            }
#else
            const __m256i aw = _mm256_abs_epi8(w2x);
            for (uint32_t t = 0; t < m_tile; ++t) {
                const BlockQ8_1_G32& xb = x_rows[t][b];
                if (xb.d == 0.0f) continue;
                const __m256i x256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                const __m256i prod = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(x256, w2x));
                const int32_t isum = hsum256_epi32(_mm256_madd_epi16(prod, ones16));
                acc[t] += (half_sc * xb.d) * static_cast<float>(isum);
            }
#endif
#elif defined(STRATA_NC_AVX2)
            const __m128i raw16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wb));
            const __m128i lo    = _mm_and_si128(raw16, mask0f);
            const __m128i hi    = _mm_and_si128(_mm_srli_epi16(raw16, 4), mask0f);
            const __m256i idx   = _mm256_set_m128i(_mm_unpackhi_epi8(lo, hi), _mm_unpacklo_epi8(lo, hi));
            const __m256i w2x   = _mm256_shuffle_epi8(lut256, idx);
#if defined(__AVXVNNI__)
            const __m256i w_u8  = _mm256_add_epi8(w2x, bias12);
            for (uint32_t t = 0; t < m_tile; ++t) {
                const BlockQ8_1_G32& xb = x_rows[t][b];
                if (xb.d == 0.0f) continue;
                const __m256i x256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                const __m256i dp   = _mm256_dpbusd_epi32(_mm256_setzero_si256(), w_u8, x256);
                const int32_t isum = hsum256_epi32(dp) - 12 * static_cast<int32_t>(xb.sum_q);
                acc[t] += (half_sc * xb.d) * static_cast<float>(isum);
            }
#else
            const __m256i aw = _mm256_abs_epi8(w2x);
            for (uint32_t t = 0; t < m_tile; ++t) {
                const BlockQ8_1_G32& xb = x_rows[t][b];
                if (xb.d == 0.0f) continue;
                const __m256i x256 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs));
                const __m256i prod = _mm256_maddubs_epi16(aw, _mm256_sign_epi8(x256, w2x));
                const int32_t isum = hsum256_epi32(_mm256_madd_epi16(prod, ones16));
                acc[t] += (half_sc * xb.d) * static_cast<float>(isum);
            }
#endif
#elif defined(STRATA_NC_NEON) && defined(__aarch64__)
            const uint8x16_t raw = vld1q_u8(wb);
            const uint8x16_t lo  = vandq_u8(raw, mask0f);
            const uint8x16_t hi  = vshrq_n_u8(raw, 4);
            const uint8x16_t idx0 = vzip1q_u8(lo, hi);
            const uint8x16_t idx1 = vzip2q_u8(lo, hi);
            const int8x16_t  w0   = vqtbl1q_s8(lut128, idx0);
            const int8x16_t  w1   = vqtbl1q_s8(lut128, idx1);
            for (uint32_t t = 0; t < m_tile; ++t) {
                const BlockQ8_1_G32& xb = x_rows[t][b];
                if (xb.d == 0.0f) continue;
                const int8x16_t x0 = vld1q_s8(xb.qs + 0);
                const int8x16_t x1 = vld1q_s8(xb.qs + 16);
#if defined(__ARM_FEATURE_DOTPROD)
                int32x4_t s = vdotq_s32(vdupq_n_s32(0), w0, x0);
                s = vdotq_s32(s, w1, x1);
                const int32_t isum = vaddvq_s32(s);
#else
                int16x8_t p0 = vmull_s8(vget_low_s8(w0), vget_low_s8(x0));
                p0 = vmlal_s8(p0, vget_high_s8(w0), vget_high_s8(x0));
                int16x8_t p1 = vmull_s8(vget_low_s8(w1), vget_low_s8(x1));
                p1 = vmlal_s8(p1, vget_high_s8(w1), vget_high_s8(x1));
                const int32x4_t s = vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1));
                const int32_t isum = vaddvq_s32(s);
#endif
                acc[t] += (half_sc * xb.d) * static_cast<float>(isum);
            }
#else
            int8_t w2x[32];
            for (uint32_t j = 0; j < 16u; ++j) {
                const uint8_t bv = wb[j];
                w2x[2u * j + 0u] = kMxfp4DoubledInt8Lut[bv & 0x0Fu];
                w2x[2u * j + 1u] = kMxfp4DoubledInt8Lut[(bv >> 4) & 0x0Fu];
            }
            for (uint32_t t = 0; t < m_tile; ++t) {
                const BlockQ8_1_G32& xb = x_rows[t][b];
                if (xb.d == 0.0f) continue;
                int32_t isum = 0;
                for (uint32_t j = 0; j < 32u; ++j) {
                    isum += static_cast<int32_t>(w2x[j]) * static_cast<int32_t>(xb.qs[j]);
                }
                acc[t] += (half_sc * xb.d) * static_cast<float>(isum);
            }
#endif
        }

        for (uint32_t t = 0; t < m_tile; ++t) {
            y_out_base[static_cast<size_t>(t) * y_stride + r] = acc[t];
        }
    }
}

// -----------------------------------------------------------------------------
// Superblock (`G64`: `S2_E8P`, `S2_K..S6_K`, `S8_K`) Multi-Token Kernels
