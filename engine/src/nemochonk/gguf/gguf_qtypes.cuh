// gguf: gguf_qtypes.cuh - part 01 of the gguf split. GGUF quant type names/sizes and block geometry


#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unordered_map>
#include <vector>

#ifndef _WIN32
#include <fcntl.h>
#include <unistd.h>
#endif

namespace strata::nemochonk {

// Unified quantization type across BOTH Safetensors (BF16/FP8/MXFP4_OCP/S*_K) and GGUF (F32/F16/Q*_K/Q8_0/MXFP4_BLK).
enum class NcQuantType : uint8_t {
    BF16      = 0,
    FP8_B32   = 1,
    F32       = 2,
    F16       = 3,
    Q8_0      = 4,   // 32 elems, 34 B
    Q3_K      = 5,   // 256 elems, 110 B
    Q4_K      = 6,   // 256 elems, 144 B
    Q5_K      = 7,   // 256 elems, 176 B
    Q6_K      = 8,   // 256 elems, 210 B
    MXFP4_OCP = 9,   // Safetensors split OCP MXFP4: packed[K/2] (interleaved lo/hi) + e8m0[K/32]
    MXFP4_BLK = 10,  // GGUF type 39: 32 elems, 17 B (1B UE8M0 + 16B split lo=0..15 / hi=16..31)
    S4_K      = 11,  // Strata S4_K (256 elems, 134 B, fwht64)
    S3_K      = 12,  // Strata S3_K (256 elems, 102 B, fwht64)
    S2_K      = 13,  // Strata S2_K (256 elems, 70 B, fwht64)
    Q2_K      = 17,  // 256 elems, 84 B
    Q4_0      = 24,  // 32 elems, 18 B
    Q4_1      = 25,  // 32 elems, 20 B
    Q5_0      = 26,  // 32 elems, 22 B
    Q5_1      = 27,  // 32 elems, 24 B
    UNKNOWN   = 255
};

inline bool nc_qtype_from_gguf(uint32_t gid, NcQuantType& out) noexcept {
    switch (gid) {
        case 0:  out = NcQuantType::F32;       return true;
        case 1:  out = NcQuantType::F16;       return true;
        case 2:  out = NcQuantType::Q4_0;      return true;
        case 3:  out = NcQuantType::Q4_1;      return true;
        case 6:  out = NcQuantType::Q5_0;      return true;
        case 7:  out = NcQuantType::Q5_1;      return true;
        case 8:  out = NcQuantType::Q8_0;      return true;
        case 10: out = NcQuantType::Q2_K;      return true;
        case 11: out = NcQuantType::Q3_K;      return true;
        case 12: out = NcQuantType::Q4_K;      return true;
        case 13: out = NcQuantType::Q5_K;      return true;
        case 14: out = NcQuantType::Q6_K;      return true;
        case 30: out = NcQuantType::BF16;      return true;
        case 39: out = NcQuantType::MXFP4_BLK; return true;
        default: out = NcQuantType::UNKNOWN;   return false;
    }
}

inline const char* nc_qtype_name(NcQuantType qt) noexcept {
    switch (qt) {
        case NcQuantType::BF16:      return "BF16";
        case NcQuantType::FP8_B32:   return "FP8_B32";
        case NcQuantType::F32:       return "F32";
        case NcQuantType::F16:       return "F16";
        case NcQuantType::Q4_0:      return "Q4_0";
        case NcQuantType::Q4_1:      return "Q4_1";
        case NcQuantType::Q5_0:      return "Q5_0";
        case NcQuantType::Q5_1:      return "Q5_1";
        case NcQuantType::Q8_0:      return "Q8_0";
        case NcQuantType::Q2_K:      return "Q2_K";
        case NcQuantType::Q3_K:      return "Q3_K";
        case NcQuantType::Q4_K:      return "Q4_K";
        case NcQuantType::Q5_K:      return "Q5_K";
        case NcQuantType::Q6_K:      return "Q6_K";
        case NcQuantType::MXFP4_OCP: return "MXFP4";
        case NcQuantType::MXFP4_BLK: return "MXFP4_BLK";
        case NcQuantType::S4_K:      return "S4_K";
        case NcQuantType::S3_K:      return "S3_K";
        case NcQuantType::S2_K:      return "S2_K";
        default:                     return "UNKNOWN";
    }
}

inline int nc_qtype_block_elems(NcQuantType qt) noexcept {
    switch (qt) {
        case NcQuantType::F32:
        case NcQuantType::F16:
        case NcQuantType::BF16:      return 1;
        case NcQuantType::FP8_B32:
        case NcQuantType::Q4_0:
        case NcQuantType::Q4_1:
        case NcQuantType::Q5_0:
        case NcQuantType::Q5_1:
        case NcQuantType::Q8_0:
        case NcQuantType::MXFP4_OCP:
        case NcQuantType::MXFP4_BLK: return 32;
        case NcQuantType::Q2_K:
        case NcQuantType::Q3_K:
        case NcQuantType::Q4_K:
        case NcQuantType::Q5_K:
        case NcQuantType::Q6_K:
        case NcQuantType::S4_K:
        case NcQuantType::S3_K:
        case NcQuantType::S2_K:
        return 256;
        default:                     return 0;
    }
}

inline size_t nc_qtype_block_bytes(NcQuantType qt) noexcept {
    switch (qt) {
        case NcQuantType::F32:       return 4;
        case NcQuantType::F16:
        case NcQuantType::BF16:      return 2;
        case NcQuantType::FP8_B32:   return 33;   // 32B FP8 + 1B UE8M0
        case NcQuantType::Q4_0:      return 18;
        case NcQuantType::Q4_1:      return 20;
        case NcQuantType::Q5_0:      return 22;
        case NcQuantType::Q5_1:      return 24;
        case NcQuantType::Q8_0:      return 34;
        case NcQuantType::Q2_K:      return 84;
        case NcQuantType::Q3_K:      return 110;
        case NcQuantType::Q4_K:      return 144;
        case NcQuantType::Q5_K:      return 176;
        case NcQuantType::Q6_K:      return 210;
        case NcQuantType::MXFP4_OCP: return 17;   // 16B packed + 1B UE8M0
        case NcQuantType::MXFP4_BLK: return 17;   // 1B UE8M0 + 16B split lo/hi
        case NcQuantType::S4_K:      return 134;
        case NcQuantType::S3_K:      return 102;
        case NcQuantType::S2_K:      return 70;
        default:                     return 0;
    }
}

inline size_t nc_qtype_row_bytes(NcQuantType qt, int64_t K) noexcept {
    const int be = nc_qtype_block_elems(qt);
    const size_t bb = nc_qtype_block_bytes(qt);
    if (K <= 0 || be <= 0 || bb == 0 || (K % be) != 0) return 0;
    const uint64_t nblk = (uint64_t)(K / be);
    if (nblk > (uint64_t)(SIZE_MAX / bb)) return 0;
    return (size_t)nblk * bb;
}

inline bool nc_qtype_is_kquant(NcQuantType qt) noexcept {
    return qt == NcQuantType::Q4_0 || qt == NcQuantType::Q4_1 ||
           qt == NcQuantType::Q5_0 || qt == NcQuantType::Q5_1 ||
           qt == NcQuantType::Q8_0 || qt == NcQuantType::Q2_K ||
           qt == NcQuantType::Q3_K || qt == NcQuantType::Q4_K ||
           qt == NcQuantType::Q5_K || qt == NcQuantType::Q6_K;
}

inline bool nc_qtype_is_sk(NcQuantType qt) noexcept {
    return qt == NcQuantType::S4_K || qt == NcQuantType::S3_K || qt == NcQuantType::S2_K;
}

// ---- Scalar IEEE FP16 / BF16 / UE8M0 / K-quant reference dequant helpers (CPU embedding lookup + small weights + tests) ----
namespace nc_dq {

inline uint16_t rd_u16(const uint8_t* p) noexcept {
    uint16_t v; std::memcpy(&v, p, 2); return v;
}
inline uint32_t rd_u32(const uint8_t* p) noexcept {
    uint32_t v; std::memcpy(&v, p, 4); return v;
}

inline float fp16_to_f32(uint16_t h) noexcept {
    const uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x03FFu;
    uint32_t u = 0;
    if (e == 0) {
        if (m == 0) {
            u = s;
        } else {
            // subnormal
            uint32_t mm = m;
            int shift = -14;
            while ((mm & 0x0400u) == 0) { mm <<= 1; --shift; }
            mm &= 0x03FFu;
            u = s | ((uint32_t)(shift + 127) << 23) | (mm << 13);
        }
    } else if (e == 31) {
        u = s | 0x7F800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f; std::memcpy(&f, &u, 4); return f;
}

inline float bf16_to_f32(uint16_t b) noexcept {
    uint32_t u = (uint32_t)b << 16;
    float f; std::memcpy(&f, &u, 4); return f;
}

inline uint16_t f32_to_bf16_rn(float f) noexcept {
    uint32_t u; std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (uint16_t)((u >> 16) | 0x0040u);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

inline float e8m0_to_f32(uint8_t e) noexcept {
    if (e == 0) return 0.0f;
    uint32_t u = (uint32_t)e << 23;
    float f; std::memcpy(&f, &u, 4); return f;
}

// 6-bit (scale, min) pair number j (0..7) of a Q4_K / Q5_K block: s points at its 12 scale bytes.
// Pairs 0..3 are the low 6 bits of bytes 0..3 (scales) and 4..7 (mins); pairs 4..7 keep their low 4 bits in
// byte 8+i (scale: low nibble, min: high nibble) and their top 2 bits in the two high bits of byte i (scale) and byte 4+i (min), i = j-4.
inline void k4_scale_min(int j, const uint8_t* s, uint8_t& sc, uint8_t& mn) noexcept {
    if (j < 4) {
        sc = (uint8_t)(s[j] & 0x3Fu);
        mn = (uint8_t)(s[j + 4] & 0x3Fu);
        return;
    }
    const int i = j - 4;
    sc = (uint8_t)((s[8 + i] & 0x0Fu) | ((s[i] >> 6) << 4));
    mn = (uint8_t)((s[8 + i] >> 4) | ((s[4 + i] >> 6) << 4));
}

inline void dequant_q8_0_block(const uint8_t* b, float* out) noexcept {
    const float d = fp16_to_f32(rd_u16(b));
    for (int i = 0; i < 32; ++i) out[i] = (float)(int8_t)b[2 + i] * d;
}

// Q4_K, 144 B / 256 elements: d, dmin (fp16), 12 scale bytes, 128 nibble bytes.  Sub-block j = 2*(e/64) + (e%64)/32 has 32 elements;
// even sub-blocks use the low nibbles of qs[32*(j/2) ..+32], odd ones the high nibbles of the same bytes.
inline void dequant_q4_k_block(const uint8_t* b, float* out) noexcept {
    const float d = fp16_to_f32(rd_u16(b));
    const float dmin = fp16_to_f32(rd_u16(b + 2));
    const uint8_t* sc = b + 4;
    const uint8_t* qs = b + 16;
    for (int e = 0; e < 256; ++e) {
        const int j = (e >> 5);                    // sub-block 0..7
        const uint8_t byte = qs[((j >> 1) << 5) + (e & 31)];
        const uint32_t n = (j & 1) ? (uint32_t)(byte >> 4) : (uint32_t)(byte & 15u);
        uint8_t s, m;
        k4_scale_min(j, sc, s, m);
        out[e] = (d * (float)s) * (float)n - (dmin * (float)m);
    }
}

// Q5_K, 176 B / 256 elements: as Q4_K plus 32 bytes qh whose bit j of byte (e%32) is the 5th bit of element e in sub-block j.
inline void dequant_q5_k_block(const uint8_t* b, float* out) noexcept {
    const float d = fp16_to_f32(rd_u16(b));
    const float dmin = fp16_to_f32(rd_u16(b + 2));
    const uint8_t* sc = b + 4;
    const uint8_t* qh = b + 16;
    const uint8_t* qs = b + 48;
    for (int e = 0; e < 256; ++e) {
        const int j = (e >> 5);
        const int l = e & 31;
        const uint8_t byte = qs[((j >> 1) << 5) + l];
        const uint32_t n = ((j & 1) ? (uint32_t)(byte >> 4) : (uint32_t)(byte & 15u)) | ((uint32_t)((qh[l] >> j) & 1u) << 4);
        uint8_t s, m;
        k4_scale_min(j, sc, s, m);
        out[e] = (d * (float)s) * (float)(int)n - (dmin * (float)m);
    }
}

// Q6_K, 210 B / 256 elements: ql[128] (4 low bits), qh[64] (2 high bits), 16 int8 scales (one per 16 elements), d (fp16) at byte 208.
// Element e: half h = e/128, quarter s = (e%128)/32, lane l = e%32.  Low bits: ql[64h + l + 32*(s&1)], low nibble for s<2 and high nibble for s>=2.
// High bits: (qh[32h + l] >> 2s) & 3.  Scale: sc[8h + l/16 + 2s].
inline void dequant_q6_k_block(const uint8_t* b, float* out) noexcept {
    const uint8_t* ql = b;
    const uint8_t* qh = b + 128;
    const int8_t*  sc = reinterpret_cast<const int8_t*>(b + 192);
    const float d = fp16_to_f32(rd_u16(b + 208));
    for (int e = 0; e < 256; ++e) {
        const int h = e >> 7, s = (e >> 5) & 3, l = e & 31;
        const uint8_t lo_byte = ql[(h << 6) + l + ((s & 1) << 5)];
        const int lo = (s < 2) ? (lo_byte & 0x0F) : (lo_byte >> 4);
        const int hi = (qh[(h << 5) + l] >> (2 * s)) & 3;
        const int q = (lo | (hi << 4)) - 32;
        out[e] = d * (float)sc[(h << 3) + (l >> 4) + 2 * s] * (float)q;
    }
}

inline void dequant_q3_k_block(const uint8_t* b, float* out) noexcept {
    const uint8_t* hm = b;
    const uint8_t* qs = b + 32;
    const uint8_t* sc = b + 96;
    const float d = fp16_to_f32(rd_u16(b + 108));
    int u[16];
    for (int t = 0; t < 16; ++t) {
        const int lo4 = (t < 8) ? (sc[t] & 15) : (sc[t - 8] >> 4);
        const int hi2 = (sc[8 + (t & 3)] >> (2 * (t >> 2))) & 3;
        u[t] = lo4 + 16 * hi2;
    }
    for (int h = 0; h < 2; ++h) {
        for (int s = 0; s < 4; ++s) {
            for (int l = 0; l < 32; ++l) {
                const int e = 128 * h + 32 * s + l;
                const int lo = (qs[32 * h + l] >> (2 * s)) & 3;
                const int hb = (hm[l] >> (4 * h + s)) & 1;
                const int q = hb ? lo : (lo - 4);
                out[e] = d * (float)(u[e >> 4] - 32) * (float)q;
            }
        }
    }
}

inline void dequant_mxfp4_blk(const uint8_t* b, float* out) noexcept {
    static constexpr float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    const float sc = e8m0_to_f32(b[0]);
    for (int j = 0; j < 16; ++j) {
        const uint8_t v = b[1 + j];
        out[j]      = sc * kLut[v & 0x0Fu];
        out[j + 16] = sc * kLut[v >> 4];
    }
}
// Q2_K, 84 B / 256 elements: 16 scale bytes (low nibble scale, high nibble min; one per 16 elements), qs[64] of 2-bit values, d, dmin (fp16).
// Element e: half h = e/128, plane s = (e%128)/32, lane l = e%32 -> 2 bits at shift 2s of qs[32h + l].
inline void dequant_q2_k_block(const uint8_t* p, float* out) noexcept {
    const uint8_t* sc = p;
    const uint8_t* qs = p + 16;
    const float d = fp16_to_f32(rd_u16(p + 80));
    const float dmin = fp16_to_f32(rd_u16(p + 82));
    for (int e = 0; e < 256; ++e) {
        const int h = e >> 7, s = (e >> 5) & 3, l = e & 31;
        const uint32_t q = (qs[(h << 5) + l] >> (2 * s)) & 3u;
        const uint8_t sm = sc[e >> 4];
        out[e] = (d * (float)(sm & 15u)) * (float)q - (dmin * (float)(sm >> 4));
    }
}
// Q4_0, 18 B / 32 elements: d (fp16) then 16 bytes; element i < 16 is the low nibble of byte i, element i >= 16 the high nibble of byte i-16; value (n-8)*d.
inline void dequant_q4_0_block(const uint8_t* p, float* out) noexcept {
    const float d = fp16_to_f32(rd_u16(p));
    const uint8_t* qs = p + 2;
    for (int i = 0; i < 32; ++i) {
        const int n = (i < 16) ? (qs[i] & 15) : (qs[i - 16] >> 4);
        out[i] = d * (float)(n - 8);
    }
}

// Q4_1, 20 B / 32 elements: d, m (fp16) then 16 nibble bytes laid out as Q4_0; value n*d + m.
inline void dequant_q4_1_block(const uint8_t* p, float* out) noexcept {
    const float d = fp16_to_f32(rd_u16(p));
    const float m = fp16_to_f32(rd_u16(p + 2));
    const uint8_t* qs = p + 4;
    for (int i = 0; i < 32; ++i) {
        const int n = (i < 16) ? (qs[i] & 15) : (qs[i - 16] >> 4);
        out[i] = d * (float)n + m;
    }
}

// Q5_0, 22 B / 32 elements: d (fp16), qh (32 bits, bit i = 5th bit of element i), 16 nibble bytes laid out as Q4_0; value (n | bit<<4) - 16, times d.
inline void dequant_q5_0_block(const uint8_t* p, float* out) noexcept {
    const float d = fp16_to_f32(rd_u16(p));
    const uint32_t qh = rd_u32(p + 2);
    const uint8_t* qs = p + 6;
    for (int i = 0; i < 32; ++i) {
        const int n = (i < 16) ? (qs[i] & 15) : (qs[i - 16] >> 4);
        const int x = (n | (int)(((qh >> i) & 1u) << 4)) - 16;
        out[i] = d * (float)x;
    }
}

// Q5_1, 24 B / 32 elements: d, m (fp16), qh (32 bits), 16 nibble bytes; value (n | bit<<4)*d + m.
inline void dequant_q5_1_block(const uint8_t* p, float* out) noexcept {
    const float d = fp16_to_f32(rd_u16(p));
    const float m = fp16_to_f32(rd_u16(p + 2));
    const uint32_t qh = rd_u32(p + 4);
    const uint8_t* qs = p + 8;
    for (int i = 0; i < 32; ++i) {
        const int n = (i < 16) ? (qs[i] & 15) : (qs[i - 16] >> 4);
        const int x = n | (int)(((qh >> i) & 1u) << 4);
        out[i] = d * (float)x + m;
    }
}
inline bool dequant_row_f32(NcQuantType qt, const uint8_t* src, float* dst, int64_t K) noexcept {
    switch (qt) {
        case NcQuantType::F32:
            std::memcpy(dst, src, (size_t)K * 4);
            return true;
        case NcQuantType::F16:
            for (int64_t i = 0; i < K; ++i) dst[i] = fp16_to_f32(rd_u16(src + 2 * i));
            return true;
        case NcQuantType::BF16:
            for (int64_t i = 0; i < K; ++i) dst[i] = bf16_to_f32(rd_u16(src + 2 * i));
            return true;
        case NcQuantType::Q8_0:
            for (int64_t b = 0; b < K / 32; ++b) dequant_q8_0_block(src + b * 34, dst + b * 32);
            return true;
        case NcQuantType::Q4_K:
            for (int64_t b = 0; b < K / 256; ++b) dequant_q4_k_block(src + b * 144, dst + b * 256);
            return true;
        case NcQuantType::Q5_K:
            for (int64_t b = 0; b < K / 256; ++b) dequant_q5_k_block(src + b * 176, dst + b * 256);
            return true;
        case NcQuantType::Q6_K:
            for (int64_t b = 0; b < K / 256; ++b) dequant_q6_k_block(src + b * 210, dst + b * 256);
            return true;
        case NcQuantType::Q3_K:
            for (int64_t b = 0; b < K / 256; ++b) dequant_q3_k_block(src + b * 110, dst + b * 256);
            return true;
        case NcQuantType::Q2_K:
            for (int64_t b = 0; b < K / 256; ++b) dequant_q2_k_block(src + b * 84, dst + b * 256);
            return true;
        case NcQuantType::Q4_0:
            for (int64_t b = 0; b < K / 32; ++b) dequant_q4_0_block(src + b * 18, dst + b * 32);
            return true;
        case NcQuantType::Q4_1:
            for (int64_t b = 0; b < K / 32; ++b) dequant_q4_1_block(src + b * 20, dst + b * 32);
            return true;
        case NcQuantType::Q5_0:
            for (int64_t b = 0; b < K / 32; ++b) dequant_q5_0_block(src + b * 22, dst + b * 32);
            return true;
        case NcQuantType::Q5_1:
            for (int64_t b = 0; b < K / 32; ++b) dequant_q5_1_block(src + b * 24, dst + b * 32);
            return true;
        case NcQuantType::MXFP4_BLK:
            for (int64_t b = 0; b < K / 32; ++b) dequant_mxfp4_blk(src + b * 17, dst + b * 32);
            return true;
        default:
            return false;
    }
}

// Convert GGUF type-39 MXFP4 blocks (17B: e + split lo[0..15]/hi[16..31]) to OCP MXFP4 (packed interleaved + separate UE8M0)
inline void convert_mxfp4_blk_to_ocp(const uint8_t* src, uint8_t* dst_packed, uint8_t* dst_scale,
                                     int64_t rows, int64_t K) noexcept {
    const int64_t nb = K / 32;
    for (int64_t r = 0; r < rows; ++r) {
        const uint8_t* srow = src + r * nb * 17;
        uint8_t* prow = dst_packed + r * (K / 2);
        uint8_t* erow = dst_scale + r * nb;
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = srow + b * 17;
            erow[b] = blk[0];
            uint8_t nib[32];
            for (int j = 0; j < 16; ++j) {
                nib[j]      = blk[1 + j] & 0x0Fu;
                nib[j + 16] = blk[1 + j] >> 4;
            }
            uint8_t* pb = prow + b * 16;
            for (int j = 0; j < 16; ++j) {
                pb[j] = (uint8_t)((nib[2 * j] & 0x0Fu) | ((nib[2 * j + 1] & 0x0Fu) << 4));
            }
        }
    }
}

}  // namespace nc_dq

// ---- Multi-Shard GGUF v2/v3 Reader ----
struct GgufMetaVal {
    uint32_t type = 0;      // 0..12
    uint32_t elem_type = 0; // when type == 9 (array)
    uint64_t u64 = 0;
    int64_t  i64 = 0;
    double   f64 = 0.0;
    bool     b   = false;
    std::string str;
    std::vector<int64_t>     arr_i64;
    std::vector<double>      arr_f64;
    std::vector<std::string> arr_str;

    int64_t as_i64(int64_t def = 0) const noexcept {
        if (type == 0 || type == 2 || type == 4 || type == 10) return (int64_t)u64;
        if (type == 1 || type == 3 || type == 5 || type == 11) return i64;
        if (type == 6 || type == 12) return (int64_t)f64;
        if (type == 7) return b ? 1 : 0;
        return def;
    }
    double as_f64(double def = 0.0) const noexcept {
        if (type == 6 || type == 12) return f64;
        if (type == 0 || type == 2 || type == 4 || type == 10) return (double)u64;
        if (type == 1 || type == 3 || type == 5 || type == 11) return (double)i64;
        return def;
    }
    bool as_bool(bool def = false) const noexcept {
        if (type == 7) return b;
        return as_i64(def ? 1 : 0) != 0;
    }
};

struct GgufTensorInfo {
    int shard_idx = 0;
    uint32_t gguf_type = 0;
    NcQuantType qtype = NcQuantType::UNKNOWN;
    std::vector<int64_t> dims; // GGUF order: dims[0] is fastest (K for 2D/3D weights), dims[1]=N, dims[2]=E
    uint64_t file_offset = 0;
    uint64_t nbytes = 0;
};

class NcGgufDir {
public:
    NcGgufDir() = default;
    ~NcGgufDir() { close(); }

    NcGgufDir(const NcGgufDir&) = delete;
    NcGgufDir& operator=(const NcGgufDir&) = delete;

    void close() {
#ifndef _WIN32
        for (int fd : fds_) {
            if (fd >= 0) ::close(fd);
        }
#endif
        fds_.clear();
        shard_paths_.clear();
        shard_sizes_.clear();
        meta_.clear();
        tensors_.clear();
    }

    static bool is_gguf_path(const std::string& path) {
        namespace fs = std::filesystem;
        std::error_code ec;
        if (fs::is_regular_file(path, ec)) {
            if (path.size() >= 5 && path.compare(path.size() - 5, 5, ".gguf") == 0) return true;
        }
        if (fs::is_directory(path, ec)) {
            if (fs::exists(fs::path(path) / "params.json", ec)) return false;
            for (const auto& entry : fs::directory_iterator(path, ec)) {
                if (!entry.is_regular_file(ec)) continue;
                auto fn = entry.path().filename().string();
                if (fn.size() >= 5 && fn.compare(fn.size() - 5, 5, ".gguf") == 0) return true;
            }
        }
        return false;
    }

    bool open(const std::string& path, std::string& err) {
        close();
        namespace fs = std::filesystem;
        std::error_code ec;
        std::string seed_file;

        if (fs::is_directory(path, ec)) {
            std::vector<std::string> found;
            for (const auto& entry : fs::directory_iterator(path, ec)) {
                if (!entry.is_regular_file(ec)) continue;
                auto p = entry.path().string();
                if (p.size() >= 5 && p.compare(p.size() - 5, 5, ".gguf") == 0) {
                    found.push_back(p);
                }
            }
            std::sort(found.begin(), found.end());
            if (found.empty()) {
                err = "no .gguf files found in directory: " + path;
                return false;
            }
            seed_file = found[0];
        } else if (fs::is_regular_file(path, ec)) {
            seed_file = path;
        } else {
            err = "GGUF path does not exist: " + path;
            return false;
        }

        // Resolve multi-shard pattern `-NNNNN-of-MMMMM.gguf` (any shard -> shard 1..M in order)
        std::vector<std::string> shards;
        {
            const std::string tag = "-of-";
            size_t at = seed_file.rfind(tag);
            bool is_split = false;
            int n_shards = 1;
            if (at != std::string::npos && at >= 6 && seed_file[at - 6] == '-' &&
                seed_file.size() == at + 4 + 5 + 5 &&
                seed_file.compare(at + 9, 5, ".gguf") == 0) {
                bool digits_ok = true;
                int no = 0, n = 0;
                for (size_t i = 0; i < 5; ++i) {
                    char a = seed_file[at - 5 + i], b = seed_file[at + 4 + i];
                    if (a < '0' || a > '9' || b < '0' || b > '9') { digits_ok = false; break; }
                    no = no * 10 + (a - '0');
                    n  = n  * 10 + (b - '0');
                }
                if (digits_ok && n >= 1 && n <= 1024 && no >= 1 && no <= n) {
                    is_split = true;
                    n_shards = n;
                }
            }
            if (is_split) {
                for (int i = 1; i <= n_shards; ++i) {
                    char num[32];
                    std::snprintf(num, sizeof(num), "%05d", i);
                    std::string sp = seed_file;
                    sp.replace(at - 5, 5, num);
                    if (!fs::is_regular_file(sp, ec)) {
                        err = "missing GGUF shard " + std::to_string(i) + " of " + std::to_string(n_shards) + ": " + sp;
                        return false;
                    }
