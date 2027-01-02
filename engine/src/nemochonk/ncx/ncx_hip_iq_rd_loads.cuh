// ncx: ncx_hip_iq_rd_loads.cuh - rd16_a2/rd32_a2 helpers

#pragma once

__device__ __forceinline__ uint16_t rd16_a2(const uint8_t* p) {
    return __ldg(reinterpret_cast<const uint16_t*>(p));
}

__device__ __forceinline__ uint32_t rd32_a2(const uint8_t* p) {
#if defined(__GFX12__) || defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
    uint32_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
#else
    const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
    return static_cast<uint32_t>(__ldg(h)) | (static_cast<uint32_t>(__ldg(h + 1)) << 16);
#endif
}

__device__ __forceinline__ int sign_negate4(uint32_t g, uint32_t s4) {
    const uint32_t t = ((s4 & 0xFu) * 0x00204081u) & 0x01010101u;
    return static_cast<int>((g ^ (t * 0xFFu)) + t);
}

__device__ __forceinline__ int iq4nl_unpack4(uint32_t raw, bool hi) {
    const uint32_t q = hi ? (raw >> 4) : raw;
    const uint32_t sel = q & 0x07070707u;
    const uint32_t lo   = __builtin_amdgcn_perm(0xF6EADDCFu, 0xBFAD9881u, sel);
    const uint32_t hi_v = __builtin_amdgcn_perm(0x71594535u, 0x26190D01u, sel);
    return static_cast<int>(__builtin_amdgcn_perm(hi_v, lo, 0x03020100u | ((q & 0x08080808u) >> 1)));
}

__device__ __forceinline__ void r4_lut16(uint32_t raw, uint32_t t0, uint32_t t1, uint32_t t2, uint32_t t3, int& w0, int& w1) {
    const uint32_t q_e = raw;
    const uint32_t q_o = raw >> 4;
    const uint32_t se = q_e & 0x07070707u;
    const uint32_t so = q_o & 0x07070707u;
    const uint32_t el = __builtin_amdgcn_perm(t1, t0, se);
    const uint32_t ol = __builtin_amdgcn_perm(t1, t0, so);
    const uint32_t eh = __builtin_amdgcn_perm(t3, t2, se);
    const uint32_t oh = __builtin_amdgcn_perm(t3, t2, so);
    w0 = static_cast<int>(__builtin_amdgcn_perm(eh, el, 0x03020100u | ((q_e & 0x08080808u) >> 1)));
    w1 = static_cast<int>(__builtin_amdgcn_perm(oh, ol, 0x03020100u | ((q_o & 0x08080808u) >> 1)));
}

__host__ __device__ __forceinline__ int sb_bytes_all(int code) {
    if (is_r4_code(code)) return 144;
    return iq_sb_bytes(code);
}

constexpr int sb_bytes_const(int code) {
    return (code >= DC_R4_IQ3S && code <= DC_R4_IQ1_32) ? 144 :
           (code == DC_IQ1_S ? 50 : code == DC_IQ1_M ? 56 : code == DC_IQ2_XXS ? 66 : code == DC_IQ2_XS ? 74 :
            code == DC_IQ2_S ? 82 : code == DC_IQ3_XXS ? 98 : code == DC_IQ3_S ? 110 :
            code == DC_IQ4_XS ? 136 : code == DC_Q4_K ? 144 : 272);
}

// Compile-time specialized 8-weight decoder for lane (0..31) of one 256-weight superblock -> packed signed int8x4 (w0, w1) + wsc (+ wmin for Q4_K).
template <int CODE>
__device__ __forceinline__ void dec8_i8(const uint8_t* sb, int lane, int& w0, int& w1, float& wsc, float& wmin) {
    const int ib = lane >> 2;  // 0..7 (32-weight subblock)
    const int l  = lane & 3;   // 0..3 (8-weight group inside subblock)
    wmin = 0.0f;
    if constexpr (CODE == DC_R4_IQ3S) {
        const auto* blk = reinterpret_cast<const HipR4Block*>(sb);
        wsc = blk->d_super * static_cast<float>(blk->sc[ib]);
        r4_lut16(blk->qs[lane], 0x07050301u, 0x0F0D0B09u, 0xF9FBFDFFu, 0xF1F3F5F7u, w0, w1);
    } else if constexpr (CODE == DC_R4_IQ3XXS) {
        const auto* blk = reinterpret_cast<const HipR4Block*>(sb);
        wsc = blk->d_super * static_cast<float>(blk->sc[ib]);
        r4_lut16(blk->qs[lane], 0x0E0A0602u, 0x1F1A1612u, 0xF2F6FAFEu, 0xE1E6EAEEu, w0, w1);
    } else if constexpr (CODE == DC_R4_IQ2_32) {
        const auto* blk = reinterpret_cast<const HipR4Block*>(sb);
        wsc = blk->d_super * static_cast<float>(blk->sc[ib]);
        const uint32_t raw = blk->qs[lane];
        w0 = static_cast<int>(__builtin_amdgcn_perm(0x00002B19u, 0x08F8E7D5u, raw & 0x07070707u));
        w1 = static_cast<int>(__builtin_amdgcn_perm(0x00002B19u, 0x08F8E7D5u, (raw >> 4) & 0x07070707u));
    } else if constexpr (CODE == DC_R4_IQ2_16) {
        const auto* blk = reinterpret_cast<const HipR4Block*>(sb);
        const uint8_t scb = blk->sc[ib];
        const uint8_t s4 = (l < 2) ? (scb & 0x0Fu) : (scb >> 4);
        wsc = blk->d_super * static_cast<float>(1u + 2u * s4);
        const uint32_t raw = blk->qs[lane];
        w0 = static_cast<int>(__builtin_amdgcn_perm(0x00002B19u, 0x08F8E7D5u, raw & 0x07070707u));
        w1 = static_cast<int>(__builtin_amdgcn_perm(0x00002B19u, 0x08F8E7D5u, (raw >> 4) & 0x07070707u));
    } else if constexpr (CODE == DC_R4_IQ1_16) {
        const auto* blk = reinterpret_cast<const HipR4Block*>(sb);
        const uint8_t scb = blk->sc[ib];
        const uint8_t s3 = (l < 2) ? (scb & 0x0Fu) : (scb >> 4);
        wsc = blk->d_super * static_cast<float>(1u + 2u * s3);
        const uint32_t raw = blk->qs[lane];
        w0 = static_cast<int>(__builtin_amdgcn_perm(0x00000907u, 0x01FFF9F7u, raw & 0x07070707u));
        w1 = static_cast<int>(__builtin_amdgcn_perm(0x00000907u, 0x01FFF9F7u, (raw >> 4) & 0x07070707u));
    } else if constexpr (CODE == DC_R4_IQ1_32) {
        const auto* blk = reinterpret_cast<const HipR4Block*>(sb);
        wsc = blk->d_super * static_cast<float>(blk->sc[ib]);
        const uint32_t raw = blk->qs[lane];
        w0 = static_cast<int>(__builtin_amdgcn_perm(0x00000907u, 0x01FFF9F7u, raw & 0x07070707u));
        w1 = static_cast<int>(__builtin_amdgcn_perm(0x00000907u, 0x01FFF9F7u, (raw >> 4) & 0x07070707u));
    } else if constexpr (CODE == DC_IQ1_S) {
        const float d = iq_fp16(rd16_a2(sb));
        const uint16_t hw = rd16_a2(sb + 34 + ib * 2);
        wsc = d * static_cast<float>(2u * ((hw >> 12) & 7u) + 1u) * 0.125f;
        const uint32_t idx = static_cast<uint32_t>(__ldg(sb + 2 + ib * 4 + l)) |
                             (((static_cast<uint32_t>(hw) >> (3 * l)) & 7u) << 8);
        const bool neg = (hw & 0x8000u) != 0u;
        const uint32_t g = iqtab::iq1s_grid_gpu[idx];
        const uint32_t tbl = neg ? 0x0007FFF7u : 0x000901F9u;
        w0 = static_cast<int>(__builtin_amdgcn_perm(tbl, tbl, g & 0x03030303u));
        w1 = static_cast<int>(__builtin_amdgcn_perm(tbl, tbl, (g >> 4) & 0x03030303u));
    } else if constexpr (CODE == DC_IQ1_M) {
        const uint16_t s0 = rd16_a2(sb + 48), s1 = rd16_a2(sb + 50), s2 = rd16_a2(sb + 52), s3 = rd16_a2(sb + 54);
        const uint16_t d_bits = static_cast<uint16_t>((s0 >> 12) | ((s1 >> 8) & 0x00F0u) | ((s2 >> 4) & 0x0F00u) | (s3 & 0xF000u));
        const float d = iq_fp16(d_bits);
        const uint16_t sw = (ib < 2) ? s0 : ((ib < 4) ? s1 : ((ib < 6) ? s2 : s3));
        const int sh = 6 * (ib & 1) + (l >= 2 ? 3 : 0);
        wsc = d * static_cast<float>(2u * ((sw >> sh) & 7u) + 1u) * 0.125f;
        const uint8_t hb = __ldg(sb + 32 + ib * 2 + (l >> 1));
        const uint32_t idx = static_cast<uint32_t>(__ldg(sb + ib * 4 + l)) |
                             ((l & 1) ? ((static_cast<uint32_t>(hb) << 4) & 0x700u)
                                      : ((static_cast<uint32_t>(hb) << 8) & 0x700u));
        const bool neg = (hb & ((l & 1) ? 0x80u : 0x08u)) != 0u;
        const uint32_t g = iqtab::iq1s_grid_gpu[idx];
        const uint32_t tbl = neg ? 0x0007FFF7u : 0x000901F9u;
        w0 = static_cast<int>(__builtin_amdgcn_perm(tbl, tbl, g & 0x03030303u));
        w1 = static_cast<int>(__builtin_amdgcn_perm(tbl, tbl, (g >> 4) & 0x03030303u));
    } else if constexpr (CODE == DC_IQ2_XXS) {
        const float d = iq_fp16(rd16_a2(sb));
        const uint8_t* gidx = sb + 2 + ib * 8;
        const uint32_t aux = rd32_a2(gidx + 4);
        wsc = d * (0.5f + static_cast<float>(aux >> 28)) * 0.25f;
        const uint64_t gval = iqtab::iq2xxs_grid[__ldg(gidx + l)];
        const uint8_t sgn = r4_ksigns((aux >> (7 * l)) & 127u);
        w0 = sign_negate4(static_cast<uint32_t>(gval), sgn & 0xFu);
        w1 = sign_negate4(static_cast<uint32_t>(gval >> 32), sgn >> 4);
    } else if constexpr (CODE == DC_IQ2_XS) {
        const float d = iq_fp16(rd16_a2(sb));
        const uint8_t scb = __ldg(sb + 66 + ib);
        wsc = d * (0.5f + static_cast<float>((l < 2) ? (scb & 0x0Fu) : (scb >> 4))) * 0.25f;
        const uint16_t qw = rd16_a2(sb + 2 + lane * 2);
        const uint64_t gval = iqtab::iq2xs_grid[qw & 511u];
        const uint8_t sgn = r4_ksigns(qw >> 9);
        w0 = sign_negate4(static_cast<uint32_t>(gval), sgn & 0xFu);
        w1 = sign_negate4(static_cast<uint32_t>(gval >> 32), sgn >> 4);
    } else if constexpr (CODE == DC_IQ2_S) {
        const float d = iq_fp16(rd16_a2(sb));
        const uint8_t scb = __ldg(sb + 74 + ib);
        wsc = d * (0.5f + static_cast<float>((l < 2) ? (scb & 0x0Fu) : (scb >> 4))) * 0.25f;
        const uint32_t idx = static_cast<uint32_t>(__ldg(sb + 2 + lane)) |
                             ((static_cast<uint32_t>(__ldg(sb + 66 + ib)) << (8 - 2 * l)) & 0x300u);
        const uint64_t gval = iqtab::iq2s_grid[idx];
        const uint8_t sgn = __ldg(sb + 34 + lane);
        w0 = sign_negate4(static_cast<uint32_t>(gval), sgn & 0xFu);
        w1 = sign_negate4(static_cast<uint32_t>(gval >> 32), sgn >> 4);
    } else if constexpr (CODE == DC_IQ3_XXS) {
        const float d = iq_fp16(rd16_a2(sb));
        const uint32_t aux = rd32_a2(sb + 66 + ib * 4);
        wsc = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
        const uint8_t sgn = r4_ksigns((aux >> (7 * l)) & 127u);
        const uint32_t g0 = iqtab::iq3xxs_grid[__ldg(sb + 2 + lane * 2 + 0)];
        const uint32_t g1 = iqtab::iq3xxs_grid[__ldg(sb + 2 + lane * 2 + 1)];
        w0 = sign_negate4(g0, sgn & 0xFu);
        w1 = sign_negate4(g1, sgn >> 4);
    } else if constexpr (CODE == DC_IQ3_S) {
        const float d = iq_fp16(rd16_a2(sb));
        const uint8_t scb = __ldg(sb + 106 + (ib >> 1));
        wsc = d * static_cast<float>(1u + 2u * ((ib & 1) ? (scb >> 4) : (scb & 0x0Fu)));
        const uint8_t hb = __ldg(sb + 66 + ib);
        const uint32_t i0 = static_cast<uint32_t>(__ldg(sb + 2 + lane * 2 + 0)) | ((static_cast<uint32_t>(hb) << (8 - 2 * l)) & 256u);
        const uint32_t i1 = static_cast<uint32_t>(__ldg(sb + 2 + lane * 2 + 1)) | ((static_cast<uint32_t>(hb) << (7 - 2 * l)) & 256u);
        const uint8_t sgn = __ldg(sb + 74 + lane);
        w0 = sign_negate4(iqtab::iq3s_grid[i0], sgn & 0xFu);
        w1 = sign_negate4(iqtab::iq3s_grid[i1], sgn >> 4);
    } else if constexpr (CODE == DC_IQ4_XS) {
        const float d = iq_fp16(rd16_a2(sb));
        const uint16_t sch = rd16_a2(sb + 2);
        const uint8_t scl = __ldg(sb + 4 + (ib >> 1));
        const int ls = static_cast<int>(((scl >> (4 * (ib & 1))) & 0x0Fu) | (((sch >> (2 * ib)) & 3u) << 4));
        wsc = d * static_cast<float>(ls - 32);
        const uint8_t* qs = sb + 8 + ib * 16 + (l & 1) * 8;
        const bool hi = (l >= 2);
        w0 = iq4nl_unpack4(rd32_a2(qs + 0), hi);
        w1 = iq4nl_unpack4(rd32_a2(qs + 4), hi);
    } else if constexpr (CODE == DC_Q4_K) {
        const float d = iq_fp16(rd16_a2(sb));
        const float dmin = iq_fp16(rd16_a2(sb + 2));
        uint8_t sc = 0, mn = 0;
        iq_k4_sc_min(ib, sb + 4, sc, mn);
        wsc = d * static_cast<float>(sc);
        wmin = dmin * static_cast<float>(mn);
        const uint8_t* qs = sb + 16 + ((ib >> 1) << 5) + l * 8;
        const uint32_t r0 = rd32_a2(qs + 0);
        const uint32_t r1 = rd32_a2(qs + 4);
        w0 = static_cast<int>((ib & 1) ? ((r0 >> 4) & 0x0F0F0F0Fu) : (r0 & 0x0F0F0F0Fu));
        w1 = static_cast<int>((ib & 1) ? ((r1 >> 4) & 0x0F0F0F0Fu) : (r1 & 0x0F0F0F0Fu));
    } else if constexpr (CODE == DC_Q8_0) {
        const uint8_t* blk = sb + ib * 34;
        wsc = iq_fp16(rd16_a2(blk));
        w0 = static_cast<int>(rd32_a2(blk + 2 + l * 8 + 0));
        w1 = static_cast<int>(rd32_a2(blk + 2 + l * 8 + 4));
    }
}

template <int CODE>
struct IqLdsLut {
    static constexpr int kU64 = (CODE == DC_IQ2_XXS) ? 256 : (CODE == DC_IQ2_XS) ? 512 : 1;
    static constexpr int kU32 = (CODE == DC_IQ3_XXS) ? 256 : (CODE == DC_IQ3_S) ? 512 : 1;
    uint64_t g64[kU64];
    uint32_t g32[kU32];
    __device__ __forceinline__ void load(int tid) {
        if constexpr (CODE == DC_IQ2_XXS) {
            g64[tid] = iqtab::iq2xxs_grid[tid];
        } else if constexpr (CODE == DC_IQ2_XS) {
            g64[tid] = iqtab::iq2xs_grid[tid];
            g64[tid + 256] = iqtab::iq2xs_grid[tid + 256];
        } else if constexpr (CODE == DC_IQ3_XXS) {
            g32[tid] = iqtab::iq3xxs_grid[tid];
        } else if constexpr (CODE == DC_IQ3_S) {
            g32[tid] = iqtab::iq3s_grid[tid];
            g32[tid + 256] = iqtab::iq3s_grid[tid + 256];
        }
    }
};

template <int CODE>
__device__ __forceinline__ void dec8_i8_lds(const uint8_t* sb, int lane, const IqLdsLut<CODE>& lut,
                                            int& w0, int& w1, float& wsc, float& wmin) {
    if constexpr (CODE == DC_IQ2_XXS) {
        const int ib = lane >> 2, l = lane & 3;
        wmin = 0.0f;
        const float d = iq_fp16(rd16_a2(sb));
        const uint8_t* gidx = sb + 2 + ib * 8;
        const uint32_t aux = rd32_a2(gidx + 4);
        wsc = d * (0.5f + static_cast<float>(aux >> 28)) * 0.25f;
        const uint64_t gval = lut.g64[__ldg(gidx + l)];
        const uint8_t sgn = r4_ksigns((aux >> (7 * l)) & 127u);
        w0 = sign_negate4(static_cast<uint32_t>(gval), sgn & 0xFu);
        w1 = sign_negate4(static_cast<uint32_t>(gval >> 32), sgn >> 4);
    } else if constexpr (CODE == DC_IQ2_XS) {
        const int ib = lane >> 2, l = lane & 3;
        wmin = 0.0f;
        const float d = iq_fp16(rd16_a2(sb));
        const uint8_t scb = __ldg(sb + 66 + ib);
        wsc = d * (0.5f + static_cast<float>((l < 2) ? (scb & 0x0Fu) : (scb >> 4))) * 0.25f;
        const uint16_t qw = rd16_a2(sb + 2 + lane * 2);
        const uint64_t gval = lut.g64[qw & 511u];
        const uint8_t sgn = r4_ksigns(qw >> 9);
        w0 = sign_negate4(static_cast<uint32_t>(gval), sgn & 0xFu);
        w1 = sign_negate4(static_cast<uint32_t>(gval >> 32), sgn >> 4);
    } else if constexpr (CODE == DC_IQ3_XXS) {
        const int ib = lane >> 2, l = lane & 3;
        wmin = 0.0f;
        const float d = iq_fp16(rd16_a2(sb));
        const uint32_t aux = rd32_a2(sb + 66 + ib * 4);
        wsc = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
        const uint8_t sgn = r4_ksigns((aux >> (7 * l)) & 127u);
        const uint16_t gi = rd16_a2(sb + 2 + lane * 2);
        w0 = sign_negate4(lut.g32[gi & 0xFFu], sgn & 0xFu);
        w1 = sign_negate4(lut.g32[gi >> 8], sgn >> 4);
    } else if constexpr (CODE == DC_IQ3_S) {
        const int ib = lane >> 2, l = lane & 3;
        wmin = 0.0f;
        const float d = iq_fp16(rd16_a2(sb));
        const uint8_t scb = __ldg(sb + 106 + (ib >> 1));
        wsc = d * static_cast<float>(1u + 2u * ((ib & 1) ? (scb >> 4) : (scb & 0x0Fu)));
        const uint8_t hb = __ldg(sb + 66 + ib);
        const uint16_t gi = rd16_a2(sb + 2 + lane * 2);
        const uint32_t i0 = static_cast<uint32_t>(gi & 0xFFu) | ((static_cast<uint32_t>(hb) << (8 - 2 * l)) & 256u);
        const uint32_t i1 = static_cast<uint32_t>(gi >> 8) | ((static_cast<uint32_t>(hb) << (7 - 2 * l)) & 256u);
        const uint8_t sgn = __ldg(sb + 74 + lane);
        w0 = sign_negate4(lut.g32[i0], sgn & 0xFu);
        w1 = sign_negate4(lut.g32[i1], sgn >> 4);
    } else {
        dec8_i8<CODE>(sb, lane, w0, w1, wsc, wmin);
    }
}

template <int CODE>
__device__ __forceinline__ float dot8_dp4a(int w0, int w1, float wsc, float wmin, int2 xq, float xsc) {
    int isum = __dp4a(w0, xq.x, 0);
    isum = __dp4a(w1, xq.y, isum);
    if constexpr (CODE == DC_Q4_K) {
        int sa = __dp4a(0x01010101, xq.x, 0);
        sa = __dp4a(0x01010101, xq.y, sa);
        return xsc * (wsc * static_cast<float>(isum) - wmin * static_cast<float>(sa));
    } else {
        return (wsc * xsc) * static_cast<float>(isum);
    }
}

// Per-32-element symmetric int8 quantizer: 1 warp (32 lanes x 8 elems = 256 elems = 8 subblocks of 32).
// 4 consecutive lanes share one 32-element subblock -> only 2 shuffles, 0 LDS reduction!
__device__ __forceinline__ void quant8_sub32(const float (&v)[8], int2& q_out, float& sc_out) {
    float m = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                    fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    sc_out = (m > 0.0f) ? (m * (1.0f / 127.0f)) : 0.0f;
    const float inv = (m > 0.0f) ? (127.0f / m) : 0.0f;
    uint32_t p0 = 0u, p1 = 0u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int q0 = __float2int_rn(v[k] * inv);
        int q1 = __float2int_rn(v[k + 4] * inv);
        q0 = max(-127, min(127, q0));
        q1 = max(-127, min(127, q1));
        p0 |= (static_cast<uint32_t>(q0 & 0xFF) << (8 * k));
        p1 |= (static_cast<uint32_t>(q1 & 0xFF) << (8 * k));
    }
    q_out = make_int2(static_cast<int>(p0), static_cast<int>(p1));
}

// ============================================================================
// 1. Multi-Token LDS-Staged Wave32 DP4A Trunk GEMV (M = 1..8, K % 256 == 0)
//    Unified code path for MT = 1, 2, 4, 8 with RW=2 interleaved rows/warp (2x MLP):
//    Weights loaded & decoded ONCE across M tokens; 100% bit-identical M=1 == M=2..8!
// ============================================================================
template <int CODE, int MT, int RW, bool ACT, typename OutT>
__global__ void __launch_bounds__(256) k_gemv_iq_hip(
    const uint8_t* __restrict__ raw, const __nv_bfloat16* __restrict__ x,
    int M, int N, int K, float cs, OutT* __restrict__ y, int ld_y, int y_off) {
    constexpr int SBB = sb_bytes_const(CODE);
    // Stage 2 superblocks (512 elements) per tile -> 4.5 KiB LDS even at MT=8!
    alignas(16) __shared__ int8_t s_xq[MT][512];
    __shared__ float s_xsc[MT][16];
    __shared__ IqLdsLut<CODE> s_lut;

    const int tid = threadIdx.x;
    s_lut.load(tid);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (static_cast<int>(blockIdx.x) * 8 + warp) * RW;
    const int nsb = K >> 8;

    float acc[RW][MT];
    #pragma unroll
    for (int r = 0; r < RW; ++r)
        #pragma unroll
        for (int m = 0; m < MT; ++m) acc[r][m] = 0.0f;

    #pragma unroll 1
    for (int sb0 = 0; sb0 < nsb; sb0 += 2) {
        const int n_cur = (sb0 + 1 < nsb) ? 2 : 1;
        const int tot_sb = M * n_cur;
        for (int job = warp; job < tot_sb; job += 8) {
            const int m = (n_cur == 2) ? (job >> 1) : job;
            const int u = (n_cur == 2) ? (job & 1) : 0;
            const __nv_bfloat16* xm = x + static_cast<size_t>(m) * K + (sb0 + u) * 256 + lane * 8;
            float v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float f = __bfloat162float(xm[k]);
                if constexpr (ACT) f = act_relu2(f, cs);
                v[k] = f;
            }
            int2 q2;
            float sc;
            quant8_sub32(v, q2, sc);
            *reinterpret_cast<int2*>(&s_xq[m][u * 256 + lane * 8]) = q2;
            if ((lane & 3) == 0) s_xsc[m][u * 8 + (lane >> 2)] = sc;
        }
        __syncthreads();

        if (row0 < N) {
            #pragma unroll 1
            for (int u = 0; u < n_cur; ++u) {
                const int sbi = sb0 + u;
                int w0[RW], w1[RW];
                float wsc[RW], wmin[RW];
                #pragma unroll
                for (int r = 0; r < RW; ++r) {
                    const int row = min(row0 + r, N - 1);
                    const uint8_t* sb = raw + (static_cast<size_t>(row) * static_cast<size_t>(nsb) + static_cast<size_t>(sbi)) * static_cast<size_t>(SBB);
                    dec8_i8_lds<CODE>(sb, lane, s_lut, w0[r], w1[r], wsc[r], wmin[r]);
                }
                const int sc_idx = u * 8 + (lane >> 2);
                const int x_off = u * 256 + lane * 8;
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m < M) {
                        const int2 xq = *reinterpret_cast<const int2*>(&s_xq[m][x_off]);
                        const float xs = s_xsc[m][sc_idx];
                        #pragma unroll
                        for (int r = 0; r < RW; ++r) {
                            acc[r][m] += dot8_dp4a<CODE>(w0[r], w1[r], wsc[r], wmin[r], xq, xs);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

    if (row0 < N) {
        #pragma unroll
        for (int r = 0; r < RW; ++r) {
            if (row0 + r < N) {
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m < M) {
                        const float v = wsum32(acc[r][m]);
                        if (lane == 0) y[static_cast<size_t>(m) * static_cast<size_t>(ld_y) + y_off + row0 + r] = cvt_out<OutT>(v);
                    }
                }
            }
        }
    }
}

// Pre-allocated tiny activation quantization scratch (115 KiB total; initialized at Engine::load before hipGraph capture).
struct HipActBuf {
    int8_t* xq = nullptr;      // [8, 12288] trunk activation int8
    float* xsc = nullptr;      // [8, 384]   trunk per-32 scales
    int8_t* zbq = nullptr;     // [8, 768]   expert latent int8
    float* zbsc = nullptr;     // [8, 24]    expert latent per-32 scales
    uint64_t* w2_zstat = nullptr;  // [2] {zero_cnt, total_cnt} when NCX_W2_ZERO_STAT=1
    bool ensure() {
        if (xq && xsc && zbq && zbsc) return true;
        if (!xq && cudaMalloc(&xq, 8u * 12288u) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        if (!xsc && cudaMalloc(&xsc, 8u * 384u * sizeof(float)) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        if (!zbq && cudaMalloc(&zbq, 8u * 768u) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        if (!zbsc && cudaMalloc(&zbsc, 8u * 24u * sizeof(float)) != cudaSuccess) { (void)cudaGetLastError(); return false; }
        return true;
    }
};
static HipActBuf g_act_bufs[16];
inline HipActBuf& cur_act_buf() {
    int dev = 0;
    (void)cudaGetDevice(&dev);
    return g_act_bufs[dev & 15];
}

inline void get_act_buf_ptrs(int8_t** xq, float** xsc) {
    auto& ab = cur_act_buf();
    if (xq) *xq = ab.xq;
    if (xsc) *xsc = ab.xsc;
}

inline void init_act_buf() {
    auto& ab = cur_act_buf();
    (void)ab.ensure();
    if (std::getenv("NCX_W2_ZERO_STAT") && std::atoi(std::getenv("NCX_W2_ZERO_STAT")) != 0 && !ab.w2_zstat) {
        if (cudaMalloc(&ab.w2_zstat, 2 * sizeof(uint64_t)) == cudaSuccess) {
            cudaMemset(ab.w2_zstat, 0, 2 * sizeof(uint64_t));
        } else {
            (void)cudaGetLastError();
        }
    }
}

template <bool ACT>
__global__ void __launch_bounds__(32) k_quant_x_hip(
    const __nv_bfloat16* __restrict__ x, int M, int K, float cs,
    int8_t* __restrict__ xq, float* __restrict__ xsc) {
    const int nsb = K >> 8;
    const int job = static_cast<int>(blockIdx.x);
    const int m = job / nsb;
    const int sbi = job % nsb;
    if (m >= M) return;
    const int lane = threadIdx.x & 31;
    const __nv_bfloat16* xm = x + static_cast<size_t>(m) * K + sbi * 256 + lane * 8;
    float v[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        float f = __bfloat162float(xm[k]);
        if constexpr (ACT) f = act_relu2(f, cs);
        v[k] = f;
    }
    int2 q2;
    float sc;
    quant8_sub32(v, q2, sc);
    *reinterpret_cast<int2*>(xq + static_cast<size_t>(m) * K + sbi * 256 + lane * 8) = q2;
    if ((lane & 3) == 0) xsc[static_cast<size_t>(m) * (nsb * 8) + sbi * 8 + (lane >> 2)] = sc;
}

// Fast zero-LDS L0-cached GEMV for small K (<= 1536) and Q8_0 (0 LDS overhead, 2x occupancy, 100% bit-exact).
template <int CODE, int MT, int RW, typename OutT>
__global__ void __launch_bounds__(256) k_gemv_iq_hip_l0(
    const uint8_t* __restrict__ raw, const int8_t* __restrict__ xq_g, const float* __restrict__ xsc_g,
    int M, int N, int K, OutT* __restrict__ y, int ld_y, int y_off) {
    constexpr int SBB = sb_bytes_const(CODE);
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nsb = K >> 8;
    const int nsc = nsb * 8;
    const int total_blks = (N + 8 * RW - 1) / (8 * RW);
    const int lane_sub = lane >> 2;
    const int lane_x8 = lane * 8;

    for (int blk = static_cast<int>(blockIdx.x); blk < total_blks; blk += static_cast<int>(gridDim.x)) {
        const int row0 = (blk * 8 + warp) * RW;
        if (row0 >= N) continue;

        float acc[RW][MT];
        #pragma unroll
        for (int r = 0; r < RW; ++r)
            #pragma unroll
            for (int m = 0; m < MT; ++m) acc[r][m] = 0.0f;

        #pragma unroll 1
        for (int sbi = 0; sbi < nsb; ++sbi) {
            int w0[RW], w1[RW];
            float wsc[RW], wmin[RW];
            #pragma unroll
            for (int r = 0; r < RW; ++r) {
                const int row = min(row0 + r, N - 1);
                const uint8_t* sb = raw + (static_cast<size_t>(row) * static_cast<size_t>(nsb) + static_cast<size_t>(sbi)) * static_cast<size_t>(SBB);
                dec8_i8<CODE>(sb, lane, w0[r], w1[r], wsc[r], wmin[r]);
            }
            const int sc_idx = sbi * 8 + lane_sub;
            const int x_off = sbi * 256 + lane_x8;
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (MT <= 4 || m < M) {
                    const int2 xq = __ldg(reinterpret_cast<const int2*>(xq_g + static_cast<size_t>(m) * K + x_off));
                    const float xs = __ldg(xsc_g + static_cast<size_t>(m) * nsc + sc_idx);
                    #pragma unroll
                    for (int r = 0; r < RW; ++r) {
                        acc[r][m] += dot8_dp4a<CODE>(w0[r], w1[r], wsc[r], wmin[r], xq, xs);
                    }
                }
            }
        }

        #pragma unroll
        for (int r = 0; r < RW; ++r) {
            if (row0 + r < N) {
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (MT <= 4 || m < M) {
                        const float v = wsum32(acc[r][m]);
                        if (lane == 0) y[static_cast<size_t>(m) * static_cast<size_t>(ld_y) + y_off + row0 + r] = cvt_out<OutT>(v);
                    }
                }
            }
        }
    }
}

// Fast single-barrier K <= 3072 GEMV reading pre-quantized xq_g/xsc_g once into LDS (100% bit-exact with k_gemv_iq_hip).
