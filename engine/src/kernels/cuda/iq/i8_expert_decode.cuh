// iq: part of the i8_expert monolith: the per-format decode path: the byte offsets, i8_load, i8_pack, the grid tables and i8_convert with the grid sources (monolith lines 145-491)
// i8_expert_decode.cuh - part of the i8_expert monolith: the per-format decode path: the byte offsets, i8_load, i8_pack, the grid tables and i8_convert with the grid sources (monolith lines 145-491)

#pragma once

// per-thread byte offsets of the pieces of the thread's sub-block (the thread of sub-block wp of the stage's four), all relative to the expert's blob:
// the row's start plus wp times the stride of the piece's family (8-byte, 4-byte, 1-byte pieces per sub-block; o_h: half a byte), see i8_load
struct I8Off { uint32_t o8, o4, o1, oh, o0, o2; };
template <int T>
__device__ __forceinline__ I8Off i8_offs(uint32_t row_off, int wp) {
    I8Off o;
    o.o0 = row_off;
    o.o8 = row_off + 8 * wp;
    o.o4 = row_off + 4 * wp;
    o.o1 = row_off + wp;
    o.oh = row_off + (wp >> 1);
    o.o2 = row_off + 2 * wp;
    if constexpr (T == 20) o.o4 = row_off + 18 * wp;                                   // IQ4_NL: the block of sub-block wp
    if constexpr (T == 6) o.o4 = row_off + 22 * wp;                                    // Q5_0
    if constexpr (T == 8) o.o4 = row_off + 34 * wp;                                    // Q8_0
    if constexpr (T == 23) o.o4 = row_off + 16 * wp;                                   // IQ4_XS: the 16 code bytes of sub-block wp
    if constexpr (T == 7) o.o4 = row_off + 24 * wp;                                    // Q5_1
    // (the K-quants read of.o0 = the row's start and wp = of.o1 - of.o0)
    if constexpr (T == 42) { o.o0 = row_off + (wp >> 1) * 18; o.o8 = o.o0 + 8 * (wp & 1); }   // Q2_0: block wp / 2, half wp % 2
    return o;
}
// the stage's pieces.  Per stage the bases are uniform (scalar), the offsets per thread: super-block bi = st / 2 and half par = st % 2 of it
// (ib = 4 par + wp); IQ4_NL: block 4 st + wp; Q2_0: block 2 st + wp / 2.
template <int T>
__device__ __forceinline__ void i8_load(I8P blob, const I8Off& of, int st, uint32_t (&r)[I8NR<T>]) {
    const uint32_t bi = (uint32_t) st >> 1, par = (uint32_t) st & 1;
    if constexpr (T == 12 || T == 13) {   // Q4_K (144 bytes: d, dmin, 12 scale bytes, 128 code bytes) / Q5_K (176: d, dmin, 12 scale bytes, 32 qh bytes, 128 code bytes): sub-block ib = 4 par + wp
        constexpr uint32_t BB = T == 12 ? 144 : 176, QS = T == 12 ? 16 : 48;
        const uint32_t ib = 4 * par + (of.o1 - of.o0);
        I8P b = blob + bi * BB + of.o0;
        I8P q = b + QS + 32 * (ib >> 1);   // the 32 code bytes of the sub-block pair (ib >> 1): low nibbles = sub-block 2 g, high nibbles = 2 g + 1
#pragma unroll
        for (int k = 0; k < 8; ++k) r[k] = i8_ldw(q + 4 * k);
        r[8] = i8_ldw(b); r[9] = i8_ldw(b + 4); r[10] = i8_ldw(b + 8); r[11] = i8_ldw(b + 12);
        if constexpr (T == 13) {
#pragma unroll
            for (int k = 0; k < 8; ++k) r[12 + k] = i8_ldw(b + 16 + 4 * k);
        }
    } else if constexpr (T == 10) {   // Q2_K (84 bytes: 16 scale/min bytes, 64 low-code bytes, half d, half dmin): 4-byte aligned super-blocks
        const uint32_t ib = 4 * par + (of.o1 - of.o0);
        I8P b = blob + bi * 84 + of.o0;
        I8P q = b + 16 + 32 * par;
#pragma unroll
        for (int k = 0; k < 8; ++k) r[k] = i8_ldw(q + 4 * k);
        r[8] = i8_ld16(b + 2 * ib);
        r[9] = i8_ldw(b + 80);
    } else if constexpr (T == 11) {   // Q3_K: odd 110-byte blocks are only 2-byte aligned
        const uint32_t ib = 4 * par + (of.o1 - of.o0);
        I8P b = blob + bi * 110 + of.o0;
        I8P q = b + 32 + 32 * par;
#pragma unroll
        for (int k = 0; k < 8; ++k) { r[k] = i8_ld32(q + 4 * k); r[8 + k] = i8_ld32(b + 4 * k); }
        r[16] = i8_ld16(b + 96 + 2 * (ib & 3));
        r[17] = i8_ld16(b + 104 + 2 * (ib & 1));
        r[18] = i8_ld16(b + 108);
    } else if constexpr (T == 14) {   // Q6_K (210 bytes, 2-byte aligned: ql 128, qh 64, 16 int8 scales, d): sub-block ib = 4 h + k of the 256 values (h half, k quarter)
        const uint32_t ib = 4 * par + (of.o1 - of.o0), h = ib >> 2, k4 = ib & 3;
        I8P b = blob + bi * 210 + of.o0;
        I8P ql = b + 64 * h + 32 * (k4 & 1), qh = b + 128 + 32 * h;
#pragma unroll
        for (int k = 0; k < 8; ++k) { r[k] = i8_ld32(ql + 4 * k); r[8 + k] = i8_ld32(qh + 4 * k); }
        r[16] = i8_ld16(b + 192 + 2 * ib); r[17] = i8_ld16(b + 208);
    } else if constexpr (T == 7) {   // Q5_1: four 24-byte blocks a stage: d, m, qh (4 bytes), 16 code bytes
        I8P a = blob + (96u * (uint32_t) st) + of.o4;
        r[0] = i8_ldw(a + 8); r[1] = i8_ldw(a + 12); r[2] = i8_ldw(a + 16); r[3] = i8_ldw(a + 20); r[4] = i8_ldw(a + 4); r[5] = i8_ldw(a);
    } else if constexpr (T == 23) {   // IQ4_XS: super-block bi (136 bytes), sub-blocks 4 par + wp: 16 code bytes at 8 + 16 ib, d + scales_h, scales_l
        I8P a = blob + (bi * 136 + 8 + 64 * par) + of.o4;
        r[0] = i8_ld32(a); r[1] = i8_ld32(a + 4); r[2] = i8_ld32(a + 8); r[3] = i8_ld32(a + 12);
        r[4] = i8_ld32(blob + (bi * 136) + of.o0); r[5] = i8_ld32(blob + (bi * 136 + 4) + of.o0);
    } else if constexpr (T == 19) {   // IQ1_S: super-block bi (50 bytes): d at 0, 4 qs bytes at 2 + 4 ib, 2 qh bytes at 34 + 2 ib
        r[0] = i8_ld32(blob + (bi * 50 + 2 + 16 * par) + of.o4);
        r[1] = i8_ld16(blob + (bi * 50 + 34 + 8 * par) + of.o2);
        r[2] = i8_ld16(blob + (bi * 50) + of.o0);
    } else if constexpr (T == 29) {   // IQ1_M: super-block bi (56 bytes): 4 qs bytes at 4 ib, 2 qh bytes at 32 + 2 ib, the 8 scale bytes at 48
        r[0] = i8_ld32(blob + (bi * 56 + 16 * par) + of.o4);
        r[1] = i8_ld16(blob + (bi * 56 + 32 + 8 * par) + of.o2);
        r[2] = i8_ld32(blob + (bi * 56 + 48) + of.o0); r[3] = i8_ld32(blob + (bi * 56 + 52) + of.o0);
    } else if constexpr (T == 6) {   // Q5_0: four 22-byte blocks a stage: d, qh (4 bytes), 16 code bytes
        I8P a = blob + (88u * (uint32_t) st) + of.o4;
        r[0] = i8_ld32(a + 6); r[1] = i8_ld32(a + 10); r[2] = i8_ld32(a + 14); r[3] = i8_ld32(a + 18);
        r[4] = i8_ld32(a + 2); r[5] = i8_ld16(a);
    } else if constexpr (T == 8) {   // Q8_0: four 34-byte blocks a stage: d, 32 code bytes
        I8P a = blob + (136u * (uint32_t) st) + of.o4;
#pragma unroll
        for (int k = 0; k < 8; ++k) r[k] = i8_ld32(a + 2 + 4 * k);
        r[8] = i8_ld16(a);
    } else if constexpr (T == 16 || T == 17) {
        constexpr uint32_t BB = T == 16 ? 66 : 74;
        I8P a8 = blob + (bi * BB + 32 * par) + of.o8;
        r[0] = i8_ld32(a8 + 2); r[1] = i8_ld32(a8 + 6); r[2] = i8_ld16(blob + (bi * BB) + of.o0);
        if constexpr (T == 17) r[3] = i8_ld8(blob + (bi * BB + 4 * par) + of.o1 + 66);
    } else if constexpr (T == 42) {
        I8P a8 = blob + (36u * (uint32_t) st) + of.o8;
        r[0] = i8_ld32(a8 + 2); r[1] = i8_ld32(a8 + 6); r[2] = i8_ld16(blob + (36u * (uint32_t) st) + of.o0);
    } else if constexpr (T == 22) {
        I8P a4 = blob + (bi * 82 + 16 * par) + of.o4, b1 = blob + (bi * 82 + 4 * par) + of.o1;
        r[0] = i8_ld32(a4 + 2); r[1] = i8_ld32(a4 + 34);
        r[2] = i8_ld16(blob + (bi * 82) + of.o0); r[3] = i8_ld8(b1 + 66); r[4] = i8_ld8(b1 + 74);
    } else if constexpr (T == 18) {
        I8P a8 = blob + (bi * 98 + 32 * par) + of.o8, a4 = blob + (bi * 98 + 16 * par) + of.o4;
        r[0] = i8_ld32(a8 + 2); r[1] = i8_ld32(a8 + 6); r[2] = i8_ld32(a4 + 66); r[3] = i8_ld16(blob + (bi * 98) + of.o0);
    } else if constexpr (T == 21) {
        I8P a8 = blob + (bi * 110 + 32 * par) + of.o8, a4 = blob + (bi * 110 + 16 * par) + of.o4;
        r[0] = i8_ld32(a8 + 2); r[1] = i8_ld32(a8 + 6); r[2] = i8_ld32(a4 + 74);
        r[3] = i8_ld16(blob + (bi * 110) + of.o0); r[4] = i8_ld8(blob + (bi * 110 + 4 * par) + of.o1 + 66);
        r[5] = i8_ld8(blob + (bi * 110 + 2 * par) + of.oh + 106);
    } else {   // IQ4_NL
        I8P a = blob + (72u * (uint32_t) st) + of.o4;
#pragma unroll
        for (int k = 0; k < 4; ++k) r[k] = i8_ld32(a + 2 + 4 * k);
        r[4] = i8_ld16(a);
    }
}
template <int T>
__device__ __forceinline__ void i8_pack(const uint32_t (&r)[I8NR<T>], int ib, uint32_t (&w)[I8NW<T>]) {
    if constexpr (T == 12 || T == 13) {
        // get_scale_min_k4(ib) from the 12 scale bytes (r[9..11]): ib < 4: sc = s[ib] & 63, m = s[ib + 4] & 63; else sc = (s[ib + 4] & 15) | (s[ib - 4] >> 6) << 4, m = (s[ib + 4] >> 4) | (s[ib] >> 6) << 4
        auto sb = [&](int j) -> uint32_t {   // (a select, not a dynamic index into the register array)
            const int jw = j >> 2;
            return ((jw == 0 ? r[9] : jw == 1 ? r[10] : r[11]) >> (8 * (j & 3))) & 255u;
        };
        uint32_t sc, m;
        if (ib < 4) { sc = sb(ib) & 63u; m = sb(ib + 4) & 63u; }
        else { sc = (sb(ib + 4) & 15u) | ((sb(ib - 4) >> 6) << 4); m = (sb(ib + 4) >> 4) | ((sb(ib) >> 6) << 4); }
#pragma unroll
        for (int k = 0; k < 8; ++k) w[k] = r[k];
        if constexpr (T == 12) { w[8] = r[8]; w[9] = sc | (m << 8); }
        else {
#pragma unroll
            for (int k = 0; k < 8; ++k) w[8 + k] = r[12 + k];
            w[16] = r[8]; w[17] = sc | (m << 8);
        }
    } else if constexpr (T == 10) {
#pragma unroll
        for (int k = 0; k < 10; ++k) w[k] = r[k];
    } else if constexpr (T == 11 || T == 14) {
#pragma unroll
        for (int k = 0; k < 16; ++k) w[k] = r[k];
        if constexpr (T == 11) {
            w[16] = i8_q3k_scales(r[16], r[17], ib);
            w[17] = r[18];
        } else {
            w[16] = r[16]; w[17] = r[17];
        }
    } else if constexpr (T == 7) {
#pragma unroll
        for (int k = 0; k < 6; ++k) w[k] = r[k];
    } else if constexpr (T == 23) {
        // scale of sub-block ib: 4 low bits from scales_l[ib / 2] (nibble ib & 1) and 2 high bits from scales_h; w[4] = d | (ls << 16)
        const uint32_t ls = ((r[5] >> (4 * (ib & 1) + 8 * (ib >> 1))) & 15u) | (((r[4] >> (16 + 2 * ib)) & 3u) << 4);
        w[0] = r[0]; w[1] = r[1]; w[2] = r[2]; w[3] = r[3];
        w[4] = (r[4] & 0xFFFFu) | (ls << 16);
    } else if constexpr (T == 19) {
        const uint32_t qh = r[1] & 0xFFFFu;
        const uint32_t sc = 2u * ((qh >> 12) & 7u) + 1u;
        w[0] = r[0];
        w[1] = qh;
        w[2] = (r[2] & 0xFFFFu) | (sc << 16);
    } else if constexpr (T == 29) {
        // the block's fp16 scale is spread over the top nibbles of its four 16-bit scale words; the 3-bit scales of the two halves of sub-block ib
        const uint32_t d16 = ((r[2] >> 12) & 0xFu) | ((r[2] >> 24) & 0xF0u) | ((r[3] >> 4) & 0xF00u) | ((r[3] >> 16) & 0xF000u);
        const uint32_t v = (((ib >> 2) ? r[3] : r[2]) >> (16 * ((ib >> 1) & 1))) >> (6 * (ib & 1));
        w[0] = r[0]; w[1] = r[1] & 0xFFFFu;
        w[2] = d16 | ((2u * (v & 7u) + 1u) << 16) | ((2u * ((v >> 3) & 7u) + 1u) << 24);
    } else if constexpr (T == 6) {
        w[0] = r[0]; w[1] = r[1]; w[2] = r[2]; w[3] = r[3]; w[4] = r[4]; w[5] = r[5];
    } else if constexpr (T == 8) {
#pragma unroll
        for (int k = 0; k < 9; ++k) w[k] = r[k];
    } else if constexpr (T == 16 || T == 42) {
        w[0] = r[0]; w[1] = r[1]; w[2] = r[2];
    } else if constexpr (T == 17) {
        w[0] = r[0]; w[1] = r[1]; w[2] = r[2] | (r[3] << 16);
    } else if constexpr (T == 22) {
        w[0] = r[0]; w[1] = r[1]; w[2] = r[2] | (r[3] << 16) | (r[4] << 24);
    } else if constexpr (T == 18) {
        w[0] = r[0]; w[1] = r[1]; w[2] = r[2]; w[3] = r[3];
    } else if constexpr (T == 21) {
        w[0] = r[0]; w[1] = r[1]; w[2] = r[2];
        w[3] = r[3] | (r[4] << 16) | (((r[5] >> (4 * (ib & 1))) & 15) << 24);
    } else {   // IQ4_NL
        w[0] = r[0]; w[1] = r[1]; w[2] = r[2]; w[3] = r[3]; w[4] = r[4];
    }
}

// 8 nibbles through a 16-entry int8 table (4 words): the low nibbles' values in lo, the high ones' in hi
__device__ __forceinline__ void i8_table16(uint32_t q4, const uint32_t (&t)[4], uint32_t& lo, uint32_t& hi) {
    uint32_t tmp[2];
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const uint32_t sh = 16 * i;
        const uint32_t l = __byte_perm(t[0], t[1], q4 >> sh), h = __byte_perm(t[2], t[3], q4 >> sh);
        tmp[i] = __byte_perm(l, h, sel >> sh);
    }
    lo = __byte_perm(tmp[0], tmp[1], 0x6420);
    hi = __byte_perm(tmp[0], tmp[1], 0x7531);
}

// 8 grid bytes with a sign pattern applied: t = {byte mask of the 4 low values, byte mask of the 4 high values} (the +1 of a negated byte is its mask's low bit); per byte
// (g ^ 0xFF) + 1 = 256 - g = -g for a negated value (g in 1..127, so no carry), g itself otherwise
__device__ __forceinline__ void i8_signed8t(uint32_t gx, uint32_t gy, const uint2 t, uint32_t& qx, uint32_t& qy) {
    qx = (gx ^ t.x) + (t.x & 0x01010101u);
    qy = (gy ^ t.y) + (t.y & 0x01010101u);
}

// the sub-block as 8 words of 4 int8 (natural order), the integer scales of its values 0-15 (m0) and 16-31 (m1), and the float base
// scale: value = base * m * q.  sg = the sign table (shared memory) of the sign formats.
template <int T>
__device__ __forceinline__ void i8_convert(const uint32_t (&w)[I8NW<T>], const uint32_t* grid, const uint2* sg, const uint32_t (&kv)[4], uint32_t (&q)[8],
                                           int& m0, int& m1, float& base, int ib = 0, float* minv = nullptr) {
    // (the K-quants and Q5_1: ib = the sub-block's index in its 256-value super-block, minv = the float minimum of the (row, sub-block): Q4_K / Q5_K -dmin * m, Q5_1 +m)
    if constexpr (T == 12 || T == 13) {   // Q4_K / Q5_K: code = nibble (ib & 1: high), plus the 5th bit (bit ib of the qh bytes) << 4 for Q5_K
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t v = (w[k] >> (4 * (ib & 1))) & 0x0F0F0F0Fu;
            if constexpr (T == 13) v |= ((w[8 + k] >> ib) & 0x01010101u) << 4;
            q[k] = v;
        }
        constexpr int D = T == 12 ? 8 : 16;   // the word holding d | dmin << 16 and the word holding sc | m << 8
        m0 = m1 = (int) (w[D + 1] & 255u);
        base = i8_half(w[D]);
        if (minv) *minv = -i8_half(w[D] >> 16) * (float) (w[D + 1] >> 8);
    } else if constexpr (T == 10) {   // Q2_K: pre-multiply 2-bit codes by 4-bit half scales (<= 45, fits int8); m0/m1 hold 4-bit half minima, minv holds -dmin
        const uint32_t sc0 = w[8] & 255u, sc1 = (w[8] >> 8) & 255u;
#pragma unroll
        for (int k = 0; k < 4; ++k) q[k] = i8_q2k_codes(w[k], sc0, ib);
#pragma unroll
        for (int k = 4; k < 8; ++k) q[k] = i8_q2k_codes(w[k], sc1, ib);
        m0 = (int) (sc0 >> 4);
        m1 = (int) (sc1 >> 4);
        base = i8_half(w[9]);
        if (minv) *minv = -i8_half(w[9] >> 16);
    } else if constexpr (T == 11) {   // Q3_K: two signed scales, no minimum
#pragma unroll
        for (int k = 0; k < 8; ++k) q[k] = i8_q3k_codes(w[k], w[8 + k], ib);
        m0 = (int) (w[16] & 255u) - 32;
        m1 = (int) (w[16] >> 8) - 32;
        base = i8_half(w[17]);
    } else if constexpr (T == 14) {   // Q6_K: (4 low bits | 2 high bits << 4) - 32; sub-block ib = 4 h + k: the low bits are the nibble (k >> 1), the high bits are bits 2 k of qh
        const int k4 = ib & 3;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t lo = (w[k] >> (4 * (k4 >> 1))) & 0x0F0F0F0Fu, hi = ((w[8 + k] >> (2 * k4)) & 0x03030303u) << 4;
            q[k] = (((lo | hi) | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        }
        m0 = (int) (int8_t) (w[16] & 255u);
        m1 = (int) (int8_t) ((w[16] >> 8) & 255u);
        base = i8_half(w[17]);
    } else if constexpr (T == 7) {   // Q5_1: nibble | 5th bit << 4 (the qh bits as in Q5_0), no offset; value = d q + m
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t bl = ((((w[4] >> (4 * p)) & 15u) * 0x00204081u) & 0x01010101u) << 4;
            const uint32_t bh = ((((w[4] >> (16 + 4 * p)) & 15u) * 0x00204081u) & 0x01010101u) << 4;
            q[p] = (w[p] & 0x0F0F0F0Fu) | bl;
            q[4 + p] = ((w[p] >> 4) & 0x0F0F0F0Fu) | bh;
        }
        m0 = m1 = 1;
        base = i8_half(w[5]);
        if (minv) *minv = i8_half(w[5] >> 16);
    } else if constexpr (T == 23) {   // IQ4_XS: the IQ4_NL codes, integer scale ls - 32
#pragma unroll
        for (int k = 0; k < 4; ++k) i8_table16(w[k], kv, q[k], q[4 + k]);
        m0 = m1 = (int) (w[4] >> 16) - 32;
        base = i8_half(w[4]);
    } else if constexpr (T == 19) {   // IQ1_S: 8 (g - 1 +- 1/8) = 8 g - 7 or 8 g - 9 per byte; one 3-bit scale and one delta sign per 32-value sub-block
        const uint32_t K = (w[1] & 0x8000u) ? 0x77777777u : 0x79797979u;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t e = grid[((w[0] >> (8 * l)) & 255u) | (((w[1] >> (3 * l)) & 7u) << 8)];
            q[2 * l] = (((e & 0x0F0F0F0Fu) << 3) + K) ^ 0x80808080u;
            q[2 * l + 1] = ((((e >> 4) & 0x0F0F0F0Fu) << 3) + K) ^ 0x80808080u;
        }
        m0 = m1 = (int) (w[2] >> 16);
        base = i8_half(w[2]) * 0.125f;
    } else if constexpr (T == 29) {   // IQ1_M: 8 (g - 1 +- 1/8) = 8 g - 7 or 8 g - 9 per byte; g (0..2) is a nibble of the grid word, so 8 g + 121 (or 119) has no carry between bytes
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t n = (w[1] >> (4 * l)) & 15u;
            const uint32_t e = grid[((w[0] >> (8 * l)) & 255u) | ((n & 7u) << 8)];
            const uint32_t K = (n & 8u) ? 0x77777777u : 0x79797979u;
            q[2 * l] = (((e & 0x0F0F0F0Fu) << 3) + K) ^ 0x80808080u;
            q[2 * l + 1] = ((((e >> 4) & 0x0F0F0F0Fu) << 3) + K) ^ 0x80808080u;
        }
        m0 = (int) ((w[2] >> 16) & 255u);
        m1 = (int) (w[2] >> 24);
        base = i8_half(w[2]) * 0.125f;
    } else if constexpr (T == 6) {   // Q5_0: (nibble | 5th bit << 4) - 16 per byte, values 0-15 from the low nibbles (qh bits 4p..), 16-31 from the high ones (qh bits 16 + 4p..)
#pragma unroll
        for (int p = 0; p < 4; ++p) {
            const uint32_t bl = ((((w[4] >> (4 * p)) & 15u) * 0x00204081u) & 0x01010101u) << 4;
            const uint32_t bh = ((((w[4] >> (16 + 4 * p)) & 15u) * 0x00204081u) & 0x01010101u) << 4;
            q[p] = ((((w[p] & 0x0F0F0F0Fu) | bl) | 0x80808080u) - 0x10101010u) ^ 0x80808080u;
            q[4 + p] = (((((w[p] >> 4) & 0x0F0F0F0Fu) | bh) | 0x80808080u) - 0x10101010u) ^ 0x80808080u;
        }
        m0 = m1 = 1;
        base = i8_half(w[5]);
    } else if constexpr (T == 8) {   // Q8_0: the code bytes as they are
#pragma unroll
        for (int k = 0; k < 8; ++k) q[k] = w[k];
        m0 = m1 = 1;
        base = i8_half(w[8]);
    } else if constexpr (T == 16) {
        const uint2* g = (const uint2*) grid;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 e = g[(w[0] >> (8 * l)) & 255];
            i8_signed8t(e.x, e.y, sg[(w[1] >> (7 * l)) & 127], q[2 * l], q[2 * l + 1]);
        }
        m0 = m1 = (int) ((w[1] >> 27) | 1);
        base = i8_half(w[2]) * 0.125f;
    } else if constexpr (T == 17) {
        const uint2* g = (const uint2*) grid;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t c = (w[l >> 1] >> (16 * (l & 1))) & 0xFFFF;
            const uint2 e = g[c & 511];
            i8_signed8t(e.x, e.y, sg[c >> 9], q[2 * l], q[2 * l + 1]);
        }
        const uint32_t sc = w[2] >> 16;
        m0 = (int) (2 * (sc & 15) + 1);
        m1 = (int) (2 * ((sc >> 4) & 15) + 1);
        base = i8_half(w[2]) * 0.125f;
    } else if constexpr (T == 22) {
        const uint2* g = (const uint2*) grid;
        const uint32_t qh = (w[2] >> 16) & 255;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint2 e = g[((w[0] >> (8 * l)) & 255) | ((qh << (8 - 2 * l)) & 0x300)];
            i8_signed8t(e.x, e.y, sg[(w[1] >> (8 * l)) & 255], q[2 * l], q[2 * l + 1]);
        }
        const uint32_t sc = w[2] >> 24;
        m0 = (int) (2 * (sc & 15) + 1);
        m1 = (int) (2 * (sc >> 4) + 1);
        base = i8_half(w[2]) * 0.125f;
    } else if constexpr (T == 18) {
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t i0 = (w[l >> 1] >> (16 * (l & 1))) & 255, i1 = (w[l >> 1] >> (16 * (l & 1) + 8)) & 255;
            i8_signed8t(grid[i0], grid[i1], sg[(w[2] >> (7 * l)) & 127], q[2 * l], q[2 * l + 1]);
        }
        m0 = m1 = (int) (2 * (w[2] >> 28) + 1);
        base = i8_half(w[3]) * 0.25f;
    } else if constexpr (T == 21) {
        const uint32_t qh = (w[3] >> 16) & 255;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t i0 = (w[l >> 1] >> (16 * (l & 1))) & 255, i1 = (w[l >> 1] >> (16 * (l & 1) + 8)) & 255;
            i8_signed8t(grid[i0 | ((qh << (8 - 2 * l)) & 256)], grid[i1 | ((qh << (7 - 2 * l)) & 256)], sg[(w[2] >> (8 * l)) & 255], q[2 * l],
                        q[2 * l + 1]);
        }
        m0 = m1 = (int) (1 + 2 * (w[3] >> 24));
        base = i8_half(w[3]);
    } else if constexpr (T == 20) {
#pragma unroll
        for (int k = 0; k < 4; ++k) i8_table16(w[k], kv, q[k], q[4 + k]);
        m0 = m1 = 1;
        base = i8_half(w[4]);
    } else {   // Q2_0: code - 1 through the byte table {-1, 0, 1, 2}
#pragma unroll
        for (int h = 0; h < 4; ++h) {
            const uint32_t c = (w[h >> 1] >> (16 * (h & 1))) & 0xFFFF;
            const uint32_t qe = __byte_perm(0x020100FFu, 0x020100FFu, c & 0x7777);
            const uint32_t qo = __byte_perm(0x020100FFu, 0x020100FFu, (c >> 2) & 0x7777);
            q[2 * h] = __byte_perm(qe, qo, 0x5140);
            q[2 * h + 1] = __byte_perm(qe, qo, 0x7362);
        }
        m0 = m1 = 1;
        base = i8_half(w[2]);
    }
}

template <int T>
__device__ __forceinline__ const uint32_t* i8_grid_src() {
    if constexpr (T == 16) return (const uint32_t*) iq2xxs_grid;
    else if constexpr (T == 17) return (const uint32_t*) iq2xs_grid;
    else if constexpr (T == 22) return (const uint32_t*) iq2s_grid;
    else if constexpr (T == 18) return (const uint32_t*) iq3xxs_grid;
    else if constexpr (T == 21) return (const uint32_t*) iq3s_grid;
    else if constexpr (T == 19 || T == 29) return (const uint32_t*) iq1s_grid_gpu;   // 2048 words: 8 values of 2 bits' worth in nibbles, as the other IQ1_S/IQ1_M kernels read it
    else return nullptr;
}

// shared memory of an instance, in dwords: grid | sign table | stage weights x2 | stage activations x2 | scale records x2 |
// activation scales x2 | source rows
// GG (TUNE-0216, Volta): the codebook grid is read from global memory (L1-cached) instead of being staged in shared memory, so that a tile of a big-grid format
// (IQ2_S 8 KB, IQ2_XS 4 KB, IQ1_M 8 KB) fits two blocks into a Volta multiprocessor's 96 KB.  The same grid words are read: the output is bit-identical.
__host__ __device__ constexpr bool i8_gg_type(int t) { return i8_grid_words(t) > 512; }
