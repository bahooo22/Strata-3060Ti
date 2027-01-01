// iq: iq_mmvq_split_cases.cuh - the remaining Split<8..14>, Split<40/42> and Split<144..149> cases

#pragma once

template<> struct Split<42> {   // Q2_0
    struct W { int qx[4], qy[4]; float d2; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_q2_0* bq2_0 = (const block_q2_0*) vbq + kbx;
        W r;
        r.d2 = bq2_0->d;
        const int16_t* qs = (const int16_t*) bq2_0->qs + iqs * 4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = qs[j];
            const int qe = __byte_perm(0x020100FF, 0x020100FF, q >> 0);
            const int qo = __byte_perm(0x020100FF, 0x020100FF, q >> 2);
            r.qx[j] = __byte_perm(qe, qo, 0x5140);
            r.qy[j] = __byte_perm(qe, qo, 0x7362);
        }
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const block_q8_1* bq8_1_chunk = bq8_1 + iqs;
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int u = get_int_b4(bq8_1_chunk->qs, j * 2 + 0);
            const int v = get_int_b4(bq8_1_chunk->qs, j * 2 + 1);
            sumi = ggml_cuda_dp4a(u, r.qx[j], sumi);
            sumi = ggml_cuda_dp4a(v, r.qy[j], sumi);
        }
        const float d8 = __low2float(bq8_1_chunk->ds);
        return r.d2 * d8 * sumi;
    }
    // `apply` with the q8_1 block (2 kbx + iqs) in registers: u = its 8 words, d8 = __low2float(ds)
    __device__ static float apply_u(const W& r, const int (&u)[8], float d8) {
        int sumi = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            sumi = ggml_cuda_dp4a(u[j * 2 + 0], r.qx[j], sumi);
            sumi = ggml_cuda_dp4a(u[j * 2 + 1], r.qy[j], sumi);
        }
        return r.d2 * d8 * sumi;
    }
};
template<int TY> struct S27;
template<> struct S27<12> {   // Q4_K
    struct W { int v[2]; uint16_t aux[2]; half2 dm; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs) {
        const block_q4_K* b = (const block_q4_K*) vbq + kbx;
        W r;
        const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
        const int* q4 = (const int*) (b->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
        r.v[0] = q4[0];
        r.v[1] = q4[4];
        k_scale_min(b->scales, bq8_offset, r.aux);
        r.dm = b->dm;
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int bq8_offset = QR4_K * ((iqs / 2) / (QI8_1 / 2));
        int u[2 * QR4_K];
        float d8[QR4_K];
#pragma unroll
        for (int i = 0; i < QR4_K; ++i) {
            const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = (const int*) bq8i->qs + ((iqs / 2) % 4);
            u[2 * i + 0] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        const uint8_t* sc = (const uint8_t*) r.aux;
        const uint8_t* m = sc + 2;
        return vec_dot_q4_K_q8_1_impl_vmmq(r.v, u, sc, m, r.dm, d8);
    }
};
template<> struct S27<13> {   // Q5_K
    struct W { int vl[2]; int vh[2]; uint16_t aux[2]; half2 dm; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs) {
        const block_q5_K* b = (const block_q5_K*) vbq + kbx;
        W r;
        const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
        const int* ql = (const int*) (b->qs + 16 * bq8_offset + 4 * ((iqs / 2) % 4));
        const int* qh = (const int*) (b->qh + 4 * ((iqs / 2) % 4));
        r.vl[0] = ql[0];
        r.vl[1] = ql[4];
        r.vh[0] = qh[0] >> bq8_offset;
        r.vh[1] = qh[4] >> bq8_offset;
        k_scale_min(b->scales, bq8_offset, r.aux);
        r.dm = b->dm;
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int bq8_offset = QR5_K * ((iqs / 2) / (QI8_1 / 2));
        int u[2 * QR5_K];
        float d8[QR5_K];
#pragma unroll
        for (int i = 0; i < QR5_K; ++i) {
            const block_q8_1* bq8i = bq8_1 + bq8_offset + i;
            d8[i] = __low2float(bq8i->ds);
            const int* q8 = (const int*) bq8i->qs + ((iqs / 2) % 4);
            u[2 * i + 0] = q8[0];
            u[2 * i + 1] = q8[4];
        }
        const uint8_t* sc = (const uint8_t*) r.aux;
        const uint8_t* m = sc + 2;
        return vec_dot_q5_K_q8_1_impl_vmmq(r.vl, r.vh, u, sc, m, r.dm, d8);
    }
};
template<> struct S27<7> {   // Q5_1
    struct W { int vl[VDR_Q5_1]; int qh; half2 dm; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs) {
        const block_q5_1* b = (const block_q5_1*) vbq + kbx;
        W r;
#pragma unroll
        for (int i = 0; i < VDR_Q5_1; ++i) r.vl[i] = get_int_b4(b->qs, iqs + i);
        r.qh = get_int_b4(b->qh, 0);
        r.dm = b->dm;
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0, sumu = 0;
#pragma unroll
        for (int i = 0; i < VDR_Q5_1; ++i) {
            const int vl = r.vl[i];
            const int vh = r.qh >> (4 * (iqs + i));
            const int u0 = get_int_b4(bq8_1->qs, iqs + i), u1 = get_int_b4(bq8_1->qs, iqs + i + QI5_1);
            int vi0 = (vl >> 0) & 0x0F0F0F0F;
            vi0 |= (vh << 4) & 0x00000010;
            vi0 |= (vh << 11) & 0x00001000;
            vi0 |= (vh << 18) & 0x00100000;
            vi0 |= (vh << 25) & 0x10000000;
            sumi = ggml_cuda_dp4a(vi0, u0, sumi);
            int vi1 = (vl >> 4) & 0x0F0F0F0F;
            vi1 |= (vh >> 12) & 0x00000010;
            vi1 |= (vh >> 5) & 0x00001000;
            vi1 |= (vh << 2) & 0x00100000;
            vi1 |= (vh << 9) & 0x10000000;
            sumi = ggml_cuda_dp4a(vi1, u1, sumi);
            sumu = ggml_cuda_dp4a(0x01010101, u1, ggml_cuda_dp4a(0x01010101, u0, sumu));
        }
        const float2 dm5 = __half22float2(r.dm);
        const float d8 = __low2float(bq8_1->ds);
        return sumi * (dm5.x * d8) + sumu * (dm5.y * d8);
    }
};
template<> struct S27<8> {   // Q8_0
    struct W { int q[VDR_Q8_0]; float d; };
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs) {
        const block_q8_0* b = (const block_q8_0*) vbq + kbx;
        W r;
#pragma unroll
        for (int i = 0; i < VDR_Q8_0; ++i) r.q[i] = get_int_b2(b->qs, iqs + i);
        r.d = __half2float(b->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        int sumi = 0;
#pragma unroll
        for (int i = 0; i < VDR_Q8_0; ++i) sumi = ggml_cuda_dp4a(r.q[i], get_int_b4(bq8_1->qs, iqs + i), sumi);
        const float d8_1 = __low2float(bq8_1->ds);
        return r.d * d8_1 * ((float) sumi);
    }
};
// K-quants and Q5_1 / Q8_0 (UD-Q4_K_XL): the S27 load / apply (below the same file used them first for the V2K
// grouped kernels) as Split traits, so the generic multi-column kernels decode a weight once per call for these
// formats too.  Bitwise the old per-column Fmt<TY>::dot (the S27 apply is that dot's own expression; iq_multi_parity).
// STRATA_OLD_IQ_MMVQ=1 keeps the old kernels; STRATA_KQ_SPLIT=0 keeps them for these four formats only.
template<int TY> struct SplitK : S27<TY> {
    template<bool STAGE_GRID = false>
    __device__ static typename S27<TY>::W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        return S27<TY>::load(vbq, kbx, iqs);
    }
};
template<> inline constexpr bool kSplit<12> = true;
template<> inline constexpr bool kSplit<13> = true;
template<> inline constexpr bool kSplit<8> = true;
template<> struct Split<12> : SplitK<12> {};
template<> struct Split<13> : SplitK<13> {};
template<> struct Split<8> : SplitK<8> {};
template<> inline constexpr bool kSplit<10> = true;
template<> struct Split<10> {   // Q2_K: exact same operations & order as vec_dot_q2_K_q8_1
    struct W { int q[8]; int s0, s1, m0, m1; half2 dm; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_q2_K* b = (const block_q2_K*) vbq + kbx;
        const int n = iqs >> 2, j = iqs & 3, shift = 2 * j;
        const uint8_t* q = b->qs + 32 * n;
        W r;
#pragma unroll
        for (int k = 0; k < 8; ++k) r.q[k] = (ld_i32_b2_or_b4(q, k) >> shift) & 0x03030303;
        const uint8_t sc0 = b->scales[2 * iqs + 0], sc1 = b->scales[2 * iqs + 1];
        r.s0 = (int) (sc0 & 0x0F); r.m0 = (int) (sc0 >> 4);
        r.s1 = (int) (sc1 & 0x0F); r.m1 = (int) (sc1 >> 4);
        r.dm = b->dm;
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int* u = (const int*) bq8_1[iqs].qs;
        int sumi0 = 0, sumu0 = 0, sumi1 = 0, sumu1 = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            sumi0 = ggml_cuda_dp4a(r.q[k], u[k], sumi0);
            sumu0 = ggml_cuda_dp4a(0x01010101, u[k], sumu0);
            sumi1 = ggml_cuda_dp4a(r.q[k + 4], u[k + 4], sumi1);
            sumu1 = ggml_cuda_dp4a(0x01010101, u[k + 4], sumu1);
        }
        const int sumi = sumi0 * r.s0 + sumi1 * r.s1;
        const int sumu = sumu0 * r.m0 + sumu1 * r.m1;
        const float2 dm = __half22float2(r.dm);
        const float d8 = __low2float(bq8_1[iqs].ds);
        return d8 * (dm.x * (float) sumi - dm.y * (float) sumu);
    }
    __device__ static float apply_q2u(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs, short2 su) {
        const int* u = (const int*) bq8_1[iqs].qs;
        int sumi0 = 0, sumi1 = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            sumi0 = ggml_cuda_dp4a(r.q[k], u[k], sumi0);
            sumi1 = ggml_cuda_dp4a(r.q[k + 4], u[k + 4], sumi1);
        }
        const int sumi = sumi0 * r.s0 + sumi1 * r.s1;
        const int sumu = (int) su.x * r.m0 + (int) su.y * r.m1;
        const float2 dm = __half22float2(r.dm);
        const float d8 = __low2float(bq8_1[iqs].ds);
        return d8 * (dm.x * (float) sumi - dm.y * (float) sumu);
    }
};
template<> inline constexpr bool kSplit<11> = true;
template<> struct Split<11> {   // Q3_K: exact same operations & order as vec_dot_q3_K_q8_1
    struct W { int w[8]; int s0, s1; float d; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_q3_K* b = (const block_q3_K*) vbq + kbx;
        const int n = iqs >> 2, j = iqs & 3, shift = 2 * j;
        const uint8_t* q = b->qs + 32 * n;
        W r;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t ql = ((uint32_t) get_int_b2(q, k) >> shift) & 0x03030303u;
            const uint32_t hm = ((uint32_t) get_int_b2(b->hmask, k) >> iqs) & 0x01010101u;
            r.w[k] = __vsub4((int) (ql | (hm << 2)), 0x04040404);
        }
        r.s0 = q3_k_scale_at(b->scales, 2 * iqs + 0);
        r.s1 = q3_k_scale_at(b->scales, 2 * iqs + 1);
        r.d = __half2float(b->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int* u = (const int*) bq8_1[iqs].qs;
        int sumi0 = 0, sumi1 = 0;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            sumi0 = ggml_cuda_dp4a(r.w[k], u[k], sumi0);
            sumi1 = ggml_cuda_dp4a(r.w[k + 4], u[k + 4], sumi1);
        }
        return r.d * __low2float(bq8_1[iqs].ds) * (float) (sumi0 * r.s0 + sumi1 * r.s1);
    }
};
template<> inline constexpr bool kSplit<14> = true;
template<> struct Split<14> {   // Q6_K: exact same operations & order as vec_dot_q6_K_q8_1
    struct W { int vi[QR6_K]; int sc[QR6_K]; float d; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_q6_K* bq6_K = (const block_q6_K*) vbq + kbx;
        const int scale_offset = (QI6_K / 4) * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 8);
        const int vh_shift = 2 * ((iqs % (QI6_K / 2)) / (QI6_K / 4));
        const int vl = get_int_b2(bq6_K->ql, iqs);
        const int vh = get_int_b2(bq6_K->qh, (QI6_K / 4) * (iqs / (QI6_K / 2)) + iqs % (QI6_K / 4)) >> vh_shift;
        const int8_t* scales = bq6_K->scales + scale_offset;
        W r;
#pragma unroll
        for (int i = 0; i < QR6_K; ++i) {
            r.sc[i] = scales[4 * i];
            const int vil = (vl >> (4 * i)) & 0x0F0F0F0F;
            const int vih = ((vh >> (4 * i)) << 4) & 0x30303030;
#ifdef STRATA_Q4_LITE
            // Each code is in [0, 63]. Adding 96 cannot carry between bytes, and flipping
            // the high bit then gives the signed byte for code - 32.
            r.vi[i] = int((uint32_t(vil | vih) + 0x60606060u) ^ 0x80808080u);
#else
            r.vi[i] = __vsubss4(vil | vih, 0x20202020);
#endif
        }
        r.d = __half2float(bq6_K->d);
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        const int bq8_offset = 2 * QR6_K * (iqs / (QI6_K / 2)) + (iqs % (QI6_K / 2)) / (QI6_K / 4);
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < QR6_K; ++i) {
            const int u = get_int_b4(bq8_1[bq8_offset + 2 * i].qs, iqs % QI8_1);
            const float d8 = __low2float(bq8_1[bq8_offset + 2 * i].ds);
            sumf += d8 * (STRATA_DP4A(r.vi[i], u, 0) * r.sc[i]);
        }
        return r.d * sumf;
    }
};
// Opt-in NVFP4 fast micro-ops (STRATA_IQ_NVFP4_FAST_UNPACK=1, default 0, 0-ULP bit-exact, STACK:0 LOCAL:0):
// 2-PRMT+LOP3 E2M1 unpack, branchless UE4M3 bit-assembly (preserving 0x00/0x7F/0x80/0xFF -> +0.0f),
// and ld.global.cs weight streaming (ported from Glimmer).
__device__ __forceinline__ uint32_t nvfp4_ld_cs_u32(const void* ptr) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__)
    uint32_t v;
    asm("ld.global.cs.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const uint32_t*>(ptr);
#endif
}

__device__ __forceinline__ uint16_t nvfp4_ld_cs_u16(const void* ptr) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__)
    uint16_t v;
    asm("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(ptr));
    return v;
#else
    return *reinterpret_cast<const uint16_t*>(ptr);
#endif
}

__device__ __forceinline__ uint8_t nvfp4_ld_cs_u8(const void* ptr) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__)
    uint16_t v;
    asm("ld.global.cs.u8 %0, [%1];" : "=h"(v) : "l"(ptr));
    return static_cast<uint8_t>(v);
#else
    return *reinterpret_cast<const uint8_t*>(ptr);
#endif
}

__device__ __forceinline__ uint32_t nvfp4_ld_cs_i32_b2_or_b4(const void* p, int i) {
    if (((uintptr_t) p & 3u) == 0u) {
        return nvfp4_ld_cs_u32(reinterpret_cast<const uint32_t*>(p) + i);
    }
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    return static_cast<uint32_t>(nvfp4_ld_cs_u16(p16 + 2 * i)) |
           (static_cast<uint32_t>(nvfp4_ld_cs_u16(p16 + 2 * i + 1)) << 16);
}

// Branchless 2-PRMT + LOP3 unpack of 4 E2M1 nibbles -> doubled signed int8 {0,+-1,+-2,+-3,+-4,+-6,+-8,+-12}.
// Bit-exact match to get_int_from_table_16(raw, kvalues_fp4).{x,y} for all 2^32 raw inputs.
__device__ __forceinline__ uint32_t nvfp4_unpack_e2m1x2_4(uint32_t raw, bool hi) {
    const uint32_t u = (hi ? (raw >> 4) : raw) & 0x0F0F0F0Fu;
    const uint32_t m = u & 0x07070707u;
    const uint32_t t = (m | (m >> 4)) & 0x00770077u;
    const uint32_t sel = t | (t >> 8);
    const uint32_t pos = __byte_perm(0x03020100u, 0x0C080604u, sel);
    const uint32_t neg = __byte_perm(0xFDFEFF00u, 0xF4F8FAFCu, sel);
    const uint32_t mask = ((u & 0x08080808u) >> 3) * 0xFFu;
    return (pos & ~mask) | (neg & mask);
}

// Branchless UE4M3 -> FP32 * 0.5f bit-assembly (zero I2F, zero branches):
// preserves 0x00, 0x7F, 0x80, 0xFF -> +0.0f and matches ue4m3_to_f32_half() bit-for-bit on all 256 inputs.
__device__ __forceinline__ float ue4m3_to_f32_half_fast(uint8_t x) {
    const uint32_t u = static_cast<uint32_t>(x) & 0x7Fu;
    const float norm = __uint_as_float(0x3B800000u + (u << 20));
    const float sub = fmaf(norm, 2.0f, -0x1p-7f);
    const float val = (u < 8u) ? sub : norm;
    return (u == 0x7Fu) ? 0.0f : val;
}

template<> inline constexpr bool kSplit<40> = true;
template<> struct Split<40> {   // NVFP4: vec_dot_nvfp4_q8_1's two 16-value sub-blocks, weights decoded once per call
    struct W { int2 v0[2], v1[2]; float sc[2]; };
    template<bool STAGE_GRID = false>
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        const block_nvfp4* bq4 = (const block_nvfp4*) vbq + kbx;
        W r;
#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__)
        if constexpr (STAGE_GRID) {
            const int is0 = iqs >> 1;
            const uint8_t* dp = bq4->d + is0;
            uint8_t d0, d1;
            if (((uintptr_t) dp & 1u) == 0u) {
                const uint16_t d01 = nvfp4_ld_cs_u16(dp);
                d0 = static_cast<uint8_t>(d01 & 0xFFu);
                d1 = static_cast<uint8_t>(d01 >> 8);
            } else {
                d0 = nvfp4_ld_cs_u8(dp);
                d1 = nvfp4_ld_cs_u8(dp + 1);
            }
            r.sc[0] = ue4m3_to_f32_half_fast(d0);
            r.sc[1] = ue4m3_to_f32_half_fast(d1);
#pragma unroll
            for (int i = 0; i < 2; i++) {
                const int iqs0 = iqs + 2 * i, iqs1 = iqs0 + 1;
                const uint32_t q0 = nvfp4_ld_cs_i32_b2_or_b4(bq4->qs, iqs0);
                const uint32_t q1 = nvfp4_ld_cs_i32_b2_or_b4(bq4->qs, iqs1);
                r.v0[i] = make_int2(static_cast<int>(nvfp4_unpack_e2m1x2_4(q0, false)),
                                    static_cast<int>(nvfp4_unpack_e2m1x2_4(q0, true)));
                r.v1[i] = make_int2(static_cast<int>(nvfp4_unpack_e2m1x2_4(q1, false)),
                                    static_cast<int>(nvfp4_unpack_e2m1x2_4(q1, true)));
            }
            return r;
        }
#endif
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int iqs0 = iqs + 2 * i, iqs1 = iqs0 + 1, is = iqs0 >> 1;
            r.v0[i] = get_int_from_table_16(ld_i32_b2_or_b4(bq4->qs, iqs0), kvalues_fp4);
            r.v1[i] = get_int_from_table_16(ld_i32_b2_or_b4(bq4->qs, iqs1), kvalues_fp4);
            r.sc[i] = ue4m3_to_f32_half(bq4->d[is]);
        }
        return r;
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) {
        float sum = 0.0f;                              // the same operations, in the same order, as the dot
#pragma unroll
        for (int i = 0; i < 2; i++) {
            const int is = (iqs + 2 * i) >> 1;
            const block_q8_1* bq8 = bq8_1 + (is >> 1);
            const int i8 = (is & 1) << 2;
            int sumi = ggml_cuda_dp4a(r.v0[i].x, get_int_b4(bq8->qs, i8 + 0), 0);
            sumi = ggml_cuda_dp4a(r.v0[i].y, get_int_b4(bq8->qs, i8 + 2), sumi);
            sumi = ggml_cuda_dp4a(r.v1[i].x, get_int_b4(bq8->qs, i8 + 1), sumi);
            sumi = ggml_cuda_dp4a(r.v1[i].y, get_int_b4(bq8->qs, i8 + 3), sumi);
            sum += r.sc[i] * __low2float(bq8->ds) * (float) sumi;
        }
        return sum;
    }
};
// APR trellis types: the lane's 16 decoded codebook values (tq_load / tq_apply above)
template<> inline constexpr bool kSplit<144> = true;
template<> inline constexpr bool kSplit<145> = true;
template<> inline constexpr bool kSplit<146> = true;
template<int TY> struct SplitTq {
    using W = TqLane;
    template<bool STAGE_GRID = false>   // STAGE_GRID: the codebook in shared memory (s_grid, see stage_iq_grid)
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ s_grid = nullptr) {
        return tq_load<TY, STAGE_GRID>(vbq, kbx, iqs, (const uint16_t*) s_grid);
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) { return tq_apply(r, bq8_1, iqs); }
};
template<> struct Split<144> : SplitTq<144> {};
template<> struct Split<145> : SplitTq<145> {};
template<> struct Split<146> : SplitTq<146> {};
// Gyro-L TQP (147-149): the pair layout needs tq_load_tqp, not tq_load, so its split is its own trait.
// Until this existed the launchers took the per-entry mmvq/native kernels for TQP, and row_dot_multi's
// callers re-decoded the lane once per activation.
template<int TY> struct SplitTqp {
    using W = TqLane;
    template<bool STAGE_GRID = false>   // (no grid table to stage: the codebook is read where it is)
    __device__ static W load(const void* __restrict__ vbq, int kbx, int iqs, const uint32_t* __restrict__ = nullptr) {
        return tq_load_tqp<TY>(vbq, kbx, iqs);
    }
    __device__ static float apply(const W& r, const block_q8_1* __restrict__ bq8_1, int iqs) { return tq_apply(r, bq8_1, iqs); }
};
template<> inline constexpr bool kSplit<147> = true;
template<> inline constexpr bool kSplit<148> = true;
template<> inline constexpr bool kSplit<149> = true;
template<> struct Split<147> : SplitTqp<147> {};
template<> struct Split<148> : SplitTqp<148> {};
template<> struct Split<149> : SplitTqp<149> {};

// One row against the n <= NC activations x + off[0..n) (n >= 1, warp-uniform; offsets in q8_1 blocks, 32-bit to
// spare registers), the whole warp.  Per activation this is row_dot: the same calls k, lane-strided the same way,
// summed in the same order, then the same warp_sum.  Only the weight side moves out of the per-activation loop.
template<int TY, int NC, bool EXACT_N = false, bool STAGE_GRID = false>
__device__ __forceinline__ void row_dot_multi(const uint8_t* row, const block_q8_1* x, const int (&off)[NC], int n,
                                              int nb, int lane, float (&s)[NC], const uint32_t* __restrict__ s_grid = nullptr) {
    using F = Fmt<TY>;
    using S = Split<TY>;
#pragma unroll
    for (int c = 0; c < NC; ++c) s[c] = 0.0f;
    for (int k = lane; k < nb * F::ipb; k += 32) {
        const int kbx = k / F::ipb, iqs = F::step * (k % F::ipb);
        const typename S::W w = S::template load<STAGE_GRID>(row, kbx, iqs, s_grid);
#pragma unroll
        for (int c = 0; c < NC; ++c)
            if (EXACT_N || c < n) s[c] += S::apply(w, x + off[c] + kbx * (F::qk / 32), iqs);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c)
        if (EXACT_N || c < n) s[c] = warp_sum(s[c]);
}

// 8-lane sub-warp row dot for K = nb * ipb == 40 (TD == 20, IQ4_NL with n_ff == 640):
// 4 rows per warp (32 rows per 256-thread block), 100% active lanes, bitwise identical addition tree to row_dot_multi.
