// iq: iq_amd_nvfp4_wide_tc.cuh - NVFP4 wide TC helpers

#pragma once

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
