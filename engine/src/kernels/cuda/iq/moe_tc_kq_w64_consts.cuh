// iq: moe_tc_kq_w64_consts.cuh - W64 TC constants

#pragma once

constexpr int kW64TcExactBN = 8;
constexpr int kW64TcQ2K = 10;
constexpr int kW64TcQ3K = 11;
constexpr int kW64TcQ4K = 12;
constexpr int kW64TcQ5K = 13;
constexpr int kW64TcQ6K = 14;
constexpr int kW64TcIQ4XS = 23;
constexpr int kW64TcQ2_0 = 42;

__device__ __forceinline__ uint32_t w64_tc_fold3(uint32_t r4, int s) {
    const uint32_t a = static_cast<uint32_t>(s < 0 ? -s : s);
    const uint32_t flip = s < 0 ? 0u : 0x07070707u;
    const uint32_t bias = 0x01010101u * (128u - (s < 0 ? 4u : 3u) * a);
    return (((r4 ^ flip) * a) + bias) ^ 0x80808080u;
}

__device__ __forceinline__ uint32_t w64_tc_fold2(uint32_t lo4, uint32_t scale) {
    return (lo4 & 0x03030303u) * (scale & 15u);
}

__device__ __forceinline__ uint32_t w64_tc_q2_0_byte(uint32_t byte_val) {
    const uint32_t qe = __byte_perm(0x020100FFu, 0x020100FFu, byte_val);
    const uint32_t qo = __byte_perm(0x020100FFu, 0x020100FFu, byte_val >> 2);
    return __byte_perm(qe, qo, 0x5140u);
}

__device__ __forceinline__ float w64_tc_smem_fp16_b2(const uint8_t* p) {
    const uint16_t bits = *reinterpret_cast<const uint16_t*>(p);
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ uint32_t w64_tc_smem_ld32_b2(const uint8_t* p) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t) p16[0] | ((uint32_t) p16[1] << 16);
}

__device__ __forceinline__ void w64_tc_decode_k4_sc(const uint8_t* scales, int sb, float& sc, float& mn) {
    uint8_t s, m;
    if (sb < 4) {
        s = scales[sb] & 63u;
        m = scales[sb + 4] & 63u;
    } else {
        s = (scales[sb + 4] & 0x0Fu) | ((scales[sb - 4] >> 6) << 4);
        m = (scales[sb + 4] >> 4) | ((scales[sb] >> 6) << 4);
    }
    sc = (float) s;
    mn = (float) m;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void w64_tc_mma_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                    uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void w64_tc_mma_m16n8k16(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0));
}
#endif

template <int GTYPE>
__device__ __forceinline__ constexpr int w64_tc_sb_bytes() {
    if constexpr (GTYPE == kW64TcQ2K) return 84;
    else if constexpr (GTYPE == kW64TcQ3K) return 110;
    else if constexpr (GTYPE == kW64TcQ4K) return 144;
    else if constexpr (GTYPE == kW64TcQ5K) return 176;
    else if constexpr (GTYPE == kW64TcIQ4XS) return 136;
    else if constexpr (GTYPE == kW64TcQ2_0) return 72;   // 4 x 18 B Q2_0 blocks = 256 weights
    else return 210;
}

template <int GTYPE>
__device__ __forceinline__ constexpr int w64_tc_sb_stride() {
    if constexpr (GTYPE == kW64TcQ2K) return 96;        // 6 x 16 B aligned slab covering 4-byte-aligned 84 B Q2_K
    else if constexpr (GTYPE == kW64TcQ3K) return 128;  // 8 x 16 B aligned slab covering 2-byte-aligned 110 B Q3_K
    else if constexpr (GTYPE == kW64TcQ4K) return 144;
    else if constexpr (GTYPE == kW64TcQ5K) return 176;
    else if constexpr (GTYPE == kW64TcIQ4XS) return 144; // 9 x 16 B aligned slab covering 8-byte-aligned 136 B IQ4_XS
    else if constexpr (GTYPE == kW64TcQ2_0) return 80;   // 5 x 16 B aligned slab covering 8-byte-aligned 72 B (4xQ2_0)
    else return 224;   // 14 x 16 B aligned cp.async.cg slab covering any 2-byte-aligned 210 B Q6_K superblock
}

template <int GTYPE>
__device__ __forceinline__ constexpr bool w64_tc_is_unaligned() {
    return (w64_tc_sb_bytes<GTYPE>() & 15) != 0;
}

// Stage 0: 1-CTA O(1) deterministic tile & compact cold-group descriptor builder (0 atomics, 0 extra VRAM).
// Packing per uint32_t tile_desc:
//   bits [0..4]   : r_cnt   (1..16)
//   bits [5..16]  : r_start (0..4095)
//   bits [17..28] : g       (0..4095)
// Safety contract (Phase 2C):
//   - max_tiles is always sized to cap_entries so lowering min_cnt (e.g., 256 groups of 2 at T=64) never overflows.
//   - Every packed field (r_start < 4096, g < 4096, r_cnt in 1..16) and tot <= max_tiles is checked.
//   - On any overflow, overflow_flag_[0] is set and total_ntiles_[0] is zeroed (never silently truncated).
// When `total_ncold_` and `cold_grp_idx_` are non-null (hot/cold modes), also emits compact cold group
// indices [0..total_ncold_[0]) for groups with 0 < cnt < min_cnt.
__global__ void __launch_bounds__(512) moe_tc_kq_build_tiles_kernel(
    const int32_t* grp_start_,
    const int32_t* n_groups_,
    int32_t* total_ntiles_,
    uint32_t* tile_desc_,
    int32_t* total_ncold_,
    int32_t* cold_grp_idx_,
    int32_t* overflow_flag_,
    int max_groups,
    int max_tiles,
    int min_cnt,
    int tile_n) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    pdl_wait();
    pdl_trigger();   // wait before trigger (REVIEW-NV S4)
    const int32_t* STRATA_PDL_RESTRICT grp_start = grp_start_;
    const int32_t* STRATA_PDL_RESTRICT n_groups = n_groups_;
    int32_t* STRATA_PDL_RESTRICT total_ntiles = total_ntiles_;
    uint32_t* STRATA_PDL_RESTRICT tile_desc = tile_desc_;
    int32_t* STRATA_PDL_RESTRICT total_ncold = total_ncold_;
    int32_t* STRATA_PDL_RESTRICT cold_grp_idx = cold_grp_idx_;
    int32_t* STRATA_PDL_RESTRICT overflow_flag = overflow_flag_;

    __shared__ int32_t s_warp_sum[16];
    __shared__ int32_t s_cold_sum[16];
    __shared__ int32_t s_ovf;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid == 0) s_ovf = 0;

    int ng = n_groups[0];
    if (ng < 0) ng = 0;
    const bool ng_ovf = (ng > max_groups) || (ng > 1024);
    if (ng > max_groups) ng = max_groups;
    if (ng > 1024) ng = 1024;

    const int ng0 = (ng > 512) ? 512 : ng;
    int r0 = 0, cnt = 0, nt = 0, is_cold = 0;
    int field_ovf = (tid == 0 && ng_ovf) ? 1 : 0;
    if (tid < ng0) {
        r0 = grp_start[tid];
        const int r1 = grp_start[tid + 1];
        cnt = (r1 > r0) ? (r1 - r0) : 0;
        if (cnt >= min_cnt) {
            nt = (cnt + tile_n - 1) / tile_n;
            if (r0 < 0 || r1 > 4096 || tid >= 4096) field_ovf = 1;
        } else if (cnt > 0) {
            is_cold = 1;
        }
    }
    int r0_hi = 0, cnt_hi = 0, nt_hi = 0, is_cold_hi = 0;
    const int gid_hi = tid + 512;
    if (gid_hi < ng) {
        r0_hi = grp_start[gid_hi];
        const int r1_hi = grp_start[gid_hi + 1];
        cnt_hi = (r1_hi > r0_hi) ? (r1_hi - r0_hi) : 0;
        if (cnt_hi >= min_cnt) {
            nt_hi = (cnt_hi + tile_n - 1) / tile_n;
            if (r0_hi < 0 || r1_hi > 4096 || gid_hi >= 4096) field_ovf = 1;
        } else if (cnt_hi > 0) {
            is_cold_hi = 1;
        }
    }
    if (field_ovf) atomicExch(&s_ovf, 1);

    // Pass 0: groups [0..min(ng, 512))
    int val = nt;
#pragma unroll
    for (int s = 1; s < 32; s <<= 1) {
        const int y = __shfl_up_sync(0xFFFFFFFFu, val, s);
        if (lane >= s) val += y;
    }
    if (lane == 31) s_warp_sum[warp] = val;

    int cval = is_cold;
    if (cold_grp_idx != nullptr) {
#pragma unroll
        for (int s = 1; s < 32; s <<= 1) {
            const int y = __shfl_up_sync(0xFFFFFFFFu, cval, s);
            if (lane >= s) cval += y;
        }
        if (lane == 31) s_cold_sum[warp] = cval;
    }
    __syncthreads();

    if (warp == 0) {
        int wv = (lane < 16) ? s_warp_sum[lane] : 0;
#pragma unroll
        for (int s = 1; s < 16; s <<= 1) {
            const int y = __shfl_up_sync(0xFFFFFFFFu, wv, s);
            if (lane >= s) wv += y;
        }
        if (lane < 16) s_warp_sum[lane] = wv;

        if (cold_grp_idx != nullptr) {
            int cw = (lane < 16) ? s_cold_sum[lane] : 0;
#pragma unroll
            for (int s = 1; s < 16; s <<= 1) {
                const int y = __shfl_up_sync(0xFFFFFFFFu, cw, s);
                if (lane >= s) cw += y;
            }
            if (lane < 16) s_cold_sum[lane] = cw;
        }
    }
    __syncthreads();

    const int base0 = (warp > 0) ? s_warp_sum[warp - 1] : 0;
    const int excl0 = base0 + val - nt;
    const int tot0 = s_warp_sum[15];
    const int cbase0 = (cold_grp_idx != nullptr && warp > 0) ? s_cold_sum[warp - 1] : 0;
    const int ctot0 = (cold_grp_idx != nullptr) ? s_cold_sum[15] : 0;

    // Pass 1 (only when ng > 512, e.g. synthetic W=128 >512 groups)
    int excl1 = tot0;
    int cbase1 = ctot0;
    int cval_hi = 0;
    int tot_all = tot0;
    int ctot_all = ctot0;
    if (ng > 512) {
        __syncthreads();
        int val1 = nt_hi;
#pragma unroll
        for (int s = 1; s < 32; s <<= 1) {
            const int y = __shfl_up_sync(0xFFFFFFFFu, val1, s);
            if (lane >= s) val1 += y;
        }
        if (lane == 31) s_warp_sum[warp] = val1;
        cval_hi = is_cold_hi;
        if (cold_grp_idx != nullptr) {
#pragma unroll
            for (int s = 1; s < 32; s <<= 1) {
                const int y = __shfl_up_sync(0xFFFFFFFFu, cval_hi, s);
                if (lane >= s) cval_hi += y;
            }
            if (lane == 31) s_cold_sum[warp] = cval_hi;
        }
        __syncthreads();
        if (warp == 0) {
            int wv = (lane < 16) ? s_warp_sum[lane] : 0;
#pragma unroll
            for (int s = 1; s < 16; s <<= 1) {
                const int y = __shfl_up_sync(0xFFFFFFFFu, wv, s);
                if (lane >= s) wv += y;
            }
            if (lane < 16) s_warp_sum[lane] = wv;
            if (cold_grp_idx != nullptr) {
                int cw = (lane < 16) ? s_cold_sum[lane] : 0;
#pragma unroll
                for (int s = 1; s < 16; s <<= 1) {
                    const int y = __shfl_up_sync(0xFFFFFFFFu, cw, s);
                    if (lane >= s) cw += y;
                }
                if (lane < 16) s_cold_sum[lane] = cw;
            }
        }
        __syncthreads();
        const int base1 = (warp > 0) ? s_warp_sum[warp - 1] : 0;
        excl1 = tot0 + base1 + val1 - nt_hi;
        tot_all = tot0 + s_warp_sum[15];
        cbase1 = ctot0 + ((cold_grp_idx != nullptr && warp > 0) ? s_cold_sum[warp - 1] : 0);
        ctot_all = ctot0 + ((cold_grp_idx != nullptr) ? s_cold_sum[15] : 0);
    }

    const int ovf = s_ovf | ((tot_all > max_tiles) ? 1 : 0);
    if (tid == 511) {
        if (overflow_flag != nullptr) overflow_flag[0] = ovf;
        total_ntiles[0] = ovf ? 0 : tot_all;
        if (total_ncold != nullptr) {
            total_ncold[0] = ovf ? 0 : ctot_all;
        }
    }
    if (!ovf && tid < ng0) {
        for (int lt = 0; lt < nt; ++lt) {
            const int dst_t = excl0 + lt;
            const int rs = r0 + lt * tile_n;
            const int rc = min(tile_n, cnt - lt * tile_n);
            if (dst_t < max_tiles && rs >= 0 && rs < 4096 && rc >= 1 && rc <= tile_n) {
                tile_desc[dst_t] = ((uint32_t) tid << 17) | ((uint32_t) rs << 5) | (uint32_t) rc;
            }
        }
        if (cold_grp_idx != nullptr && is_cold != 0) {
            const int dst_c = cbase0 + cval - 1;
            if (dst_c < max_groups) cold_grp_idx[dst_c] = tid;
        }
    }
    if (!ovf && gid_hi < ng) {
        for (int lt = 0; lt < nt_hi; ++lt) {
            const int dst_t = excl1 + lt;
            const int rs = r0_hi + lt * tile_n;
            const int rc = min(tile_n, cnt_hi - lt * tile_n);
            if (dst_t < max_tiles && rs >= 0 && rs < 4096 && rc >= 1 && rc <= tile_n) {
                tile_desc[dst_t] = ((uint32_t) gid_hi << 17) | ((uint32_t) rs << 5) | (uint32_t) rc;
            }
        }
        if (cold_grp_idx != nullptr && is_cold_hi != 0) {
            const int dst_c = cbase1 + cval_hi - 1;
            if (dst_c < max_groups) cold_grp_idx[dst_c] = gid_hi;
        }
    }
#else
    (void) grp_start_; (void) n_groups_; (void) total_ntiles_; (void) tile_desc_;
    (void) total_ncold_; (void) cold_grp_idx_; (void) overflow_flag_;
    (void) max_groups; (void) max_tiles; (void) min_cnt; (void) tile_n;
    __trap();
#endif
}

// Per-warp Swap-AB INT8 TC accumulate for 1 K-quant super-block (256 K-elements) across 16 rows x <=16 tokens.
// Uses 0-bank-conflict XOR-swizzled s_xq32 + transposed half2 s_dx[8][16] + transposed float2 s_xs[8*16].
// Exact 0-ULP FMA accumulation order vs base Swap-AB INT8 TC spec.
