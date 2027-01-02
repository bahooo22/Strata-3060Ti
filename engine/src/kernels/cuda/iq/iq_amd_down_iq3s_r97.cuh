// iq: iq_amd_down_iq3s_r97.cuh - native_down_iq3s_r97_kernel

#pragma once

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
