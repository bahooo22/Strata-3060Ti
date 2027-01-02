// gr: R97 WMMA and cooperative single-pass Q8_0 reads (HIP)

#pragma once


#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
// ---- R9700 (gfx1201) 4-kernel fused INT8 WMMA Hyper-Connections (T = 4..16, !EXACT) ----
// Cuts 80 HC ops from 5.25 ms -> ~1.0-1.2 ms:
//   1. gr_norm_q8_r97_kernel:       R+apply -> R_out + rs + xn_f32 + xn_q8 in 1 pass (64 CTAs)
//   2. gr_down_inj_wmma_r97_kernel: wmma_i32_16x16x16_iu8 over q8_down+q8_inject (136 CTAs, split_k=8)
//   3. gr_silu_q8_r97_kernel:       split_k reduce + SiLU + lo_q8 + inject_out (T CTAs)
//   4. gr_up_mix_wmma_r97_kernel:   wmma_i32_16x16x16_iu8 over q8_up + xn*sigmoid + mixed + q8_mixed (64 CTAs, 0 u_buf!)
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
#define R97_GR_HAS_WMMA 1
using gr_i8x8_t  = int __attribute__((ext_vector_type(2)));
using gr_i32x8_t = int __attribute__((ext_vector_type(8)));
__device__ __forceinline__ gr_i32x8_t gr_wmma_s8(gr_i8x8_t a, gr_i8x8_t b, gr_i32x8_t c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}
using gr_f16x8_t = _Float16 __attribute__((ext_vector_type(8)));
using gr_f32x8_t = float    __attribute__((ext_vector_type(8)));
__device__ __forceinline__ gr_f32x8_t gr_wmma_f16(gr_f16x8_t a, gr_f16x8_t b, gr_f32x8_t c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
}
__device__ __forceinline__ gr_f16x8_t gr_i8x8_to_f16x8(uint2 u) {
    const int8_t* p = reinterpret_cast<const int8_t*>(&u);
    gr_f16x8_t r;
#pragma unroll
    for (int i = 0; i < 8; ++i) r[i] = (_Float16) (int) p[i];
    return r;
}
#else
#define R97_GR_HAS_WMMA 0
#endif

#include "gr_r97_wmma_norm_q8_kernel.cuh"
#include "gr_r97_wmma_coop_kernel.cuh"
#include "gr_r97_wmma_coop_exact_kernel.cuh"
#include "gr_r97_wmma_coop_driver.cuh"
#endif
