// dense_tc: R97 (gfx1200/gfx1201) WMMA dense path - kernels, split-k infra, launchers

#pragma once

#if defined(__HIPCC__)
namespace r97_dense {

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
#define R97_DENSE_HAS_WMMA 1
using i8x8_t  = int __attribute__((ext_vector_type(2)));
using i32x8_t = int __attribute__((ext_vector_type(8)));
__device__ __forceinline__ i32x8_t wmma_s8(i8x8_t a, i8x8_t b, i32x8_t c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}
#else
#define R97_DENSE_HAS_WMMA 0
#endif

#include "dense_i8_tc_r97_splitk_infra.cuh"
#include "dense_i8_tc_r97_ks4_kernel.cuh"
#include "dense_i8_tc_r97_multi_kernel.cuh"
#include "dense_i8_tc_r97_dispatch.cuh"
#endif  // __HIPCC__
