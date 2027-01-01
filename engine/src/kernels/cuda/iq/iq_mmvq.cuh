// iq: mmvq kernels - row_dot, mmvq_kernel, the split load/apply multi-column machinery

#pragma once

template<int W>
__device__ __forceinline__ float subwarp_sum(float v) {
#if STRATA_IQ_W32_DPP
    if constexpr (W >= 16) v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false));
    if constexpr (W >= 8)  v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false));
    if constexpr (W >= 4)  v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false));
    if constexpr (W >= 2)  v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false));
    return v;
#else
#pragma unroll
    for (int o = W / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
#endif
}

#include "iq_mmvq_split_helpers.cuh"
#include "iq_mmvq_split_cases.cuh"
#include "iq_mmvq_row_dot_40.cuh"

