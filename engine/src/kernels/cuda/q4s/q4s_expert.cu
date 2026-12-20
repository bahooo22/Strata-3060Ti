// q4s: Q4S (.strata v1.1/v1.2 per-expert S_K + FWHT-128 float activation)
// src/kernels/cuda/q4s_expert.cu - Q4S (.strata v1.1/v1.2 per-expert S_K + FWHT-128 float activation)
// GPU kernels for CUDA (sm_60..sm_121) and HIP wave32 (gfx1030..gfx1201, gfx1151).
//
// Design invariants:
//   1. 0-ULP bit-identical to strata::q4lite::cpu::expert_forward across all 8 S_K codes (1..8),
//      with S_xd present (trunk layers) and absent (MTP.strata, sxd_off < 0) on the decode/verify
//      and scalar-tiled prefill paths.
//   2. Zero register spills and zero local-memory arrays (STACK == 0, LOCAL == 0 under
//      tools/check_cuda_spills.py on all CUDA architectures): no runtime-indexed local arrays,
//      no __noinline__ device calls, no restrictive minBlocksPerMultiprocessor caps.
//   3. 100% CUDA-Graph and HIP-Graph capturable for q4s_fwht128 and q4s_expert_grouped
//      (zero host sync, zero allocation during launch; q4s_init() called ahead of capture).
//   4. Fast Tensor-Core prefill on CUDA sm_70+ (FP16 hi+lo exact-integer MMA for codes {1,3,4,5,6,7,8},
//      automatic 0-ULP scalar tile-grouped fallback for code 2 S2_K, small batches < 32, sm_60, HIP without WMMA,
//      or STRATA_Q4S_EXACT=1).  HIP gfx11 / gfx12: the same tile on wave32 WMMA (q4s_expert_hip_wmma.inc;
//      STRATA_Q4S_WMMA=0 keeps the scalar tile).

#include "strata/kernels/q4s_expert.hpp"
#include "strata/core/q4s_header.hpp"
#ifdef STRATA_RTX30_CUDA
#include "strata/core/rtx30_q4.hpp"
#include "strata/prefill/rtx30_pf_exp.hpp"
#endif  // STRATA_RTX30_CUDA
#include "../../../q4lite/q4_codec.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
#include <mma.h>
#else
#include "strata/kernels/gfx_arch.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace strata::kernels {
namespace {
#include "q4s_core.cuh"
#include "q4s_kernels.cuh"
// -----------------------------------------------------------------------------
// CUDA sm_70+ Exact-Integer FP16 Tensor-Core Prefill Kernels (hi + lo split)
// -----------------------------------------------------------------------------
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
#include "q4s_tc_stage.cuh"
#include "q4s_tc_kernels.cuh"
#include "q4s_tc_rtx30.cuh"
#else  // STRATA_USE_HIP || __HIPCC__: the gfx11 / gfx12 WMMA prompt tile
#include "q4s_expert_hip_wmma.inc"
#endif  // !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
#include "q4s_prefill.cuh"
}  // namespace
#include "q4s_api.cuh"
}  // namespace strata::kernels
