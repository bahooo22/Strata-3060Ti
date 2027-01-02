// ncx_dsa_prefill.cuh - Cleanroom Milestone 3 DSA Prefill:
//   1. Fast deterministic 11+11+10-bit radix Top-K (k_topk_det_fast):
//      - 2048-bin Pass 1 with float4 coalesced loads + 256-thread parallel bin scan.
//      - In-SMEM candidate cache (<= 1024) + instant min==max tie short-circuit -> eliminates extra DRAM passes!
//      - 4-elem/thread ordered emit with 8x fewer __syncthreads() -> 100% deterministic ascending output through 512K, zero k_sort_topk_rows!
//   2. Whole-Row Prefill MQA (WHOLE_ROW=true, zero split-KV merge launch):
//      - sm_80+ CUDA: 4-warp D-split TC MQA (k_mqa_prefill_tc_w4): 128 threads/token, 32 acc regs/thread, 21 KiB SMEM -> 4 CTAs/SM = 8x higher occupancy!
//      - Portable HIP / sm<80 fallback: 16-warp shared-KV whole-row MQA (zero split-KV merge launch).
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once
#include <cstdlib>
#if !defined(STRATA_USE_HIP)
#include <cuda_fp16.h>
#include <mma.h>
#endif

namespace ncx {
namespace dsapp {

__device__ __forceinline__ uint32_t ord_u32(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

#include "ncx_dsa_prefill_warp_scan.cuh"
#include "ncx_dsa_prefill_topk_det_fast.cuh"
#include "ncx_dsa_prefill_mqa_helpers.cuh"
#include "ncx_dsa_prefill_mqa_whole_row_portable.cuh"
#include "ncx_dsa_prefill_dsa_coarse_hip_wmma.cuh"
#include "ncx_dsa_prefill_mqa_whole_row_q8.cuh"
#include "ncx_dsa_prefill_launch_mqa.cuh"
