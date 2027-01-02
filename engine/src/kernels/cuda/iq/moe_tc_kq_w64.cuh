// iq: Spec K7-2: Blackwell sm_120 (sm_80+) O(1) tile-split Swap-AB INT8 Tensor Core
// moe_tc_kq_w64.cuh - Spec K7-2: Blackwell sm_120 (sm_80+) O(1) tile-split Swap-AB INT8 Tensor Core
// grouped MoE for K-quant experts (Q4_K=12, Q5_K=13, Q6_K=14) at wide verify / batch windows (T=16..64).
//
// Design:
//   1. `moe_tc_kq_build_tiles_kernel`: 1-CTA deterministic prefix sum over active groups [0..n_groups),
//      splitting each group into BN=16 token tiles into scratch-resident `tile_desc[]` (and optional
//      compact `cold_grp_idx[]` for hot/cold modes; 0 extra VRAM, 0 global atomics, 100% CUDA-Graph safe).
//   2. `moe_tc_kq_gu_kernel<TG>`: 128-thread (4-warp) persistent Swap-AB INT8 TC kernel computing
//      32 gate + 32 up rows x <=16 tokens per tile (mma.m16n8k32 for Q4_K/Q5_K, m16n8k16 for Q6_K),
//      using 128-bit L2-coherent cp.async.cg weight staging (double-buffered for Q4_K/Q5_K),
//      0-bank-conflict XOR-swizzled s_xq4 + half2 s_dx, skipping the 2nd N-tile when r_cnt <= 8,
//      followed by union-shared SMEM SwiGLU + Q8_1 quantization written directly to `hq`.
//   3. `moe_tc_kq_down_kernel<TD>`: 128-thread (4-warp) persistent Swap-AB INT8 TC kernel computing
//      64 output rows x <=16 tokens per tile with 128-bit cp.async.cg staging (aligned 224 B slabs
//      for Q6_K with exact blob-edge fixup), XOR-swizzled s_xq4 + half2 s_dx, and coalesced float4
//      union-SMEM epilogue (lock-free, 0 atomicAdd, <=19 KiB SMEM, 0-ULP bitwise exact to base spec).
#pragma once

#if defined(STRATA_Q4_OPT) && STRATA_EXP_LAYOUTS && !defined(__HIPCC__) && (STRATA_VERIFY_MAX_T > 8)

#include "strata/core/sm120_series.hpp"
#include "strata/core/nv8211.hpp"
#include "strata/core/kqp_parallel.hpp"
#include "strata/program/batch_window_planner.hpp"

#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

constexpr int kW64TcBN = 16;
#include "moe_tc_kq_w64_consts.cuh"
#include "moe_tc_kq_w64_mma_sb.cuh"
#include "moe_tc_kq_w64_kernel.cuh"
#include "moe_tc_kq_w64_mma_sb_exact.cuh"
#include "moe_tc_kq_w64_exact_accum.cuh"
#include "moe_tc_kq_w64_kernel_td.cuh"
#include "moe_tc_kq_w64_launch.cuh"
#endif
