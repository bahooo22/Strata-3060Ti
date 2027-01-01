// dense_tc: Clean-room MIT INT8 Tensor Core dense GEMM (sm_75+: Turing..Blackwell).
// src/kernels/cuda/dense_i8_tc.cu - Clean-room MIT INT8 Tensor Core dense GEMM (sm_75+: Turing..Blackwell).
//
// MIT License
// Copyright (c) 2026 Niko1221 and the Strata contributors
//
// Derived strictly from NVIDIA PTX ISA mma.sync.aligned.m16n8k32 / m16n8k16 (sm_80+) and m8n8k16 (sm_75)
// (.s32.s8.s8.s32) and standard GGUF block layouts (Q8_0=8, Q2_K=10, Q3_K=11, Q4_K=12, Q5_K=13, Q6_K=14,
// IQ3_XXS=18, IQ4_NL=20, IQ3_S=21, IQ4_XS=23).
//   - Decode / verify (`dense_i8_tc_mmvq`): K-chunked shared-memory activation caching (K_CHUNK=256 -> only ~5 KB smem
//     per CTA for T <= 16, high occupancy across all K = 256..10240) + warp-level INT8 Tensor Core accumulation.
//   - Prompt prefill (`dense_i8_tc_prefill`): quantizes FP16 activations -> block_q8_1 into caller's scratch, then runs
//     64-row x 64-token INT8 Tensor Core tiles reading quantized GGUF weight blocks directly (no global FP16 weight
//     dequantization round-trip).
#include "strata/kernels/dense_i8_tc.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/nv8211.hpp"
#include "strata/core/emulate.hpp"
#include "strata/core/kqp_cuda.hpp"
#include "strata/core/kqp_amd.hpp"
#include "strata/core/kqp_parallel.hpp"
#include "strata/core/r9700_q4.hpp"
#include "strata/program/batch_window_planner.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <unordered_map>

namespace strata::kernels {
namespace {

constexpr int kTypeQ8_0 = 8;
#include "dense_i8_tc_q81block.cuh"
#include "dense_i8_tc_q8_k512_body.cuh"
#include "dense_i8_tc_mmvq.cuh"
#include "dense_i8_tc_q8_multi_mmvq.cuh"
