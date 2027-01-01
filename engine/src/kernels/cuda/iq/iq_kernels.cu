// iq: see include/strata/kernels/iq_kernels.hpp.
// src/kernels/cuda/iq_kernels.cu - see include/strata/kernels/iq_kernels.hpp.
//
// The dot products (vec_dot_*_q8_1), the dequantizers and the q8_1 quantizer are transcribed from llama.cpp
// (ggml/src/ggml-cuda/vecdotq.cuh, dequantize.cuh, quantize.cu at the commit in third_party/ggml/VERSION.txt;
// MIT license, third_party/ggml/LICENSE).  The block structs and codebook grids come from its ggml-common.h,
// included unchanged.
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/kernels/nvfp4_decode_sm120.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/core/r9700_q4_pf.hpp"
#if defined(STRATA_HAVE_Q4S)
#include "strata/core/q4s_header.hpp"
#endif
#include "strata/core/rdna23_opt.hpp"
#include "strata/core/halo_q4.hpp"
#include "strata/core/r9700_q4.hpp"
#ifdef STRATA_RTX30_CUDA
#include "strata/core/rtx30_q4.hpp"
#endif  // STRATA_RTX30_CUDA
#include "strata/core/kqp_amd.hpp"
#include "strata/core/expert_nibble.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/nv8211.hpp"
#include "strata/core/kqp_parallel.hpp"
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
#include "strata/core/scratch_lane.hpp"
#include "strata/core/sm120_fill_stats.hpp"
#endif
#include "strata/program/batch_window_planner.hpp"
#include "strata/core/dispatch_stats.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/i8_expert_rule.hpp"
#include "strata/kernels/i8_q2k.hpp"
#include "strata/kernels/i8_q3k.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/q3_k_scale.hpp"
#include "strata/kernels/pdl.hpp"
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
#include "strata/kernels/hip_unsloth_wmma.hpp"
#endif
#include "../common/s26_tsum.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#ifdef STRATA_RTX30_CUDA
#include "strata/core/rtx30_q4.hpp"
#endif  // STRATA_RTX30_CUDA
#include "strata/core/kqp_cuda.hpp"

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"
#include "ggml-common-tq.h"   // APR trellis types (agention llama.cpp fork)
#include "tq_lut_i8.cuh"       // int8 copy of the trellis codebook (one global scale) for the dp4a dot

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <utility>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <tuple>
#include <type_traits>

namespace strata::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}

// #8706 (A24.1): decode null-expert pointer guard.
#include "iq_kernels_iq_record_null.cuh"
#include "iq_kernels_decides.cuh"
#include "iq_kernels_w2_traits.cuh"
