// qsa: see include/strata/kernels/qsa_decode_attn.hpp.
#include "../../../backends/cuda/native_bf16.cuh"
#include "strata/core/dispatch_stats.hpp"
// src/kernels/cuda/qsa_decode_attn.cu - see include/strata/kernels/qsa_decode_attn.hpp.
#include "strata/kernels/qsa_decode_attn.hpp"
#include "strata/core/r9700_q4.hpp"
#include "strata/core/rdna23_opt.hpp"
#include "strata/core/q4_opt.hpp"   // STRATA_ATTN_PF's gate
#include "strata/core/per_device_flag.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/kqp_parallel.hpp"
#include "strata/core/kqp_amd.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/kv_q8.hpp"
#include "strata/kernels/kv_q4.hpp"
#if !defined(__HIPCC__)
#include "../qsa_attn_sm60.cuh"
#endif
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/attn_pre75_pipe.hpp"

#if defined(__HIPCC__) || (defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 900))
#define STRATA_PDL_RESTRICT_SM90 __restrict__
#else
#define STRATA_PDL_RESTRICT_SM90
#endif
#if defined(STRATA_HIP_GFX906)
#include "strata/kernels/gfx_arch.hpp"
#endif
#include "strata/program/batch_window_planner.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
namespace {
#include "qsa_decode_attn_common.cuh"
#include "qsa_decode_attn_chunk_body.cuh"
#include "qsa_decode_attn_slots.cuh"
#include "qsa_decode_attn_r97.cuh"
#include "qsa_decode_attn_rows.cuh"
#include "qsa_decode_attn_turing.cuh"
#include "qsa_decode_attn_pre75.cuh"
#include "qsa_decode_attn_wmma_r97.cuh"
#include "qsa_decode_attn_merge.cuh"
#include "qsa_decode_attn_r97_flash.cuh"
#include "qsa_decode_attn_flags.cuh"
#include "qsa_decode_attn_launch.cuh"
}  // namespace
#include "qsa_decode_attn_q4_f16_batch.cuh"

#include "qsa_decode_attn_api_batch.cuh"
#include "qsa_decode_attn_api_slots.cuh"
#include "qsa_decode_attn_api_tail.cuh"
#include "qsa_decode_attn_rx6700.cuh"
#include "qsa_decode_attn_api_rx6700.cuh"
#include "qsa_decode_attn_verify.cuh"
#include "qsa_decode_attn_api_verify.cuh"
}  // namespace strata::kernels
