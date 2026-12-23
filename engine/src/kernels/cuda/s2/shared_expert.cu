// s2: P2.S2: the shared expert.
// src/kernels/cuda/shared_expert.cu - P2.S2: the shared expert.
//
// `ref/moe.py::shared_expert`, transcribed:
//
//     h = silu(x @ gate_shexp.T) * (x @ up_shexp.T)      <- SILU GOES ON GATE, not on up
//     h = h @ down_shexp.T                                (nt, n_embd)
//     g = sigmoid(x @ gate_inp_shexp)                     (nt,) ONE SCALAR PER TOKEN
//     return h * g[:, None]
//
// TWO THINGS HERE WERE BELIEVED WRONG FOR MANY ROUNDS and `docs/semantics.md` records both.  SILU GOES ON THE
// GATE TENSOR: the opposite reading is plausible, produces the right shapes, and is wrong.  And
// `ffn_gate_inp_shexp` is `(n_embd,)` whose output is "one value per token" - a SCALAR gate obtained by dotting
// that vector with the hidden state, NOT a per-expert gate and NOT a per-dimension elementwise one.  Both were
// live readings of the same shapes until the source comment settled them.
//
// The result is ADDED to the routed output - not router-weighted, not renormalised against it.
//
// The legacy canonical projections use their explicit Q8_0/Q8_K activation images. The optional native
// BF16 path affects only the scalar gate: it reads the original F32 input and uses pinned CUDA MMVF plus
// an FP32 sigmoid. Native projection overrides independently select CUDA Q8_1 MMVQ and FP32 SwiGLU.
#include "strata/kernels/shared_expert.hpp"
#ifdef STRATA_WITH_LOOP
#include "strata/kernels/loop_adapter.hpp"
#endif
#include "strata/kernels/fuse_decode.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/quantize_act.hpp"
#include "strata/kernels/s2_gemv_q8.hpp"
#include "strata/kernels/s_gemv.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/kqp_cuda.hpp"
#include "strata/core/kqp_parallel.hpp"
#include "strata/program/batch_window_planner.hpp"
#include "strata/core/nv8211.hpp"
#include "strata/core/r9700_q4.hpp"
#include "strata/core/kqp_amd.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include <atomic>

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <climits>
#include <cstdio>
#include <string>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace strata::kernels {
#include "shared_expert_scalar.cuh"
#include "shared_expert_rows.cuh"
#include "shared_expert_w64_tc.cuh"
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
namespace sh_r97_wmma {

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
#define R97_SH_HAS_WMMA 1
using i8x8_t  = int __attribute__((ext_vector_type(2)));
using i32x8_t = int __attribute__((ext_vector_type(8)));
__device__ __forceinline__ i32x8_t wmma_s8(i8x8_t a, i8x8_t b, i32x8_t c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}
#else
#define R97_SH_HAS_WMMA 0
#endif

#include "shared_expert_r97_kernels.cuh"
#include "shared_expert_r97_coop.cuh"
}  // namespace sh_r97_wmma
#endif

#include "shared_expert_api.cuh"

}  // namespace strata::kernels
