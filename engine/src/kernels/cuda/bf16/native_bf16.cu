// bf16: native_bf16
#include "strata/core/bw_dense_defaults.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/nv8211.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/core/r9700_q4.hpp"
#include "strata/core/kqp_parallel.hpp"
#if __has_include("strata/core/kqp_cuda.hpp")
#include "strata/core/kqp_cuda.hpp"
#define STRATA_NATIVE_BF16_HAS_KQP_CUDA 1
#else
#define STRATA_NATIVE_BF16_HAS_KQP_CUDA 0
#endif
#include "../common/s26_tsum.cuh"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/pdl.hpp"

#include <cuda_runtime.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {
#include "native_bf16_mmvf.cuh"
}  // namespace

#include "native_bf16_q4_aux.cuh"

#include "native_bf16_wmma_r97.cuh"

#include "native_bf16_rows_r97.cuh"

#include "native_bf16_multi_aux.cuh"


#include "native_bf16_tc.cuh"

#include "native_bf16_api.cuh"

}  // namespace strata::kernels
