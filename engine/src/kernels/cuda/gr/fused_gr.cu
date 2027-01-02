// gr: see include/strata/kernels/fused_gr.hpp.
// src/kernels/cuda/fused_gr.cu - see include/strata/kernels/fused_gr.hpp.
#include "strata/core/emulate.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/nv8211.hpp"
#include "strata/core/dispatch_stats.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/q4_opt.hpp"
#define STRATA_Q81_FASTMATH_DIV 1   // #3948: the q8_1 tails divide as native_mmvq.cu (--use_fast_math) does, see q8_1_finite.hpp
#include "strata/kernels/q8_1_finite.hpp"   // #606: q8_1_ds
#include "strata/core/geometry.hpp"
#include "strata/core/bw_dense_defaults.hpp"
#include "strata/kernels/fused_gr.hpp"
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
#include "strata/core/sm120_fill_stats.hpp"
#include "strata/kernels/hc_read.hpp"   // STRATA_HC_FAST / STRATA_HC_WIDE: the read in one or two launches
#endif
#include "../../../backends/cuda/dense.hpp"
#include <stdexcept>
#include "strata/kernels/dense_i8_tc.hpp"
#include "strata/core/r9700_q4.hpp"
#include "strata/core/kqp_amd.hpp"
#include "strata/core/kqp_parallel.hpp"
#if __has_include("strata/core/kqp_cuda.hpp")
#include "strata/core/kqp_cuda.hpp"
#define STRATA_FUSED_GR_HAS_KQP_CUDA 1
#else
#define STRATA_FUSED_GR_HAS_KQP_CUDA 0
#endif
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "../common/s26_tsum.cuh"

#include <cuda_fp16.h>
#if !defined(__HIPCC__)
#include <cuda_bf16.h>
#endif
#include <cuda_runtime.h>

#include <atomic>
#include <mutex>
#include <type_traits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::kernels {
bool rdna_gr_enabled();
#include "fused_gr_rdna_gr_read.cuh"
#include "fused_gr_hc_bf16tc_sm120.cuh"
#include "fused_gr_gr_up_bf16_tc_sm120.cuh"
#include "fused_gr_gr_tok_wide.cuh"
#include "fused_gr_gr_stamp.cuh"
#include "fused_gr_gr_pair.cuh"
#include "fused_gr_gr_read_planned.cuh"
#include "fused_gr_gr_hc_soa128.cuh"
void hc_q8_to_bf16(const void* codes, const float* scales, uint16_t* out, long long n, void* stream) {
    hc_q8_bf16_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>((const int8_t*) codes, scales, out, n);
}

#include "gr_persist.cuh"

}  // namespace strata::kernels



