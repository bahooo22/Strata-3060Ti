// dflash2: the small kernels of the DFlash2 drafter.  See include/strata/kernels/dflash2.hpp.
// src/kernels/cuda/dflash2.cu - the small kernels of the DFlash2 drafter.  See include/strata/kernels/dflash2.hpp.
#include "strata/kernels/dflash2.hpp"
#include "strata/kernels/dflash2_mask.hpp"

#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/core/kqp_cuda.hpp"
#include "strata/core/per_device_flag.hpp"
#include "strata/core/r9700_q4_draft.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/nv8211.hpp"
#include "../common/s26_tsum.cuh"

#if !defined(__HIPCC__)
#include <cuda_bf16.h>
#endif
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#ifdef STRATA_Q4_LITE
#include <atomic>
#endif
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace strata::kernels {
namespace {
#include "dflash2_common.cuh"
#include "dflash2_conv_rope.cuh"
#include "dflash2_attn_part.cuh"
#include "dflash2_attn_f16_hip.cuh"
#include "dflash2_attn_wmma.cuh"
#include "dflash2_attn_tc.cuh"
#include "dflash2_attn_merge.cuh"
#include "dflash2_attn_split.cuh"
#include "dflash2_gemm_q8.cuh"
#include "dflash2_gemm_q4.cuh"
#include "dflash2_gemm_tc_helpers.cuh"
#include "dflash2_gemm_tc_gfx12.cuh"
#include "dflash2_gemm_tc.cuh"
#include "dflash2_gemm_kv_all.cuh"
#include "dflash2_gemm_batch_tc.cuh"
#include "dflash2_quant_kv.cuh"
#include "dflash2_kv_ring_bf16.cuh"
#include "dflash2_kv_ring_all.cuh"
#include "dflash2_swiglu_tiles.cuh"
#include "dflash2_topk.cuh"
#include "dflash2_select.cuh"
#include "dflash2_tap_kernels.cuh"
#include "dflash2_cuda_helpers.cuh"

}  // namespace
#include "dflash2_api_core.cuh"
#include "dflash2_api_auto.cuh"
#include "dflash2_api_gemm.cuh"
#include "dflash2_api_quant_select.cuh"
#include "dflash2_tree16.cuh"
#include "dflash2_tree16_calibrated.cuh"
#include "dflash2_api_tree16.cuh"
#include "dflash2_sparse_pool.cuh"
#include "dflash2_api_sparse.cuh"
#include "dflash2_gather_2br.cuh"
#include "dflash2_api_tail.cuh"
}  // namespace strata::kernels
