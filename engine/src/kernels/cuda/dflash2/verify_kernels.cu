// dflash2: see include/strata/kernels/verify_kernels.hpp.
// src/kernels/cuda/verify_kernels.cu - see include/strata/kernels/verify_kernels.hpp.
//
// The per-token arithmetic of every kernel here is transcribed from its single-token original (fused_gdn.cu,
// elementwise.cu) with the same operation order, so a verify window reproduces plain decode bit for bit.
#include "strata/kernels/verify_kernels.hpp"
#include "strata/kernels/gdn_pairing.hpp"
#include "strata/core/bw_dense_defaults.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/core/ar_router_exact.hpp"
#include "strata/core/emulate.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/nv8211.hpp"
#ifdef STRATA_RTX30_CUDA
#include "strata/core/rtx30_q4.hpp"
#endif  // STRATA_RTX30_CUDA
#define STRATA_Q81_FASTMATH_DIV 1   // #3948: the q8_1 stores divide as native_mmvq.cu (--use_fast_math) does, see q8_1_finite.hpp
#include "strata/kernels/q8_1_finite.hpp"   // #606: q8_1_ds
#include "strata/kernels/window_start.hpp"  // KVA: the draft layer's window floor
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/gfx_arch.hpp"   // #3264: the gfx12 test of the multi-block head ops
#include "strata/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <type_traits>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <utility>
#include <vector>

namespace strata::kernels {
namespace {

#include "verify_kernels_conv.cuh"

#include "verify_kernels_ab.cuh"

#include "verify_kernels_conv_ab.cuh"

#include "verify_kernels_step_norm.cuh"

#include "verify_kernels_deferred.cuh"

#include "verify_kernels_split.cuh"

#include "verify_kernels_maxt8.cuh"


#include "verify_kernels_r97_wmma.cuh"

#include "verify_kernels_misc.cuh"

}  // namespace

#include "verify_kernels_api1.cuh"

#include "verify_kernels_argmax.cuh"

#include "verify_kernels_head_ops.cuh"

#include "verify_kernels_window_ids.cuh"

#include "verify_kernels_gdn_wrappers.cuh"
#include "verify_kernels_gdn_out_norm_rows.cuh"

#include "verify_kernels_handoff_pdl.cuh"

namespace {
#include "verify_kernels_resident1.cuh"

#if defined(STRATA_Q4_OPT)
#include "verify_kernels_q4_topk_t1.cuh"

#include "verify_kernels_q4_m4m8.cuh"
#include "verify_kernels_q4_w64.cuh"

#include "verify_kernels_q4_vsort_r97.cuh"


#include "verify_kernels_q4_warp_gemv.cuh"
#endif   // STRATA_Q4_OPT

#include "verify_kernels_resident2.cuh"
}  // namespace

#if defined(STRATA_Q4_OPT) && defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
// wave32 HIP cards that q4_opt_enabled() switches on (STRATA_RDNA23, the Strix Halo, STRATA_XTX_Q4, STRATA_Q4_ARCH), except the R9700, which has
// its own route_and_plan_256x8 below: the fused router / plan kernels run as on CUDA, plain launches (no PDL).  A wave64 device keeps the
// two-launch path.
static bool hip_wave32_route_plan() {
    if (strata::core::r9700_q4_active()) return false;
    if (!strata::core::q4_opt_enabled()) return false;
    int dev = 0, warp = 0;
    if (hipGetDevice(&dev) != hipSuccess) return false;
    if (hipDeviceGetAttribute(&warp, hipDeviceAttributeWarpSize, dev) != hipSuccess) return false;
    return warp == 32;
}
#endif
#include "verify_kernels_resident_wrapper.cuh"
#include "verify_kernels_q4_mtp_route.cuh"
#include "verify_kernels_plan_wrappers.cuh"

#include "verify_kernels_wait_l2.cuh"

#include "verify_kernels_util_wrappers.cuh"

#include "verify_kernels_pdl_support.cuh"


#include "verify_kernels_r97_coop.cuh"

#include "verify_kernels_coop_wrappers.cuh"

}  // namespace strata::kernels
