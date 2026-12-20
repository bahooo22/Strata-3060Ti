// qsa: see include/strata/kernels/qsa_select.hpp.
// src/kernels/cuda/qsa_select.cu - see include/strata/kernels/qsa_select.hpp.
#include "strata/core/emulate.hpp"
#include "strata/core/sm75_series.hpp"
#include <cuda_runtime.h>
#include "strata/core/nv8211.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/halo_env.hpp"
#include <cstdlib>
#include <cstring>
#include "strata/kernels/qsa_select.hpp"
#include "strata/kernels/qsa_two_pass.hpp"
#include "strata/kernels/qsa_two_pass_status.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/core/amd_community.hpp"
#include "strata/core/r9700_q4.hpp"
#include "strata/core/kqp_amd.hpp"
#include "strata/core/r9700_q4_pf.hpp"
#ifdef STRATA_RTX30_CUDA
#include "strata/core/rtx30_q4.hpp"
#include "strata/prefill/rtx30_pf_exp.hpp"
#endif  // STRATA_RTX30_CUDA

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::kernels {
namespace {
#include "qsa_select_base.cuh"
#include "qsa_select_tc_scores.cuh"
#include "qsa_select_tc_shared.cuh"
#include "qsa_select_wmma.cuh"
#include "qsa_select_tail_simt.cuh"
#include "qsa_select_topk_reg.cuh"
#include "qsa_select_topk_reg512.cuh"
#include "qsa_select_topk_wide.cuh"
#include "qsa_select_scores_multi.cuh"
#include "qsa_select_wide_l8_rows.cuh"
#include "qsa_select_thread_hip.cuh"
#include "qsa_select_thread_turing.cuh"
#include "qsa_select_thread_r97.cuh"
#include "qsa_select_topk_cluster.cuh"
#include "qsa_select_sm60.cuh"
}  // namespace
#include "qsa_select_scores_api.cuh"
#include "qsa_select_tc_api.cuh"
#include "qsa_select_topk_api.cuh"
#include "qsa_select_topk_main.cuh"
#include "qsa_select_sm60_long_api.cuh"

#include "qsa_select_two_pass.cuh"

#include "qsa_select_lsa.cuh"
#include "qsa_select_lsa_api.cuh"
#include "qsa_select_ward.cuh"
#include "qsa_select_ward_api.cuh"
}  // namespace strata::kernels
