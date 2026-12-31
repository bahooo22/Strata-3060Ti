// qsa: see include/strata/kernels/qsa_select.hpp.
#include <string>
// src/kernels/cuda/qsa_select.cu - see include/strata/kernels/qsa_select.hpp.
#include "strata/core/emulate.hpp"
#include "strata/execution/runtime_policy.hpp"
#include "strata/core/dispatch_stats.hpp"
#include "strata/core/sm75_series.hpp"
#include <cuda_runtime.h>
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && defined(STRATA_Q4_LITE)
#include <cuda_fp16.h>
#include "strata/core/defaults_026.hpp"
#endif
#include "strata/core/nv8211.hpp"
#include "strata/core/geometry.hpp"
#include "strata/core/halo_env.hpp"
#include <cstdlib>
#include <cstring>
#include "strata/kernels/qsa_select.hpp"
#include "../ad102_qsa.cuh"
#include "strata/kernels/qsa_two_pass.hpp"
#include "strata/kernels/qsa_two_pass_status.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/core/amd_community.hpp"
#include "strata/core/r9700_q4.hpp"
#include "strata/core/kqp_amd.hpp"
#include "strata/core/r9700_q4_pf.hpp"
#include "strata/core/per_device_scratch.hpp"
#ifdef STRATA_RTX30_CUDA
#include "strata/core/rtx30_q4.hpp"
#include "strata/prefill/rtx30_pf_exp.hpp"
#endif  // STRATA_RTX30_CUDA
#include "strata/kernels/tilecert_qsa_contract.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <utility>
#include <vector>

#include "strata/core/dispatch_stats.hpp"
#include "strata/kernels/e12_decode_contract.hpp"
#include "strata/kernels/native_qsa_indexer.hpp"

#include "strata/core/dispatch_stats.hpp"

namespace strata::kernels {
#if !defined(__HIPCC__)
bool qsa_block_scores_e12_slot_groups(const QsaScoreGroups& groups, const float* q_idx, const int32_t* steps,
                                      int64_t max_blocks, const QsaShapes& s, float* scores, void* stream);
bool qsa_block_scores_e12_slots(const float* const* pooled, const float* const* dead, const float* q_idx,
                                const int32_t* steps, int64_t nq, int64_t max_blocks, const QsaShapes& s,
                                float* scores, void* stream);
bool qsa_block_scores_e12_rows(const QsaScoreRows& rows, const float* q_idx, const int32_t* steps, int64_t nq,
                               int64_t max_blocks, const QsaShapes& s, float* scores, void* stream);
bool qsa_block_scores_e12_single(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                                 int64_t nq, int64_t max_blocks, const QsaShapes& s, float* scores, void* stream);
#endif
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
#include "qsa_select_block_scores_f16_hip.cuh"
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

// Compatibility overloads for older callers, separate from all launch decisions.
namespace strata::kernels {
void qsa_block_scores(const float* w,const float* d,const float* q,const int32_t* st,int64_t n,int64_t b,
                      const QsaShapes& s,float* out,void* stream,int64_t active) {
    qsa_block_scores(execution::PolicyBinding::get().selector,w,d,q,st,n,b,s,out,stream,active);
}
void qsa_block_topk(const float* in,const int32_t* st,int64_t n,int64_t b,int64_t cap,
                    const QsaShapes& s,int32_t* out,void* stream,int64_t active) {
    qsa_block_topk(execution::PolicyBinding::get().selector,in,st,n,b,cap,s,out,stream,active);
}
bool qsa_block_scores_slot_groups(const QsaScoreGroups& g,const float* q,const int32_t* st,int64_t b,
                                  const QsaShapes& s,float* out,void* stream) {
    return qsa_block_scores_slot_groups(execution::PolicyBinding::get().selector,g,q,st,b,s,out,stream);
}
void qsa_block_scores_paged(const float* w,const float* d,const int32_t* pages,const float* q,const int32_t* st,
                            int64_t n,int64_t b,const QsaShapes& s,float* out,void* stream,int64_t active) {
    qsa_block_scores_paged(execution::PolicyBinding::get().selector,w,d,pages,q,st,n,b,s,out,stream,active);
}
bool qsa_block_scores_slot_groups_paged(const QsaScoreGroups& g,const QsaScorePageTables& pages,const float* q,
                                        const int32_t* st,int64_t b,const QsaShapes& s,float* out,void* stream) {
    return qsa_block_scores_slot_groups_paged(execution::PolicyBinding::get().selector,g,pages,q,st,b,s,out,stream);
}
}
