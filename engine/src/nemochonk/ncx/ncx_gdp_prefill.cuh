// ncx_gdp_prefill.cuh - Cleanroom Milestone 3 GDP Prefill:
//   1. In-place tiled conv1d + SiLU reading/writing strided d_gdp_fused[T, 18528] (eliminates nc_split_6_bf16 and d_gdp_q/k/v/qc/kc/vc!).
//   2. Gram-coupled warp-specialized gdp_scan_prompt (B=8 token chunk, 24 Householder steps, zero cuBLAS SGEMM, zero WY workspace).
//   3. Strided gated o-norm reading Gate directly from d_gdp_fused + 16896.
// Portable across CUDA (sm_70..sm_120) and HIP (RDNA2..RDNA4).
// Copyright (c) 2026 Niko1221 and the Strata contributors, SPDX-License-Identifier: MIT.
#pragma once
#if !defined(STRATA_USE_HIP)
#include <cuda_fp16.h>
#endif

#if !defined(STRATA_USE_HIP)
#include <type_traits>
#endif

#include "ncx_gdp_halo_plan.hpp"

namespace ncx {
namespace gdppp {

template <int HEADS>
struct GdpLayout {
    static constexpr int DQ = HEADS * 128;
    static constexpr int DK = HEADS * 384;
    static constexpr int DV = HEADS * 192;
    static constexpr int DG = HEADS * 64;
    static constexpr int DD = HEADS;
    static constexpr int DB = HEADS * 3;
    static constexpr int Q_OFF = 0;
    static constexpr int K_OFF = DQ;
    static constexpr int V_OFF = DQ + DK;
    static constexpr int G_OFF = DQ + DK + DV;
    static constexpr int D_OFF = DQ + DK + DV + DG;
    static constexpr int B_OFF = DQ + DK + DV + DG + DD;
    static constexpr int QKV_C = DQ + DK + DV;
    static constexpr int FUSED_STRIDE = DQ + DK + DV + DG + DD + DB;
};

#define GDP_USE_LAYOUT(HEADS)                                                                    \
    using L_ = GdpLayout<HEADS>;                                                                 \
    constexpr int Q_OFF = L_::Q_OFF; (void)Q_OFF;                                                \
    constexpr int K_OFF = L_::K_OFF; (void)K_OFF;                                                \
    constexpr int V_OFF = L_::V_OFF; (void)V_OFF;                                                \
    constexpr int G_OFF = L_::G_OFF; (void)G_OFF;                                                \
    constexpr int D_OFF = L_::D_OFF; (void)D_OFF;                                                \
    constexpr int B_OFF = L_::B_OFF; (void)B_OFF;                                                \
    constexpr int QKV_C = L_::QKV_C; (void)QKV_C;                                                \
    constexpr int FUSED_STRIDE = L_::FUSED_STRIDE; (void)FUSED_STRIDE

constexpr int FUSED_STRIDE = 18528;  // DQ(3072) + DK(9216) + DV(4608) + DG(1536) + DD(24) + DB(72)
#include "ncx_gdp_prefill_gdp_consts.cuh"
#include "ncx_gdp_prefill_gdp_mma.cuh"
#include "ncx_gdp_prefill_gdp_scan_kernel.cuh"
static void launch_gdp_commit_impl(const ncx::GdpCommitDesc* d_descs, int n_layers, int n_commit,
                                   int H, float decay_lower_bound, cudaStream_t st) {
    if (n_layers <= 0 || n_commit <= 0) return;
    if (H == 12) {
        k_gdp_commit<12><<<n_layers * H, 256, 0, st>>>(d_descs, n_commit, H, decay_lower_bound);
    } else {
        k_gdp_commit<24><<<n_layers * H, 256, 0, st>>>(d_descs, n_commit, H, decay_lower_bound);
    }
}
#undef GDP_USE_LAYOUT

}  // namespace gdppp
}  // namespace ncx
