// gr: Single-Pass Wide Q8 Hyper-Connection (T = 9..32) and the K11-A fused wide HC pipeline

#pragma once

// ================================ Single-Pass Wide Q8 Hyper-Connection (T = 9..32) ================================
// Avoids 2x-4x repeated reads of w_down & w_up at T=16..32 by running 1 norm+quant pass, 1 dense_i8_tc_mmvq(Q8_0)
// pass for w_down, 1 dense_i8_tc_mmvq(Q8_0) pass for w_up, and 1 fused mix+Q8_1 pass! (STRATA_HC_WIDE=0 disables.)
namespace {
struct WideGrQ81Block {
    __half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(WideGrQ81Block) == 36, "Q8_1 block size");
#include "gr_wide_q8_block_kernels.cuh"
#include "gr_wide_pdl_kernels.cuh"
#include "gr_wide_fused_driver.cuh"
#include "gr_wide_exact_kernels.cuh"

