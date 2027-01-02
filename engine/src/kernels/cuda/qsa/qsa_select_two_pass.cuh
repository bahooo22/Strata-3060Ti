// qsa: STRATA_SELECT_TWO_PASS - the prompt path block scores in two precisions (CUDA) with the HIP stubs

#pragma once

// ==== STRATA_SELECT_TWO_PASS (the prompt path's block scores in two precisions; qsa_two_pass.hpp has the bound) ====
// qsa_block_scores_tc computes every block score in 3xTF32.  Here every block is scored once in single-pass TF32
// (S1), a per-block bound eps encloses today's 3xTF32 score S3 in [S1 - eps, S1 + eps], and only the blocks whose
// interval reaches the query's top-k cut-off are scored again, with block_scores_tc_kernel's arithmetic, bit for bit.
// qsa_block_topk then reads a row whose every block lies on the same side of the threshold as in today's row and
// whose blocks at the threshold hold today's exact scores: the same threshold, the same ties, the same cells.  The row
// itself is not today's (kept blocks hold S1), so it is for qsa_block_topk only: nothing else reads m.sel_scores.
#if !defined(__HIPCC__)
__device__ unsigned long long g_tp_stats[two_pass::kStatCount];

namespace {
namespace tp = strata::kernels::two_pass;
#include "qsa_select_two_pass_consts.cuh"
#include "qsa_select_two_pass_w2_kernel.cuh"
#include "qsa_select_two_pass_score1.cuh"
#include "qsa_select_two_pass_band.cuh"
template <bool SmallBlk, bool Fp32Norm = false, bool AnyOpt = false>
__global__ void __launch_bounds__(TPB_BAND, 3)
tp_band_f16_v2_kernel(float* __restrict__ scores, const float* __restrict__ dead, const float* __restrict__ q_idx,
                      const int32_t* __restrict__ steps, int64_t max_blocks, int64_t mask_words,
                      const uint32_t* __restrict__ kn_bf16, float2* __restrict__ qc, int* __restrict__ mode,
                      int* __restrict__ tiles, int* __restrict__ tile_ucnt, uint32_t* __restrict__ tile_mask,
                      int32_t* __restrict__ tile_ublk, int* __restrict__ win_cnt, int* __restrict__ win_cells,
                      int* __restrict__ band_cnt, int32_t* __restrict__ win_blk, int32_t* __restrict__ band_blk,
                      uint32_t* __restrict__ cand_hi, bool tie_fast = false, bool f16_fast = false) {
    using BlkT = typename TpBandBlk<SmallBlk>::type;
    extern __shared__ __align__(16) uint32_t tp_sm[];
    uint32_t* c_lo = tp_sm;                                         // [kCandCap] sample -> lower keys (20,480 B)
    BlkT* c_blk = reinterpret_cast<BlkT*>(tp_sm + tp::kCandCap);    // [kCandCap] candidate block ids (10,240 B / 20,480 B)
    __shared__ union {
        int hist[256];                                              // 1,024 B (Steps 2 & 4)
        struct { double hn[TPB_BAND / 32][2]; int qbad[TPB_BAND / 32]; } s1;  // 160 B (Step 1 FP64)
        struct { float hn[TPB_BAND / 32][2]; int qbad[TPB_BAND / 32]; } s1f;  //  96 B (Step 1 FP32)
        int wf[TPB_BAND / 32];                                      // 32 B (Step 3)
    } u;
    __shared__ int s_wscan[TPB_BAND / 32];                          // 32 B
    __shared__ int s_digit, s_above, s_wsum, s_n, s_bad, s_wcnt, s_wcells, s_bcnt, s_res_cnt, s_tover;
    __shared__ uint32_t s_bmin, s_bmax;
    __shared__ float s_P, s_Q, s_tail_score;

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int64_t qi = blockIdx.x;
    const int t16 = (int) (qi >> 4);
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    float* sc = scores + qi * max_blocks;

    // 0. Folded exact block_scores_tail_kernel on warp 0 (identical lane layout, FMA, shfl_xor, +1e9f).
    if (warp == 0 && n_bid < max_blocks) {
        const float4 k4 = *reinterpret_cast<const float4*>(dead + lane * 4);
        const float* q = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
        float score = 0.0f;
#endif
