// q4s: HIP only (included by q4s_expert.cu under STRATA_USE_HIP / __HIPCC__).
// src/kernels/cuda/q4s_expert_hip_wmma.inc - HIP only (included by q4s_expert.cu under STRATA_USE_HIP / __HIPCC__).
//
// The Q4S prompt-expert tile on AMD wave32 WMMA (gfx11: RDNA3 / 3.5, gfx12: RDNA4): the same arithmetic as the CUDA sm_70+
// Tensor-Core kernel k_q4s_tc (64 weight rows x 32 entries per block, weights as exact small integers in fp16, the float
// activations split per 64-group into a power-of-two scaled hi + lo fp16 pair, fp32 group sums scaled by
// D * u / 255 (x 1/2 for the odd-integer codes) and by the group's inverse activation scale).  Like the CUDA kernel it is
// NOT bit-identical to the 0-ULP scalar tile (the group sums are accumulated in a different order); STRATA_Q4S_EXACT=1
// (or STRATA_Q4S_WMMA=0) keeps the scalar tile.  Code 2 (S2_K) always stays on the scalar tile, as on CUDA.
//
// WMMA layout (16x16x16 f16 -> f32, A = the weight tile rows, B = the activation tile tokens):
//   gfx11: a fragment is 16 halves per lane, lane l holds row / token l % 16 (lanes 16..31 repeat 0..15); accumulator
//          element i of lane l is (row 2 i + l / 16, token l % 16).
//   gfx12: a fragment is 8 halves per lane, lane l holds row / token l % 16 and k = 8 (l / 16) .. + 7; accumulator element
//          i of lane l is (row 8 (l / 16) + i, token l % 16).

#if defined(__gfx1200__) || defined(__gfx1201__)
#define Q4S_HW_GFX12 1
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
      defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
#define Q4S_HW_GFX11 1
#endif

#include "q4s_expert_hip_wmma_q4s_hw_load.cuh"
#include "q4s_expert_hip_wmma_kwsb.cuh"
#include "q4s_expert_hip_wmma_warp.cuh"
#include "q4s_expert_hip_wmma_lane.cuh"
