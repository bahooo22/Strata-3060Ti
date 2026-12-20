// iq: our own int8 dot-product kernels for a prompt layer of experts (native_expert_i8, declared in
// src/kernels/cuda/i8_expert.cuh - our own int8 dot-product kernels for a prompt layer of experts (native_expert_i8, declared in
// include/strata/kernels/iq_kernels.hpp), for cards that have no matrix cores the fused kernels can use (RDNA2, Pascal, any
// card with only a byte dot product).  Included once by iq_kernels.cu, INSIDE its anonymous namespace (it uses that file's
// block types, codebook tables, q8_1 helpers and the dp4a wrapper).
//
// What it does, against native_expert_grouped.  The grouped kernels decode every weight block again for each pass of
// GRP_NC = 4 activation rows; an expert of a prompt chunk carries 40-390 rows.  Here a block owns a tile of
//   64 weight rows x BM = 16 TM entries of one expert
// and walks K in stages of 128 values.  Per stage every thread decodes ONE 32-value sub-block of ONE weight row into int8 words
// in shared memory (once per tile, not once per 4 entries), the tile's activations (q8_1) are staged beside them, and every
// thread then multiplies a TM x 4 register tile with `__dp4a`:
//     per 32 values and (entry, weight row):  8 dp4a, the format's integer scale(s), one float fma with d_w * d_x.
// The arithmetic is the quantized-dot arithmetic of the other native kernels: w = d_w * s * q (q the int8 code, s a small
// integer scale), x = d_x * a (a in -127..127; d_x an FP32 scale, i8_quantize_kernel / the epilogue below: MMQ's numbers, not the q8_1 half2), sum w x = d_w d_x sum s (q . a).  The scale algebra is ggml's: IQ2_XXS d (2s+1)/8
// per 32, IQ2_XS / IQ2_S d (2s+1)/8 per 16, IQ3_XXS d (2s+1)/4 per 32, IQ3_S d (2s+1) per 32, IQ4_NL / Q2_0 d.  Unlike the
// decode kernels the integer division inside the dot is not done (the exact value is used), so the error against FP32 is at
// most theirs.
//
// Two kernels and a small prologue per call:
//   i8_tiles_kernel  the tile list: tile_off[g] = first tile of group g (device side, no host sync: graph capture is fine)
//   i8_kernel<T, GU>  GU: gate/up rows of 32 features (32 gate + the same 32 up rows), SwiGLU and the q8_1 quantization of H in the
//                     epilogue (a thread holds gate and up of the same feature; the 16 lanes of a row hold the 32 features of one
//                     q8_1 block), so gate/up never go to memory; !GU: down rows, FP32 into out[ent_dst].
// Formats: gate/up IQ2_XXS(16) IQ2_XS(17) IQ3_XXS(18) IQ3_S(21) IQ2_S(22); down IQ4_NL(20) Q2_0(42).
//
// Iteration 4 (what changed against the iteration-3 kernel, all of it exact: the output is bit-identical):
//   * the byte dot product of a chain starts with the three-operand v_dot4_i32_i8 on gfx1030-1032 (src2 = 0), where the compiler emitted a
//     v_mov 0 and the accumulating v_dot4c for every one of the 16-32 chains of a sub-block;
//   * the integer scales and the float base scale of a (row, sub-block) are one 16-byte record in shared memory ({m0, m1, d, 0}):
//     one read per row, and the two-scale formats use mul24 + mad24 on clean registers (the packed form cost mul, mul, add);
//     the unit-scale formats (IQ4_NL, Q2_0) skip the scale multiply;
//   * the sign pattern of the i-quant grids comes from a 256-entry table in shared memory ({mask lo, +1 lo, mask hi, +1 hi}) and is
//     applied as (grid ^ mask) + 1s: the grids have no zero byte, so no borrow crosses a byte (checked: par/owni8/grid_zero_check.py);
//   * the activation stage is one thread per (row, q8_1 block): 9 dword loads from one base + immediate offsets, two 16-byte and one
//     4-byte store, no branch (the old mapping branched per dword); the weight pieces are read with a uniform base plus a per-thread
//     32-bit offset (global SADDR form) instead of 64-bit address arithmetic per piece;
//   * a tile whose last entries are empty skips the 16-entry slices that hold no entry (uniform branch; bit-identical for the others).

#include "i8_expert_base.cuh"
#include "i8_expert_decode.cuh"
#include "i8_expert_tiles.cuh"
#include "i8_expert_bp.cuh"
#include "i8_expert_launch.cuh"
#include "i8_expert_tail.cuh"
