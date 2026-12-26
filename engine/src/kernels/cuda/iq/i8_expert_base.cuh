// iq: part of the i8_expert monolith: the unroll macros and stage constants, the format query functions, the I8_AS load helpers, the q8_1 quantize kernel and the dot-product helpers (monolith lines 38-144)
// i8_expert_base.cuh - part of the i8_expert monolith: the unroll macros and stage constants, the format query functions, the I8_AS load helpers, the q8_1 quantize kernel and the dot-product helpers (monolith lines 38-144)

#pragma once

#ifndef I8_BLK_UNROLL
#define I8_BLK_UNROLL 1     // unroll factor of the 32-value sub-block loop of one stage (the full unroll hoisted every LDS read: 256 VGPRs and 55-200 spilled on gfx1031)
#endif
#define I8_STR_(x) #x
#define I8_PRAGMA_UNROLL(n) _Pragma(I8_STR_(unroll n))
constexpr int I8_KS = 128;     // values of K per stage
constexpr int I8_LD = 36;      // dwords per shared row of a stage: 32 + 4 (no bank conflicts for the 16-byte reads)
constexpr int I8_RS = 20;      // dwords per row of the scale records: 4 x 4 + 4 (no bank conflicts for the 16-byte reads)
constexpr int I8_NT = 256;

// Second wave (same arithmetic, new decodes): gate/up IQ4_XS (23: the IQ4_NL table with a 6-bit scale per 32 values) and IQ1_M (29: the grid of +-1 / 0 times 8, with the
// block's two delta signs folded into the int8 values: 8 (g - 1 +- 1/8) is an integer, so no activation-sum term is needed); down Q5_0 (6) and Q8_0 (8), the legacy
// 32-value blocks with one scale (the 5th bit of Q5_0 comes from the 32-bit qh word; 16 is subtracted per byte).
__host__ __device__ constexpr int i8_block_bytes(int t) {
    return t == 16 ? 66 : t == 17 ? 74 : t == 22 ? 82 : t == 18 ? 98 : t == 21 ? 110 : t == 19 ? 50 : t == 20 ? 18 : t == 42 ? 18 : t == 23 ? 136 : t == 29 ? 56 : t == 6 ? 22 : t == 8 ? 34 :
           t == 10 ? 84 : t == 11 ? 110 : t == 12 ? 144 : t == 13 ? 176 : t == 14 ? 210 : t == 7 ? 24 : 0;
}
__host__ __device__ constexpr int i8_block_vals(int t) { return t == 20 || t == 6 || t == 8 || t == 7 ? 32 : t == 42 ? 64 : 256; }
__host__ __device__ constexpr int i8_grid_words(int t) { return t == 16 ? 512 : t == 17 ? 1024 : t == 22 ? 2048 : t == 18 ? 256 : t == 21 ? 512 : (t == 19 || t == 29) ? 2048 : 4; }
__host__ __device__ constexpr bool i8_two_scales(int t) { return t == 17 || t == 22 || t == 29 || t == 11 || t == 14; }
__host__ __device__ constexpr bool i8_unit_scale(int t) { return t == 20 || t == 42 || t == 6 || t == 8 || t == 7 || t == 10; }
__host__ __device__ constexpr bool i8_wide_scale(int t) { return t == 23; }   // scale -32..31: |sum x scale| can pass 2^23, plain 32-bit multiply
__host__ __device__ constexpr bool i8_sign_type(int t) { return t == 16 || t == 17 || t == 18 || t == 21 || t == 22; }
__host__ __device__ constexpr bool i8_gu_type(int t) {
#ifdef STRATA_Q4_OPT
    if (t == 10 || t == 11) return true;
#endif
    return t == 16 || t == 17 || t == 18 || t == 19 || t == 21 || t == 22 || t == 23 || t == 29 || t == 42 || t == 12 || t == 13 || t == 14 || t == 8;   // (42: the Q2_0 pack gate/up; 8: Q8_0 gate/up of the Qwen3.6 Q8_0 set and the one Q8_0 layer of UD-Q6_K_XL)
}
__host__ __device__ constexpr bool i8_d_type(int t) {
#ifdef STRATA_Q4_OPT
    if (t == 10 || t == 11) return true;
#endif
    return t == 12 || t == 20 || t == 42 || t == 6 || t == 8 || t == 7 || t == 13 || t == 14 || t == 16 || t == 17 || t == 18 || t == 21 || t == 22 || t == 23;
}
// (12: Q4_K down of Ornith-1.5-35B Q4_K_M (20 of 41 layers) and of Qwen4-35B-A3B UD-IQ4_XS / UD-IQ4_NL, in a q4_lite build behind q4_opt_lossy() or on gfx1030 / 1031 / 1032;
//  13, 14: Q5_K / Q6_K down of UD-Q4_K_XL; 16, 17, 18, 21, 22, 23: the i-quant downs; 256-value super-block types need n_ff % 256 == 0)
// Third wave: the K-quants Q4_K (12), Q5_K (13), Q6_K (14) as gate/up and Q5_1 (7) as down.  Q4_K / Q5_K / Q5_1 have a per-32-value minimum: w = base * s * q + min, so
// sum w x = d_x (base s sum(q a) + min sum(a)): the kernel keeps d_x * sum(a) of every activation block in shared memory (s_as, summed with dp4a when the block is staged) and
// the decode puts the float `min` (-dmin * m, or + m for Q5_1) in the fourth word of the scale record: one fma more per (row, entry, sub-block).  Q2_K (10) reuses that shared
// word to pack two signed 16-value activation sums (int16x2).  Q6_K has two int8 scales per 32 values and no minimum (the two-scale form).  These formats run on the tile-2..4 kernels only (no tile 8).
__host__ __device__ constexpr bool i8_min_type(int t) { return t == 10 || t == 12 || t == 13 || t == 7; }
// raw words one thread loads for a sub-block, and the packed words the decode reads (Q8_0: the 8 code words and the scale)
template <int T> constexpr int I8NR = T == 8 ? 9 : T == 10 ? 10 : T == 11 ? 19 : T == 12 ? 12 : T == 13 ? 20 : T == 14 ? 18 : 6;
template <int T> constexpr int I8NW = T == 8 ? 9 : T == 6 ? 6 : T == 7 ? 6 : T == 10 || T == 12 ? 10 : T == 11 || T == 13 || T == 14 ? 18 : 5;

// Weight bytes are read through a GLOBAL address-space pointer on HIP: a flat load also counts in lgkmcnt, so every LDS wait of the dot loop then waited
// for the prefetch that was meant to overlap it (iteration 2 compiled to flat_load + an immediate s_waitcnt vmcnt(0) before the first dot).
#if defined(__HIPCC__)
#define I8_AS __attribute__((address_space(1)))
#else
#define I8_AS
#endif
using I8P = const I8_AS uint8_t*;
using I8P16 = const I8_AS uint16_t*;
using I8P32 = const I8_AS uint32_t*;
#define I8_GPTR(x) ((I8P) (uintptr_t) (x))
__device__ __forceinline__ uint32_t i8_ld16(I8P p) { return *(I8P16) p; }   // 2-byte aligned only
__device__ __forceinline__ uint32_t i8_ld8(I8P p) { return *p; }
__device__ __forceinline__ uint32_t i8_ldw(I8P p) { return *(I8P32) p; }   // 4-byte aligned
__device__ __forceinline__ float i8_half(uint32_t w) { return __half2float(__ushort_as_half((unsigned short) w)); }
// The activation image of these kernels (the call's x rows and the H the gate/up epilogue writes): blocks of 32 values {float d; int8 q[32]}, 36 bytes (the q8_1 block's size, so the
// tables and strides are unchanged), numbers as MMQ's quantizer (quantize_mmq_q8_1, layout D4): d_inv = 127 / amax, q = round(x * d_inv), d = 1 / d_inv, the scale kept in FP32.
// (The q8_1 half2 would round d to FP16 - up to 2^-11 per block - and the kernels would differ from MMQ's output by more than float rounding.)  An all-zero block: q 0, d 0.
__device__ __forceinline__ int8_t i8_code(float x, float d_inv, float amax) { return amax == 0.0f ? (int8_t) 0 : (int8_t) roundf(x * d_inv); }
__device__ __forceinline__ void i8_put_scale(block_q8_1* b, float amax, float d_inv) { *reinterpret_cast<uint32_t*>(&b->ds) = __float_as_uint(amax == 0.0f ? 0.0f : 1.0f / d_inv); }
__global__ void i8_quantize_kernel(const float* __restrict__ x, block_q8_1* __restrict__ y, long long n) {   // n a multiple of 32: a warp is whole blocks
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float xi = x[i];
    float amax = fabsf(xi);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d_inv = 127.0f / amax;
    const long long ib = i / 32, iqs = i % 32;
    y[ib].qs[iqs] = i8_code(xi, d_inv, amax);
    if (iqs == 0) i8_put_scale(&y[ib], amax, d_inv);
}
// byte 0 of v (v < 256) in all four bytes (one v_perm instead of a quarter-rate 32-bit multiply)
__device__ __forceinline__ uint32_t i8_bcast(uint32_t v) { return __byte_perm(v, 0u, 0x0000); }
// a pointer that is the same in every lane, as scalar registers (the compiler cannot tell: it came out of a binary search over loads)
__device__ __forceinline__ I8P i8_uniform(I8P p) {
#if defined(__HIPCC__)
    const uint64_t v = (uint64_t) (uintptr_t) p;
    const uint32_t lo = (uint32_t) __builtin_amdgcn_readfirstlane((int) (uint32_t) v), hi = (uint32_t) __builtin_amdgcn_readfirstlane((int) (uint32_t) (v >> 32));
    return (I8P) (uintptr_t) (((uint64_t) hi << 32) | lo);
#else
    return p;
#endif
}
// the first dot product of a chain: 4 byte products plus 0.  gfx1030-1032 have the three-operand v_dot4_i32_i8 (the accumulating v_dot4c needs the
// accumulator zeroed first by a v_mov, one extra instruction per chain; the compiler picks the v_dot4c form for sdot4(a, b, 0)).
__device__ __forceinline__ int i8_dot0(int a, int b) {
#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
    int r;
    __asm__("v_dot4_i32_i8 %0, %1, %2, 0" : "=v"(r) : "v"(a), "v"(b));
    return r;
#else
    return ggml_cuda_dp4a(a, b, 0);
#endif
}

// bytes of sub-block `ib` of the block at `bp` (the 256-value super-block, ib 0..7; Q2_0: the 64-value block, ib 0..1; IQ4_NL: the block)
// The raw loads (32-bit words read at 2-byte alignment as one load, a 16-bit scale, byte pieces; nothing combined here) so that the first use of the
// loaded registers sits after the dot loop of the stage: i8_load issues them, i8_pack (called in the decode, after the dot loop) builds the words that
// i8_convert reads.  (Read as 16-bit halves the compiler merged them into one dword load and split the dword again right after the load, which put an
// s_waitcnt vmcnt in front of the dot loop.)
constexpr int I8_NRAW = 6;
#if defined(__HIPCC__)
typedef uint32_t i8_u32a __attribute__((aligned(2)));
__device__ __forceinline__ uint32_t i8_ld32(I8P p) { return *(const I8_AS i8_u32a*) p; }   // AMD global loads may be unaligned
#else
__device__ __forceinline__ uint32_t i8_ld32(I8P p) { return i8_ld16(p) | (i8_ld16(p + 2) << 16); }   // NVIDIA: a 32-bit load must be 4-byte aligned ("misaligned address" otherwise)
#endif
