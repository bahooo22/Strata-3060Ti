// src/ling32/ling32_cpu_expert_avx2.hpp - the AVX2 + FMA + F16C tier of sk_rows_exact for MSVC-style compilers (cl.exe, clang-cl, icx).
//
// Compiled with /arch:AVX2 (ling32/CMakeLists.txt); ling32_cpu_expert.cpp calls these entries only after its baseline-ISA CPU check
// (cpu_avx2_fma_supported), so a CPU without AVX2 never executes an AVX2 instruction of this file. The arithmetic is the text of the
// LING32_CPU_AVX2 kernels of ling32_cpu_expert.cpp: BIT-IDENTICAL to its scalar tier and to the GPU's row_dot
// (tests/ling32/ling32_cpu_expert_test.cu).
#pragma once

#include <cstdint>

namespace strata::ling32 {

// S_K matrix rows r0..r1-1, code 4 / 5 / 6: the vector-unpack kernel (rows_fast of sk_rows_exact).
void sk_rows_fast_avx2(int code, const uint8_t* W, int nsb, int r0, int r1, const float* xT, float* out);

// S_K matrix rows r0..r1-1, code 4 / 5 / 6 / 8: scalar unpack + AVX2 FMA accumulation (rows_exact of sk_rows_exact).
void sk_rows_exact_avx2(int code, const uint8_t* W, int nsb, int r0, int r1, const float* xT, float* out);

}  // namespace strata::ling32