// bf16: native_bf16
#include "strata/core/bw_dense_defaults.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/core/wide_lfuse_16.hpp"
#include "strata/kernels/bf16_gemv.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/nv8211.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/core/r9700_q4.hpp"
#include "strata/core/kqp_parallel.hpp"
#if __has_include("strata/core/kqp_cuda.hpp")
#include "strata/core/kqp_cuda.hpp"
#define STRATA_NATIVE_BF16_HAS_KQP_CUDA 1
#else
#define STRATA_NATIVE_BF16_HAS_KQP_CUDA 0
#endif
#include "../common/s26_tsum.cuh"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/grid_pad.hpp"

#include <cuda_runtime.h>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace strata::kernels {
namespace {
#include "native_bf16_mmvf.cuh"
}  // namespace

#include "native_bf16_q4_aux.cuh"

#include "native_bf16_wmma_r97.cuh"

#include "native_bf16_rows_r97.cuh"

// Opt-in STRATA_WIDE_LFUSE_16=1: 2D blockIdx.y 8-token-tiled router + shared-gate aux GEMV for n_tok = 9..kVerifyMaxT.
// Each CTA processes at most TILE_T (=8) tokens [t0, t0 + nt) with the exact same 8-row register footprint (STACK:0)
// and ascending-pair __fmaf_rn + warp/CTA mmvf_warp_sum order as bf16_f32_mmvf_multi_kernel (0-ULP bit-identical).
template <int BLOCK_SIZE, int TILE_T>
__global__ void __launch_bounds__(BLOCK_SIZE)
bf16_f32_mmvf_multi_aux_wide_cta_kernel(const float* x_, int64_t ldx, const uint16_t* __restrict__ w,
                                        float* y_, int64_t ldy, const uint16_t* __restrict__ w_aux,
                                        float* y_aux_, int64_t ldy_aux, int n_in, int n_out, int n_tok, int fast) {
    const float* STRATA_PDL_RESTRICT x = x_;
    float* STRATA_PDL_RESTRICT y = y_;
    float* STRATA_PDL_RESTRICT y_aux = y_aux_;
    const int t = threadIdx.x;
    const int t0 = (int) blockIdx.y * TILE_T;
    const int rem = n_tok - t0;
    if (rem <= 0) return;
    const int nt = rem < TILE_T ? rem : TILE_T;
    const bool is_aux = (int) blockIdx.x >= n_out;
    static_assert(BLOCK_SIZE >= 32 && BLOCK_SIZE % 32 == 0 && BLOCK_SIZE <= 1024,
                  "BLOCK_SIZE must be a warp multiple in [32, 1024]");
    const uint16_t* row = is_aux ? w_aux : (w + (size_t) blockIdx.x * (size_t) n_in);
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(row);
    constexpr int NWARPS = BLOCK_SIZE / 32;
    __shared__ float partials[TILE_T][NWARPS];
    float acc[TILE_T];
#pragma unroll
    for (int k = 0; k < TILE_T; ++k) acc[k] = 0.0f;
#ifdef STRATA_Q4_OPT
    if (BLOCK_SIZE == 256 && STRATA_MMVF_Q4W(fast) && n_in == 2048) {
        uint32_t wv[4];
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) wv[qq] = __ldg(weights2 + t + qq * BLOCK_SIZE);
        pdl_wait();
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) {
            const float w0 = f32_from_bf16((uint16_t) wv[qq]), w1 = f32_from_bf16((uint16_t) (wv[qq] >> 16));
#pragma unroll
            for (int k = 0; k < TILE_T; ++k) {
                if (k < nt) {
                    const float2 input = *(reinterpret_cast<const float2*>(x + (size_t) (t0 + k) * (size_t) ldx) + (t + qq * BLOCK_SIZE));
                    acc[k] = __fmaf_rn(w0, input.x, acc[k]);
                    acc[k] = __fmaf_rn(w1, input.y, acc[k]);
                }
            }
        }
    } else
#else
    (void) fast;
#endif
    {
        pdl_wait();
        for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
            const uint32_t weight = __ldg(weights2 + pair);
            const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
            for (int k = 0; k < TILE_T; ++k) {
                if (k < nt) {
                    const float2 input = *(reinterpret_cast<const float2*>(x + (size_t) (t0 + k) * (size_t) ldx) + pair);
                    acc[k] = __fmaf_rn(w0, input.x, acc[k]);
                    acc[k] = __fmaf_rn(w1, input.y, acc[k]);
                }
            }
        }
    }
    pdl_trigger();
#pragma unroll
    for (int k = 0; k < TILE_T; ++k) {
        if (k < nt) {
            acc[k] = mmvf_warp_sum(acc[k]);
            if constexpr (BLOCK_SIZE > 32) {
                if ((t & 31) == 0) partials[k][t / 32] = acc[k];
            }
        }
    }
    if constexpr (BLOCK_SIZE > 32) {
        __syncthreads();
        if (t < 32) {
#pragma unroll
            for (int k = 0; k < TILE_T; ++k) {
                if (k < nt) acc[k] = mmvf_warp_sum(t < NWARPS ? partials[k][t] : 0.0f);
            }
        }
    }
    if (t == 0) {
#pragma unroll
        for (int k = 0; k < TILE_T; ++k) {
            if (k < nt) {
                if (is_aux) y_aux[(size_t) (t0 + k) * (size_t) ldy_aux] = acc[k];
                else y[(size_t) (t0 + k) * (size_t) ldy + blockIdx.x] = acc[k];
            }
        }
    }
}

static bool bf16_tc_enabled();

#include "native_bf16_multi_aux.cuh"


#include "native_bf16_tc.cuh"

#include "native_bf16_api.cuh"

}  // namespace strata::kernels
