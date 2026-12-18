// bf16: native_bf16 - the STRATA_Q4_OPT block: bf16_f32_mmvf_aux1_kernel and bf16_f32_mmvf_multi_aux_cta_kernel (the shared-expert gate-row pass, qwen4-opt provenance).

#pragma once

#ifdef STRATA_Q4_OPT
// ---- qwen4-opt (alesha-pro/Strata 0d42d69f1a): the shared expert's gate row (w_aux -> y_aux) rides in the router GEMV launch of a 1..8 row window, one extra CTA
// (STRATA_LFUSE; before, only the rows kernels took it, opt-in STRATA_MMVF_ROWS).  Each CTA is the plain / multi kernel's: bitwise the separate launches.
template <int BLOCK_SIZE>
__global__ void bf16_f32_mmvf_aux1_kernel(const float* x_, const uint16_t* __restrict__ w,
                                          float* y_, const uint16_t* __restrict__ w_aux,
                                          float* y_aux_, int n_in, int n_out, int fast) {
    const float* STRATA_PDL_RESTRICT x = x_;
    float* STRATA_PDL_RESTRICT y = y_;
    float* STRATA_PDL_RESTRICT y_aux = y_aux_;
    const int t = threadIdx.x;
    const bool is_aux = (int) blockIdx.x >= n_out;
    const uint16_t* row = is_aux ? w_aux : (w + (size_t) blockIdx.x * n_in);
    static_assert(BLOCK_SIZE >= 32 && BLOCK_SIZE % 32 == 0 && BLOCK_SIZE <= 1024,
                  "BLOCK_SIZE must be a warp multiple in [32, 1024]");
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(row);
    constexpr int NWARPS = BLOCK_SIZE / 32;
    __shared__ float partials[NWARPS];
    float acc = 0.0f;
    if (BLOCK_SIZE == 256 && STRATA_MMVF_Q4W(fast) && n_in == 2048) {
        uint32_t wv[4];
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) wv[qq] = __ldg(weights2 + t + qq * BLOCK_SIZE);
        pdl_wait();
        const float2* inputs2 = reinterpret_cast<const float2*>(x);
        float2 xv[4];
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) xv[qq] = inputs2[t + qq * BLOCK_SIZE];
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) {
            acc = __fmaf_rn(f32_from_bf16((uint16_t) wv[qq]), xv[qq].x, acc);
            acc = __fmaf_rn(f32_from_bf16((uint16_t) (wv[qq] >> 16)), xv[qq].y, acc);
        }
    } else {
        pdl_wait();
        const float2* inputs2 = reinterpret_cast<const float2*>(x);
        for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
            const uint32_t weight = weights2[pair];
            const float2 input = inputs2[pair];
            acc = __fmaf_rn(f32_from_bf16((uint16_t) weight), input.x, acc);
            acc = __fmaf_rn(f32_from_bf16((uint16_t) (weight >> 16)), input.y, acc);
        }
    }
    pdl_trigger();
    acc = mmvf_warp_sum(acc);
    if constexpr (BLOCK_SIZE > 32) {
        if ((t & 31) == 0) partials[t / 32] = acc;
        __syncthreads();
        if (t < 32) acc = mmvf_warp_sum(t < NWARPS ? partials[t] : 0.0f);
    }
    if (t == 0) {
        if (is_aux) y_aux[0] = acc;
        else y[blockIdx.x] = acc;
    }
}

template <int BLOCK_SIZE, int NT>
__global__ void bf16_f32_mmvf_multi_aux_cta_kernel(const float* x_, int64_t ldx, const uint16_t* __restrict__ w,
                                                   float* y_, int64_t ldy, const uint16_t* __restrict__ w_aux,
                                                   float* y_aux_, int64_t ldy_aux, int n_in, int n_out, int fast) {
    const float* STRATA_PDL_RESTRICT x = x_;
    float* STRATA_PDL_RESTRICT y = y_;
    float* STRATA_PDL_RESTRICT y_aux = y_aux_;
    const int t = threadIdx.x;
    const bool is_aux = (int) blockIdx.x >= n_out;
    static_assert(BLOCK_SIZE >= 32 && BLOCK_SIZE % 32 == 0 && BLOCK_SIZE <= 1024,
                  "BLOCK_SIZE must be a warp multiple in [32, 1024]");
    const uint16_t* row = is_aux ? w_aux : (w + (size_t) blockIdx.x * n_in);
    const uint32_t* weights2 = reinterpret_cast<const uint32_t*>(row);
    constexpr int NWARPS = BLOCK_SIZE / 32;
    __shared__ float partials[NT][NWARPS];
    float acc[NT];
#pragma unroll
    for (int k = 0; k < NT; ++k) acc[k] = 0.0f;
    if (BLOCK_SIZE == 256 && STRATA_MMVF_Q4W(fast) && n_in == 2048) {
        uint32_t wv[4];
#pragma unroll
        for (int qq = 0; qq < 4; ++qq) wv[qq] = __ldg(weights2 + t + qq * BLOCK_SIZE);
        pdl_wait();
        if constexpr (NT <= 4) {
            float2 xin[NT][4];
#pragma unroll
            for (int qq = 0; qq < 4; ++qq)
#pragma unroll
                for (int k = 0; k < NT; ++k)
                    xin[k][qq] = *(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + (t + qq * BLOCK_SIZE));
#pragma unroll
            for (int qq = 0; qq < 4; ++qq) {
                const float w0 = f32_from_bf16((uint16_t) wv[qq]), w1 = f32_from_bf16((uint16_t) (wv[qq] >> 16));
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    acc[k] = __fmaf_rn(w0, xin[k][qq].x, acc[k]);
                    acc[k] = __fmaf_rn(w1, xin[k][qq].y, acc[k]);
                }
            }
        } else {
#pragma unroll
            for (int qq = 0; qq < 4; ++qq) {
                const float w0 = f32_from_bf16((uint16_t) wv[qq]), w1 = f32_from_bf16((uint16_t) (wv[qq] >> 16));
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    const float2 input = *(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + (t + qq * BLOCK_SIZE));
                    acc[k] = __fmaf_rn(w0, input.x, acc[k]);
                    acc[k] = __fmaf_rn(w1, input.y, acc[k]);
                }
            }
        }
    } else {
        pdl_wait();
        for (int pair = t; pair < n_in / 2; pair += BLOCK_SIZE) {
            const uint32_t weight = __ldg(weights2 + pair);
            const float w0 = f32_from_bf16((uint16_t) weight), w1 = f32_from_bf16((uint16_t) (weight >> 16));
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                const float2 input = *(reinterpret_cast<const float2*>(x + (size_t) k * ldx) + pair);
                acc[k] = __fmaf_rn(w0, input.x, acc[k]);
                acc[k] = __fmaf_rn(w1, input.y, acc[k]);
            }
        }
    }
    pdl_trigger();
#pragma unroll
    for (int k = 0; k < NT; ++k) {
        acc[k] = mmvf_warp_sum(acc[k]);
        if constexpr (BLOCK_SIZE > 32) {
            if ((t & 31) == 0) partials[k][t / 32] = acc[k];
        }
    }
    if constexpr (BLOCK_SIZE > 32) {
        __syncthreads();
        if (t < 32) {
#pragma unroll
            for (int k = 0; k < NT; ++k) acc[k] = mmvf_warp_sum(t < NWARPS ? partials[k][t] : 0.0f);
        }
    }
    if (t == 0) {
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            if (is_aux) y_aux[(size_t) k * ldy_aux] = acc[k];
            else y[(size_t) k * ldy + blockIdx.x] = acc[k];
        }
    }
}
#endif   // STRATA_Q4_OPT
