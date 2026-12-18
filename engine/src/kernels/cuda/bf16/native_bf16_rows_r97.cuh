// bf16: native_bf16 - the __HIPCC__ && !STRATA_HIP_GFX906 guard block: the 0-ULP bf16_f32_mmvf_rows_r97_kernel family, bf16_f32_mmvf_grp_lds_r97_kernel and the launch_bf16_rows_r97/launch_bf16_grp_lds_r97 launchers.

#pragma once

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
// R9700 (gfx1201) 0-ULP bit-identical multi-row BF16 GEMV (RPB rows/CTA, static 4-token chunks -> 0 m0 stalls,
// 4x fewer x loads vs 1-row/CTA, bitwise identical to bf16_f32_mmvf_multi_kernel<256, NT, true>).
template <int K0, int NT, int RPB>
__device__ __forceinline__ void bf16_r97_fma4(float acc[RPB][NT], const float w0[RPB], const float w1[RPB],
                                              const float* __restrict__ x, int64_t ldx, int pair) {
    auto one = [&](int k) {
        const float2 xin = *(reinterpret_cast<const float2*>(x + (size_t) k * (size_t) ldx) + pair);
#pragma unroll
        for (int r = 0; r < RPB; ++r) {
            acc[r][k] = __fmaf_rn(w0[r], xin.x, acc[r][k]);
            acc[r][k] = __fmaf_rn(w1[r], xin.y, acc[r][k]);
        }
    };
    if constexpr (K0 + 0 < NT) one(K0 + 0);
    if constexpr (K0 + 1 < NT) one(K0 + 1);
    if constexpr (K0 + 2 < NT) one(K0 + 2);
    if constexpr (K0 + 3 < NT) one(K0 + 3);
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll
    for (int r = 0; r < RPB; ++r) {
        if constexpr (K0 + 0 < NT) asm volatile("" : "+v"(acc[r][K0 + 0]));
        if constexpr (K0 + 1 < NT) asm volatile("" : "+v"(acc[r][K0 + 1]));
        if constexpr (K0 + 2 < NT) asm volatile("" : "+v"(acc[r][K0 + 2]));
        if constexpr (K0 + 3 < NT) asm volatile("" : "+v"(acc[r][K0 + 3]));
    }
#endif
}

template <int NT, int RPB, bool AUX = false>
__global__ void __launch_bounds__(256, 2) bf16_f32_mmvf_rows_r97_kernel(
    const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w, float* __restrict__ y, int64_t ldy,
    int n_in, int n_out, const uint16_t* __restrict__ w_aux = nullptr, float* __restrict__ y_aux = nullptr,
    int64_t ldy_aux = 0) {
    const int t = threadIdx.x;
    const int lane = t & 31, warp = t >> 5;
    int o0 = (int) blockIdx.x * RPB;
    bool is_aux = false;
    if constexpr (AUX) {
        if ((int) blockIdx.x == (int) gridDim.x - 1) {
            is_aux = true;
            w = w_aux; y = y_aux; ldy = ldy_aux; n_out = 1; o0 = 0;
        }
    }
    const int n_pairs = n_in >> 1;
    const uint32_t* w2 = reinterpret_cast<const uint32_t*>(w);
    float acc[RPB][NT];
#pragma unroll
    for (int r = 0; r < RPB; ++r)
#pragma unroll
        for (int k = 0; k < NT; ++k) acc[r][k] = 0.0f;

#pragma unroll 1
    for (int pair = t; pair < n_pairs; pair += 256) {
        float w0[RPB], w1[RPB];
#pragma unroll
        for (int r = 0; r < RPB; ++r) {
            const int row = o0 + r;
            if (!is_aux ? (row < n_out) : (r == 0)) {
                const uint32_t packed = __ldg(w2 + (size_t) row * (size_t) n_pairs + pair);
                w0[r] = f32_from_bf16((uint16_t) packed);
                w1[r] = f32_from_bf16((uint16_t) (packed >> 16));
            } else {
                w0[r] = 0.0f; w1[r] = 0.0f;
            }
        }
        bf16_r97_fma4<0,  NT, RPB>(acc, w0, w1, x, ldx, pair);
        bf16_r97_fma4<4,  NT, RPB>(acc, w0, w1, x, ldx, pair);
        bf16_r97_fma4<8,  NT, RPB>(acc, w0, w1, x, ldx, pair);
        bf16_r97_fma4<12, NT, RPB>(acc, w0, w1, x, ldx, pair);
    }

    __shared__ float partials[RPB][NT][32];
    if (t < 32) {
#pragma unroll
        for (int r = 0; r < RPB; ++r)
#pragma unroll
            for (int k = 0; k < NT; ++k) partials[r][k][t] = 0.0f;
    }
    __syncthreads();
#pragma unroll
    for (int r = 0; r < RPB; ++r) {
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            const float s = mmvf_warp_sum(acc[r][k]);
            if (lane == 0) partials[r][k][warp] = s;
        }
    }
    __syncthreads();
    if (t < 32) {
#pragma unroll
        for (int r = 0; r < RPB; ++r) {
            const int row = o0 + r;
            if (!is_aux ? (row < n_out) : (r == 0)) {
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    const float sum = mmvf_warp_sum(partials[r][k][t]);
                    if (t == 0) y[(size_t) k * (size_t) ldy + row] = sum;
                }
            }
        }
    }
}


// Phase 4A: 0-ULP 512-thread Multi-Group LDS-Cached BF16 GEMV for R9700 (gfx1201):
// NGRP=2 groups of 256 threads share 16 KB LDS float2 sx[T_CHUNK][256], each group handles RPB rows (1 or 2)
// with explicit 1D acc0/acc1 arrays (V <= 56, PRIV = 0!). When AUX=true, grid = ceil(n_out / (2*RPB)) = 64 CTAs
// EXACT (eliminates the 65th straggler CTA wave on 64-CU R9700!) and blockIdx.x==0 grp==0 folds w_aux in-place!
template <int T0, int T_CHUNK, int NT, int RPB>
__device__ __forceinline__ void bf16_lds_r97_chunk(
    float* __restrict__ acc0, float* __restrict__ acc1,
    float w00, float w10, float w01, float w11,
    float2 (&sx)[T_CHUNK][256], const float* __restrict__ x, int64_t ldx,
    int pair_base, int n_pairs, int tid, int sub_tid) {
    constexpr int TOT = T_CHUNK * 256;
    for (int idx = tid; idx < TOT; idx += 512) {
        const int tc = idx >> 8;
        const int lp = idx & 255;
        const int p = pair_base + lp;
        if (T0 + tc < NT && p < n_pairs) {
            sx[tc][lp] = *(reinterpret_cast<const float2*>(x + (size_t) (T0 + tc) * (size_t) ldx) + p);
        }
    }
    __syncthreads();
    if (pair_base + sub_tid < n_pairs) {
        auto one = [&](int c, int k) {
            const float2 xin = sx[c][sub_tid];
            acc0[k] = __fmaf_rn(w00, xin.x, acc0[k]);
            acc0[k] = __fmaf_rn(w10, xin.y, acc0[k]);
            if constexpr (RPB >= 2) {
                acc1[k] = __fmaf_rn(w01, xin.x, acc1[k]);
                acc1[k] = __fmaf_rn(w11, xin.y, acc1[k]);
            }
        };
        if constexpr (T0 + 0 < NT && 0 < T_CHUNK) one(0, T0 + 0);
        if constexpr (T0 + 1 < NT && 1 < T_CHUNK) one(1, T0 + 1);
        if constexpr (T0 + 2 < NT && 2 < T_CHUNK) one(2, T0 + 2);
        if constexpr (T0 + 3 < NT && 3 < T_CHUNK) one(3, T0 + 3);
#if defined(__HIP_DEVICE_COMPILE__)
        if constexpr (T0 + 0 < NT && 0 < T_CHUNK) { asm volatile("" : "+v"(acc0[T0 + 0])); if constexpr (RPB >= 2) asm volatile("" : "+v"(acc1[T0 + 0])); }
        if constexpr (T0 + 1 < NT && 1 < T_CHUNK) { asm volatile("" : "+v"(acc0[T0 + 1])); if constexpr (RPB >= 2) asm volatile("" : "+v"(acc1[T0 + 1])); }
        if constexpr (T0 + 2 < NT && 2 < T_CHUNK) { asm volatile("" : "+v"(acc0[T0 + 2])); if constexpr (RPB >= 2) asm volatile("" : "+v"(acc1[T0 + 2])); }
        if constexpr (T0 + 3 < NT && 3 < T_CHUNK) { asm volatile("" : "+v"(acc0[T0 + 3])); if constexpr (RPB >= 2) asm volatile("" : "+v"(acc1[T0 + 3])); }
#endif
        if constexpr (T0 + 4 < NT && 4 < T_CHUNK) one(4, T0 + 4);
        if constexpr (T0 + 5 < NT && 5 < T_CHUNK) one(5, T0 + 5);
        if constexpr (T0 + 6 < NT && 6 < T_CHUNK) one(6, T0 + 6);
        if constexpr (T0 + 7 < NT && 7 < T_CHUNK) one(7, T0 + 7);
#if defined(__HIP_DEVICE_COMPILE__)
        if constexpr (T0 + 4 < NT && 4 < T_CHUNK) { asm volatile("" : "+v"(acc0[T0 + 4])); if constexpr (RPB >= 2) asm volatile("" : "+v"(acc1[T0 + 4])); }
        if constexpr (T0 + 5 < NT && 5 < T_CHUNK) { asm volatile("" : "+v"(acc0[T0 + 5])); if constexpr (RPB >= 2) asm volatile("" : "+v"(acc1[T0 + 5])); }
        if constexpr (T0 + 6 < NT && 6 < T_CHUNK) { asm volatile("" : "+v"(acc0[T0 + 6])); if constexpr (RPB >= 2) asm volatile("" : "+v"(acc1[T0 + 6])); }
        if constexpr (T0 + 7 < NT && 7 < T_CHUNK) { asm volatile("" : "+v"(acc0[T0 + 7])); if constexpr (RPB >= 2) asm volatile("" : "+v"(acc1[T0 + 7])); }
#endif
    }
    __syncthreads();
}

template <int NT, int RPB, bool AUX = false>
__global__ void __launch_bounds__(512, 2) bf16_f32_mmvf_grp_lds_r97_kernel(
    const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w, float* __restrict__ y, int64_t ldy,
    int n_in, int n_out, const uint16_t* __restrict__ w_aux = nullptr, float* __restrict__ y_aux = nullptr,
    int64_t ldy_aux = 0) {
    constexpr int T_CHUNK = (NT < 8) ? NT : 8;
    const int tid = (int) threadIdx.x;
    const int grp = tid >> 8;
    const int sub_tid = tid & 255;
    const int lane = sub_tid & 31;
    const int lwarp = sub_tid >> 5;
    const int row0 = (int) blockIdx.x * (2 * RPB) + grp * RPB;
    const int row1 = row0 + 1;
    const int n_pairs = n_in >> 1;
    const uint32_t* w2 = reinterpret_cast<const uint32_t*>(w);

    __shared__ union {
        float2 sx[T_CHUNK][256];
        float partials[2][RPB][NT][32];
    } sm;

    float acc0[NT];
    float acc1[RPB >= 2 ? NT : 1];
#pragma unroll
    for (int k = 0; k < NT; ++k) {
        acc0[k] = 0.0f;
        if constexpr (RPB >= 2) acc1[k] = 0.0f;
    }

#pragma unroll 1
    for (int pair_base = 0; pair_base < n_pairs; pair_base += 256) {
        const int pair = pair_base + sub_tid;
        float w00 = 0.0f, w10 = 0.0f, w01 = 0.0f, w11 = 0.0f;
        if (pair < n_pairs) {
            if (row0 < n_out) {
                const uint32_t pk = __ldg(w2 + (size_t) row0 * (size_t) n_pairs + pair);
                w00 = f32_from_bf16((uint16_t) pk);
                w10 = f32_from_bf16((uint16_t) (pk >> 16));
            }
            if constexpr (RPB >= 2) {
                if (row1 < n_out) {
                    const uint32_t pk = __ldg(w2 + (size_t) row1 * (size_t) n_pairs + pair);
                    w01 = f32_from_bf16((uint16_t) pk);
                    w11 = f32_from_bf16((uint16_t) (pk >> 16));
                }
            }
        }
        bf16_lds_r97_chunk<0, T_CHUNK, NT, RPB>(acc0, acc1, w00, w10, w01, w11, sm.sx, x, ldx, pair_base, n_pairs, tid, sub_tid);
        if constexpr (T_CHUNK < NT)
            bf16_lds_r97_chunk<T_CHUNK, T_CHUNK, NT, RPB>(acc0, acc1, w00, w10, w01, w11, sm.sx, x, ldx, pair_base, n_pairs, tid, sub_tid);
    }

    if (sub_tid < 32) {
#pragma unroll
        for (int k = 0; k < NT; ++k) {
            sm.partials[grp][0][k][sub_tid] = 0.0f;
            if constexpr (RPB >= 2) sm.partials[grp][1][k][sub_tid] = 0.0f;
        }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < NT; ++k) {
        const float s0 = mmvf_warp_sum(acc0[k]);
        if (lane == 0) sm.partials[grp][0][k][lwarp] = s0;
        if constexpr (RPB >= 2) {
            const float s1 = mmvf_warp_sum(acc1[k]);
            if (lane == 0) sm.partials[grp][1][k][lwarp] = s1;
        }
    }
    __syncthreads();
    if (sub_tid < 32) {
        if (row0 < n_out) {
#pragma unroll
            for (int k = 0; k < NT; ++k) {
                const float sum = mmvf_warp_sum(sm.partials[grp][0][k][sub_tid]);
                if (sub_tid == 0) y[(size_t) k * (size_t) ldy + row0] = sum;
            }
        }
        if constexpr (RPB >= 2) {
            if (row1 < n_out) {
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    const float sum = mmvf_warp_sum(sm.partials[grp][1][k][sub_tid]);
                    if (sub_tid == 0) y[(size_t) k * (size_t) ldy + row1] = sum;
                }
            }
        }
    }
    if constexpr (AUX) {
        if (blockIdx.x == 0) {
            __syncthreads();
            if (grp == 0) {
#pragma unroll
                for (int k = 0; k < NT; ++k) acc0[k] = 0.0f;
                const uint32_t* wa2 = reinterpret_cast<const uint32_t*>(w_aux);
                for (int pair = sub_tid; pair < n_pairs; pair += 256) {
                    const uint32_t pk = __ldg(wa2 + pair);
                    const float a0 = f32_from_bf16((uint16_t) pk);
                    const float a1 = f32_from_bf16((uint16_t) (pk >> 16));
#pragma unroll
                    for (int k = 0; k < NT; ++k) {
                        const float2 xin = *(reinterpret_cast<const float2*>(x + (size_t) k * (size_t) ldx) + pair);
                        acc0[k] = __fmaf_rn(a0, xin.x, acc0[k]);
                        acc0[k] = __fmaf_rn(a1, xin.y, acc0[k]);
                    }
                }
                if (sub_tid < 32) {
#pragma unroll
                    for (int k = 0; k < NT; ++k) sm.partials[0][0][k][sub_tid] = 0.0f;
                }
            }
            __syncthreads();
            if (grp == 0) {
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    const float s0 = mmvf_warp_sum(acc0[k]);
                    if (lane == 0) sm.partials[0][0][k][lwarp] = s0;
                }
            }
            __syncthreads();
            if (grp == 0 && sub_tid < 32) {
#pragma unroll
                for (int k = 0; k < NT; ++k) {
                    const float sum = mmvf_warp_sum(sm.partials[0][0][k][sub_tid]);
                    if (sub_tid == 0) y_aux[(size_t) k * (size_t) ldy_aux] = sum;
                }
            }
        }
    }
}

template <int RPB, bool AUX>
static void launch_bf16_grp_lds_r97(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                                    int n_in, int n_out, int n_tok, cudaStream_t st,
                                    const uint16_t* w_aux = nullptr, float* y_aux = nullptr, int64_t ldy_aux = 0) {
    const unsigned grid = (unsigned) ((n_out + 2 * RPB - 1) / (2 * RPB));
    switch (n_tok) {
        case 4:  bf16_f32_mmvf_grp_lds_r97_kernel<4,  RPB, AUX><<<grid, 512, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 5:  bf16_f32_mmvf_grp_lds_r97_kernel<5,  RPB, AUX><<<grid, 512, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 6:  bf16_f32_mmvf_grp_lds_r97_kernel<6,  RPB, AUX><<<grid, 512, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 7:  bf16_f32_mmvf_grp_lds_r97_kernel<7,  RPB, AUX><<<grid, 512, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 8:  bf16_f32_mmvf_grp_lds_r97_kernel<8,  RPB, AUX><<<grid, 512, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 9:  bf16_f32_mmvf_grp_lds_r97_kernel<9,  RPB, AUX><<<grid, 512, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 10: bf16_f32_mmvf_grp_lds_r97_kernel<10, RPB, AUX><<<grid, 512, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 11: bf16_f32_mmvf_grp_lds_r97_kernel<11, RPB, AUX><<<grid, 512, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 12: bf16_f32_mmvf_grp_lds_r97_kernel<12, RPB, AUX><<<grid, 512, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 13: bf16_f32_mmvf_grp_lds_r97_kernel<13, RPB, AUX><<<grid, 512, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 14: bf16_f32_mmvf_grp_lds_r97_kernel<14, RPB, AUX><<<grid, 512, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 15: bf16_f32_mmvf_grp_lds_r97_kernel<15, RPB, AUX><<<grid, 512, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 16: bf16_f32_mmvf_grp_lds_r97_kernel<16, RPB, AUX><<<grid, 512, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        default: break;
    }
}

template <int RPB, bool AUX>
static void launch_bf16_rows_r97(const float* x, int64_t ldx, const uint16_t* w, float* y, int64_t ldy,
                                 int n_in, int n_out, int n_tok, cudaStream_t st,
                                 const uint16_t* w_aux = nullptr, float* y_aux = nullptr, int64_t ldy_aux = 0) {
    const unsigned grid = (unsigned) ((n_out + RPB - 1) / RPB) + (AUX ? 1u : 0u);
    switch (n_tok) {
        case 4:  bf16_f32_mmvf_rows_r97_kernel<4,  RPB, AUX><<<grid, 256, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 5:  bf16_f32_mmvf_rows_r97_kernel<5,  RPB, AUX><<<grid, 256, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 6:  bf16_f32_mmvf_rows_r97_kernel<6,  RPB, AUX><<<grid, 256, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 7:  bf16_f32_mmvf_rows_r97_kernel<7,  RPB, AUX><<<grid, 256, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 8:  bf16_f32_mmvf_rows_r97_kernel<8,  RPB, AUX><<<grid, 256, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 9:  bf16_f32_mmvf_rows_r97_kernel<9,  RPB, AUX><<<grid, 256, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 10: bf16_f32_mmvf_rows_r97_kernel<10, RPB, AUX><<<grid, 256, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 11: bf16_f32_mmvf_rows_r97_kernel<11, RPB, AUX><<<grid, 256, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 12: bf16_f32_mmvf_rows_r97_kernel<12, RPB, AUX><<<grid, 256, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 13: bf16_f32_mmvf_rows_r97_kernel<13, RPB, AUX><<<grid, 256, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 14: bf16_f32_mmvf_rows_r97_kernel<14, RPB, AUX><<<grid, 256, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 15: bf16_f32_mmvf_rows_r97_kernel<15, RPB, AUX><<<grid, 256, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        case 16: bf16_f32_mmvf_rows_r97_kernel<16, RPB, AUX><<<grid, 256, 0, st>>>(x, ldx, w, y, ldy, n_in, n_out, w_aux, y_aux, ldy_aux); break;
        default: break;
    }
}
#endif
