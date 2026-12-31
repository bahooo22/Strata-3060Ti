// kernels: the dual/tri BF16 GEMV launchers added by upstream 0ad1f3d24

#pragma once

template <int M_CONST>
__global__ void __launch_bounds__(128, 4)
k_bf16_gemv_dual_f32_bf16(const __nv_bfloat16* __restrict__ A,
                          const __nv_bfloat16* __restrict__ W0, float* __restrict__ C0, int N0,
                          const __nv_bfloat16* __restrict__ W1, __nv_bfloat16* __restrict__ C1, int N1,
                          int K) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * 4 + warp_in_blk;
    if (row >= N0 + N1) return;
    const bool is0 = (row < N0);
    const int r = is0 ? row : (row - N0);
    const int K8 = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>((is0 ? W0 : W1) + (int64_t)r * K);

    float acc[M_CONST], accb[M_CONST];
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) { acc[m] = 0.0f; accb[m] = 0.0f; }

    for (int j = lane; j < K8; j += 32) {
        uint4 wv = nc_ld_cs_u4(w_row + j);
        float2 w0 = nc_bf162_to_f32x2_dev(wv.x);
        float2 w1 = nc_bf162_to_f32x2_dev(wv.y);
        float2 w2 = nc_bf162_to_f32x2_dev(wv.z);
        float2 w3 = nc_bf162_to_f32x2_dev(wv.w);

        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            const uint4 av = __ldg(reinterpret_cast<const uint4*>(A + (int64_t)m * K) + j);
            float2 a0 = nc_bf162_to_f32x2_dev(av.x);
            float2 a1 = nc_bf162_to_f32x2_dev(av.y);
            float2 a2 = nc_bf162_to_f32x2_dev(av.z);
            float2 a3 = nc_bf162_to_f32x2_dev(av.w);
            acc[m]  = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y, fmaf(w1.x, a1.x, fmaf(w1.y, a1.y, acc[m]))));
            accb[m] = fmaf(w2.x, a2.x, fmaf(w2.y, a2.y, fmaf(w3.x, a3.x, fmaf(w3.y, a3.y, accb[m]))));
        }
    }
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        float s = warp_reduce_sum(acc[m] + accb[m]);
        if (lane == 0) {
            if (is0) C0[(int64_t)m * N0 + r] = s;
            else     C1[(int64_t)m * N1 + r] = nc_f32_to_bf16_dev(s);
        }
    }
}

void nc_bf16_linear_dual_f32_bf16(const __nv_bfloat16* A,
                                  const __nv_bfloat16* W0, float* C0, int N0,
                                  const __nv_bfloat16* W1, __nv_bfloat16* C1, int N1,
                                  int M, int K, cudaStream_t stream) {
    const int blocks = (N0 + N1 + 3) / 4;
    switch (M) {
        case 1: k_bf16_gemv_dual_f32_bf16<1><<<blocks, 128, 0, stream>>>(A, W0, C0, N0, W1, C1, N1, K); break;
        case 2: k_bf16_gemv_dual_f32_bf16<2><<<blocks, 128, 0, stream>>>(A, W0, C0, N0, W1, C1, N1, K); break;
        case 3: k_bf16_gemv_dual_f32_bf16<3><<<blocks, 128, 0, stream>>>(A, W0, C0, N0, W1, C1, N1, K); break;
        case 4: k_bf16_gemv_dual_f32_bf16<4><<<blocks, 128, 0, stream>>>(A, W0, C0, N0, W1, C1, N1, K); break;
        case 5: k_bf16_gemv_dual_f32_bf16<5><<<blocks, 128, 0, stream>>>(A, W0, C0, N0, W1, C1, N1, K); break;
        case 6: k_bf16_gemv_dual_f32_bf16<6><<<blocks, 128, 0, stream>>>(A, W0, C0, N0, W1, C1, N1, K); break;
        case 7: k_bf16_gemv_dual_f32_bf16<7><<<blocks, 128, 0, stream>>>(A, W0, C0, N0, W1, C1, N1, K); break;
        default: k_bf16_gemv_dual_f32_bf16<8><<<blocks, 128, 0, stream>>>(A, W0, C0, N0, W1, C1, N1, K); break;
    }
}

template <int M_CONST>
__global__ void __launch_bounds__(128, 4)
k_bf16_gemv_tri_bf16(const __nv_bfloat16* __restrict__ A,
                     const __nv_bfloat16* __restrict__ W0, __nv_bfloat16* __restrict__ C0, int N0,
                     const __nv_bfloat16* __restrict__ W1, __nv_bfloat16* __restrict__ C1, int N1,
                     const __nv_bfloat16* __restrict__ W2, __nv_bfloat16* __restrict__ C2, int N2,
                     int K) {
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane        = threadIdx.x & 31;
    const int row         = blockIdx.x * 4 + warp_in_blk;
    if (row >= N0 + N1 + N2) return;
    const int part = (row < N0) ? 0 : (row < N0 + N1 ? 1 : 2);
    const int r = (part == 0) ? row : (part == 1 ? row - N0 : row - N0 - N1);
    const __nv_bfloat16* Wp = (part == 0) ? W0 : (part == 1 ? W1 : W2);
    __nv_bfloat16* Cp = (part == 0) ? C0 : (part == 1 ? C1 : C2);
    const int Np = (part == 0) ? N0 : (part == 1 ? N1 : N2);
    const int K8 = K >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(Wp + (int64_t)r * K);

    float acc[M_CONST], accb[M_CONST];
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) { acc[m] = 0.0f; accb[m] = 0.0f; }

    for (int j = lane; j < K8; j += 32) {
        uint4 wv = nc_ld_cs_u4(w_row + j);
        float2 w0 = nc_bf162_to_f32x2_dev(wv.x);
        float2 w1 = nc_bf162_to_f32x2_dev(wv.y);
        float2 w2 = nc_bf162_to_f32x2_dev(wv.z);
        float2 w3 = nc_bf162_to_f32x2_dev(wv.w);

        #pragma unroll
        for (int m = 0; m < M_CONST; ++m) {
            const uint4 av = __ldg(reinterpret_cast<const uint4*>(A + (int64_t)m * K) + j);
            float2 a0 = nc_bf162_to_f32x2_dev(av.x);
            float2 a1 = nc_bf162_to_f32x2_dev(av.y);
            float2 a2 = nc_bf162_to_f32x2_dev(av.z);
            float2 a3 = nc_bf162_to_f32x2_dev(av.w);
            acc[m]  = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y, fmaf(w1.x, a1.x, fmaf(w1.y, a1.y, acc[m]))));
            accb[m] = fmaf(w2.x, a2.x, fmaf(w2.y, a2.y, fmaf(w3.x, a3.x, fmaf(w3.y, a3.y, accb[m]))));
        }
    }
    #pragma unroll
    for (int m = 0; m < M_CONST; ++m) {
        float s = warp_reduce_sum(acc[m] + accb[m]);
        if (lane == 0) Cp[(int64_t)m * Np + r] = nc_f32_to_bf16_dev(s);
    }
}

void nc_bf16_linear_tri_bf16(const __nv_bfloat16* A,
                             const __nv_bfloat16* W0, __nv_bfloat16* C0, int N0,
                             const __nv_bfloat16* W1, __nv_bfloat16* C1, int N1,
                             const __nv_bfloat16* W2, __nv_bfloat16* C2, int N2,
                             int M, int K, cudaStream_t stream) {
    const int blocks = (N0 + N1 + N2 + 3) / 4;
    switch (M) {
        case 1: k_bf16_gemv_tri_bf16<1><<<blocks, 128, 0, stream>>>(A, W0, C0, N0, W1, C1, N1, W2, C2, N2, K); break;
        case 2: k_bf16_gemv_tri_bf16<2><<<blocks, 128, 0, stream>>>(A, W0, C0, N0, W1, C1, N1, W2, C2, N2, K); break;
        case 3: k_bf16_gemv_tri_bf16<3><<<blocks, 128, 0, stream>>>(A, W0, C0, N0, W1, C1, N1, W2, C2, N2, K); break;
        case 4: k_bf16_gemv_tri_bf16<4><<<blocks, 128, 0, stream>>>(A, W0, C0, N0, W1, C1, N1, W2, C2, N2, K); break;
        case 5: k_bf16_gemv_tri_bf16<5><<<blocks, 128, 0, stream>>>(A, W0, C0, N0, W1, C1, N1, W2, C2, N2, K); break;
        case 6: k_bf16_gemv_tri_bf16<6><<<blocks, 128, 0, stream>>>(A, W0, C0, N0, W1, C1, N1, W2, C2, N2, K); break;
        case 7: k_bf16_gemv_tri_bf16<7><<<blocks, 128, 0, stream>>>(A, W0, C0, N0, W1, C1, N1, W2, C2, N2, K); break;
        default: k_bf16_gemv_tri_bf16<8><<<blocks, 128, 0, stream>>>(A, W0, C0, N0, W1, C1, N1, W2, C2, N2, K); break;
    }
}

