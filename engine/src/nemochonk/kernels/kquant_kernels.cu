// kernels: kquant_kernels.cu
#include "kquant_kernels_part01.cuh"
#include "kquant_kernels_part02.cuh"
#include "kquant_kernels_part03.cuh"
// ============================================================================

void nc_quant_bf16_to_act_img(const __nv_bfloat16* x, uint8_t* act_img,
                              int M, int K, cudaStream_t stream) {
    const int nb = K >> 5;
    const int total_blks = M * nb;
    const int grid = (total_blks + 3) / 4;
    const size_t dsz = nc_act_img_dsz(K);
    const size_t cs  = nc_act_img_col_bytes(K);
    k_quant_bf16_to_act_img<<<grid, 128, 0, stream>>>(x, act_img, M, K, cs, dsz);
}

void nc_dequant_to_bf16(NcQuantType qt, const uint8_t* src, __nv_bfloat16* dst,
                        int64_t total_elems, cudaStream_t stream) {
    launch_dequant_t<__nv_bfloat16>(qt, src, dst, total_elems, stream);
}

void nc_dequant_to_f16(NcQuantType qt, const uint8_t* src, __half* dst,
                       int64_t total_elems, cudaStream_t stream) {
    launch_dequant_t<__half>(qt, src, dst, total_elems, stream);
}

void nc_dequant_to_f32(NcQuantType qt, const uint8_t* src, float* dst,
                       int64_t total_elems, cudaStream_t stream) {
    launch_dequant_t<float>(qt, src, dst, total_elems, stream);
}

void nc_kquant_linear(cublasHandle_t handle,
                      const __nv_bfloat16* A, const uint8_t* A_act_img,
                      const NcLinearWeight& W, __nv_bfloat16* C, int M,
                      __nv_bfloat16* deq_scratch, uint8_t* act_scratch,
                      cudaStream_t stream, size_t scratch_elems) {
    const int N = W.N, K = W.K;
    if (W.qtype == NcQuantType::F16) {
        int dev = 0;
        cudaGetDevice(&dev);
        const bool fp32_pf = nc_use_fp32_prefill(dev);
        const size_t need_f16 = fp32_pf
            ? (size_t)2 * ((size_t)N * (size_t)K + (size_t)M * ((size_t)K + (size_t)N))
            : (size_t)M * ((size_t)K + (size_t)N);
        if (M <= 6 || deq_scratch == nullptr || (scratch_elems > 0 && scratch_elems < need_f16)) {
            for (int m = 0; m < M; m += 6) {
                int mc = (M - m < 6) ? (M - m) : 6;
                k_f16_gemv_vec<__nv_bfloat16><<<(N + 3) / 4, 128, 0, stream>>>(
                    A + (int64_t)m * K, reinterpret_cast<const __half*>(W.raw), C + (int64_t)m * N, mc, N, K);
            }
            return;
        }
        float alpha = 1.0f, beta = 0.0f;
        cublasSetStream(handle, stream);
        if (fp32_pf) {
            float* w_f32 = reinterpret_cast<float*>(deq_scratch);
            float* a_f32 = w_f32 + (int64_t)N * K;
            float* c_f32 = a_f32 + (int64_t)M * K;
            k_kq_f16_to_f32<<<((int64_t)N * K + 255) / 256, 256, 0, stream>>>(reinterpret_cast<const __half*>(W.raw), w_f32, (int64_t)N * K);
            k_kq_bf16_to_f32<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f32, (int64_t)M * K);
            nc_check_cublas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                         w_f32, CUDA_R_32F, K, a_f32, CUDA_R_32F, K, &beta,
                         c_f32, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "nc_kquant_linear f16_to_f32");
            k_kq_f32_to_bf16<<<((int64_t)M * N + 255) / 256, 256, 0, stream>>>(c_f32, C, (int64_t)M * N);
            return;
        }
        __half* a_f16 = reinterpret_cast<__half*>(deq_scratch);
        __half* c_f16 = a_f16 + (int64_t)M * K;
        k_kq_bf16_to_f16<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f16, (int64_t)M * K);
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     W.raw, CUDA_R_16F, K, a_f16, CUDA_R_16F, K, &beta,
                     c_f16, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        k_kq_f16_to_bf16<<<((int64_t)M * N + 255) / 256, 256, 0, stream>>>(c_f16, C, (int64_t)M * N);
        return;
    }
    if (W.qtype == NcQuantType::F32) {
        const size_t need_f32 = (size_t)2 * (size_t)M * ((size_t)K + (size_t)N);
        if (M <= 6 || deq_scratch == nullptr || (scratch_elems > 0 && scratch_elems < need_f32)) {
            for (int m = 0; m < M; m += 6) {
                int mc = (M - m < 6) ? (M - m) : 6;
                k_f32_gemv_vec<__nv_bfloat16><<<(N + 3) / 4, 128, 0, stream>>>(
                    A + (int64_t)m * K, reinterpret_cast<const float*>(W.raw), C + (int64_t)m * N, mc, N, K);
            }
            return;
        }
        float* a_f32 = reinterpret_cast<float*>(deq_scratch);
        float* c_f32 = a_f32 + (int64_t)M * K;
        k_kq_bf16_to_f32<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f32, (int64_t)M * K);
        float alpha = 1.0f, beta = 0.0f;
        cublasSetStream(handle, stream);
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     W.raw, CUDA_R_32F, K, a_f32, CUDA_R_32F, K, &beta,
                     c_f32, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        k_kq_f32_to_bf16<<<((int64_t)M * N + 255) / 256, 256, 0, stream>>>(c_f32, C, (int64_t)M * N);
        return;
    }

    if (M <= 6) {
        const uint8_t* img = A_act_img;
        if (img == nullptr) {
            nc_quant_bf16_to_act_img(A, act_scratch, M, K, stream);
            img = act_scratch;
        }
        switch (W.qtype) {
            case NcQuantType::Q4_K: launch_kquant_gemv_t<NcQuantType::Q4_K, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q6_K: launch_kquant_gemv_t<NcQuantType::Q6_K, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q5_K: launch_kquant_gemv_t<NcQuantType::Q5_K, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q3_K: launch_kquant_gemv_t<NcQuantType::Q3_K, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q8_0: launch_kquant_gemv_t<NcQuantType::Q8_0, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q2_K:    launch_kquant_gemv_t<NcQuantType::Q2_K, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q4_0:    launch_kquant_gemv_t<NcQuantType::Q4_0, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q4_1:    launch_kquant_gemv_t<NcQuantType::Q4_1, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q5_0:    launch_kquant_gemv_t<NcQuantType::Q5_0, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q5_1:    launch_kquant_gemv_t<NcQuantType::Q5_1, __nv_bfloat16>(W.raw, img, C, M, N, K, stream); break;
            default: break;
        }
        return;
    }

    int dev = 0;
    cudaGetDevice(&dev);
    const bool has_bf16_tc = nc_device_has_bf16_tc(dev);
    const bool fp32_pf = nc_use_fp32_prefill(dev);
    const size_t need = has_bf16_tc
        ? (size_t)N * (size_t)K
        : (fp32_pf ? (size_t)2 * ((size_t)N * (size_t)K + (size_t)M * ((size_t)K + (size_t)N))
                   : ((size_t)N * (size_t)K + (size_t)M * ((size_t)K + (size_t)N)));
    if (deq_scratch == nullptr || (scratch_elems > 0 && scratch_elems < need)) {
        std::fprintf(stderr, "[nc] ERROR: nc_kquant_linear scratch undersized (have=%zu need=%zu ptr=%p)\n",
                     scratch_elems, need, (const void*)deq_scratch);
        return;
    }
    float alpha = 1.0f, beta = 0.0f;
    cublasSetStream(handle, stream);
    if (has_bf16_tc) {
        nc_dequant_to_bf16(W.qtype, W.raw, deq_scratch, (int64_t)N * K, stream);
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     deq_scratch, CUDA_R_16BF, K, A, CUDA_R_16BF, K, &beta,
                     C, CUDA_R_16BF, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else if (fp32_pf) {
        float* w_f32 = reinterpret_cast<float*>(deq_scratch);
        float* a_f32 = w_f32 + (int64_t)N * K;
        float* c_f32 = a_f32 + (int64_t)M * K;
        nc_dequant_to_f32(W.qtype, W.raw, w_f32, (int64_t)N * K, stream);
        k_kq_bf16_to_f32<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f32, (int64_t)M * K);
        nc_check_cublas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     w_f32, CUDA_R_32F, K, a_f32, CUDA_R_32F, K, &beta,
                     c_f32, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "nc_kquant_linear f32");
        k_kq_f32_to_bf16<<<((int64_t)M * N + 255) / 256, 256, 0, stream>>>(c_f32, C, (int64_t)M * N);
    } else {
        __half* w_f16 = reinterpret_cast<__half*>(deq_scratch);
        __half* a_f16 = w_f16 + (int64_t)N * K;
        __half* c_f16 = a_f16 + (int64_t)M * K;
        nc_dequant_to_f16(W.qtype, W.raw, w_f16, (int64_t)N * K, stream);
        k_kq_bf16_to_f16<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f16, (int64_t)M * K);
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     w_f16, CUDA_R_16F, K, a_f16, CUDA_R_16F, K, &beta,
                     c_f16, CUDA_R_16F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        k_kq_f16_to_bf16<<<((int64_t)M * N + 255) / 256, 256, 0, stream>>>(c_f16, C, (int64_t)M * N);
    }
}

void nc_kquant_linear_f32(cublasHandle_t handle,
                          const __nv_bfloat16* A, const uint8_t* A_act_img,
                          const NcLinearWeight& W, float* C, int M,
                          __nv_bfloat16* deq_scratch, uint8_t* act_scratch,
                          cudaStream_t stream, size_t scratch_elems) {
    const int N = W.N, K = W.K;
    if (W.qtype == NcQuantType::F16) {
        int dev = 0;
        cudaGetDevice(&dev);
        const bool fp32_pf = nc_use_fp32_prefill(dev);
        const size_t need_f16 = fp32_pf
            ? (size_t)2 * ((size_t)N * (size_t)K + (size_t)M * (size_t)K)
            : (size_t)M * (size_t)K;
        if (M <= 6 || deq_scratch == nullptr || (scratch_elems > 0 && scratch_elems < need_f16)) {
            for (int m = 0; m < M; m += 6) {
                int mc = (M - m < 6) ? (M - m) : 6;
                k_f16_gemv_vec<float><<<(N + 3) / 4, 128, 0, stream>>>(
                    A + (int64_t)m * K, reinterpret_cast<const __half*>(W.raw), C + (int64_t)m * N, mc, N, K);
            }
            return;
        }
        float alpha = 1.0f, beta = 0.0f;
        cublasSetStream(handle, stream);
        if (fp32_pf) {
            float* w_f32 = reinterpret_cast<float*>(deq_scratch);
            float* a_f32 = w_f32 + (int64_t)N * K;
            k_kq_f16_to_f32<<<((int64_t)N * K + 255) / 256, 256, 0, stream>>>(reinterpret_cast<const __half*>(W.raw), w_f32, (int64_t)N * K);
            k_kq_bf16_to_f32<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f32, (int64_t)M * K);
            nc_check_cublas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                         w_f32, CUDA_R_32F, K, a_f32, CUDA_R_32F, K, &beta,
                         C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "nc_kquant_linear_f32 f16_to_f32");
            return;
        }
        __half* a_f16 = reinterpret_cast<__half*>(deq_scratch);
        k_kq_bf16_to_f16<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f16, (int64_t)M * K);
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     W.raw, CUDA_R_16F, K, a_f16, CUDA_R_16F, K, &beta,
                     C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
        return;
    }
    if (W.qtype == NcQuantType::F32) {
        const size_t need_f32 = (size_t)2 * (size_t)M * (size_t)K;
        if (M <= 6 || deq_scratch == nullptr || (scratch_elems > 0 && scratch_elems < need_f32)) {
            for (int m = 0; m < M; m += 6) {
                int mc = (M - m < 6) ? (M - m) : 6;
                k_f32_gemv_vec<float><<<(N + 3) / 4, 128, 0, stream>>>(
                    A + (int64_t)m * K, reinterpret_cast<const float*>(W.raw), C + (int64_t)m * N, mc, N, K);
            }
            return;
        }
        float* a_f32 = reinterpret_cast<float*>(deq_scratch);
        k_kq_bf16_to_f32<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f32, (int64_t)M * K);
        float alpha = 1.0f, beta = 0.0f;
        cublasSetStream(handle, stream);
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     W.raw, CUDA_R_32F, K, a_f32, CUDA_R_32F, K, &beta,
                     C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        return;
    }

    if (M <= 6) {
        const uint8_t* img = A_act_img;
        if (img == nullptr) {
            nc_quant_bf16_to_act_img(A, act_scratch, M, K, stream);
            img = act_scratch;
        }
        switch (W.qtype) {
            case NcQuantType::Q4_K: launch_kquant_gemv_t<NcQuantType::Q4_K, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q6_K: launch_kquant_gemv_t<NcQuantType::Q6_K, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q5_K: launch_kquant_gemv_t<NcQuantType::Q5_K, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q3_K: launch_kquant_gemv_t<NcQuantType::Q3_K, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q8_0: launch_kquant_gemv_t<NcQuantType::Q8_0, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q2_K:    launch_kquant_gemv_t<NcQuantType::Q2_K, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q4_0:    launch_kquant_gemv_t<NcQuantType::Q4_0, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q4_1:    launch_kquant_gemv_t<NcQuantType::Q4_1, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q5_0:    launch_kquant_gemv_t<NcQuantType::Q5_0, float>(W.raw, img, C, M, N, K, stream); break;
            case NcQuantType::Q5_1:    launch_kquant_gemv_t<NcQuantType::Q5_1, float>(W.raw, img, C, M, N, K, stream); break;
            default: break;
        }
        return;
    }

    int dev = 0;
    cudaGetDevice(&dev);
    const bool has_bf16_tc = nc_device_has_bf16_tc(dev);
    const bool fp32_pf = nc_use_fp32_prefill(dev);
    const size_t need = has_bf16_tc
        ? (size_t)N * (size_t)K
        : (fp32_pf ? (size_t)2 * ((size_t)N * (size_t)K + (size_t)M * (size_t)K)
                   : ((size_t)N * (size_t)K + (size_t)M * (size_t)K));
    if (deq_scratch == nullptr || (scratch_elems > 0 && scratch_elems < need)) {
        std::fprintf(stderr, "[nc] ERROR: nc_kquant_linear_f32 scratch undersized (have=%zu need=%zu ptr=%p)\n",
                     scratch_elems, need, (const void*)deq_scratch);
        return;
    }
    float alpha = 1.0f, beta = 0.0f;
    cublasSetStream(handle, stream);
    if (has_bf16_tc) {
        nc_dequant_to_bf16(W.qtype, W.raw, deq_scratch, (int64_t)N * K, stream);
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     deq_scratch, CUDA_R_16BF, K, A, CUDA_R_16BF, K, &beta,
                     C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    } else if (fp32_pf) {
        float* w_f32 = reinterpret_cast<float*>(deq_scratch);
        float* a_f32 = w_f32 + (int64_t)N * K;
        nc_dequant_to_f32(W.qtype, W.raw, w_f32, (int64_t)N * K, stream);
        k_kq_bf16_to_f32<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f32, (int64_t)M * K);
        nc_check_cublas(cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     w_f32, CUDA_R_32F, K, a_f32, CUDA_R_32F, K, &beta,
                     C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT), "nc_kquant_linear_f32 f32");
    } else {
        __half* w_f16 = reinterpret_cast<__half*>(deq_scratch);
        __half* a_f16 = w_f16 + (int64_t)N * K;
        nc_dequant_to_f16(W.qtype, W.raw, w_f16, (int64_t)N * K, stream);
        k_kq_bf16_to_f16<<<((int64_t)M * K + 255) / 256, 256, 0, stream>>>(A, a_f16, (int64_t)M * K);
        cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, N, M, K, &alpha,
                     w_f16, CUDA_R_16F, K, a_f16, CUDA_R_16F, K, &beta,
                     C, CUDA_R_32F, N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    }
}

void nc_kquant_experts_gpu_batched(
    NcQuantType w1_qt, NcQuantType w2_qt,
    const __nv_bfloat16* latent_in, int n_tokens,
    const uint8_t* const* d_w1_ptrs,
    const uint8_t* const* d_w2_ptrs,
    const int32_t* d_tok_idx,
    const float* d_weights,
    __nv_bfloat16* inter_scratch,
    uint8_t* latent_act_scratch,
    uint8_t* inter_act_scratch,
    float* latent_accum,
    int n_tasks, int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream,
    const uint8_t* latent_act_pre) {
    if (n_tasks <= 0) return;

    const uint8_t* lat_img = latent_act_pre;
    if (!lat_img) {
        if (latent_in != nullptr) {
            nc_quant_bf16_to_act_img(latent_in, latent_act_scratch, n_tokens, latent_dim, stream);
        }
        lat_img = latent_act_scratch;
    }
    const size_t l_dsz = nc_act_img_dsz(latent_dim);
    const size_t l_cs  = nc_act_img_col_bytes(latent_dim);
    const size_t i_dsz = nc_act_img_dsz(inter_dim);
    const size_t i_cs  = nc_act_img_col_bytes(inter_dim);

    if ((inter_dim & 31) == 0) {
        dim3 g1((inter_dim + 31) / 32, n_tasks);
        switch (w1_qt) {
            case NcQuantType::Q4_K: k_kquant_moe_w1_batched_q8<NcQuantType::Q4_K><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::Q6_K: k_kquant_moe_w1_batched_q8<NcQuantType::Q6_K><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::Q5_K: k_kquant_moe_w1_batched_q8<NcQuantType::Q5_K><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::Q3_K: k_kquant_moe_w1_batched_q8<NcQuantType::Q3_K><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::Q8_0: k_kquant_moe_w1_batched_q8<NcQuantType::Q8_0><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::Q2_K: k_kquant_moe_w1_batched_q8<NcQuantType::Q2_K><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::Q4_0: k_kquant_moe_w1_batched_q8<NcQuantType::Q4_0><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::Q4_1: k_kquant_moe_w1_batched_q8<NcQuantType::Q4_1><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::Q5_0: k_kquant_moe_w1_batched_q8<NcQuantType::Q5_0><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            case NcQuantType::Q5_1: k_kquant_moe_w1_batched_q8<NcQuantType::Q5_1><<<g1, 256, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_act_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
            default: break;
        }
    } else {
        dim3 g1((inter_dim + 7) / 8, n_tasks);
        switch (w1_qt) {
            case NcQuantType::Q4_K: k_kquant_moe_w1_batched<NcQuantType::Q4_K, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::Q6_K: k_kquant_moe_w1_batched<NcQuantType::Q6_K, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::Q5_K: k_kquant_moe_w1_batched<NcQuantType::Q5_K, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::Q3_K: k_kquant_moe_w1_batched<NcQuantType::Q3_K, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::Q8_0: k_kquant_moe_w1_batched<NcQuantType::Q8_0, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::Q2_K: k_kquant_moe_w1_batched<NcQuantType::Q2_K, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::Q4_0: k_kquant_moe_w1_batched<NcQuantType::Q4_0, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::Q4_1: k_kquant_moe_w1_batched<NcQuantType::Q4_1, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::Q5_0: k_kquant_moe_w1_batched<NcQuantType::Q5_0, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            case NcQuantType::Q5_1: k_kquant_moe_w1_batched<NcQuantType::Q5_1, 2><<<g1, 128, 0, stream>>>(lat_img, d_w1_ptrs, d_tok_idx, inter_scratch, n_tasks, latent_dim, inter_dim, l_cs, l_dsz, clamp_scale); break;
            default: break;
        }
        nc_quant_bf16_to_act_img(inter_scratch, inter_act_scratch, n_tasks, inter_dim, stream);
    }

    dim3 g2((latent_dim + 7) / 8, n_tasks);
    switch (w2_qt) {
        case NcQuantType::Q4_K: k_kquant_moe_w2_batched<NcQuantType::Q4_K, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q6_K: k_kquant_moe_w2_batched<NcQuantType::Q6_K, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q5_K: k_kquant_moe_w2_batched<NcQuantType::Q5_K, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q3_K: k_kquant_moe_w2_batched<NcQuantType::Q3_K, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q8_0: k_kquant_moe_w2_batched<NcQuantType::Q8_0, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q2_K:    k_kquant_moe_w2_batched<NcQuantType::Q2_K, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q4_0:    k_kquant_moe_w2_batched<NcQuantType::Q4_0, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q4_1:    k_kquant_moe_w2_batched<NcQuantType::Q4_1, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q5_0:    k_kquant_moe_w2_batched<NcQuantType::Q5_0, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q5_1:    k_kquant_moe_w2_batched<NcQuantType::Q5_1, 2><<<g2, 128, 0, stream>>>(inter_act_scratch, d_w2_ptrs, d_tok_idx, d_weights, latent_accum, n_tasks, latent_dim, inter_dim, i_cs, i_dsz); break;
        default: break;
    }
}

void nc_kquant_experts_gpu_grouped(
    NcQuantType w1_qt, NcQuantType w2_qt,
    const __nv_bfloat16* latent_in, int n_tokens,
    const GpuExpertGroup* d_groups, int n_groups, int total_tasks,
    const int32_t* d_group_tok_ids,
    const float* d_group_weights,
    __nv_bfloat16* inter_scratch,
    uint8_t* latent_act_scratch,
    uint8_t* grouped_latent_scratch,
    uint8_t* inter_act_scratch,
    float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale,
    cudaStream_t stream) {
    if (n_groups <= 0 || total_tasks <= 0) return;

    if (latent_in != nullptr) {
        nc_quant_bf16_to_act_img(latent_in, latent_act_scratch, n_tokens, latent_dim, stream);
    }
    const size_t l_dsz = nc_act_img_dsz(latent_dim);
    const size_t l_cs  = nc_act_img_col_bytes(latent_dim);
    // Direct smem gather in w1_grouped skips k_gather_act_img whenever 8 rows fit in 8 KiB smem (100% of Nano L=768!)
    const bool direct_gather = ((size_t)8 * l_cs <= 8192u) && ((l_cs & 15u) == 0u);
    const uint8_t* w1_lat_img = direct_gather ? latent_act_scratch : grouped_latent_scratch;
    const int32_t* w1_tok_ids = direct_gather ? d_group_tok_ids : nullptr;
    if (!direct_gather) {
        dim3 gg((unsigned)((l_cs / 16 + 127) / 128), (unsigned)total_tasks);
        k_gather_act_img<<<gg, 128, 0, stream>>>(latent_act_scratch, d_group_tok_ids, grouped_latent_scratch, total_tasks, l_cs);
    }

    const size_t i_dsz = nc_act_img_dsz(inter_dim);
    const size_t i_cs  = nc_act_img_col_bytes(inter_dim);
    uint8_t* fused_i_q8 = ((inter_dim & 31) == 0) ? inter_act_scratch : nullptr;

    dim3 g1((inter_dim + 31) / 32, n_groups);
    switch (w1_qt) {
        case NcQuantType::Q4_K: k_kquant_moe_w1_grouped<NcQuantType::Q4_K><<<g1, 256, 0, stream>>>(w1_lat_img, d_groups, w1_tok_ids, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::Q6_K: k_kquant_moe_w1_grouped<NcQuantType::Q6_K><<<g1, 256, 0, stream>>>(w1_lat_img, d_groups, w1_tok_ids, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::Q5_K: k_kquant_moe_w1_grouped<NcQuantType::Q5_K><<<g1, 256, 0, stream>>>(w1_lat_img, d_groups, w1_tok_ids, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::Q3_K: k_kquant_moe_w1_grouped<NcQuantType::Q3_K><<<g1, 256, 0, stream>>>(w1_lat_img, d_groups, w1_tok_ids, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::Q8_0: k_kquant_moe_w1_grouped<NcQuantType::Q8_0><<<g1, 256, 0, stream>>>(w1_lat_img, d_groups, w1_tok_ids, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::Q2_K: k_kquant_moe_w1_grouped<NcQuantType::Q2_K><<<g1, 256, 0, stream>>>(w1_lat_img, d_groups, w1_tok_ids, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::Q4_0: k_kquant_moe_w1_grouped<NcQuantType::Q4_0><<<g1, 256, 0, stream>>>(w1_lat_img, d_groups, w1_tok_ids, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::Q4_1: k_kquant_moe_w1_grouped<NcQuantType::Q4_1><<<g1, 256, 0, stream>>>(w1_lat_img, d_groups, w1_tok_ids, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::Q5_0: k_kquant_moe_w1_grouped<NcQuantType::Q5_0><<<g1, 256, 0, stream>>>(w1_lat_img, d_groups, w1_tok_ids, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        case NcQuantType::Q5_1: k_kquant_moe_w1_grouped<NcQuantType::Q5_1><<<g1, 256, 0, stream>>>(w1_lat_img, d_groups, w1_tok_ids, n_groups, inter_scratch, fused_i_q8, latent_dim, inter_dim, l_cs, l_dsz, i_cs, i_dsz, clamp_scale); break;
        default: break;
    }

    if (!fused_i_q8) {
        nc_quant_bf16_to_act_img(inter_scratch, inter_act_scratch, total_tasks, inter_dim, stream);
    }

    dim3 g2((latent_dim + 7) / 8, n_groups);
    switch (w2_qt) {
        case NcQuantType::Q4_K: k_kquant_moe_w2_grouped<NcQuantType::Q4_K><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q6_K: k_kquant_moe_w2_grouped<NcQuantType::Q6_K><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q5_K: k_kquant_moe_w2_grouped<NcQuantType::Q5_K><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q3_K: k_kquant_moe_w2_grouped<NcQuantType::Q3_K><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q8_0: k_kquant_moe_w2_grouped<NcQuantType::Q8_0><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q2_K:    k_kquant_moe_w2_grouped<NcQuantType::Q2_K><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q4_0:    k_kquant_moe_w2_grouped<NcQuantType::Q4_0><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q4_1:    k_kquant_moe_w2_grouped<NcQuantType::Q4_1><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q5_0:    k_kquant_moe_w2_grouped<NcQuantType::Q5_0><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        case NcQuantType::Q5_1:    k_kquant_moe_w2_grouped<NcQuantType::Q5_1><<<g2, 256, 0, stream>>>(inter_act_scratch, d_groups, n_groups, d_group_tok_ids, d_group_weights, latent_accum, latent_dim, inter_dim, i_cs, i_dsz); break;
        default: break;
    }
}

}  // namespace strata::nemochonk
