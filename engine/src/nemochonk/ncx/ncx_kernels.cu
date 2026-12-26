// ncx: ncx_kernels.cu
#include "ncx_kernels_decode.cuh"
#include "ncx_kernels_experts.cuh"
#include "ncx_kernels_prep.cuh"
#include "ncx_kernels_gdp_topk.cuh"
__global__ void k_filter_logits(const float* __restrict__ logits, int vocab, const float* __restrict__ d_max_val,
                                float offset, int32_t* __restrict__ d_cnt, LogitCand* __restrict__ d_out, int max_out) {
    const float thr = d_max_val[0] + offset;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int i = tid; i < vocab; i += stride) {
        const float v = logits[i];
        if (isfinite(v) && v >= thr) {
            const int pos = atomicAdd(d_cnt, 1);
            if (pos < max_out) {
                d_out[pos].id = i;
                d_out[pos].val = v;
            }
        }
    }
}

void launch_filter_logits(const float* logits, int vocab, const float* d_max_val, float offset, int32_t* d_cnt,
                          LogitCand* d_out, int max_out, cudaStream_t st,
                          int top_k, uint32_t* d_hist, float* d_cut) {
    if (top_k > 0 && top_k <= max_out && d_hist && d_cut) {
        cudaMemsetAsync(d_hist, 0, 256u * sizeof(uint32_t), st);
        k_logit_hist_topk<<<64, 256, 0, st>>>(logits, vocab, d_max_val, d_hist);
        k_hist_resolve_cut<<<1, 1, 0, st>>>(d_hist, top_k, d_max_val, offset, d_cut);
        k_filter_logits<<<256, 256, 0, st>>>(logits, vocab, d_cut, 0.0f, d_cnt, d_out, max_out);
        return;
    }
    k_filter_logits<<<256, 256, 0, st>>>(logits, vocab, d_max_val, offset, d_cnt, d_out, max_out);
}

// P20: Single-pass multi-row batched logit filter for sampled speculative verify windows (R <= 8 rows).
// Eliminates per-row GPU->CPU syncs while preserving 100% bit-exact candidate sets per row.
__global__ void __launch_bounds__(256) k_row_max_batch_f32(const float* __restrict__ logits, int vocab, float* __restrict__ d_max_vals) {
    const int r = blockIdx.x;
    const float* row = logits + (size_t)r * vocab;
    float mx = -1e30f;
    for (int i = threadIdx.x; i < vocab; i += 256) {
        const float v = row[i];
        if (isfinite(v) && v > mx) mx = v;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    if (lane == 0) sm[warp] = mx;
    __syncthreads();
    if (warp == 0) {
        float v = (lane < 8) ? sm[lane] : -1e30f;
        #pragma unroll
        for (int o = 4; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        if (lane == 0) d_max_vals[r] = v;
    }
}

__global__ void __launch_bounds__(256) k_logit_hist_topk_batch(const float* __restrict__ logits, int vocab,
                                                               const float* __restrict__ d_max_vals, uint32_t* __restrict__ d_hists) {
    __shared__ uint32_t sh[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) sh[i] = 0u;
    __syncthreads();
    const int r = blockIdx.y;
    const float max_l = d_max_vals[r];
    const float* row = logits + (size_t)r * vocab;
    uint32_t* hist = d_hists + (size_t)r * 256u;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int i = tid; i < vocab; i += stride) {
        const float v = row[i];
        if (!isfinite(v)) continue;
        const float d = max_l - v;
        if (d < 32.0f) {
            int b = 255 - (int)(d * 8.0f);
            if (b < 0) b = 0;
            if (b > 255) b = 255;
            atomicAdd(&sh[b], 1u);
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        const uint32_t c = sh[i];
        if (c) atomicAdd(&hist[i], c);
    }
}

__global__ void k_hist_resolve_cut_batch(const uint32_t* __restrict__ d_hists, int top_k,
                                         const float* __restrict__ d_max_vals, float min_off, float* __restrict__ d_cuts) {
    const int r = blockIdx.x;
    const float max_l = d_max_vals[r];
    const uint32_t* hist = d_hists + (size_t)r * 256u;
    uint32_t cum = 0u;
    int chosen_b = 0;
    for (int b = 255; b >= 0; --b) {
        cum += hist[b];
        if ((int)cum >= top_k) { chosen_b = b; break; }
    }
    const float topk_cut = (chosen_b > 0) ? (max_l - (float)(256 - chosen_b) * 0.125f - 1e-4f) : -1e30f;
    const float minp_cut = (min_off > -1e29f) ? (max_l + min_off) : -1e30f;
    d_cuts[r] = fmaxf(topk_cut, minp_cut);
}

__global__ void __launch_bounds__(256) k_filter_logits_batch(const float* __restrict__ logits, int vocab,
                                                             const float* __restrict__ d_thr_base, float offset,
                                                             int32_t* __restrict__ d_cnts, LogitCand* __restrict__ d_out, int max_out_per_row) {
    const int r = blockIdx.y;
    const float thr = d_thr_base[r] + offset;
    const float* row = logits + (size_t)r * vocab;
    LogitCand* out_r = d_out + (size_t)r * max_out_per_row;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int i = tid; i < vocab; i += stride) {
        const float v = row[i];
        if (isfinite(v) && v >= thr) {
            const int pos = atomicAdd(&d_cnts[r], 1);
            if (pos < max_out_per_row) {
                out_r[pos].id = i;
                out_r[pos].val = v;
            }
        }
    }
}

void launch_filter_logits_batch(const float* logits, int n_rows, int vocab, float offset,
                                float* d_max_vals, int32_t* d_cnts, LogitCand* d_out, int max_out_per_row,
                                cudaStream_t st, int top_k, uint32_t* d_hists, float* d_cuts) {
    if (n_rows <= 0) return;
    k_row_max_batch_f32<<<n_rows, 256, 0, st>>>(logits, vocab, d_max_vals);
    cudaMemsetAsync(d_cnts, 0, (size_t)n_rows * sizeof(int32_t), st);
    if (top_k > 0 && top_k <= max_out_per_row && d_hists && d_cuts) {
        cudaMemsetAsync(d_hists, 0, (size_t)n_rows * 256u * sizeof(uint32_t), st);
        k_logit_hist_topk_batch<<<dim3(64, n_rows), 256, 0, st>>>(logits, vocab, d_max_vals, d_hists);
        k_hist_resolve_cut_batch<<<n_rows, 1, 0, st>>>(d_hists, top_k, d_max_vals, offset, d_cuts);
        k_filter_logits_batch<<<dim3(128, n_rows), 256, 0, st>>>(logits, vocab, d_cuts, 0.0f, d_cnts, d_out, max_out_per_row);
        return;
    }
    k_filter_logits_batch<<<dim3(128, n_rows), 256, 0, st>>>(logits, vocab, d_max_vals, offset, d_cnts, d_out, max_out_per_row);
}

// ------------------------------------------------------------------------------------------------
// Native GGUF IQ* / Q4_K / Q8_0 trunk GEMV (M <= 8 rows, K % 256 == 0) + 6-way GDP pack helper
// ------------------------------------------------------------------------------------------------
template <typename OutT>
__global__ void k_gemv_iq(int code, const uint8_t* __restrict__ raw, const __nv_bfloat16* __restrict__ x,
                          int M, int N, int K, int act, float cs, OutT* __restrict__ y) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    if (row >= N) return;
    const int nsb = K >> 8;
    const int sbb = iq_sb_bytes(code);
    const uint8_t* rowp = raw + (size_t)row * (size_t)nsb * (size_t)sbb;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int sbi = 0; sbi < nsb; ++sbi) {
        const uint8_t* sb = rowp + (size_t)sbi * (size_t)sbb;
        const int col0 = sbi * 256 + lane * 8;
        for (int m = 0; m < M; ++m) {
            const __nv_bfloat16* xm = x + (size_t)m * K + col0;
            float xv[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                float v = __bfloat162float(xm[k]);
                if (act) v = act_relu2(v, cs);
                xv[k] = v;
            }
            acc[m] += iq_lane_dot_sb_f32(code, sb, xv, lane);
        }
    }
    for (int m = 0; m < M; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) y[(size_t)m * N + row] = cvt_out<OutT>(v);
    }
}

void launch_gemv_iq_bf16(int code, const uint8_t* raw, const __nv_bfloat16* x, int M, int N, int K,
                         bool act, float cs, __nv_bfloat16* y, cudaStream_t st) {
#if defined(STRATA_USE_HIP)
    static const int hip_iq_on = std::getenv("NCX_HIP_IQ") ? std::atoi(std::getenv("NCX_HIP_IQ")) : 1;
    if (hip_iq_on) {
        if (act ? hipiq::launch_gemv_iq_hip<true, __nv_bfloat16>(code, raw, x, M, N, K, cs, y, st)
                : hipiq::launch_gemv_iq_hip<false, __nv_bfloat16>(code, raw, x, M, N, K, cs, y, st)) return;
    }
#else
    static const int iq_fp32 = std::getenv("NCX_IQ_FP32") ? std::atoi(std::getenv("NCX_IQ_FP32")) : 0;
    if (!iq_fp32 && M >= 1 && M <= 8 && K <= 12288 && (K & 255) == 0) {
        iqtrunk::launch_gemv_iq_q8_impl<__nv_bfloat16>(code, raw, x, M, N, K, act, cs, y, st);
        return;
    }
#endif
    k_gemv_iq<__nv_bfloat16><<<(N + 7) / 8, 256, 0, st>>>(code, raw, x, M, N, K, act ? 1 : 0, cs, y);
}

void launch_gemv_iq_f32(int code, const uint8_t* raw, const __nv_bfloat16* x, int M, int N, int K,
                        float* y, cudaStream_t st) {
#if defined(STRATA_USE_HIP)
    static const int hip_iq_on = std::getenv("NCX_HIP_IQ") ? std::atoi(std::getenv("NCX_HIP_IQ")) : 1;
    if (hip_iq_on && hipiq::launch_gemv_iq_hip<false, float>(code, raw, x, M, N, K, 0.0f, y, st)) return;
#else
    static const int iq_fp32 = std::getenv("NCX_IQ_FP32") ? std::atoi(std::getenv("NCX_IQ_FP32")) : 0;
    if (!iq_fp32 && M >= 1 && M <= 8 && K <= 12288 && (K & 255) == 0) {
        iqtrunk::launch_gemv_iq_q8_impl<float>(code, raw, x, M, N, K, false, 0.0f, y, st);
        return;
    }
#endif
    k_gemv_iq<float><<<(N + 7) / 8, 256, 0, st>>>(code, raw, x, M, N, K, 0, 0.0f, y);
}

void launch_gdp_in_iq6(const int codes[4], const uint8_t* const raws[4], const int ns[4],
                       const __nv_bfloat16* w_decay, int n_decay, const __nv_bfloat16* w_beta, int n_beta,
                       const __nv_bfloat16* x, int M, int K, __nv_bfloat16* dst, cudaStream_t st) {
#if defined(STRATA_USE_HIP)
    hipiq::launch_gdp_in_iq6_hip(codes, raws, ns, w_decay, n_decay, w_beta, n_beta, x, M, K, dst, st);
#else
    iqtrunk::launch_gdp_in_iq6_impl(codes, raws, ns, w_decay, n_decay, w_beta, n_beta, x, M, K, dst, st);
#endif
}

#if defined(STRATA_USE_HIP)
void hip_iq_init_act_buf() {
    hipiq::init_act_buf();
}
void hip_iq_dump_w2_zstat() {
    if (!hipiq::g_act_buf.w2_zstat) return;
    uint64_t h[2] = {0, 0};
    cudaDeviceSynchronize();
    cudaMemcpy(h, hipiq::g_act_buf.w2_zstat, sizeof(h), cudaMemcpyDeviceToHost);
    if (h[1] > 0) {
        std::fprintf(stderr, "[p24] W2 activation zero-fraction: %llu / %llu = %.2f%%\n",
                     (unsigned long long)h[0], (unsigned long long)h[1], 100.0 * (double)h[0] / (double)h[1]);
    }
}
#endif

__global__ void k_pack_6_bf16(const __nv_bfloat16* a0, int n0, const __nv_bfloat16* a1, int n1,
                              const __nv_bfloat16* a2, int n2, const __nv_bfloat16* a3, int n3,
                              const __nv_bfloat16* a4, int n4, const __nv_bfloat16* a5, int n5,
                              __nv_bfloat16* dst, int T) {
    const int tot = n0 + n1 + n2 + n3 + n4 + n5;
    const int t = blockIdx.y;
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= T || c >= tot) return;
    __nv_bfloat16 v;
    if (c < n0) v = a0[(size_t)t * n0 + c];
    else if (c < n0 + n1) v = a1[(size_t)t * n1 + (c - n0)];
    else if (c < n0 + n1 + n2) v = a2[(size_t)t * n2 + (c - n0 - n1)];
    else if (c < n0 + n1 + n2 + n3) v = a3[(size_t)t * n3 + (c - n0 - n1 - n2)];
    else if (c < n0 + n1 + n2 + n3 + n4) v = a4[(size_t)t * n4 + (c - n0 - n1 - n2 - n3)];
    else v = a5[(size_t)t * n5 + (c - n0 - n1 - n2 - n3 - n4)];
    dst[(size_t)t * tot + c] = v;
}

void launch_pack_6_bf16(const __nv_bfloat16* a0, int n0, const __nv_bfloat16* a1, int n1,
                        const __nv_bfloat16* a2, int n2, const __nv_bfloat16* a3, int n3,
                        const __nv_bfloat16* a4, int n4, const __nv_bfloat16* a5, int n5,
                        __nv_bfloat16* dst, int T, cudaStream_t st) {
    const int tot = n0 + n1 + n2 + n3 + n4 + n5;
    k_pack_6_bf16<<<dim3((tot + 255) / 256, T), 256, 0, st>>>(a0, n0, a1, n1, a2, n2, a3, n3, a4, n4, a5, n5, dst, T);
}
}  // namespace ncx
