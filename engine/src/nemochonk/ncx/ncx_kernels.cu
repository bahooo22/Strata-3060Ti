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

void hip_act_buf_ptrs(int8_t** xq, float** xsc) {
#if defined(STRATA_USE_HIP)
    hipiq::get_act_buf_ptrs(xq, xsc);
#else
    if (xq) *xq = nullptr;
    if (xsc) *xsc = nullptr;
#endif
}

void launch_gemv_iq_bf16(int code, const uint8_t* raw, const __nv_bfloat16* x, int M, int N, int K,
                         bool act, float cs, __nv_bfloat16* y, cudaStream_t st, bool x_prequant) {
#if defined(STRATA_USE_HIP)
    static const int hip_iq_on = std::getenv("NCX_HIP_IQ") ? std::atoi(std::getenv("NCX_HIP_IQ")) : 1;
    if (hip_iq_on) {
        if (act ? hipiq::launch_gemv_iq_hip<true, __nv_bfloat16>(code, raw, x, M, N, K, cs, y, st, 0, 0, x_prequant)
                : hipiq::launch_gemv_iq_hip<false, __nv_bfloat16>(code, raw, x, M, N, K, cs, y, st, 0, 0, x_prequant)) return;
    }
#else
    (void)x_prequant;
    static const int iq_fp32 = std::getenv("NCX_IQ_FP32") ? std::atoi(std::getenv("NCX_IQ_FP32")) : 0;
    if (!iq_fp32 && M >= 1 && M <= 16 && K <= 12288 && (K & 255) == 0) {
        iqtrunk::launch_gemv_iq_q8_impl<__nv_bfloat16>(code, raw, x, M, N, K, act, cs, y, st);
        return;
    }
#endif
    k_gemv_iq<__nv_bfloat16><<<(N + 7) / 8, 256, 0, st>>>(code, raw, x, M, N, K, act ? 1 : 0, cs, y);
}

void launch_gemv_iq_f32(int code, const uint8_t* raw, const __nv_bfloat16* x, int M, int N, int K,
                        float* y, cudaStream_t st, bool act, float cs) {
#if defined(STRATA_USE_HIP)
    static const int hip_iq_on = std::getenv("NCX_HIP_IQ") ? std::atoi(std::getenv("NCX_HIP_IQ")) : 1;
    if (hip_iq_on && (act ? hipiq::launch_gemv_iq_hip<true, float>(code, raw, x, M, N, K, cs, y, st)
                          : hipiq::launch_gemv_iq_hip<false, float>(code, raw, x, M, N, K, 0.0f, y, st))) return;
#else
    static const int iq_fp32 = std::getenv("NCX_IQ_FP32") ? std::atoi(std::getenv("NCX_IQ_FP32")) : 0;
    if (!iq_fp32 && M >= 1 && M <= 16 && K <= 12288 && (K & 255) == 0) {
        iqtrunk::launch_gemv_iq_q8_impl<float>(code, raw, x, M, N, K, act, cs, y, st);
        return;
    }
#endif
    k_gemv_iq<float><<<(N + 7) / 8, 256, 0, st>>>(code, raw, x, M, N, K, act ? 1 : 0, cs, y);
}

void launch_gdp_in_iq6(const int codes[4], const uint8_t* const raws[4], const int ns[4],
                       const __nv_bfloat16* w_decay, int n_decay, const __nv_bfloat16* w_beta, int n_beta,
                       const __nv_bfloat16* x, int M, int K, __nv_bfloat16* dst, cudaStream_t st, bool x_prequant) {
#if defined(STRATA_USE_HIP)
    hipiq::launch_gdp_in_iq6_hip(codes, raws, ns, w_decay, n_decay, w_beta, n_beta, x, M, K, dst, st, x_prequant);
#else
    (void)x_prequant;
    iqtrunk::launch_gdp_in_iq6_impl(codes, raws, ns, w_decay, n_decay, w_beta, n_beta, x, M, K, dst, st);
#endif
}

#if defined(STRATA_USE_HIP)
void hip_iq_init_act_buf() {
    hipiq::init_act_buf();
}
void hip_iq_dump_w2_zstat() {
    auto& ab = hipiq::cur_act_buf();
    if (!ab.w2_zstat) return;
    uint64_t h[2] = {0, 0};
    cudaDeviceSynchronize();
    cudaMemcpy(h, ab.w2_zstat, sizeof(h), cudaMemcpyDeviceToHost);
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

// ============================================================================
// Hot-selected-page VRAM cache/ring for --kv-resident (zero host sync, bit-exact)
// ============================================================================
struct KvHotCacheMeta {
    int32_t cursor;
    uint32_t epoch;
    int32_t n_misses;
    int32_t pad;
    uint64_t total_hits;
    uint64_t total_misses;
};

__global__ void k_kv_hot_init_prefix(int32_t* __restrict__ tok_to_slot, int32_t* __restrict__ slot_tok, int n_prefix) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n_prefix) {
        tok_to_slot[i] = i;
        slot_tok[i] = i;
    }
}

// Rows [p0, p0 + n) are being rewritten (a decode window writes over the drafts the last one rejected): forget their VRAM copies.
__global__ void k_kv_hot_forget(int32_t* __restrict__ tok_to_slot, int32_t* __restrict__ slot_tok, int p0, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int32_t s = tok_to_slot[p0 + i];
    if (s < 0) return;
    slot_tok[s] = -1;
    tok_to_slot[p0 + i] = -1;
}

__global__ void k_kv_hot_plan(const int32_t* __restrict__ topk_in,
                              int32_t* __restrict__ topk_out,
                              int n_indices,
                              int32_t* __restrict__ tok_to_slot,
                              int32_t* __restrict__ slot_tok,
                              uint32_t* __restrict__ slot_epoch,
                              int32_t* __restrict__ miss_tok,
                              int32_t* __restrict__ miss_slot,
                              KvHotCacheMeta* __restrict__ meta,
                              int res_cells, int sink_slots) {
    __shared__ uint32_t s_epoch;
    __shared__ uint32_t s_hits;
    const int tid = threadIdx.x;
    if (tid == 0) {
        const uint32_t ep = meta->epoch + 1u;
        meta->epoch = ep;
        s_epoch = ep;
        s_hits = 0u;
    }
    __syncthreads();
    const uint32_t ep = s_epoch;

    // Pass 1: parallel hit probe + epoch pin so active hits are never evicted during Pass 2.
    uint32_t local_hits = 0u;
    for (int i = tid; i < n_indices; i += blockDim.x) {
        const int32_t tok = topk_in[i];
        if (tok < 0) {
            topk_out[i] = -1;
        } else {
            const int32_t s = tok_to_slot[tok];
            if (s >= 0) {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
                atomicExch(&slot_epoch[s], ep);
#else
                slot_epoch[s] = ep;
#endif
                topk_out[i] = s;
                ++local_hits;
            } else {
                topk_out[i] = -2;
            }
        }
    }
    if (local_hits > 0u) atomicAdd(&s_hits, local_hits);
    __syncthreads();

    // Pass 2: single-thread clock eviction & unique miss allocation (zero races, deduplicates repeated tokens).
    if (tid == 0) {
        const int eff_sink = sink_slots < res_cells ? sink_slots : 0;
        int32_t cur = meta->cursor;
        if (cur < eff_sink || cur >= res_cells) cur = eff_sink;
        const int ring_len = res_cells - eff_sink;
        int32_t n_miss = 0;
        uint32_t hits = s_hits;

        for (int i = 0; i < n_indices; ++i) {
            if (topk_out[i] != -2) continue;
            const int32_t tok = topk_in[i];
            const int32_t existing = tok_to_slot[tok];
            if (existing >= 0) {
                slot_epoch[existing] = ep;
                topk_out[i] = existing;
                ++hits;
                continue;
            }
            int32_t found = -1;
            for (int step = 0; step < ring_len; ++step) {
                if (slot_epoch[cur] != ep) {
                    found = cur;
                    cur = (cur + 1 >= res_cells) ? eff_sink : (cur + 1);
                    break;
                }
                cur = (cur + 1 >= res_cells) ? eff_sink : (cur + 1);
            }
            if (found < 0) {
                // Defensive fallback if caller ever passes > ring_len unique tokens: evict current cursor.
                found = cur;
                cur = (cur + 1 >= res_cells) ? eff_sink : (cur + 1);
            }
            const int32_t old_tok = slot_tok[found];
            if (old_tok >= 0) tok_to_slot[old_tok] = -1;
            slot_tok[found] = tok;
            tok_to_slot[tok] = found;
            slot_epoch[found] = ep;
            miss_tok[n_miss] = tok;
            miss_slot[n_miss] = found;
            topk_out[i] = found;
            ++n_miss;
        }
        meta->cursor = cur;
        meta->n_misses = n_miss;
        meta->total_hits += (uint64_t)hits;
        meta->total_misses += (uint64_t)n_miss;
    }
}

__global__ void k_kv_hot_copy(const void* __restrict__ d_kc_host,
                              const void* __restrict__ d_vc_host,
                              void* __restrict__ d_res_kc,
                              void* __restrict__ d_res_vc,
                              const int32_t* __restrict__ miss_tok,
                              const int32_t* __restrict__ miss_slot,
                              const KvHotCacheMeta* __restrict__ meta,
                              size_t kv_rb) {
    const int n_misses = meta->n_misses;
    if (n_misses <= 0) return;
    const int row_u4 = (int)(kv_rb >> 4);
    const int tid = threadIdx.x;
    const uint8_t* kc_h = static_cast<const uint8_t*>(d_kc_host);
    const uint8_t* vc_h = static_cast<const uint8_t*>(d_vc_host);
    uint8_t* kc_r = static_cast<uint8_t*>(d_res_kc);
    uint8_t* vc_r = static_cast<uint8_t*>(d_res_vc);
    for (int idx = blockIdx.x; idx < n_misses; idx += gridDim.x) {
        const size_t h_off = (size_t)miss_tok[idx] * kv_rb;
        const size_t r_off = (size_t)miss_slot[idx] * kv_rb;
        if (tid < row_u4) {
            reinterpret_cast<uint4*>(kc_r + r_off)[tid] = reinterpret_cast<const uint4*>(kc_h + h_off)[tid];
        } else if (tid >= 64 && (tid - 64) < row_u4) {
            const int j = tid - 64;
            reinterpret_cast<uint4*>(vc_r + r_off)[j] = reinterpret_cast<const uint4*>(vc_h + h_off)[j];
        }
    }
}

void launch_kv_hot_init_prefix(int32_t* d_tok_to_slot, int32_t* d_slot_tok, int n_prefix, cudaStream_t st) {
    if (n_prefix <= 0) return;
    k_kv_hot_init_prefix<<<(n_prefix + 255) / 256, 256, 0, st>>>(d_tok_to_slot, d_slot_tok, n_prefix);
}

void launch_kv_hot_forget(int32_t* d_tok_to_slot, int32_t* d_slot_tok, int p0, int n, cudaStream_t st) {
    if (n <= 0) return;
    k_kv_hot_forget<<<(n + 255) / 256, 256, 0, st>>>(d_tok_to_slot, d_slot_tok, p0, n);
}

void launch_kv_hot_fetch(const int32_t* d_topk_in, int32_t* d_topk_out, int n_indices,
                         const void* d_kc_host, const void* d_vc_host,
                         void* d_res_kc, void* d_res_vc, size_t kv_rb,
                         int32_t* d_tok_to_slot, int32_t* d_slot_tok, uint32_t* d_slot_epoch,
                         int32_t* d_miss_tok, int32_t* d_miss_slot, KvHotCacheMeta* d_meta,
                         int res_cells, int sink_slots, cudaStream_t st) {
    if (n_indices <= 0) return;
    k_kv_hot_plan<<<1, 256, 0, st>>>(d_topk_in, d_topk_out, n_indices,
                                     d_tok_to_slot, d_slot_tok, d_slot_epoch,
                                     d_miss_tok, d_miss_slot, d_meta,
                                     res_cells, sink_slots);
    k_kv_hot_copy<<<128, 128, 0, st>>>(d_kc_host, d_vc_host, d_res_kc, d_res_vc,
                                       d_miss_tok, d_miss_slot, d_meta, kv_rb);
}

__global__ void k_kv_hot_scatter_staged(const void* __restrict__ d_stg_k,
                                        const void* __restrict__ d_stg_v,
                                        void* __restrict__ d_res_kc,
                                        void* __restrict__ d_res_vc,
                                        const int32_t* __restrict__ miss_slot,
                                        int n_rows, size_t kv_rb) {
    const int row_u4 = (int)(kv_rb >> 4);
    const int tid = threadIdx.x;
    const uint8_t* ks = static_cast<const uint8_t*>(d_stg_k);
    const uint8_t* vs = static_cast<const uint8_t*>(d_stg_v);
    uint8_t* kr = static_cast<uint8_t*>(d_res_kc);
    uint8_t* vr = static_cast<uint8_t*>(d_res_vc);
    for (int idx = blockIdx.x; idx < n_rows; idx += gridDim.x) {
        const size_t s_off = (size_t)idx * kv_rb;
        const size_t r_off = (size_t)miss_slot[idx] * kv_rb;
        if (tid < row_u4) {
            reinterpret_cast<uint4*>(kr + r_off)[tid] = reinterpret_cast<const uint4*>(ks + s_off)[tid];
        } else if (tid >= 64 && (tid - 64) < row_u4) {
            const int j = tid - 64;
            reinterpret_cast<uint4*>(vr + r_off)[j] = reinterpret_cast<const uint4*>(vs + s_off)[j];
        }
    }
}

void launch_kv_hot_plan_only(const int32_t* d_topk_in, int32_t* d_topk_out, int n_indices,
                             int32_t* d_tok_to_slot, int32_t* d_slot_tok, uint32_t* d_slot_epoch,
                             int32_t* d_miss_tok, int32_t* d_miss_slot, KvHotCacheMeta* d_meta,
                             int res_cells, int sink_slots, cudaStream_t st) {
    if (n_indices <= 0) return;
    k_kv_hot_plan<<<1, 256, 0, st>>>(d_topk_in, d_topk_out, n_indices,
                                     d_tok_to_slot, d_slot_tok, d_slot_epoch,
                                     d_miss_tok, d_miss_slot, d_meta,
                                     res_cells, sink_slots);
}

void launch_kv_hot_scatter_staged(const void* d_stg_k, const void* d_stg_v,
                                  void* d_res_kc, void* d_res_vc,
                                  const int32_t* d_miss_slot, int n_rows, size_t kv_rb, cudaStream_t st) {
    if (n_rows <= 0) return;
    const int blocks = (n_rows < 128) ? n_rows : 128;
    k_kv_hot_scatter_staged<<<blocks, 128, 0, st>>>(d_stg_k, d_stg_v, d_res_kc, d_res_vc, d_miss_slot, n_rows, kv_rb);
}
}  // namespace ncx
