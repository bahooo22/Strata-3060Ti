// sampler: the !__HIPCC__ MTP block with its own anonymous namespace - the draft split/merge-select kernels, the conditional-gate helpers, the MTP cond-pick machinery (constants, STRATA_MTP_COND_PICK_CLUSTER, MtpCondPickScratch, cond_merge_pick/cond_scan_elem/cond_copy_r_and_publish, the cluster kernel), mtp_greedy_select_prob_cond_kernel, mtp_cond_pick_cluster_ok and mtp_cond_gate_kernel (CUDART guard).

#pragma once

#if !defined(__HIPCC__)
namespace {

constexpr int kDraftPartWarps = 8;

// Shared device helper for CUDA 12.4+ conditional graph gating (fused into step-end kernels or fallback gate kernel).
__device__ __forceinline__ bool mtp_cond_eval_and_set(float pj, float* __restrict__ cum_dev,
                                                      const float* __restrict__ m_gate,
                                                      int is_init, unsigned long long handle_bits) {
    if (handle_bits == 0ull || cum_dev == nullptr) return true;
    float min_p, tau;
    if (is_init && m_gate != nullptr) {
        min_p = ((const volatile float*) m_gate)[0];
        tau = ((const volatile float*) m_gate)[1];
        cum_dev[1] = min_p;
        cum_dev[2] = tau;
    } else {
        min_p = cum_dev[1];
        tau = cum_dev[2];
    }
    const float cum = is_init ? pj : (cum_dev[0] * pj);
    cum_dev[0] = cum;
    const bool keep = (tau > 0.0f) ? (cum >= tau) : (min_p <= 0.0f || pj >= min_p);
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    cudaGraphSetConditional(static_cast<cudaGraphConditionalHandle>(handle_bits), keep ? 1u : 0u);
#else
    (void) handle_bits;
#endif
    return keep;
}

// Micro-tuned Stage 1 for STRATA_MTP_FAST_PROB_SAMPLE=1:
// 8 warps (256 threads) with kPerLane in {4, 8, 16} -> block span in {1024, 2048, 4096}, keeping n_blocks <= 64
// while scaling active SMs 4x for 40.5K draft vocabularies (40 CTAs x 4 regs/lane -> STACK==0).
// Erasing the picked winner to -inf inside its owning lane's register array removes prev_v/prev_i comparisons
// while preserving the exact strict total order (larger logit, smaller index on ties; -inf and NaN never picked).
template <int kPerLane>
__global__ void __launch_bounds__(kDraftPartWarps * 32)
spec_draft_split_part_kernel(const float* __restrict__ logits, int n_vocab,
                             const int* __restrict__ sub_to_id, const int* __restrict__ id_to_sub, int id_vocab,
                             const SamplerParams* __restrict__ dp, const int* __restrict__ ring, int cap, int j,
                             int2* __restrict__ cand) {
    constexpr int kWarpSpan = 32 * kPerLane;
    constexpr int kBlockSpan = kDraftPartWarps * kWarpSpan;
    const float ninf = __int_as_float(0xff800000);
    const SamplerParams p = *dp;
    const int k = sampled_k(p.top_k, n_vocab);
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    const int blo = (int) blockIdx.x * kBlockSpan;

    const int h = strata::core::coupled_hist_len(p.penalty_last_n, cap);
    const int* hrow = h > 0 ? ring + strata::core::coupled_hist_start(cap, j, h) : nullptr;
    __shared__ unsigned int bits[kBlockSpan / 32];
    const bool use_bits = hrow != nullptr && h > 0;
    if (use_bits) {
        for (int w = threadIdx.x; w < kBlockSpan / 32; w += blockDim.x) bits[w] = 0u;
        __syncthreads();
        for (int i = threadIdx.x; i < h; i += blockDim.x) {
            const int v = hrow[i];
            if (v < 0 || v >= id_vocab) continue;
            const int s = id_to_sub != nullptr ? id_to_sub[v] : v;
            if (s >= blo && s < n_vocab && s - blo < kBlockSpan)
                atomicOr(&bits[(s - blo) >> 5], 1u << ((s - blo) & 31));
        }
        __syncthreads();
    }

    const int lo = blo + warp * kWarpSpan;
    float s[kPerLane];
#pragma unroll
    for (int r = 0; r < kPerLane; ++r) {
        const int v = lo + 32 * r + lane;
        s[r] = v < n_vocab ? logits[v] : ninf;
    }
    if (use_bits) {
#pragma unroll
        for (int r = 0; r < kPerLane; ++r) {
            const int v = lo + 32 * r + lane, b = v - blo;
            if (v < n_vocab && (bits[b >> 5] & (1u << (b & 31)))) {
                const int tok = sub_to_id != nullptr ? sub_to_id[v] : v;
                s[r] = apply_penalties(s[r], history_count(hrow, h, tok), p);
            }
        }
    }

    __shared__ int2 wl[kDraftPartWarps][kSelMax];
    int i = 0;
    for (; i < k; ++i) {
        float b0 = ninf, b1 = ninf;
        int i0 = n_vocab, i1 = n_vocab;
#pragma unroll
        for (int r = 0; r < kPerLane; r += 2) {
            const int v0 = lo + 32 * r + lane, v1 = v0 + 32;
            const float x0 = s[r], x1 = s[r + 1];
            if (x0 > b0) { b0 = x0; i0 = v0; }
            if (x1 > b1) { b1 = x1; i1 = v1; }
        }
        take_first(b0, i0, b1, i1);
        warp_first(b0, i0);
        if (i0 >= n_vocab) break;
        if (lane == 0) wl[warp][i] = make_int2(i0, __float_as_int(b0));
        const int win_off = i0 - lo;
        if ((win_off & 31) == lane) {
            const int win_r = win_off >> 5;
#pragma unroll
            for (int r = 0; r < kPerLane; ++r) {
                if (r == win_r) s[r] = ninf;
            }
        }
    }
    for (int r = i + lane; r < k; r += 32) wl[warp][r] = make_int2(n_vocab, (int) 0xff800000u);
    __syncthreads();
    if (warp == 0) {
        int2* dst = cand + (size_t) blockIdx.x * k;
        int pos = 0;
        float hv = ninf;
        int hi = n_vocab;
        if (lane < kDraftPartWarps) {
            const int2 c = wl[lane][0];
            hi = c.x;
            hv = __int_as_float(c.y);
        }
        for (int r = 0; r < k; ++r) {
            float bv = hv;
            int bi = hi;
            // 3-step butterfly across lanes 0..7 puts the exact winner in every lane 0..7.
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(kFullMask, bv, off);
                const int oi = __shfl_xor_sync(kFullMask, bi, off);
                take_first(bv, bi, ov, oi);
            }
            if (lane == 0) dst[r] = make_int2(bi, __float_as_int(bv));
            if (bi < n_vocab && lane < kDraftPartWarps && hi == bi) {
                if (++pos < k) {
                    const int2 c = wl[lane][pos];
                    hi = c.x;
                    hv = __int_as_float(c.y);
                } else {
                    hi = n_vocab;
                    hv = ninf;
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256)
spec_draft_merge_select_kernel(const int2* __restrict__ cand, int n_blocks, int nv,
                               const SamplerParams* __restrict__ dp, const int* __restrict__ step_rec,
                               const int* __restrict__ sub_to_id, int* __restrict__ ring, int cap, int j,
                               const float* __restrict__ R_src, int64_t R_stride, const int32_t* __restrict__ row_dev,
                               float* __restrict__ R_dst, int32_t* __restrict__ tok_dst,
                               int* __restrict__ out_id, float* __restrict__ out_prob,
                               int* __restrict__ qrow, int32_t* __restrict__ m_out, float* __restrict__ m_prob,
                               int gate_pick, float tscale,
                               const float* __restrict__ cond_m_gate, float* __restrict__ cond_cum_dev,
                               unsigned long long cond_handle, int cond_is_init) {
    const int tid = (int) threadIdx.x;
    SamplerParams p = *dp;
    p.temperature *= tscale;
    const int k = sampled_k(p.top_k, nv);
    __shared__ int2 lists[kSplitMaxBlocks * kSelMax];
    __shared__ int sel_ids[kSelMax];
    __shared__ float sel_logit[kSelMax];
    __shared__ double ex[kSelMax];
    __shared__ int pick[1];
    __shared__ float prob[1];

    const int n_cand = n_blocks * k;
    for (int e = tid; e < n_cand; e += 256) lists[e] = cand[e];
    __syncthreads();

    if (tid < 32) {
        const int lane = tid;
        warp_merge_lists(lists, n_blocks, k, k, nv, [&](int i, float v, int id) {
            if (lane == 0) { sel_ids[i] = id < nv ? id : 0; sel_logit[i] = v; }
        });
        __syncwarp();
        int n_keep = 1;
        if (p.greedy || sampler_temperature_greedy(p.temperature)) {
            if (lane == 0) { pick[0] = 0; prob[0] = 1.0f; ex[0] = 1.0; }
            __syncwarp();
        } else {
            n_keep = sampled_probs_warp(sel_logit, k, p, ex);
            if (lane == 0) {
                const float u = philox_uniform(p.seed, strata::core::coupled_draft_counter((int64_t) step_rec[0]) |
                                                           strata::core::kSpecCtrDraft);
                double cum = 0.0;
                int pi = n_keep > 0 ? n_keep - 1 : 0;
                for (int i = 0; i < n_keep; ++i) {
                    cum += ex[i];
                    if ((double) u < cum) { pi = i; break; }
                }
                pick[0] = pi;
                prob[0] = n_keep > 0 ? (float) ex[gate_pick ? pi : 0] : 1.0f;
            }
            __syncwarp();
        }
        for (int i = lane; i < strata::core::kSpecQEntries; i += 32) {
            if (i < n_keep) {
                const int s = sel_ids[i];
                qrow[i] = sub_to_id != nullptr ? sub_to_id[s] : s;
                ((float*) qrow)[strata::core::kSpecQEntries + i] = (float) ex[i];
            } else {
                qrow[i] = -1;
                ((float*) qrow)[strata::core::kSpecQEntries + i] = 0.0f;
            }
        }
    } else if (R_src != nullptr && R_dst != nullptr && row_dev != nullptr && R_stride > 0) {
        const int row = *row_dev;
        const float* src_row = R_src + (size_t) row * (size_t) R_stride;
        const int ct = tid - 32;
        const int cnt = 224;
        if ((R_stride & 3) == 0 && (((uintptr_t) src_row | (uintptr_t) R_dst) & 15u) == 0) {
            const int64_t n4 = R_stride >> 2;
            const float4* s4 = reinterpret_cast<const float4*>(src_row);
            float4* d4 = reinterpret_cast<float4*>(R_dst);
            for (int64_t i = ct; i < n4; i += cnt) d4[i] = s4[i];
        } else {
            for (int64_t i = ct; i < R_stride; i += cnt) R_dst[i] = src_row[i];
        }
    }
    __syncthreads();

    if (tid == 0) {
        const int s = sel_ids[pick[0]];
        const int id = sub_to_id != nullptr ? sub_to_id[s] : s;
        const float p0 = prob[0];
        *out_id = id;
        *out_prob = p0;
        if (tok_dst != nullptr) *tok_dst = id;
        ring[cap + j] = id;
        if (m_prob != nullptr) ((volatile float*) m_prob)[j] = p0;
        if (cond_handle != 0ull && cond_cum_dev != nullptr) {
            const bool keep = mtp_cond_eval_and_set(p0, cond_cum_dev, cond_m_gate, cond_is_init, cond_handle);
            if (!keep && m_out != nullptr) ((volatile int32_t*) m_out)[j + 1] = -2;
        }
        __threadfence_system();
        if (m_out != nullptr) ((volatile int32_t*) m_out)[j] = id;
    }
}

// ---- Greedy fused argmax + top-1 prob + optional R copy + optional fused CUDA 12.4+ conditional gate ----
constexpr int kMtpCondPickBlocks = 32;
constexpr int kMtpCondPickThreads = 256;
constexpr int kMtpCondPickCtas = 8;
constexpr int kMtpCondPickClusterThreads = 1024;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define STRATA_MTP_COND_PICK_CLUSTER 1
#else
#define STRATA_MTP_COND_PICK_CLUSTER 0
#endif

struct MtpCondPickScratch {
    unsigned counter;
    unsigned pad[3];
    float v[kMtpCondPickBlocks];
    int idx[kMtpCondPickBlocks];
    float sum[kMtpCondPickBlocks];
};

__device__ __forceinline__ void cond_merge_pick(float& av, int& ai, float& as,
                                                float ov, int oi, float os, int none) {
    if (oi >= none) return;
    if (ai >= none) { av = ov; ai = oi; as = os; return; }
    if (ov > av) {
        as = as * __expf(av - ov) + os;
        av = ov;
        ai = oi;
    } else if (ov == av) {
        if (oi < ai) ai = oi;
        as += os;
    } else {
        as += os * __expf(ov - av);
    }
}

__device__ __forceinline__ void cond_scan_elem(float x, int i, int n_vocab, float& bv, int& bi, float& bs) {
    if (x > bv) {
        bs = (bi < n_vocab ? bs * __expf(bv - x) : 0.0f) + 1.0f;
        bv = x;
        bi = i;
    } else if (bi < n_vocab) {
        if (x == bv) {
            if (i < bi) bi = i;
            bs += 1.0f;
        } else {
            bs += __expf(x - bv);
        }
    }
}

__device__ __forceinline__ void cond_copy_r_and_publish(
    const float* __restrict__ R_src, int64_t R_stride, const int32_t* __restrict__ row_dev,
    float* __restrict__ R_dst, const int32_t* __restrict__ dvocab,
    int32_t* __restrict__ out_ids, float* __restrict__ out_probs,
    int32_t* __restrict__ tok_dst, int32_t* __restrict__ m_out, int j, float* __restrict__ m_prob,
    int32_t raw_tok, float prob,
    const float* __restrict__ cond_m_gate, float* __restrict__ cond_cum_dev,
    unsigned long long cond_handle, int cond_is_init, int t, int nt) {
    if (R_src != nullptr && R_dst != nullptr && row_dev != nullptr && R_stride > 0) {
        const int row = *row_dev;
        const float* src_row = R_src + (size_t) row * (size_t) R_stride;
        if ((R_stride & 3) == 0 && (((uintptr_t) src_row | (uintptr_t) R_dst) & 15u) == 0) {
            const int64_t n4 = R_stride >> 2;
            const float4* s4 = reinterpret_cast<const float4*>(src_row);
            float4* d4 = reinterpret_cast<float4*>(R_dst);
            for (int64_t i = t; i < n4; i += nt) d4[i] = s4[i];
        } else {
            for (int64_t i = t; i < R_stride; i += nt) R_dst[i] = src_row[i];
        }
    }
    __syncthreads();
    if (t == 0) {
        const int32_t tok = (dvocab != nullptr && raw_tok >= 0) ? dvocab[raw_tok] : raw_tok;
        if (out_ids != nullptr) out_ids[0] = tok;
        if (out_probs != nullptr) out_probs[0] = prob;
        if (tok_dst != nullptr) *tok_dst = tok;
        if (m_prob != nullptr) ((volatile float*) m_prob)[j] = prob;
        if (cond_handle != 0ull && cond_cum_dev != nullptr) {
            const bool keep = mtp_cond_eval_and_set(prob, cond_cum_dev, cond_m_gate, cond_is_init, cond_handle);
            if (!keep && m_out != nullptr) ((volatile int32_t*) m_out)[j + 1] = -2;
        }
        __threadfence_system();
        if (m_out != nullptr) ((volatile int32_t*) m_out)[j] = tok;
    }
}

__global__ void __launch_bounds__(kMtpCondPickClusterThreads)
mtp_greedy_select_prob_cond_cluster_kernel(const float* __restrict__ logits, int n_vocab,
                                           const int32_t* __restrict__ dvocab,
                                           const float* __restrict__ R_src, int64_t R_stride,
                                           const int32_t* __restrict__ row_dev, float* __restrict__ R_dst,
                                           int32_t* __restrict__ out_ids, float* __restrict__ out_probs,
                                           int32_t* __restrict__ tok_dst, int32_t* __restrict__ m_out,
                                           int j, float* __restrict__ m_prob,
                                           const float* __restrict__ cond_m_gate, float* __restrict__ cond_cum_dev,
                                           unsigned long long cond_handle, int cond_is_init) {
#if STRATA_MTP_COND_PICK_CLUSTER
    __shared__ float sv[32];
    __shared__ int si[32];
    __shared__ float ss[32];
    __shared__ float cv[kMtpCondPickCtas];
    __shared__ int ci[kMtpCondPickCtas];
    __shared__ float cs_s[kMtpCondPickCtas];
    unsigned rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(rank));
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
    const float ninf = __int_as_float(0xff800000);
    float bv = ninf;
    int bi = n_vocab;
    float bs = 0.0f;
    constexpr int S = kMtpCondPickCtas * kMtpCondPickClusterThreads;
    int v = (int) rank * kMtpCondPickClusterThreads + (int) threadIdx.x;
    for (; v + 3 * S < n_vocab; v += 4 * S) {
        const float x0 = logits[v], x1 = logits[v + S], x2 = logits[v + 2 * S], x3 = logits[v + 3 * S];
        float m4 = x0;
        int i4 = v;
        if (x1 > m4) { m4 = x1; i4 = v + S; }
        if (x2 > m4) { m4 = x2; i4 = v + 2 * S; }
        if (x3 > m4) { m4 = x3; i4 = v + 3 * S; }
        if (m4 > ninf) {
            const float s4 = __expf(x0 - m4) + __expf(x1 - m4) + __expf(x2 - m4) + __expf(x3 - m4);
            cond_merge_pick(bv, bi, bs, m4, i4, s4, n_vocab);
        } else {
            cond_scan_elem(x0, v, n_vocab, bv, bi, bs);
            cond_scan_elem(x1, v + S, n_vocab, bv, bi, bs);
            cond_scan_elem(x2, v + 2 * S, n_vocab, bv, bi, bs);
            cond_scan_elem(x3, v + 3 * S, n_vocab, bv, bi, bs);
        }
    }
    for (; v < n_vocab; v += S) cond_scan_elem(logits[v], v, n_vocab, bv, bi, bs);
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, off);
        const int oi = __shfl_down_sync(0xffffffffu, bi, off);
        const float os = __shfl_down_sync(0xffffffffu, bs, off);
        cond_merge_pick(bv, bi, bs, ov, oi, os, n_vocab);
    }
    const int warp = (int) (threadIdx.x >> 5), lane = (int) (threadIdx.x & 31);
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; ss[warp] = bs; }
    __syncthreads();
    if (warp == 0) {
        bv = sv[lane]; bi = si[lane]; bs = ss[lane];
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            const float os = __shfl_down_sync(0xffffffffu, bs, off);
            cond_merge_pick(bv, bi, bs, ov, oi, os, n_vocab);
        }
    }
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    if (threadIdx.x == 0) {
        uint64_t a;
        asm volatile("mapa.u64 %0, %1, %2;\n" : "=l"(a) : "l"((uint64_t) &cv[rank]), "r"(0u));
        *reinterpret_cast<float*>(a) = bv;
        asm volatile("mapa.u64 %0, %1, %2;\n" : "=l"(a) : "l"((uint64_t) &ci[rank]), "r"(0u));
        *reinterpret_cast<int*>(a) = bi;
        asm volatile("mapa.u64 %0, %1, %2;\n" : "=l"(a) : "l"((uint64_t) &cs_s[rank]), "r"(0u));
        *reinterpret_cast<float*>(a) = bs;
    }
    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
    if (rank != 0) return;
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
    if (warp == 0) {
        bv = lane < kMtpCondPickCtas ? cv[lane] : ninf;
        bi = lane < kMtpCondPickCtas ? ci[lane] : n_vocab;
        bs = lane < kMtpCondPickCtas ? cs_s[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            const float os = __shfl_down_sync(0xffffffffu, bs, off);
            cond_merge_pick(bv, bi, bs, ov, oi, os, n_vocab);
        }
        if (lane == 0) {
            si[0] = bi < n_vocab ? bi : 0;
            ss[0] = (bi < n_vocab && bs > 0.0f) ? (1.0f / bs) : 0.0f;
        }
    }
    __syncthreads();
    cond_copy_r_and_publish(R_src, R_stride, row_dev, R_dst, dvocab, out_ids, out_probs, tok_dst,
                            m_out, j, m_prob, si[0], ss[0], cond_m_gate, cond_cum_dev,
                            cond_handle, cond_is_init, (int) threadIdx.x, kMtpCondPickClusterThreads);
#else
    (void) logits; (void) n_vocab; (void) dvocab; (void) R_src; (void) R_stride; (void) row_dev;
    (void) R_dst; (void) out_ids; (void) out_probs; (void) tok_dst; (void) m_out; (void) j; (void) m_prob;
    (void) cond_m_gate; (void) cond_cum_dev; (void) cond_handle; (void) cond_is_init;
    __trap();
#endif
}

__global__ void mtp_greedy_select_prob_cond_kernel(const float* __restrict__ logits, int n_vocab,
                                                   const int32_t* __restrict__ dvocab,
                                                   const float* __restrict__ R_src, int64_t R_stride,
                                                   const int32_t* __restrict__ row_dev, float* __restrict__ R_dst,
                                                   int32_t* __restrict__ out_ids, float* __restrict__ out_probs,
                                                   int32_t* __restrict__ tok_dst, int32_t* __restrict__ m_out,
                                                   int j, float* __restrict__ m_prob,
                                                   MtpCondPickScratch* __restrict__ sc,
                                                   const float* __restrict__ cond_m_gate, float* __restrict__ cond_cum_dev,
                                                   unsigned long long cond_handle, int cond_is_init) {
    const int b = (int) blockIdx.x;
    const int t = (int) threadIdx.x;
    const int tid = b * kMtpCondPickThreads + t;
    constexpr int kStride = kMtpCondPickBlocks * kMtpCondPickThreads;
    const float ninf = __int_as_float(0xff800000);
    float bv = ninf;
    int bi = n_vocab;
    float bs = 0.0f;
    for (int i = tid; i < n_vocab; i += kStride) cond_scan_elem(logits[i], i, n_vocab, bv, bi, bs);
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, off);
        const int oi = __shfl_down_sync(0xffffffffu, bi, off);
        const float os = __shfl_down_sync(0xffffffffu, bs, off);
        cond_merge_pick(bv, bi, bs, ov, oi, os, n_vocab);
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    __shared__ float ss[8];
    const int warp = t >> 5, lane = t & 31;
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; ss[warp] = bs; }
    __syncthreads();
    if (warp == 0) {
        bv = lane < 8 ? sv[lane] : ninf;
        bi = lane < 8 ? si[lane] : n_vocab;
        bs = lane < 8 ? ss[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            const float os = __shfl_down_sync(0xffffffffu, bs, off);
            cond_merge_pick(bv, bi, bs, ov, oi, os, n_vocab);
        }
    }
    __shared__ bool last;
    if (t == 0) {
        sc->v[b] = bv; sc->idx[b] = bi; sc->sum[b] = bs;
        __threadfence();
        last = atomicAdd(&sc->counter, 1u) == (unsigned) (kMtpCondPickBlocks - 1);
    }
    __syncthreads();
    if (!last) return;
    __threadfence();
    if (warp == 0) {
        bv = ((volatile const float*) sc->v)[lane];
        bi = ((volatile const int*) sc->idx)[lane];
        bs = ((volatile const float*) sc->sum)[lane];
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            const float os = __shfl_down_sync(0xffffffffu, bs, off);
            cond_merge_pick(bv, bi, bs, ov, oi, os, n_vocab);
        }
        if (lane == 0) {
            sc->counter = 0;
            si[0] = bi < n_vocab ? bi : 0;
            ss[0] = (bi < n_vocab && bs > 0.0f) ? (1.0f / bs) : 0.0f;
        }
    }
    __syncthreads();
    cond_copy_r_and_publish(R_src, R_stride, row_dev, R_dst, dvocab, out_ids, out_probs, tok_dst,
                            m_out, j, m_prob, si[0], ss[0], cond_m_gate, cond_cum_dev,
                            cond_handle, cond_is_init, t, kMtpCondPickThreads);
}

bool mtp_cond_pick_cluster_ok(cudaStream_t stream, cudaLaunchConfig_t& cfg, cudaLaunchAttribute (&at)[1]) {
    static std::atomic<int> ok[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = kMtpCondPickCtas;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.gridDim = dim3(kMtpCondPickCtas, 1, 1);
    cfg.blockDim = dim3(kMtpCondPickClusterThreads, 1, 1);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = stream;
    cfg.attrs = at;
    cfg.numAttrs = 1;
    int cur = ok[dev].load(std::memory_order_relaxed);
    if (cur == 0) {
        int major = 0, clusters = 0;
        cudaFuncAttributes fa{};
        const bool runs = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          strata::cc_major_of(major) >= 9 &&
                          cudaFuncGetAttributes(&fa, mtp_greedy_select_prob_cond_cluster_kernel) == cudaSuccess &&
                          fa.ptxVersion >= 90 && fa.binaryVersion >= 90 &&
                          cudaOccupancyMaxActiveClusters(&clusters, mtp_greedy_select_prob_cond_cluster_kernel, &cfg) ==
                              cudaSuccess &&
                          clusters >= 1;
        (void) cudaGetLastError();
        cur = runs ? 1 : 2;
        ok[dev].store(cur, std::memory_order_relaxed);
    }
    return cur == 1;
}

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12040
__global__ void mtp_cond_gate_kernel(const float* __restrict__ probs_dev, float* __restrict__ cum_dev,
                                     const float* __restrict__ m_gate, int32_t* __restrict__ m_out,
                                     int next_j, int is_init, cudaGraphConditionalHandle handle) {
    if (threadIdx.x != 0 || blockIdx.x != 0) return;
    const bool keep = mtp_cond_eval_and_set(probs_dev[0], cum_dev, m_gate, is_init,
                                            static_cast<unsigned long long>(handle));
    if (!keep && m_out != nullptr) {
        __threadfence_system();
        ((volatile int32_t*) m_out)[next_j] = -2;
        __threadfence_system();
    }
}
#endif

}  // namespace
#endif  // !__HIPCC__
