// dflash2: verify_kernels_q4_mtp_route
// dflash2 verify: qwen4-opt MTP pick and route (own Q4_OPT && !__HIPCC__ guard) - the cluster/greedy MTP kernels, mtp_greedy_select_prob, route_and_plan_256x8 and router_gemv_and_plan_256x8 with their stubs.

#pragma once

#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
namespace {
constexpr int kMtpPickBlocks = 32;
constexpr int kMtpPickThreads = 256;
constexpr int kMtpPickCtas = 8;
constexpr int kMtpPickClusterThreads = 1024;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
#define STRATA_MTP_PICK_CLUSTER 1
#else
#define STRATA_MTP_PICK_CLUSTER 0
#endif

struct MtpPickScratch {
    unsigned counter;
    unsigned pad[3];
    float v[kMtpPickBlocks];
    int idx[kMtpPickBlocks];
    float sum[kMtpPickBlocks];
};
static_assert(sizeof(MtpPickScratch) <= sizeof(ArgRow), "MtpPickScratch must fit in argmax_rows_scratch_bytes(1)");

__device__ __forceinline__ void merge_pick(float& av, int& ai, float& as,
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

__device__ __forceinline__ void scan_elem(float x, int i, int n_vocab, float& bv, int& bi, float& bs) {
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

__device__ __forceinline__ void copy_r_and_publish(const float* __restrict__ R_src, int64_t R_stride,
                                                   const int32_t* __restrict__ row_dev, float* __restrict__ R_dst,
                                                   int n_vocab, const int32_t* __restrict__ dvocab,
                                                   int32_t* __restrict__ out_ids, float* __restrict__ out_probs,
                                                   int32_t* __restrict__ tok_dst, int32_t* __restrict__ m_out,
                                                   int j, float* __restrict__ m_prob,
                                                   int32_t raw_tok, float prob, int t, int nt) {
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
        __threadfence_system();
        if (m_out != nullptr) ((volatile int32_t*) m_out)[j] = tok;
    }
}

__global__ void __launch_bounds__(kMtpPickClusterThreads)
mtp_greedy_select_prob_cluster_kernel(const float* __restrict__ logits, int n_vocab,
                                      const int32_t* __restrict__ dvocab,
                                      const float* __restrict__ R_src, int64_t R_stride,
                                      const int32_t* __restrict__ row_dev, float* __restrict__ R_dst,
                                      int32_t* __restrict__ out_ids, float* __restrict__ out_probs,
                                      int32_t* __restrict__ tok_dst, int32_t* __restrict__ m_out,
                                      int j, float* __restrict__ m_prob) {
#if STRATA_MTP_PICK_CLUSTER
    __shared__ float sv[32];
    __shared__ int si[32];
    __shared__ float ss[32];
    __shared__ float cv[kMtpPickCtas];
    __shared__ int ci[kMtpPickCtas];
    __shared__ float cs_s[kMtpPickCtas];
    unsigned rank;
    asm volatile("mov.u32 %0, %%cluster_ctarank;\n" : "=r"(rank));
    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
    float bv = __int_as_float(0xff800000);
    int bi = n_vocab;
    float bs = 0.0f;
    constexpr int S = kMtpPickCtas * kMtpPickClusterThreads;
    int v = (int) rank * kMtpPickClusterThreads + (int) threadIdx.x;
    const float ninf = __int_as_float(0xff800000);
    for (; v + 3 * S < n_vocab; v += 4 * S) {
        const float x0 = logits[v], x1 = logits[v + S], x2 = logits[v + 2 * S], x3 = logits[v + 3 * S];
        float m4 = x0;
        int i4 = v;
        if (x1 > m4) { m4 = x1; i4 = v + S; }
        if (x2 > m4) { m4 = x2; i4 = v + 2 * S; }
        if (x3 > m4) { m4 = x3; i4 = v + 3 * S; }
        if (m4 > ninf) {
            const float s4 = __expf(x0 - m4) + __expf(x1 - m4) + __expf(x2 - m4) + __expf(x3 - m4);
            merge_pick(bv, bi, bs, m4, i4, s4, n_vocab);
        } else {
            scan_elem(x0, v, n_vocab, bv, bi, bs);
            scan_elem(x1, v + S, n_vocab, bv, bi, bs);
            scan_elem(x2, v + 2 * S, n_vocab, bv, bi, bs);
            scan_elem(x3, v + 3 * S, n_vocab, bv, bi, bs);
        }
    }
    for (; v < n_vocab; v += S) scan_elem(logits[v], v, n_vocab, bv, bi, bs);
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, off);
        const int oi = __shfl_down_sync(0xffffffffu, bi, off);
        const float os = __shfl_down_sync(0xffffffffu, bs, off);
        merge_pick(bv, bi, bs, ov, oi, os, n_vocab);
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
            merge_pick(bv, bi, bs, ov, oi, os, n_vocab);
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
        bv = lane < kMtpPickCtas ? cv[lane] : ninf;
        bi = lane < kMtpPickCtas ? ci[lane] : n_vocab;
        bs = lane < kMtpPickCtas ? cs_s[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            const float os = __shfl_down_sync(0xffffffffu, bs, off);
            merge_pick(bv, bi, bs, ov, oi, os, n_vocab);
        }
        if (lane == 0) {
            si[0] = bi < n_vocab ? bi : 0;
            ss[0] = (bi < n_vocab && bs > 0.0f) ? (1.0f / bs) : 0.0f;
        }
    }
    __syncthreads();
    copy_r_and_publish(R_src, R_stride, row_dev, R_dst, n_vocab, dvocab, out_ids, out_probs, tok_dst,
                       m_out, j, m_prob, si[0], ss[0], (int) threadIdx.x, kMtpPickClusterThreads);
#else
    (void) logits; (void) n_vocab; (void) dvocab; (void) R_src; (void) R_stride; (void) row_dev;
    (void) R_dst; (void) out_ids; (void) out_probs; (void) tok_dst; (void) m_out; (void) j; (void) m_prob;
    __trap();
#endif
}

__global__ void mtp_greedy_select_prob_kernel(const float* __restrict__ logits, int n_vocab,
                                              const int32_t* __restrict__ dvocab,
                                              const float* __restrict__ R_src, int64_t R_stride,
                                              const int32_t* __restrict__ row_dev,
                                              float* __restrict__ R_dst,
                                              int32_t* __restrict__ out_ids, float* __restrict__ out_probs,
                                              int32_t* __restrict__ tok_dst, int32_t* __restrict__ m_out,
                                              int j, float* __restrict__ m_prob,
                                              MtpPickScratch* __restrict__ sc) {
    const int b = (int) blockIdx.x;
    const int t = (int) threadIdx.x;
    const int tid = b * kMtpPickThreads + t;
    constexpr int kStride = kMtpPickBlocks * kMtpPickThreads;
    float bv = __int_as_float(0xff800000);
    int bi = n_vocab;
    float bs = 0.0f;
    for (int i = tid; i < n_vocab; i += kStride) scan_elem(logits[i], i, n_vocab, bv, bi, bs);
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_down_sync(0xffffffffu, bv, off);
        const int oi = __shfl_down_sync(0xffffffffu, bi, off);
        const float os = __shfl_down_sync(0xffffffffu, bs, off);
        merge_pick(bv, bi, bs, ov, oi, os, n_vocab);
    }
    __shared__ float sv[8];
    __shared__ int si[8];
    __shared__ float ss[8];
    const int warp = t >> 5, lane = t & 31;
    if (lane == 0) { sv[warp] = bv; si[warp] = bi; ss[warp] = bs; }
    __syncthreads();
    if (warp == 0) {
        bv = lane < 8 ? sv[lane] : __int_as_float(0xff800000);
        bi = lane < 8 ? si[lane] : n_vocab;
        bs = lane < 8 ? ss[lane] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(0xffffffffu, bv, off);
            const int oi = __shfl_down_sync(0xffffffffu, bi, off);
            const float os = __shfl_down_sync(0xffffffffu, bs, off);
            merge_pick(bv, bi, bs, ov, oi, os, n_vocab);
        }
    }
    __shared__ bool last;
    if (t == 0) {
        sc->v[b] = bv; sc->idx[b] = bi; sc->sum[b] = bs;
        __threadfence();
        last = atomicAdd(&sc->counter, 1u) == (unsigned) (kMtpPickBlocks - 1);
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
            merge_pick(bv, bi, bs, ov, oi, os, n_vocab);
        }
        if (lane == 0) {
            sc->counter = 0;
            si[0] = bi < n_vocab ? bi : 0;
            ss[0] = (bi < n_vocab && bs > 0.0f) ? (1.0f / bs) : 0.0f;
        }
    }
    __syncthreads();
    copy_r_and_publish(R_src, R_stride, row_dev, R_dst, n_vocab, dvocab, out_ids, out_probs, tok_dst,
                       m_out, j, m_prob, si[0], ss[0], t, kMtpPickThreads);
}

bool mtp_pick_cluster_ok(cudaStream_t stream, cudaLaunchConfig_t& cfg, cudaLaunchAttribute (&at)[1]) {
    static std::atomic<int> ok[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = kMtpPickCtas;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    cfg.gridDim = dim3(kMtpPickCtas, 1, 1);
    cfg.blockDim = dim3(kMtpPickClusterThreads, 1, 1);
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
                          cudaFuncGetAttributes(&fa, mtp_greedy_select_prob_cluster_kernel) == cudaSuccess &&
                          fa.ptxVersion >= 90 && fa.binaryVersion >= 90 &&
                          cudaOccupancyMaxActiveClusters(&clusters, mtp_greedy_select_prob_cluster_kernel, &cfg) ==
                              cudaSuccess &&
                          clusters >= 1;
        cudaGetLastError();
        cur = runs ? 1 : 2;
        ok[dev].store(cur, std::memory_order_relaxed);
    }
    return cur == 1;
}
}  // namespace

void mtp_greedy_select_prob(const float* logits, int n_vocab, const int32_t* dvocab,
                            const float* R_src, int64_t R_stride, const int32_t* row_dev,
                            float* R_dst, int32_t* out_ids, float* out_probs,
                            int32_t* tok_dst, int32_t* m_out, int j, float* m_prob,
                            void* scratch, void* stream) {
    if (n_vocab <= 0 || logits == nullptr || scratch == nullptr) return;
    cudaStream_t s = (cudaStream_t) stream;
    cudaLaunchConfig_t cfg{};
    cudaLaunchAttribute at[1];
    if (mtp_pick_cluster_ok(s, cfg, at)) {
        const cudaError_t e = cudaLaunchKernelEx(
            &cfg, mtp_greedy_select_prob_cluster_kernel, logits, n_vocab, dvocab, R_src, R_stride, row_dev,
            R_dst, out_ids, out_probs, tok_dst, m_out, j, m_prob);
        if (e != cudaSuccess) {
            std::fprintf(stderr, "mtp_greedy_select_prob cluster launch: %s\n", cudaGetErrorString(e));
            std::exit(1);
        }
        return;
    }
    mtp_greedy_select_prob_kernel<<<kMtpPickBlocks, kMtpPickThreads, 0, s>>>(
        logits, n_vocab, dvocab, R_src, R_stride, row_dev, R_dst, out_ids, out_probs,
        tok_dst, m_out, j, m_prob, (MtpPickScratch*) scratch);
    check("mtp_greedy_select_prob");
}

bool route_and_plan_256x8_supported() {
    if (!strata::core::q4_opt_enabled()) return false;
    int dev = 0, major = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
    return major >= 7;   // __match_any_sync: Volta and newer (Pascal and HIP keep the two-launch path)
}
// #8211 launches the fused router/plan kernels with the PDL attribute; a card outside the #8211 table (strata/core/nv8211.hpp: STRATA_NV8211=0, the
// architecture's off switch, an unmeasured sm_120 SKU) keeps the released plain launch (REVIEW-NV M4)
template <class Kern, class... Args>
static void launch_router_plan(Kern kernel, dim3 grid, dim3 block, cudaStream_t st, Args... args) {
    if (strata::nv8211_current()) launch_pdl(kernel, grid, block, 0, st, args...);
    else kernel<<<grid, block, 0, st>>>(args...);
}
void route_and_plan_256x8(const float* logits, int32_t* ids, float* weights, int n_tok,
                          const int32_t* res_layer, const uint8_t* cache_base,
                          const unsigned long long* slot_off, long long blob, int32_t* plan,
                          long long capx, void* stream, uint32_t* plan_err) {
    cudaStream_t st = (cudaStream_t) stream;
    const bool fast_math = strata::core::ar_router_exact_fused();
    auto dispatch_n = [&](auto fm_tag) {
        (void) fm_tag;
        constexpr bool FM = decltype(fm_tag)::value;
        if (n_tok == 1) {
            launch_router_plan(route_and_plan_256x8_t1_kernel<FM>, dim3(1), dim3(32), st,
                       logits, ids, weights, res_layer, cache_base, slot_off, blob, plan, capx, (volatile uint32_t*) plan_err);
        } else if (n_tok <= 4) {
            launch_router_plan(route_and_plan_256x8_m4_kernel<FM>, dim3(1), dim3(32, n_tok), st,
                       logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, (volatile uint32_t*) plan_err);
        } else if (n_tok <= 8) {
            launch_router_plan(route_and_plan_256x8_m8_kernel<FM>, dim3(1), dim3(32, n_tok), st,
                       logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, (volatile uint32_t*) plan_err);
#if STRATA_VERIFY_MAX_T >= 16
#if STRATA_VERIFY_MAX_T > 64
        } else if (n_tok > 64) {
            launch_router_plan(route_and_plan_256x8_w128_kernel<FM>, dim3(1), dim3(32, 16), st,
                       logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, (volatile uint32_t*) plan_err);
#endif
        } else {
            launch_router_plan(route_and_plan_256x8_w64_kernel<FM>, dim3(1), dim3(32, 16), st,
                       logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, (volatile uint32_t*) plan_err);
#endif
        }
    };
    if (fast_math) dispatch_n(std::true_type{});
    else dispatch_n(std::false_type{});
    check("route_and_plan_256x8");
}

static bool router_gemv_and_plan_256x8_arch_ok() {
    if (!strata::core::q4_opt_enabled()) return false;
    static std::atomic<int> per_dev[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int cur = per_dev[dev].load(std::memory_order_acquire);
    if (cur == 0) {
        cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
        int major = 0;
        cudaFuncAttributes fa{};
        const bool ok =
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            strata::cc_major_of(major) >= 7 &&
            cudaFuncGetAttributes(&fa, router_gemv_and_plan_256x8_kernel<1, 4, true>) == cudaSuccess &&
            fa.ptxVersion >= 70 && fa.binaryVersion >= 70;
        if (!ok) (void) cudaGetLastError();
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&prev_mode);
        cur = ok ? 1 : -1;
        per_dev[dev].store(cur, std::memory_order_release);
    }
    return cur > 0;
}

bool router_gemv_and_plan_256x8_enabled() {
    const char* v = std::getenv("STRATA_ROUTER_FUSED");
    if (v == nullptr || v[0] == '\0' || std::atoi(v) == 0) return false;
    return router_gemv_and_plan_256x8_arch_ok();
}

bool router_gemv_and_plan_256x8(const float* x, int64_t ldx, const uint16_t* w, float* logits, int64_t ldy,
                                const uint16_t* w_aux, float* y_aux, int64_t ldy_aux,
                                int32_t* ids, float* weights, int n_tok, bool do_plan,
                                const int32_t* res_layer, const uint8_t* cache_base,
                                const unsigned long long* slot_off, long long blob, int32_t* plan,
                                long long capx, uint32_t* plan_err, uint32_t* ctr, void* stream) {
    if (!router_gemv_and_plan_256x8_enabled()) return false;
    if (!(n_tok == 1 || (n_tok >= 5 && n_tok <= 8))) return false;
    if (!x || !w || !logits || !ids || !weights || !ctr || !stream) return false;
    if (n_tok > 1 && ldy < 256) return false;
    if ((ldx & 1) != 0 || (reinterpret_cast<uintptr_t>(x) & 7u) != 0 || (reinterpret_cast<uintptr_t>(w) & 3u) != 0) return false;
    if (w_aux != nullptr && (y_aux == nullptr || (reinterpret_cast<uintptr_t>(w_aux) & 3u) != 0)) return false;
    if (do_plan && (!res_layer || !plan || capx < (long long) n_tok * 8)) return false;

    // qwen4dynk: the device-side dynamic top-k of the plan (off unless STRATA_QWEN4_DYN_K=1: keep = 0).
    int dynk_keep = 0;
    float dynk_theta = 0.75f;
    if (do_plan) {
        const qwen4dynk::Cfg dk = qwen4dynk::cfg();
        dynk_keep = dk.on ? dk.keep : 0;
        dynk_theta = dk.theta;
    }
    // qwen4vbudget: the verify-window expert budget (off unless STRATA_QWEN4_VBUDGET=1: budget = 0).
    int vb_budget = 0;
    if (do_plan) {
        const qwen4vbudget::Cfg vb = qwen4vbudget::cfg();
        vb_budget = vb.on ? vb.budget : 0;
    }

    cudaStream_t st = (cudaStream_t) stream;
    const dim3 grid(w_aux != nullptr ? 65u : 64u);
    const dim3 block(256u);
    auto dispatch_t = [&](auto plan_tag, auto fm_tag) {
        (void) plan_tag;
        (void) fm_tag;
        constexpr bool P = decltype(plan_tag)::value;
        constexpr bool FM = decltype(fm_tag)::value;
        switch (n_tok) {
            case 1: launch_pdl(router_gemv_and_plan_256x8_kernel<1, 4, P, FM>, grid, block, 0, st,
                               x, ldx, w, logits, ldy, w_aux, y_aux, ldy_aux, ids, weights,
                               res_layer, cache_base, slot_off, blob, plan, capx, (volatile uint32_t*) plan_err, ctr, dynk_keep, dynk_theta, vb_budget); break;
            case 5: launch_pdl(router_gemv_and_plan_256x8_kernel<5, 4, P, FM>, grid, block, 0, st,
                               x, ldx, w, logits, ldy, w_aux, y_aux, ldy_aux, ids, weights,
                               res_layer, cache_base, slot_off, blob, plan, capx, (volatile uint32_t*) plan_err, ctr, dynk_keep, dynk_theta, vb_budget); break;
            case 6: launch_pdl(router_gemv_and_plan_256x8_kernel<6, 4, P, FM>, grid, block, 0, st,
                               x, ldx, w, logits, ldy, w_aux, y_aux, ldy_aux, ids, weights,
                               res_layer, cache_base, slot_off, blob, plan, capx, (volatile uint32_t*) plan_err, ctr, dynk_keep, dynk_theta, vb_budget); break;
            case 7: launch_pdl(router_gemv_and_plan_256x8_kernel<7, 4, P, FM>, grid, block, 0, st,
                               x, ldx, w, logits, ldy, w_aux, y_aux, ldy_aux, ids, weights,
                               res_layer, cache_base, slot_off, blob, plan, capx, (volatile uint32_t*) plan_err, ctr, dynk_keep, dynk_theta, vb_budget); break;
            default: launch_pdl(router_gemv_and_plan_256x8_kernel<8, 4, P, FM>, grid, block, 0, st,
                                x, ldx, w, logits, ldy, w_aux, y_aux, ldy_aux, ids, weights,
                                res_layer, cache_base, slot_off, blob, plan, capx, (volatile uint32_t*) plan_err, ctr, dynk_keep, dynk_theta, vb_budget); break;
        }
    };
    if (do_plan) {
        if (strata::core::ar_router_use_fast_math(true, strata::core::ar_router_exact_mode())) {
            dispatch_t(std::true_type{}, std::true_type{});
        } else {
            dispatch_t(std::true_type{}, std::false_type{});
        }
    } else {
        dispatch_t(std::false_type{}, std::true_type{});
    }
    check("router_gemv_and_plan_256x8");
    return true;
}
#elif defined(STRATA_Q4_OPT)   // HIP: fused route_and_plan_256x8 on the R9700 (t1 + w64 LPT / vsort) and on the other wave32 cards
                                // q4_opt_enabled() switches on (t1 / m4 / m8 / w64, as on CUDA); the router_gemv kernels are CUDA-only
void mtp_greedy_select_prob(const float*, int, const int32_t*, const float*, int64_t, const int32_t*,
                            float*, int32_t*, float*, int32_t*, int32_t*, int, float*, void*, void*) {}
bool route_and_plan_256x8_supported() {
#if !defined(STRATA_HIP_GFX906) && (STRATA_VERIFY_MAX_T >= 16)
    if (strata::core::r9700_q4_active()) return strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_ROUTE_PLAN", true);
#endif
#if !defined(STRATA_HIP_GFX906)
    return hip_wave32_route_plan();
#else
    return false;
#endif
}
void route_and_plan_256x8(const float* logits, int32_t* ids, float* weights, int n_tok,
                          const int32_t* res_layer, const uint8_t* cache_base,
                          const unsigned long long* slot_off, long long blob, int32_t* plan,
                          long long capx, void* stream, uint32_t* plan_err) {
#if !defined(STRATA_HIP_GFX906) && (STRATA_VERIFY_MAX_T >= 16)
  if (strata::core::r9700_q4_active()) {
    cudaStream_t st = (cudaStream_t) stream;
    if (n_tok == 1) {
        route_and_plan_256x8_t1_kernel<false><<<dim3(1), dim3(32), 0, st>>>(
            logits, ids, weights, res_layer, cache_base, slot_off, blob, plan, capx, (volatile uint32_t*) plan_err);
    } else {
        static const int vsort_mode = strata::core::r9700_q4_env_int("STRATA_R9700_Q4_MOE_VSORT", 2);
        if (vsort_mode > 0 && n_tok <= 64) {
            route_and_plan_256x8_vsort_r97_kernel<<<dim3(1), dim3(32, 16), 0, st>>>(
                logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, (volatile uint32_t*) plan_err, vsort_mode);
        } else if (n_tok <= 64) {
            route_and_plan_256x8_w64_kernel<false><<<dim3(1), dim3(32, 16), 0, st>>>(
                logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob, plan, capx, (volatile uint32_t*) plan_err);
        }
    }
    check("route_and_plan_256x8");
    return;
  }
#endif
#if !defined(STRATA_HIP_GFX906)
    cudaStream_t st = (cudaStream_t) stream;
    volatile uint32_t* err = (volatile uint32_t*) plan_err;
    if (n_tok == 1) {
        route_and_plan_256x8_t1_kernel<false><<<1, 32, 0, st>>>(logits, ids, weights, res_layer, cache_base, slot_off, blob, plan, capx, err);
    } else if (n_tok <= 4) {
        route_and_plan_256x8_m4_kernel<false><<<1, dim3(32, n_tok), 0, st>>>(logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob,
                                                                              plan, capx, err);
    } else if (n_tok <= 8) {
        route_and_plan_256x8_m8_kernel<false><<<1, dim3(32, n_tok), 0, st>>>(logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob,
                                                                              plan, capx, err);
#if STRATA_VERIFY_MAX_T >= 16
    } else if (n_tok <= 64) {
        route_and_plan_256x8_w64_kernel<false><<<1, dim3(32, 16), 0, st>>>(logits, ids, weights, n_tok, res_layer, cache_base, slot_off, blob,
                                                                            plan, capx, err);
#endif
    }
    check("route_and_plan_256x8");
#else
    (void)logits; (void)ids; (void)weights; (void)n_tok; (void)res_layer; (void)cache_base;
    (void)slot_off; (void)blob; (void)plan; (void)capx; (void)stream; (void)plan_err;
#endif
}
bool router_gemv_and_plan_256x8_enabled() { return false; }
bool router_gemv_and_plan_256x8(const float*, int64_t, const uint16_t*, float*, int64_t, const uint16_t*, float*, int64_t,
                                int32_t*, float*, int, bool, const int32_t*, const uint8_t*, const unsigned long long*,
                                long long, int32_t*, long long, uint32_t*, uint32_t*, void*) { return false; }
#endif
