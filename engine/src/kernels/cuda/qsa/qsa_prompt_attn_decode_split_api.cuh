// qsa: public decode split API - qsa_decode_attn_split_impl and the qsa_decode_attn_split / _gated_q8 entry points.

#pragma once


// STRATA_QSA_SPLIT_ATTN=1 (the idea of fork Eddoursul fd23d91): the decode attention through the
// prompt path's int8 tensor-core kernel with each query's cells split among up to 20 blocks (one wave), merged with the
// log-sum-exp rescale.  int8 KV on sm_80+ only (false otherwise: the caller keeps qsa_decode_attn_batch).  The
// partials live in the decode scratch (n_q x splits x n_head x (HD + 2) floats, within qsa_decode_attn_scratch_floats).
static bool qsa_decode_attn_split_impl(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                       int64_t cap, const QsaShapes& s, float* scratch, uint64_t scratch_floats, float* attn,
                                       const float* q_full, void* xq_out, int64_t n_q, void* stream) {
#if defined(__HIPCC__)
    (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s; (void) scratch; (void) scratch_floats;
    (void) attn; (void) q_full; (void) xq_out; (void) n_q; (void) stream;
    return false;
#else
    if (n_q <= 0) return true;
    const bool fused_q8 = (q_full != nullptr && xq_out != nullptr);
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !ids || !steps || !pools.page_table ||
        qsa_pools_fp8(pools) || pools.k_q == nullptr || pools.v_q == nullptr || pools.k_scale == nullptr || pools.v_scale == nullptr ||
        pools.k_q4 != nullptr || pools.v_q4 != nullptr)
        return false;
    static std::atomic<int> cc[64]{}, sms[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    int cur_cc = cc[dev].load(std::memory_order_acquire);
    if (cur_cc == 0) {
        cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
        int major = 0, minor = 0, dev_sms = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        cudaDeviceGetAttribute(&dev_sms, cudaDevAttrMultiProcessorCount, dev);
        if (swapped) cudaThreadExchangeStreamCaptureMode(&prev_mode);
        sms[dev].store(dev_sms, std::memory_order_relaxed);
        cur_cc = strata::cc_of(major, minor);
        cc[dev].store(cur_cc, std::memory_order_release);
    }
    if (cur_cc < 80) return false;
    const int dev_sms = sms[dev].load(std::memory_order_relaxed);
    static const int split_mode = [] {
        const char* v = std::getenv("STRATA_QSA_SPLIT_ATTN");
        return v ? std::atoi(v) : 1;
    }();
    static const int64_t max_sp_env = [] {
        const char* v = std::getenv("STRATA_QSA_SPLIT_MAX_SP");
        const int x = v ? std::atoi(v) : 32;
        return (int64_t) std::max(1, std::min(32, x));
    }();
    static std::atomic<int> attr_oz[64]{};
    int bytes = (int) sizeof(Smem2);
    int kernel_kind = 0;   // 0 = Smem2 Ozaki, 1 = Smem3 Ozaki G=8, 2 = Smem3 p2t
    if constexpr (G == 8) {
        static std::atomic<int> attr_oz8[64]{}, attr_p2t[64]{};
        const bool use_p2t = (split_mode >= 2);
        const bool use_oz_g8 = (!use_p2t && split_mode == 1);
        if (use_p2t) {
            int st_p2t = attr_p2t[dev].load(std::memory_order_acquire);
            if (st_p2t == 0) {
                cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
                const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
                cudaFuncAttributes fa{};
                const int b3 = (int) sizeof(Smem3);
                const bool ok = cudaFuncGetAttributes(&fa, decode_attn_i8_split_p2t_kernel) == cudaSuccess &&
                                fa.binaryVersion >= 80 && fa.ptxVersion >= 80 &&
                                cudaFuncSetAttribute(decode_attn_i8_split_p2t_kernel,
                                                     cudaFuncAttributeMaxDynamicSharedMemorySize, b3) == cudaSuccess;
                if (ok) {
                    cudaFuncSetAttribute(decode_attn_i8_split_p2t_kernel,
                                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                }
                cudaGetLastError();
                if (swapped) cudaThreadExchangeStreamCaptureMode(&prev_mode);
                st_p2t = ok ? 1 : -1;
                attr_p2t[dev].store(st_p2t, std::memory_order_release);
            }
            if (st_p2t > 0) {
                kernel_kind = 2;
                bytes = (int) sizeof(Smem3);
            }
        } else if (use_oz_g8) {
            int st_oz8 = attr_oz8[dev].load(std::memory_order_acquire);
            if (st_oz8 == 0) {
                cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
                const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
                cudaFuncAttributes fa{};
                const int b3 = (int) sizeof(Smem3);
                const bool ok = cudaFuncGetAttributes(&fa, decode_attn_i8_split_ozaki_g8_kernel) == cudaSuccess &&
                                fa.binaryVersion >= 80 && fa.ptxVersion >= 80 &&
                                cudaFuncSetAttribute(decode_attn_i8_split_ozaki_g8_kernel,
                                                     cudaFuncAttributeMaxDynamicSharedMemorySize, b3) == cudaSuccess;
                if (ok) {
                    cudaFuncSetAttribute(decode_attn_i8_split_ozaki_g8_kernel,
                                         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
                }
                cudaGetLastError();
                if (swapped) cudaThreadExchangeStreamCaptureMode(&prev_mode);
                st_oz8 = ok ? 1 : -1;
                attr_oz8[dev].store(st_oz8, std::memory_order_release);
            }
            if (st_oz8 > 0) {
                kernel_kind = 1;
                bytes = (int) sizeof(Smem3);
            }
        }
    }
    if (kernel_kind == 0) {
        int st_oz = attr_oz[dev].load(std::memory_order_acquire);
        if (st_oz == 0) {
            cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
            const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
            cudaFuncAttributes fa{};
            const bool ok = cudaFuncGetAttributes(&fa, decode_attn_i8_split_kernel) == cudaSuccess &&
                            fa.binaryVersion >= 80 && fa.ptxVersion >= 80 &&
                            cudaFuncSetAttribute(decode_attn_i8_split_kernel,
                                                 cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) == cudaSuccess;
            cudaGetLastError();
            if (swapped) cudaThreadExchangeStreamCaptureMode(&prev_mode);
            st_oz = ok ? 1 : -1;
            attr_oz[dev].store(st_oz, std::memory_order_release);
        }
        if (st_oz < 0) return false;
    }
    const uint64_t per_sp = (uint64_t) n_q * (uint64_t) s.n_head * (uint64_t) (HD + 2);
    if (per_sp == 0 || scratch_floats < per_sp) return false;
    const int64_t max_sp_scratch = (int64_t) (scratch_floats / per_sp);
    const int64_t chunks_cap = (cap + CH2 - 1) / CH2;
    const int64_t wave_mult = kernel_kind > 0 ? 3 : 2;
    int64_t nsp = (wave_mult * (int64_t) dev_sms + n_q * s.n_head_kv - 1) / (n_q * s.n_head_kv);
    nsp = std::max<int64_t>(1, std::min<int64_t>({nsp, max_sp_env, chunks_cap, max_sp_scratch}));
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    cudaStream_t st = (cudaStream_t) stream;
    if constexpr (G == 8) {
        if (kernel_kind == 2) {
            decode_attn_i8_split_p2t_kernel<<<dim3((unsigned) n_q, (unsigned) s.n_head_kv, (unsigned) nsp), THREADS, bytes, st>>>(
                q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale_log2, scratch, (int) cap);
        } else if (kernel_kind == 1) {
            decode_attn_i8_split_ozaki_g8_kernel<<<dim3((unsigned) n_q, (unsigned) s.n_head_kv, (unsigned) nsp), THREADS, bytes, st>>>(
                q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale_log2, scratch, (int) cap);
        } else {
            decode_attn_i8_split_kernel<<<dim3((unsigned) n_q, (unsigned) s.n_head_kv, (unsigned) nsp), THREADS, bytes, st>>>(
                q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale_log2, scratch, (int) cap);
        }
    } else {
        decode_attn_i8_split_kernel<<<dim3((unsigned) n_q, (unsigned) s.n_head_kv, (unsigned) nsp), THREADS, bytes, st>>>(
            q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale_log2, scratch, (int) cap);
    }
    if (fused_q8) {
        launch_pdl(decode_attn_merge_gated_q8_kernel, dim3((unsigned) n_q, (unsigned) s.n_head), dim3(HD), 0, st,
                   scratch, (int) s.n_head, (int) nsp, q_full, xq_out);
    } else {
        launch_pdl(decode_attn_merge_kernel, dim3((unsigned) n_q, (unsigned) s.n_head), dim3(HD), 0, st,
                   scratch, (int) s.n_head, (int) nsp, attn);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_split: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
#endif
}

bool qsa_decode_attn_split(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* scratch, uint64_t scratch_floats, float* attn, int64_t n_q,
                           void* stream) {
    return qsa_decode_attn_split_impl(q, pools, ids, steps, cap, s, scratch, scratch_floats, attn, nullptr, nullptr, n_q, stream);
}

bool qsa_decode_attn_split_gated_q8(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                    int64_t cap, const QsaShapes& s, float* scratch, uint64_t scratch_floats,
                                    const float* q_full, void* xq_out, int64_t n_q, void* stream) {
    return qsa_decode_attn_split_impl(q, pools, ids, steps, cap, s, scratch, scratch_floats, nullptr, q_full, xq_out, n_q, stream);
}
