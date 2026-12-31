// qsa: the Q4-LITE packed-FP16 prompt-attention batch entry outside the anonymous namespace

#pragma once

#if defined(STRATA_Q4_LITE)
bool qsa_prompt_attn_q4_f16_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                  int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream,
                                  const float* q_full, uint16_t* out16, int64_t ld16, bool kv_rot) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    static const bool on = [] {
        const char* e = std::getenv("STRATA_ATTN_PRE75_F16");
        if (e != nullptr && e[0] != '\0') return e[0] != '0';
        return !strata::qwen_defaults_026();
    }();
    if (!on || n_q < 64 || n_q > 65535 || s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || G != 8 || HD != 256)
        return false;
    if (pools.k_q4 == nullptr || pools.v_q4 == nullptr || pools.page_table == nullptr) return false;
    static bool logged_pf_f16 = false;
    if (!logged_pf_f16) {
        logged_pf_f16 = true;
        std::fprintf(stderr, "strata: qsa_attn: packed-FP16 Q4_0 prompt attention active "
                             "(fused_gate=%d kv_rot=%d; STRATA_ATTN_PRE75_F16=0 turns it off)\n",
                     (q_full != nullptr && out16 != nullptr) ? 1 : 0, kv_rot ? 1 : 0);
    }
    const float scale = 1.0f / std::sqrt((float) s.head_dim);
    const dim3 grid((unsigned) n_q, (unsigned) s.n_head_kv);
    if (q_full != nullptr && out16 != nullptr) {
        if (kv_rot)
            qsa_prompt_attn_q4_f16_kernel<true, true><<<grid, THREADS, 0, (cudaStream_t) stream>>>(
                q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, attn, (int) cap, q_full, out16, ld16);
        else
            qsa_prompt_attn_q4_f16_kernel<true, false><<<grid, THREADS, 0, (cudaStream_t) stream>>>(
                q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, attn, (int) cap, q_full, out16, ld16);
    } else {
        qsa_prompt_attn_q4_f16_kernel<false, false><<<grid, THREADS, 0, (cudaStream_t) stream>>>(
            q, pools, ids, steps, (int) s.n_head_kv, (int) s.page_size, scale, attn, (int) cap);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_q4_f16_batch: %s\n", cudaGetErrorString(e));
        return false;
    }
    return true;
#else
    (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s; (void) attn; (void) n_q; (void) stream;
    (void) q_full; (void) out16; (void) ld16; (void) kv_rot;
    return false;
#endif
}
#endif

