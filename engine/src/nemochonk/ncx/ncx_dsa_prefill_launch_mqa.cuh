// ncx: ncx_dsa_prefill_launch_mqa.cuh - launch_mqa_prefill_whole_row

#pragma once

static bool launch_mqa_prefill_whole_row_impl(const __nv_bfloat16* q, const void* k_cache, const void* v_cache,
                                              const int32_t* sparse_idx, int topk, __nv_bfloat16* out,
                                              int pos_start, int T, int n_heads, int sm_ver, int kv_fmt, cudaStream_t st) {
    if (T <= 8 || n_heads != 16) return false;
#if !defined(STRATA_USE_HIP)
    if (sm_ver >= 75) {
        static bool s_carve = false;
        if (!s_carve && sm_ver == 75) {
            s_carve = true;
            cudaFuncSetAttribute(k_mqa_prefill_tc_w4<false, 0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(k_mqa_prefill_tc_w4<true,  0>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(k_mqa_prefill_tc_w4<false, 1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(k_mqa_prefill_tc_w4<true,  1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(k_mqa_prefill_tc_w4<false, 2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(k_mqa_prefill_tc_w4<true,  2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        }
        if (kv_fmt == 0) {
            if (sparse_idx) k_mqa_prefill_tc_w4<true,  0><<<T, 128, 0, st>>>(q, k_cache, v_cache, sparse_idx, topk, out, pos_start, n_heads, T);
            else            k_mqa_prefill_tc_w4<false, 0><<<T, 128, 0, st>>>(q, k_cache, v_cache, nullptr, 0, out, pos_start, n_heads, T);
            return true;
        }
        if (kv_fmt == 1) {
            if (sparse_idx) k_mqa_prefill_tc_w4<true,  1><<<T, 128, 0, st>>>(q, k_cache, v_cache, sparse_idx, topk, out, pos_start, n_heads, T);
            else            k_mqa_prefill_tc_w4<false, 1><<<T, 128, 0, st>>>(q, k_cache, v_cache, nullptr, 0, out, pos_start, n_heads, T);
            return true;
        }
        if (kv_fmt == 2) {
            if (sparse_idx) k_mqa_prefill_tc_w4<true,  2><<<T, 128, 0, st>>>(q, k_cache, v_cache, sparse_idx, topk, out, pos_start, n_heads, T);
            else            k_mqa_prefill_tc_w4<false, 2><<<T, 128, 0, st>>>(q, k_cache, v_cache, nullptr, 0, out, pos_start, n_heads, T);
            return true;
        }
    }
    static const bool v70_env = !std::getenv("NCX_MQA_V70") || std::atoi(std::getenv("NCX_MQA_V70")) != 0;
    if (sm_ver == 70 && kv_fmt == 0 && v70_env) {
        if (sparse_idx != nullptr) {
            k_mqa_prefill_wmma_v70<true><<<T, 128, mqa70::SMEM, st>>>(q, (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache, sparse_idx, topk, out, pos_start);
        } else {
            k_mqa_prefill_wmma_v70<false><<<T, 128, mqa70::SMEM, st>>>(q, (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache, nullptr, 0, out, pos_start);
        }
        return true;
    }
#else
    (void)sm_ver;
    if (kv_fmt != 0) return false;
    static const int dsa_wmma = std::getenv("NCX_DSA_WMMA") ? std::atoi(std::getenv("NCX_DSA_WMMA")) : 1;
    if (dsa_wmma != 0 && dsa_hip_arch_gen() == 12) {
        if (sparse_idx != nullptr) {
            k_mqa_prefill_tc_w4_gfx12<true><<<T, 128, 0, st>>>(q, (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache, sparse_idx, topk, out, pos_start, n_heads, T);
            return true;
        } else {
            k_mqa_prefill_tc_w4_gfx12<false><<<T, 128, 0, st>>>(q, (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache, nullptr, 0, out, pos_start, n_heads, T);
            return true;
        }
    }
    static const bool mqa_wmma = !std::getenv("NCX_MQA_WMMA") || std::atoi(std::getenv("NCX_MQA_WMMA")) != 0;
    if (mqa_wmma && dsa_hip_arch_gen() >= 11) {
        if (sparse_idx != nullptr) {
            k_mqa_prefill_hip_wmma<true><<<T, 128, 0, st>>>(q, (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache, sparse_idx, topk, out, pos_start, n_heads, T);
            return true;
        } else {
            k_mqa_prefill_hip_wmma<false><<<T, 128, 0, st>>>(q, (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache, nullptr, 0, out, pos_start, n_heads, T);
            return true;
        }
    }
#endif
    if (kv_fmt != 0) return false;
    k_mqa_prefill_whole_row_portable<<<T, 512, 0, st>>>(q, (const __nv_bfloat16*)k_cache, (const __nv_bfloat16*)v_cache, sparse_idx, topk, out, pos_start, n_heads);
    return true;
}

}  // namespace dsapp
}  // namespace ncx
