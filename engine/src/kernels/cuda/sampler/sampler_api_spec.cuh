// sampler: the public spec_draft_sample_select, mtp_greedy_select_prob_cond, mtp_cond_add_gate_node and mtp_cond_launch_gate (their internal __HIPCC__/CUDART guards).

#pragma once

bool spec_draft_sample_select(const float* logits, int nv, const int32_t* sub_to_id, const int32_t* id_to_sub,
                              int id_vocab, const SamplerParams* params, int32_t* ring, int cap, int j,
                              const int32_t* step_rec, void* scratch, const float* R_src, int64_t R_stride,
                              const int32_t* row_dev, float* R_dst, int32_t* tok_dst, int32_t* out_id,
                              float* out_prob, int32_t* qrows, int32_t* m_out, float* m_prob, int gate_pick,
                              float tscale, void* stream, const MtpCondTail* cond) {
#if !defined(__HIPCC__)
    const cudaStream_t s = (cudaStream_t) stream;
    if (nv <= 0 || coupled_blocks(nv) > kSplitMaxBlocks || scratch == nullptr) return false;
    int n_blocks = 0;
    if (nv <= 65536) {
        n_blocks = (nv + 1023) / 1024;
        spec_draft_split_part_kernel<4><<<dim3((unsigned) n_blocks, 1u), kDraftPartWarps * 32, 0, s>>>(
            logits, nv, sub_to_id, id_to_sub, id_vocab, params, ring, cap, j, (int2*) scratch);
    } else if (nv <= 131072) {
        n_blocks = (nv + 2047) / 2048;
        spec_draft_split_part_kernel<8><<<dim3((unsigned) n_blocks, 1u), kDraftPartWarps * 32, 0, s>>>(
            logits, nv, sub_to_id, id_to_sub, id_vocab, params, ring, cap, j, (int2*) scratch);
    } else {
        n_blocks = (nv + 4095) / 4096;
        spec_draft_split_part_kernel<16><<<dim3((unsigned) n_blocks, 1u), kDraftPartWarps * 32, 0, s>>>(
            logits, nv, sub_to_id, id_to_sub, id_vocab, params, ring, cap, j, (int2*) scratch);
    }
    coupled_check("spec_draft_select split part");
    const float* cond_m_gate = cond != nullptr ? cond->m_gate : nullptr;
    float* cond_cum_dev = cond != nullptr ? cond->cum_dev : nullptr;
    const unsigned long long cond_handle = cond != nullptr ? cond->handle : 0ull;
    const int cond_is_init = cond != nullptr ? cond->is_init : 0;
    spec_draft_merge_select_kernel<<<1, 256, 0, s>>>(
        (const int2*) scratch, n_blocks, nv, params, step_rec, sub_to_id, ring, cap, j,
        R_src, R_stride, row_dev, R_dst, tok_dst, out_id, out_prob,
        qrows + (size_t) j * strata::core::kSpecQStride, m_out, m_prob, gate_pick, tscale,
        cond_m_gate, cond_cum_dev, cond_handle, cond_is_init);
    coupled_check("spec_draft_select merge");
    return true;
#else
    (void) logits; (void) nv; (void) sub_to_id; (void) id_to_sub; (void) id_vocab;
    (void) params; (void) ring; (void) cap; (void) j; (void) step_rec; (void) scratch;
    (void) R_src; (void) R_stride; (void) row_dev; (void) R_dst; (void) tok_dst;
    (void) out_id; (void) out_prob; (void) qrows; (void) m_out; (void) m_prob;
    (void) gate_pick; (void) tscale; (void) stream; (void) cond;
    return false;
#endif
}

bool mtp_greedy_select_prob_cond(const float* logits, int n_vocab, const int32_t* dvocab,
                                 const float* R_src, int64_t R_stride, const int32_t* row_dev,
                                 float* R_dst, int32_t* out_ids, float* out_probs,
                                 int32_t* tok_dst, int32_t* m_out, int j, float* m_prob,
                                 void* scratch, const MtpCondTail* cond, void* stream) {
#if !defined(__HIPCC__)
    if (n_vocab <= 0 || logits == nullptr || scratch == nullptr) return false;
    const cudaStream_t s = (cudaStream_t) stream;
    const float* cond_m_gate = cond != nullptr ? cond->m_gate : nullptr;
    float* cond_cum_dev = cond != nullptr ? cond->cum_dev : nullptr;
    const unsigned long long cond_handle = cond != nullptr ? cond->handle : 0ull;
    const int cond_is_init = cond != nullptr ? cond->is_init : 0;
    cudaLaunchConfig_t cfg{};
    cudaLaunchAttribute at[1];
    if (mtp_cond_pick_cluster_ok(s, cfg, at)) {
        const cudaError_t e = cudaLaunchKernelEx(
            &cfg, mtp_greedy_select_prob_cond_cluster_kernel, logits, n_vocab, dvocab, R_src, R_stride, row_dev,
            R_dst, out_ids, out_probs, tok_dst, m_out, j, m_prob,
            cond_m_gate, cond_cum_dev, cond_handle, cond_is_init);
        if (e != cudaSuccess) {
            std::fprintf(stderr, "mtp_greedy_select_prob_cond cluster launch: %s\n", cudaGetErrorString(e));
            std::exit(1);
        }
        return true;
    }
    mtp_greedy_select_prob_cond_kernel<<<kMtpCondPickBlocks, kMtpCondPickThreads, 0, s>>>(
        logits, n_vocab, dvocab, R_src, R_stride, row_dev, R_dst, out_ids, out_probs,
        tok_dst, m_out, j, m_prob, (MtpCondPickScratch*) scratch,
        cond_m_gate, cond_cum_dev, cond_handle, cond_is_init);
    coupled_check("mtp_greedy_select_prob_cond");
    return true;
#else
    (void) logits; (void) n_vocab; (void) dvocab; (void) R_src; (void) R_stride; (void) row_dev;
    (void) R_dst; (void) out_ids; (void) out_probs; (void) tok_dst; (void) m_out; (void) j; (void) m_prob;
    (void) scratch; (void) cond; (void) stream;
    return false;
#endif
}

int mtp_cond_add_gate_node(void* graph, void* dep_node, void** out_node, const float* probs_dev, float* cum_dev,
                           const float* m_gate, int32_t* m_out, int next_j, int is_init,
                           unsigned long long handle_bits) {
#if !defined(__HIPCC__) && defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    static_assert(sizeof(cudaGraphConditionalHandle) == sizeof(unsigned long long),
                  "cudaGraphConditionalHandle must fit in unsigned long long");
    cudaGraphConditionalHandle handle = static_cast<cudaGraphConditionalHandle>(handle_bits);
    void* args[7] = {
        (void*) &probs_dev,
        (void*) &cum_dev,
        (void*) &m_gate,
        (void*) &m_out,
        (void*) &next_j,
        (void*) &is_init,
        (void*) &handle,
    };
    cudaKernelNodeParams kp{};
    kp.func = (void*) mtp_cond_gate_kernel;
    kp.gridDim = dim3(1, 1, 1);
    kp.blockDim = dim3(1, 1, 1);
    kp.sharedMemBytes = 0;
    kp.kernelParams = args;
    kp.extra = nullptr;
    const cudaGraphNode_t dep = static_cast<cudaGraphNode_t>(dep_node);
    const cudaGraphNode_t* deps = dep != nullptr ? &dep : nullptr;
    const size_t n_deps = dep != nullptr ? 1u : 0u;
    cudaGraphNode_t node = nullptr;
    const cudaError_t e = cudaGraphAddKernelNode(&node, static_cast<cudaGraph_t>(graph), deps, n_deps, &kp);
    if (out_node != nullptr) *out_node = static_cast<void*>(node);
    return (int) e;
#else
    (void) graph; (void) dep_node; (void) out_node; (void) probs_dev; (void) cum_dev;
    (void) m_gate; (void) m_out; (void) next_j; (void) is_init; (void) handle_bits;
    return -1;
#endif
}

void mtp_cond_launch_gate(const float* probs_dev, float* cum_dev, const float* m_gate, int32_t* m_out,
                          int next_j, int is_init, unsigned long long handle_bits, void* stream) {
#if !defined(__HIPCC__) && defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    cudaGraphConditionalHandle handle = static_cast<cudaGraphConditionalHandle>(handle_bits);
    mtp_cond_gate_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(
        probs_dev, cum_dev, m_gate, m_out, next_j, is_init, handle);
    coupled_check("mtp_cond_launch_gate");
#else
    (void) probs_dev; (void) cum_dev; (void) m_gate; (void) m_out;
    (void) next_j; (void) is_init; (void) handle_bits; (void) stream;
#endif
}
