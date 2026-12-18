// dflash2: tree_verify - the first public launchers: df2_logits_tail_sink, df2_select_tree and gdn_conv_l2_tree.

#pragma once

void df2_logits_tail_sink(const float* logits, int n_vocab, const float* topval, int rows,
                          float* out_log_z_tail, void* stream, float* part_scratch) {
    if (rows < 1 || rows >= kTreeMaxT || n_vocab < kDf2TopK)
        throw std::invalid_argument("df2_logits_tail_sink: invalid rows or n_vocab");
    cudaStream_t cs = (cudaStream_t) stream;
    if (part_scratch != nullptr) {
        df2_logits_tail_sink_part_kernel<<<dim3((unsigned) kTailParts, (unsigned) rows), 256, 0, cs>>>(
            logits, n_vocab, part_scratch);
        df2_logits_tail_sink_fin_kernel<<<(unsigned) rows, 32, 0, cs>>>(part_scratch, topval, out_log_z_tail);
    } else {
        df2_logits_tail_sink_kernel<<<(unsigned) rows, 256, 0, cs>>>(
            logits, n_vocab, topval, out_log_z_tail);
    }
    check("df2_logits_tail_sink");
}

void df2_select_tree(const float* hp, const float* unary, const int32_t* tok,
                     const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows,
                     const int32_t* anchor_tok, int32_t* out_tok, int32_t* out_parent,
                     int32_t* out_depth, uint32_t* out_anc, float* out_reach,
                     int32_t* flat_tok, float* flat_prob, void* stream, bool cb_q4,
                     const float* log_z_tail) {
    if (rank != 256) throw std::invalid_argument("df2_select_tree: selector rank must be 256");
    if (rows < 1 || rows >= kTreeMaxT) throw std::invalid_argument("df2_select_tree: rows must be in [1, 7]");
    if (cb_q4) {
        df2_select_tree_kernel<true><<<1, 256, 0, (cudaStream_t) stream>>>(
            hp, unary, tok, pred_cb, succ_cb, rank, rows, anchor_tok,
            out_tok, out_parent, out_depth, out_anc, out_reach, flat_tok, flat_prob, log_z_tail);
    } else {
        df2_select_tree_kernel<false><<<1, 256, 0, (cudaStream_t) stream>>>(
            hp, unary, tok, pred_cb, succ_cb, rank, rows, anchor_tok,
            out_tok, out_parent, out_depth, out_anc, out_reach, flat_tok, flat_prob, log_z_tail);
    }
    check("df2_select_tree");
}

void gdn_conv_l2_tree(const float* hist, const float* qkv, const float* w, float* h,
                      int C, int qk_heads, float eps, int T, const int32_t* d_parent, void* stream) {
    if (T < 1 || T > 32 || (C % S) != 0)
        throw std::invalid_argument("gdn_conv_l2_tree: invalid T or C");
    gdn_conv_l2_tree_kernel<<<dim3((unsigned) (C / S), (unsigned) T), S, 0, (cudaStream_t) stream>>>(
        hist, qkv, w, h, C, qk_heads, eps, d_parent);
    check("gdn_conv_l2_tree");
}

