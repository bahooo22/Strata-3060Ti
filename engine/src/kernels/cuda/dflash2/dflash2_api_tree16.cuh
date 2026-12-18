// dflash2: the df2_select_tree16 launcher.

#pragma once


void df2_select_tree16(const float* hp, const float* unary, const int32_t* tok,
                       const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows, int max_nodes,
                       const int32_t* anchor_tok, int32_t* out_tok, int32_t* out_parent,
                       int32_t* out_depth, uint32_t* out_anc, float* out_reach,
                       void* stream, bool q4_cb, const float* log_z_tail) {
    if (rank != 256) throw std::invalid_argument("df2_select_tree16: selector rank must be 256");
    if (rows < 1 || rows > 14) throw std::invalid_argument("df2_select_tree16: rows must be in [1, 14]");
    if (q4_cb) {
        df2_select_tree16_kernel<true><<<1, 256, 0, (cudaStream_t) stream>>>(
            hp, unary, tok, pred_cb, succ_cb, rank, rows, max_nodes,
            anchor_tok, out_tok, out_parent, out_depth, out_anc, out_reach, log_z_tail);
    } else {
        df2_select_tree16_kernel<false><<<1, 256, 0, (cudaStream_t) stream>>>(
            hp, unary, tok, pred_cb, succ_cb, rank, rows, max_nodes,
            anchor_tok, out_tok, out_parent, out_depth, out_anc, out_reach, log_z_tail);
    }
    check("df2_select_tree16");
}

