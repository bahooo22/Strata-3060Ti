// dflash2: the df2_select_tree16 launcher.

#pragma once


#if defined(STRATA_Q4_LITE) && defined(STRATA_RTX30_CUDA)
void df2_select_tree16_calibrated(const float* hp, const float* unary, const int32_t* tok,
                                  const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows, int max_nodes,
                                  const int32_t* anchor_tok, float tau, float beta0, float beta_deep, float gamma,
                                  float* prob_lattice, int32_t* out_tok, int32_t* out_parent,
                                  int32_t* out_depth, uint32_t* out_anc, float* out_reach,
                                  void* stream, bool q4_cb, const float* log_z_tail) {
    if (rank != 256) throw std::invalid_argument("df2_select_tree16_calibrated: selector rank must be 256");
    if (rows < 1 || rows > 14) throw std::invalid_argument("df2_select_tree16_calibrated: rows must be in [1, 14]");
    if (prob_lattice == nullptr) throw std::invalid_argument("df2_select_tree16_calibrated: prob_lattice is null");
    const cudaStream_t st = (cudaStream_t) stream;
    if (q4_cb) {
        df2_build_prob_lattice_kernel<true><<<dim3(rows), 512, 0, st>>>(
            hp, unary, tok, pred_cb, succ_cb, rank, anchor_tok, tau, beta0, beta_deep, prob_lattice, log_z_tail);
    } else {
        df2_build_prob_lattice_kernel<false><<<dim3(rows), 512, 0, st>>>(
            hp, unary, tok, pred_cb, succ_cb, rank, anchor_tok, tau, beta0, beta_deep, prob_lattice, log_z_tail);
    }
    df2_select_tree16_from_lattice_kernel<<<1, 512, 0, st>>>(
        unary, tok, prob_lattice, rows, max_nodes, anchor_tok, gamma,
        out_tok, out_parent, out_depth, out_anc, out_reach);
    check("df2_select_tree16_calibrated");
}
#endif  // STRATA_RTX30_CUDA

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

