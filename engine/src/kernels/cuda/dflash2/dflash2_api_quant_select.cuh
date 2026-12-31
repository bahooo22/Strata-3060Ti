// dflash2: the remaining public API - df2_q4_tile, the quantization launchers, df2_q8_tile, df2_topk, df2_select (both overloads) and df2_tap_rows.

#pragma once

void df2_q4_tile(const void* blocks, void* qs, void* dpl, int n_in, int64_t count, void* stream) {
    q4_tile_kernel<<<(unsigned) ((count + 255) / 256), 256, 0, (cudaStream_t) stream>>>(static_cast<const uint8_t*>(blocks), static_cast<uint8_t*>(qs),
                                                                                         static_cast<__half*>(dpl), n_in, count);
    check("q4_tile");
}

void df2_quant_rows(const float* x, int K, int ncols, void* xq, float* xd, void* stream) {
    launch_pdl(quant_rows_kernel, dim3((K / 32 + 7) / 8, ncols), dim3(256), 0, (cudaStream_t) stream, x, K, static_cast<int8_t*>(xq), xd);
    check("quant_rows");
}

void df2_rms_quant(const float* h, const float* gamma, float* xn, int rows, int N, float eps, void* xq, float* xd, void* stream) {
    launch_pdl(rms_quant_kernel, dim3(rows), dim3(256), 0, (cudaStream_t) stream, h, gamma, xn, N, eps, static_cast<int8_t*>(xq), xd);
    check("rms_quant");
}

void df2_conv_quant(const float* x, const float* dyn, int dyn_stride, const float* base, int rows, int H, int group, void* xq, float* xd, void* stream, int block_len) {
    launch_pdl(conv_quant_kernel, dim3((H / 32 + 7) / 8, rows), dim3(256), 0, (cudaStream_t) stream, x, dyn, dyn_stride, base, H, group, static_cast<int8_t*>(xq), xd, block_len);
    check("conv_quant");
}

void df2_swiglu_quant(const float* gate, const float* up, int rows, int I, void* xq, float* xd, void* stream) {
    launch_pdl(swiglu_quant_kernel, dim3((I / 32 + 7) / 8, rows), dim3(256), 0, (cudaStream_t) stream, gate, up, I, static_cast<int8_t*>(xq), xd);
    check("swiglu_quant");
}

void df2_q8_tile(const void* blocks, void* qs, void* dpl, int n_in, int64_t count, void* stream) {
    q8_tile_kernel<<<(unsigned) ((count + 255) / 256), 256, 0, (cudaStream_t) stream>>>(static_cast<const uint8_t*>(blocks), static_cast<int8_t*>(qs),
                                                                                      static_cast<__half*>(dpl), n_in, count);
    check("q8_tile");
}

#if defined(STRATA_Q4_LITE)
void df2_topk(const float* logits, int n, const int32_t* idx_map, int rows, uint32_t* scratch, float* val, int32_t* tok, void* stream, int ld) {
    if ((n + kDf2TopBlocks - 1) / kDf2TopBlocks > TK_CHUNK_MAX) throw std::invalid_argument("df2_topk: too many logits per row");
    const int stride = ld > 0 ? ld : n;
    float* cval = reinterpret_cast<float*>(scratch);
    int32_t* cidx = reinterpret_cast<int32_t*>(scratch + (size_t) rows * kDf2TopBlocks * kDf2TopK);
    launch_pdl(topk_part_kernel, dim3(rows, kDf2TopBlocks), dim3(256), 0, (cudaStream_t) stream, logits, n, stride, cval, cidx);
    check("topk_part");
    launch_pdl(topk_merge_kernel, dim3(rows), dim3(256), 0, (cudaStream_t) stream, cval, cidx, idx_map, val, tok);
    check("topk_merge");
}
#else
void df2_topk(const float* logits, int n, const int32_t* idx_map, int rows, uint32_t* scratch, float* val, int32_t* tok, void* stream) {
    if ((n + kDf2TopBlocks - 1) / kDf2TopBlocks > TK_CHUNK_MAX) throw std::invalid_argument("df2_topk: too many logits per row");
    float* cval = reinterpret_cast<float*>(scratch);
    int32_t* cidx = reinterpret_cast<int32_t*>(scratch + (size_t) rows * kDf2TopBlocks * kDf2TopK);
    launch_pdl(topk_part_kernel, dim3(rows, kDf2TopBlocks), dim3(256), 0, (cudaStream_t) stream, logits, n, cval, cidx);
    check("topk_part");
    launch_pdl(topk_merge_kernel, dim3(rows), dim3(256), 0, (cudaStream_t) stream, cval, cidx, idx_map, val, tok);
    check("topk_merge");
}
#endif

void df2_select(const float* hp, const float* unary, const int32_t* tok, const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows,
                const int32_t* anchor_tok, int32_t* out_tok, float* out_prob, void* stream, bool cb_q4) {
    df2_select(hp, unary, tok, pred_cb, succ_cb, rank, rows, anchor_tok, out_tok, out_prob, stream, cb_q4, nullptr);
}

void df2_select(const float* hp, const float* unary, const int32_t* tok, const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows,
                const int32_t* anchor_tok, int32_t* out_tok, float* out_prob, void* stream, bool cb_q4, float* pair_scratch) {
    if (rank != 256) throw std::invalid_argument("df2_select: the selector rank must be 256");
    cudaStream_t st = (cudaStream_t) stream;
    if (pair_scratch != nullptr && rows > 1) {
        const int nblocks = 1 + (rows - 1) * kDf2TopK;
        if (cb_q4) launch_pdl(select_pair_kernel<true>, dim3(nblocks), dim3(256), 0, st, hp, unary, tok, pred_cb, succ_cb, rank, anchor_tok, pair_scratch);
        else launch_pdl(select_pair_kernel<false>, dim3(nblocks), dim3(256), 0, st, hp, unary, tok, pred_cb, succ_cb, rank, anchor_tok, pair_scratch);
        check("select_pair");
        launch_pdl(select_walk_kernel, dim3(1), dim3(32), 0, st, pair_scratch, tok, rows, out_tok, out_prob);
        check("select_walk");
        return;
    }
    if (cb_q4) launch_pdl(select_kernel<true>, dim3(1), dim3(256), 0, st, hp, unary, tok, pred_cb, succ_cb, rank, rows, anchor_tok, out_tok, out_prob);
    else launch_pdl(select_kernel<false>, dim3(1), dim3(256), 0, st, hp, unary, tok, pred_cb, succ_cb, rank, rows, anchor_tok, out_tok, out_prob);
    check("select");
}

void df2_select_fork(const float* hp, const float* unary, const int32_t* tok, const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows,
                     const int32_t* anchor_tok, int32_t* out_tok, float* out_prob, void* stream, bool cb_q4, float* pair_scratch, int32_t* fork_out) {
    if (rank != 256) throw std::invalid_argument("df2_select_fork: the selector rank must be 256");
    cudaStream_t st = (cudaStream_t) stream;
    if (pair_scratch != nullptr && fork_out != nullptr && rows > 1) {
        const int nblocks = 1 + (rows - 1) * kDf2TopK;
        if (cb_q4) launch_pdl(select_pair_kernel<true>, dim3(nblocks), dim3(256), 0, st, hp, unary, tok, pred_cb, succ_cb, rank, anchor_tok, pair_scratch);
        else launch_pdl(select_pair_kernel<false>, dim3(nblocks), dim3(256), 0, st, hp, unary, tok, pred_cb, succ_cb, rank, anchor_tok, pair_scratch);
        check("select_pair");
        launch_pdl(select_walk_fork_kernel, dim3(1), dim3(32), 0, st, pair_scratch, tok, rows, out_tok, out_prob, fork_out);
        check("select_walk_fork");
        return;
    }
    df2_select(hp, unary, tok, pred_cb, succ_cb, rank, rows, anchor_tok, out_tok, out_prob, stream, cb_q4, pair_scratch);
}

void df2_clear_ring_tags_dev(int64_t* tag, int ring_slots, const int32_t* pos0_ptr, const int32_t* count_ptr, void* stream) {
    if (tag == nullptr || pos0_ptr == nullptr || count_ptr == nullptr || ring_slots <= 0) return;
    launch_pdl(clear_ring_tags_dev_kernel, dim3(1), dim3(32), 0, (cudaStream_t) stream, tag, ring_slots, pos0_ptr, count_ptr);
    check("clear_ring_tags_dev");
}

void df2_bridge_b2_b3(int32_t* out_tok, const float* out_prob, int32_t* d_meta, const int32_t* m_meta, int ndraft, void* stream) {
    if (out_tok == nullptr || out_prob == nullptr || d_meta == nullptr || m_meta == nullptr || ndraft < 2)
        throw std::invalid_argument("df2_bridge_b2_b3: invalid arguments");
    launch_pdl(bridge_b2_b3_kernel, dim3(1), dim3(32), 0, (cudaStream_t) stream, out_tok, out_prob, d_meta, m_meta, ndraft);
    check("bridge_b2_b3");
}

void df2_tap_rows(const float* R, float* out, int64_t out_stride, int64_t n_embd, int hc, int rows, void* stream) {
    tap_rows_kernel<<<dim3((unsigned) ((n_embd + 255) / 256), rows), 256, 0, (cudaStream_t) stream>>>(R, out, out_stride, n_embd, hc);
    check("tap_rows");
}


