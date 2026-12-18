// dflash2: tree_verify - the QSA/commit/compact public launchers: qsa_tree_fill_sel_steps, qsa_tree_remap_sel_ids, qsa_tree_append_ancestors, gdn_tree_commit_layers, qsa_tree_compact_kv_layers, qsa_tree_compact_idx_raw_layers and tap_tree_compact.

#pragma once

void qsa_tree_fill_sel_steps(const int32_t* step_in, int32_t* step_attn,
                             const uint32_t* d_anc_mask, int T, const QsaShapes& s, void* stream) {
    if (T < 1 || T > 32) throw std::invalid_argument("qsa_tree_fill_sel_steps: T out of range [1, 32]");
    const int32_t w_max = (int32_t) (s.idx_top_k + s.idx_block - 1);
    qsa_tree_fill_sel_steps_kernel<<<1, 32, 0, (cudaStream_t) stream>>>(
        step_in, step_attn, d_anc_mask, T, (int32_t) s.idx_block, w_max);
    check("qsa_tree_fill_sel_steps");
}

void qsa_tree_remap_sel_ids(int32_t* sel, const int32_t* step_in, const int32_t* step_attn,
                            const uint32_t* d_anc_mask, int T, int64_t cap, void* stream) {
    if (T < 1 || T > 32) throw std::invalid_argument("qsa_tree_remap_sel_ids: T out of range [1, 32]");
    qsa_tree_remap_sel_ids_kernel<<<(unsigned) T, 256, 0, (cudaStream_t) stream>>>(
        sel, step_in, step_attn, d_anc_mask, cap);
    check("qsa_tree_remap_sel_ids");
}

void qsa_tree_append_ancestors(int32_t* sel, const int32_t* step_in, int32_t* step_attn,
                               const uint32_t* d_anc_mask, int T, int64_t cap, void* stream) {
    if (T < 1 || T > 32) throw std::invalid_argument("qsa_tree_append_ancestors: T out of range [1, 32]");
    qsa_tree_append_ancestors_kernel<<<(unsigned) T, 32, 0, (cudaStream_t) stream>>>(
        sel, step_in, step_attn, d_anc_mask, cap);
    check("qsa_tree_append_ancestors");
}

void gdn_tree_commit_layers(float* state_base, int64_t state_layer_stride, int64_t conv_offset,
                            const float* qkv_base, int64_t qkv_layer_stride,
                            const float* h_base, int64_t h_layer_stride,
                            const float* gate_base, const float* beta_base, int64_t gb_layer_stride,
                            int C, int h_k, int h_v, int n_layers, const int32_t* d_tree_commit,
                            void* stream) {
    if (n_layers <= 0) return;
    gdn_tree_conv_commit_layers_kernel<<<dim3((unsigned) ((C + 255) / 256), (unsigned) n_layers), 256, 0,
                                         (cudaStream_t) stream>>>(
        state_base, state_layer_stride, conv_offset, qkv_base, qkv_layer_stride, C, d_tree_commit);
    check("gdn_tree_conv_commit_layers");
    gdn_tree_state_commit_layers_kernel<<<dim3((unsigned) h_v, (unsigned) (S / kCommitCols), (unsigned) n_layers),
                                          dim3(kCommitCols, kCommitRG), 0, (cudaStream_t) stream>>>(
        state_base, state_layer_stride, h_base, h_layer_stride, gate_base, beta_base, gb_layer_stride,
        C, h_k, h_v, d_tree_commit);
    check("gdn_tree_state_commit_layers");
}

void qsa_tree_compact_kv_layers(const QsaTreeKvLayers& layers, int n_layers, const QsaShapes& s,
                                const int32_t* d_tree_commit, void* stream) {
    if (n_layers <= 0) return;
    qsa_tree_compact_kv_layers_kernel<<<dim3((unsigned) s.n_head_kv, (unsigned) n_layers), 256, 0,
                                        (cudaStream_t) stream>>>(
        layers, (int) s.n_head_kv, (int) s.head_dim, (int) s.page_size, d_tree_commit);
    check("qsa_tree_compact_kv_layers");
}

void qsa_tree_compact_idx_raw_layers(float* idx_raw_base, int64_t layer_stride, int id_dim,
                                     int n_layers, const int32_t* d_tree_commit, void* stream) {
    if (n_layers <= 0) return;
    qsa_tree_compact_idx_raw_layers_kernel<<<(unsigned) n_layers, 128, 0, (cudaStream_t) stream>>>(
        idx_raw_base, layer_stride, id_dim, d_tree_commit);
    check("qsa_tree_compact_idx_raw_layers");
}

void tap_tree_compact(float* tap_dev, int64_t row_floats, const int32_t* d_tree_commit, void* stream) {
    if (row_floats <= 0) return;
    tap_tree_compact_kernel<<<(unsigned) ((row_floats + 255) / 256), 256, 0, (cudaStream_t) stream>>>(
        tap_dev, row_floats, d_tree_commit);
    check("tap_tree_compact");
}



