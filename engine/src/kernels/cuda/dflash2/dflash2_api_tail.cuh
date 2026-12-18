// dflash2: the tail public API - df2_gather_2br_rows, df2_mtp_qsa_sparse_ids, df2_attention_bf16_sparse, df2_eagle_gather_quant and df2_eagle_inject.

#pragma once


void df2_gather_2br_rows(const float* fn, int n_prefix, int m, int N, float* out, void* stream) {
    gather_2br_rows_kernel<<<dim3((unsigned) (2 * m)), 256, 0, (cudaStream_t) stream>>>(fn, n_prefix, m, N, out);
    check("gather_2br_rows");
}

void df2_mtp_qsa_sparse_ids(int32_t* steps, int n, const int32_t* qsa_sel_row, int sel_cap,
                            int max_sparse, int local_win, int32_t* ids, int64_t ids_stride,
                            const int32_t* floor_cell, void* stream) {
    mtp_qsa_sparse_ids_kernel<<<dim3(1u, (unsigned) n), 256, 0, (cudaStream_t) stream>>>(
        steps, qsa_sel_row, sel_cap, max_sparse, local_win, ids, (long long) ids_stride, floor_cell);
    check("mtp_qsa_sparse_ids");
}

void df2_attention_bf16_sparse(const float* q, const uint16_t* kring, const uint16_t* vring,
                               const uint16_t* kpool, const uint16_t* vpool, int pool_cap,
                               const int32_t* sparse_slots, const int32_t* n_long_ptr, int local_keep,
                               const float* kdraft, const float* vdraft, const int32_t* n_draft_kv_ptr,
                               const float* kblk, const float* vblk, const int32_t* anchor_pos,
                               int ring_slots, int window, int q_heads, int kv_heads,
                               float* part, void* xq, float* xd, void* stream,
                               const int64_t* tag, const int32_t* epoch, bool causal, int n_branches) {
#if defined(__HIP_PLATFORM_AMD__)
    const int groups = q_heads / 4;
    if (q_heads < 4 || q_heads % 4 || kv_heads < 1 || groups % kv_heads || n_branches < 1 || n_branches > 2)
        throw std::invalid_argument("df2_attention_bf16_sparse: invalid head geometry");
    const int groups_per_kv = groups / kv_heads;
    const dim3 grid(groups, kDf2MaxChunks, (unsigned) n_branches);
    cudaStream_t st = (cudaStream_t) stream;
    attn_part_wmma_gfx12_sparse_kernel<<<grid, 128, 0, st>>>(
        q, kring, vring, kpool, vpool, pool_cap, sparse_slots, n_long_ptr, local_keep,
        kdraft, vdraft, n_draft_kv_ptr, kblk, vblk, anchor_pos, ring_slots, window, kv_heads, groups_per_kv,
        part, tag, epoch, causal);
    check("attn_part_wmma_gfx12_sparse");
    attn_merge_sparse_kernel<<<dim3((unsigned) (groups * 32), (unsigned) n_branches), dim3(HD), 0, st>>>(
        part, anchor_pos, n_long_ptr, local_keep, n_draft_kv_ptr, window, static_cast<int8_t*>(xq), xd);
    check("attn_merge_sparse");
#else
    (void) kpool; (void) vpool; (void) pool_cap; (void) sparse_slots; (void) n_long_ptr; (void) local_keep;
    (void) kdraft; (void) vdraft; (void) n_draft_kv_ptr; (void) n_branches;
    df2_attention_bf16(q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, q_heads, kv_heads, part, xq, xd, stream, tag, epoch, causal);
#endif
}

void df2_eagle_gather_quant(const float* fn, const int32_t* src_row0_ptr, const int32_t* n_prefix_ptr, int N,
                            void* xq, float* xd, void* stream) {
    eagle_gather_quant_kernel<<<dim3((unsigned) ((N / 32 + 7) / 8), 4u), 256, 0, (cudaStream_t) stream>>>(
        fn, src_row0_ptr, n_prefix_ptr, N, static_cast<int8_t*>(xq), xd);
    check("eagle_gather_quant");
}

void df2_eagle_inject(float* h, const float* feat, const int32_t* n_prefix_ptr, int N, void* stream) {
    eagle_inject_kernel<<<dim3((unsigned) ((N + 255) / 256), 4u), 256, 0, (cudaStream_t) stream>>>(
        h, feat, n_prefix_ptr, N);
    check("eagle_inject");
}

