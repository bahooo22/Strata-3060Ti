// dflash2: the sparse-pool public API - df2_tap_rows_strided, df2_iota_pos_strided, df2_kv_pool_write_bf16, df2_kv_ring_bf16_dual, df2_build_sparse_slots and df2_gather_rope_sparse_kv.

#pragma once


void df2_tap_rows_strided(const float* R, float* out, int64_t out_stride, int64_t n_embd, int hc, int rows, int stride, void* stream) {
    if (rows <= 0) return;
    tap_rows_strided_kernel<<<dim3((unsigned) ((n_embd + 255) / 256), (unsigned) rows), 256, 0, (cudaStream_t) stream>>>(
        R, out, out_stride, n_embd, hc, stride);
    check("tap_rows_strided");
}

void df2_iota_pos_strided(int32_t* pos, int32_t* slot_ids, int32_t pos0, int stride, int32_t slot0, int pool_cap, int rows, void* stream) {
    if (rows <= 0) return;
    iota_pos_strided_kernel<<<(rows + 255) / 256, 256, 0, (cudaStream_t) stream>>>(pos, slot_ids, pos0, stride, slot0, pool_cap, rows);
    check("iota_pos_strided");
}

void df2_kv_pool_write_bf16(const float* kin, const float* vin, const float* gk, const int32_t* pos, const int32_t* slot_ids,
                            const float* table, uint16_t* kpool, uint16_t* vpool, int pool_cap, int rows, int heads, float eps,
                            int32_t* pos_to_slot, int pos_map_cap, void* stream) {
    if (rows <= 0) return;
    kv_pool_write_bf16_kernel<<<dim3((unsigned) rows, (unsigned) heads), HD, 0, (cudaStream_t) stream>>>(
        kin, vin, gk, pos, slot_ids, table, kpool, vpool, pool_cap, heads, eps, pos_to_slot, pos_map_cap);
    check("kv_pool_write_bf16");
}

void df2_kv_ring_bf16_dual(const float* kin, const float* vin, const float* gk, const int32_t* pos, const float* table,
                           uint16_t* kring, uint16_t* vring, int ring_slots,
                           uint16_t* kpool, uint16_t* vpool, int pool_cap, const int32_t* long_slot0,
                           int32_t* pos_to_slot, int pos_map_cap,
                           int rows, int heads, float eps, void* stream, int64_t* tag, const int32_t* epoch) {
    if (rows <= 0) return;
    kv_ring_bf16_dual_kernel<<<dim3((unsigned) rows, (unsigned) heads), HD, 0, (cudaStream_t) stream>>>(
        kin, vin, gk, pos, table, kring, vring, ring_slots, kpool, vpool, pool_cap, long_slot0,
        pos_to_slot, pos_map_cap, heads, eps, tag, epoch);
    check("kv_ring_bf16_dual");
}

void df2_build_sparse_slots(const int32_t* qsa_sel_row, int sel_cap, const int32_t* pos_to_slot, int pos_map_cap,
                            const int32_t* anchor_pos, int local_keep, int max_long, int stride,
                            int32_t* out_slots, int32_t* out_nlong, void* stream) {
    build_sparse_slots_kernel<<<1, 256, 0, (cudaStream_t) stream>>>(
        qsa_sel_row, sel_cap, pos_to_slot, pos_map_cap, anchor_pos, local_keep, max_long, stride, out_slots, out_nlong);
    check("build_sparse_slots");
}

void df2_gather_rope_sparse_kv(uint16_t* const* kpool_ptrs, uint16_t* const* vpool_ptrs, int pool_cap,
                               const int32_t* sparse_slots, const int32_t* n_long_ptr,
                               const int32_t* anchor_pos, int local_keep, int max_long,
                               const double* rope_inv, uint16_t* ksparse_all, uint16_t* vsparse_all,
                               int n_layers, int kv_heads, void* stream) {
    if (max_long <= 0 || n_layers <= 0 || n_layers > 8) return;
    Df2PoolPtrs ptrs{};
    for (int l = 0; l < n_layers; ++l) {
        ptrs.kp[l] = kpool_ptrs[l];
        ptrs.vp[l] = vpool_ptrs[l];
    }
    gather_rope_sparse_kv_kernel<<<dim3((unsigned) max_long, (unsigned) (n_layers * kv_heads)), HD, 0, (cudaStream_t) stream>>>(
        ptrs, pool_cap, sparse_slots, n_long_ptr, anchor_pos, local_keep, max_long, rope_inv,
        ksparse_all, vsparse_all, kv_heads);
    check("gather_rope_sparse_kv");
}

