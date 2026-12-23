// qsa: qsa_decode_attn - attn_chunk_rows_kernel: the batch windows over the per-query pool rows (QsaAttnPoolsRows).

#pragma once


// Graph-capturable indirect slot pools: reads pools_d[blockIdx.z] from device memory (zero host pointers in graph).
template <int KV_MODE, bool LANE_CELL>
__global__ void __launch_bounds__(THREADS) attn_chunk_slots_indirect_kernel(
        const float* __restrict__ q, const QsaAttnPools* __restrict__ pools_d,
        const int32_t* __restrict__ ids, const int32_t* __restrict__ step, int n_kv_heads, int page_size, float scale,
        float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l, int n_chunks, int cap,
        long long stride) {
    const QsaAttnPools p = pools_d[blockIdx.z];
    attn_chunk_body<KV_MODE, LANE_CELL, false, false>(q, p, ids, step, n_kv_heads, page_size, scale,
                                                      part_acc, part_m, part_l, n_chunks, cap, stride);
}

// Batch windows: query blockIdx.z attends over its own slot's pools (rows.p[z]); the default kernel otherwise.
template <int KV_MODE>
__global__ void __launch_bounds__(THREADS) attn_chunk_rows_kernel(const float* q, QsaAttnPoolsRows rows,
                                                                  const int32_t* ids,
                                                                  const int32_t* step, int n_kv_heads,
                                                                  int page_size, float scale,
                                                                  float* part_acc,
                                                                  float* part_m,
                                                                  float* part_l, int n_chunks, int cap,
                                                                  long long scratch_stride) {
    attn_chunk_body<KV_MODE, false, false, false>(q, rows.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale,
                                                  part_acc, part_m, part_l, n_chunks, cap, scratch_stride);
}

