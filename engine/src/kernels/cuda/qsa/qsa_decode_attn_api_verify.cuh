// qsa: qsa_decode_attn - the public qsa_decode_attn_verify_shared.

#pragma once


bool qsa_decode_attn_verify_shared(const float* q, const QsaAttnPools& pools, const int32_t* shared_ids,
                                   const int32_t* d_shared_n, const int32_t* steps, int64_t cap, const QsaShapes& s,
                                   float* scratch, float* attn, int64_t n_q, void* stream) {
    if (n_q < 2 || n_q > kVerifyShareMax || s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv ||
        cap <= 0 || !q || !shared_ids || !d_shared_n || !steps || !pools.page_table || !scratch || !attn) {
        return false;
    }
    const int kv_mode = attn_kv_mode(pools);
    if (kv_mode == 3 ? (!pools.k_scale || !pools.v_q4)
                     : (kv_mode == 2 ? (!pools.v_q4) : (kv_mode == 1 ? (!pools.v_q || !pools.k_scale || !pools.v_scale)
                                                                     : (!pools.k_pool || !pools.v_pool)))) {
        return false;
    }
    const int64_t cap_shared = cap + 16;
    const int n_chunks = (int) ((cap_shared + CHUNK - 1) / CHUNK);
    const long long stride = (long long) qsa_decode_attn_scratch_floats(cap_shared, s);
    float* part_acc = scratch;
    float* part_m = scratch + (size_t) n_chunks * s.n_head * HD;
    float* part_l = part_m + (size_t) n_chunks * s.n_head;
    const float scale = 1.0f / sqrtf((float) HD);
    const unsigned m_groups = (unsigned) ((n_q + kVerifyMGrp - 1) / kVerifyMGrp);
    const dim3 grid((unsigned) n_chunks, (unsigned) s.n_head_kv, m_groups);
    cudaStream_t st = (cudaStream_t) stream;
    if (kv_mode == 3)
        launch_pdl(attn_verify_shared_chunk_kernel<3>, grid, dim3(THREADS), 0, st, q, pools, shared_ids, d_shared_n,
                   steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) n_q,
                   stride);
    else if (kv_mode == 2)
        launch_pdl(attn_verify_shared_chunk_kernel<2>, grid, dim3(THREADS), 0, st, q, pools, shared_ids, d_shared_n,
                   steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) n_q,
                   stride);
    else if (kv_mode == 1)
        launch_pdl(attn_verify_shared_chunk_kernel<1>, grid, dim3(THREADS), 0, st, q, pools, shared_ids, d_shared_n,
                   steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) n_q,
                   stride);
    else
        launch_pdl(attn_verify_shared_chunk_kernel<0>, grid, dim3(THREADS), 0, st, q, pools, shared_ids, d_shared_n,
                   steps, (int) s.n_head_kv, (int) s.page_size, scale, part_acc, part_m, part_l, n_chunks, (int) n_q,
                   stride);
    launch_pdl(attn_verify_shared_merge_kernel, dim3((unsigned) s.n_head, (unsigned) n_q), dim3(HD), 0, st,
               part_acc, part_m, part_l, d_shared_n, n_chunks, attn, stride);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_decode_attn_verify_shared: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

