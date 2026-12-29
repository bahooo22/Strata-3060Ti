// dflash2: the selector's walk - select_kernel, select_pair_kernel and select_walk_kernel.

#pragma once

// ---- the selector's walk: one block of 256 threads (fallback when rows <= 1 or no pair scratch)
template <bool Q4>
__global__ void select_kernel(const float* hp_, const float* unary_, const int32_t* tok_,
                              const uint16_t* pred_cb, const uint16_t* succ_cb, int rank, int rows,
                              const int32_t* anchor_tok_, int32_t* out_tok_, float* out_prob_) {
    const float* DF2_PDL_RESTRICT hp = hp_;
    const float* DF2_PDL_RESTRICT unary = unary_;
    const int32_t* DF2_PDL_RESTRICT tok = tok_;
    const int32_t* DF2_PDL_RESTRICT anchor_tok = anchor_tok_;
    int32_t* DF2_PDL_RESTRICT out_tok = out_tok_;
    float* DF2_PDL_RESTRICT out_prob = out_prob_;
    __shared__ float vp[256];
    __shared__ float sc[kDf2TopK];
    __shared__ int prev;
    const int tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    pdl_wait();
    if (tid == 0) prev = *anchor_tok;
    __syncthreads();
    for (int i = 0; i < rows; ++i) {
        if (Q4) vp[tid] = q4row_at(reinterpret_cast<const uint8_t*>(pred_cb) + (size_t) prev * (rank / 32 * 18), tid) * hp[(size_t) i * rank + tid];
        else vp[tid] = bf16f(pred_cb[(size_t) prev * rank + tid]) * hp[(size_t) i * rank + tid];
        __syncthreads();
        for (int j = w * 2; j < w * 2 + 2; ++j) {
            const int t = tok[i * kDf2TopK + j];
            float acc = 0.0f;
            if (Q4) {
                const uint8_t* row = reinterpret_cast<const uint8_t*>(succ_cb) + (size_t) t * (rank / 32 * 18);
#pragma unroll
                for (int e = 0; e < 8; ++e) acc = fmaf(q4row_at(row, lane * 8 + e), vp[lane * 8 + e], acc);
            } else {
                const uint4 raw = *reinterpret_cast<const uint4*>(succ_cb + (size_t) t * rank + lane * 8);
                const uint32_t u[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    acc = fmaf(__uint_as_float(u[e] << 16), vp[lane * 8 + e * 2], acc);
                    acc = fmaf(__uint_as_float(u[e] & 0xffff0000u), vp[lane * 8 + e * 2 + 1], acc);
                }
            }
            acc = df2_wave_sum(acc);
            if (lane == 0) sc[j] = unary[i * kDf2TopK + j] + acc;
        }
        __syncthreads();
        if (i == rows - 1) pdl_trigger();
        if (tid == 0) {
            int bj = 0;
            float bv = sc[0];
            for (int j = 1; j < kDf2TopK; ++j)
                if (sc[j] > bv) { bv = sc[j]; bj = j; }
            float z = 0.0f;
            for (int j = 0; j < kDf2TopK; ++j) z += __expf(sc[j] - bv);
            out_tok[i] = tok[i * kDf2TopK + bj];
            out_prob[i] = 1.0f / z;
            prev = out_tok[i];
        }
        __syncthreads();
    }
}

// Parallel pair-score precomputation: 1 + (rows - 1) * kDf2TopK blocks compute every possible (position, predecessor)
// score row concurrently in one DRAM round-trip instead of 7 serial codebook gather chains. Bitwise identical to select_kernel.
template <bool Q4>
__global__ void select_pair_kernel(const float* hp_, const float* unary_, const int32_t* tok_,
                                   const uint16_t* pred_cb, const uint16_t* succ_cb, int rank,
                                   const int32_t* anchor_tok_, float* pair_sc_) {
    const float* DF2_PDL_RESTRICT hp = hp_;
    const float* DF2_PDL_RESTRICT unary = unary_;
    const int32_t* DF2_PDL_RESTRICT tok = tok_;
    const int32_t* DF2_PDL_RESTRICT anchor_tok = anchor_tok_;
    float* DF2_PDL_RESTRICT pair_sc = pair_sc_;
    __shared__ float vp[256];
    const int b = blockIdx.x, tid = threadIdx.x, w = tid >> 5, lane = tid & 31;
    pdl_wait();
    const int i = (b == 0) ? 0 : (1 + (b - 1) / kDf2TopK);
    const int prev = (b == 0) ? *anchor_tok : tok[(i - 1) * kDf2TopK + ((b - 1) % kDf2TopK)];
    if (Q4) vp[tid] = q4row_at(reinterpret_cast<const uint8_t*>(pred_cb) + (size_t) prev * (rank / 32 * 18), tid) * hp[(size_t) i * rank + tid];
    else vp[tid] = bf16f(pred_cb[(size_t) prev * rank + tid]) * hp[(size_t) i * rank + tid];
    __syncthreads();
    float out_s[2];
    for (int jj = 0; jj < 2; ++jj) {
        const int j = w * 2 + jj;
        const int t = tok[i * kDf2TopK + j];
        float acc = 0.0f;
        if (Q4) {
            const uint8_t* row = reinterpret_cast<const uint8_t*>(succ_cb) + (size_t) t * (rank / 32 * 18);
#pragma unroll
            for (int e = 0; e < 8; ++e) acc = fmaf(q4row_at(row, lane * 8 + e), vp[lane * 8 + e], acc);
        } else {
            const uint4 raw = *reinterpret_cast<const uint4*>(succ_cb + (size_t) t * rank + lane * 8);
            const uint32_t u[4] = {raw.x, raw.y, raw.z, raw.w};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                acc = fmaf(__uint_as_float(u[e] << 16), vp[lane * 8 + e * 2], acc);
                acc = fmaf(__uint_as_float(u[e] & 0xffff0000u), vp[lane * 8 + e * 2 + 1], acc);
            }
        }
        acc = df2_wave_sum(acc);
        out_s[jj] = unary[i * kDf2TopK + j] + acc;
    }
    pdl_trigger();
    if (lane == 0) {
        pair_sc[b * kDf2TopK + w * 2] = out_s[0];
        pair_sc[b * kDf2TopK + w * 2 + 1] = out_s[1];
    }
}

__global__ void select_walk_kernel(const float* pair_sc_, const int32_t* tok_, int rows, int32_t* out_tok_, float* out_prob_) {
    const float* DF2_PDL_RESTRICT pair_sc = pair_sc_;
    const int32_t* DF2_PDL_RESTRICT tok = tok_;
    int32_t* DF2_PDL_RESTRICT out_tok = out_tok_;
    float* DF2_PDL_RESTRICT out_prob = out_prob_;
    pdl_wait();
    if (threadIdx.x == 0) {
        int b = 0;
        for (int i = 0; i < rows; ++i) {
            const float* sc = pair_sc + b * kDf2TopK;
            int bj = 0;
            float bv = sc[0];
            for (int j = 1; j < kDf2TopK; ++j)
                if (sc[j] > bv) { bv = sc[j]; bj = j; }
            float z = 0.0f;
            for (int j = 0; j < kDf2TopK; ++j) z += __expf(sc[j] - bv);
            out_tok[i] = tok[i * kDf2TopK + bj];
            out_prob[i] = 1.0f / z;
            b = 1 + i * kDf2TopK + bj;
        }
    }
    __syncwarp();
    pdl_trigger();
}

// Opt-in STRATA_DF2_FORK_2ND=1: zero-GEMM 2nd-branch fork from precomputed pair_sc_ (STACK:0 LOCAL:0).
// Primary chain out_tok[0..rows-1] and out_prob[0..rows-1] are 0-ULP bit-identical to select_walk_kernel;
// additionally selects highest-EV early runner-up at step d in {0, 1} and walks up to 2 conditioned
// continuation tokens directly in pair_sc_ (0 extra GEMMs, 0 extra codebook loads).
__global__ void __launch_bounds__(32)
select_walk_fork_kernel(const float* pair_sc_, const int32_t* tok_, int rows,
                        int32_t* out_tok_, float* out_prob_, int32_t* fork_out_) {
    const float* DF2_PDL_RESTRICT pair_sc = pair_sc_;
    const int32_t* DF2_PDL_RESTRICT tok = tok_;
    int32_t* DF2_PDL_RESTRICT out_tok = out_tok_;
    float* DF2_PDL_RESTRICT out_prob = out_prob_;
    int32_t* DF2_PDL_RESTRICT fork_out = fork_out_;
    pdl_wait();
    if (threadIdx.x == 0) {
        int b = 0;
        float p0 = 1.0f;
        int best_d = -1;
        int best_alt_j = -1;
        int32_t best_alt_tok = -1;
        float best_alt_prob = 0.0f;
        float best_ev = 0.0f;
        for (int i = 0; i < rows; ++i) {
            const float* sc = pair_sc + b * kDf2TopK;
            int bj = 0;
            float bv = sc[0];
            for (int j = 1; j < kDf2TopK; ++j)
                if (sc[j] > bv) { bv = sc[j]; bj = j; }
            float z = 0.0f;
            for (int j = 0; j < kDf2TopK; ++j) z += __expf(sc[j] - bv);
            const int32_t btok = tok[i * kDf2TopK + bj];
            const float p1 = 1.0f / z;
            out_tok[i] = btok;
            out_prob[i] = p1;
            if (i <= 1 && p1 <= 0.88f) {
                int aj = -1;
                float av = -INFINITY;
                for (int j = 0; j < kDf2TopK; ++j) {
                    if (j != bj && tok[i * kDf2TopK + j] != btok && (aj < 0 || sc[j] > av)) {
                        av = sc[j];
                        aj = j;
                    }
                }
                if (aj >= 0 && isfinite(av)) {
                    const float p2 = __expf(av - bv) / z;
                    const float ev = (i == 0 ? 1.0f : p0) * p2;
                    if (p2 >= 0.09f && ev > best_ev) {
                        best_d = i;
                        best_alt_j = aj;
                        best_alt_tok = tok[i * kDf2TopK + aj];
                        best_alt_prob = p2;
                        best_ev = ev;
                    }
                }
            }
            if (i == 0) p0 = p1;
            b = 1 + i * kDf2TopK + bj;
        }
        int32_t next_tok = -1, next2_tok = -1;
        float next_prob = 0.0f, next2_prob = 0.0f;
        if (best_d >= 0 && best_alt_j >= 0 && best_d + 1 < rows) {
            int fb = 1 + best_d * kDf2TopK + best_alt_j;
            const int s1 = best_d + 1;
            const float* sc1 = pair_sc + fb * kDf2TopK;
            int bj1 = 0;
            float bv1 = sc1[0];
            for (int j = 1; j < kDf2TopK; ++j)
                if (sc1[j] > bv1) { bv1 = sc1[j]; bj1 = j; }
            float z1 = 0.0f;
            for (int j = 0; j < kDf2TopK; ++j) z1 += __expf(sc1[j] - bv1);
            next_tok = tok[s1 * kDf2TopK + bj1];
            next_prob = 1.0f / z1;
            if (best_d + 2 < rows) {
                const int fb2 = 1 + s1 * kDf2TopK + bj1;
                const int s2 = best_d + 2;
                const float* sc2 = pair_sc + fb2 * kDf2TopK;
                int bj2 = 0;
                float bv2 = sc2[0];
                for (int j = 1; j < kDf2TopK; ++j)
                    if (sc2[j] > bv2) { bv2 = sc2[j]; bj2 = j; }
                float z2 = 0.0f;
                for (int j = 0; j < kDf2TopK; ++j) z2 += __expf(sc2[j] - bv2);
                next2_tok = tok[s2 * kDf2TopK + bj2];
                next2_prob = 1.0f / z2;
            }
        }
        int32_t ap_bits = 0, np_bits = 0, n2p_bits = 0;
        memcpy(&ap_bits, &best_alt_prob, sizeof(ap_bits));
        memcpy(&np_bits, &next_prob, sizeof(np_bits));
        memcpy(&n2p_bits, &next2_prob, sizeof(n2p_bits));
        fork_out[0] = best_d;
        fork_out[1] = best_alt_tok;
        fork_out[2] = ap_bits;
        fork_out[3] = next_tok;
        fork_out[4] = np_bits;
        fork_out[5] = next2_tok;
        fork_out[6] = n2p_bits;
    }
    __syncwarp();
    pdl_trigger();
}

// Opt-in STRATA_DF2_WIDE_COMMIT_GRAPH=1: graph-captured ring tag clear inside exec_[0] (1 warp, PDL-safe, STACK:0 LOCAL:0).
__global__ void __launch_bounds__(32)
clear_ring_tags_dev_kernel(int64_t* tag_, int ring_slots, const int32_t* pos0_ptr_, const int32_t* count_ptr_) {
    int64_t* DF2_PDL_RESTRICT tag = tag_;
    const int32_t* DF2_PDL_RESTRICT pos0_ptr = pos0_ptr_;
    const int32_t* DF2_PDL_RESTRICT count_ptr = count_ptr_;
    pdl_wait();
    const int count = *count_ptr;
    const int pos0 = *pos0_ptr;
    if (count > 0 && pos0 >= 0 && ring_slots > 0) {
        const int n = (count > ring_slots) ? ring_slots : count;
        for (int i = (int) threadIdx.x; i < n; i += 32) {
            const int64_t slot = ((int64_t) pos0 + (int64_t) i) % (int64_t) ring_slots;
            tag[slot] = -1;
        }
    }
    __syncwarp();
    pdl_trigger();
}

// Opt-in STRATA_DF2_WIDE_COMMIT_GRAPH=1: 1-warp PDL bridge between B2 and B3 inside fused exec_b2_b3_ graph
// (replaces 7 eager 132 B cudaMemcpyAsync calls with 1 graph-captured kernel, 0-ULP bit-exact, STACK:0 LOCAL:0).
__global__ void __launch_bounds__(32)
bridge_b2_b3_kernel(int32_t* out_tok_, const float* out_prob_, int32_t* d_meta_, const int32_t* m_meta_, int ndraft) {
    int32_t* out_tok = out_tok_;
    const float* DF2_PDL_RESTRICT out_prob = out_prob_;
    int32_t* DF2_PDL_RESTRICT d_meta = d_meta_;
    const int32_t* DF2_PDL_RESTRICT m_meta = m_meta_;
    pdl_wait();
    const int tid = (int) threadIdx.x;
    if (tid < 7) {
        out_tok[64 + tid] = out_tok[tid];
        const float p = out_prob[tid];
        int32_t pbits = 0;
        memcpy(&pbits, &p, sizeof(pbits));
        out_tok[80 + tid] = pbits;
    }
    if (tid < 8) {
        d_meta[8 + tid] = m_meta[32 + 8 + tid];
    }
    if (tid < 6) {
        d_meta[26 + tid] = m_meta[32 + 26 + tid];
    }
    if (tid == 0) {
        d_meta[17] = m_meta[32 + 17];
        d_meta[18] = m_meta[32 + 18];
        d_meta[20] = 0;
        d_meta[21] = 0;
        const int32_t t0 = out_tok[ndraft - 2];
        const int32_t t1 = out_tok[ndraft - 1];
        d_meta[16] = t0;
        d_meta[24] = t0;
        d_meta[25] = t1;
    }
    __syncwarp();
    pdl_trigger();
}
