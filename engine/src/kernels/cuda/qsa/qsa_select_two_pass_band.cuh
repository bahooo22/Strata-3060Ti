// qsa: qsa_select_two_pass_band.cuh - tp_band_f16 kernel

#pragma once

__global__ void __launch_bounds__(TPB_T) tp_band_f16_kernel(const float* __restrict__ scores,
                                                            const float* __restrict__ q_idx,
                                                            const int32_t* __restrict__ steps, int64_t max_blocks,
                                                            const float2* __restrict__ kn, float2* __restrict__ qc,
                                                            int* __restrict__ mode, int* __restrict__ cnt,
                                                            int* __restrict__ ids, int* __restrict__ tiles) {
    extern __shared__ __align__(16) uint32_t tp_sm[];
    uint32_t* c_key = tp_sm;                                           // [kCandCap] order keys (sample -> lo -> hi)
    int32_t* c_blk = reinterpret_cast<int32_t*>(tp_sm + tp::kCandCap); // [kCandCap] candidate block ids
    __shared__ int hist[256];
    __shared__ int s_misc[2], s_n, s_bad, s_wf[TPB_T / 32], s_qbad[TPB_T / 32], s_cnt[8];
    __shared__ float s_P, s_Q;
    __shared__ double s_hn[TPB_T / 32][2];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    if (qi == 0 && t == 0) atomicAdd(&g_tp_stats[tp::kStCalls], 1ull);
    if (n_kv <= width) {
        if (t == 0) { mode[qi] = 0; atomicAdd(&g_tp_stats[tp::kStIdentity], 1ull); }
        return;
    }
    {   // 1. a = sum_h |qf_h|, c = sum_h |r_{q,h}| rounded up in binary64, plus |q| <= 65504.0f finite guard
        const float x = q_idx[qi * IDX_HEADS * IDX_DIM + t];
        bool qbad = !(fabsf(x) <= tp::kF16MaxFinite);
        double sf = 0.0, sd = 0.0;
        if (!qbad) {
            const float xh = __uint_as_float(tf32_hi(x));
            const float xl = __uint_as_float(tf32_hi(x - xh));
            const float xf = f16_rn_dev(x);
            const double dq = fmax(fabs(((double) xh - (double) xf) + (double) xl), fabs((double) xl));
            sf = __dmul_ru((double) xf, (double) xf);
            sd = __dmul_ru(dq, dq);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sf = __dadd_ru(sf, __shfl_xor_sync(0xffffffffu, sf, o));
            sd = __dadd_ru(sd, __shfl_xor_sync(0xffffffffu, sd, o));
        }
        qbad = __any_sync(0xffffffffu, qbad);
        if (lane == 0) { s_hn[warp][0] = sf; s_hn[warp][1] = sd; s_qbad[warp] = qbad ? 1 : 0; }
        if (t == 0) { s_n = 0; s_bad = 0; }
        if (t < 8) s_cnt[t] = 0;
        __syncthreads();
        if (t == 0) {
            int qb = 0;
            for (int w = 0; w < TPB_T / 32; ++w) qb |= s_qbad[w];
            if (qb != 0) {
                s_P = tp_inf();
                s_Q = tp_inf();
            } else {
                double a = 0.0, c = 0.0;
                for (int hh = 0; hh < IDX_HEADS; ++hh) {
                    double ef = 0.0, ed = 0.0;
                    for (int w = 0; w < 4; ++w) {
                        ef = __dadd_ru(ef, s_hn[4 * hh + w][0]);
                        ed = __dadd_ru(ed, s_hn[4 * hh + w][1]);
                    }
                    a = __dadd_ru(a, __dsqrt_ru(ef));
                    c = __dadd_ru(c, __dsqrt_ru(ed));
                }
                double P = 0.0, Q = 0.0;
                tp::coefficients_f16(a, c, P, Q);
                s_P = __double2float_ru(P);
                s_Q = __double2float_ru(Q);
            }
        }
        __syncthreads();
    }
    const float P = s_P, Q = s_Q;
    const int64_t nb = n_bid + 1;
    const int w_tail = (int) (n_kv - n_bid * R);
    const float* sc = scores + qi * max_blocks;
    bool full = !(P <= tp::kMaxEps && Q <= tp::kMaxEps);
    uint32_t Fk = 0u;
    if (!full && nb > tp::kCandCap) {                 // 2. strided sample lower-bound floor Fk
        int64_t stride = tp::kSampleStride;
        while ((nb + stride - 1) / stride > tp::kCandCap) stride *= 2;
        const int ns = (int) ((nb + stride - 1) / stride);
        for (int i = t; i < ns; i += TPB_T) {
            const int64_t b = (int64_t) i * stride;
            uint32_t k = 0u;
            if (b < n_bid) {
                float lo, hi, e;
                if (tp_interval(sc[b], kn[b], P, Q, lo, hi, e)) k = order_key(lo);
            } else if (w_tail > 0) {
                const float s = sc[b];
                if (fabsf(s) <= FLT_MAX) k = order_key(s);
            }
            c_key[i] = k;
        }
        __syncthreads();
        const int ks = (int) (2 * ((width + R * stride - 1) / (R * stride)) + 16);
        Fk = tp_select(c_key, c_blk, ns, ks < ns ? ks : ns, true, n_bid, w_tail, hist, s_misc);
    }
    int wf = 0;
    bool bad = false;
    if (!full) {                                      // 3. warp-aggregated scan: store order_key(lo) + block id
        for (int64_t b0 = 0; b0 < nb; b0 += TPB_T) {
            const int64_t b = b0 + t;
            bool keep = false;
            uint32_t lk = 0u;
            if (b < nb) {
                if (b < n_bid) {
                    float lo, hi, e;
                    if (!tp_interval(sc[b], kn[b], P, Q, lo, hi, e)) {
                        bad = true;
                    } else {
                        lk = order_key(lo);
                        const uint32_t uk = order_key(hi);
                        if (lk >= Fk) wf += R;
                        keep = (uk >= Fk);
                    }
                } else if (w_tail > 0) {
                    const float s = sc[b];
                    if (!(fabsf(s) <= FLT_MAX)) {
                        bad = true;
                    } else {
                        lk = order_key(s);
                        if (lk >= Fk) wf += w_tail;
                        keep = (lk >= Fk);
                    }
                }
            }
            const unsigned kmask = __ballot_sync(0xffffffffu, keep);
            if (kmask != 0u) {
                int wbase = 0;
                if (lane == 0) wbase = atomicAdd(&s_n, __popc(kmask));
                wbase = __shfl_sync(0xffffffffu, wbase, 0);
                if (keep) {
                    const int pos = wbase + __popc(kmask & ((1u << lane) - 1u));
                    if (pos < tp::kCandCap) {
                        c_key[pos] = lk;
                        c_blk[pos] = (int32_t) b;
                    }
                }
            }
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) wf += __shfl_xor_sync(0xffffffffu, wf, o);
    bad = __any_sync(0xffffffffu, bad);
    if (lane == 0) { s_wf[warp] = wf; if (bad) s_bad = 1; }
    __syncthreads();
    if (t == 0) {
        int W = 0;
        for (int w = 0; w < TPB_T / 32; ++w) W += s_wf[w];
        s_misc[0] = W;
    }
    __syncthreads();
    const int n = s_n;
    full = full || s_bad != 0 || n > tp::kCandCap || s_misc[0] < width;
    if (!full) {
        // 4. Exact order-statistic threshold bracket [tlo_k, thi_k]: c_key already holds order_key(lo).
        const uint32_t tlo_k = tp_select(c_key, c_blk, n, (int) width, false, n_bid, w_tail, hist, s_misc);
        for (int i = t; i < n; i += TPB_T) {
            const int64_t b = c_blk[i];
            if (b < n_bid) {
                float lo, hi, e;
                tp_interval(sc[b], kn[b], P, Q, lo, hi, e);
                c_key[i] = order_key(hi);
            } else {
                c_key[i] = order_key(sc[b]);
            }
        }
        __syncthreads();
        const uint32_t thi_k = tp_select(c_key, c_blk, n, (int) width, false, n_bid, w_tail, hist, s_misc);
        // 5. List ambiguous blocks with U(b) >= tlo_k && L(b) <= thi_k (c_key already holds U(b)).
        for (int i = t; i < n; i += TPB_T) {
            const uint32_t uk = c_key[i];
            if (uk < tlo_k) continue;
            const int64_t b = c_blk[i];
            if (b >= n_bid) continue;
            float lo, hi, e;
            tp_interval(sc[b], kn[b], P, Q, lo, hi, e);
            if (order_key(lo) <= thi_k) {
                const int r = (int) (b & 7);
                const int p = atomicAdd(&s_cnt[r], 1);
                if (p < tp::kResCap) ids[(qi * 8 + r) * tp::kResCap + p] = (int32_t) b;
            }
        }
        __syncthreads();
    }
    if (t == 0) {
        int tot = 0, mx = 0;
        for (int r = 0; r < 8; ++r) { tot += s_cnt[r]; mx = max(mx, s_cnt[r]); }
        if (mx > tp::kResCap) full = true;
        atomicAdd(&g_tp_stats[tp::kStQueries], 1ull);
        atomicAdd(&g_tp_stats[tp::kStBlocks], (unsigned long long) n_bid);
        if (full) {
            mode[qi] = 2;
            if (atomicExch(&tiles[qi / TC_QT], 1) == 0) atomicAdd(&g_tp_stats[tp::kStFullTiles], 1ull);
            atomicAdd(&g_tp_stats[tp::kStFull], 1ull);
        } else {
            for (int r = 0; r < 8; ++r) cnt[qi * 8 + r] = s_cnt[r];
            qc[qi] = make_float2(P, Q);
            mode[qi] = 1;
            atomicAdd(&g_tp_stats[tp::kStBand], (unsigned long long) tot);
            atomicMax(&g_tp_stats[tp::kStBandMax], (unsigned long long) tot);
            atomicAdd(&g_tp_stats[tp::kStCand], (unsigned long long) n);
            atomicMax(&g_tp_stats[tp::kStCandMax], (unsigned long long) n);
        }
    }
}

// The listed blocks scored again exactly as block_scores_tc_kernel scores them: the query in its row of the m16
// tile (qi % 16), each block in its column of the n8 tile (b % 8), the same TF32 splits, the same three MMAs per step
// in the same order into the same accumulator, the same relu sum.  The other rows and columns hold zeros where
// today's kernel holds other queries and blocks; an MMA output element depends only on its own row of A, column of B
// and accumulator, so the element is today's bit for bit (qsa_two_pass_parity and STRATA_SELECT_TWO_PASS_CHECK
// compare every one with today's kernel).  Warp w takes tiles w, w + 4, ...: tile j holds the j-th listed block of
// every residue.
__global__ void __launch_bounds__(128) tp_rescore_kernel(const float* __restrict__ pooled,
                                                         const float* __restrict__ q_idx, int64_t max_blocks,
                                                         const int* __restrict__ mode, const int* __restrict__ cnt,
                                                         const int* __restrict__ ids, const int* __restrict__ tiles,
                                                         float* __restrict__ out) {
    __shared__ __align__(16) float sq[IDX_HEADS * IDX_DIM];
    __shared__ int s_cnt[8];
    const int64_t qi = blockIdx.x;
    if (mode[qi] != 1 || tiles[qi / TC_QT] != 0) return;   // nothing listed, or the full kernel takes the tile
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, tig = lane & 3;
    for (int i = t; i < IDX_HEADS * IDX_DIM; i += 128) sq[i] = q_idx[qi * IDX_HEADS * IDX_DIM + i];
    if (t < 8) s_cnt[t] = cnt[qi * 8 + t];
    __syncthreads();
    int ntile = 0;
    for (int r = 0; r < 8; ++r) ntile = max(ntile, s_cnt[r]);
    const int row = (int) (qi % TC_QT);
    const bool mine0 = gid == (row & 7) && row < 8, mine1 = gid == (row & 7) && row >= 8;
    const int* lst = ids + qi * 8 * tp::kResCap;
    for (int j = warp; j < ntile; j += 4) {
        const int bcol = j < s_cnt[gid] ? lst[gid * tp::kResCap + j] : -1;   // this lane's column: gid
        const float* kr = pooled + (int64_t) (bcol >= 0 ? bcol : 0) * IDX_DIM;
        float acc[IDX_HEADS][4];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) acc[h][0] = acc[h][1] = acc[h][2] = acc[h][3] = 0.f;
#pragma unroll 4
        for (int k0 = 0; k0 < IDX_DIM; k0 += 8) {
            const float kx0 = bcol >= 0 ? kr[k0 + tig] : 0.f, kx1 = bcol >= 0 ? kr[k0 + tig + 4] : 0.f;
            uint32_t bh[2], bl[2];
            bh[0] = tf32_hi(kx0);
            bh[1] = tf32_hi(kx1);
            bl[0] = tf32_hi(kx0 - __uint_as_float(bh[0]));
            bl[1] = tf32_hi(kx1 - __uint_as_float(bh[1]));
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float* qa = sq + h * IDX_DIM + k0 + tig;
                const float x0 = mine0 ? qa[0] : 0.f, x1 = mine1 ? qa[0] : 0.f;
                const float x2 = mine0 ? qa[4] : 0.f, x3 = mine1 ? qa[4] : 0.f;
                uint32_t ah[4], al[4];
                ah[0] = tf32_hi(x0); ah[1] = tf32_hi(x1); ah[2] = tf32_hi(x2); ah[3] = tf32_hi(x3);
                al[0] = tf32_hi(x0 - __uint_as_float(ah[0]));
                al[1] = tf32_hi(x1 - __uint_as_float(ah[1]));
                al[2] = tf32_hi(x2 - __uint_as_float(ah[2]));
                al[3] = tf32_hi(x3 - __uint_as_float(ah[3]));
                mma_tf32(acc[h], al, bh);
                mma_tf32(acc[h], ah, bl);
                mma_tf32(acc[h], ah, bh);
            }
        }
        if (gid == (row & 7)) {                       // row `row`, columns 2 tig and 2 tig + 1
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const int c = 2 * tig + jj;
                if (j >= s_cnt[c]) continue;
                const int64_t b = lst[c * tp::kResCap + j];
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float d = row >= 8 ? (jj ? acc[h][3] : acc[h][2]) : (jj ? acc[h][1] : acc[h][0]);
                    score += d > 0.0f ? d : 0.0f;
                }
                out[qi * max_blocks + b] = score;
            }
        }
    }
}

// A flagged 16-query tile scored again in full: block_scores_tc_kernel's body as it is above, the CTA taking the tile
// (blockIdx.y) only when the band kernel flagged it and striding over its 128-block ranges.  Each 32-block tile is
// computed exactly as today's kernel computes it (the same shared-memory tiles, warps, MMAs and sums), so every
// score of the tile is today's.
__global__ void __launch_bounds__(128) tp_full_kernel(const float* __restrict__ pooled,
                                                      const float* __restrict__ q_idx,
                                                      const int32_t* __restrict__ steps, int64_t nq,
                                                      int64_t max_blocks, int64_t reach,
                                                      const int* __restrict__ tiles, float* __restrict__ out) {
    if (tiles[blockIdx.y] == 0) return;
    extern __shared__ __align__(16) float sm[];
    float* sQ = sm;                                   // [TC_QT][TC_QS]
    float* sK = sm + TC_QT * TC_QS;                   // [TC_NB][TC_KS]
    __shared__ int s_nbid[TC_QT];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.y * TC_QT;
    for (int i = t; i < TC_QT * IDX_HEADS * IDX_DIM / 4; i += 128) {
        const int r = i / (IDX_HEADS * IDX_DIM / 4), c = i % (IDX_HEADS * IDX_DIM / 4);
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (q0 + r < nq) v = reinterpret_cast<const float4*>(q_idx + (q0 + r) * IDX_HEADS * IDX_DIM)[c];
        *reinterpret_cast<float4*>(sQ + r * TC_QS + c * 4) = v;
    }
    if (t < TC_QT) s_nbid[t] = q0 + t < nq ? steps[(q0 + t) * kStepCount + kStepNBid] : 0;
    int lo_nbid = 0x7fffffff, hi_nbid = 0;
    __syncthreads();
    for (int i = 0; i < TC_QT; ++i) {
        if (q0 + i >= nq) break;
        lo_nbid = min(lo_nbid, s_nbid[i]);
        hi_nbid = max(hi_nbid, s_nbid[i]);
    }
    (void) lo_nbid;
    for (int64_t x = blockIdx.x; x * TC_NB * TC_ITER < reach; x += gridDim.x) {
        for (int it = 0; it < TC_ITER; ++it) {
            const int64_t b0 = (x * TC_ITER + it) * TC_NB;
            if (b0 >= reach || b0 >= hi_nbid) break;
            __syncthreads();
            for (int i = t; i < TC_NB * IDX_DIM / 4; i += 128) {
                const int r = i / (IDX_DIM / 4), c = i % (IDX_DIM / 4);
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (b0 + r < hi_nbid) v = reinterpret_cast<const float4*>(pooled + (b0 + r) * IDX_DIM)[c];
                *reinterpret_cast<float4*>(sK + r * TC_KS + c * 4) = v;
            }
            __syncthreads();
            float acc[IDX_HEADS][4];
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) acc[h][0] = acc[h][1] = acc[h][2] = acc[h][3] = 0.f;
            const float* kr = sK + (warp * 8 + gid) * TC_KS;
#pragma unroll 4
            for (int k0 = 0; k0 < IDX_DIM; k0 += 8) {
                const float kx0 = kr[k0 + tig], kx1 = kr[k0 + tig + 4];
                uint32_t bh[2], bl[2];
                bh[0] = tf32_hi(kx0);
                bh[1] = tf32_hi(kx1);
                bl[0] = tf32_hi(kx0 - __uint_as_float(bh[0]));
                bl[1] = tf32_hi(kx1 - __uint_as_float(bh[1]));
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float* qa = sQ + h * IDX_DIM + k0 + tig;
                    const float x0 = qa[gid * TC_QS], x1 = qa[(gid + 8) * TC_QS];
                    const float x2 = qa[gid * TC_QS + 4], x3 = qa[(gid + 8) * TC_QS + 4];
                    uint32_t ah[4], al[4];
                    ah[0] = tf32_hi(x0); ah[1] = tf32_hi(x1); ah[2] = tf32_hi(x2); ah[3] = tf32_hi(x3);
                    al[0] = tf32_hi(x0 - __uint_as_float(ah[0]));
                    al[1] = tf32_hi(x1 - __uint_as_float(ah[1]));
                    al[2] = tf32_hi(x2 - __uint_as_float(ah[2]));
                    al[3] = tf32_hi(x3 - __uint_as_float(ah[3]));
                    mma_tf32(acc[h], al, bh);
                    mma_tf32(acc[h], ah, bl);
                    mma_tf32(acc[h], ah, bh);
                }
            }
            const int64_t bc = b0 + warp * 8 + 2 * tig;
#pragma unroll
            for (int half = 0; half < 2; ++half) {
                const int qr = gid + half * 8;
                const int64_t qi = q0 + qr;
                if (qi >= nq) continue;
                const int nbq = s_nbid[qr];
#pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int64_t b = bc + j;
                    if (b >= nbq || b >= max_blocks) continue;
                    float score = 0.0f;
#pragma unroll
                    for (int h = 0; h < IDX_HEADS; ++h) {
                        const float d = acc[h][half * 2 + j];
                        score += d > 0.0f ? d : 0.0f;
                    }
                    out[qi * max_blocks + b] = score;
                }
            }
        }
    }
}

// STRATA_SELECT_TWO_PASS_CHECK: one query against today's row and ids.  Ids: every entry qsa_block_topk wrote.  Scored-
// again blocks (listed, the tail, or every block of a full query): bitwise today's score.  Kept blocks: |S1 - S3| <= eps.
__global__ void __launch_bounds__(256) tp_check_kernel(const float* __restrict__ scores, const int32_t* __restrict__ ids,
                                                       const float* __restrict__ ref, const int32_t* __restrict__ ref_ids,
                                                       const int32_t* __restrict__ steps, int64_t max_blocks,
                                                       int64_t cap, const float2* __restrict__ kn,
                                                       const float2* __restrict__ qc, const int* __restrict__ mode,
                                                       const int* __restrict__ cnt, const int* __restrict__ lists,
                                                       const int* __restrict__ tiles) {
    extern __shared__ uint32_t tp_mark[];
    __shared__ unsigned long long s_acc[6];
    __shared__ unsigned int s_ratio;
    const int t = threadIdx.x;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    if (t < 6) s_acc[t] = 0ull;
    if (t == 0) s_ratio = 0u;
    const int64_t m = n_kv < width ? n_kv : width;
    unsigned long long dif = 0;
    for (int64_t j = t; j < m; j += 256) dif += ids[qi * cap + j] != ref_ids[qi * cap + j];
    const bool sparse = n_kv > width;
    const int md = !sparse ? 0 : tiles[qi / TC_QT] != 0 ? 2 : mode[qi];   // a flagged tile: every block scored again
    const int64_t nb = n_bid + 1, words = (nb + 31) / 32;
    if (sparse) for (int64_t i = t; i < words; i += 256) tp_mark[i] = 0u;
    __syncthreads();
    atomicAdd(&s_acc[0], dif);
    if (sparse && md == 1) {
        for (int r = 0; r < 8; ++r) {
            const int c = cnt[qi * 8 + r];
            for (int j = t; j < c; j += 256) {
                const int b = lists[(qi * 8 + r) * tp::kResCap + j];
                atomicOr(&tp_mark[b >> 5], 1u << (b & 31));
            }
        }
    }
    __syncthreads();
    if (sparse) {
        const float* s1 = scores + qi * max_blocks;
        const float* s3 = ref + qi * max_blocks;
        const float2 pq = md == 1 ? qc[qi] : make_float2(0.f, 0.f);
        unsigned long long again = 0, again_dif = 0, kept = 0, kept_out = 0;
        float ratio = 0.0f;
        for (int64_t b = t; b < nb; b += 256) {
            const bool exact = md == 2 || b == n_bid || ((tp_mark[b >> 5] >> (b & 31)) & 1u);
            if (exact) {
                ++again;
                again_dif += __float_as_uint(s1[b]) != __float_as_uint(s3[b]);
            } else {
                ++kept;
                const float e = __fmaf_ru(pq.x, kn[b].y, __fmaf_ru(pq.y, kn[b].x, tp::kAbs));
                const double d = fabs((double) s1[b] - (double) s3[b]);
                kept_out += !(d <= (double) e);
                const float r = (float) (d / (double) e);
                ratio = fmaxf(ratio, r == r ? r : tp_inf());
            }
        }
        atomicAdd(&s_acc[1], again);
        atomicAdd(&s_acc[2], again_dif);
        atomicAdd(&s_acc[3], kept);
        atomicAdd(&s_acc[4], kept_out);
        atomicMax(&s_ratio, __float_as_uint(ratio));
    }
    __syncthreads();
    if (t == 0) {
        atomicAdd(&g_tp_stats[tp::kChkQueries], 1ull);
        if (s_acc[0]) atomicAdd(&g_tp_stats[tp::kChkIdQueries], 1ull);
        atomicAdd(&g_tp_stats[tp::kChkIdEntries], s_acc[0]);
        atomicAdd(&g_tp_stats[tp::kChkRescored], s_acc[1]);
        atomicAdd(&g_tp_stats[tp::kChkRescoredDiff], s_acc[2]);
        atomicAdd(&g_tp_stats[tp::kChkKept], s_acc[3]);
        atomicAdd(&g_tp_stats[tp::kChkKeptOut], s_acc[4]);
        atomicMax(&g_tp_stats[tp::kChkRatioMax], (unsigned long long) s_ratio);
    }
}

constexpr int TPB_BAND = 256;

template <bool SmallBlk>
struct TpBandBlk;
template <>
struct TpBandBlk<true> {
    using type = uint16_t;
};
template <>
struct TpBandBlk<false> {
    using type = int32_t;
};

// 8-bit (256-bin) parallel radix select over `n` items in SMEM or L2 with TPB_BAND = 256 threads (1 bin/thread).
// Returns the exact top (8 * NPASS) bits of the weighted order-statistic threshold (24 bits for NPASS=3, full
// 32 bits for NPASS=4), keeping histogram SMEM at 1,024 B so tp_band_f16_v2_kernel stays <= 32 KiB (3+ CTAs/SM).
// AllowTieFast: when tie_fast is true (STRATA_SELECT_TIE_FAST=1), short-circuits remaining passes whenever all
// matching keys in the active prefix agree on the top 8*NPASS bits and their weight satisfies above + cnt >= width.
template <int NPASS, typename BlkT, bool AllowTieFast = false>
__device__ uint32_t tp_select_8bit(const uint32_t* __restrict__ keys, const BlkT* __restrict__ blk, int n,
                                   int width, bool unit, int64_t n_bid, int w_tail, int* hist, int* s_wscan,
                                   int& s_digit, int& s_above, uint32_t& s_bmin, uint32_t& s_bmax, bool tie_fast) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    uint32_t prefix = 0u;
    int above = 0;
    constexpr uint32_t keep_mask = (NPASS == 4) ? 0xffffffffu : (0xffffffffu << (32 - NPASS * 8));
#pragma unroll
    for (int pass = 0; pass < NPASS; ++pass) {
        const int shift = 24 - pass * 8;   // 24, 16, 8, 0
        const uint32_t hi_mask = (pass == 0) ? 0u : (0xffffffffu << (shift + 8));
        hist[t] = 0;
        if constexpr (AllowTieFast) {
            if (tie_fast && t == 0) { s_bmin = 0xffffffffu; s_bmax = 0u; }
        }
        __syncthreads();
        uint32_t lmin = 0xffffffffu, lmax = 0u;
        bool hit = false;
        for (int i = t; i < n; i += TPB_BAND) {
            const uint32_t k = keys[i];
            if ((k & hi_mask) == prefix) {
                const int w = unit ? 1 : ((int64_t) blk[i] == n_bid ? w_tail : R);
                atomicAdd(&hist[(k >> shift) & 255u], w);
                if constexpr (AllowTieFast) {
                    if (tie_fast) {
                        if (k < lmin) lmin = k;
                        if (k > lmax) lmax = k;
                        hit = true;
                    }
                }
            }
        }
        if constexpr (AllowTieFast) {
            if (tie_fast && __ballot_sync(0xffffffffu, hit) != 0u) {
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    const uint32_t ym = __shfl_xor_sync(0xffffffffu, lmin, o);
                    const uint32_t yx = __shfl_xor_sync(0xffffffffu, lmax, o);
                    if (ym < lmin) lmin = ym;
                    if (yx > lmax) lmax = yx;
                }
                if (lane == 0) {
                    atomicMin(&s_bmin, lmin);
                    atomicMax(&s_bmax, lmax);
                }
            }
        }
        __syncthreads();
        if constexpr (AllowTieFast) {
            if (tie_fast && s_bmin <= s_bmax && ((s_bmin & keep_mask) == (s_bmax & keep_mask)) &&
                above + hist[(s_bmin >> shift) & 255u] >= width) {
                prefix = s_bmin & keep_mask;
                __syncthreads();
                break;
            }
        }
        const int rbin = 255 - t;
        const int v = hist[rbin];
        int sx = v;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int sy = __shfl_up_sync(0xffffffffu, sx, o);
            if (lane >= o) sx += sy;
        }
        if (lane == 31) s_wscan[warp] = sx;
        __syncthreads();
        int inc = sx;
#pragma unroll
        for (int w2 = 0; w2 < TPB_BAND / 32; ++w2) {
            if (w2 < warp) inc += s_wscan[w2];
        }
        const int bef = above + inc - v;
        const int aft = above + inc;
        if (bef < width && (aft >= width || t == 255)) {
            s_digit = rbin;
            s_above = bef;
        }
        __syncthreads();
        prefix |= ((uint32_t) s_digit << shift);
        above = s_above;
        __syncthreads();
    }
    return prefix;
}

// STRATA_SELECT_F16_EXACT=2|3 Pass 2:
//   - Folds exact block_scores_tail_kernel into warp 0 (bit-identical score written to scores[qi, n_bid], -1 launch);
//   - 24-bit (3-pass 8-bit) strided sample lower bound Fk;
//   - Vectorized float4 (scores) + uint4 (packed BF16 kn, 8 B/block total) Step 3 scan with 4-block warp compaction,
//     writing c_lo (20 KiB) + uint16_t c_blk (10 KiB for reach <= 65536) to SMEM and c_hi to L2 cand_hi;
//   - Exact 32-bit (4-pass 8-bit) bracket [tlo_k, thi_k], zero random gathers and 1,024 B histogram SMEM;
//   - Single coalesced partition into definite winners W (L > thi_k -> win_blk), ambiguous band B (U >= tlo_k &&
//     L <= thi_k -> band_blk + atomic tile_mask dedup into 16-query tile_ublk), and discarded losers (U < tlo_k).
// Opt-in 0-ULP flags:
//   - Fp32Norm (STRATA_SELECT_F16_FP32_NORM=1): pure-FP32 directed-rounding Step 1 norm & coefficient upper bounds.
//   - tie_fast (STRATA_SELECT_TIE_FAST=1): s_bmin == s_bmax short-circuit in tp_select_8bit.
//   - f16_fast (STRATA_SELECT_F16_FAST=1): __ldcs streaming score loads + 2x uint2 __ldg for odd-row lead==2 kn_bf16.
// Total SMEM (SmallBlk=true) = 30,720 B dynamic + 1,116 B static = 31,836 B (31.1 KiB <= 32 KiB) -> 3 CTAs/SM sm_120.
