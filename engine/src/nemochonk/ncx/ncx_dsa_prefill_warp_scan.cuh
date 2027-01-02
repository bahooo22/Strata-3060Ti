// ncx: ncx_dsa_prefill_warp_scan.cuh - warp scan helpers

#pragma once

__device__ __forceinline__ uint32_t warp_inc_scan(uint32_t v, int lane) {
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
#if defined(STRATA_USE_HIP)
        const uint32_t n = __shfl_up(v, off, 32);
#else
        const uint32_t n = __shfl_up_sync(0xffffffffu, v, off);
#endif
        if (lane >= off) v += n;
    }
    return v;
}

// Warp sum of one uint32 per lane (full mask; caller keeps the warp converged).
__device__ __forceinline__ uint32_t warp_sum_u32(uint32_t v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
    return v;
}

// Hand-rolled grid-wide barrier for the multi-block top-k (all G*T blocks must be resident).
// `counter` must be zeroed by the host before the launch; each barrier bumps the same monotonic
// counter and spins until it reaches phase * total. Writers __threadfence() before arriving.
__device__ __forceinline__ void ncx_grid_barrier(uint32_t* counter, uint32_t total, uint32_t phase) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        atomicAdd(counter, 1u);
        const volatile uint32_t* vp = counter;
        const uint32_t target = phase * total;
        while (*vp < target) {
#if defined(__HIP_PLATFORM_AMD__) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700)
            __nanosleep(32);
#endif
        }
        __threadfence();
    }
    __syncthreads();
}

// (a two-pass contiguous emit and warp-aggregated histogram atomics were both tried in
//  k_topk_det_fast and both lost: strided float4 reads are coalesced, per-thread contiguous
//  ranges are not; and __match_any_sync costs more than the plain shared atomicAdd saves.)

// Parallel 256-thread descending scan over N_BINS (1024 or 2048) histogram bins in SMEM.
template <int N_BINS>
__device__ __forceinline__ void find_bin_desc(const uint32_t* s_hist, uint32_t* s_grp, int tid, uint32_t rem_in,
                                              uint32_t& bin_out, uint32_t& rem_out, uint32_t& cnt_out) {
    constexpr int BPT = N_BINS / 256;
    const int b_hi = (N_BINS - 1) - tid * BPT;
    uint32_t gsum = 0;
    #pragma unroll
    for (int k = 0; k < BPT; ++k) gsum += s_hist[b_hi - k];
    s_grp[tid] = gsum;
    __syncthreads();
    if (tid == 0) {
        uint32_t rem = rem_in;
        uint32_t chosen = 0;
        for (int g = 0; g < 256; ++g) {
            const uint32_t gs = s_grp[g];
            if (gs >= rem) {
                const int bh = (N_BINS - 1) - g * BPT;
                for (int k = 0; k < BPT; ++k) {
                    const uint32_t c = s_hist[bh - k];
                    if (c >= rem) { chosen = (uint32_t)(bh - k); break; }
                    rem -= c;
                }
                break;
            }
            rem -= gs;
        }
        bin_out = chosen;
        rem_out = rem;
        cnt_out = s_hist[chosen];
    }
    __syncthreads();
}

// Deterministic 11+11+10-bit radix Top-K: exact ascending index order, lowest-index tie-breaking, works up to 512K+.
// 1 block of 256 threads per query row; 17 KiB SMEM -> 4+ CTAs/SM.
__global__ void __launch_bounds__(256, 4) k_topk_det_fast(
    const float* __restrict__ scores, int stride, int32_t* __restrict__ topk_out, int pos_start, int topk) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    const int kv_len = pos_start + t + 1;
    int32_t* dst = topk_out + (size_t)t * topk;

    if (kv_len <= topk) {
        for (int i = tid; i < topk; i += 256) dst[i] = (i < kv_len) ? i : -1;
        return;
    }

    const float* s_row = scores + (size_t)t * stride;
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_grp[256];
    __shared__ uint32_t s_cand[1024];  // cached ordered keys for boundary bin when count <= 1024
    __shared__ uint32_t s_wgt[8], s_weq[8];
    __shared__ uint32_t s_bin, s_rem, s_cnt, s_pref, s_ccnt, s_bmin, s_bmax, s_out, s_ties;

    // ---- Pass 1: 11 bits [31:21] (2048 bins), vectorized float4 loads ----
    for (int b = tid; b < 2048; b += 256) s_hist[b] = 0;
    __syncthreads();

    const int n4 = kv_len >> 2;
    const bool aligned4 = (((uintptr_t)s_row & 15u) == 0u);
    if (aligned4) {
        const float4* r4 = reinterpret_cast<const float4*>(s_row);
        for (int j4 = tid; j4 < n4; j4 += 256) {
            const float4 v = __ldg(r4 + j4);
            atomicAdd(&s_hist[ord_u32(v.x) >> 21], 1u);
            atomicAdd(&s_hist[ord_u32(v.y) >> 21], 1u);
            atomicAdd(&s_hist[ord_u32(v.z) >> 21], 1u);
            atomicAdd(&s_hist[ord_u32(v.w) >> 21], 1u);
        }
        for (int j = (n4 << 2) + tid; j < kv_len; j += 256) {
            atomicAdd(&s_hist[ord_u32(__ldg(s_row + j)) >> 21], 1u);
        }
    } else {
        for (int j = tid; j < kv_len; j += 256) {
            atomicAdd(&s_hist[ord_u32(__ldg(s_row + j)) >> 21], 1u);
        }
    }
    __syncthreads();

    find_bin_desc<2048>(s_hist, s_grp, tid, (uint32_t)topk, s_bin, s_rem, s_cnt);
    const uint32_t b1 = s_bin;
    const uint32_t b1_cnt = s_cnt;
    const uint32_t rem1 = s_rem;
    uint32_t thresh = b1 << 21;
    uint32_t need_ties = rem1;

    if (b1_cnt > 1u) {
        // ---- Pass 2: 11 bits [20:10] (2048 bins) + candidate cache (if b1_cnt <= 1024) + min/max short-circuit ----
        for (int b = tid; b < 2048; b += 256) s_hist[b] = 0;
        if (tid == 0) { s_ccnt = 0; s_bmin = 0xFFFFFFFFu; s_bmax = 0u; }
        __syncthreads();

        const bool cache_cand = (b1_cnt <= 1024u);
        uint32_t lmin = 0xFFFFFFFFu, lmax = 0u;
        auto proc_p2 = [&](float fv) {
            const uint32_t k = ord_u32(fv);
            if ((k >> 21) == b1) {
                atomicAdd(&s_hist[(k >> 10) & 0x7FFu], 1u);
                if (k < lmin) lmin = k;
                if (k > lmax) lmax = k;
                if (cache_cand) {
                    const uint32_t ci = atomicAdd(&s_ccnt, 1u);
                    if (ci < 1024u) s_cand[ci] = k;
                }
            }
        };
        if (aligned4) {
            const float4* r4 = reinterpret_cast<const float4*>(s_row);
            for (int j4 = tid; j4 < n4; j4 += 256) {
                const float4 v = __ldg(r4 + j4);
                proc_p2(v.x); proc_p2(v.y); proc_p2(v.z); proc_p2(v.w);
            }
            for (int j = (n4 << 2) + tid; j < kv_len; j += 256) proc_p2(__ldg(s_row + j));
        } else {
            for (int j = tid; j < kv_len; j += 256) proc_p2(__ldg(s_row + j));
        }
        if (lmin != 0xFFFFFFFFu) atomicMin(&s_bmin, lmin);
        if (lmax != 0u) atomicMax(&s_bmax, lmax);
        __syncthreads();

        if (s_bmin == s_bmax) {
            thresh = s_bmin;
            need_ties = rem1;
        } else {
            find_bin_desc<2048>(s_hist, s_grp, tid, rem1, s_bin, s_rem, s_cnt);
            const uint32_t b2 = s_bin;
            const uint32_t b2_cnt = s_cnt;
            const uint32_t rem2 = s_rem;
            const uint32_t pref2 = (b1 << 21) | (b2 << 10);
            thresh = pref2;
            need_ties = rem2;

            if (b2_cnt > 1u) {
                for (int b = tid; b < 1024; b += 256) s_hist[b] = 0;
                __syncthreads();

                if (cache_cand) {
                    const uint32_t nc = min(s_ccnt, 1024u);
                    for (uint32_t ci = (uint32_t)tid; ci < nc; ci += 256u) {
                        const uint32_t k = s_cand[ci];
                        if ((k & 0xFFFFFC00u) == pref2) atomicAdd(&s_hist[k & 0x3FFu], 1u);
                    }
                } else {
                    auto proc_p3 = [&](float fv) {
                        const uint32_t k = ord_u32(fv);
                        if ((k & 0xFFFFFC00u) == pref2) atomicAdd(&s_hist[k & 0x3FFu], 1u);
                    };
                    if (aligned4) {
                        const float4* r4 = reinterpret_cast<const float4*>(s_row);
                        for (int j4 = tid; j4 < n4; j4 += 256) {
                            const float4 v = __ldg(r4 + j4);
                            proc_p3(v.x); proc_p3(v.y); proc_p3(v.z); proc_p3(v.w);
                        }
                        for (int j = (n4 << 2) + tid; j < kv_len; j += 256) proc_p3(__ldg(s_row + j));
                    } else {
                        for (int j = tid; j < kv_len; j += 256) proc_p3(__ldg(s_row + j));
                    }
                }
                __syncthreads();

                find_bin_desc<1024>(s_hist, s_grp, tid, rem2, s_bin, s_rem, s_cnt);
                thresh = pref2 | s_bin;
                need_ties = s_rem;
            } else {
                if (tid == 0) s_pref = pref2;
                __syncthreads();
                if (cache_cand) {
                    const uint32_t nc = min(s_ccnt, 1024u);
                    for (uint32_t ci = (uint32_t)tid; ci < nc; ci += 256u) {
                        const uint32_t k = s_cand[ci];
                        if ((k & 0xFFFFFC00u) == pref2) s_pref = k;
                    }
                } else {
                    for (int j = tid; j < kv_len; j += 256) {
                        const uint32_t k = ord_u32(__ldg(s_row + j));
                        if ((k & 0xFFFFFC00u) == pref2) s_pref = k;
                    }
                }
                __syncthreads();
                thresh = s_pref;
                need_ties = 1u;
            }
        }
    } else {
        if (tid == 0) s_pref = thresh;
        __syncthreads();
        for (int j = tid; j < kv_len; j += 256) {
            const uint32_t k = ord_u32(__ldg(s_row + j));
            if ((k >> 21) == b1) s_pref = k;
        }
        __syncthreads();
        thresh = s_pref;
        need_ties = 1u;
    }

    // ---- Ordered Deterministic Emit: 1024 elements/chunk (4 per thread, 2 __syncthreads()/chunk!) ----
    if (tid == 0) { s_out = 0; s_ties = 0; }
    __syncthreads();

    for (int base = 0; base < kv_len; base += 1024) {
        const uint32_t cur_ties = s_ties;
        const uint32_t cur_out = s_out;
        if (cur_out >= (uint32_t)topk) break;
        const int j0 = base + tid * 4;
        uint32_t gt_m = 0u, eq_m = 0u;
        if (aligned4 && j0 + 3 < kv_len) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(s_row + j0));
            const uint32_t k0 = ord_u32(v.x), k1 = ord_u32(v.y), k2 = ord_u32(v.z), k3 = ord_u32(v.w);
            gt_m = (uint32_t)(k0 > thresh) | ((uint32_t)(k1 > thresh) << 1) | ((uint32_t)(k2 > thresh) << 2) | ((uint32_t)(k3 > thresh) << 3);
            eq_m = (uint32_t)(k0 == thresh) | ((uint32_t)(k1 == thresh) << 1) | ((uint32_t)(k2 == thresh) << 2) | ((uint32_t)(k3 == thresh) << 3);
        } else {
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                if (j0 + m < kv_len) {
                    const uint32_t k = ord_u32(__ldg(s_row + j0 + m));
                    if (k > thresh) gt_m |= (1u << m);
                    else if (k == thresh) eq_m |= (1u << m);
                }
            }
        }
        const uint32_t n_eq = (uint32_t)__popc(eq_m);
        const uint32_t eq_inc = warp_inc_scan(n_eq, lane);
        if (lane == 31) s_weq[warp] = eq_inc;
        __syncthreads();

        uint32_t eq_before = cur_ties + (eq_inc - n_eq);
        #pragma unroll
        for (int w = 0; w < 8; ++w) if (w < warp) eq_before += s_weq[w];

        uint32_t sel_m = gt_m;
        uint32_t e_cur = eq_before;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (eq_m & (1u << m)) {
                if (e_cur < need_ties) sel_m |= (1u << m);
                ++e_cur;
            }
        }
        const uint32_t n_sel = (uint32_t)__popc(sel_m);
        const uint32_t sel_inc = warp_inc_scan(n_sel, lane);
        if (lane == 31) s_wgt[warp] = sel_inc;
        __syncthreads();

        uint32_t out_pos = cur_out + (sel_inc - n_sel);
        #pragma unroll
        for (int w = 0; w < 8; ++w) if (w < warp) out_pos += s_wgt[w];

        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (sel_m & (1u << m)) {
                if ((int)out_pos < topk) dst[out_pos] = j0 + m;
                ++out_pos;
            }
        }
        if (tid == 0) {
            uint32_t teq = 0, tsel = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) { teq += s_weq[w]; tsel += s_wgt[w]; }
            s_ties = cur_ties + teq;
            s_out = cur_out + tsel;
        }
        __syncthreads();
    }
}

// ============================================================================================
// k_topk_det_fast_mb — multi-block variant of the exact 11+11+10-bit radix Top-K for SMALL T
// (decode / speculative verify). The single-block k_topk_det_fast runs ONE 256-thread block per
// row: ~8 warps of memory-level parallelism streaming a 534k*4B row 3-5 times, which is why
// dsa_topk measured 5.9-7.5 ms/token @534k depth (43-47% of the decode token) while dsa_mqa is
// 1.6%. Here G=16 blocks split each row and every scan runs parallel across the GPU; the phases
// are separated by a hand-rolled grid barrier (all G*T blocks resident at once -> T <= 4 only,
// caller gates pos_start >= topk so every row has kv_len > topk). Output is bitwise identical to
// k_topk_det_fast: same exact threshold, same ascending index order, same lowest-index tie rule
// (integer histograms/prefix sums are order-independent, so block scheduling cannot change them).
// Scratch: 4 rows * 5184 uint32 + 1 barrier counter (host zeroes the counter before each launch).
//   row layout: [0,2048) hist1  [2048,4096) hist2 (11-bit bins!)  [4096,5120) hist3
//               [5120,5136) gt[16]  [5136,5152) eq[16]  [5152,5168) state
// ============================================================================================
#define NCX_TOPK_MB_G 16
#define NCX_TOPK_MB_ROW_WORDS 5184
#define NCX_TOPK_MB_ROWS 4
#if !defined(STRATA_USE_HIP)
__global__ void __launch_bounds__(256, 4) k_topk_det_fast_mb(
    const float* __restrict__ scores, int stride, int32_t* __restrict__ topk_out, int pos_start, int topk,
    uint32_t* __restrict__ scratch, int Trows) {
    const int g = blockIdx.x;                       // slice index 0..G-1
    const int t = blockIdx.y;                       // query row
    const int G = gridDim.x;
    const uint32_t total = (uint32_t)(G * Trows);   // blocks in each grid barrier
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    uint32_t* row_w = scratch + (size_t)t * NCX_TOPK_MB_ROW_WORDS;
    uint32_t* h1 = row_w;
    uint32_t* h2 = row_w + 2048;                    // 2048 bins: pass 2 is 11 bits [20:10]!
    uint32_t* h3 = row_w + 4096;
    uint32_t* gt_arr = row_w + 5120;
    uint32_t* eq_arr = row_w + 5136;
    uint32_t* stw = row_w + 5152;                   // [0] b1 [1] rem1 [2] cnt1 [3] b2 [4] rem2 [5] cnt2
                                                    // [6] b3 [7] rem3 [8] pref2 [9] thresh [10] need_ties
    uint32_t* counter = scratch + (size_t)NCX_TOPK_MB_ROWS * NCX_TOPK_MB_ROW_WORDS;
    const int kv_len = pos_start + t + 1;
    int32_t* dst = topk_out + (size_t)t * topk;
    const float* s_row = scores + (size_t)t * stride;
    const int s0 = (int)((int64_t)kv_len * g / G);
    const int s1 = (int)((int64_t)kv_len * (g + 1) / G);

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_grp[256];
    __shared__ uint32_t s_wgt[8], s_weq[8];
    __shared__ uint32_t s_out, s_ties, s_lim;

    // ---- phase 0: row g==0 zeroes this row's scratch ----
    if (g == 0) {
        for (int i = tid; i < NCX_TOPK_MB_ROW_WORDS; i += 256) row_w[i] = 0;
    }
    ncx_grid_barrier(counter, total, 1u);

    // ---- pass 1: bits [31:21] histogram of this slice ----
    for (int b = tid; b < 2048; b += 256) s_hist[b] = 0;
    __syncthreads();
    for (int j = s0 + tid; j < s1; j += 256) atomicAdd(&s_hist[ord_u32(__ldg(s_row + j)) >> 21], 1u);
    __syncthreads();
    for (int b = tid; b < 2048; b += 256) { const uint32_t c = s_hist[b]; if (c) atomicAdd(&h1[b], c); }
    ncx_grid_barrier(counter, total, 2u);

    // ---- pick bin 1 (g==0) ----
    if (g == 0) {
        for (int b = tid; b < 2048; b += 256) s_hist[b] = h1[b];
        __syncthreads();
        uint32_t bin = 0, rem = 0, cnt = 0;
        find_bin_desc<2048>(s_hist, s_grp, tid, (uint32_t)topk, bin, rem, cnt);
        if (tid == 0) { stw[0] = bin; stw[1] = rem; stw[2] = cnt; }
    }
    ncx_grid_barrier(counter, total, 3u);
    const uint32_t b1 = stw[0], rem1 = stw[1];

    // ---- pass 2: 11 bits [20:10] over keys with top-11 == b1 (2048 bins!) ----
    for (int b = tid; b < 2048; b += 256) s_hist[b] = 0;
    __syncthreads();
    for (int j = s0 + tid; j < s1; j += 256) {
        const uint32_t k = ord_u32(__ldg(s_row + j));
        if ((k >> 21) == b1) atomicAdd(&s_hist[(k >> 10) & 0x7FFu], 1u);
    }
    __syncthreads();
    for (int b = tid; b < 2048; b += 256) { const uint32_t c = s_hist[b]; if (c) atomicAdd(&h2[b], c); }
    ncx_grid_barrier(counter, total, 4u);
    if (g == 0) {
        for (int b = tid; b < 2048; b += 256) s_hist[b] = h2[b];
        __syncthreads();
        uint32_t bin = 0, rem = 0, cnt = 0;
        find_bin_desc<2048>(s_hist, s_grp, tid, rem1, bin, rem, cnt);
        if (tid == 0) { stw[3] = bin; stw[4] = rem; stw[5] = cnt; stw[8] = (b1 << 21) | (bin << 10); }
    }
    ncx_grid_barrier(counter, total, 5u);
    const uint32_t pref2 = stw[8], rem2 = stw[4];

    // ---- pass 3: low 10 bits over keys with top-22 == pref2 ----
    for (int b = tid; b < 1024; b += 256) s_hist[b] = 0;
    __syncthreads();
    for (int j = s0 + tid; j < s1; j += 256) {
        const uint32_t k = ord_u32(__ldg(s_row + j));
        if ((k & 0xFFFFFC00u) == pref2) atomicAdd(&s_hist[k & 0x3FFu], 1u);
    }
    __syncthreads();
    for (int b = tid; b < 1024; b += 256) { const uint32_t c = s_hist[b]; if (c) atomicAdd(&h3[b], c); }
    ncx_grid_barrier(counter, total, 6u);
    if (g == 0) {
        for (int b = tid; b < 1024; b += 256) s_hist[b] = h3[b];
        __syncthreads();
        uint32_t bin = 0, rem = 0, cnt = 0;
        find_bin_desc<1024>(s_hist, s_grp, tid, rem2, bin, rem, cnt);
        if (tid == 0) { stw[6] = bin; stw[7] = rem; stw[9] = pref2 | bin; stw[10] = rem; }
    }
    ncx_grid_barrier(counter, total, 7u);
    const uint32_t thresh = stw[9], need_ties = stw[10];

    // ---- count phase: per-slice gt / eq ----
    uint32_t lgt = 0, leq = 0;
    for (int j = s0 + tid; j < s1; j += 256) {
        const uint32_t k = ord_u32(__ldg(s_row + j));
        if (k > thresh) ++lgt;
        else if (k == thresh) ++leq;
    }
    lgt = warp_sum_u32(lgt);
    leq = warp_sum_u32(leq);
    if (lane == 0) { s_wgt[warp] = lgt; s_weq[warp] = leq; }
    __syncthreads();
    if (tid == 0) {
        uint32_t sg_ = 0, se_ = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { sg_ += s_wgt[w]; se_ += s_weq[w]; }
        gt_arr[g] = sg_;
        eq_arr[g] = se_;
    }
    ncx_grid_barrier(counter, total, 8u);

    // ---- each block computes its own output offset + global eq rank before its slice ----
    if (tid == 0) {
        uint32_t eq_before = 0, out_before = 0;
        for (int hh = 0; hh < g; ++hh) {
            const uint32_t eh = eq_arr[hh];
            uint32_t acc = 0;
            if (eq_before < need_ties) {
                const uint32_t room = need_ties - eq_before;
                acc = (eh < room) ? eh : room;
            }
            eq_before += eh;
            out_before += gt_arr[hh] + acc;
        }
        uint32_t acc_g = 0;
        if (eq_before < need_ties) {
            const uint32_t room = need_ties - eq_before;
            acc_g = (eq_arr[g] < room) ? eq_arr[g] : room;
        }
        s_out = out_before;
        s_ties = eq_before;
        s_lim = out_before + gt_arr[g] + acc_g;
    }
    __syncthreads();

    // ---- emit this slice (same chunked ordered logic as k_topk_det_fast) ----
    uint32_t cur_ties = s_ties, cur_out = s_out;
    const uint32_t lim = s_lim;
    const bool aligned4 = (((uintptr_t)s_row & 15u) == 0u);   // row t>0 is 16B-aligned only if stride % 4 == 0!
    const int base_lo = s0 & ~3;                    // 4-aligned so the bulk float4 loads stay aligned
    for (int base = base_lo; base < s1; base += 1024) {
        if (cur_out >= lim) break;
        const int j0 = base + tid * 4;
        uint32_t gt_m = 0u, eq_m = 0u;
        if (aligned4 && j0 >= s0 && j0 + 3 < s1) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(s_row + j0));
            const uint32_t k0 = ord_u32(v.x), k1 = ord_u32(v.y), k2 = ord_u32(v.z), k3 = ord_u32(v.w);
            gt_m = (uint32_t)(k0 > thresh) | ((uint32_t)(k1 > thresh) << 1) | ((uint32_t)(k2 > thresh) << 2) | ((uint32_t)(k3 > thresh) << 3);
            eq_m = (uint32_t)(k0 == thresh) | ((uint32_t)(k1 == thresh) << 1) | ((uint32_t)(k2 == thresh) << 2) | ((uint32_t)(k3 == thresh) << 3);
        } else {
            #pragma unroll
            for (int m = 0; m < 4; ++m) {
                const int j = j0 + m;
                if (j >= s0 && j < s1) {
                    const uint32_t k = ord_u32(__ldg(s_row + j));
                    if (k > thresh) gt_m |= (1u << m);
                    else if (k == thresh) eq_m |= (1u << m);
                }
            }
        }
        const uint32_t n_eq = (uint32_t)__popc(eq_m);
        const uint32_t eq_inc = warp_inc_scan(n_eq, lane);
        if (lane == 31) s_weq[warp] = eq_inc;
        __syncthreads();
        uint32_t eq_before_c = cur_ties + (eq_inc - n_eq);
        #pragma unroll
        for (int w = 0; w < 8; ++w) if (w < warp) eq_before_c += s_weq[w];
        uint32_t sel_m = gt_m;
        uint32_t e_cur = eq_before_c;
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (eq_m & (1u << m)) {
                if (e_cur < need_ties) sel_m |= (1u << m);
                ++e_cur;
            }
        }
        const uint32_t n_sel = (uint32_t)__popc(sel_m);
        const uint32_t sel_inc = warp_inc_scan(n_sel, lane);
        if (lane == 31) s_wgt[warp] = sel_inc;
        __syncthreads();
        uint32_t out_pos = cur_out + (sel_inc - n_sel);
        #pragma unroll
        for (int w = 0; w < 8; ++w) if (w < warp) out_pos += s_wgt[w];
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (sel_m & (1u << m)) {
                if ((int)out_pos < topk) dst[out_pos] = j0 + m;
                ++out_pos;
            }
        }
        if (tid == 0) {
            uint32_t teq = 0, tsel = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) { teq += s_weq[w]; tsel += s_wgt[w]; }
            s_ties = cur_ties + teq;
            s_out = cur_out + tsel;
        }
        __syncthreads();
        cur_ties = s_ties;
        cur_out = s_out;
    }
}
#endif

// ============================================================================================
// k_topk_det_fast_nt<NT> — same exact 11+11+10-bit radix Top-K as k_topk_det_fast, bitwise same
// selection (32-bit threshold, ascending index order, lowest-index tie rule), but parameterised
// on the block size. Why: the 256-thread kernel is per-block latency-bound at long ctx (8 warps
// streaming a 534k*4B row 3-5 times ~ 0.73 ms/row), and PREFILL (T=2048 rows) can never use the
// grid-barrier multi-block kernel (no co-residency), so pack more warps into the block instead:
// NT=512/1024 -> 16/32 warps of memory-level parallelism, launched as <<<T, NT>>>.
// Always runs all 3 passes (no short-circuit shortcuts) and uses a parallel block-scan find_bin
// so the tid==0 serial bin search never becomes the bottleneck at 1024 threads.
// Selected by env NCX_TOPK_NT=512|1024 (default: original 256-thread k_topk_det_fast).
// ============================================================================================
template <int NT>
__device__ __forceinline__ uint32_t ncx_block_excl_scan(uint32_t v, uint32_t* s_wsum, uint32_t* s_wpre,
                                                         int lane, int warp) {
    constexpr int NW = NT / 32;
    const uint32_t inc = warp_inc_scan(v, lane);
    if (lane == 31) s_wsum[warp] = inc;
    __syncthreads();
    if (warp == 0) {
        const uint32_t wv = (lane < NW) ? s_wsum[lane] : 0u;
        const uint32_t winc = warp_inc_scan(wv, lane);
        if (lane < NW) s_wpre[lane] = winc - wv;
    }
    __syncthreads();
    return s_wpre[warp] + (inc - v);
}

// Parallel descending bin search: every thread owns BPT consecutive bins; the one whose group
// contains rem_in walks its BPT bins and writes bin/rem/cnt into shared.
template <int N_BINS, int NT>
__device__ __forceinline__ void find_bin_nt(const uint32_t* s_hist, uint32_t* s_wsum, uint32_t* s_wpre,
                                            int tid, int lane, int warp, uint32_t rem_in,
                                            uint32_t* out_bin, uint32_t* out_rem, uint32_t* out_cnt) {
    constexpr int BPT = N_BINS / NT;
    const int b_hi = (N_BINS - 1) - tid * BPT;
    uint32_t gsum = 0;
    #pragma unroll
    for (int k = 0; k < BPT; ++k) gsum += s_hist[b_hi - k];
    const uint32_t pre = ncx_block_excl_scan<NT>(gsum, s_wsum, s_wpre, lane, warp);
    if (gsum > 0u && pre < rem_in && rem_in <= pre + gsum) {
        uint32_t rem = rem_in - pre;
        uint32_t chosen = (uint32_t)b_hi;
        #pragma unroll
        for (int k = 0; k < BPT; ++k) {
            const uint32_t c = s_hist[b_hi - k];
            if (c >= rem) { chosen = (uint32_t)(b_hi - k); break; }
            rem -= c;
        }
        *out_bin = chosen;
        *out_rem = rem;
        *out_cnt = s_hist[chosen];
    }
}

