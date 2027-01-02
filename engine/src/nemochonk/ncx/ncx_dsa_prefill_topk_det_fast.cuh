// ncx: ncx_dsa_prefill_topk_det_fast.cuh - k_topk_det_fast_nt

#pragma once

#if !defined(STRATA_USE_HIP)
template <int NT>
__global__ void k_topk_det_fast_nt(
    const float* __restrict__ scores, int stride, int32_t* __restrict__ topk_out, int pos_start, int topk) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31, warp = tid >> 5;
    constexpr int NW = NT / 32;
    const int kv_len = pos_start + t + 1;
    int32_t* dst = topk_out + (size_t)t * topk;

    if (kv_len <= topk) {
        for (int i = tid; i < topk; i += NT) dst[i] = (i < kv_len) ? i : -1;
        return;
    }

    const float* s_row = scores + (size_t)t * stride;
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_wsum[NW], s_wpre[NW];
    __shared__ uint32_t s_bin, s_rem, s_cnt, s_ties, s_out;
    const int n4 = kv_len >> 2;
    const bool aligned4 = (((uintptr_t)s_row & 15u) == 0u);

    // ---- pass 1: bits [31:21] ----
    for (int b = tid; b < 2048; b += NT) s_hist[b] = 0;
    __syncthreads();
    if (aligned4) {
        const float4* r4 = reinterpret_cast<const float4*>(s_row);
        for (int j4 = tid; j4 < n4; j4 += NT) {
            const float4 v = __ldg(r4 + j4);
            atomicAdd(&s_hist[ord_u32(v.x) >> 21], 1u);
            atomicAdd(&s_hist[ord_u32(v.y) >> 21], 1u);
            atomicAdd(&s_hist[ord_u32(v.z) >> 21], 1u);
            atomicAdd(&s_hist[ord_u32(v.w) >> 21], 1u);
        }
        for (int j = (n4 << 2) + tid; j < kv_len; j += NT) {
            atomicAdd(&s_hist[ord_u32(__ldg(s_row + j)) >> 21], 1u);
        }
    } else {
        for (int j = tid; j < kv_len; j += NT) {
            atomicAdd(&s_hist[ord_u32(__ldg(s_row + j)) >> 21], 1u);
        }
    }
    __syncthreads();
    find_bin_nt<2048, NT>(s_hist, s_wsum, s_wpre, tid, lane, warp, (uint32_t)topk, &s_bin, &s_rem, &s_cnt);
    __syncthreads();
    const uint32_t b1 = s_bin, rem1 = s_rem;

    // ---- pass 2: 11 bits [20:10] over keys with top-11 == b1 (2048 bins) ----
    for (int b = tid; b < 2048; b += NT) s_hist[b] = 0;
    __syncthreads();
    if (aligned4) {
        const float4* r4 = reinterpret_cast<const float4*>(s_row);
        for (int j4 = tid; j4 < n4; j4 += NT) {
            const float4 v = __ldg(r4 + j4);
            const uint32_t k0 = ord_u32(v.x), k1 = ord_u32(v.y), k2 = ord_u32(v.z), k3 = ord_u32(v.w);
            if ((k0 >> 21) == b1) atomicAdd(&s_hist[(k0 >> 10) & 0x7FFu], 1u);
            if ((k1 >> 21) == b1) atomicAdd(&s_hist[(k1 >> 10) & 0x7FFu], 1u);
            if ((k2 >> 21) == b1) atomicAdd(&s_hist[(k2 >> 10) & 0x7FFu], 1u);
            if ((k3 >> 21) == b1) atomicAdd(&s_hist[(k3 >> 10) & 0x7FFu], 1u);
        }
        for (int j = (n4 << 2) + tid; j < kv_len; j += NT) {
            const uint32_t k = ord_u32(__ldg(s_row + j));
            if ((k >> 21) == b1) atomicAdd(&s_hist[(k >> 10) & 0x7FFu], 1u);
        }
    } else {
        for (int j = tid; j < kv_len; j += NT) {
            const uint32_t k = ord_u32(__ldg(s_row + j));
            if ((k >> 21) == b1) atomicAdd(&s_hist[(k >> 10) & 0x7FFu], 1u);
        }
    }
    __syncthreads();
    find_bin_nt<2048, NT>(s_hist, s_wsum, s_wpre, tid, lane, warp, rem1, &s_bin, &s_rem, &s_cnt);
    __syncthreads();
    const uint32_t b2 = s_bin, rem2 = s_rem;
    const uint32_t pref2 = (b1 << 21) | (b2 << 10);

    // ---- pass 3: low 10 bits over keys with top-22 == pref2 ----
    for (int b = tid; b < 1024; b += NT) s_hist[b] = 0;
    __syncthreads();
    if (aligned4) {
        const float4* r4 = reinterpret_cast<const float4*>(s_row);
        for (int j4 = tid; j4 < n4; j4 += NT) {
            const float4 v = __ldg(r4 + j4);
            const uint32_t k0 = ord_u32(v.x), k1 = ord_u32(v.y), k2 = ord_u32(v.z), k3 = ord_u32(v.w);
            if ((k0 & 0xFFFFFC00u) == pref2) atomicAdd(&s_hist[k0 & 0x3FFu], 1u);
            if ((k1 & 0xFFFFFC00u) == pref2) atomicAdd(&s_hist[k1 & 0x3FFu], 1u);
            if ((k2 & 0xFFFFFC00u) == pref2) atomicAdd(&s_hist[k2 & 0x3FFu], 1u);
            if ((k3 & 0xFFFFFC00u) == pref2) atomicAdd(&s_hist[k3 & 0x3FFu], 1u);
        }
        for (int j = (n4 << 2) + tid; j < kv_len; j += NT) {
            const uint32_t k = ord_u32(__ldg(s_row + j));
            if ((k & 0xFFFFFC00u) == pref2) atomicAdd(&s_hist[k & 0x3FFu], 1u);
        }
    } else {
        for (int j = tid; j < kv_len; j += NT) {
            const uint32_t k = ord_u32(__ldg(s_row + j));
            if ((k & 0xFFFFFC00u) == pref2) atomicAdd(&s_hist[k & 0x3FFu], 1u);
        }
    }
    __syncthreads();
    find_bin_nt<1024, NT>(s_hist, s_wsum, s_wpre, tid, lane, warp, rem2, &s_bin, &s_rem, &s_cnt);
    __syncthreads();
    const uint32_t thresh = pref2 | s_bin, need_ties = s_rem;

    // ---- ordered deterministic emit, 4*NT elements/chunk (same rules as k_topk_det_fast) ----
    if (tid == 0) { s_out = 0; s_ties = 0; }
    __syncthreads();
    for (int base = 0; base < kv_len; base += NT * 4) {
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
        if (lane == 31) s_wsum[warp] = eq_inc;
        __syncthreads();
        uint32_t eq_before = cur_ties + (eq_inc - n_eq);
        #pragma unroll
        for (int w = 0; w < NW; ++w) if (w < warp) eq_before += s_wsum[w];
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
        if (lane == 31) s_wpre[warp] = sel_inc;
        __syncthreads();
        uint32_t out_pos = cur_out + (sel_inc - n_sel);
        #pragma unroll
        for (int w = 0; w < NW; ++w) if (w < warp) out_pos += s_wpre[w];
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
            for (int w = 0; w < NW; ++w) { teq += s_wsum[w]; tsel += s_wpre[w]; }
            s_ties = cur_ties + teq;
            s_out = cur_out + tsel;
        }
        __syncthreads();
    }
}
#endif

