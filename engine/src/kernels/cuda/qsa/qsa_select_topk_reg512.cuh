// qsa: the long-context register top-k (512-thread warp-striped, CUDA only) for queries with more blocks than the register kernel holds

#pragma once

// ---- a query with more blocks than the register kernel holds (contexts past 4 * 1024 * TK_PER cells): the register
// kernel's threads, per-warp histograms and warp scans, with each key read from memory again on every pass.  A
// histogram has no order, so on the four radix passes thread t reads blocks t, t + 1024, ...: a warp reads 32
// neighbours at a time.  The cells are emitted ascending in the order (warp, row, lane): warp w holds the `per` rows
// of 32 consecutive blocks from block w * 32 * per.  block_topk_kernel's selection rule (radix threshold, ties to the
// lowest index): identical ids.
// campaign3: also compiled on HIP (gfx11: plain shared/atomic code, no sm_90 features; the dispatch still needs
// reach > fit, i.e. the deep contexts where the ref radix was the only option on AMD).
#if !defined(__HIPCC__)
// 512-thread warp-striped coalesced register top-k with __match_any_sync histogram dedup (100% bit-exact to
// block_topk_kernel): 16 KB SMEM histogram, 0 spills, 2-3 CTAs/SM for PER=8/16/24/32.
template <int PER, int MIN_BLK>
__global__ void __launch_bounds__(512, MIN_BLK)
block_topk_reg512_kernel(const float* __restrict__ scores, const int32_t* __restrict__ steps, int64_t max_blocks,
                         int64_t cap, int32_t* __restrict__ ids) {
    constexpr int NT = 512;
    constexpr int NWARPS = NT / 32;
    __shared__ int hist[NWARPS][256];
    __shared__ int s_warp[33];
    __shared__ int s_eq[NWARPS];
    __shared__ int s_digit, s_above;
    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (n_kv <= width) {
        for (int j = t; j < n_kv; j += NT) out[j] = j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int nb = n_bid + 1;
    const int w_tail = n_kv - n_bid * R;
    const int per = (nb + NT - 1) / NT;
    const int w0 = warp * (32 * per);
    const int w1 = (w0 + 32 * per < nb) ? (w0 + 32 * per) : nb;
    uint32_t key[PER];
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        if (w0 + j * 32 >= w1) break;
        const int b = w0 + j * 32 + lane;
        key[j] = (b < w1) ? order_key(sc[b]) : 0u;
    }
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
#pragma unroll
        for (int bin = lane; bin < 256; bin += 32) hist[warp][bin] = 0;
        __syncwarp();   // the zeroes land before any lane of this warp adds to hist[warp] (as block_topk_reg_kernel; __match_any_sync orders no memory)
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
#pragma unroll
        for (int j = 0; j < PER; ++j) {
            if (w0 + j * 32 >= w1) break;
            const int b = w0 + j * 32 + lane;
            const int w = b < w1 ? (b < n_bid ? R : w_tail) : 0;
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 700
            const int bin = (w > 0 && (key[j] & hi_mask) == (prefix & hi_mask)) ? (int) ((key[j] >> shift) & 255u) : -1;
            const unsigned same = __match_any_sync(0xffffffffu, bin);
            if (bin >= 0 && lane == __ffs(same) - 1) atomicAdd(&hist[warp][bin], __popc(same) * R);
            if (bin >= 0 && b == n_bid) atomicAdd(&hist[warp][bin], w_tail - R);
#else
            if (w > 0 && (key[j] & hi_mask) == (prefix & hi_mask)) atomicAdd(&hist[warp][(key[j] >> shift) & 255u], w);
#endif
        }
        __syncthreads();
        if (t < 256) {
            int s = 0;
#pragma unroll
            for (int w2 = 0; w2 < NWARPS; ++w2) s += hist[w2][t];
            hist[0][t] = s;
        }
        __syncthreads();
        int v = 0, x = 0;
        if (t < 256) {
            v = hist[0][255 - t];
            x = v;
#pragma unroll
            for (int o = 1; o < 32; o <<= 1) {
                const int y = __shfl_up_sync(0xffffffffu, x, o);
                if (lane >= o) x += y;
            }
            if (lane == 31) s_warp[warp] = x;
        }
        __syncthreads();
        if (t < 256) {
            int inc = x;
            for (int w2 = 0; w2 < warp; ++w2) inc += s_warp[w2];
            const int before = above + inc - v;
            if (before < width && (above + inc >= width || t == 255)) {
                s_digit = 255 - t;
                s_above = before;
            }
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int eq_budget = width - above;
    int gt = 0, eq = 0;
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        if (w0 + j * 32 >= w1) break;
        const int b = w0 + j * 32 + lane;
        const int w = b < w1 ? (b < n_bid ? R : w_tail) : 0;
        if (w == 0) continue;
        if (key[j] > thr) gt += w;
        else if (key[j] == thr) eq += w;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        gt += __shfl_xor_sync(0xffffffffu, gt, o);
        eq += __shfl_xor_sync(0xffffffffu, eq, o);
    }
    if (lane == 0) { s_warp[warp] = gt; s_eq[warp] = eq; }
    __syncthreads();
    if (t == 0) {
        int eb = 0, sb = 0;
        for (int w2 = 0; w2 < NWARPS; ++w2) {
            const int g2 = s_warp[w2], e2 = s_eq[w2];
            const int take = eq_budget - eb < 0 ? 0 : (eq_budget - eb > e2 ? e2 : eq_budget - eb);
            s_warp[w2] = sb;
            s_eq[w2] = eb;
            sb += g2 + take;
            eb += e2;
        }
    }
    __syncthreads();
    int run_sel = s_warp[warp], run_eq = s_eq[warp];
#pragma unroll
    for (int j = 0; j < PER; ++j) {
        if (w0 + j * 32 >= w1) break;
        const int b = w0 + j * 32 + lane;
        const int w = b < w1 ? (b < n_bid ? R : w_tail) : 0;
        const int my_gt = (w && key[j] > thr) ? w : 0;
        const int my_eq = (w && key[j] == thr) ? w : 0;
        if (__ballot_sync(0xffffffffu, (my_gt | my_eq) != 0) == 0u) continue;
        int pe = my_eq;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, pe, o);
            if (lane >= o) pe += y;
        }
        const int left = eq_budget - (run_eq + pe - my_eq);
        const int take = left < 0 ? 0 : (left > my_eq ? my_eq : left);
        const int my_sel = my_gt + take;
        int ps = my_sel;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, ps, o);
            if (lane >= o) ps += y;
        }
        int32_t* dst = out + run_sel + ps - my_sel;
        for (int c = 0; c < my_sel; ++c) dst[c] = b * R + c;
        run_eq += __shfl_sync(0xffffffffu, pe, 31);
        run_sel += __shfl_sync(0xffffffffu, ps, 31);
    }
}
#endif   // !__HIPCC__ (block_topk_reg512_kernel)
