// qsa: qsa_select_two_pass_w2_kernel.cuh - the single-pass W2 kernel

#pragma once

__global__ void __launch_bounds__(W2_T, 2)
tp_topk_singlepass_kernel(const float* __restrict__ scores, const int32_t* __restrict__ steps, int64_t max_blocks,
                          int64_t cap, int32_t* __restrict__ ids) {
#if !STRATA_SEL_SM80 || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL) || defined(STRATA_USE_SYCL)
    (void) scores; (void) steps; (void) max_blocks; (void) cap; (void) ids;
    __trap();
#else
    __shared__ __align__(16) W2Smem U;
    __shared__ uint32_t s_win[W2_MAX_WIN];   //  4,096 B
    __shared__ int s_h2[256];                //  1,024 B
    __shared__ int s_wscan[W2_WARPS];        //     64 B
    __shared__ int s_d0, s_above0, s_eq0, s_n_gt, s_n_cand, s_n_eq, s_digit, s_above;
    __shared__ uint32_t s_bmin, s_bmax;

    const int qi = (int) blockIdx.x;
    const int32_t* st = steps + (int64_t) qi * kStepCount;
    const int n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    const int width = st[kStepWidth];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (n_kv <= width) {
        int32_t* out = ids + (int64_t) qi * cap;
        for (int j = t; j < n_kv; j += W2_T) out[j] = j;
        return;
    }
    const float* sc = scores + (int64_t) qi * max_blocks;
    const int w_tail = n_kv - n_bid * R;
    const int nb_valid = w_tail > 0 ? (n_bid + 1) : n_bid;
    auto weight = [&](int b) -> int { return b < n_bid ? R : w_tail; };

    auto write_cells = [&](int32_t* out, int32_t b, int cnt, int off) {
        if (cnt == 4) {
            const int32_t base = b * R;
            int32_t* dst = out + off;
            const uintptr_t p = reinterpret_cast<uintptr_t>(dst);
            if ((p & 15u) == 0u) {
                *reinterpret_cast<int4*>(dst) = make_int4(base, base + 1, base + 2, base + 3);
                return;
            }
            if ((p & 7u) == 0u) {
                reinterpret_cast<int2*>(dst)[0] = make_int2(base, base + 1);
                reinterpret_cast<int2*>(dst)[1] = make_int2(base + 2, base + 3);
                return;
            }
        }
        for (int c = 0; c < cnt; ++c) out[off + c] = b * R + c;
    };

#pragma unroll
    for (int i = t; i < W2_BINS; i += W2_T) U.hist[i] = 0;
    __syncthreads();

    const bool reg_mode = (nb_valid <= W2_T * 16);
    uint32_t kreg[16];

    if (reg_mode) {
        const unsigned al = (unsigned) (reinterpret_cast<uintptr_t>(sc) & 15u);
        int zcnt = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int b = (j * W2_T + t) * 4;
            if (b + 3 < nb_valid) {
                float4 v;
                if (al == 0u) {
                    v = *reinterpret_cast<const float4*>(sc + b);
                } else if ((al & 7u) == 0u) {
                    const float2 v0 = *reinterpret_cast<const float2*>(sc + b);
                    const float2 v1 = *reinterpret_cast<const float2*>(sc + b + 2);
                    v = make_float4(v0.x, v0.y, v1.x, v1.y);
                } else {
                    v = make_float4(sc[b + 0], sc[b + 1], sc[b + 2], sc[b + 3]);
                }
                const uint32_t k0 = order_key(v.x);
                const uint32_t k1 = order_key(v.y);
                const uint32_t k2 = order_key(v.z);
                const uint32_t k3 = order_key(v.w);
                kreg[j * 4 + 0] = k0;
                kreg[j * 4 + 1] = k1;
                kreg[j * 4 + 2] = k2;
                kreg[j * 4 + 3] = k3;
                if (v.x == 0.0f) zcnt += R; else atomicAdd(&U.hist[k0 >> 20], R);
                if (v.y == 0.0f) zcnt += R; else atomicAdd(&U.hist[k1 >> 20], R);
                if (v.z == 0.0f) zcnt += R; else atomicAdd(&U.hist[k2 >> 20], R);
                if (v.w == 0.0f) zcnt += R; else atomicAdd(&U.hist[k3 >> 20], R);
            } else {
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    uint32_t kc = 0u;
                    if (b + c < nb_valid) {
                        const float vc = sc[b + c];
                        kc = order_key(vc);
                        if (vc == 0.0f) zcnt += R;
                        else atomicAdd(&U.hist[kc >> 20], R);
                    }
                    kreg[j * 4 + c] = kc;
                }
            }
        }
        if (zcnt > 0) atomicAdd(&U.hist[order_key(0.0f) >> 20], zcnt);
    } else {
        int lead = (int) (((16u - (unsigned) (reinterpret_cast<uintptr_t>(sc) & 15u)) >> 2) & 3u);
        if (lead > nb_valid) lead = nb_valid;
        const int n4 = (nb_valid - lead) >> 2;
        const int tail0 = lead + (n4 << 2);
        const float4* sc4 = reinterpret_cast<const float4*>(sc + lead);
        int zcnt = 0;
        if (t < lead) {
            const float v = sc[t];
            if (v == 0.0f) zcnt += R;
            else atomicAdd(&U.hist[order_key(v) >> 20], R);
        }
        for (int i = t; i < n4; i += W2_T) {
            const float4 v = sc4[i];
            if (v.x == 0.0f) zcnt += R; else atomicAdd(&U.hist[order_key(v.x) >> 20], R);
            if (v.y == 0.0f) zcnt += R; else atomicAdd(&U.hist[order_key(v.y) >> 20], R);
            if (v.z == 0.0f) zcnt += R; else atomicAdd(&U.hist[order_key(v.z) >> 20], R);
            if (v.w == 0.0f) zcnt += R; else atomicAdd(&U.hist[order_key(v.w) >> 20], R);
        }
        if (zcnt > 0) atomicAdd(&U.hist[order_key(0.0f) >> 20], zcnt);
        if (tail0 + t < nb_valid) atomicAdd(&U.hist[order_key(sc[tail0 + t]) >> 20], R);
    }
    if (t == 0 && w_tail > 0 && w_tail < R) {
        atomicAdd(&U.hist[order_key(sc[n_bid]) >> 20], w_tail - R);
    }
    __syncthreads();

    int local = 0;
    const int base_desc = (W2_BINS - 1) - 8 * t;
#pragma unroll
    for (int j = 0; j < 8; ++j) local += U.hist[base_desc - j];
    int x = local;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_wscan[warp] = x;
    __syncthreads();
    int prev = 0;
#pragma unroll
    for (int w2 = 0; w2 < W2_WARPS; ++w2) {
        if (w2 < warp) prev += s_wscan[w2];
    }
    const int before_t = prev + x - local;
    const int after_t = prev + x;
    if (before_t < width && (after_t >= width || t == W2_T - 1)) {
        int cum = before_t;
        int found = base_desc - 7;
        int found_before = cum;
        int found_cnt = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int bin = base_desc - j;
            const int cnt = U.hist[bin];
            if (cum + cnt >= width) {
                found = bin;
                found_before = cum;
                found_cnt = cnt;
                break;
            }
            cum += cnt;
        }
        s_d0 = found;
        s_above0 = found_before;
        s_eq0 = found_cnt;
    }
    __syncthreads();

    const uint32_t d0 = (uint32_t) s_d0;
    const bool fast_ok = (width <= 2048) && (s_eq0 <= W2_MAX_CAND * R);
    if (fast_ok) {
        if (t == 0) {
            s_n_gt = 0; s_n_cand = 0; s_n_eq = 0;
            s_bmin = 0xffffffffu; s_bmax = 0u;
        }
        __syncthreads();

        uint32_t p1_min = 0xffffffffu, p1_max = 0u;
        bool p1_hit = false;
        auto push_key = [&](int b, uint32_t k) {
            const uint32_t hi = k >> 20;
            if (hi > d0) {
                const int p = atomicAdd(&s_n_gt, 1);
                if (p < W2_MAX_WIN) s_win[p] = ((uint32_t) b << 3) | (uint32_t) weight(b);
            } else if (hi == d0) {
                if (k < p1_min) p1_min = k;
                if (k > p1_max) p1_max = k;
                p1_hit = true;
                const int p = atomicAdd(&s_n_cand, 1);
                if (p < W2_MAX_CAND) {
                    U.c.ckey[p] = k;
                    U.c.cidx[p] = (int32_t) b;
                }
            }
        };

        if (reg_mode) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int b = (j * W2_T + t) * 4;
                if (b < nb_valid) {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (b + c < nb_valid) push_key(b + c, kreg[j * 4 + c]);
                    }
                }
            }
        } else {
            int lead = (int) (((16u - (unsigned) (reinterpret_cast<uintptr_t>(sc) & 15u)) >> 2) & 3u);
            if (lead > nb_valid) lead = nb_valid;
            const int n4 = (nb_valid - lead) >> 2;
            const int tail0 = lead + (n4 << 2);
            const float4* sc4 = reinterpret_cast<const float4*>(sc + lead);
            if (t < lead) push_key(t, order_key(sc[t]));
            for (int i = t; i < n4; i += W2_T) {
                const float4 v = sc4[i];
                const int b = lead + (i << 2);
                push_key(b + 0, order_key(v.x));
                push_key(b + 1, order_key(v.y));
                push_key(b + 2, order_key(v.z));
                push_key(b + 3, order_key(v.w));
            }
            if (tail0 + t < nb_valid) push_key(tail0 + t, order_key(sc[tail0 + t]));
        }

        if (__ballot_sync(0xffffffffu, p1_hit) != 0u) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const uint32_t ym = __shfl_xor_sync(0xffffffffu, p1_min, o);
                const uint32_t yx = __shfl_xor_sync(0xffffffffu, p1_max, o);
                if (ym < p1_min) p1_min = ym;
                if (yx > p1_max) p1_max = yx;
            }
            if (lane == 0) {
                atomicMin(&s_bmin, p1_min);
                atomicMax(&s_bmax, p1_max);
            }
        }
        __syncthreads();

        const int above0 = s_above0;
        const int eq0 = s_eq0;
        const int n_cand = s_n_cand;
        if (n_cand <= W2_MAX_CAND && s_n_gt <= W2_MAX_WIN) {
            bool tie_all = false;
            uint32_t thr = 0u;
            int eq_budget = 0;
            if (n_cand > 0 && s_bmin <= s_bmax && s_bmin == s_bmax && above0 + eq0 >= width) {
                tie_all = true;
                thr = s_bmin;
                eq_budget = width - above0;
            }
            if (!tie_all) {
                uint32_t prefix = d0 << 20;
                int above = above0;
                const int shifts[3] = {12, 4, 0};
                const uint32_t masks[3] = {0xffu, 0xffu, 0x0fu};
                const uint32_t hi_masks[3] = {0xfff00000u, 0xfffff000u, 0xfffffff0u};
#pragma unroll
                for (int pass = 0; pass < 3; ++pass) {
                    const int sh = shifts[pass];
                    const uint32_t mk = masks[pass];
                    const uint32_t hmk = hi_masks[pass];
                    if (t < 256) s_h2[t] = 0;
                    if (t == 0) { s_bmin = 0xffffffffu; s_bmax = 0u; }
                    __syncthreads();
                    uint32_t lmin = 0xffffffffu, lmax = 0u;
                    bool hit = false;
                    for (int i = t; i < n_cand; i += W2_T) {
                        const uint32_t k = U.c.ckey[i];
                        if ((k & hmk) == prefix) {
                            atomicAdd(&s_h2[(k >> sh) & mk], weight(U.c.cidx[i]));
                            if (k < lmin) lmin = k;
                            if (k > lmax) lmax = k;
                            hit = true;
                        }
                    }
                    if (__ballot_sync(0xffffffffu, hit) != 0u) {
#pragma unroll
                        for (int o = 16; o > 0; o >>= 1) {
                            lmin = min(lmin, __shfl_xor_sync(0xffffffffu, lmin, o));
                            lmax = max(lmax, __shfl_xor_sync(0xffffffffu, lmax, o));
                        }
                        if (lane == 0) {
                            atomicMin(&s_bmin, lmin);
                            atomicMax(&s_bmax, lmax);
                        }
                    }
                    __syncthreads();
                    if (s_bmin <= s_bmax && s_bmin == s_bmax && above + s_h2[(s_bmin >> sh) & mk] >= width) {
                        prefix = s_bmin;
                        __syncthreads();
                        break;
                    }
                    int rbin = 0, v = 0, sx = 0;
                    if (t < 256) {
                        rbin = 255 - t;
                        v = s_h2[rbin];
                        sx = v;
#pragma unroll
                        for (int o = 1; o < 32; o <<= 1) {
                            const int sy = __shfl_up_sync(0xffffffffu, sx, o);
                            if (lane >= o) sx += sy;
                        }
                        if (lane == 31) s_wscan[warp] = sx;
                    }
                    __syncthreads();
                    if (t < 256) {
                        int inc = sx;
#pragma unroll
                        for (int w2 = 0; w2 < 8; ++w2) {
                            if (w2 < warp) inc += s_wscan[w2];
                        }
                        const int bef = above + inc - v;
                        if (bef < width && (above + inc >= width || t == 255)) {
                            s_digit = rbin;
                            s_above = bef;
                        }
                    }
                    __syncthreads();
                    prefix |= ((uint32_t) s_digit << sh);
                    above = s_above;
                }
                thr = prefix;
                eq_budget = width - above;
                for (int i = t; i < n_cand; i += W2_T) {
                    const uint32_t k = U.c.ckey[i];
                    if (k > thr) {
                        const int p = atomicAdd(&s_n_gt, 1);
                        if (p < W2_MAX_WIN) s_win[p] = ((uint32_t) U.c.cidx[i] << 3) | (uint32_t) weight(U.c.cidx[i]);
                    } else if (k == thr) {
                        atomicAdd(&s_n_eq, 1);
                    }
                }
                __syncthreads();
            }

            const int n_gt_all = s_n_gt;
            const int n_eq_all = tie_all ? n_cand : s_n_eq;
            if (n_gt_all + n_eq_all <= W2_MAX_WIN) {
                if (n_eq_all == 1 && eq_budget > 0) {
                    if (tie_all) {
                        if (t == 0) {
                            const int32_t b = U.c.cidx[0];
                            const int w = weight(b);
                            const int tk = eq_budget < w ? eq_budget : w;
                            s_win[n_gt_all] = ((uint32_t) b << 3) | (uint32_t) tk;
                            s_n_gt = n_gt_all + 1;
                        }
                        __syncthreads();
                    } else {
                        for (int i = t; i < n_cand; i += W2_T) {
                            if (U.c.ckey[i] == thr) {
                                const int32_t b = U.c.cidx[i];
                                const int w = weight(b);
                                const int tk = eq_budget < w ? eq_budget : w;
                                s_win[n_gt_all] = ((uint32_t) b << 3) | (uint32_t) tk;
                            }
                        }
                        __syncthreads();
                        if (t == 0) s_n_gt = n_gt_all + 1;
                        __syncthreads();
                    }
                } else if (n_eq_all > 1 && eq_budget > 0) {
                    if (tie_all) {
                        for (int i = t; i < n_eq_all; i += W2_T) {
                            const int32_t b = U.c.cidx[i];
                            s_win[n_gt_all + i] = ((uint32_t) b << 3) | (uint32_t) weight(b);
                        }
                        __syncthreads();
                    } else {
                        __syncthreads();
                        if (t == 0) s_n_eq = 0;
                        __syncthreads();
                        for (int i = t; i < n_cand; i += W2_T) {
                            if (U.c.ckey[i] == thr) {
                                const int p = atomicAdd(&s_n_eq, 1);
                                const int32_t b = U.c.cidx[i];
                                s_win[n_gt_all + p] = ((uint32_t) b << 3) | (uint32_t) weight(b);
                            }
                        }
                        __syncthreads();
                    }
                    int eq_p2 = 1;
                    while (eq_p2 < n_eq_all) eq_p2 <<= 1;
                    for (int i = t; i < eq_p2; i += W2_T) {
                        U.c.ckey[i] = (i < n_eq_all) ? s_win[n_gt_all + i] : 0xffffffffu;
                    }
                    __syncthreads();
                    w2_bitonic_sort_u32(U.c.ckey, eq_p2, t, W2_T);
                    if (t == 0) {
                        int rem = eq_budget;
                        int added = 0;
                        for (int i = 0; i < n_eq_all && rem > 0; ++i) {
                            const uint32_t entry = U.c.ckey[i];
                            const int w = (int) (entry & 7u);
                            const int tk = rem < w ? rem : w;
                            s_win[n_gt_all + added] = (entry & ~7u) | (uint32_t) tk;
                            rem -= tk;
                            ++added;
                        }
                        s_n_gt = n_gt_all + added;
                    }
                    __syncthreads();
                }

                const int n_win = s_n_gt;
                int win_p2 = 1;
                while (win_p2 < n_win) win_p2 <<= 1;
                if (win_p2 < 2) win_p2 = 2;
                for (int i = n_win + t; i < win_p2; i += W2_T) s_win[i] = 0xffffffffu;
                __syncthreads();
                w2_bitonic_sort_u32(s_win, win_p2, t, W2_T);

                int c0 = (t < n_win) ? (int) (s_win[t] & 7u) : 0;
                int c1 = (t + W2_T < n_win) ? (int) (s_win[t + W2_T] & 7u) : 0;
                int p0 = c0;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int y = __shfl_up_sync(0xffffffffu, p0, o);
                    if (lane >= o) p0 += y;
                }
                if (lane == 31) s_wscan[warp] = p0;
                __syncthreads();
                int wp0 = 0;
#pragma unroll
                for (int w2 = 0; w2 < W2_WARPS; ++w2) {
                    if (w2 < warp) wp0 += s_wscan[w2];
                }
                const int off0 = wp0 + p0 - c0;
                const int tot0 = wp0 + p0;
                if (t == W2_T - 1) s_above = tot0;
                __syncthreads();
                const int base1 = s_above;
                int32_t* out = ids + (int64_t) qi * cap;
                if (t < n_win) {
                    const int32_t b = (int32_t) (s_win[t] >> 3);
                    write_cells(out, b, c0, off0);
                }
                if (n_win > W2_T) {
                    int p1 = c1;
#pragma unroll
                    for (int o = 1; o < 32; o <<= 1) {
                        const int y = __shfl_up_sync(0xffffffffu, p1, o);
                        if (lane >= o) p1 += y;
                    }
                    if (lane == 31) s_wscan[warp] = p1;
                    __syncthreads();
                    int wp1 = 0;
#pragma unroll
                    for (int w2 = 0; w2 < W2_WARPS; ++w2) {
                        if (w2 < warp) wp1 += s_wscan[w2];
                    }
                    const int off1 = base1 + wp1 + p1 - c1;
                    if (t + W2_T < n_win) {
                        const int32_t b = (int32_t) (s_win[t + W2_T] >> 3);
                        write_cells(out, b, c1, off1);
                    }
                }
                return;
            }
        }
    }

    // Exact streaming fallback for degenerate distributions.
    uint32_t prefix = d0 << 20;
    int above = s_above0;
    const int f_shifts[3] = {12, 4, 0};
    const uint32_t f_masks[3] = {0xffu, 0xffu, 0x0fu};
    const uint32_t f_hmasks[3] = {0xfff00000u, 0xfffff000u, 0xfffffff0u};
    for (int pass = 0; pass < 3; ++pass) {
        const int sh = f_shifts[pass];
        const uint32_t mk = f_masks[pass];
        const uint32_t hmk = f_hmasks[pass];
        if (t < 256) s_h2[t] = 0;
        if (t == 0) { s_bmin = 0xffffffffu; s_bmax = 0u; }
        __syncthreads();
        uint32_t lmin = 0xffffffffu, lmax = 0u;
        bool hit = false;
        for (int b = t; b < nb_valid; b += W2_T) {
            const uint32_t k = order_key(sc[b]);
            if ((k & hmk) == prefix) {
                atomicAdd(&s_h2[(k >> sh) & mk], weight(b));
                if (k < lmin) lmin = k;
                if (k > lmax) lmax = k;
                hit = true;
            }
        }
        if (__ballot_sync(0xffffffffu, hit) != 0u) {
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
        __syncthreads();
        if (s_bmin <= s_bmax && s_bmin == s_bmax && above + s_h2[(s_bmin >> sh) & mk] >= width) {
            prefix = s_bmin;
            __syncthreads();
            break;
        }
        if (t == 0) {
            int cum = above, d = (int) mk;
            for (; d > 0; --d) {
                if (cum + s_h2[d] >= width) break;
                cum += s_h2[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= ((uint32_t) s_digit << sh);
        above = s_above;
    }
    const uint32_t thr = prefix;
    const int eq_budget = width - above;
    const int per = (nb_valid + W2_T - 1) / W2_T;
    const int w0 = warp * 32 * per;
    int gt = 0, eq = 0;
    for (int b = w0 + lane; b < nb_valid && b < w0 + 32 * per; b += 32) {
        const uint32_t k = order_key(sc[b]);
        const int w = weight(b);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        gt += __shfl_xor_sync(0xffffffffu, gt, o);
        eq += __shfl_xor_sync(0xffffffffu, eq, o);
    }
    if (lane == 0) { s_h2[warp] = gt; s_h2[32 + warp] = eq; }
    __syncthreads();
    if (t == 0) {
        int eb = 0, sb = 0;
        for (int w2 = 0; w2 < W2_WARPS; ++w2) {
            const int g2 = s_h2[w2], e2 = s_h2[32 + w2];
            const int take = eq_budget - eb < 0 ? 0 : (eq_budget - eb > e2 ? e2 : eq_budget - eb);
            s_h2[w2] = sb;
            s_h2[32 + w2] = eb;
            sb += g2 + take;
            eb += e2;
        }
    }
    __syncthreads();
    int run_sel = s_h2[warp], run_eq = s_h2[32 + warp];
    int32_t* out = ids + (int64_t) qi * cap;
    for (int r0 = w0; r0 < nb_valid && r0 < w0 + 32 * per; r0 += 32) {
        const int b = r0 + lane;
        const int w = b < nb_valid ? weight(b) : 0;
        const uint32_t k = w ? order_key(sc[b]) : 0u;
        const int my_gt = (w && k > thr) ? w : 0, my_eq = (w && k == thr) ? w : 0;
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
        for (int c = 0; c < my_sel; ++c) dst[c] = (int32_t) (b * R + c);
        run_eq += __shfl_sync(0xffffffffu, pe, 31);
        run_sel += __shfl_sync(0xffffffffu, ps, 31);
    }
#endif
}

// STRATA_SELECT_F16_EXACT=1 Pass 1: block_scores_tc_v2_f16_kernel<false> (TCF_QT=32, m16n8k16 FP16, XOR-swizzled sK,
// STS.64 epilogue) plus clearing the 16-query fallback tile flags before the early-exit check.
