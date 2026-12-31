// qsa: the LSA indexer (PR 3.2) - latent-select scoring kernels in their own anonymous namespace

#pragma once

#if !defined(__HIPCC__)
#pragma unroll
        for (int hh = 0; hh < IDX_HEADS; ++hh) {
            const float4 q4 = *reinterpret_cast<const float4*>(q + hh * IDX_DIM);
            float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
            score += d > 0.0f ? d : 0.0f;
        }
        if (lane == 0) {
            if (n_kv % R != 0) score += 1e9f;
            sc[n_bid] = score;
            s_tail_score = score;
        }
    }

    if (qi == 0 && t == 0) atomicAdd(&g_tp_stats[tp::kStCalls], 1ull);
    if (n_kv <= width) {
        if (t == 0) {
            mode[qi] = 0;
            win_cnt[qi] = 0;
            win_cells[qi] = 0;
            band_cnt[qi] = 0;
            atomicAdd(&g_tp_stats[tp::kStIdentity], 1ull);
        }
        return;
    }

    {   // 1. Query head norm sums a = sum_h |qf_h|, c = sum_h |r_{q,h}| rounded up + |q| <= 65504 finite guard.
        const int q_off = (warp >> 1) * IDX_DIM + (warp & 1) * 64 + lane * 2;
        const float2 qv = *reinterpret_cast<const float2*>(q_idx + qi * IDX_HEADS * IDX_DIM + q_off);
        bool qbad = false;
        if constexpr (Fp32Norm) {
            float sf = 0.0f, sd = 0.0f;
            auto accum_q = [&](float x) {
                if (!(fabsf(x) <= tp::kF16MaxFinite)) {
                    qbad = true;
                } else {
                    const float xh = __uint_as_float(tf32_hi(x));
                    const float xl = __uint_as_float(tf32_hi(x - xh));
                    const float xf = f16_rn_dev(x);
                    const float d_lo = __fadd_rd(__fsub_rd(xh, xf), xl);
                    const float d_hi = __fadd_ru(__fsub_ru(xh, xf), xl);
                    const float dq = fmaxf(fmaxf(fabsf(d_lo), fabsf(d_hi)), fabsf(xl));
                    sf = __fmaf_ru(xf, xf, sf);
                    sd = __fmaf_ru(dq, dq, sd);
                }
            };
            accum_q(qv.x);
            accum_q(qv.y);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                sf = __fadd_ru(sf, __shfl_xor_sync(0xffffffffu, sf, o));
                sd = __fadd_ru(sd, __shfl_xor_sync(0xffffffffu, sd, o));
            }
            qbad = __any_sync(0xffffffffu, qbad);
            if (lane == 0) { u.s1f.hn[warp][0] = sf; u.s1f.hn[warp][1] = sd; u.s1f.qbad[warp] = qbad ? 1 : 0; }
            if (t == 0) {
                s_n = 0; s_bad = 0; s_wcnt = 0; s_wcells = 0; s_bcnt = 0; s_res_cnt = 0; s_tover = 0;
            }
            __syncthreads();
            if (t == 0) {
                int qb = 0;
                for (int w = 0; w < TPB_BAND / 32; ++w) qb |= u.s1f.qbad[w];
                if (qb != 0) {
                    s_P = tp_inf();
                    s_Q = tp_inf();
                } else {
                    float a = 0.0f, c = 0.0f;
                    for (int hh = 0; hh < IDX_HEADS; ++hh) {
                        const float ef = __fadd_ru(u.s1f.hn[2 * hh][0], u.s1f.hn[2 * hh + 1][0]);
                        const float ed = __fadd_ru(u.s1f.hn[2 * hh][1], u.s1f.hn[2 * hh + 1][1]);
                        a = __fadd_ru(a, __fsqrt_ru(ef));
                        c = __fadd_ru(c, __fsqrt_ru(ed));
                    }
                    float P = 0.0f, Q = 0.0f;
                    tp::coefficients_f16_f32_ru(a, c, P, Q);
                    s_P = P;
                    s_Q = Q;
                }
            }
            __syncthreads();
        } else {
            double sf = 0.0, sd = 0.0;
            auto accum_q = [&](float x) {
                if (!(fabsf(x) <= tp::kF16MaxFinite)) {
                    qbad = true;
                } else {
                    const float xh = __uint_as_float(tf32_hi(x));
                    const float xl = __uint_as_float(tf32_hi(x - xh));
                    const float xf = f16_rn_dev(x);
                    const double dq = fmax(fabs(((double) xh - (double) xf) + (double) xl), fabs((double) xl));
                    sf = __dadd_ru(sf, __dmul_ru((double) xf, (double) xf));
                    sd = __dadd_ru(sd, __dmul_ru(dq, dq));
                }
            };
            accum_q(qv.x);
            accum_q(qv.y);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                sf = __dadd_ru(sf, __shfl_xor_sync(0xffffffffu, sf, o));
                sd = __dadd_ru(sd, __shfl_xor_sync(0xffffffffu, sd, o));
            }
            qbad = __any_sync(0xffffffffu, qbad);
            if (lane == 0) { u.s1.hn[warp][0] = sf; u.s1.hn[warp][1] = sd; u.s1.qbad[warp] = qbad ? 1 : 0; }
            if (t == 0) {
                s_n = 0; s_bad = 0; s_wcnt = 0; s_wcells = 0; s_bcnt = 0; s_res_cnt = 0; s_tover = 0;
            }
            __syncthreads();
            if (t == 0) {
                int qb = 0;
                for (int w = 0; w < TPB_BAND / 32; ++w) qb |= u.s1.qbad[w];
                if (qb != 0) {
                    s_P = tp_inf();
                    s_Q = tp_inf();
                } else {
                    double a = 0.0, c = 0.0;
                    for (int hh = 0; hh < IDX_HEADS; ++hh) {
                        const double ef = __dadd_ru(u.s1.hn[2 * hh][0], u.s1.hn[2 * hh + 1][0]);
                        const double ed = __dadd_ru(u.s1.hn[2 * hh][1], u.s1.hn[2 * hh + 1][1]);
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
    }

    const float P = s_P, Q = s_Q;
    const int64_t nb = n_bid + 1;
    const int w_tail = (int) (n_kv - n_bid * R);
    bool full = !(P <= tp::kMaxEps && Q <= tp::kMaxEps) || (n_bid >= max_blocks) || (SmallBlk && n_bid > 65535);
    uint32_t Fk = 0u;
    if (!full && nb > tp::kCandCap) {   // 2. Strided sample lower-bound floor Fk (24-bit, 3 passes of 8-bit).
        int64_t stride = tp::kSampleStride;
        while ((nb + stride - 1) / stride > tp::kCandCap) stride *= 2;
        const int ns = (int) ((nb + stride - 1) / stride);
        for (int i = t; i < ns; i += TPB_BAND) {
            const int64_t b = (int64_t) i * stride;
            uint32_t k = 0u;
            if (b < n_bid) {
                float lo, hi, e;
                const uint32_t kp = (AnyOpt && f16_fast) ? __ldg(kn_bf16 + b) : kn_bf16[b];
                if (tp_interval(sc[b], unpack_kn_bf16_dev(kp), P, Q, lo, hi, e)) k = order_key(lo);
            } else if (w_tail > 0) {
                const float s = s_tail_score;
                if (fabsf(s) <= FLT_MAX) k = order_key(s);
            }
            c_lo[i] = k;
        }
        __syncthreads();
        const int ks = (int) (2 * ((width + R * stride - 1) / (R * stride)) + 16);
        Fk = tp_select_8bit<3, BlkT, AnyOpt>(c_lo, c_blk, ns, ks < ns ? ks : ns, true, n_bid, w_tail, u.hist, s_wscan,
                                             s_digit, s_above, s_bmin, s_bmax, tie_fast);
    }

    uint32_t* my_cand_hi = cand_hi + qi * tp::kCandCap;
    int wf = 0;
    bool bad = false;
    if (!full) {   // 3. Vectorized float4+uint4 scan over [0, n_bid) + exact tail block n_bid.
        const uintptr_t addr = reinterpret_cast<uintptr_t>(sc);
        int64_t lead = (int64_t) (((16u - (unsigned) (addr & 15u)) >> 2) & 3u);
        if (lead > n_bid) lead = n_bid;
        const int64_t n4 = (n_bid - lead) >> 2;
        const int64_t tail0 = lead + (n4 << 2);
        const float4* sc4 = reinterpret_cast<const float4*>(sc + lead);
        const uint4* kn4 = (lead == 0) ? reinterpret_cast<const uint4*>(kn_bf16) : nullptr;

        if (t < lead) {
            float lo, hi, e;
            const uint32_t kp = (AnyOpt && f16_fast) ? __ldg(kn_bf16 + t) : kn_bf16[t];
            if (!tp_interval(sc[t], unpack_kn_bf16_dev(kp), P, Q, lo, hi, e)) {
                bad = true;
            } else {
                const uint32_t lk = order_key(lo), uk = order_key(hi);
                if (lk >= Fk) wf += R;
                if (uk >= Fk) {
                    const int pos = atomicAdd(&s_n, 1);
                    if (pos < tp::kCandCap) { c_lo[pos] = lk; c_blk[pos] = static_cast<BlkT>(t); my_cand_hi[pos] = uk; }
                }
            }
        }
        for (int64_t i0 = 0; i0 < n4; i0 += TPB_BAND) {
            const int64_t i = i0 + t;
            unsigned keep_mask = 0u;
            int64_t b0 = 0;
            uint32_t lk0 = 0u, lk1 = 0u, lk2 = 0u, lk3 = 0u;
            uint32_t uk0 = 0u, uk1 = 0u, uk2 = 0u, uk3 = 0u;
            if (i < n4) {
                const float4 sv = (AnyOpt && f16_fast) ? __ldcs(sc4 + i) : sc4[i];
                b0 = lead + (i << 2);
                uint4 kv;
                if constexpr (AnyOpt) {
                    if (f16_fast) {
                        if (lead == 0) {
                            kv = __ldg(kn4 + i);
                        } else if (lead == 2) {
                            // Odd rows when max_blocks % 4 == 2 (e.g. 65538): kn_bf16 + b0 is 8B-aligned -> 2x LDG.64.
                            const uint2 k0 = __ldg(reinterpret_cast<const uint2*>(kn_bf16 + b0));
                            const uint2 k1 = __ldg(reinterpret_cast<const uint2*>(kn_bf16 + b0 + 2));
                            kv = make_uint4(k0.x, k0.y, k1.x, k1.y);
                        } else {
                            kv = make_uint4(__ldg(kn_bf16 + b0), __ldg(kn_bf16 + b0 + 1),
                                            __ldg(kn_bf16 + b0 + 2), __ldg(kn_bf16 + b0 + 3));
                        }
                    } else {
                        kv = (lead == 0)
                                 ? kn4[i]
                                 : make_uint4(kn_bf16[b0], kn_bf16[b0 + 1], kn_bf16[b0 + 2], kn_bf16[b0 + 3]);
                    }
                } else {
                    kv = (lead == 0)
                             ? kn4[i]
                             : make_uint4(kn_bf16[b0], kn_bf16[b0 + 1], kn_bf16[b0 + 2], kn_bf16[b0 + 3]);
                }
                auto eval_lane = [&](float s_val, uint32_t k_val, unsigned bit, uint32_t& lk_out, uint32_t& uk_out) {
                    float lo, hi, e;
                    if (!tp_interval(s_val, unpack_kn_bf16_dev(k_val), P, Q, lo, hi, e)) {
                        bad = true;
                    } else {
                        const uint32_t lk = order_key(lo), uk = order_key(hi);
                        if (lk >= Fk) wf += R;
                        if (uk >= Fk) {
                            lk_out = lk;
                            uk_out = uk;
                            keep_mask |= bit;
                        }
                    }
                };
                eval_lane(sv.x, kv.x, 1u, lk0, uk0);
                eval_lane(sv.y, kv.y, 2u, lk1, uk1);
                eval_lane(sv.z, kv.z, 4u, lk2, uk2);
                eval_lane(sv.w, kv.w, 8u, lk3, uk3);
            }
            if (__any_sync(0xffffffffu, keep_mask != 0u)) {
                const int my_cnt = __popc(keep_mask);
                int ps = my_cnt;
#pragma unroll
                for (int o = 1; o < 32; o <<= 1) {
                    const int y = __shfl_up_sync(0xffffffffu, ps, o);
                    if (lane >= o) ps += y;
                }
                const int wtot = __shfl_sync(0xffffffffu, ps, 31);
                int wbase = 0;
                if (lane == 0) wbase = atomicAdd(&s_n, wtot);
                wbase = __shfl_sync(0xffffffffu, wbase, 0);
                int pos = wbase + ps - my_cnt;
                auto emit_lane = [&](unsigned bit, int64_t b_idx, uint32_t lk, uint32_t uk) {
                    if (keep_mask & bit) {
                        if (pos < tp::kCandCap) {
                            c_lo[pos] = lk;
                            c_blk[pos] = static_cast<BlkT>(b_idx);
                            my_cand_hi[pos] = uk;
                        }
                        ++pos;
                    }
                };
                emit_lane(1u, b0 + 0, lk0, uk0);
                emit_lane(2u, b0 + 1, lk1, uk1);
                emit_lane(4u, b0 + 2, lk2, uk2);
                emit_lane(8u, b0 + 3, lk3, uk3);
            }
        }
        if (tail0 + t < n_bid) {
            const int64_t b = tail0 + t;
            float lo, hi, e;
            const uint32_t kp = (AnyOpt && f16_fast) ? __ldg(kn_bf16 + b) : kn_bf16[b];
            if (!tp_interval(sc[b], unpack_kn_bf16_dev(kp), P, Q, lo, hi, e)) {
                bad = true;
            } else {
                const uint32_t lk = order_key(lo), uk = order_key(hi);
                if (lk >= Fk) wf += R;
                if (uk >= Fk) {
                    const int pos = atomicAdd(&s_n, 1);
                    if (pos < tp::kCandCap) { c_lo[pos] = lk; c_blk[pos] = static_cast<BlkT>(b); my_cand_hi[pos] = uk; }
                }
            }
        }
        if (t == 0 && w_tail > 0) {
            const float s = s_tail_score;
            if (!(fabsf(s) <= FLT_MAX)) {
                bad = true;
            } else {
                const uint32_t lk = order_key(s);
                if (lk >= Fk) {
                    wf += w_tail;
                    const int pos = atomicAdd(&s_n, 1);
                    if (pos < tp::kCandCap) {
                        c_lo[pos] = lk;
                        c_blk[pos] = static_cast<BlkT>(n_bid);
                        my_cand_hi[pos] = lk;
                    }
                }
            }
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) wf += __shfl_xor_sync(0xffffffffu, wf, o);
    bad = __any_sync(0xffffffffu, bad);
    if (lane == 0) { u.wf[warp] = wf; if (bad) s_bad = 1; }
    __syncthreads();
    if (t == 0) {
        int W = 0;
        for (int w = 0; w < TPB_BAND / 32; ++w) W += u.wf[w];
        s_wsum = W;
    }
    __syncthreads();
    const int n = s_n;
    full = full || s_bad != 0 || n > tp::kCandCap || s_wsum < width;
    if (!full) {
        // 4. Exact 32-bit bracket [tlo_k, thi_k], zero random gathers.
        const uint32_t tlo_k = tp_select_8bit<4, BlkT, AnyOpt>(c_lo, c_blk, n, (int) width, false, n_bid, w_tail,
                                                               u.hist, s_wscan, s_digit, s_above, s_bmin, s_bmax,
                                                               tie_fast);
        const uint32_t thi_k = tp_select_8bit<4, BlkT, AnyOpt>(my_cand_hi, c_blk, n, (int) width, false, n_bid, w_tail,
                                                               u.hist, s_wscan, s_digit, s_above, s_bmin, s_bmax,
                                                               tie_fast);
        // 5. Partition candidates into definite winners W (L > thi_k), band B (L <= thi_k && U >= tlo_k), and losers.
        int32_t* my_win = win_blk + qi * tp::kWinCap;
        int32_t* my_band = band_blk + qi * tp::kBandCap;
        uint32_t* my_mask = tile_mask + (int64_t) t16 * mask_words;
        int32_t* my_ublk = tile_ublk + (int64_t) t16 * tp::kTileUnionCap;
        for (int i0 = 0; i0 < n; i0 += TPB_BAND) {
            const int i = i0 + t;
            bool is_win = false, is_band = false;
            int32_t b = 0;
            int w = 0;
            if (i < n) {
                b = (int32_t) c_blk[i];
                w = (b < n_bid) ? R : w_tail;
                const uint32_t lk = c_lo[i];
                const uint32_t uk = my_cand_hi[i];
                if (lk > thi_k) is_win = true;
                else if (uk >= tlo_k) is_band = true;
            }
            const unsigned wm = __ballot_sync(0xffffffffu, is_win);
            if (wm != 0u) {
                int wsum = is_win ? w : 0;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) wsum += __shfl_xor_sync(0xffffffffu, wsum, o);
                int wb = 0;
                if (lane == 0) {
                    wb = atomicAdd(&s_wcnt, __popc(wm));
                    atomicAdd(&s_wcells, wsum);
                }
                wb = __shfl_sync(0xffffffffu, wb, 0);
                if (is_win) {
                    const int p = wb + __popc(wm & ((1u << lane) - 1u));
                    if (p < tp::kWinCap) my_win[p] = b;
                }
            }
            const unsigned bm = __ballot_sync(0xffffffffu, is_band);
            if (bm != 0u) {
                const unsigned rm = __ballot_sync(0xffffffffu, is_band && b < n_bid);
                int bb = 0;
                if (lane == 0) {
                    bb = atomicAdd(&s_bcnt, __popc(bm));
                    if (rm != 0u) atomicAdd(&s_res_cnt, __popc(rm));
                }
                bb = __shfl_sync(0xffffffffu, bb, 0);
                if (is_band) {
                    const int p = bb + __popc(bm & ((1u << lane) - 1u));
                    if (p < tp::kBandCap) my_band[p] = b;
                    if (b < n_bid) {
                        const uint32_t bit = 1u << (b & 31);
                        const uint32_t old = atomicOr(&my_mask[b >> 5], bit);
                        if ((old & bit) == 0u) {
                            const int up = atomicAdd(&tile_ucnt[t16], 1);
                            if (up < tp::kTileUnionCap) my_ublk[up] = b;
                            else atomicOr(&s_tover, 1);
                        }
                    }
                }
            }
        }
        __syncthreads();
    }
    if (t == 0) {
        if (s_tover != 0) {
            if (atomicExch(&tiles[t16], 1) == 0) atomicAdd(&g_tp_stats[tp::kStFullTiles], 1ull);
        }
        if (!full && (s_wcnt > tp::kWinCap || s_bcnt > tp::kBandCap || s_wcells >= width || s_bcnt == 0)) full = true;
        atomicAdd(&g_tp_stats[tp::kStQueries], 1ull);
        atomicAdd(&g_tp_stats[tp::kStBlocks], (unsigned long long) n_bid);
        if (full) {
            mode[qi] = 2;
            win_cnt[qi] = 0;
            win_cells[qi] = 0;
            band_cnt[qi] = 0;
            if (atomicExch(&tiles[t16], 1) == 0) atomicAdd(&g_tp_stats[tp::kStFullTiles], 1ull);
            atomicAdd(&g_tp_stats[tp::kStFull], 1ull);
        } else {
            win_cnt[qi] = s_wcnt;
            win_cells[qi] = s_wcells;
            band_cnt[qi] = s_bcnt;
            qc[qi] = make_float2(P, Q);
            mode[qi] = 1;
            atomicAdd(&g_tp_stats[tp::kStBand], (unsigned long long) s_res_cnt);
            atomicMax(&g_tp_stats[tp::kStBandMax], (unsigned long long) s_res_cnt);
            atomicAdd(&g_tp_stats[tp::kStCand], (unsigned long long) n);
            atomicMax(&g_tp_stats[tp::kStCandMax], (unsigned long long) n);
        }
    }
}

// STRATA_SELECT_F16_EXACT=2|3 Pass 3: batched 16-query-tile exact 3xTF32 rescorer (block_scores_tc_v2_kernel inner
// loop: 1 warp = 1 head, qv in registers, float4 coalesced pooled loads into XOR-swizzled uint2 sK[32][64], 2D
// load-balanced grid).  Handles BOTH deduplicated union-band blocks (tiles[t16] == 0) AND full-tile fallback
// (tiles[t16] != 0 || tile_ucnt[t16] > kTileUnionCap) in one kernel, eliminating tp_full_kernel launches completely.
// Fast=true (STRATA_SELECT_F16_FAST=1): SmemTcV2Clean (+0 B SMEM), 1-way rotated STS.128 on sK (TC-1), 1-way float2
// STS.64 on red (TC-2), __ldg on pooled, and skips redundant initial barrier (0-ULP bit-exact).
template <bool Fast = false>
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__global__ void __launch_bounds__(128, 3)
#else
__global__ void __launch_bounds__(128, 2)
#endif
tp_rescore_tile16_v2_kernel(const float* __restrict__ pooled, const float* __restrict__ q_idx,
                            const int32_t* __restrict__ steps, int64_t nq, int64_t max_blocks,
                            const int* __restrict__ tiles, const int* __restrict__ tile_ucnt,
                            const int32_t* __restrict__ tile_ublk, float* __restrict__ out) {
#if !STRATA_SEL_SM80
    (void) pooled; (void) q_idx; (void) steps; (void) nq; (void) max_blocks;
    (void) tiles; (void) tile_ucnt; (void) tile_ublk; (void) out;
    __trap();
#else
    using SmemT = typename std::conditional<Fast, SmemTcV2Clean, SmemTcV2>::type;
    __shared__ __align__(16) SmemT U;
    __shared__ int32_t s_blk[TC_NB];
    const int t = threadIdx.x, lane = t & 31, h = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int t16 = (int) blockIdx.x;
    const int64_t q0 = (int64_t) t16 * TC_QT;
    const int my_nbid = (lane < TC_QT && q0 + lane < nq) ? steps[(q0 + lane) * kStepCount + kStepNBid] : 0;
    int hi_nbid = my_nbid;
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, o));
    hi_nbid = __shfl_sync(0xffffffffu, hi_nbid, 0);

    const int ucnt = tile_ucnt[t16];
    const bool is_full = (tiles[t16] != 0) || (ucnt > tp::kTileUnionCap);
    const int64_t hi_lim = (int64_t) hi_nbid < max_blocks ? (int64_t) hi_nbid : max_blocks;
    const int64_t n_todo = is_full ? hi_lim : (int64_t) ucnt;
    const int64_t c_first = (int64_t) blockIdx.y * TC_NB;
    if (c_first >= n_todo || hi_lim <= 0) return;

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    float qv[16][4];
    {
        const bool r0 = q0 + gid < nq, r1 = q0 + gid + 8 < nq;
        const float* qa = q_idx + (r0 ? q0 + gid : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM + tig;
        const float* qb = q_idx + (r1 ? q0 + gid + 8 : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM + tig;
#pragma unroll
        for (int s = 0; s < 16; ++s) {
            qv[s][0] = r0 ? qa[8 * s] : 0.f;
            qv[s][1] = r1 ? qb[8 * s] : 0.f;
            qv[s][2] = r0 ? qa[8 * s + 4] : 0.f;
            qv[s][3] = r1 ? qb[8 * s + 4] : 0.f;
        }
    }
#else
    uint32_t qh[16][4], ql[16][4];
    {
        const bool r0 = q0 + gid < nq, r1 = q0 + gid + 8 < nq;
        const float* qa = q_idx + (r0 ? q0 + gid : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM + tig;
        const float* qb = q_idx + (r1 ? q0 + gid + 8 : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM + tig;
#pragma unroll
        for (int s = 0; s < 16; ++s) {
            const float f0 = r0 ? qa[8 * s] : 0.f;
            const float f1 = r1 ? qb[8 * s] : 0.f;
            const float f2 = r0 ? qa[8 * s + 4] : 0.f;
            const float f3 = r1 ? qb[8 * s + 4] : 0.f;
            qh[s][0] = tf32_hi(f0); ql[s][0] = tf32_hi(f0 - __uint_as_float(qh[s][0]));
            qh[s][1] = tf32_hi(f1); ql[s][1] = tf32_hi(f1 - __uint_as_float(qh[s][1]));
            qh[s][2] = tf32_hi(f2); ql[s][2] = tf32_hi(f2 - __uint_as_float(qh[s][2]));
            qh[s][3] = tf32_hi(f3); ql[s][3] = tf32_hi(f3 - __uint_as_float(qh[s][3]));
        }
    }
#endif

    const int32_t* my_ublk = tile_ublk + (int64_t) t16 * tp::kTileUnionCap;
    const int64_t stride_blk = (int64_t) gridDim.y * TC_NB;
    for (int64_t c0 = c_first; c0 < n_todo; c0 += stride_blk) {
        if (!Fast || c0 != c_first) __syncthreads();
        if (t < TC_NB) {
            const int64_t idx = c0 + t;
            s_blk[t] = (idx < n_todo) ? (is_full ? (int32_t) idx : my_ublk[idx]) : -1;
        }
        float acc[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#pragma unroll
#else
#pragma unroll 1
#endif
            for (int i = t; i < TC_NB * (TC2_BK / 4); i += 128) {
                const int r = i >> 4, c = i & 15;
                const int32_t b = s_blk[r];
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (b >= 0 && b < hi_lim) {
                    const float4* ptr = reinterpret_cast<const float4*>(pooled + (int64_t) b * IDX_DIM + kh * TC2_BK) + c;
                    v = Fast ? __ldg(ptr) : *ptr;
                }
                const uint32_t h0 = tf32_hi(v.x), h1 = tf32_hi(v.y), h2 = tf32_hi(v.z), h3 = tf32_hi(v.w);
                const uint32_t l0 = tf32_hi(v.x - __uint_as_float(h0)), l1 = tf32_hi(v.y - __uint_as_float(h1));
                const uint32_t l2 = tf32_hi(v.z - __uint_as_float(h2)), l3 = tf32_hi(v.w - __uint_as_float(h3));
                if constexpr (Fast) {
                    const int c_swz = strata::kernels::tilecert_qsa::sk_c_swz(r, c);
                    const uint4 v_lo = make_uint4(h0, l0, h1, l1);
                    const uint4 v_hi = make_uint4(h2, l2, h3, l3);
                    const bool flip = strata::kernels::tilecert_qsa::sk_u4_flip_first(c);
                    const int idx0 = flip ? 1 : 0;
                    uint4* dst4 = reinterpret_cast<uint4*>(&U.sK[r][0]) + (c_swz >> 1);
                    dst4[idx0] = flip ? v_hi : v_lo;
                    dst4[idx0 ^ 1] = flip ? v_lo : v_hi;
                } else {
                    const int c_swz = (c ^ (r & 3)) * 4;
                    uint2* dst = &U.sK[r][c_swz];
                    dst[0] = make_uint2(h0, l0);
                    dst[1] = make_uint2(h1, l1);
                    dst[2] = make_uint2(h2, l2);
                    dst[3] = make_uint2(h3, l3);
                }
            }
            __syncthreads();
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int sg = kh * 8 + s;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                uint32_t ah_s[4], al_s[4];
                ah_s[0] = tf32_hi(qv[sg][0]); ah_s[1] = tf32_hi(qv[sg][1]);
                ah_s[2] = tf32_hi(qv[sg][2]); ah_s[3] = tf32_hi(qv[sg][3]);
                al_s[0] = tf32_hi(qv[sg][0] - __uint_as_float(ah_s[0]));
                al_s[1] = tf32_hi(qv[sg][1] - __uint_as_float(ah_s[1]));
                al_s[2] = tf32_hi(qv[sg][2] - __uint_as_float(ah_s[2]));
                al_s[3] = tf32_hi(qv[sg][3] - __uint_as_float(ah_s[3]));
#endif
                const int swz = (gid & 3) << 2;
                const int c0k = (8 * s + tig) ^ swz, c1k = (8 * s + 4 + tig) ^ swz;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const uint2* kr = &U.sK[n * 8 + gid][0];
                    const uint2 k0 = kr[c0k], k1 = kr[c1k];
                    const uint32_t bh[2] = {k0.x, k1.x};
                    const uint32_t bl[2] = {k0.y, k1.y};
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
                    mma_tf32(acc[n], al_s, bh);
                    mma_tf32(acc[n], ah_s, bl);
                    mma_tf32(acc[n], ah_s, bh);
#else
                    mma_tf32(acc[n], ql[sg], bh);
                    mma_tf32(acc[n], qh[sg], bl);
                    mma_tf32(acc[n], qh[sg], bh);
#endif
                }
            }
        }
        __syncthreads();
        if constexpr (Fast) {
            float2* r0 = reinterpret_cast<float2*>(&U.red[h][gid][0]);
            float2* r1 = reinterpret_cast<float2*>(&U.red[h][gid + 8][0]);
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int c2 = n * 4 + tig;
                r0[c2] = make_float2(acc[n][0] > 0.0f ? acc[n][0] : 0.0f, acc[n][1] > 0.0f ? acc[n][1] : 0.0f);
                r1[c2] = make_float2(acc[n][2] > 0.0f ? acc[n][2] : 0.0f, acc[n][3] > 0.0f ? acc[n][3] : 0.0f);
            }
        } else {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int c = n * 8 + 2 * tig;
                U.red[h][gid][c] = acc[n][0] > 0.0f ? acc[n][0] : 0.0f;
                U.red[h][gid][c + 1] = acc[n][1] > 0.0f ? acc[n][1] : 0.0f;
                U.red[h][gid + 8][c] = acc[n][2] > 0.0f ? acc[n][2] : 0.0f;
                U.red[h][gid + 8][c + 1] = acc[n][3] > 0.0f ? acc[n][3] : 0.0f;
            }
        }
        __syncthreads();
        for (int e = t; e < TC_QT * TC_NB; e += 128) {
            const int r = e >> 5, c = e & 31;
            const int nbid_r = __shfl_sync(0xffffffffu, my_nbid, r);
            const int64_t qi = q0 + r;
            const int32_t b = s_blk[c];
            if (qi >= nq || b < 0 || b >= nbid_r || b >= max_blocks) continue;
            float score = 0.0f;
#pragma unroll
            for (int h2 = 0; h2 < IDX_HEADS; ++h2) score += U.red[h2][r][c];
            out[qi * max_blocks + b] = score;
        }
    }
#endif
}

// STRATA_SELECT_F16_EXACT=2 Pass 4: exact top-k resolved over ONLY the persisted definite winners W + rescored band B
// (~158 scores read per query instead of 18,400+ x 6 passes), emitting bit-identical ascending cell ids as
// block_topk_kernel.  Any fallback query (mode != 1, tiles[qi/16] != 0, or degenerate > W2_MAX_WIN tie overflow)
// falls through seamlessly to the exact inline 2-pass/streaming wide_v2 path (with width <= (W2_MAX_WIN-1)*R).
// AnyOpt=true:
//   - tie_fast (STRATA_SELECT_TIE_FAST=1): s_bmin == s_bmax short-circuit in band radix, fallback Pass 1, and stream.
//   - f16_fast (STRATA_SELECT_F16_FAST=1): register-cached n_band <= 512 fast path, aligned int4/int2 emit, zcnt Pass 0.
template <bool AnyOpt = false>
__global__ void __launch_bounds__(W2_T, 2)
tp_topk_band_v2_kernel(const float* __restrict__ scores, const int32_t* __restrict__ steps, int64_t max_blocks,
                       int64_t cap, const int* __restrict__ mode, const int* __restrict__ tiles,
                       const int* __restrict__ win_cnt, const int* __restrict__ win_cells,
                       const int* __restrict__ band_cnt, const int32_t* __restrict__ win_blk,
                       const int32_t* __restrict__ band_blk, int32_t* __restrict__ ids,
                       bool tie_fast = false, bool f16_fast = false) {
    __shared__ __align__(16) W2Smem U;
    __shared__ uint32_t s_win[W2_MAX_WIN];   // 4,096 B
    __shared__ int s_h2[256];                // 1,024 B
    __shared__ int s_wscan[W2_WARPS];        //    64 B
    __shared__ int s_d0, s_above0, s_eq0, s_n_gt, s_n_cand, s_n_eq, s_digit, s_above;
    __shared__ uint32_t s_bmin, s_bmax;

    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    const int width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += W2_T) out[j] = (int32_t) j;
        return;
    }
    const float* sc = scores + qi * max_blocks;
    const int w_tail = (int) (n_kv - n_bid * R);
    const int64_t nb_valid = w_tail > 0 ? (n_bid + 1) : n_bid;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : w_tail; };

    auto write_cells = [&](int32_t b, int cnt, int off) {
        if constexpr (AnyOpt) {
            if (f16_fast && cnt == 4) {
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
        }
        for (int c = 0; c < cnt; ++c) out[off + c] = b * R + c;
    };

    auto emit_sorted_win = [&](int n_win) {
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
        if (t < n_win) {
            const int32_t b = (int32_t) (s_win[t] >> 3);
            write_cells(b, c0, off0);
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
                write_cells(b, c1, off1);
            }
        }
    };

    // Fast path: resolve exact top-k over ONLY the ~158 band blocks + persisted definite winners W.
    if (mode[qi] == 1 && tiles[qi >> 4] == 0) {
        const int n_win0 = win_cnt[qi];
        const int w_cells = win_cells[qi];
        const int n_band = band_cnt[qi];
        const int rem_width = width - w_cells;
        if (n_win0 >= 0 && n_win0 <= W2_MAX_WIN && n_band > 0 && n_band <= tp::kBandCap && rem_width > 0 &&
            width <= (W2_MAX_WIN - 1) * R) {
            const int32_t* my_band = band_blk + qi * tp::kBandCap;
            const bool reg_band = AnyOpt && f16_fast && (n_band <= W2_T);
            int32_t b_reg = 0;
            uint32_t k_reg = 0u;
            int w_reg = 0;
            if (reg_band) {
                if (t < n_band) {
                    b_reg = my_band[t];
                    k_reg = order_key(sc[b_reg]);
                    w_reg = weight(b_reg);
                }
            } else {
                for (int i = t; i < n_band; i += W2_T) {
                    const int32_t b = my_band[i];
                    U.c.cidx[i] = b;
                    U.c.ckey[i] = order_key(sc[b]);
                }
                __syncthreads();
            }

            uint32_t prefix = 0u;
            int above = 0;
            const int b_shifts[4] = {24, 16, 8, 0};
            const uint32_t b_hmasks[4] = {0u, 0xff000000u, 0xffff0000u, 0xffffff00u};
#pragma unroll
            for (int pass = 0; pass < 4; ++pass) {
                const int sh = b_shifts[pass];
                const uint32_t hmk = b_hmasks[pass];
                if (t < 256) s_h2[t] = 0;
                if constexpr (AnyOpt) {
                    if (tie_fast && t == 0) { s_bmin = 0xffffffffu; s_bmax = 0u; }
                }
                __syncthreads();
                uint32_t lmin = 0xffffffffu, lmax = 0u;
                bool hit = false;
                if (reg_band) {
                    if (t < n_band && (k_reg & hmk) == prefix) {
                        atomicAdd(&s_h2[(k_reg >> sh) & 255u], w_reg);
                        if constexpr (AnyOpt) {
                            if (tie_fast) { lmin = k_reg; lmax = k_reg; hit = true; }
                        }
                    }
                } else {
                    for (int i = t; i < n_band; i += W2_T) {
                        const uint32_t k = U.c.ckey[i];
                        if ((k & hmk) == prefix) {
                            atomicAdd(&s_h2[(k >> sh) & 255u], weight(U.c.cidx[i]));
                            if constexpr (AnyOpt) {
                                if (tie_fast) {
                                    if (k < lmin) lmin = k;
                                    if (k > lmax) lmax = k;
                                    hit = true;
                                }
                            }
                        }
                    }
                }
                if constexpr (AnyOpt) {
                    if (tie_fast && __ballot_sync(0xffffffffu, hit) != 0u) {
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
                }
                __syncthreads();
                if constexpr (AnyOpt) {
                    if (tie_fast && s_bmin <= s_bmax && s_bmin == s_bmax &&
                        above + s_h2[(s_bmin >> sh) & 255u] >= rem_width) {
                        prefix = s_bmin;
                        __syncthreads();
                        break;
                    }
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
                    if (bef < rem_width && (above + inc >= rem_width || t == 255)) {
                        s_digit = rbin;
                        s_above = bef;
                    }
                }
                __syncthreads();
                prefix |= ((uint32_t) s_digit << sh);
                above = s_above;
            }

            const uint32_t thr = prefix;
            const int eq_budget = rem_width - above;
            const int32_t* my_win = win_blk + qi * tp::kWinCap;
            for (int i = t; i < n_win0; i += W2_T) {
                const int32_t b = my_win[i];
                s_win[i] = ((uint32_t) b << 3) | (uint32_t) weight(b);
            }
            if (t == 0) { s_n_gt = n_win0; s_n_eq = 0; }
            __syncthreads();

            if (reg_band) {
                if (t < n_band) {
                    if (k_reg > thr) {
                        const int p = atomicAdd(&s_n_gt, 1);
                        if (p < W2_MAX_WIN) s_win[p] = ((uint32_t) b_reg << 3) | (uint32_t) w_reg;
                    } else if (k_reg == thr) {
                        atomicAdd(&s_n_eq, 1);
                    }
                }
            } else {
                for (int i = t; i < n_band; i += W2_T) {
                    const uint32_t k = U.c.ckey[i];
                    if (k > thr) {
                        const int p = atomicAdd(&s_n_gt, 1);
                        if (p < W2_MAX_WIN) s_win[p] = ((uint32_t) U.c.cidx[i] << 3) | (uint32_t) weight(U.c.cidx[i]);
                    } else if (k == thr) {
                        atomicAdd(&s_n_eq, 1);
                    }
                }
            }
            __syncthreads();

            const int n_gt_all = s_n_gt;
            const int n_eq_all = s_n_eq;
            if (n_gt_all + n_eq_all <= W2_MAX_WIN) {
                if (n_eq_all == 1 && eq_budget > 0) {
                    if (reg_band) {
                        if (t < n_band && k_reg == thr) {
                            const int tk = eq_budget < w_reg ? eq_budget : w_reg;
                            s_win[n_gt_all] = ((uint32_t) b_reg << 3) | (uint32_t) tk;
                        }
                    } else {
                        for (int i = t; i < n_band; i += W2_T) {
                            if (U.c.ckey[i] == thr) {
                                const int32_t b = U.c.cidx[i];
                                const int w = weight(b);
                                const int tk = eq_budget < w ? eq_budget : w;
                                s_win[n_gt_all] = ((uint32_t) b << 3) | (uint32_t) tk;
                            }
                        }
                    }
                    __syncthreads();
                    if (t == 0) s_n_gt = n_gt_all + 1;
                    __syncthreads();
                } else if (n_eq_all > 1 && eq_budget > 0) {
                    // Let every warp read the shared tie count before reusing it as a write cursor.
                    __syncthreads();
                    if (t == 0) s_n_eq = 0;
                    __syncthreads();
                    if (reg_band) {
                        if (t < n_band && k_reg == thr) {
                            const int p = atomicAdd(&s_n_eq, 1);
                            s_win[n_gt_all + p] = ((uint32_t) b_reg << 3) | (uint32_t) w_reg;
                        }
                    } else {
                        for (int i = t; i < n_band; i += W2_T) {
                            if (U.c.ckey[i] == thr) {
                                const int p = atomicAdd(&s_n_eq, 1);
                                const int32_t b = U.c.cidx[i];
                                s_win[n_gt_all + p] = ((uint32_t) b << 3) | (uint32_t) weight(b);
                            }
                        }
                    }
                    __syncthreads();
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
                emit_sorted_win(s_n_gt);
                return;
            }
        }
    }

    // Fail-closed exact fallback (for fallback queries or degenerate tie overflow): 2-pass 12-bit + streaming fallback.
    const uintptr_t addr = reinterpret_cast<uintptr_t>(sc);
    int64_t lead = (int64_t) (((16u - (unsigned) (addr & 15u)) >> 2) & 3u);
    if (lead > nb_valid) lead = nb_valid;
    const int64_t n4 = (nb_valid - lead) >> 2;
    const int64_t tail0 = lead + (n4 << 2);
    const float4* sc4 = reinterpret_cast<const float4*>(sc + lead);

#pragma unroll
    for (int i = t; i < W2_BINS; i += W2_T) U.hist[i] = 0;
    __syncthreads();

    if constexpr (AnyOpt) {
        if (f16_fast) {
            int zcnt = 0;
            if (t < lead) {
                const float v = sc[t];
                if (v == 0.0f) zcnt += R;
                else atomicAdd(&U.hist[order_key(v) >> 20], R);
            }
            for (int64_t i = t; i < n4; i += W2_T) {
                const float4 v = __ldcs(sc4 + i);
                if (v.x == 0.0f) zcnt += R; else atomicAdd(&U.hist[order_key(v.x) >> 20], R);
                if (v.y == 0.0f) zcnt += R; else atomicAdd(&U.hist[order_key(v.y) >> 20], R);
                if (v.z == 0.0f) zcnt += R; else atomicAdd(&U.hist[order_key(v.z) >> 20], R);
                if (v.w == 0.0f) zcnt += R; else atomicAdd(&U.hist[order_key(v.w) >> 20], R);
            }
            if (zcnt > 0) atomicAdd(&U.hist[order_key(0.0f) >> 20], zcnt);
        } else {
            if (t < lead) atomicAdd(&U.hist[order_key(sc[t]) >> 20], R);
            for (int64_t i = t; i < n4; i += W2_T) {
                const float4 v = sc4[i];
                atomicAdd(&U.hist[order_key(v.x) >> 20], R);
                atomicAdd(&U.hist[order_key(v.y) >> 20], R);
                atomicAdd(&U.hist[order_key(v.z) >> 20], R);
                atomicAdd(&U.hist[order_key(v.w) >> 20], R);
            }
        }
    } else {
        if (t < lead) atomicAdd(&U.hist[order_key(sc[t]) >> 20], R);
        for (int64_t i = t; i < n4; i += W2_T) {
            const float4 v = sc4[i];
            atomicAdd(&U.hist[order_key(v.x) >> 20], R);
            atomicAdd(&U.hist[order_key(v.y) >> 20], R);
            atomicAdd(&U.hist[order_key(v.z) >> 20], R);
            atomicAdd(&U.hist[order_key(v.w) >> 20], R);
        }
    }
    if (tail0 + t < nb_valid) atomicAdd(&U.hist[order_key(sc[tail0 + t]) >> 20], R);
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
    const int above0 = s_above0;
    const int eq0 = s_eq0;

    bool fast_ok = (width <= (W2_MAX_WIN - 1) * R) && (eq0 <= W2_MAX_CAND * R);
    if (fast_ok) {
        if (t == 0) {
            s_n_gt = 0; s_n_cand = 0; s_n_eq = 0;
            if constexpr (AnyOpt) {
                if (tie_fast) { s_bmin = 0xffffffffu; s_bmax = 0u; }
            }
        }
        __syncthreads();

        uint32_t p1_min = 0xffffffffu, p1_max = 0u;
        bool p1_hit = false;
        auto push_item = [&](int64_t b, float val) {
            const uint32_t k = order_key(val);
            const uint32_t hi = k >> 20;
            if (hi > d0) {
                const int p = atomicAdd(&s_n_gt, 1);
                if (p < W2_MAX_WIN) s_win[p] = ((uint32_t) b << 3) | (uint32_t) weight(b);
            } else if (hi == d0) {
                if constexpr (AnyOpt) {
                    if (tie_fast) {
                        if (k < p1_min) p1_min = k;
                        if (k > p1_max) p1_max = k;
                        p1_hit = true;
                    }
                }
                const int p = atomicAdd(&s_n_cand, 1);
                if (p < W2_MAX_CAND) {
                    U.c.ckey[p] = k;
                    U.c.cidx[p] = (int32_t) b;
                }
            }
        };

        if (t < lead) push_item(t, sc[t]);
        for (int64_t i = t; i < n4; i += W2_T) {
            const float4 v = sc4[i];
            const int64_t b = lead + (i << 2);
            push_item(b + 0, v.x);
            push_item(b + 1, v.y);
            push_item(b + 2, v.z);
            push_item(b + 3, v.w);
        }
        if (tail0 + t < nb_valid) push_item(tail0 + t, sc[tail0 + t]);
        if constexpr (AnyOpt) {
            if (tie_fast && __ballot_sync(0xffffffffu, p1_hit) != 0u) {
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
        }
        __syncthreads();

        const int n_cand = s_n_cand;
        if (n_cand <= W2_MAX_CAND && s_n_gt <= W2_MAX_WIN) {
            bool tie_all = false;
            uint32_t thr = 0u;
            int eq_budget = 0;
            if constexpr (AnyOpt) {
                if (tie_fast && n_cand > 0 && s_bmin <= s_bmax && s_bmin == s_bmax && above0 + eq0 >= width) {
                    tie_all = true;
                    thr = s_bmin;
                    eq_budget = width - above0;
                }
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
                    if constexpr (AnyOpt) {
                        if (tie_fast && t == 0) { s_bmin = 0xffffffffu; s_bmax = 0u; }
                    }
                    __syncthreads();
                    uint32_t lmin = 0xffffffffu, lmax = 0u;
                    bool hit = false;
                    for (int i = t; i < n_cand; i += W2_T) {
                        const uint32_t k = U.c.ckey[i];
                        if ((k & hmk) == prefix) {
                            atomicAdd(&s_h2[(k >> sh) & mk], weight(U.c.cidx[i]));
                            if constexpr (AnyOpt) {
                                if (tie_fast) {
                                    if (k < lmin) lmin = k;
                                    if (k > lmax) lmax = k;
                                    hit = true;
                                }
                            }
                        }
                    }
                    if constexpr (AnyOpt) {
                        if (tie_fast && __ballot_sync(0xffffffffu, hit) != 0u) {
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
                    }
                    __syncthreads();
                    if constexpr (AnyOpt) {
                        if (tie_fast && s_bmin <= s_bmax && s_bmin == s_bmax &&
                            above + s_h2[(s_bmin >> sh) & mk] >= width) {
                            prefix = s_bmin;
                            __syncthreads();
                            break;
                        }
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
                        // All warps must finish reading the fallback count before thread zero reuses it.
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
                emit_sorted_win(s_n_gt);
                return;
            }
        }
    }

    // Exact streaming fallback
    uint32_t prefix = d0 << 20;
    int above = above0;
    const int f_shifts[3] = {12, 4, 0};
    const uint32_t f_masks[3] = {0xffu, 0xffu, 0x0fu};
    const uint32_t f_hmasks[3] = {0xfff00000u, 0xfffff000u, 0xfffffff0u};
    for (int pass = 0; pass < 3; ++pass) {
        const int sh = f_shifts[pass];
        const uint32_t mk = f_masks[pass];
        const uint32_t hmk = f_hmasks[pass];
        if (t < 256) s_h2[t] = 0;
        if constexpr (AnyOpt) {
            if (tie_fast && t == 0) { s_bmin = 0xffffffffu; s_bmax = 0u; }
        }
        __syncthreads();
        uint32_t lmin = 0xffffffffu, lmax = 0u;
        bool hit = false;
        for (int64_t b = t; b < nb_valid; b += W2_T) {
            const uint32_t k = order_key(sc[b]);
            if ((k & hmk) == prefix) {
                atomicAdd(&s_h2[(k >> sh) & mk], weight(b));
                if constexpr (AnyOpt) {
                    if (tie_fast) {
                        if (k < lmin) lmin = k;
                        if (k > lmax) lmax = k;
                        hit = true;
                    }
                }
            }
        }
        if constexpr (AnyOpt) {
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
        if constexpr (AnyOpt) {
            if (tie_fast && s_bmin <= s_bmax && s_bmin == s_bmax &&
                above + s_h2[(s_bmin >> sh) & mk] >= width) {
                prefix = s_bmin;
                __syncthreads();
                break;
            }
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
    const int64_t per = (nb_valid + W2_T - 1) / W2_T;
    const int64_t w0 = (int64_t) warp * 32 * per;
    int gt = 0, eq = 0;
    for (int64_t b = w0 + lane; b < nb_valid && b < w0 + 32 * per; b += 32) {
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
    for (int64_t r0 = w0; r0 < nb_valid && r0 < w0 + 32 * per; r0 += 32) {
        const int64_t b = r0 + lane;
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
}

// STRATA_SELECT_TWO_PASS_CHECK=1 for STRATA_SELECT_F16_EXACT=2|3: reads tile_mask directly from scratch (0 SMEM limit).
__global__ void __launch_bounds__(256)
tp_check_v2_kernel(const float* __restrict__ scores, const int32_t* __restrict__ ids, const float* __restrict__ ref,
                   const int32_t* __restrict__ ref_ids, const int32_t* __restrict__ steps, int64_t max_blocks,
                   int64_t cap, int64_t mask_words, const uint32_t* __restrict__ kn_bf16,
                   const float2* __restrict__ qc, const int* __restrict__ mode, const int* __restrict__ tiles,
                   const int* __restrict__ tile_ucnt, const uint32_t* __restrict__ tile_mask) {
    __shared__ unsigned long long s_acc[6];
    __shared__ unsigned int s_ratio;
    const int t = threadIdx.x;
    const int64_t qi = blockIdx.x;
    const int t16 = (int) (qi >> 4);
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    if (t < 6) s_acc[t] = 0ull;
    if (t == 0) s_ratio = 0u;
    __syncthreads();
    const int64_t m = n_kv < width ? n_kv : width;
    unsigned long long dif = 0;
    for (int64_t j = t; j < m; j += 256) dif += ids[qi * cap + j] != ref_ids[qi * cap + j];
    atomicAdd(&s_acc[0], dif);
    const bool sparse = n_kv > width;
    const bool tile_full = tiles[t16] != 0 || tile_ucnt[t16] > tp::kTileUnionCap;
    const int md = !sparse ? 0 : tile_full ? 2 : mode[qi];
    if (sparse) {
        const float* s1 = scores + qi * max_blocks;
        const float* s3 = ref + qi * max_blocks;
        const float2 pq = md == 1 ? qc[qi] : make_float2(0.f, 0.f);
        const uint32_t* my_mask = tile_mask + (int64_t) t16 * mask_words;
        const int64_t nb = n_bid + 1;
        unsigned long long again = 0, again_dif = 0, kept = 0, kept_out = 0;
        float ratio = 0.0f;
        for (int64_t b = t; b < nb; b += 256) {
            const bool masked = (b < n_bid) && (((my_mask[b >> 5] >> (b & 31)) & 1u) != 0u);
            const bool exact = (md == 2) || (b == n_bid) || masked;
            if (exact) {
                ++again;
                again_dif += __float_as_uint(s1[b]) != __float_as_uint(s3[b]);
            } else {
                ++kept;
                const float2 kn = unpack_kn_bf16_dev(kn_bf16[b]);
                const float e = __fmaf_ru(pq.x, kn.y, __fmaf_ru(pq.y, kn.x, tp::kAbs));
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

// The card runs qsa_block_scores_tc's tensor-core kernel (the reference of the two-pass scores), and the full kernel
// takes its shared memory.  The same dispatch rule as qsa_block_scores_tc: sm_80+, STRATA_QSA_WARP not set.
bool tp_device_ok() {
    static int ok[64] = {};   // 0 unknown, 1 yes, 2 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
    if (ok[dev] == 0) {
        int major = 0;
        bool good = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess;
        const char* w = std::getenv("STRATA_QSA_WARP");
        const int cc = w && (!std::strcmp(w, "1") || !std::strcmp(w, "select")) ? 7 : strata::cc_major_of(major);
        const int bytes = (TC_QT * TC_QS + TC_NB * TC_KS) * (int) sizeof(float);
        good = good && cc >= 8 &&
               cudaFuncSetAttribute(block_scores_tc_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) ==
                   cudaSuccess &&
               cudaFuncSetAttribute(tp_full_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) == cudaSuccess;
        cudaGetLastError();
        ok[dev] = good ? 1 : 2;
    }
    return ok[dev] == 1;
}

bool tp_f16_device_ok() {
    static std::atomic<int> ok[64]{};   // 0 unknown, 1 yes, 2 no
    int dev = 0;
    const cudaError_t e_dev = cudaGetDevice(&dev);
    if (e_dev != cudaSuccess) { (void) cudaGetLastError(); return false; }
    if (dev < 0 || dev >= 64) return false;
    int state = ok[dev].load(std::memory_order_acquire);
    if (state == 0) {
        int major = 0;
        const cudaError_t e_maj = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        bool good = (e_maj == cudaSuccess);
        if (!good) (void) cudaGetLastError();
        if (good) {
            const char* w = std::getenv("STRATA_QSA_WARP");
            const int cc = w && (!std::strcmp(w, "1") || !std::strcmp(w, "select")) ? 7 : strata::cc_major_of(major);
            good = cc >= 8;
        }
        if (good) {
            cudaFuncAttributes fa{};
            const cudaError_t e_fa = cudaFuncGetAttributes(&fa, tp_score1_f16_kernel);
            if (e_fa != cudaSuccess) {
                (void) cudaGetLastError();
                good = false;
            } else {
                good = fa.binaryVersion >= 80;
            }
        }
        if (good) {
            const int bytes = (TC_QT * TC_QS + TC_NB * TC_KS) * (int) sizeof(float);
            const cudaError_t e_full =
                cudaFuncSetAttribute(tp_full_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
            if (e_full != cudaSuccess) {
                (void) cudaGetLastError();
                good = false;
            }
        }
        if (good) {
            const cudaError_t e_carve =
                cudaFuncSetAttribute(tp_score1_f16_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            if (e_carve != cudaSuccess) (void) cudaGetLastError();   // hint only
        }
        state = good ? 1 : 2;
        ok[dev].store(state, std::memory_order_release);
    }
    return state == 1;
}

bool tp_f16_v2_device_ok() {
    static std::atomic<int> ok[64]{};   // 0 unknown, 1 yes, 2 no
    int dev = 0;
    const cudaError_t e_dev = cudaGetDevice(&dev);
    if (e_dev != cudaSuccess) { (void) cudaGetLastError(); return false; }
    if (dev < 0 || dev >= 64) return false;
    int state = ok[dev].load(std::memory_order_acquire);
    if (state == 0) {
        int major = 0;
        const cudaError_t e_maj = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        bool good = (e_maj == cudaSuccess);
        if (!good) (void) cudaGetLastError();
        if (good) {
            const char* w = std::getenv("STRATA_QSA_WARP");
            const int cc = w && (!std::strcmp(w, "1") || !std::strcmp(w, "select")) ? 7 : strata::cc_major_of(major);
            good = cc >= 8;
        }
        if (good) {
            cudaFuncAttributes fa1{}, fa2{};
            const cudaError_t e1 = cudaFuncGetAttributes(&fa1, tp_score1_f16_v2_kernel<false, false>);
            const cudaError_t e2 = cudaFuncGetAttributes(&fa2, tp_rescore_tile16_v2_kernel<false>);
            if (e1 != cudaSuccess || e2 != cudaSuccess) {
                (void) cudaGetLastError();
                good = false;
            } else {
                good = fa1.binaryVersion >= 80 && fa2.binaryVersion >= 80;
            }
        }
        if (good) {
            const int band_dyn_small = (int) ((size_t) two_pass::kCandCap * 6u);
            const int band_dyn_large = (int) ((size_t) two_pass::kCandCap * 8u);
            auto set_band_dyn = [&](auto fn, int dyn) {
                return cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn) == cudaSuccess;
            };
            const bool dyn_ok =
                set_band_dyn(tp_band_f16_v2_kernel<true, false, false>, band_dyn_small) &&
                set_band_dyn(tp_band_f16_v2_kernel<false, false, false>, band_dyn_large) &&
                set_band_dyn(tp_band_f16_v2_kernel<true, false, true>, band_dyn_small) &&
                set_band_dyn(tp_band_f16_v2_kernel<false, false, true>, band_dyn_large) &&
                set_band_dyn(tp_band_f16_v2_kernel<true, true, true>, band_dyn_small) &&
                set_band_dyn(tp_band_f16_v2_kernel<false, true, true>, band_dyn_large);
            if (!dyn_ok) {
                (void) cudaGetLastError();
                good = false;
            }
        }
        if (good) {
            // 100% SMEM carveout hints (3 CTAs/SM for tp_band_f16_v2<true> @ ~31.1 KiB on sm_120, 4 for score1/topk).
            auto hint_carveout = [](auto fn) {
                if (cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100) != cudaSuccess)
                    (void) cudaGetLastError();
            };
            hint_carveout(tp_score1_f16_v2_kernel<false, false>);
            hint_carveout(tp_score1_f16_v2_kernel<true, false>);
            hint_carveout(tp_score1_f16_v2_kernel<false, true>);
            hint_carveout(tp_score1_f16_v2_kernel<true, true>);
            hint_carveout(tp_band_f16_v2_kernel<true, false, false>);
            hint_carveout(tp_band_f16_v2_kernel<false, false, false>);
            hint_carveout(tp_band_f16_v2_kernel<true, false, true>);
            hint_carveout(tp_band_f16_v2_kernel<false, false, true>);
            hint_carveout(tp_band_f16_v2_kernel<true, true, true>);
            hint_carveout(tp_band_f16_v2_kernel<false, true, true>);
            hint_carveout(tp_rescore_tile16_v2_kernel<false>);
            hint_carveout(tp_rescore_tile16_v2_kernel<true>);
            hint_carveout(tp_topk_band_v2_kernel<false>);
            hint_carveout(tp_topk_band_v2_kernel<true>);
        }
        state = good ? 1 : 2;
        ok[dev].store(state, std::memory_order_release);
    }
    return state == 1;
}

bool sp_device_ok() {
#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(STRATA_GPU_METAL) || defined(STRATA_USE_SYCL)
    return false;
#else
    static std::atomic<int> ok[64]{};   // 0 unknown, 1 yes, 2 no
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int state = ok[dev].load(std::memory_order_acquire);
    if (state == 0) {
        int major = 0;
        bool good = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess;
        if (!good) (void) cudaGetLastError();
        if (good) {
            const char* w = std::getenv("STRATA_QSA_WARP");
            const int cc = w && (!std::strcmp(w, "1") || !std::strcmp(w, "select")) ? 7 : strata::cc_major_of(major);
            good = cc >= 8;
        }
        if (good) {
            cudaFuncAttributes fa{};
            const cudaError_t e = cudaFuncGetAttributes(&fa, tp_score1_f16_singlepass_kernel<false>);
            if (e != cudaSuccess) {
                (void) cudaGetLastError();
                good = false;
            } else {
                good = fa.binaryVersion >= 80;
            }
        }
        if (good) {
            auto hint_carveout = [](auto fn) {
                if (cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100) != cudaSuccess)
                    (void) cudaGetLastError();
            };
            hint_carveout(tp_score1_f16_singlepass_kernel<false>);
            hint_carveout(tp_score1_f16_singlepass_kernel<true>);
            hint_carveout(tp_topk_singlepass_kernel);
        }
        state = good ? 1 : 2;
        ok[dev].store(state, std::memory_order_release);
    }
    return state == 1;
#endif
}

two_pass::RequestStatus& tp_sp_status() {
    static two_pass::RequestStatus status(std::getenv("STRATA_SELECT_F16_SINGLEPASS"), "STRATA_SELECT_F16_SINGLEPASS");
    return status;
}

two_pass::RequestStatus& tp_f16_status() {
    static two_pass::RequestStatus status(std::getenv("STRATA_SELECT_F16_EXACT"), "STRATA_SELECT_F16_EXACT", true);
    return status;
}

inline int tp_f16_mode_raw() {
    const int ov = g_tp_f16_mode_override.load(std::memory_order_relaxed);
    return ov >= 0 ? ov : tp_f16_status().mode();
}
}  // namespace

void qsa_two_pass_set_test_config(int f16_mode, int fp32_norm, int tie_fast, int f16_fast) {
    g_tp_f16_mode_override.store(f16_mode, std::memory_order_relaxed);
    g_tp_fp32_norm_override.store(fp32_norm, std::memory_order_relaxed);
    g_tp_tie_fast_override.store(tie_fast, std::memory_order_relaxed);
    g_tp_f16_fast_override.store(f16_fast, std::memory_order_relaxed);
}

void qsa_two_pass_set_singlepass_for_test(int on) {
    g_tp_f16_singlepass_override.store(on < 0 ? -1 : (on ? 1 : 0), std::memory_order_relaxed);
}

int qsa_two_pass_f16_mode() {
    if (tp_f16_singlepass_raw()) return 0;
    const int m = tp_f16_mode_raw();
    if (m <= 0) return 0;
    const bool dev_ok = (m >= 2) ? tp_f16_v2_device_ok() : tp_f16_device_ok();
    if (!dev_ok) {
        (void) tp_f16_status().on("this CUDA card or with STRATA_QSA_WARP");
        return 0;
    }
    return m;
}

bool qsa_two_pass_f16_on() { return qsa_two_pass_f16_mode() > 0; }

bool qsa_two_pass_on() {
    if (tp_f16_singlepass_raw()) {
        if (!sp_device_ok()) (void) tp_sp_status().on("this CUDA card or with STRATA_QSA_WARP");
        return true;
    }
    static two_pass::RequestStatus status_tp(std::getenv("STRATA_SELECT_TWO_PASS"));
    const int f16_m = tp_f16_mode_raw();
    if (f16_m > 0) {
        const bool dev_ok = (f16_m >= 2) ? tp_f16_v2_device_ok() : tp_f16_device_ok();
        if (!dev_ok) (void) tp_f16_status().on("this CUDA card or with STRATA_QSA_WARP");
        return true;
    }
    if (!status_tp.requested()) return false;
    // the card current at this call (a layer split can mix cards): sm_75 or STRATA_QSA_WARP=1|select keep the other
    // scorer there, so the switch says once that it is not used; checked here too, so a short prompt says it as well
    if (!tp_device_ok()) (void) status_tp.on("this CUDA card or with STRATA_QSA_WARP");
    return true;
}
bool qsa_two_pass_check_on() {
    if (tp_f16_singlepass_raw()) return false;
    static const bool on = [] {
        const char* v = std::getenv("STRATA_SELECT_TWO_PASS_CHECK");
        return v && v[0] == '1' && v[1] == '\0';
    }();
    return on;
}
int64_t qsa_two_pass_min_blocks() {
    static const int64_t env_v = [] {
        const char* e = std::getenv("STRATA_SELECT_TP_MIN_BLOCKS");
        if (!e || !e[0]) e = std::getenv("STRATA_SELECT_TWO_PASS_MIN");
        if (!e || !e[0]) return (int64_t) -1;
        const long long x = std::atoll(e);
        return (int64_t) (x < 0 ? 0 : x);
    }();
    if (env_v >= 0) return env_v;
    if (tp_f16_singlepass_raw()) return (int64_t) 512;
    return two_pass::kMinBlocksDefault;
}
uint64_t qsa_two_pass_scratch_bytes(int64_t nq_cap, int64_t max_blocks) {
    if (tp_f16_singlepass_raw()) return sp_packed_bytes(max_blocks);
    if (tp_f16_mode_raw() >= 2) return two_pass::layout_v2(nq_cap, max_blocks).total;
    return two_pass::layout(nq_cap, max_blocks).total;
}

bool qsa_two_pass_keys(const float* pooled, int64_t n_blocks, int64_t nq_cap, int64_t max_blocks, void* scratch,
                       uint64_t scratch_bytes, void* stream) {
    if (!qsa_two_pass_on() || n_blocks > max_blocks || nq_cap <= 0 || nq_cap > 4096) return false;
    if (tp_f16_singlepass_raw()) {
        if (!sp_device_ok()) return false;
        // Skip norm computation completely; optionally pre-pack FP16 keys once per chunk if scratch fits.
        if (n_blocks > 0 && scratch != nullptr && (reinterpret_cast<uintptr_t>(scratch) & 15u) == 0 &&
            scratch_bytes >= sp_packed_bytes(max_blocks)) {
            const int64_t n_tiles = ((n_blocks + 31) / 32) * 4;
            if (n_tiles <= 65535) {
                tp_pack_keys<true><<<(unsigned) n_tiles, 128, 0, (cudaStream_t) stream>>>(
                    reinterpret_cast<const float2*>(pooled), reinterpret_cast<uint2*>(scratch), n_blocks);
                const cudaError_t e = cudaGetLastError();
                if (e != cudaSuccess) { std::fprintf(stderr, "qsa singlepass pack keys: %s\n", cudaGetErrorString(e)); std::exit(1); }
            }
        }
        return true;
    }
    const int f16_m = tp_f16_mode_raw();
    if (f16_m >= 2) {
        if (!tp_f16_v2_device_ok()) return false;
        const two_pass::LayoutV2 L = two_pass::layout_v2(nq_cap, max_blocks);
        if (scratch == nullptr || scratch_bytes < L.total || (reinterpret_cast<uintptr_t>(scratch) & 15u) != 0)
            return false;
        if (n_blocks <= 0) return true;
        uint32_t* kn_bf16 = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(scratch) + L.kn_bf16);
        if (tp_f16_fp32_norm_on()) {
            tp_keys_f16_v2_kernel<true><<<(unsigned) ((n_blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(
                pooled, n_blocks, kn_bf16);
        } else {
            tp_keys_f16_v2_kernel<false><<<(unsigned) ((n_blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(
                pooled, n_blocks, kn_bf16);
        }
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa two-pass keys v2: %s\n", cudaGetErrorString(e)); std::exit(1); }
        return true;
    }
    if (f16_m == 1) {
        if (!tp_f16_device_ok()) return false;
    } else if (!tp_device_ok()) {
        return false;
    }
    const two_pass::Layout L = two_pass::layout(nq_cap, max_blocks);
    if (scratch == nullptr || scratch_bytes < L.total || (reinterpret_cast<uintptr_t>(scratch) & 15u) != 0) return false;
    if (n_blocks <= 0) return true;
    float2* kn = reinterpret_cast<float2*>(static_cast<uint8_t*>(scratch) + L.kn);
    if (f16_m == 1) {
        tp_keys_f16_kernel<<<(unsigned) ((n_blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(pooled, n_blocks, kn);
    } else {
        tp_keys_kernel<<<(unsigned) ((n_blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(pooled, n_blocks, kn);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa two-pass keys: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

bool qsa_block_scores_two_pass(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                               int64_t nq, int64_t nq_cap, int64_t max_blocks, const QsaShapes& s, float* scores,
                               void* scratch, uint64_t scratch_bytes, void* stream, int64_t active_blocks, const operations::SelectorOp& op) {
    if (nq <= 0) return true;
    if (!qsa_two_pass_on() || s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R ||
        nq > nq_cap || nq_cap > 4096)
        return false;
    const cudaStream_t st = (cudaStream_t) stream;
    const int64_t reach = active_blocks > 0 && active_blocks < max_blocks ? active_blocks : max_blocks;
    const unsigned qtiles = (unsigned) ((nq + TC_QT - 1) / TC_QT);
    if (tp_f16_singlepass_raw()) {
        if (!sp_device_ok()) return false;
        const int64_t per_f16 = (int64_t) TCF_NB * TCF_ITER;
        const int64_t btiles_f16 = std::max<int64_t>(1, (reach + per_f16 - 1) / per_f16);
        const int64_t qtiles32 = (nq + TCF_QT - 1) / TCF_QT;
        if (btiles_f16 > 65535 || qtiles32 > 65535) return false;
        static std::atomic<bool> said_sp{false};
        if (!said_sp.exchange(true))
            std::fprintf(stderr, "qsa select: single-pass FP16 selector on (STRATA_SELECT_F16_SINGLEPASS=1): calls "
                                 "whose last query has %lld+ blocks run single-pass FP16 m16n8k16 scoring + direct "
                                 "radix top-K (skipping norms, band partition, and 3xTF32 rescore)\n",
                         (long long) qsa_two_pass_min_blocks());
        strata::dispatch::Stats::get().note("qsa_pf_f16_singlepass");
        const int64_t max_pack_tiles = ((max_blocks + 31) / 32) * 4;
        const bool use_packed = (scratch != nullptr && (reinterpret_cast<uintptr_t>(scratch) & 15u) == 0 &&
                                 scratch_bytes >= sp_packed_bytes(max_blocks) && max_pack_tiles <= 65535);
        if (use_packed) {
            tp_score1_f16_singlepass_kernel<true><<<dim3((unsigned) qtiles32, (unsigned) btiles_f16), 128, 0, st>>>(
                pooled, dead, q_idx, steps, nq, max_blocks, reach, scores, reinterpret_cast<const uint2*>(scratch));
        } else {
            tp_score1_f16_singlepass_kernel<false><<<dim3((unsigned) qtiles32, (unsigned) btiles_f16), 128, 0, st>>>(
                pooled, dead, q_idx, steps, nq, max_blocks, reach, scores, nullptr);
        }
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa singlepass scores: %s\n", cudaGetErrorString(e)); std::exit(1); }
        return true;
    }
    const int f16_m = tp_f16_mode_raw();
    if (f16_m >= 2) {
        if (!tp_f16_v2_device_ok()) return false;
        const two_pass::LayoutV2 L = two_pass::layout_v2(nq_cap, max_blocks);
        if (scratch == nullptr || scratch_bytes < L.total || (reinterpret_cast<uintptr_t>(scratch) & 15u) != 0)
            return false;
        const int64_t per_f16 = (int64_t) TCF_NB * TCF_ITER;
        const int64_t btiles_f16 = std::max<int64_t>(1, (reach + per_f16 - 1) / per_f16);
        const int64_t qtiles32 = (nq + TCF_QT - 1) / TCF_QT;
        if (btiles_f16 > 65535 || qtiles32 > 65535 || qtiles > 65535) return false;
        static std::atomic<bool> said_f16_v2{false};
        if (!said_f16_v2.exchange(true))
            std::fprintf(stderr, "qsa select: exact FP16 two-pass v2 on (STRATA_SELECT_F16_EXACT=%d): calls whose last "
                                 "query has %lld+ blocks run FP16 m16n8k16 Pass 1, vectorized BF16-norm 32-bit band "
                                 "partition, 16-query-tile exact 3xTF32 union rescore%s (the same cells as the 3xTF32 "
                                 "scorer)\n",
                         f16_m, (long long) qsa_two_pass_min_blocks(),
                         f16_m == 2 ? ", and band-only exact top-k" : " (stock top-k ablation)");
        strata::dispatch::Stats::get().note(f16_m == 2 ? "qsa_pf_f16_ex_v2" : "qsa_pf_f16_ex_v2s");
        const bool fp32_norm = tp_f16_fp32_norm_on();
        const bool tie_fast = tp_tie_fast_on();
        const bool f16_fast = tp_f16_fast_on();
        uint8_t* base = static_cast<uint8_t*>(scratch);
        const uint32_t* kn_bf16 = reinterpret_cast<const uint32_t*>(base + L.kn_bf16);
        float2* qc = reinterpret_cast<float2*>(base + L.qc);
        int* mode = reinterpret_cast<int*>(base + L.mode);
        int* tiles = reinterpret_cast<int*>(base + L.tiles);
        int* tile_ucnt = reinterpret_cast<int*>(base + L.tile_ucnt);
        uint32_t* tile_mask = reinterpret_cast<uint32_t*>(base + L.tile_mask);
        int32_t* tile_ublk = reinterpret_cast<int32_t*>(base + L.tile_ublk);
        int* win_cnt = reinterpret_cast<int*>(base + L.win_cnt);
        int* win_cells = reinterpret_cast<int*>(base + L.win_cells);
        int* band_cnt = reinterpret_cast<int*>(base + L.band_cnt);
        int32_t* win_blk = reinterpret_cast<int32_t*>(base + L.win_blk);
        int32_t* band_blk = reinterpret_cast<int32_t*>(base + L.band_blk);
        uint32_t* cand_hi = reinterpret_cast<uint32_t*>(base + L.cand_hi);
        // cand_hi is first populated by the subsequent band kernel on this stream.
        // Its earlier lifetime can stage one 128-component half key per block.
        if (op.pack_keys(nq, reach, L.total-L.cand_hi)) {
            uint2* packed = reinterpret_cast<uint2*>(cand_hi);
            if (f16_fast) {
                tp_pack_keys<true><<<(unsigned)(((reach+31)/32)*4), 128, 0, st>>>(
                    reinterpret_cast<const float2*>(pooled), packed, reach);
                tp_score1_f16_v2_kernel<true, true><<<dim3((unsigned)qtiles32, (unsigned)btiles_f16),128,0,st>>>(
                    pooled, q_idx, steps, nq, max_blocks, reach, L.mask_words, scores, tiles, tile_ucnt, tile_mask, packed);
            } else {
                tp_pack_keys<false><<<(unsigned)(((reach+31)/32)*4), 128, 0, st>>>(
                    reinterpret_cast<const float2*>(pooled), packed, reach);
                tp_score1_f16_v2_kernel<true, false><<<dim3((unsigned)qtiles32, (unsigned)btiles_f16),128,0,st>>>(
                    pooled, q_idx, steps, nq, max_blocks, reach, L.mask_words, scores, tiles, tile_ucnt, tile_mask, packed);
            }
            strata::dispatch::Stats::get().note("qsa_pf_packed_keys");
        } else {
            if (f16_fast) {
                tp_score1_f16_v2_kernel<false, true><<<dim3((unsigned)qtiles32, (unsigned)btiles_f16),128,0,st>>>(
                    pooled, q_idx, steps, nq, max_blocks, reach, L.mask_words, scores, tiles, tile_ucnt, tile_mask, nullptr);
            } else {
                tp_score1_f16_v2_kernel<false, false><<<dim3((unsigned)qtiles32, (unsigned)btiles_f16),128,0,st>>>(
                    pooled, q_idx, steps, nq, max_blocks, reach, L.mask_words, scores, tiles, tile_ucnt, tile_mask, nullptr);
            }
        }
        auto launch_band = [&](auto small_tag) {
            constexpr bool Small = decltype(small_tag)::value;
            const size_t dyn = (size_t) two_pass::kCandCap * (Small ? 6u : 8u);
            if (fp32_norm) {
                tp_band_f16_v2_kernel<Small, true, true><<<(unsigned) nq, TPB_BAND, dyn, st>>>(
                    scores, dead, q_idx, steps, max_blocks, L.mask_words, kn_bf16, qc, mode, tiles, tile_ucnt, tile_mask,
                    tile_ublk, win_cnt, win_cells, band_cnt, win_blk, band_blk, cand_hi, tie_fast, f16_fast);
            } else if (tie_fast || f16_fast) {
                tp_band_f16_v2_kernel<Small, false, true><<<(unsigned) nq, TPB_BAND, dyn, st>>>(
                    scores, dead, q_idx, steps, max_blocks, L.mask_words, kn_bf16, qc, mode, tiles, tile_ucnt, tile_mask,
                    tile_ublk, win_cnt, win_cells, band_cnt, win_blk, band_blk, cand_hi, tie_fast, f16_fast);
            } else {
                tp_band_f16_v2_kernel<Small, false, false><<<(unsigned) nq, TPB_BAND, dyn, st>>>(
                    scores, dead, q_idx, steps, max_blocks, L.mask_words, kn_bf16, qc, mode, tiles, tile_ucnt, tile_mask,
                    tile_ublk, win_cnt, win_cells, band_cnt, win_blk, band_blk, cand_hi);
            }
        };
        if (reach <= 65536) launch_band(std::true_type{});
        else launch_band(std::false_type{});
        const int64_t chunks = std::max<int64_t>(1, std::min<int64_t>(16, (512 + (int64_t) qtiles - 1) / (int64_t) qtiles));
        if (f16_fast) {
            tp_rescore_tile16_v2_kernel<true><<<dim3(qtiles, (unsigned) chunks), 128, 0, st>>>(
                pooled, q_idx, steps, nq, max_blocks, tiles, tile_ucnt, tile_ublk, scores);
        } else {
            tp_rescore_tile16_v2_kernel<false><<<dim3(qtiles, (unsigned) chunks), 128, 0, st>>>(
                pooled, q_idx, steps, nq, max_blocks, tiles, tile_ucnt, tile_ublk, scores);
        }
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa two-pass scores v2: %s\n", cudaGetErrorString(e)); std::exit(1); }
        return true;
    }
    if (f16_m == 1) {
        if (!tp_f16_device_ok()) return false;
    } else if (!tp_device_ok()) {
        return false;
    }
    const two_pass::Layout L = two_pass::layout(nq_cap, max_blocks);
    if (scratch == nullptr || scratch_bytes < L.total || (reinterpret_cast<uintptr_t>(scratch) & 15u) != 0) return false;
    uint8_t* base = static_cast<uint8_t*>(scratch);
    const float2* kn = reinterpret_cast<const float2*>(base + L.kn);
    float2* qc = reinterpret_cast<float2*>(base + L.qc);
    int* mode = reinterpret_cast<int*>(base + L.mode);
    int* cnt = reinterpret_cast<int*>(base + L.cnt);
    int* ids = reinterpret_cast<int*>(base + L.ids);
    int* tiles = reinterpret_cast<int*>(base + L.tiles);
    if (f16_m == 1) {
        const int64_t per_f16 = (int64_t) TCF_NB * TCF_ITER;
        const int64_t btiles_f16 = std::max<int64_t>(1, (reach + per_f16 - 1) / per_f16);
        const int64_t qtiles32 = (nq + TCF_QT - 1) / TCF_QT;
        if (btiles_f16 > 65535 || qtiles32 > 65535) return false;
        static std::atomic<bool> said_f16{false};
        if (!said_f16.exchange(true))
            std::fprintf(stderr, "qsa select: exact FP16 two-pass scores on (STRATA_SELECT_F16_EXACT=1): calls whose last "
                                 "query has %lld+ blocks score every block in FP16 m16n8k16 and rescore the exact "
                                 "uncertainty band in 3xTF32 (the same cells as the 3xTF32 scorer)\n",
                         (long long) qsa_two_pass_min_blocks());
        strata::dispatch::Stats::get().note("qsa_pf_f16_ex");
        tp_score1_f16_kernel<<<dim3((unsigned) qtiles32, (unsigned) btiles_f16), 128, 0, st>>>(
            pooled, q_idx, steps, nq, max_blocks, reach, scores, tiles);
        block_scores_tail_kernel<<<(unsigned) nq, 32, 0, st>>>(dead, q_idx, steps, max_blocks, scores);
        tp_band_f16_kernel<<<(unsigned) nq, TPB_T, (size_t) two_pass::kCandCap * 8, st>>>(
            scores, q_idx, steps, max_blocks, kn, qc, mode, cnt, ids, tiles);
    } else {
        static std::atomic<bool> said{false};
        if (!said.exchange(true))
            std::fprintf(stderr, "qsa select: two-pass scores on (STRATA_SELECT_TWO_PASS=1): calls whose last query has %lld+ "
                                 "blocks score every block in single-pass TF32 and again in 3xTF32 where the bound reaches the "
                                 "cut-off (the same cells as the 3xTF32 scorer)\n", (long long) qsa_two_pass_min_blocks());
        strata::dispatch::Stats::get().note("qsa_pf_tp_tf32");
        const int64_t per = (int64_t) TC_NB * TP1_ITER;
        tp_score1_kernel<<<dim3(qtiles, (unsigned) ((reach + per - 1) / per)), 128, 0, st>>>(pooled, q_idx, steps, nq,
                                                                                             max_blocks, reach, scores, tiles);
        block_scores_tail_kernel<<<(unsigned) nq, 32, 0, st>>>(dead, q_idx, steps, max_blocks, scores);
        tp_band_kernel<<<(unsigned) nq, TPB_T, (size_t) two_pass::kCandCap * 8, st>>>(scores, q_idx, steps, max_blocks, kn, qc,
                                                                                     mode, cnt, ids, tiles);
    }
    tp_rescore_kernel<<<(unsigned) nq, 128, 0, st>>>(pooled, q_idx, max_blocks, mode, cnt, ids, tiles, scores);
    const int64_t ranges = (reach + (int64_t) TC_NB * TC_ITER - 1) / ((int64_t) TC_NB * TC_ITER);
    const int bytes = (TC_QT * TC_QS + TC_NB * TC_KS) * (int) sizeof(float);
    tp_full_kernel<<<dim3((unsigned) (ranges < 32 ? ranges : 32), qtiles), 128, bytes, st>>>(pooled, q_idx, steps, nq,
                                                                                             max_blocks, reach, tiles,
                                                                                             scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa two-pass scores: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

bool qsa_block_topk_two_pass(const float* scores, const int32_t* steps, int64_t nq, int64_t nq_cap,
                             int64_t max_blocks, int64_t cap, const QsaShapes& s, int32_t* ids, void* scratch,
                             uint64_t scratch_bytes, void* stream) {
    if (nq <= 0) return true;
    if (tp_f16_singlepass_raw()) {
        if (!sp_device_ok()) return false;
        if (s.idx_block != R || nq > nq_cap || nq_cap > 4096 || cap < qsa_selection_width(kTopkMaxCells, s)) return false;
        strata::dispatch::Stats::get().note("qsa_pf_f16_singlepass_topk");
        tp_topk_singlepass_kernel<<<(unsigned) nq, W2_T, 0, (cudaStream_t) stream>>>(scores, steps, max_blocks, cap, ids);
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa singlepass topk: %s\n", cudaGetErrorString(e)); std::exit(1); }
        return true;
    }
    if (tp_f16_mode_raw() != 2 || !tp_f16_v2_device_ok()) return false;
    if (s.idx_block != R || nq > nq_cap || nq_cap > 4096 || cap < qsa_selection_width(kTopkMaxCells, s)) return false;
    const two_pass::LayoutV2 L = two_pass::layout_v2(nq_cap, max_blocks);
    if (scratch == nullptr || scratch_bytes < L.total || (reinterpret_cast<uintptr_t>(scratch) & 15u) != 0) return false;
    const uint8_t* base = static_cast<const uint8_t*>(scratch);
    strata::dispatch::Stats::get().note("qsa_pf_f16_ex_topk");
    const bool tie_fast = tp_tie_fast_on();
    const bool f16_fast = tp_f16_fast_on();
    if (tie_fast || f16_fast) {
        tp_topk_band_v2_kernel<true><<<(unsigned) nq, W2_T, 0, (cudaStream_t) stream>>>(
            scores, steps, max_blocks, cap, reinterpret_cast<const int*>(base + L.mode),
            reinterpret_cast<const int*>(base + L.tiles), reinterpret_cast<const int*>(base + L.win_cnt),
            reinterpret_cast<const int*>(base + L.win_cells), reinterpret_cast<const int*>(base + L.band_cnt),
            reinterpret_cast<const int32_t*>(base + L.win_blk), reinterpret_cast<const int32_t*>(base + L.band_blk),
            ids, tie_fast, f16_fast);
    } else {
        tp_topk_band_v2_kernel<false><<<(unsigned) nq, W2_T, 0, (cudaStream_t) stream>>>(
            scores, steps, max_blocks, cap, reinterpret_cast<const int*>(base + L.mode),
            reinterpret_cast<const int*>(base + L.tiles), reinterpret_cast<const int*>(base + L.win_cnt),
            reinterpret_cast<const int*>(base + L.win_cells), reinterpret_cast<const int*>(base + L.band_cnt),
            reinterpret_cast<const int32_t*>(base + L.win_blk), reinterpret_cast<const int32_t*>(base + L.band_blk), ids);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa two-pass topk v2: %s\n", cudaGetErrorString(e)); std::exit(1); }
    return true;
}

void qsa_two_pass_check(const float* scores, const int32_t* ids, const float* ref_scores, const int32_t* ref_ids,
                        const int32_t* steps, int64_t nq, int64_t nq_cap, int64_t max_blocks, int64_t cap,
                        void* scratch, void* stream) {
    if (nq <= 0 || scratch == nullptr) return;
    if (tp_f16_mode_raw() >= 2) {
        const two_pass::LayoutV2 L = two_pass::layout_v2(nq_cap, max_blocks);
        const uint8_t* base = static_cast<const uint8_t*>(scratch);
        tp_check_v2_kernel<<<(unsigned) nq, 256, 0, (cudaStream_t) stream>>>(
            scores, ids, ref_scores, ref_ids, steps, max_blocks, cap, L.mask_words,
            reinterpret_cast<const uint32_t*>(base + L.kn_bf16), reinterpret_cast<const float2*>(base + L.qc),
            reinterpret_cast<const int*>(base + L.mode), reinterpret_cast<const int*>(base + L.tiles),
            reinterpret_cast<const int*>(base + L.tile_ucnt), reinterpret_cast<const uint32_t*>(base + L.tile_mask));
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { std::fprintf(stderr, "qsa two-pass check v2: %s\n", cudaGetErrorString(e)); std::exit(1); }
        return;
    }
    const size_t mark = (size_t) ((max_blocks + 31) / 32) * 4;
    if (mark > 48 * 1024) {
        static std::atomic<bool> said{false};
        if (!said.exchange(true)) std::fprintf(stderr, "qsa two-pass check: %lld blocks are too many to check\n", (long long) max_blocks);
        return;
    }
    const two_pass::Layout L = two_pass::layout(nq_cap, max_blocks);
    const uint8_t* base = static_cast<const uint8_t*>(scratch);
    tp_check_kernel<<<(unsigned) nq, 256, mark, (cudaStream_t) stream>>>(
        scores, ids, ref_scores, ref_ids, steps, max_blocks, cap, reinterpret_cast<const float2*>(base + L.kn),
        reinterpret_cast<const float2*>(base + L.qc), reinterpret_cast<const int*>(base + L.mode),
        reinterpret_cast<const int*>(base + L.cnt), reinterpret_cast<const int*>(base + L.ids),
        reinterpret_cast<const int*>(base + L.tiles));
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "qsa two-pass check: %s\n", cudaGetErrorString(e)); std::exit(1); }
}

bool qsa_two_pass_stats(unsigned long long* out, bool reset, void* stream) {
    const cudaStream_t st = (cudaStream_t) stream;
    void* p = nullptr;
    if (cudaGetSymbolAddress(&p, g_tp_stats) != cudaSuccess) { cudaGetLastError(); return false; }
    const size_t bytes = sizeof(unsigned long long) * two_pass::kStatCount;
    if (cudaMemcpyAsync(out, p, bytes, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
        (reset && cudaMemsetAsync(p, 0, bytes, st) != cudaSuccess) || cudaStreamSynchronize(st) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return true;
}
#else   // HIP: the two-pass scorer is CUDA-only (the gfx12 WMMA scorer has another arithmetic); nothing runs
namespace {
two_pass::RequestStatus& tp_f16_hip_status() {
    static two_pass::RequestStatus status(std::getenv("STRATA_SELECT_F16_EXACT"), "STRATA_SELECT_F16_EXACT", true);
    return status;
}
two_pass::RequestStatus& tp_sp_hip_status() {
    static two_pass::RequestStatus status(std::getenv("STRATA_SELECT_F16_SINGLEPASS"), "STRATA_SELECT_F16_SINGLEPASS");
    return status;
}
}  // namespace
int qsa_two_pass_f16_mode() {
    (void) tp_f16_hip_status().on("HIP");
    return 0;
}
bool qsa_two_pass_f16_on() {   // false; a set switch says once that it is not used here
    return tp_f16_hip_status().on("HIP");
}
bool qsa_two_pass_on() {   // false; a set switch says once that it is not used here
    static two_pass::RequestStatus status_tp(std::getenv("STRATA_SELECT_TWO_PASS"));
    two_pass::RequestStatus& status_f16 = tp_f16_hip_status();
    two_pass::RequestStatus& status_sp = tp_sp_hip_status();
    bool on = false;
    if (status_sp.requested()) on = status_sp.on("HIP") || on;
    if (status_f16.requested()) on = status_f16.on("HIP") || on;
    if (status_tp.requested()) on = status_tp.on("HIP") || on;
    return on;
}
bool qsa_two_pass_check_on() { return false; }
int64_t qsa_two_pass_min_blocks() { return two_pass::kMinBlocksDefault; }
uint64_t qsa_two_pass_scratch_bytes(int64_t nq_cap, int64_t max_blocks) { return two_pass::layout(nq_cap, max_blocks).total; }
bool qsa_two_pass_keys(const float*, int64_t, int64_t, int64_t, void*, uint64_t, void*) { return false; }
bool qsa_block_scores_two_pass(const float*, const float*, const float*, const int32_t*, int64_t, int64_t, int64_t,
                               const QsaShapes&, float*, void*, uint64_t, void*, int64_t, const operations::SelectorOp&) { return false; }
bool qsa_block_topk_two_pass(const float*, const int32_t*, int64_t, int64_t, int64_t, int64_t, const QsaShapes&,
                             int32_t*, void*, uint64_t, void*) { return false; }
void qsa_two_pass_set_test_config(int, int, int, int) {}
void qsa_two_pass_set_singlepass_for_test(int) {}
void qsa_two_pass_check(const float*, const int32_t*, const float*, const int32_t*, const int32_t*, int64_t, int64_t,
                        int64_t, int64_t, void*, void*) {}
bool qsa_two_pass_stats(unsigned long long*, bool, void*) { return false; }
#endif

// =================================================================================================
// PR 3.2 (STRATA_QSA_LSA_SCAN): LSA (arXiv:2610.42147) Zero-Materialization 3-Pass QSA Indexer
// =================================================================================================
namespace {

constexpr int kLsaShortlistCap = 4096;   // 4096 * 8 B = 32 KiB/query shortlist (vs 1.05 MiB/query full score row at 1M!)
constexpr int kLsaSampleCap = 10240;     // 10240 * 4 B = 40 KiB SMEM: EXACT 32-bit order keys (0 quantization widening!)
constexpr int kLsaSampleStride = 23;   // prime stride + stratified jitter prevents periodic aliasing
constexpr float kLsaSafetyDelta = 1e-4f;

inline bool lsa_env_truthy(const char* name) {
    const char* v = std::getenv(name);
    return v && v[0] && v[0] != '0' && v[0] != 'f' && v[0] != 'F' && v[0] != 'n' && v[0] != 'N';
}

__device__ __forceinline__ float lsa_float_from_order_key(uint32_t ok) {
    const uint32_t bits = (ok & 0x80000000u) ? (ok & 0x7fffffffu) : (~ok);
    return __uint_as_float(bits);
}

__device__ __forceinline__ int lsa_block_scan_256(int val, int* s_warp) {
    const int t = threadIdx.x;
    const int lane = t & 31, warp = t >> 5;
    int x = val;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, off);
        if (lane >= off) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    if (warp == 0) {
        int w = lane < 8 ? s_warp[lane] : 0;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, w, off);
            if (lane >= off) w += y;
        }
        if (lane < 8) s_warp[lane] = w;
    }
    __syncthreads();
    const int base = warp > 0 ? s_warp[warp - 1] : 0;
    __syncthreads();
    return base + x - val;
}

// Pass 1: Floyd-Rivest stride-24 register/SMEM exact 32-bit histogram -> conservative threshold theta[qi] (0 HBM score writes!)
__global__ void __launch_bounds__(256)
k_qsa_sample_threshold(const float* __restrict__ pooled, const float* __restrict__ q_idx,
                       const int32_t* __restrict__ steps, int64_t max_blocks,
                       int target_cands, float* __restrict__ theta_out,
                       int32_t* __restrict__ cnt_out, int32_t* __restrict__ fail_out) {
    __shared__ uint32_t s_ok[kLsaSampleCap];   // 40,960 B: exact 32-bit order keys (no 16-bit bin bloat!)
    __shared__ uint32_t s_hist[256];           //  1,024 B
    __shared__ int s_digit, s_above;
    const int64_t qi = blockIdx.x;
    const int t = threadIdx.x;
    const int lane = t & 31, warp = t >> 5;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv];
    const int64_t n_bid = st[kStepNBid];
    const int64_t width = st[kStepWidth];

    if (t == 0) {
        cnt_out[qi] = 0;
        fail_out[qi] = 0;
    }
    if (n_kv <= width || n_bid <= 512) {
        if (t == 0) theta_out[qi] = -FLT_MAX;
        return;
    }
    const int64_t nb = n_bid < max_blocks ? n_bid : max_blocks;
    int stride = kLsaSampleStride;
    while ((nb + stride - 1) / stride > kLsaSampleCap) stride += 6;
    const int n_samp = (int) ((nb + stride - 1) / stride);

    // Load this query's 4 indexer heads into registers (16 floats/lane)
    const float* qb = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float4 qh[IDX_HEADS];
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) qh[h] = *reinterpret_cast<const float4*>(qb + h * IDX_DIM);
    const bool hi16 = (lane & 16) != 0, hi8 = (lane & 8) != 0;

    // Stratified prime-stride scan computing exact sum_h ReLU(q_h . k_b) in registers using 6-shuffle reduce-scatter
    const int q_jit = (int) ((qi * 7) % stride);
    for (int si = warp; si < n_samp; si += 8) {
        int64_t b = (int64_t) si * stride + ((si * 13 + q_jit) % stride);
        if (b >= nb) b = nb - 1;
        const float4 k4 = *reinterpret_cast<const float4*>(pooled + b * IDX_DIM + lane * 4);
        float d[IDX_HEADS];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            d[h] = k4.x * qh[h].x + k4.y * qh[h].y + k4.z * qh[h].z + k4.w * qh[h].w;
        }
        float r2[2];
#pragma unroll
        for (int i = 0; i < 2; ++i)
            r2[i] = (hi16 ? d[i + 2] : d[i]) + __shfl_xor_sync(0xffffffffu, hi16 ? d[i] : d[i + 2], 16);
        float r = (hi8 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, hi8 ? r2[0] : r2[1], 8);
        r += __shfl_xor_sync(0xffffffffu, r, 4);
        r += __shfl_xor_sync(0xffffffffu, r, 2);
        r += __shfl_xor_sync(0xffffffffu, r, 1);
        const float s1 = __shfl_sync(0xffffffffu, r, 8);
        const float s2 = __shfl_sync(0xffffffffu, r, 16);
        const float s3 = __shfl_sync(0xffffffffu, r, 24);
        if (lane == 0) {
            float score = 0.0f;
            if (r > 0.0f) score += r;
            if (s1 > 0.0f) score += s1;
            if (s2 > 0.0f) score += s2;
            if (s3 > 0.0f) score += s3;
            s_ok[si] = order_key(score);
        }
    }
    __syncthreads();

    // Floyd-Rivest conservative sample rank admitting ~target_cands (768..1024) blocks
    int need = (target_cands + stride - 1) / stride + 4;
    if (need > n_samp) need = n_samp;
    if (need < 1) need = 1;

    // 4-pass 256-bin exact 32-bit radix select over s_ok[0..n_samp-1] (0 HBM traffic)
    uint32_t prefix = 0u;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[t] = 0u;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int i = t; i < n_samp; i += 256) {
            const uint32_t k = s_ok[i];
            if ((k & hi_mask) == (prefix & hi_mask)) atomicAdd(&s_hist[(k >> shift) & 255u], 1u);
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + (int) s_hist[d] >= need) break;
                cum += (int) s_hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    if (t == 0) {
        const float th = lsa_float_from_order_key(prefix);
        theta_out[qi] = th - kLsaSafetyDelta;
    }
}

// Pass 2 (Exact / Pre-sm80 / HIP): Exact FP32 warp dot products filtering score >= theta[qi] in registers
__global__ void __launch_bounds__(256)
k_qsa_fp32_shortlist(const float* __restrict__ pooled, const float* __restrict__ dead,
                     const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
                     int64_t nq, int64_t max_blocks, int64_t reach,
                     const float* __restrict__ theta, uint64_t* __restrict__ shortlist,
                     int32_t* __restrict__ shortlist_cnt) {
    const int64_t qi = blockIdx.y;
    if (qi >= nq) return;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv];
    const int64_t n_bid = st[kStepNBid];
    const int64_t width = st[kStepWidth];
    if (n_kv <= width) return;

    const int t = threadIdx.x;
    const int lane = t & 31, warp = t >> 5;
    const float th = theta[qi];

    // Load query once per warp
    const float* qb = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float4 qh[IDX_HEADS];
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) qh[h] = *reinterpret_cast<const float4*>(qb + h * IDX_DIM);

    // Block 0, warp 0 appends the unfinished tail block n_bid (+1e9f) if present
    if (blockIdx.x == 0 && warp == 0 && (n_kv % R) != 0 && n_bid < max_blocks) {
        const float4 k4 = *reinterpret_cast<const float4*>(dead + lane * 4);
        float score = 0.0f;
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            float d = k4.x * qh[h].x + k4.y * qh[h].y + k4.z * qh[h].z + k4.w * qh[h].w;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
            if (d > 0.0f) score += d;
        }
        if (lane == 0) {
            score += 1e9f;
            const int pos = atomicAdd(&shortlist_cnt[qi], 1);
            if (pos < kLsaShortlistCap) {
                shortlist[qi * kLsaShortlistCap + pos] =
                    ((uint64_t) order_key(score) << 32) | (uint64_t) (~(uint32_t) n_bid);
            }
        }
    }

    // Each CTA scans 256 blocks (8 warps x 32 blocks/warp), compacting survivors in SMEM
    __shared__ uint64_t s_buf[256];
    __shared__ int s_n;
    __shared__ int s_gbase;
    if (t == 0) s_n = 0;
    __syncthreads();

    const int64_t b_base = (int64_t) blockIdx.x * 256;
    const int64_t b_end = n_bid < reach ? n_bid : reach;
    const int64_t b_lim = b_end < max_blocks ? b_end : max_blocks;
    for (int step_b = 0; step_b < 32; ++step_b) {
        const int64_t b = b_base + step_b * 8 + warp;
        if (b >= b_lim) break;
        const float4 k4 = *reinterpret_cast<const float4*>(pooled + b * IDX_DIM + lane * 4);
        float score = 0.0f;
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            float d = k4.x * qh[h].x + k4.y * qh[h].y + k4.z * qh[h].z + k4.w * qh[h].w;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
            if (d > 0.0f) score += d;
        }
        if (lane == 0 && score >= th) {
            const int lp = atomicAdd(&s_n, 1);
            if (lp < 256) s_buf[lp] = ((uint64_t) order_key(score) << 32) | (uint64_t) (~(uint32_t) b);
        }
    }
    __syncthreads();
    const int n_surv = s_n < 256 ? s_n : 256;
    if (n_surv > 0) {
        if (t == 0) s_gbase = atomicAdd(&shortlist_cnt[qi], n_surv);
        __syncthreads();
        const int gb = s_gbase;
        if (t < n_surv && gb + t < kLsaShortlistCap) {
            shortlist[qi * kLsaShortlistCap + gb + t] = s_buf[t];
        }
    }
}

#if !defined(__HIPCC__)
// Pass 2 (sm_80+ Fast): Tiled Ozaki 3xFP16 m16n8k16 Tensor-Core scan (22-bit precision, 2x TC throughput, single K-stage,
// 4 CTAs/SM on sm_120) filtering score >= theta[qi] IN REGISTERS (0 HBM score matrix writes!).
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__global__ void __launch_bounds__(128, 4)
#else
__global__ void __launch_bounds__(128, 3)
#endif
k_qsa_tc_shortlist(const float* __restrict__ pooled, const float* __restrict__ dead,
                   const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
                   int64_t nq, int64_t max_blocks, int64_t reach,
                   const float* __restrict__ theta, uint64_t* __restrict__ shortlist,
                   int32_t* __restrict__ shortlist_cnt) {
#if !STRATA_SEL_SM80
    (void) pooled; (void) dead; (void) q_idx; (void) steps; (void) nq; (void) max_blocks;
    (void) reach; (void) theta; (void) shortlist; (void) shortlist_cnt;
    __trap();
#else
    __shared__ __align__(16) SmemTcV2Fp16x3 U;
    __shared__ float s_theta[TC_QT];
    __shared__ int32_t s_nbid[TC_QT];
    __shared__ int32_t s_nkv[TC_QT];
    __shared__ int32_t s_width[TC_QT];
    const int t = threadIdx.x, lane = t & 31, h = t >> 5, gid = lane >> 2, tig = lane & 3;
    const int64_t q0 = (int64_t) blockIdx.x * TC_QT;
    const int64_t b_first = (int64_t) blockIdx.y * TC2_ITER * TC_NB;

    if (t < TC_QT) {
        const int64_t qi = q0 + t;
        if (qi < nq) {
            const int32_t* st = steps + qi * kStepCount;
            s_nkv[t] = st[kStepNKv];
            s_nbid[t] = st[kStepNBid];
            s_width[t] = st[kStepWidth];
            s_theta[t] = theta[qi];
        } else {
            s_nkv[t] = 0;
            s_nbid[t] = 0;
            s_width[t] = 0;
            s_theta[t] = FLT_MAX;
        }
    }
    __syncthreads();

    int hi_nbid = 0;
    bool any_sparse = false;
#pragma unroll
    for (int r = 0; r < TC_QT; ++r) {
        if (s_nkv[r] > s_width[r]) {
            any_sparse = true;
            if (s_nbid[r] > hi_nbid) hi_nbid = s_nbid[r];
        }
    }
    if (!any_sparse || b_first >= reach || b_first >= hi_nbid) return;
    const int64_t b_lim = (int64_t) hi_nbid < max_blocks ? (int64_t) hi_nbid : max_blocks;

    // CTA blockIdx.y == 0 also scores and appends the unfinished tail block n_bid (+1e9f) for each query in [q0..q0+15]
    if (blockIdx.y == 0) {
        const float4 k4 = *reinterpret_cast<const float4*>(dead + lane * 4);
        for (int r = h; r < TC_QT; r += 4) {
            const int64_t qi = q0 + r;
            if (qi < nq && s_nkv[r] > s_width[r] && (s_nkv[r] % R) != 0 && s_nbid[r] < max_blocks) {
                const float* qb = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
                float score = 0.0f;
#pragma unroll
                for (int ih = 0; ih < IDX_HEADS; ++ih) {
                    const float4 q4 = *reinterpret_cast<const float4*>(qb + ih * IDX_DIM);
                    float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
                    if (d > 0.0f) score += d;
                }
                if (lane == 0) {
                    score += 1e9f;
                    const int pos = atomicAdd(&shortlist_cnt[qi], 1);
                    if (pos < kLsaShortlistCap) {
                        shortlist[qi * kLsaShortlistCap + pos] =
                            ((uint64_t) order_key(score) << 32) | (uint64_t) (~(uint32_t) s_nbid[r]);
                    }
                }
            }
        }
    }

    uint32_t aq_hi[8][4], aq_lo[8][4];
    {
        const int64_t row_a = q0 + gid;
        const int64_t row_b = q0 + gid + 8;
        const bool ra = row_a < nq, rb = row_b < nq;
        const float2* qa2 = reinterpret_cast<const float2*>(q_idx + (ra ? row_a : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM);
        const float2* qb2 = reinterpret_cast<const float2*>(q_idx + (rb ? row_b : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM);
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const float2 va0 = ra ? qa2[8 * s + tig]     : make_float2(0.f, 0.f);
            const float2 vb0 = rb ? qb2[8 * s + tig]     : make_float2(0.f, 0.f);
            const float2 va1 = ra ? qa2[8 * s + 4 + tig] : make_float2(0.f, 0.f);
            const float2 vb1 = rb ? qb2[8 * s + 4 + tig] : make_float2(0.f, 0.f);
            pack_ozaki_fp16x2(va0.x, va0.y, aq_hi[s][0], aq_lo[s][0]);
            pack_ozaki_fp16x2(vb0.x, vb0.y, aq_hi[s][1], aq_lo[s][1]);
            pack_ozaki_fp16x2(va1.x, va1.y, aq_hi[s][2], aq_lo[s][2]);
            pack_ozaki_fp16x2(vb1.x, vb1.y, aq_hi[s][3], aq_lo[s][3]);
        }
    }

    const uint32_t lane_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);
    for (int it = 0; it < TC2_ITER; ++it) {
        const int64_t b0 = ((int64_t) blockIdx.y * TC2_ITER + it) * TC_NB;
        if (b0 >= reach || b0 >= hi_nbid) break;
        __syncthreads();
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
#pragma unroll
#else
#pragma unroll 1
#endif
        for (int i = t; i < TC_NB * (IDX_DIM / 4); i += 128) {
            const int r = i >> 5, c = i & 31;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (b0 + r < b_lim) v = reinterpret_cast<const float4*>(pooled + (b0 + r) * IDX_DIM)[c];
            uint32_t kh0, kl0, kh1, kl1;
            pack_ozaki_fp16x2(v.x, v.y, kh0, kl0);
            pack_ozaki_fp16x2(v.z, v.w, kh1, kl1);
            const bool is_lo = (c & 2) != 0;
            const uint32_t recv0 = __shfl_xor_sync(0xffffffffu, is_lo ? kh0 : kl0, 2);
            const uint32_t recv1 = __shfl_xor_sync(0xffffffffu, is_lo ? kh1 : kl1, 2);
            const uint4 packed = is_lo ? make_uint4(recv0, kl0, recv1, kl1) : make_uint4(kh0, recv0, kh1, recv1);
            const int col_swz = (2 * c) ^ ((r & 3) << 2);
            *reinterpret_cast<uint4*>(&U.sK[r][col_swz]) = packed;
        }
        __syncthreads();
        float acc_hi[4][4], acc_lo[4][4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            acc_hi[n][0] = acc_hi[n][1] = acc_hi[n][2] = acc_hi[n][3] = 0.f;
            acc_lo[n][0] = acc_lo[n][1] = acc_lo[n][2] = acc_lo[n][3] = 0.f;
        }
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int c_hi = (8 * s + tig) ^ ((gid & 3) << 2);
            const int c_lo = c_hi ^ 4;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const uint2* kr = &U.sK[n * 8 + gid][0];
                const uint2 kh = kr[c_hi];
                const uint2 kl = kr[c_lo];
                mma_f16_k16<false>(acc_lo[n], aq_hi[s][0], aq_hi[s][1], aq_hi[s][2], aq_hi[s][3], kl.x, kl.y);
                mma_f16_k16<false>(acc_hi[n], aq_hi[s][0], aq_hi[s][1], aq_hi[s][2], aq_hi[s][3], kh.x, kh.y);
                mma_f16_k16<false>(acc_lo[n], aq_lo[s][0], aq_lo[s][1], aq_lo[s][2], aq_lo[s][3], kh.x, kh.y);
            }
        }
        __syncthreads();
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int c = n * 8 + 2 * tig;
            const float v0 = fmaf(acc_lo[n][0], kOzakiF16InvScale, acc_hi[n][0]);
            const float v1 = fmaf(acc_lo[n][1], kOzakiF16InvScale, acc_hi[n][1]);
            const float v2 = fmaf(acc_lo[n][2], kOzakiF16InvScale, acc_hi[n][2]);
            const float v3 = fmaf(acc_lo[n][3], kOzakiF16InvScale, acc_hi[n][3]);
            *reinterpret_cast<float2*>(&U.red[h][gid][c])     = make_float2(fmaxf(v0, 0.0f), fmaxf(v1, 0.0f));
            *reinterpret_cast<float2*>(&U.red[h][gid + 8][c]) = make_float2(fmaxf(v2, 0.0f), fmaxf(v3, 0.0f));
        }
        __syncthreads();
        // Register-level threshold filter & warp-ballot shortlist compaction (0 HBM score matrix writes!)
        const int64_t b = b0 + lane;
#pragma unroll
        for (int qs = 0; qs < 4; ++qs) {
            const int r = h * 4 + qs;
            const int64_t qi = q0 + r;
            const bool valid = (qi < nq) && (s_nkv[r] > s_width[r]) && (b < s_nbid[r]) && (b < max_blocks);
            float score = 0.0f;
            if (valid) {
                score = (U.red[0][r][lane] + U.red[1][r][lane]) + (U.red[2][r][lane] + U.red[3][r][lane]);
            }
            const bool keep = valid && (score >= s_theta[r]);
            const uint32_t mask = __ballot_sync(0xffffffffu, keep);
            if (mask != 0u) {
                const int n_surv = __popc(mask);
                const int rank = __popc(mask & lane_mask);
                int base = 0;
                if (lane == 0) base = atomicAdd(&shortlist_cnt[qi], n_surv);
                base = __shfl_sync(0xffffffffu, base, 0);
                if (keep && base + rank < kLsaShortlistCap) {
                    shortlist[qi * kLsaShortlistCap + base + rank] =
                        ((uint64_t) order_key(score) << 32) | (uint64_t) (~(uint32_t) b);
                }
            }
        }
    }
#endif
}
#endif


#if defined(__HIPCC__)
// STRATA_R9700_Q4 (gfx1201): Fused FP16 WMMA shortlist scan (0 HBM score matrix writes! 25x less VRAM traffic at 128K!).
// Exact 32,768 B LDS -> 2 CTAs/CU, 8 B-waves x 2 Q-tiles, filters score >= theta[qi] in registers via 16-lane ballot.
__global__ void __launch_bounds__(256, 2)
k_qsa_wmma_shortlist_r9700(const _Float16* __restrict__ pooled_f16, const float* __restrict__ dead,
                           const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
                           int64_t nq, int64_t max_blocks, int64_t reach,
                           const float* __restrict__ theta, uint64_t* __restrict__ shortlist,
                           int32_t* __restrict__ shortlist_cnt) {
#if STRATA_SEL_GFX12
    __shared__ __align__(16) _Float16 sq[IDX_HEADS][WQT_R97][IDX_DIM];   // exact 32,768 B -> 2 CTAs/CU!
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, l16 = lane & 15, g = lane >> 4;
    const int64_t q0 = (int64_t) blockIdx.x * WQT_R97;

    const int64_t qi_l = q0 + lane;
    int nb_ql = 0, nkv_ql = 0, width_ql = 0;
    float th_ql = FLT_MAX;
    if (qi_l < nq) {
        const int32_t* st = steps + qi_l * kStepCount;
        nkv_ql = st[kStepNKv];
        nb_ql = st[kStepNBid];
        width_ql = st[kStepWidth];
        th_ql = theta[qi_l];
    }
    const bool sparse_l = (qi_l < nq) && (nkv_ql > width_ql);
    int hi_nbid = sparse_l ? nb_ql : 0;
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 1));
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 2));
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 4));
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 8));
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 16));
    const int64_t b_first = (int64_t) blockIdx.y * WITER_R97 * 8 * 16;
    if (hi_nbid <= 0 || b_first >= reach || b_first >= hi_nbid) return;

    // blockIdx.y == 0 also scores and appends the unfinished tail block n_bid (+1e9f) for each sparse query in [q0..q0+31]
    if (blockIdx.y == 0) {
        const float4 k4 = *reinterpret_cast<const float4*>(dead + lane * 4);
        for (int r = warp; r < WQT_R97; r += 8) {
            const int64_t qi = q0 + r;
            const int nkv_r = __shfl_sync(0xffffffffu, nkv_ql, r);
            const int wid_r = __shfl_sync(0xffffffffu, width_ql, r);
            const int nbid_r = __shfl_sync(0xffffffffu, nb_ql, r);
            if (qi < nq && nkv_r > wid_r && (nkv_r % R) != 0 && nbid_r < max_blocks) {
                const float* qb = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
                float score = 0.0f;
#pragma unroll
                for (int ih = 0; ih < IDX_HEADS; ++ih) {
                    const float4 q4 = *reinterpret_cast<const float4*>(qb + ih * IDX_DIM);
                    float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
                    if (d > 0.0f) score += d;
                }
                if (lane == 0) {
                    score += 1e9f;
                    const int pos = atomicAdd(&shortlist_cnt[qi], 1);
                    if (pos < kLsaShortlistCap) {
                        shortlist[qi * kLsaShortlistCap + pos] =
                            ((uint64_t) order_key(score) << 32) | (uint64_t) (~(uint32_t) nbid_r);
                    }
                }
            }
        }
    }

    for (int i = t; i < WQT_R97 * IDX_HEADS * (IDX_DIM / 8); i += 256) {
        const int row = i / (IDX_DIM / 8), c8 = i % (IDX_DIM / 8);
        const int qr = row / IDX_HEADS, h = row % IDX_HEADS;
        float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (q0 + qr < nq) {
            const float4* qp = reinterpret_cast<const float4*>(q_idx + ((q0 + qr) * IDX_HEADS + h) * IDX_DIM + c8 * 8);
            v0 = qp[0];
            v1 = qp[1];
        }
        sel_h8 hv;
        hv[0] = (_Float16) fminf(fmaxf(v0.x, -65504.f), 65504.f);
        hv[1] = (_Float16) fminf(fmaxf(v0.y, -65504.f), 65504.f);
        hv[2] = (_Float16) fminf(fmaxf(v0.z, -65504.f), 65504.f);
        hv[3] = (_Float16) fminf(fmaxf(v0.w, -65504.f), 65504.f);
        hv[4] = (_Float16) fminf(fmaxf(v1.x, -65504.f), 65504.f);
        hv[5] = (_Float16) fminf(fmaxf(v1.y, -65504.f), 65504.f);
        hv[6] = (_Float16) fminf(fmaxf(v1.z, -65504.f), 65504.f);
        hv[7] = (_Float16) fminf(fmaxf(v1.w, -65504.f), 65504.f);
        *reinterpret_cast<sel_h8*>(&sq[h][qr][(c8 ^ (qr & 7)) * 8]) = hv;
    }
    __syncthreads();

    const int l16_swz = l16 & 7;
    const bool has_q1 = (q0 + 16) < nq;
    const uint32_t l16_mask = (1u << l16) - 1u;
    const int nb_eff_ql = sparse_l ? nb_ql : 0;

    for (int it = 0; it < WITER_R97; ++it) {
        const int64_t b0 = (((int64_t) blockIdx.y * WITER_R97 + it) * 8 + warp) * 16;
        if (b0 >= reach || b0 >= hi_nbid) break;
        const int64_t row = b0 + l16;
        const bool rv = row < reach && row < hi_nbid && row < max_blocks;
        const _Float16* kp = pooled_f16 + (rv ? row : 0) * IDX_DIM + 8 * g;
        sel_f8 acc0[IDX_HEADS], acc1[IDX_HEADS];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            acc0[h] = sel_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            acc1[h] = sel_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
#pragma unroll 1
        for (int kk = 0; kk < IDX_DIM / 16; ++kk) {
            sel_h8 Bh_k = sel_h8{(_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0};
            if (rv) Bh_k = *reinterpret_cast<const sel_h8*>(kp + kk * 16);
            const int c8 = ((2 * kk + g) ^ l16_swz) * 8;
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const sel_h8 Ah0 = *reinterpret_cast<const sel_h8*>(&sq[h][l16][c8]);
                acc0[h] = wmma_f16(Ah0, Bh_k, acc0[h]);
                if (has_q1) {
                    const sel_h8 Ah1 = *reinterpret_cast<const sel_h8*>(&sq[h][16 + l16][c8]);
                    acc1[h] = wmma_f16(Ah1, Bh_k, acc1[h]);
                }
            }
        }
        const int64_t b = b0 + l16;
        const bool b_ok = (b < max_blocks) && (b < hi_nbid);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int qr = 8 * g + i;
            const int nb_r = __shfl_sync(0xffffffffu, nb_eff_ql, qr);
            const float th_r = __shfl_sync(0xffffffffu, th_ql, qr);
            const int64_t qi = q0 + qr;
            float score = 0.0f;
            const bool valid = b_ok && (qi < nq) && (b < nb_r);
            if (valid) {
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float d = acc0[h][i];
                    score += d > 0.0f ? d : 0.0f;
                }
            }
            const bool keep = valid && (score >= th_r);
            const uint32_t m32 = __ballot_sync(0xffffffffu, keep);
            const uint32_t m16 = (g == 0) ? (m32 & 0xffffu) : (m32 >> 16);
            if (m16 != 0u) {
                const int n_surv = __popc(m16);
                const int rank = __popc(m16 & l16_mask);
                int base = 0;
                if (l16 == 0) base = atomicAdd(&shortlist_cnt[qi], n_surv);
                base = __shfl_sync(0xffffffffu, base, g * 16);
                if (keep && base + rank < kLsaShortlistCap) {
                    shortlist[qi * kLsaShortlistCap + base + rank] =
                        ((uint64_t) order_key(score) << 32) | (uint64_t) (~(uint32_t) b);
                }
            }
        }
        if (has_q1) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int qr = 16 + 8 * g + i;
                const int nb_r = __shfl_sync(0xffffffffu, nb_eff_ql, qr);
                const float th_r = __shfl_sync(0xffffffffu, th_ql, qr);
                const int64_t qi = q0 + qr;
                float score = 0.0f;
                const bool valid = b_ok && (qi < nq) && (b < nb_r);
                if (valid) {
#pragma unroll
                    for (int h = 0; h < IDX_HEADS; ++h) {
                        const float d = acc1[h][i];
                        score += d > 0.0f ? d : 0.0f;
                    }
                }
                const bool keep = valid && (score >= th_r);
                const uint32_t m32 = __ballot_sync(0xffffffffu, keep);
                const uint32_t m16 = (g == 0) ? (m32 & 0xffffu) : (m32 >> 16);
                if (m16 != 0u) {
                    const int n_surv = __popc(m16);
                    const int rank = __popc(m16 & l16_mask);
                    int base = 0;
                    if (l16 == 0) base = atomicAdd(&shortlist_cnt[qi], n_surv);
                    base = __shfl_sync(0xffffffffu, base, g * 16);
                    if (keep && base + rank < kLsaShortlistCap) {
                        shortlist[qi * kLsaShortlistCap + base + rank] =
                            ((uint64_t) order_key(score) << 32) | (uint64_t) (~(uint32_t) b);
                    }
                }
            }
        }
    }
#else
    (void) pooled_f16; (void) dead; (void) q_idx; (void) steps; (void) nq; (void) max_blocks;
    (void) reach; (void) theta; (void) shortlist; (void) shortlist_cnt;
    __trap();
#endif
}
#endif


#if defined(__HIPCC__)
// STRATA_R9700_Q4 (gfx1201): 2x-BW FP16-score QSA selection (HALVES 257.7 GB -> 128.8 GB HBM traffic at 128K!).
// All QSA scores are >= 0.0f, so IEEE-754 non-negative FP16 bits (0x0000..0x7bff) are strictly monotonic unsigned ints!
__device__ __forceinline__ void sel_lds_barrier() {
    __syncthreads();
}

__device__ __forceinline__ void w2_bitonic_sort_u32_lds(uint32_t* arr, int n_pow2, int t, int nt) {
    for (int k = 2; k <= n_pow2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = t; i < n_pow2; i += nt) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const uint32_t a = arr[i], b = arr[ixj];
                    const bool asc = ((i & k) == 0);
                    if ((a > b) == asc) {
                        arr[i] = b;
                        arr[ixj] = a;
                    }
                }
            }
            sel_lds_barrier();
        }
    }
}

// Tail block (dead) gets 0x7c00 (+inf FP16) so it always ranks #1, matching +1e9f in FP32.
__global__ void __launch_bounds__(256, 2)
block_scores_wmma_h16_r9700_kernel(const _Float16* __restrict__ pooled_f16, const float* __restrict__ q_idx,
                                   const int32_t* __restrict__ steps, int64_t nq, int64_t max_blocks, int64_t reach,
                                   uint16_t* __restrict__ out) {
#if STRATA_SEL_GFX12
    __shared__ __align__(16) _Float16 sq[IDX_HEADS][WQT_R97][IDX_DIM];   // exact 32,768 B -> 2 CTAs/CU!
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, l16 = lane & 15, g = lane >> 4;
    const int64_t q0 = (int64_t) blockIdx.x * WQT_R97;

    for (int i = t; i < WQT_R97 * IDX_HEADS * (IDX_DIM / 8); i += 256) {
        const int row = i / (IDX_DIM / 8), c8 = i % (IDX_DIM / 8);
        const int qr = row / IDX_HEADS, h = row % IDX_HEADS;
        float4 v0 = make_float4(0.f, 0.f, 0.f, 0.f), v1 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (q0 + qr < nq) {
            const float4* qp = reinterpret_cast<const float4*>(q_idx + ((q0 + qr) * IDX_HEADS + h) * IDX_DIM + c8 * 8);
            v0 = qp[0];
            v1 = qp[1];
        }
        sel_h8 hv;
        hv[0] = (_Float16) fminf(fmaxf(v0.x, -65504.f), 65504.f);
        hv[1] = (_Float16) fminf(fmaxf(v0.y, -65504.f), 65504.f);
        hv[2] = (_Float16) fminf(fmaxf(v0.z, -65504.f), 65504.f);
        hv[3] = (_Float16) fminf(fmaxf(v0.w, -65504.f), 65504.f);
        hv[4] = (_Float16) fminf(fmaxf(v1.x, -65504.f), 65504.f);
        hv[5] = (_Float16) fminf(fmaxf(v1.y, -65504.f), 65504.f);
        hv[6] = (_Float16) fminf(fmaxf(v1.z, -65504.f), 65504.f);
        hv[7] = (_Float16) fminf(fmaxf(v1.w, -65504.f), 65504.f);
        *reinterpret_cast<sel_h8*>(&sq[h][qr][(c8 ^ (qr & 7)) * 8]) = hv;
    }
    sel_lds_barrier();

    const int64_t qi_l = q0 + lane;
    int nb_ql = 0, nkv_ql = 0, wid_ql = 0;
    if (qi_l < nq) {
        const int32_t* st = steps + qi_l * kStepCount;
        nkv_ql = st[kStepNKv];
        nb_ql = st[kStepNBid];
        wid_ql = st[kStepWidth];
    }
    const bool sparse_l = (qi_l < nq) && (nkv_ql > wid_ql);
    const int nb_eff_ql = sparse_l ? nb_ql : 0;
    int hi_nbid = nb_eff_ql;
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 1));
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 2));
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 4));
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 8));
    hi_nbid = max(hi_nbid, __shfl_xor_sync(0xffffffffu, hi_nbid, 16));
    if (hi_nbid <= 0) return;

    // blockIdx.y == 0 writes the unfinished tail block sentinel 0x7c00 (+inf FP16) for each sparse query
    if (blockIdx.y == 0 && warp == 0 && sparse_l && (nkv_ql - nb_ql * R) > 0 && nb_ql < max_blocks) {
        out[qi_l * max_blocks + nb_ql] = 0x7c00u;
    }

    int lo_nbid = nb_eff_ql;
    lo_nbid = min(lo_nbid, __shfl_xor_sync(0xffffffffu, lo_nbid, 1));
    lo_nbid = min(lo_nbid, __shfl_xor_sync(0xffffffffu, lo_nbid, 2));
    lo_nbid = min(lo_nbid, __shfl_xor_sync(0xffffffffu, lo_nbid, 4));
    lo_nbid = min(lo_nbid, __shfl_xor_sync(0xffffffffu, lo_nbid, 8));
    lo_nbid = min(lo_nbid, __shfl_xor_sync(0xffffffffu, lo_nbid, 16));


    const int l16_swz = l16 & 7;
    const bool has_q1 = (q0 + 16) < nq;
    const bool full_q = (q0 + 32) <= nq && ((max_blocks & 1) == 0);

    for (int it = 0; it < WITER_R97; ++it) {
        const int64_t b0 = (((int64_t) blockIdx.y * WITER_R97 + it) * 8 + warp) * 16;
        if (b0 >= reach || b0 >= hi_nbid) break;
        const int64_t row = b0 + l16;
        const bool rv = row < reach && row < hi_nbid && row < max_blocks;
        const _Float16* kp = pooled_f16 + (rv ? row : 0) * IDX_DIM + 8 * g;
        sel_f8 acc0[IDX_HEADS], acc1[IDX_HEADS];
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            acc0[h] = sel_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            acc1[h] = sel_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
#pragma unroll 1
        for (int kk = 0; kk < IDX_DIM / 16; ++kk) {
            sel_h8 Bh_k = sel_h8{(_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0, (_Float16)0};
            if (rv) Bh_k = *reinterpret_cast<const sel_h8*>(kp + kk * 16);
            const int c8 = ((2 * kk + g) ^ l16_swz) * 8;
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const sel_h8 Ah0 = *reinterpret_cast<const sel_h8*>(&sq[h][l16][c8]);
                acc0[h] = wmma_f16(Ah0, Bh_k, acc0[h]);
                if (has_q1) {
                    const sel_h8 Ah1 = *reinterpret_cast<const sel_h8*>(&sq[h][16 + l16][c8]);
                    acc1[h] = wmma_f16(Ah1, Bh_k, acc1[h]);
                }
            }
        }
        const int64_t b = b0 + l16;
        if (full_q && (b0 + 16) <= lo_nbid && (b0 + 16) <= max_blocks) {
            // Fast branchless packed uint32_t stores (2x fewer global_store instructions, 4B aligned!)
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float s0 = 0.0f, s1 = 0.0f;
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float d0 = acc0[h][i], d1 = acc1[h][i];
                    s0 += d0 > 0.0f ? d0 : 0.0f;
                    s1 += d1 > 0.0f ? d1 : 0.0f;
                }
                const uint32_t h0 = (uint32_t) __builtin_bit_cast(uint16_t, (_Float16) fminf(s0, 65504.f));
                const uint32_t h1 = (uint32_t) __builtin_bit_cast(uint16_t, (_Float16) fminf(s1, 65504.f));
                const uint32_t h0_hi = __shfl_xor_sync(0xffffffffu, h0, 1);
                const uint32_t h1_hi = __shfl_xor_sync(0xffffffffu, h1, 1);
                if ((l16 & 1) == 0) {
                    const int64_t qi0 = q0 + 8 * g + i;
                    *reinterpret_cast<uint32_t*>(&out[qi0 * max_blocks + b]) = h0 | (h0_hi << 16);
                    *reinterpret_cast<uint32_t*>(&out[(qi0 + 16) * max_blocks + b]) = h1 | (h1_hi << 16);
                }
            }
        } else {
            const bool bv = b < max_blocks && b < hi_nbid;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int64_t qi0 = q0 + 8 * g + i;
                const int nb0 = __shfl_sync(0xffffffffu, nb_eff_ql, 8 * g + i);
                if (bv && qi0 < nq && b < nb0) {
                    float score = 0.0f;
#pragma unroll
                    for (int h = 0; h < IDX_HEADS; ++h) {
                        const float d = acc0[h][i];
                        score += d > 0.0f ? d : 0.0f;
                    }
                    out[qi0 * max_blocks + b] = __builtin_bit_cast(uint16_t, (_Float16) fminf(score, 65504.f));
                }
            }
            if (has_q1) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int64_t qi1 = q0 + 16 + 8 * g + i;
                    const int nb1 = __shfl_sync(0xffffffffu, nb_eff_ql, 16 + 8 * g + i);
                    if (bv && qi1 < nq && b < nb1) {
                        float score = 0.0f;
#pragma unroll
                        for (int h = 0; h < IDX_HEADS; ++h) {
                            const float d = acc1[h][i];
                            score += d > 0.0f ? d : 0.0f;
                        }
                        out[qi1 * max_blocks + b] = __builtin_bit_cast(uint16_t, (_Float16) fminf(score, 65504.f));
                    }
                }
            }
        }
    }
#else
    (void) pooled_f16; (void) q_idx; (void) steps; (void) nq; (void) max_blocks; (void) reach; (void) out;
    __trap();
#endif
}

// 4-CTA/CU 256-thread FP16-score top-k: reads uint4 (8 FP16 scores/load, 2x less HBM read than FP32 topk_v2!),
// 1024-bin 10-bit histogram (4 KB LDS, zero-bin register accumulator), 1-pass 32-bin resolve, 100% exact tie-break!
struct alignas(16) H16TopkSmem {
    union {
        int hist[4][996];                    // 15,936 B (0x7c00 >> 5 = 992 < 996; total LDS = 16,128 B <= 16,384 B -> 4 CTAs/CU!)
        struct {
            uint16_t ckey[2048];             //  4,096 B (full 15-bit key)
            int32_t  cidx[2048];             //  8,192 B
            uint32_t win[640];               //  2,560 B
        } p2;
    } u;
};

__global__ void __launch_bounds__(256, 4)
block_topk_wide_h16_r9700_kernel(const uint16_t* __restrict__ scores, const int32_t* __restrict__ steps,
                                 int64_t max_blocks, int64_t cap, int32_t* __restrict__ ids) {
    __shared__ H16TopkSmem S;
    __shared__ int s_h32[32];
    __shared__ int s_wscan[8];
    __shared__ int s_d0, s_above0, s_eq0, s_n_gt, s_n_cand, s_n_eq, s_sub_d, s_sub_above;

    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    const int width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += 256) out[j] = (int32_t) j;
        return;
    }
    const uint16_t* sc = scores + qi * max_blocks;
    const int w_tail = (int) (n_kv - n_bid * R);
    const int64_t nb_valid = w_tail > 0 ? (n_bid + 1) : n_bid;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : w_tail; };

    const uintptr_t addr = reinterpret_cast<uintptr_t>(sc);
    int64_t lead = (int64_t) (((16u - (unsigned) (addr & 15u)) >> 1) & 7u);
    if (lead > nb_valid) lead = nb_valid;
    const int64_t n8 = (nb_valid - lead) >> 3;
    const int64_t tail0 = lead + (n8 << 3);
    const uint4* sc8 = reinterpret_cast<const uint4*>(sc + lead);

    // Pass 1: 4-way privatized 996-bin histogram on u >> 5 (0..992) + zero-vector skip + pair-coalesced atomicAdd(2*R)!
#pragma unroll
    for (int i = t; i < 3984; i += 256) (&S.u.hist[0][0])[i] = 0;
    sel_lds_barrier();

    int* const my_h = S.u.hist[warp & 3];
    int zcnt = 0;
    auto add_pair = [&](uint32_t w) {
        if (w == 0u) { zcnt += 2 * R; return; }
        const uint32_t b0 = min((w & 0x7fffu) >> 5, 995u);
        const uint32_t b1 = min(((w >> 16) & 0x7fffu) >> 5, 995u);
        if (b0 == b1) {
            if (b0 == 0u) zcnt += 2 * R; else atomicAdd(&my_h[b0], 2 * R);
        } else {
            if (b0 == 0u) zcnt += R; else atomicAdd(&my_h[b0], R);
            if (b1 == 0u) zcnt += R; else atomicAdd(&my_h[b1], R);
        }
    };
    if (t < lead) {
        const uint32_t b0 = min(((uint32_t) sc[t] & 0x7fffu) >> 5, 995u);
        if (b0 == 0u) zcnt += R; else atomicAdd(&my_h[b0], R);
    }
    for (int64_t i = t; i < n8; i += 256) {
        const uint4 v = sc8[i];
        if ((v.x | v.y | v.z | v.w) == 0u) {
            zcnt += 8 * R;
        } else {
            add_pair(v.x);
            add_pair(v.y);
            add_pair(v.z);
            add_pair(v.w);
        }
    }
    if (tail0 + t < nb_valid) {
        const uint32_t b0 = min(((uint32_t) sc[tail0 + t] & 0x7fffu) >> 5, 995u);
        if (b0 == 0u) zcnt += R; else atomicAdd(&my_h[b0], R);
    }
    if (zcnt > 0) atomicAdd(&my_h[0], zcnt);
    if (t == 0 && w_tail > 0 && w_tail < R) {
        atomicAdd(&S.u.hist[0][min(((uint32_t) sc[n_bid] & 0x7fffu) >> 5, 995u)], w_tail - R);
    }
    sel_lds_barrier();

    // Prefix scan descending across 996 bins (4 bins/thread for t < 249)
    int local = 0;
    int bc[4] = {0, 0, 0, 0};
    const int base_desc = 995 - 4 * t;
    if (t < 249) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int bin = base_desc - j;
            bc[j] = (S.u.hist[0][bin] + S.u.hist[1][bin]) + (S.u.hist[2][bin] + S.u.hist[3][bin]);
            local += bc[j];
        }
    }
    int x = local;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_wscan[warp] = x;
    sel_lds_barrier();
    int prev = 0;
#pragma unroll
    for (int w2 = 0; w2 < 8; ++w2) if (w2 < warp) prev += s_wscan[w2];
    const int bef = prev + x - local, aft = prev + x;
    if (bef < width && (aft >= width || t == 255)) {
        int cum = bef, found = base_desc - 3, f_bef = cum, f_cnt = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int bin = base_desc - j;
            const int cnt = bc[j];
            if (cum + cnt >= width) { found = bin; f_bef = cum; f_cnt = cnt; break; }
            cum += cnt;
        }
        s_d0 = found; s_above0 = f_bef; s_eq0 = f_cnt;
    }
    sel_lds_barrier();

    const uint32_t d0 = (uint32_t) s_d0;
    const uint32_t d0_sh = d0 << 5;
    const uint32_t d0_hi = (d0 + 1u) << 5;
    const int above0 = s_above0;
    const int eq0 = s_eq0;

    uint32_t u_thr = 0u;
    int above_thr = above0;
    bool used_smem_cand = (width <= 2048) && (eq0 <= 2048 * R);
    if (used_smem_cand) {
        if (t == 0) { s_n_gt = 0; s_n_cand = 0; s_n_eq = 0; }
        sel_lds_barrier();
        auto push_u = [&](int64_t b, uint32_t u) {
            if (u >= d0_hi) {
                const int p = atomicAdd(&s_n_gt, 1);
                if (p < 640) S.u.p2.win[p] = ((uint32_t) b << 3) | (uint32_t) weight(b);
            } else {
                const int p = atomicAdd(&s_n_cand, 1);
                if (p < 2048) { S.u.p2.ckey[p] = (uint16_t) u; S.u.p2.cidx[p] = (int32_t) b; }
            }
        };
        auto check_pair = [&](int64_t b, uint32_t w) {
            const uint32_t u0 = w & 0xffffu, u1 = w >> 16;
            if (u0 >= d0_sh) push_u(b, u0);
            if (u1 >= d0_sh) push_u(b + 1, u1);
        };
        if (t < lead) { const uint32_t u = sc[t]; if (u >= d0_sh) push_u(t, u); }
        for (int64_t i = t; i < n8; i += 256) {
            const uint4 v = sc8[i];
            const int64_t b = lead + (i << 3);
            check_pair(b + 0, v.x);
            check_pair(b + 2, v.y);
            check_pair(b + 4, v.z);
            check_pair(b + 6, v.w);
        }
        if (tail0 + t < nb_valid) { const uint32_t u = sc[tail0 + t]; if (u >= d0_sh) push_u(tail0 + t, u); }
        sel_lds_barrier();

        const int n_cand = s_n_cand;
        if (n_cand <= 2048 && s_n_gt <= 640) {
            if (t < 32) s_h32[t] = 0;
            sel_lds_barrier();
            for (int i = t; i < n_cand; i += 256) atomicAdd(&s_h32[S.u.p2.ckey[i] & 31u], weight(S.u.p2.cidx[i]));
            sel_lds_barrier();
            if (t == 0) {
                int cum = above0, sd = 0;
                for (int d = 31; d >= 0; --d) {
                    if (cum + s_h32[d] >= width) { sd = d; break; }
                    cum += s_h32[d];
                }
                s_sub_d = sd; s_sub_above = cum;
            }
            sel_lds_barrier();
            u_thr = d0_sh | (uint32_t) s_sub_d;
            above_thr = s_sub_above;
            const int eq_budget = width - above_thr;
            for (int i = t; i < n_cand; i += 256) {
                const uint32_t k = S.u.p2.ckey[i];
                if (k > u_thr) {
                    const int p = atomicAdd(&s_n_gt, 1);
                    if (p < 640) S.u.p2.win[p] = ((uint32_t) S.u.p2.cidx[i] << 3) | (uint32_t) weight(S.u.p2.cidx[i]);
                } else if (k == u_thr) {
                    atomicAdd(&s_n_eq, 1);
                }
            }
            sel_lds_barrier();
            const int n_gt_all = s_n_gt, n_eq_all = s_n_eq;
            if (n_gt_all + n_eq_all <= 640) {
                if (n_eq_all > 0 && eq_budget > 0) {
                    // Every wave must read the count before lane zero reuses it as a cursor.
                    sel_lds_barrier();
                    if (t == 0) s_n_eq = 0;
                    sel_lds_barrier();
                    for (int i = t; i < n_cand; i += 256) {
                        if (S.u.p2.ckey[i] == u_thr) {
                            const int p = atomicAdd(&s_n_eq, 1);
                            S.u.p2.win[n_gt_all + p] = ((uint32_t) S.u.p2.cidx[i] << 3) | (uint32_t) weight(S.u.p2.cidx[i]);
                        }
                    }
                    sel_lds_barrier();
                    int eq_p2 = 1; while (eq_p2 < n_eq_all) eq_p2 <<= 1;
                    for (int i = t; i < eq_p2; i += 256)
                        reinterpret_cast<uint32_t*>(S.u.p2.cidx)[i] = (i < n_eq_all) ? S.u.p2.win[n_gt_all + i] : 0xffffffffu;
                    sel_lds_barrier();
                    w2_bitonic_sort_u32_lds(reinterpret_cast<uint32_t*>(S.u.p2.cidx), eq_p2, t, 256);
                    if (t == 0) {
                        int rem = eq_budget, added = 0;
                        for (int i = 0; i < n_eq_all && rem > 0; ++i) {
                            const uint32_t ent = reinterpret_cast<uint32_t*>(S.u.p2.cidx)[i];
                            const int w = (int) (ent & 7u), tk = rem < w ? rem : w;
                            S.u.p2.win[n_gt_all + added] = (ent & ~7u) | (uint32_t) tk;
                            rem -= tk; ++added;
                        }
                        s_n_gt = n_gt_all + added;
                    }
                    sel_lds_barrier();
                }
                const int n_win = s_n_gt;
                int wp2 = 1; while (wp2 < n_win) wp2 <<= 1;
                // S.u.p2.win holds 640 entries, while n_win in (512, 640] (e.g. 513 blocks when w_tail < R)
                // rounds up to wp2 = 1024; sorting win[] in-place overflows LDS by 1,536 B past the CTA's
                // 16 KiB shared-memory allocation. S.u.p2.cidx (2048 int32 = 8 KiB) is dead here and safely
                // holds the full wp2 <= 1024 sort array with zero extra LDS.
                uint32_t* sort_win = reinterpret_cast<uint32_t*>(S.u.p2.cidx);
                for (int i = t; i < wp2; i += 256) sort_win[i] = (i < n_win) ? S.u.p2.win[i] : 0xffffffffu;
                sel_lds_barrier();
                w2_bitonic_sort_u32_lds(sort_win, wp2, t, 256);
                int base_off = 0;
                for (int blk0 = 0; blk0 < n_win; blk0 += 256) {
                    const int idx = blk0 + t;
                    const int c0 = idx < n_win ? (int) (sort_win[idx] & 7u) : 0;
                    int p0 = c0;
#pragma unroll
                    for (int o = 1; o < 32; o <<= 1) {
                        const int y = __shfl_up_sync(0xffffffffu, p0, o);
                        if (lane >= o) p0 += y;
                    }
                    if (lane == 31) s_wscan[warp] = p0;
                    sel_lds_barrier();
                    int wp = 0;
#pragma unroll
                    for (int w2 = 0; w2 < 8; ++w2) if (w2 < warp) wp += s_wscan[w2];
                    const int off = base_off + wp + p0 - c0;
                    if (t == 255) s_sub_above = base_off + wp + p0;
                    sel_lds_barrier();
                    base_off = s_sub_above;
                    if (idx < n_win) {
                        const int32_t b = (int32_t) (sort_win[idx] >> 3);
                        for (int c = 0; c < c0; ++c) out[off + c] = b * R + c;
                    }
                    sel_lds_barrier();
                }
                return;
            }
        }
    }

    if (t < 32) s_h32[t] = 0;
    sel_lds_barrier();
    for (int64_t b = t; b < nb_valid; b += 256) {
        const uint16_t u = sc[b];
        if ((uint32_t) (u >> 5) == d0) atomicAdd(&s_h32[u & 31u], weight(b));
    }
    sel_lds_barrier();
    if (t == 0) {
        int cum = above0, sd = 0;
        for (int d = 31; d >= 0; --d) {
            if (cum + s_h32[d] >= width) { sd = d; break; }
            cum += s_h32[d];
        }
        s_sub_d = sd; s_sub_above = cum;
    }
    sel_lds_barrier();
    u_thr = d0_sh | (uint32_t) s_sub_d;
    int eq_rem = width - s_sub_above;
    int out_pos = 0;
    for (int64_t base = 0; base < nb_valid; base += 256) {
        const int64_t b = base + t;
        const uint16_t u = b < nb_valid ? sc[b] : 0u;
        const bool is_gt = (b < nb_valid) && (u > u_thr);
        const bool is_eq = (b < nb_valid) && (u == u_thr);
        const int w = b < nb_valid ? weight(b) : 0;
        int e_ex = is_eq ? w : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, e_ex, o);
            if (lane >= o) e_ex += y;
        }
        if (lane == 31) s_wscan[warp] = e_ex;
        sel_lds_barrier();
        int e_wp = 0;
#pragma unroll
        for (int w2 = 0; w2 < 8; ++w2) if (w2 < warp) e_wp += s_wscan[w2];
        const int eq_bef = e_wp + e_ex - (is_eq ? w : 0);
        const int eq_tot = e_wp + e_ex;
        if (t == 255) s_n_eq = eq_tot;
        sel_lds_barrier();
        const int take_eq = (is_eq && eq_bef < eq_rem) ? min(w, eq_rem - eq_bef) : 0;
        const int take = is_gt ? w : take_eq;
        int p_ex = take;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, p_ex, o);
            if (lane >= o) p_ex += y;
        }
        if (lane == 31) s_wscan[warp] = p_ex;
        sel_lds_barrier();
        int p_wp = 0;
#pragma unroll
        for (int w2 = 0; w2 < 8; ++w2) if (w2 < warp) p_wp += s_wscan[w2];
        const int my_off = out_pos + p_wp + p_ex - take;
        if (t == 255) s_n_gt = out_pos + p_wp + p_ex;
        sel_lds_barrier();
        for (int c = 0; c < take; ++c) out[my_off + c] = (int32_t) (b * R + c);
        out_pos = s_n_gt;
        eq_rem = max(0, eq_rem - s_n_eq);
        sel_lds_barrier();
    }
}
#endif   // __HIPCC__

#if defined(STRATA_Q4_LITE) && !defined(__HIPCC__)
// K4 (STRATA_QSA_SELECT_H16, sm_80+): 2x-3x less HBM traffic for QSA selection at 524K depth!
//   1. pooled_to_f16_cuda_kernel converts pooled[0..layer_active_max) FP32->FP16 ONCE per QSA layer into tail of sel_scores.
//   2. block_scores_tc_v2_h16_cuda_kernel (256 threads = 2 query halves x 4 heads, TCF_QT=64 -> 4x less pooled DRAM reads
//      than FP32 TCF_QT=32, 0 FP32->FP16 converts inside tile loop, writes uint16_t FP16 scores -> 2x less write BW).
//   3. block_topk_wide_h16_cuda_kernel (4 CTAs/SM, uint4 = 8 FP16 scores/load, 4-way privatized 996-bin hist + zero-skip).
__device__ __forceinline__ void w2_bitonic_sort_u32_cuda(uint32_t* arr, int n_pow2, int t, int nt) {
    for (int k = 2; k <= n_pow2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = t; i < n_pow2; i += nt) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const uint32_t a = arr[i], b = arr[ixj];
                    const bool asc = ((i & k) == 0);
                    if ((a > b) == asc) {
                        arr[i] = b;
                        arr[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ uint16_t score_to_h16_cuda(float s) {
    if (!(s > 0.0f)) return 0u;
    if (s >= 65504.0f) return 0x7bffu;
    return __half_as_ushort(__float2half_rn(s));
}

__global__ void __launch_bounds__(256)
pooled_to_f16_cuda_kernel(const float* __restrict__ src, uint32_t* __restrict__ dst, int64_t n_vec8) {
    const int64_t i = (int64_t) blockIdx.x * 256 + threadIdx.x;
    if (i >= n_vec8) return;
    const float4 v0 = reinterpret_cast<const float4*>(src)[2 * i + 0];
    const float4 v1 = reinterpret_cast<const float4*>(src)[2 * i + 1];
    const __half2 h0 = __floats2half2_rn(v0.x, v0.y);
    const __half2 h1 = __floats2half2_rn(v0.z, v0.w);
    const __half2 h2 = __floats2half2_rn(v1.x, v1.y);
    const __half2 h3 = __floats2half2_rn(v1.z, v1.w);
    uint4 out_v;
    out_v.x = *reinterpret_cast<const uint32_t*>(&h0);
    out_v.y = *reinterpret_cast<const uint32_t*>(&h1);
    out_v.z = *reinterpret_cast<const uint32_t*>(&h2);
    out_v.w = *reinterpret_cast<const uint32_t*>(&h3);
    reinterpret_cast<uint4*>(dst)[i] = out_v;
}

constexpr int TCF_QT64 = 64;
struct SmemTcV2H16Cuda {
    uint32_t sK[TCF_NB][IDX_DIM / 2];              //  8,192 B (packed f16x2, XOR-swizzled by (r & 7) << 2)
    float red[2][IDX_HEADS][TCF_QT][TCF_NB + 4];   // 36,864 B -> total 44 KiB <= 48 KiB static SMEM (2 CTAs/SM = 88 KiB!)
};

__global__ void __launch_bounds__(256, 1)  // (256, 2) caps 128 regs -> 8 B spills on CUDA 13.1 sm_86/89; this compiles 146 regs spill-free
block_scores_tc_v2_h16_cuda_kernel(const uint32_t* __restrict__ pooled_f16, const float* __restrict__ q_idx,
                                   const int32_t* __restrict__ steps, int64_t nq, int64_t sc_ld, int64_t reach,
                                   uint16_t* __restrict__ out) {
#if !STRATA_SEL_SM80
    (void) pooled_f16; (void) q_idx; (void) steps; (void) nq; (void) sc_ld; (void) reach; (void) out;
    __trap();
#else
    __shared__ __align__(16) SmemTcV2H16Cuda U;
    __shared__ int s_hi_nbid[2];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int qh = warp >> 2;          // 0 or 1 (which 32-query half)
    const int h = warp & 3;            // head 0..3
    const int gid = lane >> 2, tig = lane & 3;
    const int64_t q0_blk = (int64_t) blockIdx.x * TCF_QT64;
    const int64_t q0 = q0_blk + (int64_t) qh * TCF_QT;
    const int64_t b_first = (int64_t) blockIdx.y * TCF_ITER * TCF_NB;

    const int64_t qi_l = q0 + lane;
    const bool valid_l = qi_l < nq;
    const int my_nkv = valid_l ? steps[qi_l * kStepCount + kStepNKv] : 0;
    const int my_nbid = valid_l ? steps[qi_l * kStepCount + kStepNBid] : 0;
    const int my_w = valid_l ? steps[qi_l * kStepCount + kStepWidth] : 0;
    const bool sparse_l = valid_l && (my_nkv > my_w);
    const int my_eff_nbid = sparse_l ? my_nbid : 0;

    // blockIdx.y == 0 writes the unfinished tail block sentinel 0x7c00 (+inf FP16) for each sparse query
    if (blockIdx.y == 0 && h == 0 && sparse_l && (my_nkv - my_nbid * R) > 0 && my_nbid < sc_ld) {
        out[qi_l * sc_ld + my_nbid] = 0x7c00u;
    }

    int hi_half = my_eff_nbid;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) hi_half = max(hi_half, __shfl_xor_sync(0xffffffffu, hi_half, o));
    if (h == 0 && lane == 0) s_hi_nbid[qh] = hi_half;
    __syncthreads();
    const int hi_nbid = max(s_hi_nbid[0], s_hi_nbid[1]);
    if (b_first >= reach || b_first >= hi_nbid) return;
    const int64_t b_lim = (int64_t) hi_nbid < reach ? (int64_t) hi_nbid : reach;

    uint32_t aq[2][8][4];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int64_t row_a = q0 + m * 16 + gid;
        const int64_t row_b = q0 + m * 16 + gid + 8;
        const bool ra = row_a < nq, rb = row_b < nq;
        const float2* qa2 = reinterpret_cast<const float2*>(q_idx + (ra ? row_a : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM);
        const float2* qb2 = reinterpret_cast<const float2*>(q_idx + (rb ? row_b : 0) * (IDX_HEADS * IDX_DIM) + h * IDX_DIM);
#pragma unroll
        for (int s = 0; s < 8; ++s) {
            const float2 va0 = ra ? qa2[8 * s + tig]     : make_float2(0.f, 0.f);
            const float2 vb0 = rb ? qb2[8 * s + tig]     : make_float2(0.f, 0.f);
            const float2 va1 = ra ? qa2[8 * s + 4 + tig] : make_float2(0.f, 0.f);
            const float2 vb1 = rb ? qb2[8 * s + 4 + tig] : make_float2(0.f, 0.f);
            aq[m][s][0] = pack_f16x2<false>(va0.x, va0.y);
            aq[m][s][1] = pack_f16x2<false>(vb0.x, vb0.y);
            aq[m][s][2] = pack_f16x2<false>(va1.x, va1.y);
            aq[m][s][3] = pack_f16x2<false>(vb1.x, vb1.y);
        }
    }

    for (int it = 0; it < TCF_ITER; ++it) {
        const int64_t b0 = ((int64_t) blockIdx.y * TCF_ITER + it) * TCF_NB;
        if (b0 >= reach || b0 >= hi_nbid) break;
        __syncthreads();
#pragma unroll 1
        for (int i = t; i < TCF_NB * (IDX_DIM / 4); i += 256) {
            const int r = i >> 5, c = i & 31;
            uint2 v = make_uint2(0u, 0u);
            if (b0 + r < b_lim) v = reinterpret_cast<const uint2*>(pooled_f16 + (b0 + r) * (IDX_DIM / 2))[c];
            const int col_swz = (2 * c) ^ ((r & 7) << 2);
            *reinterpret_cast<uint2*>(&U.sK[r][col_swz]) = v;
        }
        __syncthreads();
#pragma unroll
        for (int m = 0; m < 2; ++m) {
            float acc[4][4];
#pragma unroll
            for (int n = 0; n < 4; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.f;
#pragma unroll
            for (int s = 0; s < 8; ++s) {
                const int swz = gid << 2;
                const int c0 = (8 * s + tig) ^ swz;
                const int c1 = (8 * s + 4 + tig) ^ swz;
#pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const uint32_t* kr = &U.sK[n * 8 + gid][0];
                    const uint32_t k0 = kr[c0], k1 = kr[c1];
                    mma_f16_k16<false>(acc[n], aq[m][s][0], aq[m][s][1], aq[m][s][2], aq[m][s][3], k0, k1);
                }
            }
            const int rbase = m * 16;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int c = n * 8 + 2 * tig;
                *reinterpret_cast<float2*>(&U.red[qh][h][rbase + gid][c]) =
                    make_float2(fmaxf(acc[n][0], 0.0f), fmaxf(acc[n][1], 0.0f));
                *reinterpret_cast<float2*>(&U.red[qh][h][rbase + gid + 8][c]) =
                    make_float2(fmaxf(acc[n][2], 0.0f), fmaxf(acc[n][3], 0.0f));
            }
        }
        __syncthreads();
        const int lt = t & 127;
        for (int e = lt; e < TCF_QT * TCF_NB; e += 128) {
            const int r = e >> 5, c = e & 31;
            const int nbid_r = __shfl_sync(0xffffffffu, my_eff_nbid, r);
            const int64_t qi = q0 + r, b = b0 + c;
            if (qi >= nq || b >= nbid_r || b >= sc_ld) continue;
            float score = 0.0f;
#pragma unroll
            for (int h2 = 0; h2 < IDX_HEADS; ++h2) score += U.red[qh][h2][r][c];
            out[qi * sc_ld + b] = score_to_h16_cuda(score);
        }
    }
#endif
}

struct alignas(16) H16TopkSmemCuda {
    union {
        int hist[4][996];
        struct {
            uint16_t ckey[2048];
            int32_t  cidx[2048];
            uint32_t win[640];
        } p2;
    } u;
};

__global__ void __launch_bounds__(256, 4)
block_topk_wide_h16_cuda_kernel(const uint16_t* __restrict__ scores, const int32_t* __restrict__ steps,
                                int64_t max_blocks, int64_t cap, int32_t* __restrict__ ids) {
    __shared__ H16TopkSmemCuda S;
    __shared__ int s_h32[32];
    __shared__ int s_wscan[8];
    __shared__ int s_d0, s_above0, s_eq0, s_n_gt, s_n_cand, s_n_eq, s_sub_d, s_sub_above;

    const int64_t qi = blockIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid];
    const int width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += 256) out[j] = (int32_t) j;
        return;
    }
    const uint16_t* sc = scores + qi * max_blocks;
    const int w_tail = (int) (n_kv - n_bid * R);
    const int64_t nb_valid = w_tail > 0 ? (n_bid + 1) : n_bid;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : w_tail; };

    const uintptr_t addr = reinterpret_cast<uintptr_t>(sc);
    int64_t lead = (int64_t) (((16u - (unsigned) (addr & 15u)) >> 1) & 7u);
    if (lead > nb_valid) lead = nb_valid;
    const int64_t n8 = (nb_valid - lead) >> 3;
    const int64_t tail0 = lead + (n8 << 3);
    const uint4* sc8 = reinterpret_cast<const uint4*>(sc + lead);

#pragma unroll
    for (int i = t; i < 3984; i += 256) (&S.u.hist[0][0])[i] = 0;
    __syncthreads();

    int* const my_h = S.u.hist[warp & 3];
    int zcnt = 0;
    auto add_pair = [&](uint32_t w) {
        if (w == 0u) { zcnt += 2 * R; return; }
        const uint32_t b0 = min((w & 0x7fffu) >> 5, 995u);
        const uint32_t b1 = min(((w >> 16) & 0x7fffu) >> 5, 995u);
        if (b0 == b1) {
            if (b0 == 0u) zcnt += 2 * R; else atomicAdd(&my_h[b0], 2 * R);
        } else {
            if (b0 == 0u) zcnt += R; else atomicAdd(&my_h[b0], R);
            if (b1 == 0u) zcnt += R; else atomicAdd(&my_h[b1], R);
        }
    };
    if (t < lead) {
        const uint32_t b0 = min(((uint32_t) sc[t] & 0x7fffu) >> 5, 995u);
        if (b0 == 0u) zcnt += R; else atomicAdd(&my_h[b0], R);
    }
    for (int64_t i = t; i < n8; i += 256) {
        const uint4 v = sc8[i];
        if ((v.x | v.y | v.z | v.w) == 0u) {
            zcnt += 8 * R;
        } else {
            add_pair(v.x);
            add_pair(v.y);
            add_pair(v.z);
            add_pair(v.w);
        }
    }
    if (tail0 + t < nb_valid) {
        const uint32_t b0 = min(((uint32_t) sc[tail0 + t] & 0x7fffu) >> 5, 995u);
        if (b0 == 0u) zcnt += R; else atomicAdd(&my_h[b0], R);
    }
    if (zcnt > 0) atomicAdd(&my_h[0], zcnt);
    if (t == 0 && w_tail > 0 && w_tail < R) {
        atomicAdd(&S.u.hist[0][min(((uint32_t) sc[n_bid] & 0x7fffu) >> 5, 995u)], w_tail - R);
    }
    __syncthreads();

    int local = 0;
    int bc[4] = {0, 0, 0, 0};
    const int base_desc = 995 - 4 * t;
    if (t < 249) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int bin = base_desc - j;
            bc[j] = (S.u.hist[0][bin] + S.u.hist[1][bin]) + (S.u.hist[2][bin] + S.u.hist[3][bin]);
            local += bc[j];
        }
    }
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
    for (int w2 = 0; w2 < 8; ++w2) if (w2 < warp) prev += s_wscan[w2];
    const int bef = prev + x - local, aft = prev + x;
    if (bef < width && (aft >= width || t == 255)) {
        int cum = bef, found = base_desc - 3, f_bef = cum, f_cnt = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int bin = base_desc - j;
            const int cnt = bc[j];
            if (cum + cnt >= width) { found = bin; f_bef = cum; f_cnt = cnt; break; }
            cum += cnt;
        }
        s_d0 = found; s_above0 = f_bef; s_eq0 = f_cnt;
    }
    __syncthreads();

    const uint32_t d0 = (uint32_t) s_d0;
    const uint32_t d0_sh = d0 << 5;
    const uint32_t d0_hi = (d0 + 1u) << 5;
    const int above0 = s_above0;
    const int eq0 = s_eq0;

    uint32_t u_thr = 0u;
    int above_thr = above0;
    bool used_smem_cand = (width <= 2048) && (eq0 <= 2048 * R);
    if (used_smem_cand) {
        if (t == 0) { s_n_gt = 0; s_n_cand = 0; s_n_eq = 0; }
        __syncthreads();
        auto push_u = [&](int64_t b, uint32_t u) {
            if (u >= d0_hi) {
                const int p = atomicAdd(&s_n_gt, 1);
                if (p < 640) S.u.p2.win[p] = ((uint32_t) b << 3) | (uint32_t) weight(b);
            } else {
                const int p = atomicAdd(&s_n_cand, 1);
                if (p < 2048) { S.u.p2.ckey[p] = (uint16_t) u; S.u.p2.cidx[p] = (int32_t) b; }
            }
        };
        auto check_pair = [&](int64_t b, uint32_t w) {
            const uint32_t u0 = w & 0xffffu, u1 = w >> 16;
            if (u0 >= d0_sh) push_u(b, u0);
            if (u1 >= d0_sh) push_u(b + 1, u1);
        };
        if (t < lead) { const uint32_t u = sc[t]; if (u >= d0_sh) push_u(t, u); }
        for (int64_t i = t; i < n8; i += 256) {
            const uint4 v = sc8[i];
            const int64_t b = lead + (i << 3);
            check_pair(b + 0, v.x);
            check_pair(b + 2, v.y);
            check_pair(b + 4, v.z);
            check_pair(b + 6, v.w);
        }
        if (tail0 + t < nb_valid) { const uint32_t u = sc[tail0 + t]; if (u >= d0_sh) push_u(tail0 + t, u); }
        __syncthreads();

        const int n_cand = s_n_cand;
        if (n_cand <= 2048 && s_n_gt <= 640) {
            if (t < 32) s_h32[t] = 0;
            __syncthreads();
            for (int i = t; i < n_cand; i += 256) atomicAdd(&s_h32[S.u.p2.ckey[i] & 31u], weight(S.u.p2.cidx[i]));
            __syncthreads();
            if (t == 0) {
                int cum = above0, sd = 0;
                for (int d = 31; d >= 0; --d) {
                    if (cum + s_h32[d] >= width) { sd = d; break; }
                    cum += s_h32[d];
                }
                s_sub_d = sd; s_sub_above = cum;
            }
            __syncthreads();
            u_thr = d0_sh | (uint32_t) s_sub_d;
            above_thr = s_sub_above;
            const int eq_budget = width - above_thr;
            for (int i = t; i < n_cand; i += 256) {
                const uint32_t k = S.u.p2.ckey[i];
                if (k > u_thr) {
                    const int p = atomicAdd(&s_n_gt, 1);
                    if (p < 640) S.u.p2.win[p] = ((uint32_t) S.u.p2.cidx[i] << 3) | (uint32_t) weight(S.u.p2.cidx[i]);
                } else if (k == u_thr) {
                    atomicAdd(&s_n_eq, 1);
                }
            }
            __syncthreads();
            const int n_gt_all = s_n_gt, n_eq_all = s_n_eq;
            if (n_gt_all + n_eq_all <= 640) {
                if (n_eq_all > 0 && eq_budget > 0) {
                    __syncthreads();
                    if (t == 0) s_n_eq = 0;
                    __syncthreads();
                    for (int i = t; i < n_cand; i += 256) {
                        if (S.u.p2.ckey[i] == u_thr) {
                            const int p = atomicAdd(&s_n_eq, 1);
                            S.u.p2.win[n_gt_all + p] = ((uint32_t) S.u.p2.cidx[i] << 3) | (uint32_t) weight(S.u.p2.cidx[i]);
                        }
                    }
                    __syncthreads();
                    int eq_p2 = 1; while (eq_p2 < n_eq_all) eq_p2 <<= 1;
                    for (int i = t; i < eq_p2; i += 256)
                        reinterpret_cast<uint32_t*>(S.u.p2.cidx)[i] = (i < n_eq_all) ? S.u.p2.win[n_gt_all + i] : 0xffffffffu;
                    __syncthreads();
                    w2_bitonic_sort_u32_cuda(reinterpret_cast<uint32_t*>(S.u.p2.cidx), eq_p2, t, 256);
                    if (t == 0) {
                        int rem = eq_budget, added = 0;
                        for (int i = 0; i < n_eq_all && rem > 0; ++i) {
                            const uint32_t ent = reinterpret_cast<uint32_t*>(S.u.p2.cidx)[i];
                            const int w = (int) (ent & 7u), tk = rem < w ? rem : w;
                            S.u.p2.win[n_gt_all + added] = (ent & ~7u) | (uint32_t) tk;
                            rem -= tk; ++added;
                        }
                        s_n_gt = n_gt_all + added;
                    }
                    __syncthreads();
                }
                const int n_win = s_n_gt;
                int wp2 = 1; while (wp2 < n_win) wp2 <<= 1;
                uint32_t* sort_win = reinterpret_cast<uint32_t*>(S.u.p2.cidx);
                for (int i = t; i < wp2; i += 256) sort_win[i] = (i < n_win) ? S.u.p2.win[i] : 0xffffffffu;
                __syncthreads();
                w2_bitonic_sort_u32_cuda(sort_win, wp2, t, 256);
                int base_off = 0;
                for (int blk0 = 0; blk0 < n_win; blk0 += 256) {
                    const int idx = blk0 + t;
                    const int c0 = idx < n_win ? (int) (sort_win[idx] & 7u) : 0;
                    int p0 = c0;
#pragma unroll
                    for (int o = 1; o < 32; o <<= 1) {
                        const int y = __shfl_up_sync(0xffffffffu, p0, o);
                        if (lane >= o) p0 += y;
                    }
                    if (lane == 31) s_wscan[warp] = p0;
                    __syncthreads();
                    int wp = 0;
#pragma unroll
                    for (int w2 = 0; w2 < 8; ++w2) if (w2 < warp) wp += s_wscan[w2];
                    const int off = base_off + wp + p0 - c0;
                    if (t == 255) s_sub_above = base_off + wp + p0;
                    __syncthreads();
                    base_off = s_sub_above;
                    if (idx < n_win) {
                        const int32_t b = (int32_t) (sort_win[idx] >> 3);
                        for (int c = 0; c < c0; ++c) out[off + c] = b * R + c;
                    }
                    __syncthreads();
                }
                return;
            }
        }
    }

    if (t < 32) s_h32[t] = 0;
    __syncthreads();
    for (int64_t b = t; b < nb_valid; b += 256) {
        const uint16_t u = sc[b];
        if ((uint32_t) (u >> 5) == d0) atomicAdd(&s_h32[u & 31u], weight(b));
    }
    __syncthreads();
    if (t == 0) {
        int cum = above0, sd = 0;
        for (int d = 31; d >= 0; --d) {
            if (cum + s_h32[d] >= width) { sd = d; break; }
            cum += s_h32[d];
        }
        s_sub_d = sd; s_sub_above = cum;
    }
    __syncthreads();
    u_thr = d0_sh | (uint32_t) s_sub_d;
    int eq_rem = width - s_sub_above;
    int out_pos = 0;
    for (int64_t base = 0; base < nb_valid; base += 256) {
        const int64_t b = base + t;
        const uint16_t u = b < nb_valid ? sc[b] : 0u;
        const bool is_gt = (b < nb_valid) && (u > u_thr);
        const bool is_eq = (b < nb_valid) && (u == u_thr);
        const int w = b < nb_valid ? weight(b) : 0;
        int e_ex = is_eq ? w : 0;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, e_ex, o);
            if (lane >= o) e_ex += y;
        }
        if (lane == 31) s_wscan[warp] = e_ex;
        __syncthreads();
        int e_wp = 0;
#pragma unroll
        for (int w2 = 0; w2 < 8; ++w2) if (w2 < warp) e_wp += s_wscan[w2];
        const int eq_bef = e_wp + e_ex - (is_eq ? w : 0);
        const int eq_tot = e_wp + e_ex;
        if (t == 255) s_n_eq = eq_tot;
        __syncthreads();
        const int take_eq = (is_eq && eq_bef < eq_rem) ? min(w, eq_rem - eq_bef) : 0;
        const int take = is_gt ? w : take_eq;
        int p_ex = take;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, p_ex, o);
            if (lane >= o) p_ex += y;
        }
        if (lane == 31) s_wscan[warp] = p_ex;
        __syncthreads();
        int p_wp = 0;
#pragma unroll
        for (int w2 = 0; w2 < 8; ++w2) if (w2 < warp) p_wp += s_wscan[w2];
        const int my_off = out_pos + p_wp + p_ex - take;
        if (t == 255) s_n_gt = out_pos + p_wp + p_ex;
        __syncthreads();
        for (int c = 0; c < take; ++c) out[my_off + c] = (int32_t) (b * R + c);
        out_pos = s_n_gt;
        eq_rem = max(0, eq_rem - s_n_eq);
        __syncthreads();
    }
}


bool qsa_select_h16_cuda_enabled() {
    auto flag_on = [](const char* k) -> bool {
        const char* v = std::getenv(k);
        return v && v[0] && v[0] != '0' && v[0] != 'f' && v[0] != 'F' && v[0] != 'n' && v[0] != 'N';
    };
    if (flag_on("STRATA_EXACT")) return false;
    const char* v = std::getenv("STRATA_QSA_SELECT_H16");
    return v && v[0] && flag_on("STRATA_QSA_SELECT_H16");
}
#endif


// without full sort (SORT_OUT=false in fast mode; SORT_OUT=true in exact mode sorts only the <=513 winning block IDs).
template <bool SORT_OUT>
__global__ void __launch_bounds__(256)
k_qsa_radix64_expand(const uint64_t* __restrict__ shortlist, const int32_t* __restrict__ shortlist_cnt,
                     const int32_t* __restrict__ steps, int64_t cap,
                     int32_t* __restrict__ ids, int32_t* __restrict__ fail_out) {
    __shared__ uint64_t s_ent[kLsaShortlistCap];
    __shared__ uint32_t s_hist[256];
    __shared__ int s_warp[8];
    __shared__ int s_digit, s_above, s_eq_tot;
    __shared__ uint32_t s_win_b[1024];
    __shared__ int s_win_cnt;

    const int64_t qi = blockIdx.x;
    const int t = threadIdx.x;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv];
    const int64_t n_bid = st[kStepNBid];
    const int64_t width = st[kStepWidth];
    int32_t* out = ids + qi * cap;

    if (n_kv <= width) {
        if (t == 0) fail_out[qi] = 0;
        for (int64_t j = t; j < n_kv; j += 256) out[j] = (int32_t) j;
        return;
    }

    const int cnt = shortlist_cnt[qi];
    if (cnt <= 0 || cnt > kLsaShortlistCap) {
        if (t == 0) fail_out[qi] = 1;
        return;
    }

    auto weight = [&](uint32_t b) -> int {
        return (int64_t) b < n_bid ? R : (int) (n_kv - n_bid * R);
    };

    const uint64_t* src = shortlist + qi * kLsaShortlistCap;
    int my_cells = 0;
    for (int i = t; i < cnt; i += 256) {
        const uint64_t e = src[i];
        s_ent[i] = e;
        const uint32_t b = ~(uint32_t) e;
        my_cells += weight(b);
    }
    const int cells_before = lsa_block_scan_256(my_cells, s_warp);
    if (t == 255) s_eq_tot = cells_before + my_cells;
    __syncthreads();
    if (s_eq_tot < (int) width) {
        if (t == 0) fail_out[qi] = 1;
        return;
    }
    if (t == 0) fail_out[qi] = 0;

    // 4-pass 8-bit radix cutoff on upper 32 bits (ordered_fp32 score)
    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[t] = 0;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int i = t; i < cnt; i += 256) {
            const uint64_t e = s_ent[i];
            const uint32_t sk = (uint32_t) (e >> 32);
            if ((sk & hi_mask) == (prefix & hi_mask)) {
                const int w = weight(~(uint32_t) e);
                if (w > 0) atomicAdd(&s_hist[(sk >> shift) & 255u], (uint32_t) w);
            }
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + (int) s_hist[d] >= (int) width) break;
                cum += (int) s_hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int eq_budget = (int) width - above;

    // Tie-break on lower 32 bits (~block_id) via 4-pass 8-bit radix cutoff only when eq_cells > eq_budget
    int my_eq = 0;
    for (int i = t; i < cnt; i += 256) {
        const uint64_t e = s_ent[i];
        if ((uint32_t) (e >> 32) == thr) my_eq += weight(~(uint32_t) e);
    }
    const int eq_pre = lsa_block_scan_256(my_eq, s_warp);
    if (t == 255) s_eq_tot = eq_pre + my_eq;
    __syncthreads();

    uint32_t id_thr = 0u;
    int id_eq_rem = eq_budget;
    const bool need_id_tie = (eq_budget > 0 && s_eq_tot > eq_budget);
    if (need_id_tie) {
        uint32_t id_pref = 0;
        int id_above = 0;
        for (int shift = 24; shift >= 0; shift -= 8) {
            s_hist[t] = 0;
            __syncthreads();
            const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
            for (int i = t; i < cnt; i += 256) {
                const uint64_t e = s_ent[i];
                if ((uint32_t) (e >> 32) == thr) {
                    const uint32_t inv_b = (uint32_t) e;
                    if ((inv_b & hi_mask) == (id_pref & hi_mask)) {
                        const int w = weight(~inv_b);
                        if (w > 0) atomicAdd(&s_hist[(inv_b >> shift) & 255u], (uint32_t) w);
                    }
                }
            }
            __syncthreads();
            if (t == 0) {
                int cum = id_above, d = 255;
                for (; d > 0; --d) {
                    if (cum + (int) s_hist[d] >= eq_budget) break;
                    cum += (int) s_hist[d];
                }
                s_digit = d;
                s_above = cum;
            }
            __syncthreads();
            id_pref |= (uint32_t) s_digit << shift;
            id_above = s_above;
            __syncthreads();
        }
        id_thr = id_pref;
        id_eq_rem = eq_budget - id_above;
    }

    auto take_cells = [&](uint64_t e) -> int {
        const uint32_t sk = (uint32_t) (e >> 32);
        const uint32_t inv_b = (uint32_t) e;
        const int w = weight(~inv_b);
        if (w <= 0) return 0;
        if (sk > thr) return w;
        if (sk < thr || eq_budget <= 0) return 0;
        if (!need_id_tie) return w;
        if (inv_b > id_thr) return w;
        if (inv_b == id_thr) return id_eq_rem < w ? id_eq_rem : w;
        return 0;
    };

    if constexpr (!SORT_OUT) {
        // Direct emit without any sort!
        int my_sel = 0;
        for (int i = t; i < cnt; i += 256) my_sel += take_cells(s_ent[i]);
        int wpos = lsa_block_scan_256(my_sel, s_warp);
        for (int i = t; i < cnt; i += 256) {
            const uint64_t e = s_ent[i];
            const int tk = take_cells(e);
            if (tk > 0) {
                const int64_t b = (int64_t) (~(uint32_t) e);
                for (int c = 0; c < tk; ++c) out[wpos++] = (int32_t) (b * R + c);
            }
        }
    } else {
        // Exact mode: collect <= 513 winning blocks (packed (b << 3) | tk) and sort only the winners
        if (t == 0) s_win_cnt = 0;
        __syncthreads();
        for (int i = t; i < cnt; i += 256) {
            const uint64_t e = s_ent[i];
            const int tk = take_cells(e);
            if (tk > 0) {
                const uint32_t b = ~(uint32_t) e;
                const int pos = atomicAdd(&s_win_cnt, 1);
                if (pos < 1024) s_win_b[pos] = (b << 3) | (uint32_t) tk;
            }
        }
        __syncthreads();
        const int nw = s_win_cnt < 1024 ? s_win_cnt : 1024;
        int n2 = 1;
        while (n2 < nw) n2 <<= 1;
        for (int i = nw + t; i < n2; i += 256) s_win_b[i] = 0xffffffffu;
        __syncthreads();
        for (int kk = 2; kk <= n2; kk <<= 1) {
            for (int j = kk >> 1; j > 0; j >>= 1) {
                for (int i = t; i < n2; i += 256) {
                    const int p = i ^ j;
                    if (p > i) {
                        const bool up = (i & kk) == 0;
                        const uint32_t a = s_win_b[i], b = s_win_b[p];
                        if ((a > b) == up) { s_win_b[i] = b; s_win_b[p] = a; }
                    }
                }
                __syncthreads();
            }
        }
        // Emit cells in ascending block order
        int my_sel = 0;
        const int per = (nw + 255) / 256;
        const int i0 = t * per;
        const int i1 = i0 + per < nw ? i0 + per : nw;
        for (int i = i0; i < i1; ++i) my_sel += (int) (s_win_b[i] & 7u);
        int wpos = lsa_block_scan_256(my_sel, s_warp);
        for (int i = i0; i < i1; ++i) {
            const uint32_t packed = s_win_b[i];
            const int64_t b = (int64_t) (packed >> 3);
            const int tk = (int) (packed & 7u);
            for (int c = 0; c < tk; ++c) out[wpos++] = (int32_t) (b * R + c);
        }
    }
}

// On-GPU exact fallback (0 D2H sync, 0 score matrix): only runs for queries where fail[qi] != 0
__global__ void __launch_bounds__(256)
k_qsa_lsa_fallback(const float* __restrict__ pooled, const float* __restrict__ dead,
                   const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
                   int64_t max_blocks, int64_t cap, const int32_t* __restrict__ fail_in,
                   int32_t* __restrict__ ids) {
    const int64_t qi = blockIdx.x;
    if (fail_in[qi] == 0) return;
    __shared__ uint32_t s_hist[256];
    __shared__ int s_warp[8];
    __shared__ int s_digit, s_above;
    const int t = threadIdx.x;
    const int lane = t & 31, warp = t >> 5;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv], n_bid = st[kStepNBid], width = st[kStepWidth];
    int32_t* out = ids + qi * cap;
    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += 256) out[j] = (int32_t) j;
        return;
    }
    const int64_t nb = (n_bid + 1) < max_blocks ? (n_bid + 1) : max_blocks;
    auto weight = [&](int64_t b) -> int { return b < n_bid ? R : (int) (n_kv - n_bid * R); };
    const float* qb = q_idx + qi * IDX_HEADS * IDX_DIM + lane * 4;
    float4 qh[IDX_HEADS];
#pragma unroll
    for (int h = 0; h < IDX_HEADS; ++h) qh[h] = *reinterpret_cast<const float4*>(qb + h * IDX_DIM);

    auto score_block = [&](int64_t b) -> uint32_t {
        const float* key = (b == n_bid) ? dead : (pooled + b * IDX_DIM);
        const float4 k4 = *reinterpret_cast<const float4*>(key + lane * 4);
        float sc = 0.0f;
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h) {
            float d = k4.x * qh[h].x + k4.y * qh[h].y + k4.z * qh[h].z + k4.w * qh[h].w;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
            if (d > 0.0f) sc += d;
        }
        if (b == n_bid && (n_kv % R) != 0) sc += 1e9f;
        return order_key(sc);
    };

    uint32_t prefix = 0;
    int above = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        s_hist[t] = 0;
        __syncthreads();
        const uint32_t hi_mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8));
        for (int64_t b = warp; b < nb; b += 8) {
            const int w = weight(b);
            if (w == 0) continue;
            const uint32_t sk = score_block(b);
            if (lane == 0 && (sk & hi_mask) == (prefix & hi_mask)) atomicAdd(&s_hist[(sk >> shift) & 255u], (uint32_t) w);
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = 255;
            for (; d > 0; --d) {
                if (cum + (int) s_hist[d] >= (int) width) break;
                cum += (int) s_hist[d];
            }
            s_digit = d;
            s_above = cum;
        }
        __syncthreads();
        prefix |= (uint32_t) s_digit << shift;
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int eq_budget = (int) width - above;

    // Partition blocks contiguously across 8 warps so output is ascending
    const int64_t per_w = (nb + 7) / 8;
    const int64_t b0 = (int64_t) warp * per_w;
    const int64_t b1 = (b0 + per_w < nb) ? (b0 + per_w) : nb;
    int w_gt = 0, w_eq = 0;
    for (int64_t b = b0; b < b1; ++b) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t sk = score_block(b);
        if (lane == 0) {
            if (sk > thr) w_gt += w;
            else if (sk == thr) w_eq += w;
        }
    }
    if (lane == 0) s_warp[warp] = w_eq;
    __syncthreads();
    int eq_before = 0;
    for (int w = 0; w < warp; ++w) eq_before += s_warp[w];
    int my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > w_eq) my_eq = w_eq;
    __syncthreads();
    if (lane == 0) s_warp[warp] = w_gt + my_eq;
    __syncthreads();
    int wpos = 0;
    for (int w = 0; w < warp; ++w) wpos += s_warp[w];
    int eq_left = my_eq;
    for (int64_t b = b0; b < b1; ++b) {
        const int w = weight(b);
        if (w == 0) continue;
        const uint32_t sk = score_block(b);
        if (lane == 0) {
            if (sk > thr) {
                for (int c = 0; c < w; ++c) out[wpos++] = (int32_t) (b * R + c);
            } else if (sk == thr && eq_left > 0) {
                const int tk = eq_left < w ? eq_left : w;
                for (int c = 0; c < tk; ++c) out[wpos++] = (int32_t) (b * R + c);
                eq_left -= tk;
            }
        }
    }
}

struct LsaDevBuf {
    void* ptr = nullptr;
    uint64_t bytes = 0;
};
LsaDevBuf g_lsa_buf[64];

void* lsa_get_scratch(int dev, uint64_t need) {
    if (dev < 0 || dev >= 64) return nullptr;
    if (g_lsa_buf[dev].bytes >= need && g_lsa_buf[dev].ptr) return g_lsa_buf[dev].ptr;
    if (g_lsa_buf[dev].ptr) {
        cudaFree(g_lsa_buf[dev].ptr);
        g_lsa_buf[dev].ptr = nullptr;
        g_lsa_buf[dev].bytes = 0;
    }
    if (cudaMalloc(&g_lsa_buf[dev].ptr, (size_t) need) != cudaSuccess) {
        cudaGetLastError();
        g_lsa_buf[dev].ptr = nullptr;
        return nullptr;
    }
    g_lsa_buf[dev].bytes = need;
    return g_lsa_buf[dev].ptr;
}

}  // namespace

bool qsa_lsa_scan_enabled() {
    const char* v = std::getenv("STRATA_QSA_LSA_SCAN");
    if (v && v[0]) return lsa_env_truthy("STRATA_QSA_LSA_SCAN");
#if defined(__HIPCC__)
    if (strata::core::r9700_pf_fast() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_LSA", true)) return true;
#endif
    return lsa_env_truthy("STRATA_Q4_ARCH") || lsa_env_truthy("STRATA_Q4_ARCH_EXACT");
}

bool qsa_lsa_exact_mode() {
    return lsa_env_truthy("STRATA_EXACT") || lsa_env_truthy("STRATA_Q4_ARCH_EXACT") ||
           lsa_env_truthy("STRATA_QSA_LSA_SCAN_EXACT");
}

int64_t qsa_lsa_min_blocks() {
    const char* v = std::getenv("STRATA_QSA_LSA_MIN_TOK");
#if defined(__HIPCC__)
    const int64_t dflt_tok = (strata::core::r9700_pf_fast() && strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_LSA", true)) ? 2048 : 65536;
#else
    const int64_t dflt_tok = 65536;
#endif
    int64_t min_tok = (v && v[0]) ? (int64_t) std::atoll(v) : dflt_tok;
    if (min_tok < 2048) min_tok = 2048;
    return (min_tok + R - 1) / R;
}

int64_t qsa_lsa_bucket_blocks(int64_t n_kv, int64_t max_blocks) {
    if (max_blocks <= 0) return 1;
    int64_t need = (n_kv >> 2) + 1;
    if (need < 1) need = 1;
    if (need >= max_blocks) return max_blocks;
    if (need <= 256) return max_blocks < 256 ? max_blocks : 256;
    int64_t p = 256;
    while ((p << 1) <= need) p <<= 1;
    const int64_t step = p >> 3;   // 0.125 * 2^e -> 1.000, 1.125, 1.250, ..., 2.000 * 2^e
    int64_t bucket = ((need + step - 1) / step) * step;
    if (bucket > max_blocks) bucket = max_blocks;
    return bucket;
}

uint64_t qsa_lsa_scratch_bytes(int64_t nq) {
    if (nq <= 0) return 0;
    const auto al16 = [](uint64_t x) { return (x + 15ull) & ~15ull; };
    return al16((uint64_t) nq * kLsaShortlistCap * sizeof(uint64_t)) +
           al16((uint64_t) nq * sizeof(float)) +
           al16((uint64_t) nq * sizeof(int32_t)) +
           al16((uint64_t) nq * sizeof(int32_t));
}

bool qsa_block_select_lsa(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                          int64_t nq, int64_t max_blocks, int64_t cap, const QsaShapes& s, int32_t* ids,
                          void* stream, int64_t active_blocks, void* scratch, uint64_t scratch_bytes,
                          int64_t pooled_prep_blocks) {
    if (nq <= 0) return true;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R ||
        cap < qsa_selection_width(kTopkMaxCells, s) || !pooled || !dead || !q_idx || !steps || !ids) {
        return false;
    }
    const int64_t reach = (active_blocks > 0 && active_blocks < max_blocks) ? active_blocks : max_blocks;
#if defined(__HIPCC__)
    // STRATA_R9700_Q4 (gfx1201): 2x-BW FP16-score WMMA + 4-CTA/CU FP16 top-k (halves 257 GB -> 128 GB at 128K!).
    // Reuses caller's sel_scores buffer as uint16_t[nq, max_blocks] (half its FP32 size -> 0 extra VRAM!).
    if (!qsa_lsa_exact_mode() && sel_gfx12_device() && strata::core::r9700_pf_fast() &&
#if defined(_WIN32)
        // Windows WDDM R9700: default to WMMA LSA path (0 faults across 64K/128K/256K); opt-in via STRATA_R9700_Q4_PF_SEL_H16=1.
        strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_SEL_H16", false) &&
#else
        strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_SEL_H16", true) &&
#endif
        scratch != nullptr && scratch_bytes >= (uint64_t) nq * (uint64_t) ((reach + 7) & ~7) * sizeof(uint16_t)) {
        const int64_t sc_ld = (reach + 7) & ~7;
        int h16_dev = -1;
        if (cudaGetDevice(&h16_dev) != cudaSuccess) { (void) cudaGetLastError(); h16_dev = -1; }
        static strata::core::PerDeviceScratch<_Float16> s_h16_pf;
        const int64_t conv_blocks = pooled_prep_blocks > reach ? pooled_prep_blocks : reach;
        const int64_t need_f16 = conv_blocks * IDX_DIM;
        const int64_t alloc_f16 = (max_blocks > conv_blocks ? max_blocks : conv_blocks) * IDX_DIM;
        cudaStream_t st = (cudaStream_t) stream;
        const auto h16_res = s_h16_pf.ensure(
            h16_dev, need_f16, alloc_f16,
            [&] { (void) cudaStreamSynchronize(st); },
            [](_Float16* p) { (void) cudaFree(p); },
            [](_Float16** p, int64_t elems) {
                if (cudaMalloc((void**) p, (size_t) elems * sizeof(_Float16)) == cudaSuccess) return true;
                (void) cudaGetLastError();
                return false;
            });
        if (h16_res.ptr != nullptr) {
            if (pooled_prep_blocks >= 0 || h16_res.allocated) {
                const int64_t nv8 = need_f16 / 8;
                pooled_to_f16_r9700_kernel<<<(unsigned) ((nv8 + 255) / 256), 256, 0, st>>>(pooled, h16_res.ptr, nv8);
            }
            const int64_t per = (int64_t) 8 * WITER_R97 * 16;
            const dim3 grid((unsigned) ((nq + WQT_R97 - 1) / WQT_R97), (unsigned) ((reach + per - 1) / per));
            uint16_t* h16_sc = reinterpret_cast<uint16_t*>(scratch);
            block_scores_wmma_h16_r9700_kernel<<<grid, 256, 0, st>>>(h16_res.ptr, q_idx, steps, nq, sc_ld, reach, h16_sc);
            block_topk_wide_h16_r9700_kernel<<<(unsigned) nq, 256, 0, st>>>(h16_sc, steps, sc_ld, cap, ids);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_select_h16_r9700: %s\n", cudaGetErrorString(e)); std::exit(1); }
            return true;
        }
    }

#elif defined(STRATA_Q4_LITE) && !defined(__HIPCC__)
    // K4 (CUDA sm_80+, STRATA_QSA_SELECT_H16=1): pooled_f16 (fixed tail of sel_scores) + TCF_QT=64 H16 scorer + 4-CTA/SM H16 topk.
    if (qsa_select_h16_cuda_enabled() && scratch != nullptr) {
        static int s_h16_cc[64] = {};
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
            if (s_h16_cc[dev] == 0) {
                cudaFuncAttributes fa = {};
                s_h16_cc[dev] = (cudaFuncGetAttributes(&fa, block_scores_tc_v2_h16_cuda_kernel) == cudaSuccess &&
                                  fa.binaryVersion >= 80) ? 1 : 2;
            }
            if (s_h16_cc[dev] == 1) {
                const int64_t sc_ld = (reach + 7) & ~7;
                const uint64_t h16_bytes = ((uint64_t) nq * (uint64_t) sc_ld * sizeof(uint16_t) + 255ull) & ~255ull;
                const uint64_t pooled_max_bytes = ((uint64_t) max_blocks * (uint64_t) IDX_DIM * sizeof(uint16_t) + 255ull) & ~255ull;
                if (scratch_bytes >= h16_bytes + pooled_max_bytes) {
                    const uint64_t pooled_off = (scratch_bytes - pooled_max_bytes) & ~255ull;
                    uint16_t* h16_sc = reinterpret_cast<uint16_t*>(scratch);
                    uint32_t* pooled_f16 = reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(scratch) + pooled_off);
                    cudaStream_t st = (cudaStream_t) stream;
                    if (pooled_prep_blocks >= 0) {
                        const int64_t conv_blocks = pooled_prep_blocks > reach ? pooled_prep_blocks : reach;
                        const int64_t n_vec8 = (conv_blocks * IDX_DIM) / 8;
                        pooled_to_f16_cuda_kernel<<<(unsigned) ((n_vec8 + 255) / 256), 256, 0, st>>>(pooled, pooled_f16, n_vec8);
                    }
                    const int64_t per = (int64_t) TCF_ITER * TCF_NB;
                    const dim3 grid((unsigned) ((nq + TCF_QT64 - 1) / TCF_QT64), (unsigned) ((reach + per - 1) / per));
                    block_scores_tc_v2_h16_cuda_kernel<<<grid, 256, 0, st>>>(pooled_f16, q_idx, steps, nq, sc_ld, reach, h16_sc);
                    block_topk_wide_h16_cuda_kernel<<<(unsigned) nq, 256, 0, st>>>(h16_sc, steps, sc_ld, cap, ids);
                    const cudaError_t e = cudaGetLastError();
                    if (e != cudaSuccess) { std::fprintf(stderr, "qsa_block_select_h16_cuda: %s\n", cudaGetErrorString(e)); std::exit(1); }
                    return true;
                }
            }
        }
    }
#endif

    const uint64_t need = qsa_lsa_scratch_bytes(nq);
    uint8_t* base = nullptr;
    if (scratch && scratch_bytes >= need) {
        base = static_cast<uint8_t*>(scratch);
    } else {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
        base = static_cast<uint8_t*>(lsa_get_scratch(dev, need));
        if (!base) return false;
    }
    const auto al16 = [](uint64_t x) { return (x + 15ull) & ~15ull; };
    uint64_t* d_shortlist = reinterpret_cast<uint64_t*>(base);
    base += al16((uint64_t) nq * kLsaShortlistCap * sizeof(uint64_t));
    float* d_theta = reinterpret_cast<float*>(base);
    base += al16((uint64_t) nq * sizeof(float));
    int32_t* d_cnt = reinterpret_cast<int32_t*>(base);
    base += al16((uint64_t) nq * sizeof(int32_t));
    int32_t* d_fail = reinterpret_cast<int32_t*>(base);

    cudaStream_t st = (cudaStream_t) stream;
    const bool exact = qsa_lsa_exact_mode();
    const int target_cands = exact ? 1024 : 896;

    // Pass 1: Floyd-Rivest stride-24 register/SMEM threshold estimation (0 HBM score writes!)
    k_qsa_sample_threshold<<<(unsigned) nq, 256, 0, st>>>(
        pooled, q_idx, steps, max_blocks, target_cands, d_theta, d_cnt, d_fail);

    // Pass 2: Tiled scan filtering score >= theta_i - 1e-4 in registers -> global shortlist
    bool use_tc = false;
#if !defined(__HIPCC__)
    if (!exact && nq >= 8 && std::getenv("STRATA_QSA_WARP") == nullptr) {
        static int sm80_ok[64] = {};
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
            if (sm80_ok[dev] == 0) {
                int maj = 0;
                cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
                sm80_ok[dev] = (maj >= 8) ? 1 : 2;
            }
            use_tc = (sm80_ok[dev] == 1);
        }
    }
#endif
    bool hip_wmma_used = false;
#if defined(__HIPCC__)
    if (!exact && nq >= 8 && sel_gfx12_device() && strata::core::r9700_pf_fast()) {
        int lsa_dev = -1;
        if (cudaGetDevice(&lsa_dev) != cudaSuccess) { (void) cudaGetLastError(); lsa_dev = -1; }
        static strata::core::PerDeviceScratch<_Float16> s_lsa_pf16;
        const int64_t need_f16 = reach * IDX_DIM;
        const int64_t alloc_f16 = (max_blocks > reach ? max_blocks : reach) * IDX_DIM;
        const auto lsa_res = s_lsa_pf16.ensure(
            lsa_dev, need_f16, alloc_f16,
            [&] { (void) cudaStreamSynchronize(st); },
            [](_Float16* p) { (void) cudaFree(p); },
            [](_Float16** p, int64_t elems) {
                if (cudaMalloc((void**) p, (size_t) elems * sizeof(_Float16)) == cudaSuccess) return true;
                (void) cudaGetLastError();
                return false;
            });
        if (lsa_res.ptr != nullptr) {
            const int64_t nv8 = need_f16 / 8;
            pooled_to_f16_r9700_kernel<<<(unsigned) ((nv8 + 255) / 256), 256, 0, st>>>(pooled, lsa_res.ptr, nv8);
            const int64_t per = (int64_t) 8 * WITER_R97 * 16;
            const dim3 grid((unsigned) ((nq + WQT_R97 - 1) / WQT_R97), (unsigned) ((reach + per - 1) / per));
            k_qsa_wmma_shortlist_r9700<<<grid, 256, 0, st>>>(
                lsa_res.ptr, dead, q_idx, steps, nq, max_blocks, reach, d_theta, d_shortlist, d_cnt);
            hip_wmma_used = true;
        }
    }
#endif
#if !defined(__HIPCC__)
    if (use_tc) {
        const dim3 grid((unsigned) ((nq + TC_QT - 1) / TC_QT),
                        (unsigned) ((reach + TC2_ITER * TC_NB - 1) / (TC2_ITER * TC_NB)));
        k_qsa_tc_shortlist<<<grid, 128, 0, st>>>(
            pooled, dead, q_idx, steps, nq, max_blocks, reach, d_theta, d_shortlist, d_cnt);
    } else
#endif
    if (!hip_wmma_used) {
        const dim3 grid((unsigned) ((reach + 255) / 256), (unsigned) nq);
        k_qsa_fp32_shortlist<<<grid, 256, 0, st>>>(
            pooled, dead, q_idx, steps, nq, max_blocks, reach, d_theta, d_shortlist, d_cnt);
    }

    // Pass 3: 4-pass 8-bit radix cutoff on packed (ordered_fp32(score) << 32) | (~block_id)
    // On HIP, always sort ids in ascending order (even for 1-7 row tails where hip_wmma_used is false)
    // because downstream R9700 block-union kernels expect sorted per-query block lists.
#if defined(__HIPCC__)
    k_qsa_radix64_expand<true><<<(unsigned) nq, 256, 0, st>>>(d_shortlist, d_cnt, steps, cap, ids, d_fail);
#else
    if (exact || hip_wmma_used) {
        k_qsa_radix64_expand<true><<<(unsigned) nq, 256, 0, st>>>(d_shortlist, d_cnt, steps, cap, ids, d_fail);
    } else {
        k_qsa_radix64_expand<false><<<(unsigned) nq, 256, 0, st>>>(d_shortlist, d_cnt, steps, cap, ids, d_fail);
    }
#endif

    // Automatic on-GPU fallback for any query that overflowed/underflowed shortlist (0 D2H sync!)
    k_qsa_lsa_fallback<<<(unsigned) nq, 256, 0, st>>>(pooled, dead, q_idx, steps, max_blocks, cap, d_fail, ids);

    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_block_select_lsa: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

// =================================================================================================
// PR 3.3 (--qsa-lsa / STRATA_QSA_WARD_LSA): Opt-in Semantic Mutual-NN Ward Clustering
// =================================================================================================
namespace {
