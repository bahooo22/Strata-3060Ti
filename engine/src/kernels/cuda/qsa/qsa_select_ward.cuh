// qsa: the Ward clustering select (PR 3.3) kernels in their own anonymous namespace

#pragma once

constexpr int kWardTkT = 512;
constexpr int kWardTkWarps = kWardTkT / 32;
constexpr int kWardTkBins = 4096;
constexpr int kWardTkMaxCand = 2048;
constexpr int kWardTkMaxWin = 1024;

union WardTkSmem {
    int hist[kWardTkBins];
    struct {
        uint32_t ckey[kWardTkMaxCand];
        int32_t  cidx[kWardTkMaxCand];
    } c;
};

__device__ __forceinline__ int ward_block_scan_512(int val, int* s_warp) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    int x = val;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, off);
        if (lane >= off) x += y;
    }
    if (lane == 31) s_warp[warp] = x;
    __syncthreads();
    int prev = 0;
#pragma unroll
    for (int w = 0; w < kWardTkWarps; ++w) {
        if (w < warp) prev += s_warp[w];
    }
    __syncthreads();
    return prev + x - val;
}

// 2-pass 512-thread 12-bit + SMEM candidate radix select over Ward centroids + exact tail blocks, expanding winners.
// Zero item_weights HBM buffer (reads 1-byte member_cnt directly from L2). Grid: (nq), Block: 512.
__global__ void __launch_bounds__(kWardTkT, 2)
k_qsa_ward_topk_expand(QsaWardState ward, const float* __restrict__ item_scores,
                       const int32_t* __restrict__ steps,
                       int64_t item_stride, int64_t cap, int32_t* __restrict__ ids) {
    __shared__ __align__(16) WardTkSmem U;
    __shared__ int32_t s_win_idx[kWardTkMaxWin];
    __shared__ int32_t s_win_tk[kWardTkMaxWin];
    __shared__ int s_h2[256];
    __shared__ int s_wscan[kWardTkWarps];
    __shared__ int s_d0, s_above0, s_eq0, s_n_win, s_n_cand, s_digit, s_above;

    const int64_t qi = blockIdx.x;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int32_t* st = steps + qi * kStepCount;
    const int64_t n_kv = st[kStepNKv];
    const int64_t n_bid = st[kStepNBid];
    const int width = (int) st[kStepWidth];
    int32_t* out = ids + qi * cap;

    if (n_kv <= width) {
        for (int64_t j = t; j < n_kv; j += kWardTkT) out[j] = (int32_t) j;
        return;
    }

    const int cw_all = *ward.clustered_wins;
    const int cw_q = (int) ((n_bid >= kWardWinBlocks + kWardExactTailBlocks)
                                ? ((n_bid - kWardExactTailBlocks) / kWardWinBlocks)
                                : 0);
    const int cw = cw_all < cw_q ? cw_all : cw_q;
    const int64_t n_cent = (int64_t) cw * kWardCentroids;
    const int64_t b_exact0 = (int64_t) cw * kWardWinBlocks;
    const int64_t n_items_raw = n_cent + ((n_bid + 1) - b_exact0);
    const int64_t n_items = n_items_raw < item_stride ? n_items_raw : item_stride;
    const int w_tail = (int) (n_kv - n_bid * R);

    auto item_weight = [&](int64_t idx) -> int {
        if (idx < n_cent) return (int) ward.member_cnt[idx] * R;
        const int64_t b = b_exact0 + (idx - n_cent);
        return b < n_bid ? R : w_tail;
    };

    const float* sc = item_scores + qi * item_stride;

    // Pass 0: 12-bit 4096-bin coalesced histogram (1 global read of item_scores)
#pragma unroll
    for (int i = t; i < kWardTkBins; i += kWardTkT) U.hist[i] = 0;
    __syncthreads();
    for (int64_t i = t; i < n_items; i += kWardTkT) {
        const int w = item_weight(i);
        if (w > 0) atomicAdd(&U.hist[order_key(sc[i]) >> 20], w);
    }
    __syncthreads();

    int local = 0;
    const int base_desc = (kWardTkBins - 1) - 8 * t;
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
    for (int w2 = 0; w2 < kWardTkWarps; ++w2) {
        if (w2 < warp) prev += s_wscan[w2];
    }
    const int before_t = prev + x - local;
    const int after_t = prev + x;
    if (before_t < width && (after_t >= width || t == kWardTkT - 1)) {
        int cum = before_t, found = base_desc - 7, found_before = cum, found_cnt = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int bin = base_desc - j;
            const int cnt = U.hist[bin];
            if (cum + cnt >= width) {
                found = bin; found_before = cum; found_cnt = cnt; break;
            }
            cum += cnt;
        }
        s_d0 = found; s_above0 = found_before; s_eq0 = found_cnt;
    }
    __syncthreads();

    const uint32_t d0 = (uint32_t) s_d0;
    const int above0 = s_above0;
    const int eq0 = s_eq0;

    // Pass 1: Compact hi > d0 winners and hi == d0 border candidates into SMEM (2nd and FINAL global read!)
    if (eq0 <= kWardTkMaxCand * R) {
        if (t == 0) { s_n_win = 0; s_n_cand = 0; }
        __syncthreads();
        for (int64_t i = t; i < n_items; i += kWardTkT) {
            const int w = item_weight(i);
            if (w <= 0) continue;
            const uint32_t k = order_key(sc[i]);
            const uint32_t hi = k >> 20;
            if (hi > d0) {
                const int p = atomicAdd(&s_n_win, 1);
                if (p < kWardTkMaxWin) { s_win_idx[p] = (int32_t) i; s_win_tk[p] = w; }
            } else if (hi == d0) {
                const int p = atomicAdd(&s_n_cand, 1);
                if (p < kWardTkMaxCand) { U.c.ckey[p] = k; U.c.cidx[p] = (int32_t) i; }
            }
        }
        __syncthreads();
        const int n_cand = s_n_cand;
        if (n_cand <= kWardTkMaxCand && s_n_win <= kWardTkMaxWin) {
            uint32_t prefix = d0 << 20;
            int above = above0;
            const int shifts[3] = {12, 4, 0};
            const uint32_t masks[3] = {0xffu, 0xffu, 0x0fu};
            const uint32_t hmasks[3] = {0xfff00000u, 0xfffff000u, 0xfffffff0u};
#pragma unroll
            for (int pass = 0; pass < 3; ++pass) {
                const int sh = shifts[pass];
                const uint32_t mk = masks[pass];
                const uint32_t hmk = hmasks[pass];
                if (t < 256) s_h2[t] = 0;
                __syncthreads();
                for (int i = t; i < n_cand; i += kWardTkT) {
                    const uint32_t k = U.c.ckey[i];
                    if ((k & hmk) == prefix) atomicAdd(&s_h2[(k >> sh) & mk], item_weight(U.c.cidx[i]));
                }
                __syncthreads();
                if (t == 0) {
                    int cum = above, d = (int) mk;
                    for (; d > 0; --d) {
                        if (cum + s_h2[d] >= width) break;
                        cum += s_h2[d];
                    }
                    s_digit = d; s_above = cum;
                }
                __syncthreads();
                prefix |= ((uint32_t) s_digit << sh);
                above = s_above;
                __syncthreads();
            }
            const uint32_t thr = prefix;
            int eq_budget = width - above;
            for (int i = t; i < n_cand; i += kWardTkT) {
                if (U.c.ckey[i] > thr) {
                    const int p = atomicAdd(&s_n_win, 1);
                    if (p < kWardTkMaxWin) {
                        s_win_idx[p] = U.c.cidx[i];
                        s_win_tk[p] = item_weight(U.c.cidx[i]);
                    }
                }
            }
            __syncthreads();
            if (t == 0 && eq_budget > 0) {
                for (int i = 0; i < n_cand && eq_budget > 0; ++i) {
                    if (U.c.ckey[i] == thr) {
                        const int32_t idx = U.c.cidx[i];
                        const int w = item_weight(idx);
                        const int tk = eq_budget < w ? eq_budget : w;
                        const int p = s_n_win;
                        if (p < kWardTkMaxWin) { s_win_idx[p] = idx; s_win_tk[p] = tk; s_n_win = p + 1; }
                        eq_budget -= tk;
                    }
                }
            }
            __syncthreads();
            const int n_win = s_n_win < kWardTkMaxWin ? s_n_win : kWardTkMaxWin;
            const int per = (n_win + kWardTkT - 1) / kWardTkT;
            const int i0 = t * per;
            const int i1 = i0 + per < n_win ? i0 + per : n_win;
            int my_sel = 0;
            for (int i = i0; i < i1; ++i) my_sel += s_win_tk[i];
            int wpos = ward_block_scan_512(my_sel, s_wscan);
            for (int i = i0; i < i1; ++i) {
                const int64_t idx = (int64_t) s_win_idx[i];
                const int take = s_win_tk[i];
                if (idx < n_cent) {
                    const int mc = (int) ward.member_cnt[idx];
                    const int32_t* mem = ward.members + idx * kWardMaxMembers;
                    int rem = take;
                    for (int m = 0; m < mc && rem > 0; ++m) {
                        const int64_t b = mem[m];
                        if (b < 0) continue;
                        const int cw_b = (b < n_bid) ? R : w_tail;
                        const int tk = rem < cw_b ? rem : cw_b;
                        for (int c = 0; c < tk && wpos < (int) cap; ++c) out[wpos++] = (int32_t) (b * R + c);
                        rem -= tk;
                    }
                } else {
                    const int64_t b = b_exact0 + (idx - n_cent);
                    for (int c = 0; c < take && wpos < (int) cap; ++c) out[wpos++] = (int32_t) (b * R + c);
                }
            }
            return;
        }
    }

    // Exact global fallback for degenerate distributions (many identical scores in d0)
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
        __syncthreads();
        for (int64_t i = t; i < n_items; i += kWardTkT) {
            const int w = item_weight(i);
            if (w <= 0) continue;
            const uint32_t k = order_key(sc[i]);
            if ((k & hmk) == prefix) atomicAdd(&s_h2[(k >> sh) & mk], w);
        }
        __syncthreads();
        if (t == 0) {
            int cum = above, d = (int) mk;
            for (; d > 0; --d) {
                if (cum + s_h2[d] >= width) break;
                cum += s_h2[d];
            }
            s_digit = d; s_above = cum;
        }
        __syncthreads();
        prefix |= ((uint32_t) s_digit << sh);
        above = s_above;
        __syncthreads();
    }
    const uint32_t thr = prefix;
    const int eq_budget = width - above;
    const int64_t per = (n_items + kWardTkT - 1) / kWardTkT;
    const int64_t i0 = (int64_t) t * per;
    const int64_t i1 = (i0 + per < n_items) ? (i0 + per) : n_items;
    int gt = 0, eq = 0;
    for (int64_t i = i0; i < i1; ++i) {
        const int w = item_weight(i);
        if (w <= 0) continue;
        const uint32_t k = order_key(sc[i]);
        if (k > thr) gt += w;
        else if (k == thr) eq += w;
    }
    const int eq_before = ward_block_scan_512(eq, s_wscan);
    int my_eq = eq_budget - eq_before;
    if (my_eq < 0) my_eq = 0;
    if (my_eq > eq) my_eq = eq;
    const int my_sel = gt + my_eq;
    int wpos = ward_block_scan_512(my_sel, s_wscan);
    int eq_left = my_eq;
    for (int64_t i = i0; i < i1; ++i) {
        const int w = item_weight(i);
        if (w <= 0) continue;
        const uint32_t k = order_key(sc[i]);
        int take = 0;
        if (k > thr) take = w;
        else if (k == thr && eq_left > 0) {
            take = eq_left < w ? eq_left : w;
            eq_left -= take;
        }
        if (take <= 0) continue;
        if (i < n_cent) {
            const int mc = (int) ward.member_cnt[i];
            const int32_t* mem = ward.members + i * kWardMaxMembers;
            int rem = take;
            for (int m = 0; m < mc && rem > 0; ++m) {
                const int64_t b = mem[m];
                if (b < 0) continue;
                const int cw_b = (b < n_bid) ? R : w_tail;
                const int tk = rem < cw_b ? rem : cw_b;
                for (int c = 0; c < tk && wpos < (int) cap; ++c) out[wpos++] = (int32_t) (b * R + c);
                rem -= tk;
            }
        } else {
            const int64_t b = b_exact0 + (i - n_cent);
            for (int c = 0; c < take && wpos < (int) cap; ++c) out[wpos++] = (int32_t) (b * R + c);
        }
    }
}

struct WardScratchDev {
    void* ptr = nullptr;
    uint64_t bytes = 0;
};
WardScratchDev g_ward_sc[64];

void* ward_get_scratch(int dev, uint64_t need) {
    if (dev < 0 || dev >= 64) return nullptr;
    if (g_ward_sc[dev].bytes >= need && g_ward_sc[dev].ptr) return g_ward_sc[dev].ptr;
    if (g_ward_sc[dev].ptr) {
        cudaFree(g_ward_sc[dev].ptr);
        g_ward_sc[dev].ptr = nullptr;
        g_ward_sc[dev].bytes = 0;
    }
    if (cudaMalloc(&g_ward_sc[dev].ptr, (size_t) need) != cudaSuccess) {
        cudaGetLastError();
        g_ward_sc[dev].ptr = nullptr;
        return nullptr;
    }
    g_ward_sc[dev].bytes = need;
    return g_ward_sc[dev].ptr;
}

}  // namespace

void qsa_ward_lsa_set(bool on) { g_ward_lsa_override.store(on ? 1 : 0, std::memory_order_release); }

bool qsa_ward_lsa_enabled() {
    // Strictly opt-in ONLY (default OFF even under STRATA_Q4_ARCH=1; disabled in EXACT mode)
    if (lsa_env_truthy("STRATA_EXACT") || lsa_env_truthy("STRATA_Q4_ARCH_EXACT") ||
        lsa_env_truthy("STRATA_QSA_WARD_LSA_EXACT")) {
        return false;
    }
    const int ov = g_ward_lsa_override.load(std::memory_order_acquire);
    if (ov >= 0) return ov != 0;
    return lsa_env_truthy("STRATA_QSA_WARD_LSA");
}

uint64_t qsa_ward_state_bytes(int max_ctx) {
    const int max_pages = max_ctx / R;
    const int max_wins = max_pages / kWardWinBlocks;
    if (max_wins <= 0) return 64;
    const auto al16 = [](uint64_t x) { return (x + 15ull) & ~15ull; };
    const uint64_t n_cent = (uint64_t) max_wins * kWardCentroids;
    return al16(n_cent * IDX_DIM * sizeof(uint16_t)) +
           al16(n_cent * kWardMaxMembers * sizeof(int32_t)) +
           al16(n_cent * sizeof(uint8_t)) + 16ull;
}

bool qsa_ward_state_assign(int max_ctx, void* base, QsaWardState& out) {
    out = QsaWardState{};
    if (!base) return false;
    const int max_pages = max_ctx / R;
    const int max_wins = max_pages / kWardWinBlocks;
    out.max_wins = max_wins;
    if (max_wins <= 0) {
        out.clustered_wins = reinterpret_cast<int32_t*>(base);
        return true;
    }
    const auto al16 = [](uint64_t x) { return (x + 15ull) & ~15ull; };
    const uint64_t n_cent = (uint64_t) max_wins * kWardCentroids;
    uint8_t* p = static_cast<uint8_t*>(base);
    out.centroids = reinterpret_cast<uint16_t*>(p); p += al16(n_cent * IDX_DIM * sizeof(uint16_t));
    out.members = reinterpret_cast<int32_t*>(p);    p += al16(n_cent * kWardMaxMembers * sizeof(int32_t));
    out.member_cnt = p;                              p += al16(n_cent * sizeof(uint8_t));
    out.clustered_wins = reinterpret_cast<int32_t*>(p);
    return true;
}

void qsa_ward_state_reset(const QsaWardState& st, void* stream) {
    if (st.clustered_wins) cudaMemsetAsync(st.clustered_wins, 0, sizeof(int32_t), (cudaStream_t) stream);
}

void qsa_ward_cluster_range(const float* ix_pooled, int n_blocks_completed, const QsaWardState& st, void* stream) {
    if (!ix_pooled || !st.centroids || !st.clustered_wins || st.max_wins <= 0) return;
    const int want_wins = (n_blocks_completed >= kWardWinBlocks + kWardExactTailBlocks)
                              ? ((n_blocks_completed - kWardExactTailBlocks) / kWardWinBlocks)
                              : 0;
    const int lim = want_wins < st.max_wins ? want_wins : st.max_wins;
    if (lim <= 0) return;
    // Launch across [0..lim-1]; already-clustered windows return on thread 0 in <100 ns (zero D2H sync)
    k_qsa_ward_cluster_window<<<(unsigned) lim, 128, 0, (cudaStream_t) stream>>>(ix_pooled, 0, lim, nullptr, st);
}

void qsa_ward_cluster_dev_step(const float* ix_pooled, const int32_t* d_step, const QsaWardState& st, void* stream) {
    if (!ix_pooled || !d_step || !st.centroids || !st.clustered_wins || st.max_wins <= 0) return;
    // Check latest possible window inside graph without host sync; returns immediately if already clustered
    k_qsa_ward_cluster_window<<<(unsigned) st.max_wins, 128, 0, (cudaStream_t) stream>>>(
        ix_pooled, 0, st.max_wins, d_step, st);
}

bool qsa_block_select_ward_lsa(const QsaWardState& ward, const float* ix_pooled, const float* dead,
                               const float* q_idx, const int32_t* steps, int64_t nq, int64_t max_blocks,
                               int64_t cap, const QsaShapes& s, int32_t* ids, void* stream,
                               int64_t active_blocks) {
    if (nq <= 0) return true;
    if (!ward.centroids || !ward.clustered_wins || ward.max_wins <= 0 ||
        s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R ||
        cap < qsa_selection_width(kTopkMaxCells, s) || !ix_pooled || !dead || !q_idx || !steps || !ids) {
        return false;
    }
    const int64_t reach = (active_blocks > 0 && active_blocks < max_blocks) ? active_blocks : max_blocks;
    if (reach < kWardWinBlocks + kWardExactTailBlocks) return false;
    // Upper bound on items per query: est_wins * 64 + exact tail (approx reach/2 + 256)
    const int64_t est_wins = (reach - kWardExactTailBlocks) / kWardWinBlocks;
    const int64_t max_cent = est_wins * kWardCentroids;
    const int64_t item_stride = max_cent + (reach - est_wins * kWardWinBlocks) + 16;
    const auto al16 = [](uint64_t x) { return (x + 15ull) & ~15ull; };
    const uint64_t sc_bytes = al16((uint64_t) nq * (uint64_t) item_stride * sizeof(float));
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { cudaGetLastError(); return false; }
    float* d_sc = static_cast<float*>(ward_get_scratch(dev, sc_bytes));
    if (!d_sc) return false;
    cudaStream_t st = (cudaStream_t) stream;

    bool use_tc = false;
#if !defined(__HIPCC__)
    if (nq >= 8 && max_cent > 0 && std::getenv("STRATA_QSA_WARP") == nullptr) {
        static int sm80_ok[64] = {};
        if (dev >= 0 && dev < 64) {
            if (sm80_ok[dev] == 0) {
                int maj = 0;
                cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
                sm80_ok[dev] = (maj >= 8) ? 1 : 2;
            }
            use_tc = (sm80_ok[dev] == 1);
        }
    }
#endif
#if !defined(__HIPCC__)
    if (use_tc) {
        const dim3 gtc((unsigned) ((nq + TCF_QT - 1) / TCF_QT),
                       (unsigned) ((max_cent + TCF_ITER * TCF_NB - 1) / (TCF_ITER * TCF_NB)));
        k_qsa_ward_score_tc<<<gtc, 128, 0, st>>>(ward, q_idx, steps, nq, item_stride, d_sc);
        k_qsa_ward_score_tail<<<(unsigned) nq, 256, 0, st>>>(
            ward, ix_pooled, dead, q_idx, steps, max_blocks, item_stride, d_sc);
    } else
#endif
    {
        const dim3 gscore((unsigned) ((item_stride + 7) / 8), (unsigned) nq);
        k_qsa_ward_score_items<<<gscore, 256, 0, st>>>(
            ward, ix_pooled, dead, q_idx, steps, nq, max_blocks, item_stride, d_sc);
    }
    k_qsa_ward_topk_expand<<<(unsigned) nq, kWardTkT, 0, st>>>(
        ward, d_sc, steps, item_stride, cap, ids);

    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_block_select_ward_lsa: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

// ==== STRATA_E12_DECODE v4 (0-ULP split-plane INT8/FP16 decode QSA 2-kernel pipeline) ====
#if !defined(__HIPCC__)
namespace {

constexpr int kE12MaxGroupTok = 4;

struct E12DecodeGroups {
    const float* pooled[kScoreMaxGroups] = {};
    const float* dead[kScoreMaxGroups] = {};
    const int8_t* pooled_q8[kScoreMaxGroups] = {};
    const uint32_t* pooled_q8_meta[kScoreMaxGroups] = {};
    int32_t sh_rows[kScoreMaxGroups] = {};
    int first[kScoreMaxGroups] = {};
    int ntok[kScoreMaxGroups] = {};
    uint8_t is_host[kScoreMaxGroups] = {};
    int ng = 0;
};
static_assert(sizeof(E12DecodeGroups) <= 3072, "E12DecodeGroups fits sm_86 4KB kernel param limit");

template <int E12_MODE, int MAX_NT>
__global__ void __launch_bounds__(SCORE_WARPS * 32) e12_decode_pass1_hist_kernel(
    E12DecodeGroups groups, const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
    int64_t max_blocks, int64_t min_blocks, float* __restrict__ out,
    uint32_t* __restrict__ bounds_bf16, int32_t* __restrict__ q_mode,
    e12_decode::E12QueryHist* __restrict__ qhist) {
    static_assert(MAX_NT == 2 || MAX_NT == 4, "MAX_NT bounds static SMEM <= 41 KiB");
    __shared__ __align__(16) float qs[MAX_NT * IDX_HEADS * IDX_DIM];
    __shared__ int64_t s_nkv[MAX_NT], s_nbid[MAX_NT], s_width[MAX_NT];
    __shared__ int s_exact[MAX_NT];
    __shared__ float s_qhn[MAX_NT][IDX_HEADS];
    __shared__ int s_qbad[MAX_NT];
    __shared__ int32_t s_hist_lo[MAX_NT][e12_decode::kHistBins];
    __shared__ int32_t s_hist_hi[MAX_NT][e12_decode::kHistBins];

    const int g = (int) blockIdx.y;
    const int first = groups.first[g];
    const int ntok = groups.ntok[g];
    const float* pooled = groups.pooled[g];
    const float* dead = groups.dead[g];
    const int8_t* q8 = groups.pooled_q8[g];
    const uint32_t* meta = groups.pooled_q8_meta[g];
    const int64_t sh_rows = (int64_t) groups.sh_rows[g];
    const int is_host = (int) groups.is_host[g];
    const int tid = (int) threadIdx.x;

    if (tid < ntok) {
        const int32_t* stp = steps + (int64_t) (first + tid) * kStepCount;
        const int64_t nkv = stp[kStepNKv];
        const int64_t nbid = stp[kStepNBid];
        const int64_t width = stp[kStepWidth];
        s_nkv[tid] = nkv;
        s_nbid[tid] = nbid;
        s_width[tid] = width;
        const bool ex = (q8 == nullptr || meta == nullptr || nkv <= 0 || width <= 0 || nkv <= width ||
                         nbid < 0 || nbid >= max_blocks || nbid >= sh_rows ||
                         (is_host == 0 && nbid < min_blocks));
        s_exact[tid] = ex ? 1 : 0;
        s_qbad[tid] = 0;
        if (blockIdx.x == 0) {
            q_mode[first + tid] = ex ? e12_decode::kModeExactDone : e12_decode::kModeTwoPass;
        }
    }
    __syncthreads();

    int64_t top = -1;
    bool any_twopass = false;
    for (int qi = 0; qi < ntok; ++qi) {
        if (s_nbid[qi] > top) top = s_nbid[qi];
        if (!s_exact[qi]) any_twopass = true;
    }
    if (top < 0 || (int64_t) blockIdx.x * SCORE_WARPS > top) return;

    const float* q_base = q_idx + (size_t) first * IDX_HEADS * IDX_DIM;
    for (int i = tid; i < ntok * IDX_HEADS * IDX_DIM; i += blockDim.x) qs[i] = q_base[i];
    if (any_twopass) {
        for (int qi = 0; qi < ntok; ++qi) {
            if (s_exact[qi]) continue;
            for (int b = tid; b < e12_decode::kHistBins; b += blockDim.x) {
                s_hist_lo[qi][b] = 0;
                s_hist_hi[qi][b] = 0;
            }
        }
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    constexpr bool kIsFp16 = (E12_MODE == e12_decode::kE12ModeFp16);
    constexpr float kMaxSafeQ = kIsFp16 ? e12_decode::kMaxSafeQNormFp16 : e12_decode::kMaxSafeQNormScale;
    if (any_twopass) {
        // Pure FP32 directed-rounding per-head query norm upper bounds (zero 1/64-rate FP64 on Blackwell).
        const int total_qh = ntok * IDX_HEADS;
        for (int idx = warp; idx < total_qh; idx += SCORE_WARPS) {
            const int qi = idx / IDX_HEADS;
            const int h = idx % IDX_HEADS;
            if (s_exact[qi]) continue;
            const float4 q4 = *reinterpret_cast<const float4*>(
                qs + ((size_t) qi * IDX_HEADS + (size_t) h) * IDX_DIM + lane * 4);
            const bool fin = e12_decode::is_finite_f32(q4.x) && e12_decode::is_finite_f32(q4.y) &&
                             e12_decode::is_finite_f32(q4.z) && e12_decode::is_finite_f32(q4.w);
            const unsigned bad = __ballot_sync(0xffffffffu, !fin);
            float sq = e12_decode::fmul_ru(q4.x, q4.x);
            sq = e12_decode::fma_ru(q4.y, q4.y, sq);
            sq = e12_decode::fma_ru(q4.z, q4.z, sq);
            sq = e12_decode::fma_ru(q4.w, q4.w, sq);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sq = e12_decode::fadd_ru(sq, __shfl_xor_sync(0xffffffffu, sq, o));
            if (lane == 0) {
                const float nrm = (bad != 0u || !e12_decode::is_finite_f32(sq))
                    ? e12_decode::bits_to_float(0x7f800000u)
                    : e12_decode::fsqrt_ru(sq);
                s_qhn[qi][h] = nrm;
                if (bad != 0u || !e12_decode::is_finite_f32(nrm) || !(nrm <= kMaxSafeQ)) {
                    atomicExch(&s_qbad[qi], 1);
                }
            }
        }
        __syncthreads();
        if (blockIdx.x == 0 && tid < ntok && !s_exact[tid] && s_qbad[tid] != 0) {
            atomicExch(&qhist[first + tid].fail, 1);
        }
    }

    const bool hi16 = (lane & 16) != 0;
    const bool hi8 = (lane & 8) != 0;
    const int64_t wstride = (int64_t) gridDim.x * SCORE_WARPS;
    for (int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + warp; b <= top && b < max_blocks; b += wstride) {
        bool need_shadow = false;
        bool need_fp32_pooled = false;
        bool need_dead = false;
        for (int qi = 0; qi < ntok; ++qi) {
            const int64_t nb = s_nbid[qi];
            if (b > nb) continue;
            if (b == nb) need_dead = true;
            else if (s_exact[qi]) need_fp32_pooled = true;
            else need_shadow = true;
        }
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        float k_scale = 1.0f, r_eff = 0.0f;
        uint16_t reff_bf16 = e12_decode::kBf16PosInf;
        if (need_shadow) {
            if constexpr (kIsFp16) {
                const uint2 pk2 = *reinterpret_cast<const uint2*>(
                    reinterpret_cast<const uint16_t*>(q8) + (size_t) b * IDX_DIM + lane * 4);
                const __half2 h01 = __halves2half2(__ushort_as_half(static_cast<unsigned short>(pk2.x & 0xffffu)),
                                                   __ushort_as_half(static_cast<unsigned short>(pk2.x >> 16)));
                const __half2 h23 = __halves2half2(__ushort_as_half(static_cast<unsigned short>(pk2.y & 0xffffu)),
                                                   __ushort_as_half(static_cast<unsigned short>(pk2.y >> 16)));
                const float2 f01 = __half22float2(h01);
                const float2 f23 = __half22float2(h23);
                c0 = f01.x; c1 = f01.y; c2 = f23.x; c3 = f23.y;
                const uint32_t m = meta[b];
                reff_bf16 = e12_decode::meta_reff_bf16(m);
                r_eff = e12_decode::unpack_bf16(reff_bf16);
            } else {
                const uint32_t pk = *reinterpret_cast<const uint32_t*>(q8 + (size_t) b * IDX_DIM + lane * 4);
                c0 = static_cast<float>(static_cast<int8_t>(pk & 0xffu));
                c1 = static_cast<float>(static_cast<int8_t>((pk >> 8) & 0xffu));
                c2 = static_cast<float>(static_cast<int8_t>((pk >> 16) & 0xffu));
                c3 = static_cast<float>(static_cast<int8_t>((pk >> 24) & 0xffu));
                const uint32_t m = meta[b];
                k_scale = e12_decode::unpack_f16(e12_decode::meta_scale_f16(m));
                reff_bf16 = e12_decode::meta_reff_bf16(m);
                r_eff = e12_decode::unpack_bf16(reff_bf16);
            }
        }
        const float4 kp = need_fp32_pooled
            ? *reinterpret_cast<const float4*>(pooled + (size_t) b * IDX_DIM + lane * 4)
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        const float4 kd = need_dead
            ? *reinterpret_cast<const float4*>(dead + lane * 4)
            : make_float4(0.0f, 0.0f, 0.0f, 0.0f);

        for (int qi = 0; qi < ntok; ++qi) {
            const int64_t nb = s_nbid[qi];
            if (b > nb) continue;
            const float* q = qs + (size_t) qi * IDX_HEADS * IDX_DIM + lane * 4;
            if (b < nb && !s_exact[qi]) {
                float d[IDX_HEADS];
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
                    d[h] = c0 * q4.x + c1 * q4.y + c2 * q4.z + c3 * q4.w;
                }
                float r2[2];
                r2[0] = (hi16 ? d[2] : d[0]) + __shfl_xor_sync(0xffffffffu, hi16 ? d[0] : d[2], 16);
                r2[1] = (hi16 ? d[3] : d[1]) + __shfl_xor_sync(0xffffffffu, hi16 ? d[1] : d[3], 16);
                float r = (hi8 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, hi8 ? r2[0] : r2[1], 8);
                r += __shfl_xor_sync(0xffffffffu, r, 4);
                r += __shfl_xor_sync(0xffffffffu, r, 2);
                r += __shfl_xor_sync(0xffffffffu, r, 1);
                if constexpr (!kIsFp16) r *= k_scale;
                const float h1 = __shfl_sync(0xffffffffu, r, 8);
                const float h2 = __shfl_sync(0xffffffffu, r, 16);
                const float h3 = __shfl_sync(0xffffffffu, r, 24);
                if (lane == 0) {
                    const float dots[IDX_HEADS] = {r, h1, h2, h3};
                    const float qhn[IDX_HEADS] = {s_qhn[qi][0], s_qhn[qi][1], s_qhn[qi][2], s_qhn[qi][3]};
                    float score = 0.0f;
                    uint32_t bd = e12_decode::kBoundsFailClosed;
                    const bool ok = e12_decode::compute_relu_bounds(
                        dots, qhn, r_eff, reff_bf16, k_scale, kIsFp16, s_qbad[qi] == 0, score, bd);
                    out[(size_t) (first + qi) * max_blocks + b] = score;
                    bounds_bf16[(size_t) (first + qi) * max_blocks + b] = bd;
                    if (ok) {
                        const float lo_b = e12_decode::unpack_bf16(e12_decode::bounds_lo_bf16(bd));
                        const float hi_b = e12_decode::unpack_bf16(e12_decode::bounds_hi_bf16(bd));
                        atomicAdd(&s_hist_lo[qi][e12_decode::hist_bin_of(lo_b)], R);
                        atomicAdd(&s_hist_hi[qi][e12_decode::hist_bin_of(hi_b)], R);
                    } else {
                        atomicExch(&qhist[first + qi].fail, 1);
                    }
                }
            } else {
                const float4 k4 = (b == nb) ? kd : kp;
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
                    float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
                    score += d > 0.0f ? d : 0.0f;
                }
                if (lane == 0) {
                    if (b == nb && s_nkv[qi] % R != 0) score += 1e9f;
                    out[(size_t) (first + qi) * max_blocks + b] = score;
                    if (!s_exact[qi]) {
                        const int w_tail = (int) (s_nkv[qi] - nb * R);
                        if (w_tail > 0) {
                            if (e12_decode::is_finite_f32(score) && score >= 0.0f) {
                                const int bin = e12_decode::hist_bin_of(score);
                                atomicAdd(&s_hist_lo[qi][bin], w_tail);
                                atomicAdd(&s_hist_hi[qi][bin], w_tail);
                            } else {
                                atomicExch(&qhist[first + qi].fail, 1);
                            }
                        }
                    }
                }
            }
        }
    }

    if (any_twopass) {
        __syncthreads();
        for (int qi = 0; qi < ntok; ++qi) {
            if (s_exact[qi]) continue;
            int32_t* glo = qhist[first + qi].hist_lo;
            int32_t* ghi = qhist[first + qi].hist_hi;
            for (int b = tid; b < e12_decode::kHistBins; b += blockDim.x) {
                const int32_t vlo = s_hist_lo[qi][b];
                const int32_t vhi = s_hist_hi[qi][b];
                if (vlo != 0) atomicAdd(&glo[b], vlo);
                if (vhi != 0) atomicAdd(&ghi[b], vhi);
            }
        }
    }
}

// Parallel 256-thread descending prefix-sum over kHistBins (1024 = 256 * 4) bins.
// Returns the largest bin b in [0, 1023] with sum_{j >= b} hist[j] >= width, or -1 if total < width.
__device__ __forceinline__ int e12_scan_hist_desc(const int32_t* __restrict__ hist, int width,
                                                  int tid, int32_t* s_wscan, int32_t* s_bin) {
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int base = e12_decode::kHistBins - 1 - tid * 4;
    const int v0 = hist[base];
    const int v1 = hist[base - 1];
    const int v2 = hist[base - 2];
    const int v3 = hist[base - 3];
    const int sum4 = v0 + v1 + v2 + v3;
    int x = sum4;
#pragma unroll
    for (int o = 1; o < 32; o <<= 1) {
        const int y = __shfl_up_sync(0xffffffffu, x, o);
        if (lane >= o) x += y;
    }
    if (lane == 31) s_wscan[warp] = x;
    if (tid == 0) *s_bin = -1;
    __syncthreads();
    if (warp == 0) {
        int wv = lane < SCORE_WARPS ? s_wscan[lane] : 0;
#pragma unroll
        for (int o = 1; o < SCORE_WARPS; o <<= 1) {
            const int y = __shfl_up_sync(0xffffffffu, wv, o);
            if (lane >= o) wv += y;
        }
        if (lane < SCORE_WARPS) s_wscan[lane] = wv;
    }
    __syncthreads();
    const int excl = (x - sum4) + (warp > 0 ? s_wscan[warp - 1] : 0);
    if (excl < width && excl + sum4 >= width) {
        if (excl + v0 >= width) *s_bin = base;
        else if (excl + v0 + v1 >= width) *s_bin = base - 1;
        else if (excl + v0 + v1 + v2 >= width) *s_bin = base - 2;
        else *s_bin = base - 3;
    }
    __syncthreads();
    const int res = *s_bin;
    __syncthreads();
    return res;
}

// Fused multi-CTA parallel band-finder + warp-ballot slot-query union FP32 rescore.
// Eliminates the single-CTA band bottleneck and kMaxAmbig overflow cliff completely.
__global__ void __launch_bounds__(SCORE_WARPS * 32) e12_decode_band_rescore_kernel(
    E12DecodeGroups groups, const float* __restrict__ q_idx, const int32_t* __restrict__ steps,
    const uint32_t* __restrict__ bounds_bf16, const int32_t* __restrict__ q_mode,
    const e12_decode::E12QueryHist* __restrict__ qhist, int64_t max_blocks, float* __restrict__ out) {
    __shared__ __align__(16) float qs[kE12MaxGroupTok * IDX_HEADS * IDX_DIM];
    __shared__ int64_t s_nbid[kE12MaxGroupTok];
    __shared__ int s_width[kE12MaxGroupTok], s_skip[kE12MaxGroupTok], s_full[kE12MaxGroupTok];
    __shared__ float s_tlo[kE12MaxGroupTok], s_thi[kE12MaxGroupTok];
    __shared__ int32_t s_wscan[SCORE_WARPS], s_bin;

    const int g = (int) blockIdx.y;
    const int first = groups.first[g];
    const int ntok = groups.ntok[g];
    const float* pooled = groups.pooled[g];
    const int tid = (int) threadIdx.x;

    if (tid < ntok) {
        const int32_t* stp = steps + (int64_t) (first + tid) * kStepCount;
        const int64_t nbid = stp[kStepNBid];
        const int64_t clamped = nbid < max_blocks ? nbid : max_blocks;
        s_nbid[tid] = clamped > 0 ? clamped : 0;
        s_width[tid] = stp[kStepWidth];
        const bool skip = (q_mode[first + tid] == e12_decode::kModeExactDone) || (s_nbid[tid] <= 0) || (s_width[tid] <= 0);
        s_skip[tid] = skip ? 1 : 0;
        s_full[tid] = (!skip && qhist[first + tid].fail != 0) ? 1 : 0;
        s_tlo[tid] = 0.0f;
        s_thi[tid] = e12_decode::bits_to_float(0x7f7fffffu);
    }
    __syncthreads();

    int64_t top_nbid = 0;
    bool any_active = false;
    for (int qi = 0; qi < ntok; ++qi) {
        if (s_skip[qi] == 0) {
            any_active = true;
            if (s_nbid[qi] > top_nbid) top_nbid = s_nbid[qi];
        }
    }
    if (!any_active || top_nbid <= 0) return;

    for (int qi = 0; qi < ntok; ++qi) {
        if (s_skip[qi] != 0 || s_full[qi] != 0) continue;
        const int w = s_width[qi];
        const int b_lo = e12_scan_hist_desc(qhist[first + qi].hist_lo, w, tid, s_wscan, &s_bin);
        const int b_hi = e12_scan_hist_desc(qhist[first + qi].hist_hi, w, tid, s_wscan, &s_bin);
        if (tid == 0) {
            if (b_lo < 0 || b_hi < 0) {
                s_full[qi] = 1;
            } else {
                const float t_lo = e12_decode::hist_bin_floor(b_lo);
                const float t_hi = e12_decode::hist_bin_ceil(b_hi);
                if (t_lo > t_hi) {
                    s_full[qi] = 1;
                } else {
                    s_tlo[qi] = t_lo;
                    s_thi[qi] = t_hi;
                }
            }
        }
        __syncthreads();
    }

    const float* q_base = q_idx + (size_t) first * IDX_HEADS * IDX_DIM;
    for (int i = tid; i < ntok * IDX_HEADS * IDX_DIM; i += blockDim.x) qs[i] = q_base[i];
    __syncthreads();

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int64_t b_chunk_stride = (int64_t) gridDim.x * SCORE_WARPS * 32;
    for (int64_t b0 = ((int64_t) blockIdx.x * SCORE_WARPS + warp) * 32; b0 < top_nbid; b0 += b_chunk_stride) {
        const int64_t b = b0 + lane;
        unsigned qmask = 0u;
        if (b < top_nbid) {
            for (int qi = 0; qi < ntok; ++qi) {
                if (s_skip[qi] != 0 || b >= s_nbid[qi]) continue;
                bool amb = (s_full[qi] != 0);
                if (!amb) {
                    const uint32_t bd = bounds_bf16[(size_t) (first + qi) * max_blocks + b];
                    const uint16_t lo16 = e12_decode::bounds_lo_bf16(bd);
                    const uint16_t hi16 = e12_decode::bounds_hi_bf16(bd);
                    if (lo16 == e12_decode::kBf16PosInf || hi16 == e12_decode::kBf16PosInf) {
                        amb = true;
                    } else {
                        const float lo_b = e12_decode::unpack_bf16(lo16);
                        const float hi_b = e12_decode::unpack_bf16(hi16);
                        amb = (hi_b >= s_tlo[qi]) && (lo_b <= s_thi[qi]);
                    }
                }
                if (amb) qmask |= (1u << qi);
            }
        }
        unsigned any_mask = __ballot_sync(0xffffffffu, qmask != 0u);
        while (any_mask != 0u) {
            const int bit = __ffs(any_mask) - 1;
            any_mask &= (any_mask - 1u);
            const int64_t bm = b0 + bit;
            const unsigned bm_qmask = __shfl_sync(0xffffffffu, qmask, bit);
            const float4 k4 = *reinterpret_cast<const float4*>(pooled + (size_t) bm * IDX_DIM + lane * 4);
            for (int qi = 0; qi < ntok; ++qi) {
                if ((bm_qmask & (1u << qi)) == 0u) continue;
                const float* q = qs + (size_t) qi * IDX_HEADS * IDX_DIM + lane * 4;
                float score = 0.0f;
#pragma unroll
                for (int h = 0; h < IDX_HEADS; ++h) {
                    const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
                    float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
                    score += d > 0.0f ? d : 0.0f;
                }
                if (lane == 0) out[(size_t) (first + qi) * max_blocks + bm] = score;
            }
        }
    }
}

struct E12StreamScratch {
    void* stream = nullptr;
    void* ptr = nullptr;
    uint64_t bytes = 0;
    std::vector<void*> retired;   // prior buffers kept alive until stream/graph-set release (prevents graph UAF)
};
struct E12ScratchPool {
    std::mutex mu;
    std::vector<E12StreamScratch> dev[64];
};
E12ScratchPool& e12_scratch_pool() {
    static E12ScratchPool* p = new E12ScratchPool;
    return *p;
}
thread_local void* tls_e12_capture_key = nullptr;

void* e12_get_scratch_for_launch(int64_t nq_total, int64_t max_blocks, cudaStream_t st) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return nullptr;
    }
    const uint64_t need = e12_decode::e12_decode_scratch_bytes(nq_total, max_blocks);
    if (need == 0) return nullptr;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    const cudaError_t cap_err = cudaStreamIsCapturing(st, &cap);
    const bool capturing = (cap_err == cudaSuccess && cap != cudaStreamCaptureStatusNone);
    if (cap_err != cudaSuccess) (void) cudaGetLastError();
    void* key = (capturing && tls_e12_capture_key != nullptr) ? tls_e12_capture_key : static_cast<void*>(st);
    {
        E12ScratchPool& pool = e12_scratch_pool();
        std::lock_guard<std::mutex> lk(pool.mu);
        for (const auto& entry : pool.dev[dev]) {
            if (entry.stream == key && entry.ptr != nullptr && entry.bytes >= need) return entry.ptr;
        }
    }
    if (cap_err != cudaSuccess || capturing) {
        return nullptr;   // never cudaMalloc during graph capture
    }
    if (!qsa_e12_decode_prepare_scratch(dev, key, nq_total, max_blocks)) return nullptr;
    E12ScratchPool& pool = e12_scratch_pool();
    std::lock_guard<std::mutex> lk(pool.mu);
    for (const auto& entry : pool.dev[dev]) {
        if (entry.stream == key && entry.ptr != nullptr && entry.bytes >= need) return entry.ptr;
    }
    return nullptr;
}

bool launch_e12_decode_groups(const E12DecodeGroups& eg, int nq_total, const float* q_idx, const int32_t* steps,
                              int64_t max_blocks, const QsaShapes& s, float* scores, void* stream) {
    if (eg.ng <= 0 || nq_total <= 0 || max_blocks <= 0) return false;
    if (s.idx_dim != IDX_DIM || s.idx_n_head != IDX_HEADS || s.idx_block != R) return false;
    const int e12_mode = e12_decode::e12_decode_mode();
    if (e12_mode == e12_decode::kE12ModeOff) return false;
    int max_nt = 0;
    for (int g = 0; g < eg.ng; ++g) {
        if (eg.ntok[g] < 1 || eg.ntok[g] > kE12MaxGroupTok) return false;
        if (eg.ntok[g] > max_nt) max_nt = eg.ntok[g];
    }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    void* sc_ptr = e12_get_scratch_for_launch(nq_total, max_blocks, st);
    if (sc_ptr == nullptr) return false;
    strata::dispatch::note("qsa_select_e12_decode");
    if (e12_mode == e12_decode::kE12ModeFp16) strata::dispatch::note("qsa_select_e12_decode_fp16");
    const e12_decode::E12ScratchView sv = e12_decode::e12_scratch_view(sc_ptr, nq_total, max_blocks);
    const int64_t min_blocks = e12_decode::e12_decode_min_blocks();
    const int64_t need_ctas = (max_blocks + SCORE_WARPS - 1) / SCORE_WARPS;
    const unsigned bx = (unsigned) (need_ctas > 256 ? 256 : (need_ctas < 1 ? 1 : need_ctas));
    const int64_t rescore_chunks = (max_blocks + SCORE_WARPS * 32 - 1) / (SCORE_WARPS * 32);
    const int rx_target = eg.ng == 1 ? 128 : (256 / eg.ng < 16 ? 16 : (256 / eg.ng > 128 ? 128 : 256 / eg.ng));
    const unsigned rx = (unsigned) (rescore_chunks < rx_target ? (rescore_chunks < 1 ? 1 : rescore_chunks) : rx_target);

    // Zero per-query histograms + fail flags in one capturable L2 memset (8 KiB/query).
    if (cudaMemsetAsync(sv.qhist, 0, (size_t) nq_total * sizeof(e12_decode::E12QueryHist), st) != cudaSuccess) {
        std::fprintf(stderr, "qsa_block_scores_e12_decode: qhist memset failed\n");
        std::exit(1);
    }
    if (e12_mode == e12_decode::kE12ModeFp16) {
        if (max_nt <= 2) {
            e12_decode_pass1_hist_kernel<e12_decode::kE12ModeFp16, 2><<<dim3(bx, (unsigned) eg.ng), SCORE_WARPS * 32, 0, st>>>(
                eg, q_idx, steps, max_blocks, min_blocks, scores, sv.bounds_bf16, sv.q_mode, sv.qhist);
        } else {
            e12_decode_pass1_hist_kernel<e12_decode::kE12ModeFp16, 4><<<dim3(bx, (unsigned) eg.ng), SCORE_WARPS * 32, 0, st>>>(
                eg, q_idx, steps, max_blocks, min_blocks, scores, sv.bounds_bf16, sv.q_mode, sv.qhist);
        }
    } else {
        if (max_nt <= 2) {
            e12_decode_pass1_hist_kernel<e12_decode::kE12ModeInt8, 2><<<dim3(bx, (unsigned) eg.ng), SCORE_WARPS * 32, 0, st>>>(
                eg, q_idx, steps, max_blocks, min_blocks, scores, sv.bounds_bf16, sv.q_mode, sv.qhist);
        } else {
            e12_decode_pass1_hist_kernel<e12_decode::kE12ModeInt8, 4><<<dim3(bx, (unsigned) eg.ng), SCORE_WARPS * 32, 0, st>>>(
                eg, q_idx, steps, max_blocks, min_blocks, scores, sv.bounds_bf16, sv.q_mode, sv.qhist);
        }
    }
    e12_decode_band_rescore_kernel<<<dim3(rx, (unsigned) eg.ng), SCORE_WARPS * 32, 0, st>>>(
        eg, q_idx, steps, sv.bounds_bf16, sv.q_mode, sv.qhist, max_blocks, scores);
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_block_scores_e12_decode: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}

}  // namespace

bool qsa_e12_decode_prepare_scratch(int device, void* stream, int64_t nq_cap, int64_t max_blocks) {
    if (!e12_decode::e12_decode_enabled()) return true;
    const uint64_t need = e12_decode::e12_decode_scratch_bytes(nq_cap, max_blocks);
    if (need == 0) return true;
    if (device < 0 || device >= 64) return false;
    E12ScratchPool& pool = e12_scratch_pool();
    std::lock_guard<std::mutex> lk(pool.mu);
    auto& slots = pool.dev[device];
    for (const auto& entry : slots) {
        if (entry.stream == stream && entry.ptr != nullptr && entry.bytes >= need) return true;
    }
    int prev = 0;
    const bool have_prev = cudaGetDevice(&prev) == cudaSuccess;
    if (have_prev && prev != device && cudaSetDevice(device) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    void* p = nullptr;
    const cudaError_t ae = cudaMalloc(&p, need);
    if (ae == cudaSuccess) {
        bool updated = false;
        for (auto& entry : slots) {
            if (entry.stream == stream) {
                if (entry.ptr != nullptr) {
                    // Never cudaFree in place: an earlier captured cudaGraphExec_t on this stream may reference entry.ptr.
                    entry.retired.push_back(entry.ptr);
                }
                entry.ptr = p;
                entry.bytes = need;
                updated = true;
                break;
            }
        }
        if (!updated) slots.push_back({stream, p, need, {}});
    } else {
        (void) cudaGetLastError();
    }
    if (have_prev && prev != device) (void) cudaSetDevice(prev);
    return ae == cudaSuccess;
}

void qsa_e12_decode_release_scratch(int device, void* stream) {
    if (device < 0 || device >= 64) return;
    std::vector<void*> to_free;
    {
        E12ScratchPool& pool = e12_scratch_pool();
        std::lock_guard<std::mutex> lk(pool.mu);
        auto& slots = pool.dev[device];
        for (size_t i = 0; i < slots.size(); ++i) {
            if (slots[i].stream == stream) {
                if (slots[i].ptr != nullptr) to_free.push_back(slots[i].ptr);
                for (void* rp : slots[i].retired) {
                    if (rp != nullptr) to_free.push_back(rp);
                }
                if (i + 1 < slots.size()) slots[i] = std::move(slots.back());
                slots.pop_back();
                break;
            }
        }
    }
    if (to_free.empty()) return;
    int prev = 0;
    const bool have_prev = cudaGetDevice(&prev) == cudaSuccess;
    if (!have_prev || prev == device || cudaSetDevice(device) == cudaSuccess) {
        for (void* ptr : to_free) (void) cudaFree(ptr);
        if (have_prev && prev != device) (void) cudaSetDevice(prev);
    } else {
        (void) cudaGetLastError();
    }
}

void* qsa_e12_decode_set_capture_key(void* key) {
    void* prev = tls_e12_capture_key;
    tls_e12_capture_key = key;
    return prev;
}

bool qsa_block_scores_e12_slot_groups(const QsaScoreGroups& groups, const float* q_idx, const int32_t* steps,
                                      int64_t max_blocks, const QsaShapes& s, float* scores, void* stream) {
    if (groups.ng <= 0 || groups.ng > kScoreMaxGroups) return false;
    E12DecodeGroups eg{};
    int expect = 0;
    for (int g = 0; g < groups.ng; ++g) {
        if (groups.first[g] != expect || groups.ntok[g] < 1 || !groups.pooled[g] || !groups.dead[g]) return false;
        E12PooledShadow sh{};
        if (!e12_decode_lookup_pooled(groups.pooled[g], sh)) return false;
        const int32_t rows32 = sh.rows > INT32_MAX ? INT32_MAX : (int32_t) sh.rows;
        for (int off = 0; off < groups.ntok[g]; off += kE12MaxGroupTok) {
            if (eg.ng >= kScoreMaxGroups) return false;
            const int chunk = (groups.ntok[g] - off < kE12MaxGroupTok) ? (groups.ntok[g] - off) : kE12MaxGroupTok;
            const int idx = eg.ng++;
            eg.pooled[idx] = groups.pooled[g];
            eg.dead[idx] = groups.dead[g];
            eg.pooled_q8[idx] = sh.q8;
            eg.pooled_q8_meta[idx] = sh.meta;
            eg.sh_rows[idx] = rows32;
            eg.first[idx] = groups.first[g] + off;
            eg.ntok[idx] = chunk;
            eg.is_host[idx] = sh.host_fp32 ? 1u : 0u;
        }
        expect += groups.ntok[g];
    }
    return launch_e12_decode_groups(eg, expect, q_idx, steps, max_blocks, s, scores, stream);
}

bool qsa_block_scores_e12_slots(const float* const* pooled, const float* const* dead, const float* q_idx,
                                const int32_t* steps, int64_t nq, int64_t max_blocks, const QsaShapes& s,
                                float* scores, void* stream) {
    if (nq <= 0 || nq > kScoreMaxGroups) return false;
    E12DecodeGroups eg{};
    for (int i = 0; i < (int) nq; ++i) {
        if (!pooled[i] || !dead[i]) return false;
        E12PooledShadow sh{};
        if (!e12_decode_lookup_pooled(pooled[i], sh)) return false;
        eg.pooled[i] = pooled[i];
        eg.dead[i] = dead[i];
        eg.pooled_q8[i] = sh.q8;
        eg.pooled_q8_meta[i] = sh.meta;
        eg.sh_rows[i] = sh.rows > INT32_MAX ? INT32_MAX : (int32_t) sh.rows;
        eg.first[i] = i;
        eg.ntok[i] = 1;
        eg.is_host[i] = sh.host_fp32 ? 1u : 0u;
    }
    eg.ng = (int) nq;
    return launch_e12_decode_groups(eg, (int) nq, q_idx, steps, max_blocks, s, scores, stream);
}

bool qsa_block_scores_e12_rows(const QsaScoreRows& rows, const float* q_idx, const int32_t* steps, int64_t nq,
                               int64_t max_blocks, const QsaShapes& s, float* scores, void* stream) {
    if (nq <= 0 || nq > MQ || rows.n != nq) return false;
    E12DecodeGroups eg{};
    for (int i = 0; i < (int) nq; ) {
        if (!rows.pooled[i] || !rows.dead[i]) return false;
        int j = i + 1;
        while (j < (int) nq && rows.pooled[j] == rows.pooled[i] && rows.dead[j] == rows.dead[i] &&
               (j - i) < kE12MaxGroupTok) ++j;
        if (eg.ng >= kScoreMaxGroups) return false;
        E12PooledShadow sh{};
        if (!e12_decode_lookup_pooled(rows.pooled[i], sh)) return false;
        const int g = eg.ng++;
        eg.pooled[g] = rows.pooled[i];
        eg.dead[g] = rows.dead[i];
        eg.pooled_q8[g] = sh.q8;
        eg.pooled_q8_meta[g] = sh.meta;
        eg.sh_rows[g] = sh.rows > INT32_MAX ? INT32_MAX : (int32_t) sh.rows;
        eg.first[g] = i;
        eg.ntok[g] = j - i;
        eg.is_host[g] = sh.host_fp32 ? 1u : 0u;
        i = j;
    }
    return launch_e12_decode_groups(eg, (int) nq, q_idx, steps, max_blocks, s, scores, stream);
}

bool qsa_block_scores_e12_single(const float* pooled, const float* dead, const float* q_idx, const int32_t* steps,
                                 int64_t nq, int64_t max_blocks, const QsaShapes& s, float* scores, void* stream) {
    if (nq <= 0 || nq > kScoreMaxGroups || !pooled || !dead) return false;
    E12PooledShadow sh{};
    if (!e12_decode_lookup_pooled(pooled, sh)) return false;
    E12DecodeGroups eg{};
    for (int first = 0; first < (int) nq; first += kE12MaxGroupTok) {
        if (eg.ng >= kScoreMaxGroups) return false;
        const int g = eg.ng++;
        eg.pooled[g] = pooled;
        eg.dead[g] = dead;
        eg.pooled_q8[g] = sh.q8;
        eg.pooled_q8_meta[g] = sh.meta;
        eg.sh_rows[g] = sh.rows > INT32_MAX ? INT32_MAX : (int32_t) sh.rows;
        eg.first[g] = first;
        eg.ntok[g] = ((int) nq - first < kE12MaxGroupTok) ? ((int) nq - first) : kE12MaxGroupTok;
        eg.is_host[g] = sh.host_fp32 ? 1u : 0u;
    }
    return launch_e12_decode_groups(eg, (int) nq, q_idx, steps, max_blocks, s, scores, stream);
}
#else
bool qsa_e12_decode_prepare_scratch(int, void*, int64_t, int64_t) { return true; }
void qsa_e12_decode_release_scratch(int, void*) {}
void* qsa_e12_decode_set_capture_key(void*) { return nullptr; }
#endif  // !__HIPCC__

// ==== B2: STRATA_SHARED_IDX_POOL=1 (Pooled CoW Paged idx_pooled Readers & Prefill Gather, 0-ULP) ====
#if !defined(__HIPCC__)
namespace {

struct ScoreRowPts {
    const int32_t* pt[MQ] = {};
};

struct ScoreSlotKeysPaged {
    const float* pooled[MQ] = {};
    const float* dead[MQ] = {};
    const int32_t* pt[MQ] = {};
};

__global__ void __launch_bounds__(256) idx_gather_paged_kernel(float* __restrict__ dst_linear,
                                                               const float* __restrict__ pooled_arena,
                                                               const int32_t* __restrict__ page_table,
                                                               int64_t n_completed, const float* __restrict__ dead) {
    const int warp = (int) (threadIdx.x >> 5);
    const int lane = (int) (threadIdx.x & 31);
    const int64_t wstride = (int64_t) gridDim.x * 8;
    const int64_t total_rows = dead != nullptr ? (n_completed + 1) : n_completed;
    for (int64_t b = (int64_t) blockIdx.x * 8 + warp; b < total_rows; b += wstride) {
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (b == n_completed) {
            v = *reinterpret_cast<const float4*>(dead + lane * 4);
        } else {
            const int32_t pb = page_table[b];
            if (pb >= 0) v = *reinterpret_cast<const float4*>(pooled_arena + (size_t) pb * IDX_DIM + lane * 4);
        }
        *reinterpret_cast<float4*>(dst_linear + (size_t) b * IDX_DIM + lane * 4) = v;
    }
}

// Exact bit-for-bit replica of block_scores_multi_body reading pooled[page_table[b]] for b < n_bid
// and dead for b == n_bid (never dereferencing page_table[n_bid]).
__device__ __forceinline__ void block_scores_multi_paged_body(const float* __restrict__ pooled,
                                                              const float* __restrict__ dead,
                                                              const int32_t* __restrict__ page_table,
                                                              const float* __restrict__ q_idx,
                                                              const int32_t* __restrict__ steps, int nq,
                                                              int64_t max_blocks, float* __restrict__ out,
                                                              bool early_exit, const QsaScoreRows& srow,
                                                              const ScoreRowPts& row_pts) {
    __shared__ __align__(16) float qs[MQ * IDX_HEADS * IDX_DIM];
    __shared__ int64_t s_nkv[MQ], s_nbid[MQ];
    if (!early_exit)
        for (int i = threadIdx.x; i < nq * IDX_HEADS * IDX_DIM; i += blockDim.x) qs[i] = q_idx[i];
    if ((int) threadIdx.x < nq) {
        s_nkv[threadIdx.x] = steps[threadIdx.x * kStepCount + kStepNKv];
        s_nbid[threadIdx.x] = steps[threadIdx.x * kStepCount + kStepNBid];
    }
    __syncthreads();
    int64_t top = 0;
    for (int q = 0; q < nq; ++q) top = s_nbid[q] > top ? s_nbid[q] : top;
    if (early_exit) {
        if ((int64_t) blockIdx.x * SCORE_WARPS > top) return;
        for (int i = (int) threadIdx.x; i < nq * IDX_HEADS * IDX_DIM; i += (int) blockDim.x) qs[i] = q_idx[i];
        __syncthreads();
    }
    const int lane = threadIdx.x & 31;
    const int64_t wstride = (int64_t) gridDim.x * SCORE_WARPS;
    for (int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + (threadIdx.x >> 5); b <= top && b < max_blocks; b += wstride) {
        const bool own = srow.n > 0;
        float4 kp = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (!own && b < top) {
            const int32_t pb = page_table != nullptr ? page_table[b] : (int32_t) b;
            if (pb >= 0) kp = *reinterpret_cast<const float4*>(pooled + (size_t) pb * IDX_DIM + lane * 4);
        }
        const float4 kd = own ? make_float4(0.0f, 0.0f, 0.0f, 0.0f)
                              : *reinterpret_cast<const float4*>(dead + lane * 4);
        for (int qi = 0; qi < nq; ++qi) {
            const int64_t n_bid = s_nbid[qi];
            if (b > n_bid) continue;
            float4 k4;
            if (!own) {
                k4 = (b == n_bid) ? kd : kp;
            } else if (b == n_bid) {
                k4 = *reinterpret_cast<const float4*>(srow.dead[qi] + lane * 4);
            } else {
                const int32_t pb = row_pts.pt[qi] != nullptr ? row_pts.pt[qi][b] : (int32_t) b;
                k4 = pb >= 0 ? *reinterpret_cast<const float4*>(srow.pooled[qi] + (size_t) pb * IDX_DIM + lane * 4)
                             : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            }
            const float* q = qs + qi * IDX_HEADS * IDX_DIM + lane * 4;
            float score = 0.0f;
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float4 q4 = *reinterpret_cast<const float4*>(q + h * IDX_DIM);
                float d = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) d += __shfl_xor_sync(0xffffffffu, d, o);
                score += d > 0.0f ? d : 0.0f;
            }
            if (lane == 0) {
                if (b == n_bid && s_nkv[qi] % R != 0) score += 1e9f;
                out[qi * max_blocks + b] = score;
            }
        }
    }
}

// Exact bit-for-bit replica of block_scores_rows_body<NQ> (QSAROWS 6-shuffle reduce-scatter) for paged idx_pooled.
template <int NQ>
__device__ __forceinline__ void block_scores_rows_paged_body(const float* __restrict__ pooled,
                                                             const float* __restrict__ dead,
                                                             const int32_t* __restrict__ page_table,
                                                             const float* __restrict__ q_idx,
                                                             const int32_t* __restrict__ steps, int nq,
                                                             int64_t max_blocks, float* __restrict__ out) {
    __shared__ int64_t s_nkv[NQ], s_nbid[NQ];
    if ((int) threadIdx.x < nq) {
        s_nkv[threadIdx.x] = steps[threadIdx.x * kStepCount + kStepNKv];
        s_nbid[threadIdx.x] = steps[threadIdx.x * kStepCount + kStepNBid];
    }
    __syncthreads();
    int64_t top = 0;
    for (int q = 0; q < nq; ++q) top = s_nbid[q] > top ? s_nbid[q] : top;
    if ((int64_t) blockIdx.x * SCORE_WARPS > top) return;
    const int lane = threadIdx.x & 31;
    float4 qr[NQ][IDX_HEADS];
#pragma unroll
    for (int qi = 0; qi < NQ; ++qi)
#pragma unroll
        for (int h = 0; h < IDX_HEADS; ++h)
            qr[qi][h] = qi < nq ? *reinterpret_cast<const float4*>(q_idx + qi * IDX_HEADS * IDX_DIM + h * IDX_DIM + lane * 4)
                                : make_float4(0.f, 0.f, 0.f, 0.f);
    const float4 kd = *reinterpret_cast<const float4*>(dead + lane * 4);
    const bool hi16 = (lane & 16) != 0, hi8 = (lane & 8) != 0;
    const int64_t wstride = (int64_t) gridDim.x * SCORE_WARPS;
    for (int64_t b = (int64_t) blockIdx.x * SCORE_WARPS + (threadIdx.x >> 5); b <= top && b < max_blocks; b += wstride) {
        float4 kp = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (b < top) {
            const int32_t pb = page_table != nullptr ? page_table[b] : (int32_t) b;
            if (pb >= 0) kp = *reinterpret_cast<const float4*>(pooled + (size_t) pb * IDX_DIM + lane * 4);
        }
#pragma unroll
        for (int qi = 0; qi < NQ; ++qi) {
            if (qi >= nq) break;
            const int64_t n_bid = s_nbid[qi];
            if (b > n_bid) continue;
            const float4 k4 = (b == n_bid) ? kd : kp;
            float d[IDX_HEADS];
#pragma unroll
            for (int h = 0; h < IDX_HEADS; ++h) {
                const float4 q4 = qr[qi][h];
                d[h] = k4.x * q4.x + k4.y * q4.y + k4.z * q4.z + k4.w * q4.w;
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
                score += r > 0.0f ? r : 0.0f;
                score += s1 > 0.0f ? s1 : 0.0f;
                score += s2 > 0.0f ? s2 : 0.0f;
                score += s3 > 0.0f ? s3 : 0.0f;
                if (b == n_bid && s_nkv[qi] % R != 0) score += 1e9f;
                out[qi * max_blocks + b] = score;
            }
        }
    }
}

__global__ void __launch_bounds__(SCORE_WARPS * 32) block_scores_multi_paged_kernel(
    const float* __restrict__ pooled, const float* __restrict__ dead, const int32_t* __restrict__ page_table,
    const float* __restrict__ q_idx, const int32_t* __restrict__ steps, int nq, int64_t max_blocks,
    float* __restrict__ out, bool early_exit, QsaScoreRows srow = {}, ScoreRowPts row_pts = {}) {
    block_scores_multi_paged_body(pooled, dead, page_table, q_idx, steps, nq, max_blocks, out, early_exit, srow, row_pts);
#endif
