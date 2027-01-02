// qsa: qsa_select_lsa_sort_out_kernel.cuh - the SORT_OUT LSA kernel

#pragma once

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

