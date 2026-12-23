// pack: nemochonk_tier1_dsa_indexer.cuh - part 04 of the nemochonk_tier1_accel split. TwoStageDsaIndexer: pages, tokens, append
// -----------------------------------------------------------------------------
TwoStageDsaIndexer::TwoStageDsaIndexer(const TwoStageDsaConfig& cfg) {
    init(cfg);
}

void TwoStageDsaIndexer::init(const TwoStageDsaConfig& cfg) {
    cfg_ = cfg;
    if (cfg_.page_tokens == 0u) cfg_.page_tokens = 64u;
    if (cfg_.idx_heads == 0u) cfg_.idx_heads = 4u;
    if (cfg_.idx_dim == 0u) cfg_.idx_dim = 128u;
    reset();
}

void TwoStageDsaIndexer::reset() noexcept {
    len_ = 0u;
    ik_storage_.clear();
    page_ik_min_.clear();
    page_ik_max_.clear();
}

void TwoStageDsaIndexer::reserve_tokens(uint32_t max_tokens) {
    ik_storage_.reserve(static_cast<size_t>(max_tokens) * cfg_.idx_dim);
    const uint32_t max_pages = (max_tokens + cfg_.page_tokens - 1u) / cfg_.page_tokens;
    page_ik_min_.reserve(static_cast<size_t>(max_pages) * cfg_.idx_dim);
    page_ik_max_.reserve(static_cast<size_t>(max_pages) * cfg_.idx_dim);
}

uint32_t TwoStageDsaIndexer::num_pages() const noexcept {
    if (len_ == 0u || cfg_.page_tokens == 0u) return 0u;
    return (len_ + cfg_.page_tokens - 1u) / cfg_.page_tokens;
}

void TwoStageDsaIndexer::append_token(const float* ik_f32) {
    if (ik_f32 == nullptr) return;
    const uint32_t id   = cfg_.idx_dim;
    const uint32_t p_sz = cfg_.page_tokens;
    const uint32_t p    = len_ / p_sz;
    const uint32_t off  = len_ % p_sz;

    const size_t tok_base = static_cast<size_t>(len_) * id;
    ik_storage_.resize(tok_base + id);
    if (off == 0u) {
        page_ik_min_.resize(static_cast<size_t>(p + 1u) * id);
        page_ik_max_.resize(static_cast<size_t>(p + 1u) * id);
    }

    float* dst_tok = ik_storage_.data() + tok_base;
    float* p_min   = page_ik_min_.data() + static_cast<size_t>(p) * id;
    float* p_max   = page_ik_max_.data() + static_cast<size_t>(p) * id;

    for (uint32_t d = 0u; d < id; ++d) {
        const float v = cfg_.quantize_ik_fp8 ? fp8_e4m3_to_fp32(fp32_to_fp8_e4m3(ik_f32[d])) : ik_f32[d];
        dst_tok[d] = v;
        if (off == 0u) {
            p_min[d] = v;
            p_max[d] = v;
        } else {
            if (v < p_min[d]) p_min[d] = v;
            if (v > p_max[d]) p_max[d] = v;
        }
    }
    ++len_;
}

void TwoStageDsaIndexer::append_tokens(const float* ik_batch_f32, uint32_t count) {
    if (ik_batch_f32 == nullptr || count == 0u) return;
    reserve_tokens(len_ + count);
    for (uint32_t i = 0u; i < count; ++i) {
        append_token(ik_batch_f32 + static_cast<size_t>(i) * cfg_.idx_dim);
    }
}

void TwoStageDsaIndexer::truncate(uint32_t new_len) {
    if (new_len >= len_) return;
    len_ = new_len;
    const uint32_t id = cfg_.idx_dim;
    ik_storage_.resize(static_cast<size_t>(new_len) * id);
    const uint32_t np = num_pages();
    page_ik_min_.resize(static_cast<size_t>(np) * id);
    page_ik_max_.resize(static_cast<size_t>(np) * id);

    if (np > 0u && (new_len % cfg_.page_tokens) != 0u) {
        const uint32_t tail_p = np - 1u;
        const uint32_t s0     = tail_p * cfg_.page_tokens;
        float* p_min = page_ik_min_.data() + static_cast<size_t>(tail_p) * id;
        float* p_max = page_ik_max_.data() + static_cast<size_t>(tail_p) * id;
        std::copy_n(ik_storage_.data() + static_cast<size_t>(s0) * id, id, p_min);
        std::copy_n(ik_storage_.data() + static_cast<size_t>(s0) * id, id, p_max);
        for (uint32_t pos = s0 + 1u; pos < new_len; ++pos) {
            const float* tk = ik_storage_.data() + static_cast<size_t>(pos) * id;
            for (uint32_t d = 0u; d < id; ++d) {
                if (tk[d] < p_min[d]) p_min[d] = tk[d];
                if (tk[d] > p_max[d]) p_max[d] = tk[d];
            }
        }
    }
}

void TwoStageDsaIndexer::sync_from_dsa_kv_cache(const DsaKvCache& cache) {
    cfg_.idx_dim = cache.idx_dim;
    reset();
    reserve_tokens(cache.len);
    std::vector<float> tmp_ik(cache.idx_dim, 0.0f);
    for (uint32_t pos = 0u; pos < cache.len; ++pos) {
        const uint32_t p_idx = pos / kDsaKvPageTokens;
        const uint32_t t_idx = pos % kDsaKvPageTokens;
        const uint8_t* raw = cache.pages[p_idx].ik_fp8.data() + static_cast<size_t>(t_idx) * cache.idx_dim;
        for (uint32_t d = 0u; d < cache.idx_dim; ++d) {
            tmp_ik[d] = fp8_e4m3_to_fp32(raw[d]);
        }
        append_token(tmp_ik.data());
    }
}

float TwoStageDsaIndexer::page_upper_bound(
    uint32_t     page_idx,
    const float* iq_f32,
    const float* w_idx,
    float*       out_abs_err_bound
) const noexcept {
    if (iq_f32 == nullptr || page_idx >= num_pages()) {
        if (out_abs_err_bound != nullptr) *out_abs_err_bound = 0.0f;
        return 0.0f;
    }
    const uint32_t H   = cfg_.idx_heads;
    const uint32_t id  = cfg_.idx_dim;
    const float*   mn  = page_ik_min_.data() + static_cast<size_t>(page_idx) * id;
    const float*   mx  = page_ik_max_.data() + static_cast<size_t>(page_idx) * id;

    double ub_total    = 0.0;
    double abs_err_acc = 0.0;
    for (uint32_t h = 0u; h < H; ++h) {
        const float* qh = iq_f32 + static_cast<size_t>(h) * id;
        const float  wh = (w_idx != nullptr) ? w_idx[h] : 1.0f;
        double dot_b = 0.0;
        double abs_b = 0.0;
        if (wh >= 0.0f) {
            for (uint32_t d = 0u; d < id; ++d) {
                const double qv   = static_cast<double>(qh[d]);
                const double term = (qv >= 0.0) ? (qv * static_cast<double>(mx[d]))
                                                : (qv * static_cast<double>(mn[d]));
                dot_b += term;
                abs_b += std::fabs(term);
            }
        } else {
            for (uint32_t d = 0u; d < id; ++d) {
                const double qv   = static_cast<double>(qh[d]);
                const double term = (qv >= 0.0) ? (qv * static_cast<double>(mn[d]))
                                                : (qv * static_cast<double>(mx[d]));
                dot_b += term;
                abs_b += std::fabs(term);
            }
        }
        // Account for float32 summation ULP rounding inside Stage 2 exact dot
        const double head_ulp = abs_b * (static_cast<double>(id) * 1.5e-7) + 1e-7;
        const double relu_b   = std::max(0.0, dot_b + (wh >= 0.0f ? head_ulp : -head_ulp));
        ub_total += static_cast<double>(wh) * relu_b;
        abs_err_acc += std::fabs(static_cast<double>(wh)) * head_ulp;
    }

    if (out_abs_err_bound != nullptr) {
        *out_abs_err_bound = static_cast<float>(abs_err_acc + 1e-6);
    }
    return static_cast<float>(ub_total);
}

float TwoStageDsaIndexer::exact_token_score(
    uint32_t     pos,
    const float* iq_f32,
    const float* w_idx
) const noexcept {
    if (iq_f32 == nullptr || pos >= len_) return 0.0f;
    const uint32_t H  = cfg_.idx_heads;
    const uint32_t id = cfg_.idx_dim;
    const float*   ik = ik_storage_.data() + static_cast<size_t>(pos) * id;

    float total = 0.0f;
    for (uint32_t h = 0u; h < H; ++h) {
        const float* qh = iq_f32 + static_cast<size_t>(h) * id;
        float dot = 0.0f;
        for (uint32_t d = 0u; d < id; ++d) {
            dot += qh[d] * ik[d];
        }
        const float relu_d = (dot > 0.0f) ? dot : 0.0f;
        total += (w_idx != nullptr) ? (w_idx[h] * relu_d) : relu_d;
    }
    return total;
}

TwoStageDsaResult TwoStageDsaIndexer::select_topk_two_stage(
    gpu::Stream& stream,
    const float* iq_f32,
    uint32_t     topk,
    const float* w_idx,
    uint32_t     visible_len
) const {
    TwoStageDsaResult out{};
    const uint32_t n_vis = std::min(visible_len, len_);
    out.telemetry.kv_len = n_vis;
    out.telemetry.topk   = topk;
    if (n_vis == 0u || topk == 0u || iq_f32 == nullptr) {
        return out;
    }

    const uint32_t p_sz        = cfg_.page_tokens;
    const uint32_t pages_total = (n_vis + p_sz - 1u) / p_sz;
    out.telemetry.pages_total  = pages_total;

    stream.enqueue([&]() {
        const uint32_t k_target = std::min(topk, n_vis);

        struct MinHeapCmp {
            bool operator()(const DsaScorePos& a, const DsaScorePos& b) const noexcept {
                // Worst element at top(): lowest score, or larger pos on exact tie
                if (a.score != b.score) return a.score > b.score;
                return a.pos < b.pos;
            }
        };
        std::priority_queue<DsaScorePos, std::vector<DsaScorePos>, MinHeapCmp> heap;

        auto push_candidate = [&](uint32_t pos, float score) {
            if (heap.size() < k_target) {
                heap.push(DsaScorePos{score, pos});
            } else {
                const DsaScorePos& worst = heap.top();
                if (score > worst.score || (score == worst.score && pos < worst.pos)) {
                    heap.pop();
                    heap.push(DsaScorePos{score, pos});
                }
            }
        };

        if (n_vis <= topk) {
            out.telemetry.pages_scored = pages_total;
            out.telemetry.pages_pruned = 0u;
            out.telemetry.pruned_pct   = 0.0;
            for (uint32_t pos = 0u; pos < n_vis; ++pos) {
                push_candidate(pos, exact_token_score(pos, iq_f32, w_idx));
            }
        } else {
            const uint32_t full_pages = n_vis / p_sz;
            const bool     has_tail   = (n_vis % p_sz) != 0u;
            uint32_t       pages_scored = 0u;

            // Always score the partial tail page first (recent context seed)
            if (has_tail) {
                const uint32_t tail_p = full_pages;
                const uint32_t s0     = tail_p * p_sz;
                for (uint32_t pos = s0; pos < n_vis; ++pos) {
                    push_candidate(pos, exact_token_score(pos, iq_f32, w_idx));
                }
                ++pages_scored;
            }

            // Stage 1: Compute provably 0-false-negative bounding-envelope UB(t, p) per full page
            struct PageUb {
                uint32_t page;
                float    ub_safe;
            };
            std::vector<PageUb> page_ubs;
            page_ubs.reserve(full_pages);
            const uint32_t H_idx = cfg_.idx_heads;
            const uint32_t D_idx = cfg_.idx_dim;
#if (defined(__CUDACC__) || defined(__HIPCC__)) && !defined(NEMOCHONK_SIM_GPU)
            // Real device Stage 1 (`dsa_stage1_page_ub_kernel`, bit-identical to
            // `page_upper_bound`), one thread per full page.
            if (full_pages > 0u) {
                std::vector<float> ub_d(full_pages, 0.0f), err_d(full_pages, 0.0f);
                devstage::Stager sg(stream.native_handle());
                const float* d_iq = sg.in(iq_f32, static_cast<size_t>(H_idx) * D_idx);
                const float* d_w  = sg.in(w_idx, H_idx);
                const float* d_mn = sg.in(page_ik_min_.data(), static_cast<size_t>(full_pages) * D_idx);
                const float* d_mx = sg.in(page_ik_max_.data(), static_cast<size_t>(full_pages) * D_idx);
                float*       d_ub = sg.out(ub_d.data(), full_pages);
                float*       d_er = sg.out(err_d.data(), full_pages);
                if (sg.ok()) {
                    dev::dsa_stage1_page_ub_kernel<<<(full_pages + 127u) / 128u, 128u, 0, stream.native_handle()>>>(
                        d_iq, d_w, d_mn, d_mx, d_ub, d_er, full_pages, H_idx, D_idx);
                }
                const bool ok = sg.finish("dsa_stage1_page_ub_kernel");
                gpu::note_device_launch(ok);
                if (ok) {
                    for (uint32_t p = 0u; p < full_pages; ++p) page_ubs.push_back(PageUb{p, ub_d[p] + err_d[p]});
                }
            }
#endif
            for (uint32_t p = 0u; p < full_pages && page_ubs.size() < full_pages; ++p) {
                float abs_err = 0.0f;
                const float ub = page_upper_bound(p, iq_f32, w_idx, &abs_err);
                page_ubs.push_back(PageUb{p, ub + abs_err});
            }

            // Descending-UB order with reverse-recency (larger page index) tie-breaking
            std::sort(page_ubs.begin(), page_ubs.end(), [](const PageUb& a, const PageUb& b) {
                if (a.ub_safe != b.ub_safe) return a.ub_safe > b.ub_safe;
                return a.page > b.page;
            });

            // Fast initial seed `K_pages = ceil(topk / 64) + margin`, then dynamic pruning
            const uint32_t k_seed_pages = std::min(
                full_pages, ((k_target + p_sz - 1u) / p_sz) + cfg_.seed_margin_pages
            );

            // Exact Stage-2 scores per full page: precomputed on the device in two launches
            // (seed pages, then every page whose bound still reaches the post-seed K-th
            // score: a superset of what the pruning loop below visits), else on the host.
            std::vector<float>   page_scores;
            std::vector<uint8_t> page_have(full_pages, 0u);
#if (defined(__CUDACC__) || defined(__HIPCC__)) && !defined(NEMOCHONK_SIM_GPU)
            page_scores.assign(static_cast<size_t>(full_pages) * p_sz, 0.0f);
            auto score_pages_device = [&](uint32_t idx0, uint32_t idx1) {
                if (idx1 <= idx0) return;
                std::vector<uint32_t> pages;
                pages.reserve(idx1 - idx0);
                for (uint32_t i = idx0; i < idx1; ++i) pages.push_back(page_ubs[i].page);
                const uint32_t n_sp = static_cast<uint32_t>(pages.size());
                std::vector<float> sc(static_cast<size_t>(n_sp) * p_sz, 0.0f);
                devstage::Stager sg(stream.native_handle());
                const float*    d_iq = sg.in(iq_f32, static_cast<size_t>(H_idx) * D_idx);
                const float*    d_w  = sg.in(w_idx, H_idx);
                const float*    d_ik = sg.in(ik_storage_.data(), static_cast<size_t>(full_pages) * p_sz * D_idx);
                const uint32_t* d_sp = sg.in(pages.data(), pages.size());
                float*          d_sc = sg.out(sc.data(), sc.size());
                if (sg.ok() && p_sz <= 1024u) {
                    dev::dsa_stage2_exact_page_kernel<<<n_sp, p_sz, 0, stream.native_handle()>>>(
                        d_iq, d_w, d_ik, d_sp, n_sp, p_sz, full_pages * p_sz, H_idx, D_idx, d_sc);
                } else {
                    sg.fail();
                }
                const bool ok = sg.finish("dsa_stage2_exact_page_kernel");
                gpu::note_device_launch(ok);
                if (!ok) return;
                for (uint32_t i = 0u; i < n_sp; ++i) {
                    std::copy_n(sc.data() + static_cast<size_t>(i) * p_sz, p_sz,
                                page_scores.data() + static_cast<size_t>(pages[i]) * p_sz);
                    page_have[pages[i]] = 1u;
                }
            };
            score_pages_device(0u, k_seed_pages);
            bool pass2_done = false;
#endif

            for (uint32_t idx = 0u; idx < full_pages; ++idx) {
                const PageUb& pu = page_ubs[idx];
                if (idx >= k_seed_pages && heap.size() >= k_target && pu.ub_safe < heap.top().score) {
                    // Every subsequent page in descending-UB order also has `ub_safe < kth_exact_score`.
                    break;
                }
#if (defined(__CUDACC__) || defined(__HIPCC__)) && !defined(NEMOCHONK_SIM_GPU)
                if (idx >= k_seed_pages && !pass2_done) {
                    pass2_done = true;
                    uint32_t idx_end = full_pages;
                    if (heap.size() >= k_target) {
                        const float kth = heap.top().score;
                        idx_end = idx;
                        while (idx_end < full_pages && !(page_ubs[idx_end].ub_safe < kth)) ++idx_end;
                    }
                    score_pages_device(idx, idx_end);
                }
#endif
                const uint32_t s0 = pu.page * p_sz;
                const uint32_t s1 = s0 + p_sz;
                if (page_have[pu.page] != 0u) {
                    for (uint32_t pos = s0; pos < s1; ++pos) {
                        push_candidate(pos, page_scores[static_cast<size_t>(pos)]);
                    }
                } else {
                    for (uint32_t pos = s0; pos < s1; ++pos) {
                        push_candidate(pos, exact_token_score(pos, iq_f32, w_idx));
                    }
                }
                ++pages_scored;
            }

            out.telemetry.pages_scored = pages_scored;
            out.telemetry.pages_pruned = (pages_total >= pages_scored) ? (pages_total - pages_scored) : 0u;
            out.telemetry.pruned_pct   = (pages_total > 0u)
                ? (100.0 * static_cast<double>(out.telemetry.pages_pruned) / static_cast<double>(pages_total))
                : 0.0;
        }

        out.ranked.resize(heap.size());
        for (size_t i = heap.size(); i > 0u; --i) {
            out.ranked[i - 1u] = heap.top();
            heap.pop();
        }
        // Ensure canonical (score desc, pos asc) order
        std::sort(out.ranked.begin(), out.ranked.end(), [](const DsaScorePos& a, const DsaScorePos& b) {
            if (a.score != b.score) return a.score > b.score;
            return a.pos < b.pos;
        });

        out.indices_by_rank.resize(out.ranked.size());
        out.indices_sorted_asc.resize(out.ranked.size());
        for (size_t i = 0u; i < out.ranked.size(); ++i) {
            const int32_t p = static_cast<int32_t>(out.ranked[i].pos);
            out.indices_by_rank[i]    = p;
            out.indices_sorted_asc[i] = p;
        }
        std::sort(out.indices_sorted_asc.begin(), out.indices_sorted_asc.end());
    });

    return out;
}

TwoStageDsaResult TwoStageDsaIndexer::select_topk_bruteforce(
    const float* iq_f32,
    uint32_t     topk,
    const float* w_idx,
    uint32_t     visible_len
) const {
    TwoStageDsaResult out{};
    const uint32_t n_vis = std::min(visible_len, len_);
    out.telemetry.kv_len       = n_vis;
    out.telemetry.topk         = topk;
    out.telemetry.pages_total  = (n_vis > 0u) ? ((n_vis + cfg_.page_tokens - 1u) / cfg_.page_tokens) : 0u;
    out.telemetry.pages_scored = out.telemetry.pages_total;
    out.telemetry.pages_pruned = 0u;
    out.telemetry.pruned_pct   = 0.0;

    if (n_vis == 0u || topk == 0u || iq_f32 == nullptr) return out;

    const uint32_t k_target = std::min(topk, n_vis);
    std::vector<DsaScorePos> all_scores(n_vis);
    for (uint32_t pos = 0u; pos < n_vis; ++pos) {
        all_scores[pos] = DsaScorePos{exact_token_score(pos, iq_f32, w_idx), pos};
    }

    std::partial_sort(
        all_scores.begin(),
        all_scores.begin() + static_cast<ptrdiff_t>(k_target),
        all_scores.end(),
        [](const DsaScorePos& a, const DsaScorePos& b) {
            if (a.score != b.score) return a.score > b.score;
            return a.pos < b.pos;
        }
    );
    all_scores.resize(k_target);

    out.ranked = std::move(all_scores);
    out.indices_by_rank.resize(k_target);
    out.indices_sorted_asc.resize(k_target);
    for (uint32_t i = 0u; i < k_target; ++i) {
        const int32_t p = static_cast<int32_t>(out.ranked[i].pos);
        out.indices_by_rank[i]    = p;
        out.indices_sorted_asc[i] = p;
    }
    std::sort(out.indices_sorted_asc.begin(), out.indices_sorted_asc.end());
    return out;
}

// -----------------------------------------------------------------------------
// 3. `BlackwellMxfp4BlockScaleGemm` Implementation
