// pack: nemochonk_spec_dmpt5.cuh - part 03 of the nemochonk_spec_graph split. AdaptiveBatchDraftPolicy, Dmtp5ConditionalGraphDrafter
// -----------------------------------------------------------------------------
void AdaptiveBatchDraftPolicy::observe_outcome(
    uint32_t slot_id,
    bool     used_lookup_skip,
    uint32_t drafted,
    uint32_t accepted,
    double   round_ms
) noexcept {
    (void)round_ms;
    ++total_windows;
    const uint32_t acc = std::min(accepted, drafted);
    const double   rate = (drafted > 0u)
        ? (static_cast<double>(acc) / static_cast<double>(drafted))
        : 0.0;

    constexpr double kAlpha = 0.12;
    if (used_lookup_skip) {
        ++lookup_skipped_windows;
        lookup_drafts_proposed += drafted;
        lookup_drafts_accepted += acc;
        if (drafted > 0u) {
            lookup_accept_ema = (1.0 - kAlpha) * lookup_accept_ema + kAlpha * rate;
        }
    } else {
        ++mtp_windows;
        total_drafts_proposed += drafted;
        total_drafts_accepted += acc;
        if (drafted > 0u) {
            mtp_accept_ema = (1.0 - kAlpha) * mtp_accept_ema + kAlpha * rate;
        }
    }

    if (slot_id < kMaxRunningSlots) {
        const double eff_rate = used_lookup_skip ? lookup_accept_ema : mtp_accept_ema;
        uint32_t cap = 5u;
        if (eff_rate < 0.35) cap = 2u;
        else if (eff_rate < 0.55) cap = 3u;
        else if (eff_rate < 0.72) cap = 4u;
        slot_draft_cap[slot_id] = cap;
    }
}

uint32_t AdaptiveBatchDraftPolicy::recommended_steps(uint32_t slot_id) const noexcept {
    if (slot_id >= kMaxRunningSlots) return 5u;
    return slot_draft_cap[slot_id];
}

struct Dmtp5ConditionalGraphDrafter::GraphState {
    uint32_t cond_handles[5]{1u, 0u, 0u, 0u, 0u};
#if STRATA_NC_SPEC_GPU && defined(CUDART_VERSION) && CUDART_VERSION >= 12040
    cudaGraph_t                root_graph        = nullptr;
    cudaGraphExec_t            graph_exec        = nullptr;
    cudaGraphConditionalHandle cuda_handles[5]{};
    cudaStream_t               stream            = nullptr;
#endif
    ~GraphState() {
#if STRATA_NC_SPEC_GPU && defined(CUDART_VERSION) && CUDART_VERSION >= 12040
        if (graph_exec != nullptr) { (void)cudaGraphExecDestroy(graph_exec); graph_exec = nullptr; }
        if (root_graph != nullptr) { (void)cudaGraphDestroy(root_graph); root_graph = nullptr; }
#endif
    }
};

Dmtp5ConditionalGraphDrafter::Dmtp5ConditionalGraphDrafter()
    : graph_state_(std::make_unique<GraphState>()),
      pinned_out_(std::make_unique<PinnedDraftOutput>()) {}

Dmtp5ConditionalGraphDrafter::~Dmtp5ConditionalGraphDrafter() = default;
Dmtp5ConditionalGraphDrafter::Dmtp5ConditionalGraphDrafter(Dmtp5ConditionalGraphDrafter&&) noexcept = default;
Dmtp5ConditionalGraphDrafter& Dmtp5ConditionalGraphDrafter::operator=(Dmtp5ConditionalGraphDrafter&&) noexcept = default;

bool Dmtp5ConditionalGraphDrafter::init_synthetic(
    const Dmtp5DrafterConfig&  cfg,
    DynamicDraftScreeningHead* screen_head,
    uint64_t                   seed
) {
    if (cfg.dim == 0u || (cfg.dim % kMxfp4BlockWeights) != 0u ||
        cfg.lora_rank == 0u || (cfg.lora_rank % kMxfp4BlockWeights) != 0u) {
        return false;
    }

    const uint32_t D = cfg.dim;
    const uint32_t R = cfg.lora_rank;

    auto det_val = [&](uint64_t idx) -> float {
        const uint32_t bits = Philox4x32_10::generate(seed, idx, 77u)[0];
        const float u = static_cast<float>(bits >> 8) * (1.0f / 16777216.0f);
        return (u - 0.5f) * 0.25f;
    };

    std::vector<float> p1_fp32(static_cast<size_t>(D) * D, 0.0f);
    for (uint32_t i = 0u; i < D; ++i) {
        p1_fp32[static_cast<size_t>(i) * D + i] = 0.85f;
        p1_fp32[static_cast<size_t>(i) * D + ((i + 1u) % D)] += det_val(i);
    }

    std::vector<uint8_t> p1_w(static_cast<size_t>(D) * (D / 2u));
    std::vector<uint8_t> p1_s(static_cast<size_t>(D) * (D / kMxfp4BlockWeights));
    quantize_fp32_to_mxfp4_planar(p1_fp32.data(), D, D, p1_w.data(), p1_s.data());

    std::vector<float> la_fp32(static_cast<size_t>(4u) * D * R, 0.0f);
    std::vector<float> lb_fp32(static_cast<size_t>(4u) * R * D, 0.0f);
    std::vector<float> pos_emb(static_cast<size_t>(4u) * D, 0.0f);
    for (uint32_t s = 0u; s < 4u; ++s) {
        for (uint32_t r = 0u; r < R; ++r) {
            la_fp32[(static_cast<size_t>(s) * D + (r % D)) * R + r] = 0.20f;
            lb_fp32[(static_cast<size_t>(s) * R + r) * D + (r % D)] = 0.20f;
        }
        for (uint32_t d = 0u; d < D; ++d) {
            pos_emb[static_cast<size_t>(s) * D + d] = det_val(10000ull + s * D + d) * 0.1f;
        }
    }

    std::vector<uint8_t> la_w(static_cast<size_t>(4u) * D * (R / 2u));
    std::vector<uint8_t> la_s(static_cast<size_t>(4u) * D * (R / kMxfp4BlockWeights));
    std::vector<uint8_t> lb_w(static_cast<size_t>(4u) * R * (D / 2u));
    std::vector<uint8_t> lb_s(static_cast<size_t>(4u) * R * (D / kMxfp4BlockWeights));
    quantize_fp32_to_mxfp4_planar(la_fp32.data(), 4u * D, R, la_w.data(), la_s.data());
    quantize_fp32_to_mxfp4_planar(lb_fp32.data(), 4u * R, D, lb_w.data(), lb_s.data());

    return init_with_mxfp4_weights(
        cfg,
        screen_head,
        p1_w.data(),
        p1_s.data(),
        la_w.data(),
        la_s.data(),
        lb_w.data(),
        lb_s.data(),
        pos_emb.data()
    );
}

bool Dmtp5ConditionalGraphDrafter::init_with_mxfp4_weights(
    const Dmtp5DrafterConfig&  cfg,
    DynamicDraftScreeningHead* screen_head,
    const uint8_t*             pass1_w_e2m1,
    const uint8_t*             pass1_s_ue8m0,
    const uint8_t*             lora_a_e2m1,
    const uint8_t*             lora_a_ue8m0,
    const uint8_t*             lora_b_e2m1,
    const uint8_t*             lora_b_ue8m0,
    const float*               slot_pos_emb
) {
    if (cfg.dim == 0u || (cfg.dim % kMxfp4BlockWeights) != 0u ||
        cfg.lora_rank == 0u || (cfg.lora_rank % kMxfp4BlockWeights) != 0u ||
        pass1_w_e2m1 == nullptr || pass1_s_ue8m0 == nullptr) {
        return false;
    }

    cfg_         = cfg;
    screen_head_ = screen_head;

    const uint32_t D = cfg_.dim;
    const uint32_t R = cfg_.lora_rank;

    pass1_w_e2m1_.assign(pass1_w_e2m1, pass1_w_e2m1 + static_cast<size_t>(D) * (D / 2u));
    pass1_s_ue8m0_.assign(pass1_s_ue8m0, pass1_s_ue8m0 + static_cast<size_t>(D) * (D / kMxfp4BlockWeights));

    const size_t la_w_sz = static_cast<size_t>(4u) * D * (R / 2u);
    const size_t la_s_sz = static_cast<size_t>(4u) * D * (R / kMxfp4BlockWeights);
    const size_t lb_w_sz = static_cast<size_t>(4u) * R * (D / 2u);
    const size_t lb_s_sz = static_cast<size_t>(4u) * R * (D / kMxfp4BlockWeights);

    if (lora_a_e2m1 != nullptr && lora_a_ue8m0 != nullptr) {
        lora_a_e2m1_.assign(lora_a_e2m1, lora_a_e2m1 + la_w_sz);
        lora_a_ue8m0_.assign(lora_a_ue8m0, lora_a_ue8m0 + la_s_sz);
    } else {
        lora_a_e2m1_.assign(la_w_sz, 0u);
        lora_a_ue8m0_.assign(la_s_sz, 127u);
    }

    if (lora_b_e2m1 != nullptr && lora_b_ue8m0 != nullptr) {
        lora_b_e2m1_.assign(lora_b_e2m1, lora_b_e2m1 + lb_w_sz);
        lora_b_ue8m0_.assign(lora_b_ue8m0, lora_b_ue8m0 + lb_s_sz);
    } else {
        lora_b_e2m1_.assign(lb_w_sz, 0u);
        lora_b_ue8m0_.assign(lb_s_sz, 127u);
    }

    if (slot_pos_emb != nullptr) {
        slot_pos_emb_.assign(slot_pos_emb, slot_pos_emb + static_cast<size_t>(4u) * D);
    } else {
        slot_pos_emb_.assign(static_cast<size_t>(4u) * D, 0.0f);
    }

    litetree_proj_.assign(static_cast<size_t>(D) * cfg_.litetree_proj_dim, 0.0f);
    for (uint32_t d = 0u; d < std::min(D, cfg_.litetree_proj_dim); ++d) {
        litetree_proj_[static_cast<size_t>(d) * cfg_.litetree_proj_dim + d] = 1.0f;
    }

    // Single fixed working graph arena shared across C1..C8 slots
    const size_t ring_floats = static_cast<size_t>(std::max(1u, cfg_.mtp_window)) * 32u;
    working_kv_ring_.assign(ring_floats, 0.0f);
    working_h_cur_.assign(D, 0.0f);
    working_h_next_.assign(D, 0.0f);
    working_logits_.assign(screen_head_ ? screen_head_->active_rows() : 0u, 0.0f);

    for (auto& sl : slot_stores_) {
        sl.allocated = false;
        sl.cursor    = 0u;
        sl.filled    = 0u;
        sl.kv_ring.clear();
        sl.deferred_tokens.clear();
        sl.deferred_hidden.clear();
    }
    active_slot_id_   = 0u;
    cond_graph_ready_ = true;
    graph_launches_   = 0u;
    lookup_skips_     = 0u;
    policy_           = AdaptiveBatchDraftPolicy{};
    return true;
}

void Dmtp5ConditionalGraphDrafter::reset() noexcept {
    for (auto& sl : slot_stores_) {
        sl.cursor = 0u;
        sl.filled = 0u;
        if (sl.allocated) {
            std::fill(sl.kv_ring.begin(), sl.kv_ring.end(), 0.0f);
        }
        sl.deferred_tokens.clear();
        sl.deferred_hidden.clear();
    }
    std::fill(working_kv_ring_.begin(), working_kv_ring_.end(), 0.0f);
    std::fill(working_h_cur_.begin(), working_h_cur_.end(), 0.0f);
    std::fill(working_h_next_.begin(), working_h_next_.end(), 0.0f);
    active_slot_id_ = 0u;
}

uintptr_t Dmtp5ConditionalGraphDrafter::fixed_working_graph_address() const noexcept {
    return reinterpret_cast<uintptr_t>(working_kv_ring_.data());
}

bool Dmtp5ConditionalGraphDrafter::is_slot_allocated(uint32_t slot_id) const noexcept {
    if (slot_id >= kMaxRunningSlots) return false;
    return slot_stores_[slot_id].allocated;
}

bool Dmtp5ConditionalGraphDrafter::ensure_slot_allocated(uint32_t slot_id) {
    if (slot_id >= kMaxRunningSlots) return false;
    auto& sl = slot_stores_[slot_id];
    if (!sl.allocated) {
        sl.kv_ring.assign(working_kv_ring_.size(), 0.0f);
        sl.cursor    = 0u;
        sl.filled    = 0u;
        sl.allocated = true;
    }
    return true;
}

void Dmtp5ConditionalGraphDrafter::sync_slot_into_working_arena(uint32_t slot_id) {
    if (slot_id >= kMaxRunningSlots) return;
    auto& sl = slot_stores_[slot_id];
    if (sl.allocated && sl.kv_ring.size() == working_kv_ring_.size()) {
        std::copy(sl.kv_ring.begin(), sl.kv_ring.end(), working_kv_ring_.begin());
    } else {
        std::fill(working_kv_ring_.begin(), working_kv_ring_.end(), 0.0f);
    }
    active_slot_id_ = slot_id;
}

void Dmtp5ConditionalGraphDrafter::sync_working_arena_back_to_slot(uint32_t slot_id) {
    if (slot_id >= kMaxRunningSlots) return;
    if (ensure_slot_allocated(slot_id)) {
        std::copy(working_kv_ring_.begin(), working_kv_ring_.end(), slot_stores_[slot_id].kv_ring.begin());
    }
}

bool Dmtp5ConditionalGraphDrafter::bind_slot_store(uint32_t slot_id, bool lazy) {
    if (slot_id >= cfg_.num_slots || slot_id >= kMaxRunningSlots) return false;
    if (!lazy) {
        if (!ensure_slot_allocated(slot_id)) return false;
    }
    if (active_slot_id_ != slot_id && active_slot_id_ < kMaxRunningSlots &&
        slot_stores_[active_slot_id_].allocated) {
        sync_working_arena_back_to_slot(active_slot_id_);
    }
    sync_slot_into_working_arena(slot_id);
    return true;
}

bool Dmtp5ConditionalGraphDrafter::defer_catchup_rows(
    uint32_t       slot_id,
    const int32_t* token_ids,
    const float*   hidden_rows,
    size_t         count
) {
    if (slot_id >= cfg_.num_slots || slot_id >= kMaxRunningSlots || count == 0u ||
        token_ids == nullptr || hidden_rows == nullptr) {
        return false;
    }
    auto& sl = slot_stores_[slot_id];
    sl.deferred_tokens.insert(sl.deferred_tokens.end(), token_ids, token_ids + count);
    sl.deferred_hidden.insert(
        sl.deferred_hidden.end(),
        hidden_rows,
        hidden_rows + count * static_cast<size_t>(cfg_.dim)
    );
    return true;
}

size_t Dmtp5ConditionalGraphDrafter::deferred_catchup_count(uint32_t slot_id) const noexcept {
    if (slot_id >= kMaxRunningSlots) return 0u;
    return slot_stores_[slot_id].deferred_tokens.size();
}

bool Dmtp5ConditionalGraphDrafter::flush_deferred_catchup(uint32_t slot_id) {
    if (slot_id >= kMaxRunningSlots) return false;
    auto& sl = slot_stores_[slot_id];
    if (sl.deferred_tokens.empty()) return true;
    if (!ensure_slot_allocated(slot_id)) return false;

    const uint32_t ring_cap = std::max(1u, cfg_.mtp_window);
    const size_t   stride   = 32u;
    const size_t   D        = cfg_.dim;

    for (size_t i = 0u; i < sl.deferred_tokens.size(); ++i) {
        const float* row = sl.deferred_hidden.data() + i * D;
        float* dst = sl.kv_ring.data() + static_cast<size_t>(sl.cursor) * stride;
        const size_t copy_n = std::min(stride, D);
        for (size_t c = 0u; c < copy_n; ++c) {
            dst[c] = row[c] + 0.001f * static_cast<float>(sl.deferred_tokens[i] & 0xFF);
        }
        sl.cursor = (sl.cursor + 1u) % ring_cap;
        if (sl.filled < ring_cap) ++sl.filled;
    }

    sl.deferred_tokens.clear();
    sl.deferred_hidden.clear();
    if (active_slot_id_ == slot_id) {
        sync_slot_into_working_arena(slot_id);
    }
    return true;
}

bool Dmtp5ConditionalGraphDrafter::find_prompt_lookup_match(
    const int32_t*        history,
    size_t                n,
    uint32_t              ngram_len,
    uint32_t              max_drafts,
    std::vector<int32_t>& out_drafts
) {
    out_drafts.clear();
    if (history == nullptr || ngram_len == 0u || max_drafts == 0u || n <= static_cast<size_t>(ngram_len)) {
        return false;
    }

    const size_t suffix_start = n - ngram_len;
    // Scan backward from most recent valid match start (`suffix_start - 1`) down to 0
    for (size_t pos = suffix_start; pos > 0u; --pos) {
        const size_t start = pos - 1u;
        bool match = true;
        for (size_t k = 0u; k < ngram_len; ++k) {
            if (history[start + k] != history[suffix_start + k]) {
                match = false;
                break;
            }
        }
        if (match) {
            const size_t avail = suffix_start - start;
            const size_t take  = std::min<size_t>(max_drafts, std::min<size_t>(avail, n - (start + ngram_len)));
            if (take == 0u) continue;
            out_drafts.reserve(take);
            for (size_t j = 0u; j < take; ++j) {
                out_drafts.push_back(history[start + ngram_len + j]);
            }
            return true;
        }
    }
    return false;
}

void Dmtp5ConditionalGraphDrafter::run_device_conditional_step(
    uint32_t     step_idx,
    const float* in_h,
    int32_t      in_tok,
    float*       out_h,
    float&       cum_conf_io
) {
    const uint32_t D = cfg_.dim;
    const uint32_t R = cfg_.lora_rank;
    const size_t   p1_w_stride = D / 2u;
    const size_t   p1_s_stride = D / kMxfp4BlockWeights;

    // 1. Base MXFP4 projection (`Pass 1` exact `mtp_layers.0`)
    for (uint32_t d = 0u; d < D; ++d) {
        float y = mxfp4_row_dot_fp32(
            pass1_w_e2m1_.data()  + static_cast<size_t>(d) * p1_w_stride,
            pass1_s_ue8m0_.data() + static_cast<size_t>(d) * p1_s_stride,
            in_h,
            D
        );
        // Deterministic token conditioning residual
        if (in_tok >= 0) {
            const uint32_t bucket = static_cast<uint32_t>(in_tok) % D;
            if (d == bucket) {
                y += 0.15f;
            }
        }
        out_h[d] = y;
    }

    // 2. For Pass-2 steps (1..4), add `slot_pos_emb` + rank-64 LoRA continuation delta
    if (step_idx >= 1u && step_idx <= 4u) {
        const uint32_t s = step_idx - 1u;
        const uint8_t* la_w = lora_a_e2m1_.data()  + static_cast<size_t>(s) * D * (R / 2u);
        const uint8_t* la_s = lora_a_ue8m0_.data() + static_cast<size_t>(s) * D * (R / kMxfp4BlockWeights);
        const uint8_t* lb_w = lora_b_e2m1_.data()  + static_cast<size_t>(s) * R * (D / 2u);
        const uint8_t* lb_s = lora_b_ue8m0_.data() + static_cast<size_t>(s) * R * (D / kMxfp4BlockWeights);
        const float*   pe   = slot_pos_emb_.data() + static_cast<size_t>(s) * D;

        // Compute low-rank latent z[R] = A^T @ in_h (accumulated over R)
        std::vector<float> z_lora(R, 0.0f);
        for (uint32_t d = 0u; d < D; ++d) {
            const float x_d = in_h[d];
            const uint8_t* aw = la_w + static_cast<size_t>(d) * (R / 2u);
            const uint8_t* as = la_s + static_cast<size_t>(d) * (R / kMxfp4BlockWeights);
            for (uint32_t b = 0u; b < R / kMxfp4BlockWeights; ++b) {
                const float hsc = std::ldexp(1.0f, static_cast<int>(as[b]) - 128);
                for (uint32_t j = 0u; j < 16u; ++j) {
                    const uint8_t byte_v = aw[b * 16u + j];
                    z_lora[b * 32u + 2u * j + 0u] +=
                        x_d * hsc * static_cast<float>(spec_detail::kMxfp4DoubledInt8Lut[byte_v & 0x0Fu]);
                    z_lora[b * 32u + 2u * j + 1u] +=
                        x_d * hsc * static_cast<float>(spec_detail::kMxfp4DoubledInt8Lut[(byte_v >> 4) & 0x0Fu]);
                }
            }
        }
        for (uint32_t r = 0u; r < R; ++r) {
            const float zr = z_lora[r];
            const uint8_t* bw = lb_w + static_cast<size_t>(r) * (D / 2u);
            const uint8_t* bs = lb_s + static_cast<size_t>(r) * (D / kMxfp4BlockWeights);
            for (uint32_t b = 0u; b < D / kMxfp4BlockWeights; ++b) {
                const float hsc = std::ldexp(1.0f, static_cast<int>(bs[b]) - 128);
                for (uint32_t j = 0u; j < 16u; ++j) {
                    const uint8_t byte_v = bw[b * 16u + j];
                    out_h[b * 32u + 2u * j + 0u] +=
                        zr * hsc * static_cast<float>(spec_detail::kMxfp4DoubledInt8Lut[byte_v & 0x0Fu]);
                    out_h[b * 32u + 2u * j + 1u] +=
                        zr * hsc * static_cast<float>(spec_detail::kMxfp4DoubledInt8Lut[(byte_v >> 4) & 0x0Fu]);
                }
            }
        }
        for (uint32_t d = 0u; d < D; ++d) {
            out_h[d] += pe[d];
        }
    }

    // RMS-normalize out_h before screening head projection
    double mean_sq = 0.0;
    for (uint32_t d = 0u; d < D; ++d) {
        mean_sq += static_cast<double>(out_h[d]) * static_cast<double>(out_h[d]);
    }
    const float inv_rms = 1.0f / std::sqrt(static_cast<float>(mean_sq / D) + 1e-5f);
    for (uint32_t d = 0u; d < D; ++d) {
        out_h[d] *= inv_rms;
    }

    // Write compact tap into shared working KV ring
    if (!working_kv_ring_.empty()) {
        const size_t copy_n = std::min<size_t>(32u, D);
        const size_t slot_off = (static_cast<size_t>(step_idx) * 32u) % working_kv_ring_.size();
        for (size_t c = 0u; c < copy_n && (slot_off + c) < working_kv_ring_.size(); ++c) {
            working_kv_ring_[slot_off + c] = out_h[c];
        }
    }

    int32_t top2_ids[2]{0, 1};
    float   top2_logits[2]{0.0f, -1.0f};
    float   top2_probs[2]{0.5f, 0.5f};
    float   ent = 0.0f;

    if (screen_head_ != nullptr && screen_head_->ready()) {
        (void)screen_head_->project_top_k(out_h, 2u, top2_ids, top2_logits, top2_probs, &ent, 1.0f);
    }

    cum_conf_io *= std::max(0.0f, std::min(1.0f, top2_probs[0]));

    pinned_out_->probs[step_idx]     = top2_probs[0];
    pinned_out_->entropies[step_idx] = ent;
    pinned_out_->cum_conf[step_idx]  = cum_conf_io;

    pinned_out_->runner_up_tokens[step_idx] = top2_ids[1];
    pinned_out_->runner_up_delta_lp[step_idx] =
        std::log(std::max(top2_probs[1], 1e-9f)) - std::log(std::max(top2_probs[0], 1e-9f));
    pinned_out_->runner_up_bilinear[step_idx] = std::tanh(top2_logits[1] * 0.1f);

    if (step_idx + 1u < 5u) {
        const float device_cum_th = kDeviceCutoffScale * cfg_.dcut_min_cum_conf;
        const bool keep_next = (cum_conf_io >= device_cum_th) && (ent <= cfg_.dcut_entropy_thresh);
        graph_state_->cond_handles[step_idx + 1u] = keep_next ? 1u : 0u;
        if (keep_next) {
            pinned_out_->cond_handles_mask |= (1u << (step_idx + 1u));
        } else {
            pinned_out_->cond_handles_mask &= ~(1u << (step_idx + 1u));
            pinned_out_->tokens[step_idx + 1u] = -2;
        }
    }

    std::atomic_thread_fence(std::memory_order_release);
    // Publish token ID last so SpinWait sees a fully initialized step slot
    pinned_out_->tokens[step_idx] = top2_ids[0];
    pinned_out_->device_steps_executed = step_idx + 1u;
}

bool Dmtp5ConditionalGraphDrafter::launch_conditional_graph(
    uint32_t     slot_id,
    int32_t      anchor_token,
    const float* h_target,
    uint32_t     max_steps
) {
    if (!cond_graph_ready_ || h_target == nullptr || slot_id >= cfg_.num_slots) return false;
    if (!bind_slot_store(slot_id, /*lazy=*/false)) return false;
    (void)flush_deferred_catchup(slot_id);

    const uint32_t steps_cap = std::clamp(max_steps, 1u, 5u);
    for (uint32_t j = 0u; j < 5u; ++j) {
        pinned_out_->tokens[j]             = -1;
        pinned_out_->probs[j]              = 0.0f;
        pinned_out_->entropies[j]          = 0.0f;
        pinned_out_->cum_conf[j]           = 0.0f;
        pinned_out_->runner_up_tokens[j]   = -1;
        pinned_out_->runner_up_delta_lp[j] = 0.0f;
        pinned_out_->runner_up_bilinear[j] = 0.0f;
        graph_state_->cond_handles[j]      = (j == 0u) ? 1u : 0u;
    }
    pinned_out_->device_steps_executed = 0u;
    pinned_out_->cond_handles_mask     = 1u;
    pinned_out_->done_flag             = 0u;
    std::atomic_thread_fence(std::memory_order_release);

    std::copy_n(h_target, cfg_.dim, working_h_cur_.begin());
    int32_t cur_tok  = anchor_token;
    float   cum_conf = 1.0f;

    // Single-launch Conditional Graph execution:
    //   step 0 -> IF cond[1] step 1 -> IF cond[2] step 2 -> IF cond[3] step 3 -> IF cond[4] step 4
    for (uint32_t step = 0u; step < steps_cap; ++step) {
        if (step > 0u && graph_state_->cond_handles[step] == 0u) {
            break;
        }
        run_device_conditional_step(
            step, working_h_cur_.data(), cur_tok, working_h_next_.data(), cum_conf
        );
        std::swap(working_h_cur_, working_h_next_);
        cur_tok = pinned_out_->tokens[step];
    }

    pinned_out_->done_flag = 1u;
    std::atomic_thread_fence(std::memory_order_release);
    ++graph_launches_;
    sync_working_arena_back_to_slot(slot_id);
    return true;
}

bool Dmtp5ConditionalGraphDrafter::SpinWait(uint32_t step_idx) const noexcept {
    if (step_idx >= 5u || !pinned_out_) return false;
    while (true) {
        const int32_t tok = pinned_out_->tokens[step_idx];
        if (tok >= 0) {
            std::atomic_thread_fence(std::memory_order_acquire);
            return true;
        }
        if (tok == -2) {
            std::atomic_thread_fence(std::memory_order_acquire);
            return false;
        }
        if (pinned_out_->done_flag != 0u && pinned_out_->tokens[step_idx] < 0) {
            std::atomic_thread_fence(std::memory_order_acquire);
            return false;
        }
        STRATA_NC_CPU_PAUSE();
    }
}

bool Dmtp5ConditionalGraphDrafter::harvest_host(DraftHarvestResult& out_result) const {
    out_result = DraftHarvestResult{};
    if (!pinned_out_) return false;

    for (uint32_t j = 0u; j < 5u; ++j) {
        if (j > 0u) {
            const float prev_cum = out_result.cum_conf[j - 1u];
            const float prev_ent = out_result.entropies[j - 1u];
            if (prev_cum < cfg_.host_th || prev_ent > cfg_.dcut_entropy_thresh) {
                break;
            }
        }
