// pack: nemochonk_spec_rollback.cuh - part 02 of the nemochonk_spec_graph split. GdpStateRingRollbackManager and target probs
// -----------------------------------------------------------------------------
GdpStateRingRollbackManager::GdpStateRingRollbackManager(
    uint32_t num_gdp_layers,
    uint32_t num_heads,
    uint32_t conv_channels
)
    : num_layers_(num_gdp_layers),
      num_heads_(num_heads),
      conv_channels_(conv_channels),
      s_anchor_(static_cast<size_t>(num_gdp_layers) * num_heads * kGdpValDim * kGdpKeyDim, 0.0f),
      conv_anchor_(static_cast<size_t>(num_gdp_layers) * conv_channels * 3u, 0.0f),
      ring_decay_(static_cast<size_t>(num_gdp_layers) * kMaxSpecTreeNodes * num_heads, 1.0f),
      ring_k_(static_cast<size_t>(num_gdp_layers) * kMaxSpecTreeNodes * num_heads * 3u * kGdpKeyDim, 0.0f),
      ring_delta_(static_cast<size_t>(num_gdp_layers) * kMaxSpecTreeNodes * num_heads * 3u * kGdpValDim, 0.0f),
      ring_qkv_tap_(static_cast<size_t>(num_gdp_layers) * kMaxSpecTreeNodes * conv_channels, 0.0f) {}

void GdpStateRingRollbackManager::reset() noexcept {
    std::fill(s_anchor_.begin(), s_anchor_.end(), 0.0f);
    std::fill(conv_anchor_.begin(), conv_anchor_.end(), 0.0f);
    std::fill(ring_decay_.begin(), ring_decay_.end(), 1.0f);
    std::fill(ring_k_.begin(), ring_k_.end(), 0.0f);
    std::fill(ring_delta_.begin(), ring_delta_.end(), 0.0f);
    std::fill(ring_qkv_tap_.begin(), ring_qkv_tap_.end(), 0.0f);
    ring_base_            = 0u;
    has_uncommitted_tree_ = false;
}

void GdpStateRingRollbackManager::verify_layer_tree_forward(
    uint32_t            layer_slot,
    const SpecTreePlan& plan,
    const float*        q_tree,
    const float*        k_tree,
    const float*        v_tree,
    const float*        beta_tree,
    const float*        decay_tree,
    const float*        qkv_pre_conv,
    float*              out_tree
) noexcept {
    if (layer_slot >= num_layers_ || plan.num_nodes == 0u) return;
    const uint32_t BS = plan.num_nodes;
    for (uint32_t u = 0u; u < BS; ++u) {
        const uint32_t slot_u = ring_slot(u);
        if (qkv_pre_conv != nullptr && conv_channels_ > 0u) {
            std::copy_n(
                qkv_pre_conv + static_cast<size_t>(u) * conv_channels_,
                conv_channels_,
                qkv_tap_ptr(layer_slot, slot_u)
            );
        }
    }

    for (uint32_t h = 0u; h < num_heads_; ++h) {
        const float* s_anc = s_anchor_ptr(layer_slot, h);

        for (uint32_t u = 0u; u < BS; ++u) {
            const uint32_t slot_u = ring_slot(u);
            const float    dec_u  = decay_tree[u * num_heads_ + h];
            *decay_ptr(layer_slot, slot_u, h) = dec_u;

            float*       k_dst = k_ptr(layer_slot, slot_u, h);
            float*       d_dst = delta_ptr(layer_slot, slot_u, h);
            const float* k_src = k_tree    + (static_cast<size_t>(u) * num_heads_ + h) * (3u * kGdpKeyDim);
            const float* v_src = v_tree    + (static_cast<size_t>(u) * num_heads_ + h) * (3u * kGdpValDim);
            const float* b_src = beta_tree + (static_cast<size_t>(u) * num_heads_ + h) * 3u;
            std::copy_n(k_src, 3u * kGdpKeyDim, k_dst);

            const uint32_t m = plan.nodes[u].depth;
            float gamma_anc[kMaxSpecTreeDepth + 1u]{};
            float running = 1.0f;
            gamma_anc[m + 1u] = 1.0f;
            for (int s = static_cast<int>(m); s >= 0; --s) {
                const uint8_t anc_node = plan.ancestors[u][static_cast<size_t>(s)];
                running *= (*decay_ptr(layer_slot, ring_slot(anc_node), h));
                gamma_anc[static_cast<size_t>(s)] = running;
            }

            for (uint32_t p = 0u; p < 3u; ++p) {
                const float* kp = k_dst + p * kGdpKeyDim;
                const float* vp = v_src + p * kGdpValDim;
                const float  bp = b_src[p];
                float pred[kGdpValDim];

                const float g0 = gamma_anc[0];
                for (uint32_t r = 0u; r < kGdpValDim; ++r) {
                    const float* sr = s_anc + r * kGdpKeyDim;
                    float dot_sk = 0.0f;
                    for (uint32_t c = 0u; c < kGdpKeyDim; ++c) {
                        dot_sk += sr[c] * kp[c];
                    }
                    pred[r] = g0 * dot_sk;
                }

                for (uint32_t r_idx = 0u; r_idx < m; ++r_idx) {
                    const uint32_t anc_slot = ring_slot(plan.ancestors[u][r_idx]);
                    const float    g_r      = gamma_anc[r_idx + 1u];
                    const float*   k_anc    = k_ptr(layer_slot, anc_slot, h);
                    const float*   d_anc    = delta_ptr(layer_slot, anc_slot, h);
                    for (uint32_t q = 0u; q < 3u; ++q) {
                        const float* k_aq = k_anc + q * kGdpKeyDim;
                        const float* d_aq = d_anc + q * kGdpValDim;
                        float kk = 0.0f;
                        for (uint32_t c = 0u; c < kGdpKeyDim; ++c) {
                            kk += k_aq[c] * kp[c];
                        }
                        const float coeff = g_r * kk;
                        for (uint32_t rv = 0u; rv < kGdpValDim; ++rv) {
                            pred[rv] += coeff * d_aq[rv];
                        }
                    }
                }

                for (uint32_t q = 0u; q < p; ++q) {
                    const float* k_uq = k_dst + q * kGdpKeyDim;
                    const float* d_uq = d_dst + q * kGdpValDim;
                    float kk = 0.0f;
                    for (uint32_t c = 0u; c < kGdpKeyDim; ++c) {
                        kk += k_uq[c] * kp[c];
                    }
                    for (uint32_t rv = 0u; rv < kGdpValDim; ++rv) {
                        pred[rv] += kk * d_uq[rv];
                    }
                }

                float* dp_out = d_dst + p * kGdpValDim;
                for (uint32_t rv = 0u; rv < kGdpValDim; ++rv) {
                    dp_out[rv] = (vp[rv] - pred[rv]) * bp;
                }
            }

            const float* qu = q_tree   + (static_cast<size_t>(u) * num_heads_ + h) * kGdpKeyDim;
            float*       ou = out_tree + (static_cast<size_t>(u) * num_heads_ + h) * kGdpValDim;
            const float  g0 = gamma_anc[0];
            for (uint32_t rv = 0u; rv < kGdpValDim; ++rv) {
                const float* sr = s_anc + rv * kGdpKeyDim;
                float dot_sq = 0.0f;
                for (uint32_t c = 0u; c < kGdpKeyDim; ++c) {
                    dot_sq += sr[c] * qu[c];
                }
                ou[rv] = g0 * dot_sq;
            }
            for (uint32_t r_idx = 0u; r_idx <= m; ++r_idx) {
                const uint32_t anc_slot = ring_slot(plan.ancestors[u][r_idx]);
                const float    g_r      = gamma_anc[r_idx + 1u];
                const float*   k_anc    = k_ptr(layer_slot, anc_slot, h);
                const float*   d_anc    = delta_ptr(layer_slot, anc_slot, h);
                for (uint32_t q = 0u; q < 3u; ++q) {
                    const float* k_aq = k_anc + q * kGdpKeyDim;
                    const float* d_aq = d_anc + q * kGdpValDim;
                    float kq = 0.0f;
                    for (uint32_t c = 0u; c < kGdpKeyDim; ++c) {
                        kq += k_aq[c] * qu[c];
                    }
                    const float coeff = g_r * kq;
                    for (uint32_t rv = 0u; rv < kGdpValDim; ++rv) {
                        ou[rv] += coeff * d_aq[rv];
                    }
                }
            }
        }
    }
    has_uncommitted_tree_ = true;
}

void GdpStateRingRollbackManager::commit_accepted_path(
    const uint8_t* nodes,
    size_t         count
) noexcept {
    if (nodes == nullptr || count == 0u) {
        rollback_to_anchor();
        return;
    }
    const size_t K_acc = std::min<size_t>(count, kMaxSpecTreeDepth);

    for (uint32_t l = 0u; l < num_layers_; ++l) {
        for (uint32_t h = 0u; h < num_heads_; ++h) {
            float gamma_post[kMaxSpecTreeDepth + 1u]{};
            float running = 1.0f;
            gamma_post[K_acc] = 1.0f;
            for (int idx = static_cast<int>(K_acc) - 1; idx >= 0; --idx) {
                const uint32_t sl = ring_slot(nodes[static_cast<size_t>(idx)]);
                running *= (*decay_ptr(l, sl, h));
                gamma_post[static_cast<size_t>(idx)] = running;
            }

            float* s_anc = s_anchor_ptr(l, h);
            const float g0 = gamma_post[0];
            for (uint32_t i = 0u; i < kGdpValDim * kGdpKeyDim; ++i) {
                s_anc[i] *= g0;
            }

            for (size_t idx = 0u; idx < K_acc; ++idx) {
                const uint32_t sl  = ring_slot(nodes[idx]);
                const float    g_r = gamma_post[idx + 1u];
                const float*   ka  = k_ptr(l, sl, h);
                const float*   da  = delta_ptr(l, sl, h);
                for (uint32_t q = 0u; q < 3u; ++q) {
                    const float* kq = ka + q * kGdpKeyDim;
                    const float* dq = da + q * kGdpValDim;
                    for (uint32_t rv = 0u; rv < kGdpValDim; ++rv) {
                        const float scaled_d = g_r * dq[rv];
                        float* sr = s_anc + rv * kGdpKeyDim;
                        for (uint32_t c = 0u; c < kGdpKeyDim; ++c) {
                            sr[c] += scaled_d * kq[c];
                        }
                    }
                }
            }
        }

        if (conv_channels_ > 0u) {
            float* conv = conv_anchor_.data() + static_cast<size_t>(l) * conv_channels_ * 3u;
            for (size_t idx = 0u; idx < K_acc; ++idx) {
                const float* tap = qkv_tap_ptr(l, ring_slot(nodes[idx]));
                for (uint32_t ch = 0u; ch < conv_channels_; ++ch) {
                    float* c3 = conv + static_cast<size_t>(ch) * 3u;
                    c3[0] = c3[1];
                    c3[1] = c3[2];
                    c3[2] = tap[ch];
                }
            }
        }
    }

    ring_base_ = (ring_base_ + static_cast<uint32_t>(K_acc)) % kMaxSpecTreeNodes;
    has_uncommitted_tree_ = false;
}

void GdpStateRingRollbackManager::commit_accepted_path(
    const std::vector<uint32_t>& accepted_nodes
) noexcept {
    uint8_t buf[kMaxSpecTreeDepth]{};
    const size_t n = std::min<size_t>(accepted_nodes.size(), kMaxSpecTreeDepth);
    for (size_t i = 0u; i < n; ++i) {
        buf[i] = static_cast<uint8_t>(accepted_nodes[i]);
    }
    commit_accepted_path(buf, n);
}

void GdpStateRingRollbackManager::commit_from_verify_packet(
    const OnGpuVerifyPacket& pkt
) noexcept {
    const size_t path_len = std::min<size_t>(static_cast<size_t>(pkt.accepted_len) + 1u, kMaxSpecTreeDepth);
    commit_accepted_path(pkt.accepted_tree_nodes, path_len);
}

// -----------------------------------------------------------------------------
// 4. `OnGpuSpecVerifier` (`Philox4x32_10` + 64 B `OnGpuVerifyPacket`)
// -----------------------------------------------------------------------------
namespace {

void compute_target_probs(
    const float*             logits_row,
    size_t                   vocab_size,
    const OnGpuVerifyConfig& cfg,
    std::vector<float>&      out_probs
) {
    out_probs.assign(vocab_size, 0.0f);
    float max_l = -std::numeric_limits<float>::infinity();
    for (size_t v = 0u; v < vocab_size; ++v) {
        if (std::isfinite(logits_row[v])) {
            max_l = std::max(max_l, logits_row[v]);
        }
    }
    if (!std::isfinite(max_l)) {
        out_probs[0] = 1.0f;
        return;
    }

    const float cut_logit = (cfg.min_p > 0.0f && cfg.min_p < 1.0f)
        ? (max_l + cfg.temperature * std::log(cfg.min_p))
        : ((cfg.min_p >= 1.0f) ? (max_l - 1e-6f) : -std::numeric_limits<float>::infinity());

    std::vector<size_t> active;
    active.reserve(256u);
    const float inv_t = 1.0f / std::max(cfg.temperature, 1e-6f);
    for (size_t v = 0u; v < vocab_size; ++v) {
        const float lv = logits_row[v];
        if (std::isfinite(lv) && lv >= cut_logit) {
            active.push_back(v);
        }
    }
    if (active.empty()) {
        for (size_t v = 0u; v < vocab_size; ++v) {
            if (logits_row[v] == max_l) {
                out_probs[v] = 1.0f;
                return;
            }
        }
        out_probs[0] = 1.0f;
        return;
    }

    if ((cfg.top_k > 0u && active.size() > cfg.top_k) || (cfg.top_p > 0.0f && cfg.top_p < 1.0f)) {
        std::sort(active.begin(), active.end(), [&](size_t a, size_t b) {
            if (logits_row[a] != logits_row[b]) return logits_row[a] > logits_row[b];
            return a < b;
        });
        if (cfg.top_k > 0u && active.size() > cfg.top_k) {
            active.resize(cfg.top_k);
        }
    }

    double sum_p = 0.0;
    for (size_t v : active) {
        const float p = std::exp((logits_row[v] - max_l) * inv_t);
        out_probs[v] = p;
        sum_p += static_cast<double>(p);
    }

    if (cfg.top_p > 0.0f && cfg.top_p < 1.0f && sum_p > 0.0) {
        double cum = 0.0;
        size_t keep = active.size();
        for (size_t i = 0u; i < active.size(); ++i) {
            cum += static_cast<double>(out_probs[active[i]]) / sum_p;
            if (cum >= static_cast<double>(cfg.top_p)) {
                keep = i + 1u;
                break;
            }
        }
        for (size_t i = keep; i < active.size(); ++i) {
            out_probs[active[i]] = 0.0f;
        }
        active.resize(keep);
        sum_p = 0.0;
        for (size_t v : active) sum_p += static_cast<double>(out_probs[v]);
    }

    if (sum_p > 0.0) {
        const float inv_sum = static_cast<float>(1.0 / sum_p);
        for (size_t v : active) {
            out_probs[v] *= inv_sum;
        }
    } else {
        out_probs[active[0]] = 1.0f;
    }
}

int32_t sample_categorical(const std::vector<float>& probs, float u) noexcept {
    double acc = 0.0;
    int32_t last_nonzero = 0;
    for (size_t v = 0u; v < probs.size(); ++v) {
        if (probs[v] > 0.0f) {
            last_nonzero = static_cast<int32_t>(v);
            acc += static_cast<double>(probs[v]);
            if (static_cast<double>(u) < acc) {
                return static_cast<int32_t>(v);
            }
        }
    }
    return last_nonzero;
}

} // namespace

OnGpuVerifyPacket OnGpuSpecVerifier::verify_tree(
    const SpecTreePlan&                                     plan,
    const float*                                            target_logits,
    size_t                                                  vocab_size,
    const std::array<DraftNodeProposal, kMaxSpecTreeNodes>* draft_dists,
    const OnGpuVerifyConfig&                                cfg
) const {
    OnGpuVerifyPacket pkt{};
    std::fill_n(pkt.accepted_tokens, 6u, -1);
    std::fill_n(pkt.accepted_tree_nodes, 8u, uint8_t{0});
    pkt.bonus_token = -1;

    if (plan.num_nodes == 0u || target_logits == nullptr || vocab_size == 0u) {
        return pkt;
    }

    const bool stochastic = (cfg.temperature > 0.0f);
    if (stochastic) pkt.flags |= kVerifyFlagStochastic;

    uint32_t cur = 0u;
    pkt.accepted_tree_nodes[0] = 0u;

    std::vector<float> p_target;
    std::vector<float> p_res;

    while (true) {
        const float* logits_row = target_logits + static_cast<size_t>(cur) * vocab_size;

        std::vector<uint32_t> children;
        for (uint32_t u = cur + 1u; u < plan.num_nodes; ++u) {
            if (plan.nodes[u].parent_idx == static_cast<int32_t>(cur)) {
                children.push_back(u);
            }
        }

        if (!stochastic) {
            int32_t best_tok = 0;
            float   best_val = -std::numeric_limits<float>::infinity();
            for (size_t v = 0u; v < vocab_size; ++v) {
                if (std::isfinite(logits_row[v]) && logits_row[v] > best_val) {
                    best_val = logits_row[v];
                    best_tok = static_cast<int32_t>(v);
                }
            }

            if (pkt.accepted_len < 5u && !children.empty()) {
                bool matched = false;
                for (uint32_t c : children) {
                    if (plan.nodes[c].token_id == best_tok) {
                        pkt.accepted_tokens[pkt.accepted_len] = best_tok;
                        pkt.accepted_tree_nodes[pkt.accepted_len + 1u] = static_cast<uint8_t>(c);
                        pkt.accepted_conf_sum += plan.nodes[c].cumulative_conf;
                        ++pkt.accepted_len;
                        if (!plan.nodes[c].is_primary_chain) {
                            pkt.flags |= kVerifyFlagTreeForkPicked;
                        }
                        cur = c;
                        matched = true;
                        break;
                    }
                }
                if (matched) continue;
            }

            pkt.bonus_token = best_tok;
            break;
        }

        // Lossless SpecInfer verification (`temperature > 0, min_p = 0.005`)
        compute_target_probs(logits_row, vocab_size, cfg, p_target);
        p_res = p_target;

        bool accepted_child = false;
        if (pkt.accepted_len < 5u && !children.empty()) {
            for (size_t idx = 0u; idx < children.size(); ++idx) {
                const uint32_t c   = children[idx];
                const int32_t  t_c = plan.nodes[c].token_id;
                const bool     has_q = (draft_dists != nullptr && (*draft_dists)[c].num_entries > 0u);

                float q_tc = 0.0f;
                if (has_q) {
                    const auto& qd = (*draft_dists)[c];
                    for (uint32_t j = 0u; j < qd.num_entries; ++j) {
                        if (qd.token_ids[j] == t_c) {
                            q_tc = qd.probs[j];
                            break;
                        }
                    }
                } else {
                    q_tc = 1.0f;
                }

                const float p_tc = (t_c >= 0 && static_cast<size_t>(t_c) < vocab_size)
                    ? p_res[static_cast<size_t>(t_c)]
                    : 0.0f;
                const float u = Philox4x32_10::uniform_f32(
                    cfg.seed, cfg.counter, static_cast<uint32_t>(cur * 16u + idx * 4u)
                );

                if (q_tc > 0.0f && u * q_tc < p_tc) {
                    pkt.accepted_tokens[pkt.accepted_len] = t_c;
                    pkt.accepted_tree_nodes[pkt.accepted_len + 1u] = static_cast<uint8_t>(c);
                    pkt.accepted_conf_sum += plan.nodes[c].cumulative_conf;
                    ++pkt.accepted_len;
                    if (!plan.nodes[c].is_primary_chain) {
                        pkt.flags |= kVerifyFlagTreeForkPicked;
                    }
                    cur = c;
                    accepted_child = true;
                    break;
                }

                // Subtract rejected draft distribution q_c from residual p_res
                if (has_q) {
                    const auto& qd = (*draft_dists)[c];
                    for (uint32_t j = 0u; j < qd.num_entries; ++j) {
                        const int32_t tid = qd.token_ids[j];
                        if (tid >= 0 && static_cast<size_t>(tid) < vocab_size) {
                            p_res[static_cast<size_t>(tid)] =
                                std::max(0.0f, p_res[static_cast<size_t>(tid)] - qd.probs[j]);
                        }
                    }
                } else if (t_c >= 0 && static_cast<size_t>(t_c) < vocab_size) {
                    p_res[static_cast<size_t>(t_c)] = 0.0f;
                }

                double rem_sum = 0.0;
                for (float pv : p_res) rem_sum += static_cast<double>(pv);
                if (rem_sum > 1e-12) {
                    const float inv_rem = static_cast<float>(1.0 / rem_sum);
                    for (float& pv : p_res) pv *= inv_rem;
                } else {
                    p_res = p_target;
                }
            }
        }

        if (accepted_child) continue;

        const float u_bonus = Philox4x32_10::uniform_f32(
            cfg.seed, cfg.counter, static_cast<uint32_t>(cur * 16u + 15u)
        );
        pkt.bonus_token = sample_categorical(p_res, u_bonus);
        break;
    }

    if (pkt.accepted_len == 5u) {
        pkt.flags |= kVerifyFlagAllAccepted;
    }
    return pkt;
}

// -----------------------------------------------------------------------------
// 5. `AdaptiveBatchDraftPolicy` & `Dmtp5ConditionalGraphDrafter`
