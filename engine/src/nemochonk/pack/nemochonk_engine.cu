// pack: nemochonk_engine.cu
#include "nemochonk_engine_part01.cuh"
#include "nemochonk_engine_part02.cuh"
#include "nemochonk_engine_part03.cuh"
        sl.prompt_cursor += len;
        ++sl.prefill_chunks_run;

        rep.ran_long_prefill_chunk = true;
        rep.active_rows = len;
        rep.stepped_slots.push_back(s);

        if (is_last_chunk) {
            const uint32_t V = weights_->config.vocab_size;
            const int32_t tok = argmax_fp32(last_logits.data(), V);
            if (sl.max_new_tokens > 0u) {
                sl.generated_tokens.push_back(tok);
                rep.emitted_tokens.push_back(tok);
            }
            if (sl.max_new_tokens == 0u ||
                sl.generated_tokens.size() >= sl.max_new_tokens ||
                tok == sl.eos_token) {
                sl.finished = true;
                sl.ready_for_decode = false;
            } else {
                sl.next_decode_token = tok;
                sl.ready_for_decode  = true;
            }
        }
    }

    if (out_report) *out_report = std::move(rep);
    return true;
}

bool NemoChonkBatchEngine::run_until_all_finished(uint32_t max_steps, std::string* err) {
    for (uint32_t step = 0u; step < max_steps; ++step) {
        if (!has_unfinished_slots()) return true;
        if (!step_continuous_batch(nullptr, err)) return false;
    }
    if (has_unfinished_slots()) {
        if (err) *err = "Exceeded max_steps before all batch slots finished";
        return false;
    }
    return true;
}

uint64_t NemoChonkBatchEngine::graph_launch_count() const noexcept {
    uint64_t tot = 0u;
    for (const auto& b : bucket_graphs_) tot += b.exec.stats().graph_launches;
    return tot;
}

uint64_t NemoChonkBatchEngine::executed_graph_nodes() const noexcept {
    uint64_t tot = 0u;
    for (const auto& b : bucket_graphs_) tot += b.exec.stats().executed_nodes;
    return tot;
}

uint64_t NemoChonkBatchEngine::skipped_conditional_nodes() const noexcept {
    uint64_t tot = 0u;
    for (const auto& b : bucket_graphs_) tot += b.exec.stats().skipped_conditional_nodes;
    return tot;
}

// -----------------------------------------------------------------------------
// 3. Independent Pure-FP32 Sequential Naive Reference Oracle
// -----------------------------------------------------------------------------
bool NemoChonkBatchEngine::forward_naive_fp32_oracle(
    const int32_t*      tokens,
    uint32_t            num_tokens,
    std::vector<float>* out_last_logits,
    std::vector<float>* out_last_hidden,
    std::string*        err
) const {
    if (weights_ == nullptr || !weights_->validate(err)) return false;
    if (num_tokens == 0u) return true;

    const ModelConfig& cfg = weights_->config;
    const uint8_t* e8p = weights_->e8p_tables.empty() ? builtin_fallback_e8p_table().data() : weights_->e8p_tables.data();
    const uint32_t dim = cfg.dim;

    // Independent sequential state per layer
    std::vector<std::vector<float>> gdp_S(cfg.n_gdp_layers, std::vector<float>(static_cast<size_t>(cfg.gdp_heads) * cfg.gdp_dv * cfg.gdp_dk, 0.0f));
    std::vector<std::vector<float>> gdp_conv(cfg.n_gdp_layers, std::vector<float>(static_cast<size_t>(cfg.gdp_conv_channels()) * 3u, 0.0f));
    DsaSlotState dsa_oracle;
    dsa_oracle.init(cfg, opts_.kv_format, 0u);

    auto matvec_deq = [&](const QuantizedMatrix& W, const float* x) -> std::vector<float> {
        std::vector<float> out(W.rows, 0.0f);
        std::vector<float> row_f32(W.cols, 0.0f);
        for (uint32_t r = 0u; r < W.rows; ++r) {
            builtin_dequantize_matrix_row(W, r, row_f32.data(), e8p);
            float acc = 0.0f;
            for (uint32_t c = 0u; c < W.cols; ++c) acc += row_f32[c] * x[c];
            out[r] = acc;
        }
        return out;
    };

    std::vector<float> h_last(dim, 0.0f);
    std::vector<float> emb_row(dim, 0.0f);

    for (uint32_t t = 0u; t < num_tokens; ++t) {
        const uint32_t tid = static_cast<uint32_t>(std::clamp<int32_t>(
            tokens[t], 0, static_cast<int32_t>(cfg.vocab_size - 1u)
        ));
        builtin_dequantize_matrix_row(weights_->tok_embeddings, tid, emb_row.data(), e8p);

        std::vector<float> streams_cur(3u * dim, 0.0f);
        for (uint32_t s = 0u; s < 3u; ++s) {
            std::copy_n(emb_row.data(), dim, streams_cur.data() + static_cast<size_t>(s) * dim);
        }

        for (size_t blk_i = 0u; blk_i < cfg.blocks.size(); ++blk_i) {
            const MegatronBlockDesc& blk = cfg.blocks[blk_i];
            const auto& conn = weights_->block_conns[blk_i];
            const std::vector<float> streams_pre = streams_cur;
            std::vector<float> streams_mid = streams_cur;

            if (blk.mixer != MixerKind::None) {
                std::vector<float> mixed(dim, 0.0f);
                for (uint32_t i = 0u; i < dim; ++i) {
                    mixed[i] = conn.attn_conn.alpha[0] * streams_cur[i]
                             + conn.attn_conn.alpha[1] * streams_cur[dim + i]
                             + conn.attn_conn.alpha[2] * streams_cur[2u * dim + i];
                }
                std::vector<float> x_mix(dim, 0.0f);
                rmsnorm_row(mixed.data(), conn.attn_norm.data(), x_mix.data(), dim, cfg.rms_eps);
                std::vector<float> u_mix(dim, 0.0f);

                if (blk.mixer == MixerKind::GdpP3) {
                    const uint32_t gs = static_cast<uint32_t>(blk.mixer_slot);
                    const auto& gp = weights_->gdp_layers[gs];
                    std::vector<float> proj = matvec_deq(gp.w_in, x_mix.data());

                    const uint32_t conv_ch = cfg.gdp_conv_channels();
                    const uint32_t q_dim   = cfg.gdp_q_dim();
                    const uint32_t k_dim   = cfg.gdp_k_dim();
                    const uint32_t v_dim   = cfg.gdp_v_dim();
                    const uint32_t H       = cfg.gdp_heads;
                    const uint32_t Dk      = cfg.gdp_dk;
                    const uint32_t Dv      = cfg.gdp_dv;
                    const uint32_t P       = cfg.gdp_householder_p;

                    std::vector<float> q_raw(q_dim, 0.0f), k_raw(k_dim, 0.0f), v_conv(v_dim, 0.0f);
                    std::array<float, 4> w_tap{0.0f, 0.0f, 0.0f, 1.0f};
                    for (uint32_t c = 0u; c < conv_ch; ++c) {
                        if (!gp.w_conv.empty()) builtin_dequantize_matrix_row(gp.w_conv, c, w_tap.data(), e8p);
                        float* hist = gdp_conv[gs].data() + static_cast<size_t>(c) * 3u;
                        const float acc = w_tap[0] * hist[0] + w_tap[1] * hist[1] + w_tap[2] * hist[2] + w_tap[3] * proj[c];
                        hist[0] = hist[1]; hist[1] = hist[2]; hist[2] = proj[c];
                        const float y = silu_f32(acc);
                        if (c < q_dim) q_raw[c] = y;
                        else if (c < q_dim + k_dim) k_raw[c - q_dim] = y;
                        else v_conv[c - q_dim - k_dim] = y;
                    }

                    std::vector<float> o_heads(H * Dv, 0.0f);
                    for (uint32_t h = 0u; h < H; ++h) {
                        std::vector<float> qh(Dk, 0.0f);
                        float qsq = 0.0f;
                        for (uint32_t i = 0u; i < Dk; ++i) qsq += q_raw[h * Dk + i] * q_raw[h * Dk + i];
                        const float qinv = (1.0f / std::sqrt(static_cast<float>(Dk))) / std::sqrt(qsq + 1e-6f);
                        for (uint32_t i = 0u; i < Dk; ++i) qh[i] = q_raw[h * Dk + i] * qinv;

                        const float a_raw = proj[conv_ch + H * Dv + h];
                        const float dec = std::exp(-std::exp(gp.A_log[h]) * softplus_f32(a_raw + gp.dt_bias[h]));
                        float* S = gdp_S[gs].data() + static_cast<size_t>(h) * Dv * Dk;
                        for (uint32_t idx = 0u; idx < Dv * Dk; ++idx) S[idx] *= dec;

                        for (uint32_t p = 0u; p < P; ++p) {
                            std::vector<float> kp(Dk, 0.0f);
                            const float* kr = k_raw.data() + (h * P + p) * Dk;
                            float ksq = 0.0f;
                            for (uint32_t i = 0u; i < Dk; ++i) ksq += kr[i] * kr[i];
                            const float kinv = 1.0f / std::sqrt(ksq + 1e-6f);
                            for (uint32_t i = 0u; i < Dk; ++i) kp[i] = kr[i] * kinv;

                            const float* vp = v_conv.data() + (h * P + p) * Dv;
                            const float bp = sigmoid_f32(proj[conv_ch + H * Dv + H + h * P + p]);
                            for (uint32_t rv = 0u; rv < Dv; ++rv) {
                                float* sr = S + static_cast<size_t>(rv) * Dk;
                                float pred = 0.0f;
                                for (uint32_t c = 0u; c < Dk; ++c) pred += sr[c] * kp[c];
                                const float dlt = (vp[rv] - pred) * bp;
                                for (uint32_t c = 0u; c < Dk; ++c) sr[c] += dlt * kp[c];
                            }
                        }
                        for (uint32_t rv = 0u; rv < Dv; ++rv) {
                            const float* sr = S + static_cast<size_t>(rv) * Dk;
                            float acc = 0.0f;
                            for (uint32_t c = 0u; c < Dk; ++c) acc += sr[c] * qh[c];
                            o_heads[h * Dv + rv] = acc;
                        }
                    }

                    std::vector<float> u_gated(H * Dv, 0.0f);
                    const float* zm = proj.data() + conv_ch;
                    for (uint32_t h = 0u; h < H; ++h) {
                        std::vector<float> tmp(Dv, 0.0f);
                        float msq = 0.0f;
                        for (uint32_t i = 0u; i < Dv; ++i) {
                            tmp[i] = o_heads[h * Dv + i] * silu_f32(zm[h * Dv + i]);
                            msq += tmp[i] * tmp[i];
                        }
                        const float inv_r = 1.0f / std::sqrt(msq / static_cast<float>(Dv) + cfg.rms_eps);
                        for (uint32_t i = 0u; i < Dv; ++i) {
                            u_gated[h * Dv + i] = tmp[i] * inv_r * gp.o_norm[h * Dv + i];
                        }
                    }
                    u_mix = matvec_deq(gp.wo, u_gated.data());
                } else {
                    const uint32_t ds = static_cast<uint32_t>(blk.mixer_slot);
                    const auto& dp = weights_->dsa_layers[ds];
                    std::vector<float> q_v = matvec_deq(dp.wq, x_mix.data());
                    std::vector<float> k_v = matvec_deq(dp.wk, x_mix.data());
                    std::vector<float> v_v = matvec_deq(dp.wv, x_mix.data());
                    std::vector<float> ik_raw = matvec_deq(dp.idx_wk, x_mix.data());
                    std::vector<float> ik_v(cfg.dsa_idx_dim, 0.0f);
                    layernorm_row(
                        ik_raw.data(),
                        dp.idx_k_norm_w.empty() ? nullptr : dp.idx_k_norm_w.data(),
                        dp.idx_k_norm_b.empty() ? nullptr : dp.idx_k_norm_b.data(),
                        ik_v.data(), cfg.dsa_idx_dim, 1e-6f
                    );
                    DsaKvCache& kv = dsa_oracle.layers[ds];
                    dsa_append_kv_token(kv, k_v.data(), v_v.data(), ik_v.data());

                    // Select top-K or all keys if kv.len <= dsa_topk
                    std::vector<int32_t> sel_keys;
                    if (kv.len <= cfg.dsa_topk) {
                        sel_keys.resize(kv.len);
                        for (uint32_t s = 0u; s < kv.len; ++s) sel_keys[s] = static_cast<int32_t>(s);
                    } else {
                        std::vector<float> xn(dim, 0.0f);
                        layernorm_row(
                            x_mix.data(),
                            dp.idx_q_norm_w.empty() ? nullptr : dp.idx_q_norm_w.data(),
                            dp.idx_q_norm_b.empty() ? nullptr : dp.idx_q_norm_b.data(),
                            xn.data(), dim, 1e-6f
                        );
                        std::vector<float> q_idx = matvec_deq(dp.idx_wq_b, xn.data());
                        std::vector<float> w_idx = matvec_deq(dp.idx_w_proj, x_mix.data());
                        const float ws = 1.0f / std::sqrt(static_cast<float>(cfg.dsa_idx_heads * cfg.dsa_idx_dim));
                        for (float& wv : w_idx) wv *= ws;
                        struct Sc { float sc; uint32_t pos; };
                        std::vector<Sc> all_sc(kv.len);
                        for (uint32_t s = 0u; s < kv.len; ++s) {
                            const auto& pg = kv.pages[s / kDsaKvPageTokens];
                            const uint8_t* iks = pg.ik_fp8.data() + (s % kDsaKvPageTokens) * cfg.dsa_idx_dim;
                            float sum = 0.0f;
                            for (uint32_t h = 0u; h < cfg.dsa_idx_heads; ++h) {
                                float dt = 0.0f;
                                for (uint32_t d = 0u; d < cfg.dsa_idx_dim; ++d) {
                                    dt += q_idx[h * cfg.dsa_idx_dim + d] * fp8_e4m3_to_fp32(iks[d]);
                                }
                                sum += w_idx[h] * std::max(0.0f, dt);
                            }
                            all_sc[s] = Sc{sum, s};
                        }
                        std::partial_sort(all_sc.begin(), all_sc.begin() + cfg.dsa_topk, all_sc.end(), [](const Sc& a, const Sc& b) {
                            return (a.sc != b.sc) ? (a.sc > b.sc) : (a.pos < b.pos);
                        });
                        sel_keys.resize(cfg.dsa_topk);
                        for (uint32_t i = 0u; i < cfg.dsa_topk; ++i) sel_keys[i] = static_cast<int32_t>(all_sc[i].pos);
                        std::sort(sel_keys.begin(), sel_keys.end());
                    }

                    // Naive full softmax over selected keys via `mqa_latent512_chunk64_attend` semantics
                    DsaKvCache* c_ptr = &kv;
                    uint32_t kv_l = kv.len;
                    uint32_t tk_c = static_cast<uint32_t>(sel_keys.size());
                    std::vector<float> a_out(cfg.dsa_q_heads * cfg.dsa_head_dim, 0.0f);
                    gpu::Stream tmp_stream;
                    mqa_latent512_chunk64_attend(
                        tmp_stream, cfg, dp, q_v.data(), &c_ptr, &kv_l,
                        sel_keys.data(), &tk_c, a_out.data(), 1u
                    );
                    u_mix = matvec_deq(dp.wo, a_out.data());
                }

                for (uint32_t s = 0u; s < 3u; ++s) {
                    for (uint32_t i = 0u; i < dim; ++i) {
                        streams_mid[s * dim + i] = conn.attn_conn.gamma[s] * streams_cur[s * dim + i]
                                                 + conn.attn_conn.w[s] * u_mix[i];
                    }
                }
            }

            if (blk.ffn == FfnKind::DenseRelu2) {
                const uint32_t fs = static_cast<uint32_t>(blk.ffn_slot);
                const auto& dn = weights_->dense_layers[fs];
                std::vector<float> mixed(dim, 0.0f);
                for (uint32_t i = 0u; i < dim; ++i) {
                    mixed[i] = conn.ffn_conn.alpha[0] * streams_mid[i]
                             + conn.ffn_conn.alpha[1] * streams_mid[dim + i]
                             + conn.ffn_conn.alpha[2] * streams_mid[2u * dim + i];
                }
                std::vector<float> x_ffn(dim, 0.0f);
                rmsnorm_row(mixed.data(), conn.ffn_norm.data(), x_ffn.data(), dim, cfg.rms_eps);
                std::vector<float> h_dn = matvec_deq(dn.w1, x_ffn.data());
                for (float& hv : h_dn) hv = clamped_relu2(hv, cfg.clamp_scale);
                std::vector<float> u_ffn = matvec_deq(dn.w2, h_dn.data());
                for (uint32_t s = 0u; s < 3u; ++s) {
                    for (uint32_t i = 0u; i < dim; ++i) {
                        streams_cur[s * dim + i] = conn.ffn_conn.gamma[s] * streams_mid[s * dim + i]
                                                 + conn.ffn_conn.w[s] * u_ffn[i];
                    }
                }
            } else if (blk.ffn == FfnKind::ShortcutMoE) {
                const uint32_t ms = static_cast<uint32_t>(blk.ffn_slot);
                const auto& moe = weights_->moe_layers[ms];

                std::vector<float> mix_pre(dim, 0.0f), mix_mid(dim, 0.0f);
                for (uint32_t i = 0u; i < dim; ++i) {
                    mix_pre[i] = moe.sc_alpha[0] * streams_pre[i]
                               + moe.sc_alpha[1] * streams_pre[dim + i]
                               + moe.sc_alpha[2] * streams_pre[2u * dim + i];
                    mix_mid[i] = conn.ffn_conn.alpha[0] * streams_mid[i]
                               + conn.ffn_conn.alpha[1] * streams_mid[dim + i]
                               + conn.ffn_conn.alpha[2] * streams_mid[2u * dim + i];
                }
                std::vector<float> x_sc(dim, 0.0f), x_sh(dim, 0.0f);
                rmsnorm_row(mix_pre.data(), moe.sc_pre_norm.data(), x_sc.data(), dim, cfg.rms_eps);
                rmsnorm_row(mix_mid.data(), conn.ffn_norm.data(), x_sh.data(), dim, cfg.rms_eps);

                // Route
                std::vector<float> r_logits = matvec_deq(moe.gate, x_sc.data());
                std::vector<float> r_prob(cfg.n_experts, 0.0f);
                std::vector<uint32_t> order(cfg.n_experts);
                for (uint32_t e = 0u; e < cfg.n_experts; ++e) {
                    r_prob[e] = sigmoid_f32(r_logits[e]);
                    order[e]  = e;
                }
                const uint32_t tk = std::min(cfg.experts_top_k, cfg.n_experts);
                std::partial_sort(order.begin(), order.begin() + tk, order.end(), [&](uint32_t a, uint32_t b) {
                    const float sa = r_prob[a] + moe.router_biases[a];
                    const float sb = r_prob[b] + moe.router_biases[b];
                    return (sa != sb) ? (sa > sb) : (a < b);
                });
                float p_sum = 0.0f;
                for (uint32_t r = 0u; r < tk; ++r) p_sum += r_prob[order[r]];
                const float g_sc = cfg.routed_scale / (p_sum + 1e-20f);

                std::vector<float> z_in = matvec_deq(moe.down_proj, x_sc.data());
                std::vector<float> z_routed(cfg.latent_dim, 0.0f);
                for (uint32_t r = 0u; r < tk; ++r) {
                    const uint32_t e = order[r];
                    const float gw = r_prob[e] * g_sc;
                    std::vector<float> h_e = matvec_deq(moe.expert_w1[e], z_in.data());
                    for (float& hv : h_e) hv = clamped_relu2(hv, cfg.clamp_scale);
                    if (moe.expert_entries[e].w2_fwht128()) fwht128_blocks_inplace(h_e.data(), cfg.expert_hidden_dim);
                    std::vector<float> o_e = matvec_deq(moe.expert_w2[e], h_e.data());
                    for (uint32_t d = 0u; d < cfg.latent_dim; ++d) z_routed[d] += gw * o_e[d];
                }

                std::vector<float> z_norm(cfg.latent_dim, 0.0f);
                rmsnorm_row(z_routed.data(), nullptr, z_norm.data(), cfg.latent_dim, cfg.rms_eps);
                std::vector<float> u_routed = matvec_deq(moe.up_proj, z_norm.data());

                std::vector<float> h_sh = matvec_deq(moe.shared_w1, x_sh.data());
                for (float& hv : h_sh) hv = clamped_relu2(hv, cfg.clamp_scale);
                std::vector<float> u_shared = matvec_deq(moe.shared_w2, h_sh.data());

                for (uint32_t s = 0u; s < 3u; ++s) {
                    for (uint32_t i = 0u; i < dim; ++i) {
                        streams_cur[s * dim + i] = conn.ffn_conn.gamma[s] * streams_mid[s * dim + i]
                                                 + conn.ffn_conn.w[s] * (u_routed[i] + u_shared[i]);
                    }
                }
            } else {
                streams_cur = streams_mid;
            }
        }

        std::vector<float> final_mix(dim, 0.0f);
        for (uint32_t i = 0u; i < dim; ++i) {
            final_mix[i] = weights_->final_readout.alpha[0] * streams_cur[i]
                         + weights_->final_readout.alpha[1] * streams_cur[dim + i]
                         + weights_->final_readout.alpha[2] * streams_cur[2u * dim + i];
        }
        rmsnorm_row(final_mix.data(), weights_->final_norm.data(), h_last.data(), dim, cfg.rms_eps);
    }

    if (out_last_hidden != nullptr) *out_last_hidden = h_last;
    if (out_last_logits != nullptr) *out_last_logits = matvec_deq(weights_->output_weight, h_last.data());
    return true;
}

} // namespace strata::nemochonk
