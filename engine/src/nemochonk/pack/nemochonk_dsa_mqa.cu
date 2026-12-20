// pack: nemochonk_dsa_mqa.cu
#include "nemochonk_dsa_mqa_part01.cuh"
void mqa_latent512_chunk64_attend(
    gpu::Stream&          stream,
    const ModelConfig&    cfg,
    const DsaLayerParams& params,
    const float*          q_all,
    DsaKvCache* const*    row_caches,
    const uint32_t*       row_kv_lens,
    const int32_t*        topk_indices,
    const uint32_t*       topk_counts,
    float*                attn_out,
    uint32_t              M,
    const uint8_t*        active_mask,
    const uint8_t*        causal_mask_8x8,
    const uint32_t*       tree_node_ids,
    const uint32_t*       tree_prefix_len
) {
    stream.enqueue([=, &cfg, &params]() {
        const uint32_t q_heads  = cfg.dsa_q_heads;
        const uint32_t head_dim = cfg.dsa_head_dim;
        const uint32_t topk_cap = cfg.dsa_topk;
        const float    scale    = 1.0f / std::sqrt(static_cast<float>(head_dim));
        constexpr uint32_t kChunkRows = 64u;

        std::vector<float> k_buf(head_dim, 0.0f);
        std::vector<float> v_buf(head_dim, 0.0f);
        std::vector<float> k_chunk(kChunkRows * head_dim, 0.0f);
        std::vector<float> v_chunk(kChunkRows * head_dim, 0.0f);
        std::vector<float> scores(kChunkRows, 0.0f);
        std::vector<float> weights(kChunkRows, 0.0f);
        std::vector<float> o_chunk(head_dim, 0.0f);
        std::vector<int32_t> sel_local;

        for (uint32_t m = 0u; m < M; ++m) {
            float* out_m = attn_out + static_cast<size_t>(m) * q_heads * head_dim;
            if ((active_mask != nullptr && active_mask[m] == 0u) || row_caches[m] == nullptr) {
                std::fill_n(out_m, static_cast<size_t>(q_heads) * head_dim, 0.0f);
                continue;
            }

            const DsaKvCache& cache  = *row_caches[m];
            const uint32_t    kv_len = std::min(row_kv_lens[m], cache.len);
            const uint32_t    node_u = (tree_node_ids != nullptr) ? tree_node_ids[m] : 0u;
            const uint32_t    p_len  = (tree_prefix_len != nullptr) ? tree_prefix_len[m] : kv_len;

            const int32_t* sel_ptr = nullptr;
            uint32_t       n_sel   = 0u;
            if (kv_len <= topk_cap) {
                sel_local.clear();
                for (uint32_t s = 0u; s < kv_len; ++s) {
                    if (is_kv_pos_visible(s, causal_mask_8x8, node_u, p_len)) {
                        sel_local.push_back(static_cast<int32_t>(s));
                    }
                }
                sel_ptr = sel_local.data();
                n_sel   = static_cast<uint32_t>(sel_local.size());
            } else {
                sel_ptr = topk_indices + static_cast<size_t>(m) * topk_cap;
                n_sel   = topk_counts[m];
            }

            if (n_sel == 0u) {
                std::fill_n(out_m, static_cast<size_t>(q_heads) * head_dim, 0.0f);
                continue;
            }

            const bool split_d = (kv_len > kDsaSplitDThreshold);
            const uint32_t half_d = head_dim / 2u;

            std::vector<float> m_acc(q_heads, -std::numeric_limits<float>::infinity());
            std::vector<float> l_acc(q_heads, 0.0f);
            std::vector<float> o_acc(static_cast<size_t>(q_heads) * head_dim, 0.0f);

            for (uint32_t c0 = 0u; c0 < n_sel; c0 += kChunkRows) {
                const uint32_t clen = std::min(kChunkRows, n_sel - c0);
                // Gather 64-row KV latent tile (seamlessly handling host-ring pages up to 1M context)
                for (uint32_t j = 0u; j < clen; ++j) {
                    const uint32_t pos = static_cast<uint32_t>(sel_ptr[c0 + j]);
                    gather_kv_row_to_f32(cache, pos, k_buf.data(), v_buf.data());
                    std::copy_n(k_buf.data(), head_dim, k_chunk.data() + static_cast<size_t>(j) * head_dim);
                    std::copy_n(v_buf.data(), head_dim, v_chunk.data() + static_cast<size_t>(j) * head_dim);
                }

                for (uint32_t qh = 0u; qh < q_heads; ++qh) {
                    const float* q_ptr = q_all + (static_cast<size_t>(m) * q_heads + qh) * head_dim;
                    float m_chunk = -std::numeric_limits<float>::infinity();

                    for (uint32_t j = 0u; j < clen; ++j) {
                        const float* kj = k_chunk.data() + static_cast<size_t>(j) * head_dim;
                        float dot_qk = 0.0f;
                        if (split_d) {
                            float d0 = 0.0f, d1 = 0.0f;
                            for (uint32_t d = 0u; d < half_d; ++d) d0 += q_ptr[d] * kj[d];
                            for (uint32_t d = half_d; d < head_dim; ++d) d1 += q_ptr[d] * kj[d];
                            dot_qk = d0 + d1;
                        } else {
                            for (uint32_t d = 0u; d < head_dim; ++d) dot_qk += q_ptr[d] * kj[d];
                        }
                        const float sc = dot_qk * scale;
                        scores[j] = sc;
                        if (sc > m_chunk) m_chunk = sc;
                    }

                    float l_chunk = 0.0f;
                    for (uint32_t j = 0u; j < clen; ++j) {
                        const float w = std::exp(scores[j] - m_chunk);
                        weights[j] = w;
                        l_chunk += w;
                    }

                    std::fill_n(o_chunk.data(), head_dim, 0.0f);
                    for (uint32_t j = 0u; j < clen; ++j) {
                        const float w = weights[j];
                        const float* vj = v_chunk.data() + static_cast<size_t>(j) * head_dim;
                        for (uint32_t d = 0u; d < head_dim; ++d) {
                            o_chunk[d] += w * vj[d];
                        }
                    }

                    // Online softmax merge across 64-row chunks
                    const float m_old = m_acc[qh];
                    const float m_new = std::max(m_old, m_chunk);
                    const float alpha = std::isfinite(m_old) ? std::exp(m_old - m_new) : 0.0f;
                    const float beta  = std::exp(m_chunk - m_new);
                    l_acc[qh] = alpha * l_acc[qh] + beta * l_chunk;
                    float* oa = o_acc.data() + static_cast<size_t>(qh) * head_dim;
                    for (uint32_t d = 0u; d < head_dim; ++d) {
                        oa[d] = alpha * oa[d] + beta * o_chunk[d];
                    }
                    m_acc[qh] = m_new;
                }
            }

            // Final normalization + optional attention sink merge
            for (uint32_t qh = 0u; qh < q_heads; ++qh) {
                float*       dst = out_m + static_cast<size_t>(qh) * head_dim;
                const float* oa  = o_acc.data() + static_cast<size_t>(qh) * head_dim;
                if (qh < params.attn_sinks.size()) {
                    const float sink    = params.attn_sinks[qh];
                    const float m_final = std::max(m_acc[qh], sink);
                    const float alpha_s = std::isfinite(m_acc[qh]) ? std::exp(m_acc[qh] - m_final) : 0.0f;
                    const float l_final = alpha_s * l_acc[qh] + std::exp(sink - m_final);
                    const float inv_l   = (l_final > 0.0f) ? (alpha_s / l_final) : 0.0f;
                    for (uint32_t d = 0u; d < head_dim; ++d) dst[d] = oa[d] * inv_l;
                } else {
                    const float inv_l = (l_acc[qh] > 0.0f) ? (1.0f / l_acc[qh]) : 0.0f;
                    for (uint32_t d = 0u; d < head_dim; ++d) dst[d] = oa[d] * inv_l;
                }
            }
        }
    });
}

void dsa_sublayer_forward(
    gpu::Stream&          stream,
    const ModelConfig&    cfg,
    const DsaLayerParams& params,
    DsaKvCache* const*    row_caches,
    const int32_t*        row_slots,
    uint32_t              layer_idx,
    const float*          x_mix,
    float*                u_mix,
    DsaWorkspace&         ws,
    uint32_t              M,
    bool                  single_slot_contiguous,
    const uint8_t*        active_mask,
    const uint8_t*        causal_mask_8x8,
    const uint32_t*       tree_node_ids,
    const uint8_t*        e8p_table,
    const CodecOps*       codec_ops
) {
    (void)layer_idx;
    if (M == 0u) return;
    ws.ensure(M, cfg);

    stream.enqueue([=, &cfg, &params, &ws]() {
        const uint32_t dim      = cfg.dim;
        const uint32_t q_dim    = cfg.dsa_q_heads * cfg.dsa_head_dim;
        const uint32_t head_dim = cfg.dsa_head_dim;
        const uint32_t idx_dim  = cfg.dsa_idx_dim;
        const uint32_t base_len = (single_slot_contiguous && row_caches[0] != nullptr) ? row_caches[0]->len : 0u;

        std::vector<float> ik_raw(idx_dim, 0.0f);
        const float* knw = params.idx_k_norm_w.empty() ? nullptr : params.idx_k_norm_w.data();
        const float* knb = params.idx_k_norm_b.empty() ? nullptr : params.idx_k_norm_b.data();

        for (uint32_t m = 0u; m < M; ++m) {
            float* qm  = ws.q.data()      + static_cast<size_t>(m) * q_dim;
            float* km  = ws.k_new.data()  + static_cast<size_t>(m) * head_dim;
            float* vm  = ws.v_new.data()  + static_cast<size_t>(m) * head_dim;
            float* ikm = ws.ik_new.data() + static_cast<size_t>(m) * idx_dim;

            const bool row_active = (active_mask == nullptr || active_mask[m] != 0u) &&
                                    (row_slots == nullptr || row_slots[m] >= 0) &&
                                    (row_caches[m] != nullptr);
            if (!row_active) {
                std::fill_n(qm, q_dim, 0.0f);
                std::fill_n(km, head_dim, 0.0f);
                std::fill_n(vm, head_dim, 0.0f);
                std::fill_n(ikm, idx_dim, 0.0f);
                ws.row_kv_lens[m] = 0u;
                ws.tree_prefix[m] = 0u;
                continue;
            }

            const float* xm = x_mix + static_cast<size_t>(m) * dim;
            for (uint32_t r = 0u; r < q_dim; ++r) {
                qm[r] = quantized_dot_row(params.wq, r, xm, e8p_table, codec_ops);
            }
            for (uint32_t d = 0u; d < head_dim; ++d) {
                km[d] = quantized_dot_row(params.wk, d, xm, e8p_table, codec_ops);
                vm[d] = quantized_dot_row(params.wv, d, xm, e8p_table, codec_ops);
            }
            for (uint32_t d = 0u; d < idx_dim; ++d) {
                ik_raw[d] = quantized_dot_row(params.idx_wk, d, xm, e8p_table, codec_ops);
            }
            layernorm_row(ik_raw.data(), knw, knb, ikm, idx_dim, 1e-6f);

            DsaKvCache* c = row_caches[m];
            ws.tree_prefix[m] = base_len;
            dsa_append_kv_token(*c, km, vm, ikm);
            ws.row_kv_lens[m] = c->len;
        }

        if (causal_mask_8x8 != nullptr && single_slot_contiguous && row_caches[0] != nullptr) {
            const uint32_t total_len = row_caches[0]->len;
            for (uint32_t m = 0u; m < M; ++m) {
                ws.row_kv_lens[m] = total_len;
                ws.tree_prefix[m] = base_len;
            }
        }
    });

    dsa_lightning_select_topk(
        stream, cfg, params, x_mix, row_caches, ws.row_kv_lens.data(),
        ws.topk_indices.data(), ws.topk_counts.data(), ws, M,
        active_mask, causal_mask_8x8, tree_node_ids,
        (causal_mask_8x8 != nullptr) ? ws.tree_prefix.data() : nullptr,
        e8p_table, codec_ops
    );

    mqa_latent512_chunk64_attend(
        stream, cfg, params, ws.q.data(), row_caches, ws.row_kv_lens.data(),
        ws.topk_indices.data(), ws.topk_counts.data(), ws.attn_out.data(), M,
        active_mask, causal_mask_8x8, tree_node_ids,
        (causal_mask_8x8 != nullptr) ? ws.tree_prefix.data() : nullptr
    );

    stream.enqueue([=, &cfg, &params, &ws]() {
        const uint32_t dim   = cfg.dim;
        const uint32_t q_dim = cfg.dsa_q_heads * cfg.dsa_head_dim;
        for (uint32_t m = 0u; m < M; ++m) {
            float* um = u_mix + static_cast<size_t>(m) * dim;
            if ((active_mask != nullptr && active_mask[m] == 0u) ||
                (row_slots != nullptr && row_slots[m] < 0) ||
                row_caches[m] == nullptr) {
                std::fill_n(um, dim, 0.0f);
                continue;
            }
            const float* am = ws.attn_out.data() + static_cast<size_t>(m) * q_dim;
            for (uint32_t r = 0u; r < dim; ++r) {
                um[r] = quantized_dot_row(params.wo, r, am, e8p_table, codec_ops);
            }
        }
    });
}

} // namespace strata::nemochonk
