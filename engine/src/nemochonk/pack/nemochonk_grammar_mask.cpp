// pack: nemochonk_grammar_mask.cpp
#include "nemochonk_grammar_mask_part01.cuh"
#include "nemochonk_grammar_mask_part02.cuh"
#include "nemochonk_grammar_mask_part03.cuh"
// -----------------------------------------------------------------------------
GrammarBitplaneEvalStats BitplaneGrammarEvaluator::evaluate_with_bitset(
    const ProgressiveBitplaneLmHead& head,
    const float*                     h,
    const uint64_t*                  allowed_bitset,
    size_t                           bitset_words,
    float*                           out_logits,
    std::vector<uint8_t>&            pass2_mask,
    float                            min_p,
    float                            temperature,
    BitplaneMode                     mode
) {
    GrammarBitplaneEvalStats stats{};
    if (!head.ready() || h == nullptr || allowed_bitset == nullptr || out_logits == nullptr) {
        return stats;
    }

    const double t0         = now_us();
    const size_t V          = head.vocab_size();
    const size_t K          = head.hidden_dim();
    const size_t num_groups = head.num_subgroups();
    const size_t half_k     = K / 2u;
    const size_t quarter_k  = K / 4u;
    const size_t req_words  = (V + 63u) / 64u;
    const size_t use_words  = std::min(bitset_words, req_words);

    const BitplaneMode chosen = (mode == BitplaneMode::Auto)
        ? BitplaneMode::Mode1_4b4b
        : mode;

    stats.mode_used  = chosen;
    stats.vocab_rows = V;

    const float neg_inf = -std::numeric_limits<float>::infinity();
    std::fill_n(out_logits, V, neg_inf);
    pass2_mask.assign(V, 0u);

    std::vector<float> h_sum(num_groups, 0.0f);
    std::vector<float> h_l1(num_groups, 0.0f);
    for (size_t g = 0u; g < num_groups; ++g) {
        const float* hg = h + g * kSubgroupWeights;
        float s  = 0.0f;
        float l1 = 0.0f;
        for (size_t j = 0u; j < kSubgroupWeights; ++j) {
            const float x = hg[j];
            s  += x;
            l1 += std::fabs(x);
        }
        h_sum[g] = s;
        h_l1[g]  = l1;
    }

    const float*   eff_scales = head.eff_scales_data();
    const uint8_t* plane_hi4  = head.plane_hi4_data();
    const uint8_t* plane_mid2 = head.plane_mid2_data();
    const uint8_t* plane_lo2  = head.plane_lo2_data();

    std::vector<float> y_hi(V, neg_inf);
    std::vector<float> ub(V, 0.0f);
    float lb_max = neg_inf;

    // Helper: visit ONLY tokens whose grammar bit is `1`
    auto for_each_legal = [&](auto&& fn) {
        for (size_t w = 0u; w < use_words; ++w) {
            uint64_t word = allowed_bitset[w];
            while (word != 0ull) {
                const uint32_t bit = static_cast<uint32_t>(std::countr_zero(word));
                word &= (word - 1ull);
                const size_t v = (w << 6) | bit;
                if (v >= V) break;
                fn(v);
            }
        }
    };

    // Stage 1: Compute 4b or 6b Cauchy-Schwarz upper bounds ONLY on legal tokens
    for_each_legal([&](size_t v) {
        ++stats.grammar_legal_rows;
        ++stats.stage1_evaluated_rows;

        const float*   eff_v = eff_scales + v * num_groups;
        const uint8_t* hi_v  = plane_hi4  + v * half_k;
        float acc_hi = 0.0f;
        float acc_ub = 0.0f;

        if (chosen == BitplaneMode::Mode2_6b2b) {
            const uint8_t* m2_v = plane_mid2 + v * quarter_k;
            for (size_t g = 0u; g < num_groups; ++g) {
                const float*   hg   = h + g * kSubgroupWeights;
                const uint8_t* hi_g = hi_v + g * 32u;
                const uint8_t* m2_g = m2_v + g * 16u;
                float dot_hi6 = 0.0f;
                for (size_t k = 0u; k < 16u; ++k) {
                    const uint8_t hb0 = hi_g[2u * k + 0u];
                    const uint8_t hb1 = hi_g[2u * k + 1u];
                    const uint8_t mb  = m2_g[k];
                    const int qh6_0 = ((static_cast<int>(hb0 & 0x0Fu) - 8) << 2) | static_cast<int>(mb & 0x03u);
                    const int qh6_1 = ((static_cast<int>((hb0 >> 4) & 0x0Fu) - 8) << 2) | static_cast<int>((mb >> 2) & 0x03u);
                    const int qh6_2 = ((static_cast<int>(hb1 & 0x0Fu) - 8) << 2) | static_cast<int>((mb >> 4) & 0x03u);
                    const int qh6_3 = ((static_cast<int>((hb1 >> 4) & 0x0Fu) - 8) << 2) | static_cast<int>((mb >> 6) & 0x03u);
                    dot_hi6 += static_cast<float>(qh6_0) * hg[4u * k + 0u]
                             + static_cast<float>(qh6_1) * hg[4u * k + 1u]
                             + static_cast<float>(qh6_2) * hg[4u * k + 2u]
                             + static_cast<float>(qh6_3) * hg[4u * k + 3u];
                }
                const float e_g = eff_v[g];
                acc_hi += e_g * (4.0f * dot_hi6 + 1.5f * h_sum[g]);
                acc_ub += e_g * h_l1[g];
            }
            acc_ub *= 1.5f;
        } else {
            for (size_t g = 0u; g < num_groups; ++g) {
                const float*   hg   = h + g * kSubgroupWeights;
                const uint8_t* hi_g = hi_v + g * 32u;
                float dot_hi = 0.0f;
                for (size_t j = 0u; j < 32u; ++j) {
                    const uint8_t b   = hi_g[j];
                    const float   qh0 = static_cast<float>(static_cast<int>(b & 0x0Fu) - 8);
                    const float   qh1 = static_cast<float>(static_cast<int>((b >> 4) & 0x0Fu) - 8);
                    dot_hi += qh0 * hg[2u * j + 0u] + qh1 * hg[2u * j + 1u];
                }
                const float e_g = eff_v[g];
                acc_hi += e_g * (16.0f * dot_hi + 7.5f * h_sum[g]);
                acc_ub += e_g * h_l1[g];
            }
            acc_ub *= 7.5f;
        }

        y_hi[v] = acc_hi;
        ub[v]   = acc_ub;
        lb_max  = std::max(lb_max, acc_hi - acc_ub);
    });

    stats.stage1_skipped_illegal_rows = V - stats.stage1_evaluated_rows;
    if (stats.grammar_legal_rows == 0u) {
        stats.eval_us = now_us() - t0;
        return stats;
    }

    const float log_minp_shift = (min_p <= 0.0f)
        ? neg_inf
        : ((temperature <= 1e-7f || min_p >= 1.0f) ? 0.0f : (temperature * std::log(min_p)));
    const float thresh = std::isinf(log_minp_shift) ? neg_inf : (lb_max + log_minp_shift - 1e-5f);

    // Stage 2: Exact S8_K residual ONLY on grammar-legal min_p survivors (`stage2_evaluated_illegal == 0`)
    for_each_legal([&](size_t v) {
        if (y_hi[v] + ub[v] >= thresh) {
            pass2_mask[v] = 1u;
            ++stats.stage2_evaluated_rows;

            const float*   eff_v = eff_scales + v * num_groups;
            const uint8_t* l2_v  = plane_lo2  + v * quarter_k;
            float acc_lo = 0.0f;

            if (chosen == BitplaneMode::Mode2_6b2b) {
                for (size_t g = 0u; g < num_groups; ++g) {
                    const float*   hg   = h + g * kSubgroupWeights;
                    const uint8_t* l2_g = l2_v + g * 16u;
                    float dot_lo2 = 0.0f;
                    for (size_t k = 0u; k < 16u; ++k) {
                        const uint8_t lb = l2_g[k];
                        dot_lo2 += (static_cast<float>(lb & 0x03u) - 1.5f) * hg[4u * k + 0u]
                                 + (static_cast<float>((lb >> 2) & 0x03u) - 1.5f) * hg[4u * k + 1u]
                                 + (static_cast<float>((lb >> 4) & 0x03u) - 1.5f) * hg[4u * k + 2u]
                                 + (static_cast<float>((lb >> 6) & 0x03u) - 1.5f) * hg[4u * k + 3u];
                    }
                    acc_lo += eff_v[g] * dot_lo2;
                }
            } else {
                const uint8_t* m2_v = plane_mid2 + v * quarter_k;
                for (size_t g = 0u; g < num_groups; ++g) {
                    const float*   hg   = h + g * kSubgroupWeights;
                    const uint8_t* m2_g = m2_v + g * 16u;
                    const uint8_t* l2_g = l2_v + g * 16u;
                    float dot_lo = 0.0f;
                    for (size_t k = 0u; k < 16u; ++k) {
                        const uint8_t mb = m2_g[k];
                        const uint8_t lb = l2_g[k];
                        for (size_t c = 0u; c < 4u; ++c) {
                            const uint32_t q_lo4 = (((mb >> (2u * c)) & 0x03u) << 2) |
                                                    ((lb >> (2u * c)) & 0x03u);
                            dot_lo += (static_cast<float>(q_lo4) - 7.5f) * hg[4u * k + c];
                        }
                    }
                    acc_lo += eff_v[g] * dot_lo;
                }
            }

            const float full_y = y_hi[v] + acc_lo;
            out_logits[v] = full_y;
            if (stats.legal_argmax_token < 0 || full_y > stats.legal_argmax_logit) {
                stats.legal_argmax_logit = full_y;
                stats.legal_argmax_token = static_cast<int32_t>(v);
            }
        } else {
            out_logits[v] = y_hi[v];
        }
    });

    stats.stage2_evaluated_illegal = 0u;
    stats.eval_us                  = now_us() - t0;
    stats.pass2_fraction_of_vocab  = static_cast<double>(stats.stage2_evaluated_rows) /
                                     static_cast<double>(V);
    stats.pass2_fraction_of_legal  = static_cast<double>(stats.stage2_evaluated_rows) /
                                     static_cast<double>(stats.grammar_legal_rows);
    return stats;
}

GrammarBitplaneEvalStats BitplaneGrammarEvaluator::evaluate_with_state(
    const ProgressiveBitplaneLmHead& head,
    const float*                     h,
    const JsonSchemaGrammarMask&     grammar,
    const JsonGrammarState&          state,
    float*                           out_logits,
    std::vector<uint8_t>&            pass2_mask,
    std::vector<uint64_t>&           scratch_bitset,
    float                            min_p,
    float                            temperature,
    BitplaneMode                     mode
) {
    const double t0 = now_us();
    (void)grammar.compute_allowed_bitset(state, scratch_bitset);
    const double t1 = now_us();

    GrammarBitplaneEvalStats stats = evaluate_with_bitset(
        head, h, scratch_bitset.data(), scratch_bitset.size(),
        out_logits, pass2_mask, min_p, temperature, mode
    );
    stats.bitmask_build_us = t1 - t0;
    return stats;
}

bool BitplaneGrammarEvaluator::verify_legal_argmax_parity(
    const ProgressiveBitplaneLmHead& head,
    const uint8_t*                   s8k_raw,
    const float*                     h,
    const uint64_t*                  allowed_bitset,
    size_t                           bitset_words,
    float                            min_p,
    float                            temperature,
    BitplaneMode                     mode,
    GrammarBitplaneEvalStats*        out_stats
) {
    if (!head.ready() || s8k_raw == nullptr || h == nullptr || allowed_bitset == nullptr) {
        return false;
    }

    const size_t V         = head.vocab_size();
    const size_t K         = head.hidden_dim();
    const size_t row_bytes = (K / kSuperblockWeights) * 262u;

    std::vector<float>   logits_bp(V);
    std::vector<uint8_t> pass2_mask(V);
    const GrammarBitplaneEvalStats stats = evaluate_with_bitset(
        head, h, allowed_bitset, bitset_words, logits_bp.data(), pass2_mask,
        min_p, temperature, mode
    );
    if (out_stats != nullptr) *out_stats = stats;
    if (stats.stage2_evaluated_illegal != 0u || stats.grammar_legal_rows == 0u) {
        return false;
    }

    // Exact S8_K oracle across legal tokens
    int32_t exact_argmax = -1;
    float   exact_max    = -std::numeric_limits<float>::infinity();
    std::vector<float> exact_logits(V, -std::numeric_limits<float>::infinity());
    for (size_t v = 0u; v < V; ++v) {
        const bool legal = ((v >> 6) < bitset_words) &&
                           (((allowed_bitset[v >> 6] >> (v & 63u)) & 1ull) != 0ull);
        if (!legal) {
            if (pass2_mask[v] != 0u || std::isfinite(logits_bp[v])) return false;
            continue;
        }
        const float y = s8k_row_exact_dot_fp32(s8k_raw + v * row_bytes, h, K);
        exact_logits[v] = y;
        if (exact_argmax < 0 || y > exact_max) {
            exact_max    = y;
            exact_argmax = static_cast<int32_t>(v);
        }
    }

    if (exact_argmax < 0 || exact_argmax != stats.legal_argmax_token) {
        return false;
    }

    const float log_shift = (min_p <= 0.0f)
        ? -std::numeric_limits<float>::infinity()
        : ((temperature <= 1e-7f || min_p >= 1.0f) ? 0.0f : (temperature * std::log(min_p)));
    const float cut = std::isinf(log_shift)
        ? -std::numeric_limits<float>::infinity()
        : (exact_max + log_shift);

    for (size_t v = 0u; v < V; ++v) {
        const bool legal = ((v >> 6) < bitset_words) &&
                           (((allowed_bitset[v >> 6] >> (v & 63u)) & 1ull) != 0ull);
        if (!legal) continue;
        if (exact_logits[v] >= cut) {
            if (pass2_mask[v] == 0u) return false;
            if (std::fabs(exact_logits[v] - logits_bp[v]) > 1e-3f) return false;
        }
    }
    return true;
}

} // namespace strata::nemochonk
