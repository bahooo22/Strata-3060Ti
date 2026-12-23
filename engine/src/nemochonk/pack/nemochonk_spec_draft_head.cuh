// pack: nemochonk_spec_draft_head.cuh - part 01 of the nemochonk_spec_graph split. DynamicDraftScreeningHead: init, slots, inject
// =============================================================================
// engine/src/nemochonk/nemochonk_spec_graph.cu
//
// Implementation of:
//   - `DynamicDraftScreeningHead` (`51.0 MiB` L2 `32K MXFP4` + dynamic ctx tail)
//   - `Dmtp5ConditionalGraphDrafter` (single-launch Conditional Graph, 0.70x
//     D-Cut device gate, dual-threshold host harvest + SpinWait + draft_more(),
//     8-gram Prompt-Lookup Fast-Skip + AdaptiveBatchDraftPolicy, C1..C8 lazy
//     ring stores sharing one fixed working graph address)
//   - `build_dmtp5_litetree_plan` + `GdpStateRingRollbackManager` (`5.75 MiB`)
//   - `OnGpuSpecVerifier` (`Philox4x32_10` + 64 B `OnGpuVerifyPacket`)
// =============================================================================

#include "strata/nemochonk/nemochonk_spec_graph.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#if defined(_MSC_VER)
#include <intrin.h>
#define STRATA_NC_CPU_PAUSE() _mm_pause()
#else
#define STRATA_NC_CPU_PAUSE() __builtin_ia32_pause()
#endif
#elif defined(__aarch64__) || defined(_M_ARM64)
#define STRATA_NC_CPU_PAUSE() asm volatile("yield" ::: "memory")
#else
#define STRATA_NC_CPU_PAUSE() std::this_thread::yield()
#endif

#if !defined(NEMOCHONK_SIM_GPU) && (defined(__CUDACC__) || defined(__HIPCC__))
#define STRATA_NC_SPEC_GPU 1
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#else
#include <cuda_runtime.h>
#endif
#else
#define STRATA_NC_SPEC_GPU 0
#endif

namespace strata::nemochonk {

// -----------------------------------------------------------------------------
// 1. `DynamicDraftScreeningHead` Implementation
// -----------------------------------------------------------------------------
void DynamicDraftScreeningHead::clear() noexcept {
    full_vocab_size_   = 0u;
    hidden_dim_        = 0u;
    screen_vocab_size_ = 0u;
    dynamic_ctx_rows_  = 0u;
    ring_cursor_       = 0u;
    dynamic_occupied_  = 0u;
    static_hits_       = 0u;
    dynamic_hits_      = 0u;
    dynamic_injections_ = 0u;
    dynamic_evictions_ = 0u;
    w_e2m1_.clear();
    s_ue8m0_.clear();
    row_to_vocab_id_.clear();
    vocab_to_row_.clear();
    row_fp32_tmp_.clear();
}

void DynamicDraftScreeningHead::clear_dynamic_slots() noexcept {
    for (uint32_t i = 0u; i < dynamic_ctx_rows_; ++i) {
        const uint32_t row = screen_vocab_size_ + i;
        const int32_t  tid = row_to_vocab_id_[row];
        if (tid >= 0 && static_cast<size_t>(tid) < vocab_to_row_.size() &&
            vocab_to_row_[static_cast<size_t>(tid)] == static_cast<int32_t>(row)) {
            vocab_to_row_[static_cast<size_t>(tid)] = -1;
        }
        row_to_vocab_id_[row] = -1;
    }
    ring_cursor_      = 0u;
    dynamic_occupied_ = 0u;
}

bool DynamicDraftScreeningHead::init(
    uint32_t       full_vocab_size,
    uint32_t       hidden_dim,
    uint32_t       screen_vocab_size,
    uint32_t       dynamic_ctx_rows,
    const int32_t* static_top_ids_i32,
    const uint8_t* static_w_e2m1,
    const uint8_t* static_s_ue8m0
) {
    clear();
    if (full_vocab_size == 0u || hidden_dim == 0u || (hidden_dim % kMxfp4BlockWeights) != 0u ||
        screen_vocab_size == 0u || static_top_ids_i32 == nullptr ||
        static_w_e2m1 == nullptr || static_s_ue8m0 == nullptr) {
        return false;
    }

    full_vocab_size_   = full_vocab_size;
    hidden_dim_        = hidden_dim;
    screen_vocab_size_ = screen_vocab_size;
    dynamic_ctx_rows_  = dynamic_ctx_rows;

    const size_t total_rows = static_cast<size_t>(screen_vocab_size_) + dynamic_ctx_rows_;
    const size_t row_w_bytes = hidden_dim_ / 2u;
    const size_t row_s_bytes = hidden_dim_ / kMxfp4BlockWeights;

    w_e2m1_.assign(total_rows * row_w_bytes, 0u);
    s_ue8m0_.assign(total_rows * row_s_bytes, 127u);
    row_to_vocab_id_.assign(total_rows, -1);
    vocab_to_row_.assign(full_vocab_size_, -1);
    row_fp32_tmp_.assign(hidden_dim_, 0.0f);

    std::memcpy(w_e2m1_.data(), static_w_e2m1, static_cast<size_t>(screen_vocab_size_) * row_w_bytes);
    std::memcpy(s_ue8m0_.data(), static_s_ue8m0, static_cast<size_t>(screen_vocab_size_) * row_s_bytes);

    for (uint32_t r = 0u; r < screen_vocab_size_; ++r) {
        const int32_t tid = static_top_ids_i32[r];
        row_to_vocab_id_[r] = tid;
        if (tid >= 0 && static_cast<uint32_t>(tid) < full_vocab_size_) {
            vocab_to_row_[static_cast<size_t>(tid)] = static_cast<int32_t>(r);
        }
    }
    return true;
}

bool DynamicDraftScreeningHead::init_from_planar_blob(
    uint32_t       full_vocab_size,
    uint32_t       hidden_dim,
    uint32_t       screen_vocab_size,
    uint32_t       dynamic_ctx_rows,
    const int32_t* static_top_ids_i32,
    const uint8_t* planar_mxfp4_blob
) {
    if (planar_mxfp4_blob == nullptr) return false;
    const size_t plane0_bytes = static_cast<size_t>(screen_vocab_size) * (hidden_dim / 2u);
    return init(
        full_vocab_size,
        hidden_dim,
        screen_vocab_size,
        dynamic_ctx_rows,
        static_top_ids_i32,
        planar_mxfp4_blob,
        planar_mxfp4_blob + plane0_bytes
    );
}

bool DynamicDraftScreeningHead::init_from_fp32(
    uint32_t       full_vocab_size,
    uint32_t       hidden_dim,
    uint32_t       screen_vocab_size,
    uint32_t       dynamic_ctx_rows,
    const int32_t* static_top_ids_i32,
    const float*   static_weights_fp32
) {
    if (static_weights_fp32 == nullptr || hidden_dim == 0u ||
        (hidden_dim % kMxfp4BlockWeights) != 0u) {
        return false;
    }
    const size_t w_bytes = static_cast<size_t>(screen_vocab_size) * (hidden_dim / 2u);
    const size_t s_bytes = static_cast<size_t>(screen_vocab_size) * (hidden_dim / kMxfp4BlockWeights);
    std::vector<uint8_t> w_e2m1(w_bytes);
    std::vector<uint8_t> s_ue8m0(s_bytes);
    quantize_fp32_to_mxfp4_planar(
        static_weights_fp32, screen_vocab_size, hidden_dim, w_e2m1.data(), s_ue8m0.data()
    );
    return init(
        full_vocab_size,
        hidden_dim,
        screen_vocab_size,
        dynamic_ctx_rows,
        static_top_ids_i32,
        w_e2m1.data(),
        s_ue8m0.data()
    );
}

size_t DynamicDraftScreeningHead::inject_tokens_impl(
    const int32_t*        ids,
    size_t                n,
    const RowExtractorFn& extract_row
) {
    if (!ready() || ids == nullptr || n == 0u) return 0u;

    const size_t row_w_bytes = hidden_dim_ / 2u;
    const size_t row_s_bytes = hidden_dim_ / kMxfp4BlockWeights;
    size_t injected = 0u;

    for (size_t i = 0u; i < n; ++i) {
        const int32_t tid = ids[i];
        if (tid < 0 || static_cast<uint32_t>(tid) >= full_vocab_size_) continue;

        const int32_t existing = vocab_to_row_[static_cast<size_t>(tid)];
        if (existing >= 0) {
            if (static_cast<uint32_t>(existing) < screen_vocab_size_) {
                ++static_hits_;
            } else {
                ++dynamic_hits_;
            }
            continue;
        }

        if (dynamic_ctx_rows_ == 0u || !extract_row) continue;
        if (!extract_row(static_cast<uint32_t>(tid), row_fp32_tmp_.data())) continue;

        const uint32_t dst_row = screen_vocab_size_ + ring_cursor_;
        const int32_t  old_tid = row_to_vocab_id_[dst_row];
        if (old_tid >= 0 && static_cast<uint32_t>(old_tid) < full_vocab_size_) {
            if (vocab_to_row_[static_cast<size_t>(old_tid)] == static_cast<int32_t>(dst_row)) {
                vocab_to_row_[static_cast<size_t>(old_tid)] = -1;
            }
            ++dynamic_evictions_;
        }

        quantize_fp32_to_mxfp4_planar(
            row_fp32_tmp_.data(),
            1u,
            hidden_dim_,
            w_e2m1_.data()  + static_cast<size_t>(dst_row) * row_w_bytes,
            s_ue8m0_.data() + static_cast<size_t>(dst_row) * row_s_bytes
        );

        row_to_vocab_id_[dst_row] = tid;
        vocab_to_row_[static_cast<size_t>(tid)] = static_cast<int32_t>(dst_row);
        ring_cursor_ = (ring_cursor_ + 1u) % dynamic_ctx_rows_;
        if (dynamic_occupied_ < dynamic_ctx_rows_) {
            ++dynamic_occupied_;
        }
        ++dynamic_injections_;
        ++injected;
    }
    return injected;
}

size_t DynamicDraftScreeningHead::begin_request(
    const int32_t*        prompt_ids,
    size_t                n,
    const RowExtractorFn& extract_row
) {
    if (!ready()) return 0u;
    clear_dynamic_slots();
    static_hits_        = 0u;
    dynamic_hits_       = 0u;
    dynamic_injections_ = 0u;
    dynamic_evictions_  = 0u;
    return inject_tokens_impl(prompt_ids, n, extract_row);
}

size_t DynamicDraftScreeningHead::note_committed_tokens(
    const int32_t*        committed_ids,
    size_t                n,
    const RowExtractorFn& extract_row
) {
    return inject_tokens_impl(committed_ids, n, extract_row);
}

uint32_t DynamicDraftScreeningHead::project_logits(
    const float* h_fp32,
    float*       out_logits,
    int32_t*     out_token_ids
) const noexcept {
    if (!ready() || h_fp32 == nullptr || out_logits == nullptr) return 0u;
    const uint32_t n_rows      = active_rows();
    const size_t   row_w_bytes = hidden_dim_ / 2u;
    const size_t   row_s_bytes = hidden_dim_ / kMxfp4BlockWeights;

    for (uint32_t r = 0u; r < n_rows; ++r) {
        out_logits[r] = mxfp4_row_dot_fp32(
            w_e2m1_.data()  + static_cast<size_t>(r) * row_w_bytes,
            s_ue8m0_.data() + static_cast<size_t>(r) * row_s_bytes,
            h_fp32,
            hidden_dim_
        );
        if (out_token_ids != nullptr) {
            out_token_ids[r] = row_to_vocab_id_[r];
        }
    }
    return n_rows;
}

uint32_t DynamicDraftScreeningHead::project_top_k(
    const float* h_fp32,
    uint32_t     k,
    int32_t*     out_tok_ids,
    float*       out_logits,
    float*       out_probs,
    float*       out_entropy_nats,
    float        temperature
) const {
    if (!ready() || h_fp32 == nullptr || k == 0u) return 0u;
    const uint32_t n_rows = active_rows();
    std::vector<float> logits(n_rows);
    (void)project_logits(h_fp32, logits.data(), nullptr);

    float max_l = -std::numeric_limits<float>::infinity();
    for (uint32_t r = 0u; r < n_rows; ++r) {
        if (row_to_vocab_id_[r] >= 0 && std::isfinite(logits[r])) {
            max_l = std::max(max_l, logits[r]);
        }
    }

    const float inv_t = (temperature > 1e-6f) ? (1.0f / temperature) : 1.0f;
    std::vector<double> probs(n_rows, 0.0);
    double sum_p = 0.0;
    for (uint32_t r = 0u; r < n_rows; ++r) {
        if (row_to_vocab_id_[r] >= 0 && std::isfinite(logits[r])) {
            const double p = std::exp(static_cast<double>(logits[r] - max_l) * static_cast<double>(inv_t));
            probs[r] = p;
            sum_p += p;
        }
    }

    double ent = 0.0;
    if (sum_p > 0.0) {
        const double inv_sum = 1.0 / sum_p;
        for (uint32_t r = 0u; r < n_rows; ++r) {
            probs[r] *= inv_sum;
            if (probs[r] > 1e-18) {
                ent -= probs[r] * std::log(probs[r]);
            }
        }
    }
    if (out_entropy_nats != nullptr) {
        *out_entropy_nats = static_cast<float>(ent);
    }

    const uint32_t keep = std::min(k, n_rows);
    std::vector<uint32_t> order(n_rows);
    for (uint32_t r = 0u; r < n_rows; ++r) order[r] = r;
    std::partial_sort(order.begin(), order.begin() + keep, order.end(),
        [&](uint32_t a, uint32_t b) {
            if (logits[a] != logits[b]) return logits[a] > logits[b];
            return row_to_vocab_id_[a] < row_to_vocab_id_[b];
        });

    for (uint32_t i = 0u; i < keep; ++i) {
        const uint32_t r = order[i];
        if (out_tok_ids != nullptr) out_tok_ids[i] = row_to_vocab_id_[r];
        if (out_logits  != nullptr) out_logits[i]  = logits[r];
        if (out_probs   != nullptr) out_probs[i]   = static_cast<float>(probs[r]);
    }
    return keep;
}

// -----------------------------------------------------------------------------
// 2. `LiteTree` + `D-Cut` Tree Builder
// -----------------------------------------------------------------------------
SpecTreePlan build_dmtp5_litetree_plan(
    int32_t                                   committed_anchor_token,
    const std::array<int32_t, 5>&             primary_chain_tokens,
    const std::array<float, 5>&               primary_slot_entropies,
    const std::array<float, 5>&               primary_bilinear_scores,
    const std::vector<RunnerUpForkCandidate>& fork_candidates,
    const DcutPolicy&                         policy
) {
    SpecTreePlan plan{};
    const uint32_t cap = std::clamp(policy.max_nodes, 1u, kMaxSpecTreeNodes);

    plan.nodes[0] = SpecTreeNode{committed_anchor_token, -1, 0u, 1.0f, true};
    plan.num_nodes = 1u;

    std::array<int32_t, 6> primary_tree_idx = {0, -1, -1, -1, -1, -1};
    float cum_conf = 1.0f;

    for (uint32_t k = 0u; k < 5u && plan.num_nodes < cap; ++k) {
        const uint32_t depth = k + 1u;
        if (k > 0u && primary_slot_entropies[k] > policy.entropy_cutoff) {
            break;
        }
        const float step_conf = score_litetree_confidence(
            0.0f, primary_slot_entropies[k], depth, primary_bilinear_scores[k]
        );
        const float next_cum = cum_conf * step_conf;
        if (k > 0u && next_cum < policy.min_cumulative_conf) {
            break;
        }
        const int32_t  parent = primary_tree_idx[k];
        const uint32_t idx    = plan.num_nodes++;
        plan.nodes[idx] = SpecTreeNode{primary_chain_tokens[k], parent, depth, next_cum, true};
        primary_tree_idx[depth] = static_cast<int32_t>(idx);
        cum_conf = next_cum;
    }

    struct ScoredFork {
        int32_t  token_id;
        int32_t  parent_idx;
        uint32_t depth;
        float    surv_prob;
    };
    std::vector<ScoredFork> valid_forks;
    for (const auto& fc : fork_candidates) {
        if (fc.slot_depth < 1u || fc.slot_depth > 5u) continue;
        const int32_t p_idx = primary_tree_idx[fc.slot_depth - 1u];
        if (p_idx < 0) continue;
        const float p_conf = plan.nodes[static_cast<size_t>(p_idx)].cumulative_conf;
        const float ent    = primary_slot_entropies[fc.slot_depth - 1u];
        if (fc.slot_depth > 1u && ent > policy.entropy_cutoff * 1.25f) continue;

        const float f_conf = p_conf * score_litetree_confidence(
            fc.delta_log_prob, ent, fc.slot_depth, fc.litetree_bilinear_score
        );
        if (f_conf >= policy.min_cumulative_conf * 0.5f) {
            valid_forks.push_back(ScoredFork{fc.token_id, p_idx, fc.slot_depth, f_conf});
        }
    }

    std::sort(valid_forks.begin(), valid_forks.end(), [](const ScoredFork& a, const ScoredFork& b) {
        if (a.surv_prob != b.surv_prob) return a.surv_prob > b.surv_prob;
        return a.depth < b.depth;
    });

    for (const auto& vf : valid_forks) {
        if (plan.num_nodes >= cap) break;
        const uint32_t idx = plan.num_nodes++;
        plan.nodes[idx] = SpecTreeNode{vf.token_id, vf.parent_idx, vf.depth, vf.surv_prob, false};
    }

    finalize_spec_tree_masks_and_taps(plan);
    return plan;
}

// -----------------------------------------------------------------------------
// 3. `GdpStateRingRollbackManager` (`5.75 MiB` Anchor-Immutable Delta Ring)
