// pack: nemochonk_spec_graph.cu
#include "nemochonk_spec_graph_part01.cuh"
#include "nemochonk_spec_graph_part02.cuh"
#include "nemochonk_spec_graph_part03.cuh"
        if (!SpinWait(j)) break;

        out_result.tokens[j]    = pinned_out_->tokens[j];
        out_result.probs[j]     = pinned_out_->probs[j];
        out_result.entropies[j] = pinned_out_->entropies[j];
        out_result.cum_conf[j]  = pinned_out_->cum_conf[j];
        out_result.host_waited_steps = j + 1u;
        out_result.count             = j + 1u;

        if (pinned_out_->runner_up_tokens[j] >= 0) {
            out_result.forks.push_back(RunnerUpForkCandidate{
                j + 1u,
                pinned_out_->runner_up_tokens[j],
                pinned_out_->runner_up_delta_lp[j],
                pinned_out_->runner_up_bilinear[j]
            });
        }
    }
    return out_result.count > 0u;
}

uint32_t Dmtp5ConditionalGraphDrafter::draft_more(DraftHarvestResult& out_result) const {
    if (!pinned_out_ || out_result.used_prompt_lookup) return 0u;
    std::atomic_thread_fence(std::memory_order_acquire);

    uint32_t swept = 0u;
    for (uint32_t j = out_result.count; j < 5u; ++j) {
        const int32_t tok = pinned_out_->tokens[j];
        if (tok < 0) break; // Not ready yet or stopped with -2: NEVER wait!
        const float cum = pinned_out_->cum_conf[j];
        const float ent = pinned_out_->entropies[j];
        if (cum < cfg_.cum_th || ent > cfg_.dcut_entropy_thresh) {
            break;
        }
        out_result.tokens[j]    = tok;
        out_result.probs[j]     = pinned_out_->probs[j];
        out_result.entropies[j] = ent;
        out_result.cum_conf[j]  = cum;
        out_result.count        = j + 1u;
        ++out_result.opportunistic_steps;
        ++swept;

        if (pinned_out_->runner_up_tokens[j] >= 0) {
            out_result.forks.push_back(RunnerUpForkCandidate{
                j + 1u,
                pinned_out_->runner_up_tokens[j],
                pinned_out_->runner_up_delta_lp[j],
                pinned_out_->runner_up_bilinear[j]
            });
        }
    }
    return swept;
}

bool Dmtp5ConditionalGraphDrafter::draft_for_slot(
    uint32_t            slot_id,
    int32_t             anchor_token,
    const float*        h_target,
    const int32_t*      history_tokens,
    size_t              history_len,
    DraftHarvestResult& out_result
) {
    out_result = DraftHarvestResult{};
    if (slot_id >= cfg_.num_slots || slot_id >= kMaxRunningSlots) return false;

    const uint32_t policy_cap = std::clamp(policy_.recommended_steps(slot_id), 1u, 5u);

    // 1. Prompt-Lookup 8-gram Fast-Skip check
    std::vector<int32_t> lookup_toks;
    if (history_tokens != nullptr && history_len > cfg_.prompt_lookup_ngram &&
        find_prompt_lookup_match(
            history_tokens, history_len, cfg_.prompt_lookup_ngram, policy_cap, lookup_toks
        )) {
        // Still bind lazy slot store (with zero graph launch!)
        (void)bind_slot_store(slot_id, /*lazy=*/true);
        out_result.used_prompt_lookup = true;
        out_result.graph_launched     = false;
        out_result.count              = static_cast<uint32_t>(std::min<size_t>(lookup_toks.size(), 5u));
        float cum = 1.0f;
        for (uint32_t j = 0u; j < out_result.count; ++j) {
            cum *= 0.90f;
            out_result.tokens[j]    = lookup_toks[j];
            out_result.probs[j]     = 0.90f;
            out_result.entropies[j] = 0.25f;
            out_result.cum_conf[j]  = cum;
        }
        ++lookup_skips_;
        return true;
    }

    // 2. Single-launch Conditional Graph + dual-threshold host harvest
    if (!launch_conditional_graph(slot_id, anchor_token, h_target, policy_cap)) {
        return false;
    }
    (void)harvest_host(out_result);
    (void)draft_more(out_result);
    out_result.graph_launched = true;
    return out_result.count > 0u;
}

void Dmtp5ConditionalGraphDrafter::observe_verify_outcome(
    uint32_t slot_id,
    bool     used_lookup_skip,
    uint32_t drafted,
    uint32_t accepted,
    double   round_ms
) noexcept {
    policy_.observe_outcome(slot_id, used_lookup_skip, drafted, accepted, round_ms);
}

SpecTreePlan Dmtp5ConditionalGraphDrafter::build_litetree_from_harvest(
    int32_t                   committed_anchor_token,
    const DraftHarvestResult& harvest,
    const DcutPolicy&         policy
) const {
    std::array<int32_t, 5> toks{};
    std::array<float, 5>   ents{10.0f, 10.0f, 10.0f, 10.0f, 10.0f};
    std::array<float, 5>   bilin{};
    for (uint32_t j = 0u; j < std::min(harvest.count, 5u); ++j) {
        toks[j]  = harvest.tokens[j];
        ents[j]  = harvest.entropies[j];
        bilin[j] = std::log(std::max(harvest.probs[j], 1e-6f)) * 0.25f + 1.0f;
    }
    return build_dmtp5_litetree_plan(
        committed_anchor_token, toks, ents, bilin, harvest.forks, policy
    );
}

} // namespace strata::nemochonk
