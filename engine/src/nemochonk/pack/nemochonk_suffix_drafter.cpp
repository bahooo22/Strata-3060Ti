// pack: nemochonk_suffix_drafter.cpp
#include "nemochonk_suffix_drafter_part01.cuh"
            if (!ok || has_child(p, br.token_id) >= 0) continue;
            GraftSpec g{};
            g.token_id        = br.token_id;
            g.parent_node_idx = p;
            g.depth           = br.fork_depth;
            g.conf            = std::clamp(
                plan.nodes[static_cast<size_t>(p)].cumulative_conf * br.confidence,
                0.10f, 0.95f
            );
            grafts.push_back(g);
            break;
        }
    }

    if (grafts.empty()) return 0u;

    auto has_kept_child = [&](uint32_t idx, const std::vector<uint32_t>& dropped) -> bool {
        for (uint32_t u = 1u; u < plan.num_nodes; ++u) {
            if (u == idx) continue;
            if (std::find(dropped.begin(), dropped.end(), u) != dropped.end()) continue;
            if (plan.nodes[u].parent_idx == static_cast<int32_t>(idx)) return true;
        }
        return false;
    };

    // Pre-reserve target slots in strictly ascending slot index order so
    // chained grafts (`grafts[0] -> grafts[1]`) always satisfy `parent_idx < slot`.
    std::vector<uint32_t> target_slots;
    target_slots.reserve(grafts.size());

    // First consume any unused slots (< cap)
    uint32_t next_free = plan.num_nodes;
    while (target_slots.size() < grafts.size() && next_free < cap) {
        if (static_cast<int32_t>(next_free) > grafts[target_slots.size()].parent_node_idx) {
            target_slots.push_back(next_free);
        }
        ++next_free;
    }

    // If still short, collect replaceable low-confidence slots (prioritizing 6..7)
    // iterating downward so a child leaf (7) can be picked alongside its parent (6).
    if (target_slots.size() < grafts.size()) {
        std::vector<uint32_t> repl_slots;
        const size_t need = grafts.size() - target_slots.size();
        for (int pass = 0; pass < 2 && repl_slots.size() < need; ++pass) {
            const uint32_t lo = (pass == 0) ? std::min<uint32_t>(6u, cap) : 1u;
            for (int32_t s = static_cast<int32_t>(plan.num_nodes) - 1;
                 s >= static_cast<int32_t>(lo) && repl_slots.size() < need; --s) {
                const uint32_t su = static_cast<uint32_t>(s);
                if (std::find(repl_slots.begin(), repl_slots.end(), su) != repl_slots.end()) continue;
                if (plan.nodes[su].is_primary_chain && su < 6u) continue;
                if (has_kept_child(su, repl_slots)) continue;
                const bool acceptable = (pass == 0 && su >= 6u &&
                                         (!plan.nodes[su].is_primary_chain ||
                                          plan.nodes[su].cumulative_conf < grafts[0].conf)) ||
                                        (pass == 1 && plan.nodes[su].cumulative_conf < grafts[0].conf);
                if (acceptable) {
                    repl_slots.push_back(su);
                }
            }
        }
        std::sort(repl_slots.begin(), repl_slots.end());
        for (uint32_t su : repl_slots) {
            if (target_slots.size() < grafts.size()) {
                target_slots.push_back(su);
            }
        }
    }

    std::sort(target_slots.begin(), target_slots.end());

    uint32_t grafted_count = 0u;
    std::vector<int32_t> placed_slot(grafts.size(), -1);
    const size_t count_to_place = std::min(grafts.size(), target_slots.size());
    for (size_t gi = 0u; gi < count_to_place; ++gi) {
        const GraftSpec& g = grafts[gi];
        const int32_t resolved_parent = (g.parent_node_idx >= 0)
            ? g.parent_node_idx
            : placed_slot[static_cast<size_t>(-g.parent_node_idx - 1)];
        const uint32_t slot = target_slots[gi];
        if (resolved_parent < 0 || resolved_parent >= static_cast<int32_t>(slot)) break;

        if (slot >= plan.num_nodes) {
            plan.num_nodes = slot + 1u;
        }
        plan.nodes[slot] = SpecTreeNode{
            g.token_id, resolved_parent, g.depth, g.conf, false
        };
        placed_slot[gi] = static_cast<int32_t>(slot);
        ++grafted_count;
    }

    if (grafted_count > 0u) {
        finalize_spec_tree_masks_and_taps(plan);
    }
    return grafted_count;
}

SamStats SuffixAutomatonDrafter::stats() const noexcept {
    SamStats st{};
    st.tape_size             = tape_.size();
    st.num_states            = states_.size();
    st.num_transitions       = num_transitions_;
    st.total_tokens_extended = total_tokens_extended_;
    st.window_rebuilds       = window_rebuilds_;
    st.queries               = queries_;
    st.query_hits            = query_hits_;
    st.gpu_vram_bytes        = 0u;
    return st;
}

int32_t SuffixAutomatonDrafter::state_link(int32_t state) const noexcept {
    if (state < 0 || static_cast<size_t>(state) >= states_.size()) return -1;
    return states_[static_cast<size_t>(state)].link;
}

int32_t SuffixAutomatonDrafter::state_len(int32_t state) const noexcept {
    if (state < 0 || static_cast<size_t>(state) >= states_.size()) return -1;
    return states_[static_cast<size_t>(state)].len;
}

int32_t SuffixAutomatonDrafter::state_last_end_pos(int32_t state) const noexcept {
    if (state < 0 || static_cast<size_t>(state) >= states_.size()) return -1;
    return states_[static_cast<size_t>(state)].last_end_pos;
}

uint32_t SuffixAutomatonDrafter::state_hit_count(int32_t state) const noexcept {
    if (state < 0 || static_cast<size_t>(state) >= states_.size()) return 0u;
    return states_[static_cast<size_t>(state)].hit_count;
}

int32_t SuffixAutomatonDrafter::transition(int32_t state, int32_t tok) const noexcept {
    return get_trans(state, tok);
}

int32_t SuffixAutomatonDrafter::find_pattern_state(const int32_t* seq, uint32_t len) const noexcept {
    if (states_.empty()) return -1;
    int32_t cur = 0;
    for (uint32_t i = 0u; i < len; ++i) {
        cur = get_trans(cur, seq[i]);
        if (cur < 0) return -1;
    }
    return cur;
}

} // namespace strata::nemochonk
