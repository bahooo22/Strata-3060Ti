// pack: nemochonk_prefix_cache.cpp
#include "nemochonk_prefix_cache_part01.cuh"
#include "nemochonk_prefix_cache_part02.cuh"
    }

    return insert_snapshot_internal(tokens, num_tokens, std::move(snap), boundary, boundary_salt);
}

bool NemoChonkPrefixCache::insert_prefix_cow(
    const int32_t*         tokens,
    uint32_t               num_tokens,
    const GdpSlotState&    gdp_state,
    const CowDsaSlotState& cow_dsa_state,
    const float*           wide_streams,
    PrefixBoundaryKind     boundary,
    uint64_t               boundary_salt
) {
    auto snap = std::make_unique<PrefixSnapshot>();
    snap->token_len = num_tokens;
    capture_gdp_and_wide(cfg_, opts_, gdp_state, wide_streams, *snap);

    snap->dsa_layers.resize(cow_dsa_state.layers.size());
    for (size_t d = 0u; d < cow_dsa_state.layers.size(); ++d) {
        const CowDsaLayerCache& src = cow_dsa_state.layers[d];
        PrefixDsaLayerSnapshot& dst = snap->dsa_layers[d];
        dst.format           = src.format;
        dst.head_dim         = src.head_dim;
        dst.idx_dim          = src.idx_dim;
        dst.len              = src.len;
        dst.vram_page_budget = src.vram_page_budget;
        dst.pages            = src.pages; // Zero-copy CoW shared_ptr assignment
    }

    return insert_snapshot_internal(tokens, num_tokens, std::move(snap), boundary, boundary_salt);
}

bool NemoChonkPrefixCache::insert_from_slot(
    const int32_t*        tokens,
    uint32_t              num_tokens,
    const BatchSlotState& slot,
    PrefixBoundaryKind    boundary,
    uint64_t              boundary_salt
) {
    const float* wide_ptr = slot.streams_cur.empty() ? nullptr : slot.streams_cur.data();
    return insert_prefix(tokens, num_tokens, slot.gdp, slot.dsa, wide_ptr, boundary, boundary_salt);
}

PrefixLookupResult NemoChonkPrefixCache::lookup_longest_prefix(
    const int32_t* tokens,
    uint32_t       num_tokens,
    uint32_t       max_match_tokens,
    uint64_t       boundary_salt
) {
    ++stats_.lookups;
    PrefixLookupResult res{};
    if (tokens == nullptr || num_tokens == 0u || max_match_tokens == 0u) {
        return res;
    }

    const uint32_t limit = std::min(num_tokens, max_match_tokens);
    uint64_t cur_id   = 0ull;
    uint32_t pos      = 0u;
    uint32_t blocks   = 0u;
    PrefixChainHash cur_hash = init_prefix_chain_hash(boundary_salt);
    std::vector<uint64_t> matched_snaps;

    while (pos < limit) {
        auto nit = nodes_.find(cur_id);
        if (nit == nodes_.end()) break;
        const RadixNode& cur = nit->second;

        auto chit = cur.children.find(tokens[pos]);
        if (chit == cur.children.end()) break;

        const RadixNode& child = nodes_.at(chit->second);
        const uint32_t edge_len = static_cast<uint32_t>(child.edge_tokens.size());
        if (pos + edge_len > limit) break;

        bool eq = true;
        for (uint32_t i = 0u; i < edge_len; ++i) {
            if (child.edge_tokens[i] != tokens[pos + i]) {
                eq = false;
                break;
            }
        }
        if (!eq) break;

        const PrefixChainHash next_hash =
            advance_prefix_chain_hash(cur_hash, child.edge_tokens.data(), edge_len, boundary_salt);
        if (child.boundary_salt == boundary_salt && next_hash != child.chain_hash) {
            break;
        }

        pos      += edge_len;
        cur_hash  = next_hash;
        cur_id    = child.id;
        ++blocks;

        if (child.has_snapshot && child.boundary_salt == boundary_salt) {
            res.hit            = true;
            res.matched_tokens = pos;
            res.matched_blocks = blocks;
            res.matched_hash   = cur_hash;
            res.boundary_kind  = child.boundary_kind;
            res.node_id        = child.id;
            matched_snaps.push_back(child.id);
        }
    }

    if (res.hit) {
        ++stats_.hits;
        for (uint64_t sid : matched_snaps) {
            touch_lru(sid);
        }
    }
    return res;
}

bool NemoChonkPrefixCache::restore_state(
    const PrefixLookupResult& match,
    GdpSlotState&             dst_gdp,
    DsaSlotState&             dst_dsa,
    std::vector<float>*       dst_wide_streams,
    uint32_t*                 dst_seq_pos
) const {
    if (!match.hit) return false;
    auto it = nodes_.find(match.node_id);
    if (it == nodes_.end() || !it->second.has_snapshot || !it->second.snapshot) return false;

    const PrefixSnapshot& snap = *it->second.snapshot;
    restore_gdp_and_wide(snap, dst_gdp, dst_wide_streams);

    dst_dsa.layers.resize(snap.dsa_layers.size());
    for (size_t d = 0u; d < snap.dsa_layers.size(); ++d) {
        const PrefixDsaLayerSnapshot& src = snap.dsa_layers[d];
        DsaKvCache& dst = dst_dsa.layers[d];
        dst.format           = src.format;
        dst.head_dim         = src.head_dim;
        dst.idx_dim          = src.idx_dim;
        dst.len              = src.len;
        dst.vram_page_budget = src.vram_page_budget;
        dst.pages.resize(src.pages.size());
        for (size_t p = 0u; p < src.pages.size(); ++p) {
            if (src.pages[p] != nullptr) {
                dst.pages[p] = *src.pages[p];
                dst.pages[p].in_host_ring = (src.vram_page_budget > 0u) && (p >= src.vram_page_budget);
            }
        }
    }

    if (dst_seq_pos != nullptr) {
        *dst_seq_pos = snap.token_len;
    }
    return true;
}

bool NemoChonkPrefixCache::restore_cow_state(
    const PrefixLookupResult& match,
    GdpSlotState&             dst_gdp,
    CowDsaSlotState&          dst_cow_dsa,
    std::vector<float>*       dst_wide_streams,
    uint32_t*                 dst_seq_pos
) const {
    if (!match.hit) return false;
    auto it = nodes_.find(match.node_id);
    if (it == nodes_.end() || !it->second.has_snapshot || !it->second.snapshot) return false;

    const PrefixSnapshot& snap = *it->second.snapshot;
    restore_gdp_and_wide(snap, dst_gdp, dst_wide_streams);

    dst_cow_dsa.layers.resize(snap.dsa_layers.size());
    for (size_t d = 0u; d < snap.dsa_layers.size(); ++d) {
        const PrefixDsaLayerSnapshot& src = snap.dsa_layers[d];
        CowDsaLayerCache& dst = dst_cow_dsa.layers[d];
        dst.format           = src.format;
        dst.head_dim         = src.head_dim;
        dst.idx_dim          = src.idx_dim;
        dst.len              = src.len;
        dst.vram_page_budget = src.vram_page_budget;
        dst.pages            = src.pages; // Zero-copy CoW share
        dst.owned_tail.reset();
    }

    if (dst_seq_pos != nullptr) {
        *dst_seq_pos = snap.token_len;
    }
    return true;
}

bool NemoChonkPrefixCache::restore_to_slot(const PrefixLookupResult& match, BatchSlotState& dst_slot) const {
    return restore_state(match, dst_slot.gdp, dst_slot.dsa, &dst_slot.streams_cur, &dst_slot.seq_pos);
}

bool NemoChonkPrefixCache::erase_node(uint64_t node_id) {
    if (node_id == 0ull) return false;
    auto it = nodes_.find(node_id);
    if (it == nodes_.end()) return false;
    if (!it->second.has_snapshot && !it->second.children.empty()) return false;
    if (it->second.has_snapshot) {
        release_node_snapshot(it->second);
    }
    prune_empty_ancestors(node_id);
    return true;
}

} // namespace strata::nemochonk
