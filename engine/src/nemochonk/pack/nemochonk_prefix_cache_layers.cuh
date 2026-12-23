// pack: nemochonk_prefix_cache_layers.cuh - part 02 of the nemochonk_prefix_cache split. CowDsaLayerCache: init/reset/materialize/append
// -----------------------------------------------------------------------------
uint64_t dsa_kv_page_payload_bytes(const DsaKvPage& page) noexcept {
    return static_cast<uint64_t>(page.k_fp8.size()) +
           static_cast<uint64_t>(page.v_fp8.size()) +
           static_cast<uint64_t>(page.k_i8.size()) +
           static_cast<uint64_t>(page.v_i4.size()) +
           static_cast<uint64_t>(page.k_scales_f16.size()) * sizeof(uint16_t) +
           static_cast<uint64_t>(page.v_scales_f16.size()) * sizeof(uint16_t) +
           static_cast<uint64_t>(page.k_bf16.size()) * sizeof(uint16_t) +
           static_cast<uint64_t>(page.v_bf16.size()) * sizeof(uint16_t) +
           static_cast<uint64_t>(page.ik_fp8.size()) +
           static_cast<uint64_t>(page.ik_env_min.size()) +
           static_cast<uint64_t>(page.ik_env_max.size());
}

void CowDsaLayerCache::init(KvCacheFormat fmt, uint32_t hd, uint32_t idxd, uint32_t page_budget) {
    format           = fmt;
    head_dim         = hd;
    idx_dim          = idxd;
    vram_page_budget = page_budget;
    len              = 0u;
    pages.clear();
    owned_tail.reset();
}

void CowDsaLayerCache::reset() noexcept {
    len = 0u;
    pages.clear();
    owned_tail.reset();
}

void CowDsaLayerCache::init_from_dsa_kv_cache(const DsaKvCache& src) {
    format           = src.format;
    head_dim         = src.head_dim;
    idx_dim          = src.idx_dim;
    vram_page_budget = src.vram_page_budget;
    len              = src.len;
    pages.clear();
    pages.reserve(src.pages.size());
    owned_tail.reset();
    for (size_t i = 0u; i < src.pages.size(); ++i) {
        auto p = std::make_shared<DsaKvPage>(src.pages[i]);
        pages.push_back(p);
        if (i + 1u == src.pages.size()) {
            owned_tail = std::move(p);
        }
    }
}

void CowDsaLayerCache::materialize_to_dsa_kv_cache(DsaKvCache& dst) const {
    dst.format           = format;
    dst.head_dim         = head_dim;
    dst.idx_dim          = idx_dim;
    dst.vram_page_budget = vram_page_budget;
    dst.len              = len;
    dst.pages.resize(pages.size());
    for (size_t i = 0u; i < pages.size(); ++i) {
        if (pages[i] != nullptr) {
            dst.pages[i] = *pages[i];
            dst.pages[i].in_host_ring = (vram_page_budget > 0u) && (i >= vram_page_budget);
        }
    }
}

void CowDsaLayerCache::append_token(const float* k_f32, const float* v_f32, const float* ik_f32) {
    const uint32_t p_idx = len / kDsaKvPageTokens;
    const uint32_t t_idx = len % kDsaKvPageTokens;

    if (p_idx >= pages.size()) {
        const bool spill = (vram_page_budget > 0u) && (p_idx >= vram_page_budget);
        auto p = std::make_shared<DsaKvPage>();
        allocate_cow_kv_page(*p, format, head_dim, idx_dim, spill);
        owned_tail = p;
        pages.push_back(std::move(p));
    } else {
        const bool uniquely_owned =
            (owned_tail != nullptr) &&
            (pages[p_idx].get() == owned_tail.get()) &&
            (pages[p_idx].use_count() == 2L);
        if (!uniquely_owned) {
            auto cloned = std::make_shared<DsaKvPage>(*pages[p_idx]);
            owned_tail   = cloned;
            pages[p_idx] = std::move(cloned);
        }
    }

    write_token_to_kv_page(*owned_tail, format, head_dim, idx_dim, t_idx, k_f32, v_f32, ik_f32);
    ++len;
}

void CowDsaLayerCache::truncate(uint32_t new_len) {
    if (new_len >= len) return;
    len = new_len;
    const uint32_t need_pages = (new_len + kDsaKvPageTokens - 1u) / kDsaKvPageTokens;
    if (need_pages < pages.size()) {
        pages.resize(need_pages);
        owned_tail.reset();
    }
    if (!pages.empty() && new_len > 0u) {
        const uint32_t rem  = new_len % kDsaKvPageTokens;
        const uint32_t used = (rem == 0u) ? kDsaKvPageTokens : rem;
        if (pages.back()->used_tokens != used) {
            const bool uniquely_owned =
                (owned_tail != nullptr) &&
                (pages.back().get() == owned_tail.get()) &&
                (pages.back().use_count() == 2L);
            if (!uniquely_owned) {
                auto cloned  = std::make_shared<DsaKvPage>(*pages.back());
                owned_tail   = cloned;
                pages.back() = std::move(cloned);
            }
            owned_tail->used_tokens = used;
            recompute_page_ik_envelope(*owned_tail, idx_dim);
        }
    }
}

CowDsaLayerCache CowDsaLayerCache::fork() const {
    CowDsaLayerCache copy;
    copy.format           = format;
    copy.head_dim         = head_dim;
    copy.idx_dim          = idx_dim;
    copy.len              = len;
    copy.vram_page_budget = vram_page_budget;
    copy.pages            = pages;
    copy.owned_tail.reset();
    return copy;
}

void CowDsaSlotState::init(const ModelConfig& cfg, KvCacheFormat fmt, uint32_t vram_page_budget) {
    layers.resize(cfg.n_dsa_layers);
    for (auto& l : layers) {
        l.init(fmt, cfg.dsa_head_dim, cfg.dsa_idx_dim, vram_page_budget);
    }
}

void CowDsaSlotState::reset() noexcept {
    for (auto& l : layers) l.reset();
}

void CowDsaSlotState::init_from_dsa_slot(const DsaSlotState& src) {
    layers.resize(src.layers.size());
    for (size_t i = 0u; i < src.layers.size(); ++i) {
        layers[i].init_from_dsa_kv_cache(src.layers[i]);
    }
}

void CowDsaSlotState::materialize_to_dsa_slot(DsaSlotState& dst) const {
    dst.layers.resize(layers.size());
    for (size_t i = 0u; i < layers.size(); ++i) {
        layers[i].materialize_to_dsa_kv_cache(dst.layers[i]);
    }
}

void CowDsaSlotState::append_token(
    uint32_t     dsa_layer_idx,
    const float* k_f32,
    const float* v_f32,
    const float* ik_f32
) {
    if (dsa_layer_idx < layers.size()) {
        layers[dsa_layer_idx].append_token(k_f32, v_f32, ik_f32);
    }
}

void CowDsaSlotState::truncate(uint32_t new_len) {
    for (auto& l : layers) l.truncate(new_len);
}

CowDsaSlotState CowDsaSlotState::fork() const {
    CowDsaSlotState out;
    out.layers.reserve(layers.size());
    for (const auto& l : layers) {
        out.layers.push_back(l.fork());
    }
    return out;
}

// -----------------------------------------------------------------------------
// 3. Snapshot Byte Accounting
// -----------------------------------------------------------------------------
uint64_t PrefixGdpLayerSnapshot::byte_size() const noexcept {
    if (fp32_exact) {
        return (static_cast<uint64_t>(s_f32.size()) + static_cast<uint64_t>(conv_f32.size())) * sizeof(float);
    }
    return (static_cast<uint64_t>(s_bf16.size()) + static_cast<uint64_t>(conv_bf16.size())) * sizeof(uint16_t);
}

uint64_t PrefixSnapshot::gdp_bytes() const noexcept {
    uint64_t total = 0ull;
    for (const auto& g : gdp_layers) {
        total += g.byte_size();
    }
    return total;
}

uint64_t PrefixSnapshot::wide_bytes() const noexcept {
    if (fp32_exact) {
        return static_cast<uint64_t>(wide_f32.size()) * sizeof(float);
    }
    return static_cast<uint64_t>(wide_bf16.size()) * sizeof(uint16_t);
}

// -----------------------------------------------------------------------------
// 4. `NemoChonkPrefixCache` Implementation
// -----------------------------------------------------------------------------
NemoChonkPrefixCache::NemoChonkPrefixCache(const ModelConfig& cfg, const PrefixCacheOptions& opts) {
    configure(cfg, opts);
}

void NemoChonkPrefixCache::configure(const ModelConfig& cfg, const PrefixCacheOptions& opts) {
    cfg_  = cfg;
    opts_ = opts;
    if (opts_.page_tokens == 0u) {
        opts_.page_tokens = 64u;
    }
    clear();
}

void NemoChonkPrefixCache::clear() noexcept {
    nodes_.clear();
    lru_order_.clear();
    live_kv_pages_.clear();
    next_node_id_ = 1ull;

    stats_ = PrefixCacheStats{};
    stats_.max_ram_bytes = opts_.max_ram_bytes;
    ensure_root();
}

void NemoChonkPrefixCache::ensure_root() {
    if (nodes_.find(0ull) != nodes_.end()) return;
    RadixNode root{};
    root.id         = 0ull;
    root.parent_id  = 0ull;
    root.chain_hash = init_prefix_chain_hash(0ull);
    nodes_.emplace(0ull, std::move(root));
    stats_.num_nodes = nodes_.size();
}

bool NemoChonkPrefixCache::is_checkpoint_position(
    uint32_t                     token_pos,
    const std::vector<uint32_t>& turn_boundaries
) const noexcept {
    if (token_pos == 0u) return false;
    if ((token_pos % opts_.page_tokens) == 0u) return true;
    return std::find(turn_boundaries.begin(), turn_boundaries.end(), token_pos) != turn_boundaries.end();
}

uint64_t NemoChonkPrefixCache::estimate_snapshot_bytes(
    const ModelConfig& cfg,
    KvCacheFormat      kv_fmt,
    uint32_t           kv_tokens,
    bool               store_fp32_exact,
    bool               store_wide_residual
) noexcept {
    const uint64_t elem_b = store_fp32_exact ? sizeof(float) : sizeof(uint16_t);
    const uint64_t gdp_s  = static_cast<uint64_t>(cfg.n_gdp_layers) * cfg.gdp_heads * cfg.gdp_dv * cfg.gdp_dk;
    const uint64_t gdp_c  = static_cast<uint64_t>(cfg.n_gdp_layers) * cfg.gdp_conv_channels() * 3ull;
    const uint64_t gdp_b  = (gdp_s + gdp_c) * elem_b;
    const uint64_t wide_b = store_wide_residual ? (static_cast<uint64_t>(3u) * cfg.dim * elem_b) : 0ull;
    const uint64_t n_pg   = (kv_tokens + kDsaKvPageTokens - 1u) / kDsaKvPageTokens;
    const uint64_t kv_b   = static_cast<uint64_t>(cfg.n_dsa_layers) * n_pg * kDsaKvPageTokens *
                            dsa_layer_bytes_per_token(kv_fmt, cfg.dsa_head_dim, cfg.dsa_idx_dim);
    return gdp_b + wide_b + kv_b;
}

void NemoChonkPrefixCache::touch_lru(uint64_t node_id) {
    auto it = nodes_.find(node_id);
    if (it == nodes_.end() || !it->second.has_snapshot) return;
    lru_order_.erase(it->second.lru_it);
    lru_order_.push_front(node_id);
    it->second.lru_it = lru_order_.begin();
}

void NemoChonkPrefixCache::register_snapshot_bytes(const PrefixSnapshot& snap) {
    const uint64_t gb = snap.gdp_bytes();
    const uint64_t wb = snap.wide_bytes();
    stats_.gdp_snapshot_bytes  += gb;
    stats_.wide_snapshot_bytes += wb;

    for (const auto& dl : snap.dsa_layers) {
        for (const auto& p : dl.pages) {
            if (!p) continue;
            const DsaKvPage* raw = p.get();
            auto it = live_kv_pages_.find(raw);
            if (it == live_kv_pages_.end()) {
                const uint64_t pb = dsa_kv_page_payload_bytes(*raw);
                live_kv_pages_.emplace(raw, TrackedKvPage{p, pb, 1ull});
                stats_.kv_unique_page_bytes += pb;
            } else {
                ++it->second.ref_count;
            }
        }
    }

    stats_.num_unique_kv_pages = live_kv_pages_.size();
    stats_.current_ram_bytes =
        stats_.gdp_snapshot_bytes + stats_.wide_snapshot_bytes + stats_.kv_unique_page_bytes;
}

void NemoChonkPrefixCache::unregister_snapshot_bytes(const PrefixSnapshot& snap) {
    const uint64_t gb = snap.gdp_bytes();
    const uint64_t wb = snap.wide_bytes();
    stats_.gdp_snapshot_bytes  = (stats_.gdp_snapshot_bytes >= gb) ? (stats_.gdp_snapshot_bytes - gb) : 0ull;
    stats_.wide_snapshot_bytes = (stats_.wide_snapshot_bytes >= wb) ? (stats_.wide_snapshot_bytes - wb) : 0ull;

    for (const auto& dl : snap.dsa_layers) {
        for (const auto& p : dl.pages) {
            if (!p) continue;
            auto it = live_kv_pages_.find(p.get());
            if (it != live_kv_pages_.end()) {
                if (it->second.ref_count <= 1ull) {
                    const uint64_t pb = it->second.bytes;
                    stats_.kv_unique_page_bytes =
                        (stats_.kv_unique_page_bytes >= pb) ? (stats_.kv_unique_page_bytes - pb) : 0ull;
                    live_kv_pages_.erase(it);
                } else {
                    --it->second.ref_count;
                }
            }
        }
    }

    stats_.num_unique_kv_pages = live_kv_pages_.size();
    stats_.current_ram_bytes =
        stats_.gdp_snapshot_bytes + stats_.wide_snapshot_bytes + stats_.kv_unique_page_bytes;
}

uint64_t NemoChonkPrefixCache::estimate_delta_bytes(
    const PrefixSnapshot& new_snap,
    const PrefixSnapshot* replacing_snap
) const noexcept {
    (void)replacing_snap;
    uint64_t delta = new_snap.gdp_bytes() + new_snap.wide_bytes();
    std::unordered_set<const DsaKvPage*> seen_new;
    for (const auto& dl : new_snap.dsa_layers) {
        for (const auto& p : dl.pages) {
            if (!p) continue;
            const DsaKvPage* raw = p.get();
            if (live_kv_pages_.find(raw) == live_kv_pages_.end() && seen_new.insert(raw).second) {
                delta += dsa_kv_page_payload_bytes(*raw);
            }
        }
    }
    return delta;
}

void NemoChonkPrefixCache::release_node_snapshot(RadixNode& node) {
    if (!node.has_snapshot) return;
    lru_order_.erase(node.lru_it);
    if (node.snapshot != nullptr) {
        unregister_snapshot_bytes(*node.snapshot);
        node.snapshot.reset();
    }
    node.has_snapshot = false;
    if (stats_.num_snapshots > 0u) {
        --stats_.num_snapshots;
    }
}

void NemoChonkPrefixCache::prune_empty_ancestors(uint64_t start_node_id) {
    uint64_t cur = start_node_id;
    while (cur != 0ull) {
        auto it = nodes_.find(cur);
        if (it == nodes_.end()) break;
        RadixNode& nd = it->second;
        if (nd.has_snapshot || !nd.children.empty() || nd.edge_tokens.empty()) {
            break;
        }
        const uint64_t parent_id  = nd.parent_id;
        const int32_t  first_tok  = nd.edge_tokens[0];
        auto           pit        = nodes_.find(parent_id);
        if (pit != nodes_.end()) {
            pit->second.children.erase(first_tok);
        }
        nodes_.erase(it);
        cur = parent_id;
    }
    stats_.num_nodes = nodes_.size();
}

bool NemoChonkPrefixCache::evict_one_lru() {
    if (lru_order_.empty()) return false;
    const uint64_t victim_id = lru_order_.back();
    auto it = nodes_.find(victim_id);
    if (it == nodes_.end()) {
        lru_order_.pop_back();
        return true;
    }
    release_node_snapshot(it->second);
    prune_empty_ancestors(victim_id);
    ++stats_.evictions;
    return true;
}

bool NemoChonkPrefixCache::insert_snapshot_internal(
    const int32_t*                  tokens,
    uint32_t                        num_tokens,
    std::unique_ptr<PrefixSnapshot> snap,
    PrefixBoundaryKind              boundary,
    uint64_t                        boundary_salt
) {
    ensure_root();
    if (tokens == nullptr || num_tokens == 0u || !snap) return false;
    if (opts_.strict_boundary_only &&
        boundary == PrefixBoundaryKind::Page64 &&
        (num_tokens % opts_.page_tokens) != 0u) {
        return false;
    }

    // Reject snapshots whose intrinsic size exceeds the entire budget
    uint64_t intrinsic_bytes = snap->gdp_bytes() + snap->wide_bytes();
    {
        std::unordered_set<const DsaKvPage*> uniq;
        for (const auto& dl : snap->dsa_layers) {
            for (const auto& p : dl.pages) {
                if (p && uniq.insert(p.get()).second) {
                    intrinsic_bytes += dsa_kv_page_payload_bytes(*p);
                }
            }
        }
    }
    if (intrinsic_bytes > opts_.max_ram_bytes) {
        return false;
    }

    // Walk Radix tree to locate or create target node at `num_tokens`, collecting ancestor snapshots
    std::vector<uint64_t> ancestor_snap_ids;
    uint64_t cur_id   = 0ull;
    uint32_t pos      = 0u;
    PrefixChainHash cur_hash = init_prefix_chain_hash(boundary_salt);
    uint64_t target_id = 0ull;

    while (pos < num_tokens) {
        RadixNode& cur = nodes_.at(cur_id);
        if (cur.has_snapshot && cur.boundary_salt == boundary_salt) {
            ancestor_snap_ids.push_back(cur_id);
        }

        const int32_t first_tok = tokens[pos];
        auto ch_it = cur.children.find(first_tok);
        if (ch_it == cur.children.end()) {
            const uint64_t new_id = next_node_id_++;
            RadixNode leaf{};
            leaf.id            = new_id;
            leaf.parent_id     = cur_id;
            leaf.edge_tokens.assign(tokens + pos, tokens + num_tokens);
            leaf.total_tokens  = num_tokens;
            leaf.boundary_salt = boundary_salt;
            leaf.boundary_kind = boundary;
            leaf.chain_hash    = advance_prefix_chain_hash(cur_hash, leaf.edge_tokens.data(), leaf.edge_tokens.size(), boundary_salt);
            cur.children.emplace(first_tok, new_id);
            nodes_.emplace(new_id, std::move(leaf));
            target_id = new_id;
            pos       = num_tokens;
            break;
        }

        const uint64_t child_id = ch_it->second;
        RadixNode& child = nodes_.at(child_id);
        const uint32_t edge_len = static_cast<uint32_t>(child.edge_tokens.size());
        const uint32_t rem      = num_tokens - pos;
        const uint32_t max_cmp  = std::min(edge_len, rem);
        uint32_t common = 0u;
        while (common < max_cmp && child.edge_tokens[common] == tokens[pos + common]) {
            ++common;
        }

        if (common == edge_len) {
            pos      += common;
            cur_hash  = advance_prefix_chain_hash(cur_hash, child.edge_tokens.data(), common, boundary_salt);
            cur_id    = child_id;
            if (pos == num_tokens) {
                target_id = child_id;
                break;
            }
            continue;
        }

        // Split `child` at `common`
        const uint64_t mid_id = next_node_id_++;
        RadixNode mid{};
        mid.id            = mid_id;
        mid.parent_id     = cur_id;
        mid.edge_tokens.assign(child.edge_tokens.begin(), child.edge_tokens.begin() + common);
        mid.total_tokens  = pos + common;
        mid.boundary_salt = boundary_salt;
        mid.chain_hash    = advance_prefix_chain_hash(cur_hash, mid.edge_tokens.data(), common, boundary_salt);

        child.edge_tokens.erase(child.edge_tokens.begin(), child.edge_tokens.begin() + common);
        child.parent_id = mid_id;
        mid.children.emplace(child.edge_tokens[0], child_id);
        cur.children[first_tok] = mid_id;
        nodes_.emplace(mid_id, std::move(mid));

        if (pos + common == num_tokens) {
            target_id = mid_id;
        } else {
            const uint64_t leaf_id = next_node_id_++;
            RadixNode leaf{};
            leaf.id            = leaf_id;
            leaf.parent_id     = mid_id;
            leaf.edge_tokens.assign(tokens + pos + common, tokens + num_tokens);
            leaf.total_tokens  = num_tokens;
            leaf.boundary_salt = boundary_salt;
            leaf.boundary_kind = boundary;
            leaf.chain_hash    = advance_prefix_chain_hash(
                nodes_.at(mid_id).chain_hash, leaf.edge_tokens.data(), leaf.edge_tokens.size(), boundary_salt
            );
            nodes_.at(mid_id).children.emplace(leaf.edge_tokens[0], leaf_id);
            nodes_.emplace(leaf_id, std::move(leaf));
            target_id = leaf_id;
        }
        break;
    }

    // Deduplicate full 16-token DSA KV pages with ancestor snapshots for CoW sharing
    for (uint64_t anc_id : ancestor_snap_ids) {
        auto ait = nodes_.find(anc_id);
        if (ait == nodes_.end() || !ait->second.has_snapshot || !ait->second.snapshot) continue;
        const PrefixSnapshot& anc_snap = *ait->second.snapshot;
        const size_t n_layers = std::min(snap->dsa_layers.size(), anc_snap.dsa_layers.size());
        for (size_t d = 0u; d < n_layers; ++d) {
            auto& dst_dl = snap->dsa_layers[d];
            const auto& anc_dl = anc_snap.dsa_layers[d];
            if (dst_dl.format != anc_dl.format || dst_dl.head_dim != anc_dl.head_dim || dst_dl.idx_dim != anc_dl.idx_dim) {
                continue;
            }
            const uint32_t full_anc_pages = anc_dl.len / kDsaKvPageTokens;
            const size_t   n_cmp = std::min<size_t>(full_anc_pages, std::min(dst_dl.pages.size(), anc_dl.pages.size()));
            for (size_t p = 0u; p < n_cmp; ++p) {
                if (dst_dl.pages[p] == anc_dl.pages[p]) {
                    ++stats_.cow_shared_page_reuse;
                } else if (dst_dl.pages[p] && anc_dl.pages[p] &&
                           dsa_kv_page_equal(*dst_dl.pages[p], *anc_dl.pages[p])) {
                    dst_dl.pages[p] = anc_dl.pages[p];
                    ++stats_.cow_shared_page_reuse;
                }
            }
        }
    }

    RadixNode& target = nodes_.at(target_id);
    if (target.has_snapshot) {
        release_node_snapshot(target);
    }

    uint64_t needed_delta = estimate_delta_bytes(*snap, nullptr);
    while (stats_.current_ram_bytes + needed_delta > opts_.max_ram_bytes && !lru_order_.empty()) {
        if (!evict_one_lru()) break;
        needed_delta = estimate_delta_bytes(*snap, nullptr);
    }

    if (stats_.current_ram_bytes + needed_delta > opts_.max_ram_bytes) {
        prune_empty_ancestors(target_id);
        return false;
    }

    RadixNode& target_ref = nodes_.at(target_id);
    target_ref.boundary_kind = boundary;
    target_ref.boundary_salt = boundary_salt;
    target_ref.has_snapshot  = true;
    target_ref.snapshot      = std::move(snap);
    register_snapshot_bytes(*target_ref.snapshot);
    lru_order_.push_front(target_id);
    target_ref.lru_it = lru_order_.begin();
    ++stats_.num_snapshots;
    ++stats_.inserts;
    stats_.num_nodes = nodes_.size();
    return true;
}

bool NemoChonkPrefixCache::insert_prefix(
    const int32_t*      tokens,
    uint32_t            num_tokens,
    const GdpSlotState& gdp_state,
    const DsaSlotState& dsa_state,
    const float*        wide_streams,
    PrefixBoundaryKind  boundary,
    uint64_t            boundary_salt
) {
    auto snap = std::make_unique<PrefixSnapshot>();
    snap->token_len = num_tokens;
    capture_gdp_and_wide(cfg_, opts_, gdp_state, wide_streams, *snap);

    snap->dsa_layers.resize(dsa_state.layers.size());
    for (size_t d = 0u; d < dsa_state.layers.size(); ++d) {
        const DsaKvCache& src = dsa_state.layers[d];
        PrefixDsaLayerSnapshot& dst = snap->dsa_layers[d];
        dst.format           = src.format;
        dst.head_dim         = src.head_dim;
        dst.idx_dim          = src.idx_dim;
        dst.len              = src.len;
        dst.vram_page_budget = src.vram_page_budget;
        dst.pages.reserve(src.pages.size());
        for (const DsaKvPage& pg : src.pages) {
            dst.pages.push_back(std::make_shared<const DsaKvPage>(pg));
        }
