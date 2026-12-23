// pack: nemochonk_file_census.cuh - part 02 of the nemochonk_file split. trunk census: infer config, shapes, manifest data, trunk aliases
struct RealTrunkCensus {
    uint32_t n_gdp     = 0;
    uint32_t n_dsa     = 0;
    uint32_t n_dense   = 0;
    uint32_t n_moe     = 0; // count of `router_biases` tensors (any stem)
    uint32_t n_experts = 0; // router_biases length
    std::vector<uint32_t> gdp_lids, dsa_lids, dense_lids, moe_lids, all_lids;
};

// Fills ModelConfig defaults from the real pack's trunk tensor names and shapes. The real
// manifests carry no `vocab_size` / `dim` / head counts: they follow from the tensors
// (tok_embeddings [V, D], decay.A_log [H], w_conv1d [C, K], wq/wk, indexer, ffn, experts).
// Manifest keys, when present, still override these values afterwards.
RealTrunkCensus infer_config_from_trunk(const std::vector<TrunkTensorMeta>& trunk, ModelConfig& cfg) {
    RealTrunkCensus c{};
    const TrunkTensorMeta* emb = nullptr;
    const TrunkTensorMeta* out = nullptr;
    uint64_t dsa_q_rows = 0;
    auto add_lid = [](std::vector<uint32_t>& v, uint32_t lid) {
        if (std::find(v.begin(), v.end(), lid) == v.end()) v.push_back(lid);
    };
    for (const auto& t : trunk) {
        std::string nm = t.name;
        if (nm.rfind("model.", 0) == 0) nm = nm.substr(6u);
        if (nm == "tok_embeddings.weight" && t.shape.size() == 2u) { emb = &t; continue; }
        if (nm == "output.weight" && t.shape.size() == 2u) { out = &t; continue; }
        std::string stem, suffix;
        uint32_t lid = 0;
        if (!split_layer_tensor_name(t.name, stem, lid, suffix)) continue;
        const uint64_t d0 = t.shape.empty() ? 0ull : t.shape[0];
        const uint64_t d1 = t.shape.size() >= 2u ? t.shape[1] : 0ull;
        if (suffix == "router_biases") {
            ++c.n_moe;
            c.n_experts = static_cast<uint32_t>(d0);
            if (stem == "layers") add_lid(c.moe_lids, lid);
        }
        if (stem != "layers") continue;
        add_lid(c.all_lids, lid);
        if (suffix == "attention.w_gdp_in.weight") { ++c.n_gdp; add_lid(c.gdp_lids, lid); }
        else if (suffix == "attention.decay.A_log" && d0 > 0) { cfg.gdp_heads = static_cast<uint32_t>(d0); }
        else if (suffix == "attention.w_conv1d.weight" && d1 > 0) { cfg.gdp_conv_kernel = static_cast<uint32_t>(d1); }
        else if (suffix == "attention.wq.weight") { ++c.n_dsa; add_lid(c.dsa_lids, lid); dsa_q_rows = d0; }
        else if (suffix == "attention.wk.weight" && d0 > 0) { cfg.dsa_head_dim = static_cast<uint32_t>(d0); }
        else if (suffix == "attention.indexer.wk.weight" && d0 > 0) { cfg.dsa_idx_dim = static_cast<uint32_t>(d0); }
        else if (suffix == "attention.indexer.weights_proj.weight" && d0 > 0) { cfg.dsa_idx_heads = static_cast<uint32_t>(d0); }
        else if (suffix == "ffn.ffn.w1.weight") { ++c.n_dense; add_lid(c.dense_lids, lid); if (d0 > 0) cfg.dense_hidden_dim = static_cast<uint32_t>(d0); }
        else if (suffix == "shared_experts.w1.weight" && d0 > 0) { cfg.shared_hidden_dim = static_cast<uint32_t>(d0); }
        else if (suffix == "routed_expert_down_proj.weight" && d0 > 0) { cfg.latent_dim = static_cast<uint32_t>(d0); }
    }
    if (!emb) emb = out;
    if (emb) {
        cfg.vocab_size = static_cast<uint32_t>(emb->shape[0]);
        cfg.dim        = static_cast<uint32_t>(emb->shape[1]);
    }
    if (c.n_dsa > 0u && cfg.dsa_head_dim > 0u && dsa_q_rows > 0u) {
        cfg.dsa_q_heads       = static_cast<uint32_t>(dsa_q_rows / cfg.dsa_head_dim);
        cfg.dsa_kv_latent_dim = 2u * cfg.dsa_head_dim;
    }
    if (c.n_gdp > 0u || c.n_dsa > 0u) {
        cfg.n_gdp_layers   = c.n_gdp;
        cfg.n_dsa_layers   = c.n_dsa;
        cfg.n_dense_layers = c.n_dense;
        cfg.n_logical_sublayers = c.n_gdp + c.n_dsa + c.n_dense + c.n_moe;
    }
    return c;
}

// Real-pack tensor suffix -> engine-internal suffix (see NemoChonkModelWeights::set_trunk_tensor).
const char* engine_suffix_for(const std::string& suffix, MixerKind mixer) noexcept {
    struct Map { const char* real; const char* eng; };
    static constexpr Map kCommon[] = {
        {"attention_norm.weight", "attn_norm"},
        {"ffn_norm.weight", "ffn_norm"},
        {"ffn.ffn.w1.weight", "dense.w1"},
        {"ffn.ffn.w2.weight", "dense.w2"},
        {"gate.weight", "moe.gate"},
        {"router_biases", "moe.router_biases"},
        {"routed_expert_down_proj.weight", "moe.down_proj"},
        {"routed_expert_up_proj.weight", "moe.up_proj"},
        {"shared_experts.w1.weight", "moe.shared_w1"},
        {"shared_experts.w2.weight", "moe.shared_w2"},
        {"shortcut_moe_pre_norm.weight", "moe.sc_pre_norm"},
    };
    static constexpr Map kGdp[] = {
        {"attention.w_gdp_in.weight", "gdp.w_in"},
        {"attention.w_conv1d.weight", "gdp.w_conv"},
        {"attention.decay.A_log", "gdp.A_log"},
        {"attention.decay.dt_bias", "gdp.dt_bias"},
        {"attention.o_norm.weight", "gdp.o_norm"},
        {"attention.wo.weight", "gdp.wo"},
    };
    static constexpr Map kDsa[] = {
        {"attention.wq.weight", "dsa.wq"},
        {"attention.wk.weight", "dsa.wk"},
        {"attention.wv.weight", "dsa.wv"},
        {"attention.wo.weight", "dsa.wo"},
        {"attention.indexer.wq_b.weight", "dsa.indexer.wq_b"},
        {"attention.indexer.wk.weight", "dsa.indexer.wk"},
        {"attention.indexer.weights_proj.weight", "dsa.indexer.w_proj"},
        {"attention.indexer.q_input_norm.weight", "dsa.indexer.q_norm_w"},
        {"attention.indexer.q_input_norm.bias", "dsa.indexer.q_norm_b"},
        {"attention.indexer.k_norm.weight", "dsa.indexer.k_norm_w"},
        {"attention.indexer.k_norm.bias", "dsa.indexer.k_norm_b"},
        {"attention.attn_sinks", "dsa.attn_sinks"},
    };
    for (const auto& m : kCommon) if (suffix == m.real) return m.eng;
    if (mixer == MixerKind::GdpP3) {
        for (const auto& m : kGdp) if (suffix == m.real) return m.eng;
    } else if (mixer == MixerKind::NopeDsaMqa) {
        for (const auto& m : kDsa) if (suffix == m.real) return m.eng;
    }
    return nullptr;
}

void parse_shape_dims(const JsonValue* shp, uint32_t& rows, uint32_t& cols) noexcept {
    rows = 0;
    cols = 0;
    if (!shp || shp->type != JsonValue::Arr || shp->a.empty()) {
        return;
    }
    if (shp->a.size() == 1u) {
        rows = 1u;
        cols = static_cast<uint32_t>(shp->a[0].as_u64(0));
        return;
    }
    uint64_t r = 1ull;
    for (size_t i = 0; i + 1u < shp->a.size(); ++i) {
        r *= shp->a[i].as_u64(1);
    }
    rows = static_cast<uint32_t>(r);
    cols = static_cast<uint32_t>(shp->a.back().as_u64(0));
}

bool extract_manifest_data(
    const std::string&                     json_text,
    ModelConfig&                           cfg,
    std::vector<TrunkTensorMeta>&          trunk_out,
    std::unordered_map<std::string, size_t>& trunk_idx_out,
    std::vector<Section2BlobMeta>&         sec2_out,
    std::unordered_map<std::string, size_t>& sec2_idx_out,
    bool&                                  explicit_moe_counts_out,
    std::string&                           err
) {
    try {
        const JsonValue root = JsonParser(json_text.data(), json_text.size()).parse();
        if (root.type != JsonValue::Obj) {
            err = "Section 0 manifest is not a JSON object";
            return false;
        }

        const JsonValue* mc       = root.get("model_config");
        const JsonValue* cfg_obj  = root.get("config");
        const JsonValue* text_cfg = (cfg_obj != nullptr) ? cfg_obj->get("text_config") : nullptr;

        auto find_key = [&](const char* k) -> const JsonValue* {
            if (mc)       { if (const JsonValue* v = mc->get(k)) return v; }
            if (text_cfg) { if (const JsonValue* v = text_cfg->get(k)) return v; }
            if (cfg_obj)  { if (const JsonValue* v = cfg_obj->get(k)) return v; }
            return root.get(k);
        };
        auto get_u32 = [&](const char* k1, const char* k2, uint32_t def) -> uint32_t {
            if (const JsonValue* v = find_key(k1)) return static_cast<uint32_t>(v->as_u64(def));
            if (k2) { if (const JsonValue* v = find_key(k2)) return static_cast<uint32_t>(v->as_u64(def)); }
            return def;
        };
        auto get_f32 = [&](const char* k1, const char* k2, float def) -> float {
            if (const JsonValue* v = find_key(k1)) return static_cast<float>(v->as_f64(def));
            if (k2) { if (const JsonValue* v = find_key(k2)) return static_cast<float>(v->as_f64(def)); }
            return def;
        };

        // Parse trunk_tensors first: the real manifests derive vocab/dim/head counts from them.
        trunk_out.clear();
        trunk_idx_out.clear();
        if (const JsonValue* tt = root.get("trunk_tensors")) {
            if (tt->type == JsonValue::Arr) {
                trunk_out.reserve(tt->a.size());
                for (const auto& item : tt->a) {
                    if (item.type != JsonValue::Obj) continue;
                    TrunkTensorMeta m{};
                    if (const JsonValue* nm = item.get("name")) m.name = nm->as_str();
                    if (const JsonValue* of = item.get("offset")) m.offset = of->as_u64(0);
                    if (const JsonValue* by = item.get("bytes")) m.bytes = by->as_u64(0);
                    parse_shape_dims(item.get("shape"), m.rows, m.cols);
                    parse_shape_full(item.get("shape"), m.shape);
                    m.code_id = parse_codec_id_from_obj(item);
                    if (const JsonValue* fw = item.get("fwht128")) m.fwht128 = fw->as_bool(false);
                    if (!m.name.empty()) {
                        trunk_idx_out[m.name] = trunk_out.size();
                        trunk_out.push_back(std::move(m));
                    }
                }
            }
        }
        const RealTrunkCensus census = infer_config_from_trunk(trunk_out, cfg);

        if (const JsonValue* v = find_key("arch")) {
            if (v->type == JsonValue::Str && !v->as_str().empty()) cfg.arch = v->as_str();
        } else if (const JsonValue* v2 = find_key("architecture")) {
            if (v2->type == JsonValue::Str && !v2->as_str().empty()) cfg.arch = v2->as_str();
        }

        cfg.dim                   = get_u32("dim", "hidden_size", cfg.dim);
        cfg.vocab_size            = get_u32("vocab_size", nullptr, cfg.vocab_size);
        cfg.tekken_special_tokens = get_u32("tekken_num_special_tokens", "tekken_special_tokens", cfg.tekken_special_tokens);
        cfg.max_context           = get_u32("max_position_embeddings", "max_context", cfg.max_context);
        cfg.n_logical_sublayers   = get_u32("n_layers_logical", "n_logical_sublayers", cfg.n_logical_sublayers);
        cfg.n_megatron_blocks     = get_u32("n_megatron_blocks", nullptr, cfg.n_megatron_blocks);

        cfg.n_gdp_layers      = get_u32("n_gdp_layers", nullptr, cfg.n_gdp_layers);
        cfg.gdp_heads         = get_u32("gdp_heads", nullptr, cfg.gdp_heads);
        cfg.gdp_dk            = get_u32("gdp_dk", nullptr, cfg.gdp_dk);
        cfg.gdp_dv            = get_u32("gdp_dv", nullptr, cfg.gdp_dv);
        cfg.gdp_householder_p = get_u32("gdp_householder_p", nullptr, cfg.gdp_householder_p);
        cfg.gdp_conv_kernel   = get_u32("gdp_conv_kernel", nullptr, cfg.gdp_conv_kernel);

        cfg.n_dsa_layers      = get_u32("n_dsa_layers", nullptr, cfg.n_dsa_layers);
        cfg.dsa_q_heads       = get_u32("dsa_q_heads", nullptr, cfg.dsa_q_heads);
        cfg.dsa_kv_heads      = get_u32("dsa_kv_heads", nullptr, cfg.dsa_kv_heads);
        cfg.dsa_head_dim      = get_u32("dsa_head_dim", nullptr, cfg.dsa_head_dim);
        cfg.dsa_kv_latent_dim = get_u32("dsa_kv_latent_dim", nullptr, cfg.dsa_kv_latent_dim);
        cfg.dsa_idx_heads     = get_u32("dsa_idx_heads", nullptr, cfg.dsa_idx_heads);
        cfg.dsa_idx_dim       = get_u32("dsa_idx_dim", nullptr, cfg.dsa_idx_dim);
        cfg.dsa_topk          = get_u32("dsa_topk", nullptr, cfg.dsa_topk);
        if (const JsonValue* v = find_key("nope")) {
            if (v->type == JsonValue::Bool) cfg.nope = v->b;
            else if (v->type == JsonValue::Str) cfg.nope = (v->as_str() == "nope" || v->as_str() == "true");
        }

        cfg.n_dense_layers    = get_u32("n_dense_layers", nullptr, cfg.n_dense_layers);
        cfg.dense_hidden_dim  = get_u32("dense_hidden_dim", "intermediate_size", cfg.dense_hidden_dim);

        explicit_moe_counts_out = false;
        if (const JsonValue* v = find_key("n_moe_layers")) {
            cfg.n_moe_layers = static_cast<uint32_t>(v->as_u64(cfg.n_moe_layers));
            explicit_moe_counts_out = true;
        } else if (const JsonValue* v2 = find_key("num_moe_layers")) {
            cfg.n_moe_layers = static_cast<uint32_t>(v2->as_u64(cfg.n_moe_layers));
            explicit_moe_counts_out = true;
        } else if (census.n_moe > 0u) {
            // Real DMTP5 pack: no layer count key; one MoE layer (`mtp_layers.0.router_biases`).
            cfg.n_moe_layers = census.n_moe;
            if (census.n_experts > 0u) {
                cfg.n_experts = census.n_experts;
                explicit_moe_counts_out = true;
            }
        }
        if (const JsonValue* v = find_key("n_experts")) {
            cfg.n_experts = static_cast<uint32_t>(v->as_u64(cfg.n_experts));
            explicit_moe_counts_out = true;
        } else if (const JsonValue* v2 = find_key("num_experts_per_layer")) {
            cfg.n_experts = static_cast<uint32_t>(v2->as_u64(cfg.n_experts));
            explicit_moe_counts_out = true;
        } else if (const JsonValue* v3 = find_key("num_experts")) {
            cfg.n_experts = static_cast<uint32_t>(v3->as_u64(cfg.n_experts));
            explicit_moe_counts_out = true;
        }

        cfg.experts_top_k     = get_u32("experts_top_k", "num_experts_per_tok", cfg.experts_top_k);
        cfg.latent_dim        = get_u32("latent_dim", "moe_latent_dim", cfg.latent_dim);
        cfg.expert_hidden_dim = get_u32("expert_hidden_dim", "moe_intermediate_size", cfg.expert_hidden_dim);
        cfg.shared_hidden_dim = get_u32("shared_hidden_dim", "moe_shared_expert_intermediate_size", cfg.shared_hidden_dim);

        cfg.routed_scale      = get_f32("routed_scale", nullptr, cfg.routed_scale);
        cfg.clamp_scale       = get_f32("clamp_scale", nullptr, cfg.clamp_scale);
        cfg.wide_streams      = get_u32("wide_streams", nullptr, cfg.wide_streams);
        cfg.wide_max_forget   = get_f32("wide_max_forget", nullptr, cfg.wide_max_forget);
        cfg.rms_eps           = get_f32("rms_eps", "rms_norm_eps", cfg.rms_eps);
        if (const JsonValue* v = find_key("expert_norm_absorbed")) {
            cfg.expert_norm_absorbed = v->as_bool(cfg.expert_norm_absorbed);
        } else if (const JsonValue* v2 = find_key("expert_norm_absorbed_into_up_proj")) {
            cfg.expert_norm_absorbed = v2->as_bool(cfg.expert_norm_absorbed);
        }
        cfg.screen_vocab_size = get_u32("screen_vocab_size", nullptr, cfg.screen_vocab_size);
        cfg.draft_ctx_rows    = get_u32("draft_ctx_rows", nullptr, cfg.draft_ctx_rows);

        // Optional scaled-down block list for tiny test fixtures
        const JsonValue* all_lids = find_key("megatron_layer_ids");
        if (!all_lids) all_lids = find_key("all_megatron_layer_ids");
        const JsonValue* moe_lids = find_key("moe_layer_ids");
        const JsonValue* dsa_lids = find_key("dsa_layer_ids");
        const JsonValue* dns_lids = find_key("dense_layer_ids");
        if (census.n_gdp > 0u || census.n_dsa > 0u) {
            // Real pack: block kinds follow from which tensors each layer has.
            std::vector<uint32_t> lids;
            if (all_lids && all_lids->type == JsonValue::Arr && !all_lids->a.empty()) {
                for (const auto& lv : all_lids->a) lids.push_back(static_cast<uint32_t>(lv.as_u64(0)));
            } else {
                lids = census.all_lids;
                std::sort(lids.begin(), lids.end());
            }
            auto has = [](const std::vector<uint32_t>& v, uint32_t lid) {
                return std::find(v.begin(), v.end(), lid) != v.end();
            };
            std::vector<MegatronBlockDesc> real_blocks;
            real_blocks.reserve(lids.size());
            int16_t g_idx = 0, d_idx = 0, dns_idx = 0, m_idx = 0;
            for (uint32_t lid : lids) {
                MegatronBlockDesc bd{};
                bd.lid = static_cast<uint16_t>(lid);
                if (has(census.gdp_lids, lid)) {
                    bd.mixer = MixerKind::GdpP3;
                    bd.mixer_slot = g_idx++;
                } else if (has(census.dsa_lids, lid)) {
                    bd.mixer = MixerKind::NopeDsaMqa;
                    bd.mixer_slot = d_idx++;
                }
                if (has(census.dense_lids, lid)) {
                    bd.ffn = FfnKind::DenseRelu2;
                    bd.ffn_slot = dns_idx++;
                } else if (has(census.moe_lids, lid)) {
                    bd.ffn = FfnKind::ShortcutMoE;
                    bd.ffn_slot = m_idx++;
                }
                real_blocks.push_back(bd);
            }
            cfg.blocks = std::move(real_blocks);
            cfg.n_megatron_blocks = static_cast<uint32_t>(cfg.blocks.size());
        } else if (all_lids && all_lids->type == JsonValue::Arr && !all_lids->a.empty() &&
            all_lids->a.size() != 44u) {
            auto contains_u16 = [](const JsonValue* arr, uint16_t val) {
                if (!arr || arr->type != JsonValue::Arr) return false;
                for (const auto& item : arr->a) {
                    if (static_cast<uint16_t>(item.as_u64(0xFFFFu)) == val) return true;
                }
                return false;
            };
            std::vector<MegatronBlockDesc> custom_blocks;
            custom_blocks.reserve(all_lids->a.size());
            int16_t g_idx = 0, d_idx = 0, dns_idx = 0, m_idx = 0;
            for (const auto& lv : all_lids->a) {
                const uint16_t lid = static_cast<uint16_t>(lv.as_u64(0));
                const bool is_dns = contains_u16(dns_lids, lid);
                const bool is_dsa = contains_u16(dsa_lids, lid);
                const bool is_moe = contains_u16(moe_lids, lid);
                MegatronBlockDesc bd{};
                bd.lid = lid;
                if (is_dns) {
                    bd.mixer    = MixerKind::None;
                    bd.ffn      = FfnKind::DenseRelu2;
                    bd.ffn_slot = dns_idx++;
                } else if (is_dsa) {
                    bd.mixer      = MixerKind::NopeDsaMqa;
                    bd.mixer_slot = d_idx++;
                    bd.ffn        = is_moe ? FfnKind::ShortcutMoE : FfnKind::None;
                    bd.ffn_slot   = is_moe ? m_idx++ : -1;
                } else {
                    bd.mixer      = MixerKind::GdpP3;
                    bd.mixer_slot = g_idx++;
                    bd.ffn        = is_moe ? FfnKind::ShortcutMoE : FfnKind::None;
                    bd.ffn_slot   = is_moe ? m_idx++ : -1;
                }
                custom_blocks.push_back(bd);
            }
            cfg.blocks = std::move(custom_blocks);
            cfg.n_megatron_blocks = static_cast<uint32_t>(cfg.blocks.size());
        }

        // Parse section2_preknowing / section2_layout / section2_tensors
        sec2_out.clear();
        sec2_idx_out.clear();
        const JsonValue* s2 = root.get("section2_preknowing");
        if (!s2) s2 = root.get("section2_layout");
        if (!s2) s2 = root.get("section2_tensors");
        if (s2) {
            if (s2->type == JsonValue::Arr) {
                sec2_out.reserve(s2->a.size());
                for (const auto& item : s2->a) {
                    if (item.type != JsonValue::Obj) continue;
                    Section2BlobMeta b{};
                    if (const JsonValue* nm = item.get("name")) b.name = nm->as_str();
                    if (const JsonValue* of = item.get("offset")) b.offset = of->as_u64(0);
                    if (const JsonValue* by = item.get("bytes")) b.bytes = by->as_u64(0);
                    parse_shape_dims(item.get("shape"), b.rows, b.cols);
                    b.code_id = parse_codec_id_from_obj(item);
                    if (!b.name.empty()) {
                        sec2_idx_out[b.name] = sec2_out.size();
                        sec2_out.push_back(std::move(b));
                    }
                }
            } else if (s2->type == JsonValue::Obj) {
                sec2_out.reserve(s2->o.size());
                for (const auto& kv : s2->o) {
                    if (kv.val.type != JsonValue::Obj) continue;
                    Section2BlobMeta b{};
                    b.name = kv.key;
                    if (const JsonValue* of = kv.val.get("offset")) b.offset = of->as_u64(0);
                    if (const JsonValue* by = kv.val.get("bytes")) b.bytes = by->as_u64(0);
                    parse_shape_dims(kv.val.get("shape"), b.rows, b.cols);
                    b.code_id = parse_codec_id_from_obj(kv.val);
                    sec2_idx_out[b.name] = sec2_out.size();
                    sec2_out.push_back(std::move(b));
                }
            }
        }
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        return false;
    }
}

// Alias index: `model.<name>` <-> `<name>`, and the engine-internal names
// (`layers.<lid>.gdp.w_in`, ...) for real-pack tensors. Exact names always win.
void build_trunk_aliases(
    std::vector<TrunkTensorMeta>&                  trunk,
    const std::unordered_map<std::string, size_t>& exact,
    const ModelConfig&                             cfg,
    std::unordered_map<std::string, size_t>&       alias_out
) {
    alias_out.clear();
    auto add = [&](const std::string& a, size_t idx) {
        if (a.empty() || exact.count(a) != 0u) return;
        alias_out.emplace(a, idx);
    };
    for (size_t i = 0; i < trunk.size(); ++i) {
        TrunkTensorMeta& t = trunk[i];
        if (t.name.rfind("model.", 0) == 0) {
            add(t.name.substr(6u), i);
        } else {
            add("model." + t.name, i);
        }
        std::string stem, suffix;
        uint32_t lid = 0;
        if (!split_layer_tensor_name(t.name, stem, lid, suffix) || stem != "layers") continue;
        MixerKind mixer = MixerKind::None;
        for (const auto& b : cfg.blocks) {
            if (b.lid == lid) { mixer = b.mixer; break; }
        }
        const char* eng = engine_suffix_for(suffix, mixer);
        if (!eng) continue;
        t.engine_name = "layers." + std::to_string(lid) + "." + eng;
        add(t.engine_name, i);
        add("model." + t.engine_name, i);
    }
}

bool decompress_section0_zstd(
    const std::vector<uint8_t>& raw,
    std::string&                json_out,
    std::string&                err
) {
    if (raw.empty()) {
        err = "Section 0 manifest is empty";
        return false;
    }

    const uint8_t* ptr = raw.data();
    size_t         rem = raw.size();
    while (rem >= 4u) {
        uint32_t magic = 0;
        std::memcpy(&magic, ptr, sizeof(uint32_t));
        const size_t fsz = ZSTD_findFrameCompressedSize(ptr, rem);
        if (ZSTD_isError(fsz) || fsz == 0u || fsz > rem) {
            err = std::string("Section 0 ZSTD framing error: ") + ZSTD_getErrorName(fsz);
            return false;
        }
        // Skip ZSTD skippable padding frames (`0x184D2A50..0x184D2A5F`)
        if ((magic & ZSTD_MAGIC_SKIPPABLE_MASK) == ZSTD_MAGIC_SKIPPABLE_START) {
            ptr += fsz;
            rem -= fsz;
            continue;
        }

        const unsigned long long rsize = ZSTD_getFrameContentSize(ptr, fsz);
        if (rsize == ZSTD_CONTENTSIZE_ERROR) {
            err = "Section 0 manifest is not valid ZSTD";
            return false;
        }
        if (rsize != ZSTD_CONTENTSIZE_UNKNOWN) {
            json_out.resize(static_cast<size_t>(rsize));
            const size_t dsize = ZSTD_decompress(json_out.data(), json_out.size(), ptr, fsz);
            if (ZSTD_isError(dsize)) {
                err = std::string("Section 0 ZSTD_decompress failed: ") + ZSTD_getErrorName(dsize);
                return false;
            }
            json_out.resize(dsize);
            return true;
        }

        ZSTD_DCtx* dctx = ZSTD_createDCtx();
        if (!dctx) {
            err = "Failed to create ZSTD_DCtx";
            return false;
        }
        ZSTD_inBuffer in_buf{ptr, fsz, 0};
        std::vector<char> chunk(1u << 18);
        json_out.clear();
        while (in_buf.pos < in_buf.size) {
            ZSTD_outBuffer out_buf{chunk.data(), chunk.size(), 0};
            const size_t ret = ZSTD_decompressStream(dctx, &out_buf, &in_buf);
            if (ZSTD_isError(ret)) {
                err = std::string("Section 0 ZSTD_decompressStream failed: ") + ZSTD_getErrorName(ret);
                ZSTD_freeDCtx(dctx);
                return false;
            }
            json_out.append(chunk.data(), out_buf.pos);
        }
        ZSTD_freeDCtx(dctx);
        return true;
    }

    err = "Section 0 contains only skippable frames and no ZSTD manifest payload";
    return false;
}

std::string json_escape(const std::string& in) {
    std::string out;
    out.reserve(in.size() + 8u);
    for (unsigned char c : in) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char hex[8]{};
                    std::snprintf(hex, sizeof(hex), "\\u%04x", static_cast<unsigned>(c));
                    out += hex;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

double to_gib(uint64_t b) noexcept {
    return static_cast<double>(b) / static_cast<double>(1024ull * 1024ull * 1024ull);
}

double to_mib(uint64_t b) noexcept {
    return static_cast<double>(b) / static_cast<double>(1024ull * 1024ull);
}

} // namespace

// -----------------------------------------------------------------------------
// DryRunMemoryPlan Serialization
// -----------------------------------------------------------------------------
std::string DryRunMemoryPlan::to_json() const {
    std::ostringstream os;
    os << std::fixed << std::setprecision(4);
    os << "{"
       << "\"fits_at_start\":" << (fits_at_start ? "true" : "false") << ","
       << "\"refusal_reason\":\"" << json_escape(refusal_reason) << "\","
       << "\"fixed_vram_bytes\":" << fixed_vram_bytes << ","
       << "\"kv_floor_bytes\":" << kv_floor_bytes << ","
       << "\"expert_vram_bytes\":" << expert_vram_bytes << ","
       << "\"expert_ram_pinned_bytes\":" << expert_ram_pinned_bytes << ","
       << "\"expert_ssd_bytes\":" << expert_ssd_bytes << ","
       << "\"vram_resident_experts\":" << vram_resident_experts << ","
       << "\"total_experts\":" << total_experts << ","
       << "\"resident_pct\":" << resident_pct << ","
       << "\"max_start_context_fp8\":" << max_start_context_fp8 << ","
       << "\"max_start_context_k8v4\":" << max_start_context_k8v4 << ","
       << "\"max_full_vram_context_fp8\":" << max_full_vram_context_fp8
       << "}";
    return os.str();
}

std::string DryRunMemoryPlan::to_summary() const {
    std::ostringstream os;
    os << std::fixed << std::setprecision(2);
    os << "Strata NemoChonk Dry-Run GPU Plan:\n"
       << "  Status            : " << (fits_at_start ? "FITS_AT_START" : "REFUSED")
       << (refusal_reason.empty() ? "" : (" (" + refusal_reason + ")")) << "\n"
       << "  Fixed VRAM        : " << to_gib(fixed_vram_bytes) << " GiB (" << to_mib(fixed_vram_bytes) << " MiB)\n"
       << "  KV Floor VRAM     : " << to_mib(kv_floor_bytes) << " MiB\n"
       << "  Expert VRAM       : " << to_gib(expert_vram_bytes) << " GiB ("
       << vram_resident_experts << "/" << total_experts << " experts, " << resident_pct << "%)\n"
       << "  Expert RAM Pinned : " << to_gib(expert_ram_pinned_bytes) << " GiB (45% RAM roof)\n"
       << "  Expert SSD Spill  : " << to_gib(expert_ssd_bytes) << " GiB\n"
       << "  Max Start Context : FP8=" << max_start_context_fp8
       << " | K8V4=" << max_start_context_k8v4
       << " | Full-VRAM FP8=" << max_full_vram_context_fp8 << "\n";
    return os.str();
}

// -----------------------------------------------------------------------------
// NemoChonkPackReader Implementation
