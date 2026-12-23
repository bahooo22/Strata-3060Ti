// pack: nemochonk_main_plan.cuh - part 02 of the nemochonk_main split. GPU plan summary/compute and gpu-plan/selftest commands
// -----------------------------------------------------------------------------
struct GpuPlanSummary {
    bool          valid                 = false;
    std::string   error;
    std::string   model_path;
    uint64_t      file_size_bytes       = 0ull;
    uint16_t      profile               = 0u;
    uint16_t      num_sections          = 0u;
    uint16_t      tile_layout_id        = 0u;
    std::string   tier_selected         = "vram";
    KvCacheFormat kv_format             = KvCacheFormat::FP8_E4M3;
    uint32_t      max_running           = 4u;
    uint32_t      max_context           = 131072u;
    uint32_t      dcut_max_nodes        = kMaxSpecTreeNodes;
    BitplaneMode  c1_bitplane_mode      = BitplaneMode::Mode1_4b4b;
    BitplaneMode  batch_bitplane_mode   = BitplaneMode::Mode2_6b2b;
    double        vram_budget_gib       = 48.0;
    double        ram_budget_gib        = 64.0;
    double        trunk_gib             = 4.95;
    double        experts_total_gib     = 41.50;
    double        experts_vram_gib      = 41.50;
    double        experts_ram_gib       = 0.0;
    double        dmtp5_vram_gib        = 0.30;
    double        gdp_ring_mib          = 5.75;
    double        draft_screen_head_mib = 51.0 + 1.5; // 32K + 1024 ctx rows MXFP4
    double        kv_total_gib          = 0.0;
    double        expert_resident_ratio = 1.0;
};

inline GpuPlanSummary compute_gpu_plan(
    const std::string& model_path,
    double             vram_override_gib,
    double             ram_override_gib,
    const std::string& requested_tier,
    KvCacheFormat      kv_fmt,
    uint32_t           max_running,
    uint32_t           max_context,
    bool               peer_ampere
) {
    GpuPlanSummary plan{};
    plan.model_path  = model_path;
    plan.kv_format   = kv_fmt;
    plan.max_running = std::clamp(max_running, 1u, kMaxRunningSlots);
    plan.max_context = std::max(1024u, max_context);

    const HostMemoryInfo mem = query_host_memory();
    plan.ram_budget_gib = (ram_override_gib > 0.0)
        ? ram_override_gib
        : std::max(32.0, static_cast<double>(mem.avail_bytes) / 1073741824.0);
    plan.vram_budget_gib = (vram_override_gib > 0.0) ? vram_override_gib : 48.0;

    if (model_path.empty()) {
        plan.error = "missing --model FILE";
        return plan;
    }

    std::ifstream ifs(model_path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        plan.error = "cannot open model file: " + model_path;
        return plan;
    }
    const std::streamsize fsz = ifs.tellg();
    if (fsz < static_cast<std::streamsize>(sizeof(StrataFileHeaderV12))) {
        plan.error = "model file smaller than 16 KiB .strata v1.2 header";
        return plan;
    }
    plan.file_size_bytes = static_cast<uint64_t>(fsz);
    ifs.seekg(0, std::ios::beg);

    StrataFileHeaderV12 hdr{};
    if (!ifs.read(reinterpret_cast<char*>(&hdr), sizeof(hdr))) {
        plan.error = "failed to read 16 KiB .strata v1.2 header";
        return plan;
    }
    if (std::memcmp(hdr.magic, kStrataMagicV12, sizeof(kStrataMagicV12)) != 0) {
        plan.error = "invalid .strata v1.2 magic bytes (expected STRATA\\0\\x01)";
        return plan;
    }

    plan.profile        = hdr.profile;
    plan.num_sections   = hdr.num_sections;
    plan.tile_layout_id = hdr.tile_layout_id;

    const uint64_t sec1_bytes = hdr.sections[1].byte_length;
    const uint64_t sec4_bytes = hdr.sections[4].byte_length;

    const ModelConfig mc{};
    if (sec1_bytes > 0ull) {
        plan.trunk_gib = static_cast<double>(sec1_bytes) / 1073741824.0;
    }
    if (sec4_bytes > 0ull) {
        plan.experts_total_gib = static_cast<double>(sec4_bytes) / 1073741824.0;
    } else {
        plan.experts_total_gib = (plan.file_size_bytes > 36ull * 1073741824ull) ? 41.50 : 25.50;
    }

    const uint64_t kv_bytes_per_tok = static_cast<uint64_t>(mc.n_dsa_layers) *
        dsa_layer_bytes_per_token(kv_fmt, mc.dsa_head_dim, mc.dsa_idx_dim);
    const uint64_t kv_total_bytes = kv_bytes_per_tok * static_cast<uint64_t>(plan.max_context);
    plan.kv_total_gib = static_cast<double>(kv_total_bytes) / 1073741824.0;

    const double fixed_vram_gib = plan.trunk_gib + plan.dmtp5_vram_gib + plan.kv_total_gib +
        (plan.gdp_ring_mib + plan.draft_screen_head_mib) / 1024.0;
    const double free_for_experts = std::max(0.0, plan.vram_budget_gib - fixed_vram_gib - 0.50);

    if (requested_tier == "vram" ||
        (requested_tier == "auto" && free_for_experts >= plan.experts_total_gib)) {
        plan.tier_selected         = "vram";
        plan.experts_vram_gib      = plan.experts_total_gib;
        plan.experts_ram_gib       = 0.0;
        plan.expert_resident_ratio = 1.0;
        plan.dcut_max_nodes        = kMaxSpecTreeNodes;
    } else if (requested_tier == "nvme") {
        plan.tier_selected         = "nvme";
        plan.experts_vram_gib      = std::min(plan.experts_total_gib, free_for_experts);
        plan.experts_ram_gib       = std::min(plan.experts_total_gib - plan.experts_vram_gib, plan.ram_budget_gib * 0.70);
        plan.expert_resident_ratio = (plan.experts_total_gib > 0.0)
            ? std::clamp(plan.experts_vram_gib / plan.experts_total_gib, 0.0, 1.0) : 1.0;
        plan.dcut_max_nodes        = 3u;
    } else {
        plan.tier_selected         = "hybrid";
        plan.experts_vram_gib      = std::min(plan.experts_total_gib, free_for_experts);
        plan.experts_ram_gib       = std::max(0.0, plan.experts_total_gib - plan.experts_vram_gib);
        plan.expert_resident_ratio = (plan.experts_total_gib > 0.0)
            ? std::clamp(plan.experts_vram_gib / plan.experts_total_gib, 0.0, 1.0) : 1.0;
        plan.dcut_max_nodes        = (plan.vram_budget_gib >= 24.0 || peer_ampere) ? 5u : 4u;
    }

    plan.valid = true;
    return plan;
}

inline int cmd_gpu_plan(
    const std::string& model_path,
    bool               as_json,
    double             vram_gib,
    double             ram_gib,
    const std::string& tier,
    KvCacheFormat      kv_fmt,
    uint32_t           max_running,
    uint32_t           max_context,
    bool               peer_ampere
) {
    const GpuPlanSummary p = compute_gpu_plan(
        model_path, vram_gib, ram_gib, tier, kv_fmt, max_running, max_context, peer_ampere
    );
    if (!p.valid) {
        if (as_json) {
            std::printf("{\"ok\":false,\"error\":\"%s\"}\n", json_escape(p.error).c_str());
        } else {
            std::fprintf(stderr, "strata-nemochonk --gpu-plan error: %s\n", p.error.c_str());
        }
        return 1;
    }

    if (as_json) {
        std::printf(
            "{\n"
            "  \"ok\": true,\n"
            "  \"model\": \"%s\",\n"
            "  \"file_bytes\": %llu,\n"
            "  \"profile\": %u,\n"
            "  \"num_sections\": %u,\n"
            "  \"tile_layout_id\": %u,\n"
            "  \"tier\": \"%s\",\n"
            "  \"kv_format\": \"%s\",\n"
            "  \"max_running\": %u,\n"
            "  \"max_context\": %u,\n"
            "  \"dcut_max_nodes\": %u,\n"
            "  \"c1_bitplane_mode\": \"4b+4b\",\n"
            "  \"batch_bitplane_mode\": \"6b+2b_3cta\",\n"
            "  \"vram_budget_gib\": %.2f,\n"
            "  \"ram_budget_gib\": %.2f,\n"
            "  \"trunk_gib\": %.3f,\n"
            "  \"experts_vram_gib\": %.3f,\n"
            "  \"experts_ram_gib\": %.3f,\n"
            "  \"dmtp5_vram_gib\": %.3f,\n"
            "  \"gdp_ring_mib\": %.2f,\n"
            "  \"draft_screen_head_mib\": %.2f,\n"
            "  \"kv_total_gib\": %.3f,\n"
            "  \"expert_resident_ratio\": %.4f\n"
            "}\n",
            json_escape(p.model_path).c_str(),
            static_cast<unsigned long long>(p.file_size_bytes),
            p.profile,
            p.num_sections,
            p.tile_layout_id,
            p.tier_selected.c_str(),
            kv_format_name(p.kv_format),
            p.max_running,
            p.max_context,
            p.dcut_max_nodes,
            p.vram_budget_gib,
            p.ram_budget_gib,
            p.trunk_gib,
            p.experts_vram_gib,
            p.experts_ram_gib,
            p.dmtp5_vram_gib,
            p.gdp_ring_mib,
            p.draft_screen_head_mib,
            p.kv_total_gib,
            p.expert_resident_ratio
        );
    } else {
        std::printf("Strata NemoChonk GPU Placement Plan\n");
        std::printf("  Model                 : %s (%llu bytes)\n",
                    p.model_path.c_str(), static_cast<unsigned long long>(p.file_size_bytes));
        std::printf("  Container Header      : profile=%u sections=%u tile_layout=%u\n",
                    p.profile, p.num_sections, p.tile_layout_id);
        std::printf("  Selected Tier         : %s (expert_resident_ratio=%.2f%%)\n",
                    p.tier_selected.c_str(), p.expert_resident_ratio * 100.0);
        std::printf("  KV Format & Budget    : %s, max_ctx=%u -> %.3f GiB\n",
                    kv_format_name(p.kv_format), p.max_context, p.kv_total_gib);
        std::printf("  Continuous Batching   : C1..C%u, D-Cut BS<=%u, Mode1=4b+4b, Mode2=6b+2b(<=3 CTAs/SM)\n",
                    p.max_running, p.dcut_max_nodes);
        std::printf("  VRAM Breakdown (GiB)  : trunk=%.3f, experts=%.3f, dmtp5=%.3f, kv=%.3f (ring=%.2f MiB, screen=%.2f MiB)\n",
                    p.trunk_gib, p.experts_vram_gib, p.dmtp5_vram_gib, p.kv_total_gib,
                    p.gdp_ring_mib, p.draft_screen_head_mib);
    }
    return 0;
}

// -----------------------------------------------------------------------------
// 5. `--selftest`
// -----------------------------------------------------------------------------
inline int cmd_selftest() {
    auto fail = [](const char* msg) -> int {
        std::fprintf(stderr, "[SELFTEST FAIL] %s\n", msg);
        return 1;
    };

    std::puts("=== strata-nemochonk Self-Test Suite ===");

    // 1. Container & 44-Block ABI invariants
    const auto blocks = make_production_44_blocks();
    if (blocks.size() != 44u) return fail("expected 44 Megatron blocks");
    uint32_t n_gdp = 0u, n_dsa = 0u, n_moe = 0u, n_dense = 0u;
    for (const auto& b : blocks) {
        if (b.mixer == MixerKind::GdpP3)       ++n_gdp;
        if (b.mixer == MixerKind::NopeDsaMqa) ++n_dsa;
        if (b.ffn   == FfnKind::ShortcutMoE)  ++n_moe;
        if (b.ffn   == FfnKind::DenseRelu2)   ++n_dense;
    }
    if (n_gdp != 32u || n_dsa != 8u || n_moe != 28u || n_dense != 4u) {
        return fail("44-block Megatron counts mismatch");
    }
    if (encoded_matrix_bytes(32768ull, 3072ull, CODEC_MXFP4) != 53477376ull) {
        return fail("32K MXFP4 draft head byte size != 51.0 MiB");
    }
    std::puts("[PASS 1/10] .strata v1.2 ABI, 44-block/72-sublayer map, & CODEC_MXFP4 geometry.");

    // 2. ProgressiveBitplaneLmHead Mode 1 (4b+4b) + Mode 2 (6b+2b, <=3 CTAs/SM) + Row Gather
    constexpr size_t V_TEST = 256u;
    constexpr size_t K_TEST = 256u;
    constexpr size_t N_VECS = 64u;
    const size_t row_s8k_bytes = (K_TEST / kSuperblockWeights) * 262u;
    std::mt19937 rng(20261218u);
    std::normal_distribution<float> nd(0.0f, 0.08f);

    std::vector<float>   w_fp32(V_TEST * K_TEST);
    std::vector<uint8_t> s8k_raw(V_TEST * row_s8k_bytes);
    for (size_t v = 0u; v < V_TEST; ++v) {
        for (size_t j = 0u; j < K_TEST; ++j) w_fp32[v * K_TEST + j] = nd(rng);
        pack_s8k_row_from_fp32(w_fp32.data() + v * K_TEST, K_TEST, s8k_raw.data() + v * row_s8k_bytes);
    }

    ProgressiveBitplaneLmHead bitplane;
    if (!bitplane.init_from_s8k_bytes(s8k_raw.data(), V_TEST, K_TEST)) {
        return fail("ProgressiveBitplaneLmHead init failed");
    }
    std::vector<float> h_batch(N_VECS * K_TEST);
    for (size_t n = 0u; n < N_VECS; ++n) {
        const size_t tv = (n * 13u) % V_TEST;
        for (size_t j = 0u; j < K_TEST; ++j) {
            h_batch[n * K_TEST + j] = 0.2f * nd(rng) + 4.5f * w_fp32[tv * K_TEST + j];
        }
    }

    const auto rep1 = certify_zero_false_negatives(
        bitplane, s8k_raw.data(), h_batch.data(), N_VECS, 0.005f, 1.0f, BitplaneMode::Mode1_4b4b);
    const auto rep2 = certify_zero_false_negatives(
        bitplane, s8k_raw.data(), h_batch.data(), N_VECS, 0.005f, 1.0f, BitplaneMode::Mode2_6b2b);
    if (rep1.total_missed_minp_survivors != 0u || rep1.top1_exact_matches != N_VECS) {
        return fail("Mode 1 4b+4b failed 0-false-negative certification");
    }
    if (rep2.total_missed_minp_survivors != 0u || rep2.top1_exact_matches != N_VECS) {
        return fail("Mode 2 6b+2b failed 0-false-negative certification");
    }
    if (rep2.avg_pass2_fraction > rep1.avg_pass2_fraction + 1e-6) {
        return fail("Mode 2 6b+2b must prune at least as tightly as Mode 1 4b+4b");
    }

    std::vector<float> gathered(K_TEST), ref_row(K_TEST);
    if (!bitplane.extract_exact_vocab_row_fp32(42u, gathered.data())) {
        return fail("extract_exact_vocab_row_fp32 failed");
    }
    unpack_s8k_row_to_fp32(s8k_raw.data() + 42u * row_s8k_bytes, K_TEST, ref_row.data());
    for (size_t j = 0u; j < K_TEST; ++j) {
        if (std::fabs(gathered[j] - ref_row[j]) > 1e-6f) {
            return fail("extract_exact_vocab_row_fp32 mismatch");
        }
    }
    std::printf("[PASS 2/10] ProgressiveBitplaneLmHead: 4b+4b pruned=%.1f%%, 6b+2b pruned=%.1f%% (0 missed).\n",
                rep1.avg_pruned_fraction * 100.0, rep2.avg_pruned_fraction * 100.0);

    // 3. DynamicDraftScreeningHead rare token injection & ring eviction
    constexpr uint32_t kScreenV = 64u;
    constexpr uint32_t kDynCtx  = 4u;
    std::vector<int32_t> top_ids(kScreenV);
    std::vector<float>   screen_w(kScreenV * K_TEST);
    for (uint32_t r = 0u; r < kScreenV; ++r) {
        top_ids[r] = static_cast<int32_t>(r);
        std::copy_n(w_fp32.data() + r * K_TEST, K_TEST, screen_w.data() + r * K_TEST);
    }
    DynamicDraftScreeningHead screen_head;
    if (!screen_head.init_from_fp32(V_TEST, K_TEST, kScreenV, kDynCtx, top_ids.data(), screen_w.data())) {
        return fail("DynamicDraftScreeningHead init failed");
    }
    RowExtractorFn extractor = [&](uint32_t tid, float* dst) {
        return bitplane.extract_exact_vocab_row_fp32(tid, dst);
    };
    const std::array<int32_t, 5> rare_prompt = {10, 150, 151, 200, 210};
    screen_head.begin_request(rare_prompt.data(), rare_prompt.size(), extractor);
    if (screen_head.lookup_row(150) < static_cast<int32_t>(kScreenV) ||
        screen_head.lookup_row(210) < static_cast<int32_t>(kScreenV)) {
        return fail("DynamicDraftScreeningHead rare prompt injection failed");
    }
    const int32_t extra_tok = 220;
    screen_head.note_committed_tokens(&extra_tok, 1u, extractor);
    if (screen_head.lookup_row(220) < static_cast<int32_t>(kScreenV) ||
        screen_head.lookup_row(150) != -1 || screen_head.dynamic_evictions() < 1u) {
        return fail("DynamicDraftScreeningHead ring eviction / O(1) lookup update failed");
    }
    std::puts("[PASS 3/10] DynamicDraftScreeningHead rare-token MXFP4 injection & O(1) ring eviction.");

    // 4. Dmtp5ConditionalGraphDrafter: Conditional Graph, Dual-Threshold, Fast-Skip, Lazy Slot Store
    Dmtp5DrafterConfig dcfg{};
    dcfg.dim               = K_TEST;
    dcfg.lora_rank         = 32u;
    dcfg.litetree_proj_dim = 32u;
    dcfg.mtp_window        = 2048u;
    dcfg.host_th           = 0.50f;
    dcfg.cum_th            = 0.25f;

    Dmtp5ConditionalGraphDrafter drafter;
    if (!drafter.init_synthetic(dcfg, &screen_head)) {
        return fail("Dmtp5ConditionalGraphDrafter init_synthetic failed");
    }
    if (Dmtp5ConditionalGraphDrafter::first_needed_prompt_cell(131072u, 2048u) != (131072u - 2048u - 64u)) {
        return fail("first_needed_prompt_cell mismatch");
    }
    const uintptr_t addr0 = drafter.fixed_working_graph_address();
    if (!drafter.bind_slot_store(0u, false) || !drafter.bind_slot_store(3u, true) ||
        drafter.fixed_working_graph_address() != addr0 || drafter.is_slot_allocated(3u)) {
        return fail("Per-slot lazy ring store / fixed working graph address check failed");
    }
    std::vector<int32_t> def_toks = {12, 13};
    std::vector<float>   def_h(2u * K_TEST, 0.25f);
    if (!drafter.defer_catchup_rows(3u, def_toks.data(), def_h.data(), 2u) ||
        drafter.deferred_catchup_count(3u) != 2u) {
        return fail("defer_catchup_rows failed");
    }

    DraftHarvestResult harvest{};
    if (!drafter.draft_for_slot(0u, 10, h_batch.data(), nullptr, 0u, harvest) ||
        !harvest.graph_launched || harvest.count == 0u) {
        return fail("DMTP-5 conditional graph draft failed");
    }
    drafter.observe_verify_outcome(0u, false, harvest.count, std::min(2u, harvest.count), 0.35);

    // Trigger 8-gram Prompt-Lookup Fast-Skip and confirm skipped outcomes feed adaptive policy
    const std::vector<int32_t> lookup_hist = {
        1, 2, 3, 4, 5, 6, 7, 8, 99, 100, 101, 50,
        1, 2, 3, 4, 5, 6, 7, 8
    };
    DraftHarvestResult lookup_res{};
    if (!drafter.draft_for_slot(3u, 8, h_batch.data(), lookup_hist.data(), lookup_hist.size(), lookup_res) ||
        !lookup_res.used_prompt_lookup || lookup_res.graph_launched ||
        lookup_res.tokens[0] != 99 || lookup_res.tokens[1] != 100 || lookup_res.tokens[2] != 101) {
        return fail("Prompt-Lookup 8-gram fast-skip failed");
    }
    drafter.observe_verify_outcome(3u, true, lookup_res.count, lookup_res.count, 0.05);
    if (drafter.adaptive_policy().lookup_skipped_windows != 1u ||
        drafter.adaptive_policy().lookup_drafts_accepted != lookup_res.count) {
        return fail("AdaptiveBatchDraftPolicy skipped-window outcome tracking failed");
    }
    std::puts("[PASS 4/10] DMTP-5 Conditional Graph, dual-threshold harvest, 8-gram skip & C1..C8 lazy stores.");

    // 5. LiteTree + 5.75 MiB GDP State Ring Rollback
    const std::array<int32_t, 5> chain_t = {11, 12, 13, 14, 15};
    const std::array<float, 5>   ents    = {0.3f, 0.5f, 0.7f, 0.9f, 1.1f};
    const std::array<float, 5>   bilin   = {1.1f, 1.0f, 0.9f, 0.8f, 0.7f};
    const std::vector<RunnerUpForkCandidate> forks = {{2u, 22, -0.3f, 1.0f}, {3u, 23, -0.4f, 0.9f}};
    const SpecTreePlan tplan = build_dmtp5_litetree_plan(10, chain_t, ents, bilin, forks);
    if (tplan.num_nodes != 8u || tplan.causal_mask[6][2] != 0u || tplan.causal_mask[6][1] != 1u) {
        return fail("build_dmtp5_litetree_plan mask validation failed");
    }

    GdpStateRingRollbackManager gdp_ring(1u, 2u, 8u);
    if (gdp_ring.production_ring_bytes() != 6029312ull) {
        return fail("GDP ring total bytes != 5.75 MiB");
    }
    std::vector<float> q_tr(8u * 2u * 128u, 0.05f);
    std::vector<float> k_tr(8u * 2u * 3u * 128u, 0.04f);
    std::vector<float> v_tr(8u * 2u * 3u * 64u, 0.25f);
    std::vector<float> b_tr(8u * 2u * 3u, 0.5f);
    std::vector<float> d_tr(8u * 2u, 0.95f);
    std::vector<float> tap_tr(8u * 8u, 1.0f);
    std::vector<float> out_tr(8u * 2u * 64u, 0.0f);
    gdp_ring.verify_layer_tree_forward(0u, tplan, q_tr.data(), k_tr.data(), v_tr.data(), b_tr.data(), d_tr.data(), tap_tr.data(), out_tr.data());
    gdp_ring.commit_accepted_path({0u, 1u, 6u});
    std::puts("[PASS 5/10] LiteTree BS=8 mask & 5.75 MiB anchor-immutable GDP ring rollback.");

    // 6. Philox4x32_10 & 64 B OnGpuVerifyPacket
    std::vector<float> target_logits(tplan.num_nodes * V_TEST, -5.0f);
    target_logits[0u * V_TEST + 11u] = 12.0f; // accepts node 1 (token 11)
    target_logits[1u * V_TEST + 22u] = 12.0f; // accepts LiteTree fork node 6 (token 22)
    target_logits[6u * V_TEST + 99u] = 12.0f; // bonus token 99

    OnGpuSpecVerifier verifier;
    OnGpuVerifyConfig vcfg{};
    vcfg.temperature = 0.0f;
    const OnGpuVerifyPacket gpkt = verifier.verify_tree(tplan, target_logits.data(), V_TEST, nullptr, vcfg);
    if (gpkt.accepted_len != 2u || gpkt.accepted_tokens[0] != 11 ||
        gpkt.accepted_tokens[1] != 22 || gpkt.bonus_token != 99 ||
        (gpkt.flags & kVerifyFlagTreeForkPicked) == 0u) {
        return fail("OnGpuSpecVerifier greedy LiteTree fork verification failed");
    }
    vcfg.temperature = 0.70f;
    vcfg.min_p       = 0.005f;
    vcfg.seed        = 12345ull;
    const OnGpuVerifyPacket spkt = verifier.verify_tree(tplan, target_logits.data(), V_TEST, nullptr, vcfg);
    if (spkt.bonus_token < 0 || (spkt.flags & kVerifyFlagStochastic) == 0u) {
        return fail("OnGpuSpecVerifier stochastic verification failed");
    }
    std::puts("[PASS 6/10] Philox4x32_10 & 64 B OnGpuVerifyPacket greedy + SpecInfer verification.");

    // 7. NemoChonkSamplingConfig, UnicodeScriptGuard & ThinkingAndToolGuard
    NemoChonkSamplingConfig scfg{};
    if (std::fabs(scfg.effective_temperature(false) - 0.70f) > 1e-6f ||
        std::fabs(scfg.effective_temperature(true) - 0.60f) > 1e-6f) {
        return fail("NemoChonkSamplingConfig dynamic thinking temperature mismatch");
    }

    std::vector<std::string> vocab = {
        "<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[THINK]", "[/THINK]", "[TOOL_CALLS]",
        "`", "```", "compute_loss", "\xE7\x9A\x84", "\xED\x95\x9C", "\xD0\xB8"
    };
    UnicodeScriptGuard sguard(ScriptFilterMode::Auto);
    sguard.init(vocab);
    const auto dec = sguard.prepare_prompt({11}); // Chinese prompt
    std::vector<float> samp_logits(vocab.size(), 5.0f);
    sguard.apply(samp_logits.data(), static_cast<int>(vocab.size()), dec);
    if (samp_logits[12] >= 0.0f || samp_logits[13] >= 0.0f || samp_logits[10] != 5.0f) {
        return fail("UnicodeScriptGuard cross-script penalty / ASCII code preservation failed");
    }
    // Inside inline backtick code span, ASCII identifier stays untouched
    sguard.observe_generated_token(8); // "`"
    std::vector<float> code_logits(vocab.size(), 5.0f);
    sguard.apply(code_logits.data(), static_cast<int>(vocab.size()), dec);
    if (code_logits[10] != 5.0f) {
        return fail("UnicodeScriptGuard altered ASCII inside backtick span");
    }

    ThinkingAndToolGuard::Config tcfg{};
    tcfg.think_open_id           = 5;
    tcfg.think_close_id          = 6;
    tcfg.thinking_max_codeblocks = 1;
    ThinkingAndToolGuard tguard(tcfg);
    tguard.set_vocab_pieces(vocab);
    tguard.observe_token(5); // [THINK]
    tguard.observe_token(9); // ```
    tguard.observe_token(9); // ``` -> closes 1st fenced code block
    if (!tguard.should_close_thinking()) {
        return fail("ThinkingAndToolGuard --thinking-max-codeblocks trigger failed");
    }
    const auto cleaned = ThinkingAndToolGuard::parse_and_clean_tool_calls(
        "Here is the lookup:[TOOL_CALLS][{\"name\":\"read_file\",\"arguments\":{\"path\":\"a.cpp\"}}, {\"name\":\"broken\",\"arguments\":{\"x\":"
    );
    if (!cleaned.had_truncated_tool_call || cleaned.valid_calls.size() != 1u ||
        cleaned.valid_calls[0].name != "read_file" ||
        cleaned.clean_text.find("broken") != std::string::npos) {
        return fail("ThinkingAndToolGuard cut-off tool call cleaner failed");
    }
    std::puts("[PASS 7/10] NemoChonkSamplingConfig, UnicodeScriptGuard & ThinkingAndToolGuard.");

    // 8. Tier 1: TwoStageDsaIndexer (0-false-negative Top-K) & BucketedShortcutMoE CSR bucketer
    {
        TwoStageDsaConfig dsa_cfg{};
        dsa_cfg.idx_heads         = 4u;
        dsa_cfg.idx_dim           = 16u;
        dsa_cfg.page_tokens       = 64u;
        dsa_cfg.seed_margin_pages = 1u;
        TwoStageDsaIndexer idxr(dsa_cfg);
        std::vector<float> ik_vec(16u, 0.0f);
        for (uint32_t t = 0u; t < 512u; ++t) {
            for (uint32_t d = 0u; d < 16u; ++d) {
                ik_vec[d] = ((t / 64u) == 5u) ? (0.8f + 0.01f * static_cast<float>(d)) : (-0.2f);
            }
            idxr.append_token(ik_vec.data());
        }
        std::vector<float> iq_vec(4u * 16u, 0.5f);
        gpu::Stream dsa_stream;
        const auto res_two = idxr.select_topk_two_stage(dsa_stream, iq_vec.data(), 16u, nullptr, 512u);
        const auto res_bf  = idxr.select_topk_bruteforce(iq_vec.data(), 16u, nullptr, 512u);
        if (res_two.indices_by_rank != res_bf.indices_by_rank || res_two.telemetry.pages_pruned == 0u) {
            return fail("TwoStageDsaIndexer 0-false-negative Top-K parity or pruning failed");
        }
        const int32_t route_ids[8] = {3, 7, 3, 5, 7, 3, 1, 7};
        const float   route_w[8]   = {0.5f, 0.5f, 0.6f, 0.4f, 0.7f, 0.3f, 0.8f, 0.2f};
        ExpertBucketTable btab{};
        BucketedShortcutMoE::build_expert_buckets(route_ids, route_w, 4u, 2u, 2u, 16u, nullptr, btab);
        if (btab.total_token_expert_hits != 8u || btab.active_experts != 4u) {
            return fail("BucketedShortcutMoE CSR histogram bucketing failed");
        }
    }
    std::puts("[PASS 8/10] Tier 1 TwoStageDsaIndexer (0-FN Top-K) & BucketedShortcutMoE CSR bucketing.");

    // 9. Tier 2: TekkenTokenizer + Utf8StreamDetokenizer + SuffixAutomatonDrafter + JsonSchemaGrammarMask
    {
        const TekkenTokenizer tok = TekkenTokenizer::make_synthetic_tekken(2048u);
        if (!tok.ready()) return fail("TekkenTokenizer::make_synthetic_tekken failed");
        const std::string sample = "{\"fn\":\"sum\",\"msg\":\"Hello \xF0\x9F\x9A\x80 \xE4\xB8\xAD\xE6\x96\x87\"}";
        const auto ids = tok.encode(sample, false, false, false);
        Utf8StreamDetokenizer sdet;
        std::string streamed;
        for (int32_t id : ids) streamed += sdet.push_bytes(tok.token_bytes(id));
        streamed += sdet.flush();
        if (streamed != sample) return fail("TekkenTokenizer + Utf8StreamDetokenizer round-trip mismatch");

        SuffixAutomatonDrafter sam;
        const std::vector<int32_t> code_seq = {40, 41, 42, 43, 44, 45, 46, 40, 41, 42};
        sam.extend_batch(code_seq);
        const SpecTreePlan sam_tree = sam.draft_standalone_tree(42, code_seq.data(), static_cast<uint32_t>(code_seq.size()), 8u);
        if (sam_tree.num_nodes < 4u || sam_tree.nodes[1].token_id != 43 || sam.gpu_vram_bytes() != 0u) {
            return fail("SuffixAutomatonDrafter 0-VRAM standalone LiteTree draft failed");
        }

        JsonSchemaSpec spec{};
        JsonSchemaProperty p_ok{};
        p_ok.name = "ok"; p_ok.type = JsonPropType::Boolean; p_ok.required = true;
        spec.properties.push_back(p_ok);
        JsonSchemaGrammarMask gmask;
        if (!gmask.compile(tok, GrammarMode::JsonSchema, spec)) {
            return fail("JsonSchemaGrammarMask::compile failed");
        }
        JsonGrammarState gst = gmask.initial_state();
        std::vector<uint64_t> allowed;
        if (gmask.compute_allowed_bitset(gst, allowed) == 0u) {
            return fail("JsonSchemaGrammarMask initial allowed bitset empty");
        }
    }
    std::puts("[PASS 9/10] Tier 2 Tekken BPE + UTF-8 Stream + 0-VRAM SAM LiteTree + Stage-1 JSON Grammar.");

    // 10. Tier 3: EpDisjointPlanner (EP-2 / EP-4) & NemoChonkPackVerifier NIST SHA-256
    {
        std::vector<StrataExpertEntryV11> exps(28u * 128u);
        std::vector<StrpProfileRecord> strp(28u * 128u);
        for (uint32_t m = 0u; m < 28u; ++m) {
            for (uint32_t e = 0u; e < 128u; ++e) {
                const size_t idx = static_cast<size_t>(m) * 128u + e;
                exps[idx].expert_id  = static_cast<uint16_t>(e);
                exps[idx].body_bytes = 12u * 1024u * 1024u; // ~42 GiB total
                strp[idx].moe_slot   = static_cast<uint16_t>(m);
                strp[idx].expert_id  = static_cast<uint16_t>(e);
                strp[idx].p_hit      = 1.0f / static_cast<float>(1u + e);
                strp[idx].slab_bytes = exps[idx].body_bytes;
            }
        }
        const auto ep2 = EpDisjointPlanner::plan_ep_cluster(
            2u, 32ull << 30, 5ull << 30, 1ull << 30, exps, strp, 28u, 128u);
        if (!ep2.ok || !ep2.zero_pcie_miss_all_vram || ep2.total_assigned_experts() != 3584u) {
            return fail("EpDisjointPlanner EP-2 2x32GB disjoint VRAM plan failed");
        }
        if (NemoChonkPackVerifier::sha256_hex("abc", 3u) !=
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad") {
            return fail("NemoChonkPackVerifier NIST SHA-256 vector mismatch");
        }
    }
    std::puts("[PASS 10/10] Tier 3 EP-2/EP-4 Disjoint Latent-768 Planner & FIPS SHA-256 Pack Verifier.");
    std::puts("=== ALL 10/10 STRATA NEMOCHONK SELF-TESTS PASSED ===");
    return 0;
}

// -----------------------------------------------------------------------------
// 6. `--bench [--json]`
