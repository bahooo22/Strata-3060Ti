// tests: unit_test_sampling.cuh - part 04 of the unit_test split. eProf peer, gumbel clamp, gpu sampling, mxfp4 tc grouped, mmproj, dsa indexer tc

static bool test_eprof_peer_interleave_placement() {
    const int E = 512;
    std::vector<int> ordered((size_t)E);
    // Non-identity hot order (reversed + shuffled) to catch any slot-index vs expert-id confusion
    for (int i = 0; i < E; ++i) ordered[(size_t)i] = (E - 1 - ((i * 73 + 19) % E));
    // Verify permutation is unique
    std::vector<int> rank((size_t)E, -1);
    for (int i = 0; i < E; ++i) rank[(size_t)ordered[(size_t)i]] = i;

    struct Case { int vram; int peer; bool interleave; };
    const Case cases[] = {
        {126, 253, true},
        {193, 231, true},
        {300, 100, true},
        {193, 231, false},
        {193, 0,   true},
    };
    for (const auto& tc : cases) {
        std::vector<int> e2s((size_t)E, -1), s2e((size_t)tc.vram, -1);
        std::vector<uint64_t> lru((size_t)tc.vram, 0);
        std::vector<int> pe2s((size_t)E, -1), ps2e((size_t)tc.peer, -1);
        std::vector<bool> in_v((size_t)E, false), in_p((size_t)E, false);
        nc_assign_vram_peer_slots(ordered, tc.vram, tc.peer, tc.interleave,
                                  e2s, s2e, lru, pe2s, ps2e, in_v, in_p);
        int v_cnt = 0, p_cnt = 0;
        for (int e = 0; e < E; ++e) {
            if (in_v[(size_t)e] && in_p[(size_t)e]) {
                std::printf("[FAIL] eprof placement overlap on expert %d\n", e);
                return false;
            }
            if (in_v[(size_t)e]) {
                v_cnt++;
                int s = e2s[(size_t)e];
                if (s < 0 || s >= tc.vram || s2e[(size_t)s] != e || lru[(size_t)s] != 1) {
                    std::printf("[FAIL] eprof VRAM bijection mismatch e=%d s=%d\n", e, s);
                    return false;
                }
            }
            if (in_p[(size_t)e]) {
                p_cnt++;
                int s = pe2s[(size_t)e];
                if (s < 0 || s >= tc.peer || ps2e[(size_t)s] != e) {
                    std::printf("[FAIL] eprof Peer bijection mismatch e=%d s=%d\n", e, s);
                    return false;
                }
            }
        }
        if (v_cnt != tc.vram || p_cnt != tc.peer) {
            std::printf("[FAIL] eprof placement counts %d/%d vs %d/%d\n", v_cnt, p_cnt, tc.vram, tc.peer);
            return false;
        }
        // Monotonic hotness order on each GPU (coldest at tail for --elastic eviction)
        for (int s = 1; s < tc.vram; ++s) {
            if (rank[(size_t)s2e[(size_t)s]] <= rank[(size_t)s2e[(size_t)(s - 1)]]) {
                std::printf("[FAIL] eprof GPU0 non-monotonic hotness at slot %d\n", s);
                return false;
            }
        }
        for (int s = 1; s < tc.peer; ++s) {
            if (rank[(size_t)ps2e[(size_t)s]] <= rank[(size_t)ps2e[(size_t)(s - 1)]]) {
                std::printf("[FAIL] eprof Peer GPU1 non-monotonic hotness at slot %d\n", s);
                return false;
            }
        }
        // Interleaved mode must split top 2*min(vram,peer) experts 50/50
        if (tc.interleave && tc.vram > 0 && tc.peer > 0) {
            const int top2 = 2 * std::min(tc.vram, tc.peer);
            int top_g = 0, top_p = 0;
            for (int i = 0; i < top2; ++i) {
                int e = ordered[(size_t)i];
                if (in_v[(size_t)e]) top_g++;
                if (in_p[(size_t)e]) top_p++;
            }
            if (top_g != top2 / 2 || top_p != top2 / 2) {
                std::printf("[FAIL] eprof peer balance %d vs %d (expected %d each)\n", top_g, top_p, top2 / 2);
                return false;
            }
        }
    }
    std::printf("[PASS/CHECK] eprof + Peer 1:1 balanced placement (5 cases, bijection + monotonic + 50/50 top split): OK\n");
    return true;
}

// Regression (fork PR #67): the top 24 SplitMix bits 0xFFFFFF + 0.5 round to 1.0 in float, -logf(-logf(1)) = +inf, and a token with
// logit -20 beat logit 0. With the draw clamped below 1 the logit-0 token must win for this seed.
static bool test_gumbel_top_draw_clamp() {
    float h[2] = {-20.0f, 0.0f};
    float* d_logits = nullptr;
    float* d_val = nullptr;
    int32_t* d_id = nullptr;
    cudaMalloc(&d_logits, sizeof(h));
    cudaMalloc(&d_val, 64 * sizeof(float));
    cudaMalloc(&d_id, 64 * sizeof(int32_t));
    cudaMemcpy(d_logits, h, sizeof(h), cudaMemcpyHostToDevice);
    nc_sample_gumbel_f32(d_logits, 2, 1.0f, 0.0f, 0x70c243c2e68f4879ULL, d_id, d_val, nullptr);
    int32_t id = -1;
    cudaMemcpy(&id, d_id, sizeof(int32_t), cudaMemcpyDeviceToHost);
    cudaFree(d_logits); cudaFree(d_val); cudaFree(d_id);
    const bool ok = (id == 1);
    std::printf("[%s] Gumbel sampler top-draw clamp (seed 0x70c243c2e68f4879, logits [-20, 0]): picked %d\n", ok ? "PASS/CHECK" : "FAIL", (int)id);
    return ok;
}

static bool test_gpu_sampling() {
    const int V = 262144;
    std::vector<float> h_logits(V, -20.0f);
    h_logits[100] = 10.0f;
    h_logits[200] = 10.0f;
    h_logits[300] = 0.0f; // below min_p=0.05 cutoff (exp(-10) << 0.05)

    float* d_logits = nullptr;
    float* d_max_val = nullptr;
    int32_t* d_out_id = nullptr;
    int32_t* d_cand_cnt = nullptr;
    float* d_cand_val = nullptr;
    int32_t* d_cand_id = nullptr;
    cudaMalloc(&d_logits, (size_t)V * sizeof(float));
    cudaMalloc(&d_max_val, 64 * sizeof(float));
    cudaMalloc(&d_out_id, 64 * sizeof(int32_t));
    cudaMalloc(&d_cand_cnt, sizeof(int32_t));
    cudaMalloc(&d_cand_val, 1024 * sizeof(float));
    cudaMalloc(&d_cand_id, (1024 + 64) * sizeof(int32_t));
    cudaMemcpy(d_logits, h_logits.data(), (size_t)V * sizeof(float), cudaMemcpyHostToDevice);

    int c100 = 0, c200 = 0, bad = 0;
    for (uint64_t s = 1; s <= 100; ++s) {
        nc_sample_gumbel_f32(d_logits, V, 1.0f, 0.05f, s * 1337ULL, d_out_id, d_max_val, nullptr);
        int32_t id = -1;
        cudaMemcpy(&id, d_out_id, sizeof(int32_t), cudaMemcpyDeviceToHost);
        if (id == 100) c100++;
        else if (id == 200) c200++;
        else bad++;
    }

    nc_filter_logits_f32(d_logits, V, 1.0f, 0.05f, d_max_val, d_cand_cnt, d_cand_val, d_cand_id, 1024, nullptr);
    int32_t cnt = -1;
    cudaMemcpy(&cnt, d_cand_cnt, sizeof(int32_t), cudaMemcpyDeviceToHost);

    cudaFree(d_logits); cudaFree(d_max_val); cudaFree(d_out_id);
    cudaFree(d_cand_cnt); cudaFree(d_cand_val); cudaFree(d_cand_id);

    bool pass = (bad == 0 && c100 > 25 && c200 > 25 && cnt == 2);
    std::printf("[%s] GPU Sampling (V=%d): c100=%d c200=%d bad=%d filtered_cnt=%d\n",
                pass ? "PASS/CHECK" : "FAIL", V, c100, c200, bad, cnt);
    return pass;
}

static bool test_mxfp4_tc_grouped_parity() {
#if defined(STRATA_USE_HIP)
    std::printf("[PASS/CHECK] MXFP4 Grouped WMMA TC: skipped on HIP (nvcuda::wmma kernels are CUDA-only)\n");
    return true;
#endif
    if (!nc_device_has_bf16_tc(0)) {
        std::printf("[PASS/CHECK] MXFP4 Grouped WMMA TC: skipped on sm_%d (< sm_80)\n", nc_device_sm_version(0));
        return true;
    }
    const int T = 32, L = 768, I = 768;
    const float clamp_s = 16.0f;
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<uint8_t> h_w1p(I * L / 2), h_w1s(I * L / 32);
    std::vector<uint8_t> h_w2p(L * I / 2), h_w2s(L * I / 32);
    for (auto& b : h_w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w1s) b = (uint8_t)(124 + (rng() % 5));
    for (auto& b : h_w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w2s) b = (uint8_t)(124 + (rng() % 5));

    std::vector<uint16_t> h_lat_bf16((size_t)T * L);
    std::vector<float> h_lat_f32((size_t)T * L);
    for (size_t i = 0; i < h_lat_f32.size(); ++i) {
        h_lat_bf16[i] = f32_to_bf16(dist(rng));
        uint32_t u = (uint32_t)h_lat_bf16[i] << 16;
        std::memcpy(&h_lat_f32[i], &u, 4);
    }
    std::vector<int32_t> h_toks(T);
    std::vector<float> h_wts(T, 0.5f);
    for (int t = 0; t < T; ++t) h_toks[t] = t;

    uint8_t *dw1p, *dw1s, *dw2p, *dw2s;
    __nv_bfloat16 *d_lat, *d_inter;
    float *d_acc_ref, *d_acc_tc, *d_wts;
    int32_t *d_toks;
    GpuExpertGroup *d_grp;
    cudaMalloc(&dw1p, h_w1p.size()); cudaMalloc(&dw1s, h_w1s.size());
    cudaMalloc(&dw2p, h_w2p.size()); cudaMalloc(&dw2s, h_w2s.size());
    cudaMalloc(&d_lat, h_lat_bf16.size() * 2);
    cudaMalloc(&d_inter, (size_t)T * I * 2);
    cudaMalloc(&d_acc_ref, (size_t)T * L * 4);
    cudaMalloc(&d_acc_tc, (size_t)T * L * 4);
    cudaMalloc(&d_toks, T * 4); cudaMalloc(&d_wts, T * 4);
    cudaMalloc(&d_grp, sizeof(GpuExpertGroup));

    cudaMemcpy(dw1p, h_w1p.data(), h_w1p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw1s, h_w1s.data(), h_w1s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2p, h_w2p.data(), h_w2p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2s, h_w2s.data(), h_w2s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_lat, h_lat_bf16.data(), h_lat_bf16.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_toks, h_toks.data(), T * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wts, h_wts.data(), T * 4, cudaMemcpyHostToDevice);
    GpuExpertGroup hgrp_tc{dw1p, dw1s, dw2p, dw2s, 0, T};
    std::vector<GpuExpertGroup> hgrp_ref;
    for (int off = 0; off < T; off += 8) {
        hgrp_ref.push_back(GpuExpertGroup{dw1p, dw1s, dw2p, dw2s, off, std::min(8, T - off)});
    }
    GpuExpertGroup* d_grp_ref = nullptr;
    cudaMalloc(&d_grp_ref, hgrp_ref.size() * sizeof(GpuExpertGroup));
    cudaMemcpy(d_grp_ref, hgrp_ref.data(), hgrp_ref.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
    cudaMemcpy(d_grp, &hgrp_tc, sizeof(hgrp_tc), cudaMemcpyHostToDevice);

    cudaMemset(d_acc_ref, 0, (size_t)T * L * 4);
    cudaMemset(d_acc_tc, 0, (size_t)T * L * 4);
    nc_mxfp4_experts_gpu_grouped(d_lat, d_grp_ref, (int)hgrp_ref.size(), d_toks, d_wts, d_inter, d_acc_ref, L, I, clamp_s, nullptr, false);
    nc_mxfp4_experts_gpu_grouped(d_lat, d_grp, 1, d_toks, d_wts, d_inter, d_acc_tc, L, I, clamp_s, nullptr, true);
    cudaDeviceSynchronize();
    cudaFree(d_grp_ref);

    std::vector<float> ref((size_t)T * L), tc((size_t)T * L);
    cudaMemcpy(ref.data(), d_acc_ref, (size_t)T * L * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(tc.data(), d_acc_tc, (size_t)T * L * 4, cudaMemcpyDeviceToHost);
    double dot = 0, na = 0, nb = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        dot += (double)ref[i] * tc[i];
        na  += (double)ref[i] * ref[i];
        nb  += (double)tc[i] * tc[i];
    }
    double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
    cudaEvent_t ev0, ev1, ev2;
    cudaEventCreate(&ev0); cudaEventCreate(&ev1); cudaEventCreate(&ev2);
    // Warmup + saturated benchmark (64 groups x 32 tokens, L=3072, I=1024)
    const int G_sat = 64, L_sat = 3072, I_sat = 1024;
    std::vector<uint8_t> hw1p_s(I_sat * L_sat / 2, 0x35), hw1s_s(I_sat * L_sat / 32, 127);
    std::vector<uint8_t> hw2p_s(L_sat * I_sat / 2, 0x35), hw2s_s(L_sat * I_sat / 32, 127);
    uint8_t *dw1p_s, *dw1s_s, *dw2p_s, *dw2s_s;
    __nv_bfloat16 *d_lat_s, *d_inter_s;
    float *d_acc_s, *d_wts_s;
    int32_t *d_toks_s;
    GpuExpertGroup *d_grp_tc_s, *d_grp_ref_s;
    cudaMalloc(&dw1p_s, hw1p_s.size()); cudaMalloc(&dw1s_s, hw1s_s.size());
    cudaMalloc(&dw2p_s, hw2p_s.size()); cudaMalloc(&dw2s_s, hw2s_s.size());
    cudaMalloc(&d_lat_s, (size_t)T * L_sat * 2);
    cudaMalloc(&d_inter_s, (size_t)G_sat * T * I_sat * 2);
    cudaMalloc(&d_acc_s, (size_t)T * L_sat * 4);
    cudaMalloc(&d_toks_s, (size_t)G_sat * T * 4);
    cudaMalloc(&d_wts_s, (size_t)G_sat * T * 4);
    std::vector<int32_t> h_toks_s(G_sat * T);
    for (int i = 0; i < G_sat * T; ++i) h_toks_s[i] = i % T;
    std::vector<float> h_wts_s(G_sat * T, 0.125f);
    cudaMemcpy(dw1p_s, hw1p_s.data(), hw1p_s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw1s_s, hw1s_s.data(), hw1s_s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2p_s, hw2p_s.data(), hw2p_s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2s_s, hw2s_s.data(), hw2s_s.size(), cudaMemcpyHostToDevice);
    cudaMemset(d_lat_s, 0x3C, (size_t)T * L_sat * 2);
    cudaMemcpy(d_toks_s, h_toks_s.data(), h_toks_s.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wts_s, h_wts_s.data(), h_wts_s.size() * 4, cudaMemcpyHostToDevice);
    std::vector<GpuExpertGroup> v_tc_s, v_ref_s;
    for (int g = 0; g < G_sat; ++g) {
        v_tc_s.push_back(GpuExpertGroup{dw1p_s, dw1s_s, dw2p_s, dw2s_s, g * T, T});
        for (int off = 0; off < T; off += 8)
            v_ref_s.push_back(GpuExpertGroup{dw1p_s, dw1s_s, dw2p_s, dw2s_s, g * T + off, 8});
    }
    cudaMalloc(&d_grp_tc_s, v_tc_s.size() * sizeof(GpuExpertGroup));
    cudaMalloc(&d_grp_ref_s, v_ref_s.size() * sizeof(GpuExpertGroup));
    cudaMemcpy(d_grp_tc_s, v_tc_s.data(), v_tc_s.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
    cudaMemcpy(d_grp_ref_s, v_ref_s.data(), v_ref_s.size() * sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);
    nc_mxfp4_experts_gpu_grouped(d_lat_s, d_grp_ref_s, (int)v_ref_s.size(), d_toks_s, d_wts_s, d_inter_s, d_acc_s, L_sat, I_sat, clamp_s, nullptr, false);
    nc_mxfp4_experts_gpu_grouped(d_lat_s, d_grp_tc_s, (int)v_tc_s.size(), d_toks_s, d_wts_s, d_inter_s, d_acc_s, L_sat, I_sat, clamp_s, nullptr, true);
    cudaDeviceSynchronize();
    cudaEventRecord(ev0);
    for (int it = 0; it < 5; ++it)
        nc_mxfp4_experts_gpu_grouped(d_lat_s, d_grp_ref_s, (int)v_ref_s.size(), d_toks_s, d_wts_s, d_inter_s, d_acc_s, L_sat, I_sat, clamp_s, nullptr, false);
    cudaEventRecord(ev1);
    for (int it = 0; it < 5; ++it)
        nc_mxfp4_experts_gpu_grouped(d_lat_s, d_grp_tc_s, (int)v_tc_s.size(), d_toks_s, d_wts_s, d_inter_s, d_acc_s, L_sat, I_sat, clamp_s, nullptr, true);
    cudaEventRecord(ev2);
    cudaEventSynchronize(ev2);
    float ref_ms = 0.0f, tc_ms = 0.0f;
    cudaEventElapsedTime(&ref_ms, ev0, ev1);
    cudaEventElapsedTime(&tc_ms, ev1, ev2);
    cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2);
    cudaFree(dw1p_s); cudaFree(dw1s_s); cudaFree(dw2p_s); cudaFree(dw2s_s);
    cudaFree(d_lat_s); cudaFree(d_inter_s); cudaFree(d_acc_s); cudaFree(d_toks_s); cudaFree(d_wts_s);
    cudaFree(d_grp_tc_s); cudaFree(d_grp_ref_s);
    std::printf("[PASS/CHECK] MXFP4 Grouped WMMA TC (T=%d, L=%d, I=%d): cos=%.7f | 64x32-tok (L=3072,I=1024): ref=%.3fms tc=%.3fms (%.2fx)\n",
                T, L, I, cos_sim, ref_ms * 0.2f, tc_ms * 0.2f, ref_ms / (tc_ms + 1e-6f));

    cudaFree(dw1p); cudaFree(dw1s); cudaFree(dw2p); cudaFree(dw2s);
    cudaFree(d_lat); cudaFree(d_inter); cudaFree(d_acc_ref); cudaFree(d_acc_tc);
    cudaFree(d_toks); cudaFree(d_wts); cudaFree(d_grp);
    return cos_sim > 0.999;
}

static bool test_mmproj_gguf() {
    NcMmprojEncoder enc;
    std::vector<uint16_t> out;
    int toks = 0;
    std::string err;
    if (enc.encode_rgb(nullptr, 0, 0, out, toks, err)) {
        std::printf("[FAIL] mmproj encode_rgb should fail when unloaded\n");
        return false;
    }
    const char* mp = std::getenv("STRATA_TEST_MMPROJ");
    FILE* fp = (mp && mp[0]) ? std::fopen(mp, "rb") : nullptr;
    if (!fp) {
        std::printf("[PASS/CHECK] mmproj GGUF guard OK (STRATA_TEST_MMPROJ unset, skipped live encode)\n");
        return true;
    }
    std::fclose(fp);
    if (!enc.load(mp, 0, err)) {
        std::printf("[FAIL] mmproj load failed: %s\n", err.c_str());
        return false;
    }
    std::vector<uint8_t> rgb(56 * 56 * 3, 128);
    if (!enc.encode_rgb(rgb.data(), 56, 56, out, toks, err)) {
        std::printf("[FAIL] mmproj encode_rgb(56x56) failed: %s\n", err.c_str());
        return false;
    }
    bool pass = (toks == 5 && (int)out.size() == 5 * 3072);
    std::printf("[%s] mmproj GGUF Pixtral (56x56 -> %d vision tokens, dim=%d)\n",
                pass ? "PASS/CHECK" : "FAIL", toks, enc.config().projection_dim);
    return pass;
}

#if !defined(STRATA_USE_HIP)
// Test the score-only interface directly. A single nonzero BF16 component
// per head gives an independent reference, including negative dot products.
static bool test_dsa_score_tiles() {
    if (!nc_device_has_bf16_tc(0)) return true;
    constexpr int H = 4, D = 128, rows = 32, depth = 65537;
    const float scale = 1.0f / std::sqrt(float(H * D));
    std::vector<uint16_t> q(rows * H * D), w(rows * H), k(depth * D);
    std::vector<float> scores(rows * depth);
    for (int r = 0; r < rows; ++r) {
        for (int h = 0; h < H; ++h) {
            const int d = (r * 13 + h * 37) % D;
            q[(r * H + h) * D + d] = f32_to_bf16(float((r + h) % 4 + 1));
            w[r * H + h] = f32_to_bf16(float(h + 1) * (r % 2 ? -0.5f : 0.25f));
        }
    }
    for (int c = 0; c < depth; ++c)
        for (int d = 0; d < D; ++d)
            k[c * D + d] = f32_to_bf16(float((c * 19 + d * 17) % 31 - 15) / 8.0f);

    __nv_bfloat16 *dq = nullptr, *dw = nullptr, *dk = nullptr;
    float* ds = nullptr;
    bool ok = cudaMalloc(&dq, 2 * q.size()) == cudaSuccess &&
              cudaMalloc(&dw, 2 * w.size()) == cudaSuccess &&
              cudaMalloc(&dk, 2 * k.size()) == cudaSuccess &&
              cudaMalloc(&ds, sizeof(float) * scores.size()) == cudaSuccess &&
              cudaMemcpy(dq, q.data(), 2 * q.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(dw, w.data(), 2 * w.size(), cudaMemcpyHostToDevice) == cudaSuccess &&
              cudaMemcpy(dk, k.data(), 2 * k.size(), cudaMemcpyHostToDevice) == cudaSuccess;
    // Both sides of the grid-order boundary, plus partial query and key tiles.
    const int cases[][2] = {{16, 16}, {17, 83}, {31, 4095}, {32, 65536}, {32, 65537}};
    for (const auto& shape : cases) {
        const int t = shape[0], ld = shape[1], start = ld - t;
        const size_t bytes = size_t(t) * ld * sizeof(float);
        if (!ok || cudaMemset(ds, 0xff, bytes) != cudaSuccess) { ok = false; break; }
        nc_dsa_indexer_topk(dq, dw, dk, ds, nullptr, start, t, H, D, 2048,
                            nullptr, nullptr, true, true);
        if (cudaGetLastError() != cudaSuccess ||
            cudaMemcpy(scores.data(), ds, bytes, cudaMemcpyDeviceToHost) != cudaSuccess) {
            ok = false;
            break;
        }
        for (int r = 0; ok && r < t; ++r) {
            for (int c = 0; c < ld; ++c) {
                const float v = scores[size_t(r) * ld + c];
                float expected = 0.0f;
                for (int h = 0; h < H; ++h) {
                    const int d = (r * 13 + h * 37) % D;
                    const float dot = bf16_to_f32(q[(r * H + h) * D + d]) * bf16_to_f32(k[c * D + d]);
                    expected = std::fma(bf16_to_f32(w[r * H + h]) * scale, std::max(dot, 0.0f), expected);
                }
                if (c > start + r ? !std::isnan(v) : (!std::isfinite(v) || std::abs(v - expected) > 3e-6f)) {
                    std::fprintf(stderr, "DSA scores: T=%d ld=%d r=%d c=%d got=%g expected=%g\n", t, ld, r, c, v, expected);
                    ok = false;
                    break;
                }
            }
        }
    }
    cudaFree(ds); cudaFree(dk); cudaFree(dw); cudaFree(dq);
    std::printf("[%s] DSA score-only BF16 reference and causal mask\n", ok ? "PASS/CHECK" : "FAIL");
    return ok;
}
#endif

static bool test_dsa_indexer_tc_parity() {
    int cc_major = 0;
    cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, 0);
    if (cc_major < 8) {
        std::printf("[PASS/CHECK] DSA Indexer WMMA TC: skipped on sm_%d (< sm_80)\n", cc_major * 10);
        return true;
    }
    const int T = 256, kv_len = 32768, H = 4, D = 128, K = 2048;
    const int pos_start = kv_len - T;
    std::mt19937 rng(777);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<uint16_t> hq((size_t)T * H * D), hw((size_t)T * H), hk((size_t)kv_len * D);
    for (auto& v : hq) v = f32_to_bf16(dist(rng));
    for (auto& v : hw) v = f32_to_bf16(std::abs(dist(rng)) + 0.1f);
    for (auto& v : hk) v = f32_to_bf16(dist(rng));

    __nv_bfloat16 *dq, *dw, *dk;
    float* d_sc;
    int32_t *d_top_ref, *d_top_tc;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dk, hk.size() * 2);
    cudaMalloc(&d_sc, (size_t)T * kv_len * sizeof(float));
    cudaMalloc(&d_top_ref, (size_t)T * K * sizeof(int32_t));
    cudaMalloc(&d_top_tc, (size_t)T * K * sizeof(int32_t));
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);

    nc_dsa_indexer_topk(dq, dw, dk, d_sc, d_top_ref, pos_start, T, H, D, K, nullptr, nullptr, false);
    nc_dsa_indexer_topk(dq, dw, dk, d_sc, d_top_tc,  pos_start, T, H, D, K, nullptr, nullptr, true);
    cudaDeviceSynchronize();

    std::vector<int32_t> href((size_t)T * K), htc((size_t)T * K);
    cudaMemcpy(href.data(), d_top_ref, href.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(htc.data(),  d_top_tc,  htc.size() * 4,  cudaMemcpyDeviceToHost);
    int mismatch = 0;
    for (int t = 0; t < T; ++t) {
        std::set<int32_t> sref(href.begin() + (size_t)t * K, href.begin() + (size_t)(t + 1) * K);
        for (int i = 0; i < K; ++i) {
            if (!sref.count(htc[(size_t)t * K + i])) mismatch++;
        }
    }

    cudaEvent_t e0, e1, e2;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
    cudaEventRecord(e0);
    for (int it = 0; it < 5; ++it)
        nc_dsa_indexer_topk(dq, dw, dk, d_sc, d_top_ref, pos_start, T, H, D, K, nullptr, nullptr, false);
    cudaEventRecord(e1);
    for (int it = 0; it < 5; ++it)
        nc_dsa_indexer_topk(dq, dw, dk, d_sc, d_top_tc,  pos_start, T, H, D, K, nullptr, nullptr, true);
    cudaEventRecord(e2);
    cudaEventSynchronize(e2);
    float ref_ms = 0, tc_ms = 0;
    cudaEventElapsedTime(&ref_ms, e0, e1);
    cudaEventElapsedTime(&tc_ms,  e1, e2);
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(d_sc); cudaFree(d_top_ref); cudaFree(d_top_tc);

    bool pass = (mismatch <= T * 4);
    std::printf("[%s] DSA Indexer WMMA TC (T=%d, kv=%d, K=%d): mismatch=%d | ref=%.3fms tc=%.3fms (%.2fx)\n",
                pass ? "PASS/CHECK" : "FAIL", T, kv_len, K, mismatch, ref_ms * 0.2f, tc_ms * 0.2f, ref_ms / (tc_ms + 1e-6f));
    return pass;
}

static bool test_dense_bf16_prefill_cache() {
    if (!nc_device_has_bf16_tc(0)) {
        std::printf("[PASS/CHECK] Dense BF16 Prefill Cache: skipped on sm_%d (< sm_80)\n", nc_device_sm_version(0));
        return true;
    }
    const int M = 256, N = 3072, K = 3072;
    const size_t nsb = (size_t)N * (K / 256);
    std::vector<uint8_t> h_raw(nsb * 144, 0);
    for (size_t i = 0; i < nsb; ++i) {
        h_raw[i * 144 + 0] = 0x00; h_raw[i * 144 + 1] = 0x38; // d = 0.5
        h_raw[i * 144 + 4] = 0x11;
        h_raw[i * 144 + 16 + (i & 63)] = (uint8_t)(0x23 + (i & 15));
    }
    std::mt19937 rng(909);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<uint16_t> h_a((size_t)M * K);
    for (auto& v : h_a) v = f32_to_bf16(dist(rng));

    uint8_t* d_raw = nullptr;
    __nv_bfloat16 *d_a = nullptr, *d_c_deq = nullptr, *d_c_cache = nullptr, *d_scr = nullptr, *d_bf16 = nullptr;
    cudaMalloc(&d_raw, h_raw.size());
    cudaMalloc(&d_a, h_a.size() * 2);
    cudaMalloc(&d_c_deq, (size_t)M * N * 2);
    cudaMalloc(&d_c_cache, (size_t)M * N * 2);
    cudaMalloc(&d_scr, (size_t)N * K * 2);
    cudaMalloc(&d_bf16, (size_t)N * K * 2);
    cudaMemcpy(d_raw, h_raw.data(), h_raw.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(d_a, h_a.data(), h_a.size() * 2, cudaMemcpyHostToDevice);

    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);
    NcLinearWeight w;
    w.qtype = NcQuantType::Q4_K;
    w.raw = d_raw;
    w.N = N; w.K = K;

    nc_linear(cublas, d_a, w, d_c_deq, M, d_scr, nullptr, nullptr, nullptr, (size_t)N * K);
    nc_cache_linear_bf16(w, d_bf16, nullptr);
    w.bf16 = d_bf16;
    nc_linear(cublas, d_a, w, d_c_cache, M, d_scr, nullptr, nullptr, nullptr, (size_t)N * K);
    cudaDeviceSynchronize();

    std::vector<uint16_t> h_deq((size_t)M * N), h_cache((size_t)M * N);
    cudaMemcpy(h_deq.data(), d_c_deq, h_deq.size() * 2, cudaMemcpyDeviceToHost);
    cudaMemcpy(h_cache.data(), d_c_cache, h_cache.size() * 2, cudaMemcpyDeviceToHost);
    int diff = 0;
    for (size_t i = 0; i < h_deq.size(); ++i) if (h_deq[i] != h_cache[i]) diff++;

    cudaEvent_t e0, e1, e2;
    cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
    w.bf16 = nullptr;
    cudaEventRecord(e0);
    for (int it = 0; it < 20; ++it)
        nc_linear(cublas, d_a, w, d_c_deq, M, d_scr, nullptr, nullptr, nullptr, (size_t)N * K);
    cudaEventRecord(e1);
    w.bf16 = d_bf16;
    for (int it = 0; it < 20; ++it)
        nc_linear(cublas, d_a, w, d_c_cache, M, d_scr, nullptr, nullptr, nullptr, (size_t)N * K);
    cudaEventRecord(e2);
    cudaEventSynchronize(e2);
    float ms_deq = 0, ms_cache = 0;
    cudaEventElapsedTime(&ms_deq, e0, e1);
    cudaEventElapsedTime(&ms_cache, e1, e2);
    cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);
    cublasDestroy(cublas);
    cudaFree(d_raw); cudaFree(d_a); cudaFree(d_c_deq); cudaFree(d_c_cache); cudaFree(d_scr); cudaFree(d_bf16);

    bool pass = (diff == 0);
    std::printf("[%s] Dense BF16 Prefill Cache (Q4_K M=%d N=%d K=%d): diff=%d | deq=%.3fms cached=%.3fms (%.2fx)\n",
                pass ? "PASS/CHECK" : "FAIL", M, N, K, diff, ms_deq / 20.0f, ms_cache / 20.0f, ms_deq / (ms_cache + 1e-6f));
    return pass;
}

// Default CPU expert pool size must come from the CPUs this process may use, not every online CPU (CPU only).
static bool test_auto_cpu_threads() {
    const int usable = nc_usable_cpu_count();
    const int auto_thr = nc_auto_cpu_threads();
    const int hc = static_cast<int>(std::thread::hardware_concurrency());
    bool ok = usable >= 1 && auto_thr >= 1 && auto_thr <= usable && (hc <= 0 || usable <= hc);
#if defined(__linux__)
    ok = ok && auto_thr <= std::max(1, usable - 3);
#endif
    CpuMxfp4Pool pool;   // num_threads = 0 -> auto
    ok = ok && pool.num_threads() == auto_thr;
    std::printf("[PASS/CHECK] Auto CPU threads: usable=%d of %d online -> pool=%d: %s\n",
                usable, hc, pool.num_threads(), ok ? "OK" : "FAIL");
    return ok;
}

// --peer-auto decision (no GPU needed): 2x RTX 3090, M.2 PCIe 4.0 x4 (~6.5 GB/s) vs Thunderbolt PCIe 3.0 x4 (~2.6 GB/s).
// MTP verify rollback (nc_rollback_copy): each descriptor gets exactly its history slot `accepted`, for aligned
// (uint4 path) and misaligned / odd-sized (byte path) buffers, every accepted index of a 6-slot history.
static bool test_rollback_copy() {
    const size_t sizes[4] = {4096, 1536, 1000, 786432};   // aligned, aligned, odd, the Nano SSM state
    const size_t offs[4]  = {0, 0, 3, 0};                  // the third one starts misaligned
    const int slots = 6;
    std::vector<uint8_t*> d_dst(4, nullptr), d_hist(4, nullptr);
    std::vector<NcRollbackDesc> descs(4);
    size_t max_b = 0;
    bool ok = true;
    for (int i = 0; i < 4; ++i) {
        ok = ok && cudaMalloc(&d_dst[i], sizes[i] + 16) == cudaSuccess && cudaMalloc(&d_hist[i], sizes[i] * slots + 16) == cudaSuccess;
        if (!ok) break;
        std::vector<uint8_t> h(sizes[i] * slots);
        for (size_t k = 0; k < h.size(); ++k) h[k] = (uint8_t)((k * 131u + (size_t)i * 17u) ^ (k >> 9));
        cudaMemcpy(d_hist[i] + offs[i], h.data(), h.size(), cudaMemcpyHostToDevice);
        cudaMemset(d_dst[i], 0xA5, sizes[i] + 16);
        descs[(size_t)i] = {d_dst[i] + offs[i], d_hist[i] + offs[i], (unsigned long long)sizes[i]};
        max_b = std::max(max_b, sizes[i]);
    }
    NcRollbackDesc* d_desc = nullptr;
    ok = ok && cudaMalloc(&d_desc, sizeof(NcRollbackDesc) * 4) == cudaSuccess &&
         cudaMemcpy(d_desc, descs.data(), sizeof(NcRollbackDesc) * 4, cudaMemcpyHostToDevice) == cudaSuccess;
    for (int acc = 0; ok && acc < slots; ++acc) {
        nc_rollback_copy(d_desc, 4, acc, max_b, 0);
        ok = cudaDeviceSynchronize() == cudaSuccess;
        for (int i = 0; ok && i < 4; ++i) {
            std::vector<uint8_t> got(sizes[i] + 16), want(sizes[i]);
            cudaMemcpy(got.data(), d_dst[i], got.size(), cudaMemcpyDeviceToHost);
            cudaMemcpy(want.data(), d_hist[i] + offs[i] + (size_t)acc * sizes[i], sizes[i], cudaMemcpyDeviceToHost);
            ok = std::equal(want.begin(), want.end(), got.begin() + (ptrdiff_t)offs[i]);
            for (size_t k = 0; ok && k < offs[i]; ++k) ok = got[k] == 0xA5;                       // nothing before
            for (size_t k = offs[i] + sizes[i]; ok && k < got.size(); ++k) ok = got[k] == 0xA5;   // nothing after
        }
    }
    for (int i = 0; i < 4; ++i) { if (d_dst[i]) cudaFree(d_dst[i]); if (d_hist[i]) cudaFree(d_hist[i]); }
    if (d_desc) cudaFree(d_desc);
    std::printf("[PASS/CHECK] MTP rollback copy kernel (4 descriptors incl. misaligned/odd size, accepted 0..5): %s\n",
                ok ? "OK" : "FAIL");
    return ok;
}

// MTP / --lookup drafts must fit one verify chunk (drafts + 1 <= max_chunk); --chunk 1 means plain decode.
static bool test_max_verify_drafts() {
    const int cases[][3] = {   // requested, max_chunk, expected
        {3, 1, 0}, {5, 1, 0}, {3, 2, 1}, {3, 3, 2}, {3, 4, 3}, {5, 4, 3},
        {2, 256, 2}, {5, 256, 5}, {0, 256, 0}, {-1, 4, 0}, {3, 0, 0}};
    bool ok = true;
    for (const auto& c : cases) ok = ok && nc_max_verify_drafts(c[0], c[1]) == c[2];
    std::printf("[PASS/CHECK] MTP / lookup drafts clamped to one verify chunk (11 cases incl. --chunk 1): %s\n", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_peer_link_decision() {
    auto link = [](double gbs, double us, size_t mem = 24ull << 30, int sm = 86) {
        NcHostLink l; l.ok = true; l.h2d_gbs = gbs; l.d2h_small_us = us; l.total_mem = mem; l.sm_version = sm; return l;
    };
    const NcHostLink m2 = link(6.5, 18.0), tb = link(2.6, 30.0);
    bool ok = true;
    ok = ok && nc_peer_link_better(tb, m2);                        // eGPU primary, M.2 peer: swap
    ok = ok && !nc_peer_link_better(m2, tb);                       // already right
    ok = ok && !nc_peer_link_better(m2, m2);                       // equal links: keep
    ok = ok && nc_peer_link_better(link(4.0, 20.0), link(5.6, 22.0));    // exactly 1.4x bandwidth, exactly 1.1x latency
    ok = ok && !nc_peer_link_better(link(4.0, 20.0), link(5.59, 20.0));  // just under 1.4x
    ok = ok && !nc_peer_link_better(link(4.0, 20.0), link(8.0, 22.1));   // faster but latency over 1.1x
    NcHostLink bad = m2; bad.ok = false;
    ok = ok && !nc_peer_link_better(tb, bad) && !nc_peer_link_better(bad, m2);
    ok = ok && !nc_peer_link_better(tb, link(0.0, 18.0)) && !nc_peer_link_better(tb, link(std::nan(""), 18.0));
    ok = ok && nc_peer_swap_safe(tb, m2);                          // same SM and VRAM
    ok = ok && nc_peer_swap_safe(link(2.6, 30.0, 24ull << 30), link(6.5, 18.0, 23ull << 30));   // within 5%
    ok = ok && !nc_peer_swap_safe(link(2.6, 30.0, 16ull << 30), link(6.5, 18.0, 24ull << 30));  // VRAM differs
    ok = ok && !nc_peer_swap_safe(link(2.6, 30.0, 16ull << 30, 120), link(6.5, 18.0, 16ull << 30, 89));   // SM differs
    std::printf("[PASS/CHECK] --peer-auto link decision (better / keep / thresholds / invalid / swap guard): %s\n",
                ok ? "OK" : "FAIL");
    return ok;
}

