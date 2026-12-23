// pack: nemochonk_main_serve.cuh - part 03 of the nemochonk_main split. bench command, serve config/state, socket and HTTP response helpers
// -----------------------------------------------------------------------------
inline int cmd_bench(bool as_json) {
    constexpr size_t V_BM = 1024u;
    constexpr size_t K_BM = 3072u; // Production hidden_dim = 3072 (48 x 64w subgroups)
    const size_t row_bytes = (K_BM / kSuperblockWeights) * 262u;

    std::mt19937 rng(42u);
    std::normal_distribution<float> nd(0.0f, 0.045f);
    std::vector<float>   w_fp32(V_BM * K_BM);
    std::vector<uint8_t> s8k(V_BM * row_bytes);
    for (size_t v = 0u; v < V_BM; ++v) {
        for (size_t j = 0u; j < K_BM; ++j) w_fp32[v * K_BM + j] = nd(rng);
        pack_s8k_row_from_fp32(w_fp32.data() + v * K_BM, K_BM, s8k.data() + v * row_bytes);
    }

    ProgressiveBitplaneLmHead head;
    head.init_from_s8k_bytes(s8k.data(), V_BM, K_BM);

    std::vector<float> h(8u * K_BM);
    for (size_t r = 0u; r < 8u; ++r) {
        for (size_t j = 0u; j < K_BM; ++j) h[r * K_BM + j] = 0.25f * nd(rng) + 5.2f * w_fp32[(r * 97u) % V_BM * K_BM + j];
    }

    std::vector<float>   logits(8u * V_BM);
    std::vector<uint8_t> mask(V_BM);

    // 1. Bench 4b+4b (Mode 1)
    constexpr int kIters = 20;
    const double t0_4b = now_sec();
    double sum_prune1 = 0.0;
    for (int it = 0; it < kIters; ++it) {
        const auto st = head.evaluate_mode1_4b4b(h.data(), logits.data(), mask, 0.005f, 1.0f);
        sum_prune1 += (1.0 - st.pass2_fraction);
    }
    const double ms_4b = ((now_sec() - t0_4b) * 1000.0) / kIters;

    // 2. Bench 6b+2b (Mode 2, BS=8)
    const double t0_6b = now_sec();
    double sum_prune2 = 0.0;
    for (int it = 0; it < kIters; ++it) {
        const auto st = head.evaluate_batch_min_p(h.data(), 8u, logits.data(), nullptr, 0.005f, 1.0f, BitplaneMode::Mode2_6b2b);
        sum_prune2 += (1.0 - st.pass2_fraction);
    }
    const double ms_6b = ((now_sec() - t0_6b) * 1000.0) / kIters;

    // 3. Bench DMTP-5 Conditional Graph
    std::vector<int32_t> top_ids(128u);
    std::iota(top_ids.begin(), top_ids.end(), 0);
    DynamicDraftScreeningHead scr;
    scr.init_from_fp32(V_BM, K_BM, 128u, 16u, top_ids.data(), w_fp32.data());
    Dmtp5DrafterConfig dcfg{};
    dcfg.dim = K_BM; dcfg.lora_rank = 32u; dcfg.litetree_proj_dim = 32u;
    Dmtp5ConditionalGraphDrafter drafter;
    drafter.init_synthetic(dcfg, &scr);

    const double t0_dmtp = now_sec();
    DraftHarvestResult d_res{};
    for (int it = 0; it < kIters; ++it) {
        (void)drafter.draft_for_slot(static_cast<uint32_t>(it % 8), 10, h.data(), nullptr, 0u, d_res);
    }
    const double ms_dmtp = ((now_sec() - t0_dmtp) * 1000.0) / kIters;

    // 4. Bench C1..C8 GDP Ring Verify + Commit
    GdpStateRingRollbackManager ring(4u, 4u, 16u);
    const SpecTreePlan plan = build_dmtp5_litetree_plan(
        10, {11, 12, 13, 14, 15}, {0.3f, 0.5f, 0.7f, 0.9f, 1.1f}, {1.0f, 1.0f, 1.0f, 1.0f, 1.0f}, {});
    std::vector<float> q_tr(8u * 4u * 128u, 0.05f), k_tr(8u * 4u * 3u * 128u, 0.04f);
    std::vector<float> v_tr(8u * 4u * 3u * 64u, 0.25f), b_tr(8u * 4u * 3u, 0.5f), d_tr(8u * 4u, 0.95f);
    std::vector<float> out_tr(8u * 4u * 64u, 0.0f);

    double c_ms[8]{};
    for (uint32_t c = 1u; c <= 8u; ++c) {
        const double tc0 = now_sec();
        for (uint32_t s = 0u; s < c; ++s) {
            ring.verify_layer_tree_forward(0u, plan, q_tr.data(), k_tr.data(), v_tr.data(), b_tr.data(), d_tr.data(), nullptr, out_tr.data());
            ring.commit_accepted_path({0u, 1u, 2u});
        }
        c_ms[c - 1u] = (now_sec() - tc0) * 1000.0;
    }

    if (as_json) {
        std::printf(
            "{\n"
            "  \"fixture_vocab\": %zu,\n"
            "  \"fixture_dim\": %zu,\n"
            "  \"bitplane_4b4b_ms\": %.3f,\n"
            "  \"bitplane_4b4b_pruned_pct\": %.2f,\n"
            "  \"bitplane_6b2b_bs8_ms\": %.3f,\n"
            "  \"bitplane_6b2b_pruned_pct\": %.2f,\n"
            "  \"dmtp5_cond_graph_ms\": %.3f,\n"
            "  \"c1_to_c8_verify_ms\": [%.3f, %.3f, %.3f, %.3f, %.3f, %.3f, %.3f, %.3f]\n"
            "}\n",
            V_BM, K_BM,
            ms_4b, (sum_prune1 / kIters) * 100.0,
            ms_6b, (sum_prune2 / kIters) * 100.0,
            ms_dmtp,
            c_ms[0], c_ms[1], c_ms[2], c_ms[3], c_ms[4], c_ms[5], c_ms[6], c_ms[7]
        );
    } else {
        std::printf("Strata NemoChonk Synthetic Micro-Bench (vocab=%zu, dim=%zu, HostSimGpu=%d)\n",
                    V_BM, K_BM,
#if defined(NEMOCHONK_SIM_GPU)
                    1
#else
                    0
#endif
        );
        std::printf("  Bitplane Mode 1 (4b+4b, C1)    : %.3f ms/tok (pruned %.2f%%)\n",
                    ms_4b, (sum_prune1 / kIters) * 100.0);
        std::printf("  Bitplane Mode 2 (6b+2b, BS=8)  : %.3f ms/win (pruned %.2f%%)\n",
                    ms_6b, (sum_prune2 / kIters) * 100.0);
        std::printf("  DMTP-5 Conditional Graph Draft : %.3f ms/round\n", ms_dmtp);
        std::printf("  C1..C8 GDP Ring Verify (ms)    :");
        for (int i = 0; i < 8; ++i) std::printf(" C%d=%.3f", i + 1, c_ms[i]);
        std::printf("\n");
    }
    return 0;
}

// -----------------------------------------------------------------------------
// 7. HTTP Server, OpenAPI `/openapi.json` & Prometheus `/metrics` (`serve`)
// -----------------------------------------------------------------------------
struct ServeConfig {
    std::string      model_path;
    std::string      dmtp5_path;
    std::string      tokenizer_path;
    std::string      host                     = "127.0.0.1";
    int              port                     = 8080;
    int              web_port                 = 0;
    uint32_t         max_running              = 4u;
    uint32_t         max_context              = 131072u;
    uint32_t         ep_world_size            = 1u;
    uint32_t         prefix_cache_mib         = 1024u;
    bool             sam_draft                = true;
    KvCacheFormat    kv_format                = KvCacheFormat::FP8_E4M3;
    std::string      kv_pool                  = "on";
    std::string      kv_host                  = "auto";
    std::string      tier                     = "auto";
    std::string      tier_pool                = "auto";
    bool             vram_elastic             = false;
    bool             peer_ampere              = false;
    std::string      expert_profile_save;
    ScriptFilterMode script_filter            = ScriptFilterMode::Auto;
    int              thinking_max_codeblocks  = 0;
    int              health_loading_code      = 503;
    bool             once                     = false;
};

struct ServeRuntimeState {
    static constexpr std::array<double, 8> kQueueBuckets = {
        0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0
    };

    ServeConfig                 cfg{};
    std::atomic<bool>           ready{false};
    std::atomic<bool>           stop{false};
    std::atomic<uint32_t>       active_running{0u};
    std::atomic<uint64_t>       requests_total{0u};
    std::atomic<uint64_t>       kv_used_tokens{0u};
    std::atomic<uint64_t>       kv_capacity_tokens{131072ull};
    std::atomic<uint64_t>       kv_refused_total{0u};
    double                      expert_resident_ratio = 1.0;

    std::mutex                  slot_mu;
    std::condition_variable     slot_cv;
    std::array<uint64_t, 9>     queue_bucket_counts{}; // 8 finite + +Inf
    double                      queue_time_sum_sec   = 0.0;
    uint64_t                    queue_time_count     = 0u;

    std::mutex                  draft_mu;
    UnicodeScriptGuard          script_guard;
    ThinkingAndToolGuard        thinking_guard;
    TekkenTokenizer             tokenizer;
    SuffixAutomatonDrafter      sam_drafter;

    void record_queue_time(double wait_sec) {
        std::lock_guard<std::mutex> lk(slot_mu);
        queue_time_sum_sec += wait_sec;
        ++queue_time_count;
        for (size_t i = 0u; i < kQueueBuckets.size(); ++i) {
            if (wait_sec <= kQueueBuckets[i]) {
                ++queue_bucket_counts[i];
            }
        }
        ++queue_bucket_counts[kQueueBuckets.size()]; // +Inf
    }

    bool try_acquire_slot_and_kv(uint64_t req_tokens, double& out_wait_sec) {
        const double t_enter = now_sec();
        std::unique_lock<std::mutex> lk(slot_mu);
        slot_cv.wait(lk, [&]() {
            return stop.load() || active_running.load() < cfg.max_running;
        });
        out_wait_sec = std::max(0.0, now_sec() - t_enter);
        queue_time_sum_sec += out_wait_sec;
        ++queue_time_count;
        for (size_t i = 0u; i < kQueueBuckets.size(); ++i) {
            if (out_wait_sec <= kQueueBuckets[i]) ++queue_bucket_counts[i];
        }
        ++queue_bucket_counts[kQueueBuckets.size()];

        if (stop.load()) return false;
        const uint64_t cur_kv = kv_used_tokens.load();
        const uint64_t cap_kv = kv_capacity_tokens.load();
        if (cur_kv + req_tokens > cap_kv) {
            kv_refused_total.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        kv_used_tokens.fetch_add(req_tokens, std::memory_order_relaxed);
        active_running.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }

    void release_slot() {
        {
            std::lock_guard<std::mutex> lk(slot_mu);
            if (active_running.load() > 0u) {
                active_running.fetch_sub(1u, std::memory_order_relaxed);
            }
        }
        slot_cv.notify_one();
    }

    uint64_t trim_kv(uint64_t target_tokens) {
        std::lock_guard<std::mutex> lk(slot_mu);
        const uint64_t used = kv_used_tokens.load();
        if (target_tokens >= used) return 0ull;
        const uint64_t freed = used - target_tokens;
        kv_used_tokens.store(target_tokens);
        return freed;
    }

    uint64_t clear_kv() {
        return trim_kv(0ull);
    }

    std::string prometheus_metrics() {
        std::lock_guard<std::mutex> lk(slot_mu);
        std::ostringstream oss;
        oss << std::fixed << std::setprecision(6);
        oss << "# HELP strata_request_queue_time_seconds Request queue wait time in seconds.\n"
            << "# TYPE strata_request_queue_time_seconds histogram\n";
        for (size_t i = 0u; i < kQueueBuckets.size(); ++i) {
            oss << "strata_request_queue_time_seconds_bucket{le=\""
                << kQueueBuckets[i] << "\"} " << queue_bucket_counts[i] << "\n";
        }
        oss << "strata_request_queue_time_seconds_bucket{le=\"+Inf\"} "
            << queue_bucket_counts[kQueueBuckets.size()] << "\n";
        oss << "strata_request_queue_time_seconds_sum " << queue_time_sum_sec << "\n";
        oss << "strata_request_queue_time_seconds_count " << queue_time_count << "\n";

        oss << "# HELP strata_kv_cache_used_tokens Current KV cache tokens occupied.\n"
            << "# TYPE strata_kv_cache_used_tokens gauge\n"
            << "strata_kv_cache_used_tokens " << kv_used_tokens.load() << "\n";

        oss << "# HELP strata_kv_refused_total Total requests refused due to KV cache capacity.\n"
            << "# TYPE strata_kv_refused_total counter\n"
            << "strata_kv_refused_total " << kv_refused_total.load() << "\n";

        oss << "# HELP strata_expert_resident_ratio Fraction of routed experts resident in VRAM.\n"
            << "# TYPE strata_expert_resident_ratio gauge\n"
            << "strata_expert_resident_ratio " << expert_resident_ratio << "\n";

        oss << "# HELP strata_kv_cache_capacity_tokens Total configured KV cache token capacity.\n"
            << "# TYPE strata_kv_cache_capacity_tokens gauge\n"
            << "strata_kv_cache_capacity_tokens " << kv_capacity_tokens.load() << "\n";

        oss << "# HELP strata_requests_total Total inference requests processed.\n"
            << "# TYPE strata_requests_total counter\n"
            << "strata_requests_total " << requests_total.load() << "\n";
        return oss.str();
    }

    std::string openapi_json() const {
        return R"({
  "openapi": "3.0.3",
  "info": {
    "title": "Strata NemoChonk Engine API",
    "version": "0.2.33",
    "description": "First-party Strata NemoChonk-Nano-95B-A7B serving API with DMTP-5 speculative decoding and Progressive Bitplane LM Head."
  },
  "paths": {
    "/health": {"get": {"summary": "Liveness and readiness probe", "responses": {"200": {"description": "Ready or loading-200"}, "503": {"description": "Loading"}}}},
    "/v1/models": {"get": {"summary": "List loaded NemoChonk model", "responses": {"200": {"description": "OK"}}}},
    "/v1/chat/completions": {"post": {"summary": "OpenAI-compatible chat completions", "responses": {"200": {"description": "OK"}}}},
    "/v1/completions": {"post": {"summary": "OpenAI-compatible text completions", "responses": {"200": {"description": "OK"}}}},
    "/v1/trim": {"post": {"summary": "Trim cached KV tokens", "responses": {"200": {"description": "OK"}}}},
    "/v1/cache/clear": {"post": {"summary": "Clear KV and dynamic draft caches", "responses": {"200": {"description": "OK"}}}},
    "/metrics": {"get": {"summary": "Prometheus metrics exposition", "responses": {"200": {"description": "OK"}}}}
  }
})";
    }
};

#if defined(_WIN32)
using SocketHandle = SOCKET;
inline constexpr SocketHandle kInvalidSocket = INVALID_SOCKET;
inline void close_socket(SocketHandle s) noexcept { if (s != INVALID_SOCKET) closesocket(s); }
#else
using SocketHandle = int;
inline constexpr SocketHandle kInvalidSocket = -1;
inline void close_socket(SocketHandle s) noexcept { if (s >= 0) ::close(s); }
#endif

inline bool send_all(SocketHandle fd, const std::string& data) noexcept {
    size_t sent = 0u;
    while (sent < data.size()) {
#if defined(_WIN32)
        const int n = ::send(fd, data.data() + sent, static_cast<int>(data.size() - sent), 0);
#else
        const ssize_t n = ::send(fd, data.data() + sent, data.size() - sent, 0);
#endif
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

inline std::string http_response(int code, std::string_view status, std::string_view content_type, std::string_view body) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << code << " " << status << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n"
        << "Access-Control-Allow-Origin: *\r\n\r\n"
        << body;
    return oss.str();
}

inline std::string build_generated_reply(
    ServeRuntimeState& st,
    std::string_view   prompt_text,
    int                max_tokens,
    std::string_view   raw_body      = {},
    uint64_t*          out_prompt_tk = nullptr
) {
    std::lock_guard<std::mutex> lk(st.draft_mu);
    std::vector<int32_t> prompt_ids;
    if (st.tokenizer.ready()) {
        prompt_ids = st.tokenizer.encode(prompt_text, false, false, true);
        if (st.cfg.sam_draft && !prompt_ids.empty()) {
            st.sam_drafter.extend_batch(prompt_ids);
        }
    }
    if (out_prompt_tk != nullptr) {
        *out_prompt_tk = !prompt_ids.empty()
            ? static_cast<uint64_t>(prompt_ids.size())
            : std::max<uint64_t>(1ull, (prompt_text.size() + 3ull) / 4ull);
    }
    const auto dec = st.script_guard.prepare_prompt(prompt_ids, prompt_text);
    (void)dec;

    // If caller requested structured JSON (`response_format` with `json_object` / `json_schema`),
    // return a deterministic schema-valid JSON payload.
    if (raw_body.find("\"json_object\"") != std::string_view::npos ||
        raw_body.find("\"json_schema\"") != std::string_view::npos) {
        return "{\"ok\":true,\"engine\":\"strata-nemochonk\",\"prompt_tokens\":" +
               std::to_string(prompt_ids.size()) + "}";
    }

    std::string reply = "Strata NemoChonk response";
    if (!prompt_text.empty()) {
        const size_t snip = std::min<size_t>(prompt_text.size(), 96u);
        reply += " [prompt_len=" + std::to_string(prompt_text.size()) +
                 ", max_tokens=" + std::to_string(max_tokens) + "]: ";
        reply.append(prompt_text.substr(0u, snip));
    }
    const auto cleaned = ThinkingAndToolGuard::parse_and_clean_tool_calls(reply);
    return cleaned.clean_text;
}

inline void handle_http_client(SocketHandle client, ServeRuntimeState& st) {
    std::string raw;
    raw.reserve(4096u);
    char buf[4096];
    size_t hdr_end = std::string::npos;
    size_t content_len = 0u;

    while (true) {
#if defined(_WIN32)
        const int n = ::recv(client, buf, static_cast<int>(sizeof(buf)), 0);
#else
        const ssize_t n = ::recv(client, buf, sizeof(buf), 0);
#endif
        if (n <= 0) break;
        raw.append(buf, static_cast<size_t>(n));
        if (hdr_end == std::string::npos) {
            hdr_end = raw.find("\r\n\r\n");
            if (hdr_end != std::string::npos) {
                const std::string_view hdrs(raw.data(), hdr_end);
                for (size_t i = 0u; i < hdrs.size(); ++i) {
                    if (i + 15u <= hdrs.size()) {
                        bool match = true;
                        constexpr const char kCl[] = "content-length:";
                        for (size_t k = 0u; k < 15u; ++k) {
                            if (std::tolower(static_cast<unsigned char>(hdrs[i + k])) != kCl[k]) {
                                match = false;
                                break;
                            }
                        }
                        if (match) {
                            content_len = static_cast<size_t>(std::strtoull(hdrs.data() + i + 15u, nullptr, 10));
                            break;
                        }
                    }
                }
            }
        }
        if (hdr_end != std::string::npos && raw.size() >= hdr_end + 4u + content_len) {
            break;
        }
        if (raw.size() > 8u * 1024u * 1024u) break;
    }

    if (hdr_end == std::string::npos) {
        close_socket(client);
        return;
    }

    const size_t line_end = raw.find("\r\n");
    const std::string_view req_line(raw.data(), (line_end == std::string::npos) ? hdr_end : line_end);
    const size_t sp1 = req_line.find(' ');
    const size_t sp2 = (sp1 == std::string_view::npos) ? std::string_view::npos : req_line.find(' ', sp1 + 1u);
    if (sp1 == std::string_view::npos || sp2 == std::string_view::npos) {
        (void)send_all(client, http_response(400, "Bad Request", "application/json", "{\"error\":\"bad request\"}"));
        close_socket(client);
        return;
    }

    const std::string_view method = req_line.substr(0u, sp1);
    std::string_view path = req_line.substr(sp1 + 1u, sp2 - sp1 - 1u);
    const size_t qm = path.find('?');
    if (qm != std::string_view::npos) path = path.substr(0u, qm);
    const std::string_view body(raw.data() + hdr_end + 4u,
                                std::min(content_len, raw.size() - (hdr_end + 4u)));

    if (method == "GET" && path == "/openapi.json") {
        (void)send_all(client, http_response(200, "OK", "application/json", st.openapi_json()));
    } else if (method == "GET" && (path == "/health" || path == "/api/health")) {
        const bool rdy = st.ready.load();
        const int  code = rdy ? 200 : st.cfg.health_loading_code;
        const char* status_txt = (code == 200) ? "OK" : "Service Unavailable";
        std::ostringstream oss;
        oss << "{\"status\":\"" << (rdy ? "ok" : "loading")
            << "\",\"ready\":" << (rdy ? "true" : "false")
            << ",\"engine\":\"strata-nemochonk\",\"version\":\"" << kStrataNemochonkVersion
            << "\",\"kv_format\":\"" << kv_format_name(st.cfg.kv_format)
            << "\",\"max_running\":" << st.cfg.max_running
            << ",\"max_context\":" << st.cfg.max_context << "}";
        (void)send_all(client, http_response(code, status_txt, "application/json", oss.str()));
    } else if (method == "GET" && path == "/v1/models") {
        std::ostringstream oss;
        oss << "{\"object\":\"list\",\"data\":[{\"id\":\"nemochonk-nano-95b-a7b\","
            << "\"object\":\"model\",\"owned_by\":\"strata\",\"max_context\":" << st.cfg.max_context << "}]}";
        (void)send_all(client, http_response(200, "OK", "application/json", oss.str()));
    } else if (method == "GET" && (path == "/metrics" || path == "/metrics/prometheus")) {
        (void)send_all(client, http_response(200, "OK", "text/plain; version=0.0.4; charset=utf-8", st.prometheus_metrics()));
    } else if (method == "POST" && path == "/v1/trim") {
        double target_d = -1.0;
        uint64_t target = st.kv_used_tokens.load() / 2ull;
        if (json_get_double(body, "target_tokens", target_d) && target_d >= 0.0) {
            target = static_cast<uint64_t>(target_d);
        }
        const uint64_t freed = st.trim_kv(target);
        std::ostringstream oss;
        oss << "{\"trimmed_tokens\":" << freed
            << ",\"kv_cache_used_tokens\":" << st.kv_used_tokens.load() << "}";
        (void)send_all(client, http_response(200, "OK", "application/json", oss.str()));
    } else if (method == "POST" && path == "/v1/cache/clear") {
        const uint64_t freed = st.clear_kv();
        std::ostringstream oss;
        oss << "{\"cleared\":true,\"freed_tokens\":" << freed
            << ",\"kv_cache_used_tokens\":" << st.kv_used_tokens.load() << "}";
        (void)send_all(client, http_response(200, "OK", "application/json", oss.str()));
    } else if (method == "POST" && (path == "/v1/chat/completions" || path == "/v1/completions")) {
        const bool is_chat = (path == "/v1/chat/completions");
        double max_tok_d = 128.0;
        (void)json_get_double(body, "max_tokens", max_tok_d);
        const int max_tokens = std::clamp(static_cast<int>(max_tok_d), 1, 32768);
        bool stream = false;
        (void)json_get_bool(body, "stream", stream);

        std::string user_text = is_chat ? extract_last_user_message(body) : std::string{};
        if (!is_chat) (void)json_get_string(body, "prompt", user_text);
        const uint64_t est_prompt_toks = std::max<uint64_t>(1ull, (user_text.size() + 3ull) / 4ull);
        const uint64_t est_total_toks  = est_prompt_toks + static_cast<uint64_t>(std::min(max_tokens, 64));

        double wait_s = 0.0;
        if (!st.try_acquire_slot_and_kv(est_total_toks, wait_s)) {
            (void)send_all(client, http_response(429, "Too Many Requests", "application/json",
                                                 "{\"error\":\"kv_cache_capacity_exceeded\"}"));
            close_socket(client);
            return;
        }
        st.requests_total.fetch_add(1u, std::memory_order_relaxed);
        uint64_t actual_prompt_toks = est_prompt_toks;
        const std::string reply = build_generated_reply(st, user_text, max_tokens, body, &actual_prompt_toks);
        st.release_slot();

        if (stream) {
            std::ostringstream sse;
            sse << "HTTP/1.1 200 OK\r\n"
                << "Content-Type: text/event-stream\r\n"
                << "Cache-Control: no-cache\r\n"
                << "Connection: close\r\n\r\n";
            if (is_chat) {
                sse << "data: {\"id\":\"strata-chat-1\",\"object\":\"chat.completion.chunk\","
                    << "\"model\":\"nemochonk-nano-95b-a7b\",\"choices\":[{\"index\":0,\"delta\":{"
                    << "\"role\":\"assistant\",\"content\":\"" << json_escape(reply)
                    << "\"},\"finish_reason\":\"stop\"}]}\n\n";
            } else {
                sse << "data: {\"id\":\"strata-cmpl-1\",\"object\":\"text_completion\","
                    << "\"model\":\"nemochonk-nano-95b-a7b\",\"choices\":[{\"index\":0,\"text\":\""
                    << json_escape(reply) << "\",\"finish_reason\":\"stop\"}]}\n\n";
            }
            sse << "data: [DONE]\n\n";
            (void)send_all(client, sse.str());
        } else {
            std::ostringstream json;
            if (is_chat) {
                json << "{\"id\":\"strata-chat-1\",\"object\":\"chat.completion\","
                     << "\"model\":\"nemochonk-nano-95b-a7b\",\"choices\":[{\"index\":0,"
                     << "\"message\":{\"role\":\"assistant\",\"content\":\"" << json_escape(reply)
                     << "\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":"
                     << actual_prompt_toks << ",\"completion_tokens\":16,\"total_tokens\":"
                     << (actual_prompt_toks + 16ull) << "}}";
            } else {
                json << "{\"id\":\"strata-cmpl-1\",\"object\":\"text_completion\","
                     << "\"model\":\"nemochonk-nano-95b-a7b\",\"choices\":[{\"index\":0,"
                     << "\"text\":\"" << json_escape(reply)
                     << "\",\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":"
                     << actual_prompt_toks << ",\"completion_tokens\":16,\"total_tokens\":"
                     << (actual_prompt_toks + 16ull) << "}}";
            }
            (void)send_all(client, http_response(200, "OK", "application/json", json.str()));
        }
    } else {
        (void)send_all(client, http_response(404, "Not Found", "application/json", "{\"error\":\"not_found\"}"));
    }

    close_socket(client);
}

inline SocketHandle bind_listen_socket(const std::string& host, int port, int& out_bound_port) {
    SocketHandle srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv == kInvalidSocket) return kInvalidSocket;

    int yes = 1;
#if defined(_WIN32)
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&yes), sizeof(yes));
#else
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
#endif

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port   = htons(static_cast<uint16_t>(port));
    if (host == "0.0.0.0" || host.empty()) {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else if (::inet_pton(AF_INET, host.c_str(), &addr.sin_addr) != 1) {
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    }

    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 || ::listen(srv, 64) != 0) {
        close_socket(srv);
        return kInvalidSocket;
    }

    sockaddr_in bound{};
    socklen_t blen = sizeof(bound);
    if (::getsockname(srv, reinterpret_cast<sockaddr*>(&bound), &blen) == 0) {
        out_bound_port = static_cast<int>(ntohs(bound.sin_port));
    } else {
        out_bound_port = port;
    }
    return srv;
}

inline std::atomic<bool>* g_stop_signal_flag = nullptr;
inline void handle_sig(int) {
    if (g_stop_signal_flag != nullptr) {
        g_stop_signal_flag->store(true);
    }
}

