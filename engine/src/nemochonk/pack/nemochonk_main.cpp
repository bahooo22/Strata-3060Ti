// pack: nemochonk_main.cpp
#include "nemochonk_main_part01.cuh"
#include "nemochonk_main_part02.cuh"
#include "nemochonk_main_part03.cuh"
inline int cmd_serve(const ServeConfig& cfg) {
#if defined(_WIN32)
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        std::fprintf(stderr, "strata-nemochonk serve: WSAStartup failed\n");
        return 1;
    }
#else
    std::signal(SIGPIPE, SIG_IGN);
#endif

    ServeRuntimeState st;
    st.cfg = cfg;
    st.kv_capacity_tokens.store(cfg.max_context);
    st.script_guard.set_mode(cfg.script_filter);
    ThinkingAndToolGuard::Config tg_cfg{};
    tg_cfg.thinking_max_codeblocks = cfg.thinking_max_codeblocks;
    st.thinking_guard.set_config(tg_cfg);
    if (!cfg.tokenizer_path.empty()) {
        std::string tok_err;
        if (!st.tokenizer.load_from_file(cfg.tokenizer_path, &tok_err)) {
            std::fprintf(stderr, "strata-nemochonk serve: failed to load tokenizer '%s': %s\n",
                         cfg.tokenizer_path.c_str(), tok_err.c_str());
            return 1;
        }
    } else {
        st.tokenizer = TekkenTokenizer::make_synthetic_tekken(2048u);
    }

    if (!cfg.model_path.empty()) {
        const auto plan = compute_gpu_plan(
            cfg.model_path, 0.0, 0.0, cfg.tier, cfg.kv_format,
            cfg.max_running, cfg.max_context, cfg.peer_ampere
        );
        if (!plan.valid) {
            std::fprintf(stderr, "strata-nemochonk serve: %s\n", plan.error.c_str());
            return 1;
        }
        st.expert_resident_ratio = plan.expert_resident_ratio;
    }

    if (!cfg.kv_pool.empty() && cfg.kv_pool != "on" && cfg.kv_pool != "full") {
        const uint64_t cap = std::strtoull(cfg.kv_pool.c_str(), nullptr, 10);
        if (cap > 0ull) st.kv_capacity_tokens.store(cap);
    }

    if (!cfg.expert_profile_save.empty()) {
        std::ofstream pf(cfg.expert_profile_save, std::ios::binary);
        if (pf) {
            pf << "{\"model\":\"" << json_escape(cfg.model_path)
               << "\",\"tier\":\"" << cfg.tier
               << "\",\"expert_resident_ratio\":" << st.expert_resident_ratio
               << ",\"vram_elastic\":" << (cfg.vram_elastic ? "true" : "false")
               << ",\"peer_ampere\":" << (cfg.peer_ampere ? "true" : "false") << "}\n";
        }
    }

    int bound_port = cfg.port;
    SocketHandle srv = bind_listen_socket(cfg.host, cfg.port, bound_port);
    if (srv == kInvalidSocket) {
        std::fprintf(stderr, "strata-nemochonk serve: failed to bind %s:%d\n", cfg.host.c_str(), cfg.port);
        return 1;
    }

    SocketHandle web_srv = kInvalidSocket;
    int bound_web_port = 0;
    std::thread web_thread;
    if (cfg.web_port > 0 && cfg.web_port != bound_port) {
        web_srv = bind_listen_socket(cfg.host, cfg.web_port, bound_web_port);
        if (web_srv != kInvalidSocket) {
            web_thread = std::thread([&]() {
                while (!st.stop.load()) {
                    fd_set fds;
                    FD_ZERO(&fds);
                    FD_SET(web_srv, &fds);
                    timeval tv{0, 100000};
                    if (::select(static_cast<int>(web_srv) + 1, &fds, nullptr, nullptr, &tv) <= 0) continue;
                    SocketHandle c = ::accept(web_srv, nullptr, nullptr);
                    if (c != kInvalidSocket) {
                        std::thread([c, &st]() { handle_http_client(c, st); }).detach();
                    }
                }
            });
        }
    }

    g_stop_signal_flag = &st.stop;
    std::signal(SIGINT, handle_sig);
    std::signal(SIGTERM, handle_sig);

    st.ready.store(true);
    std::printf(
        "READY strata-nemochonk v%s listening on http://%s:%d (web_port=%d, max_running=%u, max_ctx=%u, kv=%s, tier=%s, script_filter=%s, health_loading=%d)\n",
        kStrataNemochonkVersion,
        cfg.host.c_str(),
        bound_port,
        bound_web_port,
        cfg.max_running,
        cfg.max_context,
        kv_format_name(cfg.kv_format),
        cfg.tier.c_str(),
        script_filter_mode_name(cfg.script_filter),
        cfg.health_loading_code
    );
    std::fflush(stdout);

    while (!st.stop.load()) {
        fd_set fds;
        FD_ZERO(&fds);
        FD_SET(srv, &fds);
        timeval tv{0, 100000};
        const int sel = ::select(static_cast<int>(srv) + 1, &fds, nullptr, nullptr, &tv);
        if (sel <= 0) continue;
        SocketHandle client = ::accept(srv, nullptr, nullptr);
        if (client == kInvalidSocket) continue;
        if (cfg.once) {
            handle_http_client(client, st);
            st.stop.store(true);
            break;
        }
        std::thread([client, &st]() { handle_http_client(client, st); }).detach();
    }

    st.stop.store(true);
    st.slot_cv.notify_all();
    close_socket(srv);
    if (web_srv != kInvalidSocket) close_socket(web_srv);
    if (web_thread.joinable()) web_thread.join();
    g_stop_signal_flag = nullptr;
#if defined(_WIN32)
    WSACleanup();
#endif
    return 0;
}

} // namespace strata::nemochonk::cli

int main(int argc, char** argv) {
    using namespace strata::nemochonk;
    using namespace strata::nemochonk::cli;

    if (argc <= 1) {
        print_usage(argv[0]);
        return 0;
    }

    std::string subcmd;
    bool flag_version       = false;
    bool flag_help          = false;
    bool flag_doctor        = false;
    bool flag_verify_pack   = false;
    bool flag_verify_sha256 = false;
    bool flag_gpu_plan      = false;
    bool flag_selftest      = false;
    bool flag_bench         = false;
    bool flag_json          = false;
    double vram_gib         = 0.0;
    double ram_gib          = 0.0;

    ServeConfig scfg{};

    for (int i = 1; i < argc; ++i) {
        const std::string_view a = argv[i];
        auto need_val = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "strata-nemochonk: missing value for %s\n", name);
                std::exit(2);
            }
            return argv[++i];
        };

        if (a == "--version" || a == "-V") flag_version = true;
        else if (a == "--help" || a == "-h") flag_help = true;
        else if (a == "--doctor" || a == "doctor") flag_doctor = true;
        else if (a == "--verify-pack" || a == "verify-pack") flag_verify_pack = true;
        else if (a == "--verify-sha256") flag_verify_sha256 = true;
        else if (a == "--gpu-plan" || a == "gpu-plan") flag_gpu_plan = true;
        else if (a == "--selftest" || a == "selftest") flag_selftest = true;
        else if (a == "--bench" || a == "bench") flag_bench = true;
        else if (a == "serve" || a == "--serve") subcmd = "serve";
        else if (a == "--json") flag_json = true;
        else if (a == "--model") scfg.model_path = need_val("--model");
        else if (a == "--dmtp5") scfg.dmtp5_path = need_val("--dmtp5");
        else if (a == "--tokenizer") scfg.tokenizer_path = need_val("--tokenizer");
        else if (a == "--ep") {
            const int epw = std::atoi(need_val("--ep"));
            if (epw != 1 && epw != 2 && epw != 4) {
                std::fprintf(stderr, "strata-nemochonk: --ep must be 1, 2, or 4\n");
                return 2;
            }
            scfg.ep_world_size = static_cast<uint32_t>(epw);
        } else if (a == "--prefix-cache-mib") {
            scfg.prefix_cache_mib = static_cast<uint32_t>(std::max(0, std::atoi(need_val("--prefix-cache-mib"))));
        } else if (a == "--sam-draft") {
            const std::string_view sv = need_val("--sam-draft");
            scfg.sam_draft = (sv != "off" && sv != "0" && sv != "false");
        }
        else if (a == "--host") scfg.host = need_val("--host");
        else if (a == "--port") scfg.port = std::atoi(need_val("--port"));
        else if (a == "--web-port") scfg.web_port = std::atoi(need_val("--web-port"));
        else if (a == "--max-running") {
            const int mr = std::atoi(need_val("--max-running"));
            if (mr < 1 || mr > static_cast<int>(kMaxRunningSlots)) {
                std::fprintf(stderr, "strata-nemochonk: --max-running must be in 1..%u\n", kMaxRunningSlots);
                return 2;
            }
            scfg.max_running = static_cast<uint32_t>(mr);
        } else if (a == "--max-context") {
            scfg.max_context = static_cast<uint32_t>(std::max(256L, std::atol(need_val("--max-context"))));
        } else if (a == "--kv") {
            bool ok = false;
            scfg.kv_format = parse_kv_format(need_val("--kv"), ok);
            if (!ok) {
                std::fprintf(stderr, "strata-nemochonk: --kv must be fp8|k8v4|bf16\n");
                return 2;
            }
        } else if (a == "--kv-pool") scfg.kv_pool = need_val("--kv-pool");
        else if (a == "--kv-host") scfg.kv_host = need_val("--kv-host");
        else if (a == "--tier") scfg.tier = need_val("--tier");
        else if (a == "--tier-pool") scfg.tier_pool = need_val("--tier-pool");
        else if (a == "--vram-elastic") scfg.vram_elastic = true;
        else if (a == "--peer-ampere") scfg.peer_ampere = true;
        else if (a == "--expert-profile-save") scfg.expert_profile_save = need_val("--expert-profile-save");
        else if (a == "--script-filter") scfg.script_filter = parse_script_filter_mode(need_val("--script-filter"));
        else if (a == "--thinking-max-codeblocks") scfg.thinking_max_codeblocks = std::max(0, std::atoi(need_val("--thinking-max-codeblocks")));
        else if (a == "--health-loading") {
            const int hl = std::atoi(need_val("--health-loading"));
            if (hl != 200 && hl != 503) {
                std::fprintf(stderr, "strata-nemochonk: --health-loading must be 200 or 503\n");
                return 2;
            }
            scfg.health_loading_code = hl;
        } else if (a == "--vram-gib") vram_gib = std::atof(need_val("--vram-gib"));
        else if (a == "--ram-gib") ram_gib = std::atof(need_val("--ram-gib"));
        else if (a == "--once") scfg.once = true;
        else {
            std::fprintf(stderr, "strata-nemochonk: unknown option '%s'\n", argv[i]);
            return 2;
        }
    }

    if (flag_help) {
        print_usage(argv[0]);
        return 0;
    }
    if (flag_version) {
        std::printf("strata-nemochonk %s (.strata v1.2/v3.1 NemoChonk-Nano-95B-A7B)\n",
                    kStrataNemochonkVersion);
        return 0;
    }
    if (flag_doctor) return cmd_doctor(flag_json);
    if (flag_verify_pack) {
        if (scfg.model_path.empty()) {
            std::fprintf(stderr, "strata-nemochonk --verify-pack requires --model FILE\n");
            return 2;
        }
        PackAuditOptions popts{};
        popts.verify_all_sha256 = flag_verify_sha256;
        popts.verify_section5   = true;
        const PackAuditReport rep = NemoChonkPackVerifier::verify_file(scfg.model_path, popts);
        if (flag_json) {
            std::printf("%s\n", rep.to_json().c_str());
        } else {
            std::printf("%s", rep.to_human_summary().c_str());
        }
        return rep.ok ? 0 : 1;
    }
    if (flag_gpu_plan) {
        return cmd_gpu_plan(
            scfg.model_path, flag_json, vram_gib * static_cast<double>(scfg.ep_world_size),
            ram_gib, scfg.tier, scfg.kv_format, scfg.max_running, scfg.max_context, scfg.peer_ampere
        );
    }
    if (flag_selftest) return cmd_selftest();
    if (flag_bench) return cmd_bench(flag_json);
    if (subcmd == "serve") return cmd_serve(scfg);

    print_usage(argv[0]);
    return 0;
}
