// http: http_server.cuh - part 02 of the http split. chat message text extraction and the OpenAI HTTP server loop
    size_t content_len = 0;
    auto cl_it = req.headers.find("content-length");
    if (cl_it != req.headers.end()) {
        const char* cs = cl_it->second.c_str();
        while (*cs == ' ' || *cs == '\t') ++cs;
        if (*cs == '-') return false;
        content_len = (size_t)std::strtoull(cs, nullptr, 10);
        if (content_len > 64 * 1024 * 1024) return false;
    }
    while (rest.size() < content_len) {
#ifdef _WIN32
        int n = ::recv(fd, tmp, (int)sizeof(tmp), 0);
#else
        ssize_t n = ::recv(fd, tmp, sizeof(tmp), 0);
#endif
        if (n <= 0) return false;
        rest.append(tmp, (size_t)n);
        if (rest.size() > 64 * 1024 * 1024) return false;
    }
    if (rest.size() > content_len && content_len > 0) rest.resize(content_len);
    req.body = std::move(rest);
    return true;
}

static inline std::string extract_message_text(const JVal& content_val, std::vector<std::string>* out_image_urls = nullptr) {
    if (content_val.type == JVal::Str) return content_val.s;
    if (content_val.type == JVal::Arr) {
        std::string out;
        for (const auto& part : content_val.arr) {
            if (part.type != JVal::Obj) continue;
            const auto* t = part.get("type");
            const std::string tp = t ? t->as_str() : "";
            if (tp.empty() || tp == "text" || tp == "input_text") {
                const auto* txt = part.get("text");
                if (txt && txt->type == JVal::Str) {
                    if (!out.empty()) out.push_back('\n');
                    out += txt->s;
                }
            } else if ((tp == "image_url" || tp == "input_image") && out_image_urls) {
                const auto* iu = part.get("image_url");
                if (iu && iu->type == JVal::Obj) {
                    if (const auto* u = iu->get("url"); u && u->type == JVal::Str && !u->s.empty()) {
                        out_image_urls->push_back(u->s);
                    }
                } else if (iu && iu->type == JVal::Str && !iu->s.empty()) {
                    out_image_urls->push_back(iu->s);
                }
            }
        }
        return out;
    }
    return {};
}

} // namespace http_detail

inline bool nc_http_should_reuse_prefix(bool has_images) {
    // Pictures are not represented in prompt_ids, so reusing a cached text prefix would skip them (#11017).
    return !has_images;
}

inline bool nc_http_should_split_prefix(bool has_images, int split_pos, int cache_n, int prompt_len) {
    // Requests with images must enter the image encoding branch rather than the text-only prefix-checkpoint branch,
    // even when reasoning_effort=none appends [THINK][/THINK] after [/INST] (#11017).
    return !has_images && split_pos > cache_n && split_pos < prompt_len;
}

inline int run_openai_http_server(NcEngine& eng,
                                  const TekkenTokenizer& tok,
                                  const NcEngineOpts& opts,
                                  const NcHttpServerConfig& scfg,
                                  const NcSampleFn& sample_fn) {
    using namespace http_detail;
#ifdef _WIN32
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        std::fprintf(stderr, "ERROR: WSAStartup failed\n");
        return 1;
    }
#else
    ::signal(SIGPIPE, SIG_IGN);
#endif

    nc_sock_t srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv == NC_INVALID_SOCK) {
        std::fprintf(stderr, "ERROR: failed to create TCP socket\n");
        return 1;
    }
    int yes = 1;
    ::setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&yes), sizeof(yes));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)scfg.port);
    if (scfg.host == "0.0.0.0" || scfg.host.empty()) {
        addr.sin_addr.s_addr = htonl(INADDR_ANY);
    } else if (::inet_pton(AF_INET, scfg.host.c_str(), &addr.sin_addr) != 1) {
        std::fprintf(stderr, "ERROR: invalid --host IPv4 address: %s\n", scfg.host.c_str());
        nc_close_sock(srv);
        return 1;
    }
    if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        std::fprintf(stderr, "ERROR: bind(%s:%d) failed\n", scfg.host.c_str(), scfg.port);
        nc_close_sock(srv);
        return 1;
    }
    if (::listen(srv, 16) != 0) {
        std::fprintf(stderr, "ERROR: listen(%s:%d) failed\n", scfg.host.c_str(), scfg.port);
        nc_close_sock(srv);
        return 1;
    }

    const auto& pl = eng.placement();
    std::string model_id = scfg.served_model_name;
    if (model_id.empty()) {
        std::string p = opts.model_dir;
        while (!p.empty() && (p.back() == '/' || p.back() == '\\')) p.pop_back();
        size_t sl = p.find_last_of("/\\");
        model_id = (sl == std::string::npos) ? p : p.substr(sl + 1);
        if (model_id.empty()) model_id = "nemochonk-nano-95b";
    }

    const bool bind_loopback = is_loopback_host(scfg.host);
    std::fprintf(stderr,
        "[nc-http] OpenAI-compatible HTTP+SSE server listening on http://%s:%d/v1\n"
        "[nc-http] model=%s gpus=%d peer=%d mtp=%d (depth=%d) max_ctx=%d vram_experts=%d/%d\n"
        "[nc-http] Strata Web UI: add OpenAI-compatible connection with base URL http://%s:%d/v1\n",
        scfg.host.c_str(), scfg.port, model_id.c_str(), pl.num_gpus, opts.peer_device,
        (int)pl.mtp_loaded, opts.mtp_depth, opts.max_ctx, pl.total_vram_experts, pl.total_moe_experts,
        scfg.host.c_str(), scfg.port);
    if (!bind_loopback) {
        std::fprintf(stderr,
            "[nc-http] WARNING: binding to non-loopback host '%s' without authentication! "
            "Wildcard CORS disabled (loopback Origin only); protect this port with a firewall or reverse proxy.\n",
            scfg.host.c_str());
    }
    std::fflush(stderr);

    uint64_t req_counter = 0;

    for (;;) {
        sockaddr_in cli_addr{};
#ifdef _WIN32
        int cli_len = sizeof(cli_addr);
#else
        socklen_t cli_len = sizeof(cli_addr);
#endif
        nc_sock_t cli = ::accept(srv, reinterpret_cast<sockaddr*>(&cli_addr), &cli_len);
        if (cli == NC_INVALID_SOCK) continue;
        int nodelay = 1;
        ::setsockopt(cli, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
#ifdef _WIN32
        DWORD rcv_to = 30000;
        ::setsockopt(cli, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&rcv_to), sizeof(rcv_to));
        ::setsockopt(cli, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&rcv_to), sizeof(rcv_to));
#else
        timeval rcv_to{30, 0};
        ::setsockopt(cli, SOL_SOCKET, SO_RCVTIMEO, &rcv_to, sizeof(rcv_to));
        ::setsockopt(cli, SOL_SOCKET, SO_SNDTIMEO, &rcv_to, sizeof(rcv_to));
#endif

        HttpRequest req;
        if (!read_http_request(cli, req)) {
            nc_close_sock(cli);
            continue;
        }

        std::string req_origin;
        if (auto oit = req.headers.find("origin"); oit != req.headers.end()) req_origin = oit->second;
        const std::string cors_hdrs = build_cors_headers(bind_loopback, req_origin);

        if (req.method == "OPTIONS") {
            std::string resp =
                "HTTP/1.1 204 No Content\r\n" +
                cors_hdrs +
                "Content-Length: 0\r\nConnection: close\r\n\r\n";
            send_str(cli, resp);
            nc_close_sock(cli);
            continue;
        }

        if (req.method == "GET" && (req.path == "/health" || req.path == "/v1/health")) {
            std::ostringstream oss;
            oss << "{\"status\":\"ok\",\"arch\":\"nemochonk\",\"model\":\"" << json_escape(model_id)
                << "\",\"gpus\":" << pl.num_gpus
                << ",\"peer_device\":" << opts.peer_device
                << ",\"peer_direct\":" << opts.peer_direct_signal
                << ",\"mtp\":" << (pl.mtp_loaded ? "true" : "false")
                << ",\"mtp_depth\":" << opts.mtp_depth
                << ",\"max_ctx\":" << opts.max_ctx
                << ",\"vram_experts\":" << pl.total_vram_experts
                << ",\"total_experts\":" << pl.total_moe_experts
                << ",\"requests_served\":" << req_counter << "}";
            send_json_response(cli, 200, "OK", oss.str(), cors_hdrs);
            nc_close_sock(cli);
            continue;
        }

        if (req.method == "GET" && req.path == "/props") {
            std::ostringstream oss;
            oss << "{\"default_generation_settings\":{\"n_ctx\":" << opts.max_ctx
                << "},\"total_slots\":1,\"arch\":\"nemochonk\",\"model_path\":\""
                << json_escape(model_id) << "\"}";
            send_json_response(cli, 200, "OK", oss.str(), cors_hdrs);
            nc_close_sock(cli);
            continue;
        }

        if (req.method == "GET" && (req.path == "/v1/models" || req.path == "/models")) {
            std::ostringstream oss;
            oss << "{\"object\":\"list\",\"data\":[{\"id\":\"" << json_escape(model_id)
                << "\",\"object\":\"model\",\"created\":1700000000,\"owned_by\":\"strata-nemochonk\"}]}";
            send_json_response(cli, 200, "OK", oss.str(), cors_hdrs);
            nc_close_sock(cli);
            continue;
        }

        if (req.method != "POST" || (req.path != "/v1/chat/completions" && req.path != "/chat/completions")) {
            send_json_response(cli, 404, "Not Found", "{\"error\":{\"message\":\"Not found\",\"type\":\"not_found\"}}", cors_hdrs);
            nc_close_sock(cli);
            continue;
        }

        JVal jreq;
        JParser parser{req.body, 0};
        if (!parser.parse_value(jreq) || jreq.type != JVal::Obj) {
            send_json_response(cli, 400, "Bad Request", "{\"error\":{\"message\":\"Invalid JSON body\",\"type\":\"invalid_request_error\"}}", cors_hdrs);
            nc_close_sock(cli);
            continue;
        }

        const JVal* jmsgs = jreq.get("messages");
        if (!jmsgs || jmsgs->type != JVal::Arr || jmsgs->arr.empty()) {
            send_json_response(cli, 400, "Bad Request", "{\"error\":{\"message\":\"Missing messages array\",\"type\":\"invalid_request_error\"}}", cors_hdrs);
            nc_close_sock(cli);
            continue;
        }
        if (const JVal* jrf = jreq.get("response_format"); jrf && jrf->type != JVal::Null) {
            const bool is_text = (jrf->type == JVal::Obj && jrf->get("type") && jrf->get("type")->as_str() == "text");
            if (!is_text) {
                send_json_response(cli, 400, "Bad Request",
                    "{\"error\":{\"message\":\"response_format is not supported by standalone --port; use serve.server for structured outputs\",\"type\":\"invalid_request_error\"}}",
                    cors_hdrs);
                nc_close_sock(cli);
                continue;
            }
        }

        std::vector<TekkenTokenizer::ChatMessage> msgs;
        std::vector<std::string> image_urls;
        msgs.reserve(jmsgs->arr.size());
        for (const auto& jm : jmsgs->arr) {
            if (jm.type != JVal::Obj) continue;
            TekkenTokenizer::ChatMessage m;
            if (const auto* r = jm.get("role")) m.role = r->as_str("user");
            if (const auto* c = jm.get("content")) m.content = extract_message_text(*c, &image_urls);
            if (const auto* rc = jm.get("reasoning_content")) m.reasoning_content = rc->as_str();
            if (const auto* tcs = jm.get("tool_calls"); tcs && tcs->type == JVal::Arr) {
                for (const auto& jtc : tcs->arr) {
                    if (jtc.type != JVal::Obj) continue;
                    const JVal* jfn = jtc.get("function");
                    const JVal* src = (jfn && jfn->type == JVal::Obj) ? jfn : &jtc;
                    TekkenTokenizer::ToolCall tc;
                    if (const auto* nm = src->get("name")) tc.name = nm->as_str();
                    if (const auto* ar = src->get("arguments")) {
                        tc.arguments = (ar->type == JVal::Str) ? ar->s : ar->dump();
                    }
                    if (tc.arguments.empty()) tc.arguments = "{}";
                    if (!tc.name.empty()) m.tool_calls.push_back(std::move(tc));
                }
            }
            msgs.push_back(std::move(m));
        }

        std::string tools_json;
        const JVal* jtc_choice = jreq.get("tool_choice");
        const bool tools_disabled = (jtc_choice && jtc_choice->type == JVal::Str && jtc_choice->s == "none");
        if (!tools_disabled) {
            if (const auto* jtools = jreq.get("tools"); jtools && jtools->type == JVal::Arr && !jtools->arr.empty()) {
                tools_json = jtools->dump();
            }
        }

        bool stream = jreq.get("stream") ? jreq.get("stream")->as_bool(false) : false;
        int max_tokens = scfg.default_max_tokens;
        if (const auto* mt = jreq.get("max_completion_tokens")) max_tokens = mt->as_int(max_tokens);
        else if (const auto* mt2 = jreq.get("max_tokens")) max_tokens = mt2->as_int(max_tokens);
        if (max_tokens < 1) max_tokens = 1;

        float temp = jreq.get("temperature") ? (float)jreq.get("temperature")->as_num(scfg.default_temp) : scfg.default_temp;
        float top_p = jreq.get("top_p") ? (float)jreq.get("top_p")->as_num(scfg.default_top_p) : scfg.default_top_p;
        float min_p = jreq.get("min_p") ? (float)jreq.get("min_p")->as_num(scfg.default_min_p) : scfg.default_min_p;
        int top_k = jreq.get("top_k") ? jreq.get("top_k")->as_int(scfg.default_top_k) : scfg.default_top_k;
        const auto* jseed = jreq.get("seed");
        const uint64_t seed = (jseed && jseed->type == JVal::Num)
            ? (uint64_t)std::llround(jseed->as_num(0.0))
            : (scfg.has_default_seed ? scfg.default_seed : nc_random_seed());

        std::string reasoning_effort = scfg.default_reasoning_effort;
        if (const auto* re = jreq.get("reasoning_effort")) reasoning_effort = re->as_str(reasoning_effort);
        if (const auto* ctk = jreq.get("chat_template_kwargs")) {
            if (const auto* et = ctk->get("enable_thinking")) {
                if (et->type == JVal::Bool && !et->b) reasoning_effort = "none";
            }
            if (const auto* re2 = ctk->get("reasoning_effort")) reasoning_effort = re2->as_str(reasoning_effort);
        }

        std::vector<std::string> stop_seqs;
        if (const auto* js = jreq.get("stop")) {
            if (js->type == JVal::Str && !js->s.empty()) stop_seqs.push_back(js->s);
            else if (js->type == JVal::Arr) {
                for (const auto& it : js->arr) {
                    if (it.type == JVal::Str && !it.s.empty()) stop_seqs.push_back(it.s);
                }
            }
        }

        std::vector<int> prompt_ids = tok.encode_chat_v15_messages(msgs, reasoning_effort, tools_json);
        if ((int)prompt_ids.size() >= opts.max_ctx) {
            send_json_response(cli, 400, "Bad Request", "{\"error\":{\"message\":\"Prompt exceeds configured max_ctx\",\"type\":\"invalid_request_error\"}}", cors_hdrs);
            nc_close_sock(cli);
            continue;
        }
        int room = opts.max_ctx - (int)prompt_ids.size();
        if (max_tokens > room) max_tokens = room;

        ++req_counter;
        const int64_t created_ts = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        std::string comp_id = "chatcmpl-nc-" + std::to_string(created_ts) + "-" + std::to_string(req_counter);

        std::string err;
        const bool has_images = !image_urls.empty() && eng.has_mmproj();
        // Pictures are not in prompt_ids, so a reused text prefix would skip them (the image path needs cache_n == 0): start a picture request fresh (#11017).
        const int cache_n = nc_http_should_reuse_prefix(has_images)
                                ? eng.reuse_prefix(prompt_ids.data(), (int)prompt_ids.size(), err)
                                : (eng.reset_state(), 0);
        if (cache_n < 0) {
            send_json_response(cli, 500, "Internal Server Error", "{\"error\":{\"message\":\"" + json_escape(err) + "\",\"type\":\"server_error\"}}", cors_hdrs);
            nc_close_sock(cli);
            continue;
        }
        const int delta_n = (int)prompt_ids.size() - cache_n;
        eng.reset_stats();
        std::mt19937_64 rng(seed);
        std::vector<float> logits;
        int next_id = 0;
        auto t_pp0 = std::chrono::steady_clock::now();

        // Save a prefix checkpoint at the deepest turn boundary ([/INST] or EOS) before the tail so
        // follow-up turns and branched retries reuse the KV+GDP prefix even when Mistral v15 appends
        // [THINK][/THINK] (reasoning_effort=none) or omits historical [THINK]...[/THINK] blocks.
        // Requests with pictures must skip this text-only branch so images are not silently dropped (#11017).
        const int split_pos = nc_prefix_split_pos(
            prompt_ids.data(), (int)prompt_ids.size(), cache_n,
            TekkenTokenizer::ID_EOS, TekkenTokenizer::ID_INST_END);
        if (nc_http_should_split_prefix(has_images, split_pos, cache_n, (int)prompt_ids.size())) {
            if (!eng.forward_tokens(prompt_ids.data() + cache_n, split_pos - cache_n, false, nullptr, nullptr, err)) {
                send_json_response(cli, 500, "Internal Server Error", "{\"error\":{\"message\":\"" + json_escape(err) + "\",\"type\":\"server_error\"}}", cors_hdrs);
                nc_close_sock(cli);
                continue;
            }
            eng.save_prefix_checkpoint();
            if (!eng.forward_and_sample(prompt_ids.data() + split_pos, (int)prompt_ids.size() - split_pos,
                                        temp, top_p, min_p, top_k, rng(), &next_id, err)) {
                send_json_response(cli, 500, "Internal Server Error", "{\"error\":{\"message\":\"" + json_escape(err) + "\",\"type\":\"server_error\"}}", cors_hdrs);
                nc_close_sock(cli);
                continue;
            }
        } else {
            if (!image_urls.empty() && eng.has_mmproj() && cache_n == 0) {
                int inst_split = 1;
                for (int i = (int)prompt_ids.size() - 1; i >= 0; --i) {
                    if (prompt_ids[(size_t)i] == TekkenTokenizer::ID_INST) { inst_split = i + 1; break; }
                }
                bool img_ok = eng.forward_tokens(prompt_ids.data(), inst_split, false, nullptr, nullptr, err);
                for (const auto& u : image_urls) {
                    if (!img_ok) break;
                    std::vector<uint16_t> img_bf16;
                    int img_toks = 0;
                    img_ok = eng.encode_image_url(u, img_bf16, img_toks, err) &&
                             eng.forward_embeddings_bf16(img_bf16.data(), img_toks, false, nullptr, nullptr, err);
                    if (img_ok) {
                        const int img_end_id = 13; // [IMG_END]
                        img_ok = eng.forward_tokens(&img_end_id, 1, false, nullptr, nullptr, err);
                    }
                }
                if (img_ok) {
                    img_ok = eng.forward_and_sample(prompt_ids.data() + inst_split, (int)prompt_ids.size() - inst_split,
                                                    temp, top_p, min_p, top_k, rng(), &next_id, err);
                }
                if (!img_ok) {
                    send_json_response(cli, 500, "Internal Server Error", "{\"error\":{\"message\":\"" + json_escape(err) + "\",\"type\":\"server_error\"}}", cors_hdrs);
                    nc_close_sock(cli);
                    continue;
                }
            } else if (!eng.forward_and_sample(prompt_ids.data() + cache_n, delta_n,
                                               temp, top_p, min_p, top_k, rng(), &next_id, err)) {
                send_json_response(cli, 500, "Internal Server Error", "{\"error\":{\"message\":\"" + json_escape(err) + "\",\"type\":\"server_error\"}}", cors_hdrs);
                nc_close_sock(cli);
                continue;
            }
        }
        auto t_pp1 = std::chrono::steady_clock::now();
        double pp_ms = std::chrono::duration<double, std::milli>(t_pp1 - t_pp0).count();
        if ((int)prompt_ids.size() >= 16) eng.save_prefix_checkpoint();

        bool client_alive = true;
        if (stream) {
            std::string sse_hdr =
                "HTTP/1.1 200 OK\r\n"
                "Content-Type: text/event-stream; charset=utf-8\r\n"
                "Cache-Control: no-cache\r\n"
                "X-Accel-Buffering: no\r\n" +
                cors_hdrs +
                "Connection: close\r\n\r\n";
            client_alive = send_str(cli, sse_hdr);
            if (client_alive) {
                std::ostringstream c0;
                c0 << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
                   << created_ts << ",\"model\":\"" << json_escape(model_id)
                   << "\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
                client_alive = send_str(cli, c0.str());
            }
        }

        eng.reset_stats();
        auto t_tg0 = std::chrono::steady_clock::now();
        bool in_think = false;
        bool in_tool_call = false;
        bool in_tool_args = false;
        std::string cur_call_name;
        std::string cur_call_args;
        struct OutToolCall {
            std::string id;
            std::string name;
            std::string arguments;
        };
        std::vector<OutToolCall> tool_calls_acc;
        std::string utf8_pending;
        std::string stop_pending;
        std::string reasoning_acc, content_acc;
        int gen_cnt = 0;
        const char* finish_reason = "length";
        bool hit_stop_seq = false;

        auto flush_current_tool_call = [&]() -> bool {
            if (!in_tool_call) return true;
            in_tool_call = false;
            in_tool_args = false;
            if (cur_call_name.empty()) {
                cur_call_args.clear();
                return true;
            }
            OutToolCall tc;
            const size_t idx = tool_calls_acc.size();
            tc.id = "call_nc_" + std::to_string(req_counter) + "_" + std::to_string(idx);
            tc.name = std::move(cur_call_name);
            tc.arguments = cur_call_args.empty() ? "{}" : std::move(cur_call_args);
            cur_call_name.clear();
            cur_call_args.clear();
            tool_calls_acc.push_back(tc);
            if (!stream) return true;
            std::ostringstream ev;
            ev << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
               << created_ts << ",\"model\":\"" << json_escape(model_id)
               << "\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":" << idx
               << ",\"id\":\"" << tc.id << "\",\"type\":\"function\",\"function\":{\"name\":\""
               << json_escape(tc.name) << "\",\"arguments\":\"" << json_escape(tc.arguments)
               << "\"}}]},\"finish_reason\":null}]}\n\n";
            return send_str(cli, ev.str());
        };

        auto emit_piece = [&](const std::string& piece, bool is_reasoning) -> bool {
            if (piece.empty()) return true;
            if (is_reasoning) reasoning_acc += piece;
            else content_acc += piece;
            if (!stream) return true;
            std::ostringstream ev;
            ev << "data: {\"id\":\"" << comp_id << "\",\"object\":\"chat.completion.chunk\",\"created\":"
               << created_ts << ",\"model\":\"" << json_escape(model_id)
               << "\",\"choices\":[{\"index\":0,\"delta\":{\""
               << (is_reasoning ? "reasoning_content" : "content") << "\":\""
               << json_escape(piece) << "\"},\"finish_reason\":null}]}\n\n";
            return send_str(cli, ev.str());
        };

        // Process visible content through stop_pending holdback so stop sequences NEVER leak to SSE.
        // Returns true if generation should continue, false if a stop sequence matched or socket closed.
        auto feed_visible_piece = [&](const std::string& piece) -> bool {
            if (piece.empty()) return true;
            if (stop_seqs.empty()) {
                if (!emit_piece(piece, false)) { client_alive = false; return false; }
                return true;
            }
            stop_pending += piece;
            size_t earliest = std::string::npos;
            for (const auto& s : stop_seqs) {
                if (s.empty()) continue;
                size_t p = stop_pending.find(s);
                if (p != std::string::npos && (earliest == std::string::npos || p < earliest)) {
                    earliest = p;
                }
            }
            if (earliest != std::string::npos) {
                if (earliest > 0) {
                    if (!emit_piece(stop_pending.substr(0, earliest), false)) client_alive = false;
                }
                stop_pending.clear();
                finish_reason = "stop";
                hit_stop_seq = true;
                return false;
            }
            size_t hold = 0;
            for (const auto& s : stop_seqs) {
                if (s.size() <= 1) continue;
                const size_t max_k = std::min(stop_pending.size(), s.size() - 1);
                for (size_t k = max_k; k > hold; --k) {
                    if (stop_pending.compare(stop_pending.size() - k, k, s, 0, k) == 0) {
                        hold = k;
                        break;
                    }
                }
            }
            size_t emit_len = stop_pending.size() - hold;
            // Never split a multi-byte UTF-8 sequence when holding back a suffix
            while (emit_len > 0 && (((unsigned char)stop_pending[emit_len] & 0xC0u) == 0x80u)) {
                --emit_len;
            }
            if (emit_len > 0) {
                std::string safe_out = stop_pending.substr(0, emit_len);
                stop_pending.erase(0, emit_len);
                if (!emit_piece(safe_out, false)) { client_alive = false; return false; }
            }
            return true;
        };

        auto flush_stop_pending = [&]() -> bool {
            if (stop_pending.empty()) return true;
            std::string rem = std::move(stop_pending);
            stop_pending.clear();
            if (!emit_piece(rem, false)) { client_alive = false; return false; }
            return true;
        };

        auto consume_token = [&](int tid) -> bool {
            if (tid == TekkenTokenizer::ID_EOS) {
                finish_reason = "stop";
                return false;
            }
            ++gen_cnt;
            if (tid == TekkenTokenizer::ID_THINK) {
                if (!utf8_pending.empty()) {
                    bool ok_p = in_think ? emit_piece(utf8_pending, true) : feed_visible_piece(utf8_pending);
                    utf8_pending.clear();
                    if (!ok_p) { if (!hit_stop_seq) client_alive = false; return false; }
                }
                if (!in_think && !flush_stop_pending()) return false;
                in_think = true;
                return gen_cnt < max_tokens;
            }
            if (tid == TekkenTokenizer::ID_THINK_END) {
                if (!utf8_pending.empty()) {
                    if (!emit_piece(utf8_pending, in_think)) { client_alive = false; return false; }
                    utf8_pending.clear();
                }
                in_think = false;
                return gen_cnt < max_tokens;
            }
            if (!in_think && tid == TekkenTokenizer::ID_TOOL_CALLS) {
                if (!utf8_pending.empty()) {
                    if (in_tool_call) {
                        (in_tool_args ? cur_call_args : cur_call_name) += utf8_pending;
                    } else if (!feed_visible_piece(utf8_pending)) {
                        return false;
                    }
                    utf8_pending.clear();
                }
                if (!in_tool_call && !flush_stop_pending()) return false;
                if (!flush_current_tool_call()) { client_alive = false; return false; }
                in_tool_call = true;
                in_tool_args = false;
                return gen_cnt < max_tokens;
            }
            if (!in_think && in_tool_call && tid == TekkenTokenizer::ID_ARGS) {
                if (!utf8_pending.empty()) {
                    cur_call_name += utf8_pending;
                    utf8_pending.clear();
                }
                in_tool_args = true;
                return gen_cnt < max_tokens;
            }
            utf8_pending += tok.decode_token(tid, false);
            std::string ready = flush_complete_utf8(utf8_pending);
            if (!ready.empty()) {
                if (in_think) {
                    if (!emit_piece(ready, true)) { client_alive = false; return false; }
                } else if (in_tool_call) {
                    (in_tool_args ? cur_call_args : cur_call_name) += ready;
                } else {
                    if (!feed_visible_piece(ready)) return false;
                }
            }
            return gen_cnt < max_tokens;
        };

        while (client_alive && gen_cnt < max_tokens) {
            if (!consume_token(next_id)) break;
            if ((pl.mtp_loaded || opts.lookup_min_match > 0) && (temp <= 0.0f || opts.mtp_sample)) {
                std::vector<int> step_toks;
                const bool step_ok = temp <= 0.0f
                    ? eng.step_mtp_greedy(next_id, opts.mtp_depth, step_toks, err)
                    : eng.step_mtp_sample(next_id, opts.mtp_depth, NcSamplingParams{temp, top_p, min_p, top_k}, rng,
                                          step_toks, err);
                if (!step_ok) {
                    std::fprintf(stderr, "[nc-http] MTP step error: %s\n", err.c_str());
                    break;
                }
