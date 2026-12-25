// http: server - sockets, request parsing and the OpenAI-compatible endpoints.
// Greedy decode only; one request at a time (the decode path is stateful).  No deps beyond winsock2.
#include "http/http.hpp"

#include "http/json.hpp"
#include "http/chat.hpp"

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>
#define SOCKET int
#define INVALID_SOCKET (-1)
#define closesocket close
#endif
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <string>
#include <utility>
#include <vector>
#include "gpu/gpu.hpp"
#include "gpu/env.hpp"
#include "strata/core/feature_ledger.hpp"
#include "geometry/geometry.hpp"
#include "tokenizer/tokenizer.hpp"
#include "weights/weights.hpp"
#include "strata/artifact/gguf_reader.hpp"

namespace strata::nemotron {

namespace {

// ---------------------------------------------------------------- sockets
bool send_all(SOCKET s, const char* p, size_t n) {
    while (n) {
        const int k = ::send(s, p, (int)n, 0);
        if (k <= 0) return false;
        p += k;
        n -= (size_t)k;
    }
    return true;
}

bool send_str(SOCKET s, const std::string& x) { return send_all(s, x.data(), x.size()); }

void respond(SOCKET s, int code, const char* ctype, const std::string& body) {
    char hdr[256];
    std::snprintf(hdr, sizeof hdr,
                  "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nConnection: close\r\n\r\n", code,
                  code == 200 ? "OK" : "Bad Request", ctype, body.size());
    send_str(s, hdr);
    send_str(s, body);
    closesocket(s);
}

struct Request {
    std::string method, path, body;
};

bool read_request(SOCKET s, Request& r) {
    std::string buf;
    char tmp[4096];
    size_t hdr_end = std::string::npos;
    while (hdr_end == std::string::npos) {
        const int k = ::recv(s, tmp, sizeof tmp, 0);
        if (k <= 0) return false;
        buf.append(tmp, (size_t)k);
        hdr_end = buf.find("\r\n\r\n");
        if (buf.size() > (1u << 20)) return false;
    }
    const std::string hdr = buf.substr(0, hdr_end);
    const size_t sp1 = hdr.find(' ');
    const size_t sp2 = hdr.find(' ', sp1 + 1);
    if (sp1 == std::string::npos || sp2 == std::string::npos) return false;
    r.method = hdr.substr(0, sp1);
    r.path = hdr.substr(sp1 + 1, sp2 - sp1 - 1);
    size_t clen = 0;
    {
        // Content-Length (case-insensitive)
        std::string low;
        low.reserve(hdr.size());
        for (char c : hdr) low += (char)(c >= 'A' && c <= 'Z' ? c + 32 : c);
        const size_t p = low.find("content-length:");
        if (p != std::string::npos) clen = (size_t)std::strtoull(hdr.c_str() + p + 15, nullptr, 10);
    }
    r.body = buf.substr(hdr_end + 4);
    while (r.body.size() < clen) {
        const int k = ::recv(s, tmp, sizeof tmp, 0);
        if (k <= 0) break;
        r.body.append(tmp, (size_t)k);
    }
    return true;
}

}  // namespace

int run_http(const std::string& model_path, int port, int64_t max_ctx, double vram_frac) {
    try {
        const GgufFile f(model_path);
        const std::string err = check_architecture(f);
        if (!err.empty()) {
            std::fprintf(stderr, "strata nemotron_h_moe http: %s\n", err.c_str());
            return 2;
        }
        Geometry g;
        std::string gerr = read_geometry(f, g);
        if (!gerr.empty()) {
            std::fprintf(stderr, "strata nemotron_h_moe http: %s\n", gerr.c_str());
            return 2;
        }
        Weights w;
        std::string werr = bind_weights(f, g, w);
        if (!werr.empty()) {
            std::fprintf(stderr, "strata nemotron_h_moe http: %s\n", werr.c_str());
            return 2;
        }
        Tokenizer tk;
        std::string terr = tk.init(f);
        if (!terr.empty()) {
            std::fprintf(stderr, "strata nemotron_h_moe http: %s\n", terr.c_str());
            return 2;
        }
        GpuForward fw;
        std::string ferr;
        int http_batch = 8192;
        if (const char* hb = std::getenv("STRATA_NEMOTRON_HTTP_BATCH")) {
            const int v = std::atoi(hb);
            if (v > 0) http_batch = v;
        }
        fw.set_batch_cap(http_batch);
        if (!fw.init(g, w, max_ctx, vram_frac, ferr)) {
            std::fprintf(stderr, "strata nemotron_h_moe http: %s\n", ferr.c_str());
            return 2;
        }
        std::printf("%s\n", fw.vram_report().c_str());
        int eos = 11;
        if (const MetaValue* v = f.get("tokenizer.ggml.eos_token_id")) eos = (int)v->u;
        const int im_end = tk.token_id("<|im_end|>");

#ifdef _WIN32
        WSADATA wsa;
        if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
            std::fprintf(stderr, "strata nemotron_h_moe http: WSAStartup failed\n");
            return 2;
        }
#endif
        const SOCKET ls = socket(AF_INET, SOCK_STREAM, 0);
        if (ls == INVALID_SOCKET) {
            std::fprintf(stderr, "strata nemotron_h_moe http: socket failed\n");
            return 2;
        }
        int one = 1;
        setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&one), sizeof one);
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons((unsigned short)port);
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        if (bind(ls, reinterpret_cast<sockaddr*>(&addr), sizeof addr) != 0 || listen(ls, 8) != 0) {
            std::fprintf(stderr, "strata nemotron_h_moe http: bind/listen on 127.0.0.1:%d failed\n", port);
            closesocket(ls);
            return 2;
        }
        strata::core::print_feature_banner();   // stderr: the caller parses stdout
        std::printf("READY %lld port %d\n", (long long)max_ctx, port);
        std::fflush(stdout);

        for (;;) {
            const SOCKET cs = accept(ls, nullptr, nullptr);
            if (cs == INVALID_SOCKET) continue;
            Request rq;
            if (!read_request(cs, rq)) {
                closesocket(cs);
                continue;
            }
            if (rq.method == "GET" && (rq.path == "/health" || rq.path == "/v1/health")) {
                respond(cs, 200, "application/json", "{\"status\":\"ok\"}");
                continue;
            }
            if (rq.method == "GET" && rq.path == "/v1/models") {
                respond(cs, 200, "application/json",
                        "{\"object\":\"list\",\"data\":[{\"id\":\"nemotron-h-moe\",\"object\":\"model\","
                        "\"owned_by\":\"strata\"}]}");
                continue;
            }
            if (rq.method == "POST" && rq.path == "/v1/chat/completions") {
                JP jp(rq.body);
                const JV req = jp.value();
                const JV* msgs = req.get("messages");
                if (!msgs || msgs->type != JV::ARR || msgs->arr.empty()) {
                    respond(cs, 400, "application/json", "{\"error\":{\"message\":\"messages is required\"}}");
                    continue;
                }
                const bool stream = req.flag("stream", false);
                int max_tokens = (int)req.n("max_tokens", 512.0);
                if (max_tokens <= 0) max_tokens = 512;
                if (max_tokens > 8192) max_tokens = 8192;
                const std::string prompt_text = render_chat(*msgs, true);
                const std::vector<int32_t> prompt = tk.encode(prompt_text);
                if ((int64_t)prompt.size() + max_tokens > max_ctx) {
                    respond(cs, 400, "application/json", "{\"error\":{\"message\":\"prompt + max_tokens exceeds max_ctx\"}}");
                    continue;
                }
                const long long created = (long long)std::time(nullptr);
                const auto t_pre0 = std::chrono::steady_clock::now();
                const bool reuse_on = std::getenv("STRATA_NEMOTRON_NO_REUSE") == nullptr;
                const bool reuse_v2 = reuse_on && reuse_v2_on();
                int64_t bound = 0, reused = 0;
                if (reuse_v2) {
                    // NEMO-REUSE: a slot holds the device conv/ssm state at the render's user-turn boundary plus
                    // that boundary's id row; resume at the longest row that is an exact prefix of this prompt and
                    // save this request's boundary before the generation suffix is read. -1 = no slot matched:
                    // reset and reload the whole prompt. A full-request row cannot be the junction: the chat
                    // template rewrites history assistant content (truncate_history_thinking), so the next prompt
                    // never extends the previous request's tokens past its last user turn
                    const std::vector<int32_t> prompt_pre = tk.encode(render_chat(*msgs, false));
                    while (bound < (int64_t)prompt_pre.size() && bound < (int64_t)prompt.size() &&
                           prompt_pre[(size_t)bound] == prompt[(size_t)bound])
                        ++bound;
                    fw.resize_batch(http_batch);
                    reused = fw.try_resume_chat(prompt);
                    if (reused < 0) {
                        fw.reset();
                        reused = 0;
                    }
                    if (reused < bound) fw.step_many(prompt.data() + reused, (int)(bound - reused));
                    fw.save_chat_slot(prompt.data(), bound);
                    if (bound < (int64_t)prompt.size()) fw.step_many(prompt.data() + bound, (int)((int64_t)prompt.size() - bound));
                } else if (reuse_on) {
                    // the reuse boundary is the prompt without the generation suffix (the last user turn): the mamba
                    // state there is snapshotted and the next turn, whose prompt extends that prefix, resumes from it
                    const std::vector<int32_t> prompt_pre = tk.encode(render_chat(*msgs, false));
                    while (bound < (int64_t)prompt_pre.size() && bound < (int64_t)prompt.size() &&
                           prompt_pre[(size_t)bound] == prompt[(size_t)bound])
                        ++bound;
                    fw.resize_batch(http_batch);
                    reused = fw.try_resume_prefix(prompt.data(), bound);
                    if (reused == 0) {
                        fw.reset();
                        if (bound == 0) {
                            if (prompt.size() == 1) fw.step(prompt[0]);
                            else fw.step_many(prompt.data(), (int)prompt.size());
                        }
                    }
                    if (bound > 0) {
                        if (reused < bound) fw.step_many(prompt.data() + reused, (int)(bound - reused));
                        fw.save_prefix_snapshot(prompt.data(), bound);
                        if (bound < (int64_t)prompt.size()) fw.step_many(prompt.data() + bound, (int)((int64_t)prompt.size() - bound));
                    }
                } else {
                    fw.resize_batch(http_batch);
                    fw.reset();
                    if (prompt.size() == 1) fw.step(prompt[0]);
                    else fw.step_many(prompt.data(), (int)prompt.size());
                }
                fw.resize_batch(64);   // decode: the batch buffers are free again, the slots grow

                std::string out;
                const int n_prompt = (int)prompt.size();
                int n_gen = 0;
                std::string finish = "length";
                const auto t_gen0 = std::chrono::steady_clock::now();
                // the engine line the ctx_bench parser reads: prompt N tokens = X reused + Y read in T ms (pp), G generated
                auto emit_stats = [&](const char* kind) {
                    const double pre_s = std::chrono::duration<double>(t_gen0 - t_pre0).count();
                    const double gen_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_gen0).count();
                    const long long rd = (long long)n_prompt - reused;
                    std::printf("prompt %d tokens = %lld reused + %lld read in %lld ms (%.1f tok/s), %d generated in %lld ms (%.1f tok/s) [%s]\n",
                                n_prompt, (long long)reused, rd, (long long)(pre_s * 1000.0),
                                (double)rd / (pre_s > 1e-9 ? pre_s : 1e-9), n_gen, (long long)(gen_s * 1000.0),
                                (double)n_gen / (gen_s > 1e-9 ? gen_s : 1e-9), kind);
                    std::fflush(stdout);
                };
                if (stream) {
                    std::string hdr =
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
                    send_str(cs, hdr);
                    std::string pending;
                    for (int i = 0; i < max_tokens; ++i) {
                        const std::vector<float>& lg = fw.logits();
                        const int32_t best = (int32_t)(std::max_element(lg.begin(), lg.end()) - lg.begin());
                        if (best == eos || best == im_end) {
                            finish = "stop";
                            break;
                        }
                        ++n_gen;
                        pending += tk.piece_bytes(best);
                        const size_t take = utf8_complete(pending);
                        if (take > 0) {
                            const std::string chunk = pending.substr(0, take);
                            pending.erase(0, take);
                            char head[256];
                            std::snprintf(head, sizeof head,
                                          "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":%lld,"
                                          "\"model\":\"nemotron-h-moe\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"",
                                          created);
                            std::string ev = head;
                            ev += jesc(chunk);
                            ev += "\"},\"finish_reason\":null}]}\n\n";
                            if (!send_str(cs, ev)) break;
                        }
                        fw.step(best);
                    }
                    if (!pending.empty()) {
                        char head[256];
                        std::snprintf(head, sizeof head,
                                      "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":%lld,"
                                      "\"model\":\"nemotron-h-moe\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"",
                                      created);
                        std::string ev = head;
                        ev += jesc(pending);
                        ev += "\"},\"finish_reason\":null}]}\n\n";
                        send_str(cs, ev);
                    }
                    char tail[512];
                    std::snprintf(tail, sizeof tail,
                                  "data: {\"id\":\"chatcmpl-1\",\"object\":\"chat.completion.chunk\",\"created\":%lld,"
                                  "\"model\":\"nemotron-h-moe\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"%s\"}]}\n\n"
                                  "data: [DONE]\n\n",
                                  created, finish.c_str());
                    send_str(cs, tail);
                    closesocket(cs);
                    emit_stats("stream");
                    std::printf("chat stream: prompt %d gen %d finish %s (reused %lld)\n", n_prompt, n_gen, finish.c_str(), (long long)reused);
                    std::fflush(stdout);
                    if (reuse_v2) {
                        // the generation wrote KV rows [reused, fw.pos()): guard the other slots' boundary rows
                        fw.invalidate_reuse(prompt, reused);
                    }
                    continue;
                }
                std::vector<int32_t> out_ids;
                for (int i = 0; i < max_tokens; ++i) {
                    const std::vector<float>& lg = fw.logits();
                    const int32_t best = (int32_t)(std::max_element(lg.begin(), lg.end()) - lg.begin());
                    if (best == eos || best == im_end) {
                        finish = "stop";
                        break;
                    }
                    out_ids.push_back(best);
                    ++n_gen;
                    if (i + 1 < max_tokens) fw.step(best);
                }
                out = tk.decode(out_ids);
                // the token budget may stop inside a multi-byte UTF-8 sequence: keep the complete prefix
                // (the JSON body must be valid UTF-8)
                out.resize(utf8_complete(out));
                // the model reasons inside <think>...</think>: content is the answer after the last </think>,
                // reasoning_content is the thought before it (when the budget ran out inside the think block the
                // content stays empty and the reasoning is all there is)
                std::string thinking, answer;
                {
                    const size_t te = out.rfind("</think>");
                    if (te != std::string::npos) {
                        thinking = out.substr(0, te);
                        answer = out.substr(te + 8);
                        size_t s = 0;
                        while (s < answer.size() && (answer[s] == '\n' || answer[s] == '\r' || answer[s] == ' ' || answer[s] == '\t')) ++s;
                        answer = answer.substr(s);
                    } else {
                        thinking = out;
                    }
                    const size_t tb = thinking.find("<think>");
                    if (tb != std::string::npos) thinking = thinking.substr(tb + 7);
                }
                char head[512];
                std::snprintf(head, sizeof head,
                              "{\"id\":\"chatcmpl-1\",\"object\":\"chat.completion\",\"created\":%lld,"
                              "\"model\":\"nemotron-h-moe\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"",
                              created);
                std::string body = head;
                body += jesc(utf8_clean(answer));
                body += "\",\"reasoning_content\":\"";
                body += jesc(utf8_clean(thinking));
                char tail[512];
                std::snprintf(tail, sizeof tail,
                              "\"},\"finish_reason\":\"%s\"}],\"usage\":{\"prompt_tokens\":%d,\"completion_tokens\":%d,"
                              "\"total_tokens\":%d}}",
                              finish.c_str(), n_prompt, n_gen, n_prompt + n_gen);
                body += tail;
                respond(cs, 200, "application/json", body);
                emit_stats("chat");
                std::printf("chat: prompt %d gen %d finish %s (reused %lld)\n", n_prompt, n_gen, finish.c_str(), (long long)reused);
                std::fflush(stdout);
                if (reuse_v2) {
                    // the generation wrote KV rows [reused, fw.pos()): guard the other slots' boundary rows
                    fw.invalidate_reuse(prompt, reused);
                }
                continue;
            }
            respond(cs, 400, "application/json", "{\"error\":{\"message\":\"unknown endpoint\"}}");
        }
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata nemotron_h_moe http: %s\n", e.what());
        return 2;
    }
}

}  // namespace strata::nemotron

