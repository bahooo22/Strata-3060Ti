// src/nemotron/nemotron_http.cpp - a minimal OpenAI-compatible HTTP server for the Nemotron 3.5 Lightning CUDA path.
// Greedy decode only; one request at a time (the decode path is stateful).  No deps beyond winsock2.
#include "nemotron_http.hpp"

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

#include "nemotron_gpu.hpp"
#include "nemotron_geometry.hpp"
#include "nemotron_tokenizer.hpp"
#include "nemotron_weights.hpp"
#include "strata/artifact/gguf_reader.hpp"

namespace strata::nemotron {

namespace {

// ---------------------------------------------------------------- tiny JSON
struct JV {
    enum Type { NUL, BOOL, NUM, STR, ARR, OBJ } type = NUL;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JV> arr;
    std::vector<std::pair<std::string, JV>> obj;
    const JV* get(const char* k) const {
        for (const auto& kv : obj)
            if (kv.first == k) return &kv.second;
        return nullptr;
    }
    std::string s(const char* k, const std::string& def = "") const {
        const JV* v = get(k);
        return v && v->type == STR ? v->str : def;
    }
    double n(const char* k, double def = 0) const {
        const JV* v = get(k);
        return v && v->type == NUM ? v->num : def;
    }
    bool flag(const char* k, bool def = false) const {
        const JV* v = get(k);
        return v && v->type == BOOL ? v->b : def;
    }
};

struct JP {
    const std::string& t;
    size_t i = 0;
    explicit JP(const std::string& s) : t(s) {}
    void ws() {
        while (i < t.size() && (t[i] == ' ' || t[i] == '\t' || t[i] == '\n' || t[i] == '\r')) ++i;
    }
    bool lit(const char* l) {
        const size_t n = std::strlen(l);
        if (t.compare(i, n, l) == 0) {
            i += n;
            return true;
        }
        return false;
    }
    static void put_utf8(std::string& o, uint32_t cp) {
        if (cp < 0x80) o += (char)cp;
        else if (cp < 0x800) {
            o += (char)(0xC0 | (cp >> 6));
            o += (char)(0x80 | (cp & 0x3F));
        } else {
            o += (char)(0xE0 | (cp >> 12));
            o += (char)(0x80 | ((cp >> 6) & 0x3F));
            o += (char)(0x80 | (cp & 0x3F));
        }
    }
    std::string str() {
        std::string o;
        if (i >= t.size() || t[i] != '"') return o;
        ++i;
        while (i < t.size() && t[i] != '"') {
            const char c = t[i++];
            if (c != '\\') {
                o += c;
                continue;
            }
            if (i >= t.size()) break;
            const char e = t[i++];
            switch (e) {
                case 'n': o += '\n'; break;
                case 't': o += '\t'; break;
                case 'r': o += '\r'; break;
                case 'b': o += '\b'; break;
                case 'f': o += '\f'; break;
                case 'u': {
                    uint32_t cp = 0;
                    for (int k = 0; k < 4 && i < t.size(); ++k) {
                        const char h = t[i++];
                        cp = cp * 16 + (uint32_t)(h >= '0' && h <= '9' ? h - '0' : (h | 32) - 'a' + 10);
                    }
                    put_utf8(o, cp);
                    break;
                }
                default: o += e;
            }
        }
        if (i < t.size()) ++i;
        return o;
    }
    JV value() {
        ws();
        JV v;
        if (i >= t.size()) return v;
        const char c = t[i];
        if (c == '"') {
            v.type = JV::STR;
            v.str = str();
            return v;
        }
        if (c == '{') {
            v.type = JV::OBJ;
            ++i;
            ws();
            if (i < t.size() && t[i] == '}') {
                ++i;
                return v;
            }
            while (i < t.size()) {
                ws();
                std::string k = str();
                ws();
                if (i < t.size() && t[i] == ':') ++i;
                JV val = value();
                v.obj.emplace_back(std::move(k), std::move(val));
                ws();
                if (i < t.size() && t[i] == ',') {
                    ++i;
                    continue;
                }
                if (i < t.size() && t[i] == '}') ++i;
                break;
            }
            return v;
        }
        if (c == '[') {
            v.type = JV::ARR;
            ++i;
            ws();
            if (i < t.size() && t[i] == ']') {
                ++i;
                return v;
            }
            while (i < t.size()) {
                v.arr.push_back(value());
                ws();
                if (i < t.size() && t[i] == ',') {
                    ++i;
                    continue;
                }
                if (i < t.size() && t[i] == ']') ++i;
                break;
            }
            return v;
        }
        if (lit("true")) {
            v.type = JV::BOOL;
            v.b = true;
            return v;
        }
        if (lit("false")) {
            v.type = JV::BOOL;
            v.b = false;
            return v;
        }
        if (lit("null")) return v;
        v.type = JV::NUM;
        const size_t st = i;
        while (i < t.size() && ((t[i] >= '0' && t[i] <= '9') || t[i] == '.' || t[i] == 'e' || t[i] == 'E' || t[i] == '-' ||
                                t[i] == '+'))
            ++i;
        v.num = std::strtod(t.substr(st, i - st).c_str(), nullptr);
        if (i == st) ++i;
        return v;
    }
};

std::string jesc(const std::string& s) {
    std::string o;
    o.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': o += "\\\""; break;
            case '\\': o += "\\\\"; break;
            case '\n': o += "\\n"; break;
            case '\r': o += "\\r"; break;
            case '\t': o += "\\t"; break;
            default:
                if (c < 0x20) {
                    char b[8];
                    std::snprintf(b, sizeof b, "\\u%04x", c);
                    o += b;
                } else {
                    o += (char)c;
                }
        }
    }
    return o;
}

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

// ---------------------------------------------------------------- chat template (ChatML, from the GGUF's chat_template)
std::string render_chat(const JV& messages, bool add_gen_prompt) {
    std::string out;
    for (const JV& m : messages.arr) {
        const std::string role = m.s("role", "user");
        const std::string content = m.s("content", "");
        if (role == "assistant") {
            // the model's chat template (truncate_history_thinking) wraps history assistant content in an empty
            // think block and keeps only what follows the last </think> of an earlier reasoning
            std::string c = content;
            const size_t te = c.rfind("</think>");
            if (te != std::string::npos) {
                c = "<think></think>" + c.substr(te + 8);
            } else {
                const size_t ts = c.find("<think>");
                if (ts != std::string::npos) c = c.substr(0, ts);
                c = "<think></think>" + c;
            }
            out += "<|im_start|>assistant\n" + c + "<|im_end|>\n";
        } else {
            out += "<|im_start|>" + role + "\n" + content + "<|im_end|>\n";
        }
    }
    // enable_thinking=True (the template default): the assistant opens an empty think block and reasons first
    if (add_gen_prompt) out += "<|im_start|>assistant\n<think>\n";
    return out;
}

// Bytes of s that form complete UTF-8 sequences (a stream chunk may end mid-codepoint).
size_t utf8_complete(const std::string& s) {
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = (unsigned char)s[i];
        size_t len = c < 0x80 ? 1 : (c >= 0xC2 && c < 0xE0 ? 2 : (c >= 0xE0 && c < 0xF0 ? 3 : (c >= 0xF0 && c < 0xF5 ? 4 : 1)));
        if (i + len > s.size()) break;
        bool ok = len > 1;
        for (size_t k = 1; k < len; ++k) ok = ok && (((unsigned char)s[i + k] & 0xC0) == 0x80);
        if (!ok) {
            ++i;   // invalid byte: pass it through
            continue;
        }
        i += len;
    }
    return i;
}

// Valid UTF-8 only: invalid bytes and truncated sequences become '?' (a byte-level token stream can carry a
// stray continuation byte where the model started a non-UTF-8 byte sequence; the JSON body must stay valid)
std::string utf8_clean(const std::string& s) {
    std::string o;
    o.reserve(s.size());
    size_t i = 0;
    while (i < s.size()) {
        const unsigned char c = (unsigned char)s[i];
        const size_t len = c < 0x80 ? 1 : (c >= 0xC2 && c < 0xE0 ? 2 : (c >= 0xE0 && c < 0xF0 ? 3 : (c >= 0xF0 && c < 0xF5 ? 4 : 0)));
        bool ok = len > 0 && i + len <= s.size();
        for (size_t k = 1; ok && k < len; ++k) ok = (((unsigned char)s[i + k] & 0xC0) == 0x80);
        if (ok) {
            o.append(s, i, len);
            i += len;
        } else {
            o += '?';
            ++i;
        }
    }
    return o;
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
                int64_t bound = 0, reused = 0;
                if (reuse_on) {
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
