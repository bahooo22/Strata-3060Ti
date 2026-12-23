// tekken: tekken_impl.cuh - part 01 of the tekken split. TekkenTokenizer implementation

#include "gguf/gguf.hpp"
#include "tekken_unicode.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <climits>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::nemochonk {

struct TekkenTokenizer {
    int vocab_size = 262144;
    int num_special_tokens = 1000;

    static constexpr int ID_UNK = 0;
    static constexpr int ID_BOS = 1;           // <s>
    static constexpr int ID_EOS = 2;           // </s>
    static constexpr int ID_INST = 3;          // [INST]
    static constexpr int ID_INST_END = 4;      // [/INST]
    static constexpr int ID_AVAIL_TOOLS = 5;   // [AVAILABLE_TOOLS]
    static constexpr int ID_AVAIL_TOOLS_END = 6; // [/AVAILABLE_TOOLS]
    static constexpr int ID_TOOL_RESULTS = 7;  // [TOOL_RESULTS]
    static constexpr int ID_TOOL_RESULTS_END = 8; // [/TOOL_RESULTS]
    static constexpr int ID_TOOL_CALLS = 9;    // [TOOL_CALLS]
    static constexpr int ID_IMG = 10;          // [IMG]
    static constexpr int ID_IMG_BREAK = 12;    // [IMG_BREAK]
    static constexpr int ID_IMG_END = 13;      // [IMG_END]
    static constexpr int ID_SYS = 17;          // [SYSTEM_PROMPT]
    static constexpr int ID_SYS_END = 18;      // [/SYSTEM_PROMPT]
    static constexpr int ID_ARGS = 32;         // [ARGS]
    static constexpr int ID_THINK = 34;        // [THINK]
    static constexpr int ID_THINK_END = 35;    // [/THINK]
    static constexpr int ID_SETTINGS = 36;     // [MODEL_SETTINGS]
    static constexpr int ID_SETTINGS_END = 37; // [/MODEL_SETTINGS]

    std::vector<std::string> id_to_bytes;
    std::vector<bool> is_control;
    std::unordered_map<std::string, int> bytes_to_rank;
    std::unordered_map<std::string, int> special_to_id;

    static std::string json_escape_str(const std::string& in) {
        std::string out;
        out.reserve(in.size() + 8);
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
                    if (c < 0x20) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", (unsigned)c);
                        out += buf;
                    } else {
                        out.push_back((char)c);
                    }
                    break;
            }
        }
        return out;
    }

    static std::string base64_decode(const std::string& in) {
        static const std::array<int8_t, 256> T = [] {
            std::array<int8_t, 256> t{};
            t.fill(-1);
            const char* alphabet = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
            for (int i = 0; i < 64; ++i) t[(uint8_t)alphabet[i]] = (int8_t)i;
            return t;
        }();
        std::string out;
        out.reserve((in.size() * 3) / 4);
        int val = 0, valb = -8;
        for (unsigned char c : in) {
            int d = T[c];
            if (d == -1) {
                if (c == '=') break;
                continue;
            }
            val = (val << 6) + d;
            valb += 6;
            if (valb >= 0) {
                out.push_back((char)((val >> valb) & 0xFF));
                valb -= 8;
            }
        }
        return out;
    }

    bool load(const std::string& path, std::string& err) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) { err = "cannot open tekken.json: " + path; return false; }
        std::string data((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());

        id_to_bytes.assign((size_t)vocab_size, "");
        is_control.assign((size_t)vocab_size, false);
        bytes_to_rank.clear();
        bytes_to_rank.reserve(280000);
        special_to_id.clear();

        auto skip_ws = [&](size_t& p) {
            while (p < data.size() && (data[p] == ' ' || data[p] == '\n' || data[p] == '\r' || data[p] == '\t')) ++p;
        };
        auto parse_str = [&](size_t& p, std::string& out) -> bool {
            skip_ws(p);
            if (p >= data.size() || data[p] != '"') return false;
            ++p;
            out.clear();
            while (p < data.size() && data[p] != '"') {
                if (data[p] == '\\' && p + 1 < data.size()) {
                    char c = data[++p];
                    if (c == 'n') out.push_back('\n');
                    else if (c == 'r') out.push_back('\r');
                    else if (c == 't') out.push_back('\t');
                    else if (c == 'u' && p + 4 < data.size()) {
                        unsigned cp = 0;
                        for (int j = 1; j <= 4; ++j) {
                            char h = data[p + j];
                            cp <<= 4;
                            if (h >= '0' && h <= '9') cp |= (h - '0');
                            else if (h >= 'a' && h <= 'f') cp |= (h - 'a' + 10);
                            else if (h >= 'A' && h <= 'F') cp |= (h - 'A' + 10);
                        }
                        p += 4;
                        if (cp < 0x80) out.push_back((char)cp);
                        else if (cp < 0x800) {
                            out.push_back((char)(0xC0 | (cp >> 6)));
                            out.push_back((char)(0x80 | (cp & 0x3F)));
                        } else {
                            out.push_back((char)(0xE0 | (cp >> 12)));
                            out.push_back((char)(0x80 | ((cp >> 6) & 0x3F)));
                            out.push_back((char)(0x80 | (cp & 0x3F)));
                        }
                    } else {
                        out.push_back(c);
                    }
                    ++p;
                } else {
                    out.push_back(data[p++]);
                }
            }
            if (p >= data.size()) return false;
            ++p;
            return true;
        };
        auto parse_int = [&](size_t& p, int& out) -> bool {
            skip_ws(p);
            size_t s = p;
            if (p < data.size() && data[p] == '-') ++p;
            size_t d0 = p;
            while (p < data.size() && data[p] >= '0' && data[p] <= '9') ++p;
            if (p == d0) return false;
            std::string tok = data.substr(s, p - s);
            errno = 0;
            char* endp = nullptr;
            long long v = std::strtoll(tok.c_str(), &endp, 10);
            if (endp == tok.c_str() || *endp != '\0' || errno == ERANGE || v < INT_MIN || v > INT_MAX) return false;
            out = (int)v;
            return true;
        };
        auto skip_val = [&](size_t& p) -> bool {
            skip_ws(p);
            if (p >= data.size()) return false;
            char c = data[p];
            if (c == '"') { std::string tmp; return parse_str(p, tmp); }
            if (c == '{' || c == '[') {
                char open = c, close = (c == '{') ? '}' : ']';
                int d = 0; bool in_s = false;
                while (p < data.size()) {
                    char ch = data[p++];
                    if (in_s) {
                        if (ch == '\\' && p < data.size()) { ++p; continue; }
                        if (ch == '"') in_s = false;
                    } else {
                        if (ch == '"') in_s = true;
                        else if (ch == open) { if (++d > 64) return false; }
                        else if (ch == close && --d == 0) return true;
                    }
                }
                return false;
            }
            while (p < data.size() && data[p] != ',' && data[p] != '}' && data[p] != ']' && data[p] != ' ' && data[p] != '\n' && data[p] != '\r' && data[p] != '\t') ++p;
            return true;
        };

        static constexpr int kMaxVocabSize = 2000000;
        size_t pos = 0;
        skip_ws(pos);
        if (pos >= data.size() || data[pos++] != '{') { err = "bad tekken.json root"; return false; }

        while (pos < data.size()) {
            skip_ws(pos);
            if (pos >= data.size()) { err = "unexpected EOF in tekken.json"; return false; }
            if (data[pos] == '}') break;
            std::string key;
            if (!parse_str(pos, key)) { err = "bad key in tekken.json"; return false; }
            skip_ws(pos);
            if (pos >= data.size() || data[pos++] != ':') { err = "missing : in tekken.json"; return false; }
            skip_ws(pos);
            if (pos >= data.size()) { err = "unexpected EOF after : in tekken.json"; return false; }

            if (key == "config" && data[pos] == '{') {
                ++pos;
                while (pos < data.size()) {
                    skip_ws(pos);
                    if (pos >= data.size()) { err = "unexpected EOF in config"; return false; }
                    if (data[pos] == '}') { ++pos; break; }
                    std::string ck;
                    if (!parse_str(pos, ck)) return false;
                    skip_ws(pos);
                    if (pos >= data.size() || data[pos++] != ':') return false;
                    if (ck == "default_num_special_tokens") {
                        int v = 0;
                        if (!parse_int(pos, v) || v < 0 || v > kMaxVocabSize) { err = "invalid default_num_special_tokens"; return false; }
                        num_special_tokens = v;
                    } else if (ck == "default_vocab_size") {
                        int v = 0;
                        if (!parse_int(pos, v) || v <= 0 || v > kMaxVocabSize) { err = "invalid default_vocab_size"; return false; }
                        vocab_size = v;
                    } else {
                        if (!skip_val(pos)) return false;
                    }
                    skip_ws(pos);
                    if (pos < data.size() && data[pos] == ',') ++pos;
                }
                if (num_special_tokens > vocab_size) num_special_tokens = vocab_size;
                if ((int)id_to_bytes.size() < vocab_size) {
                    id_to_bytes.resize((size_t)vocab_size);
                    is_control.resize((size_t)vocab_size, false);
                }
            } else if (key == "special_tokens" && data[pos] == '[') {
                ++pos;
                while (pos < data.size()) {
                    skip_ws(pos);
                    if (pos >= data.size()) { err = "unexpected EOF in special_tokens"; return false; }
                    if (data[pos] == ']') { ++pos; break; }
                    if (data[pos++] != '{') { err = "bad special_tokens entry"; return false; }
                    int rank = -1;
                    std::string tstr;
                    bool ctrl = true;
                    while (pos < data.size()) {
                        skip_ws(pos);
                        if (pos >= data.size()) { err = "unexpected EOF in special_tokens entry"; return false; }
                        if (data[pos] == '}') { ++pos; break; }
                        std::string fk;
                        if (!parse_str(pos, fk)) return false;
                        skip_ws(pos);
                        if (pos >= data.size() || data[pos++] != ':') return false;
                        if (fk == "rank") { if (!parse_int(pos, rank)) return false; }
                        else if (fk == "token_str") { if (!parse_str(pos, tstr)) return false; }
                        else if (fk == "is_control") {
                            skip_ws(pos);
                            if (pos + 4 <= data.size() && data.compare(pos, 4, "true") == 0) { ctrl = true; pos += 4; }
                            else if (pos + 5 <= data.size() && data.compare(pos, 5, "false") == 0) { ctrl = false; pos += 5; }
                            else if (!skip_val(pos)) return false;
                        } else {
                            if (!skip_val(pos)) return false;
                        }
                        skip_ws(pos);
                        if (pos < data.size() && data[pos] == ',') ++pos;
                    }
                    if (rank >= 0 && rank < (int)id_to_bytes.size()) {
                        id_to_bytes[(size_t)rank] = tstr;
                        is_control[(size_t)rank] = ctrl;
                        special_to_id[tstr] = rank;
                    }
                    skip_ws(pos);
                    if (pos < data.size() && data[pos] == ',') ++pos;
                }
            } else if (key == "vocab" && data[pos] == '[') {
                ++pos;
                while (pos < data.size()) {
                    skip_ws(pos);
                    if (pos >= data.size()) { err = "unexpected EOF in vocab"; return false; }
                    if (data[pos] == ']') { ++pos; break; }
                    if (data[pos++] != '{') { err = "bad vocab entry"; return false; }
                    int rank = -1;
                    std::string b64;
                    while (pos < data.size()) {
                        skip_ws(pos);
                        if (pos >= data.size()) { err = "unexpected EOF in vocab entry"; return false; }
                        if (data[pos] == '}') { ++pos; break; }
                        std::string fk;
                        if (!parse_str(pos, fk)) return false;
                        skip_ws(pos);
                        if (pos >= data.size() || data[pos++] != ':') return false;
                        if (fk == "rank") { if (!parse_int(pos, rank)) return false; }
                        else if (fk == "token_bytes") { if (!parse_str(pos, b64)) return false; }
                        else { if (!skip_val(pos)) return false; }
                        skip_ws(pos);
                        if (pos < data.size() && data[pos] == ',') ++pos;
                    }
                    if (rank >= 0 && rank <= (int)id_to_bytes.size() - num_special_tokens) {
                        int tid = num_special_tokens + rank;
                        if (tid >= 0 && tid < (int)id_to_bytes.size()) {
                            std::string raw = base64_decode(b64);
                            bytes_to_rank[raw] = rank;
                            id_to_bytes[(size_t)tid] = std::move(raw);
                        }
                    }
                    skip_ws(pos);
                    if (pos < data.size() && data[pos] == ',') ++pos;
                }
            } else {
                if (!skip_val(pos)) return false;
            }
            skip_ws(pos);
            if (pos < data.size() && data[pos] == ',') ++pos;
        }
        return !bytes_to_rank.empty();
    }

    static void decode_utf8_codepoints(const std::string& s,
                                       std::vector<uint32_t>& cps,
                                       std::vector<size_t>& byte_offs) {
        cps.clear();
        byte_offs.clear();
        size_t i = 0, n = s.size();
        cps.reserve(n);
        byte_offs.reserve(n + 1);
        while (i < n) {
            byte_offs.push_back(i);
            unsigned char c = (unsigned char)s[i];
            uint32_t cp = c;
            size_t len = 1;
            if (c < 0x80) {
                len = 1;
            } else if ((c & 0xE0) == 0xC0 && i + 1 < n) {
                cp = ((uint32_t)(c & 0x1F) << 6) | ((uint32_t)((unsigned char)s[i + 1] & 0x3F));
                len = 2;
            } else if ((c & 0xF0) == 0xE0 && i + 2 < n) {
                cp = ((uint32_t)(c & 0x0F) << 12) |
                     ((uint32_t)((unsigned char)s[i + 1] & 0x3F) << 6) |
                     ((uint32_t)((unsigned char)s[i + 2] & 0x3F));
                len = 3;
            } else if ((c & 0xF8) == 0xF0 && i + 3 < n) {
                cp = ((uint32_t)(c & 0x07) << 18) |
                     ((uint32_t)((unsigned char)s[i + 1] & 0x3F) << 12) |
                     ((uint32_t)((unsigned char)s[i + 2] & 0x3F) << 6) |
                     ((uint32_t)((unsigned char)s[i + 3] & 0x3F));
                len = 4;
            }
            cps.push_back(cp);
            i += len;
        }
        byte_offs.push_back(n);
    }

    static size_t match_tekken_v15_piece(const std::vector<uint32_t>& cps, size_t i) {
        const size_t n = cps.size();
        auto is_alt1_prefix = [](uint32_t cp) {
            return cp != '\r' && cp != '\n' && !tekken_uni::is_L(cp) && !tekken_uni::is_N(cp);
        };

        // Alt 1: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
        for (int with_pref = 1; with_pref >= 0; --with_pref) {
            if (with_pref && !is_alt1_prefix(cps[i])) continue;
            size_t p0 = with_pref ? (i + 1) : i;
            size_t u = p0;
            while (u < n && tekken_uni::is_upper_mix(cps[u])) ++u;
            size_t l = u;
            while (l < n && tekken_uni::is_lower_mix(cps[l])) ++l;
            if (l == u && u > p0 && tekken_uni::is_lower_mix(cps[u - 1])) {
                l = u;
                --u;
            }
            if (l > u) return l;
        }

        // Alt 2: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
        for (int with_pref = 1; with_pref >= 0; --with_pref) {
            if (with_pref && !is_alt1_prefix(cps[i])) continue;
            size_t p0 = with_pref ? (i + 1) : i;
            size_t u = p0;
            while (u < n && tekken_uni::is_upper_mix(cps[u])) ++u;
            if (u > p0) {
                size_t l = u;
                while (l < n && tekken_uni::is_lower_mix(cps[l])) ++l;
                return l;
            }
        }

        // Alt 3 & 4: \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) | \p{N}{1,2}
        if (tekken_uni::is_N(cps[i])) {
            size_t j = i;
            while (j < n && tekken_uni::is_N(cps[j])) ++j;
            size_t rem = (j - i) % 3;
            return i + (rem == 0 ? 3 : rem);
        }

        // Alt 5:  ?[^\s\p{L}\p{N}]+[\r\n/]*
        {
            size_t p0 = (cps[i] == ' ') ? (i + 1) : i;
            size_t j = p0;
            while (j < n && !tekken_uni::is_ws(cps[j]) && !tekken_uni::is_L(cps[j]) && !tekken_uni::is_N(cps[j])) ++j;
            if (j > p0) {
                while (j < n && (cps[j] == '\r' || cps[j] == '\n' || cps[j] == '/')) ++j;
                return j;
            }
        }

        // Alt 6: \s*[\r\n]+
        {
            size_t j = i;
            while (j < n && tekken_uni::is_ws(cps[j])) ++j;
            while (j > i && cps[j - 1] != '\r' && cps[j - 1] != '\n') --j;
            if (j > i) return j;
        }

        // Alt 7: \s+(?!\S)
        {
            size_t j = i;
            while (j < n && tekken_uni::is_ws(cps[j])) ++j;
            if (j > i) {
                if (j == n) return j;
                if (j - i >= 2) return j - 1;
            }
        }

        // Alt 8: \s+
        {
            size_t j = i;
            while (j < n && tekken_uni::is_ws(cps[j])) ++j;
            if (j > i) return j;
        }

        return i + 1;
    }

    void bpe_encode_piece(const std::string& piece, std::vector<int>& out) const {
        if (piece.empty()) return;
        auto direct = bytes_to_rank.find(piece);
        if (direct != bytes_to_rank.end()) {
            out.push_back(num_special_tokens + direct->second);
            return;
        }
        struct Part { size_t start; size_t len; int rank; };
        std::vector<Part> parts;
        parts.reserve(piece.size() + 1);
        for (size_t i = 0; i < piece.size(); ++i) {
            parts.push_back({i, 1, INT_MAX});
        }
        auto pair_rank = [&](size_t idx) -> int {
            if (idx + 1 >= parts.size()) return INT_MAX;
            std::string merged = piece.substr(parts[idx].start, parts[idx].len + parts[idx + 1].len);
            auto it = bytes_to_rank.find(merged);
            return it == bytes_to_rank.end() ? INT_MAX : it->second;
        };
        for (size_t i = 0; i + 1 < parts.size(); ++i) parts[i].rank = pair_rank(i);

        while (parts.size() > 1) {
            int best_rank = INT_MAX;
            size_t best_idx = 0;
            for (size_t i = 0; i + 1 < parts.size(); ++i) {
                if (parts[i].rank < best_rank) {
                    best_rank = parts[i].rank;
                    best_idx = i;
                }
            }
            if (best_rank == INT_MAX) break;
            parts[best_idx].len += parts[best_idx + 1].len;
            parts.erase(parts.begin() + (ptrdiff_t)(best_idx + 1));
            if (best_idx > 0) parts[best_idx - 1].rank = pair_rank(best_idx - 1);
            parts[best_idx].rank = pair_rank(best_idx);
        }
        for (const auto& pt : parts) {
            std::string sub = piece.substr(pt.start, pt.len);
            auto it = bytes_to_rank.find(sub);
            if (it != bytes_to_rank.end()) {
                out.push_back(num_special_tokens + it->second);
            } else {
                for (unsigned char b : sub) {
                    std::string sb(1, (char)b);
                    auto bit = bytes_to_rank.find(sb);
                    out.push_back(bit != bytes_to_rank.end() ? (num_special_tokens + bit->second) : ID_UNK);
                }
            }
        }
    }

    std::vector<int> encode_plain(const std::string& text) const {
        std::vector<int> out;
        if (text.empty()) return out;
        std::vector<uint32_t> cps;
        std::vector<size_t> byte_offs;
        decode_utf8_codepoints(text, cps, byte_offs);
        size_t i = 0;
        const size_t n = cps.size();
        while (i < n) {
            size_t next_i = match_tekken_v15_piece(cps, i);
            if (next_i <= i) next_i = i + 1;
            size_t b0 = byte_offs[i];
            size_t b1 = byte_offs[next_i];
            bpe_encode_piece(text.substr(b0, b1 - b0), out);
            i = next_i;
        }
        return out;
    }

    std::vector<int> encode_chat_v15(const std::string& user_msg,
                                     const std::string& system_msg = "",
                                     const std::string& reasoning_effort = "low") const {
        std::vector<int> ids;
        ids.push_back(ID_BOS);
        if (!system_msg.empty()) {
            ids.push_back(ID_SYS);
            auto sids = encode_plain(system_msg);
            ids.insert(ids.end(), sids.begin(), sids.end());
            ids.push_back(ID_SYS_END);
        }
        if (!reasoning_effort.empty() && reasoning_effort != "none") {
            std::string eff = (reasoning_effort == "xhigh") ? "max" : reasoning_effort;
            ids.push_back(ID_SETTINGS);
            std::string js = "{\"reasoning_effort\": \"" + json_escape_str(eff) + "\"}";
            auto jids = encode_plain(js);
            ids.insert(ids.end(), jids.begin(), jids.end());
            ids.push_back(ID_SETTINGS_END);
        }
        ids.push_back(ID_INST);
        auto uids = encode_plain(user_msg);
        ids.insert(ids.end(), uids.begin(), uids.end());
        ids.push_back(ID_INST_END);
        if (reasoning_effort == "none") {
            ids.push_back(ID_THINK);
            ids.push_back(ID_THINK_END);
        }
        return ids;
    }

    struct ToolCall {
        std::string name;
        std::string arguments;
    };

    struct ChatMessage {
        std::string role;
        std::string content;
        std::string reasoning_content;
        std::vector<ToolCall> tool_calls;
    };

    static std::vector<ChatMessage> normalize_v15_messages(const std::vector<ChatMessage>& messages) {
        std::vector<ChatMessage> norm;
        norm.reserve(messages.size());
        for (const auto& m : messages) {
            if (m.role == "system" || m.role == "developer") continue;
            const std::string eff_role =
                (m.role == "assistant") ? "assistant" : ((m.role == "tool") ? "tool" : "user");
            if (!norm.empty() && norm.back().role == eff_role &&
                (eff_role == "user" || eff_role == "assistant")) {
                auto& prev = norm.back();
                if (!m.content.empty()) {
                    if (!prev.content.empty()) prev.content += "\n\n";
                    prev.content += m.content;
                }
                if (eff_role == "assistant") {
                    if (!m.reasoning_content.empty()) {
                        if (!prev.reasoning_content.empty()) prev.reasoning_content += "\n\n";
                        prev.reasoning_content += m.reasoning_content;
                    }
                    prev.tool_calls.insert(prev.tool_calls.end(), m.tool_calls.begin(), m.tool_calls.end());
                }
            } else {
                ChatMessage copy = m;
                copy.role = eff_role;
                norm.push_back(std::move(copy));
            }
        }
        return norm;
    }

    std::vector<int> encode_chat_v15_messages(const std::vector<ChatMessage>& messages,
                                              const std::string& reasoning_effort = "low",
                                              const std::string& tools_json = "") const {
        std::vector<int> ids;
        ids.push_back(ID_BOS);
        std::string sys_combined;
        for (const auto& m : messages) {
            if (m.role == "system" || m.role == "developer") {
                if (!sys_combined.empty()) sys_combined += "\n\n";
                sys_combined += m.content;
            }
        }
