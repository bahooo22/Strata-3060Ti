// pack: nemochonk_tekken_config.cuh - part 01 of the nemochonk_tekken split. tekken config/base64/fnv helpers, ParsedConfig
// =============================================================================
// engine/src/nemochonk/nemochonk_tekken.cpp
//
// Tier 2 Native Tekken BPE Tokenizer, Streaming UTF-8 Detokenizer, and
// OpenAI-Compatible Tekken Chat / Tool-Call Formatter & Parser.
// =============================================================================

#include "strata/nemochonk/nemochonk_tekken.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <queue>
#include <stdexcept>
#include <unordered_set>

namespace strata::nemochonk {

namespace {

// -----------------------------------------------------------------------------
// Fast Hashing, Base64 Decoding & JSON Utilities
// -----------------------------------------------------------------------------
inline uint64_t fnv1a_bytes(std::string_view sv) noexcept {
    uint64_t h = 14695981039346656037ull;
    for (unsigned char c : sv) {
        h ^= static_cast<uint64_t>(c);
        h *= 1099511628211ull;
    }
    h ^= (h >> 33);
    h *= 0xff51afd7ed558ccdull;
    h ^= (h >> 33);
    return h;
}

inline int b64_val(unsigned char c) noexcept {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return 26 + (c - 'a');
    if (c >= '0' && c <= '9') return 52 + (c - '0');
    if (c == '+' || c == '-') return 62;
    if (c == '/' || c == '_') return 63;
    return -1;
}

bool decode_base64(std::string_view in, std::string& out) {
    out.clear();
    out.reserve((in.size() * 3u) / 4u + 4u);
    uint32_t acc = 0u;
    int bits = 0;
    for (unsigned char c : in) {
        if (c == '=' || c == ' ' || c == '\t' || c == '\r' || c == '\n') {
            continue;
        }
        const int v = b64_val(c);
        if (v < 0) return false;
        acc = (acc << 6) | static_cast<uint32_t>(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(static_cast<char>((acc >> bits) & 0xFFu));
        }
    }
    return true;
}

inline std::string json_escape_str(std::string_view s) {
    std::string out;
    out.reserve(s.size() + 16u);
    for (unsigned char c : s) {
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
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

inline void append_utf8_cp(std::string& out, uint32_t cp) {
    if (cp < 0x80u) {
        out.push_back(static_cast<char>(cp));
    } else if (cp < 0x800u) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp < 0x10000u) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

// -----------------------------------------------------------------------------
// Streaming JSON Scanner for `tekken.json` (Handles 262K+ Entries Quickly)
// -----------------------------------------------------------------------------
struct ParsedConfig {
    uint32_t    default_vocab_size         = 0u;
    uint32_t    num_vocab_tokens           = 0u;
    uint32_t    default_num_special_tokens = 0u;
    bool        has_num_special            = false;
    std::string pattern;
    std::string version;
};

struct ParsedVocabEntry {
    int64_t     rank        = -1;
    int64_t     explicit_id = -1;
    bool        has_bytes   = false;
    std::string raw_bytes;
};

struct ParsedSpecialEntry {
    int64_t     rank        = -1;
    int64_t     explicit_id = -1;
    std::string token_str;
};

class TekkenJsonScanner {
public:
    TekkenJsonScanner(const char* p, size_t n) noexcept : p_(p), e_(p + n) {}

    bool parse_root(
        ParsedConfig&                    cfg_out,
        std::vector<ParsedSpecialEntry>& specials_out,
        std::vector<ParsedVocabEntry>&   vocab_out,
        std::string&                     nested_json_str_out,
        bool&                            has_nested_json_str_out,
        std::string&                     err_out
    ) {
        has_nested_json_str_out = false;
        skip_ws();
        if (p_ >= e_ || *p_ != '{') {
            err_out = "Tekken JSON root is not an object";
            return false;
        }
        ++p_;
        skip_ws();
        if (p_ < e_ && *p_ == '}') {
            ++p_;
            return true;
        }
        for (;;) {
            skip_ws();
            if (p_ >= e_ || *p_ != '"') {
                err_out = "Expected object key in Tekken JSON";
                return false;
            }
            std::string key;
            if (!read_string(key, err_out)) return false;
            skip_ws();
            if (p_ >= e_ || *p_ != ':') {
                err_out = "Expected ':' after key '" + key + "'";
                return false;
            }
            ++p_;
            skip_ws();

            if (key == "config") {
                if (!parse_config_obj(cfg_out, err_out)) return false;
            } else if (key == "special_tokens") {
                if (!parse_special_array(specials_out, err_out)) return false;
            } else if (key == "vocab") {
                if (!parse_vocab_array(vocab_out, err_out)) return false;
            } else if (key == "default_vocab_size" || key == "vocab_size") {
                int64_t v = 0;
                if (!read_int(v, err_out)) return false;
                if (v > 0) cfg_out.default_vocab_size = static_cast<uint32_t>(v);
            } else if (key == "default_num_special_tokens" || key == "tekken_num_special_tokens" ||
                       key == "tekken_special_tokens") {
                int64_t v = 0;
                if (!read_int(v, err_out)) return false;
                if (v >= 0) {
                    cfg_out.default_num_special_tokens = static_cast<uint32_t>(v);
                    cfg_out.has_num_special = true;
                }
            } else if (key == "tekken_json" || key == "tokenizer_json" ||
                       key == "tekken" || key == "tokenizer") {
                if (p_ < e_ && *p_ == '"') {
                    std::string s;
                    if (!read_string(s, err_out)) return false;
                    if (!s.empty() && s.find("\"vocab\"") != std::string::npos) {
                        nested_json_str_out = std::move(s);
                        has_nested_json_str_out = true;
                    }
                } else if (p_ < e_ && *p_ == '{') {
                    const char* obj_start = p_;
                    if (!skip_value(err_out)) return false;
                    std::string_view obj_sv(obj_start, static_cast<size_t>(p_ - obj_start));
                    if (obj_sv.find("\"vocab\"") != std::string_view::npos) {
                        nested_json_str_out.assign(obj_sv);
                        has_nested_json_str_out = true;
                    }
                } else {
                    if (!skip_value(err_out)) return false;
                }
            } else {
                if (!skip_value(err_out)) return false;
            }

            skip_ws();
            if (p_ < e_ && *p_ == ',') {
                ++p_;
                continue;
            }
            if (p_ < e_ && *p_ == '}') {
                ++p_;
                break;
            }
            err_out = "Expected ',' or '}' at Tekken JSON root";
            return false;
        }
        return true;
    }

private:
    const char* p_;
    const char* e_;

    void skip_ws() noexcept {
        while (p_ < e_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\r' || *p_ == '\n')) {
            ++p_;
        }
    }

    bool read_string(std::string& out, std::string& err) {
        if (p_ >= e_ || *p_ != '"') {
            err = "Expected string";
            return false;
        }
        ++p_;
        out.clear();
        while (p_ < e_ && *p_ != '"') {
            if (*p_ == '\\') {
                ++p_;
                if (p_ >= e_) {
                    err = "Unterminated escape";
                    return false;
                }
                const char c = *p_++;
                switch (c) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u': {
                        if (e_ - p_ < 4) {
                            err = "Short unicode escape";
                            return false;
                        }
                        auto hex4 = [&](const char* q, uint32_t& val) -> bool {
                            val = 0u;
                            for (int i = 0; i < 4; ++i) {
                                const unsigned char ch = static_cast<unsigned char>(q[i]);
                                val <<= 4;
                                if (ch >= '0' && ch <= '9') val |= (ch - '0');
                                else if (ch >= 'a' && ch <= 'f') val |= (10u + ch - 'a');
                                else if (ch >= 'A' && ch <= 'F') val |= (10u + ch - 'A');
                                else return false;
                            }
                            return true;
                        };
                        uint32_t cp = 0u;
                        if (!hex4(p_, cp)) {
                            err = "Bad unicode escape";
                            return false;
                        }
                        p_ += 4;
                        if (cp >= 0xD800u && cp < 0xDC00u && e_ - p_ >= 6 &&
                            p_[0] == '\\' && p_[1] == 'u') {
                            uint32_t lo = 0u;
                            if (hex4(p_ + 2, lo) && lo >= 0xDC00u && lo <= 0xDFFFu) {
                                cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                                p_ += 6;
                            }
                        }
                        append_utf8_cp(out, cp);
                        break;
                    }
                    default:
                        err = "Invalid JSON escape";
                        return false;
                }
            } else {
                const char* s = p_;
                while (p_ < e_ && *p_ != '"' && *p_ != '\\') {
                    ++p_;
                }
                out.append(s, static_cast<size_t>(p_ - s));
            }
        }
        if (p_ >= e_ || *p_ != '"') {
            err = "Unterminated JSON string";
            return false;
        }
        ++p_;
        return true;
    }

    bool read_int(int64_t& out, std::string& err) {
        skip_ws();
        if (p_ >= e_) {
            err = "Unexpected EOF reading integer";
            return false;
        }
        bool neg = false;
        if (*p_ == '-') {
            neg = true;
            ++p_;
        }
        if (p_ >= e_ || *p_ < '0' || *p_ > '9') {
            err = "Expected integer";
            return false;
        }
        uint64_t val = 0ull;
        while (p_ < e_ && *p_ >= '0' && *p_ <= '9') {
            val = val * 10ull + static_cast<uint64_t>(*p_ - '0');
            ++p_;
        }
        // Skip optional fractional/exponent if float given
        if (p_ < e_ && (*p_ == '.' || *p_ == 'e' || *p_ == 'E')) {
            while (p_ < e_ && ((*p_ >= '0' && *p_ <= '9') || *p_ == '.' ||
                               *p_ == 'e' || *p_ == 'E' || *p_ == '+' || *p_ == '-')) {
                ++p_;
            }
        }
        out = neg ? -static_cast<int64_t>(val) : static_cast<int64_t>(val);
        return true;
    }

    bool skip_value(std::string& err) {
        skip_ws();
        if (p_ >= e_) {
            err = "Unexpected EOF";
            return false;
        }
        const char c = *p_;
        if (c == '"') {
            ++p_;
            while (p_ < e_) {
                if (*p_ == '\\') {
                    p_ += 2;
                    continue;
                }
                if (*p_ == '"') {
                    ++p_;
                    return true;
                }
                ++p_;
            }
            err = "Unterminated string";
            return false;
        }
        if (c == '{') {
            ++p_;
            skip_ws();
            if (p_ < e_ && *p_ == '}') { ++p_; return true; }
            for (;;) {
                skip_ws();
                if (!skip_value(err)) return false;
                skip_ws();
                if (p_ >= e_ || *p_ != ':') { err = "Expected ':'"; return false; }
                ++p_;
                if (!skip_value(err)) return false;
                skip_ws();
                if (p_ < e_ && *p_ == ',') { ++p_; continue; }
                if (p_ < e_ && *p_ == '}') { ++p_; return true; }
                err = "Expected ',' or '}'";
                return false;
            }
        }
        if (c == '[') {
            ++p_;
            skip_ws();
            if (p_ < e_ && *p_ == ']') { ++p_; return true; }
            for (;;) {
                if (!skip_value(err)) return false;
                skip_ws();
                if (p_ < e_ && *p_ == ',') { ++p_; continue; }
                if (p_ < e_ && *p_ == ']') { ++p_; return true; }
                err = "Expected ',' or ']'";
                return false;
            }
        }
        if (c == 't' && e_ - p_ >= 4 && std::memcmp(p_, "true", 4) == 0) { p_ += 4; return true; }
        if (c == 'f' && e_ - p_ >= 5 && std::memcmp(p_, "false", 5) == 0) { p_ += 5; return true; }
        if (c == 'n' && e_ - p_ >= 4 && std::memcmp(p_, "null", 4) == 0) { p_ += 4; return true; }
        if (c == '-' || (c >= '0' && c <= '9')) {
            if (*p_ == '-') ++p_;
            while (p_ < e_ && ((*p_ >= '0' && *p_ <= '9') || *p_ == '.' ||
                               *p_ == 'e' || *p_ == 'E' || *p_ == '+' || *p_ == '-')) {
                ++p_;
            }
            return true;
        }
        err = "Invalid JSON token";
        return false;
    }

    bool parse_config_obj(ParsedConfig& cfg, std::string& err) {
        if (p_ >= e_ || *p_ != '{') return skip_value(err);
        ++p_;
        skip_ws();
        if (p_ < e_ && *p_ == '}') { ++p_; return true; }
        std::string key;
        for (;;) {
            skip_ws();
            if (!read_string(key, err)) return false;
            skip_ws();
            if (p_ >= e_ || *p_ != ':') { err = "Expected ':' in config"; return false; }
            ++p_;
            skip_ws();
            if (key == "default_vocab_size") {
                int64_t v = 0;
                if (!read_int(v, err)) return false;
                if (v > 0) cfg.default_vocab_size = static_cast<uint32_t>(v);
            } else if (key == "num_vocab_tokens") {
                int64_t v = 0;
                if (!read_int(v, err)) return false;
                if (v > 0) cfg.num_vocab_tokens = static_cast<uint32_t>(v);
            } else if (key == "default_num_special_tokens" || key == "num_special_tokens") {
                int64_t v = 0;
                if (!read_int(v, err)) return false;
                if (v >= 0) {
                    cfg.default_num_special_tokens = static_cast<uint32_t>(v);
                    cfg.has_num_special = true;
                }
            } else if (key == "pattern") {
                if (p_ < e_ && *p_ == '"') {
                    if (!read_string(cfg.pattern, err)) return false;
                } else if (!skip_value(err)) {
                    return false;
                }
            } else if (key == "version") {
                if (p_ < e_ && *p_ == '"') {
                    if (!read_string(cfg.version, err)) return false;
                } else if (!skip_value(err)) {
                    return false;
                }
            } else {
                if (!skip_value(err)) return false;
            }
            skip_ws();
            if (p_ < e_ && *p_ == ',') { ++p_; continue; }
            if (p_ < e_ && *p_ == '}') { ++p_; break; }
            err = "Expected ',' or '}' in config";
            return false;
        }
        return true;
    }

    bool parse_special_array(std::vector<ParsedSpecialEntry>& out, std::string& err) {
        if (p_ >= e_ || *p_ != '[') { err = "Expected '[' for special_tokens"; return false; }
        ++p_;
        skip_ws();
        if (p_ < e_ && *p_ == ']') { ++p_; return true; }
        std::string key;
        std::string tmp;
        for (;;) {
            skip_ws();
            if (p_ >= e_ || *p_ != '{') { err = "Expected object in special_tokens"; return false; }
            ++p_;
            skip_ws();
            ParsedSpecialEntry entry{};
            if (p_ < e_ && *p_ != '}') {
                for (;;) {
                    skip_ws();
                    if (!read_string(key, err)) return false;
                    skip_ws();
                    if (p_ >= e_ || *p_ != ':') { err = "Expected ':' in special_tokens"; return false; }
                    ++p_;
                    skip_ws();
                    if (key == "rank") {
                        if (!read_int(entry.rank, err)) return false;
                    } else if (key == "id") {
                        if (!read_int(entry.explicit_id, err)) return false;
                    } else if (key == "token_str") {
                        if (p_ < e_ && *p_ == '"') {
                            if (!read_string(entry.token_str, err)) return false;
                        } else if (!skip_value(err)) {
                            return false;
                        }
                    } else if (key == "token_bytes") {
                        if (p_ < e_ && *p_ == '"') {
                            if (!read_string(tmp, err)) return false;
                            if (entry.token_str.empty()) {
                                (void)decode_base64(tmp, entry.token_str);
                            }
                        } else if (!skip_value(err)) {
                            return false;
                        }
                    } else {
                        if (!skip_value(err)) return false;
                    }
                    skip_ws();
                    if (p_ < e_ && *p_ == ',') { ++p_; continue; }
                    if (p_ < e_ && *p_ == '}') { ++p_; break; }
                    err = "Expected ',' or '}' in special_tokens entry";
                    return false;
                }
            } else if (p_ < e_) {
                ++p_;
            }
            out.push_back(std::move(entry));
            skip_ws();
            if (p_ < e_ && *p_ == ',') { ++p_; continue; }
            if (p_ < e_ && *p_ == ']') { ++p_; break; }
            err = "Expected ',' or ']' in special_tokens";
            return false;
        }
        return true;
    }

    bool parse_vocab_array(std::vector<ParsedVocabEntry>& out, std::string& err) {
        if (p_ >= e_ || *p_ != '[') { err = "Expected '[' for vocab"; return false; }
        ++p_;
        skip_ws();
        if (p_ < e_ && *p_ == ']') { ++p_; return true; }
        std::string key;
        std::string b64_tmp;
        std::string str_tmp;
        for (;;) {
            skip_ws();
            if (p_ >= e_ || *p_ != '{') { err = "Expected object in vocab"; return false; }
            ++p_;
            skip_ws();
            ParsedVocabEntry entry{};
            bool has_b64 = false;
            bool has_str = false;
            b64_tmp.clear();
            str_tmp.clear();

            if (p_ < e_ && *p_ != '}') {
                for (;;) {
                    skip_ws();
                    if (!read_string(key, err)) return false;
                    skip_ws();
                    if (p_ >= e_ || *p_ != ':') { err = "Expected ':' in vocab entry"; return false; }
                    ++p_;
                    skip_ws();
                    if (key == "rank") {
                        if (!read_int(entry.rank, err)) return false;
                    } else if (key == "id") {
                        if (!read_int(entry.explicit_id, err)) return false;
                    } else if (key == "token_bytes") {
                        if (p_ < e_ && *p_ == '"') {
                            if (!read_string(b64_tmp, err)) return false;
                            has_b64 = true;
                        } else if (!skip_value(err)) {
                            return false;
                        }
                    } else if (key == "token_str") {
                        if (p_ < e_ && *p_ == '"') {
                            if (!read_string(str_tmp, err)) return false;
                            has_str = true;
                        } else if (!skip_value(err)) {
                            return false;
                        }
                    } else {
                        if (!skip_value(err)) return false;
                    }
                    skip_ws();
                    if (p_ < e_ && *p_ == ',') { ++p_; continue; }
                    if (p_ < e_ && *p_ == '}') { ++p_; break; }
                    err = "Expected ',' or '}' in vocab entry";
                    return false;
                }
            } else if (p_ < e_) {
                ++p_;
            }

            if (has_b64) {
                if (decode_base64(b64_tmp, entry.raw_bytes)) {
                    entry.has_bytes = true;
                }
