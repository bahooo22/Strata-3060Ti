// pack: nemochonk_tekken_unicode.cuh - part 02 of the nemochonk_tekken split. UTF-8 decode, unicode classify (ws/letter) tables
            }
            if (!entry.has_bytes && has_str) {
                entry.raw_bytes = std::move(str_tmp);
                entry.has_bytes = true;
            }
            out.push_back(std::move(entry));

            skip_ws();
            if (p_ < e_ && *p_ == ',') { ++p_; continue; }
            if (p_ < e_ && *p_ == ']') { ++p_; break; }
            err = "Expected ',' or ']' in vocab";
            return false;
        }
        return true;
    }
};

// -----------------------------------------------------------------------------
// Unicode Pre-Tokenizer Classifier (Tekken Regex Equivalent)
// -----------------------------------------------------------------------------
enum class CpCat : uint8_t {
    Newline,
    Space,
    Number,
    LetterUpper,
    LetterLower,
    LetterOther,
    Other
};

struct DecodedCp {
    uint32_t cp   = 0u;
    uint32_t len  = 1u;
    CpCat    cat  = CpCat::Other;
};

inline bool is_unicode_ws(uint32_t cp) noexcept {
    if (cp == ' ' || cp == '\t' || cp == '\v' || cp == '\f' || cp == '\n' || cp == '\r') {
        return true;
    }
    if (cp == 0x00A0u || cp == 0x1680u || (cp >= 0x2000u && cp <= 0x200Au) ||
        cp == 0x2028u || cp == 0x2029u || cp == 0x202Fu || cp == 0x205Fu || cp == 0x3000u) {
        return true;
    }
    return false;
}

inline CpCat classify_cp(uint32_t cp) noexcept {
    if (cp == '\r' || cp == '\n') return CpCat::Newline;
    if (is_unicode_ws(cp)) return CpCat::Space;
    if ((cp >= '0' && cp <= '9') ||
        (cp >= 0x0660u && cp <= 0x0669u) ||
        (cp >= 0x06F0u && cp <= 0x06F9u) ||
        (cp >= 0xFF10u && cp <= 0xFF19u)) {
        return CpCat::Number;
    }
    if (cp >= 'A' && cp <= 'Z') return CpCat::LetterUpper;
    if (cp >= 'a' && cp <= 'z') return CpCat::LetterLower;
    if (cp >= 0x00C0u && cp <= 0x00D6u) return CpCat::LetterUpper;
    if (cp >= 0x00D8u && cp <= 0x00DEu) return CpCat::LetterUpper;
    if (cp >= 0x00DFu && cp <= 0x00F6u) return CpCat::LetterLower;
    if (cp >= 0x00F8u && cp <= 0x00FFu) return CpCat::LetterLower;
    if (cp >= 0x0100u && cp <= 0x024Fu) {
        return ((cp & 1u) == 0u) ? CpCat::LetterUpper : CpCat::LetterLower;
    }
    if (cp >= 0x0400u && cp <= 0x042Fu) return CpCat::LetterUpper;
    if (cp >= 0x0430u && cp <= 0x045Fu) return CpCat::LetterLower;
    if ((cp >= 0x0370u && cp <= 0x1FFFu) ||
        (cp >= 0x2C00u && cp <= 0x2DFFu) ||
        (cp >= 0x3040u && cp <= 0xD7AFu) ||
        (cp >= 0xF900u && cp <= 0xFAFFu) ||
        (cp >= 0xFF21u && cp <= 0xFF3Au) ||
        (cp >= 0xFF41u && cp <= 0xFF5Au) ||
        (cp >= 0xFF66u && cp <= 0xFFDCu) ||
        (cp >= 0x20000u && cp <= 0x2EBFFu)) {
        if (cp >= 0xFF21u && cp <= 0xFF3Au) return CpCat::LetterUpper;
        if (cp >= 0xFF41u && cp <= 0xFF5Au) return CpCat::LetterLower;
        return CpCat::LetterOther;
    }
    return CpCat::Other;
}

inline DecodedCp decode_utf8_at(std::string_view s, size_t pos) noexcept {
    const uint8_t b0 = static_cast<uint8_t>(s[pos]);
    if (b0 < 0x80u) {
        return DecodedCp{b0, 1u, classify_cp(b0)};
    }
    auto is_cont = [&](size_t idx) -> bool {
        return idx < s.size() && (static_cast<uint8_t>(s[idx]) & 0xC0u) == 0x80u;
    };
    if ((b0 & 0xE0u) == 0xC0u && b0 >= 0xC2u && is_cont(pos + 1u)) {
        const uint32_t cp = (static_cast<uint32_t>(b0 & 0x1Fu) << 6) |
                            static_cast<uint32_t>(static_cast<uint8_t>(s[pos + 1u]) & 0x3Fu);
        return DecodedCp{cp, 2u, classify_cp(cp)};
    }
    if ((b0 & 0xF0u) == 0xE0u && is_cont(pos + 1u) && is_cont(pos + 2u)) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1u]);
        if (!((b0 == 0xE0u && b1 < 0xA0u) || (b0 == 0xEDu && b1 > 0x9Fu))) {
            const uint32_t cp = (static_cast<uint32_t>(b0 & 0x0Fu) << 12) |
                                (static_cast<uint32_t>(b1 & 0x3Fu) << 6) |
                                static_cast<uint32_t>(static_cast<uint8_t>(s[pos + 2u]) & 0x3Fu);
            return DecodedCp{cp, 3u, classify_cp(cp)};
        }
    }
    if ((b0 & 0xF8u) == 0xF0u && b0 <= 0xF4u && is_cont(pos + 1u) &&
        is_cont(pos + 2u) && is_cont(pos + 3u)) {
        const uint8_t b1 = static_cast<uint8_t>(s[pos + 1u]);
        if (!((b0 == 0xF0u && b1 < 0x90u) || (b0 == 0xF4u && b1 > 0x8Fu))) {
            const uint32_t cp = (static_cast<uint32_t>(b0 & 0x07u) << 18) |
                                (static_cast<uint32_t>(b1 & 0x3Fu) << 12) |
                                (static_cast<uint32_t>(static_cast<uint8_t>(s[pos + 2u]) & 0x3Fu) << 6) |
                                static_cast<uint32_t>(static_cast<uint8_t>(s[pos + 3u]) & 0x3Fu);
            return DecodedCp{cp, 4u, classify_cp(cp)};
        }
    }
    return DecodedCp{b0, 1u, CpCat::Other};
}

inline bool is_letter(CpCat c) noexcept {
    return c == CpCat::LetterUpper || c == CpCat::LetterLower || c == CpCat::LetterOther;
}
inline bool is_upper_or_other_letter(CpCat c) noexcept {
    return c == CpCat::LetterUpper || c == CpCat::LetterOther;
}
inline bool is_lower_or_other_letter(CpCat c) noexcept {
    return c == CpCat::LetterLower || c == CpCat::LetterOther;
}
inline bool is_ws_cat(CpCat c) noexcept {
    return c == CpCat::Space || c == CpCat::Newline;
}

// Advances one Tekken pre-tokenizer slice starting at `pos` inside `text`
size_t next_tekken_pretoken_end(
    std::string_view text,
    size_t           pos,
    uint32_t         digit_max_len
) noexcept {
    const size_t n = text.size();
    if (pos >= n) return n;

    const DecodedCp c0 = decode_utf8_at(text, pos);

    // Branches 1 & 2: [^\r\n\p{L}\p{N}]? (letter run)
    auto match_letter_branch = [&](size_t start) -> size_t {
        size_t p = start;
        // Branch 1: [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
        size_t p1 = start;
        bool seen_lower = false;
        while (p1 < n) {
            const DecodedCp dc = decode_utf8_at(text, p1);
            if (!is_letter(dc.cat)) break;
            if (is_lower_or_other_letter(dc.cat)) {
                seen_lower = true;
            } else if (seen_lower) {
                break; // Upper after lower ends Branch 1
            }
            p1 += dc.len;
        }
        if (seen_lower && p1 > start) return p1;

        // Branch 2: [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
        size_t p2 = start;
        bool seen_upper = false;
        bool in_lower2  = false;
        while (p2 < n) {
            const DecodedCp dc = decode_utf8_at(text, p2);
            if (!is_letter(dc.cat)) break;
            if (is_upper_or_other_letter(dc.cat) && !in_lower2) {
                seen_upper = true;
            } else if (is_lower_or_other_letter(dc.cat)) {
                if (!seen_upper) break;
                in_lower2 = true;
            } else {
                break;
            }
            p2 += dc.len;
        }
        if (seen_upper && p2 > start) return p2;
        return p;
    };

    if (is_letter(c0.cat)) {
        const size_t end = match_letter_branch(pos);
        if (end > pos) return end;
    } else if (c0.cat != CpCat::Newline && c0.cat != CpCat::Number) {
        const size_t after_prefix = pos + c0.len;
        if (after_prefix < n) {
            const DecodedCp c1 = decode_utf8_at(text, after_prefix);
            if (is_letter(c1.cat)) {
                const size_t end = match_letter_branch(after_prefix);
                if (end > after_prefix) return end;
            }
        }
    }

    // Branch 3: \p{N}{1,digit_max_len}
    if (c0.cat == CpCat::Number) {
        size_t p = pos;
        uint32_t cnt = 0u;
        while (p < n && cnt < digit_max_len) {
            const DecodedCp dc = decode_utf8_at(text, p);
            if (dc.cat != CpCat::Number) break;
            p += dc.len;
            ++cnt;
        }
        if (p > pos) return p;
    }

    // Branch 4: ' '? [^\s\p{L}\p{N}]+ [\r\n/]*
    {
        size_t p = pos;
        if (c0.cp == ' ') {
            p += c0.len;
        }
        if (p < n) {
            const DecodedCp dc = decode_utf8_at(text, p);
            if (!is_ws_cat(dc.cat) && !is_letter(dc.cat) && dc.cat != CpCat::Number) {
                while (p < n) {
                    const DecodedCp d2 = decode_utf8_at(text, p);
                    if (is_ws_cat(d2.cat) || is_letter(d2.cat) || d2.cat == CpCat::Number) break;
                    p += d2.len;
                }
                while (p < n && (text[p] == '\r' || text[p] == '\n' || text[p] == '/')) {
                    ++p;
                }
                return p;
            }
        }
    }

    // Branch 5: \s*[\r\n]+
    if (is_ws_cat(c0.cat)) {
        size_t p = pos;
        size_t last_nl_end = 0u;
        while (p < n) {
            const DecodedCp dc = decode_utf8_at(text, p);
            if (!is_ws_cat(dc.cat)) break;
            p += dc.len;
            if (dc.cat == CpCat::Newline) {
                last_nl_end = p;
            }
        }
        if (last_nl_end > pos) return last_nl_end;

        // Branch 6: \s+(?!\S)
        // Consume whitespace stopping one char before a following non-whitespace char
        if (p < n) {
            size_t ws_prev = pos;
            size_t q = pos;
            while (q < p) {
                const DecodedCp dc = decode_utf8_at(text, q);
                if (q + dc.len < p) {
                    ws_prev = q + dc.len;
                }
                q += dc.len;
            }
            if (ws_prev > pos) return ws_prev;
        }
        // Branch 7: \s+
        return p;
    }

    // Guaranteed forward progress
    return pos + c0.len;
}

} // namespace

// -----------------------------------------------------------------------------
// `TekkenTokenizer` Lifecycle & Loaders
// -----------------------------------------------------------------------------
void TekkenTokenizer::clear() noexcept {
    vocab_size_             = 0u;
    num_special_tokens_     = 0u;
    digit_max_len_          = 1u;
    has_full_byte_fallback_ = false;
    version_                = "n4-v6";
    pattern_.clear();
    special_ = TekkenSpecialIds{};
    byte_arena_.clear();
    byte_offsets_.clear();
    ranks_.clear();
    is_special_.clear();
    max_bpe_token_len_ = 0u;
    hash_slots_.clear();
    hash_mask_ = 0u;
    std::fill(std::begin(byte_to_id_), std::end(byte_to_id_), -1);
    special_trie_.clear();
    std::fill(std::begin(special_start_byte_), std::end(special_start_byte_), false);
}

void TekkenTokenizer::init_empty_vocab(uint32_t vocab_size, uint32_t num_special) {
    clear();
    vocab_size_         = vocab_size;
    num_special_tokens_ = std::min(num_special, vocab_size);
    byte_offsets_.assign(static_cast<size_t>(vocab_size_) + 1u, 0u);
    ranks_.assign(vocab_size_, UINT32_MAX);
    is_special_.assign(vocab_size_, 0u);
}

bool TekkenTokenizer::load_from_file(const std::string& path, std::string* err) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        if (err) *err = "Failed to open tokenizer file: " + path;
        return false;
    }
    const std::streamsize sz = ifs.tellg();
    if (sz <= 0) {
        if (err) *err = "Tokenizer file is empty: " + path;
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    std::string buf(static_cast<size_t>(sz), '\0');
    if (!ifs.read(buf.data(), sz)) {
        if (err) *err = "Failed to read tokenizer file: " + path;
        return false;
    }
    return load_from_json_bytes(
        reinterpret_cast<const uint8_t*>(buf.data()), buf.size(), err
    );
}

bool TekkenTokenizer::load_from_json_bytes(const uint8_t* data, size_t len, std::string* err) {
    if (data == nullptr || len == 0u) {
        if (err) *err = "Empty tokenizer input buffer";
        return false;
    }
    if (len >= sizeof(kBinaryMagic) && std::memcmp(data, kBinaryMagic, sizeof(kBinaryMagic)) == 0) {
        return load_from_binary_bytes(data, len, err);
    }
    return load_from_json_str(
        std::string_view(reinterpret_cast<const char*>(data), len), err
    );
}

bool TekkenTokenizer::load_from_json_str(std::string_view json, std::string* err) {
    ParsedConfig                    cfg{};
    std::vector<ParsedSpecialEntry> specials;
    std::vector<ParsedVocabEntry>   vocab;
    std::string                     nested_json;
    bool                            has_nested = false;
    std::string                     local_err;

    TekkenJsonScanner scanner(json.data(), json.size());
    if (!scanner.parse_root(cfg, specials, vocab, nested_json, has_nested, local_err)) {
        if (err) *err = local_err;
        return false;
    }

    if (vocab.empty() && has_nested) {
        return load_from_json_str(nested_json, err);
    }
    if (vocab.empty()) {
        if (err) *err = "No 'vocab' entries found in Tekken JSON";
        return false;
    }

    // Determine num_special_tokens
    uint32_t max_spec_id_plus_1 = 0u;
    for (const auto& sp : specials) {
        const int64_t sid = (sp.explicit_id >= 0) ? sp.explicit_id : sp.rank;
        if (sid >= 0) {
            max_spec_id_plus_1 = std::max(max_spec_id_plus_1, static_cast<uint32_t>(sid + 1));
        }
    }

    uint32_t num_special = 0u;
    if (cfg.has_num_special) {
        num_special = cfg.default_num_special_tokens;
    } else if ((cfg.default_vocab_size >= 2000u || vocab.size() >= 2000u) &&
               max_spec_id_plus_1 <= 1000u) {
        num_special = 1000u;
    } else {
        num_special = max_spec_id_plus_1;
    }

    // Determine vocab_size (supports 131072, 262144, or custom sizes dynamically!)
    uint32_t max_seen_id_plus_1 = num_special;
    for (size_t i = 0u; i < vocab.size(); ++i) {
        const auto& ve = vocab[i];
        const int64_t tid = (ve.explicit_id >= 0)
            ? ve.explicit_id
            : (static_cast<int64_t>(num_special) + ((ve.rank >= 0) ? ve.rank : static_cast<int64_t>(i)));
        if (tid >= 0) {
            max_seen_id_plus_1 = std::max(max_seen_id_plus_1, static_cast<uint32_t>(tid + 1));
        }
    }

    uint32_t target_vocab = 0u;
    if (cfg.default_vocab_size > 0u) {
        target_vocab = cfg.default_vocab_size;
    } else if (cfg.num_vocab_tokens > 0u) {
        target_vocab = num_special + cfg.num_vocab_tokens;
    } else {
        target_vocab = max_seen_id_plus_1;
    }
    if (target_vocab < num_special) {
        if (err) *err = "Invalid Tekken vocab_size < num_special_tokens";
        return false;
    }

    init_empty_vocab(target_vocab, num_special);
    if (!cfg.version.empty()) version_ = cfg.version;
    pattern_ = cfg.pattern;
    digit_max_len_ = (pattern_.find("\\p{N}{1,3}") != std::string::npos) ? 3u : 1u;

    std::vector<std::string> pieces(vocab_size_);
    for (uint32_t s = 0u; s < num_special_tokens_; ++s) {
        is_special_[s] = 1u;
        ranks_[s]      = s;
        pieces[s]      = "<SPECIAL_" + std::to_string(s) + ">";
    }
    for (const auto& sp : specials) {
        const int64_t sid = (sp.explicit_id >= 0) ? sp.explicit_id : sp.rank;
        if (sid >= 0 && static_cast<uint32_t>(sid) < num_special_tokens_) {
            pieces[static_cast<size_t>(sid)] = sp.token_str;
            is_special_[static_cast<size_t>(sid)] = 1u;
            ranks_[static_cast<size_t>(sid)] = static_cast<uint32_t>(sid);
        }
    }

    for (size_t i = 0u; i < vocab.size(); ++i) {
        const auto& ve = vocab[i];
        if (!ve.has_bytes) continue;
        const int64_t rank_val = (ve.rank >= 0) ? ve.rank : static_cast<int64_t>(i);
        const int64_t tid = (ve.explicit_id >= 0)
            ? ve.explicit_id
            : (static_cast<int64_t>(num_special_tokens_) + rank_val);
        if (tid < static_cast<int64_t>(num_special_tokens_) ||
            static_cast<uint64_t>(tid) >= vocab_size_) {
            continue;
        }
        pieces[static_cast<size_t>(tid)] = ve.raw_bytes;
        ranks_[static_cast<size_t>(tid)]  = static_cast<uint32_t>(rank_val);
        is_special_[static_cast<size_t>(tid)] = 0u;
    }

    size_t total_bytes = 0u;
    for (const auto& p : pieces) total_bytes += p.size();
    byte_arena_.reserve(total_bytes);
    for (uint32_t id = 0u; id < vocab_size_; ++id) {
        byte_offsets_[id] = static_cast<uint32_t>(byte_arena_.size());
        byte_arena_.append(pieces[id]);
    }
    byte_offsets_[vocab_size_] = static_cast<uint32_t>(byte_arena_.size());

    finalize_tables();
    if (!has_full_byte_fallback_) {
        if (err) *err = "Tekken vocabulary missing one or more 256 single-byte fallback tokens";
        return false;
    }
    return true;
}

std::vector<uint8_t> TekkenTokenizer::serialize_binary() const {
    std::vector<uint8_t> out;
    if (!ready()) return out;

    const uint32_t ver_len = static_cast<uint32_t>(version_.size());
    const uint32_t pat_len = static_cast<uint32_t>(pattern_.size());
    out.reserve(32u + ver_len + pat_len + vocab_size_ * 8u + byte_arena_.size());

    auto push_u8 = [&](uint8_t v) { out.push_back(v); };
    auto push_u32 = [&](uint32_t v) {
        const uint8_t b[4] = {
            static_cast<uint8_t>(v & 0xFFu),
            static_cast<uint8_t>((v >> 8) & 0xFFu),
            static_cast<uint8_t>((v >> 16) & 0xFFu),
            static_cast<uint8_t>((v >> 24) & 0xFFu),
        };
        out.insert(out.end(), b, b + 4);
    };

    out.insert(out.end(), std::begin(kBinaryMagic), std::end(kBinaryMagic));
    push_u32(vocab_size_);
    push_u32(num_special_tokens_);
    push_u32(digit_max_len_);
    push_u32(ver_len);
    push_u32(pat_len);
    out.insert(out.end(), version_.begin(), version_.end());
    out.insert(out.end(), pattern_.begin(), pattern_.end());

    for (uint32_t i = 0u; i < vocab_size_; ++i) {
        push_u8(is_special_[i]);
        push_u32(ranks_[i]);
        const std::string_view sv = token_bytes(static_cast<int32_t>(i));
        push_u32(static_cast<uint32_t>(sv.size()));
        out.insert(out.end(), sv.begin(), sv.end());
    }
    return out;
}

bool TekkenTokenizer::load_from_binary_bytes(const uint8_t* data, size_t len, std::string* err) {
    if (data == nullptr || len < 28u || std::memcmp(data, kBinaryMagic, sizeof(kBinaryMagic)) != 0) {
        if (err) *err = "Invalid STKN binary tokenizer magic";
        return false;
    }

    size_t pos = sizeof(kBinaryMagic);
    auto read_u8 = [&](uint8_t& v) -> bool {
        if (pos + 1u > len) return false;
        v = data[pos++];
        return true;
    };
    auto read_u32 = [&](uint32_t& v) -> bool {
        if (pos + 4u > len) return false;
        v = static_cast<uint32_t>(data[pos]) |
            (static_cast<uint32_t>(data[pos + 1u]) << 8) |
            (static_cast<uint32_t>(data[pos + 2u]) << 16) |
            (static_cast<uint32_t>(data[pos + 3u]) << 24);
        pos += 4u;
        return true;
    };

    uint32_t v_sz = 0u, n_spec = 0u, d_max = 1u, ver_len = 0u, pat_len = 0u;
    if (!read_u32(v_sz) || !read_u32(n_spec) || !read_u32(d_max) ||
        !read_u32(ver_len) || !read_u32(pat_len)) {
        if (err) *err = "Truncated STKN header";
        return false;
    }
    if (v_sz == 0u || pos + ver_len + pat_len > len) {
        if (err) *err = "Corrupt STKN header lengths";
        return false;
    }

    init_empty_vocab(v_sz, n_spec);
    digit_max_len_ = (d_max >= 1u && d_max <= 3u) ? d_max : 1u;
    version_.assign(reinterpret_cast<const char*>(data + pos), ver_len);
    pos += ver_len;
    pattern_.assign(reinterpret_cast<const char*>(data + pos), pat_len);
    pos += pat_len;

    byte_arena_.reserve(len - pos);
    for (uint32_t i = 0u; i < v_sz; ++i) {
        uint8_t sp = 0u;
        uint32_t rk = 0u, blen = 0u;
        if (!read_u8(sp) || !read_u32(rk) || !read_u32(blen) || pos + blen > len) {
            if (err) *err = "Truncated STKN token entry";
            clear();
            return false;
        }
        is_special_[i]   = sp;
        ranks_[i]        = rk;
        byte_offsets_[i] = static_cast<uint32_t>(byte_arena_.size());
        byte_arena_.append(reinterpret_cast<const char*>(data + pos), blen);
        pos += blen;
    }
    byte_offsets_[v_sz] = static_cast<uint32_t>(byte_arena_.size());

    finalize_tables();
    if (!has_full_byte_fallback_) {
        if (err) *err = "STKN binary missing 256 byte fallback";
        return false;
    }
    return true;
}

TekkenTokenizer TekkenTokenizer::make_synthetic_tekken(uint32_t vocab_size) {
    const uint32_t min_vocab = 280u;
    const uint32_t eff_vocab = std::max(vocab_size, min_vocab);
    const uint32_t n_special = (eff_vocab >= 1280u) ? 1000u : 24u;

    TekkenTokenizer tok;
    tok.init_empty_vocab(eff_vocab, n_special);
    tok.version_       = "synthetic-n4-v6";
    tok.digit_max_len_ = 1u;

    std::vector<std::string> pieces(eff_vocab);
    for (uint32_t i = 0u; i < n_special; ++i) {
        tok.is_special_[i] = 1u;
        tok.ranks_[i]      = i;
        pieces[i]          = "<SPECIAL_" + std::to_string(i) + ">";
    }

    // Canonical special tokens matching specification
