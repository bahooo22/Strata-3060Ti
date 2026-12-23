// pack: nemochonk_tekken_bpe.cuh - part 03 of the nemochonk_tekken split. TekkenTokenizer tables/special ids/trie/BPE encode
    auto set_sp = [&](uint32_t id, const char* str) {
        if (id < n_special) pieces[id] = str;
    };
    set_sp(0u,  "<unk>");
    set_sp(1u,  "<s>");
    set_sp(2u,  "</s>");
    set_sp(3u,  "[INST]");
    set_sp(4u,  "[/INST]");
    set_sp(5u,  "[AVAILABLE_TOOLS]");
    set_sp(6u,  "[/AVAILABLE_TOOLS]");
    set_sp(7u,  "[TOOL_RESULTS]");
    set_sp(8u,  "[/TOOL_RESULTS]");
    set_sp(9u,  "[TOOL_CALLS]");
    set_sp(10u, "[IMG]");
    set_sp(12u, "[IMG_BREAK]");
    set_sp(13u, "[IMG_END]");
    set_sp(17u, "[SYSTEM_PROMPT]");
    set_sp(18u, "[/SYSTEM_PROMPT]");
    set_sp(20u, "[THINK]");
    set_sp(21u, "[/THINK]");

    // 256 single-byte fallbacks immediately after special tokens
    uint32_t cursor = n_special;
    std::unordered_set<std::string> seen;
    seen.reserve(eff_vocab);
    for (uint32_t b = 0u; b < 256u; ++b) {
        std::string s(1u, static_cast<char>(b));
        pieces[cursor]          = s;
        tok.is_special_[cursor] = 0u;
        tok.ranks_[cursor]      = b;
        seen.insert(std::move(s));
        ++cursor;
    }

    auto try_add_piece = [&](const std::string& p) {
        if (cursor >= eff_vocab || p.size() < 2u) return;
        if (seen.find(p) != seen.end()) return;
        pieces[cursor]          = p;
        tok.is_special_[cursor] = 0u;
        tok.ranks_[cursor]      = cursor - n_special;
        seen.insert(p);
        ++cursor;
    };

    // Build words bottom-up pairwise so every multi-byte merge has valid BPE parents
    auto add_word_merges = [&](std::string_view word) {
        if (word.size() < 2u || cursor >= eff_vocab) return;
        std::vector<std::string> cur;
        cur.reserve(word.size());
        for (char c : word) cur.emplace_back(1u, c);
        while (cur.size() > 1u && cursor < eff_vocab) {
            std::vector<std::string> next;
            for (size_t i = 0u; i < cur.size();) {
                if (i + 1u < cur.size()) {
                    std::string merged = cur[i] + cur[i + 1u];
                    try_add_piece(merged);
                    next.push_back(std::move(merged));
                    i += 2u;
                } else {
                    next.push_back(std::move(cur[i]));
                    ++i;
                }
            }
            cur = std::move(next);
        }
        try_add_piece(std::string(word));
    };

    static constexpr const char* kCommonTokens[] = {
        "  ", "   ", "    ", "\r\n", "\n\n", ": ", ", ", "{\"", "\":", "\": ",
        "\": \"", "\", \"", "\"}", "}, ", "[]", "{}", "()", "():", "::", "->",
        "==", "!=", ">=", "<=", "&&", "||", "//", "/*", "*/",
        "true", "false", "null", "name", "arguments", "type", "string",
        "number", "integer", "boolean", "array", "object", "enum", "properties",
        "required", "description", "parameters", "function", "location", "city",
        "unit", "celsius", "fahrenheit", "query", "result", "status", "error",
        "message", "content", "tool", "call", "weather", "temperature", "count",
        "def ", "return ", "import ", "class ", "struct ", "const ", "int ",
        "void ", "auto ", "for ", "if ", "else ", "while ", "nullptr", "std",
        "the", " the", "and", " and", "for", " for", "with", " with", "that",
        " that", "this", " this", "from", " from", "hello", "world", "Hello",
        "World", "json", "code", "test", "San", " Francisco", "Tokyo", "Paris",
        "units", "limit", "active", "tags", "items", "value", "score", "index",
        "in", "er", "re", "on", "an", "en", "at", "es", "or", "ti", "is", "it",
        "ing", "tion", "ment", "ness", "able", "ight", "ough"
    };

    for (const char* w : kCommonTokens) {
        if (cursor >= eff_vocab) break;
        add_word_merges(w);
    }

    // Fill remaining capacity up to arbitrary `vocab_size` (e.g., 131072, 262144)
    // with valid deterministic 2-byte and 3-byte ASCII/UTF-8 combinations
    for (uint32_t a = 32u; a < 127u && cursor < eff_vocab; ++a) {
        for (uint32_t b = 32u; b < 127u && cursor < eff_vocab; ++b) {
            std::string p;
            p.push_back(static_cast<char>(a));
            p.push_back(static_cast<char>(b));
            try_add_piece(p);
        }
    }
    for (uint32_t a = 97u; a <= 122u && cursor < eff_vocab; ++a) {
        for (uint32_t b = 97u; b <= 122u && cursor < eff_vocab; ++b) {
            for (uint32_t c = 97u; c <= 122u && cursor < eff_vocab; ++c) {
                std::string p;
                p.push_back(static_cast<char>(a));
                p.push_back(static_cast<char>(b));
                p.push_back(static_cast<char>(c));
                try_add_piece(p);
            }
        }
    }
    uint32_t pad_idx = 0u;
    while (cursor < eff_vocab) {
        std::string p = "\xF0\x9F";
        p.push_back(static_cast<char>(0x80u + (pad_idx & 0x3Fu)));
        p.push_back(static_cast<char>(0x80u + ((pad_idx >> 6) & 0x3Fu)));
        p.push_back(static_cast<char>('0' + ((pad_idx >> 12) % 10u)));
        p.push_back(static_cast<char>('A' + ((pad_idx >> 16) % 26u)));
        if (seen.find(p) == seen.end()) {
            pieces[cursor]          = p;
            tok.is_special_[cursor] = 0u;
            tok.ranks_[cursor]      = cursor - n_special;
            seen.insert(std::move(p));
            ++cursor;
        }
        ++pad_idx;
    }

    size_t total_bytes = 0u;
    for (const auto& p : pieces) total_bytes += p.size();
    tok.byte_arena_.reserve(total_bytes);
    for (uint32_t i = 0u; i < eff_vocab; ++i) {
        tok.byte_offsets_[i] = static_cast<uint32_t>(tok.byte_arena_.size());
        tok.byte_arena_.append(pieces[i]);
    }
    tok.byte_offsets_[eff_vocab] = static_cast<uint32_t>(tok.byte_arena_.size());

    tok.finalize_tables();
    return tok;
}

void TekkenTokenizer::finalize_tables() {
    std::fill(std::begin(byte_to_id_), std::end(byte_to_id_), -1);
    max_bpe_token_len_ = 0u;

    uint32_t non_special_count = 0u;
    for (uint32_t id = 0u; id < vocab_size_; ++id) {
        if (is_special_[id] == 0u) {
            const std::string_view sv = token_bytes(static_cast<int32_t>(id));
            if (!sv.empty()) {
                ++non_special_count;
                max_bpe_token_len_ = std::max(max_bpe_token_len_, static_cast<uint32_t>(sv.size()));
            }
        }
    }

    uint32_t cap = 64u;
    while (cap < non_special_count * 2u + 16u) {
        cap <<= 1u;
    }
    hash_slots_.assign(cap, -1);
    hash_mask_ = cap - 1u;

    for (uint32_t id = 0u; id < vocab_size_; ++id) {
        if (is_special_[id] != 0u) continue;
        const std::string_view sv = token_bytes(static_cast<int32_t>(id));
        if (sv.empty()) continue;

        if (sv.size() == 1u) {
            const uint8_t b = static_cast<uint8_t>(sv[0]);
            if (byte_to_id_[b] < 0 ||
                ranks_[id] < ranks_[static_cast<size_t>(byte_to_id_[b])]) {
                byte_to_id_[b] = static_cast<int32_t>(id);
            }
        }

        uint32_t slot = static_cast<uint32_t>(fnv1a_bytes(sv)) & hash_mask_;
        for (;;) {
            const int32_t cur = hash_slots_[slot];
            if (cur < 0) {
                hash_slots_[slot] = static_cast<int32_t>(id);
                break;
            }
            if (token_bytes(cur) == sv) {
                if (ranks_[id] < ranks_[static_cast<size_t>(cur)]) {
                    hash_slots_[slot] = static_cast<int32_t>(id);
                }
                break;
            }
            slot = (slot + 1u) & hash_mask_;
        }
    }

    has_full_byte_fallback_ = true;
    for (int b = 0; b < 256; ++b) {
        if (byte_to_id_[b] < 0) {
            has_full_byte_fallback_ = false;
            break;
        }
    }

    resolve_special_ids_from_vocab();
    build_special_trie();
}

void TekkenTokenizer::resolve_special_ids_from_vocab() {
    auto find_sp = [&](std::string_view name, int32_t fallback) -> int32_t {
        for (uint32_t i = 0u; i < num_special_tokens_ && i < vocab_size_; ++i) {
            if (token_bytes(static_cast<int32_t>(i)) == name) {
                return static_cast<int32_t>(i);
            }
        }
        return fallback;
    };
    special_.unk                = find_sp("<unk>", 0);
    special_.bos                = find_sp("<s>", 1);
    special_.eos                = find_sp("</s>", 2);
    special_.inst_open          = find_sp("[INST]", 3);
    special_.inst_close         = find_sp("[/INST]", 4);
    special_.avail_tools_open   = find_sp("[AVAILABLE_TOOLS]", 5);
    special_.avail_tools_close  = find_sp("[/AVAILABLE_TOOLS]", 6);
    special_.tool_results_open  = find_sp("[TOOL_RESULTS]", 7);
    special_.tool_results_close = find_sp("[/TOOL_RESULTS]", 8);
    special_.tool_calls         = find_sp("[TOOL_CALLS]", 9);
    special_.img                = find_sp("[IMG]", 10);
    special_.img_break          = find_sp("[IMG_BREAK]", 12);
    special_.img_end            = find_sp("[IMG_END]", 13);
    special_.sys_open           = find_sp("[SYSTEM_PROMPT]", 17);
    special_.sys_close          = find_sp("[/SYSTEM_PROMPT]", 18);
    special_.think_open         = find_sp("[THINK]", find_sp("<think>", 20));
    special_.think_close        = find_sp("[/THINK]", find_sp("</think>", 21));
}

void TekkenTokenizer::build_special_trie() {
    special_trie_.clear();
    special_trie_.emplace_back();
    std::fill(std::begin(special_start_byte_), std::end(special_start_byte_), false);

    for (uint32_t id = 0u; id < vocab_size_; ++id) {
        if (is_special_[id] == 0u) continue;
        const std::string_view sv = token_bytes(static_cast<int32_t>(id));
        if (sv.empty()) continue;
        // Skip generic placeholder slots like <SPECIAL_123> unless explicitly named
        if (sv.rfind("<SPECIAL_", 0u) == 0u && sv.back() == '>') continue;

        special_start_byte_[static_cast<uint8_t>(sv[0])] = true;
        int32_t node = 0;
        for (unsigned char c : sv) {
            int32_t nx = special_trie_[static_cast<size_t>(node)].children[c];
            if (nx < 0) {
                nx = static_cast<int32_t>(special_trie_.size());
                special_trie_[static_cast<size_t>(node)].children[c] = nx;
                special_trie_.emplace_back();
            }
            node = nx;
        }
        special_trie_[static_cast<size_t>(node)].token_id = static_cast<int32_t>(id);
    }
}

int32_t TekkenTokenizer::find_token(std::string_view raw_bytes) const noexcept {
    if (hash_slots_.empty() || raw_bytes.empty()) return -1;
    uint32_t slot = static_cast<uint32_t>(fnv1a_bytes(raw_bytes)) & hash_mask_;
    for (;;) {
        const int32_t id = hash_slots_[slot];
        if (id < 0) return -1;
        if (token_bytes(id) == raw_bytes) return id;
        slot = (slot + 1u) & hash_mask_;
    }
}

int32_t TekkenTokenizer::find_special_token(std::string_view special_str) const noexcept {
    for (uint32_t i = 0u; i < num_special_tokens_ && i < vocab_size_; ++i) {
        if (is_special_[i] != 0u && token_bytes(static_cast<int32_t>(i)) == special_str) {
            return static_cast<int32_t>(i);
        }
    }
    return -1;
}

void TekkenTokenizer::bpe_encode_slice(std::string_view slice, std::vector<int32_t>& out) const {
    const size_t n = slice.size();
    if (n == 0u) return;
    if (n == 1u) {
        out.push_back(byte_to_id_[static_cast<uint8_t>(slice[0])]);
        return;
    }
    if (n <= max_bpe_token_len_) {
        const int32_t direct = find_token(slice);
        if (direct >= 0) {
            out.push_back(direct);
            return;
        }
    }

    // Doubly-linked byte-span list + min-heap O(N log N) BPE merge
    struct BpeNode {
        int32_t  tok_id     = -1;
        uint32_t span_start = 0u;
        uint32_t span_end   = 0u;
        int32_t  prev       = -1;
        int32_t  next       = -1;
        uint32_t version    = 0u;
        bool     alive      = true;
    };

    struct MergeCand {
        uint32_t rank       = UINT32_MAX;
        uint32_t span_start = 0u;
        int32_t  left_idx   = -1;
        int32_t  merged_id  = -1;
        uint32_t left_ver   = 0u;
        uint32_t right_ver  = 0u;

        bool operator>(const MergeCand& o) const noexcept {
            if (rank != o.rank) return rank > o.rank;
            return span_start > o.span_start;
        }
    };

    std::vector<BpeNode> nodes(n);
    for (size_t i = 0u; i < n; ++i) {
        nodes[i].tok_id     = byte_to_id_[static_cast<uint8_t>(slice[i])];
        nodes[i].span_start = static_cast<uint32_t>(i);
        nodes[i].span_end   = static_cast<uint32_t>(i + 1u);
        nodes[i].prev       = (i > 0u) ? static_cast<int32_t>(i - 1u) : -1;
        nodes[i].next       = (i + 1u < n) ? static_cast<int32_t>(i + 1u) : -1;
    }

    std::priority_queue<MergeCand, std::vector<MergeCand>, std::greater<MergeCand>> pq;
    auto push_pair = [&](int32_t left) {
        if (left < 0 || !nodes[static_cast<size_t>(left)].alive) return;
        const int32_t right = nodes[static_cast<size_t>(left)].next;
        if (right < 0 || !nodes[static_cast<size_t>(right)].alive) return;
        const uint32_t s = nodes[static_cast<size_t>(left)].span_start;
        const uint32_t e = nodes[static_cast<size_t>(right)].span_end;
        const int32_t merged = find_token(slice.substr(s, e - s));
        if (merged >= 0) {
            pq.push(MergeCand{
                ranks_[static_cast<size_t>(merged)],
                s,
                left,
                merged,
                nodes[static_cast<size_t>(left)].version,
                nodes[static_cast<size_t>(right)].version
            });
        }
    };

    for (size_t i = 0u; i + 1u < n; ++i) {
        push_pair(static_cast<int32_t>(i));
    }

    while (!pq.empty()) {
        const MergeCand cand = pq.top();
        pq.pop();
        BpeNode& ln = nodes[static_cast<size_t>(cand.left_idx)];
        if (!ln.alive || ln.version != cand.left_ver) continue;
        const int32_t right_idx = ln.next;
        if (right_idx < 0) continue;
        BpeNode& rn = nodes[static_cast<size_t>(right_idx)];
        if (!rn.alive || rn.version != cand.right_ver) continue;

        ln.tok_id   = cand.merged_id;
        ln.span_end = rn.span_end;
        ++ln.version;
        rn.alive = false;
        const int32_t rr = rn.next;
        ln.next = rr;
        if (rr >= 0) {
            nodes[static_cast<size_t>(rr)].prev = cand.left_idx;
        }

        if (ln.prev >= 0) push_pair(ln.prev);
        push_pair(cand.left_idx);
    }

    int32_t cur = 0;
    while (cur >= 0) {
        out.push_back(nodes[static_cast<size_t>(cur)].tok_id);
        cur = nodes[static_cast<size_t>(cur)].next;
    }
}

std::vector<int32_t> TekkenTokenizer::encode(
    std::string_view text,
    bool             add_bos,
    bool             add_eos,
    bool             parse_special
) const {
    std::vector<int32_t> ids;
    if (!ready()) return ids;

    ids.reserve(text.size() / 3u + 4u);
    if (add_bos && special_.bos >= 0 && static_cast<uint32_t>(special_.bos) < vocab_size_) {
        ids.push_back(special_.bos);
    }

    auto encode_normal_chunk = [&](std::string_view chunk) {
        size_t p = 0u;
        while (p < chunk.size()) {
            const size_t end = next_tekken_pretoken_end(chunk, p, digit_max_len_);
            if (end <= p) {
                bpe_encode_slice(chunk.substr(p, 1u), ids);
                ++p;
            } else {
                bpe_encode_slice(chunk.substr(p, end - p), ids);
                p = end;
            }
        }
    };

    if (!parse_special || special_trie_.empty()) {
        encode_normal_chunk(text);
    } else {
        size_t chunk_start = 0u;
        size_t pos         = 0u;
        while (pos < text.size()) {
            const uint8_t b = static_cast<uint8_t>(text[pos]);
            if (special_start_byte_[b]) {
                int32_t node          = 0;
                int32_t best_tok      = -1;
                size_t  best_end_pos  = pos;
                size_t  cur           = pos;
                while (cur < text.size()) {
                    const int32_t nx = special_trie_[static_cast<size_t>(node)]
                                           .children[static_cast<uint8_t>(text[cur])];
                    if (nx < 0) break;
                    node = nx;
                    ++cur;
                    if (special_trie_[static_cast<size_t>(node)].token_id >= 0) {
                        best_tok     = special_trie_[static_cast<size_t>(node)].token_id;
                        best_end_pos = cur;
                    }
                }
                if (best_tok >= 0) {
                    if (pos > chunk_start) {
                        encode_normal_chunk(text.substr(chunk_start, pos - chunk_start));
                    }
                    ids.push_back(best_tok);
                    pos         = best_end_pos;
                    chunk_start = pos;
                    continue;
                }
            }
            ++pos;
        }
        if (chunk_start < text.size()) {
            encode_normal_chunk(text.substr(chunk_start));
        }
    }

    if (add_eos && special_.eos >= 0 && static_cast<uint32_t>(special_.eos) < vocab_size_) {
        ids.push_back(special_.eos);
    }
    return ids;
}

std::string TekkenTokenizer::decode(
    const int32_t* tokens,
    size_t         count,
    bool           skip_special_tokens
) const {
    std::string out;
    if (!ready() || tokens == nullptr || count == 0u) return out;
    out.reserve(count * 4u);
    for (size_t i = 0u; i < count; ++i) {
        const int32_t tid = tokens[i];
        if (tid < 0 || static_cast<uint32_t>(tid) >= vocab_size_) continue;
        if (skip_special_tokens && is_special_[static_cast<size_t>(tid)] != 0u) continue;
        out.append(token_bytes(tid));
    }
    return out;
}

std::vector<std::string> TekkenTokenizer::export_vocab_pieces() const {
    std::vector<std::string> pieces;
    pieces.reserve(vocab_size_);
    for (uint32_t i = 0u; i < vocab_size_; ++i) {
        pieces.emplace_back(token_bytes(static_cast<int32_t>(i)));
    }
    return pieces;
}

// -----------------------------------------------------------------------------
// `Utf8StreamDetokenizer` Implementation
// -----------------------------------------------------------------------------
std::string Utf8StreamDetokenizer::push_bytes(std::string_view bytes) {
    if (bytes.empty() && pending_.empty()) return {};
    pending_.append(bytes);

    std::string out;
    const size_t n = pending_.size();
    size_t i = 0u;

    while (i < n) {
        const uint8_t b0 = static_cast<uint8_t>(pending_[i]);
        if (b0 < 0x80u) {
            out.push_back(static_cast<char>(b0));
            ++i;
            continue;
        }

        size_t need = 0u;
        if (b0 >= 0xC2u && b0 <= 0xDFu) {
            need = 2u;
        } else if (b0 >= 0xE0u && b0 <= 0xEFu) {
            need = 3u;
        } else if (b0 >= 0xF0u && b0 <= 0xF4u) {
            need = 4u;
        } else {
            // Invalid lead or stray continuation byte: emit U+FFFD and resync
            out.append("\xEF\xBF\xBD");
            ++i;
            continue;
        }

        const size_t avail = n - i;
        bool invalid = false;
        const size_t check_len = std::min(need, avail);
        for (size_t k = 1u; k < check_len; ++k) {
            const uint8_t bk = static_cast<uint8_t>(pending_[i + k]);
            if ((bk & 0xC0u) != 0x80u) {
                invalid = true;
                break;
            }
            if (k == 1u) {
                if ((need == 3u && b0 == 0xE0u && bk < 0xA0u) ||
                    (need == 3u && b0 == 0xEDu && bk > 0x9Fu) ||
                    (need == 4u && b0 == 0xF0u && bk < 0x90u) ||
                    (need == 4u && b0 == 0xF4u && bk > 0x8Fu)) {
                    invalid = true;
                    break;
                }
            }
        }

        if (invalid) {
            out.append("\xEF\xBF\xBD");
            ++i;
            continue;
        }
        if (avail < need) {
            // Incomplete multi-byte sequence at tail: hold until next token arrives
            break;
        }

        out.append(pending_, i, need);
        i += need;
    }

    if (i > 0u) {
        pending_.erase(0u, i);
    }
    return out;
}

std::string Utf8StreamDetokenizer::push_token(
    int32_t                token_id,
    const TekkenTokenizer& tok,
    bool                   skip_special_tokens
) {
    if (!tok.ready() || token_id < 0 ||
        static_cast<uint32_t>(token_id) >= tok.vocab_size()) {
        return {};
    }
    if (skip_special_tokens && tok.is_special_token(token_id)) {
        return {};
    }
    if (tok.is_special_token(token_id)) {
        std::string out = flush();
        out.append(tok.token_bytes(token_id));
        return out;
    }
    return push_bytes(tok.token_bytes(token_id));
}

std::string Utf8StreamDetokenizer::flush() {
    if (pending_.empty()) return {};
    std::string out;
    out.append("\xEF\xBF\xBD");
    pending_.clear();
    return out;
}

// -----------------------------------------------------------------------------
// `TekkenChatFormatter` Implementation
