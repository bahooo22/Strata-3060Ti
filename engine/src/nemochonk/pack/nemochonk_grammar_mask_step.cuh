// pack: nemochonk_grammar_mask_step.cuh - part 03 of the nemochonk_grammar_mask split. JSON mask stepping: token/byte steps and allowed bitset
                return (cnd.prop_mask & st.eligible_mask) != 0u;
            };

            if (b == '"') {
                if (!prop_is_eligible(nd.terminal_id)) return false;
                const uint8_t pi = static_cast<uint8_t>(nd.terminal_id);
                top.active_prop = pi;
                if (pi < 32u) top.present_mask |= (1u << pi);
                if (sc.ordered) top.next_prop_idx = static_cast<uint8_t>(pi + 1u);
                st.phase = kPhaseObjExpectColon;
                return true;
            }

            const int32_t nx = nd.find_child(b);
            if (nx >= 0 && node_has_eligible(static_cast<uint16_t>(nx))) {
                st.trie_node = static_cast<uint16_t>(nx);
                return true;
            }
            if (sc.allow_additional && st.trie_node == 0u && can_close_top_object(st)) {
                st.phase     = kPhaseInString;
                st.sub_state = 0u;
                st.utf8_rem  = 0u;
                st.utf8_mode = 0u;
                st.flags    |= kFlagInGenericKey;
                return step_byte_internal(st, b, true);
            }
            return false;
        }
        case kPhaseObjExpectColon: {
            if (is_json_ws(b)) return true;
            if (b != ':') return false;
            const JsonStackFrame& top = st.frames[st.depth - 1u];
            if (top.schema_idx == kSchemaGenericObj || top.schema_idx >= obj_schemas_.size() ||
                (st.flags & kFlagInGenericKey) != 0u) {
                st.active_type = kTypeGenericAny;
                st.active_sub  = kSchemaGenericObj;
            } else {
                const auto& prop = obj_schemas_[top.schema_idx].properties[top.active_prop];
                st.active_type = static_cast<uint8_t>(prop.type);
                if (prop.type == JsonPropType::Enum) {
                    st.active_sub = static_cast<uint8_t>(prop.enum_trie_idx);
                } else if (prop.type == JsonPropType::Array) {
                    st.active_sub = static_cast<uint8_t>(prop.array_item_type);
                } else {
                    st.active_sub = prop.nested_schema_idx;
                }
            }
            st.flags &= static_cast<uint8_t>(~kFlagInGenericKey);
            st.phase  = kPhaseObjExpectValue;
            return true;
        }
        case kPhaseObjExpectValue: {
            if (is_json_ws(b)) return true;
            return enter_value_byte(st, b);
        }
        case kPhaseObjAfterValue: {
            if (is_json_ws(b)) return true;
            if (b == ',') {
                if (!can_add_another_prop(st)) return false;
                st.phase = kPhaseObjExpectKey;
                return true;
            }
            if (b == '}') {
                if (!can_close_top_object(st)) return false;
                --st.depth;
                transition_after_value();
                return true;
            }
            return false;
        }
        case kPhaseArrExpectElemOrEnd:
        case kPhaseArrExpectElem: {
            if (is_json_ws(b)) return true;
            if (b == ']') {
                if (st.phase == kPhaseArrExpectElem) return false; // No trailing comma!
                --st.depth;
                transition_after_value();
                return true;
            }
            const JsonStackFrame& top = st.frames[st.depth - 1u];
            st.active_type = top.active_prop;
            st.active_sub  = top.schema_idx;
            return enter_value_byte(st, b);
        }
        case kPhaseArrAfterElem: {
            if (is_json_ws(b)) return true;
            if (b == ',') {
                st.phase = kPhaseArrExpectElem;
                return true;
            }
            if (b == ']') {
                --st.depth;
                transition_after_value();
                return true;
            }
            return false;
        }
        case kPhaseInString: {
            if (st.utf8_rem > 0u) {
                if ((b & 0xC0u) != 0x80u) return false;
                if ((st.utf8_mode == 1u && b < 0xA0u) ||
                    (st.utf8_mode == 2u && b > 0x9Fu) ||
                    (st.utf8_mode == 3u && b < 0x90u) ||
                    (st.utf8_mode == 4u && b > 0x8Fu)) {
                    return false;
                }
                st.utf8_mode = 0u;
                --st.utf8_rem;
                return true;
            }
            if (b == '"') {
                if ((st.flags & kFlagInGenericKey) != 0u) {
                    st.phase = kPhaseObjExpectColon;
                } else {
                    transition_after_value();
                }
                return true;
            }
            if (b == '\\') {
                st.phase = kPhaseInStringEsc;
                return true;
            }
            if (b < 0x20u) return false;
            if (b < 0x80u) return true;
            if (b >= 0xC2u && b <= 0xDFu) {
                st.utf8_rem  = 1u;
                st.utf8_mode = 0u;
                return true;
            }
            if (b >= 0xE0u && b <= 0xEFu) {
                st.utf8_rem  = 2u;
                st.utf8_mode = (b == 0xE0u) ? 1u : ((b == 0xEDu) ? 2u : 0u);
                return true;
            }
            if (b >= 0xF0u && b <= 0xF4u) {
                st.utf8_rem  = 3u;
                st.utf8_mode = (b == 0xF0u) ? 3u : ((b == 0xF4u) ? 4u : 0u);
                return true;
            }
            return false;
        }
        case kPhaseInStringEsc: {
            if (b == '"' || b == '\\' || b == '/' || b == 'b' || b == 'f' ||
                b == 'n' || b == 'r' || b == 't') {
                st.phase = kPhaseInString;
                return true;
            }
            if (b == 'u') {
                st.phase     = kPhaseInStringHex;
                st.sub_state = 4u;
                return true;
            }
            return false;
        }
        case kPhaseInStringHex: {
            if (!is_hex_digit(b)) return false;
            if (st.sub_state <= 1u) {
                st.phase     = kPhaseInString;
                st.sub_state = 0u;
            } else {
                --st.sub_state;
            }
            return true;
        }
        case kPhaseInEnumString: {
            if (st.active_sub >= enum_tries_.size()) return false;
            const auto& trie = enum_tries_[st.active_sub];
            if (st.trie_node >= trie.size()) return false;
            const auto& nd = trie[st.trie_node];
            if (b == '"') {
                if (nd.terminal_id < 0) return false;
                transition_after_value();
                return true;
            }
            const int32_t nx = nd.find_child(b);
            if (nx < 0) return false;
            st.trie_node = static_cast<uint16_t>(nx);
            return true;
        }
        case kPhaseInNumber: {
            const bool allow_frac = (st.flags & kFlagAllowFracExp) != 0u;
            switch (st.sub_state) {
                case kNumSign:
                    if (b == '0') { st.sub_state = kNumZero; return true; }
                    if (b >= '1' && b <= '9') { st.sub_state = kNumIntDigits; return true; }
                    return false;
                case kNumZero:
                    if (allow_frac && b == '.') { st.sub_state = kNumDot; return true; }
                    if (allow_frac && (b == 'e' || b == 'E')) { st.sub_state = kNumExpStart; return true; }
                    if (b >= '0' && b <= '9') return false; // No leading zeros in JSON
                    return finish_value_and_redispatch(st, b);
                case kNumIntDigits:
                    if (b >= '0' && b <= '9') return true;
                    if (allow_frac && b == '.') { st.sub_state = kNumDot; return true; }
                    if (allow_frac && (b == 'e' || b == 'E')) { st.sub_state = kNumExpStart; return true; }
                    return finish_value_and_redispatch(st, b);
                case kNumDot:
                    if (b >= '0' && b <= '9') { st.sub_state = kNumFracDigits; return true; }
                    return false;
                case kNumFracDigits:
                    if (b >= '0' && b <= '9') return true;
                    if (b == 'e' || b == 'E') { st.sub_state = kNumExpStart; return true; }
                    return finish_value_and_redispatch(st, b);
                case kNumExpStart:
                    if (b == '+' || b == '-') { st.sub_state = kNumExpSign; return true; }
                    if (b >= '0' && b <= '9') { st.sub_state = kNumExpDigits; return true; }
                    return false;
                case kNumExpSign:
                    if (b >= '0' && b <= '9') { st.sub_state = kNumExpDigits; return true; }
                    return false;
                case kNumExpDigits:
                    if (b >= '0' && b <= '9') return true;
                    return finish_value_and_redispatch(st, b);
                default:
                    return false;
            }
        }
        case kPhaseInLiteral: {
            static constexpr const char* kLits[3] = {"true", "false", "null"};
            static constexpr uint8_t     kLens[3] = {4u, 5u, 4u};
            const uint8_t kind = (st.sub_state >> 4) & 0x03u;
            const uint8_t pos  = st.sub_state & 0x0Fu;
            if (kind > 2u || pos >= kLens[kind]) return false;
            if (b != static_cast<uint8_t>(kLits[kind][pos])) return false;
            if (pos + 1u >= kLens[kind]) {
                transition_after_value();
            } else {
                st.sub_state = static_cast<uint8_t>((kind << 4) | (pos + 1u));
            }
            return true;
        }
        default:
            return false;
    }
}

bool JsonSchemaGrammarMask::step_byte(JsonGrammarState& state, uint8_t b) const noexcept {
    if (!step_byte_internal(state, b, false)) {
        state.phase = kPhaseFailed;
        return false;
    }
    return true;
}

bool JsonSchemaGrammarMask::step_bytes(JsonGrammarState& state, std::string_view bytes) const noexcept {
    if (bytes.empty()) return !state.is_failed();
    for (size_t i = 0u; i < bytes.size(); ++i) {
        if (!step_byte_internal(state, static_cast<uint8_t>(bytes[i]), i > 0u)) {
            state.phase = kPhaseFailed;
            return false;
        }
    }
    return true;
}

bool JsonSchemaGrammarMask::step_token_internal(
    JsonGrammarState& state,
    int32_t           token_id
) const noexcept {
    if (!ready() || token_id < 0 || static_cast<uint32_t>(token_id) >= vocab_size_) {
        return false;
    }
    if (state.is_complete()) {
        return token_id == eos_id_;
    }
    if (state.is_failed() || token_is_special_[static_cast<size_t>(token_id)] != 0u) {
        return false;
    }
    const uint32_t beg = token_offsets_[static_cast<size_t>(token_id)];
    const uint32_t end = token_offsets_[static_cast<size_t>(token_id) + 1u];
    if (beg >= end) return false;
    for (uint32_t p = beg; p < end; ++p) {
        if (!step_byte_internal(state, static_cast<uint8_t>(token_arena_[p]), p > beg)) {
            return false;
        }
    }
    return true;
}

bool JsonSchemaGrammarMask::step_token(JsonGrammarState& state, int32_t token_id) const noexcept {
    if (!step_token_internal(state, token_id)) {
        state.phase = kPhaseFailed;
        return false;
    }
    return true;
}

bool JsonSchemaGrammarMask::is_token_allowed(
    const JsonGrammarState& state,
    int32_t                 token_id
) const noexcept {
    JsonGrammarState copy = state;
    return step_token_internal(copy, token_id);
}

size_t JsonSchemaGrammarMask::compute_allowed_bitset(
    const JsonGrammarState& state,
    uint64_t*               out_words,
    size_t                  num_words
) const noexcept {
    if (!ready() || out_words == nullptr || num_words < bitset_words_) return 0u;
    std::memset(out_words, 0, bitset_words_ * sizeof(uint64_t));

    if (state.is_failed()) return 0u;
    if (state.is_complete()) {
        if (eos_id_ >= 0 && static_cast<uint32_t>(eos_id_) < vocab_size_) {
            const uint32_t u = static_cast<uint32_t>(eos_id_);
            out_words[u >> 6] |= (1ull << (u & 63u));
            return 1u;
        }
        return 0u;
    }

    auto set_bit = [&](uint32_t tid) noexcept {
        out_words[tid >> 6] |= (1ull << (tid & 63u));
    };

    auto test_bucket = [&](uint8_t b) noexcept {
        const auto& bucket = tokens_by_first_byte_[b];
        for (uint32_t tid : bucket) {
            JsonGrammarState copy = state;
            if (step_token_internal(copy, static_cast<int32_t>(tid))) {
                set_bit(tid);
            }
        }
    };

    // Fast bulk bitmask path 1: Generic JSON string or generic key with utf8_rem == 0
    if ((state.phase == kPhaseInString) && state.utf8_rem == 0u) {
        for (size_t w = 0u; w < bitset_words_; ++w) {
            out_words[w] = mask_pure_string_safe_[w];
        }
        for (uint32_t tid : string_edge_tokens_) {
            JsonGrammarState copy = state;
            if (step_token_internal(copy, static_cast<int32_t>(tid))) {
                set_bit(tid);
            }
        }
    }
    // Fast bulk bitmask path 2: Continuing integer/fraction/exponent digit runs
    else if (state.phase == kPhaseInNumber &&
             (state.sub_state == kNumIntDigits ||
              state.sub_state == kNumFracDigits ||
              state.sub_state == kNumExpDigits)) {
        for (size_t w = 0u; w < bitset_words_; ++w) {
            out_words[w] = mask_pure_digits_[w];
        }
        for (uint32_t tid : digit_mixed_tokens_) {
            JsonGrammarState copy = state;
            if (step_token_internal(copy, static_cast<int32_t>(tid))) {
                set_bit(tid);
            }
        }
        static constexpr uint8_t kNumFollowBytes[] = {
            '.', 'e', 'E', ',', '}', ']', ' ', '\t', '\n', '\r'
        };
        for (uint8_t fb : kNumFollowBytes) {
            test_bucket(fb);
        }
    }
    // General fast first-byte bucket filter: 256 1-byte dry runs prune >95% of vocabulary
    else {
        for (uint32_t b = 0u; b < 256u; ++b) {
            if (tokens_by_first_byte_[b].empty()) continue;
            JsonGrammarState probe = state;
            if (step_byte_internal(probe, static_cast<uint8_t>(b), false)) {
                test_bucket(static_cast<uint8_t>(b));
            }
        }
    }

    size_t count = 0u;
    for (size_t w = 0u; w < bitset_words_; ++w) {
        count += static_cast<size_t>(std::popcount(out_words[w]));
    }
    return count;
}

size_t JsonSchemaGrammarMask::compute_allowed_bitset(
    const JsonGrammarState& state,
    std::vector<uint64_t>&  out_words
) const {
    if (!ready()) {
        out_words.clear();
        return 0u;
    }
    out_words.assign(bitset_words_, 0ull);
    return compute_allowed_bitset(state, out_words.data(), out_words.size());
}

JsonSchemaGrammarMask::TokenCharClass JsonSchemaGrammarMask::token_char_class(
    int32_t token_id
) const noexcept {
    if (token_id < 0 || static_cast<uint32_t>(token_id) >= vocab_size_) {
        return TokenCharClass::Other;
    }
    return static_cast<TokenCharClass>(token_classes_[static_cast<size_t>(token_id)]);
}

// -----------------------------------------------------------------------------
// `BitplaneGrammarEvaluator` (Stage-1 Grammar Pre-Filtered Bit-Plane Eval)
