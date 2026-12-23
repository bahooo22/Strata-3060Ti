// pack: nemochonk_grammar_mask_compile.cuh - part 02 of the nemochonk_grammar_mask split. JSON schema mask compile: enum trie, object schema, vocabulary index
// -----------------------------------------------------------------------------
void JsonSchemaGrammarMask::clear() noexcept {
    mode_         = GrammarMode::JsonObject;
    vocab_size_   = 0u;
    bitset_words_ = 0u;
    eos_id_       = -1;
    obj_schemas_.clear();
    enum_tries_.clear();
    token_arena_.clear();
    token_offsets_.clear();
    token_classes_.clear();
    token_flags_.clear();
    token_is_special_.clear();
    for (auto& vec : tokens_by_first_byte_) vec.clear();
    class_counts_.fill(0u);
    mask_pure_ws_.clear();
    mask_pure_string_safe_.clear();
    mask_pure_digits_.clear();
    string_edge_tokens_.clear();
    digit_mixed_tokens_.clear();
}

uint16_t JsonSchemaGrammarMask::build_enum_trie(const std::vector<std::string>& values) {
    const uint16_t idx = static_cast<uint16_t>(enum_tries_.size());
    enum_tries_.emplace_back();
    auto& trie = enum_tries_.back();
    trie.emplace_back();

    for (size_t vi = 0u; vi < values.size(); ++vi) {
        uint16_t cur = 0u;
        for (unsigned char c : values[vi]) {
            const int32_t nx = trie[cur].find_child(c);
            if (nx >= 0) {
                cur = static_cast<uint16_t>(nx);
            } else {
                const uint16_t next_id = static_cast<uint16_t>(trie.size());
                trie[cur].edges.push_back(TrieTransition{c, next_id});
                trie.emplace_back();
                cur = next_id;
            }
        }
        trie[cur].terminal_id = static_cast<int32_t>(vi);
    }
    return idx;
}

bool JsonSchemaGrammarMask::compile_object_schema(
    const JsonSchemaSpec& spec,
    uint8_t&              out_schema_idx,
    std::string*          err
) {
    if (obj_schemas_.size() >= 254u) {
        if (err) *err = "Too many nested JSON schemas (> 254)";
        return false;
    }
    if (!spec.ordered && spec.properties.size() > 32u) {
        if (err) *err = "Unordered object schema supports at most 32 properties";
        return false;
    }

    const uint8_t my_idx = static_cast<uint8_t>(obj_schemas_.size());
    obj_schemas_.emplace_back();
    out_schema_idx = my_idx;

    CompiledObjectSchema compiled{};
    compiled.ordered          = spec.ordered;
    compiled.allow_additional = spec.allow_additional_properties;
    compiled.properties.reserve(spec.properties.size());
    compiled.prop_trie.emplace_back();

    for (size_t pi = 0u; pi < spec.properties.size(); ++pi) {
        const auto& src = spec.properties[pi];
        CompiledProperty dst{};
        dst.name            = src.name;
        dst.type            = src.type;
        dst.required        = src.required;
        dst.array_item_type = src.array_item_type;

        if (src.required && pi < 32u) {
            compiled.required_mask |= (1u << pi);
        }
        if (src.type == JsonPropType::Enum) {
            if (src.enum_values.empty()) {
                if (err) *err = "Enum property '" + src.name + "' has no enum_values";
                return false;
            }
            dst.enum_trie_idx = build_enum_trie(src.enum_values);
        }
        if ((src.type == JsonPropType::Object ||
             (src.type == JsonPropType::Array && src.array_item_type == JsonPropType::Object)) &&
            !src.nested_properties.empty()) {
            JsonSchemaSpec sub_spec{};
            sub_spec.properties                  = src.nested_properties;
            sub_spec.ordered                     = spec.ordered;
            sub_spec.allow_additional_properties = spec.allow_additional_properties;
            uint8_t sub_idx = 255u;
            // Save partial compiled object and recurse cleanly
            if (!compile_object_schema(sub_spec, sub_idx, err)) return false;
            dst.nested_schema_idx = sub_idx;
        }
        compiled.properties.push_back(std::move(dst));

        // Insert property name into property trie
        uint16_t cur = 0u;
        auto mark_node = [&](uint16_t node_idx) {
            auto& nd = compiled.prop_trie[node_idx];
            if (pi < 32u) nd.prop_mask |= (1u << pi);
            nd.min_prop = std::min(nd.min_prop, static_cast<uint16_t>(pi));
            nd.max_prop = std::max(nd.max_prop, static_cast<uint16_t>(pi));
        };
        mark_node(cur);
        for (unsigned char c : src.name) {
            const int32_t nx = compiled.prop_trie[cur].find_child(c);
            if (nx >= 0) {
                cur = static_cast<uint16_t>(nx);
            } else {
                const uint16_t next_id = static_cast<uint16_t>(compiled.prop_trie.size());
                compiled.prop_trie[cur].edges.push_back(TrieTransition{c, next_id});
                compiled.prop_trie.emplace_back();
                cur = next_id;
            }
            mark_node(cur);
        }
        compiled.prop_trie[cur].terminal_id = static_cast<int32_t>(pi);
    }

    obj_schemas_[my_idx] = std::move(compiled);
    return true;
}

void JsonSchemaGrammarMask::index_vocabulary(const TekkenTokenizer& tok) {
    vocab_size_   = tok.vocab_size();
    bitset_words_ = (static_cast<size_t>(vocab_size_) + 63u) / 64u;
    eos_id_       = tok.special_ids().eos;

    token_offsets_.resize(static_cast<size_t>(vocab_size_) + 1u, 0u);
    token_classes_.assign(vocab_size_, static_cast<uint8_t>(TokenCharClass::Other));
    token_flags_.assign(vocab_size_, 0u);
    token_is_special_.assign(vocab_size_, 0u);

    mask_pure_ws_.assign(bitset_words_, 0ull);
    mask_pure_string_safe_.assign(bitset_words_, 0ull);
    mask_pure_digits_.assign(bitset_words_, 0ull);

    size_t total_bytes = 0u;
    for (uint32_t i = 0u; i < vocab_size_; ++i) {
        total_bytes += tok.token_bytes(static_cast<int32_t>(i)).size();
    }
    token_arena_.reserve(total_bytes);

    auto set_bit = [](std::vector<uint64_t>& vec, uint32_t idx) {
        vec[idx >> 6] |= (1ull << (idx & 63u));
    };

    for (uint32_t i = 0u; i < vocab_size_; ++i) {
        const std::string_view sv = tok.token_bytes(static_cast<int32_t>(i));
        token_offsets_[i] = static_cast<uint32_t>(token_arena_.size());
        token_arena_.append(sv);
        const bool is_sp = tok.is_special_token(static_cast<int32_t>(i));
        token_is_special_[i] = is_sp ? 1u : 0u;

        if (is_sp || sv.empty()) {
            ++class_counts_[static_cast<size_t>(TokenCharClass::Other)];
            continue;
        }

        const uint8_t b0 = static_cast<uint8_t>(sv[0]);
        tokens_by_first_byte_[b0].push_back(i);

        TokenCharClass cls = TokenCharClass::Other;
        if (is_json_ws(b0))                            cls = TokenCharClass::Whitespace;
        else if (b0 == '"')                            cls = TokenCharClass::Quote;
        else if (b0 == '{')                            cls = TokenCharClass::LBrace;
        else if (b0 == '}')                            cls = TokenCharClass::RBrace;
        else if (b0 == '[')                            cls = TokenCharClass::LBracket;
        else if (b0 == ']')                            cls = TokenCharClass::RBracket;
        else if (b0 == ':')                            cls = TokenCharClass::Colon;
        else if (b0 == ',')                            cls = TokenCharClass::Comma;
        else if ((b0 >= '0' && b0 <= '9') || b0 == '-') cls = TokenCharClass::DigitOrMinus;
        else if (b0 == 't' || b0 == 'f' || b0 == 'n')  cls = TokenCharClass::TrueFalseNull;
        else if ((b0 >= 'A' && b0 <= 'Z') || (b0 >= 'a' && b0 <= 'z') || b0 == '_') {
            cls = TokenCharClass::IdentAscii;
        }
        token_classes_[i] = static_cast<uint8_t>(cls);
        ++class_counts_[static_cast<size_t>(cls)];

        bool all_ws              = true;
        bool all_digits          = true;
        bool has_ctrl_pre_quote  = false;
        bool seen_quote          = false;
        bool has_q_bs            = false;
        for (unsigned char c : sv) {
            if (!is_json_ws(c)) all_ws = false;
            if (c < '0' || c > '9') all_digits = false;
            if (c == '"') { seen_quote = true; has_q_bs = true; }
            else if (c == '\\') { has_q_bs = true; }
            if (c < 0x20u && !seen_quote) has_ctrl_pre_quote = true;
        }

        if (all_ws) {
            set_bit(mask_pure_ws_, i);
        }
        if (all_digits) {
            set_bit(mask_pure_digits_, i);
        } else if (b0 >= '0' && b0 <= '9') {
            digit_mixed_tokens_.push_back(i);
        }

        // Check UTF-8 validity starting from utf8_rem = 0 inside JSON string
        bool utf8_ok       = !has_ctrl_pre_quote;
        uint8_t u_rem      = 0u;
        uint8_t u_mode     = 0u;
        for (size_t p = 0u; p < sv.size() && utf8_ok; ++p) {
            const uint8_t b = static_cast<uint8_t>(sv[p]);
            if (u_rem > 0u) {
                if ((b & 0xC0u) != 0x80u ||
                    (u_mode == 1u && b < 0xA0u) ||
                    (u_mode == 2u && b > 0x9Fu) ||
                    (u_mode == 3u && b < 0x90u) ||
                    (u_mode == 4u && b > 0x8Fu)) {
                    utf8_ok = false;
                } else {
                    u_mode = 0u;
                    --u_rem;
                }
                continue;
            }
            if (b < 0x80u) continue;
            if (b >= 0xC2u && b <= 0xDFu)      { u_rem = 1u; u_mode = 0u; }
            else if (b >= 0xE0u && b <= 0xEFu) {
                u_rem = 2u;
                u_mode = (b == 0xE0u) ? 1u : ((b == 0xEDu) ? 2u : 0u);
            } else if (b >= 0xF0u && b <= 0xF4u) {
                u_rem = 3u;
                u_mode = (b == 0xF0u) ? 3u : ((b == 0xF4u) ? 4u : 0u);
            } else {
                utf8_ok = false;
            }
        }

        if (utf8_ok && !has_q_bs && u_rem == 0u && !seen_quote) {
            set_bit(mask_pure_string_safe_, i);
        } else if (!has_ctrl_pre_quote && (b0 < 0x80u || b0 >= 0xC2u)) {
            string_edge_tokens_.push_back(i);
        }
    }
    token_offsets_[vocab_size_] = static_cast<uint32_t>(token_arena_.size());
}

bool JsonSchemaGrammarMask::compile(
    const TekkenTokenizer& tok,
    GrammarMode            mode,
    const JsonSchemaSpec&  schema,
    std::string*           err
) {
    clear();
    if (!tok.ready()) {
        if (err) *err = "TekkenTokenizer is not ready";
        return false;
    }

    mode_ = mode;
    if (mode == GrammarMode::JsonSchema) {
        uint8_t root_idx = 255u;
        if (!compile_object_schema(schema, root_idx, err)) {
            clear();
            return false;
        }
    }
    index_vocabulary(tok);
    return true;
}

bool JsonSchemaGrammarMask::compile_from_json_schema_str(
    const TekkenTokenizer& tok,
    std::string_view       json_schema,
    bool                   ordered,
    std::string*           err
) {
    try {
        const SJsonVal root = SJsonParser(json_schema.data(), json_schema.size()).parse();
        if (root.type != SJsonVal::Obj) {
            if (err) *err = "JSON schema must be an object";
            return false;
        }
        JsonSchemaSpec spec{};
        spec.ordered = ordered;
        if (const SJsonVal* addp = root.get("additionalProperties")) {
            if (addp->type == SJsonVal::Bool) spec.allow_additional_properties = addp->b;
        }
        std::vector<std::string> req_names;
        if (const SJsonVal* rq = root.get("required")) {
            if (rq->type == SJsonVal::Arr) {
                for (const auto& r : rq->a) {
                    if (r.type == SJsonVal::Str) req_names.push_back(r.s);
                }
            }
        }
        if (const SJsonVal* props = root.get("properties")) {
            if (props->type == SJsonVal::Obj) {
                for (const auto& m : props->o) {
                    const bool is_req =
                        std::find(req_names.begin(), req_names.end(), m.k) != req_names.end();
                    spec.properties.push_back(build_prop_from_json(m.k, m.v, is_req, ordered));
                }
            }
        }
        return compile(tok, GrammarMode::JsonSchema, spec, err);
    } catch (const std::exception& ex) {
        if (err) *err = ex.what();
        return false;
    }
}

JsonGrammarState JsonSchemaGrammarMask::initial_state() const noexcept {
    JsonGrammarState st{};
    st.phase       = kPhaseExpectRootOpen;
    st.active_type = kTypeGenericAny;
    st.active_sub  = (mode_ == GrammarMode::JsonSchema && !obj_schemas_.empty())
        ? 0u
        : kSchemaGenericObj;
    return st;
}

void JsonSchemaGrammarMask::refresh_object_eligibility(JsonGrammarState& st) const noexcept {
    if (st.depth == 0u) return;
    const JsonStackFrame& top = st.frames[st.depth - 1u];
    if (top.container_kind != 0u || top.schema_idx == kSchemaGenericObj ||
        top.schema_idx >= obj_schemas_.size()) {
        st.eligible_mask = UINT32_MAX;
        st.min_elig_idx  = 0u;
        st.max_elig_idx  = 255u;
        return;
    }

    const CompiledObjectSchema& sc = obj_schemas_[top.schema_idx];
    const size_t n = sc.properties.size();
    if (sc.ordered) {
        const uint8_t lo = top.next_prop_idx;
        if (lo >= n) {
            st.eligible_mask = 0u;
            st.min_elig_idx  = static_cast<uint8_t>(n);
            st.max_elig_idx  = 0u;
            return;
        }
        size_t hi = lo;
        while (hi + 1u < n && !sc.properties[hi].required) {
            ++hi;
        }
        st.min_elig_idx = lo;
        st.max_elig_idx = static_cast<uint8_t>(hi);
        uint32_t mask = 0u;
        for (size_t j = lo; j <= hi && j < 32u; ++j) {
            mask |= (1u << j);
        }
        st.eligible_mask = mask;
    } else {
        st.min_elig_idx  = 0u;
        st.max_elig_idx  = static_cast<uint8_t>(n > 0u ? n - 1u : 0u);
        uint32_t all     = (n >= 32u) ? UINT32_MAX : ((1u << n) - 1u);
        st.eligible_mask = all & (~top.present_mask);
    }
}

bool JsonSchemaGrammarMask::can_close_top_object(const JsonGrammarState& st) const noexcept {
    if (st.depth == 0u) return false;
    const JsonStackFrame& top = st.frames[st.depth - 1u];
    if (top.schema_idx == kSchemaGenericObj || top.schema_idx >= obj_schemas_.size()) {
        return true;
    }
    const CompiledObjectSchema& sc = obj_schemas_[top.schema_idx];
    if (sc.ordered) {
        for (size_t j = top.next_prop_idx; j < sc.properties.size(); ++j) {
            if (sc.properties[j].required) return false;
        }
        return true;
    }
    return (top.present_mask & sc.required_mask) == sc.required_mask;
}

bool JsonSchemaGrammarMask::can_add_another_prop(const JsonGrammarState& st) const noexcept {
    if (st.depth == 0u) return false;
    const JsonStackFrame& top = st.frames[st.depth - 1u];
    if (top.schema_idx == kSchemaGenericObj || top.schema_idx >= obj_schemas_.size()) {
        return true;
    }
    const CompiledObjectSchema& sc = obj_schemas_[top.schema_idx];
    if (sc.allow_additional) return true;
    return st.eligible_mask != 0u ||
           (sc.ordered && st.min_elig_idx <= st.max_elig_idx &&
            st.min_elig_idx < sc.properties.size());
}

bool JsonSchemaGrammarMask::enter_value_byte(JsonGrammarState& st, uint8_t b) const noexcept {
    const uint8_t t = st.active_type;
    auto can_be = [&](JsonPropType pt) -> bool {
        return t == kTypeGenericAny || t == static_cast<uint8_t>(pt);
    };

    if (b == '"') {
        if (t == static_cast<uint8_t>(JsonPropType::Enum)) {
            st.phase     = kPhaseInEnumString;
            st.trie_node = 0u;
            return true;
        }
        if (can_be(JsonPropType::String)) {
            st.phase     = kPhaseInString;
            st.sub_state = 0u;
            st.utf8_rem  = 0u;
            st.utf8_mode = 0u;
            st.flags    &= static_cast<uint8_t>(~kFlagInGenericKey);
            return true;
        }
        return false;
    }
    if (b == '{') {
        if (!can_be(JsonPropType::Object)) return false;
        if (st.depth >= JsonGrammarState::kMaxDepth) return false;
        const uint8_t sub_sc = (t == static_cast<uint8_t>(JsonPropType::Object))
            ? st.active_sub
            : kSchemaGenericObj;
        JsonStackFrame& nf = st.frames[st.depth++];
        nf.present_mask   = 0u;
        nf.container_kind = 0u;
        nf.schema_idx     = sub_sc;
        nf.next_prop_idx  = 0u;
        nf.active_prop    = 0u;
        st.phase          = kPhaseObjExpectKeyOrEnd;
        refresh_object_eligibility(st);
        return true;
    }
    if (b == '[') {
        if (!can_be(JsonPropType::Array)) return false;
        if (st.depth >= JsonGrammarState::kMaxDepth) return false;
        const uint8_t elem_type = (t == static_cast<uint8_t>(JsonPropType::Array))
            ? st.active_sub
            : kTypeGenericAny;
        uint8_t elem_schema = kSchemaGenericObj;
        if (t == static_cast<uint8_t>(JsonPropType::Array) && st.depth > 0u) {
            const JsonStackFrame& cur = st.frames[st.depth - 1u];
            if (cur.container_kind == 0u && cur.schema_idx < obj_schemas_.size() &&
                cur.active_prop < obj_schemas_[cur.schema_idx].properties.size()) {
                elem_schema = obj_schemas_[cur.schema_idx].properties[cur.active_prop].nested_schema_idx;
            }
        }
        JsonStackFrame& nf = st.frames[st.depth++];
        nf.present_mask   = 0u;
        nf.container_kind = 1u;
        nf.schema_idx     = elem_schema;
        nf.next_prop_idx  = 0u;
        nf.active_prop    = elem_type;
        st.phase          = kPhaseArrExpectElemOrEnd;
        st.active_type    = elem_type;
        st.active_sub     = elem_schema;
        return true;
    }
    if (b == '-' || (b >= '0' && b <= '9')) {
        if (!can_be(JsonPropType::Number) && !can_be(JsonPropType::Integer)) return false;
        const bool allow_frac = (t != static_cast<uint8_t>(JsonPropType::Integer));
        st.phase = kPhaseInNumber;
        if (allow_frac) st.flags |= kFlagAllowFracExp;
        else            st.flags &= static_cast<uint8_t>(~kFlagAllowFracExp);
        if (b == '-')      st.sub_state = kNumSign;
        else if (b == '0') st.sub_state = kNumZero;
        else               st.sub_state = kNumIntDigits;
        return true;
    }
    if (b == 't' || b == 'f') {
        if (!can_be(JsonPropType::Boolean)) return false;
        st.phase     = kPhaseInLiteral;
        st.sub_state = static_cast<uint8_t>(((b == 't' ? kLitTrue : kLitFalse) << 4) | 1u);
        return true;
    }
    if (b == 'n') {
        if (!can_be(JsonPropType::Null)) return false;
        st.phase     = kPhaseInLiteral;
        st.sub_state = static_cast<uint8_t>((kLitNull << 4) | 1u);
        return true;
    }
    return false;
}

bool JsonSchemaGrammarMask::finish_value_and_redispatch(
    JsonGrammarState& st,
    uint8_t           b
) const noexcept {
    if (st.depth == 0u) {
        st.phase = kPhaseComplete;
    } else if (st.frames[st.depth - 1u].container_kind == 0u) {
        st.phase = kPhaseObjAfterValue;
        refresh_object_eligibility(st);
    } else {
        st.phase = kPhaseArrAfterElem;
    }
    return step_byte_internal(st, b, true);
}

bool JsonSchemaGrammarMask::step_byte_internal(
    JsonGrammarState& st,
    uint8_t           b,
    bool              mid_token
) const noexcept {
    auto transition_after_value = [&]() {
        if (st.depth == 0u) {
            st.phase = kPhaseComplete;
        } else if (st.frames[st.depth - 1u].container_kind == 0u) {
            st.phase = kPhaseObjAfterValue;
            refresh_object_eligibility(st);
        } else {
            st.phase = kPhaseArrAfterElem;
        }
    };

    switch (st.phase) {
        case kPhaseComplete: {
            return mid_token && is_json_ws(b);
        }
        case kPhaseFailed: {
            return false;
        }
        case kPhaseExpectRootOpen: {
            if (is_json_ws(b)) return true;
            if (b != '{') return false;
            JsonStackFrame& nf = st.frames[st.depth++];
            nf.present_mask   = 0u;
            nf.container_kind = 0u;
            nf.schema_idx     = (mode_ == GrammarMode::JsonSchema && !obj_schemas_.empty())
                ? 0u
                : kSchemaGenericObj;
            nf.next_prop_idx  = 0u;
            nf.active_prop    = 0u;
            st.phase          = kPhaseObjExpectKeyOrEnd;
            refresh_object_eligibility(st);
            return true;
        }
        case kPhaseObjExpectKeyOrEnd:
        case kPhaseObjExpectKey: {
            if (is_json_ws(b)) return true;
            if (b == '}') {
                if (st.phase == kPhaseObjExpectKey) return false; // No trailing comma!
                if (!can_close_top_object(st)) return false;
                --st.depth;
                transition_after_value();
                return true;
            }
            if (b == '"') {
                const JsonStackFrame& top = st.frames[st.depth - 1u];
                if (top.schema_idx == kSchemaGenericObj || top.schema_idx >= obj_schemas_.size()) {
                    st.phase     = kPhaseInString;
                    st.sub_state = 0u;
                    st.utf8_rem  = 0u;
                    st.utf8_mode = 0u;
                    st.flags    |= kFlagInGenericKey;
                    return true;
                }
                const CompiledObjectSchema& sc = obj_schemas_[top.schema_idx];
                if (!can_add_another_prop(st)) return false;
                st.phase     = kPhaseObjInKey;
                st.trie_node = 0u;
                st.flags    &= static_cast<uint8_t>(~kFlagInGenericKey);
                if (sc.ordered && st.min_elig_idx > st.max_elig_idx && sc.allow_additional) {
                    st.phase     = kPhaseInString;
                    st.sub_state = 0u;
                    st.utf8_rem  = 0u;
                    st.utf8_mode = 0u;
                    st.flags    |= kFlagInGenericKey;
                }
                return true;
            }
            return false;
        }
        case kPhaseObjInKey: {
            JsonStackFrame& top = st.frames[st.depth - 1u];
            const CompiledObjectSchema& sc = obj_schemas_[top.schema_idx];
            const auto& nd = sc.prop_trie[st.trie_node];

            auto prop_is_eligible = [&](int32_t pi) -> bool {
                if (pi < 0 || static_cast<size_t>(pi) >= sc.properties.size()) return false;
                if (sc.ordered) {
                    return pi >= static_cast<int32_t>(st.min_elig_idx) &&
                           pi <= static_cast<int32_t>(st.max_elig_idx);
                }
                return (pi < 32) && ((st.eligible_mask & (1u << pi)) != 0u);
            };
            auto node_has_eligible = [&](uint16_t node_idx) -> bool {
                const auto& cnd = sc.prop_trie[node_idx];
                if (sc.ordered) {
                    return cnd.min_prop <= st.max_elig_idx && cnd.max_prop >= st.min_elig_idx;
                }
