// pack: nemochonk_tekken.cpp
#include "nemochonk_tekken_part01.cuh"
#include "nemochonk_tekken_part02.cuh"
#include "nemochonk_tekken_part03.cuh"
// -----------------------------------------------------------------------------
namespace {

std::string serialize_tools_json(const std::vector<ToolDefinition>& tools) {
    std::string out = "[";
    for (size_t i = 0u; i < tools.size(); ++i) {
        if (i > 0u) out.push_back(',');
        const auto& t = tools[i];
        out += "{\"type\":\"function\",\"function\":{\"name\":\"";
        out += json_escape_str(t.name);
        out += "\"";
        if (!t.description.empty()) {
            out += ",\"description\":\"";
            out += json_escape_str(t.description);
            out += "\"";
        }
        if (!t.parameters_json.empty()) {
            out += ",\"parameters\":";
            out += t.parameters_json;
        } else {
            out += ",\"parameters\":{\"type\":\"object\",\"properties\":{}}";
        }
        out += "}}";
    }
    out.push_back(']');
    return out;
}

std::string serialize_tool_calls_json(const std::vector<ChatToolCall>& calls) {
    std::string out = "[";
    for (size_t i = 0u; i < calls.size(); ++i) {
        if (i > 0u) out.push_back(',');
        const auto& c = calls[i];
        out += "{\"name\":\"";
        out += json_escape_str(c.name);
        out += "\",\"arguments\":";
        if (!c.arguments_json.empty()) {
            out += c.arguments_json;
        } else {
            out += "{}";
        }
        if (!c.id.empty()) {
            out += ",\"id\":\"";
            out += json_escape_str(c.id);
            out += "\"";
        }
        out.push_back('}');
    }
    out.push_back(']');
    return out;
}

std::string serialize_tool_result_json(const ChatMessage& m) {
    std::string out = "{";
    bool first = true;
    if (!m.tool_call_id.empty()) {
        out += "\"call_id\":\"";
        out += json_escape_str(m.tool_call_id);
        out += "\"";
        first = false;
    }
    if (!m.name.empty()) {
        if (!first) out.push_back(',');
        out += "\"name\":\"";
        out += json_escape_str(m.name);
        out += "\"";
        first = false;
    }
    if (!first) out.push_back(',');
    out += "\"content\":\"";
    out += json_escape_str(m.content);
    out += "\"}";
    return out;
}

size_t scan_json_string(std::string_view sv, size_t start) noexcept {
    if (start >= sv.size() || sv[start] != '"') return std::string_view::npos;
    bool esc = false;
    for (size_t i = start + 1u; i < sv.size(); ++i) {
        const char c = sv[i];
        if (esc) {
            esc = false;
        } else if (c == '\\') {
            esc = true;
        } else if (c == '"') {
            return i + 1u;
        }
    }
    return std::string_view::npos;
}

size_t scan_balanced_json(std::string_view sv, size_t start, char open_ch, char close_ch) noexcept {
    if (open_ch == '"') return scan_json_string(sv, start);
    if (start >= sv.size() || sv[start] != open_ch) return std::string_view::npos;
    int  depth  = 0;
    bool in_str = false;
    bool esc    = false;
    for (size_t i = start; i < sv.size(); ++i) {
        const char c = sv[i];
        if (in_str) {
            if (esc) esc = false;
            else if (c == '\\') esc = true;
            else if (c == '"') in_str = false;
            continue;
        }
        if (c == '"') {
            in_str = true;
        } else if (c == open_ch) {
            ++depth;
        } else if (c == close_ch) {
            --depth;
            if (depth == 0) return i + 1u;
        }
    }
    return std::string_view::npos;
}

std::string unescape_json_str(std::string_view sv) {
    std::string out;
    out.reserve(sv.size());
    for (size_t i = 0u; i < sv.size(); ++i) {
        if (sv[i] == '\\' && i + 1u < sv.size()) {
            const char c = sv[++i];
            switch (c) {
                case '"':  out.push_back('"'); break;
                case '\\': out.push_back('\\'); break;
                case '/':  out.push_back('/'); break;
                case 'b':  out.push_back('\b'); break;
                case 'f':  out.push_back('\f'); break;
                case 'n':  out.push_back('\n'); break;
                case 'r':  out.push_back('\r'); break;
                case 't':  out.push_back('\t'); break;
                default:   out.push_back(c); break;
            }
        } else {
            out.push_back(sv[i]);
        }
    }
    return out;
}

std::string extract_obj_string_field(std::string_view obj, std::string_view key) {
    const std::string needle = "\"" + std::string(key) + "\"";
    bool in_str = false;
    bool esc    = false;
    for (size_t i = 0u; i < obj.size(); ++i) {
        const char ch = obj[i];
        if (in_str) {
            if (esc) esc = false;
            else if (ch == '\\') esc = true;
            else if (ch == '"') in_str = false;
            continue;
        }
        if (ch == '"') {
            if (i + needle.size() <= obj.size() && obj.substr(i, needle.size()) == needle) {
                size_t p = i + needle.size();
                while (p < obj.size() && (obj[p] == ' ' || obj[p] == '\t' || obj[p] == '\n' || obj[p] == '\r')) ++p;
                if (p < obj.size() && obj[p] == ':') {
                    ++p;
                    while (p < obj.size() && (obj[p] == ' ' || obj[p] == '\t' || obj[p] == '\n' || obj[p] == '\r')) ++p;
                    if (p < obj.size() && obj[p] == '"') {
                        const size_t str_end = scan_balanced_json(obj, p, '"', '"');
                        if (str_end != std::string_view::npos && str_end >= p + 2u) {
                            return unescape_json_str(obj.substr(p + 1u, str_end - p - 2u));
                        }
                    }
                }
            }
            in_str = true;
        }
    }
    return {};
}

std::string extract_obj_json_field(std::string_view obj, std::string_view key) {
    const std::string needle = "\"" + std::string(key) + "\"";
    bool in_str = false;
    bool esc    = false;
    for (size_t i = 0u; i < obj.size(); ++i) {
        const char ch = obj[i];
        if (in_str) {
            if (esc) esc = false;
            else if (ch == '\\') esc = true;
            else if (ch == '"') in_str = false;
            continue;
        }
        if (ch == '"') {
            if (i + needle.size() <= obj.size() && obj.substr(i, needle.size()) == needle) {
                size_t p = i + needle.size();
                while (p < obj.size() && (obj[p] == ' ' || obj[p] == '\t' || obj[p] == '\n' || obj[p] == '\r')) ++p;
                if (p < obj.size() && obj[p] == ':') {
                    ++p;
                    while (p < obj.size() && (obj[p] == ' ' || obj[p] == '\t' || obj[p] == '\n' || obj[p] == '\r')) ++p;
                    if (p < obj.size()) {
                        if (obj[p] == '{') {
                            const size_t e = scan_balanced_json(obj, p, '{', '}');
                            if (e != std::string_view::npos) return std::string(obj.substr(p, e - p));
                        } else if (obj[p] == '"') {
                            const size_t e = scan_balanced_json(obj, p, '"', '"');
                            if (e != std::string_view::npos && e >= p + 2u) {
                                return unescape_json_str(obj.substr(p + 1u, e - p - 2u));
                            }
                        }
                    }
                }
            }
            in_str = true;
        }
    }
    return {};
}

std::string_view trim_ascii_ws(std::string_view sv) noexcept {
    while (!sv.empty() && (sv.front() == ' ' || sv.front() == '\t' ||
                           sv.front() == '\n' || sv.front() == '\r')) {
        sv.remove_prefix(1u);
    }
    while (!sv.empty() && (sv.back() == ' ' || sv.back() == '\t' ||
                           sv.back() == '\n' || sv.back() == '\r')) {
        sv.remove_suffix(1u);
    }
    return sv;
}

} // namespace

std::vector<int32_t> TekkenChatFormatter::format_prompt_tokens(
    const TekkenTokenizer&             tok,
    const std::vector<ChatMessage>&    messages,
    const std::vector<ToolDefinition>& tools,
    const ChatFormatOptions&           opts
) {
    std::vector<int32_t> ids;
    if (!tok.ready()) return ids;

    const auto& sp = tok.special_ids();
    auto push_sp = [&](int32_t id) {
        if (id >= 0 && static_cast<uint32_t>(id) < tok.vocab_size()) {
            ids.push_back(id);
        }
    };
    auto append_text = [&](std::string_view text) {
        if (text.empty()) return;
        const auto enc = tok.encode(text, false, false, false);
        ids.insert(ids.end(), enc.begin(), enc.end());
    };

    if (opts.add_bos) push_sp(sp.bos);

    std::string merged_system;
    for (const auto& m : messages) {
        if (m.role == "system" && !m.content.empty()) {
            if (!merged_system.empty()) merged_system.append("\n\n");
            merged_system.append(m.content);
        }
    }
    if (!merged_system.empty()) {
        push_sp(sp.sys_open);
        append_text(merged_system);
        push_sp(sp.sys_close);
    }

    if (!tools.empty()) {
        push_sp(sp.avail_tools_open);
        append_text(serialize_tools_json(tools));
        push_sp(sp.avail_tools_close);
    }

    for (const auto& m : messages) {
        if (m.role == "system") {
            continue;
        } else if (m.role == "user") {
            push_sp(sp.inst_open);
            append_text(m.content);
            push_sp(sp.inst_close);
        } else if (m.role == "assistant") {
            if (!m.reasoning_content.empty()) {
                push_sp(sp.think_open);
                append_text(m.reasoning_content);
                push_sp(sp.think_close);
            }
            if (!m.content.empty()) {
                append_text(m.content);
            }
            if (!m.tool_calls.empty()) {
                push_sp(sp.tool_calls);
                append_text(serialize_tool_calls_json(m.tool_calls));
            }
            push_sp(sp.eos);
        } else if (m.role == "tool") {
            push_sp(sp.tool_results_open);
            append_text(serialize_tool_result_json(m));
            push_sp(sp.tool_results_close);
        }
    }

    if (opts.add_generation_prompt && opts.start_thinking) {
        push_sp(sp.think_open);
    }
    return ids;
}

std::string TekkenChatFormatter::format_prompt_text(
    const TekkenTokenizer&             tok,
    const std::vector<ChatMessage>&    messages,
    const std::vector<ToolDefinition>& tools,
    const ChatFormatOptions&           opts
) {
    const auto ids = format_prompt_tokens(tok, messages, tools, opts);
    return tok.decode(ids, false);
}

ParsedAssistantResponse TekkenChatFormatter::parse_assistant_output(
    std::string_view raw_assistant_text
) {
    ParsedAssistantResponse res{};
    std::string_view sv = raw_assistant_text;

    // Strip trailing </s> if present
    while (sv.size() >= 4u && sv.substr(sv.size() - 4u) == "</s>") {
        sv.remove_suffix(4u);
    }

    // 1. Extract [THINK]...[/THINK] or <think>...</think>
    auto extract_think = [&](std::string_view open_tag, std::string_view close_tag) -> bool {
        const size_t open_pos = sv.find(open_tag);
        if (open_pos == std::string_view::npos) return false;
        const size_t body_start = open_pos + open_tag.size();
        const size_t close_pos  = sv.find(close_tag, body_start);
        res.has_reasoning = true;
        if (close_pos == std::string_view::npos) {
            res.reasoning_content.assign(trim_ascii_ws(sv.substr(body_start)));
            res.reasoning_unclosed = true;
            sv = sv.substr(0u, open_pos);
        } else {
            res.reasoning_content.assign(trim_ascii_ws(sv.substr(body_start, close_pos - body_start)));
            res.reasoning_unclosed = false;
            std::string merged;
            merged.reserve(sv.size());
            merged.append(sv.substr(0u, open_pos));
            merged.append(sv.substr(close_pos + close_tag.size()));
            // Store remaining text in res.content temporarily and re-view
            res.content = std::move(merged);
            sv = res.content;
        }
        return true;
    };

    bool extracted_think = extract_think("[THINK]", "[/THINK]");
    if (!extracted_think) {
        extracted_think = extract_think("<think>", "</think>");
    }

    std::string remaining_storage(sv);
    std::string_view rem(remaining_storage);

    // 2. Extract [TOOL_CALLS] payload (Format A JSON array or Format B fn{...})
    const std::string_view tc_tag = "[TOOL_CALLS]";
    const size_t tc_pos = rem.find(tc_tag);
    if (tc_pos != std::string_view::npos) {
        const std::string_view prose_before = rem.substr(0u, tc_pos);
        const std::string_view tc_rest      = rem.substr(tc_pos);

        auto skip_ws = [](std::string_view s, size_t p) -> size_t {
            while (p < s.size() && (s[p] == ' ' || s[p] == '\t' || s[p] == '\n' || s[p] == '\r')) {
                ++p;
            }
            return p;
        };

        const size_t after_tag = skip_ws(tc_rest, tc_tag.size());
        if (after_tag < tc_rest.size() && tc_rest[after_tag] == '[') {
            const size_t arr_end = scan_balanced_json(tc_rest, after_tag, '[', ']');
            const size_t limit = (arr_end != std::string_view::npos) ? arr_end : tc_rest.size();
            size_t pos = skip_ws(tc_rest, after_tag + 1u);
            size_t call_idx = 0u;
            while (pos < limit) {
                if (tc_rest[pos] == ']') break;
                if (tc_rest[pos] == ',') { pos = skip_ws(tc_rest, pos + 1u); continue; }
                if (tc_rest[pos] != '{') break;
                const size_t obj_end = scan_balanced_json(tc_rest, pos, '{', '}');
                if (obj_end == std::string_view::npos || obj_end > limit) break;
                const std::string_view obj = tc_rest.substr(pos, obj_end - pos);
                ChatToolCall tc{};
                tc.name           = extract_obj_string_field(obj, "name");
                tc.arguments_json = extract_obj_json_field(obj, "arguments");
                tc.id             = extract_obj_string_field(obj, "id");
                if (tc.id.empty()) tc.id = "call_" + std::to_string(call_idx);
                if (!tc.name.empty()) {
                    res.tool_calls.push_back(std::move(tc));
                    ++call_idx;
                }
                pos = skip_ws(tc_rest, obj_end);
            }
        } else {
            size_t cur = 0u;
            size_t call_idx = 0u;
            while (cur < tc_rest.size()) {
                const size_t tpos = tc_rest.find(tc_tag, cur);
                if (tpos == std::string_view::npos) break;
                size_t p = skip_ws(tc_rest, tpos + tc_tag.size());
                const size_t nstart = p;
                while (p < tc_rest.size() && tc_rest[p] != '{' && tc_rest[p] != '[' &&
                       tc_rest[p] != ' ' && tc_rest[p] != '\t' && tc_rest[p] != '\n' && tc_rest[p] != '\r') {
                    ++p;
                }
                std::string fname(tc_rest.substr(nstart, p - nstart));
                p = skip_ws(tc_rest, p);
                if (fname.empty() || p >= tc_rest.size() || tc_rest[p] != '{') break;
                const size_t obj_end = scan_balanced_json(tc_rest, p, '{', '}');
                if (obj_end == std::string_view::npos) break;
                ChatToolCall tc{};
                tc.id             = "call_" + std::to_string(call_idx++);
                tc.name           = std::move(fname);
                tc.arguments_json = std::string(tc_rest.substr(p, obj_end - p));
                res.tool_calls.push_back(std::move(tc));
                cur = obj_end;
            }
        }
        res.has_tool_calls = !res.tool_calls.empty();
        res.content.assign(trim_ascii_ws(prose_before));
    } else {
        res.content.assign(trim_ascii_ws(rem));
    }
    return res;
}

ParsedAssistantResponse TekkenChatFormatter::parse_assistant_tokens(
    const TekkenTokenizer& tok,
    const int32_t*         tokens,
    size_t                 count
) {
    if (!tok.ready() || tokens == nullptr || count == 0u) {
        return ParsedAssistantResponse{};
    }
    const std::string decoded = tok.decode(tokens, count, false);
    return parse_assistant_output(decoded);
}

} // namespace strata::nemochonk
