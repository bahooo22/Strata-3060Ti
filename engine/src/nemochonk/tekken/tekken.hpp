// tekken: tekken.hpp - Native Tekken v15 (n4-v6, 262144 vocab) BPE tokenizer & Mistral v15 chat formatter.
// engine/src/nemochonk/nc_tekken.hpp - Native Tekken v15 (n4-v6, 262144 vocab) BPE tokenizer & Mistral v15 chat formatter.
#pragma once
#include "tekken_part01.cuh"
        if (!sys_combined.empty()) {
            ids.push_back(ID_SYS);
            auto sids = encode_plain(sys_combined);
            ids.insert(ids.end(), sids.begin(), sids.end());
            ids.push_back(ID_SYS_END);
        }
        if (!tools_json.empty()) {
            ids.push_back(ID_AVAIL_TOOLS);
            auto tids = encode_plain(tools_json);
            ids.insert(ids.end(), tids.begin(), tids.end());
            ids.push_back(ID_AVAIL_TOOLS_END);
        }
        if (!reasoning_effort.empty() && reasoning_effort != "none") {
            std::string eff = (reasoning_effort == "xhigh") ? "max" : reasoning_effort;
            ids.push_back(ID_SETTINGS);
            std::string js = "{\"reasoning_effort\": \"" + json_escape_str(eff) + "\"}";
            auto jids = encode_plain(js);
            ids.insert(ids.end(), jids.begin(), jids.end());
            ids.push_back(ID_SETTINGS_END);
        }
        const auto norm_msgs = normalize_v15_messages(messages);
        for (const auto& m : norm_msgs) {
            if (m.role == "assistant") {
                if (!m.reasoning_content.empty()) {
                    ids.push_back(ID_THINK);
                    auto rids = encode_plain(m.reasoning_content);
                    ids.insert(ids.end(), rids.begin(), rids.end());
                    ids.push_back(ID_THINK_END);
                }
                if (!m.content.empty()) {
                    auto aids = encode_plain(m.content);
                    ids.insert(ids.end(), aids.begin(), aids.end());
                }
                for (const auto& tc : m.tool_calls) {
                    ids.push_back(ID_TOOL_CALLS);
                    auto nids = encode_plain(tc.name);
                    ids.insert(ids.end(), nids.begin(), nids.end());
                    ids.push_back(ID_ARGS);
                    auto arids = encode_plain(tc.arguments);
                    ids.insert(ids.end(), arids.begin(), arids.end());
                }
                ids.push_back(ID_EOS);
            } else if (m.role == "tool") {
                ids.push_back(ID_TOOL_RESULTS);
                auto trids = encode_plain(m.content);
                ids.insert(ids.end(), trids.begin(), trids.end());
                ids.push_back(ID_TOOL_RESULTS_END);
            } else {
                ids.push_back(ID_INST);
                auto uids = encode_plain(m.content);
                ids.insert(ids.end(), uids.begin(), uids.end());
                ids.push_back(ID_INST_END);
            }
        }
        if (reasoning_effort == "none" && !norm_msgs.empty() && norm_msgs.back().role != "assistant") {
            ids.push_back(ID_THINK);
            ids.push_back(ID_THINK_END);
        }
        return ids;
    }


    // Load Tekken v15 vocabulary directly from embedded GGUF metadata (tokenizer.ggml.tokens) — zero external tekken.json!
    bool load_from_gguf(const NcGgufDir& gguf, std::string& err) {
        const auto* toks = gguf.get_meta("tokenizer.ggml.tokens");
        if (!toks || toks->arr_str.empty()) {
            err = "missing tokenizer.ggml.tokens array in GGUF metadata";
            return false;
        }
        const auto* ttypes = gguf.get_meta("tokenizer.ggml.token_type");
        vocab_size = (int)toks->arr_str.size();

        // Build GPT-2 byte-level Unicode codepoint -> raw byte reverse map (exact bijection)
        int cp_to_byte[512];
        for (int i = 0; i < 512; ++i) cp_to_byte[i] = -1;
        bool present[256] = {};
        auto mark = [&](int b) { cp_to_byte[b] = b; present[b] = true; };
        for (int b = 33; b <= 126; ++b) mark(b);
        for (int b = 161; b <= 172; ++b) mark(b);
        for (int b = 174; b <= 255; ++b) mark(b);
        int extra = 0;
        for (int b = 0; b < 256; ++b) {
            if (!present[b]) {
                cp_to_byte[256 + extra] = b;
                ++extra;
            }
        }

        // Count leading control/special tokens (Tekken v15 has 1000)
        int n_spec = 0;
        if (ttypes && ttypes->arr_i64.size() == toks->arr_str.size()) {
            while (n_spec < vocab_size && ttypes->arr_i64[(size_t)n_spec] == 3) ++n_spec;
        }
        if (n_spec <= 0) n_spec = 1000;
        num_special_tokens = n_spec;

        id_to_bytes.assign((size_t)vocab_size, "");
        is_control.assign((size_t)vocab_size, false);
        bytes_to_rank.clear();
        bytes_to_rank.reserve((size_t)vocab_size + 16384);
        special_to_id.clear();

        for (int id = 0; id < vocab_size; ++id) {
            const std::string& raw = toks->arr_str[(size_t)id];
            bool ctrl = (id < num_special_tokens) ||
                        (ttypes && (size_t)id < ttypes->arr_i64.size() && ttypes->arr_i64[(size_t)id] == 3);
            if (ctrl) {
                id_to_bytes[(size_t)id] = raw;
                is_control[(size_t)id] = true;
                special_to_id[raw] = id;
            } else {
                // Decode UTF-8 GPT-2 byte-unicode codepoints back into exact raw bytes
                std::string dec;
                dec.reserve(raw.size());
                size_t p = 0;
                while (p < raw.size()) {
                    unsigned char c0 = (unsigned char)raw[p];
                    int cp = 0;
                    if (c0 < 0x80) {
                        cp = c0; p += 1;
                    } else if ((c0 & 0xE0) == 0xC0 && p + 1 < raw.size()) {
                        cp = ((c0 & 0x1F) << 6) | ((unsigned char)raw[p + 1] & 0x3F);
                        p += 2;
                    } else if ((c0 & 0xF0) == 0xE0 && p + 2 < raw.size()) {
                        cp = ((c0 & 0x0F) << 12) | (((unsigned char)raw[p + 1] & 0x3F) << 6) |
                             ((unsigned char)raw[p + 2] & 0x3F);
                        p += 3;
                    } else {
                        dec.push_back((char)c0);
                        p += 1;
                        continue;
                    }
                    if (cp >= 0 && cp < 512 && cp_to_byte[cp] >= 0) {
                        dec.push_back((char)cp_to_byte[cp]);
                    } else {
                        // Unexpected non-GPT2 char fallback
                        dec.push_back((char)c0);
                    }
                }
                id_to_bytes[(size_t)id] = dec;
                int rank = id - num_special_tokens;
                if (rank >= 0) bytes_to_rank[dec] = rank;
            }
        }
        return true;
    }

    // Auto-detect GGUF (file or directory) vs tekken.json directory/file
    bool load_auto(const std::string& model_path, std::string& err) {
        if (NcGgufDir::is_gguf_path(model_path)) {
            NcGgufDir gguf;
            if (!gguf.open(model_path, err)) return false;
            return load_from_gguf(gguf, err);
        }
        namespace fs = std::filesystem;
        std::error_code ec;
        if (fs::is_directory(model_path, ec)) {
            return load((fs::path(model_path) / "tekken.json").string(), err);
        }
        return load(model_path, err);
    }

    std::string decode_token(int id, bool show_special = false) const {
        if (id < 0 || id >= (int)id_to_bytes.size()) return "";
        if (id < num_special_tokens) {
            if (id == ID_THINK) return "[THINK]";
            if (id == ID_THINK_END) return "[/THINK]";
            return show_special ? id_to_bytes[(size_t)id] : "";
        }
        return id_to_bytes[(size_t)id];
    }

    std::string decode(const std::vector<int>& ids, bool show_special = false) const {
        std::string out;
        for (int id : ids) out += decode_token(id, show_special);
        return out;
    }
};

}  // namespace strata::nemochonk
