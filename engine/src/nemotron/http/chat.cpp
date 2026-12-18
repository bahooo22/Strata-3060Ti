// http: chat - render_chat, utf8_complete and utf8_clean definitions.
#include "http/chat.hpp"

#include <string>

namespace strata::nemotron {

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

}  // namespace strata::nemotron

