// http: chat - ChatML rendering and UTF-8 sanitation for the HTTP server.
#pragma once

#include <cstddef>
#include <string>

#include "http/json.hpp"

namespace strata::nemotron {

std::string render_chat(const JV& messages, bool add_gen_prompt);
size_t utf8_complete(const std::string& s);
std::string utf8_clean(const std::string& s);

}  // namespace strata::nemotron

