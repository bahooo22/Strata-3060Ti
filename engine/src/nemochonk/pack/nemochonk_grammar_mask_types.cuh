// pack: nemochonk_grammar_mask_types.cuh - part 01 of the nemochonk_grammar_mask split. JSON mask lexer states/types and helpers
// =============================================================================
// engine/src/nemochonk/nemochonk_grammar_mask.cpp
//
// Stage-1 JSON Schema Grammar Bitmask & Bit-Plane Pre-Filtered LM Head
// Evaluator for Strata NemoChonk.
// =============================================================================

#include "strata/nemochonk/nemochonk_grammar_mask.hpp"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace strata::nemochonk {

namespace {

enum JsonPhase : uint8_t {
    kPhaseExpectRootOpen    = 0u,
    kPhaseObjExpectKeyOrEnd = 1u,
    kPhaseObjExpectKey      = 2u,
    kPhaseObjInKey          = 3u,
    kPhaseObjExpectColon    = 4u,
    kPhaseObjExpectValue    = 5u,
    kPhaseObjAfterValue     = 6u,
    kPhaseInString          = 7u,
    kPhaseInStringEsc       = 8u,
    kPhaseInStringHex       = 9u,
    kPhaseInEnumString      = 10u,
    kPhaseInNumber          = 11u,
    kPhaseInLiteral         = 12u,
    kPhaseArrExpectElemOrEnd = 13u,
    kPhaseComplete          = 14u,
    kPhaseFailed            = 15u,
    kPhaseArrExpectElem     = 16u,
    kPhaseArrAfterElem      = 17u,
};

enum NumSubState : uint8_t {
    kNumSign      = 0u,
    kNumZero      = 1u,
    kNumIntDigits = 2u,
    kNumDot       = 3u,
    kNumFracDigits = 4u,
    kNumExpStart  = 5u,
    kNumExpSign   = 6u,
    kNumExpDigits = 7u,
};

enum LitKind : uint8_t {
    kLitTrue  = 0u,
    kLitFalse = 1u,
    kLitNull  = 2u,
};

inline constexpr uint8_t kTypeGenericAny   = 255u;
inline constexpr uint8_t kSchemaGenericObj = 255u;

inline constexpr uint8_t kFlagInGenericKey = 1u << 0;
inline constexpr uint8_t kFlagAllowFracExp = 1u << 1;

inline bool is_json_ws(uint8_t b) noexcept {
    return b == ' ' || b == '\t' || b == '\n' || b == '\r';
}

inline bool is_hex_digit(uint8_t b) noexcept {
    return (b >= '0' && b <= '9') || (b >= 'a' && b <= 'f') || (b >= 'A' && b <= 'F');
}

inline double now_us() noexcept {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double, std::micro>(clock::now().time_since_epoch()).count();
}

// -----------------------------------------------------------------------------
// Lightweight JSON Schema String Parser (`ToolDefinition::parameters_json`)
// -----------------------------------------------------------------------------
struct SJsonMember;
struct SJsonVal {
    enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
    bool                     b = false;
    std::string              s;
    std::vector<SJsonVal>    a;
    std::vector<SJsonMember> o;

    const SJsonVal* get(std::string_view k) const noexcept;
};
struct SJsonMember {
    std::string k;
    SJsonVal    v;
};
const SJsonVal* SJsonVal::get(std::string_view k) const noexcept {
    if (type != Obj) return nullptr;
    for (const auto& m : o) {
        if (m.k == k) return &m.v;
    }
    return nullptr;
}

class SJsonParser {
public:
    SJsonParser(const char* p, size_t n) noexcept : p_(p), e_(p + n) {}

    SJsonVal parse() {
        SJsonVal v = parse_val();
        skip_ws();
        return v;
    }

private:
    const char* p_;
    const char* e_;

    void skip_ws() noexcept {
        while (p_ < e_ && is_json_ws(static_cast<uint8_t>(*p_))) ++p_;
    }

    [[noreturn]] void fail(const char* msg) {
        throw std::runtime_error(std::string("JSON schema parse error: ") + msg);
    }

    std::string parse_str() {
        if (p_ >= e_ || *p_ != '"') fail("expected '\"'");
        ++p_;
        std::string out;
        while (p_ < e_ && *p_ != '"') {
            if (*p_ == '\\') {
                ++p_;
                if (p_ >= e_) fail("unterminated escape");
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
                        if (e_ - p_ < 4) fail("short \\u escape");
                        uint32_t cp = static_cast<uint32_t>(
                            std::strtoul(std::string(p_, 4).c_str(), nullptr, 16)
                        );
                        p_ += 4;
                        if (cp < 0x80u) out.push_back(static_cast<char>(cp));
                        else if (cp < 0x800u) {
                            out.push_back(static_cast<char>(0xC0u | (cp >> 6)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        } else {
                            out.push_back(static_cast<char>(0xE0u | (cp >> 12)));
                            out.push_back(static_cast<char>(0x80u | ((cp >> 6) & 0x3Fu)));
                            out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                        }
                        break;
                    }
                    default: fail("invalid escape");
                }
            } else {
                out.push_back(*p_++);
            }
        }
        if (p_ >= e_ || *p_ != '"') fail("unterminated string");
        ++p_;
        return out;
    }

    SJsonVal parse_val() {
        skip_ws();
        if (p_ >= e_) fail("unexpected EOF");
        const char c = *p_;
        if (c == '{') {
            ++p_;
            SJsonVal v;
            v.type = SJsonVal::Obj;
            skip_ws();
            if (p_ < e_ && *p_ == '}') { ++p_; return v; }
            for (;;) {
                skip_ws();
                std::string k = parse_str();
                skip_ws();
                if (p_ >= e_ || *p_ != ':') fail("expected ':'");
                ++p_;
                v.o.push_back(SJsonMember{std::move(k), parse_val()});
                skip_ws();
                if (p_ < e_ && *p_ == ',') { ++p_; continue; }
                if (p_ < e_ && *p_ == '}') { ++p_; break; }
                fail("expected ',' or '}'");
            }
            return v;
        }
        if (c == '[') {
            ++p_;
            SJsonVal v;
            v.type = SJsonVal::Arr;
            skip_ws();
            if (p_ < e_ && *p_ == ']') { ++p_; return v; }
            for (;;) {
                v.a.push_back(parse_val());
                skip_ws();
                if (p_ < e_ && *p_ == ',') { ++p_; continue; }
                if (p_ < e_ && *p_ == ']') { ++p_; break; }
                fail("expected ',' or ']'");
            }
            return v;
        }
        if (c == '"') {
            SJsonVal v;
            v.type = SJsonVal::Str;
            v.s    = parse_str();
            return v;
        }
        if (c == 't' && e_ - p_ >= 4 && std::memcmp(p_, "true", 4) == 0) {
            p_ += 4; SJsonVal v; v.type = SJsonVal::Bool; v.b = true; return v;
        }
        if (c == 'f' && e_ - p_ >= 5 && std::memcmp(p_, "false", 5) == 0) {
            p_ += 5; SJsonVal v; v.type = SJsonVal::Bool; v.b = false; return v;
        }
        if (c == 'n' && e_ - p_ >= 4 && std::memcmp(p_, "null", 4) == 0) {
            p_ += 4; return SJsonVal{};
        }
        if (c == '-' || (c >= '0' && c <= '9')) {
            if (*p_ == '-') ++p_;
            while (p_ < e_ && ((*p_ >= '0' && *p_ <= '9') || *p_ == '.' ||
                               *p_ == 'e' || *p_ == 'E' || *p_ == '+' || *p_ == '-')) {
                ++p_;
            }
            SJsonVal v;
            v.type = SJsonVal::Num;
            return v;
        }
        fail("unexpected token");
    }
};

JsonPropType parse_prop_type_str(std::string_view t) noexcept {
    if (t == "number")  return JsonPropType::Number;
    if (t == "integer") return JsonPropType::Integer;
    if (t == "boolean") return JsonPropType::Boolean;
    if (t == "null")    return JsonPropType::Null;
    if (t == "array")   return JsonPropType::Array;
    if (t == "object")  return JsonPropType::Object;
    return JsonPropType::String;
}

JsonSchemaProperty build_prop_from_json(
    const std::string& name,
    const SJsonVal&    node,
    bool               is_req,
    bool               ordered
) {
    JsonSchemaProperty prop{};
    prop.name     = name;
    prop.required = is_req;

    if (const SJsonVal* en = node.get("enum")) {
        if (en->type == SJsonVal::Arr && !en->a.empty()) {
            prop.type = JsonPropType::Enum;
            for (const auto& item : en->a) {
                if (item.type == SJsonVal::Str) prop.enum_values.push_back(item.s);
            }
            if (!prop.enum_values.empty()) return prop;
        }
    }

    if (const SJsonVal* tp = node.get("type")) {
        if (tp->type == SJsonVal::Str) {
            prop.type = parse_prop_type_str(tp->s);
        }
    }

    if (prop.type == JsonPropType::Array) {
        if (const SJsonVal* items = node.get("items")) {
            if (const SJsonVal* itp = items->get("type")) {
                if (itp->type == SJsonVal::Str) {
                    prop.array_item_type = parse_prop_type_str(itp->s);
                }
            }
            if (prop.array_item_type == JsonPropType::Object) {
                if (const SJsonVal* subp = items->get("properties")) {
                    if (subp->type == SJsonVal::Obj) {
                        std::vector<std::string> req_names;
                        if (const SJsonVal* rq = items->get("required")) {
                            if (rq->type == SJsonVal::Arr) {
                                for (const auto& r : rq->a) {
                                    if (r.type == SJsonVal::Str) req_names.push_back(r.s);
                                }
                            }
                        }
                        for (const auto& m : subp->o) {
                            const bool r = std::find(req_names.begin(), req_names.end(), m.k) != req_names.end();
                            prop.nested_properties.push_back(
                                build_prop_from_json(m.k, m.v, r, ordered)
                            );
                        }
                    }
                }
            }
        }
    } else if (prop.type == JsonPropType::Object) {
        if (const SJsonVal* subp = node.get("properties")) {
            if (subp->type == SJsonVal::Obj) {
                std::vector<std::string> req_names;
                if (const SJsonVal* rq = node.get("required")) {
                    if (rq->type == SJsonVal::Arr) {
                        for (const auto& r : rq->a) {
                            if (r.type == SJsonVal::Str) req_names.push_back(r.s);
                        }
                    }
                }
                for (const auto& m : subp->o) {
                    const bool r = std::find(req_names.begin(), req_names.end(), m.k) != req_names.end();
                    prop.nested_properties.push_back(
                        build_prop_from_json(m.k, m.v, r, ordered)
                    );
                }
            }
        }
    }
    return prop;
}

} // namespace

// -----------------------------------------------------------------------------
// `JsonSchemaGrammarMask` Compilation & Vocabulary Pre-Indexing
