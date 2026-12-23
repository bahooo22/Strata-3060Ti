// pack: nemochonk_pack_verify_schema.cuh - part 02 of the nemochonk_pack_verifier split. JSON parser/values, zstd section0, part validation
// -----------------------------------------------------------------------------
struct JsonMember;

struct JsonValue {
    enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
    bool                    b      = false;
    double                  num    = 0.0;
    int64_t                 i64    = 0;
    bool                    is_int = false;
    std::string             s;
    std::vector<JsonValue>  a;
    std::vector<JsonMember> o;

    const JsonValue* get(const char* key) const noexcept;
    uint64_t as_u64(uint64_t def = 0) const noexcept {
        if (type != Num) return def;
        if (is_int) return i64 >= 0 ? static_cast<uint64_t>(i64) : def;
        return (num >= 0.0 && num < 1.8e19) ? static_cast<uint64_t>(num) : def;
    }
};

struct JsonMember {
    std::string key;
    JsonValue   val;
    JsonMember(std::string k, JsonValue v) : key(std::move(k)), val(std::move(v)) {}
};

const JsonValue* JsonValue::get(const char* key) const noexcept {
    if (type != Obj) {
        return nullptr;
    }
    for (const auto& m : o) {
        if (m.key == key) {
            return &m.val;
        }
    }
    return nullptr;
}

class JsonParser {
public:
    JsonParser(const char* p, size_t n) : p_(p), e_(p + n) {}

    JsonValue parse() {
        JsonValue v = parse_value();
        skip_ws();
        if (p_ != e_) {
            fail("trailing characters after JSON root");
        }
        return v;
    }

private:
    const char* p_;
    const char* e_;

    void skip_ws() noexcept {
        while (p_ < e_ && (*p_ == ' ' || *p_ == '\t' || *p_ == '\r' || *p_ == '\n')) {
            ++p_;
        }
    }

    [[noreturn]] void fail(const char* msg) {
        throw std::runtime_error(std::string("Section 0 manifest JSON parse error: ") + msg);
    }

    JsonValue parse_value() {
        skip_ws();
        if (p_ >= e_) fail("unexpected EOF");
        const char c = *p_;
        if (c == '{') return parse_object();
        if (c == '[') return parse_array();
        if (c == '"') {
            JsonValue v;
            v.type = JsonValue::Str;
            v.s    = parse_string();
            return v;
        }
        if (c == 't') {
            if (e_ - p_ < 4 || std::memcmp(p_, "true", 4) != 0) fail("invalid literal");
            p_ += 4;
            JsonValue v;
            v.type = JsonValue::Bool;
            v.b    = true;
            return v;
        }
        if (c == 'f') {
            if (e_ - p_ < 5 || std::memcmp(p_, "false", 5) != 0) fail("invalid literal");
            p_ += 5;
            JsonValue v;
            v.type = JsonValue::Bool;
            v.b    = false;
            return v;
        }
        if (c == 'n') {
            if (e_ - p_ < 4 || std::memcmp(p_, "null", 4) != 0) fail("invalid literal");
            p_ += 4;
            return JsonValue{};
        }
        return parse_number();
    }

    JsonValue parse_number() {
        const char* start = p_;
        bool is_int = true;
        if (*p_ == '-') {
            ++p_;
        }
        while (p_ < e_ && ((*p_ >= '0' && *p_ <= '9') || *p_ == '.' || *p_ == 'e' ||
                           *p_ == 'E' || *p_ == '+' || *p_ == '-')) {
            if (*p_ == '.' || *p_ == 'e' || *p_ == 'E') {
                is_int = false;
            }
            ++p_;
        }
        if (p_ == start) fail("bad number");
        std::string tmp(start, static_cast<size_t>(p_ - start));
        JsonValue v;
        v.type   = JsonValue::Num;
        v.num    = std::strtod(tmp.c_str(), nullptr);
        v.is_int = is_int;
        if (is_int) {
            v.i64 = std::strtoll(tmp.c_str(), nullptr, 10);
        }
        return v;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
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

    std::string parse_string() {
        ++p_;
        std::string out;
        while (p_ < e_ && *p_ != '"') {
            if (*p_ == '\\') {
                ++p_;
                if (p_ >= e_) fail("unterminated escape");
                const char c = *p_++;
                switch (c) {
                    case 'n':  out.push_back('\n'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case '/':  out.push_back('/'); break;
                    case '\\': out.push_back('\\'); break;
                    case '"':  out.push_back('"'); break;
                    case 'u': {
                        if (e_ - p_ < 4) fail("short unicode escape");
                        uint32_t cp = static_cast<uint32_t>(
                            std::strtoul(std::string(p_, 4).c_str(), nullptr, 16));
                        p_ += 4;
                        if (cp >= 0xD800u && cp < 0xDC00u && e_ - p_ >= 6 && p_[0] == '\\' && p_[1] == 'u') {
                            const uint32_t lo = static_cast<uint32_t>(
                                std::strtoul(std::string(p_ + 2, 4).c_str(), nullptr, 16));
                            p_ += 6;
                            cp = 0x10000u + ((cp - 0xD800u) << 10) + (lo - 0xDC00u);
                        }
                        append_utf8(out, cp);
                        break;
                    }
                    default:
                        fail("unknown escape");
                }
            } else {
                const char* s = p_;
                while (p_ < e_ && *p_ != '"' && *p_ != '\\') {
                    ++p_;
                }
                out.append(s, static_cast<size_t>(p_ - s));
            }
        }
        if (p_ >= e_) fail("unterminated string");
        ++p_;
        return out;
    }

    JsonValue parse_array() {
        ++p_;
        JsonValue v;
        v.type = JsonValue::Arr;
        skip_ws();
        if (p_ < e_ && *p_ == ']') {
            ++p_;
            return v;
        }
        for (;;) {
            v.a.push_back(parse_value());
            skip_ws();
            if (p_ < e_ && *p_ == ',') {
                ++p_;
                continue;
            }
            if (p_ < e_ && *p_ == ']') {
                ++p_;
                break;
            }
            fail("expected ',' or ']'");
        }
        return v;
    }

    JsonValue parse_object() {
        ++p_;
        JsonValue v;
        v.type = JsonValue::Obj;
        skip_ws();
        if (p_ < e_ && *p_ == '}') {
            ++p_;
            return v;
        }
        for (;;) {
            skip_ws();
            if (p_ >= e_ || *p_ != '"') fail("expected object key");
            std::string key = parse_string();
            skip_ws();
            if (p_ >= e_ || *p_ != ':') fail("expected ':'");
            ++p_;
            v.o.emplace_back(std::move(key), parse_value());
            skip_ws();
            if (p_ < e_ && *p_ == ',') {
                ++p_;
                continue;
            }
            if (p_ < e_ && *p_ == '}') {
                ++p_;
                break;
            }
            fail("expected ',' or '}'");
        }
        return v;
    }
};

bool decompress_zstd_section0(
    const std::vector<uint8_t>& raw,
    std::string&                json_out,
    std::string&                err
) {
    if (raw.empty()) {
        err = "Section 0 manifest is empty";
        return false;
    }
    const uint8_t* ptr = raw.data();
    size_t         rem = raw.size();
    while (rem >= 4u) {
        uint32_t magic = 0u;
        std::memcpy(&magic, ptr, sizeof(uint32_t));
        const size_t fsz = ZSTD_findFrameCompressedSize(ptr, rem);
        if (ZSTD_isError(fsz) || fsz == 0u || fsz > rem) {
            err = std::string("Section 0 ZSTD framing error: ") + ZSTD_getErrorName(fsz);
            return false;
        }
        if ((magic & ZSTD_MAGIC_SKIPPABLE_MASK) == ZSTD_MAGIC_SKIPPABLE_START) {
            ptr += fsz;
            rem -= fsz;
            continue;
        }
        const unsigned long long rsize = ZSTD_getFrameContentSize(ptr, fsz);
        if (rsize == ZSTD_CONTENTSIZE_ERROR) {
            err = "Section 0 manifest is not valid ZSTD";
            return false;
        }
        if (rsize != ZSTD_CONTENTSIZE_UNKNOWN) {
            if (rsize > (256ull << 20)) {
                err = "Section 0 decompressed size exceeds 256 MiB limit";
                return false;
            }
            json_out.resize(static_cast<size_t>(rsize));
            const size_t dsize = ZSTD_decompress(json_out.data(), json_out.size(), ptr, fsz);
            if (ZSTD_isError(dsize)) {
                err = std::string("Section 0 ZSTD_decompress failed: ") + ZSTD_getErrorName(dsize);
                return false;
            }
            json_out.resize(dsize);
            return true;
        }

        ZSTD_DCtx* dctx = ZSTD_createDCtx();
        if (!dctx) {
            err = "Failed to allocate ZSTD_DCtx";
            return false;
        }
        ZSTD_inBuffer in_buf{ptr, fsz, 0u};
        std::vector<char> chunk(1u << 18);
        json_out.clear();
        while (in_buf.pos < in_buf.size) {
            ZSTD_outBuffer out_buf{chunk.data(), chunk.size(), 0u};
            const size_t ret = ZSTD_decompressStream(dctx, &out_buf, &in_buf);
            if (ZSTD_isError(ret)) {
                err = std::string("Section 0 ZSTD_decompressStream failed: ") + ZSTD_getErrorName(ret);
                ZSTD_freeDCtx(dctx);
                return false;
            }
            json_out.append(chunk.data(), out_buf.pos);
            if (json_out.size() > (256u << 20)) {
                err = "Section 0 streamed manifest exceeds 256 MiB limit";
                ZSTD_freeDCtx(dctx);
                return false;
            }
        }
        ZSTD_freeDCtx(dctx);
        return true;
    }
    err = "Section 0 contains only skippable frames and no ZSTD manifest payload";
    return false;
}

struct PartValidation {
    std::string         path;
    uint32_t            part_index = 0u;
    uint64_t            file_size  = 0ull;
    StrataFileHeaderV12 hdr{};
    UniqueFile          fp;
};

bool validate_part_header_16k(
    const std::string& path,
    PartValidation&    out,
    std::string&       err
) {
    std::error_code ec;
    if (!fs::exists(path, ec) || !fs::is_regular_file(path, ec)) {
        err = "Missing or non-regular .strata file '" + path + "'";
        return false;
    }
    UniqueFile fp(std::fopen(path.c_str(), "rb"));
    if (!fp) {
        err = "Failed to open .strata file '" + path + "'";
        return false;
    }
    const uint64_t fsz = query_file_size(fp.get());
    if (fsz < sizeof(StrataFileHeaderV12)) {
        err = "Truncated .strata file '" + path + "' (" + std::to_string(fsz) + " < 16384 B header)";
        return false;
    }
    if ((fsz % kPageAlignBytes) != 0ull) {
        err = "File size " + std::to_string(fsz) + " B is not 16 KiB (16384 B) aligned in '" + path + "'";
        return false;
    }

    StrataFileHeaderV12 hdr{};
    if (!read_exact_at(fp.get(), 0ull, &hdr, sizeof(hdr), err)) {
        return false;
    }
    if (std::memcmp(hdr.magic, kStrataMagicV12, sizeof(kStrataMagicV12)) != 0) {
        err = "Invalid .strata magic in '" + path + "' (expected STRATA\\0\\x01)";
        return false;
    }
    if (hdr.num_sections != 6u) {
        err = "Invalid num_sections=" + std::to_string(hdr.num_sections) + " in '" + path + "'";
        return false;
    }
    if (hdr.tile_layout_id >= 4096u) {
        err = "Invalid tile_layout_id=" + std::to_string(hdr.tile_layout_id) +
              " (expected 16 KiB v1.2 section table at 0x20) in '" + path + "'";
        return false;
    }
    if (!is_supported_profile(hdr.profile)) {
        err = "Unsupported .strata profile=" + std::to_string(hdr.profile) +
              " (expected 0=TieredCore, 1=UnifiedCore, 3=VisionShard, 4=DrafterShard) in '" + path + "'";
        return false;
    }

    struct Range {
        uint64_t off;
        uint64_t end;
        uint32_t id;
    };
    std::vector<Range> ranges;
    ranges.reserve(6);

    for (uint32_t s = 0u; s < 6u; ++s) {
        const StrataSectionEntryV12& sec = hdr.sections[s];
        if (sec.section_id != s) {
            err = "Section table entry " + std::to_string(s) + " has mismatched section_id=" +
                  std::to_string(sec.section_id) + " in '" + path + "'";
            return false;
        }
        if (sec.byte_length == 0ull) {
            continue;
        }
        if ((sec.file_offset % kPageAlignBytes) != 0ull) {
            err = "Section " + std::to_string(s) + " file_offset=" + std::to_string(sec.file_offset) +
                  " is not 16 KiB aligned in '" + path + "'";
            return false;
        }
        if ((sec.byte_length % kPageAlignBytes) != 0ull) {
            err = "Section " + std::to_string(s) + " byte_length=" + std::to_string(sec.byte_length) +
                  " is not 16 KiB aligned in '" + path + "'";
            return false;
        }
        if (sec.file_offset < sizeof(StrataFileHeaderV12) ||
            sec.file_offset > fsz ||
            sec.byte_length > (fsz - sec.file_offset)) {
            err = "Section " + std::to_string(s) + " bounds [" + std::to_string(sec.file_offset) +
                  ", +" + std::to_string(sec.byte_length) + ") exceed file_size=" +
                  std::to_string(fsz) + " in '" + path + "'";
            return false;
        }
        ranges.push_back(Range{sec.file_offset, sec.file_offset + sec.byte_length, s});
    }

    if (ranges.empty()) {
        err = "All 6 sections are empty in '" + path + "'";
        return false;
    }

    std::sort(ranges.begin(), ranges.end(), [](const Range& a, const Range& b) {
        return a.off < b.off;
    });
    for (size_t i = 1u; i < ranges.size(); ++i) {
        if (ranges[i].off < ranges[i - 1u].end) {
            err = "Sections " + std::to_string(ranges[i - 1u].id) + " and " +
                  std::to_string(ranges[i].id) + " overlap in '" + path + "'";
            return false;
        }
    }

    out.path       = path;
    out.part_index = (hdr.part_count > 1u) ? hdr.part_index : (hdr.part_index == 0u ? 1u : hdr.part_index);
    out.file_size  = fsz;
    out.hdr        = hdr;
    out.fp         = std::move(fp);
    return true;
}

// What a pack is, from header profile + manifest architecture. The real release packs use
// the `nemochonk_mistral5_*` / `nemochonk_pixtral_*` tags; the synthetic CTest fixtures use the
// older `nemochonk_*_v31` tags. The real DMTP5 pack is header profile 0 (not 4).
enum class PackKind { Unknown, Core, Drafter, Vision };

struct ArchRule {
    uint16_t    profile;
    const char* arch;
    PackKind    kind;
    bool        real;
};

constexpr ArchRule kArchRules[] = {
    {0u, "nemochonk_mistral5_nano_95b_a7b",       PackKind::Core,    true},
    {1u, "nemochonk_mistral5_nano_95b_a7b",       PackKind::Core,    true},
    {0u, "nemochonk_mistral5_nano_95b_a7b_dmtp5", PackKind::Drafter, true},
    {4u, "nemochonk_mistral5_nano_95b_a7b_dmtp5", PackKind::Drafter, true},
    {3u, "nemochonk_pixtral_vision_30l",          PackKind::Vision,  true},
    {0u, "nemochonk_nano_v31",                    PackKind::Core,    false},
    {1u, "nemochonk_nano_v31",                    PackKind::Core,    false},
    {3u, "nemochonk_vision_v31",                  PackKind::Vision,  false},
    {4u, "nemochonk_dmtp5_v31",                   PackKind::Drafter, false},
};

const ArchRule* find_arch_rule(uint16_t profile, const std::string& arch) noexcept {
    for (const auto& r : kArchRules) {
        if (r.profile == profile && arch == r.arch) return &r;
    }
    return nullptr;
}

std::string accepted_archs_for_profile(uint16_t profile) {
    std::string out;
    for (const auto& r : kArchRules) {
        if (r.profile != profile) continue;
        if (!out.empty()) out += "' or '";
        out += r.arch;
    }
    return out;
}

uint64_t align_16k(uint64_t v) noexcept {
    return ((v + kPageAlignBytes - 1ull) / kPageAlignBytes) * kPageAlignBytes;
}

const JsonValue* find_manifest_key(const JsonValue& root, const char* key) noexcept {
    const JsonValue* mc       = root.get("model_config");
    const JsonValue* cfg_obj  = root.get("config");
    const JsonValue* text_cfg = (cfg_obj != nullptr) ? cfg_obj->get("text_config") : nullptr;
    if (mc)       { if (const JsonValue* v = mc->get(key)) return v; }
    if (text_cfg) { if (const JsonValue* v = text_cfg->get(key)) return v; }
    if (cfg_obj)  { if (const JsonValue* v = cfg_obj->get(key)) return v; }
    return root.get(key);
}

bool extract_manifest_arch(const JsonValue& root, std::string& arch_out) {
    const JsonValue* v = find_manifest_key(root, "arch");
    if (!v) v = find_manifest_key(root, "architecture");
    if (!v || v->type != JsonValue::Str || v->s.empty()) {
        return false;
    }
    arch_out = v->s;
    return true;
}

} // namespace

// -----------------------------------------------------------------------------
// Static SHA-256 & Profile Helpers
// -----------------------------------------------------------------------------
const char* NemoChonkPackVerifier::profile_name(uint16_t profile) noexcept {
    switch (profile) {
        case 0u: return "TieredCore";
        case 1u: return "UnifiedCore";
        case 3u: return "VisionShard";
        case 4u: return "DrafterShard";
        default: return "Unknown";
    }
}

std::array<uint8_t, 32> NemoChonkPackVerifier::sha256_bytes(const void* data, size_t len) noexcept {
    Sha256 h;
    h.update(data, len);
    return h.final();
}

std::string NemoChonkPackVerifier::bytes_to_hex(const uint8_t* data, size_t len) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.resize(len * 2u);
    for (size_t i = 0u; i < len; ++i) {
        const uint8_t b = data[i];
        out[i * 2u + 0u] = kHex[(b >> 4) & 0x0Fu];
        out[i * 2u + 1u] = kHex[b & 0x0Fu];
    }
    return out;
}

std::string NemoChonkPackVerifier::sha256_hex(const void* data, size_t len) {
    const auto d = sha256_bytes(data, len);
    return bytes_to_hex(d.data(), d.size());
}

// -----------------------------------------------------------------------------
// PackAuditReport Serialization
