// pack: nemochonk_file_layout.cuh - part 01 of the nemochonk_file split. pack file geometry: header frame, multipart suffix, part paths, exact reads
// =============================================================================
// engine/src/nemochonk/nemochonk_file.cpp
//
// `.strata v1.2` & multi-part pack container reader, ZSTD Section 0 manifest
// decoder, Section 5 `"STCHK31\0"` golden self-check verifier, Section 3/4
// expert slab reader, and `--gpu-plan` dry-run memory planner.
// =============================================================================

#include "strata/nemochonk/nemochonk_file.hpp"

#include "zstd.h"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <mutex>
#include <numeric>
#include <sstream>
#include <stdexcept>

#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

namespace strata::nemochonk {

struct NemoChonkPackReader::PartFile {
    std::FILE*          fp        = nullptr;
    uint64_t            file_size = 0;
    StrataFileHeaderV12 hdr{};
    mutable std::mutex  io_mu;

    ~PartFile() {
        if (fp) {
            std::fclose(fp);
            fp = nullptr;
        }
    }
};

namespace {

uint64_t query_file_size(std::FILE* fp) noexcept {
    if (!fp) {
        return 0;
    }
#if defined(_WIN32)
    const __int64 cur = _ftelli64(fp);
    if (cur < 0 || _fseeki64(fp, 0, SEEK_END) != 0) {
        return 0;
    }
    const __int64 end = _ftelli64(fp);
    _fseeki64(fp, cur, SEEK_SET);
    return (end > 0) ? static_cast<uint64_t>(end) : 0;
#else
    const off_t cur = ftello(fp);
    if (cur < 0 || fseeko(fp, 0, SEEK_END) != 0) {
        return 0;
    }
    const off_t end = ftello(fp);
    fseeko(fp, cur, SEEK_SET);
    return (end > 0) ? static_cast<uint64_t>(end) : 0;
#endif
}

bool read_part_exact(
    std::FILE*   fp,
    std::mutex&  mu,
    uint64_t     offset,
    void*        dst,
    size_t       bytes,
    std::string& err
) {
    if (!fp) {
        err = "Part file handle is null";
        return false;
    }
    if (bytes == 0u) {
        return true;
    }
#if defined(__unix__) || defined(__APPLE__)
    (void)mu;
    const int fd = fileno(fp);
    uint8_t* out = static_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < bytes) {
        const ssize_t n = ::pread(fd, out + done, bytes - done, static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) {
                continue;
            }
            err = "pread failed at offset " + std::to_string(offset + done) + ": " + std::strerror(errno);
            return false;
        }
        if (n == 0) {
            err = "Unexpected EOF reading .strata file at offset " + std::to_string(offset + done);
            return false;
        }
        done += static_cast<size_t>(n);
    }
    return true;
#else
    std::lock_guard<std::mutex> lk(mu);
#if defined(_WIN32)
    if (_fseeki64(fp, static_cast<__int64>(offset), SEEK_SET) != 0) {
#else
    if (fseeko(fp, static_cast<off_t>(offset), SEEK_SET) != 0) {
#endif
        err = "Seek failed at offset " + std::to_string(offset);
        return false;
    }
    if (std::fread(dst, 1, bytes, fp) != bytes) {
        err = "Short read at offset " + std::to_string(offset) + " (" + std::to_string(bytes) + " B)";
        return false;
    }
    return true;
#endif
}

bool validate_header_frame(
    const StrataFileHeaderV12& hdr,
    uint64_t                   file_size,
    const std::string&         path,
    std::string&               err
) {
    if (std::memcmp(hdr.magic, kStrataMagicV12, sizeof(kStrataMagicV12)) != 0) {
        err = "Invalid .strata magic in '" + path + "' (expected STRATA\\0\\x01)";
        return false;
    }
    if (hdr.num_sections != 6u) {
        err = "Unexpected .strata num_sections=" + std::to_string(hdr.num_sections) + " in '" + path + "'";
        return false;
    }
    if (hdr.tile_layout_id >= 4096u) {
        err = "Unsupported .strata header layout (expected 16 KiB v1.2 table at 0x20) in '" + path + "'";
        return false;
    }

    struct Range {
        uint64_t off;
        uint64_t end;
        uint32_t id;
    };
    std::vector<Range> ranges;
    ranges.reserve(6);

    for (uint32_t s = 0; s < 6u; ++s) {
        const StrataSectionEntryV12& sec = hdr.sections[s];
        if (sec.section_id != s) {
            err = "Section entry " + std::to_string(s) + " has mismatched section_id=" +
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
            sec.file_offset + sec.byte_length < sec.file_offset) {
            err = "Section " + std::to_string(s) + " has invalid offset/length in '" + path + "'";
            return false;
        }
        if (file_size != 0ull && sec.file_offset + sec.byte_length > file_size) {
            err = "Truncated .strata file '" + path + "': section " + std::to_string(s) +
                  " ends at " + std::to_string(sec.file_offset + sec.byte_length) +
                  " beyond file size " + std::to_string(file_size);
            return false;
        }
        ranges.push_back(Range{sec.file_offset, sec.file_offset + sec.byte_length, s});
    }

    std::sort(ranges.begin(), ranges.end(), [](const Range& a, const Range& b) {
        return a.off < b.off;
    });
    for (size_t i = 1; i < ranges.size(); ++i) {
        if (ranges[i].off < ranges[i - 1].end) {
            err = "Sections " + std::to_string(ranges[i - 1].id) + " and " +
                  std::to_string(ranges[i].id) + " overlap in '" + path + "'";
            return false;
        }
    }
    return true;
}

bool parse_multipart_suffix(
    const std::string& path,
    std::string&       prefix_out,
    uint32_t&          part_num_out,
    int&               digit_width_out
) {
    static constexpr const char kExt[] = ".strata";
    constexpr size_t kExtLen = 7u;
    if (path.size() < kExtLen + 3u) {
        return false;
    }
    if (path.compare(path.size() - kExtLen, kExtLen, kExt) != 0) {
        return false;
    }
    const size_t digits_end = path.size() - kExtLen;
    size_t pos = digits_end;
    while (pos > 0 && std::isdigit(static_cast<unsigned char>(path[pos - 1])) != 0) {
        --pos;
    }
    if (pos == digits_end || pos == 0 || path[pos - 1] != '-') {
        return false;
    }
    const int width = static_cast<int>(digits_end - pos);
    if (width < 2 || width > 6) {
        return false;
    }
    const uint64_t val = std::strtoull(path.substr(pos, static_cast<size_t>(width)).c_str(), nullptr, 10);
    if (val == 0 || val > 65535ull) {
        return false;
    }
    prefix_out      = path.substr(0, pos);
    part_num_out    = static_cast<uint32_t>(val);
    digit_width_out = width;
    return true;
}

std::string format_part_path(const std::string& prefix, uint32_t part_num, int width) {
    char buf[16]{};
    std::snprintf(buf, sizeof(buf), "%0*u", width, part_num);
    return prefix + buf + ".strata";
}

// -----------------------------------------------------------------------------
// Lightweight Self-Contained JSON DOM Parser for Section 0 Manifest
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
    int64_t as_i64(int64_t def = 0) const noexcept {
        if (type != Num) return def;
        return is_int ? i64 : static_cast<int64_t>(num);
    }
    uint64_t as_u64(uint64_t def = 0) const noexcept {
        if (type != Num) return def;
        const int64_t v = as_i64(0);
        return (v >= 0) ? static_cast<uint64_t>(v) : def;
    }
    double as_f64(double def = 0.0) const noexcept { return (type == Num) ? num : def; }
    bool as_bool(bool def = false) const noexcept {
        if (type == Bool) return b;
        if (type == Num) return as_i64(0) != 0;
        return def;
    }
    const std::string& as_str() const noexcept { return s; }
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
        throw std::runtime_error(std::string("Manifest JSON parse error: ") + msg);
    }

    JsonValue parse_value() {
        skip_ws();
        if (p_ >= e_) {
            fail("unexpected EOF");
        }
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
        if (p_ == start) {
            fail("bad number");
        }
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
        ++p_; // skip opening '"'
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
                        uint32_t cp = static_cast<uint32_t>(std::strtoul(std::string(p_, 4).c_str(), nullptr, 16));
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
        if (p_ >= e_) {
            fail("unterminated string");
        }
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
            fail("expected ',' or ']' in array");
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
            if (p_ >= e_ || *p_ != '"') {
                fail("expected object key");
            }
            std::string key = parse_string();
            skip_ws();
            if (p_ >= e_ || *p_ != ':') {
                fail("expected ':' in object");
            }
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
            fail("expected ',' or '}' in object");
        }
        return v;
    }
};

uint8_t parse_codec_id_from_obj(const JsonValue& obj) noexcept {
    if (const JsonValue* cid = obj.get("code_id")) {
        if (cid->type == JsonValue::Num) {
            return static_cast<uint8_t>(cid->as_u64(CODEC_NONE));
        }
    }
    const JsonValue* fmt = obj.get("format");
    if (!fmt) fmt = obj.get("dtype");
    if (!fmt) fmt = obj.get("codec");
    if (!fmt || fmt->type != JsonValue::Str) {
        return CODEC_NONE;
    }
    const std::string& s = fmt->as_str();
    if (s == "MXFP4" || s == "mxfp4")     return CODEC_MXFP4;
    if (s == "S2_E8P" || s == "s2_e8p")   return CODEC_S2_E8P;
    if (s == "S1_5" || s == "S1.5")       return CODEC_S1_5;
    if (s == "S2_K" || s == "s2_k")       return CODEC_S2_K;
    if (s == "S3_K" || s == "s3_k")       return CODEC_S3_K;
    if (s == "S4_K" || s == "s4_k")       return CODEC_S4_K;
    if (s == "S5_K" || s == "s5_k")       return CODEC_S5_K;
    if (s == "S6_K" || s == "s6_k")       return CODEC_S6_K;
    if (s == "S8_K" || s == "s8_k")       return CODEC_S8_K;
    if (s == "BF16" || s == "bf16")       return CODEC_BF16;
    if (s == "F32" || s == "f32")         return CODEC_F32;
    if (s == "I32" || s == "i32")         return CODEC_I32;
    if (s == "I16" || s == "i16")         return CODEC_I16;
    if (s == "U16" || s == "u16" || s == "F16" || s == "fp16") return CODEC_U16;
    if (s == "U8" || s == "u8" || s == "I8" || s == "i8")     return CODEC_U8;
    return CODEC_NONE;
}

void parse_shape_full(const JsonValue* shp, std::vector<uint64_t>& out) {
    out.clear();
    if (!shp || shp->type != JsonValue::Arr) {
        return;
    }
    out.reserve(shp->a.size());
    for (const auto& d : shp->a) {
        out.push_back(d.as_u64(0));
    }
}

// Splits `layers.<lid>.<suffix>` / `model.layers.<lid>.<suffix>` / `mtp_layers.<lid>.<suffix>`.
// `stem_out` is "layers" or "mtp_layers" (the `model.` prefix is dropped).
bool split_layer_tensor_name(
    const std::string& name,
    std::string&       stem_out,
    uint32_t&          lid_out,
    std::string&       suffix_out
) {
    std::string n = name;
    if (n.rfind("model.", 0) == 0) {
        n = n.substr(6u);
    }
    size_t pos = 0;
    if (n.rfind("layers.", 0) == 0) {
        stem_out = "layers";
        pos = 7u;
    } else if (n.rfind("mtp_layers.", 0) == 0) {
        stem_out = "mtp_layers";
        pos = 11u;
    } else {
        return false;
    }
    const size_t dot = n.find('.', pos);
    if (dot == std::string::npos || dot == pos || dot - pos > 6u) {
        return false;
    }
    uint32_t lid = 0;
    for (size_t i = pos; i < dot; ++i) {
        if (n[i] < '0' || n[i] > '9') {
            return false;
        }
        lid = lid * 10u + static_cast<uint32_t>(n[i] - '0');
    }
    lid_out    = lid;
    suffix_out = n.substr(dot + 1u);
    return true;
}

