// pack: nemochonk_pack_verify_io.cuh - part 01 of the nemochonk_pack_verifier split. pack verify I/O: sha256, file reads, streamed range hash
// =============================================================================
// engine/src/nemochonk/nemochonk_pack_verifier.cpp
//
// First-party C++20 `.strata v1.2 / v3.1` Zero-Day Pack Auditor supporting all
// four NemoChonk-Nano-95B-A7B release shard profiles (`TieredCore`,
// `UnifiedCore`, `VisionShard`, `DrafterShard`), self-contained streaming
// SHA-256 verification, 16 KiB alignment checks, multi-part header checks,
// Section-0 ZSTD manifest checks, Section-3/4 expert slab + STRP validation,
// DMTP-5 header validation, and Section-5 `"STCHK31\0"` golden self-check.
// =============================================================================

#include "strata/nemochonk/nemochonk_pack_verifier.hpp"

#include "strata/nemochonk/nemochonk_codecs.hpp"
#include "zstd.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iomanip>
#include <sstream>
#include <stdexcept>
#include <unordered_set>

namespace fs = std::filesystem;

namespace strata::nemochonk {
namespace {

// -----------------------------------------------------------------------------
// 1. Self-Contained FIPS 180-4 SHA-256 (Zero OpenSSL Dependency)
// -----------------------------------------------------------------------------
class Sha256 {
public:
    Sha256() noexcept { reset(); }

    void reset() noexcept {
        state_ = {
            0x6A09E667u, 0xBB67AE85u, 0x3C6EF372u, 0xA54FF53Au,
            0x510E527Fu, 0x9B05688Cu, 0x1F83D9ABu, 0x5BE0CD19u
        };
        total_bytes_ = 0ull;
        buf_len_     = 0u;
    }

    void update(const void* data, size_t len) noexcept {
        if (!data || len == 0u) {
            return;
        }
        const uint8_t* p = static_cast<const uint8_t*>(data);
        total_bytes_ += static_cast<uint64_t>(len);

        if (buf_len_ > 0u) {
            const size_t take = std::min(len, size_t{64u} - buf_len_);
            std::memcpy(buf_.data() + buf_len_, p, take);
            buf_len_ += take;
            p += take;
            len -= take;
            if (buf_len_ == 64u) {
                transform(buf_.data());
                buf_len_ = 0u;
            }
        }

        while (len >= 64u) {
            transform(p);
            p += 64u;
            len -= 64u;
        }

        if (len > 0u) {
            std::memcpy(buf_.data(), p, len);
            buf_len_ = len;
        }
    }

    std::array<uint8_t, 32> final() noexcept {
        buf_[buf_len_++] = 0x80u;
        if (buf_len_ > 56u) {
            if (buf_len_ < 64u) {
                std::memset(buf_.data() + buf_len_, 0, 64u - buf_len_);
            }
            transform(buf_.data());
            buf_len_ = 0u;
        }
        if (buf_len_ < 56u) {
            std::memset(buf_.data() + buf_len_, 0, 56u - buf_len_);
        }

        const uint64_t bit_len = total_bytes_ * 8ull;
        for (int i = 0; i < 8; ++i) {
            buf_[56u + static_cast<size_t>(i)] =
                static_cast<uint8_t>((bit_len >> (56 - i * 8)) & 0xFFu);
        }
        transform(buf_.data());

        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i) {
            out[static_cast<size_t>(i * 4 + 0)] = static_cast<uint8_t>((state_[static_cast<size_t>(i)] >> 24) & 0xFFu);
            out[static_cast<size_t>(i * 4 + 1)] = static_cast<uint8_t>((state_[static_cast<size_t>(i)] >> 16) & 0xFFu);
            out[static_cast<size_t>(i * 4 + 2)] = static_cast<uint8_t>((state_[static_cast<size_t>(i)] >> 8) & 0xFFu);
            out[static_cast<size_t>(i * 4 + 3)] = static_cast<uint8_t>(state_[static_cast<size_t>(i)] & 0xFFu);
        }
        return out;
    }

private:
    static inline constexpr uint32_t rotr(uint32_t x, uint32_t n) noexcept {
        return (x >> n) | (x << (32u - n));
    }

    void transform(const uint8_t block[64]) noexcept {
        static constexpr std::array<uint32_t, 64> k = {
            0x428A2F98u, 0x71374491u, 0xB5C0FBCFu, 0xE9B5DBA5u,
            0x3956C25Bu, 0x59F111F1u, 0x923F82A4u, 0xAB1C5ED5u,
            0xD807AA98u, 0x12835B01u, 0x243185BEu, 0x550C7DC3u,
            0x72BE5D74u, 0x80DEB1FEu, 0x9BDC06A7u, 0xC19BF174u,
            0xE49B69C1u, 0xEFBE4786u, 0x0FC19DC6u, 0x240CA1CCu,
            0x2DE92C6Fu, 0x4A7484AAu, 0x5CB0A9DCu, 0x76F988DAu,
            0x983E5152u, 0xA831C66Du, 0xB00327C8u, 0xBF597FC7u,
            0xC6E00BF3u, 0xD5A79147u, 0x06CA6351u, 0x14292967u,
            0x27B70A85u, 0x2E1B2138u, 0x4D2C6DFCu, 0x53380D13u,
            0x650A7354u, 0x766A0ABBu, 0x81C2C92Eu, 0x92722C85u,
            0xA2BFE8A1u, 0xA81A664Bu, 0xC24B8B70u, 0xC76C51A3u,
            0xD192E819u, 0xD6990624u, 0xF40E3585u, 0x106AA070u,
            0x19A4C116u, 0x1E376C08u, 0x2748774Cu, 0x34B0BCB5u,
            0x391C0CB3u, 0x4ED8AA4Au, 0x5B9CCA4Fu, 0x682E6FF3u,
            0x748F82EEu, 0x78A5636Fu, 0x84C87814u, 0x8CC70208u,
            0x90BEFFFAu, 0xA4506CEBu, 0xBEF9A3F7u, 0xC67178F2u
        };

        uint32_t w[64]{};
        for (int i = 0; i < 16; ++i) {
            w[i] = (static_cast<uint32_t>(block[i * 4 + 0]) << 24) |
                   (static_cast<uint32_t>(block[i * 4 + 1]) << 16) |
                   (static_cast<uint32_t>(block[i * 4 + 2]) << 8) |
                   static_cast<uint32_t>(block[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7u) ^ rotr(w[i - 15], 18u) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17u) ^ rotr(w[i - 2], 19u) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }

        uint32_t a = state_[0];
        uint32_t b = state_[1];
        uint32_t c = state_[2];
        uint32_t d = state_[3];
        uint32_t e = state_[4];
        uint32_t f = state_[5];
        uint32_t g = state_[6];
        uint32_t h = state_[7];

        for (int i = 0; i < 64; ++i) {
            const uint32_t S1   = rotr(e, 6u) ^ rotr(e, 11u) ^ rotr(e, 25u);
            const uint32_t ch   = (e & f) ^ ((~e) & g);
            const uint32_t temp1 = h + S1 + ch + k[static_cast<size_t>(i)] + w[i];
            const uint32_t S0   = rotr(a, 2u) ^ rotr(a, 13u) ^ rotr(a, 22u);
            const uint32_t maj  = (a & b) ^ (a & c) ^ (b & c);
            const uint32_t temp2 = S0 + maj;

            h = g;
            g = f;
            f = e;
            e = d + temp1;
            d = c;
            c = b;
            b = a;
            a = temp1 + temp2;
        }

        state_[0] += a;
        state_[1] += b;
        state_[2] += c;
        state_[3] += d;
        state_[4] += e;
        state_[5] += f;
        state_[6] += g;
        state_[7] += h;
    }

    std::array<uint32_t, 8>  state_{};
    uint64_t                 total_bytes_ = 0ull;
    std::array<uint8_t, 64>  buf_{};
    size_t                   buf_len_     = 0u;
};

// -----------------------------------------------------------------------------
// 2. File I/O & Formatting Helpers
// -----------------------------------------------------------------------------
struct FileCloser {
    void operator()(std::FILE* fp) const noexcept {
        if (fp) {
            std::fclose(fp);
        }
    }
};
using UniqueFile = std::unique_ptr<std::FILE, FileCloser>;

bool seek_abs(std::FILE* fp, uint64_t off) noexcept {
#if defined(_WIN32)
    return _fseeki64(fp, static_cast<__int64>(off), SEEK_SET) == 0;
#else
    return fseeko(fp, static_cast<off_t>(off), SEEK_SET) == 0;
#endif
}

uint64_t query_file_size(std::FILE* fp) noexcept {
    if (!fp) {
        return 0ull;
    }
#if defined(_WIN32)
    const __int64 cur = _ftelli64(fp);
    if (cur < 0 || _fseeki64(fp, 0, SEEK_END) != 0) {
        return 0ull;
    }
    const __int64 end = _ftelli64(fp);
    _fseeki64(fp, cur, SEEK_SET);
    return (end > 0) ? static_cast<uint64_t>(end) : 0ull;
#else
    const off_t cur = ftello(fp);
    if (cur < 0 || fseeko(fp, 0, SEEK_END) != 0) {
        return 0ull;
    }
    const off_t end = ftello(fp);
    fseeko(fp, cur, SEEK_SET);
    return (end > 0) ? static_cast<uint64_t>(end) : 0ull;
#endif
}

bool read_exact_at(
    std::FILE*   fp,
    uint64_t     offset,
    void*        dst,
    size_t       bytes,
    std::string& err
) {
    if (!fp) {
        err = "Null file handle";
        return false;
    }
    if (bytes == 0u) {
        return true;
    }
    if (!seek_abs(fp, offset)) {
        err = "Seek failed at offset " + std::to_string(offset);
        return false;
    }
    uint8_t* out = static_cast<uint8_t*>(dst);
    size_t done = 0u;
    while (done < bytes) {
        const size_t n = std::fread(out + done, 1u, bytes - done, fp);
        if (n == 0u) {
            err = "Unexpected EOF reading " + std::to_string(bytes) +
                  " B at offset " + std::to_string(offset + done);
            return false;
        }
        done += n;
    }
    return true;
}

bool stream_sha256_range(
    std::FILE*               fp,
    uint64_t                 offset,
    uint64_t                 byte_length,
    std::array<uint8_t, 32>& digest_out,
    std::string&             err
) {
    if (!fp) {
        err = "Null file handle for SHA-256 stream";
        return false;
    }
    if (!seek_abs(fp, offset)) {
        err = "Seek failed during SHA-256 verification at offset " + std::to_string(offset);
        return false;
    }
    static constexpr size_t kChunkBytes = 4u * 1024u * 1024u;
    std::vector<uint8_t> buf(std::min<uint64_t>(kChunkBytes, std::max<uint64_t>(1ull, byte_length)));
    Sha256 hasher;
    uint64_t rem = byte_length;
    while (rem > 0ull) {
        const size_t want = static_cast<size_t>(std::min<uint64_t>(rem, buf.size()));
        const size_t got  = std::fread(buf.data(), 1u, want, fp);
        if (got != want) {
            err = "Short read during SHA-256 verification at offset " +
                  std::to_string(offset + (byte_length - rem));
            return false;
        }
        hasher.update(buf.data(), got);
        rem -= static_cast<uint64_t>(got);
    }
    digest_out = hasher.final();
    return true;
}

bool is_all_zero(const uint8_t* p, size_t n) noexcept {
    for (size_t i = 0u; i < n; ++i) {
        if (p[i] != 0u) {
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
    while (pos > 0u && std::isdigit(static_cast<unsigned char>(path[pos - 1u])) != 0) {
        --pos;
    }
    if (pos == digits_end || pos == 0u || path[pos - 1u] != '-') {
        return false;
    }
    const int width = static_cast<int>(digits_end - pos);
    if (width < 2 || width > 6) {
        return false;
    }
    const uint64_t val = std::strtoull(path.substr(pos, static_cast<size_t>(width)).c_str(), nullptr, 10);
    if (val == 0ull || val > 65535ull) {
        return false;
    }
    prefix_out      = path.substr(0u, pos);
    part_num_out    = static_cast<uint32_t>(val);
    digit_width_out = width;
    return true;
}

std::string format_part_path(const std::string& prefix, uint32_t part_num, int width) {
    char buf[16]{};
    std::snprintf(buf, sizeof(buf), "%0*u", width, part_num);
    return prefix + buf + ".strata";
}

bool is_supported_profile(uint16_t profile) noexcept {
    return profile == 0u || profile == 1u || profile == 3u || profile == 4u;
}

bool is_valid_expert_codec(uint8_t code) noexcept {
    switch (code) {
        case CODEC_S2_K:
        case CODEC_S3_K:
        case CODEC_S4_K:
        case CODEC_S5_K:
        case CODEC_S6_K:
        case CODEC_S2_E8P:
        case CODEC_S8_K:
        case CODEC_MXFP4:
        case CODEC_BF16:
        case CODEC_F32:
            return true;
        default:
            return false;
    }
}

std::string json_escape(const std::string& in) {
    std::string out;
    out.reserve(in.size() + 8u);
    for (unsigned char c : in) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    char hex[8]{};
                    std::snprintf(hex, sizeof(hex), "\\u%04x", static_cast<unsigned>(c));
                    out += hex;
                } else {
                    out.push_back(static_cast<char>(c));
                }
                break;
        }
    }
    return out;
}

// -----------------------------------------------------------------------------
// 3. Lightweight Self-Contained JSON Parser for Section-0 Manifest Validation
