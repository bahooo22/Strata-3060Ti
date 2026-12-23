// pack: nemochonk_prefix_cache_pages.cuh - part 01 of the nemochonk_prefix_cache split. xxh64 helpers, COW KV page alloc/write, page envelopes
// =============================================================================
// engine/src/nemochonk/nemochonk_prefix_cache.cpp
//
// Content-Addressed Radix & Message/Tool-Boundary Prefix Cache Implementation
// for `NemoChonk-Nano-95B-A7B`.
// =============================================================================

#include "strata/nemochonk/nemochonk_prefix_cache.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <unordered_set>

namespace strata::nemochonk {
namespace {

constexpr uint64_t kFnv1aOffset = 14695981039346656037ull;
constexpr uint64_t kFnv1aPrime  = 1099511628211ull;

constexpr uint64_t kXxhPrime1 = 11400714785074694791ull;
constexpr uint64_t kXxhPrime2 = 14029467366897019727ull;
constexpr uint64_t kXxhPrime3 = 1609587929392839161ull;
constexpr uint64_t kXxhPrime4 = 9650029242287828579ull;
constexpr uint64_t kXxhPrime5 = 2870177450012600261ull;

inline uint64_t xxh64_round(uint64_t acc, uint64_t input) noexcept {
    acc += input * kXxhPrime2;
    acc = std::rotl(acc, 31);
    acc *= kXxhPrime1;
    return acc;
}

inline uint64_t xxh64_avalanche(uint64_t h) noexcept {
    h ^= h >> 33;
    h *= kXxhPrime2;
    h ^= h >> 29;
    h *= kXxhPrime3;
    h ^= h >> 32;
    return h;
}

inline void allocate_cow_kv_page(
    DsaKvPage&    page,
    KvCacheFormat fmt,
    uint32_t      head_dim,
    uint32_t      idx_dim,
    bool          in_host_ring
) {
    page.in_host_ring = in_host_ring;
    page.used_tokens  = 0u;
    page.ik_fp8.assign(static_cast<size_t>(kDsaKvPageTokens) * idx_dim, 0u);
    page.ik_env_min.assign(idx_dim, 0u);
    page.ik_env_max.assign(idx_dim, 0u);

    switch (fmt) {
        case KvCacheFormat::FP8_E4M3:
            page.k_fp8.assign(static_cast<size_t>(kDsaKvPageTokens) * head_dim, 0u);
            page.v_fp8.assign(static_cast<size_t>(kDsaKvPageTokens) * head_dim, 0u);
            break;
        case KvCacheFormat::K8V4_Paged: {
            const uint32_t g_size   = std::min(32u, head_dim);
            const uint32_t n_groups = std::max(1u, head_dim / std::max(1u, g_size));
            page.k_i8.assign(static_cast<size_t>(kDsaKvPageTokens) * head_dim, 0);
            page.v_i4.assign(static_cast<size_t>(kDsaKvPageTokens) * (head_dim / 2u), 0u);
            page.k_scales_f16.assign(static_cast<size_t>(kDsaKvPageTokens) * n_groups, 0u);
            page.v_scales_f16.assign(static_cast<size_t>(kDsaKvPageTokens) * n_groups, 0u);
            break;
        }
        case KvCacheFormat::BF16_Exact:
            page.k_bf16.assign(static_cast<size_t>(kDsaKvPageTokens) * head_dim, 0u);
            page.v_bf16.assign(static_cast<size_t>(kDsaKvPageTokens) * head_dim, 0u);
            break;
    }
}

inline void write_token_to_kv_page(
    DsaKvPage&    page,
    KvCacheFormat fmt,
    uint32_t      head_dim,
    uint32_t      idx_dim,
    uint32_t      t_idx,
    const float*  k_f32,
    const float*  v_f32,
    const float*  ik_f32
) noexcept {
    page.used_tokens = std::max(page.used_tokens, t_idx + 1u);

    uint8_t* ik_dst = page.ik_fp8.data() + static_cast<size_t>(t_idx) * idx_dim;
    for (uint32_t d = 0u; d < idx_dim; ++d) {
        const uint8_t q_ik = fp32_to_fp8_e4m3(ik_f32[d]);
        ik_dst[d] = q_ik;
        if (t_idx == 0u) {
            page.ik_env_min[d] = q_ik;
            page.ik_env_max[d] = q_ik;
        } else {
            const float v_cur = fp8_e4m3_to_fp32(q_ik);
            const float v_min = fp8_e4m3_to_fp32(page.ik_env_min[d]);
            const float v_max = fp8_e4m3_to_fp32(page.ik_env_max[d]);
            if (v_cur < v_min) page.ik_env_min[d] = q_ik;
            if (v_cur > v_max) page.ik_env_max[d] = q_ik;
        }
    }

    switch (fmt) {
        case KvCacheFormat::FP8_E4M3: {
            uint8_t* kd = page.k_fp8.data() + static_cast<size_t>(t_idx) * head_dim;
            uint8_t* vd = page.v_fp8.data() + static_cast<size_t>(t_idx) * head_dim;
            for (uint32_t d = 0u; d < head_dim; ++d) {
                kd[d] = fp32_to_fp8_e4m3(k_f32[d]);
                vd[d] = fp32_to_fp8_e4m3(v_f32[d]);
            }
            break;
        }
        case KvCacheFormat::K8V4_Paged: {
            constexpr float kMaxF16Finite = 65504.0f;
            const uint32_t g_size   = std::min(32u, head_dim);
            const uint32_t n_groups = std::max(1u, head_dim / std::max(1u, g_size));

            int8_t*   kd = page.k_i8.data() + static_cast<size_t>(t_idx) * head_dim;
            uint8_t*  vd = page.v_i4.data() + static_cast<size_t>(t_idx) * (head_dim / 2u);
            uint16_t* ks = page.k_scales_f16.data() + static_cast<size_t>(t_idx) * n_groups;
            uint16_t* vs = page.v_scales_f16.data() + static_cast<size_t>(t_idx) * n_groups;

            for (uint32_t g = 0u; g < n_groups; ++g) {
                const uint32_t d0 = g * g_size;
                float k_amax = 0.0f;
                float v_amax = 0.0f;
                for (uint32_t j = 0u; j < g_size; ++j) {
                    const float kv = std::isfinite(k_f32[d0 + j]) ? std::fabs(k_f32[d0 + j]) : kMaxF16Finite;
                    const float vv = std::isfinite(v_f32[d0 + j]) ? std::fabs(v_f32[d0 + j]) : kMaxF16Finite;
                    k_amax = std::max(k_amax, kv);
                    v_amax = std::max(v_amax, vv);
                }
                const float    k_sc_raw = std::min(k_amax / 127.0f, kMaxF16Finite);
                const float    v_sc_raw = std::min(v_amax / 7.5f, kMaxF16Finite);
                const uint16_t k_sc16   = fp32_to_fp16(k_sc_raw);
                const uint16_t v_sc16   = fp32_to_fp16(v_sc_raw);
                ks[g] = k_sc16;
                vs[g] = v_sc16;

                const float k_sc  = fp16_to_fp32(k_sc16);
                const float v_sc  = fp16_to_fp32(v_sc16);
                const float k_inv = (k_sc > 0.0f) ? (1.0f / k_sc) : 0.0f;
                const float v_inv = (v_sc > 0.0f) ? (1.0f / v_sc) : 0.0f;

                for (uint32_t j = 0u; j < g_size; ++j) {
                    const uint32_t d  = d0 + j;
                    const float    kf = std::isfinite(k_f32[d]) ? k_f32[d] : (k_f32[d] > 0.0f ? kMaxF16Finite : -kMaxF16Finite);
                    const float    vf = std::isfinite(v_f32[d]) ? v_f32[d] : (v_f32[d] > 0.0f ? kMaxF16Finite : -kMaxF16Finite);

                    int kq = static_cast<int>(std::lround(kf * k_inv));
                    kq = std::clamp(kq, -127, 127);
                    kd[d] = static_cast<int8_t>(kq);

                    int vq = static_cast<int>(std::lround(vf * v_inv + 7.5f));
                    vq = std::clamp(vq, 0, 15);
                    if ((d & 1u) == 0u) {
                        vd[d >> 1] = static_cast<uint8_t>(vq & 0x0F);
                    } else {
                        vd[d >> 1] = static_cast<uint8_t>((vd[d >> 1] & 0x0Fu) | ((vq & 0x0F) << 4));
                    }
                }
            }
            break;
        }
        case KvCacheFormat::BF16_Exact: {
            uint16_t* kd = page.k_bf16.data() + static_cast<size_t>(t_idx) * head_dim;
            uint16_t* vd = page.v_bf16.data() + static_cast<size_t>(t_idx) * head_dim;
            for (uint32_t d = 0u; d < head_dim; ++d) {
                kd[d] = fp32_to_bf16(k_f32[d]);
                vd[d] = fp32_to_bf16(v_f32[d]);
            }
            break;
        }
    }
}

inline void recompute_page_ik_envelope(DsaKvPage& page, uint32_t idx_dim) noexcept {
    if (page.used_tokens == 0u || idx_dim == 0u) return;
    const uint8_t* row0 = page.ik_fp8.data();
    std::copy_n(row0, idx_dim, page.ik_env_min.data());
    std::copy_n(row0, idx_dim, page.ik_env_max.data());
    for (uint32_t t = 1u; t < page.used_tokens; ++t) {
        const uint8_t* row = page.ik_fp8.data() + static_cast<size_t>(t) * idx_dim;
        for (uint32_t d = 0u; d < idx_dim; ++d) {
            const uint8_t q_ik  = row[d];
            const float   v_cur = fp8_e4m3_to_fp32(q_ik);
            if (v_cur < fp8_e4m3_to_fp32(page.ik_env_min[d])) page.ik_env_min[d] = q_ik;
            if (v_cur > fp8_e4m3_to_fp32(page.ik_env_max[d])) page.ik_env_max[d] = q_ik;
        }
    }
}

inline bool dsa_kv_page_equal(const DsaKvPage& a, const DsaKvPage& b) noexcept {
    return a.in_host_ring == b.in_host_ring &&
           a.used_tokens  == b.used_tokens  &&
           a.k_fp8        == b.k_fp8        &&
           a.v_fp8        == b.v_fp8        &&
           a.k_i8         == b.k_i8         &&
           a.v_i4         == b.v_i4         &&
           a.k_scales_f16 == b.k_scales_f16 &&
           a.v_scales_f16 == b.v_scales_f16 &&
           a.k_bf16       == b.k_bf16       &&
           a.v_bf16       == b.v_bf16       &&
           a.ik_fp8       == b.ik_fp8       &&
           a.ik_env_min   == b.ik_env_min   &&
           a.ik_env_max   == b.ik_env_max;
}

inline void capture_gdp_and_wide(
    const ModelConfig&  cfg,
    const PrefixCacheOptions& opts,
    const GdpSlotState& gdp_state,
    const float*        wide_streams,
    PrefixSnapshot&     snap
) {
    snap.fp32_exact = opts.store_fp32_exact;
    snap.gdp_layers.resize(gdp_state.layers.size());
    for (size_t g = 0u; g < gdp_state.layers.size(); ++g) {
        const GdpLayerState& src = gdp_state.layers[g];
        PrefixGdpLayerSnapshot& dst = snap.gdp_layers[g];
        dst.num_heads     = src.num_heads;
        dst.dk            = src.dk;
        dst.dv            = src.dv;
        dst.conv_channels = src.conv_channels;
        dst.fp32_exact    = opts.store_fp32_exact;

        if (opts.store_fp32_exact) {
            dst.s_f32    = src.s_state;
            dst.conv_f32 = src.conv_state;
        } else {
            dst.s_bf16.resize(src.s_state.size());
            for (size_t i = 0u; i < src.s_state.size(); ++i) {
                dst.s_bf16[i] = fp32_to_bf16(src.s_state[i]);
            }
            dst.conv_bf16.resize(src.conv_state.size());
            for (size_t i = 0u; i < src.conv_state.size(); ++i) {
                dst.conv_bf16[i] = fp32_to_bf16(src.conv_state[i]);
            }
        }
    }

    if (opts.store_wide_residual && wide_streams != nullptr && cfg.dim > 0u) {
        const size_t n_wide = static_cast<size_t>(3u) * cfg.dim;
        if (opts.store_fp32_exact) {
            snap.wide_f32.assign(wide_streams, wide_streams + n_wide);
        } else {
            snap.wide_bf16.resize(n_wide);
            for (size_t i = 0u; i < n_wide; ++i) {
                snap.wide_bf16[i] = fp32_to_bf16(wide_streams[i]);
            }
        }
    }
}

inline void restore_gdp_and_wide(
    const PrefixSnapshot& snap,
    GdpSlotState&         dst_gdp,
    std::vector<float>*   dst_wide_streams
) {
    dst_gdp.layers.resize(snap.gdp_layers.size());
    for (size_t g = 0u; g < snap.gdp_layers.size(); ++g) {
        const PrefixGdpLayerSnapshot& src = snap.gdp_layers[g];
        GdpLayerState& dst = dst_gdp.layers[g];
        dst.num_heads     = src.num_heads;
        dst.dk            = src.dk;
        dst.dv            = src.dv;
        dst.conv_channels = src.conv_channels;

        if (src.fp32_exact) {
            dst.s_state      = src.s_f32;
            dst.conv_state   = src.conv_f32;
        } else {
            dst.s_state.resize(src.s_bf16.size());
            for (size_t i = 0u; i < src.s_bf16.size(); ++i) {
                dst.s_state[i] = bf16_to_fp32(src.s_bf16[i]);
            }
            dst.conv_state.resize(src.conv_bf16.size());
            for (size_t i = 0u; i < src.conv_bf16.size(); ++i) {
                dst.conv_state[i] = bf16_to_fp32(src.conv_bf16[i]);
            }
        }
        dst.s_pending    = dst.s_state;
        dst.conv_pending = dst.conv_state;
    }

    if (dst_wide_streams != nullptr) {
        if (snap.fp32_exact && !snap.wide_f32.empty()) {
            *dst_wide_streams = snap.wide_f32;
        } else if (!snap.fp32_exact && !snap.wide_bf16.empty()) {
            dst_wide_streams->resize(snap.wide_bf16.size());
            for (size_t i = 0u; i < snap.wide_bf16.size(); ++i) {
                (*dst_wide_streams)[i] = bf16_to_fp32(snap.wide_bf16[i]);
            }
        }
    }
}

} // namespace

// -----------------------------------------------------------------------------
// 1. Rolling XXH64 + FNV-1a-64 Prefix Chain Hash
// -----------------------------------------------------------------------------
uint64_t fnv1a64_init(uint64_t boundary_salt) noexcept {
    uint64_t h = kFnv1aOffset;
    if (boundary_salt != 0ull) {
        for (int b = 0; b < 8; ++b) {
            h ^= (boundary_salt >> (8 * b)) & 0xFFull;
            h *= kFnv1aPrime;
        }
    }
    return h;
}

uint64_t fnv1a64_chain(
    uint64_t       prev_hash,
    const int32_t* tokens,
    size_t         count,
    uint64_t       boundary_salt
) noexcept {
    uint64_t h = prev_hash;
    if (boundary_salt != 0ull) {
        for (int b = 0; b < 8; ++b) {
            h ^= (boundary_salt >> (8 * b)) & 0xFFull;
            h *= kFnv1aPrime;
        }
    }
    if (tokens != nullptr) {
        for (size_t i = 0u; i < count; ++i) {
            const uint32_t u = static_cast<uint32_t>(tokens[i]);
            for (int b = 0; b < 4; ++b) {
                h ^= (u >> (8 * b)) & 0xFFu;
                h *= kFnv1aPrime;
            }
        }
    }
    return h;
}

uint64_t xxh64_init(uint64_t boundary_salt) noexcept {
    return xxh64_avalanche(kXxhPrime5 ^ (boundary_salt * kXxhPrime1));
}

uint64_t xxh64_chain(
    uint64_t       prev_hash,
    const int32_t* tokens,
    size_t         count,
    uint64_t       boundary_salt
) noexcept {
    const uint64_t seed = prev_hash ^ (boundary_salt * kXxhPrime3);
    const size_t   bytes = count * sizeof(int32_t);
    uint64_t       h64 = 0ull;

    if (tokens != nullptr && count >= 8u) {
        uint64_t v1 = seed + kXxhPrime1 + kXxhPrime2;
        uint64_t v2 = seed + kXxhPrime2;
        uint64_t v3 = seed;
        uint64_t v4 = seed - kXxhPrime1;

        size_t i = 0u;
        for (; i + 8u <= count; i += 8u) {
            const uint64_t w0 = static_cast<uint64_t>(static_cast<uint32_t>(tokens[i + 0u])) |
                                (static_cast<uint64_t>(static_cast<uint32_t>(tokens[i + 1u])) << 32);
            const uint64_t w1 = static_cast<uint64_t>(static_cast<uint32_t>(tokens[i + 2u])) |
                                (static_cast<uint64_t>(static_cast<uint32_t>(tokens[i + 3u])) << 32);
            const uint64_t w2 = static_cast<uint64_t>(static_cast<uint32_t>(tokens[i + 4u])) |
                                (static_cast<uint64_t>(static_cast<uint32_t>(tokens[i + 5u])) << 32);
            const uint64_t w3 = static_cast<uint64_t>(static_cast<uint32_t>(tokens[i + 6u])) |
                                (static_cast<uint64_t>(static_cast<uint32_t>(tokens[i + 7u])) << 32);
            v1 = xxh64_round(v1, w0);
            v2 = xxh64_round(v2, w1);
            v3 = xxh64_round(v3, w2);
            v4 = xxh64_round(v4, w3);
        }

        h64 = std::rotl(v1, 1) + std::rotl(v2, 7) + std::rotl(v3, 12) + std::rotl(v4, 18);
        auto merge_round = [](uint64_t acc, uint64_t val) noexcept {
            acc ^= xxh64_round(0ull, val);
            return acc * kXxhPrime1 + kXxhPrime4;
        };
        h64 = merge_round(h64, v1);
        h64 = merge_round(h64, v2);
        h64 = merge_round(h64, v3);
        h64 = merge_round(h64, v4);
        h64 += bytes;

        for (; i + 2u <= count; i += 2u) {
            const uint64_t w = static_cast<uint64_t>(static_cast<uint32_t>(tokens[i])) |
                               (static_cast<uint64_t>(static_cast<uint32_t>(tokens[i + 1u])) << 32);
            h64 ^= xxh64_round(0ull, w);
            h64 = std::rotl(h64, 27) * kXxhPrime1 + kXxhPrime4;
        }
        if (i < count) {
            h64 ^= static_cast<uint64_t>(static_cast<uint32_t>(tokens[i])) * kXxhPrime1;
            h64 = std::rotl(h64, 23) * kXxhPrime2 + kXxhPrime3;
        }
    } else {
        h64 = seed + kXxhPrime5 + bytes;
        if (tokens != nullptr) {
            size_t i = 0u;
            for (; i + 2u <= count; i += 2u) {
                const uint64_t w = static_cast<uint64_t>(static_cast<uint32_t>(tokens[i])) |
                                   (static_cast<uint64_t>(static_cast<uint32_t>(tokens[i + 1u])) << 32);
                h64 ^= xxh64_round(0ull, w);
                h64 = std::rotl(h64, 27) * kXxhPrime1 + kXxhPrime4;
            }
            if (i < count) {
                h64 ^= static_cast<uint64_t>(static_cast<uint32_t>(tokens[i])) * kXxhPrime1;
                h64 = std::rotl(h64, 23) * kXxhPrime2 + kXxhPrime3;
            }
        }
    }

    return xxh64_avalanche(h64);
}

PrefixChainHash init_prefix_chain_hash(uint64_t boundary_salt) noexcept {
    return PrefixChainHash{xxh64_init(boundary_salt), fnv1a64_init(boundary_salt)};
}

PrefixChainHash advance_prefix_chain_hash(
    PrefixChainHash prev,
    const int32_t*  tokens,
    size_t          count,
    uint64_t        boundary_salt
) noexcept {
    return PrefixChainHash{
        xxh64_chain(prev.xxh64, tokens, count, boundary_salt),
        fnv1a64_chain(prev.fnv1a, tokens, count, boundary_salt)
    };
}

// -----------------------------------------------------------------------------
// 2. Copy-on-Write (`CoW`) `DsaKvPage` Layer & Slot Containers
