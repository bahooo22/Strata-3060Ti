// pack: nemochonk_engine_model.cuh - part 01 of the nemochonk_engine split. model weights topology/validate, layer name parse, bucket width
// =============================================================================
// engine/src/nemochonk/nemochonk_engine.cu
//
// Complete `NemoChonkModelWeights`, `NemoChonkBatchEngine` (`C1 .. C8`
// Continuous Batching, Bucketed Zero-Doorbell Graph Capture `{1,2,4,8,16,32,64}`
// + 2 Warm Passes, Short-Prompt Folding, Decode Preemption Over Deep Prefill
// Chunks, C1 vs C8 Bitwise Identity), and `forward_naive_fp32_oracle`.
// =============================================================================

#if __has_include("strata/nemochonk/nemochonk_engine.hpp")
#include "strata/nemochonk/nemochonk_engine.hpp"
#else
#include "../../include/strata/nemochonk/nemochonk_engine.hpp"
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
#include <sstream>
#include <vector>

namespace strata::nemochonk {

namespace {

inline QuantizedMatrix encode_matrix_for_test(
    uint32_t rows,
    uint32_t cols,
    const float* src,
    uint8_t target_code
) {
    // Respect exact codec alignment contracts (`MXFP4` cols % 32 == 0, `S8_K` cols % 256 == 0)
    if (target_code == CODEC_F32) {
        return QuantizedMatrix::from_f32(rows, cols, src);
    }
    if (target_code == CODEC_MXFP4 && (cols % 32u) == 0u) {
        QuantizedMatrix m;
        m.rows = rows;
        m.cols = cols;
        m.code_id = CODEC_MXFP4;
        const size_t p0 = static_cast<size_t>(rows) * (cols / 2u);
        const size_t p1 = static_cast<size_t>(rows) * (cols / 32u);
        m.storage.assign(p0 + p1, 0u);
        uint8_t* w_u8 = m.storage.data();
        uint8_t* s_u8 = m.storage.data() + p0;
        constexpr float kThresh[7] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f};

        const size_t n_blk = (static_cast<size_t>(rows) * cols) / 32u;
        for (size_t blk = 0u; blk < n_blk; ++blk) {
            const float* x = src + blk * 32u;
            float amax = 1e-30f;
            for (size_t i = 0u; i < 32u; ++i) amax = std::max(amax, std::fabs(x[i]));
            int e_base = static_cast<int>(std::ceil(std::log2(amax / 6.0f) + 127.0f));
            e_base = std::clamp(e_base, 1, 254);

            float best_err = 1e38f;
            int best_e = e_base;
            uint8_t best_nib[32]{};
            for (int de = -1; de <= 1; ++de) {
                const int e_cand = std::clamp(e_base + de, 0, 254);
                const float sc = std::ldexp(1.0f, e_cand - 127);
                const float inv_sc = 1.0f / std::max(sc, 1e-38f);
                uint8_t cand_nib[32]{};
                float err = 0.0f;
                for (size_t i = 0u; i < 32u; ++i) {
                    const float xn = std::fabs(x[i]) * inv_sc;
                    uint8_t mag = 0u;
                    while (mag < 7u && xn > kThresh[mag]) ++mag;
                    const uint8_t sgn = (x[i] < 0.0f) ? 0x08u : 0x00u;
                    const uint8_t nib = static_cast<uint8_t>(mag | sgn);
                    cand_nib[i] = nib;
                    const float diff = x[i] - kMxfp4E2m1Lut[nib] * sc;
                    err += diff * diff;
                }
                if (err < best_err) {
                    best_err = err;
                    best_e = e_cand;
                    std::memcpy(best_nib, cand_nib, 32u);
                }
            }
            s_u8[blk] = static_cast<uint8_t>(best_e);
            uint8_t* dst = w_u8 + blk * 16u;
            for (size_t j = 0u; j < 16u; ++j) {
                dst[j] = static_cast<uint8_t>(best_nib[2u * j] | (best_nib[2u * j + 1u] << 4));
            }
        }
        return m;
    }
    if (target_code == CODEC_S8_K && (cols % kSuperblockWeights) == 0u) {
        QuantizedMatrix m;
        m.rows = rows;
        m.cols = cols;
        m.code_id = CODEC_S8_K;
        const size_t n_sb_row = cols / kSuperblockWeights;
        const size_t row_bytes = n_sb_row * 262u;
        m.storage.assign(static_cast<size_t>(rows) * row_bytes, 0u);
        for (uint32_t r = 0u; r < rows; ++r) {
            const float* w_row = src + static_cast<size_t>(r) * cols;
            uint8_t* r_dst = m.storage.data() + static_cast<size_t>(r) * row_bytes;
            for (size_t sb = 0u; sb < n_sb_row; ++sb) {
                const float* wb = w_row + sb * 256u;
                uint8_t* bp = r_dst + sb * 262u;
                float amax_sub[4]{};
                float amax_sb = 0.0f;
                for (size_t g = 0u; g < 4u; ++g) {
                    float mx = 0.0f;
                    for (size_t j = 0u; j < 64u; ++j) mx = std::max(mx, std::fabs(wb[g * 64u + j]));
                    amax_sub[g] = mx;
                    amax_sb = std::max(amax_sb, mx);
                }
                const uint16_t d_f16 = fp32_to_fp16(amax_sb / 127.0f);
                const float d_eff = fp16_to_fp32(d_f16);
                std::memcpy(bp, &d_f16, sizeof(uint16_t));
                const float denom = (amax_sb > 0.0f) ? amax_sb : 1.0f;
                uint8_t u[4]{};
                for (size_t g = 0u; g < 4u; ++g) {
                    int ug = static_cast<int>(std::lround((amax_sub[g] / denom) * 255.0f));
                    ug = std::clamp(ug, 0, 255);
                    if (amax_sub[g] > 0.0f && ug == 0) ug = 1;
                    u[g] = static_cast<uint8_t>(ug);
                    bp[2u + g] = u[g];
                }
                int8_t* qd = reinterpret_cast<int8_t*>(bp + 6u);
                for (size_t g = 0u; g < 4u; ++g) {
                    const float eff = d_eff * (static_cast<float>(u[g]) / 255.0f);
                    const float inv = (eff > 0.0f) ? (1.0f / eff) : 0.0f;
                    for (size_t j = 0u; j < 64u; ++j) {
                        const int qi = std::clamp(static_cast<int>(std::lround(wb[g * 64u + j] * inv)), -127, 127);
                        qd[g * 64u + j] = static_cast<int8_t>(qi);
                    }
                }
            }
        }
        return m;
    }
    return QuantizedMatrix::from_f32_as_bf16(rows, cols, src);
}

inline void extract_f32_vector(const uint8_t* data, size_t count, uint8_t code_id, std::vector<float>& dst) {
    dst.resize(count);
    if (data == nullptr) return;
    if (code_id == CODEC_F32) {
        std::memcpy(dst.data(), data, count * sizeof(float));
    } else if (code_id == CODEC_BF16) {
        const uint16_t* p = reinterpret_cast<const uint16_t*>(data);
        for (size_t i = 0u; i < count; ++i) dst[i] = bf16_to_fp32(p[i]);
    }
}

inline bool parse_layer_name(
    const std::string& name,
    uint16_t&          out_lid,
    std::string&       out_suffix
) {
    constexpr const char kPrefix[] = "layers.";
    if (name.rfind(kPrefix, 0) != 0) return false;
    const size_t pos1 = sizeof(kPrefix) - 1u;
    const size_t dot = name.find('.', pos1);
    if (dot == std::string::npos || dot == pos1) return false;
    uint32_t lid = 0u;
    for (size_t i = pos1; i < dot; ++i) {
        if (name[i] < '0' || name[i] > '9') return false;
        lid = lid * 10u + static_cast<uint32_t>(name[i] - '0');
    }
    out_lid = static_cast<uint16_t>(lid);
    out_suffix = name.substr(dot + 1u);
    return true;
}

inline uint32_t pick_bucket_width(uint32_t rows) noexcept {
    for (uint32_t w : kGraphBucketWidths) {
        if (rows <= w) return w;
    }
    return kGraphBucketWidths.back();
}

} // namespace

// -----------------------------------------------------------------------------
// 1. `NemoChonkModelWeights` Implementation
// -----------------------------------------------------------------------------
void NemoChonkModelWeights::allocate_topology_containers() {
    if (e8p_tables.size() != 2048u) {
        const auto& def_tbl = builtin_fallback_e8p_table();
        e8p_tables.assign(def_tbl.begin(), def_tbl.end());
    }
    block_conns.resize(config.blocks.size());
    for (auto& bc : block_conns) {
        bc.attn_norm.assign(config.dim, 1.0f);
        bc.ffn_norm.assign(config.dim, 1.0f);
    }
    gdp_layers.resize(config.n_gdp_layers);
    for (auto& g : gdp_layers) {
        g.A_log.assign(config.gdp_heads, 0.0f);
        g.dt_bias.assign(config.gdp_heads, 0.0f);
        g.o_norm.assign(config.gdp_gate_dim(), 1.0f);
    }
    dsa_layers.resize(config.n_dsa_layers);
    dense_layers.resize(config.n_dense_layers);
    moe_layers.resize(config.n_moe_layers);
    for (auto& m : moe_layers) {
        m.sc_pre_norm.assign(config.dim, 1.0f);
        m.router_biases.assign(config.n_experts, 0.0f);
        m.expert_entries.resize(config.n_experts);
        m.expert_w1.resize(config.n_experts);
        m.expert_w2.resize(config.n_experts);
    }
    final_norm.assign(config.dim, 1.0f);
}

bool NemoChonkModelWeights::validate(std::string* err) const {
    auto fail = [&](const std::string& msg) {
        if (err) *err = msg;
        return false;
    };
    if (config.dim == 0u || config.vocab_size == 0u) return fail("Invalid dim or vocab_size");
    if (tok_embeddings.empty()) return fail("tok_embeddings is empty");
    if (output_weight.empty()) return fail("output_weight is empty");
    if (block_conns.size() != config.blocks.size()) return fail("block_conns size mismatch");
    if (gdp_layers.size() != config.n_gdp_layers) return fail("gdp_layers count mismatch");
    if (dsa_layers.size() != config.n_dsa_layers) return fail("dsa_layers count mismatch");
    if (dense_layers.size() != config.n_dense_layers) return fail("dense_layers count mismatch");
    if (moe_layers.size() != config.n_moe_layers) return fail("moe_layers count mismatch");
    for (const auto& b : config.blocks) {
        if (b.mixer == MixerKind::GdpP3 && (b.mixer_slot < 0 || static_cast<uint32_t>(b.mixer_slot) >= config.n_gdp_layers)) {
            return fail("Invalid GDP mixer_slot in block descriptor");
        }
        if (b.mixer == MixerKind::NopeDsaMqa && (b.mixer_slot < 0 || static_cast<uint32_t>(b.mixer_slot) >= config.n_dsa_layers)) {
            return fail("Invalid DSA mixer_slot in block descriptor");
        }
        if (b.ffn == FfnKind::DenseRelu2 && (b.ffn_slot < 0 || static_cast<uint32_t>(b.ffn_slot) >= config.n_dense_layers)) {
            return fail("Invalid Dense ffn_slot in block descriptor");
        }
        if (b.ffn == FfnKind::ShortcutMoE && (b.ffn_slot < 0 || static_cast<uint32_t>(b.ffn_slot) >= config.n_moe_layers)) {
            return fail("Invalid MoE ffn_slot in block descriptor");
        }
    }
    return true;
}

bool NemoChonkModelWeights::set_trunk_tensor(
    const std::string& name,
    const uint8_t*     data,
    size_t             byte_len,
    uint32_t           rows,
    uint32_t           cols,
    uint8_t            code_id,
    bool               fwht128,
    std::string*       err
) {
    (void)byte_len;
    if (name == "sq.e8p_tables") {
        e8p_tables.assign(data, data + std::min<size_t>(byte_len, 2048u));
        return true;
    }
    if (name == "tok_embeddings.weight") {
        tok_embeddings = QuantizedMatrix::from_external(rows, cols, code_id, data, fwht128);
        return true;
    }
    if (name == "norm.weight") {
        extract_f32_vector(data, rows, code_id, final_norm);
        return true;
    }
    if (name == "output.weight") {
        output_weight = QuantizedMatrix::from_external(rows, cols, code_id, data, fwht128);
        return true;
    }

    uint16_t lid = 0u;
    std::string suffix;
    if (!parse_layer_name(name, lid, suffix)) {
        if (err) *err = "Unrecognized trunk tensor name: " + name;
        return false;
    }

    int blk_idx = -1;
    for (size_t i = 0u; i < config.blocks.size(); ++i) {
        if (config.blocks[i].lid == lid) {
            blk_idx = static_cast<int>(i);
            break;
        }
    }
    if (blk_idx < 0) {
        if (err) *err = "Layer lid not found in blocks: " + name;
        return false;
    }

    const MegatronBlockDesc& b = config.blocks[static_cast<size_t>(blk_idx)];
    auto& conn = block_conns[static_cast<size_t>(blk_idx)];

    if (suffix == "attn_norm") { extract_f32_vector(data, rows, code_id, conn.attn_norm); return true; }
    if (suffix == "ffn_norm")  { extract_f32_vector(data, rows, code_id, conn.ffn_norm); return true; }

    if (b.mixer == MixerKind::GdpP3 && suffix.rfind("gdp.", 0) == 0) {
        auto& g = gdp_layers[static_cast<size_t>(b.mixer_slot)];
        const std::string sub = suffix.substr(4u);
        if (sub == "w_in")    { g.w_in = QuantizedMatrix::from_external(rows, cols, code_id, data, fwht128); return true; }
        if (sub == "w_conv")  { g.w_conv = QuantizedMatrix::from_external(rows, cols, code_id, data, fwht128); return true; }
        if (sub == "A_log")   { extract_f32_vector(data, rows, code_id, g.A_log); return true; }
        if (sub == "dt_bias") { extract_f32_vector(data, rows, code_id, g.dt_bias); return true; }
        if (sub == "o_norm")  { extract_f32_vector(data, rows, code_id, g.o_norm); return true; }
        if (sub == "wo")      { g.wo = QuantizedMatrix::from_external(rows, cols, code_id, data, fwht128); return true; }
    }

    if (b.mixer == MixerKind::NopeDsaMqa && suffix.rfind("dsa.", 0) == 0) {
        auto& d = dsa_layers[static_cast<size_t>(b.mixer_slot)];
        const std::string sub = suffix.substr(4u);
        if (sub == "wq")                 { d.wq = QuantizedMatrix::from_external(rows, cols, code_id, data, fwht128); return true; }
        if (sub == "wk")                 { d.wk = QuantizedMatrix::from_external(rows, cols, code_id, data, fwht128); return true; }
        if (sub == "wv")                 { d.wv = QuantizedMatrix::from_external(rows, cols, code_id, data, fwht128); return true; }
        if (sub == "wo")                 { d.wo = QuantizedMatrix::from_external(rows, cols, code_id, data, fwht128); return true; }
        if (sub == "indexer.wq_b")       { d.idx_wq_b = QuantizedMatrix::from_external(rows, cols, code_id, data, fwht128); return true; }
        if (sub == "indexer.wk")         { d.idx_wk = QuantizedMatrix::from_external(rows, cols, code_id, data, fwht128); return true; }
        if (sub == "indexer.w_proj")     { d.idx_w_proj = QuantizedMatrix::from_external(rows, cols, code_id, data, fwht128); return true; }
        if (sub == "indexer.q_norm_w")   { extract_f32_vector(data, rows, code_id, d.idx_q_norm_w); return true; }
        if (sub == "indexer.q_norm_b")   { extract_f32_vector(data, rows, code_id, d.idx_q_norm_b); return true; }
        if (sub == "indexer.k_norm_w")   { extract_f32_vector(data, rows, code_id, d.idx_k_norm_w); return true; }
        if (sub == "indexer.k_norm_b")   { extract_f32_vector(data, rows, code_id, d.idx_k_norm_b); return true; }
        if (sub == "attn_sinks")         { extract_f32_vector(data, rows, code_id, d.attn_sinks); return true; }
    }

    if (b.ffn == FfnKind::DenseRelu2 && suffix.rfind("dense.", 0) == 0) {
        auto& dn = dense_layers[static_cast<size_t>(b.ffn_slot)];
        const std::string sub = suffix.substr(6u);
        if (sub == "w1") { dn.w1 = QuantizedMatrix::from_external(rows, cols, code_id, data, fwht128); return true; }
        if (sub == "w2") { dn.w2 = QuantizedMatrix::from_external(rows, cols, code_id, data, fwht128); return true; }
    }

    if (b.ffn == FfnKind::ShortcutMoE && suffix.rfind("moe.", 0) == 0) {
        auto& m = moe_layers[static_cast<size_t>(b.ffn_slot)];
        const std::string sub = suffix.substr(4u);
        if (sub == "gate")          { m.gate = QuantizedMatrix::from_external(rows, cols, code_id, data, fwht128); return true; }
        if (sub == "router_biases") { extract_f32_vector(data, rows, code_id, m.router_biases); return true; }
        if (sub == "down_proj")     { m.down_proj = QuantizedMatrix::from_external(rows, cols, code_id, data, fwht128); return true; }
        if (sub == "up_proj")       { m.up_proj = QuantizedMatrix::from_external(rows, cols, code_id, data, fwht128); return true; }
        if (sub == "shared_w1")     { m.shared_w1 = QuantizedMatrix::from_external(rows, cols, code_id, data, fwht128); return true; }
        if (sub == "shared_w2")     { m.shared_w2 = QuantizedMatrix::from_external(rows, cols, code_id, data, fwht128); return true; }
        if (sub == "sc_pre_norm")   { extract_f32_vector(data, rows, code_id, m.sc_pre_norm); return true; }
    }

    if (err) *err = "Unsupported trunk tensor field: " + name;
    return false;
}

bool NemoChonkModelWeights::set_expert_slab(
    uint32_t                    moe_slot,
    const StrataExpertEntryV11& entry,
    const uint8_t*              slab_ptr,
    std::string*                err
) {
    if (moe_slot >= moe_layers.size()) {
        if (err) *err = "moe_slot out of range";
        return false;
    }
    auto& m = moe_layers[moe_slot];
    if (entry.expert_id >= m.expert_entries.size()) {
        if (err) *err = "expert_id out of range";
        return false;
    }
    m.expert_entries[entry.expert_id] = entry;
    m.expert_w1[entry.expert_id] = QuantizedMatrix::from_external(
        config.expert_hidden_dim, config.latent_dim, entry.w1_code_id, slab_ptr, entry.w1_fwht128()
    );
    m.expert_w2[entry.expert_id] = QuantizedMatrix::from_external(
        config.latent_dim, config.expert_hidden_dim, entry.w2_code_id, slab_ptr + entry.w2_offset, entry.w2_fwht128()
    );
    return true;
}

NemoChonkModelWeights NemoChonkModelWeights::make_synthetic_for_test(
    const ModelConfig& cfg,
    uint64_t           seed,
    uint8_t            weight_code
) {
    NemoChonkModelWeights w;
    w.config = cfg;
    w.allocate_topology_containers();

    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.08f);
    auto gen_mat = [&](uint32_t r, uint32_t c, float scale, uint8_t code) {
        std::vector<float> buf(static_cast<size_t>(r) * c);
        for (float& x : buf) x = nd(rng) * scale;
        return encode_matrix_for_test(r, c, buf.data(), code);
    };

    const float inv_sq_d = 1.0f / std::sqrt(static_cast<float>(std::max(1u, cfg.dim)));
    w.tok_embeddings = gen_mat(cfg.vocab_size, cfg.dim, 1.5f, weight_code);
    w.output_weight  = gen_mat(cfg.vocab_size, cfg.dim, inv_sq_d * 2.0f, weight_code);
    for (float& x : w.final_norm) x = 0.9f + 0.2f * std::fabs(nd(rng));

    const float r_fin[3] = {-0.2f, 0.4f, -0.5f};
    const float w_fin[3] = {-1.0f, -0.4f, 0.3f};
    const float ret_fin[3] = {1.5f, 1.0f, 0.5f};
    w.final_readout = WideResidualCoeffs::from_logits(r_fin, w_fin, ret_fin, cfg.wide_max_forget);

    for (size_t i = 0u; i < cfg.blocks.size(); ++i) {
        const float shift = 0.03f * static_cast<float>(i);
        const float rl[3] = {-0.3f + shift, 0.5f - shift, -0.8f + shift};
        const float wl[3] = {-1.2f, -0.5f, 0.2f};
        const float retl[3] = {2.0f, 1.2f, 0.4f};
        w.block_conns[i].attn_conn = WideResidualCoeffs::from_logits(rl, wl, retl, cfg.wide_max_forget);
        w.block_conns[i].ffn_conn  = WideResidualCoeffs::from_logits(wl, rl, retl, cfg.wide_max_forget);
        for (float& x : w.block_conns[i].attn_norm) x = 0.95f + 0.1f * nd(rng);
        for (float& x : w.block_conns[i].ffn_norm)  x = 0.95f + 0.1f * nd(rng);
    }

    for (uint32_t g = 0u; g < cfg.n_gdp_layers; ++g) {
        auto& gl = w.gdp_layers[g];
        gl.w_in   = gen_mat(cfg.gdp_fused_in_dim(), cfg.dim, inv_sq_d, weight_code);
        gl.w_conv = gen_mat(cfg.gdp_conv_channels(), cfg.gdp_conv_kernel, 0.6f, CODEC_BF16);
        for (uint32_t h = 0u; h < cfg.gdp_heads; ++h) {
            gl.A_log[h]   = -0.6f + 0.2f * nd(rng);
            gl.dt_bias[h] = 0.15f + 0.1f * nd(rng);
        }
        for (float& x : gl.o_norm) x = 0.95f + 0.1f * nd(rng);
        gl.wo = gen_mat(cfg.dim, cfg.gdp_gate_dim(), 1.0f / std::sqrt(static_cast<float>(std::max(1u, cfg.gdp_gate_dim()))), weight_code);
    }

    for (uint32_t d = 0u; d < cfg.n_dsa_layers; ++d) {
        auto& dl = w.dsa_layers[d];
        dl.wq = gen_mat(cfg.dsa_q_heads * cfg.dsa_head_dim, cfg.dim, inv_sq_d, weight_code);
        dl.wk = gen_mat(cfg.dsa_head_dim, cfg.dim, inv_sq_d, weight_code);
        dl.wv = gen_mat(cfg.dsa_head_dim, cfg.dim, inv_sq_d, weight_code);
        dl.wo = gen_mat(cfg.dim, cfg.dsa_q_heads * cfg.dsa_head_dim, 1.0f / std::sqrt(static_cast<float>(cfg.dsa_q_heads * cfg.dsa_head_dim)), weight_code);
        dl.idx_wq_b   = gen_mat(cfg.dsa_idx_heads * cfg.dsa_idx_dim, cfg.dim, inv_sq_d, CODEC_BF16);
        dl.idx_wk     = gen_mat(cfg.dsa_idx_dim, cfg.dim, inv_sq_d, CODEC_BF16);
        dl.idx_w_proj = gen_mat(cfg.dsa_idx_heads, cfg.dim, inv_sq_d, CODEC_BF16);
        dl.idx_q_norm_w.assign(cfg.dim, 1.0f);
        dl.idx_q_norm_b.assign(cfg.dim, 0.0f);
        dl.idx_k_norm_w.assign(cfg.dsa_idx_dim, 1.0f);
        dl.idx_k_norm_b.assign(cfg.dsa_idx_dim, 0.0f);
        dl.attn_sinks.assign(cfg.dsa_q_heads, -1.5f);
    }

    for (uint32_t f = 0u; f < cfg.n_dense_layers; ++f) {
        auto& dn = w.dense_layers[f];
        dn.w1 = gen_mat(cfg.dense_hidden_dim, cfg.dim, inv_sq_d, weight_code);
        dn.w2 = gen_mat(cfg.dim, cfg.dense_hidden_dim, 1.0f / std::sqrt(static_cast<float>(std::max(1u, cfg.dense_hidden_dim))), weight_code);
    }

    for (uint32_t m = 0u; m < cfg.n_moe_layers; ++m) {
        auto& ml = w.moe_layers[m];
        const float sc_r[3] = {0.2f, -0.4f, 0.6f};
        const auto sc_c = WideResidualCoeffs::from_logits(sc_r, sc_r, sc_r);
        ml.sc_alpha = {sc_c.alpha[0], sc_c.alpha[1], sc_c.alpha[2]};
        for (float& x : ml.sc_pre_norm) x = 0.95f + 0.1f * nd(rng);
        ml.gate = gen_mat(cfg.n_experts, cfg.dim, inv_sq_d, CODEC_BF16);
        for (float& b : ml.router_biases) b = 0.05f * nd(rng);
        ml.down_proj = gen_mat(cfg.latent_dim, cfg.dim, inv_sq_d, CODEC_BF16);
        ml.up_proj   = gen_mat(cfg.dim, cfg.latent_dim, 1.0f / std::sqrt(static_cast<float>(std::max(1u, cfg.latent_dim))), CODEC_BF16);
        ml.shared_w1 = gen_mat(cfg.shared_hidden_dim, cfg.dim, inv_sq_d, weight_code);
        ml.shared_w2 = gen_mat(cfg.dim, cfg.shared_hidden_dim, 1.0f / std::sqrt(static_cast<float>(std::max(1u, cfg.shared_hidden_dim))), weight_code);
        for (uint32_t e = 0u; e < cfg.n_experts; ++e) {
            StrataExpertEntryV11 ent{};
            ent.expert_id  = static_cast<uint16_t>(e);
            ent.w1_code_id = weight_code;
            ent.w2_code_id = weight_code;
            ent.flags      = ((e % 2u == 0u) && (cfg.expert_hidden_dim >= 128u) && (cfg.expert_hidden_dim % 128u == 0u)) ? 0x02u : 0x00u;
            ml.expert_entries[e] = ent;
            ml.expert_w1[e] = gen_mat(cfg.expert_hidden_dim, cfg.latent_dim, 1.0f / std::sqrt(static_cast<float>(cfg.latent_dim)), weight_code);
            ml.expert_w2[e] = gen_mat(cfg.latent_dim, cfg.expert_hidden_dim, 1.0f / std::sqrt(static_cast<float>(cfg.expert_hidden_dim)), weight_code);
            ml.expert_w2[e].fwht128 = ent.w2_fwht128();
        }
    }

    return w;
}

// -----------------------------------------------------------------------------
// 2. `NemoChonkBatchEngine` Fixed Workspace & Lifecycle
