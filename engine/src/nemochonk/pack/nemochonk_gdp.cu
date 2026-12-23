// pack: nemochonk_gdp.cu
#include "nemochonk_gdp_row_tile.cuh"
#include "nemochonk_gdp_forward.cuh"
    gdp_fused_in_proj(compute_stream, cfg, params, x_mix, ws.proj.data(), M, active_mask, e8p_table, codec_ops);

#if (defined(__CUDACC__) || defined(__HIPCC__)) && !defined(NEMOCHONK_SIM_GPU)
    const auto native_st = compute_stream.native_handle();
#endif
    compute_stream.enqueue([=, &cfg, &params, &ws]() {
        const uint32_t q_dim     = cfg.gdp_q_dim();
        const uint32_t k_dim     = cfg.gdp_k_dim();
        const uint32_t v_dim     = cfg.gdp_v_dim();
        const uint32_t conv_ch   = cfg.gdp_conv_channels();
        const uint32_t H         = cfg.gdp_heads;
        const uint32_t Dk        = cfg.gdp_dk;
        const uint32_t Dv        = cfg.gdp_dv;
        const uint32_t P         = cfg.gdp_householder_p;
        const uint32_t fused_dim = cfg.gdp_fused_in_dim();

        // Track distinct slots touched in this window to initialize `pending` from `state` once
        std::array<GdpLayerState*, kMaxBatchVerifyRows> touched{};
        uint32_t n_touched = 0u;
        auto is_touched = [&](GdpLayerState* ptr) -> bool {
            for (uint32_t i = 0u; i < n_touched; ++i) {
                if (touched[i] == ptr) return true;
            }
            return false;
        };

        for (uint32_t r = 0u; r < M; ++r) {
            float* qr = ws.q_norm.data()  + static_cast<size_t>(r) * q_dim;
            float* kr = ws.k_norm.data()  + static_cast<size_t>(r) * k_dim;
            float* vr = ws.v_conv.data()  + static_cast<size_t>(r) * v_dim;
            float* br = ws.beta.data()    + static_cast<size_t>(r) * H * P;
            float* dr = ws.decay.data()   + static_cast<size_t>(r) * H;
            float* orow = ws.o_heads.data() + static_cast<size_t>(r) * H * Dv;

            const bool row_active = (active_mask == nullptr || active_mask[r] != 0u) &&
                                    (row_slots == nullptr || row_slots[r] >= 0) &&
                                    (slot_states[r] != nullptr);
            if (!row_active) {
                std::fill_n(qr, q_dim, 0.0f);
                std::fill_n(kr, k_dim, 0.0f);
                std::fill_n(vr, v_dim, 0.0f);
                std::fill_n(br, H * P, 0.0f);
                std::fill_n(dr, H, 1.0f);
                std::fill_n(orow, H * Dv, 0.0f);
                continue;
            }

            GdpLayerState* st = slot_states[r];
            if (!is_touched(st)) {
                std::copy(st->s_state.begin(), st->s_state.end(), st->s_pending.begin());
                std::copy(st->conv_state.begin(), st->conv_state.end(), st->conv_pending.begin());
                touched[n_touched++] = st;
            }

            const float* proj_row = ws.proj.data() + static_cast<size_t>(r) * fused_dim;
            // Single-step conv1d against `st->conv_pending` (using 3 historical taps)
            gdp_conv1d_row_cpu(
                cfg, params, proj_row, proj_row,
                st->conv_pending.data(), 0u, nullptr, qr, kr, vr, br, dr
            );
            // Advance `st->conv_pending` by 1 token
            for (uint32_t c = 0u; c < conv_ch; ++c) {
                float* cp = st->conv_pending.data() + static_cast<size_t>(c) * 3u;
                cp[0] = cp[1];
                cp[1] = cp[2];
                cp[2] = proj_row[c];
            }

            // Single-step row-decoupled `[8, 128]` GDP P=3 update in `st->s_pending`
#if (defined(__CUDACC__) || defined(__HIPCC__)) && !defined(NEMOCHONK_SIM_GPU)
            // Same device kernel as the single-slot path (T = 1, in place), so a slot
            // decoded alone and the same slot inside a C1..C8 window stay bit-identical.
            if (gdp_p3_device_scan(native_st, qr, kr, vr, br, dr,
                                   st->s_pending.data(), orow, st->s_pending.data(),
                                   1u, H, Dk, Dv, P)) {
                continue;
            }
#endif
            const uint32_t tile_v = (Dv >= 8u && (Dv % 8u == 0u)) ? 8u : Dv;
            for (uint32_t h = 0u; h < H; ++h) {
                float* sh = st->s_pending.data() + static_cast<size_t>(h) * Dv * Dk;
                for (uint32_t v_off = 0u; v_off < Dv; v_off += tile_v) {
                    gdp_p3_row_tile_cpu(
                        qr, kr, vr, br, dr, sh, orow, sh,
                        1u, h, H, Dk, Dv, P, v_off, tile_v
                    );
                }
            }
        }
    });

    gdp_mamba2_gated_rmsnorm_wo(
        compute_stream, cfg, params, ws.o_heads.data(), ws.proj.data(),
        ws.u_gated.data(), u_mix, M, active_mask, e8p_table, codec_ops
    );

    if (aux_commit_stream != nullptr && lazy_token != nullptr) {
        gpu::Event ev_ready;
        compute_stream.record(ev_ready);
        aux_commit_stream->wait_event(ev_ready);
        aux_commit_stream->enqueue([=]() {
            std::array<GdpLayerState*, kMaxBatchVerifyRows> committed{};
            uint32_t n_committed = 0u;
            for (uint32_t r = 0u; r < M; ++r) {
                if (active_mask != nullptr && active_mask[r] == 0u) continue;
                if (row_slots != nullptr && row_slots[r] < 0) continue;
                GdpLayerState* st = slot_states[r];
                if (st == nullptr) continue;
                bool dup = false;
                for (uint32_t i = 0u; i < n_committed; ++i) {
                    if (committed[i] == st) { dup = true; break; }
                }
                if (dup) continue;
                committed[n_committed++] = st;
                std::copy(st->s_pending.begin(), st->s_pending.end(), st->s_state.begin());
                std::copy(st->conv_pending.begin(), st->conv_pending.end(), st->conv_state.begin());
            }
        });
        aux_commit_stream->record(lazy_token->done_event);
        lazy_token->pending = true;
    } else {
        compute_stream.enqueue([=]() {
            std::array<GdpLayerState*, kMaxBatchVerifyRows> committed{};
            uint32_t n_committed = 0u;
            for (uint32_t r = 0u; r < M; ++r) {
                if (active_mask != nullptr && active_mask[r] == 0u) continue;
                if (row_slots != nullptr && row_slots[r] < 0) continue;
                GdpLayerState* st = slot_states[r];
                if (st == nullptr) continue;
                bool dup = false;
                for (uint32_t i = 0u; i < n_committed; ++i) {
                    if (committed[i] == st) { dup = true; break; }
                }
                if (dup) continue;
                committed[n_committed++] = st;
                std::copy(st->s_pending.begin(), st->s_pending.end(), st->s_state.begin());
                std::copy(st->conv_pending.begin(), st->conv_pending.end(), st->conv_state.begin());
            }
        });
    }
}

uint64_t sanitize_gdp_warmup_state(
    GdpSlotState& slot_state,
    float*        workspace_buf,
    size_t        workspace_len,
    bool          zero_state
) noexcept {
    uint64_t sanitized = 0u;
    auto clean_vec = [&](std::vector<float>& v) {
        if (zero_state) {
            for (float& x : v) {
                if (!std::isfinite(x)) ++sanitized;
                x = 0.0f;
            }
        } else {
            for (float& x : v) {
                if (!std::isfinite(x)) {
                    x = 0.0f;
                    ++sanitized;
                }
            }
        }
    };
    for (auto& layer : slot_state.layers) {
        clean_vec(layer.s_state);
        clean_vec(layer.conv_state);
        clean_vec(layer.s_pending);
        clean_vec(layer.conv_pending);
    }
    if (workspace_buf != nullptr && workspace_len > 0u) {
        for (size_t i = 0u; i < workspace_len; ++i) {
            if (zero_state || !std::isfinite(workspace_buf[i])) {
                if (!std::isfinite(workspace_buf[i])) ++sanitized;
                workspace_buf[i] = 0.0f;
            }
        }
    }
    return sanitized;
}

void zero_pad_rows(
    gpu::Stream& stream,
    float*       buf,
    uint32_t     active_rows,
    uint32_t     total_rows,
    uint32_t     row_stride
) {
    stream.enqueue([=]() {
        if (buf == nullptr || active_rows >= total_rows || row_stride == 0u) return;
        const size_t start = static_cast<size_t>(active_rows) * row_stride;
        const size_t count = static_cast<size_t>(total_rows - active_rows) * row_stride;
        std::fill_n(buf + start, count, 0.0f);
    });
}

} // namespace strata::nemochonk
