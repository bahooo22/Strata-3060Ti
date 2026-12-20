// pack: nemochonk_ep_multigpu.cu
#include "nemochonk_ep_multigpu_part01.cuh"
#include "nemochonk_ep_multigpu_part02.cuh"
#include "nemochonk_ep_multigpu_part03.cuh"
#include "nemochonk_ep_multigpu_part04.cuh"
#include "nemochonk_ep_multigpu_part05.cuh"
            quantized_matmul_batch_exact(
                sh_shard.w2_shard, sh_hc_ptrs.data(), sh_u_ptrs.data(), n_active, e8p_table_, cops
            );
        }
    };

    EpTransportStepStats tstats{};
    if (!transport_.dispatch_and_reduce(
            M,
            z_in_.data(),
            x_shared,
            active_mask,
            row_rank_masks_.data(),
            static_cast<uint32_t>(packed_bitmap_.size()),
            worker_fn,
            z_routed_.data(),
            u_shared_.data(),
            &tstats,
            err)) {
        return false;
    }

    // 4. Unit-gain `RMSNorm_1(z_routed)` + batched `up_proj` + combine `u_routed + u_shared`
    std::vector<const float*> active_znorm_ptrs(n_active);
    std::vector<float*>       active_urouted_ptrs(n_active);
    for (uint32_t idx = 0u; idx < n_active; ++idx) {
        const uint32_t m = active_row_ids[idx];
        rmsnorm_row(
            z_routed_.data() + static_cast<size_t>(m) * lat_dim,
            nullptr,
            z_norm_.data() + static_cast<size_t>(m) * lat_dim,
            lat_dim,
            eps
        );
        active_znorm_ptrs[idx]   = z_norm_.data()   + static_cast<size_t>(m) * lat_dim;
        active_urouted_ptrs[idx] = u_routed_.data() + static_cast<size_t>(m) * dim;
    }

    quantized_matmul_batch_exact(
        mp.up_proj, active_znorm_ptrs.data(), active_urouted_ptrs.data(), n_active, e8p_table_, cops
    );

    for (uint32_t m : active_row_ids) {
        const float* ur = u_routed_.data() + static_cast<size_t>(m) * dim;
        const float* us = u_shared_.data() + static_cast<size_t>(m) * dim;
        float*       ym = u_ffn            + static_cast<size_t>(m) * dim;
        for (uint32_t i = 0u; i < dim; ++i) {
            ym[i] = ur[i] + us[i];
        }
    }

    // 5. Update telemetry
    uint32_t total_host_misses = 0u;
    for (uint32_t p = 0u; p < W; ++p) {
        total_host_misses += rank_host_misses[p].value;
        telemetry_.per_rank_hit_counts[p] += rank_hits[p];
    }
    const uint64_t full_oneway = static_cast<uint64_t>(M) * dim * sizeof(float) * W;
    const uint64_t full_bidir  = 2ull * full_oneway;

    ++telemetry_.total_layer_calls;
    telemetry_.bytes_transferred_latent               += tstats.bytes_transferred_latent;
    telemetry_.bytes_transferred_shared               += tstats.bytes_transferred_shared;
    telemetry_.full_dim_fp32_oneway_bytes             += full_oneway;
    telemetry_.full_dim_fp32_bidir_bytes              += full_bidir;
    telemetry_.total_skipped_rank_row_transmissions   += tstats.skipped_rank_row_transmissions;
    telemetry_.total_host_miss_dispatches             += total_host_misses;
    if (telemetry_.bytes_transferred_latent > 0ull) {
        telemetry_.compression_ratio_vs_full_dim =
            static_cast<double>(telemetry_.full_dim_fp32_bidir_bytes) /
            static_cast<double>(telemetry_.bytes_transferred_latent);
    } else {
        telemetry_.compression_ratio_vs_full_dim = 1.0;
    }

    if (out_metrics != nullptr) {
        EpLayerMetrics lm{};
        lm.moe_slot                       = moe_slot;
        lm.batch_rows                     = M;
        lm.active_rows                    = n_active;
        lm.bytes_transferred_latent       = tstats.bytes_transferred_latent;
        lm.bytes_transferred_scatter      = tstats.bytes_transferred_scatter;
        lm.bytes_transferred_gather       = tstats.bytes_transferred_gather;
        lm.bytes_transferred_bitmap       = tstats.bytes_transferred_bitmap;
        lm.bytes_transferred_shared       = tstats.bytes_transferred_shared;
        lm.full_dim_fp32_oneway_bytes     = full_oneway;
        lm.full_dim_fp32_bidir_bytes      = full_bidir;
        lm.compression_ratio_vs_full_dim  = (tstats.bytes_transferred_latent > 0ull)
            ? (static_cast<double>(full_bidir) / static_cast<double>(tstats.bytes_transferred_latent))
            : 1.0;
        lm.latent_to_full_oneway_ratio    = (full_oneway > 0ull)
            ? (static_cast<double>(tstats.bytes_transferred_latent) / static_cast<double>(full_oneway))
            : 0.0;
        lm.skipped_rank_row_transmissions = tstats.skipped_rank_row_transmissions;
        lm.host_miss_dispatches           = total_host_misses;
        lm.per_rank_hit_counts            = std::move(rank_hits);
        lm.per_rank_rows_dispatched       = std::move(tstats.per_rank_rows_dispatched);
        lm.per_rank_shared_cols.resize(W);
        lm.per_rank_shared_weight_bytes.resize(W);
        for (uint32_t p = 0u; p < W; ++p) {
            lm.per_rank_shared_cols[p]         = layer_shards_[moe_slot].shared_by_rank[p].col_count;
            lm.per_rank_shared_weight_bytes[p] = layer_shards_[moe_slot].shared_by_rank[p].shard_bytes;
        }
        *out_metrics = std::move(lm);
    }

    return true;
}

bool EpShortcutMoEExecutor::forward_all_moe_layers(
    const float*                 x_sc_init,
    const float*                 x_shared_init,
    float*                       u_ffn_out,
    uint32_t                     M,
    const uint8_t*               active_mask,
    std::vector<EpLayerMetrics>* out_per_layer_metrics,
    std::string*                 err
) {
    if (!initialized_) {
        if (err) *err = "EpShortcutMoEExecutor is not initialized";
        return false;
    }
    if (M == 0u || M > transport_.options().max_rows) {
        if (err) *err = "M out of valid [1 .. max_rows] range";
        return false;
    }
    if (x_sc_init == nullptr || x_shared_init == nullptr || u_ffn_out == nullptr) {
        if (err) *err = "Null buffer in forward_all_moe_layers";
        return false;
    }

    const uint32_t dim = cfg_.dim;
    const size_t total_elems = static_cast<size_t>(M) * dim;
    std::vector<float> cur_sc(x_sc_init, x_sc_init + total_elems);
    std::vector<float> cur_sh(x_shared_init, x_shared_init + total_elems);
    std::vector<float> layer_u(total_elems, 0.0f);
    std::vector<float> mixed(dim, 0.0f);

    if (out_per_layer_metrics != nullptr) {
        out_per_layer_metrics->clear();
        out_per_layer_metrics->reserve(cfg_.n_moe_layers);
    }

    for (uint32_t m_slot = 0u; m_slot < cfg_.n_moe_layers; ++m_slot) {
        EpLayerMetrics lm{};
        if (!forward_layer(
                m_slot, cur_sc.data(), cur_sh.data(), layer_u.data(),
                M, active_mask, out_per_layer_metrics ? &lm : nullptr, err)) {
            return false;
        }
        if (out_per_layer_metrics != nullptr) {
            out_per_layer_metrics->push_back(std::move(lm));
        }

        if (m_slot + 1u < cfg_.n_moe_layers) {
            for (uint32_t r = 0u; r < M; ++r) {
                if (active_mask != nullptr && active_mask[r] == 0u) continue;
                const size_t off = static_cast<size_t>(r) * dim;
                for (uint32_t i = 0u; i < dim; ++i) {
                    mixed[i] = cur_sc[off + i] + 0.1f * layer_u[off + i];
                }
                rmsnorm_row(mixed.data(), nullptr, cur_sc.data() + off, dim, cfg_.rms_eps);
                for (uint32_t i = 0u; i < dim; ++i) {
                    mixed[i] = cur_sh[off + i] + 0.1f * layer_u[off + i];
                }
                rmsnorm_row(mixed.data(), nullptr, cur_sh.data() + off, dim, cfg_.rms_eps);
            }
        }
    }

    std::copy(layer_u.begin(), layer_u.end(), u_ffn_out);
    return true;
}

} // namespace strata::nemochonk
