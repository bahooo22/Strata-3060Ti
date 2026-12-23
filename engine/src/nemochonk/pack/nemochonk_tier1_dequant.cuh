// pack: nemochonk_tier1_dequant.cuh - part 02 of the nemochonk_tier1_accel split. tier1 dequant: sk/e8p unpack, matrix row dequant, fused expert tile
// -----------------------------------------------------------------------------
inline void unpack_sk_subgroup_to_u8(
    uint8_t        code_id,
    const uint8_t* pl,
    uint32_t       g,
    uint8_t        q_u8[64]
) noexcept {
    if (code_id == CODEC_S2_K) {
        const uint8_t* p = pl + g * 16u;
        for (uint32_t i = 0u; i < 16u; ++i) {
            const uint8_t b = p[i];
            q_u8[4u * i + 0u] = b & 0x03u;
            q_u8[4u * i + 1u] = (b >> 2) & 0x03u;
            q_u8[4u * i + 2u] = (b >> 4) & 0x03u;
            q_u8[4u * i + 3u] = (b >> 6) & 0x03u;
        }
    } else if (code_id == CODEC_S3_K) {
        const uint8_t* p_lo = pl + g * 16u;
        const uint8_t* p_hi = pl + 64u + g * 8u;
        for (uint32_t i = 0u; i < 16u; ++i) {
            const uint8_t b = p_lo[i];
            q_u8[4u * i + 0u] = b & 0x03u;
            q_u8[4u * i + 1u] = (b >> 2) & 0x03u;
            q_u8[4u * i + 2u] = (b >> 4) & 0x03u;
            q_u8[4u * i + 3u] = (b >> 6) & 0x03u;
        }
        for (uint32_t m = 0u; m < 8u; ++m) {
            const uint8_t h = p_hi[m];
            for (uint32_t c = 0u; c < 8u; ++c) {
                q_u8[8u * m + c] |= static_cast<uint8_t>(((h >> c) & 0x01u) << 2);
            }
        }
    } else if (code_id == CODEC_S4_K) {
        const uint8_t* p = pl + g * 32u;
        for (uint32_t i = 0u; i < 32u; ++i) {
            const uint8_t b = p[i];
            q_u8[2u * i + 0u] = b & 0x0Fu;
            q_u8[2u * i + 1u] = (b >> 4) & 0x0Fu;
        }
    } else if (code_id == CODEC_S5_K) {
        const uint8_t* p_lo = pl + g * 32u;
        const uint8_t* p_hi = pl + 128u + g * 8u;
        for (uint32_t i = 0u; i < 32u; ++i) {
            const uint8_t b = p_lo[i];
            q_u8[2u * i + 0u] = b & 0x0Fu;
            q_u8[2u * i + 1u] = (b >> 4) & 0x0Fu;
        }
        for (uint32_t m = 0u; m < 8u; ++m) {
            const uint8_t h = p_hi[m];
            for (uint32_t c = 0u; c < 8u; ++c) {
                q_u8[8u * m + c] |= static_cast<uint8_t>(((h >> c) & 0x01u) << 4);
            }
        }
    } else if (code_id == CODEC_S6_K) {
        const uint8_t* p_lo = pl + g * 32u;
        const uint8_t* p_hi = pl + 128u + g * 16u;
        for (uint32_t i = 0u; i < 32u; ++i) {
            const uint8_t b = p_lo[i];
            q_u8[2u * i + 0u] = b & 0x0Fu;
            q_u8[2u * i + 1u] = (b >> 4) & 0x0Fu;
        }
        for (uint32_t m = 0u; m < 16u; ++m) {
            const uint8_t h = p_hi[m];
            q_u8[4u * m + 0u] |= static_cast<uint8_t>((h & 0x03u) << 4);
            q_u8[4u * m + 1u] |= static_cast<uint8_t>(((h >> 2) & 0x03u) << 4);
            q_u8[4u * m + 2u] |= static_cast<uint8_t>(((h >> 4) & 0x03u) << 4);
            q_u8[4u * m + 3u] |= static_cast<uint8_t>(((h >> 6) & 0x03u) << 4);
        }
    }
}

inline void unpack_e8p_subgroup_to_s8(
    const uint8_t* pl,
    uint32_t       g,
    const uint8_t* e8p_flat,
    int8_t         w_s8[64]
) noexcept {
    const uint8_t* pg = pl + g * 16u;
    for (uint32_t b8 = 0u; b8 < 8u; ++b8) {
        const uint8_t  idx8  = pg[2u * b8 + 0u];
        const uint8_t  sgn8  = pg[2u * b8 + 1u];
        const uint32_t gx_lo = ld32_u16(e8p_flat + static_cast<size_t>(idx8) * 8u + 0u);
        const uint32_t gx_hi = ld32_u16(e8p_flat + static_cast<size_t>(idx8) * 8u + 4u);
        const uint32_t sx_lo = signed8_e8p(gx_lo, static_cast<uint32_t>(sgn8 & 0x0Fu));
        const uint32_t sx_hi = signed8_e8p(gx_hi, static_cast<uint32_t>(sgn8 >> 4));
        std::memcpy(w_s8 + b8 * 8u + 0u, &sx_lo, sizeof(uint32_t));
        std::memcpy(w_s8 + b8 * 8u + 4u, &sx_hi, sizeof(uint32_t));
    }
}

inline float unsigned_sk_half(uint8_t code_id) noexcept {
    switch (code_id) {
        case CODEC_S2_K: return 1.5f;
        case CODEC_S3_K: return 3.5f;
        case CODEC_S4_K: return 7.5f;
        case CODEC_S5_K: return 15.5f;
        case CODEC_S6_K: return 31.5f;
        default:         return 0.0f;
    }
}

inline void dequant_matrix_row_with_e8p(
    const QuantizedMatrix& mat,
    uint32_t               row,
    float*                 out_f32,
    const uint8_t*         e8p_flat,
    const CodecOps*        codec_ops
) noexcept {
    if (codec_ops != nullptr && codec_ops->dequantize_row_fn != nullptr && mat.code_id != CODEC_MXFP4) {
        const uint32_t K = mat.cols;
        const uint32_t stride = (mat.code_id == CODEC_F32) ? K * 4u
                              : (mat.code_id == CODEC_BF16) ? K * 2u
                              : (K / kSuperblockWeights) * codec_bytes_per_256(mat.code_id);
        codec_ops->dequantize_row_fn(
            codec_ops->ctx, mat.code_id,
            mat.data() + static_cast<size_t>(row) * stride,
            K, out_f32, e8p_flat
        );
        return;
    }
    builtin_dequantize_matrix_row(mat, row, out_f32, e8p_flat);
}

// Compute tile-batched `W2 [D_lat, H_e]` contribution from hidden slice `[h0 .. h0 + cur_h)`
// for `m_tile` rows, loading each `W2` row/superblock ONCE across all active rows in the tile.
inline void accumulate_w2_tile_for_rows(
    const QuantizedMatrix&     w2,
    uint32_t                   h0,
    uint32_t                   cur_h,
    uint32_t                   m_tile,
    uint32_t                   tile_h_stride,
    const float*               tile_hidden,
    const BlockQ8_1_G32*       tile_q8_g32,
    const BlockQ8_1_G64*       tile_q8_g64,
    const uint8_t*             tile_nz_mask,
    uint32_t                   n_sub128,
    bool                       use_q8_1,
    bool                       use_zero_skip,
    const uint8_t*             e8p_flat,
    const CodecOps*            codec_ops,
    float*                     w_row_scratch,
    float*                     tile_y,
    uint32_t                   latent_dim,
    uint32_t&                  out_zero_tiles_skipped,
    uint32_t&                  out_total_tiles_processed
) noexcept {
    const uint8_t* base = w2.data();
    if (base == nullptr || cur_h == 0u) return;

    std::vector<uint8_t> sub_any_nz(n_sub128, 1u);
    if (use_zero_skip && tile_nz_mask != nullptr) {
        for (uint32_t s = 0u; s < n_sub128; ++s) {
            uint8_t any_nz = 0u;
            for (uint32_t t = 0u; t < m_tile; ++t) {
                ++out_total_tiles_processed;
                if (tile_nz_mask[t * n_sub128 + s] != 0u) {
                    any_nz = 1u;
                } else {
                    ++out_zero_tiles_skipped;
                }
            }
            sub_any_nz[s] = any_nz;
        }
    } else {
        out_total_tiles_processed += m_tile * n_sub128;
    }

    if (use_q8_1 && w2.code_id == CODEC_MXFP4 && (cur_h % 32u) == 0u && tile_q8_g32 != nullptr) {
        const uint32_t H_e       = w2.cols;
        const uint32_t k_half    = H_e / 2u;
        const uint32_t k_blk     = H_e / 32u;
        const uint32_t b_start   = h0 / 32u;
        const uint32_t n_b_tile  = cur_h / 32u;
        const uint32_t q_stride  = tile_h_stride / 32u;
        const uint8_t* w_plane   = base;
        const uint8_t* s_plane   = base + static_cast<size_t>(w2.rows) * k_half;

        for (uint32_t d = 0u; d < latent_dim; ++d) {
            const uint8_t* w_row = w_plane + static_cast<size_t>(d) * k_half;
            const uint8_t* s_row = s_plane + static_cast<size_t>(d) * k_blk;

            for (uint32_t b = 0u; b < n_b_tile; ++b) {
                const uint32_t s_idx = b / 4u;
                if (s_idx < n_sub128 && sub_any_nz[s_idx] == 0u) {
                    continue;
                }
                const uint32_t gb = b_start + b;
                const uint8_t  e  = s_row[gb];
                const float    half_sc = (e == 255u)
                    ? std::numeric_limits<float>::quiet_NaN()
                    : std::ldexp(1.0f, static_cast<int>(e) - 128);
                const uint8_t* wb = w_row + static_cast<size_t>(gb) * 16u;

                int8_t w2x[32];
                for (uint32_t j = 0u; j < 16u; ++j) {
                    const uint8_t bv = wb[j];
                    w2x[2u * j + 0u] = kMxfp4DoubledInt8Lut[bv & 0x0Fu];
                    w2x[2u * j + 1u] = kMxfp4DoubledInt8Lut[(bv >> 4) & 0x0Fu];
                }

                for (uint32_t t = 0u; t < m_tile; ++t) {
                    if (use_zero_skip && tile_nz_mask != nullptr && s_idx < n_sub128 &&
                        tile_nz_mask[t * n_sub128 + s_idx] == 0u) {
                        continue;
                    }
                    const BlockQ8_1_G32& xb = tile_q8_g32[t * q_stride + b];
                    if (xb.d == 0.0f) continue;
                    int32_t isum = 0;
                    for (uint32_t k = 0u; k < 32u; k += 4u) {
                        int32_t ws = 0, xs = 0;
                        std::memcpy(&ws, w2x + k, 4u);
                        std::memcpy(&xs, xb.qs + k, 4u);
                        isum = gpu::dp4a_s32(ws, xs, isum);
                    }
                    tile_y[t * latent_dim + d] += (half_sc * xb.d) * static_cast<float>(isum);
                }
            }
        }
        return;
    }

    const bool is_sk_codec =
        (w2.code_id == CODEC_S2_E8P || w2.code_id == CODEC_S2_K || w2.code_id == CODEC_S3_K ||
         w2.code_id == CODEC_S4_K || w2.code_id == CODEC_S5_K || w2.code_id == CODEC_S6_K ||
         w2.code_id == CODEC_S8_K);

    if (use_q8_1 && is_sk_codec && (h0 % 256u) == 0u && (cur_h % 256u) == 0u && tile_q8_g64 != nullptr) {
        const uint32_t H_e      = w2.cols;
        const uint32_t n_sb     = H_e / kSuperblockWeights;
        const uint32_t sb_bytes = codec_bytes_per_256(w2.code_id);
        const uint32_t sb0      = h0 / kSuperblockWeights;
        const uint32_t n_sb_t   = cur_h / kSuperblockWeights;
        const uint32_t q_stride = tile_h_stride / 64u;
        const float    half     = unsigned_sk_half(w2.code_id);

        for (uint32_t d = 0u; d < latent_dim; ++d) {
            const uint8_t* row_ptr = base + static_cast<size_t>(d) * n_sb * sb_bytes;
            for (uint32_t sb_local = 0u; sb_local < n_sb_t; ++sb_local) {
                const uint32_t s_idx_base = sb_local * 2u;
                if (s_idx_base + 1u < n_sub128 &&
                    sub_any_nz[s_idx_base] == 0u && sub_any_nz[s_idx_base + 1u] == 0u) {
                    continue;
                }
                const uint8_t* bp = row_ptr + static_cast<size_t>(sb0 + sb_local) * sb_bytes;
                const float    d_eff = fp16_to_fp32(read_u16_unaligned(bp));
                const uint8_t* pl    = bp + 6u;

                for (uint32_t g = 0u; g < 4u; ++g) {
                    const uint32_t s_idx = s_idx_base + (g >> 1);
                    if (s_idx < n_sub128 && sub_any_nz[s_idx] == 0u) continue;
                    const float eff = d_eff * (static_cast<float>(bp[2u + g]) / 255.0f);
                    const uint32_t qb_idx = sb_local * 4u + g;

                    if (w2.code_id == CODEC_S8_K) {
                        const int8_t* wg = reinterpret_cast<const int8_t*>(pl + g * 64u);
                        for (uint32_t t = 0u; t < m_tile; ++t) {
                            if (use_zero_skip && tile_nz_mask != nullptr && s_idx < n_sub128 &&
                                tile_nz_mask[t * n_sub128 + s_idx] == 0u) {
                                continue;
                            }
                            const BlockQ8_1_G64& xb = tile_q8_g64[t * q_stride + qb_idx];
                            if (xb.d == 0.0f) continue;
                            int32_t isum = 0;
                            for (uint32_t k = 0u; k < 64u; k += 4u) {
                                int32_t ws = 0, xs = 0;
                                std::memcpy(&ws, wg + k, 4u);
                                std::memcpy(&xs, xb.qs + k, 4u);
                                isum = gpu::dp4a_s32(ws, xs, isum);
                            }
                            tile_y[t * latent_dim + d] += (eff * xb.d) * static_cast<float>(isum);
                        }
                    } else if (w2.code_id == CODEC_S2_E8P) {
                        int8_t w_s8[64];
                        unpack_e8p_subgroup_to_s8(pl, g, e8p_flat, w_s8);
                        for (uint32_t t = 0u; t < m_tile; ++t) {
                            if (use_zero_skip && tile_nz_mask != nullptr && s_idx < n_sub128 &&
                                tile_nz_mask[t * n_sub128 + s_idx] == 0u) {
                                continue;
                            }
                            const BlockQ8_1_G64& xb = tile_q8_g64[t * q_stride + qb_idx];
                            if (xb.d == 0.0f) continue;
                            int32_t isum = 0;
                            for (uint32_t k = 0u; k < 64u; k += 4u) {
                                int32_t ws = 0, xs = 0;
                                std::memcpy(&ws, w_s8 + k, 4u);
                                std::memcpy(&xs, xb.qs + k, 4u);
                                isum = gpu::dp4a_s32(ws, xs, isum);
                            }
                            tile_y[t * latent_dim + d] += (eff * xb.d) * static_cast<float>(isum);
                        }
                    } else {
                        uint8_t q_u8[64];
                        unpack_sk_subgroup_to_u8(w2.code_id, pl, g, q_u8);
                        for (uint32_t t = 0u; t < m_tile; ++t) {
                            if (use_zero_skip && tile_nz_mask != nullptr && s_idx < n_sub128 &&
                                tile_nz_mask[t * n_sub128 + s_idx] == 0u) {
                                continue;
                            }
                            const BlockQ8_1_G64& xb = tile_q8_g64[t * q_stride + qb_idx];
                            if (xb.d == 0.0f) continue;
                            int32_t isum = 0;
                            for (uint32_t k = 0u; k < 64u; k += 4u) {
                                int32_t  xs = 0;
                                uint32_t wu = 0u;
                                std::memcpy(&xs, xb.qs + k, 4u);
                                std::memcpy(&wu, q_u8 + k, 4u);
                                isum = gpu::dp4a_su32(xs, wu, isum);
                            }
                            tile_y[t * latent_dim + d] +=
                                (eff * xb.d) * (static_cast<float>(isum) - half * xb.sum_q);
                        }
                    }
                }
            }
        }
        return;
    }

    // Exact FP32 W2 tile fallback (`!use_q8_1`, `CODEC_BF16`, `CODEC_F32`, or non-256 aligned sub-range)
    const uint32_t H_e = w2.cols;
    std::vector<float> full_w2_row;
    if (h0 != 0u || cur_h != H_e) {
        full_w2_row.resize(H_e, 0.0f);
    }
    for (uint32_t d = 0u; d < latent_dim; ++d) {
        float* row_vals = full_w2_row.empty() ? w_row_scratch : full_w2_row.data();
        dequant_matrix_row_with_e8p(w2, d, row_vals, e8p_flat, codec_ops);
        const float* wr = row_vals + h0;

        for (uint32_t s = 0u; s < n_sub128; ++s) {
            if (use_zero_skip && sub_any_nz[s] == 0u) continue;
            const uint32_t k0 = s * 128u;
            const uint32_t k1 = std::min(cur_h, k0 + 128u);
            for (uint32_t t = 0u; t < m_tile; ++t) {
                if (use_zero_skip && tile_nz_mask != nullptr && tile_nz_mask[t * n_sub128 + s] == 0u) {
                    continue;
                }
                const float* ht = tile_hidden + t * tile_h_stride;
                float acc = 0.0f;
                for (uint32_t k = k0; k < k1; ++k) {
                    acc += wr[k] * ht[k];
                }
                tile_y[t * latent_dim + d] += acc;
            }
        }
    }
}

// Execute fused `W1 -> Clamped-ReLU^2 -> FWHT-128 -> Q8_1 -> W2` over `[m_tile]` rows
// assigned to one expert, reading W1 & W2 slabs ONCE per tile without full [M*top_k, H_e] alloc.
inline void execute_expert_tile_fused(
    const QuantizedMatrix&     w1,
    const QuantizedMatrix&     w2,
    bool                       apply_w1_fwht,
    bool                       apply_w2_fwht,
    uint32_t                   latent_dim,
    uint32_t                   exp_hid,
    float                      clamp_scale,
    uint32_t                   tile_h_cfg,
    const float*               z_in_batch,
    const BucketItem*          items,
    uint32_t                   m_tile,
    const BucketedMoeOptions&  opts,
    const uint8_t*             e8p_flat,
    const CodecOps*            codec_ops,
    BucketedMoeWorkspace&      ws,
    float*                     pair_out_base,
    uint32_t                   top_k_stride,
    BucketedMoeTelemetry&      telem
) noexcept {
    uint32_t tile_h = std::min(exp_hid, std::max(128u, tile_h_cfg));
    if (w2.code_id == CODEC_MXFP4) {
        if ((tile_h % 32u) != 0u) tile_h = exp_hid;
    } else if (w2.code_id != CODEC_F32 && w2.code_id != CODEC_BF16) {
        if ((tile_h % kSuperblockWeights) != 0u) {
            tile_h = (exp_hid >= kSuperblockWeights && (exp_hid % kSuperblockWeights) == 0u)
                   ? kSuperblockWeights
                   : exp_hid;
        }
    }
    if (tile_h == 0u) tile_h = exp_hid;

    const uint32_t max_sub128 = (tile_h + 127u) / 128u;
    const size_t need_hid = static_cast<size_t>(m_tile) * tile_h;
    if (ws.tile_hidden.size() < need_hid) ws.tile_hidden.resize(need_hid, 0.0f);
    if (ws.tile_y.size() < static_cast<size_t>(m_tile) * latent_dim) {
        ws.tile_y.resize(static_cast<size_t>(m_tile) * latent_dim, 0.0f);
    }
    if (ws.tile_q8_g32.size() < static_cast<size_t>(m_tile) * ((tile_h + 31u) / 32u)) {
        ws.tile_q8_g32.resize(static_cast<size_t>(m_tile) * ((tile_h + 31u) / 32u));
    }
    if (ws.tile_q8_g64.size() < static_cast<size_t>(m_tile) * ((tile_h + 63u) / 64u)) {
        ws.tile_q8_g64.resize(static_cast<size_t>(m_tile) * ((tile_h + 63u) / 64u));
    }
    if (ws.tile_nz_mask.size() < static_cast<size_t>(m_tile) * max_sub128) {
        ws.tile_nz_mask.resize(static_cast<size_t>(m_tile) * max_sub128, 0u);
    }
    if (ws.w_row_scratch.size() < std::max(latent_dim, tile_h)) {
        ws.w_row_scratch.resize(std::max(latent_dim, tile_h), 0.0f);
    }

    // Gather `z_in` rows for this tile (and optionally apply `w1_fwht128`)
    std::vector<float> z_tile(static_cast<size_t>(m_tile) * latent_dim, 0.0f);
    for (uint32_t t = 0u; t < m_tile; ++t) {
        const float* src_z = z_in_batch + static_cast<size_t>(items[t].row_idx) * latent_dim;
        float*       dst_z = z_tile.data() + static_cast<size_t>(t) * latent_dim;
        std::copy_n(src_z, latent_dim, dst_z);
        if (apply_w1_fwht && latent_dim >= 128u && (latent_dim % 128u) == 0u) {
            fwht128_blocks_inplace(dst_z, latent_dim);
        }
    }

    std::fill_n(ws.tile_y.data(), static_cast<size_t>(m_tile) * latent_dim, 0.0f);

    for (uint32_t h0 = 0u; h0 < exp_hid; h0 += tile_h) {
        const uint32_t cur_h    = std::min(tile_h, exp_hid - h0);
        const uint32_t n_sub128 = (cur_h + 127u) / 128u;

        // 1) Fused W1 tile: load each W1 row `h` ONCE across all `m_tile` rows + Clamped-ReLU^2
        for (uint32_t hh = 0u; hh < cur_h; ++hh) {
            dequant_matrix_row_with_e8p(w1, h0 + hh, ws.w_row_scratch.data(), e8p_flat, codec_ops);
            for (uint32_t t = 0u; t < m_tile; ++t) {
                const float* zt = z_tile.data() + static_cast<size_t>(t) * latent_dim;
                float acc = 0.0f;
                for (uint32_t d = 0u; d < latent_dim; ++d) {
                    acc += ws.w_row_scratch[d] * zt[d];
                }
                ws.tile_hidden[static_cast<size_t>(t) * tile_h + hh] = clamped_relu2(acc, clamp_scale);
            }
        }

        // 2) Zero-block skip detection + conditional FWHT-128 + Q8_1 quantization inside working tile
        for (uint32_t t = 0u; t < m_tile; ++t) {
            float* ht = ws.tile_hidden.data() + static_cast<size_t>(t) * tile_h;
            for (uint32_t s = 0u; s < n_sub128; ++s) {
                const uint32_t k0 = s * 128u;
                const uint32_t k1 = std::min(cur_h, k0 + 128u);
                bool nz = !opts.use_zero_block_skip;
                if (!nz) {
                    for (uint32_t k = k0; k < k1; ++k) {
                        if (ht[k] != 0.0f) {
                            nz = true;
                            break;
                        }
                    }
                }
                ws.tile_nz_mask[t * n_sub128 + s] = nz ? 1u : 0u;
                if (nz && apply_w2_fwht && (k1 - k0) == 128u) {
                    fwht128_blocks_inplace(ht + k0, 128u);
                }
            }

            if (opts.use_q8_1_bridge) {
                if (w2.code_id == CODEC_MXFP4 && (cur_h % 32u) == 0u) {
                    quantize_row_q8_1_g32(
                        ht, ws.tile_q8_g32.data() + static_cast<size_t>(t) * (tile_h / 32u), cur_h
                    );
                } else if ((cur_h % 64u) == 0u) {
                    quantize_row_q8_1_g64(
                        ht, ws.tile_q8_g64.data() + static_cast<size_t>(t) * (tile_h / 64u), cur_h
                    );
                }
            }
        }

        // 3) Fused W2 tile accumulation using W2 weights loaded once per tile
        accumulate_w2_tile_for_rows(
            w2, h0, cur_h, m_tile, tile_h,
            ws.tile_hidden.data(),
            ws.tile_q8_g32.data(),
            ws.tile_q8_g64.data(),
            ws.tile_nz_mask.data(),
            n_sub128,
            opts.use_q8_1_bridge,
            opts.use_zero_block_skip,
            e8p_flat,
            codec_ops,
            ws.w_row_scratch.data(),
            ws.tile_y.data(),
            latent_dim,
            telem.zero_tiles_skipped,
            telem.total_tiles_processed
        );
    }

    for (uint32_t t = 0u; t < m_tile; ++t) {
        const size_t pair_idx = static_cast<size_t>(items[t].row_idx) * top_k_stride + items[t].route_slot;
        std::copy_n(
            ws.tile_y.data() + static_cast<size_t>(t) * latent_dim,
            latent_dim,
            pair_out_base + pair_idx * latent_dim
        );
    }
}

inline void compute_shared_expert_rows(
    const ModelConfig&    cfg,
    const MoeLayerParams& params,
    const float*          x_shared,
    uint32_t              M,
    const uint8_t*        active_mask,
    const uint8_t*        e8p_flat,
    const CodecOps*       codec_ops,
    float*                sh_hidden_buf,
    float*                u_shared_out
) noexcept {
    const uint32_t dim    = cfg.dim;
    const uint32_t sh_hid = cfg.shared_hidden_dim;
    const float    clamp  = cfg.clamp_scale;
    const bool has_shared = !params.shared_w1.empty() && !params.shared_w2.empty();

    for (uint32_t m = 0u; m < M; ++m) {
        float* ush = u_shared_out + static_cast<size_t>(m) * dim;
        if (!has_shared || (active_mask != nullptr && active_mask[m] == 0u) || x_shared == nullptr) {
            std::fill_n(ush, dim, 0.0f);
            continue;
        }
        const float* xsh = x_shared + static_cast<size_t>(m) * dim;
        float*       sh  = sh_hidden_buf + static_cast<size_t>(m) * sh_hid;
        for (uint32_t h = 0u; h < sh_hid; ++h) {
            const float z = quantized_dot_row(params.shared_w1, h, xsh, e8p_flat, codec_ops);
            sh[h] = clamped_relu2(z, clamp);
        }
        for (uint32_t i = 0u; i < dim; ++i) {
            ush[i] = quantized_dot_row(params.shared_w2, i, sh, e8p_flat, codec_ops);
        }
    }
}

inline void finalize_moe_combine_rows(
    const ModelConfig&    cfg,
    const MoeLayerParams& params,
    uint32_t              M,
    uint32_t              top_k,
    uint32_t              top_k_stride,
    const float*          topk_weights,
    const float*          pair_out,
    const float*          host_partial,
    const float*          u_shared,
    const uint8_t*        active_mask,
    const uint8_t*        e8p_flat,
    const CodecOps*       codec_ops,
    float*                z_routed_buf,
    float*                z_norm_buf,
    float*                u_routed_buf,
    float*                u_ffn
) noexcept {
    const uint32_t dim        = cfg.dim;
    const uint32_t latent_dim = cfg.latent_dim;
    const float    eps        = cfg.rms_eps;
    const bool     has_up     = !params.up_proj.empty();

    for (uint32_t m = 0u; m < M; ++m) {
        float* ym = u_ffn + static_cast<size_t>(m) * dim;
        if (active_mask != nullptr && active_mask[m] == 0u) {
            std::fill_n(ym, dim, 0.0f);
            continue;
        }
        float* zr = z_routed_buf + static_cast<size_t>(m) * latent_dim;
        if (host_partial != nullptr) {
            std::copy_n(host_partial + static_cast<size_t>(m) * latent_dim, latent_dim, zr);
        } else {
            std::fill_n(zr, latent_dim, 0.0f);
        }

        // Fixed `r = 0..top_k-1` order preserves C1 vs C8 bitwise determinism
        for (uint32_t r = 0u; r < top_k; ++r) {
            const size_t pr = static_cast<size_t>(m) * top_k_stride + r;
            const float  gw = topk_weights[pr];
            const float* po = pair_out + pr * latent_dim;
            for (uint32_t d = 0u; d < latent_dim; ++d) {
                zr[d] += gw * po[d];
            }
        }

        float* zn = z_norm_buf + static_cast<size_t>(m) * latent_dim;
        rmsnorm_row(zr, nullptr, zn, latent_dim, eps);

        float* ur = u_routed_buf + static_cast<size_t>(m) * dim;
        if (has_up) {
            for (uint32_t i = 0u; i < dim; ++i) {
                ur[i] = quantized_dot_row(params.up_proj, i, zn, e8p_flat, codec_ops);
            }
        } else {
            const uint32_t copy_n = std::min(dim, latent_dim);
            std::copy_n(zn, copy_n, ur);
            if (copy_n < dim) std::fill(ur + copy_n, ur + dim, 0.0f);
        }

        const float* ush = u_shared + static_cast<size_t>(m) * dim;
        for (uint32_t i = 0u; i < dim; ++i) {
            ym[i] = ur[i] + ush[i];
        }
    }
}

} // namespace

// -----------------------------------------------------------------------------
