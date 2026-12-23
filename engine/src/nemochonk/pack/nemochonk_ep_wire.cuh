// pack: nemochonk_ep_wire.cuh - part 02 of the nemochonk_ep_multigpu split. EP wire format: dequant superblock, quantized matmul, f32 wire compress
// -----------------------------------------------------------------------------
void dequant_superblock_256(
    uint8_t        code_id,
    const uint8_t* bp,
    float          dst[256],
    const uint8_t* e8p_table
) noexcept {
    const float D = fp16_to_fp32(read_u16_unaligned(bp));
    float eff[4]{};
    for (uint32_t g = 0u; g < 4u; ++g) {
        eff[g] = D * (static_cast<float>(bp[2u + g]) / 255.0f);
    }
    const uint8_t* pl = bp + 6u;

    switch (code_id) {
        case CODEC_S8_K: {
            const int8_t* q = reinterpret_cast<const int8_t*>(pl);
            for (uint32_t t = 0u; t < 256u; ++t) {
                dst[t] = eff[t >> 6] * static_cast<float>(q[t]);
            }
            break;
        }
        case CODEC_S6_K: {
            for (uint32_t t = 0u; t < 256u; ++t) {
                const uint32_t q = ((pl[t >> 1] >> (4u * (t & 1u))) & 0x0Fu) |
                                   (((pl[128u + (t >> 2)] >> (2u * (t & 3u))) & 0x03u) << 4);
                dst[t] = eff[t >> 6] * (static_cast<float>(q) - 31.5f);
            }
            break;
        }
        case CODEC_S5_K: {
            for (uint32_t t = 0u; t < 256u; ++t) {
                const uint32_t q = ((pl[t >> 1] >> (4u * (t & 1u))) & 0x0Fu) |
                                   (((pl[128u + (t >> 3)] >> (t & 7u)) & 0x01u) << 4);
                dst[t] = eff[t >> 6] * (static_cast<float>(q) - 15.5f);
            }
            break;
        }
        case CODEC_S4_K: {
            for (uint32_t t = 0u; t < 256u; ++t) {
                const uint32_t q = (pl[t >> 1] >> (4u * (t & 1u))) & 0x0Fu;
                dst[t] = eff[t >> 6] * (static_cast<float>(q) - 7.5f);
            }
            break;
        }
        case CODEC_S3_K: {
            for (uint32_t t = 0u; t < 256u; ++t) {
                const uint32_t q = ((pl[t >> 2] >> (2u * (t & 3u))) & 0x03u) |
                                   (((pl[64u + (t >> 3)] >> (t & 7u)) & 0x01u) << 2);
                dst[t] = eff[t >> 6] * (static_cast<float>(q) - 3.5f);
            }
            break;
        }
        case CODEC_S2_K: {
            for (uint32_t t = 0u; t < 256u; ++t) {
                const uint32_t q = (pl[t >> 2] >> (2u * (t & 3u))) & 0x03u;
                dst[t] = eff[t >> 6] * (static_cast<float>(q) - 1.5f);
            }
            break;
        }
        case CODEC_S2_E8P: {
            const uint8_t* e8p = e8p_table ? e8p_table : builtin_fallback_e8p_table().data();
            for (uint32_t b = 0u; b < 32u; ++b) {
                const uint8_t idx8 = pl[2u * b + 0u];
                const uint8_t sgn8 = pl[2u * b + 1u];
                const float sc = eff[b >> 3];
                for (uint32_t k = 0u; k < 8u; ++k) {
                    const uint8_t mag = e8p[static_cast<size_t>(idx8) * 8u + k];
                    dst[8u * b + k] = (mag == 0u) ? 0.0f
                        : sc * ((sgn8 & (1u << k)) ? -static_cast<float>(mag) : static_cast<float>(mag));
                }
            }
            break;
        }
        default: {
            std::fill_n(dst, 256u, 0.0f);
            break;
        }
    }
}

// Evaluates `Y[m, r] = dot(W[r, :], X[m, :])` for `m in [0 .. B - 1]`,
// dequantizing each weight row of `W` only ONCE across all `B` rows.
void quantized_matmul_batch_exact(
    const QuantizedMatrix& W,
    const float* const*    x_ptrs, // [B] pointers to [K] float rows
    float* const*          y_ptrs, // [B] pointers to [N] float rows (strided by row)
    uint32_t               B,
    const uint8_t*         e8p_table,
    const CodecOps*        codec_ops
) noexcept {
    if (B == 0u || W.empty()) {
        return;
    }
    const uint32_t N = W.rows;
    const uint32_t K = W.cols;
    const uint8_t* base = W.data();
    const uint8_t* e8p = e8p_table ? e8p_table : builtin_fallback_e8p_table().data();

    if (codec_ops != nullptr && codec_ops->dot_row_fn != nullptr && W.code_id != CODEC_MXFP4) {
        const uint32_t stride = (W.code_id == CODEC_F32) ? K * 4u
                              : (W.code_id == CODEC_BF16) ? K * 2u
                              : (K / kSuperblockWeights) * codec_bytes_per_256(W.code_id);
        for (uint32_t r = 0u; r < N; ++r) {
            const uint8_t* row_bytes = base + static_cast<size_t>(r) * stride;
            for (uint32_t b = 0u; b < B; ++b) {
                y_ptrs[b][r] = codec_ops->dot_row_fn(codec_ops->ctx, W.code_id, row_bytes, x_ptrs[b], K, e8p);
            }
        }
        return;
    }

    if (W.code_id == CODEC_F32) {
        for (uint32_t r = 0u; r < N; ++r) {
            const float* w = reinterpret_cast<const float*>(base) + static_cast<size_t>(r) * K;
            for (uint32_t b = 0u; b < B; ++b) {
                const float* xb = x_ptrs[b];
                float acc = 0.0f;
                for (uint32_t k = 0u; k < K; ++k) {
                    acc += w[k] * xb[k];
                }
                y_ptrs[b][r] = acc;
            }
        }
        return;
    }

    if (W.code_id == CODEC_BF16) {
        std::array<float, 64> acc_stack{};
        std::vector<float> acc_heap;
        float* acc = acc_stack.data();
        if (B > 64u) {
            acc_heap.assign(B, 0.0f);
            acc = acc_heap.data();
        }
        for (uint32_t r = 0u; r < N; ++r) {
            const uint16_t* w = reinterpret_cast<const uint16_t*>(base) + static_cast<size_t>(r) * K;
            std::fill_n(acc, B, 0.0f);
            for (uint32_t k = 0u; k < K; ++k) {
                const float wv = bf16_to_fp32(w[k]);
                for (uint32_t b = 0u; b < B; ++b) {
                    acc[b] += wv * x_ptrs[b][k];
                }
            }
            for (uint32_t b = 0u; b < B; ++b) {
                y_ptrs[b][r] = acc[b];
            }
        }
        return;
    }

    if (W.code_id == CODEC_MXFP4) {
        const uint32_t k_half = K / 2u;
        const uint32_t k_blk  = K / 32u;
        std::array<float, 64> acc_stack{};
        std::vector<float> acc_heap;
        float* acc = acc_stack.data();
        if (B > 64u) {
            acc_heap.assign(B, 0.0f);
            acc = acc_heap.data();
        }
        float w32[32]{};
        for (uint32_t r = 0u; r < N; ++r) {
            const uint8_t* w_row = base + static_cast<size_t>(r) * k_half;
            const uint8_t* s_row = base + static_cast<size_t>(N) * k_half + static_cast<size_t>(r) * k_blk;
            std::fill_n(acc, B, 0.0f);
            for (uint32_t blk = 0u; blk < k_blk; ++blk) {
                const float sc = ue8m0_to_scale(s_row[blk]);
                const uint8_t* wb = w_row + blk * 16u;
                for (uint32_t j = 0u; j < 16u; ++j) {
                    const uint8_t bv = wb[j];
                    w32[2u * j + 0u] = kMxfp4E2m1Lut[bv & 0x0Fu];
                    w32[2u * j + 1u] = kMxfp4E2m1Lut[(bv >> 4) & 0x0Fu];
                }
                const uint32_t k_off = blk * 32u;
                for (uint32_t b = 0u; b < B; ++b) {
                    const float* xb = x_ptrs[b] + k_off;
                    float blk_sum = 0.0f;
                    for (uint32_t j = 0u; j < 32u; ++j) {
                        blk_sum += w32[j] * xb[j];
                    }
                    acc[b] += sc * blk_sum;
                }
            }
            for (uint32_t b = 0u; b < B; ++b) {
                y_ptrs[b][r] = acc[b];
            }
        }
        return;
    }

    // Superblock codecs (256 weights per superblock)
    const uint32_t bs   = codec_bytes_per_256(W.code_id);
    const uint32_t n_sb = K / kSuperblockWeights;
    std::array<float, 64> acc_stack{};
    std::vector<float> acc_heap;
    float* acc = acc_stack.data();
    if (B > 64u) {
        acc_heap.assign(B, 0.0f);
        acc = acc_heap.data();
    }
    alignas(64) float w_buf[256]{};
    for (uint32_t r = 0u; r < N; ++r) {
        const uint8_t* row_ptr = base + static_cast<size_t>(r) * n_sb * bs;
        std::fill_n(acc, B, 0.0f);
        for (uint32_t sb = 0u; sb < n_sb; ++sb) {
            dequant_superblock_256(W.code_id, row_ptr + static_cast<size_t>(sb) * bs, w_buf, e8p);
            const uint32_t k_off = sb * 256u;
            for (uint32_t b = 0u; b < B; ++b) {
                const float* xs = x_ptrs[b] + k_off;
                for (uint32_t k = 0u; k < 256u; ++k) {
                    acc[b] += w_buf[k] * xs[k];
                }
            }
        }
        for (uint32_t b = 0u; b < B; ++b) {
            y_ptrs[b][r] = acc[b];
        }
    }
}

void quantized_matmul_batch_skip_zero_tiles(
    const QuantizedMatrix& W,
    const float* const*    x_ptrs,       // [B]
    float* const*          y_ptrs,       // [B]
    const uint8_t*         tile_nonzero, // [B, n_tiles]
    uint32_t               B,
    uint32_t               tile_sz,
    uint32_t               n_tiles,
    const uint8_t*         e8p_table,
    const CodecOps*        codec_ops
) noexcept {
    if (B == 0u || W.empty()) {
        return;
    }
    const uint32_t N = W.rows;
    const uint32_t K = W.cols;
    const uint8_t* base = W.data();
    const uint8_t* e8p = e8p_table ? e8p_table : builtin_fallback_e8p_table().data();

    if (codec_ops != nullptr && codec_ops->dot_row_fn != nullptr && W.code_id != CODEC_MXFP4) {
        quantized_matmul_batch_exact(W, x_ptrs, y_ptrs, B, e8p, codec_ops);
        return;
    }

    if (W.code_id == CODEC_F32 || W.code_id == CODEC_BF16) {
        for (uint32_t r = 0u; r < N; ++r) {
            for (uint32_t b = 0u; b < B; ++b) {
                const uint8_t* tnz = tile_nonzero + static_cast<size_t>(b) * n_tiles;
                const float* xb = x_ptrs[b];
                float acc = 0.0f;
                if (W.code_id == CODEC_F32) {
                    const float* w = reinterpret_cast<const float*>(base) + static_cast<size_t>(r) * K;
                    for (uint32_t t = 0u; t < n_tiles; ++t) {
                        if (!tnz[t]) continue;
                        const uint32_t k0 = t * tile_sz;
                        const uint32_t k1 = std::min(K, k0 + tile_sz);
                        for (uint32_t k = k0; k < k1; ++k) acc += w[k] * xb[k];
                    }
                } else {
                    const uint16_t* w = reinterpret_cast<const uint16_t*>(base) + static_cast<size_t>(r) * K;
                    for (uint32_t t = 0u; t < n_tiles; ++t) {
                        if (!tnz[t]) continue;
                        const uint32_t k0 = t * tile_sz;
                        const uint32_t k1 = std::min(K, k0 + tile_sz);
                        for (uint32_t k = k0; k < k1; ++k) acc += bf16_to_fp32(w[k]) * xb[k];
                    }
                }
                y_ptrs[b][r] = acc;
            }
        }
        return;
    }

    if (W.code_id == CODEC_MXFP4 && (tile_sz % 32u == 0u)) {
        const uint32_t k_half = K / 2u;
        const uint32_t k_blk  = K / 32u;
        std::array<float, 64> acc_stack{};
        std::vector<float> acc_heap;
        float* acc = acc_stack.data();
        if (B > 64u) {
            acc_heap.assign(B, 0.0f);
            acc = acc_heap.data();
        }
        float w32[32]{};
        for (uint32_t r = 0u; r < N; ++r) {
            const uint8_t* w_row = base + static_cast<size_t>(r) * k_half;
            const uint8_t* s_row = base + static_cast<size_t>(N) * k_half + static_cast<size_t>(r) * k_blk;
            std::fill_n(acc, B, 0.0f);
            for (uint32_t t = 0u; t < n_tiles; ++t) {
                bool any_b = false;
                for (uint32_t b = 0u; b < B; ++b) {
                    if (tile_nonzero[static_cast<size_t>(b) * n_tiles + t]) {
                        any_b = true;
                        break;
                    }
                }
                if (!any_b) continue;
                const uint32_t b0 = (t * tile_sz) / 32u;
                const uint32_t b1 = std::min(k_blk, ((t + 1u) * tile_sz) / 32u);
                for (uint32_t blk = b0; blk < b1; ++blk) {
                    const float sc = ue8m0_to_scale(s_row[blk]);
                    const uint8_t* wb = w_row + blk * 16u;
                    for (uint32_t j = 0u; j < 16u; ++j) {
                        const uint8_t bv = wb[j];
                        w32[2u * j + 0u] = kMxfp4E2m1Lut[bv & 0x0Fu];
                        w32[2u * j + 1u] = kMxfp4E2m1Lut[(bv >> 4) & 0x0Fu];
                    }
                    const uint32_t k_off = blk * 32u;
                    for (uint32_t b = 0u; b < B; ++b) {
                        if (!tile_nonzero[static_cast<size_t>(b) * n_tiles + t]) continue;
                        const float* xb = x_ptrs[b] + k_off;
                        float blk_sum = 0.0f;
                        for (uint32_t j = 0u; j < 32u; ++j) {
                            blk_sum += w32[j] * xb[j];
                        }
                        acc[b] += sc * blk_sum;
                    }
                }
            }
            for (uint32_t b = 0u; b < B; ++b) {
                y_ptrs[b][r] = acc[b];
            }
        }
        return;
    }

    if (K >= kSuperblockWeights && (K % kSuperblockWeights) == 0u &&
        (tile_sz == 128u || tile_sz == 64u || tile_sz == 256u)) {
        const uint32_t bs = codec_bytes_per_256(W.code_id);
        const uint32_t n_sb = K / kSuperblockWeights;
        const uint32_t tiles_per_sb = kSuperblockWeights / tile_sz;
        std::array<float, 64> acc_stack{};
        std::vector<float> acc_heap;
        float* acc = acc_stack.data();
        if (B > 64u) {
            acc_heap.assign(B, 0.0f);
            acc = acc_heap.data();
        }
        alignas(64) float w_buf[256]{};
        for (uint32_t r = 0u; r < N; ++r) {
            const uint8_t* row_ptr = base + static_cast<size_t>(r) * n_sb * bs;
            std::fill_n(acc, B, 0.0f);
            for (uint32_t sb = 0u; sb < n_sb; ++sb) {
                const uint32_t t0 = sb * tiles_per_sb;
                bool any_nz = false;
                for (uint32_t b = 0u; b < B && !any_nz; ++b) {
                    const uint8_t* tnz = tile_nonzero + static_cast<size_t>(b) * n_tiles;
                    for (uint32_t tt = 0u; tt < tiles_per_sb; ++tt) {
                        if (t0 + tt < n_tiles && tnz[t0 + tt]) {
                            any_nz = true;
                            break;
                        }
                    }
                }
                if (!any_nz) continue;

                dequant_superblock_256(W.code_id, row_ptr + static_cast<size_t>(sb) * bs, w_buf, e8p);
                for (uint32_t b = 0u; b < B; ++b) {
                    const uint8_t* tnz = tile_nonzero + static_cast<size_t>(b) * n_tiles;
                    const float* xs = x_ptrs[b] + sb * 256u;
                    for (uint32_t tt = 0u; tt < tiles_per_sb; ++tt) {
                        if (t0 + tt >= n_tiles || !tnz[t0 + tt]) continue;
                        const uint32_t k0 = tt * tile_sz;
                        const uint32_t k1 = k0 + tile_sz;
                        for (uint32_t k = k0; k < k1; ++k) {
                            acc[b] += w_buf[k] * xs[k];
                        }
                    }
                }
            }
            for (uint32_t b = 0u; b < B; ++b) {
                y_ptrs[b][r] = acc[b];
            }
        }
        return;
    }

    quantized_matmul_batch_exact(W, x_ptrs, y_ptrs, B, e8p, codec_ops);
}

// -----------------------------------------------------------------------------
// Wire Compression / Decompression Helpers (FP32 / BF16)
// -----------------------------------------------------------------------------
size_t precision_elem_bytes(TransportPrecision p) noexcept {
    return (p == TransportPrecision::Bf16) ? sizeof(uint16_t) : sizeof(float);
}

void compress_f32_to_wire(
    const float*       src,
    size_t             n_elems,
    TransportPrecision p,
    uint8_t*           dst
) noexcept {
    if (n_elems == 0u || src == nullptr || dst == nullptr) {
        return;
    }
    if (p == TransportPrecision::Fp32) {
        std::memcpy(dst, src, n_elems * sizeof(float));
        return;
    }
    uint16_t* dst16 = reinterpret_cast<uint16_t*>(dst);
    for (size_t i = 0u; i < n_elems; ++i) {
        dst16[i] = fp32_to_bf16(src[i]);
    }
}

void decompress_wire_to_f32(
    const uint8_t*     src,
    size_t             n_elems,
    TransportPrecision p,
    float*             dst
) noexcept {
    if (n_elems == 0u || src == nullptr || dst == nullptr) {
        return;
    }
    if (p == TransportPrecision::Fp32) {
        std::memcpy(dst, src, n_elems * sizeof(float));
        return;
    }
    const uint16_t* src16 = reinterpret_cast<const uint16_t*>(src);
    for (size_t i = 0u; i < n_elems; ++i) {
        dst[i] = bf16_to_fp32(src16[i]);
    }
}

void accum_wire_to_f32(
    const uint8_t*     src,
    size_t             n_elems,
    TransportPrecision p,
    float*             dst_accum
) noexcept {
    if (n_elems == 0u || src == nullptr || dst_accum == nullptr) {
        return;
    }
    if (p == TransportPrecision::Fp32) {
        const float* f = reinterpret_cast<const float*>(src);
        for (size_t i = 0u; i < n_elems; ++i) {
            dst_accum[i] += f[i];
        }
        return;
    }
    const uint16_t* src16 = reinterpret_cast<const uint16_t*>(src);
    for (size_t i = 0u; i < n_elems; ++i) {
        dst_accum[i] += bf16_to_fp32(src16[i]);
    }
}

} // namespace

// -----------------------------------------------------------------------------
// 1. `EpDisjointPlanner` & `EpClusterPlan`
