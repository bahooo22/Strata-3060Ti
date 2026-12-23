// pack: nemochonk_cpu_kernels_gemm.cuh - part 02 of the nemochonk_cpu_kernels split. quantized CPU gemm tile (gemm_sk_tile, cpu_gemm_quant_impl)
// -----------------------------------------------------------------------------
void gemm_sk_tile(
    const uint8_t*       weight_bytes,
    uint8_t              code_id,
    const BlockQ8_1_G64* const x_rows[kTileBatchM],
    const uint8_t*       half_sb_nz,
    uint32_t             m_tile,
    uint32_t             N_out,
    uint32_t             K_in,
    const uint8_t        e8p_tab[256][8],
    float*               y_out_base,
    uint32_t             y_stride
) noexcept {
    const uint32_t n_sb      = K_in / kSuperblockWeights;
    const uint32_t sb_bytes  = codec_bytes_per_256(code_id);
    const size_t   row_bytes = static_cast<size_t>(n_sb) * sb_bytes;

    float half = 0.0f;
    switch (code_id) {
        case CODEC_S2_K: half = 1.5f;  break;
        case CODEC_S3_K: half = 3.5f;  break;
        case CODEC_S4_K: half = 7.5f;  break;
        case CODEC_S5_K: half = 15.5f; break;
        case CODEC_S6_K: half = 31.5f; break;
        default:         half = 0.0f;  break;
    }

#if defined(STRATA_NC_AVX512)
    const __m512i zero512 = _mm512_setzero_si512();
#if defined(__AVX512VNNI__)
    const __m512i bias80  = _mm512_set1_epi8(static_cast<char>(0x80));
    const __m512i bias4   = _mm512_set1_epi8(4);
#else
    const __m512i ones16  = _mm512_set1_epi16(1);
#endif
#elif defined(STRATA_NC_AVX2)
#if defined(__AVXVNNI__)
    const __m256i bias80  = _mm256_set1_epi8(static_cast<char>(0x80));
    const __m256i bias4   = _mm256_set1_epi8(4);
#else
    const __m256i ones16  = _mm256_set1_epi16(1);
#endif
#endif

    for (uint32_t r = 0; r < N_out; ++r) {
        const uint8_t* row_ptr = weight_bytes + static_cast<size_t>(r) * row_bytes;
        float acc[kTileBatchM]{};

        for (uint32_t sb = 0; sb < n_sb; ++sb) {
            if (half_sb_nz && half_sb_nz[2u * sb + 0u] == 0u && half_sb_nz[2u * sb + 1u] == 0u) {
                continue;
            }
            const uint8_t* bp = row_ptr + static_cast<size_t>(sb) * sb_bytes;
            uint16_t d_bits = 0;
            std::memcpy(&d_bits, bp, sizeof(uint16_t));
            const float    d_eff = fp16_to_fp32(d_bits);
            const uint8_t* pl    = bp + 6u;

            for (int g = 0; g < 4; ++g) {
                if (half_sb_nz && half_sb_nz[2u * sb + static_cast<uint32_t>(g >> 1)] == 0u) {
                    continue;
                }
                const float    eff = d_eff * (static_cast<float>(bp[2 + g]) / 255.0f);
                const uint32_t xb_idx = sb * 4u + static_cast<uint32_t>(g);

                if (code_id == CODEC_S8_K) {
                    const int8_t* wg = reinterpret_cast<const int8_t*>(pl + g * 64);
#if defined(STRATA_NC_AVX512)
                    const __m512i w = _mm512_loadu_si512(wg);
#if defined(__AVX512VNNI__)
                    const __m512i wu = _mm512_xor_si512(w, bias80);
                    for (uint32_t t = 0; t < m_tile; ++t) {
                        const BlockQ8_1_G64& xb = x_rows[t][xb_idx];
                        if (xb.d == 0.0f) continue;
                        const __m512i vx = _mm512_loadu_si512(xb.qs);
                        const __m512i dp = _mm512_dpbusd_epi32(zero512, wu, vx);
                        const int32_t isum = _mm512_reduce_add_epi32(dp) - 128 * static_cast<int32_t>(xb.sum_q);
                        acc[t] += (eff * xb.d) * static_cast<float>(isum);
                    }
#else
                    const __m512i   aw  = _mm512_abs_epi8(w);
                    const __mmask64 neg = _mm512_cmplt_epi8_mask(w, zero512);
                    for (uint32_t t = 0; t < m_tile; ++t) {
                        const BlockQ8_1_G64& xb = x_rows[t][xb_idx];
                        if (xb.d == 0.0f) continue;
                        const __m512i vx   = _mm512_loadu_si512(xb.qs);
                        const __m512i sx   = _mm512_mask_sub_epi8(vx, neg, zero512, vx);
                        const __m512i prod = _mm512_maddubs_epi16(aw, sx);
                        const int32_t isum = _mm512_reduce_add_epi32(_mm512_madd_epi16(prod, ones16));
                        acc[t] += (eff * xb.d) * static_cast<float>(isum);
                    }
#endif
#elif defined(STRATA_NC_AVX2)
                    const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wg + 0));
                    const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wg + 32));
#if defined(__AVXVNNI__)
                    const __m256i wu0 = _mm256_xor_si256(w0, bias80);
                    const __m256i wu1 = _mm256_xor_si256(w1, bias80);
                    for (uint32_t t = 0; t < m_tile; ++t) {
                        const BlockQ8_1_G64& xb = x_rows[t][xb_idx];
                        if (xb.d == 0.0f) continue;
                        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + 0));
                        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + 32));
                        __m256i dp = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu0, x0);
                        dp         = _mm256_dpbusd_epi32(dp, wu1, x1);
                        const int32_t isum = hsum256_epi32(dp) - 128 * static_cast<int32_t>(xb.sum_q);
                        acc[t] += (eff * xb.d) * static_cast<float>(isum);
                    }
#else
                    const __m256i aw0 = _mm256_abs_epi8(w0);
                    const __m256i aw1 = _mm256_abs_epi8(w1);
                    for (uint32_t t = 0; t < m_tile; ++t) {
                        const BlockQ8_1_G64& xb = x_rows[t][xb_idx];
                        if (xb.d == 0.0f) continue;
                        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + 0));
                        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + 32));
                        const __m256i p0 = _mm256_maddubs_epi16(aw0, _mm256_sign_epi8(x0, w0));
                        const __m256i p1 = _mm256_maddubs_epi16(aw1, _mm256_sign_epi8(x1, w1));
                        const __m256i s  = _mm256_add_epi32(_mm256_madd_epi16(p0, ones16), _mm256_madd_epi16(p1, ones16));
                        const int32_t isum = hsum256_epi32(s);
                        acc[t] += (eff * xb.d) * static_cast<float>(isum);
                    }
#endif
#elif defined(STRATA_NC_NEON) && defined(__aarch64__)
                    const int8x16_t w0 = vld1q_s8(wg + 0);
                    const int8x16_t w1 = vld1q_s8(wg + 16);
                    const int8x16_t w2 = vld1q_s8(wg + 32);
                    const int8x16_t w3 = vld1q_s8(wg + 48);
                    for (uint32_t t = 0; t < m_tile; ++t) {
                        const BlockQ8_1_G64& xb = x_rows[t][xb_idx];
                        if (xb.d == 0.0f) continue;
                        const int8x16_t x0 = vld1q_s8(xb.qs + 0);
                        const int8x16_t x1 = vld1q_s8(xb.qs + 16);
                        const int8x16_t x2 = vld1q_s8(xb.qs + 32);
                        const int8x16_t x3 = vld1q_s8(xb.qs + 48);
#if defined(__ARM_FEATURE_DOTPROD)
                        int32x4_t s0 = vdotq_s32(vdupq_n_s32(0), w0, x0);
                        int32x4_t s1 = vdotq_s32(vdupq_n_s32(0), w1, x1);
                        s0 = vdotq_s32(s0, w2, x2);
                        s1 = vdotq_s32(s1, w3, x3);
                        const int32_t isum = vaddvq_s32(vaddq_s32(s0, s1));
#else
                        int16x8_t p0 = vmull_s8(vget_low_s8(w0), vget_low_s8(x0));
                        p0 = vmlal_s8(p0, vget_high_s8(w0), vget_high_s8(x0));
                        int16x8_t p1 = vmull_s8(vget_low_s8(w1), vget_low_s8(x1));
                        p1 = vmlal_s8(p1, vget_high_s8(w1), vget_high_s8(x1));
                        int16x8_t p2 = vmull_s8(vget_low_s8(w2), vget_low_s8(x2));
                        p2 = vmlal_s8(p2, vget_high_s8(w2), vget_high_s8(x2));
                        int16x8_t p3 = vmull_s8(vget_low_s8(w3), vget_low_s8(x3));
                        p3 = vmlal_s8(p3, vget_high_s8(w3), vget_high_s8(x3));
                        const int32x4_t s = vaddq_s32(
                            vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)),
                            vaddq_s32(vpaddlq_s16(p2), vpaddlq_s16(p3)));
                        const int32_t isum = vaddvq_s32(s);
#endif
                        acc[t] += (eff * xb.d) * static_cast<float>(isum);
                    }
#else
                    for (uint32_t t = 0; t < m_tile; ++t) {
                        const BlockQ8_1_G64& xb = x_rows[t][xb_idx];
                        if (xb.d == 0.0f) continue;
                        int32_t isum = 0;
                        for (int i = 0; i < 64; ++i) {
                            isum += static_cast<int32_t>(wg[i]) * static_cast<int32_t>(xb.qs[i]);
                        }
                        acc[t] += (eff * xb.d) * static_cast<float>(isum);
                    }
#endif
                } else if (code_id == CODEC_S2_E8P) {
                    alignas(64) int8_t w_s8[64];
                    unpack_e8p_subgroup_s8(pl, g, e8p_tab, w_s8);
#if defined(STRATA_NC_AVX512)
                    const __m512i w = _mm512_loadu_si512(w_s8);
#if defined(__AVX512VNNI__)
                    const __m512i wu = _mm512_add_epi8(w, bias4);
                    for (uint32_t t = 0; t < m_tile; ++t) {
                        const BlockQ8_1_G64& xb = x_rows[t][xb_idx];
                        if (xb.d == 0.0f) continue;
                        const __m512i vx = _mm512_loadu_si512(xb.qs);
                        const __m512i dp = _mm512_dpbusd_epi32(zero512, wu, vx);
                        const int32_t isum = _mm512_reduce_add_epi32(dp) - 4 * static_cast<int32_t>(xb.sum_q);
                        acc[t] += (eff * xb.d) * static_cast<float>(isum);
                    }
#else
                    const __m512i   aw  = _mm512_abs_epi8(w);
                    const __mmask64 neg = _mm512_cmplt_epi8_mask(w, zero512);
                    for (uint32_t t = 0; t < m_tile; ++t) {
                        const BlockQ8_1_G64& xb = x_rows[t][xb_idx];
                        if (xb.d == 0.0f) continue;
                        const __m512i vx   = _mm512_loadu_si512(xb.qs);
                        const __m512i sx   = _mm512_mask_sub_epi8(vx, neg, zero512, vx);
                        const __m512i prod = _mm512_maddubs_epi16(aw, sx);
                        const int32_t isum = _mm512_reduce_add_epi32(_mm512_madd_epi16(prod, ones16));
                        acc[t] += (eff * xb.d) * static_cast<float>(isum);
                    }
#endif
#elif defined(STRATA_NC_AVX2)
                    const __m256i w0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_s8 + 0));
                    const __m256i w1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w_s8 + 32));
#if defined(__AVXVNNI__)
                    const __m256i wu0 = _mm256_add_epi8(w0, bias4);
                    const __m256i wu1 = _mm256_add_epi8(w1, bias4);
                    for (uint32_t t = 0; t < m_tile; ++t) {
                        const BlockQ8_1_G64& xb = x_rows[t][xb_idx];
                        if (xb.d == 0.0f) continue;
                        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + 0));
                        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + 32));
                        __m256i dp = _mm256_dpbusd_epi32(_mm256_setzero_si256(), wu0, x0);
                        dp         = _mm256_dpbusd_epi32(dp, wu1, x1);
                        const int32_t isum = hsum256_epi32(dp) - 4 * static_cast<int32_t>(xb.sum_q);
                        acc[t] += (eff * xb.d) * static_cast<float>(isum);
                    }
#else
                    const __m256i aw0 = _mm256_abs_epi8(w0);
                    const __m256i aw1 = _mm256_abs_epi8(w1);
                    for (uint32_t t = 0; t < m_tile; ++t) {
                        const BlockQ8_1_G64& xb = x_rows[t][xb_idx];
                        if (xb.d == 0.0f) continue;
                        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + 0));
                        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + 32));
                        const __m256i p0 = _mm256_maddubs_epi16(aw0, _mm256_sign_epi8(x0, w0));
                        const __m256i p1 = _mm256_maddubs_epi16(aw1, _mm256_sign_epi8(x1, w1));
                        const __m256i s  = _mm256_add_epi32(_mm256_madd_epi16(p0, ones16), _mm256_madd_epi16(p1, ones16));
                        const int32_t isum = hsum256_epi32(s);
                        acc[t] += (eff * xb.d) * static_cast<float>(isum);
                    }
#endif
#elif defined(STRATA_NC_NEON) && defined(__aarch64__)
                    const int8x16_t w0 = vld1q_s8(w_s8 + 0);
                    const int8x16_t w1 = vld1q_s8(w_s8 + 16);
                    const int8x16_t w2 = vld1q_s8(w_s8 + 32);
                    const int8x16_t w3 = vld1q_s8(w_s8 + 48);
                    for (uint32_t t = 0; t < m_tile; ++t) {
                        const BlockQ8_1_G64& xb = x_rows[t][xb_idx];
                        if (xb.d == 0.0f) continue;
                        const int8x16_t x0 = vld1q_s8(xb.qs + 0);
                        const int8x16_t x1 = vld1q_s8(xb.qs + 16);
                        const int8x16_t x2 = vld1q_s8(xb.qs + 32);
                        const int8x16_t x3 = vld1q_s8(xb.qs + 48);
#if defined(__ARM_FEATURE_DOTPROD)
                        int32x4_t s0 = vdotq_s32(vdupq_n_s32(0), w0, x0);
                        int32x4_t s1 = vdotq_s32(vdupq_n_s32(0), w1, x1);
                        s0 = vdotq_s32(s0, w2, x2);
                        s1 = vdotq_s32(s1, w3, x3);
                        const int32_t isum = vaddvq_s32(vaddq_s32(s0, s1));
#else
                        int16x8_t p0 = vmull_s8(vget_low_s8(w0), vget_low_s8(x0));
                        p0 = vmlal_s8(p0, vget_high_s8(w0), vget_high_s8(x0));
                        int16x8_t p1 = vmull_s8(vget_low_s8(w1), vget_low_s8(x1));
                        p1 = vmlal_s8(p1, vget_high_s8(w1), vget_high_s8(x1));
                        int16x8_t p2 = vmull_s8(vget_low_s8(w2), vget_low_s8(x2));
                        p2 = vmlal_s8(p2, vget_high_s8(w2), vget_high_s8(x2));
                        int16x8_t p3 = vmull_s8(vget_low_s8(w3), vget_low_s8(x3));
                        p3 = vmlal_s8(p3, vget_high_s8(w3), vget_high_s8(x3));
                        const int32x4_t s = vaddq_s32(
                            vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)),
                            vaddq_s32(vpaddlq_s16(p2), vpaddlq_s16(p3)));
                        const int32_t isum = vaddvq_s32(s);
#endif
                        acc[t] += (eff * xb.d) * static_cast<float>(isum);
                    }
#else
                    for (uint32_t t = 0; t < m_tile; ++t) {
                        const BlockQ8_1_G64& xb = x_rows[t][xb_idx];
                        if (xb.d == 0.0f) continue;
                        int32_t isum = 0;
                        for (int i = 0; i < 64; ++i) {
                            isum += static_cast<int32_t>(w_s8[i]) * static_cast<int32_t>(xb.qs[i]);
                        }
                        acc[t] += (eff * xb.d) * static_cast<float>(isum);
                    }
#endif
                } else {
                    // Unsigned centered superblock codecs: CODEC_S2_K .. CODEC_S6_K
#if defined(STRATA_NC_AVX512)
                    __m512i qv{};
                    if (code_id == CODEC_S2_K || code_id == CODEC_S3_K) {
                        const __m128i b16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pl + g * 16));
                        const __m512i w32 = _mm512_cvtepu8_epi32(b16);
                        const __m512i m3  = _mm512_set1_epi32(0x03);
                        const __m512i q0  = _mm512_and_si512(w32, m3);
                        const __m512i q1  = _mm512_and_si512(_mm512_srli_epi32(w32, 2), m3);
                        const __m512i q2  = _mm512_and_si512(_mm512_srli_epi32(w32, 4), m3);
                        const __m512i q3  = _mm512_srli_epi32(w32, 6);
                        qv = _mm512_or_si512(
                            _mm512_or_si512(q0, _mm512_slli_epi32(q1, 8)),
                            _mm512_or_si512(_mm512_slli_epi32(q2, 16), _mm512_slli_epi32(q3, 24)));
                        if (code_id == CODEC_S3_K) {
                            uint64_t mask64 = 0;
                            std::memcpy(&mask64, pl + 64 + g * 8, sizeof(uint64_t));
                            qv = _mm512_or_si512(
                                qv, _mm512_maskz_mov_epi8(static_cast<__mmask64>(mask64), _mm512_set1_epi8(4)));
                        }
                    } else {
                        const __m256i b32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pl + g * 32));
                        const __m512i w16 = _mm512_cvtepu8_epi16(b32);
                        const __m512i q0  = _mm512_and_si512(w16, _mm512_set1_epi16(0x000F));
                        const __m512i q1  = _mm512_slli_epi16(_mm512_srli_epi16(w16, 4), 8);
                        qv = _mm512_or_si512(q0, q1);
                        if (code_id == CODEC_S5_K) {
                            uint64_t mask64 = 0;
                            std::memcpy(&mask64, pl + 128 + g * 8, sizeof(uint64_t));
                            qv = _mm512_or_si512(
                                qv, _mm512_maskz_mov_epi8(static_cast<__mmask64>(mask64), _mm512_set1_epi8(16)));
                        } else if (code_id == CODEC_S6_K) {
                            const __m128i b16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(pl + 128 + g * 16));
                            const __m512i w32 = _mm512_cvtepu8_epi32(b16);
                            const __m512i m3  = _mm512_set1_epi32(0x03);
                            const __m512i h0  = _mm512_and_si512(w32, m3);
                            const __m512i h1  = _mm512_and_si512(_mm512_srli_epi32(w32, 2), m3);
                            const __m512i h2  = _mm512_and_si512(_mm512_srli_epi32(w32, 4), m3);
                            const __m512i h3  = _mm512_srli_epi32(w32, 6);
                            const __m512i hi  = _mm512_or_si512(
                                _mm512_or_si512(h0, _mm512_slli_epi32(h1, 8)),
                                _mm512_or_si512(_mm512_slli_epi32(h2, 16), _mm512_slli_epi32(h3, 24)));
                            qv = _mm512_or_si512(qv, _mm512_slli_epi16(hi, 4));
                        }
                    }
                    for (uint32_t t = 0; t < m_tile; ++t) {
                        const BlockQ8_1_G64& xb = x_rows[t][xb_idx];
                        if (xb.d == 0.0f) continue;
                        const __m512i vx = _mm512_loadu_si512(xb.qs);
#if defined(__AVX512VNNI__)
                        const int32_t isum = _mm512_reduce_add_epi32(_mm512_dpbusd_epi32(zero512, qv, vx));
#else
                        const __m512i prod = _mm512_maddubs_epi16(qv, vx);
                        const int32_t isum = _mm512_reduce_add_epi32(_mm512_madd_epi16(prod, ones16));
#endif
                        acc[t] += (eff * xb.d) * (static_cast<float>(isum) - half * xb.sum_q);
                    }
#elif defined(STRATA_NC_AVX2)
                    __m256i q0{}, q1{};
                    if (code_id == CODEC_S2_K) {
                        avx2_unpack_2bit_16(pl + g * 16, q0, q1);
                    } else if (code_id == CODEC_S3_K) {
                        __m256i f0{}, f1{};
                        avx2_unpack_2bit_16(pl + g * 16, q0, q1);
                        avx2_unpack_flag_bytes_8(pl + 64 + g * 8, 4, f0, f1);
                        q0 = _mm256_or_si256(q0, f0);
                        q1 = _mm256_or_si256(q1, f1);
                    } else if (code_id == CODEC_S4_K) {
                        avx2_unpack_nibbles_32(pl + g * 32, q0, q1);
                    } else if (code_id == CODEC_S5_K) {
                        __m256i f0{}, f1{};
                        avx2_unpack_nibbles_32(pl + g * 32, q0, q1);
                        avx2_unpack_flag_bytes_8(pl + 128 + g * 8, 16, f0, f1);
                        q0 = _mm256_or_si256(q0, f0);
                        q1 = _mm256_or_si256(q1, f1);
                    } else {
                        __m256i h0{}, h1{};
                        avx2_unpack_nibbles_32(pl + g * 32, q0, q1);
                        avx2_unpack_2bit_16(pl + 128 + g * 16, h0, h1);
                        q0 = _mm256_or_si256(q0, _mm256_slli_epi16(h0, 4));
                        q1 = _mm256_or_si256(q1, _mm256_slli_epi16(h1, 4));
                    }
                    for (uint32_t t = 0; t < m_tile; ++t) {
                        const BlockQ8_1_G64& xb = x_rows[t][xb_idx];
                        if (xb.d == 0.0f) continue;
                        const __m256i x0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + 0));
                        const __m256i x1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(xb.qs + 32));
#if defined(__AVXVNNI__)
                        __m256i dp = _mm256_dpbusd_epi32(_mm256_setzero_si256(), q0, x0);
                        dp         = _mm256_dpbusd_epi32(dp, q1, x1);
                        const int32_t isum = hsum256_epi32(dp);
#else
                        const __m256i p0 = _mm256_maddubs_epi16(q0, x0);
                        const __m256i p1 = _mm256_maddubs_epi16(q1, x1);
                        const __m256i s  = _mm256_add_epi32(_mm256_madd_epi16(p0, ones16), _mm256_madd_epi16(p1, ones16));
                        const int32_t isum = hsum256_epi32(s);
#endif
                        acc[t] += (eff * xb.d) * (static_cast<float>(isum) - half * xb.sum_q);
                    }
#elif defined(STRATA_NC_NEON) && defined(__aarch64__)
                    alignas(16) uint8_t q_u8[64];
                    unpack_sk_subgroup_u8(code_id, pl, g, q_u8);
                    // Values in q_u8 are <= 63 <= 127, so signed int8 interpretation is exact.
                    const int8x16_t w0 = vreinterpretq_s8_u8(vld1q_u8(q_u8 + 0));
                    const int8x16_t w1 = vreinterpretq_s8_u8(vld1q_u8(q_u8 + 16));
                    const int8x16_t w2 = vreinterpretq_s8_u8(vld1q_u8(q_u8 + 32));
                    const int8x16_t w3 = vreinterpretq_s8_u8(vld1q_u8(q_u8 + 48));
                    for (uint32_t t = 0; t < m_tile; ++t) {
                        const BlockQ8_1_G64& xb = x_rows[t][xb_idx];
                        if (xb.d == 0.0f) continue;
                        const int8x16_t x0 = vld1q_s8(xb.qs + 0);
                        const int8x16_t x1 = vld1q_s8(xb.qs + 16);
                        const int8x16_t x2 = vld1q_s8(xb.qs + 32);
                        const int8x16_t x3 = vld1q_s8(xb.qs + 48);
#if defined(__ARM_FEATURE_DOTPROD)
                        int32x4_t s0 = vdotq_s32(vdupq_n_s32(0), w0, x0);
                        int32x4_t s1 = vdotq_s32(vdupq_n_s32(0), w1, x1);
                        s0 = vdotq_s32(s0, w2, x2);
                        s1 = vdotq_s32(s1, w3, x3);
                        const int32_t isum = vaddvq_s32(vaddq_s32(s0, s1));
#else
                        int16x8_t p0 = vmull_s8(vget_low_s8(w0), vget_low_s8(x0));
                        p0 = vmlal_s8(p0, vget_high_s8(w0), vget_high_s8(x0));
                        int16x8_t p1 = vmull_s8(vget_low_s8(w1), vget_low_s8(x1));
                        p1 = vmlal_s8(p1, vget_high_s8(w1), vget_high_s8(x1));
                        int16x8_t p2 = vmull_s8(vget_low_s8(w2), vget_low_s8(x2));
                        p2 = vmlal_s8(p2, vget_high_s8(w2), vget_high_s8(x2));
                        int16x8_t p3 = vmull_s8(vget_low_s8(w3), vget_low_s8(x3));
                        p3 = vmlal_s8(p3, vget_high_s8(w3), vget_high_s8(x3));
                        const int32x4_t s = vaddq_s32(
                            vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)),
                            vaddq_s32(vpaddlq_s16(p2), vpaddlq_s16(p3)));
                        const int32_t isum = vaddvq_s32(s);
#endif
                        acc[t] += (eff * xb.d) * (static_cast<float>(isum) - half * xb.sum_q);
                    }
#else
                    uint8_t q_u8[64];
                    unpack_sk_subgroup_u8(code_id, pl, g, q_u8);
                    for (uint32_t t = 0; t < m_tile; ++t) {
                        const BlockQ8_1_G64& xb = x_rows[t][xb_idx];
                        if (xb.d == 0.0f) continue;
                        int32_t isum = 0;
                        for (int i = 0; i < 64; ++i) {
                            isum += static_cast<int32_t>(q_u8[i]) * static_cast<int32_t>(xb.qs[i]);
                        }
                        acc[t] += (eff * xb.d) * (static_cast<float>(isum) - half * xb.sum_q);
                    }
#endif
                }
            }
        }

        for (uint32_t t = 0; t < m_tile; ++t) {
            y_out_base[static_cast<size_t>(t) * y_stride + r] = acc[t];
        }
    }
}

bool cpu_gemm_quant_impl(
    const uint8_t* weight_bytes,
    uint8_t        code_id,
    const float*   x_in,
    float*         y_out,
    uint32_t       M,
    uint32_t       N_out,
    uint32_t       K_in,
    const uint8_t  e8p_tab[256][8],
    bool           skip_zero_128_tiles
) noexcept {
    if (!weight_bytes || !x_in || !y_out) {
        return false;
    }
    if (M == 0u || N_out == 0u || K_in == 0u) {
        return true;
    }

    const uint8_t (*tab)[8] = e8p_tab ? e8p_tab : default_e8p_table();

    if (code_id == CODEC_F32 || code_id == CODEC_BF16) {
        const size_t n_tiles128 = K_in / 128u;
        std::vector<uint8_t> tile_nz;
        if (skip_zero_128_tiles && (K_in % 128u) == 0u) {
            tile_nz.resize(n_tiles128);
        }
        for (uint32_t t0 = 0; t0 < M; t0 += kTileBatchM) {
            const uint32_t m_tile = std::min(kTileBatchM, M - t0);
            if (!tile_nz.empty()) {
                for (size_t kt = 0; kt < n_tiles128; ++kt) {
                    uint8_t nz = 0u;
                    for (uint32_t t = 0; t < m_tile && !nz; ++t) {
                        const float* xp = x_in + static_cast<size_t>(t0 + t) * K_in + kt * 128u;
                        for (size_t j = 0; j < 128u; ++j) {
                            if (xp[j] != 0.0f) {
                                nz = 1u;
                                break;
                            }
                        }
                    }
                    tile_nz[kt] = nz;
                }
            }
            for (uint32_t r = 0; r < N_out; ++r) {
                float acc[kTileBatchM]{};
                if (code_id == CODEC_F32) {
                    const float* w_row = reinterpret_cast<const float*>(weight_bytes) + static_cast<size_t>(r) * K_in;
                    for (uint32_t k = 0; k < K_in; ++k) {
                        if (!tile_nz.empty() && tile_nz[k >> 7] == 0u) {
                            k += 127u;
                            continue;
                        }
                        const float wv = w_row[k];
                        for (uint32_t t = 0; t < m_tile; ++t) {
                            acc[t] += wv * x_in[static_cast<size_t>(t0 + t) * K_in + k];
                        }
                    }
                } else {
                    const uint8_t* w_row = weight_bytes + static_cast<size_t>(r) * K_in * 2u;
                    for (uint32_t k = 0; k < K_in; ++k) {
                        if (!tile_nz.empty() && tile_nz[k >> 7] == 0u) {
                            k += 127u;
                            continue;
                        }
                        uint16_t b16 = 0;
                        std::memcpy(&b16, w_row + static_cast<size_t>(k) * 2u, sizeof(uint16_t));
                        const float wv = bf16_to_fp32(b16);
                        for (uint32_t t = 0; t < m_tile; ++t) {
                            acc[t] += wv * x_in[static_cast<size_t>(t0 + t) * K_in + k];
                        }
                    }
                }
                for (uint32_t t = 0; t < m_tile; ++t) {
                    y_out[static_cast<size_t>(t0 + t) * N_out + r] = acc[t];
                }
            }
        }
        return true;
    }

    if (code_id == CODEC_MXFP4) {
        if ((K_in % kMxfp4BlockWeights) != 0u) {
            return false;
        }
        const uint32_t n_blk        = K_in / kMxfp4BlockWeights;
        const size_t   plane0_bytes = static_cast<size_t>(N_out) * (K_in / 2u);
        const uint8_t* weight_plane = weight_bytes;
        const uint8_t* scale_plane  = weight_bytes + plane0_bytes;

        std::vector<BlockQ8_1_G32> q_buf(static_cast<size_t>(kTileBatchM) * n_blk);
        std::vector<uint8_t> tile128_nz;
        if (skip_zero_128_tiles && (K_in % 128u) == 0u) {
            tile128_nz.resize(K_in / 128u);
        }

        for (uint32_t t0 = 0; t0 < M; t0 += kTileBatchM) {
            const uint32_t m_tile = std::min(kTileBatchM, M - t0);
            const BlockQ8_1_G32* x_rows[kTileBatchM]{};
            for (uint32_t t = 0; t < m_tile; ++t) {
                BlockQ8_1_G32* dst_q = q_buf.data() + static_cast<size_t>(t) * n_blk;
                quantize_row_q8_1_g32(x_in + static_cast<size_t>(t0 + t) * K_in, dst_q, K_in);
                x_rows[t] = dst_q;
            }
            if (!tile128_nz.empty()) {
                for (size_t kt = 0; kt < tile128_nz.size(); ++kt) {
                    uint8_t nz = 0u;
                    for (uint32_t t = 0; t < m_tile && !nz; ++t) {
                        for (size_t b = 0; b < 4u; ++b) {
                            if (x_rows[t][kt * 4u + b].d > 0.0f) {
                                nz = 1u;
                                break;
                            }
                        }
                    }
                    tile128_nz[kt] = nz;
                }
            }
            gemm_mxfp4_tile(
                weight_plane,
                scale_plane,
                x_rows,
                tile128_nz.empty() ? nullptr : tile128_nz.data(),
                m_tile,
                N_out,
                K_in,
                y_out + static_cast<size_t>(t0) * N_out,
                N_out);
        }
        return true;
    }

    switch (code_id) {
        case CODEC_S2_E8P:
        case CODEC_S2_K:
        case CODEC_S3_K:
        case CODEC_S4_K:
        case CODEC_S5_K:
        case CODEC_S6_K:
        case CODEC_S8_K:
            break;
        default:
            return false;
    }

    if ((K_in % kSuperblockWeights) != 0u) {
        return false;
    }
    const uint32_t n_blk64 = K_in / kSubgroupWeights;
    const uint32_t n_sb    = K_in / kSuperblockWeights;
    std::vector<BlockQ8_1_G64> q_buf(static_cast<size_t>(kTileBatchM) * n_blk64);
    std::vector<uint8_t> half_sb_nz;
    if (skip_zero_128_tiles) {
        half_sb_nz.resize(static_cast<size_t>(n_sb) * 2u);
    }

    for (uint32_t t0 = 0; t0 < M; t0 += kTileBatchM) {
        const uint32_t m_tile = std::min(kTileBatchM, M - t0);
        const BlockQ8_1_G64* x_rows[kTileBatchM]{};
        for (uint32_t t = 0; t < m_tile; ++t) {
            BlockQ8_1_G64* dst_q = q_buf.data() + static_cast<size_t>(t) * n_blk64;
            quantize_row_q8_1_g64(x_in + static_cast<size_t>(t0 + t) * K_in, dst_q, K_in);
            x_rows[t] = dst_q;
        }
