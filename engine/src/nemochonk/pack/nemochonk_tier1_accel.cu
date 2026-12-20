// pack: nemochonk_tier1_accel.cu
#include "nemochonk_tier1_accel_part01.cuh"
#include "nemochonk_tier1_accel_part02.cuh"
#include "nemochonk_tier1_accel_part03.cuh"
#include "nemochonk_tier1_accel_part04.cuh"
// -----------------------------------------------------------------------------
bool BlackwellMxfp4BlockScaleGemm::arch_supports_mxf4_block_scale(TargetArchFamily arch) noexcept {
    return arch == TargetArchFamily::CudaBlackwellSm100_120 ||
           arch == TargetArchFamily::CudaDgxSparkSm121 ||
           arch == TargetArchFamily::HipCdna4Gfx950 ||
           arch == TargetArchFamily::HostSimGpu;
}

bool BlackwellMxfp4BlockScaleGemm::arch_supports_tma_pingpong(TargetArchFamily arch) noexcept {
    return arch == TargetArchFamily::CudaHopperSm90a ||
           arch == TargetArchFamily::CudaBlackwellSm100_120 ||
           arch == TargetArchFamily::CudaDgxSparkSm121;
}

void BlackwellMxfp4BlockScaleGemm::quantize_activations_mxfp8_ue8m0(
    const float* A_f32,
    uint32_t     M,
    uint32_t     K,
    uint8_t*     out_e4m3,
    uint8_t*     out_ue8m0
) noexcept {
    if (!A_f32 || !out_e4m3 || !out_ue8m0 || (K % kMxfp4BlockWeights) != 0u) return;
    const uint32_t k_blk = K / kMxfp4BlockWeights;

    for (uint32_t m = 0u; m < M; ++m) {
        const float* a_row = A_f32    + static_cast<size_t>(m) * K;
        uint8_t*     q_row = out_e4m3 + static_cast<size_t>(m) * K;
        uint8_t*     s_row = out_ue8m0 + static_cast<size_t>(m) * k_blk;

        for (uint32_t b = 0u; b < k_blk; ++b) {
            const float* xb = a_row + b * 32u;
            uint8_t*     qb = q_row + b * 32u;

            float amax = 0.0f;
            for (uint32_t i = 0u; i < 32u; ++i) {
                amax = std::max(amax, std::fabs(xb[i]));
            }
            if (amax == 0.0f) {
                s_row[b] = 0u;
                std::memset(qb, 0, 32u);
                continue;
            }
            // Choose UE8M0 scale so `amax / scale` lands in `(128, 256]`, preserving full normal E4M3 mantissa bits
            int e_a = static_cast<int>(std::ceil(std::log2(std::max(amax, 1e-30f) / 256.0f)) + 127.0f);
            e_a = std::clamp(e_a, 0, 254);
            const float sc     = std::ldexp(1.0f, e_a - 127);
            const float inv_sc = 1.0f / std::max(sc, 1e-38f);
            s_row[b] = static_cast<uint8_t>(e_a);
            for (uint32_t i = 0u; i < 32u; ++i) {
                qb[i] = fp32_to_fp8_e4m3(xb[i] * inv_sc);
            }
        }
    }
}

BlackwellGemmTelemetry BlackwellMxfp4BlockScaleGemm::gemm(
    gpu::Stream&                stream,
    const uint8_t*              w_mxfp4_planar,
    const float*                A_f32,
    float*                      C_f32,
    uint32_t                    M,
    uint32_t                    N,
    uint32_t                    K,
    const BlackwellGemmOptions& opts
) {
    BlackwellGemmTelemetry telem{};
    telem.M           = M;
    telem.N           = N;
    telem.K           = K;
    telem.k_blocks_32 = K / kMxfp4BlockWeights;

    if (!w_mxfp4_planar || !A_f32 || !C_f32 || M == 0u || N == 0u || (K % kMxfp4BlockWeights) != 0u) {
        return telem;
    }

    const bool use_blackwell =
        (M >= opts.m_blackwell_threshold) &&
        ((K % 64u) == 0u) &&
        arch_supports_mxf4_block_scale(opts.target_arch);
    const bool use_hopper_tma =
        !use_blackwell &&
        opts.enable_hopper_tma_pingpong &&
        (opts.target_arch == TargetArchFamily::CudaHopperSm90a);

    if (use_blackwell) {
        telem.path              = GemmExecPath::BlackwellMxfp4BlockScale;
        telem.used_tma_pingpong = opts.enable_hopper_tma_pingpong;
    } else if (use_hopper_tma) {
        telem.path              = GemmExecPath::HopperTmaPingPongInt8;
        telem.used_tma_pingpong = true;
    } else {
        telem.path              = GemmExecPath::Int8Isomorphism2xE2m1;
        telem.used_tma_pingpong = false;
    }

#if (defined(__CUDACC__) || defined(__HIPCC__)) && !defined(NEMOCHONK_SIM_GPU)
    const auto native_st = stream.native_handle();
#endif
    stream.enqueue([=]() {
        const uint32_t k_half  = K / 2u;
        const uint32_t k_blk   = K / 32u;
        const uint8_t* w_nib   = w_mxfp4_planar;
        const uint8_t* w_scale = w_mxfp4_planar + static_cast<size_t>(N) * k_half;

        if (use_blackwell) {
            std::vector<uint8_t> a_e4m3(static_cast<size_t>(M) * K, 0u);
            std::vector<uint8_t> a_ue8m0(static_cast<size_t>(M) * k_blk, 0u);
            quantize_activations_mxfp8_ue8m0(A_f32, M, K, a_e4m3.data(), a_ue8m0.data());

#if (defined(__CUDACC__) || defined(__HIPCC__)) && !defined(NEMOCHONK_SIM_GPU)
            // Real device tile kernel (scalar shared-memory MXFP4 x MXFP8 path; the native
            // mxf8f6f4 MMA and TMA branches need NEMOCHONK_ENABLE_PTX_MXF4 / _TMA, off here).
            {
                devstage::Stager sg(native_st);
                const uint8_t* d_wn = sg.in(w_nib, static_cast<size_t>(N) * k_half);
                const uint8_t* d_ws = sg.in(w_scale, static_cast<size_t>(N) * k_blk);
                const uint8_t* d_aq = sg.in(a_e4m3.data(), a_e4m3.size());
                const uint8_t* d_as = sg.in(a_ue8m0.data(), a_ue8m0.size());
                float*         d_c  = sg.out(C_f32, static_cast<size_t>(M) * N);
                if (sg.ok()) {
                    const dim3 grid((N + 7u) / 8u, (M + 15u) / 16u);
                    dev::blackwell_mxfp4_mxfp8_block_scale_gemm_kernel<<<grid, 128u, 0, native_st>>>(
                        d_wn, d_ws, d_aq, d_as, d_c, M, N, K);
                }
                const bool ok = sg.finish("blackwell_mxfp4_mxfp8_block_scale_gemm_kernel");
                gpu::note_device_launch(ok);
                if (ok) return;
            }
#endif

            // Tile shape m16n8k64 (2 x 32-element UE8M0 blocks per k64 step)
            std::fill_n(C_f32, static_cast<size_t>(M) * N, 0.0f);
            for (uint32_t m0 = 0u; m0 < M; m0 += 16u) {
                const uint32_t m1 = std::min(M, m0 + 16u);
                for (uint32_t n0 = 0u; n0 < N; n0 += 8u) {
                    const uint32_t n1 = std::min(N, n0 + 8u);
                    for (uint32_t k0 = 0u; k0 < K; k0 += 64u) {
                        const uint32_t b0 = k0 / 32u;
                        for (uint32_t m = m0; m < m1; ++m) {
                            const uint8_t* am_q = a_e4m3.data()  + static_cast<size_t>(m) * K;
                            const uint8_t* am_s = a_ue8m0.data() + static_cast<size_t>(m) * k_blk;
                            for (uint32_t n = n0; n < n1; ++n) {
                                const uint8_t* wn = w_nib   + static_cast<size_t>(n) * k_half;
                                const uint8_t* ws = w_scale + static_cast<size_t>(n) * k_blk;
                                float tile_sum = 0.0f;
                                for (uint32_t sub = 0u; sub < 2u; ++sub) {
                                    const uint32_t b  = b0 + sub;
                                    const float    sa = ue8m0_to_scale(am_s[b]);
                                    const float    sw = ue8m0_to_scale(ws[b]);
                                    const uint8_t* aq = am_q + b * 32u;
                                    const uint8_t* wb = wn   + b * 16u;
                                    float bsum = 0.0f;
                                    for (uint32_t j = 0u; j < 16u; ++j) {
                                        const uint8_t bv = wb[j];
                                        bsum += kMxfp4E2m1Lut[bv & 0x0Fu] * fp8_e4m3_to_fp32(aq[2u * j + 0u])
                                              + kMxfp4E2m1Lut[(bv >> 4) & 0x0Fu] * fp8_e4m3_to_fp32(aq[2u * j + 1u]);
                                    }
                                    tile_sum += (sa * sw) * bsum;
                                }
                                C_f32[static_cast<size_t>(m) * N + n] += tile_sum;
                            }
                        }
                    }
                }
            }
            return;
        }

        // Fallback: 0.0-ULP `2 * E2M1` INT8 isomorphism with Q8_1 (`BlockQ8_1_G32`) + `dp4a_s32`
        std::vector<BlockQ8_1_G32> a_q8(static_cast<size_t>(M) * k_blk);
        for (uint32_t m = 0u; m < M; ++m) {
            quantize_row_q8_1_g32(
                A_f32 + static_cast<size_t>(m) * K,
                a_q8.data() + static_cast<size_t>(m) * k_blk,
                K
            );
        }

#if (defined(__CUDACC__) || defined(__HIPCC__)) && !defined(NEMOCHONK_SIM_GPU)
        // Real device INT8-isomorphism kernel (dp4a), bit-identical to the host loop below
        {
            devstage::Stager sg(native_st);
            const uint8_t*       d_wn = sg.in(w_nib, static_cast<size_t>(N) * k_half);
            const uint8_t*       d_ws = sg.in(w_scale, static_cast<size_t>(N) * k_blk);
            const BlockQ8_1_G32* d_aq = sg.in(a_q8.data(), a_q8.size());
            float*               d_c  = sg.out(C_f32, static_cast<size_t>(M) * N);
            if (sg.ok()) {
                const dim3 grid((N + 127u) / 128u, M);
                dev::mxfp4_int8_iso_gemm_kernel<<<grid, 128u, 0, native_st>>>(d_wn, d_ws, d_aq, d_c, M, N, K);
            }
            const bool ok = sg.finish("mxfp4_int8_iso_gemm_kernel");
            gpu::note_device_launch(ok);
            if (ok) return;
        }
#endif

        for (uint32_t m = 0u; m < M; ++m) {
            const BlockQ8_1_G32* aq = a_q8.data() + static_cast<size_t>(m) * k_blk;
            for (uint32_t n = 0u; n < N; ++n) {
                const uint8_t* wn = w_nib   + static_cast<size_t>(n) * k_half;
                const uint8_t* ws = w_scale + static_cast<size_t>(n) * k_blk;
                float acc = 0.0f;
                for (uint32_t b = 0u; b < k_blk; ++b) {
                    const BlockQ8_1_G32& xb = aq[b];
                    if (xb.d == 0.0f) continue;
                    const float half_sc = (ws[b] == 255u)
                        ? std::numeric_limits<float>::quiet_NaN()
                        : std::ldexp(1.0f, static_cast<int>(ws[b]) - 128);
                    const uint8_t* wb = wn + static_cast<size_t>(b) * 16u;
                    int32_t isum = 0;
                    for (uint32_t j = 0u; j < 16u; j += 2u) {
                        const uint16_t nib4 = static_cast<uint16_t>(wb[j]) |
                                              (static_cast<uint16_t>(wb[j + 1u]) << 8);
                        const uint32_t w_s8x4 = arch::unpack_4xe2m1_to_s8x4_prmt3(nib4);
                        int32_t x_s8x4 = 0;
                        std::memcpy(&x_s8x4, xb.qs + 2u * j, sizeof(int32_t));
                        isum = gpu::dp4a_s32(static_cast<int32_t>(w_s8x4), x_s8x4, isum);
                    }
                    acc += (half_sc * xb.d) * static_cast<float>(isum);
                }
                C_f32[static_cast<size_t>(m) * N + n] = acc;
            }
        }
    });

    return telem;
}

void BlackwellMxfp4BlockScaleGemm::reference_fp32_dequant_gemm(
    const uint8_t* w_mxfp4_planar,
    const float*   A_f32,
    float*         C_f32,
    uint32_t       M,
    uint32_t       N,
    uint32_t       K
) noexcept {
    if (!w_mxfp4_planar || !A_f32 || !C_f32 || M == 0u || N == 0u || (K % kMxfp4BlockWeights) != 0u) return;
    std::vector<float> w_f32(static_cast<size_t>(N) * K, 0.0f);
    dequant_matrix(w_mxfp4_planar, N, K, CODEC_MXFP4, w_f32.data(), nullptr);
    for (uint32_t m = 0u; m < M; ++m) {
        const float* am = A_f32 + static_cast<size_t>(m) * K;
        for (uint32_t n = 0u; n < N; ++n) {
            const float* wn = w_f32.data() + static_cast<size_t>(n) * K;
            float acc = 0.0f;
            for (uint32_t k = 0u; k < K; ++k) {
                acc += am[k] * wn[k];
            }
            C_f32[static_cast<size_t>(m) * N + n] = acc;
        }
    }
}

} // namespace strata::nemochonk
