// dense: dense_i8_tc_q8_multi_mmvq.cuh - q8_multi_mmvq

#pragma once

bool dense_i8_tc_q8_multi_mmvq(
    int ggml_type, const void* x_q8_1, int n_in, int T,
    const void* w0, float* y0, int n_out0,
    const void* w1, float* y1, int n_out1,
    const void* w2, float* y2, int n_out2,
    void* stream) {
#if !defined(__HIPCC__) && (STRATA_VERIFY_MAX_T > 8)
    if (!dense_i8_tc_supported() || !dense_i8_tc_decode_enabled() || ggml_type != kTypeQ8_0) return false;
    // In 0-ULP exact mode (including STRATA_KQP_CUDA_FAST=1), route Q8_0 through dense_i8_tc_mmvq_exact_cuda for bit-exact T=1..17 parity.
    if (strata::core::kqp_cuda_active() || strata::core::kqp_parallel_exact()) return false;
    static const int min_t = [] {
        const char* e = std::getenv("STRATA_DENSE_I8_TC_MIN_T");
        return (e != nullptr && e[0] != '\0') ? std::max(1, std::atoi(e)) : 9;
    }();
    constexpr int lo_t = 17;
    if (T < lo_t || T > 64 || T < min_t || n_in <= 0 || (n_in % 256) != 0 || x_q8_1 == nullptr) return false;
    if (w0 == nullptr || y0 == nullptr || n_out0 <= 0 || w1 == nullptr || y1 == nullptr || n_out1 <= 0) return false;
    const bool has2 = (w2 != nullptr);
    if (has2 && (y2 == nullptr || n_out2 <= 0)) return false;
    if (!has2 && (y2 != nullptr || n_out2 != 0)) return false;
    if (dense_i8_tc_fuse_mode() == 0 || q8_inplace_weights(w0) || q8_inplace_weights(w1) ||
        (has2 && q8_inplace_weights(w2))) return false;

#if STRATA_VERIFY_MAX_T > 32
    if (T > 32 && dense_i8_tc_l2act_ok(ggml_type, w0, x_q8_1, n_in, T)) return false;
#endif

    static const bool q8_smem = [] {
        const char* e = std::getenv("STRATA_Q8_SMEM");
        return !(e != nullptr && e[0] == '0');
    }();
    if (!q8_smem) return false;
    if ((((uintptr_t) w0 & 15u) != 0) || (((uintptr_t) w1 & 15u) != 0) ||
        (has2 && (((uintptr_t) w2 & 15u) != 0)) || (((uintptr_t) x_q8_1 & 15u) != 0)) {
        return false;
    }

    // 0-ULP / #8211 invariant:
    //   - T=17..32 (KW=8) and T=33..64 with all n_out>=4096 (KW=2) are 0-ULP bitwise identical to dense_i8_tc_mmvq.
    //   - T=33..64 with any n_out<4096 (e.g. QSA wq+wk+wv) uses KW=2 vs KW=4 (~1 ULP FP32 sum order) -> #8211 opt-in only.
    const bool exact_0ulp = (T <= 32) || (n_out0 >= 4096 && n_out1 >= 4096 && (!has2 || n_out2 >= 4096));
    if (!exact_0ulp && !strata::nv8211_current()) return false;

    const int cpmode = dense_i8_tc_cpasync_mode(w0, x_q8_1, n_in);
    if (cpmode <= 0) return false;

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const auto* p0 = reinterpret_cast<const uint8_t*>(w0);
    const auto* p1 = reinterpret_cast<const uint8_t*>(w1);
    const auto* p2 = reinterpret_cast<const uint8_t*>(w2);
    const auto* xq = reinterpret_cast<const Q81Block*>(x_q8_1);

    auto launch_multi = [&](auto bm_tag) {
        constexpr int BM = decltype(bm_tag)::value;
        const int b0 = (n_out0 + BM - 1) / BM;
        const int b1 = b0 + (n_out1 + BM - 1) / BM;
        const int tot = b1 + (has2 ? ((n_out2 + BM - 1) / BM) : 0);
        if constexpr (BM == 64) {
            if (cpmode == 2) {
                launch_pdl(dense_i8_tc_q8_swiz_cpasync_kernel<4, 2, 1, 8, 1, 2, true, true>,
                           dim3((unsigned) tot), dim3(256), 0, s,
                           p0, y0, n_out0, b0, p1, y1, n_out1, b1, p2, y2, n_out2, xq, n_in, T);
            } else {
                dense_i8_tc_q8_swiz_cpasync_kernel<4, 2, 1, 8, 1, 2, false, true><<<(unsigned) tot, 256, 0, s>>>(
                    p0, y0, n_out0, b0, p1, y1, n_out1, b1, p2, y2, n_out2, xq, n_in, T);
            }
        } else if constexpr (BM == 32) {
            if (cpmode == 2) {
                launch_pdl(dense_i8_tc_q8_swiz_cpasync_kernel<2, 2, 2, 4, 1, 3, true, true>,
                           dim3((unsigned) tot), dim3(256), 0, s,
                           p0, y0, n_out0, b0, p1, y1, n_out1, b1, p2, y2, n_out2, xq, n_in, T);
            } else {
                dense_i8_tc_q8_swiz_cpasync_kernel<2, 2, 2, 4, 1, 3, false, true><<<(unsigned) tot, 256, 0, s>>>(
                    p0, y0, n_out0, b0, p1, y1, n_out1, b1, p2, y2, n_out2, xq, n_in, T);
            }
        } else {
            if (T <= 16) {
                if (cpmode == 2) {
                    launch_pdl(dense_i8_tc_q8_swiz_cpasync_kernel<1, 8, 1, 2, 2, 4, true, true>,
                               dim3((unsigned) tot), dim3(256), 0, s,
                               p0, y0, n_out0, b0, p1, y1, n_out1, b1, p2, y2, n_out2, xq, n_in, T);
                } else {
                    dense_i8_tc_q8_swiz_cpasync_kernel<1, 8, 1, 2, 2, 4, false, true><<<(unsigned) tot, 256, 0, s>>>(
                        p0, y0, n_out0, b0, p1, y1, n_out1, b1, p2, y2, n_out2, xq, n_in, T);
                }
            } else if (T <= 24) {
                if (cpmode == 2) {
                    launch_pdl(dense_i8_tc_q8_swiz_cpasync_kernel<1, 8, 1, 3, 2, 4, true, true>,
                               dim3((unsigned) tot), dim3(256), 0, s,
                               p0, y0, n_out0, b0, p1, y1, n_out1, b1, p2, y2, n_out2, xq, n_in, T);
                } else {
                    dense_i8_tc_q8_swiz_cpasync_kernel<1, 8, 1, 3, 2, 4, false, true><<<(unsigned) tot, 256, 0, s>>>(
                        p0, y0, n_out0, b0, p1, y1, n_out1, b1, p2, y2, n_out2, xq, n_in, T);
                }
            } else {
                if (cpmode == 2) {
                    launch_pdl(dense_i8_tc_q8_swiz_cpasync_kernel<1, 8, 1, 4, 2, 4, true, true>,
                               dim3((unsigned) tot), dim3(256), 0, s,
                               p0, y0, n_out0, b0, p1, y1, n_out1, b1, p2, y2, n_out2, xq, n_in, T);
                } else {
                    dense_i8_tc_q8_swiz_cpasync_kernel<1, 8, 1, 4, 2, 4, false, true><<<(unsigned) tot, 256, 0, s>>>(
                        p0, y0, n_out0, b0, p1, y1, n_out1, b1, p2, y2, n_out2, xq, n_in, T);
                }
            }
        }
    };

    if (T <= 32) {
        launch_multi(std::integral_constant<int, 16>{});
    } else if (!has2 && n_out0 >= 4096 && n_out1 >= 4096) {
        // Large 2-output pair (e.g. GDN wqkv 8192 + wg 4096 = 12288 rows -> 192 CTAs at BM=64, 911 GB/s, 0-ULP!)
        launch_multi(std::integral_constant<int, 64>{});
    } else {
        // General 2/3-output (e.g. QSA wq 8192 + wk 512 + wv 512 = 9216 rows -> 288 CTAs at BM=32, 890 GB/s!)
        launch_multi(std::integral_constant<int, 32>{});
    }
    return cudaGetLastError() == cudaSuccess;
#else
    (void) ggml_type; (void) x_q8_1; (void) n_in; (void) T;
    (void) w0; (void) y0; (void) n_out0; (void) w1; (void) y1; (void) n_out1;
    (void) w2; (void) y2; (void) n_out2; (void) stream;
    return false;
#endif
}

size_t dense_i8_tc_prefill_scratch_bytes(int64_t T, int64_t K) {
#ifdef STRATA_RTX30_CUDA
    if (T <= 0 || K <= 0 || (K & 31) != 0) return 0;
    return (size_t) T * (size_t) (K / 32) * sizeof(Q81Block);
}

DenseI8PrefillStatus dense_i8_tc_prefill_quantize_x(const uint16_t* X_f16, int64_t T, int64_t K,
                                                    void* xq_out, size_t xq_bytes, void* stream) {
#if defined(__HIPCC__)
    (void) X_f16; (void) T; (void) K; (void) xq_out; (void) xq_bytes; (void) stream;
    return DenseI8PrefillStatus::Unsupported;
#else
    if (!dense_i8_tc_supported()) return DenseI8PrefillStatus::Unsupported;
    if (X_f16 == nullptr || xq_out == nullptr) return DenseI8PrefillStatus::Unsupported;
    if (T <= 0 || K <= 0 || (K & 31) != 0) return DenseI8PrefillStatus::Unsupported;
    if (((uintptr_t) xq_out & 3u) != 0) return DenseI8PrefillStatus::Unsupported;
    const size_t need = dense_i8_tc_prefill_scratch_bytes(T, K);
    if (need == 0 || xq_bytes < need) return DenseI8PrefillStatus::Unsupported;

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    auto* xq = reinterpret_cast<Q81Block*>(xq_out);
    const int64_t total_blocks = T * (K / 32);
    const unsigned q_grid = (unsigned) std::min<int64_t>((total_blocks + 7) / 8, 0x7fffffffLL);
    quantize_f16_to_q8_1_kernel<<<q_grid, 256, 0, s>>>(X_f16, xq, total_blocks);
    return (cudaGetLastError() == cudaSuccess) ? DenseI8PrefillStatus::Submitted : DenseI8PrefillStatus::CudaError;
#endif
}

// IQ4_NL prefill token tile: 128 tokens per CTA instead of 64, so the expert weight rows of a k-chunk cross an SM
// half as often. The win is not free: the tile halves gridDim.x, and where the wide grid no longer covers the
// machine the lost parallelism costs more than the saved weight traffic. Measured with --bench-gpu on the narrow
// bench shape (N=1856, 29 row tiles), two rounds per point: the wide tile is 2-13 % slower up to T=576 (326.5
// against 319.0 us, 280.4 against 236.8 at T=384) and 4.5-10 % faster from T=768 (430.3 against 450.4 us, 1061.5
// against 1119.7 at T=2048). T=640 measured 328.4 against 363.9, so with 145 wide CTAs it already pays and the
// 152-CTA floor below is conservative by one tile row. On the wide expert shapes the tile wins at every prompt
// length: end to end this gate gave 971.7 against 946.1 tok/s on the 4k prompt and 915.3 against 893.6 on the
// 200k one (PP medians of three and two rounds).
// The tile needs 40 976 B of shared (s_xq 32 768 + s_dx/s_xs 4 096 each), which still fits two CTAs in the
// 102 400 B carveout, so below sm_80 - where one CTA is all an SM holds - the narrow tile stays.
// STRATA_DENSE_IQ4NL_BN128=0 keeps the 64-token tile everywhere, =1 drops the CTA floor, and
// STRATA_DENSE_IQ4NL_BN128_MIN_CTAS replaces 152. The choice is bitwise invisible: the k-chunk accumulation order
// does not depend on BN.
static bool dense_iq4nl_bn128(int64_t T, int64_t N) {
    static const int mode = [] {
        const char* e = std::getenv("STRATA_DENSE_IQ4NL_BN128");
        if (e && e[0] == '0') return 0;
        if (e && e[0] == '1') return 2;
        return current_cc() >= 80 ? 1 : 0;
    }();
    if (mode != 1) return mode == 2;
    static const int64_t min_ctas = [] {
        const char* e = std::getenv("STRATA_DENSE_IQ4NL_BN128_MIN_CTAS");
        return e ? (int64_t) std::atoll(e) : 152LL;
    }();
    return ((T + 127) / 128) * ((N + 63) / 64) >= min_ctas;
}

DenseI8PrefillStatus dense_i8_tc_prefill_from_q8(const void* xq_in, int ggml_type, const void* W_blocks, float* Y,
                                                 int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                                                 void* stream) {
#if defined(__HIPCC__)
    (void) xq_in; (void) ggml_type; (void) W_blocks; (void) Y; (void) T; (void) N; (void) K; (void) ldy; (void) beta; (void) stream;
    return DenseI8PrefillStatus::Unsupported;
#else
    if (!dense_i8_tc_supported() || !dense_i8_tc_type_ok(ggml_type)) return DenseI8PrefillStatus::Unsupported;
    if (xq_in == nullptr || W_blocks == nullptr || Y == nullptr) return DenseI8PrefillStatus::Unsupported;
    if (T <= 0 || N <= 0 || K <= 0) return DenseI8PrefillStatus::Unsupported;
    const int align_k = (ggml_type == kTypeQ8_0 || ggml_type == kTypeIQ4_NL) ? 32 : 256;
    if ((K % align_k) != 0) return DenseI8PrefillStatus::Unsupported;
    if (ldy <= 0) ldy = N;
    if (ldy < N) return DenseI8PrefillStatus::Unsupported;
    if (((uintptr_t) xq_in & 3u) != 0) return DenseI8PrefillStatus::Unsupported;
    const int64_t gx64 = (T + 63) / 64;
    if (gx64 <= 0 || gx64 > 0x7fffffffLL) return DenseI8PrefillStatus::Unsupported;

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    const auto* xq = reinterpret_cast<const Q81Block*>(xq_in);
    const unsigned gx = (unsigned) gx64;
    const unsigned gy = (unsigned) std::min<int64_t>((N + 63) / 64, 65535LL);
    const dim3 grid(gx, gy);
    const auto* w = reinterpret_cast<const uint8_t*>(W_blocks);

    switch (ggml_type) {
        case kTypeQ8_0: {
            if ((K & 63) == 0 && ((uintptr_t) w & 1u) == 0 && current_cc() >= 80) {
                const unsigned gy128 = (unsigned) std::min<int64_t>((N + 127) / 128, 65535LL);
                dense_q8_0_tc_prefill_sm80_kernel<<<dim3(gx, gy128), 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta);
            } else {
                dense_i8_tc_prefill_kernel<kTypeQ8_0><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta);
            }
            break;
        }
        case kTypeQ2_K: dense_i8_tc_prefill_kernel<kTypeQ2_K><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeQ3_K: dense_i8_tc_prefill_kernel<kTypeQ3_K><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeQ4_K: dense_i8_tc_prefill_kernel<kTypeQ4_K><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeQ5_K: dense_i8_tc_prefill_kernel<kTypeQ5_K><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeQ6_K: {
            const int q6mode = dense_i8_tc_q6k_cpasync_mode(w, xq, K);
            if (q6mode == 1 || q6mode == 3) {
                dense_i8_tc_q6k_bm64_cpasync_kernel<<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta);
            } else {
                dense_i8_tc_prefill_kernel<kTypeQ6_K><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta);
            }
            break;
        }
        case kTypeIQ3_XXS: dense_i8_tc_prefill_kernel<kTypeIQ3_XXS><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeIQ4_NL: {
            if (dense_iq4nl_bn128(T, N)) {
                dense_i8_tc_prefill_kernel<kTypeIQ4_NL, 128>
                    <<<dim3((unsigned) ((T + 127) / 128), gy), 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta);
            } else {
                dense_i8_tc_prefill_kernel<kTypeIQ4_NL><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta);
            }
            break;
        }
        case kTypeIQ3_S: dense_i8_tc_prefill_kernel<kTypeIQ3_S><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeIQ4_XS: dense_i8_tc_prefill_kernel<kTypeIQ4_XS><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        default: return DenseI8PrefillStatus::Unsupported;
    }
    return (cudaGetLastError() == cudaSuccess) ? DenseI8PrefillStatus::Submitted : DenseI8PrefillStatus::CudaError;
#endif
}

DenseI8PrefillStatus dense_i8_tc_prefill_ex(const uint16_t* X_f16, int ggml_type, const void* W_blocks, float* Y,
                                            int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                                            void* scratch, size_t scratch_bytes, void* stream) {
#if defined(__HIPCC__)
    (void) X_f16; (void) ggml_type; (void) W_blocks; (void) Y; (void) T; (void) N; (void) K; (void) ldy; (void) beta; (void) scratch; (void) scratch_bytes; (void) stream;
    return DenseI8PrefillStatus::Unsupported;
#else
    if (!dense_i8_tc_supported() || !dense_i8_tc_type_ok(ggml_type)) return DenseI8PrefillStatus::Unsupported;
    if (X_f16 == nullptr || W_blocks == nullptr || Y == nullptr || scratch == nullptr) return DenseI8PrefillStatus::Unsupported;
    if (T <= 0 || N <= 0 || K <= 0) return DenseI8PrefillStatus::Unsupported;
    const int align_k = (ggml_type == kTypeQ8_0 || ggml_type == kTypeIQ4_NL) ? 32 : 256;
    if ((K % align_k) != 0) return DenseI8PrefillStatus::Unsupported;
    if (ldy <= 0) ldy = N;
    if (ldy < N) return DenseI8PrefillStatus::Unsupported;
    const size_t need = dense_i8_tc_prefill_scratch_bytes(T, K);
    if (need == 0 || scratch_bytes < need) return DenseI8PrefillStatus::Unsupported;
    const int64_t gx64 = (T + 63) / 64;
    if (gx64 <= 0 || gx64 > 0x7fffffffLL) return DenseI8PrefillStatus::Unsupported;

    const DenseI8PrefillStatus qst = dense_i8_tc_prefill_quantize_x(X_f16, T, K, scratch, scratch_bytes, stream);
    if (qst != DenseI8PrefillStatus::Submitted) return qst;
    return dense_i8_tc_prefill_from_q8(scratch, ggml_type, W_blocks, Y, T, N, K, ldy, beta, stream);
#endif
}

bool dense_i8_tc_prefill(const uint16_t* X_f16, int ggml_type, const void* W_blocks, float* Y,
                         int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                         void* scratch, size_t scratch_bytes, void* stream) {
    return dense_i8_tc_prefill_ex(X_f16, ggml_type, W_blocks, Y, T, N, K, ldy, beta, scratch, scratch_bytes, stream)
           == DenseI8PrefillStatus::Submitted;
}

#else  // not STRATA_RTX30_CUDA: the base text
    return (size_t) T * (size_t) (K / 32) * sizeof(Q81Block);
}

bool dense_i8_tc_prefill(const uint16_t* X_f16, int ggml_type, const void* W_blocks, float* Y,
                         int64_t T, int64_t N, int64_t K, int64_t ldy, float beta,
                         void* scratch, size_t scratch_bytes, void* stream) {
#if defined(__HIPCC__)
    (void) X_f16; (void) ggml_type; (void) W_blocks; (void) Y; (void) T; (void) N; (void) K; (void) ldy; (void) beta; (void) scratch; (void) scratch_bytes; (void) stream;
    return false;
#else
    if (!dense_i8_tc_supported() || !dense_i8_tc_type_ok(ggml_type)) return false;
    if (X_f16 == nullptr || W_blocks == nullptr || Y == nullptr || scratch == nullptr) return false;
    if (T <= 0 || N <= 0 || K <= 0) return false;
    const int align_k = (ggml_type == kTypeQ8_0 || ggml_type == kTypeIQ4_NL) ? 32 : 256;
    if ((K % align_k) != 0) return false;
    if (ldy <= 0) ldy = N;

    const size_t need = dense_i8_tc_prefill_scratch_bytes(T, K);
    if (scratch_bytes < need) return false;

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    auto* xq = reinterpret_cast<Q81Block*>(scratch);
    const int64_t total_blocks = T * (K / 32);
    const unsigned q_grid = (unsigned) std::min<int64_t>((total_blocks + 7) / 8, 0x7fffffffLL);
    quantize_f16_to_q8_1_kernel<<<q_grid, 256, 0, s>>>(X_f16, xq, total_blocks);

    const unsigned gx = (unsigned) ((T + 63) / 64);
    const unsigned gy = (unsigned) std::min<int64_t>((N + 63) / 64, 65535LL);
    const dim3 grid(gx, gy);
    const auto* w = reinterpret_cast<const uint8_t*>(W_blocks);

    switch (ggml_type) {
        case kTypeQ8_0: dense_i8_tc_prefill_kernel<kTypeQ8_0><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeQ2_K: dense_i8_tc_prefill_kernel<kTypeQ2_K><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeQ3_K: dense_i8_tc_prefill_kernel<kTypeQ3_K><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeQ4_K: dense_i8_tc_prefill_kernel<kTypeQ4_K><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeQ5_K: dense_i8_tc_prefill_kernel<kTypeQ5_K><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeQ6_K: {
            const int q6mode = dense_i8_tc_q6k_cpasync_mode(w, xq, K);
            if (q6mode == 1 || q6mode == 3) {
                dense_i8_tc_q6k_bm64_cpasync_kernel<<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta);
            } else {
                dense_i8_tc_prefill_kernel<kTypeQ6_K><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta);
            }
            break;
        }
        case kTypeIQ3_XXS: dense_i8_tc_prefill_kernel<kTypeIQ3_XXS><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeIQ4_NL: dense_i8_tc_prefill_kernel<kTypeIQ4_NL><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeIQ3_S: dense_i8_tc_prefill_kernel<kTypeIQ3_S><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        case kTypeIQ4_XS: dense_i8_tc_prefill_kernel<kTypeIQ4_XS><<<grid, 256, 0, s>>>(w, xq, Y, T, N, K, ldy, beta); break;
        default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
#endif
}

#endif  // STRATA_RTX30_CUDA
bool dense_i8_tc_q8_multi_mmvq(const void* x_q8_1, int n_in, int T, const DenseI8TcQ8Out* outs, int n_outs,
                               void* stream) {
#if !defined(__HIPCC__)
    if (dense_i8_tc_fuse_mode() == 0 || dense_i8_tc_k512_mode() == 0) return false;
    int dev_unused = 0;
    if (!dense_i8_tc_supported() || !dense_i8_tc_k512_hw_ok(dev_unused)) return false;
    if (x_q8_1 == nullptr || outs == nullptr || n_outs < 2 || n_outs > 3 || T < 1 || T > 8 || n_in <= 0 ||
        (n_in % 512) != 0 || (((uintptr_t) x_q8_1 & 15u) != 0))
        return false;
    DenseI8TcQ8MultiArgs args{};
    args.n_outs = n_outs;
    for (int i = 0; i < n_outs; ++i) {
        if (outs[i].weights == nullptr || outs[i].y == nullptr || outs[i].n_out <= 0 || (outs[i].n_out % 16) != 0 ||
            (((uintptr_t) outs[i].weights & 15u) != 0) || q8_inplace_weights(outs[i].weights))
            return false;
    }
    args.w0 = reinterpret_cast<const uint8_t*>(outs[0].weights);
    args.y0 = outs[0].y;
    args.n_out0 = outs[0].n_out;
    args.g_end0 = outs[0].n_out / 16;
    args.w1 = reinterpret_cast<const uint8_t*>(outs[1].weights);
    args.y1 = outs[1].y;
    args.n_out1 = outs[1].n_out;
    args.g_end1 = args.g_end0 + outs[1].n_out / 16;
    int total_g = args.g_end1;
    if (n_outs == 3) {
        args.w2 = reinterpret_cast<const uint8_t*>(outs[2].weights);
        args.y2 = outs[2].y;
        args.n_out2 = outs[2].n_out;
        total_g += outs[2].n_out / 16;
    }
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    dense_i8_tc_q8_multi_k512_kernel<<<(unsigned) total_g, 256, 0, s>>>(
        args, reinterpret_cast<const uint8_t*>(x_q8_1), n_in, T);
    return cudaGetLastError() == cudaSuccess;
#else
    (void) x_q8_1; (void) n_in; (void) T; (void) outs; (void) n_outs; (void) stream;
    return false;
#endif
}

}  // namespace strata::kernels
