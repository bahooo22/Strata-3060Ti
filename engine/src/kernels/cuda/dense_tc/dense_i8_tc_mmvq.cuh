// dense: dense_i8_tc_mmvq.cuh - mmvq

#pragma once

bool dense_i8_tc_mmvq(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                      int n_in, int n_out, int T, void* stream) {
    if (!dense_i8_tc_supported() || !dense_i8_tc_type_ok(ggml_type)) return false;
    if (weights == nullptr || x_q8_1 == nullptr || y == nullptr || T < 1 || T > 128 || n_out <= 0 || n_in <= 0)
        return false;
    const int align_k = (ggml_type == kTypeQ8_0 || ggml_type == kTypeIQ4_NL) ? 32 : 256;
    if ((n_in % align_k) != 0) return false;

    const cudaStream_t s = static_cast<cudaStream_t>(stream);
#if !defined(__HIPCC__)
    if (verify_w8a8_enabled() && T >= 1 && T <= 32 && n_in >= 512 && n_out >= 512 && (n_in % 256) == 0 &&
        (ggml_type == kTypeQ8_0 || ggml_type == kTypeQ6_K)) {
        int cur_dev = 0;
        if (cudaGetDevice(&cur_dev) == cudaSuccess) {
            VerifyW8A8Entry hit{};
            {
                auto& cache = verify_w8a8_cache();
                std::lock_guard<std::mutex> lk(cache.mu);
                auto it = cache.map.find(weights);
                if (it != cache.map.end() && it->second.dev == cur_dev && it->second.n_in == n_in && it->second.n_out == n_out) {
                    hit = it->second;
                }
            }
            if (hit.wi8 == nullptr) {
                if (dense_i8_tc_w8a8_prepare(ggml_type, weights, n_in, n_out, stream)) {
                    auto& cache = verify_w8a8_cache();
                    std::lock_guard<std::mutex> lk(cache.mu);
                    auto it = cache.map.find(weights);
                    if (it != cache.map.end() && it->second.dev == cur_dev) hit = it->second;
                }
            }
            if (hit.wi8 != nullptr) {
                const dim3 grid_w8((unsigned) ((n_out + 63) / 64));
                const auto* xq = reinterpret_cast<const Q81Block*>(x_q8_1);
                if (T <= 8)       launch_pdl(dense_w8a8_row_tc_kernel<1>, grid_w8, dim3(128), 0, s, hit.wi8, hit.wsc, xq, y, n_in, n_out, T);
                else if (T <= 16) launch_pdl(dense_w8a8_row_tc_kernel<2>, grid_w8, dim3(128), 0, s, hit.wi8, hit.wsc, xq, y, n_in, n_out, T);
                else if (T <= 24) launch_pdl(dense_w8a8_row_tc_kernel<3>, grid_w8, dim3(128), 0, s, hit.wi8, hit.wsc, xq, y, n_in, n_out, T);
                else              launch_pdl(dense_w8a8_row_tc_kernel<4>, grid_w8, dim3(128), 0, s, hit.wi8, hit.wsc, xq, y, n_in, n_out, T);
                return cudaGetLastError() == cudaSuccess;
            }
        }
    }
#endif
#if defined(__HIPCC__)
    if (T > 64) {
        const auto* xq_all = reinterpret_cast<const Q81Block*>(x_q8_1);
        const size_t x_col_blk = (size_t) (n_in >> 5);
        for (int t0 = 0; t0 < T; t0 += 64) {
            const int nt = (T - t0 > 64) ? 64 : (T - t0);
            if (!r97_dense::launch(ggml_type, weights, xq_all + (size_t) t0 * x_col_blk,
                                   y + (size_t) t0 * (size_t) n_out, n_in, n_out, nt, s))
                return false;
        }
        return true;
    }
    return r97_dense::launch(ggml_type, weights, x_q8_1, y, n_in, n_out, T, s);
#else
    if ((strata::core::kqp_cuda_active() || strata::core::kqp_parallel_exact()) &&
        (ggml_type == kTypeQ8_0 || ggml_type == kTypeQ6_K)) {
        if (dense_i8_tc_mmvq_exact_cuda(ggml_type, weights, x_q8_1, y, n_in, n_out, T, stream)) {
            return true;
        }
    }
    if (T > 64) {
        const auto* xq_all = reinterpret_cast<const Q81Block*>(x_q8_1);
        const size_t x_col_blk = (size_t) (n_in >> 5);
        for (int t0 = 0; t0 < T; t0 += 64) {
            const int nt = (T - t0 > 64) ? 64 : (T - t0);
            if (!dense_i8_tc_mmvq(ggml_type, weights, xq_all + (size_t) t0 * x_col_blk,
                                  y + (size_t) t0 * (size_t) n_out, n_in, n_out, nt, stream))
                return false;
        }
        return true;
    }
    const unsigned grid = (unsigned) ((n_out + 15) / 16);
    const auto* w = reinterpret_cast<const uint8_t*>(weights);
    const auto* xq = reinterpret_cast<const Q81Block*>(x_q8_1);

#if !defined(__HIPCC__) && (STRATA_VERIFY_MAX_T > 32)
    if (T > 32 && dense_i8_tc_l2act_ok(ggml_type, w, xq, n_in, T)) {
        dense_i8_tc_l2act_kernel<8><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        return cudaGetLastError() == cudaSuccess;
    }
#endif
    static const bool q8_smem = [] {
        const char* e = std::getenv("STRATA_Q8_SMEM");
        return !(e != nullptr && e[0] == '0');
    }();
#if !defined(__HIPCC__)
    if (q8_smem && ggml_type == kTypeQ8_0 && T <= 8 && (n_in % 512) == 0 &&
        (((uintptr_t) w & 15u) == 0) && (((uintptr_t) xq & 15u) == 0) && dense_i8_tc_k512_ok()) {
        dense_i8_tc_q8_k512_kernel<<<grid, 256, 0, s>>>(w, reinterpret_cast<const uint8_t*>(xq), y, n_in, n_out, T);
        return cudaGetLastError() == cudaSuccess;
    }
#endif
    if (q8_smem && ggml_type == kTypeQ8_0 && (n_in % 256) == 0 && (((uintptr_t) w & 15u) == 0)) {
        const int cpmode = dense_i8_tc_cpasync_mode(w, xq, n_in);
        if (cpmode == 2 && (T <= 8 || STRATA_VERIFY_MAX_T > 8)) {
            if (T <= 8)       launch_pdl(dense_i8_tc_q8_cpasync_kernel<8, 1, 1, true>, dim3(grid), dim3(256), 0, s, w, xq, y, n_in, n_out, T);
#if STRATA_VERIFY_MAX_T > 8
            else if (T <= 16) launch_pdl(dense_i8_tc_q8_cpasync_kernel<8, 1, 2, true>, dim3(grid), dim3(256), 0, s, w, xq, y, n_in, n_out, T);
            else if (T <= 24) launch_pdl(dense_i8_tc_q8_swiz_cpasync_kernel<1, 8, 1, 3, 2, 4, true, false>, dim3(grid), dim3(256), 0, s, w, y, n_out, 0, (const uint8_t*) nullptr, (float*) nullptr, 0, 0, (const uint8_t*) nullptr, (float*) nullptr, 0, xq, n_in, T);
            else if (T <= 32) launch_pdl(dense_i8_tc_q8_swiz_cpasync_kernel<1, 8, 1, 4, 2, 4, true, false>, dim3(grid), dim3(256), 0, s, w, y, n_out, 0, (const uint8_t*) nullptr, (float*) nullptr, 0, 0, (const uint8_t*) nullptr, (float*) nullptr, 0, xq, n_in, T);
            else if (n_out >= 4096) launch_pdl(dense_i8_tc_q8_swiz_cpasync_kernel<2, 2, 2, 4, 2, 2, true, false>, dim3((unsigned) ((n_out + 31) / 32)), dim3(256), 0, s, w, y, n_out, 0, (const uint8_t*) nullptr, (float*) nullptr, 0, 0, (const uint8_t*) nullptr, (float*) nullptr, 0, xq, n_in, T);
            else              launch_pdl(dense_i8_tc_q8_cpasync_kernel<4, 2, 4, true>, dim3(grid), dim3(256), 0, s, w, xq, y, n_in, n_out, T);
#endif
            return cudaGetLastError() == cudaSuccess;
        } else if (cpmode == 1 && (T <= 8 || STRATA_VERIFY_MAX_T > 8)) {
            if (T <= 8)       dense_i8_tc_q8_cpasync_kernel<8, 1, 1, false><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
#if STRATA_VERIFY_MAX_T > 8
            else if (T <= 16) dense_i8_tc_q8_cpasync_kernel<8, 1, 2, false><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            else if (T <= 24) dense_i8_tc_q8_swiz_cpasync_kernel<1, 8, 1, 3, 2, 4, false, false><<<grid, 256, 0, s>>>(w, y, n_out, 0, nullptr, nullptr, 0, 0, nullptr, nullptr, 0, xq, n_in, T);
            else if (T <= 32) dense_i8_tc_q8_swiz_cpasync_kernel<1, 8, 1, 4, 2, 4, false, false><<<grid, 256, 0, s>>>(w, y, n_out, 0, nullptr, nullptr, 0, 0, nullptr, nullptr, 0, xq, n_in, T);
            else if (n_out >= 4096) dense_i8_tc_q8_swiz_cpasync_kernel<2, 2, 2, 4, 2, 2, false, false><<<(unsigned) ((n_out + 31) / 32), 256, 0, s>>>(w, y, n_out, 0, nullptr, nullptr, 0, 0, nullptr, nullptr, 0, xq, n_in, T);
            else              dense_i8_tc_q8_cpasync_kernel<4, 2, 4, false><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
#endif
            return cudaGetLastError() == cudaSuccess;
        }
        if (T <= 8)       dense_i8_tc_q8_smem_kernel<8, 1, 1><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        else if (T <= 16) dense_i8_tc_q8_smem_kernel<8, 1, 2><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        else if (T <= 24) dense_i8_tc_q8_smem_kernel<8, 1, 3><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        else if (T <= 32) dense_i8_tc_q8_smem_kernel<8, 1, 4><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        else if (n_out >= 4096) dense_i8_tc_q8_smem_bm32_kernel<<<(unsigned) ((n_out + 31) / 32), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        else              dense_i8_tc_q8_smem_kernel<4, 2, 4><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        return cudaGetLastError() == cudaSuccess;
    }

    if (ggml_type == kTypeQ6_K) {
        const int q6mode = dense_i8_tc_q6k_cpasync_mode(w, xq, n_in);
        if (q6mode > 0) {
            if (T <= 8) {
                dense_i8_tc_q6k_bm16_cpasync_kernel<8, 1, 1><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            } else if (T <= 16) {
                dense_i8_tc_q6k_bm16_cpasync_kernel<8, 1, 2><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            } else if (T <= 24) {
                if (n_out >= 16384) {
                    const unsigned gy = (unsigned) std::min<int64_t>(((int64_t) n_out + 31) / 32, 65535LL);
                    dense_i8_tc_q6k_wide_cpasync_kernel<4, 1><<<dim3(1u, gy), 256, 0, s>>>(
                        w, xq, y, (int64_t) T, (int64_t) n_out, (int64_t) n_in, (int64_t) n_out, 0.0f);
                } else {
                    dense_i8_tc_q6k_bm16_cpasync_kernel<8, 1, 3><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
                }
            } else if (T <= 32) {
                if (n_out >= 16384) {
                    const unsigned gy = (unsigned) std::min<int64_t>(((int64_t) n_out + 31) / 32, 65535LL);
                    dense_i8_tc_q6k_wide_cpasync_kernel<4, 1><<<dim3(1u, gy), 256, 0, s>>>(
                        w, xq, y, (int64_t) T, (int64_t) n_out, (int64_t) n_in, (int64_t) n_out, 0.0f);
                } else {
                    dense_i8_tc_q6k_bm16_cpasync_kernel<8, 1, 4><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
                }
            } else if (n_out >= 4096) {
                const unsigned gy = (unsigned) std::min<int64_t>(((int64_t) n_out + 63) / 64, 65535LL);
                dense_i8_tc_q6k_bm64_cpasync_kernel<<<dim3(1u, gy), 256, 0, s>>>(
                    w, xq, y, (int64_t) T, (int64_t) n_out, (int64_t) n_in, (int64_t) n_out, 0.0f);
            } else {
                dense_i8_tc_q6k_bm16_cpasync_kernel<2, 4, 2><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            }
            return cudaGetLastError() == cudaSuccess;
        }
    }

#if !defined(__HIPCC__)
    static const bool k256_cpasync = [] {
        const char* e = std::getenv("STRATA_K256_CPASYNC");
        return e != nullptr && e[0] != '\0' && e[0] != '0';
    }();
    auto k256_cpasync_ready = []() -> bool {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
            (void) cudaGetLastError();
            return false;
        }
        static std::atomic<int> ready[64];
        int v = ready[dev].load(std::memory_order_acquire);
        if (v == 0) {
            int ma = 0;
            bool ok = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && ma >= 8;
            if (ok) {
                cudaFuncAttributes fa{};
                ok = cudaFuncGetAttributes(&fa, dense_i8_tc_k256_cpasync_kernel<kTypeQ4_K, 1>) == cudaSuccess &&
                     fa.binaryVersion >= 80 && fa.ptxVersion >= 80;
            }
            if (!ok) (void) cudaGetLastError();
            v = ok ? 1 : -1;
            ready[dev].store(v, std::memory_order_release);
        }
        return v > 0;
    };
    if (k256_cpasync && T <= 16 && (n_in % 256) == 0 && (((uintptr_t) xq & 15u) == 0) && k256_cpasync_ready()) {
        if (ggml_type == kTypeQ4_K && (((uintptr_t) w & 15u) == 0)) {
            if (T <= 8) dense_i8_tc_k256_cpasync_kernel<kTypeQ4_K, 1><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            else        dense_i8_tc_k256_cpasync_kernel<kTypeQ4_K, 2><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            return cudaGetLastError() == cudaSuccess;
        }
        if (ggml_type == kTypeQ5_K && (((uintptr_t) w & 15u) == 0)) {
            if (T <= 8) dense_i8_tc_k256_cpasync_kernel<kTypeQ5_K, 1><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            else        dense_i8_tc_k256_cpasync_kernel<kTypeQ5_K, 2><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            return cudaGetLastError() == cudaSuccess;
        }
        if (ggml_type == kTypeIQ4_XS && (((uintptr_t) w & 7u) == 0)) {
            if (T <= 8) dense_i8_tc_k256_cpasync_kernel<kTypeIQ4_XS, 1><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            else        dense_i8_tc_k256_cpasync_kernel<kTypeIQ4_XS, 2><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            return cudaGetLastError() == cudaSuccess;
        }
    }
#endif

    static const int wide_min_t = [] {
        const char* e = std::getenv("STRATA_DENSE_WIDE_MIN_T");
        return (e != nullptr && e[0] != '\0') ? std::atoi(e) : 12;
    }();
    static const int wide_min_n = [] {
        const char* e = std::getenv("STRATA_DENSE_WIDE_MIN_N");
        return (e != nullptr && e[0] != '\0') ? std::atoi(e) : 16384;
    }();
    static const int prefill_min_n = [] {
        const char* e = std::getenv("STRATA_DENSE_PREFILL_MIN_N");
        return (e != nullptr && e[0] != '\0') ? std::atoi(e) : 4096;
    }();
    auto launch = [&](auto type_tag) {
        constexpr int GT = decltype(type_tag)::value;
        static const bool head_wide2 = [] {
            const char* e = std::getenv("STRATA_HEAD_WIDE2");
            return e != nullptr && e[0] == '1';
        }();
#if STRATA_VERIFY_MAX_T > 8
        // REVIEW-NV S9: asked per device (a process-wide answer from the first card left y unwritten on an sm_75 card beside an sm_86 one)
        const bool wide_sm80_ok = [] {
#if defined(__HIPCC__) || defined(STRATA_USE_HIP)
            return false;   // the wide kernel's body is compiled out on HIP (and hip_compat maps no cudaFuncGetAttributes)
#else
            static strata::core::PerDeviceFlag<> flag;
            int dev = 0;
            if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
            return flag.get(dev, [](int) {
                cudaFuncAttributes fa{};
                const bool ok = cudaFuncGetAttributes(&fa, dense_i8_tc_decode_wide_kernel<kTypeQ6_K, 64, 2>) == cudaSuccess &&
                                fa.binaryVersion >= 80 && fa.ptxVersion >= 80;
                if (!ok) (void) cudaGetLastError();
                return ok;
            });
#endif
        }();
        if (T > 32) {
            if constexpr (GT != kTypeIQ3_S) {
                if (head_wide2 && wide_sm80_ok && n_out >= wide_min_n) {
                    const unsigned gw = (unsigned) ((n_out + 63) / 64);
                    dense_i8_tc_decode_wide_kernel<GT, 64, 4><<<dim3(gw, 2u), 128, 0, s>>>(w, xq, y, n_in, n_out, T);
                    return;
                }
            }
            if (n_out >= prefill_min_n) {
                const unsigned gy = (unsigned) std::min<int64_t>(((int64_t) n_out + 63) / 64, 65535LL);
                dense_i8_tc_prefill_kernel<GT><<<dim3(1u, gy), 256, 0, s>>>(
                    w, xq, y, (int64_t) T, (int64_t) n_out, (int64_t) n_in, (int64_t) n_out, 0.0f);
            } else {
                dense_i8_tc_decode_ksplit_kernel<GT, 4><<<dim3(grid, 2u), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
            }
        } else if (wide_min_t > 0 && wide_sm80_ok && T >= wide_min_t && n_out >= wide_min_n && GT != kTypeIQ3_S) {
            if constexpr (GT != kTypeIQ3_S) {
                const unsigned gw = (unsigned) ((n_out + 63) / 64);
                if (T <= 16) dense_i8_tc_decode_wide_kernel<GT, 64, 2><<<gw, 128, 0, s>>>(w, xq, y, n_in, n_out, T);
                else if (T <= 24) dense_i8_tc_decode_wide_kernel<GT, 64, 3><<<gw, 128, 0, s>>>(w, xq, y, n_in, n_out, T);
                else dense_i8_tc_decode_wide_kernel<GT, 64, 4><<<gw, 128, 0, s>>>(w, xq, y, n_in, n_out, T);
            }
        } else
#endif
        if (T <= 8) {
            dense_i8_tc_decode_ksplit_kernel<GT, 1><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        } else if (T <= 16) {
            dense_i8_tc_decode_ksplit_kernel<GT, 2><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        } else if (T <= 24) {
            dense_i8_tc_decode_ksplit_kernel<GT, 3><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        } else if (T <= 32) {
            dense_i8_tc_decode_ksplit_kernel<GT, 4><<<grid, 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        } else {
            dense_i8_tc_decode_ksplit_kernel<GT, 4><<<dim3(grid, 2u), 256, 0, s>>>(w, xq, y, n_in, n_out, T);
        }
    };

    switch (ggml_type) {
        case kTypeQ8_0: launch(std::integral_constant<int, kTypeQ8_0>{}); break;
        case kTypeQ2_K: launch(std::integral_constant<int, kTypeQ2_K>{}); break;
        case kTypeQ3_K: launch(std::integral_constant<int, kTypeQ3_K>{}); break;
        case kTypeQ4_K: launch(std::integral_constant<int, kTypeQ4_K>{}); break;
        case kTypeQ5_K: launch(std::integral_constant<int, kTypeQ5_K>{}); break;
        case kTypeQ6_K: launch(std::integral_constant<int, kTypeQ6_K>{}); break;
        case kTypeIQ3_XXS: launch(std::integral_constant<int, kTypeIQ3_XXS>{}); break;
        case kTypeIQ4_NL: launch(std::integral_constant<int, kTypeIQ4_NL>{}); break;
        case kTypeIQ3_S: launch(std::integral_constant<int, kTypeIQ3_S>{}); break;
        case kTypeIQ4_XS: launch(std::integral_constant<int, kTypeIQ4_XS>{}); break;
        default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
#endif
}


bool dense_i8_tc_mmvq_exact_r97(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                                int n_in, int n_out, int T, void* stream) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
#ifdef STRATA_Q4_LITE
    if (ggml_type == kTypeQ8_0 && native_q8_0_is_inplace(weights)) return false;
#endif
    if (strata::core::kqp_amd_wmma_dense()) {
        if (r97_dense::launch_kqp_exact_hip(ggml_type, weights, x_q8_1, y, n_in, n_out, T, static_cast<cudaStream_t>(stream)))
            return true;
    }
    if (!strata::core::r9700_q4_dense_exact_wmma()) return false;
    return r97_dense::launch_exact_r97(ggml_type, weights, x_q8_1, y, n_in, n_out, T, static_cast<cudaStream_t>(stream));
#else
    (void) ggml_type; (void) weights; (void) x_q8_1; (void) y; (void) n_in; (void) n_out; (void) T; (void) stream;
    return false;
#endif
}

bool dense_i8_tc_mmvq_multi_r97(const DenseI8SegR97* segs, int n_segs, const void* x_q8_1,
                                int n_in, int T, void* stream) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (!strata::core::r9700_q4_dense_wmma()) return false;
    static const bool on = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_DENSE_HFUSE", true);
    if (!on) return false;
    if (segs == nullptr || n_segs < 2 || n_segs > 3 || x_q8_1 == nullptr || stream == nullptr) return false;
    if (T < strata::core::r9700_q4_dense_wmma_min_t() || T > 64) return false;
    if (n_in < 256 || (n_in & 255) != 0) return false;
    static const bool use_t64 = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_DENSE_T64", true);
    if (T > 32 && !use_t64) {
        const auto* xq_all = reinterpret_cast<const Q81Block*>(x_q8_1);
        const size_t x_col_blk = (size_t) (n_in >> 5);
        for (int t0 = 0; t0 < T; t0 += 32) {
            const int nt = (T - t0 > 32) ? 32 : (T - t0);
            DenseI8SegR97 sub[3];
            for (int i = 0; i < n_segs; ++i) {
                sub[i] = segs[i];
                sub[i].out = segs[i].out + (size_t) t0 * (size_t) segs[i].n_out;
            }
            if (!dense_i8_tc_mmvq_multi_r97(sub, n_segs, xq_all + (size_t) t0 * x_col_blk, n_in, nt, stream))
                return false;
        }
        return true;
    }
    r97_dense::MultiSegParamR97 p{};
    p.n_segs = n_segs;
    int total_blk = 0;
    for (int i = 0; i < n_segs; ++i) {
        if (!dense_i8_tc_type_ok(segs[i].ggml_type) || segs[i].weights == nullptr ||
            segs[i].out == nullptr || segs[i].n_out < 16) return false;
#ifdef STRATA_Q4_LITE
        if (segs[i].ggml_type == kTypeQ8_0 && native_q8_0_is_inplace(segs[i].weights)) return false;
#endif
        p.type[i] = segs[i].ggml_type;
        p.w[i] = reinterpret_cast<const uint8_t*>(segs[i].weights);
        p.out[i] = segs[i].out;
        p.n_out[i] = segs[i].n_out;
        total_blk += (segs[i].n_out + 15) / 16;
        p.blk_end[i] = total_blk;
    }
    const auto* xq = reinterpret_cast<const Q81Block*>(x_q8_1);
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    bool all_same = true;
    for (int i = 1; i < n_segs; ++i) {
        if (p.type[i] != p.type[0]) { all_same = false; break; }
    }
    if (all_same) {
        if (T <= 16) {
            switch (p.type[0]) {
                case kTypeQ8_0:   r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeQ8_0, 1>  <<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                case kTypeQ4_K:   r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeQ4_K, 1>  <<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                case kTypeQ5_K:   r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeQ5_K, 1>  <<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                case kTypeQ6_K:   r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeQ6_K, 1>  <<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                case kTypeIQ4_XS: r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeIQ4_XS, 1><<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                default:                     r97_dense::dense_i8_wmma_multi_r97_kernel<1><<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
            }
        } else if (T <= 32) {
            switch (p.type[0]) {
                case kTypeQ8_0:   r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeQ8_0, 2>  <<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                case kTypeQ4_K:   r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeQ4_K, 2>  <<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                case kTypeQ5_K:   r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeQ5_K, 2>  <<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                case kTypeQ6_K:   r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeQ6_K, 2>  <<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                case kTypeIQ4_XS: r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeIQ4_XS, 2><<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                default:                     r97_dense::dense_i8_wmma_multi_r97_kernel<2><<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
            }
        } else {
            switch (p.type[0]) {
                case kTypeQ8_0:   r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeQ8_0, 4>  <<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                case kTypeQ4_K:   r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeQ4_K, 4>  <<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                case kTypeQ5_K:   r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeQ5_K, 4>  <<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                case kTypeQ6_K:   r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeQ6_K, 4>  <<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                case kTypeIQ4_XS: r97_dense::dense_i8_wmma_multi_same_r97_kernel<kTypeIQ4_XS, 4><<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
                default:                     r97_dense::dense_i8_wmma_multi_r97_kernel<4><<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T); break;
            }
        }
    } else if (T <= 16)
        r97_dense::dense_i8_wmma_multi_r97_kernel<1><<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T);
    else if (T <= 32)
        r97_dense::dense_i8_wmma_multi_r97_kernel<2><<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T);
    else
        r97_dense::dense_i8_wmma_multi_r97_kernel<4><<<(unsigned) total_blk, 128u, 0, s>>>(p, xq, n_in, T);
    return cudaGetLastError() == cudaSuccess;
#else
    (void) segs; (void) n_segs; (void) x_q8_1; (void) n_in; (void) T; (void) stream;
    return false;
#endif
}

bool dense_i8_tc_mmvq_pair_exact_r97(int ggml_type, const void* w1, const void* w2, const void* x_q8_1,
                                     float* y1, float* y2, int n_in, int n_out, int T, void* stream) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
#ifdef STRATA_Q4_LITE
    if (ggml_type == kTypeQ8_0 && (native_q8_0_is_inplace(w1) || native_q8_0_is_inplace(w2))) return false;
#endif
    if (strata::core::kqp_amd_wmma_dense()) {
        if (r97_dense::launch_kqp_pair_exact_hip(ggml_type, w1, w2, x_q8_1, y1, y2, n_in, n_out, T, static_cast<cudaStream_t>(stream)))
            return true;
    }
    if (!strata::core::r9700_q4_dense_exact_wmma()) return false;
    return r97_dense::launch_pair_exact_r97(ggml_type, w1, w2, x_q8_1, y1, y2, n_in, n_out, T, static_cast<cudaStream_t>(stream));
#else
    (void) ggml_type; (void) w1; (void) w2; (void) x_q8_1; (void) y1; (void) y2; (void) n_in; (void) n_out; (void) T; (void) stream;
    return false;
#endif
}

