// dflash2: the CUDA-only environment helpers (own CUDA-only guard) - df2_current_dev, the TC/split/kv-fuse env gates and df2_kv_fuse_supported.

#pragma once

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
bool df2_current_dev(int& dev) {
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

bool df2_dev_is_sm80_plus(int dev) {
    static strata::core::PerDeviceFlag<> sm80_dev;
    return sm80_dev.get(dev, [](int d) {
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, d) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (strata::cc_major_of(major) < 8) return false;
        cudaFuncAttributes fa{};
        // REVIEW-NV S3: ptxVersion too - a compute_75 PTX JIT-compiled for an sm_80 card reports binaryVersion 80 but holds the (void) stubs
        if (cudaFuncGetAttributes(&fa, attn_part_tc_kernel<false>) != cudaSuccess || fa.binaryVersion < 80 || fa.ptxVersion < 80) {
            (void) cudaGetLastError();
            return false;
        }
        return true;
    });
}

bool df2_attn_tc_env_ok() {
    static const bool ok = [] {
        if (const char* e = std::getenv("STRATA_DF2_ATTN_TC"); e && e[0] == '0') return false;
        return true;
    }();
    return ok;
}

bool df2_dev_is_sm120(int dev) {
    if (strata::qwen_defaults_026() || !strata::sm120_series()) return false;
    static strata::core::PerDeviceFlag<> sm120_dev;
    return sm120_dev.get(dev, [](int d) {
        int maj = 0, mnr = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) != cudaSuccess ||
            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, d) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return strata::is_sm120(maj, mnr) && strata::nv8211_device(d);   // a #8211 part: opt-in, strata/core/nv8211.hpp
    });
}

bool df2_dev_is_sm120_hw(int dev) {
    static strata::core::PerDeviceFlag<> sm120_hw;
    return sm120_hw.get(dev, [](int d) {
        int maj = 0, mnr = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) != cudaSuccess ||
            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, d) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return strata::is_sm120(maj, mnr);   // strictly sm_120 (RTX 50 / PRO Blackwell); excludes sm_86, sm_89, sm_121
    });
}

bool df2_sm120_gemm_opt_on() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DF2_SM120_GEMM");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

#ifdef STRATA_Q4_LITE
bool df2_dev_is_sm89_hw(int dev) {
    static strata::core::PerDeviceFlag<> sm89_hw;
    return sm89_hw.get(dev, [](int d) {
        int maj = 0, mnr = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) != cudaSuccess ||
            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, d) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        return strata::cc_of(maj, mnr) == 89;
    });
}

bool df2_sm89_gemm_opt_on() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DF2_SM89_GEMM");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}
#endif

bool df2_attn_split_opt_on() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DF2_ATTN_SPLIT");
        return e != nullptr && e[0] == '1';
    }();
    return on;
}

bool df2_kv_fuse_opt_on() {
    static const bool on = [] {
        const char* e = std::getenv("STRATA_DF2_KV_FUSE");
        if (e != nullptr && e[0] != '\0') return e[0] == '1';
        const char* wc = std::getenv("STRATA_DF2_WIDE_COMMIT_GRAPH");
        if (wc != nullptr && wc[0] == '1' && wc[1] == '\0') return true;
        return strata::core::kqp_cuda_active();
    }();
    return on;
}
#endif
