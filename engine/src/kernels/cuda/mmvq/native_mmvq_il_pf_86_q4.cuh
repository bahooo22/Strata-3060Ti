// mmvq: native_mmvq_il_pf_86_q4.cuh - il_pf_86_q4

#pragma once

int il_pf_86_q4(int type, int ncols, int n_out) {
    if (!strata::core::q4_opt_enabled()) return 0;
    static const bool env = [] { const char* v = std::getenv("STRATA_MMVQ_IL_86Q"); return v != nullptr && std::atoi(v) != 0; }();
    static const bool wide = il_env_on("STRATA_MMVQ_IL_WIDE");
    if (!env || g_tune_rows != 0 || il_pf_env() >= 0 || (ncols > 4 && !wide) || ncols < 2 || ncols > 8 || il_cc() != 86) return 0;
    for (const IlEnvRow& e : il_env_rows())   // a STRATA_MMVQ_IL_ROWS cell wins
        if (e.type == type && e.ncols == ncols) return 0;
    const int cls = n_out < 2048 ? 0 : n_out < 4096 ? 1 : n_out < 8192 ? 2 : n_out < 12288 ? 3 : 4;
    if (ncols > 4) {
        for (const IlPf58& t : kIlPf58_86_q4)
            if (t.type == type) return t.v[ncols - 5][cls];
        return 0;
    }
    for (const IlPf& t : kIlPf_86_q4)
        if (t.type == type) return t.v[ncols - 2][cls];
    return 0;
}
bool il_pf_default_on(int type, int ncols) {
    if (g_tune_rows != 0) return false;
    const int cc = il_cc();
#ifdef STRATA_Q4_LITE
    if (cc == 75) {
        if (!sm75_il_pf_on() || strata::qwen_defaults_026()) return false;
        for (const IlEnvRow& e : il_env_rows())
            if (e.type == type && e.ncols == ncols) return false;
        return true;
    }
#endif
    if (cc == 121) {
        if (strata::qwen_defaults_026()) return false;
        for (const IlEnvRow& e : il_env_rows())
            if (e.type == type && e.ncols == ncols) return false;
        return true;
    }
#ifdef STRATA_RTX30_CUDA
    if (cc == 861) {
        if (!strata::core::rtx30_q4_env_sub("STRATA_RTX30_Q4_MMVQ_PF", true)) return false;
        for (const IlEnvRow& e : il_env_rows())
            if (e.type == type && e.ncols == ncols) return false;
        return type == 14;   // Q6_K pf3 only (0-ULP bitwise equal, measured -16% to -44% on sm_86)
    }
#endif  // STRATA_RTX30_CUDA
    if (cc != 1201 || strata::qwen_defaults_026() || !strata::sm120_series() || !strata::nv8211_current()) return false;
    static const bool own120 = il_env_on("STRATA_MMVQ_IL_120");
    if (!own120) return false;
    for (const IlEnvRow& e : il_env_rows())
        if (e.type == type && e.ncols == ncols) return false;
    return true;
}
}  // namespace
void native_mmvq_il_tune(int rows) { g_tune_rows = rows; }
void native_mmvq_il_pf(int pf) { g_il_pf = pf; }
bool native_mmvq_set_q8_unroll(int on) {
#if !defined(__HIPCC__)
    g_q8v_force = on;
    return q8_v70_on() && !s26_tsum_on();
#else
    (void) on;
    return false;
#endif
}

namespace {
// sm_80 and newer (measured on sm_86 and sm_120), Volta (sm_70) and Pascal (sm_60, sm_61), each with its own table
// above; Turing keeps native_mmvq's kernels unless STRATA_SM75_PERF=1 (kIlRows_75)
// Volta (PR 1401): opt-in with STRATA_SM70_TABLE=1 until the author confirms on a V100 with the final code
bool sm70_opt_in() { const char* v = std::getenv("STRATA_SM70_TABLE"); return v != nullptr && std::atoi(v) != 0; }
// Pascal (sm_60, GP100): the same interleaved kernels (bitwise equal to native_mmvq's, mmvq_il_parity), its own table
// kIlRows_60.  STRATA_SM60_TABLE=0 keeps native_mmvq's kernels on a P100; any other value (or unset) uses the table.
// STRATA_SM75_IL=0 / 1 forces the table off / on; unset it follows STRATA_SM75_PERF=1 (Turing only)
bool sm75_il_on(int major, int minor) { return strata::sm75_switch("STRATA_SM75_IL", major, minor); }
bool sm60_table_on() { const char* v = std::getenv("STRATA_SM60_TABLE"); return v == nullptr || std::atoi(v) != 0; }
// Pascal (sm_61: Tesla P40 / P4, GTX 10 series; native dp4a): the same interleaved kernels (bitwise equal to
// native_mmvq's, mmvq_il_parity), its own table kIlRows_61.  STRATA_SM61_TABLE=0 keeps native_mmvq's kernels.
bool sm61_table_on() { const char* v = std::getenv("STRATA_SM61_TABLE"); return v == nullptr || std::atoi(v) != 0; }
bool il_arch_ok() {
#if defined(__HIPCC__)
    static const bool opt = [] {
        const char* v = std::getenv("STRATA_HIP_MMVQ_IL");
        return v != nullptr && std::atoi(v) != 0;
    }();
    if (!opt) return false;
    static int ok[16] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    if (ok[dev] == 0) {
        cudaDeviceProp p;
        ok[dev] = (cudaGetDeviceProperties(&p, dev) == cudaSuccess && p.warpSize == 32) ? 1 : -1;
    }
    return ok[dev] > 0;
#else
    static int ok[16] = {};   // 0 unknown, 1 yes, -1 no, by device ordinal
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    if (ok[dev] == 0) {
        int major = 0;
        int minor = 0;
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        ok[dev] = (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                   (major >= 8 || (major == 7 && minor < 5 && sm70_opt_in()) || (major == 7 && minor == 5 && sm75_il_on(major, minor)) ||
                    (major == 6 && minor == 0 && sm60_table_on()) || (major == 6 && minor == 1 && sm61_table_on()))) ? 1 : -1;
    }
    return ok[dev] > 0;
#endif
}
#if defined(STRATA_Q4_LITE) && !defined(__HIPCC__)
// When the opt-in STRATA_AD102_B6_EXTRA=1 is enabled on AD102 (with STRATA_AD102_OPT=1 and B6 rows mode),
// let ad102_b6_kernel take its matched Qwen4 shapes instead of being shadowed by kIlRows_89 / kIlRows58_89
// (measured on 46/48-SM RTX 4070/4080), avoiding the redundant native_q8_1_interleave launch.
bool ad102_b6_extra_takes(int type, int ncols, int n_out) {
    static const bool extra_env = [] {
        const char* v = std::getenv("STRATA_AD102_B6_EXTRA");
        return v != nullptr && std::strcmp(v, "1") == 0;
    }();
    if (!extra_env || !strata::core::q4_opt_enabled() || (b6_rows_mode() != 1 && b6_rows_mode() != 2) || !ad102_b6_on()) return false;
    const bool q6 = (type == 14);
    const bool other = (type == 13 || type == 12 || type == 23);
    if (!q6 && !other) return false;
    if (!(ncols == 2 || ncols == 3 || ncols == 4 || ncols == 5 || ncols == 6 || ncols == 8)) return false;
    return q6 ? (n_out == 248320) : (n_out == 2048 || n_out == 4096 || n_out == 8192);
}
#endif
}  // namespace

bool native_mmvq_il_supported(int ggml_type, int ncols, int n_out) {
    if (ncols < 1 || ncols > 8 || !g_multi_exact || !il_arch_ok()) return false;
    // When coalesced INT8 Tensor Core dense GEMM covers this shape (T >= min_t, n_out >= 1024), decline native_mmvq_il
    // so callers skip the redundant q8_1_interleave launch and dispatch straight into dense_i8_tc_mmvq via native_mmvq.
    if (g_tune_rows == 0 && n_out >= 256 && ncols >= dense_i8_tc_min_t() && ncols <= 64 &&
        dense_i8_tc_type_ok(ggml_type) && dense_i8_tc_decode_enabled() &&
        dense_i8_tc_q8_only_allow(ggml_type, n_out, ncols)) {
        return false;
    }
#if defined(STRATA_Q4_LITE) && !defined(__HIPCC__)
    if (g_tune_rows == 0 && ad102_b6_extra_takes(ggml_type, ncols, n_out)) {
        return false;
    }
#endif
    return (g_tune_rows ? g_tune_rows : il_rows(ggml_type, ncols, n_out)) != 0 &&
           (ggml_type == 23 || ggml_type == 12 || ggml_type == 13 || ggml_type == 14 || ggml_type == 11);
}

