// qsa: R9700 dispatch - prompt_attn_wmma_kernel, the wmma mode/arch env helpers, pa_launch and launch_wmma.

#pragma once

template <bool SPLIT, bool GATE = false, bool RPF = false, int TR = 0, bool OUT_BF16 = false>
__global__ void __launch_bounds__(THREADS) prompt_attn_wmma_kernel(const float* __restrict__ q, QsaAttnPools p,
                                                                   const int32_t* __restrict__ ids,
                                                                   const int32_t* __restrict__ steps, int n_kv_heads,
                                                                   int page_size, float scale_log2,
                                                                   float* __restrict__ attn, int cap,
                                                                   const float* __restrict__ qf = nullptr,
                                                                   uint16_t* __restrict__ o16 = nullptr, int64_t ld16 = 0) {
    prompt_attn_wmma_body<SPLIT, GATE, RPF, TR, OUT_BF16>(q, p, ids, steps, n_kv_heads, page_size, scale_log2, attn, cap, qf, o16, ld16);
}

// gfx12 (RDNA4): on by default on Linux (148-amd; STRATA_HIP_WMMA=0 turns it off; Windows: opt-in with =1 until tested there).  gfx11 (RDNA3 / RDNA3.5): only on request
// (STRATA_HIP_WMMA=1).  STRATA_HIP_WMMA=auto (151-amd) takes the matrix-core kernel on a gfx12 card for a batch of
// STRATA_HIP_WMMA_MIN_Q (64) or more queries and keeps the FP32 kernel for smaller calls.  The output differs from the
// old kernel's in its last bits (FP32-level accuracy, another summation order): teacher-forced KL against the old kernel
// 0.0003 (28 prompts) / 0.0014 (8 long documents) on an R9700.  A launch that fails switches the path off for the rest of
// the process (the caller then runs the FP32 kernel) instead of ending it.
int hip_wmma_mode_env() {   // -1 unset (the arch default), 0 off, 1 forced, 2 auto
    static const int mode = [] {
        const char* e = std::getenv("STRATA_HIP_WMMA");
        if (e == nullptr || e[0] == '\0') return -1;
        if (e[0] == '1') return 1;
        if (!std::strcmp(e, "auto")) return 2;
        return 0;
    }();
    return mode;
}
std::atomic<bool> g_wmma_failed{false};
// STRATA_HALO_Q4=1 (the Strix Halo switch, OFF by default; STRATA_HALO_Q4_EXACT=1 its exact form): 0 off, 1 exact, 2 fast
// for device `dev`.  Only a real Strix Halo answers non-zero: gcnArchName gfx1151, 40 compute units and
// hipDeviceAttributeIntegrated == 1.  The same rule as q4lite/q4_halo.hpp, kept local so the shared kernels need no
// q4lite header.  The fast form takes the gfx11 matrix-core prompt attention below (another summation order than the
// FP32 kernel: FP32-level, not bitwise); the exact form keeps the FP32 kernel.  A STRATA_HIP_WMMA the user set wins.
int pa_halo_mode(int dev) {
    static const int env = [] {
        const char* e = std::getenv("STRATA_HALO_Q4");
        if (e != nullptr && e[0] != '\0' && !strata::core::halo_env_truthy(e)) return 0;
        const char* x = std::getenv("STRATA_HALO_Q4_EXACT");
        return strata::core::halo_env_truthy(x) ? 1 : 2;
    }();
    if (env == 0 || dev < 0 || dev >= 64) return 0;
    static int ok[64] = {};   // per device: 0 unknown, 1 Strix Halo, 2 not
    if (ok[dev] == 0) {
        hipDeviceProp_t p{};
        int integ = 0;
        const bool got = hipGetDeviceProperties(&p, dev) == hipSuccess && hipDeviceGetAttribute(&integ, hipDeviceAttributeIntegrated, dev) == hipSuccess;
        (void) hipGetLastError();
        ok[dev] = got && strata::kernels::gfx_arch_is_gfx1151(p.gcnArchName) && (p.multiProcessorCount == 20 || p.multiProcessorCount == 40) && integ == 1 ? 1 : 2;
#if defined(STRATA_HIP_GFX1150)
        if (got && integ == 1 && strata::kernels::gfx_arch_is(p.gcnArchName, "gfx1150")) ok[dev] = 1;   // Strix Point (890M / 880M)
#endif
        if (ok[dev] == 1 && env == 2)
            std::fprintf(stderr, "strata: STRATA_HALO_Q4: the prompt attention on matrix cores (int8 K/V) on the Strix Halo (%s, fast form)\n", p.gcnArchName);
    }
    return ok[dev] == 1 ? env : 0;
}
// the device's class: 1 gfx11 matrix-core part, 2 gfx12 (RDNA4), 3 anything else
int hip_wmma_arch(int dev) {
    static int arch[64] = {};
    if (dev < 0 || dev >= 64) return 3;
    if (arch[dev] == 0) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, dev) != hipSuccess) { (void) hipGetLastError(); return 3; }
        arch[dev] = std::strncmp(prop.gcnArchName, "gfx12", 5) == 0 ? 2
                    : strata::kernels::gfx_arch_is_gfx11_wmma(prop.gcnArchName) ? 1 : 3;
        const int mode = hip_wmma_mode_env();
        const bool arch_fast = strata::core::q4_arch_fast();
        static bool told = false;
        if (!told && (mode >= 1 || arch[dev] == 2 || (arch_fast && arch[dev] == 1))) {
            told = true;
            const bool on = (arch[dev] == 2 && (mode >= 1 || STRATA_PA_GFX12_DEFAULT || (mode < 0 && arch_fast))) ||
                            (arch[dev] == 1 && (mode >= 1 || (mode < 0 && arch_fast)));
            if (mode >= 1 || on)
                std::fprintf(stderr, "strata: %sthe prompt attention on matrix cores %s (%s)%s\n", mode >= 1 ? "STRATA_HIP_WMMA: " : "",
                             !on ? "unavailable" : ((mode == 2 || (mode < 0 && arch_fast && !(arch[dev] == 2 && STRATA_PA_GFX12_DEFAULT))) ? "chosen per call" : "on"),
                             prop.gcnArchName,
                             mode >= 1 ? "" : " by default; STRATA_HIP_WMMA=0 turns it off");
            else
                std::fprintf(stderr, "strata: the prompt attention on matrix cores is off by default on Windows (opt-in until tested on Windows); "
                                     "STRATA_HIP_WMMA=1 turns it on (%s)\n", prop.gcnArchName);
        }
    }
    return arch[dev];
}
// auto: where the matrix-core kernel beats the FP32 one (gfx12 RDNA4; also gfx11 RDNA3 / gfx1151 Strix Halo under STRATA_HIP_WMMA=auto or STRATA_Q4_ARCH=1 fast).
bool hip_wmma_auto_pick(int arch, int64_t n_q, int64_t cap) {
    if (arch != 1 && arch != 2) return false;
    if (arch == 1 && hip_wmma_mode_env() != 2 && !strata::core::q4_arch_fast()) return false;
    static const int64_t min_q = [] { const char* e = std::getenv("STRATA_HIP_WMMA_MIN_Q"); return e ? (int64_t) std::atoll(e) : (int64_t) 64; }();
    static const int64_t min_cap = [] { const char* e = std::getenv("STRATA_HIP_WMMA_MIN_CAP"); return e ? (int64_t) std::atoll(e) : (int64_t) 0; }();
    return n_q >= min_q && cap >= min_cap;
}
bool hip_wmma_usable(int64_t n_q, int64_t cap) {
    const int mode = hip_wmma_mode_env();
    if (mode == 0 || g_wmma_failed.load(std::memory_order_relaxed)) return false;
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) { (void) hipGetLastError(); return false; }
    const int arch = hip_wmma_arch(dev);
    if (arch == 3) return false;
    if (mode == 1) return true;
    if (mode == 2) return hip_wmma_auto_pick(arch, n_q, cap);
    if (arch == 1 && pa_halo_mode(dev) == 2) return true;   // STRATA_HALO_Q4 fast form, Strix Halo only (switch off: false, the old rule below)
    if (arch == 2 && STRATA_PA_GFX12_DEFAULT) return true;   // unset: the gfx12 default (Linux; Windows is opt-in until tested there)
    if (strata::core::q4_arch_fast()) return hip_wmma_auto_pick(arch, n_q, cap);   // STRATA_Q4_ARCH=1 fast: auto-pick on gfx11 / gfx1151 and Windows gfx12
    return false;
}

// STRATA_PA_TRIM (0 off, 1 padding rows out of LDS, 2 also 72-byte V rows; default PA_TRIM_DEFAULT) and STRATA_PA_RPF (0/1; default on):
// the kernel's LDS and load-order variants.  The same arithmetic in the same order: the output bits are the same (the
// checksum of hip_prompt_attn_wmma is equal across them), only the blocks resident a WGP and the load timing change.
constexpr int PA_TRIM_DEFAULT = 2;
template <bool SPLIT, bool GATE>
void pa_launch(dim3 grid, cudaStream_t st, const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
               int n_kv_heads, int page_size, float scale_log2, float* attn, int cap, const float* qf, uint16_t* o16, int64_t ld16) {
    static const int trim = [] { const char* e = std::getenv("STRATA_PA_TRIM"); return e != nullptr && e[0] != '\0' ? std::atoi(e) : PA_TRIM_DEFAULT; }();
    static const bool rpf = [] { const char* e = std::getenv("STRATA_PA_RPF"); return !(e != nullptr && e[0] == '0'); }();
#define STRATA_PA_L(R, T) prompt_attn_wmma_kernel<SPLIT, GATE, R, T><<<grid, THREADS, 0, st>>>(q, pools, ids, steps, n_kv_heads, page_size, scale_log2, attn, cap, qf, o16, ld16)
    static const bool r97_pipe_sub = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_PA_PIPE", true);
    static const bool r97_5cta_sub = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_PA_5CTA", false);
    static const bool r97_vtr_sub = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_PA_VTR", false);
    bool use_tr5 = false, use_tr4 = false, use_tr3 = false;
    if (trim >= 2 && (r97_pipe_sub || r97_5cta_sub || r97_vtr_sub)) {
        int dev = 0;
        if (hipGetDevice(&dev) == hipSuccess && strata::core::r9700_pf_active(dev)) {
            use_tr5 = r97_pipe_sub;
            use_tr4 = !use_tr5 && r97_5cta_sub;
            use_tr3 = !use_tr5 && !use_tr4 && r97_vtr_sub;
        } else (void) hipGetLastError();
    }
    if (use_tr5) { if (rpf) STRATA_PA_L(true, 5); else STRATA_PA_L(false, 5); }
    else if (use_tr4) { if (rpf) STRATA_PA_L(true, 4); else STRATA_PA_L(false, 4); }
    else if (use_tr3) { if (rpf) STRATA_PA_L(true, 3); else STRATA_PA_L(false, 3); }
    else if (trim >= 2) { if (rpf) STRATA_PA_L(true, 2); else STRATA_PA_L(false, 2); }
    else if (trim == 1) { if (rpf) STRATA_PA_L(true, 1); else STRATA_PA_L(false, 1); }
    else { if (rpf) STRATA_PA_L(true, 0); else STRATA_PA_L(false, 0); }
#undef STRATA_PA_L
}

bool launch_wmma(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps, int64_t cap,
                 const QsaShapes& s, float* attn, int64_t n_q, cudaStream_t st, const float* gate_qf = nullptr,
                 uint16_t* gate_o16 = nullptr, int64_t gate_ld = 0, bool* out_bf16 = nullptr) {
    {   // STRATA_QSA_STAT=1 (diagnostic): how much consecutive queries' selections overlap (the row-union attention's sharing factor)
        static const bool stat_on = std::getenv("STRATA_QSA_STAT") != nullptr;
        static int stat_calls = 0;
        if (stat_on && n_q >= 2048 && stat_calls < 4) {
            ++stat_calls;
            cudaStreamSynchronize(st);
            std::vector<int32_t> h((size_t) (n_q * cap)), hs((size_t) (n_q * kStepCount));
            cudaMemcpy(h.data(), ids, h.size() * 4, cudaMemcpyDeviceToHost);
            cudaMemcpy(hs.data(), steps, hs.size() * 4, cudaMemcpyDeviceToHost);
            for (int R : {4, 8, 16, 32}) {
                double mean_n = 0, mean_u = 0; int64_t groups = 0;
                for (int64_t g0 = n_q / 2; g0 + R <= n_q; g0 += 4 * R) {   // the second half of the chunk (longer contexts)
                    std::vector<int32_t> all;
                    int64_t sum_n = 0;
                    for (int r = 0; r < R; ++r) {
                        const int n = hs[(size_t) (g0 + r) * kStepCount + kStepWidth];
                        sum_n += n;
                        all.insert(all.end(), h.begin() + (size_t) (g0 + r) * cap, h.begin() + (size_t) (g0 + r) * cap + n);
                    }
                    std::sort(all.begin(), all.end());
                    const int64_t u = std::unique(all.begin(), all.end()) - all.begin();
                    mean_n += (double) sum_n / R; mean_u += (double) u; ++groups;
                }
                if (groups) std::fprintf(stderr, "strata qsa stat: call %d n_q %lld cap %lld rows/group %d: mean selection %.0f, mean union %.0f (x%.2f; K/V reads per row %.2fx lower)\n",
                                         stat_calls, (long long) n_q, (long long) cap, R, mean_n / groups, mean_u / groups, mean_u / mean_n, R * mean_n / mean_u);
            }
        }
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    // STRATA_PA_FAST unset on a Strix Halo with STRATA_HALO_Q4 in its fast form: the single-FP16 q / p kernel (SPLIT = false), as
    // the GGUF engine's gfx1151 prompt set runs it; STRATA_HALO_Q4_PA_FAST=0 keeps the hi + lo split.  A STRATA_PA_FAST the user
    // set wins; with the Halo switch off nothing changes.
    static const int pa_fast_env = [] { const char* e = std::getenv("STRATA_PA_FAST"); return e == nullptr || e[0] == '\0' ? -1 : (e[0] == '1' ? 1 : 0); }();
    static const bool halo_pa_fast_sub = [] { const char* e = std::getenv("STRATA_HALO_Q4_PA_FAST"); return !(e != nullptr && e[0] == '0'); }();
    bool halo_fast = false;
    if (pa_fast_env < 0 && halo_pa_fast_sub) {
        int dev = 0;
        if (hipGetDevice(&dev) == hipSuccess) halo_fast = pa_halo_mode(dev) == 2;
        else (void) hipGetLastError();
    }
    static const bool r9700_pa_fast_sub = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_PA_FAST", true);
    bool r9700_fast = false;
    if (pa_fast_env < 0 && r9700_pa_fast_sub) {
        int dev = 0;
        if (hipGetDevice(&dev) == hipSuccess) r9700_fast = strata::core::r9700_pf_fast(dev);
        else (void) hipGetLastError();
    }
    static const bool r9700_pa_q2_sub = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_PA_Q2", false);
    bool r9700_q2 = false;
    if (r9700_pa_q2_sub && G == 8 && n_q >= 2) {
        int dev = 0;
        if (hipGetDevice(&dev) == hipSuccess) r9700_q2 = strata::core::r9700_pf_fast(dev);
        else (void) hipGetLastError();
    }
    static const bool r9700_pa_iu8_sub = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_PA_IU8", false);
    static const bool r9700_pa_iu8_qsplit = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_PA_IU8_QSPLIT", false);
    static const bool r9700_pa_bf16_sub = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_W16_BF16", false);
    static const int64_t min_t_iu8 = [] { const char* e = std::getenv("STRATA_PF_SWITCH_MIN_T"); return e ? (int64_t) std::atoll(e) : (int64_t) 0; }();
    const bool fast_top = pa_fast_env == 1 || halo_fast || r9700_fast;
    bool r9700_iu8 = false;
    if (r9700_pa_iu8_sub && !r9700_q2 && fast_top && n_q >= min_t_iu8 && G == 8) {
        int dev = 0;
        if (hipGetDevice(&dev) == hipSuccess) r9700_iu8 = strata::core::r9700_pf_fast(dev) && hip_wmma_arch(dev) == 2;
        else (void) hipGetLastError();
    }
    bool r9700_tr5_bf16 = false;
    if (!r9700_iu8 && !r9700_q2 && fast_top && n_q >= min_t_iu8 && (gate_qf != nullptr) && (out_bf16 != nullptr) && r9700_pa_bf16_sub) {
        int dev = 0;
        if (hipGetDevice(&dev) == hipSuccess) r9700_tr5_bf16 = strata::core::r9700_pf_fast(dev) && hip_wmma_arch(dev) == 2;
        else (void) hipGetLastError();
    }
    const bool do_bf16 = (r9700_iu8 && (gate_qf != nullptr) && (out_bf16 != nullptr) && r9700_pa_bf16_sub) || r9700_tr5_bf16;
    for (int64_t q0 = 0; q0 < n_q; q0 += 65534) {
        const int64_t nb = n_q - q0 < 65534 ? n_q - q0 : 65534;
        const bool fast = fast_top;
        static const int64_t min_t = [] { const char* e = std::getenv("STRATA_PF_SWITCH_MIN_T"); return e ? (int64_t) std::atoll(e) : (int64_t) 0; }();
        const float* qq = q + q0 * s.n_head * HD;
        const int32_t* idq = ids + q0 * cap;
        const int32_t* stq = steps + q0 * kStepCount;
        if (r9700_iu8) {
            const dim3 grid_i8((unsigned) nb, (unsigned) s.n_head_kv);
            if (gate_qf != nullptr) {
                const float* qfq = gate_qf + (size_t) q0 * s.n_head * 2 * HD;
                uint16_t* oq = gate_o16 + (size_t) q0 * gate_ld;
                if (do_bf16) {
                    if (r9700_pa_iu8_qsplit)
                        prompt_attn_wmma_iu8_r9700_kernel<true, true, true><<<grid_i8, THREADS, 0, st>>>(qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, nullptr, (int) cap, qfq, oq, gate_ld);
                    else
                        prompt_attn_wmma_iu8_r9700_kernel<true, true, false><<<grid_i8, THREADS, 0, st>>>(qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, nullptr, (int) cap, qfq, oq, gate_ld);
                } else {
                    if (r9700_pa_iu8_qsplit)
                        prompt_attn_wmma_iu8_r9700_kernel<true, false, true><<<grid_i8, THREADS, 0, st>>>(qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, nullptr, (int) cap, qfq, oq, gate_ld);
                    else
                        prompt_attn_wmma_iu8_r9700_kernel<true, false, false><<<grid_i8, THREADS, 0, st>>>(qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, nullptr, (int) cap, qfq, oq, gate_ld);
                }
            } else {
                if (r9700_pa_iu8_qsplit)
                    prompt_attn_wmma_iu8_r9700_kernel<false, false, true><<<grid_i8, THREADS, 0, st>>>(qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap, nullptr, nullptr, 0);
                else
                    prompt_attn_wmma_iu8_r9700_kernel<false, false, false><<<grid_i8, THREADS, 0, st>>>(qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap, nullptr, nullptr, 0);
            }
            continue;
        }
        if (r9700_q2) {
            const dim3 grid2((unsigned) ((nb + 1) / 2), (unsigned) s.n_head_kv);
            if (gate_qf != nullptr) {
                const float* qfq = gate_qf + (size_t) q0 * s.n_head * 2 * HD;
                uint16_t* o16q = gate_o16 + (size_t) q0 * gate_ld;
                if (fast && n_q >= min_t)
                    prompt_attn_wmma_q2_r9700_kernel<false, true><<<grid2, THREADS, 0, st>>>(qq, pools, idq, stq, (int) nb, (int) s.n_head_kv, (int) s.page_size, scale_log2, nullptr, (int) cap, qfq, o16q, gate_ld);
                else
                    prompt_attn_wmma_q2_r9700_kernel<true, true><<<grid2, THREADS, 0, st>>>(qq, pools, idq, stq, (int) nb, (int) s.n_head_kv, (int) s.page_size, scale_log2, nullptr, (int) cap, qfq, o16q, gate_ld);
            } else if (fast && n_q >= min_t) {
                prompt_attn_wmma_q2_r9700_kernel<false, false><<<grid2, THREADS, 0, st>>>(qq, pools, idq, stq, (int) nb, (int) s.n_head_kv, (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap, nullptr, nullptr, 0);
            } else {
                prompt_attn_wmma_q2_r9700_kernel<true, false><<<grid2, THREADS, 0, st>>>(qq, pools, idq, stq, (int) nb, (int) s.n_head_kv, (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap, nullptr, nullptr, 0);
            }
            continue;
        }
        const dim3 grid((unsigned) nb, (unsigned) s.n_head_kv);
        if (gate_qf != nullptr) {   // STRATA_QSA_FUSE_GATE: the gated FP16 image straight from the epilogue (the same SPLIT choice)
            const float* qfq = gate_qf + (size_t) q0 * s.n_head * 2 * HD;
            uint16_t* o16q = gate_o16 + (size_t) q0 * gate_ld;
            if (r9700_tr5_bf16)
                prompt_attn_wmma_kernel<false, true, true, 5, true><<<grid, THREADS, 0, st>>>(qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, nullptr, (int) cap, qfq, o16q, gate_ld);
            else if (fast && n_q >= min_t)
                pa_launch<false, true>(grid, st, qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, nullptr, (int) cap, qfq, o16q, gate_ld);
            else
                pa_launch<true, true>(grid, st, qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, nullptr, (int) cap, qfq, o16q, gate_ld);
        } else if (fast && n_q >= min_t)
            pa_launch<false, false>(grid, st, qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap, nullptr, nullptr, 0);
        else
            pa_launch<true, false>(grid, st, qq, pools, idq, stq, (int) s.n_head_kv, (int) s.page_size, scale_log2, attn + q0 * s.n_head * HD, (int) cap, nullptr, nullptr, 0);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_batch (wmma): %s; the FP32 prompt attention runs from here on\n", cudaGetErrorString(e));
        g_wmma_failed.store(true);
        return false;
    }
    if (do_bf16 && out_bf16) *out_bf16 = true;
    return true;
}

