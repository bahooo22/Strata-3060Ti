// qsa: public prompt API - qsa_prompt_attn_set_imma, the matrix-core gates, qsa_prompt_attn_batch_gated and qsa_prompt_attn_batch.

#pragma once

void qsa_prompt_attn_set_imma(int on) { g_pa_imma = on < 0 ? -1 : (on ? 1 : 0); }

namespace {
// Parity-only GPU reference matching prefill's gate_attn_kernel (kernels.cu:4227) bit-for-bit.
__global__ void qsa_gate_attn_ref_kernel(const float* __restrict__ a, const float* __restrict__ qf,
                                         uint16_t* __restrict__ o16, int64_t n, int64_t n_head,
                                         int64_t head_dim, int64_t ld16) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int64_t width = n_head * head_dim;
    const int64_t qf_off = (i / head_dim) * (2 * head_dim) + head_dim + (i % head_dim);
    const int64_t o_off = (i / width) * ld16 + (i % width);
    const float gate = qf[qf_off];
    o16[o_off] = __half_as_ushort(__float2half_rn(a[i] * (1.0f / (1.0f + expf(-gate)))));
}
}  // namespace

void qsa_prompt_attn_gate_ref_for_parity(const float* a, const float* qf, uint16_t* o16,
                                         int64_t nq, int64_t n_head, int64_t head_dim,
                                         int64_t ld16, void* stream) {
    const int64_t n = nq * n_head * head_dim;
    if (n <= 0) return;
    const unsigned blocks = (unsigned) ((n + 255) / 256);
    qsa_gate_attn_ref_kernel<<<blocks, 256, 0, (cudaStream_t) stream>>>(a, qf, o16, n, n_head, head_dim, ld16);
}

bool qsa_prompt_attn_matrix_cores_requested() {
#if defined(__HIPCC__)
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) { (void) hipGetLastError(); return false; }
    const int mode = hip_wmma_mode_env(), arch = hip_wmma_arch(dev);
    return mode != 0 && arch != 3 && !g_wmma_failed.load(std::memory_order_relaxed) &&
           (mode >= 1 || (arch == 2 && STRATA_PA_GFX12_DEFAULT) || (arch == 1 && pa_halo_mode(dev) == 2) ||
            (mode < 0 && strata::core::q4_arch_fast()));
#else
    return false;
#endif
}

bool qsa_prompt_attn_matrix_cores_gfx12() {
#if defined(__HIPCC__)
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) { (void) hipGetLastError(); return false; }
    return qsa_prompt_attn_matrix_cores_requested() && hip_wmma_arch(dev) == 2;
#else
    return false;
#endif
}

bool qsa_hip_wmma_active() { return qsa_prompt_attn_matrix_cores_requested(); }

bool qsa_prompt_attn_batch_gated(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                                 int64_t cap, const QsaShapes& s, const float* qf, uint16_t* o16, int64_t ld16, int64_t n_q,
                                 void* stream, bool* out_bf16) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (n_q <= 0 || qf == nullptr || o16 == nullptr || ld16 < s.n_head * HD) return false;
    if (!qsa_pools_fp8(pools) && pools.k_q != nullptr && pools.v_q != nullptr && pools.k_scale != nullptr && pools.v_scale != nullptr &&
        pools.k_q4 == nullptr && pools.v_q4 == nullptr && s.head_dim == HD && s.n_head == (int64_t) G * s.n_head_kv &&
        cap > 0 && ids && steps && pools.page_table && hip_wmma_usable(n_q, cap))
        return launch_wmma(q, pools, ids, steps, cap, s, nullptr, n_q, (cudaStream_t) stream, qf, o16, ld16, out_bf16);
#elif !defined(__HIPCC__)
    if constexpr (G == 8) {
        if (n_q <= 0 || qf == nullptr || o16 == nullptr || ld16 < s.n_head * HD) return false;
        if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !ids || !steps || !pools.page_table)
            return false;
        if (pools.k_pool != nullptr && pools.v_pool != nullptr && pools.k_q == nullptr && pools.k_q4 == nullptr &&
            pools.v_q4 == nullptr && !qsa_pools_fp8(pools)) {
            const int mode = pa_v3_mode();
            if (mode > 0 && pa_device_cc_v3() >= 80) {
                cudaStream_t st = (cudaStream_t) stream;
                if (mode == 2) return launch_fp16_v3<true, false>(q, pools, ids, steps, cap, s, nullptr, n_q, st, qf, o16, ld16);
                return launch_fp16_v3<true, true>(q, pools, ids, steps, cap, s, nullptr, n_q, st, qf, o16, ld16);
            }
        }
        if (pools.k_q != nullptr && pools.v_q != nullptr && pools.k_scale != nullptr && pools.v_scale != nullptr &&
            pools.k_q4 == nullptr && pools.v_q4 == nullptr && !qsa_pools_fp8(pools)) {
#ifdef STRATA_RTX30_CUDA
            static const int p2_env = [] { const char* v = std::getenv("STRATA_PROMPT_ATTN_P2"); return (v && v[0]) ? std::atoi(v) : -1; }();
            const int p2_mode = p2_env >= 0 ? p2_env : (strata::prefill::rtx30_q4_pf_exp() ? 3 : 0);
#else  // not STRATA_RTX30_CUDA: the base text
            static const int p2_mode = [] { const char* v = std::getenv("STRATA_PROMPT_ATTN_P2"); return v ? std::atoi(v) : 0; }();
#endif  // STRATA_RTX30_CUDA
            static const bool i8_gated_on = [] {
                const char* v = std::getenv("STRATA_PA_I8_GATED");
                return v != nullptr && v[0] == '1';
            }();
            if (i8_gated_on && p2_mode == 0 && pa_device_cc_v3() >= 80) {
                cudaStream_t st = (cudaStream_t) stream;
#if defined(STRATA_Q4_OPT)
                if (cuda_provider::active_schedule.int8_staged && strata::core::q4_opt_enabled() &&
                    s.page_size == 4 && s.n_head_kv == 2 && cap > 0 && cap <= 2051 &&
                    n_q >= 128 && n_q <= 65535 && pa_device_cc_v3() == 120) {
                    static thread_local int configured_g = -1;
                    int dev = -1;
                    if (cudaGetDevice(&dev) == cudaSuccess && dev != configured_g) {
                        if (cudaFuncSetAttribute(staged_attention<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, sizeof(Stripe)) == cudaSuccess &&
                            cudaFuncSetAttribute(staged_attention<true>, cudaFuncAttributePreferredSharedMemoryCarveout, 100) == cudaSuccess)
                            configured_g = dev;
                        else cudaGetLastError();
                    }
                    if (dev >= 0 && dev == configured_g) {
                        strata::dispatch::Stats::get().note("qsa_prompt_staged_gated");
                        const float scale = 1.4426950408889634f / sqrtf((float) HD);
                        staged_attention<true><<<dim3((unsigned) n_q, 2), THREADS, sizeof(Stripe), st>>>(
                            q, pools, ids, steps, 2, 4, scale, nullptr, (int) cap, qf, o16, (int) ld16);
                        if (cudaGetLastError() != cudaSuccess) std::abort();
                        return true;
                    }
                }
#endif
                static const int tr_mode = [] {
                    const char* v = std::getenv("STRATA_PA_I8_TR");
                    return v != nullptr ? std::atoi(v) : 0;
                }();
                if (tr_mode > 0) {
                    const bool use_ca = (tr_mode == 2 || tr_mode == 3);
                    const bool use_swz = (tr_mode == 2 || tr_mode == 4);
                    if (use_ca) {
                        if (launch_i8v3_tr_impl<true, true>(q, pools, ids, steps, cap, s, nullptr, n_q, st, use_swz, qf, o16, ld16, nullptr, nullptr)) return true;
                    } else {
                        if (launch_i8v3_tr_impl<true, false>(q, pools, ids, steps, cap, s, nullptr, n_q, st, use_swz, qf, o16, ld16, nullptr, nullptr)) return true;
                    }
                }
            }
            if (p2_mode >= 3 && pa_device_cc_v3() >= 80)
                return launch_i8_v4<true>(q, pools, ids, steps, cap, s, nullptr, n_q, (cudaStream_t) stream, qf, o16, ld16);
        }
    } else {
        (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s; (void) qf; (void) o16; (void) ld16; (void) n_q; (void) stream;
    }
#else
    (void) q; (void) pools; (void) ids; (void) steps; (void) cap; (void) s; (void) qf; (void) o16; (void) ld16; (void) n_q; (void) stream;
#endif
    return false;
}

bool qsa_prompt_attn_batch(const float* q, const QsaAttnPools& pools, const int32_t* ids, const int32_t* steps,
                           int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream) {
    if (n_q <= 0) return true;
    bool volta = false, turing = false, t75 = false;   // per call, from the CURRENT device (a layer split can mix Turing with newer cards)
    {   // sm_75 or newer: the MMA above compiles for both.  sm_80+ runs the cp.async kernel (launch_i8); Turing has
        // no cp.async, so it runs the v1 kernel (launch<1>, same accuracy, another summation order).  An older card
        // keeps the old kernel.
        // #371: the compute capability with its minor - sm_70 (V100) has no m16n8k8 (the kernels trap below sm_75)
#if defined(STRATA_HIP_GFX906)
        return false;   // gfx906: the tensor-core and WMMA kernels are not for it; the FP32 kernel runs
#endif
        static int cc[64] = {};
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return false; }
        if (cc[dev] == 0) {
            int major = 0, minor = 0;
            if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
                cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
                cudaGetLastError();
                return false;
            }
            // STRATA_QSA_WARP=1|attn (an A/B arm): the pre-sm_80 kernels on any card that has the Turing MMA (sm_75
            // and newer), as RTX 20 runs them.  A card below sm_75 has no m16n8k8: its builds hold a __trap() in those
            // kernels, so forcing them there killed the engine ("prefill copy_i32: unspecified launch failure" on a
            // Tesla P100); such a card ignores the switch and keeps the kernel it runs without it.
            const char* w = std::getenv("STRATA_QSA_WARP");
            const int real_cc = strata::cc_of(major, minor);
            cc[dev] = w && (!std::strcmp(w, "1") || !std::strcmp(w, "attn")) && real_cc >= 75 ? 75 : real_cc;
        }
        if (cc[dev] < 70) return false;
#if defined(STRATA_PA_VOLTA_BUILD)
        volta = cc[dev] < 75;     // sm_70: the m8n8k4 kernel (STRATA_PA_VOLTA); STRATA_QSA_WARP=1 still forces the old one
#else
        volta = false;            // CUDA 13 builds without STRATA_EXPERIMENTAL_SM60 keep Tensor Core prompt attention
        if (cc[dev] < 75) return false;   // no Volta kernels in this build and the MMA kernels trap below sm_75: the caller's decode kernel runs (sm_70 in a q4-lite build without them)
#endif
        turing = cc[dev] < 80;
        t75 = cc[dev] == 75;      // a Turing card, or one run as such (STRATA_EMULATE_CC=75, STRATA_QSA_WARP=1)
    }
#if defined(__HIPCC__)
    // the tensor-core kernels are compiled out on AMD (its major version is not a CUDA sm); RDNA4 has its own int8-KV
    // matrix-core kernel, opt-in (STRATA_HIP_WMMA=1); everything else keeps the old kernel
    (void) turing; (void) volta;
    if (s.head_dim == HD && s.n_head == (int64_t) G * s.n_head_kv && cap > 0 && ids && steps && pools.page_table && hip_wmma_usable(n_q, cap)) {
        if (!qsa_pools_fp8(pools) && pools.k_q != nullptr && pools.v_q != nullptr && pools.k_scale != nullptr && pools.v_scale != nullptr &&
            pools.k_q4 == nullptr && pools.v_q4 == nullptr)
            return launch_wmma(q, pools, ids, steps, cap, s, attn, n_q, (cudaStream_t) stream);
        int dev = 0;
        if (hipGetDevice(&dev) == hipSuccess && hip_wmma_arch(dev) == 1 && pa_halo_mode(dev) == 2 && !qsa_pools_fp8(pools)) {
            if (pools.k_q4 != nullptr && pools.v_q4 != nullptr)
                return launch_wmma_halo_kv<2>(q, pools, ids, steps, cap, s, attn, n_q, (cudaStream_t) stream);
            if (pools.k_q != nullptr && pools.k_scale != nullptr && pools.v_q4 != nullptr)
                return launch_wmma_halo_kv<3>(q, pools, ids, steps, cap, s, attn, n_q, (cudaStream_t) stream);
            // Halo's 16-bit WMMA path loads raw FP16. Keep BF16 on the format-aware fallback.
            if (pools.storage == memory::KvFormat::Fp16 && pools.k_pool != nullptr && pools.v_pool != nullptr &&
                pools.k_q == nullptr && pools.k_q4 == nullptr)
                return launch_wmma_halo_kv<0>(q, pools, ids, steps, cap, s, attn, n_q, (cudaStream_t) stream);
        }
    }
    if (n_q >= 16 && qsa_prompt_attn_rx6700_batch(q, pools, ids, steps, cap, s, attn, n_q, stream))
        return true;
    return false;
#endif
    if (s.head_dim != HD || s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !ids || !steps || !pools.page_table)
        return false;
    cudaStream_t st = (cudaStream_t) stream;
    if (pools.k_q4 != nullptr) {   // Q4_0 K and V (--kv q4_0): mode 4.  STRATA_PROMPT_ATTN_Q4=0: the old kernel (A/B)
        static const bool q4_off = [] {
            const char* v = std::getenv("STRATA_PROMPT_ATTN_Q4");
            return v != nullptr && v[0] == '0';
        }();
        // Turing runs mode 4 as pairs of m16n8k8 MMAs (another summation order than the FP32 kernel it replaces): manual
        // opt-in STRATA_PROMPT_ATTN_Q4_TC=1 (#1581, c3c: qsa_prompt_attn_parity at 4096/512 and 1500/512 on an RTX 2080 Super).
        static const bool q4_tc = [] {
            const char* v = std::getenv("STRATA_PROMPT_ATTN_Q4_TC");
            return v != nullptr && v[0] == '1';
        }();
        if (q4_off || volta || (turing && !q4_tc) || pools.v_q4 == nullptr) return false;
#if defined(STRATA_Q4_LITE) && !defined(__HIPCC__)
        if (!turing && q4_i8v3_enabled()) {
            if (launch_i8v3_q4(q, pools, ids, steps, cap, s, attn, n_q, st)) return true;
        }
#endif
        return launch<4>(q, pools, ids, steps, cap, s, attn, n_q, st);
    }
#if defined(STRATA_KV_FP8)
    if (qsa_pools_fp8(pools) && pools.k_q != nullptr && pools.v_q4 == nullptr) {   // --kv fp8: E4M3 bytes, mode 5 (fp16 tensor-core kernel; Volta: the decode path)
        if (!pools.v_q || !pools.k_scale || !pools.v_scale || volta) return false;
        return launch<5>(q, pools, ids, steps, cap, s, attn, n_q, st);
    }
#endif
    if (pools.k_q != nullptr && pools.v_q4 != nullptr) {   // hybrid K8V4: int8 K + dequantized-q4 V
        if (!pools.k_scale) return false;
        if (volta) return launch70<3>(q, pools, ids, steps, cap, s, attn, n_q, st);
#if !defined(__HIPCC__)
        if (!turing && k8v4_tc_enabled()) {
            if (launch_i8v3_k8v4(q, pools, ids, steps, cap, s, attn, n_q, st)) return true;
        }
#endif
        return launch<3>(q, pools, ids, steps, cap, s, attn, n_q, st);
    }
    if (pools.k_q != nullptr) {
        if (!pools.v_q || !pools.k_scale || !pools.v_scale) return false;
        // STRATA_PROMPT_ATTN_V1=1 (debug): the first version, same accuracy, another summation order - the control
        // for how far the model amplifies an FP32-level change.  Turing always takes it: v2's cp.async does not
        // exist before sm_80.
        static const bool v1 = std::getenv("STRATA_PROMPT_ATTN_V1") != nullptr;
        if (volta) return launch70<1>(q, pools, ids, steps, cap, s, attn, n_q, st);
        // Turing: v2 with register staging instead of cp.async, opt-in (STRATA_PA_V2T=1) until measured
        static const bool v2t = [] { const char* e = std::getenv("STRATA_PA_V2T"); return e != nullptr && e[0] == '1'; }();
        if (v1 || (turing && !v2t)) {
            // #1821 (xrip): v1 with the next chunk's rows prefetched in registers and K/V sharing one buffer (two blocks an
            // SM), the same bits.  STRATA_PA_V1_PREFETCH=0 / 1 forces it off / on; unset: a Turing card with
            // STRATA_SM75_PERF=1.
            static const int pf_env = [] { const char* e = std::getenv("STRATA_PA_V1_PREFETCH"); return e ? (std::atoi(e) != 0 ? 1 : 0) : -1; }();
            if (pf_env == 1 || (pf_env < 0 && t75 && strata::sm75_series())) return launch<1, true>(q, pools, ids, steps, cap, s, attn, n_q, st);
            return launch<1>(q, pools, ids, steps, cap, s, attn, n_q, st);
        }
        // STRATA_PROMPT_ATTN_IMMA (sm_80+): both products on INT8 tensor cores (prompt_attn_i8v3_kernel).  ON by default since 0.2.7 on every
        // card that has them (Ampere and newer, CUDA builds; not Turing, Volta or Pascal, which have no int8 m16n8k32 MMA this kernel needs):
        // +1.6% / +1.8% prompt at 8K / 16K on the RTX PRO 5000 (sm_120) and +1.1% / +1.3% at 8K / 16K on 2x RTX A4000 (sm_86), decode unchanged,
        // 5 pairs each; another summation order (~1e-7), so a near-tie can flip a prompt's first token.  Sm_80, 8.9, 9.0 and the datacentre
        // Blackwells run the same kernel unmeasured.  STRATA_PROMPT_ATTN_IMMA=0 is the off switch (the v2 i8 kernel of 0.2.6), =1 as the default.
        if (g_pa_imma < 0) {
            const char* v = std::getenv("STRATA_PROMPT_ATTN_IMMA");
            g_pa_imma = v == nullptr ? 2 : (v[0] == '1' ? 1 : 0);   // 2: the default (on where the kernel can run)
        }
        if (!turing && (g_pa_imma == 1 || (g_pa_imma == 2 && strata::prompt_attn_imma_default(false, 80, strata::qwen_defaults_026())))) {
#ifdef STRATA_RTX30_CUDA
            static const int p2_env = [] { const char* v = std::getenv("STRATA_PROMPT_ATTN_P2"); return (v && v[0]) ? std::atoi(v) : -1; }();
            const int p2_mode = p2_env >= 0 ? p2_env : (strata::prefill::rtx30_q4_pf_exp() ? 3 : 0);
#else  // not STRATA_RTX30_CUDA: the base text
            static const int p2_mode = [] { const char* v = std::getenv("STRATA_PROMPT_ATTN_P2"); return v ? std::atoi(v) : 0; }();
#endif  // STRATA_RTX30_CUDA
#if !defined(__HIPCC__)
            if constexpr (G == 8) {
                static const int union_env = [] {
                    const char* v = std::getenv("STRATA_PA_I8_UNION");
                    return (v != nullptr && v[0] != '\0') ? std::atoi(v) : 0;
                }();
                const bool try_union = (union_env > 0);
                if (try_union && launch_i8_union(q, pools, ids, steps, cap, s, attn, n_q, st)) return true;
#if defined(STRATA_Q4_OPT)
                if (cuda_provider::active_schedule.int8_staged && strata::core::q4_opt_enabled() &&
                    p2_mode == 0 && s.page_size == 4 && s.n_head_kv == 2 && cap > 0 && cap <= 2051 &&
                    n_q >= 128 && n_q <= 65535 && pa_device_cc_v3() == 120) {
                    static thread_local int configured=-1;
                    int dev=-1;
                    if (cudaGetDevice(&dev)==cudaSuccess && dev!=configured) {
                        if (cudaFuncSetAttribute(staged_attention<false>,cudaFuncAttributeMaxDynamicSharedMemorySize,sizeof(Stripe))==cudaSuccess &&
                            cudaFuncSetAttribute(staged_attention<false>,cudaFuncAttributePreferredSharedMemoryCarveout,100)==cudaSuccess)
                            configured=dev;
                        else cudaGetLastError();
                    }
                    if (dev>=0 && dev==configured) {
                        strata::dispatch::Stats::get().note("qsa_prompt_staged");
                        const float scale=1.4426950408889634f/sqrtf((float)HD);
                        staged_attention<false><<<dim3((unsigned)n_q,2),THREADS,sizeof(Stripe),st>>>(
                            q,pools,ids,steps,2,4,scale,attn,(int)cap,nullptr,nullptr,0);
                        if (cudaGetLastError()!=cudaSuccess) std::abort();
                        return true;
                    }
                }
#endif
                static const int tr_mode = [] {
                    const char* v = std::getenv("STRATA_PA_I8_TR");
                    return v != nullptr ? std::atoi(v) : 0;
                }();
                if (tr_mode > 0) {
                    const bool use_ca = (tr_mode == 2 || tr_mode == 3);
                    const bool use_swz = (tr_mode == 2 || tr_mode == 4);
                    if (use_ca) {
                        if (launch_i8v3_tr_impl<false, true>(q, pools, ids, steps, cap, s, attn, n_q, st, use_swz, nullptr, nullptr, 0, nullptr, nullptr)) return true;
                    } else {
                        if (launch_i8v3_tr_impl<false, false>(q, pools, ids, steps, cap, s, attn, n_q, st, use_swz, nullptr, nullptr, 0, nullptr, nullptr)) return true;
                    }
                }
            }
#endif
#if !defined(__HIPCC__)
            if constexpr (G == 8) {
                if (p2_mode >= 3 && launch_i8_v4<false>(q, pools, ids, steps, cap, s, attn, n_q, st)) return true;
            }
            if (p2_mode > 0 && launch_i8v3_p2(p2_mode, q, pools, ids, steps, cap, s, attn, n_q, st)) return true;
#else
            (void) p2_mode;
#endif
            strata::dispatch::Stats::get().note("kv_prompt_int8_imma");
            return launch_i8v3(q, pools, ids, steps, cap, s, attn, n_q, st);
        }
        strata::dispatch::Stats::get().note("kv_prompt_int8");
        return launch_i8(q, pools, ids, steps, cap, s, attn, n_q, st);
    }
    if (!pools.k_pool || !pools.v_pool) return false;
    if (volta && pools.storage==memory::KvFormat::Bf16)return false;
    if (volta) return launch70<0>(q, pools, ids, steps, cap, s, attn, n_q, st);
#if !defined(__HIPCC__)
    if constexpr (G == 8) {
        const int mode = pa_v3_mode();
        if (!turing && mode > 0) {
            const bool ok = (mode == 2) ? launch_fp16_v3<false, false>(q, pools, ids, steps, cap, s, attn, n_q, st)
                                        : launch_fp16_v3<false, true>(q, pools, ids, steps, cap, s, attn, n_q, st);
            if (ok) return true;
        }
    }
#endif
    // Return to the format-aware decode fallback. The legacy v1 kernel interprets every word as FP16.
    if(pools.storage==memory::KvFormat::Bf16)return false;
    return launch<0>(q, pools, ids, steps, cap, s, attn, n_q, st);
}

#if defined(STRATA_USE_HIP) && defined(STRATA_Q4_OPT)
bool qsa_prompt_attn_rdna2_enabled() {
    static const bool env_on = [] {
        const char* opt = std::getenv("STRATA_Q4_OPT");
        if (opt && opt[0] == '0') return false;
        const char* e = std::getenv("STRATA_RDNA2_PA_I8");
        if (e && e[0] != '\0') return e[0] == '1';
        return false;
    }();
    if (!env_on) return false;
    int device = 0;
    if (hipGetDevice(&device) != hipSuccess || device < 0 || device >= 64) { (void) hipGetLastError(); return false; }
    static int match[64] = {};
    if (match[device] == 0) {
        hipDeviceProp_t prop{};
        if (hipGetDeviceProperties(&prop, device) != hipSuccess) { (void) hipGetLastError(); return false; }
        const bool rdna2 = prop.warpSize == 32 &&
                           (std::strncmp(prop.gcnArchName, "gfx1030", 7) == 0 ||
                            std::strncmp(prop.gcnArchName, "gfx1031", 7) == 0 ||
                            std::strncmp(prop.gcnArchName, "gfx1032", 7) == 0);
        match[device] = rdna2 ? 1 : -1;
    }
    return match[device] == 1;
}

bool qsa_prompt_attn_rdna2(const float* q, uint16_t* q16, int16_t* q_lo, const QsaAttnPools& pools, const int32_t* ids,
                           const int32_t* steps, int64_t cap, const QsaShapes& s, float* attn, int64_t n_q, void* stream) {
    if (!qsa_prompt_attn_rdna2_enabled()) return false;
    if (n_q <= 0) return true;
    if (G != 8 || q16 == nullptr || pools.k_q == nullptr || pools.v_q == nullptr || pools.k_scale == nullptr ||
        pools.v_scale == nullptr || pools.k_q4 != nullptr || pools.v_q4 != nullptr || s.head_dim != HD ||
        s.n_head != (int64_t) G * s.n_head_kv || cap <= 0 || !ids || !steps || !pools.page_table || !q_lo ||
        s.n_head_kv <= 0 || s.page_size <= 0 || cap > INT32_MAX)
        return false;
    cudaStream_t st = (cudaStream_t) stream;
    static bool logged = false;
    if (!logged) {
        logged = true;
        std::fprintf(stderr, "strata prefill: RDNA2 INT8 prompt attention ON (qsa_prompt_attn_rdna2, STRATA_RDNA2_PA_I8=1)\n");
    }
    const float scale_log2 = 1.4426950408889634f / sqrtf((float) HD);
    const dim3 grid((unsigned) n_q, (unsigned) s.n_head_kv);
    q_to_i16x2_rdna2_kernel<<<(unsigned) (n_q * s.n_head), RCH, 0, st>>>(q, reinterpret_cast<int16_t*>(q16), q_lo);
    prompt_attn_rdna2_kernel<<<grid, RCH, 0, st>>>(q, reinterpret_cast<const uint32_t*>(q16), pools, ids, steps,
                                                   (int) s.n_head_kv, (int) s.page_size, scale_log2, attn, (int) cap,
                                                   reinterpret_cast<const uint32_t*>(q_lo));
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "qsa_prompt_attn_rdna2: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
    return true;
}
#endif


