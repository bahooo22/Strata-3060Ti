// gr: fused_gr_gr_hc_soa128.cuh - the hc_soa128 repack helpers

#pragma once

bool fused_gr_hc_soa128_repack_inplace(uint8_t* q8_dev, int64_t ne0, int64_t ne1, bool is_up, void* stream) {
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
    if (!q8_dev || ((reinterpret_cast<uintptr_t>(q8_dev) & 15u) != 0) || !fused_gr_hc_soa128_enabled()) return false;
    if constexpr (N != 2048 || HC != 4 || LR != 256) return false;
    if (!is_up && (ne0 != D || ne1 != LR)) return false;
    if (is_up && (ne0 != LR || ne1 != D)) return false;
    const bool sm75 = hc_soa128_sm75_enabled();
    const size_t bytes = (size_t) (ne0 / 32) * (size_t) Q8B * (size_t) ne1;
    uint8_t* tmp = nullptr;
    if (cudaMalloc(&tmp, bytes) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    cudaStream_t st = (cudaStream_t) stream;
    if (!is_up) {
        const unsigned blocks = (unsigned) ((LR * Q8_NKC * 32 + 255) / 256);
        gr_repack_hc_down_soa128_kernel<<<blocks, 256, 0, st>>>(q8_dev, tmp);
    } else if (sm75) {
        gr_repack_hc_up_fp32_soa128_kernel<<<(unsigned) UP_SOA_BLOCKS, UP_SOA_THREADS, 0, st>>>(q8_dev, tmp);
    } else {
        gr_repack_hc_up4_soa128_kernel<<<(unsigned) (N / 4), 128, 0, st>>>(q8_dev, tmp);
    }
    const bool ok = (cudaGetLastError() == cudaSuccess) &&
                    (cudaMemcpyAsync(q8_dev, tmp, bytes, cudaMemcpyDeviceToDevice, st) == cudaSuccess) &&
                    (cudaStreamSynchronize(st) == cudaSuccess);
    cudaFree(tmp);
    if (!ok) { (void) cudaGetLastError(); return false; }
    {
        static bool logged_sm75 = false;
        if (sm75 && !logged_sm75) {
            logged_sm75 = true;
            std::fprintf(stderr, "strata hc: STRATA_HC_SOA128_SM75=1 repacking HC Q8_0 weights to coalesced SoA128 (FP32-exact, +0 MiB)\n");
        }
        std::lock_guard<std::mutex> lk(hc_soa128_mu());
        hc_soa128_map()[q8_dev] = is_up ? (sm75 ? 3 : 2) : 1;
    }
    return true;
#else
    (void) q8_dev; (void) ne0; (void) ne1; (void) is_up; (void) stream;
    return false;
#endif
}

void fused_gr_hc_soa128_unregister(const void* q8_dev) {
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
    if (!q8_dev) return;
    std::lock_guard<std::mutex> lk(hc_soa128_mu());
    hc_soa128_map().erase(q8_dev);
#else
    (void) q8_dev;
#endif
}

void fused_gr_dequant_q8_0(const uint8_t* q8, uint16_t* bf16, int64_t n_blocks, void* stream) {
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)
    const int kind = hc_soa128_lookup(q8);
    if (kind == 1) {
        gr_dequant_hc_soa_down_kernel<<<(unsigned) ((n_blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(q8, bf16, n_blocks);
        return;
    }
    if (kind == 2) {
        gr_dequant_hc_soa_up4_kernel<<<(unsigned) ((n_blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(q8, bf16, n_blocks);
        return;
    }
    if (kind == 3) {
        gr_dequant_hc_soa_up_fp32_kernel<<<(unsigned) ((n_blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(q8, bf16, n_blocks);
        return;
    }
#endif
    gr_dequant_q8_0_kernel<<<(unsigned) ((n_blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(q8, bf16, n_blocks);
}

void fused_gr_quantize_q8_0(const uint16_t* bf16, uint8_t* out, int64_t n_blocks, void* stream) {
    gr_quantize_q8_0_kernel<<<(unsigned) ((n_blocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(bf16, out, n_blocks);
}

bool fused_gr_supported(int64_t n_embd, int64_t hc, int64_t hc_lr) {
    return n_embd == N && hc == HC && hc_lr == LR;
}

void fused_gr_read(const FusedGrArgs& a, void* stream) {
    if (!a.R || !a.w_norm || !a.w_down || !a.w_up || !a.lo || !a.rs || !a.mixed ||
        (a.w_inject && !a.inject_out) || (a.apply && (!a.bo_prev || !a.inj_prev || !a.R_out)) ||
        (a.apply && a.inj_prev == a.inject_out)) {
        std::fprintf(stderr, "fused_gr_read: invalid arguments\n");
        std::exit(1);
    }
    cudaStream_t st = (cudaStream_t) stream;
    constexpr size_t down_smem = kDownDynXn ? (size_t) D * 4 : 0;
    if (kDownDynXn) {
        static bool done[64] = {};   // the attribute belongs to each device, not the process (a layer split runs this on several cards)
        set_attr_once_per_device(done, [] {
            cudaFuncSetAttribute(gr_down_kernel<false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) down_smem);
            cudaFuncSetAttribute(gr_down_kernel<true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) down_smem);
        });
    }
    if (a.s_down != nullptr) {   // STRATA_HC_REQ8
        gr_down_kernel<true><<<DOWN_BLOCKS + 1, THREADS, down_smem, st>>>(a);
        gr_up_kernel<true><<<UP_BLOCKS, THREADS, 0, st>>>(a);
    } else {
        gr_down_kernel<<<DOWN_BLOCKS + 1, THREADS, down_smem, st>>>(a);
        gr_up_kernel<<<UP_BLOCKS, THREADS, 0, st>>>(a);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fused_gr_read: %s\n", cudaGetErrorString(e));
        std::exit(1);
    }
}


#include "gr_selftest.cuh"

#include "gr_rdna_check.cuh"

int fused_gr_variant() {
    int dev = 0;
    cudaGetDevice(&dev);
    const int v = dev >= 0 && dev < 64 ? g_variant[dev].load() : 0;
    if (v > 0) return v;
    // not checked on this card: the plain read, unless STRATA_HC_SPLIT names a variant (a test such as gr_parity)
    const char* e = std::getenv("STRATA_HC_SPLIT");
    return e != nullptr && (e[0] == '1' || e[0] == '2') ? env_variant() : kHcPlain;
}

#if !defined(__HIPCC__) && defined(STRATA_Q4_OPT)
// A6 (#11591): verify Q8_0 hyper-connection read parity across window widths T=1 vs T=2..max_t on this GPU.
static void fused_gr_q8_width_selftest(int dev) {
    const int max_t = std::min(16, std::max((int) kFusedGrMaxT, (int) kFusedGrWideT));
    if (max_t < 2) return;
    std::mt19937 rng(20261225u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> h_down((size_t) LR * D), h_up((size_t) D * LR), h_inj((size_t) HC * D);
    std::vector<float> h_norm(D), h_R((size_t) max_t * D), h_bo((size_t) max_t * N), h_ip((size_t) max_t * HC);
    for (auto& w : h_down) w = bf16_from_f32(0.02f * nd(rng));
    for (auto& w : h_up) w = bf16_from_f32(0.05f * nd(rng));
    for (auto& w : h_inj) w = bf16_from_f32(0.02f * nd(rng));
    for (auto& w : h_norm) w = 1.0f + 0.1f * nd(rng);
    for (auto& x : h_R) x = nd(rng);
    for (auto& x : h_bo) x = 0.5f * nd(rng);
    for (auto& x : h_ip) x = 2.0f * nd(rng);

    const size_t q8_down_b = (size_t) LR * (D / 32) * 34;
    const size_t q8_up_b = (size_t) D * (LR / 32) * 34;
    const size_t q8_inj_b = (size_t) HC * (D / 32) * 34;
    const size_t bf_b = (h_down.size() + h_up.size() + h_inj.size()) * 2;
    const size_t f_b = (h_norm.size() + h_R.size() + h_bo.size() + h_ip.size() +
                        (size_t) max_t * (D + D + LR + HC + HC + N)) * 4;
    const size_t total = bf_b + q8_down_b + q8_up_b + q8_inj_b + f_b + 32 * 256;
    uint8_t* base = nullptr;
    if (cudaMalloc((void**) &base, total) != cudaSuccess) { cudaGetLastError(); return; }
    size_t off = 0;
    auto take = [&](size_t b) { void* p = base + off; off += (b + 255) / 256 * 256; return p; };
    uint16_t* d_bf_down = (uint16_t*) take(h_down.size() * 2);
    uint16_t* d_bf_up = (uint16_t*) take(h_up.size() * 2);
    uint16_t* d_bf_inj = (uint16_t*) take(h_inj.size() * 2);
    uint8_t* d_q8_down = (uint8_t*) take(q8_down_b);
    uint8_t* d_q8_up = (uint8_t*) take(q8_up_b);
    uint8_t* d_q8_inj = (uint8_t*) take(q8_inj_b);
    float* d_norm = (float*) take(h_norm.size() * 4);
    float* d_R_in = (float*) take(h_R.size() * 4);
    float* d_bo = (float*) take(h_bo.size() * 4);
    float* d_ip = (float*) take(h_ip.size() * 4);
    float* d_R_out = (float*) take((size_t) max_t * D * 4);
    float* d_xn = (float*) take((size_t) max_t * D * 4);
    float* d_lo = (float*) take((size_t) max_t * LR * 4);
    float* d_rs = (float*) take((size_t) max_t * HC * 4);
    float* d_inj_out = (float*) take((size_t) max_t * HC * 4);
    float* d_mixed = (float*) take((size_t) max_t * N * 4);
    cudaStream_t st = nullptr;
    bool ok = off <= total && cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess &&
              cudaMemcpyAsync(d_bf_down, h_down.data(), h_down.size() * 2, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_bf_up, h_up.data(), h_up.size() * 2, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_bf_inj, h_inj.data(), h_inj.size() * 2, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_norm, h_norm.data(), h_norm.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_R_in, h_R.data(), h_R.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_bo, h_bo.data(), h_bo.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess &&
              cudaMemcpyAsync(d_ip, h_ip.data(), h_ip.size() * 4, cudaMemcpyHostToDevice, st) == cudaSuccess;
    if (ok) {
        fused_gr_quantize_q8_0(d_bf_down, d_q8_down, (int64_t) LR * (D / 32), st);
        fused_gr_quantize_q8_0(d_bf_up, d_q8_up, (int64_t) D * (LR / 32), st);
        fused_gr_quantize_q8_0(d_bf_inj, d_q8_inj, (int64_t) HC * (D / 32), st);
        ok = cudaStreamSynchronize(st) == cudaSuccess;
    }
    int fail_t = 0;
    std::vector<uint32_t> ref_mix(N), ref_rs(HC), ref_inj(HC), cur_mix(N), cur_rs(HC), cur_inj(HC);
    for (int T = 1; T <= max_t && ok; ++T) {
        std::vector<FusedGrArgs> a((size_t) T);
        for (int k = 0; k < T; ++k) {
            a[(size_t) k].R = d_R_in + (size_t) k * D;
            a[(size_t) k].R_out = d_R_out + (size_t) k * D;
            a[(size_t) k].apply = true;
            a[(size_t) k].bo_prev = d_bo + (size_t) k * N;
            a[(size_t) k].inj_prev = d_ip + (size_t) k * HC;
            a[(size_t) k].w_norm = d_norm;
            a[(size_t) k].q8_down = d_q8_down;
            a[(size_t) k].q8_up = d_q8_up;
            a[(size_t) k].q8_inject = d_q8_inj;
            a[(size_t) k].eps = 1e-6f;
            a[(size_t) k].lo = d_lo + (size_t) k * LR;
            a[(size_t) k].rs = d_rs + (size_t) k * HC;
            a[(size_t) k].inject_out = d_inj_out + (size_t) k * HC;
            a[(size_t) k].mixed = d_mixed + (size_t) k * N;
        }
        fused_gr_read_multi(a.data(), T, d_xn, st);
        if (cudaMemcpyAsync(cur_mix.data(), d_mixed, N * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaMemcpyAsync(cur_rs.data(), d_rs, HC * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaMemcpyAsync(cur_inj.data(), d_inj_out, HC * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess ||
            cudaStreamSynchronize(st) != cudaSuccess) {
            ok = false;
            break;
        }
        if (T == 1) {
            ref_mix = cur_mix; ref_rs = cur_rs; ref_inj = cur_inj;
        } else if (cur_mix != ref_mix || cur_rs != ref_rs || cur_inj != ref_inj) {
            fail_t = T;
            break;
        }
    }
    if (st != nullptr) cudaStreamDestroy(st);
    cudaFree(base);
    cudaGetLastError();
    if (ok) {
        if (fail_t == 0)
            std::fprintf(stderr, "strata hc: CUDA%d: Q8_0 read T=1..%d checked bit for bit on this card\n", dev, max_t);
        else
            std::fprintf(stderr, "strata hc: CUDA%d: WARNING: Q8_0 read T=%d differs from T=1 on this card\n", dev, fail_t);
    }
}
#endif

void fused_gr_check() {
    if (kFusedGrWideT > kFusedGrMaxT && ((dense_i8_tc_supported() && dense_i8_tc_type_ok(8)) ||
                                         strata::core::r9700_q4_hc_r97() || strata::core::kqp_amd_dec() ||
                                         strata::core::kqp_parallel_exact()
#if STRATA_FUSED_GR_HAS_KQP_CUDA
                                         || strata::core::kqp_cuda_active()
#endif
        )) {
        int _d = 0;
        if (cudaGetDevice(&_d) == cudaSuccess) wide_gr_ensure_scratch(_d);
    }
    int dev = 0;
    cudaGetDevice(&dev);
    (void) gr_v3_default_on(dev);   // decided here, before any graph capture asks
    rdna_gr_init();                 // HIP, STRATA_GR_FUSED=1: the fused read's barrier word, allocated outside any capture (#6730 / #6760)
    if (dev >= 0 && dev < 64 && rdna_gr_enabled()) {   // the rdna read (STRATA_GR_RDNA / STRATA_HIP_FAST_DEC on gfx11+)
        std::string why;
        const int r = rdna_gr_check(dev, &why);
        if (r == 0) {
            rdna_gr_mark_bad(dev);
            std::fprintf(stderr, "strata hc: CUDA%d: the rdna read differs from the plain read on this card - not used: %s\n",
                         dev, why.c_str());
        } else if (r == 1) {
            std::fprintf(stderr, "strata hc: CUDA%d: the check of the rdna read could not run\n", dev);
        }
    }
#if defined(STRATA_HIP_GFX906)
    if (g906::enabled()) {
        std::string why;
        const int r = g906::check(dev, &why);
        if (r == 0) {
            g906::mark_bad();
            std::fprintf(stderr, "strata hc: CUDA%d: the gfx906 read differs from the plain read on this card - not used: %s\n",
                         dev, why.c_str());
        } else if (r == 1) {
            std::fprintf(stderr, "strata hc: CUDA%d: the check of the gfx906 read could not run\n", dev);
        }
    }
#endif
#if !defined(__HIPCC__)
    {
        static bool q8_carve_done[64] = {};
        if (dev >= 0 && dev < 64 && !q8_carve_done[dev]) {
            configure_q8_sm70_carveout();
            q8_carve_done[dev] = true;
        }
    }
    fused_gr_bf16tc_prewarm(nullptr);
    if (dev >= 0 && dev < 64) {
        const char* chk = std::getenv("STRATA_HC_BF16TC_SM120_CHECK");
        if (chk != nullptr && chk[0] == '1' && chk[1] == '\0') {
            const bool ok = fused_gr_bf16tc_sm120_selftest(true);
            std::fprintf(stderr, "strata hc: CUDA%d: BF16TC_SM120 0-ULP selftest: %s\n", dev, ok ? "PASS" : "FAIL");
        }
    }
#endif
    if (std::getenv("STRATA_VERIFY_PROFILE") != nullptr) {
        (void) gr_stamp_tmp_ptr(nullptr);
    }
    if (dev < 0 || dev >= 64 || g_variant[dev].load() > 0) return;
    const int want = env_variant();
    int v70 = 0;
    std::string why70;
#if !defined(__HIPCC__)
    // STRATA_GR_V70=1: used on this card only once it matched the default read bit for bit at 1-8 tokens
    auto v70_verdict = [&] {
        if (v70 == 0) return;
        g_v70_ok[dev].store(v70);
        if (v70 == 2)
            std::fprintf(stderr, "strata hc: CUDA%d: STRATA_GR_V70=1: the token-split down and up reads (a warp per row "
                                 "and token); checked bit for bit against the default read at 1-%d tokens\n",
                         dev, kFusedGrMaxT);
        else
            std::fprintf(stderr, "strata hc: CUDA%d: STRATA_GR_V70=1 is off here: the token-split read differs from the "
                                 "default read: %s\n", dev, why70.c_str());
    };
#else
    auto v70_verdict = [] {};
#endif
    if (want == kHcPlain) {
        g_variant[dev].store(kHcPlain);
        std::fprintf(stderr, "strata hc: CUDA%d: the hyper-connection read runs as the plain one (STRATA_HC_SPLIT=0)\n",
                     dev);
#if !defined(__HIPCC__)
        if (gr_v70_wanted()) {   // the variants are not checked here, the token-split read still is
            bool okv[4];
            std::string why[4];
            (void) fused_gr_selftest(okv, why, &v70, &why70);
            v70_verdict();
        }
#endif
        return;
    }
    bool okv[4];
    std::string why[4];
    const bool ran = fused_gr_selftest(okv, why, &v70, &why70);
    int use = kHcPlain;
    if (want >= kHcStaged && okv[kHcStaged]) use = kHcStaged;
    else if (okv[kHcSplit]) use = kHcSplit;
    g_variant[dev].store(use);
    if (!ran)
        std::fprintf(stderr, "strata hc: CUDA%d: the check of split/staged could not run (%s)\n", dev, why[0].c_str());
    static const char* const name[4] = {"", "plain", "split", "staged"};
    for (int v = kHcStaged; v >= kHcSplit; --v)
        if (v <= want && !okv[v] && ran)
            std::fprintf(stderr, "strata hc: CUDA%d: the %s read differs from the plain read on this card - not used: "
                                 "%s\n", dev, name[v], why[v].c_str());
    static const char* const what[4] = {
        "", "the plain read (the norm per token, the down projection on 41 blocks)",
        "split (the norm per token and stream, then the plain read's down projection)",
        "staged (the norm per token and stream, the down projection's activations staged ahead by cp.async)"};
    std::fprintf(stderr, "strata hc: CUDA%d: the hyper-connection read runs as %s%s\n", dev, what[use],
                 use >= kHcSplit ? "; checked bit for bit against the plain read on this card (STRATA_HC_SPLIT=1 or 0 "
                                   "for the earlier ones)" : "");
    v70_verdict();
#if !defined(__HIPCC__) && defined(STRATA_Q4_OPT)
    fused_gr_q8_width_selftest(dev);
#endif
}


namespace {
__global__ void hc_q8_bf16_kernel(const int8_t* __restrict__ q, const float* __restrict__ sc, uint16_t* __restrict__ out,
                                  long long n) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float v = sc[i / 32] * (float) q[i];
    uint32_t b = __float_as_uint(v);
    b += 0x7fffu + ((b >> 16) & 1u);                  // round to nearest even (the values are finite)
    out[i] = (uint16_t) (b >> 16);
}
}  // namespace

