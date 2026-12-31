// dflash2: verify_kernels_gdn_wrappers
// dflash2 verify: the GDN launchers - the conv/ab/commit/deferred wrappers and gdn_step_norm_multi with its split/pipe/commit mode caches.

#pragma once

void gdn_conv_l2_multi(const float* history, const float* qkv, const float* conv_w, float* h, int channels,
                       int qk_heads, float eps, int n_tok, void* stream, int t_begin, bool commit) {
    if (!history || !qkv || !conv_w || !h || channels % S != 0 || n_tok < 1 || n_tok > kVerifyMaxT ||
        (commit && (n_tok != 1 || t_begin != 0))) {
        std::fprintf(stderr, "gdn_conv_l2_multi: invalid arguments\n");
        std::exit(1);
    }
    gdn_conv_l2_multi_kernel<<<dim3((unsigned) (channels / S), (unsigned) n_tok), S, 0, (cudaStream_t) stream>>>(
        const_cast<float*>(history), qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit);
    check("gdn_conv_l2_multi");
}

void gdn_conv_l2_groups(const GdnConvGroups& groups, const float* qkv, const float* conv_w, float* h,
                        int channels, int qk_heads, float eps, bool commit, void* stream) {
    if (groups.n < 1 || groups.n > kVerifyMaxT || !qkv || !conv_w || !h || channels <= 0 || channels % S != 0) {
        std::fprintf(stderr, "gdn_conv_l2_groups: invalid arguments\n");
        std::exit(1);
    }
    int max_tok = 0;
    for (int i = 0; i < groups.n; ++i) {
        if (!groups.conv[i] || groups.first[i] < 0 || groups.ntok[i] < 1 ||
            groups.first[i] + groups.ntok[i] > kVerifyMaxT || (commit && groups.ntok[i] != 1)) {
            std::fprintf(stderr, "gdn_conv_l2_groups: invalid group %d\n", i);
            std::exit(1);
        }
        if (groups.ntok[i] > max_tok) max_tok = groups.ntok[i];
    }
    gdn_conv_l2_groups_kernel<<<dim3((unsigned) (channels / S), (unsigned) groups.n, (unsigned) max_tok), S, 0,
                                (cudaStream_t) stream>>>(groups, qkv, conv_w, h, channels, qk_heads, eps, commit);
    check("gdn_conv_l2_groups");
}

void gdn_conv_ab_multi(const float* history, const float* qkv, const float* conv_w, float* h, int channels, int qk_heads,
                       float eps, int n_tok, int t_begin, bool commit, const float* x, const uint16_t* w_alpha,
                       const uint16_t* w_beta, const float* dt, const float* ssm_a, float* gate, float* beta, int n_embd,
                       int h_v, void* stream) {
    if (!history || !qkv || !conv_w || !h || channels % S != 0 || n_tok < 1 || n_tok > kVerifyMaxT || n_embd % 8 != 0 ||
        (commit && (n_tok != 1 || t_begin != 0))) {
        std::fprintf(stderr, "gdn_conv_ab_multi: invalid arguments\n");
        std::exit(1);
    }
    if (n_tok > 8) {
        gdn_conv_l2_multi(history, qkv, conv_w, h, channels, qk_heads, eps, n_tok, stream, t_begin, commit);
        gdn_ab_multi(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, stream);
        return;
    }
    const int conv_blocks = channels / S, ab_blocks = (2 * h_v + 1) / 2;
    const dim3 grid((unsigned) (conv_blocks + ab_blocks), (unsigned) n_tok);
    cudaStream_t st = (cudaStream_t) stream;
    float* hist = const_cast<float*>(history);
    switch (n_tok) {
        case 1: gdn_conv_ab_kernel<1, true><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        case 2: gdn_conv_ab_kernel<2, true><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        case 3: gdn_conv_ab_kernel<3, true><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        case 4: gdn_conv_ab_kernel<4, true><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        case 5: gdn_conv_ab_kernel<5, true><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        case 6: gdn_conv_ab_kernel<6, true><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
        default: gdn_conv_ab_kernel<kVerifyNarrowT, false><<<grid, S, 0, st>>>(conv_blocks, hist, qkv, conv_w, h, channels, qk_heads, eps, t_begin, commit, x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok); break;
    }
    check("gdn_conv_ab_multi");
}

void gdn_conv_commit(float* history, const float* qkv, int channels, const int32_t* n_keep, void* stream) {
    gdn_conv_commit_kernel<<<(unsigned) ((channels + 255) / 256), 256, 0, (cudaStream_t) stream>>>(history, qkv,
                                                                                                 channels, n_keep);
    check("gdn_conv_commit");
}

void gdn_conv_commit_groups(const GdnConvCommitGroups& groups, const float* qkv, int channels, void* stream) {
    if (groups.n <= 0) return;
    const dim3 grid((unsigned) ((channels + 255) / 256), (unsigned) groups.n);
    gdn_conv_commit_groups_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(groups, qkv, channels);
    check("gdn_conv_commit_groups");
}

#if !defined(__HIPCC__)
void gdn_conv_commit_groups(const GdnGroups& groups, int64_t conv_off, const float* qkv, int channels, void* stream) {
    if (groups.n < 1 || groups.n > kGdnGroupsMax || conv_off < 0 || !qkv || channels <= 0) {
        std::fprintf(stderr, "gdn_conv_commit_groups: invalid arguments\n");
        std::exit(1);
    }
    for (int i = 0; i < groups.n; ++i) {
        if (!groups.state[i] || !groups.keep[i] || groups.first[i] < 0) {
            std::fprintf(stderr, "gdn_conv_commit_groups: invalid group %d\n", i);
            std::exit(1);
        }
    }
    gdn_conv_commit_groups_kernel<<<dim3((unsigned) ((channels + 255) / 256), (unsigned) groups.n), 256, 0,
                                    (cudaStream_t) stream>>>(groups, (long long) conv_off, qkv, channels);
    check("gdn_conv_commit_groups");
}
#endif  // !__HIPCC__

__global__ void __launch_bounds__(32 * RG) gdn_commit_slots_kernel(GdnGroups groups, int64_t stride, int64_t offset,
        const float* qkv, const float* hidden, const float* gate, const float* beta, int channels, int keys, int heads, int rows, int layers) {
    const int slot = blockIdx.z / layers;
    const int layer = blockIdx.z % layers;
    const int count = *groups.keep[slot];
    if (count <= 0 || count > groups.ntok[slot]) return;
    float* state = groups.state[slot] + layer * stride;
    const int row = layer * rows + groups.first[slot];
    if (blockIdx.y < 4) {
        gdn_step_commit_body(state, hidden + row * channels, channels, gate + row * heads, beta + row * heads, keys, heads, count);
        return;
    }
    for (int channel = blockIdx.x * 32 * RG + threadIdx.y * 32 + threadIdx.x; channel < channels; channel += heads * 32 * RG) {
        float* history = state + offset + channel * 3;
        float values[3];
#pragma unroll
        for (int step = 0; step < 3; ++step) {
            const int source = count + step;
            values[step] = source < 3 ? history[source] : qkv[(row + source - 3) * channels + channel];
        }
#pragma unroll
        for (int step = 0; step < 3; ++step) history[step] = values[step];
    }
}

void gdn_commit_slots(GdnGroups groups, int64_t stride, int64_t offset, const float* qkv, const float* hidden,
                      const float* gate, const float* beta, int channels, int keys, int heads, int rows, int layers, void* stream) {
    gdn_commit_slots_kernel<<<dim3(heads, 5, layers * groups.n), dim3(32, RG), 0, (cudaStream_t)stream>>>(
        groups, stride, offset, qkv, hidden, gate, beta, channels, keys, heads, rows, layers);
    check("gdn_commit_slots");
}
bool gdn_commit_layers(float* state, int64_t state_stride, int64_t conv_off, const float* qkv, int64_t qkv_stride,
                       const float* h, int64_t h_stride, const float* gate, const float* beta, int64_t gb_stride,
                       int conv_channels, int h_k, int h_v, int n_max, int n_layers, const int32_t* n_keep, void* stream) {
    // #12091 (q4_lite): STRATA_GDN_SPLIT's state replay computes the exact state of the batched commit kernel bit for bit.
    static const bool per_layer = [] {
#if !defined(STRATA_Q4_LITE)
        const char* sp = std::getenv("STRATA_GDN_SPLIT");
#endif
        const char* cs = std::getenv("STRATA_GDN_COMMIT_SPLIT");
        const char* dbg = std::getenv("STRATA_DBG_GDN");
#if defined(STRATA_Q4_LITE)
        return (cs && cs[0] == '0') || (dbg && dbg[0] == '1');
#else
        return (sp && std::atoi(sp) == 1) || (cs && cs[0] == '0') || (dbg && dbg[0] == '1');
#endif
    }();
    // n_max: the window's rows (kVerifyLongT with --lookup-max-t; both kernels loop over the kept rows, no per-row arrays)
    if (per_layer || n_layers <= 0 || n_layers > 65535 || n_max < 1 || n_max > kVerifyLongT || n_keep == nullptr ||
        h_v <= 0 || h_k <= 0 || h_v % h_k != 0)
        return false;
    cudaStream_t st = (cudaStream_t) stream;
    gdn_conv_commit_layers_kernel<<<dim3((unsigned) ((conv_channels + 255) / 256), (unsigned) n_layers), 256, 0, st>>>(
        state + conv_off, (long long) state_stride, qkv, (long long) qkv_stride, conv_channels, n_keep);
    gdn_step_commit_layers_kernel<<<dim3((unsigned) h_v, 4u, (unsigned) n_layers), dim3(32, RG), 0, st>>>(
        state, (long long) state_stride, h, (long long) h_stride, conv_channels, gate, beta, (long long) gb_stride, h_k, h_v,
        n_keep);
    check("gdn_commit_layers");
    return true;
}

// BW-DENSE STRATA_SMALL_UNR bit 1: see gdn_ab_body (bw_dense_defaults.hpp: on for a 12.0 card, else off; the variable wins)
static int gdn_ab_fast() {
    static int per_dev[64];   // 0 unknown, else bit + 1
    const char* e = std::getenv("STRATA_SMALL_UNR");
#if defined(__HIPCC__)
    // HIP: bit 1 (STRATA_GDN_AB_Q4W) only with bit 0 and where q4_opt_enabled() (the STRATA_RDNA23 cards; a constant false without STRATA_Q4_OPT)
    const int b = e != nullptr ? (std::atoi(e) >> 1) & 1 : 0;
    return b != 0 && strata::core::q4_opt_enabled() ? 3 : b;
#else
    if (e != nullptr) return (std::atoi(e) >> 1) & 1;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { cudaGetLastError(); return 0; }
    if (!per_dev[dev]) {
        int ma = 0, mi = 0;
        const bool ok = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        per_dev[dev] = 1 + (ok ? ((strata::small_unr_default(ma, mi) >> 1) & 1) : 0);
    }
    return per_dev[dev] - 1;
#endif
}
void gdn_ab_multi(const float* x, const uint16_t* w_alpha, const uint16_t* w_beta, const float* dt, const float* ssm_a,
                  float* gate, float* beta, int n_embd, int h_v, int n_tok, void* stream) {
    if (n_embd % 8 != 0 || n_tok < 1 || n_tok > kVerifyMaxT) {
        std::fprintf(stderr, "gdn_ab_multi: invalid arguments\n");
        std::exit(1);
    }
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (strata::core::r9700_q4_gdn_ab_wmma() &&
        n_embd == 2048 && h_v == 32 && n_tok >= strata::core::r9700_q4_dense_wmma_min_t() && n_tok <= 64 &&
        (reinterpret_cast<uintptr_t>(x) & 15u) == 0 &&
        (reinterpret_cast<uintptr_t>(w_alpha) & 15u) == 0 && (reinterpret_cast<uintptr_t>(w_beta) & 15u) == 0) {
        if (n_tok <= 16) {
            gdn_ab_wmma_r97_kernel<<<4u, 256u, 0, (cudaStream_t) stream>>>(
                x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_tok);
        } else if (n_tok <= 32) {
            gdn_ab_wmma_t32_r97_kernel<<<4u, 256u, 0, (cudaStream_t) stream>>>(
                x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_tok);
        } else {
            for (int t0 = 0; t0 < n_tok; t0 += 16) {
                const int nt = (n_tok - t0 > 16) ? 16 : (n_tok - t0);
                gdn_ab_wmma_r97_kernel<<<4u, 256u, 0, (cudaStream_t) stream>>>(
                    x + (size_t) t0 * 2048u, w_alpha, w_beta, dt, ssm_a,
                    gate + (size_t) t0 * 32u, beta + (size_t) t0 * 32u, nt);
            }
        }
        check("gdn_ab_wmma_r97");
        return;
    }
#endif
#ifdef STRATA_Q4_LITE
    static const bool kburst_narrow = [] {
        const char* flag = std::getenv("STRATA_GDN_AB_KBURST");
        return flag != nullptr && std::atoi(flag) != 0;
    }();
    const bool aligned16 = ((reinterpret_cast<uintptr_t>(x) & 15u) == 0) &&
                           ((reinterpret_cast<uintptr_t>(w_alpha) & 15u) == 0) &&
                           ((reinterpret_cast<uintptr_t>(w_beta) & 15u) == 0);
    if ((n_tok > 8 || (kburst_narrow && n_tok >= 4 && aligned16)) && (n_embd & 255) == 0) {
        if (kburst_narrow && n_tok >= 4 && n_tok <= 8) {
            static std::atomic<uint64_t> g_gdn_kburst_hits{0};
            static const bool reg = [] {
                std::atexit([] {
                    const uint64_t h = g_gdn_kburst_hits.load(std::memory_order_relaxed);
                    if (h > 0) std::fprintf(stderr, "strata q4-dispatch: gdn_ab_kburst=%llu\n", (unsigned long long) h);
                });
                return true;
            }();
            (void) reg;
            g_gdn_kburst_hits.fetch_add(1, std::memory_order_relaxed);
        }
        const dim3 grid((unsigned) ((2 * h_v + 7) / 8), (unsigned) ((n_tok + 3) / 4));
        gdn_ab_wide_kburst_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
            x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok);
        check("gdn_ab_wide_kburst");
        return;
    }
    if (n_tok > 8) {
#else
    if (n_tok > 8) {
        if ((n_embd & 255) == 0) {
            const dim3 grid((unsigned) ((2 * h_v + 7) / 8), (unsigned) ((n_tok + 3) / 4));
            gdn_ab_wide_kburst_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
                x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok);
            check("gdn_ab_wide_kburst");
            return;
        }
#endif
        const dim3 grid((unsigned) ((2 * h_v + 1) / 2), (unsigned) ((n_tok + 7) / 8));
        gdn_ab_tiled8_kernel<<<grid, 64, 0, (cudaStream_t) stream>>>(
            x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, gdn_ab_fast());
        check("gdn_ab_tiled8");
        return;
    }
    const unsigned blocks = (unsigned) ((2 * h_v + 1) / 2);
    cudaStream_t st = (cudaStream_t) stream;
    static const bool slots = [] { const char* flag = std::getenv("STRATA_AD102_GDN_COMMIT"); return flag && flag[0] == '1'; }();
    if (slots && n_tok == 8 && n_embd == 2048) {
        gdn_ab_slots_kernel<<<dim3(blocks, 4), 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, h_v);
        check("gdn_ab_slots");
        return;
    }
    switch (n_tok) {
        case 1: gdn_ab_multi_kernel<1, true><<<blocks, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, gdn_ab_fast()); break;
        case 2: gdn_ab_multi_kernel<2, true><<<blocks, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, gdn_ab_fast()); break;
        case 3: gdn_ab_multi_kernel<3, true><<<blocks, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, gdn_ab_fast()); break;
        case 4: gdn_ab_multi_kernel<4, true><<<blocks, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, gdn_ab_fast()); break;
        case 5: gdn_ab_multi_kernel<5, true><<<blocks, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, gdn_ab_fast()); break;
        case 6: gdn_ab_multi_kernel<6, true><<<blocks, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, gdn_ab_fast()); break;
        default: gdn_ab_multi_kernel<kVerifyNarrowT, false><<<blocks, 64, 0, st>>>(x, w_alpha, w_beta, dt, ssm_a, gate, beta, n_embd, h_v, n_tok, gdn_ab_fast()); break;
    }
    check("gdn_ab_multi");
}

#if !defined(__HIPCC__)
void gdn_step_norm_groups_deferred(const GdnDeferredGroups& groups, const float* h, int C, const float* gate,
        const float* beta, const float* z, const float* gamma, float eps, float* y, int hk, int hv, void* stream) {
    if (groups.n < 1 || groups.n > kVerifyMaxT || !h || !gate || !beta || !z || !gamma || !y || hk <= 0 || hv <= 0 || hv % hk || C < S * (2 * hk + hv)) {
        std::fprintf(stderr, "gdn_step_norm_groups_deferred: invalid arguments\n"); std::abort();
    }
    for (int i = 0; i < groups.n; ++i) {
        if (!groups.state[i] || !groups.deferred[i] || groups.ntok[i] != 1 || groups.first[i] < 0 || groups.first[i] >= kVerifyMaxT) {
            std::fprintf(stderr, "gdn_step_norm_groups_deferred: invalid group %d\n", i); std::abort();
        }
    }
    gdn_deferred_kernel<<<dim3((unsigned)hv, (unsigned)groups.n), dim3(S, RG), 0, (cudaStream_t)stream>>>(groups, h, C, gate, beta, z, gamma, eps, y, hk, hv);
    check("gdn_step_norm_groups_deferred");
}

void gdn_deferred_flush(float* state, GdnDeferredHead* deferred, int hv, void* stream) {
    if (!state || !deferred || hv <= 0) { std::fprintf(stderr, "gdn_deferred_flush: invalid arguments\n"); std::abort(); }
    gdn_deferred_flush_kernel<<<(unsigned)hv, dim3(S, RG), 0, (cudaStream_t)stream>>>(state, deferred, hv);
    check("gdn_deferred_flush");
}
#endif  // !__HIPCC__


void gdn_step_norm_groups(const GdnGroups& groups, const float* h, int conv_channels, const float* gate, const float* beta,
                          const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, bool commit,
                          void* stream, bool state_only) {
    if (groups.n < 1 || groups.n > kVerifyMaxT || !h || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v % h_k) {
        std::fprintf(stderr, "gdn_step_norm_groups: invalid arguments\n");
        std::exit(1);
    }
    for (int i = 0; i < groups.n; ++i)
        if (!groups.state[i] || groups.ntok[i] < 1 || groups.ntok[i] > kVerifyMaxT || (commit && !groups.keep[i])) {
            std::fprintf(stderr, "gdn_step_norm_groups: invalid group %d\n", i);
            std::exit(1);
        }
    const dim3 g1((unsigned) h_v, (unsigned) groups.n), b1(S, RG);
    // the kernel gdn_step_norm_multi picks for these calls: a window's rows (all outputs, no keep) or a commit of
    // one-row groups (keep, t_out_begin 0)
    if (commit)
        gdn_step_norm_multi_kernel<false, false><<<g1, b1, 0, (cudaStream_t) stream>>>(
            nullptr, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, 0, nullptr, state_only ? kVerifyMaxT : 0, nullptr, groups);
    else
        gdn_step_norm_multi_kernel<true, false><<<g1, b1, 0, (cudaStream_t) stream>>>(
            nullptr, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, 0, nullptr, 0, nullptr, groups);
    check("gdn_step_norm_groups");
}

void gdn_step_norm_groups_q8(const GdnGroups& groups, const float* h, int conv_channels, const float* gate, const float* beta,
                             const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, bool commit,
                             void* stream, bool state_only, void* xq_out) {
    if (state_only || xq_out == nullptr) {
        gdn_step_norm_groups(groups, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, commit, stream, state_only);
        return;
    }
    if (groups.n < 1 || groups.n > kVerifyMaxT || !h || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v % h_k) {
        std::fprintf(stderr, "gdn_step_norm_groups_q8: invalid arguments\n");
        std::exit(1);
    }
    for (int i = 0; i < groups.n; ++i)
        if (!groups.state[i] || groups.ntok[i] < 1 || groups.ntok[i] > kVerifyMaxT || (commit && !groups.keep[i])) {
            std::fprintf(stderr, "gdn_step_norm_groups_q8: invalid group %d\n", i);
            std::exit(1);
        }
    const dim3 g1((unsigned) h_v, (unsigned) groups.n), b1(S, RG);
    if (commit)
        gdn_step_norm_multi_kernel<false, true><<<g1, b1, 0, (cudaStream_t) stream>>>(
            nullptr, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, 0, nullptr, 0, (GdnQ81*) xq_out, groups);
    else
        gdn_step_norm_multi_kernel<true, true><<<g1, b1, 0, (cudaStream_t) stream>>>(
            nullptr, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, 0, nullptr, 0, (GdnQ81*) xq_out, groups);
    check("gdn_step_norm_groups_q8");
}

#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
namespace { thread_local cudaEvent_t t_norm_event = nullptr; }
void gdn_norm_waits_for(cudaEvent_t event) { t_norm_event = event; }
#endif

void gdn_step_norm_multi(float* state, const float* h, int conv_channels, const float* gate, const float* beta,
                         const float* z, const float* gamma, float eps, float* y, int h_k, int h_v, int n_tok,
                         const int32_t* n_keep, void* stream, int t_out_begin, void* xq_out) {
    GdnQ81* const xq = static_cast<GdnQ81*>(xq_out);   // S26: non-null = also the outputs' q8_1 (STRATA_QFUSE)
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    cudaEvent_t late_z = t_norm_event;
    t_norm_event = nullptr;
    auto z_now = [&] { if (late_z != nullptr) { (void) cudaStreamWaitEvent((cudaStream_t) stream, late_z, 0); late_z = nullptr; } };
#endif
    // n_tok: up to kVerifyLongT (a long window's second token group replays the state from its first token); the
    // default kernels loop over the tokens, the STRATA_GDN_SPLIT ones hold kVerifyMaxT per thread
    static const int split_min_t = [] {
        if (const char* v = std::getenv("STRATA_GDN_SPLIT")) {
            if (v[0] == '\0' || v[0] == '0') return 0;
            const int n = std::atoi(v);
            return n > 1 ? n : 2;
        }
#if !defined(__HIPCC__)
        if constexpr (kVerifyMaxT >= 16) {
            if (!strata::qwen_defaults_026()) {
                int dev = 0, maj = 0, mnr = 0;
                if (cudaGetDevice(&dev) == cudaSuccess &&
                    cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                    cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                    (strata::sm120_default(maj, mnr) || (strata::cc_of(maj, mnr) == 86 && strata::sm86_series())) && strata::nv8211_device(dev)) {
                    return 16;
                }
                (void) cudaGetLastError();
            }
        }
#endif
        return 0;
    }();
    const bool split = split_min_t > 0;
    if (!state || !h || !gate || !beta || !z || !gamma || !y || h_k <= 0 || h_v % h_k || n_tok < 1 ||
        n_tok > (split ? kVerifyMaxT : kVerifyLongT)) {
        std::fprintf(stderr, "gdn_step_norm_multi: invalid arguments\n");
        std::exit(1);
    }
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (strata::core::r9700_q4_active() && strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_GDN_SPLIT8", false) &&
        n_tok <= kVerifyMaxT && (((uintptr_t) h & 15u) == 0) && ((conv_channels & 3) == 0)) {
        cudaStream_t st = (cudaStream_t) stream;
        const bool want_out = (t_out_begin < n_tok);
        const bool ro_state = (n_keep == nullptr);
        const dim3 gridw((unsigned) h_v, S / 8u);
        if (want_out && ro_state) {
            gdn_step_split8_r97_kernel<true, true><<<gridw, 32u, 0, st>>>(
                state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, nullptr, t_out_begin);
        } else if (want_out && !ro_state) {
            gdn_step_split8_r97_kernel<true, false><<<gridw, 32u, 0, st>>>(
                state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin);
        } else if (!want_out && ro_state) {
            return;
        } else {
            gdn_step_split8_r97_kernel<false, false><<<gridw, 32u, 0, st>>>(
                state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin);
        }
        if (want_out) {
            const dim3 ng((unsigned) h_v, (unsigned) (n_tok - t_out_begin));
            if (xq) gdn_out_norm_r97_kernel<true><<<ng, (unsigned) S, 0, st>>>(
                z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, xq);
            else gdn_out_norm_r97_kernel<false><<<ng, (unsigned) S, 0, st>>>(
                z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, nullptr);
        }
        check("gdn_step_norm_multi (r97_split8)");
        return;
    }
#endif
#if !defined(__HIPCC__) && STRATA_VERIFY_MAX_T >= 8
    {
        // STRATA_GDN_PIPE_T8=1 (opt-in, CUDA sm_80+): 0-ULP bit-exact 2-warp double-buffered cp.async.cg GDN
        // recurrence (256 CTAs x 64t, CH=4) + 128-thread PDL output norm for T>=2 (mode 14).
        // STRATA_GDN_W64_PIPE: =0 disables; =1/2/4 (WARPS=1/2/4) for T>=16; =8/14 (WARPS=1/2) for T>=2; =9/10/12 (WARPS=1/2/4) for T>=1.
        const int w64_pipe_mode = [] {
            static const int env_mode = [] {
                if (const char* t8 = std::getenv("STRATA_GDN_PIPE_T8")) {
                    if (t8[0] == '1' && t8[1] == '\0') return 14;
                }
                const char* v = std::getenv("STRATA_GDN_W64_PIPE");
                if (v == nullptr) return -1;
                if (v[0] == '\0' || v[0] == '0') return 0;
                const int m = std::atoi(v);
                return (m == 1 || m == 2 || m == 4 || m == 8 || m == 9 || m == 10 || m == 12 || m == 14) ? m : 1;
            }();
            if (env_mode == 0) return 0;
            if constexpr (kVerifyMaxT < 16) {
#ifdef STRATA_RTX30_CUDA
                if (env_mode < 0 && strata::core::rtx30_q4_request().mode == 0) return 0;
#else  // not STRATA_RTX30_CUDA: the base text
                if (env_mode < 0) return 0;
#endif  // STRATA_RTX30_CUDA
            }
            static std::atomic<int> cache[64]{};   // 0 = uncached, otherwise (mode + 1)
            int dev = 0;
            if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
                (void) cudaGetLastError();
                return 0;
            }
            int c = cache[dev].load(std::memory_order_acquire);
            if (c == 0) {
                int resolved = 0;
                cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
                const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
                cudaFuncAttributes fa{};
                const bool bin_ok = cudaFuncGetAttributes(&fa, gdn_step_w64_pipe_kernel<1, 4, true, true>) == cudaSuccess &&
                                    fa.binaryVersion >= 80 && fa.ptxVersion >= 80;
                if (!bin_ok) {
                    (void) cudaGetLastError();
                } else if (env_mode > 0) {
                    resolved = env_mode;
#ifdef STRATA_RTX30_CUDA
                } else if (strata::core::rtx30_q4_active(dev) &&
                           strata::core::rtx30_q4_env_sub("STRATA_RTX30_Q4_GDN_PIPE", true)) {
                    resolved = 14;
#endif  // STRATA_RTX30_CUDA
                } else if constexpr (kVerifyMaxT >= 16) {
                    if (!strata::qwen_defaults_026() && strata::sm120_series() &&
                        fa.binaryVersion >= 90 && fa.ptxVersion >= 90) {
                        int maj = 0, mnr = 0;
                        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
                            if (strata::is_sm120(maj, mnr) && strata::nv8211_device(dev)) resolved = 1;
                        } else {
                            (void) cudaGetLastError();
                        }
                    }
                }
                if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&prev_mode);
                c = resolved + 1;
                cache[dev].store(c, std::memory_order_release);
            }
            return c - 1;
        }();
        const int pipe_min_t = (w64_pipe_mode >= 9 && w64_pipe_mode <= 12) ? 1 : ((w64_pipe_mode == 8 || w64_pipe_mode == 14) ? 2 : 16);
        const bool pipe_align = (((uintptr_t) h & 15u) == 0) && ((conv_channels & 3) == 0);
        if (w64_pipe_mode > 0 && pipe_align && n_tok >= pipe_min_t && n_tok <= kVerifyMaxT) {
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
            z_now();
#endif
            cudaStream_t st = (cudaStream_t) stream;
            const bool want_out = (t_out_begin < n_tok);
            const bool ro_state = (n_keep == nullptr);
            auto launch_pipe = [&](auto warps_tag) {
                constexpr int W = decltype(warps_tag)::value;
                const dim3 gridw((unsigned) h_v, S / (GS_COLS8 * W));
                const dim3 blockw(W * 32);
                if (want_out && ro_state)
                    launch_pdl(gdn_step_w64_pipe_kernel<W, 4, true, true>, gridw, blockw, 0, st,
                               state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, nullptr, t_out_begin);
                else if (want_out && !ro_state)
                    launch_pdl(gdn_step_w64_pipe_kernel<W, 4, true, false>, gridw, blockw, 0, st,
                               state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin);
                else if (!want_out && ro_state)
                    return;   // no outputs and read-only state: no-op
                else
                    launch_pdl(gdn_step_w64_pipe_kernel<W, 4, false, false>, gridw, blockw, 0, st,
                               state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin);
            };
            if (w64_pipe_mode == 2 || w64_pipe_mode == 10 || w64_pipe_mode == 14) launch_pipe(std::integral_constant<int, 2>{});
            else if (w64_pipe_mode == 4 || w64_pipe_mode == 12) launch_pipe(std::integral_constant<int, 4>{});
            else launch_pipe(std::integral_constant<int, 1>{});
            if (want_out) {
                const dim3 ng((unsigned) h_v, (unsigned) (n_tok - t_out_begin));
                if (xq) launch_pdl(gdn_out_norm_pdl_128_kernel<true>, ng, dim3(S), 0, st,
                                   z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, xq);
                else launch_pdl(gdn_out_norm_pdl_128_kernel<false>, ng, dim3(S), 0, st,
                                z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, nullptr);
            }
            check("gdn_step_norm_multi (w64_pipe)");
            return;
        }
        const int bv8_min_t = [] {
            static const int env_min_t = [] {
                const char* v = std::getenv("STRATA_GDN_BV8");
                if (v == nullptr) return -1;
                if (v[0] == '\0' || v[0] == '0') return 0;
                const int n = std::atoi(v);
                const int clamped = n > 1 ? n : 2;
                return clamped > kVerifyMaxT + 1 ? kVerifyMaxT + 1 : clamped;
            }();
            if (env_min_t == 0) return 0;
            if constexpr (kVerifyMaxT < 16) {
#ifdef STRATA_RTX30_CUDA
                if (env_min_t < 0 && strata::core::rtx30_q4_request().mode == 0) return 0;
#else  // not STRATA_RTX30_CUDA: the base text
                if (env_min_t < 0) return 0;
#endif  // STRATA_RTX30_CUDA
            }
            static std::atomic<int> cache[64]{};   // 0 = uncached, otherwise (min_t + 1)
            int dev = 0;
            if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
                (void) cudaGetLastError();
                return 0;
            }
            int c = cache[dev].load(std::memory_order_relaxed);
            if (c == 0) {
                int resolved = 0;
                cudaFuncAttributes fa{};
                const bool bin_ok = cudaFuncGetAttributes(&fa, gdn_step_split8_kernel<true, true>) == cudaSuccess &&
                                    fa.binaryVersion >= 75 && fa.ptxVersion >= 75;
                if (!bin_ok) {
                    (void) cudaGetLastError();
                } else if (env_min_t > 0) {
                    resolved = env_min_t;
#ifdef STRATA_RTX30_CUDA
                } else if (strata::core::rtx30_q4_active(dev) &&
                           strata::core::rtx30_q4_env_sub("STRATA_RTX30_Q4_GDN_BV8", false)) {
                    resolved = 2;
#endif  // STRATA_RTX30_CUDA
                } else if constexpr (kVerifyMaxT >= 16) {
                    if (!strata::qwen_defaults_026() && strata::sm120_series() &&
                        fa.binaryVersion >= 90 && fa.ptxVersion >= 90) {
                        int maj = 0, mnr = 0;
                        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) {
                            if (strata::is_sm120(maj, mnr) && strata::nv8211_device(dev)) resolved = 2;
                        } else {
                            (void) cudaGetLastError();
                        }
                    }
                }
                c = resolved + 1;
                cache[dev].store(c, std::memory_order_relaxed);
            }
            return c - 1;
        }();
        // Clamp default BV8 (bv8_min_t < 16) to T <= 15: T=4 (-15.2%) & T=8 (-32.6%) saturate all 170 SMs
        // with 512 1-warp CTAs, while T=16..64 stay on the 128-CTA split kernel (4x fewer redundant k/q loads).
        const int bv8_max_t = (bv8_min_t < 16) ? 15 : kVerifyMaxT;
        if (bv8_min_t > 0 && t_out_begin < n_tok && n_tok <= bv8_max_t && (n_tok - t_out_begin >= bv8_min_t)) {
            const dim3 grid8((unsigned) h_v, S / GS_COLS8);
            cudaStream_t st = (cudaStream_t) stream;
            if (n_keep == nullptr) {
                launch_pdl(gdn_step_split8_kernel<true, true>, grid8, dim3(32), 0, st,
                           state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, nullptr, t_out_begin);
            } else {
                launch_pdl(gdn_step_split8_kernel<true, false>, grid8, dim3(32), 0, st,
                           state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin);
            }
            const dim3 ng((unsigned) h_v, (unsigned) (n_tok - t_out_begin));
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
            z_now();
#endif
            if (xq) launch_pdl(gdn_out_norm_pdl_kernel<true>, ng, dim3(S, RG), 0, st, z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, xq);
            else launch_pdl(gdn_out_norm_pdl_kernel<false>, ng, dim3(S, RG), 0, st, z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, nullptr);
            check("gdn_step_norm_multi (bv8)");
            return;
        }
    }
#endif
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
    z_now();
#endif
    // S26: the split runs where it is faster (n_tok >= split_min_t; STRATA_GDN_SPLIT=16 keeps T<=15 on single-kernel
    // fused path for fresh decode while saturating all 82 SMs with 128 blocks at T=16..64!)
    if (split && (t_out_begin >= n_tok ? (n_tok >= split_min_t) : (n_tok - t_out_begin >= split_min_t))) {
        const dim3 grid((unsigned) h_v, S / GS_COLS), block(GS_COLS, RG);
        constexpr int kReplayWideT = kVerifyMaxT > 16 ? 16 : kVerifyMaxT;
        if (t_out_begin >= n_tok && n_tok <= kReplayWideT) {   // no outputs (the commit): the state only
            if (n_tok > kVerifyNarrowT)
                gdn_state_replay_kernel<kReplayWideT><<<grid, block, 0, (cudaStream_t) stream>>>(
                    state, h, conv_channels, gate, beta, h_k, h_v, n_tok, n_keep);
            else
                gdn_state_replay_kernel<kVerifyNarrowT><<<grid, block, 0, (cudaStream_t) stream>>>(
                    state, h, conv_channels, gate, beta, h_k, h_v, n_tok, n_keep);
        } else if (t_out_begin >= n_tok) {
            if (n_keep != nullptr) {
                gdn_step_commit_kernel<false><<<dim3((unsigned) h_v, 4u), dim3(32, RG), 0, (cudaStream_t) stream>>>(
                    state, h, conv_channels, gate, beta, h_k, h_v, n_keep, n_tok);
            } else {
                gdn_step_split_kernel<false><<<grid, block, 0, (cudaStream_t) stream>>>(
                    state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, nullptr, t_out_begin);
            }
        } else {
            gdn_step_split_kernel<true><<<grid, block, 0, (cudaStream_t) stream>>>(
                state, h, conv_channels, gate, beta, y, h_k, h_v, n_tok, n_keep, t_out_begin);
            const dim3 ng((unsigned) h_v, (unsigned) (n_tok - t_out_begin));
            if (xq) gdn_out_norm_kernel<true><<<ng, dim3(S, RG), 0, (cudaStream_t) stream>>>(z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, xq);
            else gdn_out_norm_kernel<false><<<ng, dim3(S, RG), 0, (cudaStream_t) stream>>>(z, gamma, eps, y, h_v, n_tok, n_keep, t_out_begin, nullptr);
        }
        check("gdn_step_norm_multi (split)");
        return;
    }
    static const bool commit_split = [] {
        const char* e = std::getenv("STRATA_GDN_COMMIT_SPLIT");
        return !e || e[0] != '0';
    }();
    if (commit_split && n_keep != nullptr && t_out_begin >= n_tok) {
        static const bool dbg = [] { const char* e = std::getenv("STRATA_DBG_GDN"); return e && e[0] == '1'; }();
        if (dbg) gdn_step_commit_kernel<true><<<dim3((unsigned) h_v, 4u), dim3(32, RG), 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, h_k, h_v, n_keep, n_tok);
        else gdn_step_commit_kernel<false><<<dim3((unsigned) h_v, 4u), dim3(32, RG), 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, h_k, h_v, n_keep, n_tok);
        check("gdn_step_commit");
        return;
    }
    const dim3 g1((unsigned) h_v), b1(S, RG);
    const bool all_out = n_keep == nullptr && t_out_begin <= 0;
    if (xq && t_out_begin < n_tok) {
        if (all_out) gdn_step_norm_multi_kernel<true, true><<<g1, b1, 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, nullptr, 0, xq);
        else gdn_step_norm_multi_kernel<false, true><<<g1, b1, 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, n_keep, t_out_begin, xq);
    } else if (all_out) {
        gdn_step_norm_multi_kernel<true, false><<<g1, b1, 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, nullptr, 0, nullptr);
    } else {
        gdn_step_norm_multi_kernel<false, false><<<g1, b1, 0, (cudaStream_t) stream>>>(
            state, h, conv_channels, gate, beta, z, gamma, eps, y, h_k, h_v, n_tok, n_keep, t_out_begin, nullptr);
    }
    check("gdn_step_norm_multi");
}
