// dflash2: verify_kernels_coop_wrappers
// dflash2 verify: gdn_mixer_coop_init_r97 and gdn_mixer_coop_r97 - the cooperative mixer entry points.

#pragma once

void gdn_mixer_coop_init_r97() {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (!strata::core::r9700_q4_active()) return;
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64) {
        gdn_coop_ensure_scratch(dev);
    }
#endif
}

bool gdn_mixer_coop_r97(float* state, const float* conv_hist, const float* qkv, const float* conv_w,
                        float* h_out, const float* xm, const uint16_t* wa, const uint16_t* wb,
                        const float* dt, const float* ssm_a, float* gate_out, float* beta_out,
                        const float* z, const float* gamma, float eps, float* y_out,
                        int conv_channels, int h_k, int h_v, int n_tok, void* xq_out, void* stream) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (!strata::core::r9700_q4_active()) return false;
    const bool is_exact = strata::core::r9700_q4_exact();
    static const bool on = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_GDN_COOP", true);
    static const bool ex_on = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_GDN_COOP_EXACT", true);
    if (!on || (is_exact && !ex_on)) return false;
    if (conv_channels != 8192 || h_k != 16 || h_v != 32 || n_tok < 2 || n_tok > 32) return false;
    if ((((uintptr_t) h_out & 15u) != 0) || (((uintptr_t) qkv & 15u) != 0)) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    cudaStream_t st = (cudaStream_t) stream;
    if (g_gdn_coop_scr[dev].ab_part == nullptr) {
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cap_st) == cudaSuccess && cap_st == cudaStreamCaptureStatusNone)
            gdn_coop_ensure_scratch(dev);
    }
    const auto& scr = g_gdn_coop_scr[dev];
    if (scr.ab_part == nullptr || scr.sq_half == nullptr || scr.bar == nullptr) return false;
    GdnQ81* xq = static_cast<GdnQ81*>(xq_out);
    if (is_exact) {
        if (n_tok <= 16) {
            if (xq) gdn_mixer_coop_r97_kernel<1, true, true><<<64u, 256u, 0, st>>>(
                state, conv_hist, qkv, conv_w, h_out, xm, wa, wb, dt, ssm_a, gate_out, beta_out,
                z, gamma, eps, y_out, xq, scr.ab_part, scr.sq_half, scr.bar, n_tok);
            else gdn_mixer_coop_r97_kernel<1, false, true><<<64u, 256u, 0, st>>>(
                state, conv_hist, qkv, conv_w, h_out, xm, wa, wb, dt, ssm_a, gate_out, beta_out,
                z, gamma, eps, y_out, nullptr, scr.ab_part, scr.sq_half, scr.bar, n_tok);
        } else {
            if (xq) gdn_mixer_coop_r97_kernel<2, true, true><<<64u, 256u, 0, st>>>(
                state, conv_hist, qkv, conv_w, h_out, xm, wa, wb, dt, ssm_a, gate_out, beta_out,
                z, gamma, eps, y_out, xq, scr.ab_part, scr.sq_half, scr.bar, n_tok);
            else gdn_mixer_coop_r97_kernel<2, false, true><<<64u, 256u, 0, st>>>(
                state, conv_hist, qkv, conv_w, h_out, xm, wa, wb, dt, ssm_a, gate_out, beta_out,
                z, gamma, eps, y_out, nullptr, scr.ab_part, scr.sq_half, scr.bar, n_tok);
        }
    } else if (n_tok <= 16) {
        if (xq) gdn_mixer_coop_r97_kernel<1, true, false><<<64u, 512u, 0, st>>>(
            state, conv_hist, qkv, conv_w, h_out, xm, wa, wb, dt, ssm_a, gate_out, beta_out,
            z, gamma, eps, y_out, xq, scr.ab_part, scr.sq_half, scr.bar, n_tok);
        else gdn_mixer_coop_r97_kernel<1, false, false><<<64u, 512u, 0, st>>>(
            state, conv_hist, qkv, conv_w, h_out, xm, wa, wb, dt, ssm_a, gate_out, beta_out,
            z, gamma, eps, y_out, nullptr, scr.ab_part, scr.sq_half, scr.bar, n_tok);
    } else {
        if (xq) gdn_mixer_coop_r97_kernel<2, true, false><<<64u, 512u, 0, st>>>(
            state, conv_hist, qkv, conv_w, h_out, xm, wa, wb, dt, ssm_a, gate_out, beta_out,
            z, gamma, eps, y_out, xq, scr.ab_part, scr.sq_half, scr.bar, n_tok);
        else gdn_mixer_coop_r97_kernel<2, false, false><<<64u, 512u, 0, st>>>(
            state, conv_hist, qkv, conv_w, h_out, xm, wa, wb, dt, ssm_a, gate_out, beta_out,
            z, gamma, eps, y_out, nullptr, scr.ab_part, scr.sq_half, scr.bar, n_tok);
    }
    return cudaGetLastError() == cudaSuccess;
#else
    (void) state; (void) conv_hist; (void) qkv; (void) conv_w; (void) h_out; (void) xm;
    (void) wa; (void) wb; (void) dt; (void) ssm_a; (void) gate_out; (void) beta_out;
    (void) z; (void) gamma; (void) eps; (void) y_out; (void) conv_channels;
    (void) h_k; (void) h_v; (void) n_tok; (void) xq_out; (void) stream;
    return false;
#endif
}
