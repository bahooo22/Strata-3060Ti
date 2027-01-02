// ncx: ncx_hip_iq_try_launch_pairs.cuh - try_launch_expert_pairs_iq_hip

#pragma once

inline bool try_launch_expert_pairs_iq_hip(
    const ExpDesc* tab, const int* d_ids, const int* d_pairs, int np, int K10, float clamp_scale,
    ExpertScratch& sc, cudaStream_t st, int mode, int cur_T) {
    static const int hip_iq_on = std::getenv("NCX_HIP_IQ") ? std::atoi(std::getenv("NCX_HIP_IQ")) : 1;
    if (!hip_iq_on || g_iq_layer_c1 == 0 || g_iq_layer_c2 == 0) return false;
    const int c1 = g_iq_layer_c1;
    const int c2 = g_iq_layer_c2;

    // Path A: Grouped Prefill (cur_T >= 32, full W1+W2 pass, sc.aq & sc.as available)
    static const int grp_env = std::getenv("NCX_HIP_IQ_GRP") ? std::atoi(std::getenv("NCX_HIP_IQ_GRP")) : 1;
    if (grp_env != 0 && cur_T >= 32 && mode == 0 && sc.h != nullptr && sc.aq != nullptr && sc.as != nullptr &&
        c1 != DC_Q4_K && c2 != DC_Q4_K) {
        const int gen = hip_grouped_arch_gen();
        if (gen == 11 || gen == 12) {
            auto& gs = cur_iq_grp();
            const int need2 = 512 + (np + 15) / 16;
            if (np > gs.cap1) {
                if (gs.order) cudaFree(gs.order);
                gs.cap1 = std::max(np, 4096);
                if (cudaMalloc(&gs.order, static_cast<size_t>(gs.cap1) * sizeof(int)) != cudaSuccess) { (void)cudaGetLastError(); gs.cap1 = 0; }
            }
            if (need2 > gs.cap2) {
                if (gs.wl) cudaFree(gs.wl);
                gs.cap2 = std::max(need2, 2048);
                if (cudaMalloc(&gs.wl, static_cast<size_t>(gs.cap2) * 9 * sizeof(int)) != cudaSuccess) { (void)cudaGetLastError(); gs.cap2 = 0; }
            }
            if (!gs.ng) {
                if (cudaMalloc(&gs.ng, 4 * sizeof(int)) != cudaSuccess) { (void)cudaGetLastError(); gs.ng = nullptr; }
            }
            if (gs.order && gs.wl && gs.ng) {
                const int stride = gs.cap2;
                int* b_e = gs.wl;
                int* b_s = gs.wl + 3 * stride;
                int* b_c = gs.wl + 6 * stride;
                static const int iq_gfx12 = std::getenv("NCX_IQ_GFX12") ? std::atoi(std::getenv("NCX_IQ_GFX12")) : 1;
                if (iq_gfx12 != 0 && gen == 12 && is_iq_fast_gfx12_code(c1) && is_iq_fast_gfx12_code(c2)) {
                    launch_iq_fast_w1_w2_gfx12(c1, c2, tab, d_ids, d_pairs, np, K10, clamp_scale, sc,
                                               gs.order, b_e, b_s, b_c, stride, gs.ng, cur_T, st);
                } else {
                    k_group_pairs_iq_bkt2_hip<<<1, 1024, 0, st>>>(tab, d_ids, d_pairs, np, gs.order, b_e, b_s, b_c, stride, gs.ng);
                    NCX_HIPIQ_SWITCH_NOWMMA_Q4K(c1, launch_w1_wmma_bkt, tab, gs.order, b_e, b_s, b_c, stride, gs.ng, np, sc.z, K10, sc.h, st);
                    if (g_probe) g_probe("x_w1");
                    k_expert_act_q8_hip<<<dim3(4096 / 1024, np), 256, 0, st>>>(tab, d_ids, d_pairs, sc.h, clamp_scale, sc.aq, sc.as);
                    NCX_HIPIQ_SWITCH_NOWMMA_Q4K(c2, launch_w2_wmma_bkt, tab, gs.order, b_e, b_s, b_c, stride, gs.ng, np, sc.aq, sc.as, sc.y, st);
                    if (g_probe) g_probe("x_w2");
                }
                return true;
            }
        } else if (gen == 10) {
            auto& gs = cur_iq_grp();
            const int need2 = 512 + (np + 7) / 8;
            if (np > gs.cap1) {
                if (gs.order) cudaFree(gs.order);
                gs.cap1 = std::max(np, 4096);
                if (cudaMalloc(&gs.order, static_cast<size_t>(gs.cap1) * sizeof(int)) != cudaSuccess) { (void)cudaGetLastError(); gs.cap1 = 0; }
            }
            if (need2 > gs.cap2) {
                if (gs.wl) cudaFree(gs.wl);
                gs.cap2 = std::max(need2, 2048);
                if (cudaMalloc(&gs.wl, static_cast<size_t>(gs.cap2) * 9 * sizeof(int)) != cudaSuccess) { (void)cudaGetLastError(); gs.cap2 = 0; }
            }
            if (!gs.ng) {
                if (cudaMalloc(&gs.ng, 4 * sizeof(int)) != cudaSuccess) { (void)cudaGetLastError(); gs.ng = nullptr; }
            }
            if (gs.order && gs.wl && gs.ng) {
                int8_t* zq = reinterpret_cast<int8_t*>(sc.h);
                float* zsc = sc.h + (((static_cast<size_t>(cur_T) * 768u) + 15u) >> 2);
                k_quant_zb_hip<<<cur_T, 96, 0, st>>>(sc.z, cur_T, zq, zsc);
                static const bool use_2d = !std::getenv("NCX_HIP_IQ_2D") || std::atoi(std::getenv("NCX_HIP_IQ_2D")) != 0;
                if (use_2d) {
                    const int stride = gs.cap2;
                    int* b_e = gs.wl;
                    int* b_s = gs.wl + 3 * stride;
                    int* b_c = gs.wl + 6 * stride;
                    k_group_pairs_r2_bkt2<false><<<1, 1024, 0, st>>>(tab, d_ids, d_pairs, np, gs.order, nullptr, b_e, b_s, b_c, stride, gs.ng);
                    NCX_HIPIQ_SWITCH_NOWMMA_Q4K(c1, launch_w1_r2_bkt, tab, gs.order, b_e, b_s, b_c, stride, gs.ng, np, zq, zsc, K10, clamp_scale, sc.aq, sc.as, st);
                    if (g_probe) g_probe("x_w1");
                    NCX_HIPIQ_SWITCH_NOWMMA_Q4K(c2, launch_w2_r2_bkt, tab, gs.order, b_e, b_s, b_c, stride, gs.ng, np, sc.aq, sc.as, sc.y, st);
                    if (g_probe) g_probe("x_w2");
                } else {
                    int* wl_e = gs.wl;
                    int* wl_s = gs.wl + gs.cap2;
                    int* wl_c = gs.wl + 2 * gs.cap2;
                    const int need2_16 = 512 + (np + 15) / 16;
                    k_group_pairs_t<16><<<1, 1024, 0, st>>>(tab, d_ids, d_pairs, np, gs.order, wl_e, wl_s, wl_c, gs.ng);
                    NCX_HIPIQ_SWITCH_ALL(c1, launch_w1_r2_one, tab, gs.order, wl_e, wl_s, wl_c, gs.ng, need2_16, zq, zsc, K10, clamp_scale, sc.aq, sc.as, st);
                    if (g_probe) g_probe("x_w1");
                    NCX_HIPIQ_SWITCH_ALL(c2, launch_w2_r2_one, tab, gs.order, wl_e, wl_s, wl_c, gs.ng, need2_16, sc.aq, sc.as, sc.y, st);
                    if (g_probe) g_probe("x_w2");
                }
                return true;
            }
        }
    }

    // Path B: Deduplicated T = 2..8 Verify (1..4 pairs sharing an expert decode weights ONCE; 100% bit-exact!)
    // Default ON on RDNA2 (gen == 10), OFF on RDNA3/3.5/4 (override via NCX_HIP_IQ_DEDUP=0|1).
    static const int dedup_env = std::getenv("NCX_HIP_IQ_DEDUP") ? std::atoi(std::getenv("NCX_HIP_IQ_DEDUP")) : -1;
    const bool dedup_on = (dedup_env >= 0) ? (dedup_env != 0) : (hip_grouped_arch_gen() == 10);
    hipdedup::VerifyScratch* vs = hipdedup::ensure_scratch();
    if (dedup_on && cur_T >= 2 && cur_T <= 8 && np >= 2 && np <= hipdedup::MAX_VP && vs) {
        hipdedup::k_group_verify_hip<<<1, 128, 0, st>>>(
            d_ids, d_pairs, np, vs->it_exp, vs->it_cnt, vs->it_p, vs->n_it);
        if (mode != 2) {
            NCX_HIPIQ_SWITCH_ALL(c1, launch_w1_dedup_one, tab, np, sc.z, K10, clamp_scale, sc.h, st);
        }
        if (g_probe) g_probe("x_w1");
        if (mode != 1) {
            if (g_iq_layer_colw2 != nullptr && colw2::is_supported_code(c2)) {
                colw2::launch_w2(c2, tab, g_iq_layer_colw2, d_ids, d_pairs, np, sc.h, sc.y, st);
            } else {
                NCX_HIPIQ_SWITCH_ALL(c2, launch_w2_dedup_one, tab, np, sc.h, sc.y, st);
            }
        }
        if (g_probe) g_probe("x_w2");
        return true;
    }

    // Path C: Single-Pair Wave32 DP4A IQ* / R4 Experts (T=1 decode or small fallback)
    // A/B measured: RDNA4 (R9700) wins with pre-quantized zb (-0.095 ms/tok); RDNA3.5 (Strix Halo) wins without (+0.063 ms/tok).
    static const int xpreq_env = std::getenv("NCX_HIP_XPREQ") ? std::atoi(std::getenv("NCX_HIP_XPREQ")) : -1;
    const bool xpreq_on = (xpreq_env >= 0) ? (xpreq_env != 0) : (hip_grouped_arch_gen() >= 12);
    auto& ab = cur_act_buf();
    if (mode != 2) {
        if (xpreq_on && cur_T >= 1 && cur_T <= 8 && ab.zbq && ab.zbsc) {
            k_quant_zb_hip<<<cur_T, 96, 0, st>>>(sc.z, cur_T, ab.zbq, ab.zbsc);
            NCX_HIPIQ_SWITCH_ALL(c1, launch_w1_one_preq, tab, d_ids, d_pairs, np, ab.zbq, ab.zbsc, K10, clamp_scale, sc.h, st);
        } else {
            NCX_HIPIQ_SWITCH_ALL(c1, launch_w1_one, tab, d_ids, d_pairs, np, sc.z, K10, clamp_scale, sc.h, st);
        }
    }
    if (g_probe) g_probe("x_w1");
    if (mode != 1) {
        if (ab.w2_zstat && np > 0) k_w2_zstat_hip<<<np, 256, 0, st>>>(tab, d_ids, d_pairs, sc.h, ab.w2_zstat);
        if (g_iq_layer_colw2 != nullptr && cur_T <= 8 && colw2::is_supported_code(c2)) {
            colw2::launch_w2(c2, tab, g_iq_layer_colw2, d_ids, d_pairs, np, sc.h, sc.y, st);
        } else {
            NCX_HIPIQ_SWITCH_ALL(c2, launch_w2_one, tab, d_ids, d_pairs, np, sc.h, sc.y, st);
        }
    }
    if (g_probe) g_probe("x_w2");
    return true;
}

// P18: Single-pass HIP GGUF IQ/R4 -> (int8_t wq[N, K], float wsc[N, K/64]) decoder for direct INT8 WMMA prompt GEMM.
template <int CODE>
__global__ void __launch_bounds__(256) k_decode_iq_to_q8_64_hip(
    const uint8_t* __restrict__ src, int n_sb, int8_t* __restrict__ wq, float* __restrict__ wsc) {
    constexpr int SBB = sb_bytes_const(CODE);
    const int sb_idx = (static_cast<int>(blockIdx.x) * 8) + (static_cast<int>(threadIdx.x) >> 5);
    if (sb_idx >= n_sb) return;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    int w0 = 0, w1 = 0;
    float sc = 0.0f, mn = 0.0f;
    dec8_i8<CODE>(src + static_cast<size_t>(sb_idx) * static_cast<size_t>(SBB), lane, w0, w1, sc, mn);
    float v[8];
    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float a = static_cast<float>(static_cast<int8_t>((w0 >> (8 * k)) & 0xFF));
        const float b = static_cast<float>(static_cast<int8_t>((w1 >> (8 * k)) & 0xFF));
        if constexpr (CODE == DC_Q4_K) {
            v[k]     = fmaf(sc, a, -mn);
            v[k + 4] = fmaf(sc, b, -mn);
        } else {
            v[k]     = sc * a;
            v[k + 4] = sc * b;
        }
        amax = fmaxf(amax, fmaxf(fabsf(v[k]), fabsf(v[k + 4])));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
    const float sc64 = (amax > 0.0f) ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv  = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    uint32_t p0 = 0u, p1 = 0u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int q0 = max(-127, min(127, __float2int_rn(v[k] * inv)));
        const int q1 = max(-127, min(127, __float2int_rn(v[k + 4] * inv)));
        p0 |= (static_cast<uint32_t>(q0 & 0xFF) << (8 * k));
        p1 |= (static_cast<uint32_t>(q1 & 0xFF) << (8 * k));
    }
    *reinterpret_cast<uint2*>(wq + static_cast<size_t>(sb_idx) * 256u + static_cast<size_t>(lane) * 8u) = make_uint2(p0, p1);
    if ((lane & 7) == 0) wsc[static_cast<size_t>(sb_idx) * 4u + static_cast<size_t>(lane >> 3)] = sc64;
}

template <int CODE>
inline void launch_decode_q8_64_one(const uint8_t* src, int n_sb, int8_t* wq, float* wsc, cudaStream_t st) {
    k_decode_iq_to_q8_64_hip<CODE><<<dim3(static_cast<unsigned>((n_sb + 7) / 8)), 256, 0, st>>>(src, n_sb, wq, wsc);
}

