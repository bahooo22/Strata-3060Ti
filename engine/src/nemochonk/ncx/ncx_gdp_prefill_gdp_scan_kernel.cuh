// ncx: ncx_gdp_prefill_gdp_scan_kernel.cuh - k_gdp_scan_strided

#pragma once

// Direct zero-sync strided GDP scan: grid(H, 32) = 768 blocks x 32 threads (1 warp = 2 dv rows, 0 SMEM, 0 __syncthreads()).
// Reads Q, K, V, Decay, Beta directly from strided d_gdp_fused[T, 18528].
template <int HEADS = 24>
__global__ void __launch_bounds__(32, 16) k_gdp_scan_strided(
    const __nv_bfloat16* __restrict__ fused,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state, __nv_bfloat16* __restrict__ out,
    int T, int H, float decay_lower_bound) {
    GDP_USE_LAYOUT(HEADS);
    const int h = blockIdx.x;
    const int dv0 = blockIdx.y * 2;
    const int lane = threadIdx.x;

    float4* head_state4 = reinterpret_cast<float4*>(ssm_state + (size_t)h * 64 * 128);
    float4 s0 = head_state4[(size_t)dv0 * 32 + lane];
    float4 s1 = head_state4[(size_t)(dv0 + 1) * 32 + lane];

    const float neg_exp_a = -expf(A_log[h]);
    const float bias_h = dt_bias[h];
    const float q_scale = rsqrtf(128.0f);

    for (int t = 0; t < T; ++t) {
        const __nv_bfloat16* row = fused + (size_t)t * FUSED_STRIDE;
        const float d_in = bf2f_u(row[D_OFF + h]) + bias_h;
        const float decay_f = expf(fmaxf(neg_exp_a * softplus_f(d_in), decay_lower_bound));
        s0.x *= decay_f; s0.y *= decay_f; s0.z *= decay_f; s0.w *= decay_f;
        s1.x *= decay_f; s1.y *= decay_f; s1.z *= decay_f; s1.w *= decay_f;

        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const float4 kv = ld_bf16x4(row + K_OFF + (h * 3 + u) * 128 + lane * 4);
            const float kinv = rsqrtf(wsum32(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w) + 1e-6f);
            const float kx = kv.x * kinv, ky = kv.y * kinv, kz = kv.z * kinv, kw = kv.w * kinv;

            const float kv0 = wsum32(s0.x * kx + s0.y * ky + s0.z * kz + s0.w * kw);
            const float kv1 = wsum32(s1.x * kx + s1.y * ky + s1.z * kz + s1.w * kw);
            const float beta_f = sigmoid_f(bf2f_u(row[B_OFF + h * 3 + u]));
            const float v0 = bf2f_u(row[V_OFF + (h * 3 + u) * 64 + dv0]);
            const float v1 = bf2f_u(row[V_OFF + (h * 3 + u) * 64 + dv0 + 1]);
            const float d0 = (v0 - kv0) * beta_f;
            const float d1 = (v1 - kv1) * beta_f;

            s0.x = fmaf(d0, kx, s0.x); s0.y = fmaf(d0, ky, s0.y); s0.z = fmaf(d0, kz, s0.z); s0.w = fmaf(d0, kw, s0.w);
            s1.x = fmaf(d1, kx, s1.x); s1.y = fmaf(d1, ky, s1.y); s1.z = fmaf(d1, kz, s1.z); s1.w = fmaf(d1, kw, s1.w);
        }

        const float4 qv = ld_bf16x4(row + Q_OFF + h * 128 + lane * 4);
        const float qinv = rsqrtf(wsum32(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w) + 1e-6f) * q_scale;
        const float qx = qv.x * qinv, qy = qv.y * qinv, qz = qv.z * qinv, qw = qv.w * qinv;

        const float o0 = wsum32(s0.x * qx + s0.y * qy + s0.z * qz + s0.w * qw);
        const float o1 = wsum32(s1.x * qx + s1.y * qy + s1.z * qz + s1.w * qw);
        if (lane == 0) {
            __nv_bfloat16* op = out + ((size_t)t * H + h) * 64 + dv0;
            op[0] = f2bf_u(o0);
            op[1] = f2bf_u(o1);
        }
    }

    head_state4[(size_t)dv0 * 32 + lane] = s0;
    head_state4[(size_t)(dv0 + 1) * 32 + lane] = s1;
}

// Zero-barrier, zero-SMEM 4-warp/block gated RMSNorm reading gate directly from d_gdp_fused[t, G_OFF + h*64 + d].
// Matches nc_gdp_o_norm_gated bit-for-bit: g = x * silu(gate), out = g * rsqrt(mean(g^2) + eps) * w.
template <int HEADS = 24>
__global__ void __launch_bounds__(128) k_gdp_onorm_gated_strided(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ fused,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int total_heads, int H, float eps) {
    GDP_USE_LAYOUT(HEADS);
    const int th = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (th >= total_heads) return;
    const int t = th / H;
    const int h = th - t * H;
    const int lane = threadIdx.x & 31;
    const int d0 = lane * 2;
    const size_t x_off = (size_t)th * 64 + d0;
    const size_t g_off = (size_t)t * FUSED_STRIDE + G_OFF + h * 64 + d0;
    const size_t w_off = (size_t)h * 64 + d0;

    const float x0 = bf2f_u(x[x_off]), x1 = bf2f_u(x[x_off + 1]);
    const float z0 = bf2f_u(fused[g_off]), z1 = bf2f_u(fused[g_off + 1]);
    const float w0 = bf2f_u(w[w_off]), w1 = bf2f_u(w[w_off + 1]);
    const float g0 = x0 * silu_f(z0);
    const float g1 = x1 * silu_f(z1);
    const float inv_rms = rsqrtf(wsum32(g0 * g0 + g1 * g1) * (1.0f / 64.0f) + eps);
    out[x_off] = f2bf_u(g0 * inv_rms * w0);
    out[x_off + 1] = f2bf_u(g1 * inv_rms * w1);
}

#if defined(STRATA_USE_HIP)
#include "ncx_hip_gdp_scan.cuh"
#include "ncx_hip_gdp_wmma.cuh"
#endif

static thread_local __nv_bfloat16* g_gdp_halo[16] = {};
static thread_local size_t g_gdp_halo_cap[16] = {};
// Dedicated fixed 1-tile halo buffer for T <= CONV_BT (includes all graph-captured T <= graph_max_t).
// Pre-allocated eagerly outside graph capture and never freed/reallocated so captured seg_graphs cannot
// fail with cudaErrorStreamCaptureUnsupported (#11047) or hit a stale pointer when a later T > 4096 grows g_gdp_halo.
static thread_local __nv_bfloat16* g_gdp_halo_small[16] = {};

static bool reserve_gdp_halo(int T) {
    int dev = 0;
    cudaGetDevice(&dev);
    dev &= 15;
    if (!g_gdp_halo_small[dev]) {
        if (cudaMalloc(&g_gdp_halo_small[dev], gdp_halo_small_elems() * sizeof(__nv_bfloat16)) != cudaSuccess) {
            g_gdp_halo_small[dev] = nullptr;
            return false;
        }
    }
    const size_t need_elems = gdp_halo_need_elems(T);
    if (need_elems <= g_gdp_halo_cap[dev]) return true;
    if (g_gdp_halo[dev]) {
        cudaFree(g_gdp_halo[dev]);
        g_gdp_halo[dev] = nullptr;
        g_gdp_halo_cap[dev] = 0;
    }
    const size_t cap = gdp_halo_target_cap(T);
    if (cudaMalloc(&g_gdp_halo[dev], cap * sizeof(__nv_bfloat16)) != cudaSuccess) {
        g_gdp_halo[dev] = nullptr;
        return false;
    }
    g_gdp_halo_cap[dev] = cap;
    return true;
}

template <int HEADS>
static void launch_gdp_prefill_fused_t(__nv_bfloat16* d_fused, __nv_bfloat16* q_conv, __nv_bfloat16* k_conv, __nv_bfloat16* v_conv,
                                       const __nv_bfloat16* conv_w, const float* A_log, const float* dt_bias,
                                       float* ssm, const __nv_bfloat16* o_norm_w, __nv_bfloat16* d_o, __nv_bfloat16* d_onorm,
                                       void* wy_ws, size_t wy_ws_bytes,
                                       int T, int H, float decay_lower_bound, float eps, cudaStream_t st) {
    constexpr int QKV_C_L = GdpLayout<HEADS>::QKV_C;
    int dev = 0;
    cudaGetDevice(&dev);
    dev &= 15;
    const int n_tiles = gdp_halo_tiles(T);
    __nv_bfloat16* halo = nullptr;
    if (gdp_halo_use_small(T)) {
        if (!g_gdp_halo_small[dev] && !reserve_gdp_halo(T)) {
            std::fprintf(stderr, "ncx: gdp halo alloc failed\n");
            std::abort();
        }
        halo = g_gdp_halo_small[dev];
    } else {
        if (!reserve_gdp_halo(T)) {
            std::fprintf(stderr, "ncx: gdp halo alloc failed\n");
            std::abort();
        }
        halo = g_gdp_halo[dev];
    }
    k_gdp_save_halos<HEADS><<<(QKV_C_L + 255) / 256, 256, 0, st>>>(d_fused, T, n_tiles, q_conv, k_conv, v_conv, halo);
    k_gdp_conv1d_silu_tiled_inplace<HEADS><<<dim3((QKV_C_L + 127) / 128, n_tiles), 128, 0, st>>>(d_fused, conv_w, halo, T);
    if (g_probe) g_probe("g_conv");
    static const char* scan_env = std::getenv("NCX_GDP_SCAN");
    static const int scan_mode = scan_env ? std::atoi(scan_env) : 0;
#if !defined(STRATA_USE_HIP)
    static int s_sm_major[16] = {}, s_sm_minor[16] = {};
    static bool s_wy_carve[16] = {};
    if (s_sm_major[dev] == 0) {
        int maj = 0;
        cudaDeviceGetAttribute(&s_sm_minor[dev], cudaDevAttrComputeCapabilityMinor, dev);
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        s_sm_major[dev] = maj;
    }
    const int sm_ver = s_sm_major[dev] * 10 + s_sm_minor[dev];
    // the right-looking pair is the default where it was measured (sm_86); NCX_GDP_SCAN=4 selects it on any sm_80+ card, 5 the older pair
    const bool wy_rl = (sm_ver >= 80) && (scan_mode == 4 || (scan_mode == 0 && s_sm_major[dev] == 8 && s_sm_minor[dev] == 6));
    const size_t per_ch_all_h = (size_t)H * WY_CHUNK_BYTES;
    const int max_sub_ch = (wy_ws && per_ch_all_h > 0) ? (int)(wy_ws_bytes / per_ch_all_h) : 0;
    if ((scan_mode == 0 || scan_mode >= 4) && sm_ver >= 75 && T >= 32 && max_sub_ch >= 4) {
        if (!s_wy_carve[dev] && sm_ver == 75) {
            s_wy_carve[dev] = true;
            cudaFuncSetAttribute(k_gdp_wy_prep_c16<HEADS>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
            cudaFuncSetAttribute(k_gdp_wy_scan_c16, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        }
        const int n_chunks = (T + 15) / 16;
        for (int ch0 = 0; ch0 < n_chunks; ch0 += max_sub_ch) {
            const int sc = std::min(max_sub_ch, n_chunks - ch0);
            const int t_base = ch0 * 16;
            if (wy_rl) {
                k_gdp_wy_prep_rl<HEADS><<<dim3(sc, H), 128, 0, st>>>(d_fused, A_log, dt_bias, reinterpret_cast<uint8_t*>(wy_ws), t_base, T, H, decay_lower_bound);
                k_gdp_wy_scan_nd<4><<<dim3(H, 2), 128, 0, st>>>(reinterpret_cast<const uint8_t*>(wy_ws), ssm, d_o, t_base, T, sc, H);
                continue;
            }
            k_gdp_wy_prep_c16<HEADS><<<dim3(sc, H), 128, 0, st>>>(d_fused, A_log, dt_bias, reinterpret_cast<uint8_t*>(wy_ws), t_base, T, H, decay_lower_bound);
            k_gdp_wy_scan_c16<<<dim3(H, 8), 128, 0, st>>>(reinterpret_cast<const uint8_t*>(wy_ws), ssm, d_o, t_base, T, sc, H);
        }
    } else if ((scan_mode == 0 || scan_mode >= 3) && sm_ver >= 80) {
        k_gdp_scan_tc<HEADS><<<dim3(H, 8), 128, 0, st>>>(d_fused, A_log, dt_bias, ssm, d_o, T, H, decay_lower_bound);
    } else if (scan_mode == 0 && sm_ver == 70 && HEADS == 24 && (!std::getenv("NCX_GDP_V70") || std::atoi(std::getenv("NCX_GDP_V70")) != 0)) {
        static float* s_gates[16] = {};
        static size_t s_gates_cap[16] = {};
        const int nsteps = (T + 7) / 8;
        const size_t need_g = (size_t)nsteps * H * GATE_REC;
        if (need_g > s_gates_cap[dev]) {
            if (s_gates[dev]) cudaFree(s_gates[dev]);
            const size_t cap = std::max(need_g, (size_t)512 * H * GATE_REC);
            if (cudaMalloc(&s_gates[dev], cap * sizeof(float)) != cudaSuccess) {
                std::fprintf(stderr, "ncx: gdp gate buffer alloc failed\n");
                std::abort();
            }
            s_gates_cap[dev] = cap;
        }
        k_gdp_gates_v70<<<dim3(nsteps, H), 32, 0, st>>>(d_fused, A_log, dt_bias, s_gates[dev], T, H, decay_lower_bound);
        k_gdp_scan_prompt_v70<<<dim3(H, 2), 1024, 0, st>>>(d_fused, s_gates[dev], ssm, d_o, T, H);
    } else
#else
    (void)wy_ws; (void)wy_ws_bytes;
    static const bool scan_wave_off = scan_env && (scan_mode == 0 || scan_mode == 2);
    if constexpr (HEADS == 24) {
        if (scan_mode == 0 && !scan_wave_off && launch_gdp_wy_gfx12(d_fused, A_log, dt_bias, ssm, d_o, T, H, decay_lower_bound, st)) {
            // RDNA4 (gfx1200/1201): native BF16 WMMA chunk-16 WY scan (NCX_GDP_SCAN=3 selects upstream wave scan)
            if (g_probe) g_probe("g_scan");
            const int total_heads = T * H;
            k_gdp_onorm_gated_strided<HEADS><<<(total_heads + 3) / 4, 128, 0, st>>>(d_o, d_fused, o_norm_w, d_onorm, total_heads, H, eps);
            return;
        } else if (!scan_wave_off && scan_mode != 1 && hip_grouped_arch_gen() >= 10) {
            k_gdp_scan_wave<<<dim3(H, 8), 128, 0, st>>>(d_fused, A_log, dt_bias, ssm, d_o, T, H, decay_lower_bound);
            if (g_probe) g_probe("g_scan");
            const int total_heads = T * H;
            k_gdp_onorm_gated_strided<HEADS><<<(total_heads + 3) / 4, 128, 0, st>>>(d_o, d_fused, o_norm_w, d_onorm, total_heads, H, eps);
            return;
        }
    }
#endif
    if (scan_mode == 1) {
        k_gdp_scan_strided<HEADS><<<dim3(H, 32), 32, 0, st>>>(d_fused, A_log, dt_bias, ssm, d_o, T, H, decay_lower_bound);
    } else {
        k_gdp_scan_prompt<HEADS><<<dim3(H, 8), 128, 0, st>>>(d_fused, A_log, dt_bias, ssm, d_o, T, H, decay_lower_bound);
    }
    if (g_probe) g_probe("g_scan");
    const int total_heads = T * H;
    k_gdp_onorm_gated_strided<HEADS><<<(total_heads + 3) / 4, 128, 0, st>>>(d_o, d_fused, o_norm_w, d_onorm, total_heads, H, eps);
}

static void launch_gdp_prefill_fused_impl(__nv_bfloat16* d_fused, __nv_bfloat16* q_conv, __nv_bfloat16* k_conv, __nv_bfloat16* v_conv,
                                          const __nv_bfloat16* conv_w, const float* A_log, const float* dt_bias,
                                          float* ssm, const __nv_bfloat16* o_norm_w, __nv_bfloat16* d_o, __nv_bfloat16* d_onorm,
                                          void* wy_ws, size_t wy_ws_bytes,
                                          int T, int H, float decay_lower_bound, float eps, cudaStream_t st) {
    if (H == 12) {
        launch_gdp_prefill_fused_t<12>(d_fused, q_conv, k_conv, v_conv, conv_w, A_log, dt_bias,
                                       ssm, o_norm_w, d_o, d_onorm, wy_ws, wy_ws_bytes, T, H, decay_lower_bound, eps, st);
    } else {
        launch_gdp_prefill_fused_t<24>(d_fused, q_conv, k_conv, v_conv, conv_w, A_log, dt_bias,
                                       ssm, o_norm_w, d_o, d_onorm, wy_ws, wy_ws_bytes, T, H, decay_lower_bound, eps, st);
    }
}

// Fast-math helpers matching nemochonk_core's --use_fast_math PTX for bit-exact verify/commit parity with T=1 decode.
__device__ __forceinline__ float fm_expf(float x) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__)
    return __expf(x);
#else
    return expf(x);
#endif
}
__device__ __forceinline__ float fm_divf(float a, float b) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__)
    return __fdividef(a, b);
#else
    return a / b;
#endif
}
__device__ __forceinline__ float fm_rsqrtf(float x) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__)
    float r;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
#else
    return rsqrtf(x);
#endif
}
__device__ __forceinline__ float fm_silu(float x) { return fm_divf(x, 1.0f + fm_expf(-x)); }
__device__ __forceinline__ float fm_sigmoid(float x) { return fm_divf(1.0f, 1.0f + fm_expf(-x)); }
__device__ __forceinline__ float fm_softplus(float x) { return (x <= 20.0f) ? log1pf(fm_expf(x)) : x; }

// ---- Milestone 4: Zero-history speculative verify (read-only) + single-launch multi-layer commit ----
// Saves ~208 MiB VRAM by eliminating ssm_hist and q/k/v_hist snapshots; bit-identical to sequential T=1 decode.
template <int HEADS = 24>
__global__ void __launch_bounds__(128, 4) k_gdp_verify_ro(
    ncx::GdpCommitDesc desc, __nv_bfloat16* __restrict__ out,
    int T, int H, float decay_lower_bound) {
    GDP_USE_LAYOUT(HEADS);
    const int h = blockIdx.x;
    const int by = blockIdx.y;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int dv0 = by * 8 + wid * 2;

    __shared__ __align__(16) __nv_bfloat16 s_q[128];
    __shared__ __align__(16) __nv_bfloat16 s_k[384];
    __shared__ __align__(16) __nv_bfloat16 s_v[192];

    const int qc = h * 128 + tid;
    const float4 qw = ld_bf16x4(desc.conv_w + (size_t)qc * 4);
    const __nv_bfloat16* qst = desc.q_conv + (size_t)qc * 3;
    float qs0 = bf2f_u(qst[0]), qs1 = bf2f_u(qst[1]), qs2 = bf2f_u(qst[2]);

    float4 kw[3];
    float ks0[3], ks1[3], ks2[3];
    #pragma unroll
    for (int u = 0; u < 3; ++u) {
        const int kc = (h * 3 + u) * 128 + tid;
        kw[u] = ld_bf16x4(desc.conv_w + (size_t)(K_OFF + kc) * 4);
        const __nv_bfloat16* kst = desc.k_conv + (size_t)kc * 3;
        ks0[u] = bf2f_u(kst[0]); ks1[u] = bf2f_u(kst[1]); ks2[u] = bf2f_u(kst[2]);
    }

    float4 vw[3];
    float vs0[3], vs1[3], vs2[3];
    if (tid < 64) {
        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int vc = (h * 3 + u) * 64 + tid;
            vw[u] = ld_bf16x4(desc.conv_w + (size_t)(V_OFF + vc) * 4);
            const __nv_bfloat16* vst = desc.v_conv + (size_t)vc * 3;
            vs0[u] = bf2f_u(vst[0]); vs1[u] = bf2f_u(vst[1]); vs2[u] = bf2f_u(vst[2]);
        }
    }

    const float4* head_state4 = reinterpret_cast<const float4*>(desc.ssm + (size_t)h * 64 * 128);
    float4 s0 = head_state4[(size_t)dv0 * 32 + lane];
    float4 s1 = head_state4[(size_t)(dv0 + 1) * 32 + lane];

    const float neg_exp_a = -fm_expf(desc.A_log[h]);
    const float bias_h = desc.dt_bias[h];
    const float q_scale = fm_rsqrtf(128.0f);

    for (int t = 0; t < T; ++t) {
        const __nv_bfloat16* row = desc.ver_fused + (size_t)t * FUSED_STRIDE;

        const float qx = bf2f_u(row[Q_OFF + qc]);
        const float qy = fmaf(qs0, qw.x, fmaf(qs1, qw.y, fmaf(qs2, qw.z, qx * qw.w)));
        s_q[tid] = f2bf_u(fm_silu(qy));
        qs0 = qs1; qs1 = qs2; qs2 = qx;

        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int kc = (h * 3 + u) * 128 + tid;
            const float kx = bf2f_u(row[K_OFF + kc]);
            const float ky = fmaf(ks0[u], kw[u].x, fmaf(ks1[u], kw[u].y, fmaf(ks2[u], kw[u].z, kx * kw[u].w)));
            s_k[u * 128 + tid] = f2bf_u(fm_silu(ky));
            ks0[u] = ks1[u]; ks1[u] = ks2[u]; ks2[u] = kx;
        }
        if (tid < 64) {
            #pragma unroll
            for (int u = 0; u < 3; ++u) {
                const int vc = (h * 3 + u) * 64 + tid;
                const float vx = bf2f_u(row[V_OFF + vc]);
                const float vy = fmaf(vs0[u], vw[u].x, fmaf(vs1[u], vw[u].y, fmaf(vs2[u], vw[u].z, vx * vw[u].w)));
                s_v[u * 64 + tid] = f2bf_u(fm_silu(vy));
                vs0[u] = vs1[u]; vs1[u] = vs2[u]; vs2[u] = vx;
            }
        }
        __syncthreads();

        const float d_in = bf2f_u(row[D_OFF + h]) + bias_h;
        const float decay_f = fm_expf(fmaxf(neg_exp_a * fm_softplus(d_in), decay_lower_bound));
        s0.x *= decay_f; s0.y *= decay_f; s0.z *= decay_f; s0.w *= decay_f;
        s1.x *= decay_f; s1.y *= decay_f; s1.z *= decay_f; s1.w *= decay_f;

        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const float4 kv = ld_bf16x4(s_k + u * 128 + lane * 4);
            const float kinv = fm_rsqrtf(wsum32(fmaf(kv.w, kv.w, fmaf(kv.z, kv.z, fmaf(kv.y, kv.y, kv.x * kv.x)))) + 1e-6f);
            const float kx = kv.x * kinv, ky = kv.y * kinv, kz = kv.z * kinv, kw_ = kv.w * kinv;

            const float kv0 = wsum32(fmaf(s0.w, kw_, fmaf(s0.z, kz, fmaf(s0.y, ky, s0.x * kx))));
            const float kv1 = wsum32(fmaf(s1.w, kw_, fmaf(s1.z, kz, fmaf(s1.y, ky, s1.x * kx))));
            const float beta_f = fm_sigmoid(bf2f_u(row[B_OFF + h * 3 + u]));
            const float v0 = bf2f_u(s_v[u * 64 + dv0]);
            const float v1 = bf2f_u(s_v[u * 64 + dv0 + 1]);
            const float d0 = (v0 - kv0) * beta_f;
            const float d1 = (v1 - kv1) * beta_f;

            s0.x = fmaf(d0, kx, s0.x); s0.y = fmaf(d0, ky, s0.y); s0.z = fmaf(d0, kz, s0.z); s0.w = fmaf(d0, kw_, s0.w);
            s1.x = fmaf(d1, kx, s1.x); s1.y = fmaf(d1, ky, s1.y); s1.z = fmaf(d1, kz, s1.z); s1.w = fmaf(d1, kw_, s1.w);
        }

        const float4 qv = ld_bf16x4(s_q + lane * 4);
        const float qinv = fm_rsqrtf(wsum32(fmaf(qv.w, qv.w, fmaf(qv.z, qv.z, fmaf(qv.y, qv.y, qv.x * qv.x)))) + 1e-6f) * q_scale;
        const float qx_ = qv.x * qinv, qy_ = qv.y * qinv, qz_ = qv.z * qinv, qw_ = qv.w * qinv;
        const float o0 = wsum32(fmaf(s0.w, qw_, fmaf(s0.z, qz_, fmaf(s0.y, qy_, s0.x * qx_))));
        const float o1 = wsum32(fmaf(s1.w, qw_, fmaf(s1.z, qz_, fmaf(s1.y, qy_, s1.x * qx_))));
        if (lane == 0) {
            __nv_bfloat16* op = out + ((size_t)t * H + h) * 64 + dv0;
            op[0] = f2bf_u(o0);
            op[1] = f2bf_u(o1);
        }
        __syncthreads();
    }
}

// Single-launch race-free multi-layer commit: 1 CTA (256 threads = 8 warps) owns 1 entire (layer, head).
// Each warp owns 8 dv rows (64 rows total), and the same CTA updates q/k/v_conv in-place with zero cross-CTA races.
template <int HEADS = 24>
__global__ void __launch_bounds__(256, 2) k_gdp_commit(
    const ncx::GdpCommitDesc* __restrict__ descs, int n_commit, int H, float decay_lower_bound) {
    GDP_USE_LAYOUT(HEADS);
    const int li = blockIdx.x / H;
    const int h = blockIdx.x - li * H;
    const ncx::GdpCommitDesc desc = descs[li];
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int dv0 = wid * 8;

    __shared__ __align__(16) __nv_bfloat16 s_k[384];
    __shared__ __align__(16) __nv_bfloat16 s_v[192];

    __nv_bfloat16 qs0{}, qs1{}, qs2{};
    float4 kw[3];
    float ks0[3], ks1[3], ks2[3];
    if (tid < 128) {
        const int qc = h * 128 + tid;
        const __nv_bfloat16* qst = desc.q_conv + (size_t)qc * 3;
        qs0 = qst[0]; qs1 = qst[1]; qs2 = qst[2];
        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int kc = (h * 3 + u) * 128 + tid;
            kw[u] = ld_bf16x4(desc.conv_w + (size_t)(K_OFF + kc) * 4);
            const __nv_bfloat16* kst = desc.k_conv + (size_t)kc * 3;
            ks0[u] = bf2f_u(kst[0]); ks1[u] = bf2f_u(kst[1]); ks2[u] = bf2f_u(kst[2]);
        }
    }

    float4 vw[3];
    float vs0[3], vs1[3], vs2[3];
    if (tid < 64) {
        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int vc = (h * 3 + u) * 64 + tid;
            vw[u] = ld_bf16x4(desc.conv_w + (size_t)(V_OFF + vc) * 4);
            const __nv_bfloat16* vst = desc.v_conv + (size_t)vc * 3;
            vs0[u] = bf2f_u(vst[0]); vs1[u] = bf2f_u(vst[1]); vs2[u] = bf2f_u(vst[2]);
        }
    }

    float4* head_state4 = reinterpret_cast<float4*>(desc.ssm + (size_t)h * 64 * 128);
    float4 s[8];
    #pragma unroll
    for (int r = 0; r < 8; ++r) s[r] = head_state4[(size_t)(dv0 + r) * 32 + lane];

    const float neg_exp_a = -fm_expf(desc.A_log[h]);
    const float bias_h = desc.dt_bias[h];

    for (int t = 0; t < n_commit; ++t) {
        const __nv_bfloat16* row = desc.ver_fused + (size_t)t * FUSED_STRIDE;

        if (tid < 128) {
            const int qc = h * 128 + tid;
            qs0 = qs1; qs1 = qs2; qs2 = row[Q_OFF + qc];
            #pragma unroll
            for (int u = 0; u < 3; ++u) {
                const int kc = (h * 3 + u) * 128 + tid;
                const float kx = bf2f_u(row[K_OFF + kc]);
                const float ky = fmaf(ks0[u], kw[u].x, fmaf(ks1[u], kw[u].y, fmaf(ks2[u], kw[u].z, kx * kw[u].w)));
                s_k[u * 128 + tid] = f2bf_u(fm_silu(ky));
                ks0[u] = ks1[u]; ks1[u] = ks2[u]; ks2[u] = kx;
            }
        }
        if (tid < 64) {
            #pragma unroll
            for (int u = 0; u < 3; ++u) {
                const int vc = (h * 3 + u) * 64 + tid;
                const float vx = bf2f_u(row[V_OFF + vc]);
                const float vy = fmaf(vs0[u], vw[u].x, fmaf(vs1[u], vw[u].y, fmaf(vs2[u], vw[u].z, vx * vw[u].w)));
                s_v[u * 64 + tid] = f2bf_u(fm_silu(vy));
                vs0[u] = vs1[u]; vs1[u] = vs2[u]; vs2[u] = vx;
            }
        }
        __syncthreads();

        const float d_in = bf2f_u(row[D_OFF + h]) + bias_h;
        const float decay_f = fm_expf(fmaxf(neg_exp_a * fm_softplus(d_in), decay_lower_bound));
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            s[r].x *= decay_f; s[r].y *= decay_f; s[r].z *= decay_f; s[r].w *= decay_f;
        }

        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const float4 kv = ld_bf16x4(s_k + u * 128 + lane * 4);
            const float kinv = fm_rsqrtf(wsum32(fmaf(kv.w, kv.w, fmaf(kv.z, kv.z, fmaf(kv.y, kv.y, kv.x * kv.x)))) + 1e-6f);
            const float kx = kv.x * kinv, ky = kv.y * kinv, kz = kv.z * kinv, kw_ = kv.w * kinv;
            const float beta_f = fm_sigmoid(bf2f_u(row[B_OFF + h * 3 + u]));
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float kv_r = wsum32(fmaf(s[r].w, kw_, fmaf(s[r].z, kz, fmaf(s[r].y, ky, s[r].x * kx))));
                const float v_r = bf2f_u(s_v[u * 64 + dv0 + r]);
                const float d_r = (v_r - kv_r) * beta_f;
                s[r].x = fmaf(d_r, kx, s[r].x);
                s[r].y = fmaf(d_r, ky, s[r].y);
                s[r].z = fmaf(d_r, kz, s[r].z);
                s[r].w = fmaf(d_r, kw_, s[r].w);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int r = 0; r < 8; ++r) head_state4[(size_t)(dv0 + r) * 32 + lane] = s[r];

    if (tid < 128) {
        const int qc = h * 128 + tid;
        __nv_bfloat16* qst = desc.q_conv + (size_t)qc * 3;
        qst[0] = qs0; qst[1] = qs1; qst[2] = qs2;
        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int kc = (h * 3 + u) * 128 + tid;
            __nv_bfloat16* kst = desc.k_conv + (size_t)kc * 3;
            kst[0] = f2bf_u(ks0[u]); kst[1] = f2bf_u(ks1[u]); kst[2] = f2bf_u(ks2[u]);
        }
    }
    if (tid < 64) {
        #pragma unroll
        for (int u = 0; u < 3; ++u) {
            const int vc = (h * 3 + u) * 64 + tid;
            __nv_bfloat16* vst = desc.v_conv + (size_t)vc * 3;
            vst[0] = f2bf_u(vs0[u]); vst[1] = f2bf_u(vs1[u]); vst[2] = f2bf_u(vs2[u]);
        }
    }
}

// Exact 64-thread (2-warp) gated RMSNorm matching k_gdp_t1_fused / k_gdp_o_norm_gated bit-for-bit (same s_w[0] + s_w[1] reduction order).
template <int HEADS = 24>
__global__ void __launch_bounds__(64, 8) k_gdp_onorm_gated_strided_exact(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ fused,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int H, float eps,
    int8_t* __restrict__ xq_out, float* __restrict__ xsc_out) {
    GDP_USE_LAYOUT(HEADS);
    const int th = blockIdx.x;
    const int t = th / H;
    const int h = th - t * H;
    const int tid = threadIdx.x;  // 0..63
    __shared__ float s_w[2];
    const size_t x_off = (size_t)th * 64 + tid;
    const float xv = bf2f_u(x[x_off]);
    const float zv = bf2f_u(fused[(size_t)t * FUSED_STRIDE + G_OFF + h * 64 + tid]);
    const float g = xv * fm_silu(zv);
    const float sq = wsum32(g * g);
    if ((tid & 31) == 0) s_w[tid >> 5] = sq;
    __syncthreads();
    const float inv_rms = fm_rsqrtf(fmaf(s_w[0] + s_w[1], 1.0f / 64.0f, eps));
    const float wv = bf2f_u(w[(size_t)h * 64 + tid]);
    const __nv_bfloat16 bf = f2bf_u(g * inv_rms * wv);
    out[x_off] = bf;
    if (xq_out && xsc_out) {
        const float fv = bf2f_u(bf);
        float m = fabsf(fv);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const float sc = (m > 0.0f) ? (m * (1.0f / 127.0f)) : 0.0f;
        const float inv = (m > 0.0f) ? (127.0f / m) : 0.0f;
        const int q = max(-127, min(127, __float2int_rn(fv * inv)));
        xq_out[x_off] = static_cast<int8_t>(q);
        if ((tid & 31) == 0) xsc_out[(size_t)th * 2 + (tid >> 5)] = sc;
    }
}

static void launch_gdp_verify_ro_impl(const ncx::GdpCommitDesc& desc, const __nv_bfloat16* o_norm_w,
                                      __nv_bfloat16* d_o, __nv_bfloat16* d_onorm,
                                      int T, int H, float decay_lower_bound, float eps, cudaStream_t st,
                                      int8_t* xq_out = nullptr, float* xsc_out = nullptr) {
    if (H == 12) {
        k_gdp_verify_ro<12><<<dim3(H, 8), 128, 0, st>>>(desc, d_o, T, H, decay_lower_bound);
        k_gdp_onorm_gated_strided_exact<12><<<T * H, 64, 0, st>>>(d_o, desc.ver_fused, o_norm_w, d_onorm, H, eps, xq_out, xsc_out);
    } else {
        k_gdp_verify_ro<24><<<dim3(H, 8), 128, 0, st>>>(desc, d_o, T, H, decay_lower_bound);
        k_gdp_onorm_gated_strided_exact<24><<<T * H, 64, 0, st>>>(d_o, desc.ver_fused, o_norm_w, d_onorm, H, eps, xq_out, xsc_out);
    }
}

