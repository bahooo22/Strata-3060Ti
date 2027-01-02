// ncx: ncx_gdp_prefill_gdp_consts.cuh - GDP geometry constants

#pragma once

constexpr int Q_OFF = 0;
constexpr int K_OFF = 3072;
constexpr int V_OFF = 12288;
constexpr int G_OFF = 16896;
constexpr int D_OFF = 18432;
constexpr int B_OFF = 18456;
constexpr int QKV_C = 16896;         // 3072 + 9216 + 4608
constexpr int CONV_BT = 256;
static_assert(QKV_C == kGdpQkvC, "kGdpQkvC in ncx_gdp_halo_plan.hpp must match QKV_C");
static_assert(CONV_BT == kGdpConvBt, "kGdpConvBt in ncx_gdp_halo_plan.hpp must match CONV_BT");

__device__ __forceinline__ float bf2f_u(const __nv_bfloat16& x) { return __bfloat162float(x); }
__device__ __forceinline__ __nv_bfloat16 f2bf_u(float x) { return __float2bfloat16_rn(x); }
__device__ __forceinline__ float4 ld_bf16x4(const __nv_bfloat16* p) {
    const uint2 u = *reinterpret_cast<const uint2*>(p);
    return make_float4(__uint_as_float(u.x << 16), __uint_as_float(u.x & 0xFFFF0000u),
                       __uint_as_float(u.y << 16), __uint_as_float(u.y & 0xFFFF0000u));
}
__device__ __forceinline__ float silu_f(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float sigmoid_f(float x) { return 1.0f / (1.0f + expf(-x)); }
__device__ __forceinline__ float softplus_f(float x) { return x > 20.0f ? x : log1pf(expf(x)); }

__device__ __forceinline__ float wsum32(float v) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

// Phase 1 of in-place tiled conv1d: snapshot tile boundary halos [n_tiles, 3, QKV_C] and update live q/k/v_conv state.
template <int HEADS = 24>
__global__ void __launch_bounds__(256) k_gdp_save_halos(
    const __nv_bfloat16* __restrict__ fused, int T, int n_tiles,
    __nv_bfloat16* __restrict__ q_conv, __nv_bfloat16* __restrict__ k_conv, __nv_bfloat16* __restrict__ v_conv,
    __nv_bfloat16* __restrict__ halo) {
    GDP_USE_LAYOUT(HEADS);
    const int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= QKV_C) return;
    __nv_bfloat16* st;
    if (c < K_OFF) st = q_conv + (size_t)c * 3;
    else if (c < V_OFF) st = k_conv + (size_t)(c - K_OFF) * 3;
    else st = v_conv + (size_t)(c - V_OFF) * 3;

    const __nv_bfloat16 s0 = st[0], s1 = st[1], s2 = st[2];
    halo[(size_t)0 * QKV_C + c] = s0;
    halo[(size_t)1 * QKV_C + c] = s1;
    halo[(size_t)2 * QKV_C + c] = s2;

    for (int tb = 1; tb < n_tiles; ++tb) {
        const int base = tb * CONV_BT;
        halo[((size_t)tb * 3 + 0) * QKV_C + c] = fused[(size_t)(base - 3) * FUSED_STRIDE + c];
        halo[((size_t)tb * 3 + 1) * QKV_C + c] = fused[(size_t)(base - 2) * FUSED_STRIDE + c];
        halo[((size_t)tb * 3 + 2) * QKV_C + c] = fused[(size_t)(base - 1) * FUSED_STRIDE + c];
    }

    if (T >= 3) {
        st[0] = fused[(size_t)(T - 3) * FUSED_STRIDE + c];
        st[1] = fused[(size_t)(T - 2) * FUSED_STRIDE + c];
        st[2] = fused[(size_t)(T - 1) * FUSED_STRIDE + c];
    } else if (T == 2) {
        st[0] = s2;
        st[1] = fused[(size_t)0 * FUSED_STRIDE + c];
        st[2] = fused[(size_t)1 * FUSED_STRIDE + c];
    } else if (T == 1) {
        st[0] = s1;
        st[1] = s2;
        st[2] = fused[(size_t)0 * FUSED_STRIDE + c];
    }
}

// Phase 2 of in-place tiled conv1d: grid(QKV_C / 128, n_tiles), 128 threads/block.
// Coalesced 256-byte row reads & in-place writes directly on d_gdp_fused[T, FUSED_STRIDE].
template <int HEADS = 24>
__global__ void __launch_bounds__(128) k_gdp_conv1d_silu_tiled_inplace(
    __nv_bfloat16* __restrict__ fused, const __nv_bfloat16* __restrict__ conv_w,
    const __nv_bfloat16* __restrict__ halo, int T) {
    GDP_USE_LAYOUT(HEADS);
    const int c = blockIdx.x * 128 + threadIdx.x;
    if (c >= QKV_C) return;
    const int tb = blockIdx.y;
    const int t0 = tb * CONV_BT;
    const int t1 = min(T, t0 + CONV_BT);

    const float4 wv = ld_bf16x4(conv_w + (size_t)c * 4);
    float s0 = bf2f_u(halo[((size_t)tb * 3 + 0) * QKV_C + c]);
    float s1 = bf2f_u(halo[((size_t)tb * 3 + 1) * QKV_C + c]);
    float s2 = bf2f_u(halo[((size_t)tb * 3 + 2) * QKV_C + c]);

    for (int t = t0; t < t1; ++t) {
        __nv_bfloat16* p = fused + (size_t)t * FUSED_STRIDE + c;
        const float x = bf2f_u(*p);
        const float y = fmaf(s0, wv.x, fmaf(s1, wv.y, fmaf(s2, wv.z, x * wv.w)));
        *p = f2bf_u(silu_f(y));
        s0 = s1;
        s1 = s2;
        s2 = x;
    }
}

// Gram-coupled warp-specialized GDP prompt scan (B = 8 tokens -> M = 24 Householder-3 steps).
// Reads Q, K, V, Decay, Beta directly from strided d_gdp_fused[T, 18528]; writes out[T, 24, 64] BF16 and updates ssm[24, 64, 128].
// Grid: dim3(24, 8) = 192 blocks, 128 threads (4 warps x 2 dv rows = 8 dv rows/block). ~22.5 KiB SMEM -> 4 CTAs/SM.
template <int HEADS = 24>
__global__ void __launch_bounds__(128, 4) k_gdp_scan_prompt(
    const __nv_bfloat16* __restrict__ fused,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state, __nv_bfloat16* __restrict__ out,
    int T, int H, float decay_lower_bound) {
    GDP_USE_LAYOUT(HEADS);
    const int h = blockIdx.x;
    const int dv0 = blockIdx.y * 8;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) float sK[24][128];
    __shared__ __align__(16) float sQ[8][128];
    __shared__ float sG[24][25];
    __shared__ float sAQ[8][25];
    __shared__ float sV[24][8];
    __shared__ float sSK[8][24];
    __shared__ float sSQ[8][8];
    __shared__ float sU[8][24];
    __shared__ float s_beta[24];
    __shared__ float s_gp[8];
    __shared__ float s_ge[8];
    __shared__ float s_gr[8][8];

    float4* head_state4 = reinterpret_cast<float4*>(ssm_state + (size_t)h * 64 * 128);
    float4 s0 = head_state4[(size_t)(dv0 + wid * 2) * 32 + lane];
    float4 s1 = head_state4[(size_t)(dv0 + wid * 2 + 1) * 32 + lane];

    const float neg_exp_a = -expf(A_log[h]);
    const float bias_h = dt_bias[h];
    const float q_scale = rsqrtf(128.0f);

    for (int t0 = 0; t0 < T; t0 += 8) {
        const int tc = min(8, T - t0);
        const int mc = tc * 3;

        // 1. Load & L2-normalize K[0..mc-1], Q[0..tc-1], V[0..mc-1][0..7], beta[0..mc-1], g[0..tc-1]
        for (int idx = wid; idx < 32; idx += 4) {
            if (idx < 24) {
                if (idx < mc) {
                    const int tl = idx / 3;
                    const int u = idx - tl * 3;
                    const __nv_bfloat16* row = fused + (size_t)(t0 + tl) * FUSED_STRIDE;
                    const float4 kv = ld_bf16x4(row + K_OFF + (h * 3 + u) * 128 + lane * 4);
                    const float ksq = wsum32(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w);
                    const float kinv = rsqrtf(ksq + 1e-6f);
                    *reinterpret_cast<float4*>(&sK[idx][lane * 4]) = make_float4(kv.x * kinv, kv.y * kinv, kv.z * kinv, kv.w * kinv);
                    if (lane < 8) {
                        sV[idx][lane] = bf2f_u(row[V_OFF + (h * 3 + u) * 64 + dv0 + lane]);
                    }
                    if (lane == 0) {
                        s_beta[idx] = sigmoid_f(bf2f_u(row[B_OFF + h * 3 + u]));
                    }
                }
            } else {
                const int ql = idx - 24;
                if (ql < tc) {
                    const __nv_bfloat16* row = fused + (size_t)(t0 + ql) * FUSED_STRIDE;
                    const float4 qv = ld_bf16x4(row + Q_OFF + h * 128 + lane * 4);
                    const float qsq = wsum32(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w);
                    const float qinv = rsqrtf(qsq + 1e-6f) * q_scale;
                    *reinterpret_cast<float4*>(&sQ[ql][lane * 4]) = make_float4(qv.x * qinv, qv.y * qinv, qv.z * qinv, qv.w * qinv);
                }
            }
        }
        if (tid < 8) {
            float g_val = 1.0f;
            if (tid < tc) {
                const float d_in = bf2f_u(fused[(size_t)(t0 + tid) * FUSED_STRIDE + D_OFF + h]) + bias_h;
                g_val = expf(fmaxf(neg_exp_a * softplus_f(d_in), decay_lower_bound));
            }
            s_gp[tid] = g_val;
        }
        __syncthreads();

        if (tid < 8) {
            float f = 1.0f;
            for (int b = tid; b >= 0; --b) {
                s_gr[tid][b] = f;
                f *= s_gp[b];
            }
            s_ge[tid] = f;
        }
        __syncthreads();
        if (tid < 8) {
            const float gp_t = s_ge[tid];
            s_gp[tid] = gp_t;
            s_ge[tid] = (tid < tc) ? s_gr[tc - 1][tid] : 1.0f;
        }
        __syncthreads();

        // 2a. State projections S_0 @ K[0..mc-1] and S_0 @ Q[0..tc-1]
        for (int i = 0; i < mc; ++i) {
            const float4 k4 = *reinterpret_cast<const float4*>(&sK[i][lane * 4]);
            const float d0 = wsum32(s0.x * k4.x + s0.y * k4.y + s0.z * k4.z + s0.w * k4.w);
            const float d1 = wsum32(s1.x * k4.x + s1.y * k4.y + s1.z * k4.z + s1.w * k4.w);
            if (lane == 0) {
                sSK[wid * 2 + 0][i] = d0;
                sSK[wid * 2 + 1][i] = d1;
            }
        }
        for (int q = 0; q < tc; ++q) {
            const float4 q4 = *reinterpret_cast<const float4*>(&sQ[q][lane * 4]);
            const float d0 = wsum32(s0.x * q4.x + s0.y * q4.y + s0.z * q4.z + s0.w * q4.w);
            const float d1 = wsum32(s1.x * q4.x + s1.y * q4.y + s1.z * q4.z + s1.w * q4.w);
            if (lane == 0) {
                sSQ[wid * 2 + 0][q] = d0;
                sSQ[wid * 2 + 1][q] = d1;
            }
        }

        // 2b. Key-Key strictly lower-triangular Gram sG[i][j] (j < i) and Query-Key causal Gram sAQ[q][j] (j < 3*(q+1))
        for (int i = 1; i < mc; ++i) {
            const float4 ki = *reinterpret_cast<const float4*>(&sK[i][lane * 4]);
            const int ti = i / 3;
            for (int j = wid; j < i; j += 4) {
                const float4 kj = *reinterpret_cast<const float4*>(&sK[j][lane * 4]);
                const float dot = wsum32(ki.x * kj.x + ki.y * kj.y + ki.z * kj.z + ki.w * kj.w);
                if (lane == 0) sG[i][j] = dot * s_gr[ti][j / 3];
            }
        }
        for (int q = 0; q < tc; ++q) {
            const float4 qq = *reinterpret_cast<const float4*>(&sQ[q][lane * 4]);
            const int jend = 3 * (q + 1);
            for (int j = wid; j < jend; j += 4) {
                const float4 kj = *reinterpret_cast<const float4*>(&sK[j][lane * 4]);
                const float dot = wsum32(qq.x * kj.x + qq.y * kj.y + qq.z * kj.z + qq.w * kj.w);
                if (lane == 0) sAQ[q][j] = dot * s_gr[q][j / 3];
            }
        }
        __syncthreads();

        // 3. Scalar triangular solve (8 dv rows in parallel across lanes 0..7 of warp 0)
        if (tid < 8) {
            const int r = tid;
            for (int i = 0; i < mc; ++i) {
                float acc = s_gp[i / 3] * sSK[r][i];
                for (int j = 0; j < i; ++j) acc = fmaf(sG[i][j], sU[r][j], acc);
                sU[r][i] = s_beta[i] * (sV[i][r] - acc);
            }
            for (int q = 0; q < tc; ++q) {
                float o = s_gp[q] * sSQ[r][q];
                const int jend = 3 * (q + 1);
                for (int j = 0; j < jend; ++j) o = fmaf(sAQ[q][j], sU[r][j], o);
                out[((size_t)(t0 + q) * H + h) * 64 + dv0 + r] = f2bf_u(o);
            }
            for (int i = 0; i < mc; ++i) sU[r][i] *= s_ge[i / 3];
        }
        __syncthreads();

        // 4. Batched rank-24 state update (pure register FMA)
        const float g_tot = s_gp[tc - 1];
        s0.x *= g_tot; s0.y *= g_tot; s0.z *= g_tot; s0.w *= g_tot;
        s1.x *= g_tot; s1.y *= g_tot; s1.z *= g_tot; s1.w *= g_tot;
        for (int i = 0; i < mc; ++i) {
            const float4 k4 = *reinterpret_cast<const float4*>(&sK[i][lane * 4]);
            const float w0 = sU[wid * 2 + 0][i];
            const float w1 = sU[wid * 2 + 1][i];
            s0.x = fmaf(w0, k4.x, s0.x); s0.y = fmaf(w0, k4.y, s0.y); s0.z = fmaf(w0, k4.z, s0.z); s0.w = fmaf(w0, k4.w, s0.w);
            s1.x = fmaf(w1, k4.x, s1.x); s1.y = fmaf(w1, k4.y, s1.y); s1.z = fmaf(w1, k4.z, s1.z); s1.w = fmaf(w1, k4.w, s1.w);
        }
        __syncthreads();
    }

    head_state4[(size_t)(dv0 + wid * 2) * 32 + lane] = s0;
    head_state4[(size_t)(dv0 + wid * 2 + 1) * 32 + lane] = s1;
}

#if !defined(STRATA_USE_HIP)
__device__ __forceinline__ float dot4f(const float4& a, const float4& b) { return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w; }

// 32 butterfly sums at once: lane l ends with the sum over the warp of v[l] (the pairing of wsum32), 31 shuffles instead of 160
template <int S>
__device__ __forceinline__ void wsum32_t_stage(float (&v)[32], int lane) {
    const bool up = (lane & S) != 0;
    #pragma unroll
    for (int i = 0; i < S; ++i) {
        const float send = up ? v[i] : v[i + S];
        const float keep = up ? v[i + S] : v[i];
        v[i] = keep + __shfl_xor_sync(0xffffffffu, send, S);
    }
}
__device__ __forceinline__ float wsum32_t(float (&v)[32], int lane) {
    wsum32_t_stage<16>(v, lane);
    wsum32_t_stage<8>(v, lane);
    wsum32_t_stage<4>(v, lane);
    wsum32_t_stage<2>(v, lane);
    wsum32_t_stage<1>(v, lane);
    return v[0];
}

// The per-step decay products of k_gdp_scan_prompt (s_gr 8x8 | s_gp 8 | s_ge 8 per 8-token step and head), computed ahead by the same operations.
constexpr int GATE_REC = 80;
__global__ void __launch_bounds__(32) k_gdp_gates_v70(const __nv_bfloat16* __restrict__ fused, const float* __restrict__ A_log, const float* __restrict__ dt_bias,
                                                      float* __restrict__ gates, int T, int H, float decay_lower_bound) {
    const int step = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    const int t0 = step * 8;
    const int tc = min(8, T - t0);
    __shared__ float s_gp[8], s_ge[8], s_gr[8][8];
    if (tid < 8) {
        const float neg_exp_a = -expf(A_log[h]);
        const float bias_h = dt_bias[h];
        float g_val = 1.0f;
        if (tid < tc) {
            const float d_in = bf2f_u(fused[(size_t)(t0 + tid) * FUSED_STRIDE + D_OFF + h]) + bias_h;
            g_val = expf(fmaxf(neg_exp_a * softplus_f(d_in), decay_lower_bound));
        }
        s_gp[tid] = g_val;
        for (int b = 0; b < 8; ++b) s_gr[tid][b] = 0.0f;
    }
    __syncwarp();
    if (tid < 8) {
        float f = 1.0f;
        for (int b = tid; b >= 0; --b) {
            s_gr[tid][b] = f;
            f *= s_gp[b];
        }
        s_ge[tid] = f;
    }
    __syncwarp();
    float* rec = gates + ((size_t)step * H + h) * GATE_REC;
    if (tid < 8) {
        rec[64 + tid] = s_ge[tid];
        rec[72 + tid] = (tid < tc) ? s_gr[tc - 1][tid] : 1.0f;
    }
    for (int i = tid; i < 64; i += 32) rec[i] = s_gr[i >> 3][i & 7];
}

// k_gdp_scan_prompt for sm_70: two blocks of 32 dv rows per head (one row per warp); each warp turns its state projections and one Gram row
// into a single 32-way transposed reduction; the triangular solve runs column-parallel across lanes; the inputs of step t+8 are loaded while
// step t computes.
__global__ void __launch_bounds__(1024, 1) k_gdp_scan_prompt_v70(
    const __nv_bfloat16* __restrict__ fused, const float* __restrict__ gates,
    float* __restrict__ ssm_state, __nv_bfloat16* __restrict__ out,
    int T, int H) {
    const int h = blockIdx.x;
    const int dv0 = blockIdx.y * 32;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ __align__(16) float sX[32][128];
    __shared__ float sG[24][25];
    __shared__ float sAQ[8][25];
    __shared__ float sV[24][32];
    __shared__ float sSK[32][24];
    __shared__ float sSQ[32][8];
    __shared__ float sU[32][24];
    __shared__ float s_beta[24];
    __shared__ float s_gp[8];
    __shared__ float s_ge[8];
    __shared__ float s_gr[8][8];

    float4* head_state4 = reinterpret_cast<float4*>(ssm_state + (size_t)h * 64 * 128);
    float4 s = head_state4[(size_t)(dv0 + wid) * 32 + lane];

    const float q_scale = rsqrtf(128.0f);
    const bool isk = wid < 24;
    const int tl = isk ? wid / 3 : wid - 24;
    const int u = isk ? wid - tl * 3 : 0;
    const size_t xoff = isk ? (size_t)(K_OFF + (h * 3 + u) * 128 + lane * 4) : (size_t)(Q_OFF + h * 128 + lane * 4);

    float4 xv = make_float4(0.f, 0.f, 0.f, 0.f);
    __nv_bfloat16 vraw = __float2bfloat16(0.f), braw = __float2bfloat16(0.f);
    float grec = 0.f;
    auto fetch = [&](int t0) {
        const int tc = min(8, T - t0);
        xv = make_float4(0.f, 0.f, 0.f, 0.f);
        if (tl < tc) {
            const __nv_bfloat16* row = fused + (size_t)(t0 + tl) * FUSED_STRIDE;
            xv = ld_bf16x4(row + xoff);
            if (isk) {
                vraw = row[V_OFF + (h * 3 + u) * 64 + dv0 + lane];
                if (lane == 0) braw = row[B_OFF + h * 3 + u];
            }
        }
        if (tid < GATE_REC) grec = gates[((size_t)(t0 >> 3) * H + h) * GATE_REC + tid];
    };
    fetch(0);

    for (int t0 = 0; t0 < T; t0 += 8) {
        const int tc = min(8, T - t0);
        const int mc = tc * 3;
        {
            const bool valid = tl < tc;
            const float ss = wsum32(dot4f(xv, xv));
            float sc = 0.f;
            if (valid) sc = isk ? rsqrtf(ss + 1e-6f) : rsqrtf(ss + 1e-6f) * q_scale;
            *reinterpret_cast<float4*>(&sX[wid][lane * 4]) = make_float4(xv.x * sc, xv.y * sc, xv.z * sc, xv.w * sc);
            if (isk && valid) {
                sV[wid][lane] = bf2f_u(vraw);
                if (lane == 0) s_beta[wid] = sigmoid_f(bf2f_u(braw));
            }
            if (tid < 64) s_gr[tid >> 3][tid & 7] = grec;
            else if (tid < 72) s_gp[tid - 64] = grec;
            else if (tid < GATE_REC) s_ge[tid - 72] = grec;
        }
        __syncthreads();
        if (t0 + 8 < T) fetch(t0 + 8);

        {
            float p[32];
            #pragma unroll
            for (int j = 0; j < 32; ++j) p[j] = dot4f(s, *reinterpret_cast<const float4*>(&sX[j][lane * 4]));
            const float d = wsum32_t(p, lane);
            if (lane < mc) sSK[wid][lane] = d;
            else if (lane >= 24 && lane - 24 < tc) sSQ[wid][lane - 24] = d;
        }
        {
            const bool rowk = wid < 24;
            const int q = wid - 24;
            if (rowk ? (wid >= 1 && wid < mc) : (q < tc)) {
                const float4 xi = *reinterpret_cast<const float4*>(&sX[wid][lane * 4]);
                float p[32];
                #pragma unroll
                for (int j = 0; j < 32; ++j) p[j] = dot4f(xi, *reinterpret_cast<const float4*>(&sX[j][lane * 4]));
                const float d = wsum32_t(p, lane);
                if (rowk) {
                    if (lane < wid) sG[wid][lane] = d * s_gr[wid / 3][lane / 3];
                } else if (lane < 3 * (q + 1)) {
                    sAQ[q][lane] = d * s_gr[q][lane / 3];
                }
            }
        }
        __syncthreads();

        {
            const int r = wid;
            const bool act = lane < mc;
            float acc = 0.f, bl = 0.f, vl = 0.f;
            if (act) {
                acc = s_gp[lane / 3] * sSK[r][lane];
                bl = s_beta[lane];
                vl = sV[lane][r];
            }
            #pragma unroll
            for (int j = 0; j < 24; ++j) {
                if (j >= mc) break;
                float uj = 0.f;
                if (lane == j) uj = bl * (vl - acc);
                uj = __shfl_sync(0xffffffffu, uj, j);
                if (lane == j) sU[r][j] = uj;
                if (lane > j && act) acc = fmaf(sG[lane][j], uj, acc);
            }
        }
        __syncthreads();

        if (tid < 256) {
            const int q = tid >> 5, r = tid & 31;
            if (q < tc) {
                float o = s_gp[q] * sSQ[r][q];
                const int jend = 3 * (q + 1);
                for (int j = 0; j < jend; ++j) o = fmaf(sAQ[q][j], sU[r][j], o);
                out[((size_t)(t0 + q) * H + h) * 64 + dv0 + r] = f2bf_u(o);
            }
        }
        const float g_tot = s_gp[tc - 1];
        s.x *= g_tot; s.y *= g_tot; s.z *= g_tot; s.w *= g_tot;
        for (int i = 0; i < mc; ++i) {
            const float4 k4 = *reinterpret_cast<const float4*>(&sX[i][lane * 4]);
            const float w0 = sU[wid][i] * s_ge[i / 3];
            s.x = fmaf(w0, k4.x, s.x); s.y = fmaf(w0, k4.y, s.y); s.z = fmaf(w0, k4.z, s.z); s.w = fmaf(w0, k4.w, s.w);
        }
        __syncthreads();
    }

    head_state4[(size_t)(dv0 + wid) * 32 + lane] = s;
}
#endif  // !STRATA_USE_HIP

