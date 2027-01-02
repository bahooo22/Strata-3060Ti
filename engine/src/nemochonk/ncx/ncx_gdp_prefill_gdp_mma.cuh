// ncx: ncx_gdp_prefill_gdp_mma.cuh - tf32 mma helpers

#pragma once

#if !defined(STRATA_USE_HIP)
__device__ __forceinline__ uint32_t f32_to_tf32(float f) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(f));
    return r;
#else
    return __float_as_uint(f);
#endif
}

__device__ __forceinline__ void mma_m16n8k8_tf32(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
#endif
}

__device__ __forceinline__ void mma_m16n8k16_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
#endif
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
using Wy16 = __nv_bfloat16;
__device__ __forceinline__ Wy16 f2wy(float x) { return f2bf_u(x); }
__device__ __forceinline__ float wy2f(Wy16 x) { return bf2f_u(x); }
__device__ __forceinline__ uint16_t wy_bits(Wy16 x) { return __bfloat16_as_ushort(x); }
#else
using Wy16 = __half;
__device__ __forceinline__ Wy16 f2wy(float x) { return __float2half_rn(fminf(fmaxf(x, -65504.0f), 65504.0f)); }
__device__ __forceinline__ float wy2f(Wy16 x) { return __half2float(x); }
__device__ __forceinline__ uint16_t wy_bits(Wy16 x) { return __half_as_ushort(x); }
#endif

__device__ __forceinline__ void mma_m16n8k16_wy(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    mma_m16n8k16_bf16(d, a, b0, b1);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    // Turing sm_75: 2x m16n8k8.f16 has identical fragment layout (k=0..7 via a[0..1],b0; k=8..15 via a[2..3],b1)
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[2]), "r"(a[3]), "r"(b1));
#else
    (void)d; (void)a; (void)b0; (void)b1;
#endif
}

// Per-(chunk, head) workspace layout for C=16 (M=48) 2-stage TC Chunkwise WY GDP scan (all 16-byte aligned).
constexpr size_t WY_W_OFF     = 0;                       // [48, 128] bf16 = 12288 B
constexpr size_t WY_KEND_OFF  = WY_W_OFF + 12288;        // [48, 128] bf16 = 12288 B
constexpr size_t WY_QEFF_OFF  = WY_KEND_OFF + 12288;     // [16, 128] bf16 = 4096 B
constexpr size_t WY_U0_OFF    = WY_QEFF_OFF + 4096;      // [48,  64] bf16 = 6144 B
constexpr size_t WY_O0_OFF    = WY_U0_OFF + 6144;        // [16,  64] bf16 = 2048 B
constexpr size_t WY_GTOT_OFF  = WY_O0_OFF + 2048;        // [1] f32 (16 B padded)
constexpr size_t WY_CHUNK_BYTES = WY_GTOT_OFF + 16;      // 36880 B

// Stage 1: Parallel chunkwise WY preparation (C = 16 tokens, M = 48 HH steps, grid(sub_chunks, H), 128 threads/block).
// All chunks run 100% in parallel with BF16 TC Gram + FP32 parallel forward-substitution (zero cuBLAS!).
template <int HEADS = 24>
__global__ void __launch_bounds__(128, 2) k_gdp_wy_prep_c16(
    const __nv_bfloat16* __restrict__ fused,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    uint8_t* __restrict__ ws_base,
    int t_base, int T, int H, float decay_lower_bound) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    GDP_USE_LAYOUT(HEADS);
    const int ch = blockIdx.x;
    const int h = blockIdx.y;
    const int t0 = t_base + ch * 16;
    const int tc = min(16, T - t0);
    if (tc <= 0) return;
    const int mc = tc * 3;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int r = lane >> 2;
    const int c = lane & 3;

    uint8_t* cws = ws_base + ((size_t)ch * H + h) * WY_CHUNK_BYTES;
    Wy16* ws_W    = reinterpret_cast<Wy16*>(cws + WY_W_OFF);
    Wy16* ws_Kend = reinterpret_cast<Wy16*>(cws + WY_KEND_OFF);
    Wy16* ws_Qeff = reinterpret_cast<Wy16*>(cws + WY_QEFF_OFF);
    Wy16* ws_U0   = reinterpret_cast<Wy16*>(cws + WY_U0_OFF);
    Wy16* ws_O0   = reinterpret_cast<Wy16*>(cws + WY_O0_OFF);
    float* ws_gtot         = reinterpret_cast<float*>(cws + WY_GTOT_OFF);

    __shared__ float sG[64][49];
    __shared__ union {
        Wy16 sKQ[64][136];
        float sW[48][129];
    } sh;
    __shared__ Wy16 sQ_save[16][128];
    __shared__ float s_beta[48];
    __shared__ float s_kinv[48];
    __shared__ float s_gp[16];
    __shared__ float s_ge[16];
    __shared__ float s_gr[16][16];

    const float neg_exp_a = -expf(A_log[h]);
    const float bias_h = dt_bias[h];
    const float q_scale = rsqrtf(128.0f);

    // 1a. Cumulative intra-chunk decays
    if (tid < 16) {
        float g_val = 1.0f;
        if (tid < tc) {
            const float d_in = bf2f_u(fused[(size_t)(t0 + tid) * FUSED_STRIDE + D_OFF + h]) + bias_h;
            g_val = expf(fmaxf(neg_exp_a * softplus_f(d_in), decay_lower_bound));
        }
        s_gp[tid] = g_val;
    }
    __syncthreads();
    if (tid < 16) {
        float f = 1.0f;
        for (int b = tid; b >= 0; --b) {
            s_gr[tid][b] = f;
            f *= s_gp[b];
        }
        s_ge[tid] = f;
    }
    __syncthreads();
    if (tid < 16) {
        const float gp_t = s_ge[tid];
        s_gp[tid] = gp_t;
        s_ge[tid] = (tid < tc) ? s_gr[tc - 1][tid] : 1.0f;
    }
    __syncthreads();

    // 1b. Load & L2-normalize K[0..mc-1] + Q[0..tc-1]; write K_end directly to workspace
    for (int idx = wid; idx < 64; idx += 4) {
        if (idx < 48) {
            if (idx < mc) {
                const int tl = idx / 3;
                const int u = idx - tl * 3;
                const __nv_bfloat16* row = fused + (size_t)(t0 + tl) * FUSED_STRIDE;
                const float4 kv = ld_bf16x4(row + K_OFF + (h * 3 + u) * 128 + lane * 4);
                const float kinv = rsqrtf(wsum32(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w) + 1e-6f);
                const float kx = kv.x * kinv, ky = kv.y * kinv, kz = kv.z * kinv, kw = kv.w * kinv;
                sh.sKQ[idx][lane * 4 + 0] = f2wy(kx);
                sh.sKQ[idx][lane * 4 + 1] = f2wy(ky);
                sh.sKQ[idx][lane * 4 + 2] = f2wy(kz);
                sh.sKQ[idx][lane * 4 + 3] = f2wy(kw);
                const float ge = s_ge[tl];
                ws_Kend[idx * 128 + lane * 4 + 0] = f2wy(kx * ge);
                ws_Kend[idx * 128 + lane * 4 + 1] = f2wy(ky * ge);
                ws_Kend[idx * 128 + lane * 4 + 2] = f2wy(kz * ge);
                ws_Kend[idx * 128 + lane * 4 + 3] = f2wy(kw * ge);
                if (lane == 0) {
                    s_kinv[idx] = kinv;
                    s_beta[idx] = sigmoid_f(bf2f_u(row[B_OFF + h * 3 + u]));
                }
            } else {
                *reinterpret_cast<uint2*>(&sh.sKQ[idx][lane * 4]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&ws_Kend[idx * 128 + lane * 4]) = make_uint2(0u, 0u);
                if (lane == 0) { s_kinv[idx] = 0.f; s_beta[idx] = 0.f; }
            }
        } else {
            const int ql = idx - 48;
            if (ql < tc) {
                const __nv_bfloat16* row = fused + (size_t)(t0 + ql) * FUSED_STRIDE;
                const float4 qv = ld_bf16x4(row + Q_OFF + h * 128 + lane * 4);
                const float qinv = rsqrtf(wsum32(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w) + 1e-6f) * q_scale;
                const Wy16 b0 = f2wy(qv.x * qinv), b1 = f2wy(qv.y * qinv);
                const Wy16 b2 = f2wy(qv.z * qinv), b3 = f2wy(qv.w * qinv);
                sh.sKQ[idx][lane * 4 + 0] = b0; sh.sKQ[idx][lane * 4 + 1] = b1;
                sh.sKQ[idx][lane * 4 + 2] = b2; sh.sKQ[idx][lane * 4 + 3] = b3;
                sQ_save[ql][lane * 4 + 0] = b0; sQ_save[ql][lane * 4 + 1] = b1;
                sQ_save[ql][lane * 4 + 2] = b2; sQ_save[ql][lane * 4 + 3] = b3;
            } else {
                *reinterpret_cast<uint2*>(&sh.sKQ[idx][lane * 4]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&sQ_save[ql][lane * 4]) = make_uint2(0u, 0u);
            }
        }
    }
    __syncthreads();

    // 2. Tensor Core Gram: 18 non-upper-triangular 16x8 tiles of KQ[64,128] @ K^T[128,48]
    static constexpr uint8_t kTiles[18][2] = {
        {0,0}, {0,1},
        {1,0}, {1,1}, {1,2}, {1,3},
        {2,0}, {2,1}, {2,2}, {2,3}, {2,4}, {2,5},
        {3,0}, {3,1}, {3,2}, {3,3}, {3,4}, {3,5}
    };
    for (int ti = wid; ti < 18; ti += 4) {
        const int m0 = (int)kTiles[ti][0] * 16;
        const int n0 = (int)kTiles[ti][1] * 8;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&sh.sKQ[m0 + r + 0][k0 + 2 * c]);
            a[1] = *reinterpret_cast<const uint32_t*>(&sh.sKQ[m0 + r + 8][k0 + 2 * c]);
            a[2] = *reinterpret_cast<const uint32_t*>(&sh.sKQ[m0 + r + 0][k0 + 2 * c + 8]);
            a[3] = *reinterpret_cast<const uint32_t*>(&sh.sKQ[m0 + r + 8][k0 + 2 * c + 8]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sh.sKQ[n0 + r][k0 + 2 * c]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sh.sKQ[n0 + r][k0 + 2 * c + 8]);
            mma_m16n8k16_wy(acc, a, b0, b1);
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int row = m0 + r + (p >> 1) * 8;
            const int col = n0 + 2 * c + (p & 1);
            float val = 0.f;
            if (row < 48) {
                if (col < row) val = s_beta[row] * s_gr[row / 3][col / 3] * acc[p];
            } else {
                const int q = row - 48;
                if (col < 3 * (q + 1)) val = s_gr[q][col / 3] * acc[p];
            }
            sG[row][col] = val;
        }
    }
    __syncthreads();

    // 3. Parallel FP32 forward-sub for U_0[48,64] + intra-chunk output O_0[16,64] (64 threads in parallel)
    if (tid < 64) {
        const int dv = tid;
        for (int i = 0; i < mc; ++i) {
            const int tl = i / 3;
            const int u = i - tl * 3;
            float v = s_beta[i] * bf2f_u(fused[(size_t)(t0 + tl) * FUSED_STRIDE + V_OFF + (h * 3 + u) * 64 + dv]);
            for (int j = 0; j < i; ++j) v = fmaf(-sG[i][j], sh.sW[j][dv], v);
            sh.sW[i][dv] = v;
            ws_U0[i * 64 + dv] = f2wy(v);
        }
        for (int i = mc; i < 48; ++i) ws_U0[i * 64 + dv] = f2wy(0.f);
        for (int q = 0; q < tc; ++q) {
            float o = 0.f;
            const int jend = 3 * (q + 1);
            for (int j = 0; j < jend; ++j) o = fmaf(sG[48 + q][j], sh.sW[j][dv], o);
            ws_O0[q * 64 + dv] = f2wy(o);
        }
    }
    __syncthreads();

    // 4. Parallel FP32 forward-sub for W[48,128] + effective query Q_eff[16,128] (ALL 128 threads in parallel)
    {
        const int dk = tid;
        for (int i = 0; i < mc; ++i) {
            const int tl = i / 3;
            const int u = i - tl * 3;
            const float kn = bf2f_u(fused[(size_t)(t0 + tl) * FUSED_STRIDE + K_OFF + (h * 3 + u) * 128 + dk]) * s_kinv[i];
            float w = s_beta[i] * s_gp[tl] * kn;
            for (int j = 0; j < i; ++j) w = fmaf(-sG[i][j], sh.sW[j][dk], w);
            sh.sW[i][dk] = w;
            ws_W[i * 128 + dk] = f2wy(w);
        }
        for (int i = mc; i < 48; ++i) ws_W[i * 128 + dk] = f2wy(0.f);
        for (int q = 0; q < tc; ++q) {
            float qe = s_gp[q] * wy2f(sQ_save[q][dk]);
            const int jend = 3 * (q + 1);
            for (int j = 0; j < jend; ++j) qe = fmaf(-sG[48 + q][j], sh.sW[j][dk], qe);
            ws_Qeff[q * 128 + dk] = f2wy(qe);
        }
        for (int q = tc; q < 16; ++q) ws_Qeff[q * 128 + dk] = f2wy(0.f);
    }
    if (tid == 0) *ws_gtot = s_gp[tc - 1];
#else
    (void)fused; (void)A_log; (void)dt_bias; (void)ws_base; (void)t_base; (void)T; (void)H; (void)decay_lower_bound;
#endif
}

// Stage 2: Ultra-fast Tensor-Core chunkwise state scan (C = 16 tokens/step, grid(H, 8) = 192 blocks x 128 threads).
__global__ void __launch_bounds__(128, 4) k_gdp_wy_scan_c16(
    const uint8_t* __restrict__ ws_base,
    float* __restrict__ ssm_state,
    __nv_bfloat16* __restrict__ out,
    int t_base, int T, int sub_chunks, int H) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    const int h = blockIdx.x;
    const int dv0 = blockIdx.y * 8;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int r = lane >> 2;
    const int c = lane & 3;

    __shared__ __align__(16) Wy16 sMat[64][136];  // W[48,128] + Q_eff[16,128], then K_end[48,128] (17.4 KiB)
    __shared__ __align__(16) Wy16 sS[8][136];     // FP16/BF16 mirror of S[dv0..dv0+7][0..127] (2.1 KiB)
    __shared__ __align__(16) Wy16 sU[8][56];      // U[8,48] padded to 56 (0.9 KiB)

    float* head_state = ssm_state + (size_t)h * 64 * 128;
    float st_acc[2][4];
    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int dk0 = wid * 32 + t * 16 + r;
        const int dk1 = dk0 + 8;
        const int dvc0 = 2 * c, dvc1 = dvc0 + 1;
        st_acc[t][0] = head_state[(size_t)(dv0 + dvc0) * 128 + dk0];
        st_acc[t][1] = head_state[(size_t)(dv0 + dvc1) * 128 + dk0];
        st_acc[t][2] = head_state[(size_t)(dv0 + dvc0) * 128 + dk1];
        st_acc[t][3] = head_state[(size_t)(dv0 + dvc1) * 128 + dk1];
        sS[dvc0][dk0] = f2wy(st_acc[t][0]);
        sS[dvc1][dk0] = f2wy(st_acc[t][1]);
        sS[dvc0][dk1] = f2wy(st_acc[t][2]);
        sS[dvc1][dk1] = f2wy(st_acc[t][3]);
    }
    __syncthreads();

    for (int ch = 0; ch < sub_chunks; ++ch) {
        const int t0 = t_base + ch * 16;
        const int tc = min(16, T - t0);
        const int mc = tc * 3;
        const uint8_t* cws = ws_base + ((size_t)ch * H + h) * WY_CHUNK_BYTES;
        const Wy16* ws_W    = reinterpret_cast<const Wy16*>(cws + WY_W_OFF);
        const Wy16* ws_Kend = reinterpret_cast<const Wy16*>(cws + WY_KEND_OFF);
        const Wy16* ws_Qeff = reinterpret_cast<const Wy16*>(cws + WY_QEFF_OFF);
        const Wy16* ws_U0   = reinterpret_cast<const Wy16*>(cws + WY_U0_OFF);
        const Wy16* ws_O0   = reinterpret_cast<const Wy16*>(cws + WY_O0_OFF);
        const float g_tot   = *reinterpret_cast<const float*>(cws + WY_GTOT_OFF);

        // 1. Coalesced copy of W[48,128] + Q_eff[16,128] -> sMat[0..63]
        for (int row = wid; row < 64; row += 4) {
            const Wy16* src = (row < 48) ? (ws_W + row * 128 + lane * 4) : (ws_Qeff + (row - 48) * 128 + lane * 4);
            *reinterpret_cast<uint2*>(&sMat[row][lane * 4]) = *reinterpret_cast<const uint2*>(src);
        }
        __syncthreads();

        // 2. 4-warp symmetric projection: Warps 0..2 compute W @ S^T, Warp 3 computes Q_eff @ S^T
        const int m0 = wid * 16;
        float d0[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&sMat[m0 + r + 0][k0 + 2 * c]);
            a[1] = *reinterpret_cast<const uint32_t*>(&sMat[m0 + r + 8][k0 + 2 * c]);
            a[2] = *reinterpret_cast<const uint32_t*>(&sMat[m0 + r + 0][k0 + 2 * c + 8]);
            a[3] = *reinterpret_cast<const uint32_t*>(&sMat[m0 + r + 8][k0 + 2 * c + 8]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sS[r][k0 + 2 * c]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sS[r][k0 + 2 * c + 8]);
            mma_m16n8k16_wy(d0, a, b0, b1);
        }

        if (wid == 3) {
            const int dvc0 = 2 * c, dvc1 = dvc0 + 1;
            if (r < tc) {
                const size_t ob = ((size_t)(t0 + r) * H + h) * 64 + dv0;
                out[ob + dvc0] = f2bf_u(wy2f(ws_O0[r * 64 + dv0 + dvc0]) + d0[0]);
                out[ob + dvc1] = f2bf_u(wy2f(ws_O0[r * 64 + dv0 + dvc1]) + d0[1]);
            }
            if (r + 8 < tc) {
                const size_t ob = ((size_t)(t0 + r + 8) * H + h) * 64 + dv0;
                out[ob + dvc0] = f2bf_u(wy2f(ws_O0[(r + 8) * 64 + dv0 + dvc0]) + d0[2]);
                out[ob + dvc1] = f2bf_u(wy2f(ws_O0[(r + 8) * 64 + dv0 + dvc1]) + d0[3]);
            }
        } else {
            const int i0 = m0 + r, i1 = i0 + 8;
            const int dvc0 = 2 * c, dvc1 = dvc0 + 1;
            sU[dvc0][i0] = (i0 < mc) ? f2wy(wy2f(ws_U0[i0 * 64 + dv0 + dvc0]) - d0[0]) : f2wy(0.f);
            sU[dvc1][i0] = (i0 < mc) ? f2wy(wy2f(ws_U0[i0 * 64 + dv0 + dvc1]) - d0[1]) : f2wy(0.f);
            sU[dvc0][i1] = (i1 < mc) ? f2wy(wy2f(ws_U0[i1 * 64 + dv0 + dvc0]) - d0[2]) : f2wy(0.f);
            sU[dvc1][i1] = (i1 < mc) ? f2wy(wy2f(ws_U0[i1 * 64 + dv0 + dvc1]) - d0[3]) : f2wy(0.f);
        }
        __syncthreads();

        // 3. Copy K_end[48,128] -> sMat[0..47]
        for (int row = wid; row < 48; row += 4) {
            *reinterpret_cast<uint2*>(&sMat[row][lane * 4]) = *reinterpret_cast<const uint2*>(ws_Kend + row * 128 + lane * 4);
        }
        __syncthreads();

        // 4. Rank-48 state update: S^T = g_tot * S^T + K_end^T @ U^T
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            st_acc[t][0] *= g_tot; st_acc[t][1] *= g_tot;
            st_acc[t][2] *= g_tot; st_acc[t][3] *= g_tot;
        }
        #pragma unroll
        for (int k0 = 0; k0 < 48; k0 += 16) {
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sU[r][k0 + 2 * c]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sU[r][k0 + 2 * c + 8]);
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int dk0 = wid * 32 + t * 16 + r;
                const int dk1 = dk0 + 8;
                uint32_t a[4];
                a[0] = (uint32_t)wy_bits(sMat[k0 + 2 * c + 0][dk0]) |
                       ((uint32_t)wy_bits(sMat[k0 + 2 * c + 1][dk0]) << 16);
                a[1] = (uint32_t)wy_bits(sMat[k0 + 2 * c + 0][dk1]) |
                       ((uint32_t)wy_bits(sMat[k0 + 2 * c + 1][dk1]) << 16);
                a[2] = (uint32_t)wy_bits(sMat[k0 + 2 * c + 8][dk0]) |
                       ((uint32_t)wy_bits(sMat[k0 + 2 * c + 9][dk0]) << 16);
                a[3] = (uint32_t)wy_bits(sMat[k0 + 2 * c + 8][dk1]) |
                       ((uint32_t)wy_bits(sMat[k0 + 2 * c + 9][dk1]) << 16);
                mma_m16n8k16_wy(st_acc[t], a, b0, b1);
            }
        }
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int dk0 = wid * 32 + t * 16 + r;
            const int dk1 = dk0 + 8;
            const int dvc0 = 2 * c, dvc1 = dvc0 + 1;
            sS[dvc0][dk0] = f2wy(st_acc[t][0]);
            sS[dvc1][dk0] = f2wy(st_acc[t][1]);
            sS[dvc0][dk1] = f2wy(st_acc[t][2]);
            sS[dvc1][dk1] = f2wy(st_acc[t][3]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int dk0 = wid * 32 + t * 16 + r;
        const int dk1 = dk0 + 8;
        const int dvc0 = 2 * c, dvc1 = dvc0 + 1;
        head_state[(size_t)(dv0 + dvc0) * 128 + dk0] = st_acc[t][0];
        head_state[(size_t)(dv0 + dvc1) * 128 + dk0] = st_acc[t][1];
        head_state[(size_t)(dv0 + dvc0) * 128 + dk1] = st_acc[t][2];
        head_state[(size_t)(dv0 + dvc1) * 128 + dk1] = st_acc[t][3];
    }
#else
    (void)ws_base; (void)ssm_state; (void)out; (void)t_base; (void)T; (void)sub_chunks; (void)H;
#endif
}

#if !defined(STRATA_USE_HIP)
// Stage 1 with a right-looking solve. The left-looking loops of k_gdp_wy_prep_c16 wait for a shared-memory load and an FMA per (i, j) step, one after the other, with
// 8 warps per SM. Here every unknown of a column lives in a register and row j is subtracted from all later rows at once: for each row the subtractions still run in
// ascending j with the same operands, so the results are bit-identical, and nothing waits. The forward-substituted rows need no shared memory (4 blocks per SM).
template <int HEADS = 24>
__global__ void __launch_bounds__(128, 4) k_gdp_wy_prep_rl(
    const __nv_bfloat16* __restrict__ fused,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    uint8_t* __restrict__ ws_base,
    int t_base, int T, int H, float decay_lower_bound) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    GDP_USE_LAYOUT(HEADS);
    const int ch = blockIdx.x;
    const int h = blockIdx.y;
    const int t0 = t_base + ch * 16;
    const int tc = min(16, T - t0);
    if (tc <= 0) return;
    const int mc = tc * 3;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int r = lane >> 2;
    const int c = lane & 3;

    uint8_t* cws = ws_base + ((size_t)ch * H + h) * WY_CHUNK_BYTES;
    __nv_bfloat16* ws_W    = reinterpret_cast<__nv_bfloat16*>(cws + WY_W_OFF);
    __nv_bfloat16* ws_Kend = reinterpret_cast<__nv_bfloat16*>(cws + WY_KEND_OFF);
    __nv_bfloat16* ws_Qeff = reinterpret_cast<__nv_bfloat16*>(cws + WY_QEFF_OFF);
    __nv_bfloat16* ws_U0   = reinterpret_cast<__nv_bfloat16*>(cws + WY_U0_OFF);
    __nv_bfloat16* ws_O0   = reinterpret_cast<__nv_bfloat16*>(cws + WY_O0_OFF);
    float* ws_gtot         = reinterpret_cast<float*>(cws + WY_GTOT_OFF);

    __shared__ __align__(16) float sG[48][68];  // [col j][row i]: a column's multipliers are adjacent
    __shared__ __align__(16) __nv_bfloat16 sKQ[64][136];
    __shared__ float s_beta[48];
    __shared__ float s_kinv[48];
    __shared__ float s_gp[16];
    __shared__ float s_ge[16];
    __shared__ float s_gr[16][16];

    const float neg_exp_a = -expf(A_log[h]);
    const float bias_h = dt_bias[h];
    const float q_scale = rsqrtf(128.0f);

    // 1a. Cumulative intra-chunk decays
    if (tid < 16) {
        float g_val = 1.0f;
        if (tid < tc) {
            const float d_in = bf2f_u(fused[(size_t)(t0 + tid) * FUSED_STRIDE + D_OFF + h]) + bias_h;
            g_val = expf(fmaxf(neg_exp_a * softplus_f(d_in), decay_lower_bound));
        }
        s_gp[tid] = g_val;
    }
    __syncthreads();
    if (tid < 16) {
        float f = 1.0f;
        for (int b = tid; b >= 0; --b) {
            s_gr[tid][b] = f;
            f *= s_gp[b];
        }
        s_ge[tid] = f;
    }
    __syncthreads();
    if (tid < 16) {
        const float gp_t = s_ge[tid];
        s_gp[tid] = gp_t;
        s_ge[tid] = (tid < tc) ? s_gr[tc - 1][tid] : 1.0f;
    }
    __syncthreads();

    // 1b. Load & L2-normalize K[0..mc-1] + Q[0..tc-1]; write K_end directly to workspace
    for (int idx = wid; idx < 64; idx += 4) {
        if (idx < 48) {
            if (idx < mc) {
                const int tl = idx / 3;
                const int u = idx - tl * 3;
                const __nv_bfloat16* row = fused + (size_t)(t0 + tl) * FUSED_STRIDE;
                const float4 kv = ld_bf16x4(row + K_OFF + (h * 3 + u) * 128 + lane * 4);
                const float kinv = rsqrtf(wsum32(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w) + 1e-6f);
                const float kx = kv.x * kinv, ky = kv.y * kinv, kz = kv.z * kinv, kw = kv.w * kinv;
                sKQ[idx][lane * 4 + 0] = f2bf_u(kx);
                sKQ[idx][lane * 4 + 1] = f2bf_u(ky);
                sKQ[idx][lane * 4 + 2] = f2bf_u(kz);
                sKQ[idx][lane * 4 + 3] = f2bf_u(kw);
                const float ge = s_ge[tl];
                ws_Kend[idx * 128 + lane * 4 + 0] = f2bf_u(kx * ge);
                ws_Kend[idx * 128 + lane * 4 + 1] = f2bf_u(ky * ge);
                ws_Kend[idx * 128 + lane * 4 + 2] = f2bf_u(kz * ge);
                ws_Kend[idx * 128 + lane * 4 + 3] = f2bf_u(kw * ge);
                if (lane == 0) {
                    s_kinv[idx] = kinv;
                    s_beta[idx] = sigmoid_f(bf2f_u(row[B_OFF + h * 3 + u]));
                }
            } else {
                *reinterpret_cast<uint2*>(&sKQ[idx][lane * 4]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&ws_Kend[idx * 128 + lane * 4]) = make_uint2(0u, 0u);
                if (lane == 0) { s_kinv[idx] = 0.f; s_beta[idx] = 0.f; }
            }
        } else {
            const int ql = idx - 48;
            if (ql < tc) {
                const __nv_bfloat16* row = fused + (size_t)(t0 + ql) * FUSED_STRIDE;
                const float4 qv = ld_bf16x4(row + Q_OFF + h * 128 + lane * 4);
                const float qinv = rsqrtf(wsum32(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w) + 1e-6f) * q_scale;
                const __nv_bfloat16 b0 = f2bf_u(qv.x * qinv), b1 = f2bf_u(qv.y * qinv);
                const __nv_bfloat16 b2 = f2bf_u(qv.z * qinv), b3 = f2bf_u(qv.w * qinv);
                sKQ[idx][lane * 4 + 0] = b0; sKQ[idx][lane * 4 + 1] = b1;
                sKQ[idx][lane * 4 + 2] = b2; sKQ[idx][lane * 4 + 3] = b3;
            } else {
                *reinterpret_cast<uint2*>(&sKQ[idx][lane * 4]) = make_uint2(0u, 0u);
            }
        }
    }
    __syncthreads();

    // 2. BF16 Tensor Core Gram: 18 non-upper-triangular 16x8 tiles of KQ[64,128] @ K^T[128,48]
    static constexpr uint8_t kTiles[18][2] = {
        {0,0}, {0,1},
        {1,0}, {1,1}, {1,2}, {1,3},
        {2,0}, {2,1}, {2,2}, {2,3}, {2,4}, {2,5},
        {3,0}, {3,1}, {3,2}, {3,3}, {3,4}, {3,5}
    };
    for (int ti = wid; ti < 18; ti += 4) {
        const int m0 = (int)kTiles[ti][0] * 16;
        const int n0 = (int)kTiles[ti][1] * 8;
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&sKQ[m0 + r + 0][k0 + 2 * c]);
            a[1] = *reinterpret_cast<const uint32_t*>(&sKQ[m0 + r + 8][k0 + 2 * c]);
            a[2] = *reinterpret_cast<const uint32_t*>(&sKQ[m0 + r + 0][k0 + 2 * c + 8]);
            a[3] = *reinterpret_cast<const uint32_t*>(&sKQ[m0 + r + 8][k0 + 2 * c + 8]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sKQ[n0 + r][k0 + 2 * c]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sKQ[n0 + r][k0 + 2 * c + 8]);
            mma_m16n8k16_bf16(acc, a, b0, b1);
        }
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            const int row = m0 + r + (p >> 1) * 8;
            const int col = n0 + 2 * c + (p & 1);
            float val = 0.f;
            if (row < 48) {
                if (col < row) val = s_beta[row] * s_gr[row / 3][col / 3] * acc[p];
            } else {
                const int q = row - 48;
                if (col < 3 * (q + 1)) val = s_gr[q][col / 3] * acc[p];
            }
            sG[col][row] = val;
        }
    }
    __syncthreads();

    // 3 + 4. Right-looking solve of [48 unknowns | 16 output rows] for one column per thread: pass 1 = U_0 / O_0 (64 columns), pass 0 = W / Q_eff (128 columns)
    auto solve = [&](auto pass_c) {
        constexpr int pass = decltype(pass_c)::value;
        float v[64];
        #pragma unroll
        for (int i = 0; i < 48; ++i) {
            const int tl = i / 3, u = i - tl * 3;
            v[i] = 0.f;
            if (i < mc) {
                const __nv_bfloat16* row = fused + (size_t)(t0 + tl) * FUSED_STRIDE;
                if (pass == 0) v[i] = s_beta[i] * s_gp[tl] * (bf2f_u(row[K_OFF + (h * 3 + u) * 128 + tid]) * s_kinv[i]);
                else v[i] = s_beta[i] * bf2f_u(row[V_OFF + (h * 3 + u) * 64 + tid]);
            }
        }
        #pragma unroll
        for (int q = 0; q < 16; ++q) v[48 + q] = pass == 0 ? s_gp[q] * bf2f_u(sKQ[48 + q][tid]) : 0.f;
        constexpr float sg = pass == 0 ? -1.f : 1.f;  // Q_eff subtracts, O_0 adds
        #pragma unroll
        for (int j = 0; j < 48; ++j) {
            asm volatile("" ::: "memory");  // keeps the multiplier loads at their step (hoisted out of the pass loop they would all be spilled)
            const float wj = v[j], wq = sg * wj;
            #pragma unroll
            for (int i = j + 1; i < 64; ++i) {
                if (i < 48) v[i] = fmaf(-sG[j][i], wj, v[i]);
                else if (j < 3 * (i - 48 + 1)) v[i] = fmaf(sG[j][i], wq, v[i]);
            }
        }
        __nv_bfloat16* o1 = pass == 0 ? ws_W + tid : ws_U0 + tid;
        __nv_bfloat16* o2 = pass == 0 ? ws_Qeff + tid : ws_O0 + tid;
        const int st = pass == 0 ? 128 : 64;
        #pragma unroll
        for (int i = 0; i < 48; ++i) o1[i * st] = f2bf_u(v[i]);
        #pragma unroll
        for (int q = 0; q < 16; ++q) o2[q * st] = f2bf_u(v[48 + q]);
    };
    if (tid < 64) solve(std::integral_constant<int, 1>{});
    __syncthreads();
    solve(std::integral_constant<int, 0>{});
    if (tid == 0) *ws_gtot = s_gp[tc - 1];
#else
    (void)fused; (void)A_log; (void)dt_bias; (void)ws_base; (void)t_base; (void)T; (void)H; (void)decay_lower_bound;
#endif
}

// Stage 2 for ND x 8 value columns per block (grid(H, 8 / ND)). Every block of a head reads the whole workspace of a chunk (28 KiB), so with 8 columns per block the
// scan was bound by L2 bandwidth, not by the MMAs; wider blocks read it 8 / ND times. Same MMAs per element in the same order as k_gdp_wy_scan_c16: bit-identical.
template <int ND>
__global__ void __launch_bounds__(128) k_gdp_wy_scan_nd(
    const uint8_t* __restrict__ ws_base, float* __restrict__ ssm_state, __nv_bfloat16* __restrict__ out, int t_base, int T, int sub_chunks, int H) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const int h = blockIdx.x, dv0 = blockIdx.y * 8 * ND;
    const int tid = threadIdx.x, wid = tid >> 5, lane = tid & 31, r = lane >> 2, c = lane & 3;
    __shared__ __align__(16) __nv_bfloat16 sMat[64][136];     // W[48,128] + Q_eff[16,128]
    __shared__ __align__(16) __nv_bfloat16 sK[48][136];       // K_end[48,128]
    __shared__ __align__(16) __nv_bfloat16 sS[8 * ND][136];   // BF16 mirror of S[dv0..][0..127]
    __shared__ __align__(16) __nv_bfloat16 sU[8 * ND][56];    // U[.., 48]
    float* head_state = ssm_state + (size_t)h * 64 * 128 + (size_t)dv0 * 128;
    const int dvc = 2 * c;
    float acc[ND][2][4];
    auto mirror = [&]() {
        #pragma unroll
        for (int n = 0; n < ND; ++n)
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int dk0 = wid * 32 + t * 16 + r, dk1 = dk0 + 8;
                sS[n * 8 + dvc][dk0] = f2bf_u(acc[n][t][0]);
                sS[n * 8 + dvc + 1][dk0] = f2bf_u(acc[n][t][1]);
                sS[n * 8 + dvc][dk1] = f2bf_u(acc[n][t][2]);
                sS[n * 8 + dvc + 1][dk1] = f2bf_u(acc[n][t][3]);
            }
    };
    #pragma unroll
    for (int n = 0; n < ND; ++n)
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int dk0 = wid * 32 + t * 16 + r, dk1 = dk0 + 8;
            const float *p0 = head_state + (size_t)(n * 8 + dvc) * 128, *p1 = p0 + 128;
            acc[n][t][0] = p0[dk0]; acc[n][t][1] = p1[dk0]; acc[n][t][2] = p0[dk1]; acc[n][t][3] = p1[dk1];
        }
    mirror();

    #pragma unroll 1
    for (int ch = 0; ch < sub_chunks; ++ch) {
        const int t0 = t_base + ch * 16, tc = min(16, T - t0), mc = tc * 3;
        const uint8_t* cws = ws_base + ((size_t)ch * H + h) * WY_CHUNK_BYTES;
        const __nv_bfloat16* ws_W    = reinterpret_cast<const __nv_bfloat16*>(cws + WY_W_OFF);
        const __nv_bfloat16* ws_Kend = reinterpret_cast<const __nv_bfloat16*>(cws + WY_KEND_OFF);
        const __nv_bfloat16* ws_Qeff = reinterpret_cast<const __nv_bfloat16*>(cws + WY_QEFF_OFF);
        const __nv_bfloat16* ws_U0   = reinterpret_cast<const __nv_bfloat16*>(cws + WY_U0_OFF);
        const __nv_bfloat16* ws_O0   = reinterpret_cast<const __nv_bfloat16*>(cws + WY_O0_OFF);
        const float g_tot            = *reinterpret_cast<const float*>(cws + WY_GTOT_OFF);
        #pragma unroll
        for (int q = 0; q < 16; ++q)
            *reinterpret_cast<uint2*>(&sMat[wid + q * 4][lane * 4]) = *reinterpret_cast<const uint2*>((q < 12 ? ws_W + (wid + q * 4) * 128 : ws_Qeff + (wid + (q - 12) * 4) * 128) + lane * 4);
        #pragma unroll
        for (int q = 0; q < 12; ++q) *reinterpret_cast<uint2*>(&sK[wid + q * 4][lane * 4]) = *reinterpret_cast<const uint2*>(ws_Kend + (wid + q * 4) * 128 + lane * 4);
        const __nv_bfloat16* p0 = (wid == 3 ? ws_O0 : ws_U0 + wid * 16 * 64) + dv0 + dvc;
        uint32_t u0[ND][2];
        #pragma unroll
        for (int n = 0; n < ND; ++n) {
            u0[n][0] = *reinterpret_cast<const uint32_t*>(p0 + r * 64 + n * 8);
            u0[n][1] = *reinterpret_cast<const uint32_t*>(p0 + (r + 8) * 64 + n * 8);
        }
        __syncthreads();

        // projection: warps 0..2 W @ S^T, warp 3 Q_eff @ S^T
        const int m0 = wid * 16;
        float d[ND][4];
        #pragma unroll
        for (int n = 0; n < ND; ++n) { d[n][0] = 0.f; d[n][1] = 0.f; d[n][2] = 0.f; d[n][3] = 0.f; }
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&sMat[m0 + r + 0][k0 + dvc]);
            a[1] = *reinterpret_cast<const uint32_t*>(&sMat[m0 + r + 8][k0 + dvc]);
            a[2] = *reinterpret_cast<const uint32_t*>(&sMat[m0 + r + 0][k0 + dvc + 8]);
            a[3] = *reinterpret_cast<const uint32_t*>(&sMat[m0 + r + 8][k0 + dvc + 8]);
            #pragma unroll
            for (int n = 0; n < ND; ++n) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sS[n * 8 + r][k0 + dvc]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sS[n * 8 + r][k0 + dvc + 8]);
                mma_m16n8k16_bf16(d[n], a, b0, b1);
            }
        }
        #pragma unroll
        for (int n = 0; n < ND; ++n) {
            const float g00 = __uint_as_float(u0[n][0] << 16), g01 = __uint_as_float(u0[n][0] & 0xFFFF0000u);
            const float g10 = __uint_as_float(u0[n][1] << 16), g11 = __uint_as_float(u0[n][1] & 0xFFFF0000u);
            if (wid == 3) {
                __nv_bfloat16* o = out + ((size_t)(t0 + r) * H + h) * 64 + dv0 + n * 8 + dvc;
                if (r < tc) { o[0] = f2bf_u(g00 + d[n][0]); o[1] = f2bf_u(g01 + d[n][1]); }
                o += (size_t)8 * H * 64;
                if (r + 8 < tc) { o[0] = f2bf_u(g10 + d[n][2]); o[1] = f2bf_u(g11 + d[n][3]); }
            } else {
                const int i0 = m0 + r, i1 = i0 + 8;
                sU[n * 8 + dvc][i0]     = f2bf_u(i0 < mc ? g00 - d[n][0] : 0.f);
                sU[n * 8 + dvc + 1][i0] = f2bf_u(i0 < mc ? g01 - d[n][1] : 0.f);
                sU[n * 8 + dvc][i1]     = f2bf_u(i1 < mc ? g10 - d[n][2] : 0.f);
                sU[n * 8 + dvc + 1][i1] = f2bf_u(i1 < mc ? g11 - d[n][3] : 0.f);
            }
        }
        __syncthreads();

        // state update S^T = g_tot * S^T + K_end^T @ U^T
        #pragma unroll
        for (int n = 0; n < ND; ++n)
            #pragma unroll
            for (int t = 0; t < 2; ++t) { acc[n][t][0] *= g_tot; acc[n][t][1] *= g_tot; acc[n][t][2] *= g_tot; acc[n][t][3] *= g_tot; }
        #pragma unroll
        for (int k0 = 0; k0 < 48; k0 += 16) {
            uint32_t a[2][4];
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int dk0 = wid * 32 + t * 16 + r, dk1 = dk0 + 8;
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int kr = k0 + dvc + 8 * p;
                    a[t][2 * p]     = (uint32_t)__bfloat16_as_ushort(sK[kr][dk0]) | ((uint32_t)__bfloat16_as_ushort(sK[kr + 1][dk0]) << 16);
                    a[t][2 * p + 1] = (uint32_t)__bfloat16_as_ushort(sK[kr][dk1]) | ((uint32_t)__bfloat16_as_ushort(sK[kr + 1][dk1]) << 16);
                }
            }
            #pragma unroll
            for (int n = 0; n < ND; ++n) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sU[n * 8 + r][k0 + dvc]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sU[n * 8 + r][k0 + dvc + 8]);
                #pragma unroll
                for (int t = 0; t < 2; ++t) mma_m16n8k16_bf16(acc[n][t], a[t], b0, b1);
            }
        }
        mirror();
        __syncthreads();
    }
    #pragma unroll
    for (int n = 0; n < ND; ++n)
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int dk0 = wid * 32 + t * 16 + r, dk1 = dk0 + 8;
            float *p0 = head_state + (size_t)(n * 8 + dvc) * 128, *p1 = p0 + 128;
            p0[dk0] = acc[n][t][0]; p1[dk0] = acc[n][t][1]; p0[dk1] = acc[n][t][2]; p1[dk1] = acc[n][t][3];
        }
#endif
}
#endif  // !STRATA_USE_HIP

// TF32 Tensor-Core Gram-coupled warp-specialized GDP prompt scan (sm_80+).
// Packs K[24,128] + Q[8,128] into sKQ[32,132]; computes SK, SQ, G, AQ in ONE fused 32-MMA/warp loop,
// solves 24-step scalar triangular system, and updates S^T[128,8] in MMA accumulator registers (6 MMAs/warp).
// Grid: dim3(H, 8) = 192 blocks x 128 threads, ~28 KiB SMEM -> 3 CTAs/SM.
template <int HEADS = 24>
__global__ void __launch_bounds__(128, 3) k_gdp_scan_tc(
    const __nv_bfloat16* __restrict__ fused,
    const float* __restrict__ A_log, const float* __restrict__ dt_bias,
    float* __restrict__ ssm_state, __nv_bfloat16* __restrict__ out,
    int T, int H, float decay_lower_bound) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    GDP_USE_LAYOUT(HEADS);
    const int h = blockIdx.x;
    const int dv0 = blockIdx.y * 8;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int r = lane >> 2;
    const int c = lane & 3;

    __shared__ __align__(16) uint32_t sKQ[32][132];
    __shared__ __align__(16) uint32_t sS[8][132];
    __shared__ float sG[32][25];
    __shared__ float sSKQ[32][9];
    __shared__ float sU[8][25];
    __shared__ uint32_t sU_tf[8][25];
    __shared__ float sV[24][8];
    __shared__ float s_beta[24];
    __shared__ float s_gp[8];
    __shared__ float s_ge[8];
    __shared__ float s_gr[8][8];

    float* head_state = ssm_state + (size_t)h * 64 * 128;
    float st_acc[2][4];
    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int dk0 = wid * 32 + t * 16 + r;
        const int dk1 = dk0 + 8;
        const int dvc0 = 2 * c;
        const int dvc1 = dvc0 + 1;
        st_acc[t][0] = head_state[(size_t)(dv0 + dvc0) * 128 + dk0];
        st_acc[t][1] = head_state[(size_t)(dv0 + dvc1) * 128 + dk0];
        st_acc[t][2] = head_state[(size_t)(dv0 + dvc0) * 128 + dk1];
        st_acc[t][3] = head_state[(size_t)(dv0 + dvc1) * 128 + dk1];
        sS[dvc0][dk0] = f32_to_tf32(st_acc[t][0]);
        sS[dvc1][dk0] = f32_to_tf32(st_acc[t][1]);
        sS[dvc0][dk1] = f32_to_tf32(st_acc[t][2]);
        sS[dvc1][dk1] = f32_to_tf32(st_acc[t][3]);
    }

    const float neg_exp_a = -expf(A_log[h]);
    const float bias_h = dt_bias[h];
    const float q_scale = rsqrtf(128.0f);

    for (int t0 = 0; t0 < T; t0 += 8) {
        const int tc = min(8, T - t0);
        const int mc = tc * 3;

        // 1. Load & L2-normalize K[0..mc-1] -> sKQ[0..23], Q[0..tc-1] -> sKQ[24..31] (pre-rounded to TF32!)
        for (int idx = wid; idx < 32; idx += 4) {
            if (idx < 24) {
                if (idx < mc) {
                    const int tl = idx / 3;
                    const int u = idx - tl * 3;
                    const __nv_bfloat16* row = fused + (size_t)(t0 + tl) * FUSED_STRIDE;
                    const float4 kv = ld_bf16x4(row + K_OFF + (h * 3 + u) * 128 + lane * 4);
                    const float kinv = rsqrtf(wsum32(kv.x * kv.x + kv.y * kv.y + kv.z * kv.z + kv.w * kv.w) + 1e-6f);
                    *reinterpret_cast<uint4*>(&sKQ[idx][lane * 4]) = make_uint4(
                        f32_to_tf32(kv.x * kinv), f32_to_tf32(kv.y * kinv),
                        f32_to_tf32(kv.z * kinv), f32_to_tf32(kv.w * kinv));
                    if (lane < 8) sV[idx][lane] = bf2f_u(row[V_OFF + (h * 3 + u) * 64 + dv0 + lane]);
                    if (lane == 0) s_beta[idx] = sigmoid_f(bf2f_u(row[B_OFF + h * 3 + u]));
                } else {
                    *reinterpret_cast<uint4*>(&sKQ[idx][lane * 4]) = make_uint4(0u, 0u, 0u, 0u);
                }
            } else {
                const int ql = idx - 24;
                if (ql < tc) {
                    const __nv_bfloat16* row = fused + (size_t)(t0 + ql) * FUSED_STRIDE;
                    const float4 qv = ld_bf16x4(row + Q_OFF + h * 128 + lane * 4);
                    const float qinv = rsqrtf(wsum32(qv.x * qv.x + qv.y * qv.y + qv.z * qv.z + qv.w * qv.w) + 1e-6f) * q_scale;
                    *reinterpret_cast<uint4*>(&sKQ[idx][lane * 4]) = make_uint4(
                        f32_to_tf32(qv.x * qinv), f32_to_tf32(qv.y * qinv),
                        f32_to_tf32(qv.z * qinv), f32_to_tf32(qv.w * qinv));
                } else {
                    *reinterpret_cast<uint4*>(&sKQ[idx][lane * 4]) = make_uint4(0u, 0u, 0u, 0u);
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

        // 2. Fused TF32 Tensor Core projection + Gram:
        //    Warp 0: SKQ[0..15] & G[0..15, 0..7]
        //    Warp 1: SKQ[16..31] & G[16..31, 16..23]
        //    Warp 2: G[16..31, 0..7] & G[16..31, 8..15]
        //    Warp 3: G[0..15, 8..15]
        const int m_tile = (wid == 0 || wid == 3) ? 0 : 1;
        const int m0 = m_tile * 16;
        float d0[4] = {0.f, 0.f, 0.f, 0.f};
        float d1[4] = {0.f, 0.f, 0.f, 0.f};
        const int n0_base = (wid == 0 || wid == 1) ? -1 : ((wid == 2) ? 0 : 8);
        const int n1_base = (wid == 0) ? 0 : ((wid == 1) ? 16 : ((wid == 2) ? 8 : -2));

        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 8) {
            uint32_t a[4];
            a[0] = sKQ[m0 + r + 0][k0 + c + 0];
            a[1] = sKQ[m0 + r + 8][k0 + c + 0];
            a[2] = sKQ[m0 + r + 0][k0 + c + 4];
            a[3] = sKQ[m0 + r + 8][k0 + c + 4];

            if (n0_base < 0) {
                const uint32_t b0 = sS[r][k0 + c + 0];
                const uint32_t b1 = sS[r][k0 + c + 4];
                mma_m16n8k8_tf32(d0, a, b0, b1);
            } else {
                const uint32_t b0 = sKQ[n0_base + r][k0 + c + 0];
                const uint32_t b1 = sKQ[n0_base + r][k0 + c + 4];
                mma_m16n8k8_tf32(d0, a, b0, b1);
            }

            if (n1_base >= 0) {
                const uint32_t b0 = sKQ[n1_base + r][k0 + c + 0];
                const uint32_t b1 = sKQ[n1_base + r][k0 + c + 4];
                mma_m16n8k8_tf32(d1, a, b0, b1);
            }
        }

        auto store_gram_tile = [&](int row_base, int col_base, const float (&v)[4]) {
            const int r0 = row_base + r, r1 = r0 + 8;
            const int c0 = col_base + 2 * c, c1 = c0 + 1;
            const int t_r0 = (r0 < 24) ? (r0 / 3) : (r0 - 24);
            const int t_r1 = (r1 < 24) ? (r1 / 3) : (r1 - 24);
            const int t_c0 = c0 / 3, t_c1 = c1 / 3;
            sG[r0][c0] = (t_c0 <= t_r0) ? (v[0] * s_gr[t_r0][t_c0]) : 0.f;
            sG[r0][c1] = (t_c1 <= t_r0) ? (v[1] * s_gr[t_r0][t_c1]) : 0.f;
            sG[r1][c0] = (t_c0 <= t_r1) ? (v[2] * s_gr[t_r1][t_c0]) : 0.f;
            sG[r1][c1] = (t_c1 <= t_r1) ? (v[3] * s_gr[t_r1][t_c1]) : 0.f;
        };

        if (n0_base < 0) {
            sSKQ[m0 + r + 0][2 * c + 0] = d0[0];
            sSKQ[m0 + r + 0][2 * c + 1] = d0[1];
            sSKQ[m0 + r + 8][2 * c + 0] = d0[2];
            sSKQ[m0 + r + 8][2 * c + 1] = d0[3];
        } else {
            store_gram_tile(m0, n0_base, d0);
        }
        if (n1_base >= 0) {
            store_gram_tile(m0, n1_base, d1);
        }
        __syncthreads();

        // 3. Scalar triangular solve (8 dv rows in parallel)
        if (tid < 8) {
            const int rr = tid;
            for (int i = 0; i < mc; ++i) {
                float acc = s_gp[i / 3] * sSKQ[i][rr];
                for (int j = 0; j < i; ++j) acc = fmaf(sG[i][j], sU[rr][j], acc);
                sU[rr][i] = s_beta[i] * (sV[i][rr] - acc);
            }
            for (int q = 0; q < tc; ++q) {
                float o = s_gp[q] * sSKQ[24 + q][rr];
                const int jend = 3 * (q + 1);
                for (int j = 0; j < jend; ++j) o = fmaf(sG[24 + q][j], sU[rr][j], o);
                out[((size_t)(t0 + q) * H + h) * 64 + dv0 + rr] = f2bf_u(o);
            }
            for (int i = 0; i < mc; ++i) sU_tf[rr][i] = f32_to_tf32(sU[rr][i] * s_ge[i / 3]);
            for (int i = mc; i < 24; ++i) sU_tf[rr][i] = 0u;
        }
        __syncthreads();

        // 4. Batched rank-24 TF32 Tensor Core state update directly in MMA registers (6 MMAs/warp)
        const float g_tot = s_gp[tc - 1];
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            st_acc[t][0] *= g_tot; st_acc[t][1] *= g_tot;
            st_acc[t][2] *= g_tot; st_acc[t][3] *= g_tot;
        }
        #pragma unroll
        for (int k0 = 0; k0 < 24; k0 += 8) {
            const uint32_t b0 = sU_tf[r][k0 + c + 0];
            const uint32_t b1 = sU_tf[r][k0 + c + 4];
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                const int dk0 = wid * 32 + t * 16 + r;
                const int dk1 = dk0 + 8;
                uint32_t a[4];
                a[0] = sKQ[k0 + c + 0][dk0];
                a[1] = sKQ[k0 + c + 0][dk1];
                a[2] = sKQ[k0 + c + 4][dk0];
                a[3] = sKQ[k0 + c + 4][dk1];
                mma_m16n8k8_tf32(st_acc[t], a, b0, b1);
            }
        }
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            const int dk0 = wid * 32 + t * 16 + r;
            const int dk1 = dk0 + 8;
            const int dvc0 = 2 * c;
            const int dvc1 = dvc0 + 1;
            sS[dvc0][dk0] = f32_to_tf32(st_acc[t][0]);
            sS[dvc1][dk0] = f32_to_tf32(st_acc[t][1]);
            sS[dvc0][dk1] = f32_to_tf32(st_acc[t][2]);
            sS[dvc1][dk1] = f32_to_tf32(st_acc[t][3]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int t = 0; t < 2; ++t) {
        const int dk0 = wid * 32 + t * 16 + r;
        const int dk1 = dk0 + 8;
        const int dvc0 = 2 * c;
        const int dvc1 = dvc0 + 1;
        head_state[(size_t)(dv0 + dvc0) * 128 + dk0] = st_acc[t][0];
        head_state[(size_t)(dv0 + dvc1) * 128 + dk0] = st_acc[t][1];
        head_state[(size_t)(dv0 + dvc0) * 128 + dk1] = st_acc[t][2];
        head_state[(size_t)(dv0 + dvc1) * 128 + dk1] = st_acc[t][3];
    }
#else
    (void)fused; (void)A_log; (void)dt_bias; (void)ssm_state; (void)out; (void)T; (void)H; (void)decay_lower_bound;
#endif
}
#endif  // !STRATA_USE_HIP

