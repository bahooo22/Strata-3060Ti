// ncx: ncx_dsa_prefill_mqa_helpers.cuh - Mqa16 helpers

#pragma once

#if !defined(STRATA_USE_HIP)
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
using Mqa16 = __nv_bfloat16;
__device__ __forceinline__ Mqa16 mqa_f2(float x) { return __float2bfloat16_rn(x); }
__device__ __forceinline__ float mqa_2f(Mqa16 x) { return __bfloat162float(x); }
__device__ __forceinline__ uint32_t mqa_pack16(float x, float y) {
    return (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(x)) |
           ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(y)) << 16);
}
__device__ __forceinline__ uint32_t mqa_load_q2(const __nv_bfloat16* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}
#else
using Mqa16 = __half;
__device__ __forceinline__ Mqa16 mqa_f2(float x) { return __float2half_rn(fminf(fmaxf(x, -65504.0f), 65504.0f)); }
__device__ __forceinline__ float mqa_2f(Mqa16 x) { return __half2float(x); }
__device__ __forceinline__ uint32_t mqa_pack16(float x, float y) {
    return (uint32_t)__half_as_ushort(mqa_f2(x)) | ((uint32_t)__half_as_ushort(mqa_f2(y)) << 16);
}
__device__ __forceinline__ uint32_t mqa_load_q2(const __nv_bfloat16* p) {
    return mqa_pack16(__bfloat162float(p[0]), __bfloat162float(p[1]));
}
#endif

__device__ __forceinline__ void mqa_mma_bf16(float* x, const uint32_t* a, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+f"(x[0]), "+f"(x[1]), "+f"(x[2]), "+f"(x[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
        : "+f"(x[0]), "+f"(x[1]), "+f"(x[2]), "+f"(x[3])
        : "r"(a[0]), "r"(a[1]), "r"(b0));
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};"
        : "+f"(x[0]), "+f"(x[1]), "+f"(x[2]), "+f"(x[3])
        : "r"(a[2]), "r"(a[3]), "r"(b1));
#else
    (void)x; (void)a; (void)b0; (void)b1;
#endif
}

// High-throughput 64x64 4-warp BF16 mma.sync DSA indexer score kernel (sm_80+).
// 1 CTA (128 threads = 4 warps) computes a 64(Q) x 64(K) tile across all idx_heads (<=8) in registers:
//   - Loads K[64, 128] ONCE into SMEM (2x-4x less K DRAM bandwidth vs 32x32 WMMA).
//   - Accumulates sum_h w_h * relu(q_h . k) purely in registers (zero s_dot/s_tot SMEM round-trips!).
//   - Uses cp.async.cg 16-byte transfers. SMEM = 34.8 KiB -> 2+ CTAs/SM.
__global__ void __launch_bounds__(128, 2) k_dsa_indexer_scores_fast(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ w_idx,
    const __nv_bfloat16* __restrict__ idx_k_cache,
    float* __restrict__ scores,
    int pos_start, int T, int score_stride, int idx_heads, float w_scale) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int KSTR = 136;  // 128 + 8 bf16 padding -> bank-conflict-free uint32 loads
    const int j0 = blockIdx.x * 64;
    const int t0 = blockIdx.y * 64;
    const int tc = min(64, T - t0);
    if (tc <= 0 || j0 > pos_start + t0 + tc - 1) return;
    const int jc = min(64, (pos_start + t0 + tc) - j0);

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int r = lane >> 2;
    const int c = lane & 3;

    __shared__ __align__(16) __nv_bfloat16 sK[64][KSTR];
    __shared__ __align__(16) __nv_bfloat16 sQ[64][KSTR];
    __shared__ float sW[64][8];

    if (tid < 64) {
        for (int h = 0; h < idx_heads; ++h) {
            sW[tid][h] = (tid < tc)
                ? (__bfloat162float(__ldg(w_idx + (size_t)(t0 + tid) * idx_heads + h)) * w_scale)
                : 0.0f;
        }
    }

    // Load K[j0..j0+63, 0..127] ONCE via cp.async (64 * 16 = 1024 16B vectors = 8 per thread)
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int idx = tid + it * 128;
        const int jr = idx >> 4;
        const int kc = (idx & 15) << 3;
        const uint32_t addr = (uint32_t)__cvta_generic_to_shared(&sK[jr][kc]);
        const __nv_bfloat16* src = idx_k_cache + (size_t)(j0 + min(jr, max(jc - 1, 0))) * 128 + kc;
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(addr), "l"(src), "r"(jr < jc ? 16 : 0));
    }
    asm volatile("cp.async.commit_group;");

    float tot[8][4] = {};
    const int m0 = wid * 16;

    for (int h = 0; h < idx_heads; ++h) {
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int idx = tid + it * 128;
            const int qr = idx >> 4;
            const int kc = (idx & 15) << 3;
            const uint32_t addr = (uint32_t)__cvta_generic_to_shared(&sQ[qr][kc]);
            const __nv_bfloat16* src = q_idx + ((size_t)(t0 + min(qr, max(tc - 1, 0))) * idx_heads + h) * 128 + kc;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(addr), "l"(src), "r"(qr < tc ? 16 : 0));
        }
        asm volatile("cp.async.commit_group;");
        asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();

        float dot[8][4] = {};
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
            uint32_t a[4];
            a[0] = *reinterpret_cast<const uint32_t*>(&sQ[m0 + r + 0][k0 + 2 * c]);
            a[1] = *reinterpret_cast<const uint32_t*>(&sQ[m0 + r + 8][k0 + 2 * c]);
            a[2] = *reinterpret_cast<const uint32_t*>(&sQ[m0 + r + 0][k0 + 2 * c + 8]);
            a[3] = *reinterpret_cast<const uint32_t*>(&sQ[m0 + r + 8][k0 + 2 * c + 8]);
            #pragma unroll
            for (int n = 0; n < 8; ++n) {
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&sK[n * 8 + r][k0 + 2 * c]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&sK[n * 8 + r][k0 + 2 * c + 8]);
                mqa_mma_bf16(dot[n], a, b0, b1);
            }
        }
        const float w0 = sW[m0 + r + 0][h];
        const float w1 = sW[m0 + r + 8][h];
        #pragma unroll
        for (int n = 0; n < 8; ++n) {
            tot[n][0] = fmaf(w0, fmaxf(0.0f, dot[n][0]), tot[n][0]);
            tot[n][1] = fmaf(w0, fmaxf(0.0f, dot[n][1]), tot[n][1]);
            tot[n][2] = fmaf(w1, fmaxf(0.0f, dot[n][2]), tot[n][2]);
            tot[n][3] = fmaf(w1, fmaxf(0.0f, dot[n][3]), tot[n][3]);
        }
        if (h + 1 < idx_heads) __syncthreads();
    }

    const int qr0 = m0 + r;
    const int qr1 = qr0 + 8;
    const int lim0 = pos_start + t0 + qr0;
    const int lim1 = pos_start + t0 + qr1;
    #pragma unroll
    for (int n = 0; n < 8; ++n) {
        const int col0 = j0 + n * 8 + 2 * c;
        const int col1 = col0 + 1;
        if (qr0 < tc) {
            if (col0 <= lim0) scores[(size_t)(t0 + qr0) * score_stride + col0] = tot[n][0];
            if (col1 <= lim0) scores[(size_t)(t0 + qr0) * score_stride + col1] = tot[n][1];
        }
        if (qr1 < tc) {
            if (col0 <= lim1) scores[(size_t)(t0 + qr1) * score_stride + col0] = tot[n][2];
            if (col1 <= lim1) scores[(size_t)(t0 + qr1) * score_stride + col1] = tot[n][3];
        }
    }
#else
    (void)q_idx; (void)w_idx; (void)idx_k_cache; (void)scores;
    (void)pos_start; (void)T; (void)score_stride; (void)idx_heads; (void)w_scale;
#endif
}

__device__ __forceinline__ uint32_t mqa_pack_bf16(float x, float y) {
    return (uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(x)) |
           ((uint32_t)__bfloat16_as_ushort(__float2bfloat16_rn(y)) << 16);
}

// Whole-Row 4-Warp D-Split TC MQA Prefill (WHOLE_ROW=true, zero split-KV merge launch, sm_75+ with BF16/Q8_0/Q4_0 KV).
// KvFmt: 0 = BF16, 1 = Q8_0 (272 B/tok), 2 = Q4_0 (144 B/tok).
// 1 CTA (128 threads = 4 warps) per token (all 16 Q heads); 21 KiB SMEM -> 3 CTAs/SM on sm_75 (64 KiB carveout), 4 CTAs/SM on sm_80+.
template <bool Sparse, int KvFmt>
__global__ void __launch_bounds__(128, 4) k_mqa_prefill_tc_w4(
    const __nv_bfloat16* __restrict__ q,
    const void* __restrict__ k,
    const void* __restrict__ v,
    const int32_t* __restrict__ idx,
    int top, __nv_bfloat16* __restrict__ o,
    int pos, int H, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    constexpr int STRIDE = 264;
    __shared__ __align__(16) Mqa16 sm_k[16][STRIDE];
    __shared__ __align__(16) Mqa16 sm_v[16][STRIDE];
    __shared__ float sm_qk[4][16][16];

    const int tok = blockIdx.x;
    if (tok >= T) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int r = lane >> 2;
    const int c = lane & 3;
    const int d_base = wid * 64;
    const int q_base = tok * H;
    const int kv_len = Sparse ? top : (pos + tok + 1);
    const int32_t* sp_row = Sparse ? (idx + (size_t)tok * top) : nullptr;

    uint32_t qreg[4][4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int d0 = d_base + ks * 16;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            qreg[ks][j] = mqa_load_q2(
                q + (size_t)(q_base + r + (j & 1) * 8) * 256 + d0 + 2 * c + (j >> 1) * 8);
        }
    }

    auto stage_kv = [&](int offset, Mqa16 (&dst)[16][STRIDE], const void* src_raw) {
        if constexpr (KvFmt == 0) {
            const __nv_bfloat16* src_base = reinterpret_cast<const __nv_bfloat16*>(src_raw);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int j = tid + it * 128;
                const int row = j >> 5;
                const int col8 = (j & 31) * 8;
                const int i = offset + row;
                const int p = (i < kv_len) ? (Sparse ? sp_row[i] : i) : -1;
                const uint32_t addr = (uint32_t)__cvta_generic_to_shared(&dst[row][col8]);
                const __nv_bfloat16* src = src_base + (size_t)max(p, 0) * 256 + col8;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(addr), "l"(src), "r"(p < 0 ? 0 : 16));
            }
            asm volatile("cp.async.commit_group;");
#else
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int j = tid + it * 128;
                const int row = j >> 5;
                const int col8 = (j & 31) * 8;
                const int i = offset + row;
                const int p = (i < kv_len) ? (Sparse ? sp_row[i] : i) : -1;
                if (p >= 0) {
                    const uint4 raw = *reinterpret_cast<const uint4*>(src_base + (size_t)p * 256 + col8);
                    const __nv_bfloat16* bp = reinterpret_cast<const __nv_bfloat16*>(&raw);
                    Mqa16 tmp[8];
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) tmp[e] = mqa_f2(__bfloat162float(bp[e]));
                    *reinterpret_cast<uint4*>(&dst[row][col8]) = *reinterpret_cast<const uint4*>(tmp);
                } else {
                    *reinterpret_cast<uint4*>(&dst[row][col8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
#endif
        } else if constexpr (KvFmt == 1) {
            // Q8_0: 16 rows x 8 blocks of 32 elems = 128 blocks -> 1 block per thread
            const int row = tid >> 3;
            const int blk = tid & 7;
            const int i = offset + row;
            const int p = (i < kv_len) ? (Sparse ? sp_row[i] : i) : -1;
            Mqa16* out_row = &dst[row][blk * 32];
            if (p >= 0) {
                const uint8_t* bp = reinterpret_cast<const uint8_t*>(src_raw) + (size_t)p * 272u + (size_t)blk * 34u;
                const float sc = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(bp)));
                const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    Mqa16 tmp[8];
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) tmp[e] = mqa_f2(sc * (float)qs[g * 8 + e]);
                    *reinterpret_cast<uint4*>(out_row + g * 8) = *reinterpret_cast<const uint4*>(tmp);
                }
            } else {
                #pragma unroll
                for (int g = 0; g < 4; ++g) *reinterpret_cast<uint4*>(out_row + g * 8) = make_uint4(0u, 0u, 0u, 0u);
            }
        } else {
            // Q4_0: 16 rows x 8 blocks of 32 elems = 128 blocks -> 1 block per thread
            const int row = tid >> 3;
            const int blk = tid & 7;
            const int i = offset + row;
            const int p = (i < kv_len) ? (Sparse ? sp_row[i] : i) : -1;
            Mqa16* out_row = &dst[row][blk * 32];
            if (p >= 0) {
                const uint8_t* bp = reinterpret_cast<const uint8_t*>(src_raw) + (size_t)p * 144u + (size_t)blk * 18u;
                const float sc = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(bp)));
                const uint8_t* qs = bp + 2;
                Mqa16 lo_arr[16], hi_arr[16];
                #pragma unroll
                for (int e = 0; e < 16; ++e) {
                    const uint8_t b = qs[e];
                    lo_arr[e] = mqa_f2(sc * (float)((int)(b & 0xFu) - 8));
                    hi_arr[e] = mqa_f2(sc * (float)((int)(b >> 4) - 8));
                }
                *reinterpret_cast<uint4*>(out_row + 0)  = *reinterpret_cast<const uint4*>(lo_arr + 0);
                *reinterpret_cast<uint4*>(out_row + 8)  = *reinterpret_cast<const uint4*>(lo_arr + 8);
                *reinterpret_cast<uint4*>(out_row + 16) = *reinterpret_cast<const uint4*>(hi_arr + 0);
                *reinterpret_cast<uint4*>(out_row + 24) = *reinterpret_cast<const uint4*>(hi_arr + 8);
            } else {
                #pragma unroll
                for (int g = 0; g < 4; ++g) *reinterpret_cast<uint4*>(out_row + g * 8) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    float acc[8][4] = {};
    float m[2] = {-3.402823466e+38f, -3.402823466e+38f};
    float s[2] = {0.0f, 0.0f};

    stage_kv(0, sm_k, k);
    for (int tile = 0; tile < kv_len; tile += 16) {
        stage_kv(tile, sm_v, v);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        if constexpr (KvFmt == 0) asm volatile("cp.async.wait_group 1;" ::: "memory");
#endif
        __syncthreads();

        float zp[2][4] = {};
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int d0 = d_base + ks * 16;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t* kp = reinterpret_cast<const uint32_t*>(&sm_k[r + j * 8][d0 + 2 * c]);
                mqa_mma_bf16(zp[j], qreg[ks], kp[0], kp[4]);
            }
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            sm_qk[wid][r + 0][j * 8 + 2 * c + 0] = zp[j][0];
            sm_qk[wid][r + 0][j * 8 + 2 * c + 1] = zp[j][1];
            sm_qk[wid][r + 8][j * 8 + 2 * c + 0] = zp[j][2];
            sm_qk[wid][r + 8][j * 8 + 2 * c + 1] = zp[j][3];
        }
        __syncthreads();

        uint32_t hi[4], lo[4];
        float scale[2];
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int qh = r + u * 8;
            float zv[4];
            float mx = m[u];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = (j >> 1) * 8 + 2 * c + (j & 1);
                const int p = tile + col;
                const bool ok = Sparse ? (p < top && sp_row[p] >= 0) : (p < kv_len);
                float val = sm_qk[0][qh][col] + sm_qk[1][qh][col] + sm_qk[2][qh][col] + sm_qk[3][qh][col];
                val = ok ? (val * 0.0625f) : -3.402823466e+38f;
                zv[j] = val;
                mx = fmaxf(mx, val);
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
            scale[u] = (m[u] <= -3.0e38f) ? 0.0f : __expf(m[u] - mx);
            m[u] = mx;
            float den = 0.0f;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                float x = (zv[j * 2] <= -3.0e38f) ? 0.0f : __expf(zv[j * 2] - mx);
                float y = (zv[j * 2 + 1] <= -3.0e38f) ? 0.0f : __expf(zv[j * 2 + 1] - mx);
                den += x + y;
                hi[j * 2 + u] = mqa_pack16(x, y);
                lo[j * 2 + u] = mqa_pack16(
                    x - mqa_2f(mqa_f2(x)),
                    y - mqa_2f(mqa_f2(y)));
            }
            den += __shfl_xor_sync(0xFFFFFFFFu, den, 1);
            den += __shfl_xor_sync(0xFFFFFFFFu, den, 2);
            s[u] = fmaf(s[u], scale[u], den);
        }

        if (tile + 16 < kv_len) {
            stage_kv(tile + 16, sm_k, k);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            if constexpr (KvFmt == 0) asm volatile("cp.async.wait_group 1;" ::: "memory");
#endif
        } else {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            if constexpr (KvFmt == 0) asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
        }
        __syncthreads();

        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint32_t v0, v1;
            const uint32_t addr = (uint32_t)__cvta_generic_to_shared(&sm_v[lane & 15][d_base + j * 8]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                         : "=r"(v0), "=r"(v1)
                         : "r"(addr));
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[j][i] *= scale[i >> 1];
            mqa_mma_bf16(acc[j], hi, v0, v1);
            mqa_mma_bf16(acc[j], lo, v0, v1);
        }
        __syncthreads();
    }
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    if constexpr (KvFmt == 0) asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif

    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int th = q_base + r + (i >> 1) * 8;
            const size_t d = (size_t)th * 256 + d_base + j * 8 + c * 2 + (i & 1);
            const float y = (s[i >> 1] > 0.0f) ? (acc[j][i] / s[i >> 1]) : 0.0f;
            o[d] = __float2bfloat16_rn(y);
        }
    }
#else
    (void)q; (void)k; (void)v; (void)idx; (void)top; (void)o; (void)pos; (void)H; (void)T;
#endif
}
#else  // STRATA_USE_HIP

// Wave32 BF16 WMMA helpers for RDNA3/3.5 (gfx11*) and RDNA4 (gfx12*).
typedef __bf16 dsa_b16 __attribute__((ext_vector_type(16)));
typedef __bf16 dsa_b8  __attribute__((ext_vector_type(8)));
typedef float  dsa_f8  __attribute__((ext_vector_type(8)));

#if defined(__GFX12__)
#define NCX_DSA_HAS_WMMA 12
__device__ __forceinline__ dsa_b8 dsa_load_b8(const uint16_t* p) {
    const uint4 v = *reinterpret_cast<const uint4*>(p);
    dsa_b8 r;
    __builtin_memcpy(&r, &v, 16);
    return r;
}
__device__ __forceinline__ dsa_f8 dsa_wmma_bf16(dsa_b8 a, dsa_b8 b, dsa_f8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32_gfx12(a, b, c);
}
__device__ __forceinline__ int dsa_wmma_row(int hi, int i) { return hi * 8 + i; }
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
      defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1152__)
#define NCX_DSA_HAS_WMMA 11
__device__ __forceinline__ dsa_b16 dsa_load_b16(const uint16_t* p) {
    const uint4 a = *reinterpret_cast<const uint4*>(p);
    const uint4 b = *reinterpret_cast<const uint4*>(p + 8);
    const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    return __builtin_bit_cast(dsa_b16, w);
}
__device__ __forceinline__ dsa_f8 dsa_wmma_bf16(dsa_b16 a, dsa_b16 b, dsa_f8 c) {
    return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}
__device__ __forceinline__ int dsa_wmma_row(int hi, int i) { return 2 * i + hi; }
#else
#define NCX_DSA_HAS_WMMA 0
#endif

inline int dsa_hip_arch_gen() {
    int dev = 0;
    if (hipGetDevice(&dev) != hipSuccess) return 0;
    const int idx = dev & 15;
    static int gens[16] = {};
    if (gens[idx] != 0) return gens[idx] > 0 ? gens[idx] : 0;
    hipDeviceProp_t prop{};
    int gval = -1;
    if (hipGetDeviceProperties(&prop, dev) == hipSuccess && prop.gcnArchName) {
        const char* g = prop.gcnArchName;
        if (g[0] == 'g' && g[1] == 'f' && g[2] == 'x') {
            if (g[3] == '1' && g[4] == '2') gval = 12;
            else if (g[3] == '1' && g[4] == '1') gval = 11;
            else if (g[3] == '1' && g[4] == '0') gval = 10;
        }
    }
    gens[idx] = gval;
    return gval > 0 ? gval : 0;
}

// High-throughput 32(Q) x 64(K) 4-warp Wave32 BF16 WMMA DSA indexer score kernel (gfx11 & gfx12).
// - 2 Q-warps x 2 K-warps (128 threads/CTA): 100% warp utilization even at dyn_tile == 32!
// - Loads K[64, 128] ONCE into LDS and reuses across all idx_heads (4x) and 32 Q rows.
// - Grid ordering: blockIdx.x = Q-tile, blockIdx.y = K-tile so concurrent CUs share the same K-tile in L2/MALL!
// - LDS = 27.1 KiB -> 2 CTAs/CU; ~48 VGPRs/thread -> 0 spills.
__global__ void __launch_bounds__(128, 2) k_dsa_indexer_scores_hip_wmma(
    const __nv_bfloat16* __restrict__ q_idx,
    const __nv_bfloat16* __restrict__ w_idx,
    const __nv_bfloat16* __restrict__ idx_k_cache,
    float* __restrict__ scores,
    int pos_start, int T, int score_stride, int idx_heads, float w_scale) {
#if NCX_DSA_HAS_WMMA != 0
    constexpr int KSTR = 136;
    const int t0 = static_cast<int>(blockIdx.x) * 32;
    const int j0 = static_cast<int>(blockIdx.y) * 64;
    const int tc = min(32, T - t0);
    if (tc <= 0 || j0 > pos_start + t0 + tc - 1) return;
    const int jc = min(64, (pos_start + t0 + tc) - j0);

    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int wq = wid >> 1;   // 0..1 (16 Q rows each)
    const int wk = wid & 1;    // 0..1 (32 K cols each = 2 x 16)
    const int q_m0 = wq * 16;
    const int k_n0 = wk * 32;

    __shared__ __align__(16) uint16_t sK[64][KSTR];
    __shared__ __align__(16) uint16_t sQ[32][KSTR];
    __shared__ float sW[32][8];

    if (tid < 32) {
        for (int h = 0; h < idx_heads; ++h) {
            sW[tid][h] = (tid < tc)
                ? (__bfloat162float(w_idx[(size_t)(t0 + tid) * idx_heads + h]) * w_scale)
                : 0.0f;
        }
    }

    // Load K[j0..j0+63, 0..127] ONCE into LDS (64 * 16 = 1024 uint4 = 8 per thread)
    #pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int idx = tid + it * 128;
        const int jr = idx >> 4;
        const int kc = (idx & 15) << 3;
        const uint4 v = (jr < jc)
            ? *reinterpret_cast<const uint4*>(idx_k_cache + (size_t)(j0 + jr) * 128 + kc)
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&sK[jr][kc]) = v;
    }

    dsa_f8 tot0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    dsa_f8 tot1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int h = 0; h < idx_heads; ++h) {
        // Load Q_h[t0..t0+31, 0..127] (32 * 16 = 512 uint4 = 4 per thread)
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * 128;
            const int qr = idx >> 4;
            const int kc = (idx & 15) << 3;
            const uint4 v = (qr < tc)
                ? *reinterpret_cast<const uint4*>(q_idx + ((size_t)(t0 + qr) * idx_heads + h) * 128 + kc)
                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sQ[qr][kc]) = v;
        }
        __syncthreads();

        dsa_f8 d0 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        dsa_f8 d1 = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int k0 = 0; k0 < 128; k0 += 16) {
#if NCX_DSA_HAS_WMMA == 12
            const int kh = k0 + hi * 8;
            const dsa_b8 aq = dsa_load_b8(&sQ[q_m0 + l16][kh]);
            const dsa_b8 bk0 = dsa_load_b8(&sK[k_n0 + l16][kh]);
            const dsa_b8 bk1 = dsa_load_b8(&sK[k_n0 + 16 + l16][kh]);
            d0 = dsa_wmma_bf16(aq, bk0, d0);
            d1 = dsa_wmma_bf16(aq, bk1, d1);
#else
            const dsa_b16 aq = dsa_load_b16(&sQ[q_m0 + l16][k0]);
            const dsa_b16 bk0 = dsa_load_b16(&sK[k_n0 + l16][k0]);
            const dsa_b16 bk1 = dsa_load_b16(&sK[k_n0 + 16 + l16][k0]);
            d0 = dsa_wmma_bf16(aq, bk0, d0);
            d1 = dsa_wmma_bf16(aq, bk1, d1);
#endif
        }

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float wh = sW[q_m0 + dsa_wmma_row(hi, i)][h];
            tot0[i] = fmaf(wh, fmaxf(0.0f, d0[i]), tot0[i]);
            tot1[i] = fmaf(wh, fmaxf(0.0f, d1[i]), tot1[i]);
        }
        if (h + 1 < idx_heads) __syncthreads();
    }

    const int col0 = j0 + k_n0 + l16;
    const int col1 = col0 + 16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int qr = q_m0 + dsa_wmma_row(hi, i);
        if (qr < tc) {
            const int lim = pos_start + t0 + qr;
            float* srow = scores + (size_t)(t0 + qr) * score_stride;
            if (col0 <= lim) srow[col0] = tot0[i];
            if (col1 <= lim) srow[col1] = tot1[i];
        }
    }
#else
    (void)q_idx; (void)w_idx; (void)idx_k_cache; (void)scores;
    (void)pos_start; (void)T; (void)score_stride; (void)idx_heads; (void)w_scale;
#endif
}

// Whole-Row 4-Warp D-Split Wave32 BF16 WMMA MQA Prefill (gfx11 & gfx12, hi+lo softmax precision).
// 1 CTA (128 threads = 4 warps) per token (all 16 Q heads, D = 256 -> 64 dims/warp = 4 WMMA tiles).
// LDS ~ 21.7 KiB -> 3 CTAs/CU (= 12 waves/CU). Zero split-KV merge launch.
template <bool Sparse>
__global__ void __launch_bounds__(128, 3) k_mqa_prefill_hip_wmma(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v,
    const int32_t* __restrict__ idx,
    int top, __nv_bfloat16* __restrict__ o,
    int pos, int H, int T) {
#if NCX_DSA_HAS_WMMA != 0
    constexpr int STRIDE = 264;
    __shared__ __align__(16) uint16_t sm_k[16][STRIDE];
    __shared__ __align__(16) uint16_t sm_v[16][STRIDE];
    __shared__ float sm_qk[4][16][17];
#if NCX_DSA_HAS_WMMA == 11
    __shared__ __align__(16) uint16_t sm_p_hi[16][16];
    __shared__ __align__(16) uint16_t sm_p_lo[16][16];
#endif
    __shared__ float sm_m[16];
    __shared__ float sm_s[16];
    __shared__ float sm_sc[16];

    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= T) return;
    const int tid = threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;
    const int d_base = wid * 64;
    const int q_base = tok * H;
    const int kv_len = Sparse ? top : (pos + tok + 1);
    const int32_t* sp_row = Sparse ? (idx + (size_t)tok * top) : nullptr;

    if (tid < 16) {
        sm_m[tid] = -3.402823466e+38f;
        sm_s[tid] = 0.0f;
    }

    const uint16_t* q_ptr = reinterpret_cast<const uint16_t*>(q + (size_t)(q_base + l16) * 256 + d_base);
#if NCX_DSA_HAS_WMMA == 12
    dsa_b8 qreg[4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) qreg[ks] = dsa_load_b8(q_ptr + ks * 16 + hi * 8);
#else
    dsa_b16 qreg[4];
    #pragma unroll
    for (int ks = 0; ks < 4; ++ks) qreg[ks] = dsa_load_b16(q_ptr + ks * 16);
#endif

    dsa_f8 acc[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = dsa_f8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int tile = 0; tile < kv_len; tile += 16) {
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int j = tid + it * 128;
            const int row = j >> 5;
            const int col8 = (j & 31) * 8;
            const int i = tile + row;
            const int p = (i < kv_len) ? (Sparse ? sp_row[i] : i) : -1;
            *reinterpret_cast<uint4*>(&sm_k[row][col8]) =
                (p >= 0) ? *reinterpret_cast<const uint4*>(k + (size_t)p * 256 + col8) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&sm_v[row][col8]) =
                (p >= 0) ? *reinterpret_cast<const uint4*>(v + (size_t)p * 256 + col8) : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        // QK^T via wmma(A = K[16 kv, 64 d], B = Q[16 head, 64 d]) -> zp[i] = dot(kv = wmma_row(hi, i), head = l16)
        dsa_f8 zp = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
#if NCX_DSA_HAS_WMMA == 12
            const dsa_b8 kf = dsa_load_b8(&sm_k[l16][d_base + ks * 16 + hi * 8]);
            zp = dsa_wmma_bf16(kf, qreg[ks], zp);
#else
            const dsa_b16 kf = dsa_load_b16(&sm_k[l16][d_base + ks * 16]);
            zp = dsa_wmma_bf16(kf, qreg[ks], zp);
#endif
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sm_qk[wid][l16][dsa_wmma_row(hi, i)] = zp[i];
        }
        __syncthreads();

        // Online softmax per head h = l16 (1 single xor-16 shuffle combines hi=0 and hi=1!)
        float zv[8];
        float mx = -3.402823466e+38f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int kv = dsa_wmma_row(hi, i);
            const int p = tile + kv;
            const bool ok = Sparse ? (p < top && sp_row[p] >= 0) : (p < kv_len);
            const float val = sm_qk[0][l16][kv] + sm_qk[1][l16][kv] + sm_qk[2][l16][kv] + sm_qk[3][l16][kv];
            zv[i] = ok ? (val * 0.0625f) : -3.402823466e+38f;
            mx = fmaxf(mx, zv[i]);
        }
        mx = fmaxf(mx, __shfl_xor(mx, 16, 32));
        const float prev_m = sm_m[l16];
        const float new_m = fmaxf(prev_m, mx);
        const float sc = (prev_m <= -3.0e38f) ? 0.0f : __expf(prev_m - new_m);
        float ex[8];
        float den = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            ex[i] = (zv[i] <= -3.0e38f) ? 0.0f : __expf(zv[i] - new_m);
            den += ex[i];
        }
        den += __shfl_xor(den, 16, 32);
        if (wid == 0 && hi == 0) {
            sm_m[l16] = new_m;
            sm_s[l16] = fmaf(sm_s[l16], sc, den);
            sm_sc[l16] = sc;
        }

#if NCX_DSA_HAS_WMMA == 12
        // On gfx12, lane (hi, l16) ALREADY holds ex[0..7] = P[head = l16, kv = 8*hi + (0..7)] -> exact A fragment!
        uint16_t phi_u[8], plo_u[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const __nv_bfloat16 b_hi = __float2bfloat16_rn(ex[i]);
            const __nv_bfloat16 b_lo = __float2bfloat16_rn(ex[i] - __bfloat162float(b_hi));
            phi_u[i] = __bfloat16_as_ushort(b_hi);
            plo_u[i] = __bfloat16_as_ushort(b_lo);
        }
        dsa_b8 p_hi, p_lo;
        __builtin_memcpy(&p_hi, phi_u, 16);
        __builtin_memcpy(&p_lo, plo_u, 16);
#else
        if (wid == 0) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int kv = 2 * i + hi;
                const __nv_bfloat16 b_hi = __float2bfloat16_rn(ex[i]);
                const __nv_bfloat16 b_lo = __float2bfloat16_rn(ex[i] - __bfloat162float(b_hi));
                sm_p_hi[l16][kv] = __bfloat16_as_ushort(b_hi);
                sm_p_lo[l16][kv] = __bfloat16_as_ushort(b_lo);
            }
        }
#endif
        __syncthreads();

        float sc_r[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) sc_r[i] = sm_sc[dsa_wmma_row(hi, i)];

#if NCX_DSA_HAS_WMMA == 11
        const dsa_b16 p_hi = dsa_load_b16(&sm_p_hi[l16][0]);
        const dsa_b16 p_lo = dsa_load_b16(&sm_p_lo[l16][0]);
#endif
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int d_col = d_base + j * 16 + l16;
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[j][i] *= sc_r[i];
#if NCX_DSA_HAS_WMMA == 12
            uint16_t vu[8];
            #pragma unroll
            for (int k_i = 0; k_i < 8; ++k_i) vu[k_i] = sm_v[hi * 8 + k_i][d_col];
            dsa_b8 vf;
            __builtin_memcpy(&vf, vu, 16);
            acc[j] = dsa_wmma_bf16(p_hi, vf, acc[j]);
            acc[j] = dsa_wmma_bf16(p_lo, vf, acc[j]);
#else
            uint16_t vu[16];
            #pragma unroll
            for (int k_i = 0; k_i < 16; ++k_i) vu[k_i] = sm_v[k_i][d_col];
            dsa_b16 vf;
            __builtin_memcpy(&vf, vu, 32);
            acc[j] = dsa_wmma_bf16(p_hi, vf, acc[j]);
            acc[j] = dsa_wmma_bf16(p_lo, vf, acc[j]);
#endif
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int h = dsa_wmma_row(hi, i);
        const float inv_s = (sm_s[h] > 0.0f) ? (1.0f / sm_s[h]) : 0.0f;
        __nv_bfloat16* orow = o + (size_t)(q_base + h) * 256 + d_base + l16;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            orow[j * 16] = __float2bfloat16_rn(acc[j][i] * inv_s);
        }
    }
#else
    (void)q; (void)k; (void)v; (void)idx; (void)top; (void)o; (void)pos; (void)H; (void)T;
#endif
}
#endif  // !STRATA_USE_HIP

