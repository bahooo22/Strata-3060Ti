// dflash2: verify_kernels_maxt8
// dflash2 verify: the STRATA_VERIFY_MAX_T >= 8 CUDA kernels (own !__HIPCC__ guard) - PDL_RESTRICT, split8, out_norm_pdl, the cp_async helpers, w64_pipe and out_norm_pdl_128.

#pragma once

#if !defined(__HIPCC__) && STRATA_VERIFY_MAX_T >= 8
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
#define STRATA_GDN_PDL_RESTRICT
#else
#define STRATA_GDN_PDL_RESTRICT __restrict__
#endif

// Blackwell sm_120 1-warp BV=8 GDN recurrence (sglang#55370): GS_COLS = 8, RG = 4 -> 32 threads (1 warp/CTA),
// grid (h_v, S/8) = 512 CTAs across 170 SMs (vs 32 or 128), 0 __syncthreads() in the token loop, 1024 B SMEM,
// exact sequential (r0 + r1 + r2 + r3) shuffle reduction -> 0-ULP bitwise equal to gdn_step_split_kernel.
constexpr int GS_COLS8 = 8;
template<bool OUT, bool RO_STATE>
__global__ void __launch_bounds__(32) gdn_step_split8_kernel(float* state_, const float* hbuf_, int C,
                                                             const float* gate_, const float* beta_, float* y_,
                                                             int h_k, int h_v, int T, const int32_t* n_keep_,
                                                             int t_out_begin) {
    __shared__ __align__(16) float sk[S], sq[S];
    const int head = blockIdx.x;
    const int c0 = blockIdx.y * GS_COLS8;
    const int lane = threadIdx.x;        // 0..31 (single warp)
    const int lc = lane & 7;             // 0..7: local column
    const int rg = lane >> 3;            // 0..3: row group
    const int col = c0 + lc;
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    const int qk = S * h_k;
    const int value_dim = S * h_v;
    const size_t row_stride = (size_t) h_v * S;

    float s[RPG];
    if constexpr (RO_STATE) {
        // Verify windows never mutate `state`: prefetch the 2 MB state tensor before pdl_wait() to hide DRAM latency behind conv/SiLU.
        const float* base_ro = state_ + ((size_t) (rg * RPG) * h_v + head) * S + col;
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[r] = base_ro[r * row_stride];
    }

    pdl_wait();
    float* STRATA_GDN_PDL_RESTRICT state = state_;
    const float* STRATA_GDN_PDL_RESTRICT hbuf = hbuf_;
    const float* STRATA_GDN_PDL_RESTRICT gate = gate_;
    const float* STRATA_GDN_PDL_RESTRICT beta = beta_;
    float* STRATA_GDN_PDL_RESTRICT y = y_;
    const int32_t* STRATA_GDN_PDL_RESTRICT n_keep = n_keep_;

    const int n = RO_STATE ? T : (n_keep ? *n_keep : T);
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    if constexpr (!RO_STATE) {
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    }

    const float inv_sqrt_s = rsqrtf((float) S);
    for (int t = 0; t < n; ++t) {
        const float* ht = hbuf + (size_t) t * C;
        *reinterpret_cast<float4*>(&sk[lane * 4]) = *reinterpret_cast<const float4*>(ht + qk + qh * S + lane * 4);
        *reinterpret_cast<float4*>(&sq[lane * 4]) = *reinterpret_cast<const float4*>(ht + qh * S + lane * 4);
        __syncwarp();

        const float g = __expf(gate[(size_t) t * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) kv = fmaf(s[r], sk[rg * RPG + r], kv);
        const float k0 = __shfl_sync(0xffffffffu, kv, lc + 0);
        const float k1 = __shfl_sync(0xffffffffu, kv, lc + 8);
        const float k2 = __shfl_sync(0xffffffffu, kv, lc + 16);
        const float k3 = __shfl_sync(0xffffffffu, kv, lc + 24);
        const float kv_col = k0 + k1 + k2 + k3;

        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) t * h_v + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < RPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * RPG + r] * delta);
            o = fmaf(s[r], sq[rg * RPG + r], o);
        }
        if constexpr (OUT) {
            const float o0 = __shfl_sync(0xffffffffu, o, lc + 0);
            const float o1 = __shfl_sync(0xffffffffu, o, lc + 8);
            const float o2 = __shfl_sync(0xffffffffu, o, lc + 16);
            const float o3 = __shfl_sync(0xffffffffu, o, lc + 24);
            if (rg == 0 && t >= t_out_begin)
                y[(size_t) t * value_dim + head * S + col] = (o0 + o1 + o2 + o3) * inv_sqrt_s;
        }
    }
    if constexpr (!RO_STATE) {
        if (n_keep != nullptr && n > 0) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__)
            asm volatile("" : "+l"(base));
#endif
#pragma unroll
            for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
        }
    }
    pdl_trigger();
}

// PDL-aware output norm matching gdn_out_norm_kernel bit-for-bit (plain pointer signature for check_pdl_restrict).
template<bool Q>
__global__ void __launch_bounds__(S * RG) gdn_out_norm_pdl_kernel(const float* z_, const float* gamma_, float eps,
                                                                  float* y_, int h_v, int T, const int32_t* n_keep_,
                                                                  int t_out_begin, GdnQ81* xq_) {
    __shared__ float wsum[S * RG / 32];
    const int head = blockIdx.x, t = blockIdx.y + t_out_begin, col = threadIdx.x, rg = threadIdx.y;
    const int tid = rg * S + col;
    const float gval = gamma_[col];
    pdl_wait();
    const float* STRATA_GDN_PDL_RESTRICT z = z_;
    float* STRATA_GDN_PDL_RESTRICT y = y_;
    const int32_t* STRATA_GDN_PDL_RESTRICT n_keep = n_keep_;
    GdnQ81* STRATA_GDN_PDL_RESTRICT xq = xq_;
    const int n = n_keep ? *n_keep : T;
    if (t >= n) { pdl_trigger(); return; }
    const int value_dim = S * h_v;
    float oc = 0.0f, sq_part = 0.0f;
    if (rg == 0) {
        oc = y[(size_t) t * value_dim + head * S + col];
        sq_part = oc * oc;
    }
    for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
    if ((tid & 31) == 0) wsum[tid >> 5] = sq_part;
    __syncthreads();
    pdl_trigger();
    if (rg == 0) {
        const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
        const float scale = rsqrtf(ss / (float) S + eps);
        const float zz = z[(size_t) t * value_dim + head * S + col];
        if constexpr (Q) {
            const float yv = oc * scale * gval * (1.0f / (1.0f + __expf(-zz)));
            y[(size_t) t * value_dim + head * S + col] = yv;
            gdn_q8_1_store(xq, (size_t) (t - t_out_begin) * value_dim + head * S + col, yv);
        } else {
            y[(size_t) t * value_dim + head * S + col] = oc * scale * gval * (1.0f / (1.0f + __expf(-zz)));
        }
    }
}

__device__ __forceinline__ void gdn_cp_async_16b(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_src) : "memory");
#else
    *reinterpret_cast<float4*>(smem_dst) = *reinterpret_cast<const float4*>(gmem_src);
#endif
}
__device__ __forceinline__ void gdn_cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
template<int N>
__device__ __forceinline__ void gdn_cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

// Wide-64 0-ULP bit-exact pipelined GDN recurrence (WARPS in {1, 2, 4}, CH=4 tokens/stage).
// Each warp independently handles 8 columns x 4 row-groups (exact r0+r1+r2+r3 intra-warp shuffle -> 0-ULP memcmp==0
// vs fused_gdn_step_norm and gdn_step_split_kernel, zero SMEM red[][] barriers). Double-buffered 16B cp.async.cg
// stages CH=4 tokens of sk/sq into 8 KiB SMEM (WARPS=1: 512 CTAs, 0 __syncthreads() ever; WARPS=2: 256 CTAs,
// 2x fewer L2 k/q loads; WARPS=4: 128 CTAs, 4x fewer L2 k/q loads), with pre-pdl_wait() state prefetch on verify
// windows (RO_STATE=true) and pdl_trigger() waking 128-thread gdn_out_norm_pdl_128_kernel.
template<int WARPS, int CH, bool OUT, bool RO_STATE>
__global__ void __launch_bounds__(WARPS * 32, WARPS == 1 ? 8 : (WARPS == 2 ? 4 : 4)) gdn_step_w64_pipe_kernel(
    float* state_, const float* hbuf_, int C, const float* gate_, const float* beta_, float* y_,
    int h_k, int h_v, int T, const int32_t* n_keep_, int t_out_begin) {
    static_assert(WARPS == 1 || WARPS == 2 || WARPS == 4, "WARPS must divide S/8=16");
    static_assert(CH == 4, "CH=4 matches 8 KiB SMEM double-buffered tile");
    __shared__ __align__(16) float sk[2][CH][S];
    __shared__ __align__(16) float sq[2][CH][S];

    const int head = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int lc = lane & 7;
    const int rg = lane >> 3;
    const int col = ((int) blockIdx.y * WARPS + warp) * GS_COLS8 + lc;
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    const int qk = S * h_k;
    const int value_dim = S * h_v;
    const size_t row_stride = (size_t) h_v * S;

    float s[RPG];
    if constexpr (RO_STATE) {
        const float* base_ro = state_ + ((size_t) (rg * RPG) * h_v + head) * S + col;
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[r] = base_ro[r * row_stride];
    }

    pdl_wait();
    float* STRATA_GDN_PDL_RESTRICT state = state_;
    const float* STRATA_GDN_PDL_RESTRICT hbuf = hbuf_;
    const float* STRATA_GDN_PDL_RESTRICT gate = gate_;
    const float* STRATA_GDN_PDL_RESTRICT beta = beta_;
    float* STRATA_GDN_PDL_RESTRICT y = y_;
    const int32_t* STRATA_GDN_PDL_RESTRICT n_keep = n_keep_;

    const int n = RO_STATE ? T : (n_keep ? *n_keep : T);
    float* base = state + ((size_t) (rg * RPG) * h_v + head) * S + col;
    if constexpr (!RO_STATE) {
#pragma unroll
        for (int r = 0; r < RPG; ++r) s[r] = base[r * row_stride];
    }

    auto stage_chunk = [&](int buf, int t0) {
        constexpr int STEP = WARPS * 32;
#pragma unroll
        for (int idx = tid; idx < CH * 32; idx += STEP) {
            const int dt = idx >> 5;
            const int v4 = idx & 31;
            const int tt = t0 + dt;
            if (tt < n) {
                const float* ht = hbuf + (size_t) tt * C;
                gdn_cp_async_16b(&sk[buf][dt][v4 * 4], ht + qk + qh * S + v4 * 4);
                if constexpr (OUT) gdn_cp_async_16b(&sq[buf][dt][v4 * 4], ht + qh * S + v4 * 4);
            }
        }
        gdn_cp_async_commit();
    };

    const float inv_sqrt_s = rsqrtf((float) S);
    if (n > 0) {
        stage_chunk(0, 0);
        int cur = 0;
        for (int t0 = 0; t0 < n; t0 += CH) {
            const int nxt = cur ^ 1;
            const bool has_next = (t0 + CH) < n;
            if (has_next) {
                stage_chunk(nxt, t0 + CH);
                gdn_cp_async_wait<1>();
            } else {
                gdn_cp_async_wait<0>();
            }
            if constexpr (WARPS == 1) __syncwarp();
            else __syncthreads();

            const int c_len = (n - t0 < CH) ? (n - t0) : CH;
            float gv[CH], bv[CH], vv[CH];
#pragma unroll
            for (int dt = 0; dt < CH; ++dt) {
                if (dt < c_len) {
                    const int tt = t0 + dt;
                    gv[dt] = gate[(size_t) tt * h_v + head];
                    bv[dt] = beta[(size_t) tt * h_v + head];
                    vv[dt] = hbuf[(size_t) tt * C + 2 * qk + head * S + col];
                }
            }

            for (int dt = 0; dt < c_len; ++dt) {
                const int tt = t0 + dt;
                const float g = __expf(gv[dt]);
                const float* k_ptr = &sk[cur][dt][rg * RPG];
                float kv = 0.0f;
#pragma unroll
                for (int r4 = 0; r4 < RPG / 4; ++r4) {
                    const float4 kv4 = *reinterpret_cast<const float4*>(k_ptr + r4 * 4);
                    kv = fmaf(s[r4 * 4 + 0], kv4.x, kv);
                    kv = fmaf(s[r4 * 4 + 1], kv4.y, kv);
                    kv = fmaf(s[r4 * 4 + 2], kv4.z, kv);
                    kv = fmaf(s[r4 * 4 + 3], kv4.w, kv);
                }
                const float k0 = __shfl_sync(0xffffffffu, kv, lc + 0);
                const float k1 = __shfl_sync(0xffffffffu, kv, lc + 8);
                const float k2 = __shfl_sync(0xffffffffu, kv, lc + 16);
                const float k3 = __shfl_sync(0xffffffffu, kv, lc + 24);
                const float kv_col = k0 + k1 + k2 + k3;

                const float delta = (vv[dt] - g * kv_col) * bv[dt];
                if constexpr (OUT) {
                    const float* q_ptr = &sq[cur][dt][rg * RPG];
                    float o = 0.0f;
#pragma unroll
                    for (int r4 = 0; r4 < RPG / 4; ++r4) {
                        const float4 kv4 = *reinterpret_cast<const float4*>(k_ptr + r4 * 4);
                        const float4 qv4 = *reinterpret_cast<const float4*>(q_ptr + r4 * 4);
                        s[r4 * 4 + 0] = fmaf(g, s[r4 * 4 + 0], kv4.x * delta);
                        o = fmaf(s[r4 * 4 + 0], qv4.x, o);
                        s[r4 * 4 + 1] = fmaf(g, s[r4 * 4 + 1], kv4.y * delta);
                        o = fmaf(s[r4 * 4 + 1], qv4.y, o);
                        s[r4 * 4 + 2] = fmaf(g, s[r4 * 4 + 2], kv4.z * delta);
                        o = fmaf(s[r4 * 4 + 2], qv4.z, o);
                        s[r4 * 4 + 3] = fmaf(g, s[r4 * 4 + 3], kv4.w * delta);
                        o = fmaf(s[r4 * 4 + 3], qv4.w, o);
                    }
                    const float o0 = __shfl_sync(0xffffffffu, o, lc + 0);
                    const float o1 = __shfl_sync(0xffffffffu, o, lc + 8);
                    const float o2 = __shfl_sync(0xffffffffu, o, lc + 16);
                    const float o3 = __shfl_sync(0xffffffffu, o, lc + 24);
                    if (rg == 0 && tt >= t_out_begin)
                        y[(size_t) tt * value_dim + head * S + col] = (o0 + o1 + o2 + o3) * inv_sqrt_s;
                } else {
#pragma unroll
                    for (int r4 = 0; r4 < RPG / 4; ++r4) {
                        const float4 kv4 = *reinterpret_cast<const float4*>(k_ptr + r4 * 4);
                        s[r4 * 4 + 0] = fmaf(g, s[r4 * 4 + 0], kv4.x * delta);
                        s[r4 * 4 + 1] = fmaf(g, s[r4 * 4 + 1], kv4.y * delta);
                        s[r4 * 4 + 2] = fmaf(g, s[r4 * 4 + 2], kv4.z * delta);
                        s[r4 * 4 + 3] = fmaf(g, s[r4 * 4 + 3], kv4.w * delta);
                    }
                }
            }
            if constexpr (WARPS > 1) __syncthreads();
            else __syncwarp();
            cur = nxt;
        }
    }
    if constexpr (!RO_STATE) {
        if (n_keep != nullptr && n > 0) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__)
            asm volatile("" : "+l"(base));
#endif
#pragma unroll
            for (int r = 0; r < RPG; ++r) base[r * row_stride] = s[r];
        }
    }
    pdl_trigger();
}

// 128-thread (4-warp, 0 dead warps) PDL-aware output norm: 0-ULP bit-exact match to gdn_out_norm_pdl_kernel
// (eliminates 384/512 idle threads per CTA -> 4x CTA throughput across 2,048 CTAs at T=64).
template<bool Q>
__global__ void __launch_bounds__(S) gdn_out_norm_pdl_128_kernel(
    const float* z_, const float* gamma_, float eps, float* y_, int h_v, int T,
    const int32_t* n_keep_, int t_out_begin, GdnQ81* xq_) {
    __shared__ float wsum[4];
    const int head = (int) blockIdx.x;
    const int t = (int) blockIdx.y + t_out_begin;
    const int col = (int) threadIdx.x;
    const float gval = gamma_[col];
    pdl_wait();
    const float* STRATA_GDN_PDL_RESTRICT z = z_;
    float* STRATA_GDN_PDL_RESTRICT y = y_;
    const int32_t* STRATA_GDN_PDL_RESTRICT n_keep = n_keep_;
    GdnQ81* STRATA_GDN_PDL_RESTRICT xq = xq_;
    const int n = n_keep ? *n_keep : T;
    if (t >= n) { pdl_trigger(); return; }
    const int value_dim = S * h_v;
    const float oc = y[(size_t) t * value_dim + head * S + col];
    float sq_part = oc * oc;
#pragma unroll
    for (int o2 = 16; o2 > 0; o2 >>= 1) sq_part += __shfl_xor_sync(0xffffffffu, sq_part, o2);
    if ((col & 31) == 0) wsum[col >> 5] = sq_part;
    __syncthreads();
    pdl_trigger();
    const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
    const float scale = rsqrtf(ss / (float) S + eps);
    const float zz = z[(size_t) t * value_dim + head * S + col];
    const float yv = oc * scale * gval * (1.0f / (1.0f + __expf(-zz)));
    y[(size_t) t * value_dim + head * S + col] = yv;
    if constexpr (Q) {
        gdn_q8_1_store(xq, (size_t) (t - t_out_begin) * value_dim + head * S + col, yv);
    }
}
#endif
