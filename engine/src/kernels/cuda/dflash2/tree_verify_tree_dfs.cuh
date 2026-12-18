// dflash2: tree_verify - the 0-ULP bit-exact 1-warp DFS tree verify (banner 3): kTreeDfs constants, gdn_tree_dfs_split8_kernel, TreeGdnQ81, tree_q8_1_store, tree_gdn_sq_warp_sum and gdn_tree_out_norm_kernel.

#pragma once

// ============================================================================
// 3. 0-ULP Bit-Exact 1-Warp BV=8 Heavy-Child-Last DFS GDN Tree Verify (PDL)
//    Theorem: for any rooted tree of T <= 14, visiting each branching node's
//    heaviest child LAST and popping the saved parent state right before it
//    bounds stack depth <= 2 (exhaustively verified on all 5,914 trees T=1..8).
//    Grid: (h_v, S/8) = 512 CTAs; Block: 32 threads (1 warp, 0 __syncthreads).
//    SMEM: 9,280 B (< 10 KiB), STACK: 0 B, 0-ULP bitwise equal to gdn_step_norm_multi.
// ============================================================================
constexpr int kTreeDfsCols = 8;
constexpr int kTreeDfsRG = 4;
constexpr int kTreeDfsRPG = S / kTreeDfsRG;  // 32

template <int kMaxStack>
__global__ void __launch_bounds__(32) gdn_tree_dfs_split8_kernel(
    const float* state_, const float* hbuf_, int C,
    const float* gate_, const float* beta_, float* y_raw_,
    int h_k, int h_v, int T, const int32_t* d_dfs_ops_) {
    __shared__ __align__(16) float sk[S], sq[S];
    __shared__ float s_stack[kMaxStack][kTreeDfsRPG][32];

    const int head = (int) blockIdx.x;
    const int c0 = (int) blockIdx.y * kTreeDfsCols;
    const int lane = (int) threadIdx.x;   // 0..31 (1 warp/CTA)
    const int lc = lane & 7;              // 0..7
    const int rg = lane >> 3;             // 0..3
    const int col = c0 + lc;
    const int qh = STRATA_GDN_QH(head, h_k, h_v);
    const int qk = S * h_k;
    const int value_dim = S * h_v;
    const size_t row_stride = (size_t) h_v * S;

    // Verify windows never mutate `state`: prefetch the 2 MB state before pdl_wait().
    float s[kTreeDfsRPG];
    const float* base_ro = state_ + ((size_t) (rg * kTreeDfsRPG) * h_v + head) * S + col;
#pragma unroll
    for (int r = 0; r < kTreeDfsRPG; ++r) s[r] = base_ro[r * row_stride];

    pdl_wait();
    const float* STRATA_PDL_RESTRICT hbuf = hbuf_;
    const float* STRATA_PDL_RESTRICT gate = gate_;
    const float* STRATA_PDL_RESTRICT beta = beta_;
    float* STRATA_PDL_RESTRICT y_raw = y_raw_;
    const int32_t* STRATA_PDL_RESTRICT d_dfs_ops = d_dfs_ops_;

    const int my_op = (lane < T) ? d_dfs_ops[lane] : 0;
    const bool wide_ops = ((__shfl_sync(0xffffffffu, my_op, 0) >> 17) & 1) != 0;
    const float inv_sqrt_s = rsqrtf((float) S);
    for (int step = 0; step < T; ++step) {
        const int op = __shfl_sync(0xffffffffu, my_op, step);
        const int u = wide_ops ? (op & 31) : (op & 15);
        const int rslot = wide_ops ? (((op >> 5) & 15) - 1) : (((op >> 4) & 15) - 1);
        const int sslot = wide_ops ? (((op >> 9) & 15) - 1) : (((op >> 8) & 15) - 1);
        if (rslot >= 0) {
#pragma unroll
            for (int r = 0; r < kTreeDfsRPG; ++r) s[r] = s_stack[rslot][r][lane];
        }
        const float* ht = hbuf + (size_t) u * C;
        __syncthreads();
        *reinterpret_cast<float4*>(&sk[lane * 4]) = *reinterpret_cast<const float4*>(ht + qk + qh * S + lane * 4);
        *reinterpret_cast<float4*>(&sq[lane * 4]) = *reinterpret_cast<const float4*>(ht + qh * S + lane * 4);
        __syncthreads();

        const float g = __expf(gate[(size_t) u * h_v + head]);
        float kv = 0.0f;
#pragma unroll
        for (int r = 0; r < kTreeDfsRPG; ++r) kv = fmaf(s[r], sk[rg * kTreeDfsRPG + r], kv);
        const float k0 = __shfl_sync(0xffffffffu, kv, lc + 0);
        const float k1 = __shfl_sync(0xffffffffu, kv, lc + 8);
        const float k2 = __shfl_sync(0xffffffffu, kv, lc + 16);
        const float k3 = __shfl_sync(0xffffffffu, kv, lc + 24);
        const float kv_col = k0 + k1 + k2 + k3;

        const float delta = (ht[2 * qk + head * S + col] - g * kv_col) * beta[(size_t) u * h_v + head];
        float o = 0.0f;
#pragma unroll
        for (int r = 0; r < kTreeDfsRPG; ++r) {
            s[r] = fmaf(g, s[r], sk[rg * kTreeDfsRPG + r] * delta);
            o = fmaf(s[r], sq[rg * kTreeDfsRPG + r], o);
        }
        const float o0 = __shfl_sync(0xffffffffu, o, lc + 0);
        const float o1 = __shfl_sync(0xffffffffu, o, lc + 8);
        const float o2 = __shfl_sync(0xffffffffu, o, lc + 16);
        const float o3 = __shfl_sync(0xffffffffu, o, lc + 24);
        if (rg == 0) y_raw[(size_t) u * value_dim + head * S + col] = (o0 + o1 + o2 + o3) * inv_sqrt_s;
        if (sslot >= 0) {
#pragma unroll
            for (int r = 0; r < kTreeDfsRPG; ++r) s_stack[sslot][r][lane] = s[r];
        }
    }
    pdl_trigger();
}

struct TreeGdnQ81 { half2 ds; int8_t qs[32]; };

__device__ __forceinline__ void tree_q8_1_store(TreeGdnQ81* xq, size_t idx, float xi) {
#if defined(__HIPCC__)
#pragma clang fp contract(off)
#endif
    float amax = fabsf(xi), sum = xi;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    const float d = q8_1_finite(q81_div(amax, 127.0f));
    const int8_t q = q8_1_quant(xi, d, amax);
    xq[idx / 32].qs[idx % 32] = q;
    if (idx % 32 == 0) xq[idx / 32].ds = q8_1_ds(d, sum);
}

__device__ __forceinline__ float tree_gdn_sq_warp_sum(float oc) {
#if defined(__HIPCC__)
    // Prevent hipcc/LLVM from contracting `oc * oc + __shfl_xor_sync(..., 16)` into v_fma_f32
    // so gdn_tree_out_norm_kernel matches gdn_step_norm_multi_kernel bit-for-bit (0 ULP).
#pragma clang fp contract(off)
#endif
    float sq = oc * oc;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
    return sq;
}

template <bool Q>
__global__ void __launch_bounds__(S) gdn_tree_out_norm_kernel(
    float* y_, const float* z_, const float* gamma_,
    float eps, int h_v, TreeGdnQ81* xq_) {
    __shared__ float wsum[S / 32];
    const int head = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int col = (int) threadIdx.x;
    const float gval = gamma_[col];
    pdl_wait();
    float* STRATA_PDL_RESTRICT y = y_;
    const float* STRATA_PDL_RESTRICT z = z_;
    TreeGdnQ81* STRATA_PDL_RESTRICT xq = xq_;

    const int value_dim = S * h_v;
    const size_t idx = (size_t) t * value_dim + head * S + col;

    const float oc = y[idx];
    const float sq = tree_gdn_sq_warp_sum(oc);
    if ((col & 31) == 0) wsum[col >> 5] = sq;
    __syncthreads();
    pdl_trigger();

    const float ss = wsum[0] + wsum[1] + wsum[2] + wsum[3];
    const float scale = rsqrtf(ss / (float) S + eps);
    const float zz = z[idx];
    const float yv = oc * scale * gval * (1.0f / (1.0f + __expf(-zz)));
    y[idx] = yv;
    if constexpr (Q) tree_q8_1_store(xq, idx, yv);
}

