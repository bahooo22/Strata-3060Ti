// kernels: kernels_mqa_router.cuh - part 09 of the kernels split. mqa tiled TC attention and MoE router top-k helpers
__global__ void k_mqa_attn_tiled_tc(const __nv_bfloat16* __restrict__ q,
                                    const __nv_bfloat16* __restrict__ k,
                                    const __nv_bfloat16* __restrict__ v,
                                    const int32_t* __restrict__ idx,
                                    int top,
                                    __nv_bfloat16* __restrict__ o,
                                    int pos, int H, int T) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int stride = 264;
    __shared__ __nv_bfloat16 sm[2][2][16][stride];
    const int id = threadIdx.x;
    const int w  = id >> 5;
    const int l  = id & 31;
    const int r  = l >> 2;
    const int c  = l & 3;
    const int base = Sparse ? (blockIdx.x * H) : (blockIdx.x * W * 16);
    const int end  = Sparse ? (base + H) : min(T * H, base + W * 16);
    const int first = base + w * 16;
    const int start = pos + 1;
    const int n = Sparse ? top : (start + (end - 1) / H);

    auto stage = [&](int offset, int buf) {
        for (int j = id; j < 512; j += W * 32) {
            const int i = offset + (j >> 5);
            const int p = (i < n) ? (Sparse ? idx[(int64_t)blockIdx.x * top + i] : i) : -1;
            #pragma unroll
            for (int b = 0; b < 2; ++b) {
                const uint32_t addr = (uint32_t)__cvta_generic_to_shared(&sm[buf][b][j >> 5][(j & 31) * 8]);
                const __nv_bfloat16* src = (b ? v : k) + (int64_t)max(p, 0) * 256 + (j & 31) * 8;
                asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" ::"r"(addr), "l"(src),
                             "r"(p < 0 ? 0 : 16));
            }
        }
        asm volatile("cp.async.commit_group;");
    };

    float acc[32][4] = {};
    float m[2] = {-FLT_MAX, -FLT_MAX};
    float s[2] = {0.0f, 0.0f};
    stage(0, 0);
    for (int tile = 0; tile < n; tile += 16) {
        const int b = (tile >> 4) & 1;
        stage(tile + 16, b ^ 1);
        asm volatile("cp.async.wait_group 1;" ::: "memory");
        __syncthreads();

        float z[2][4] = {};
        #pragma unroll 2
        for (int d = 0; d < 256; d += 16) {
            uint32_t a[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                a[j] = *reinterpret_cast<const uint32_t*>(
                    q + (int64_t)min(first + r + (j & 1) * 8, end - 1) * 256 + d + 2 * c + (j >> 1) * 8);
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t* p = reinterpret_cast<const uint32_t*>(&sm[b][0][r + j * 8][d + 2 * c]);
                nc_mma_m16n8k16_bf16(z[j], a, p[0], p[4]);
            }
        }

        uint32_t hi[4], lo[4];
        float scale[2];
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int th = first + r + u * 8;
            float mx = m[u];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int p = tile + (j >> 1) * 8 + 2 * c + (j & 1);
                float& x = z[j >> 1][u * 2 + (j & 1)];
                const bool ok = Sparse ? (p < top && idx[(int64_t)blockIdx.x * top + p] >= 0) : (p < start + th / H);
                x = ok ? (x * 0.0625f) : -FLT_MAX;
                mx = fmaxf(mx, x);
            }
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 1));
            mx = fmaxf(mx, __shfl_xor_sync(0xFFFFFFFFu, mx, 2));
            scale[u] = (m[u] == -FLT_MAX) ? 0.0f : __expf(m[u] - mx);
            m[u] = mx;
            float den = 0.0f;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                float x = z[j][u * 2];
                float y = z[j][u * 2 + 1];
                x = (x == -FLT_MAX) ? 0.0f : __expf(x - mx);
                y = (y == -FLT_MAX) ? 0.0f : __expf(y - mx);
                den += x + y;
                hi[j * 2 + u] = nc_pack_bf16_pair_dev(x, y);
                lo[j * 2 + u] = nc_pack_bf16_pair_dev(
                    x - nc_bf16_to_f32_dev(nc_f32_to_bf16_dev(x)),
                    y - nc_bf16_to_f32_dev(nc_f32_to_bf16_dev(y)));
            }
            den += __shfl_xor_sync(0xFFFFFFFFu, den, 1);
            den += __shfl_xor_sync(0xFFFFFFFFu, den, 2);
            s[u] = fmaf(s[u], scale[u], den);
        }

        #pragma unroll
        for (int j = 0; j < 32; ++j) {
            uint32_t v0, v1;
            const uint32_t addr = (uint32_t)__cvta_generic_to_shared(&sm[b][1][l & 15][j * 8]);
            asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];"
                         : "=r"(v0), "=r"(v1)
                         : "r"(addr));
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[j][i] *= scale[i >> 1];
            nc_mma_m16n8k16_bf16(acc[j], hi, v0, v1);
            nc_mma_m16n8k16_bf16(acc[j], lo, v0, v1);
        }
        __syncthreads();
    }
    asm volatile("cp.async.wait_group 0;" ::: "memory");

    #pragma unroll
    for (int j = 0; j < 32; ++j) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int th = first + r + (i >> 1) * 8;
            if (th < end) {
                const int64_t d = (int64_t)th * 256 + j * 8 + c * 2 + (i & 1);
                const float y = (s[i >> 1] > 0.0f) ? (acc[j][i] / s[i >> 1]) : 0.0f;
                o[d] = nc_f32_to_bf16_dev(y);
            }
        }
    }
#else
    (void)q; (void)k; (void)v; (void)idx; (void)top; (void)o; (void)pos; (void)H; (void)T;
#endif
}

void nc_mqa_attention(const __nv_bfloat16* q,
                      const void* k_cache, const void* v_cache,
                      const int32_t* sparse_idx, int topk,
                      __nv_bfloat16* out,
                      float* split_out_scratch, float* split_ml_scratch,
                      int pos_start, int T, int n_heads, int head_dim,
                      cudaStream_t stream,
                      uint8_t* out_act_q8,
                      NcKvType kv_type,
                      bool use_tc,
                      const int* live) {
    int max_kv = sparse_idx ? topk : (pos_start + T);
    const int K_tot = n_heads * head_dim;
#if !defined(STRATA_USE_HIP)
    if (use_tc && !live && kv_type == NcKvType::BF16 && head_dim == 256 && (n_heads & 15) == 0 &&
        T > 8 && out_act_q8 == nullptr) {
        if (sparse_idx != nullptr) {
            if (n_heads == 16) {
                k_mqa_attn_tiled_tc<1, true><<<T, 32, 0, stream>>>(
                    q, static_cast<const __nv_bfloat16*>(k_cache),
                    static_cast<const __nv_bfloat16*>(v_cache),
                    sparse_idx, topk, out, pos_start, n_heads, T);
                return;
            } else if (n_heads == 32) {
                k_mqa_attn_tiled_tc<2, true><<<T, 64, 0, stream>>>(
                    q, static_cast<const __nv_bfloat16*>(k_cache),
                    static_cast<const __nv_bfloat16*>(v_cache),
                    sparse_idx, topk, out, pos_start, n_heads, T);
                return;
            }
        } else if (T * n_heads >= 1024) {
            k_mqa_attn_tiled_tc<4, false><<<(T * n_heads + 63) / 64, 128, 0, stream>>>(
                q, static_cast<const __nv_bfloat16*>(k_cache),
                static_cast<const __nv_bfloat16*>(v_cache),
                nullptr, 0, out, pos_start, n_heads, T);
            return;
        }
    }
#else
    (void)use_tc;
#endif
    if (head_dim == 256 && (n_heads & 15) == 0) {
        int n_splits = 1;
        if (T <= 8) n_splits = 32;  // nc-fastmtp: one split count for every row of a decode window, so a row gives the bits it gives alone (T == 1)
        else if (T == 1 && max_kv >= 512) n_splits = 32;
        else if (T <= 4 && max_kv >= 256) n_splits = 16;
        else if (T <= 6 && max_kv >= 256) n_splits = 8;
        else if (T <= 16 && max_kv >= 512) n_splits = 4;
        dim3 grid(T * (n_heads >> 4), n_splits);
        if (kv_type == NcKvType::BF16) {
            k_mqa_attn_mqa16<NcKvType::BF16><<<grid, 512, 0, stream>>>(
                q, k_cache, v_cache, sparse_idx, topk,
                out, split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits, live);
        } else if (kv_type == NcKvType::Q8_0) {
            k_mqa_attn_mqa16<NcKvType::Q8_0><<<grid, 512, 0, stream>>>(
                q, k_cache, v_cache, sparse_idx, topk,
                out, split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits, live);
        } else {
            k_mqa_attn_mqa16<NcKvType::Q4_0><<<grid, 512, 0, stream>>>(
                q, k_cache, v_cache, sparse_idx, topk,
                out, split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits, live);
        }
        if (n_splits > 1) {
            const bool fuse_q8 = (out_act_q8 != nullptr && T == 1);
            k_mqa_attn_merge<<<T * n_heads, 256, 0, stream>>>(
                split_out_scratch, split_ml_scratch, out, n_splits,
                fuse_q8 ? out_act_q8 : nullptr, K_tot, fuse_q8 ? nc_act_img_dsz(K_tot) : 0);
        }
        return;
    }

    int n_splits = 1;
    if (n_heads == 8 && T <= 8 && max_kv >= 128) n_splits = 16;  // TP=2: invariant across T=1..8 verify windows
    else if ((T <= 4 || (n_heads==4 && T<=6)) && max_kv >= 128) n_splits = 8;
    else if (T <= 16 && max_kv >= 512) n_splits = 4;

    dim3 grid(T * n_heads, n_splits);
    if (kv_type == NcKvType::BF16) {
        k_mqa_attn_split<NcKvType::BF16><<<grid, head_dim, 0, stream>>>(
            q, k_cache, v_cache, sparse_idx, topk,
            split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits, live);
    } else if (kv_type == NcKvType::Q8_0) {
        k_mqa_attn_split<NcKvType::Q8_0><<<grid, head_dim, 0, stream>>>(
            q, k_cache, v_cache, sparse_idx, topk,
            split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits, live);
    } else {
        k_mqa_attn_split<NcKvType::Q4_0><<<grid, head_dim, 0, stream>>>(
            q, k_cache, v_cache, sparse_idx, topk,
            split_out_scratch, split_ml_scratch, pos_start, n_heads, n_splits, live);
    }
    const bool fuse_q8 = (out_act_q8 != nullptr && !live && T == 1 && (head_dim & 31) == 0);
    k_mqa_attn_merge<<<T * n_heads, head_dim, 0, stream>>>(
        split_out_scratch, split_ml_scratch, out, n_splits,
        fuse_q8 ? out_act_q8 : nullptr, K_tot, fuse_q8 ? nc_act_img_dsz(K_tot) : 0);
}

// ============================================================================
// 6. Parallel 256-Thread MoE Router Top-K (17x faster, exact tie-breaking!)
// ============================================================================
__device__ __forceinline__ bool nc_f32_isnan_bits(float x) {
    return (__float_as_uint(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

__device__ __forceinline__ bool nc_f32_isfinite_bits(float x) {
    return (__float_as_uint(x) & 0x7F800000u) != 0x7F800000u;
}

__device__ __forceinline__ float nc_sanitize_router_key(float v) {
    if (nc_f32_isnan_bits(v)) return -FLT_MAX;
    if (!nc_f32_isfinite_bits(v)) return (__float_as_uint(v) & 0x80000000u) ? -FLT_MAX : FLT_MAX;
    return v;
}

__device__ __forceinline__ float nc_safe_sigmoid(float lg) {
    if (nc_f32_isnan_bits(lg)) return 0.0f;
    if (!nc_f32_isfinite_bits(lg)) return (__float_as_uint(lg) & 0x80000000u) ? 0.0f : 1.0f;
    if (lg <= -88.0f) return 0.0f;
    if (lg >= 88.0f)  return 1.0f;
    float s = d_sigmoid(lg);
    return nc_f32_isfinite_bits(s) ? s : 0.0f;
}

__device__ __forceinline__ bool better_pair(float v_a, int i_a, float v_b, int i_b) {
    const bool va = (i_a != 0x7FFFFFFF);
    const bool vb = (i_b != 0x7FFFFFFF);
    if (va != vb) return va;
    if (!va) return false;
    return (v_a > v_b) || (v_a == v_b && i_a < i_b);
}

__global__ void k_moe_router_topk_par(const float* __restrict__ logits,
                                      const float* __restrict__ biases,
                                      int32_t* __restrict__ topk_ids,
                                      float* __restrict__ topk_weights,
                                      int E, int K, float routed_scale,
                                      bool bias_in_score_space,NcRouteTasks tasks) {
    // 1 block of 256 threads per token; each thread holds 2 experts in registers (E <= 512)
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const int e0 = tid;
    const int e1 = tid + 256;
    // sp-micro: the router bias is a weight, requested before the PDL wait
    float b0 = (biases && e0 < E) ? biases[e0] : 0.0f;
    float b1 = (biases && e1 < E) ? biases[e1] : 0.0f;
    if (nc_f32_isnan_bits(b0)) b0 = 0.0f;
    if (nc_f32_isnan_bits(b1)) b1 = 0.0f;
    ncpdl::trigger();
    ncpdl::wait();

    const float* l_row = logits + (int64_t)t * E;

    int32_t id0 = (e0 < E) ? e0 : 0x7FFFFFFF;
    int32_t id1 = (e1 < E) ? e1 : 0x7FFFFFFF;
    float ky0 = -FLT_MAX, sc0 = 0.0f;
    float ky1 = -FLT_MAX, sc1 = 0.0f;
    if (e0 < E) {
        float lg = l_row[e0];
        sc0 = nc_safe_sigmoid(lg);
        ky0 = nc_sanitize_router_key(bias_in_score_space ? (sc0 + b0) : (lg + b0));
    }
    if (e1 < E) {
        float lg = l_row[e1];
        sc1 = nc_safe_sigmoid(lg);
        ky1 = nc_sanitize_router_key(bias_in_score_space ? (sc1 + b1) : (lg + b1));
    }

    // sp-micro: one barrier per round. Every thread reduces the 8 warp winners itself (better_pair is a total order on valid pairs, so the
    // winner is the same as in the tree reduction), and the warp winners alternate between two smem buffers so the next round's writes cannot
    // overtake a slow reader of this round.
    __shared__ float   s_val[2][8];
    __shared__ int32_t s_idx[2][8];
    __shared__ float   s_sc[2][8];
    __shared__ float   s_out_w[16];

    float sum_w = 0.0f;
    int32_t* ids = topk_ids + (int64_t)t * K;
    float*   wts = topk_weights + (int64_t)t * K;

    for (int k = 0; k < K; ++k) {
        float   bv = ky0;
        int32_t bi = id0;
        float   bs = sc0;
        if (better_pair(ky1, id1, bv, bi)) { bv = ky1; bi = id1; bs = sc1; }

        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            float   os = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
            if (better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; bs = os; }
        }
        const int buf = k & 1;
        if (lane == 0) { s_val[buf][wid] = bv; s_idx[buf][wid] = bi; s_sc[buf][wid] = bs; }
        __syncthreads();

        float   wv = s_val[buf][0];
        int32_t wi = s_idx[buf][0];
        float   ws = s_sc[buf][0];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            const float   ov = s_val[buf][w];
            const int32_t oi = s_idx[buf][w];
            if (better_pair(ov, oi, wv, wi)) { wv = ov; wi = oi; ws = s_sc[buf][w]; }
        }
        if (tid == 0) {
            const bool valid_win = (wi >= 0 && wi < E);
            ids[k] = valid_win ? wi : 0;
            const float safe_ws = valid_win ? ws : 0.0f;
            s_out_w[k] = safe_ws;
            sum_w += safe_ws;
        }

        int32_t win = wi;
        if (id0 == win) { id0 = 0x7FFFFFFF; ky0 = -FLT_MAX; sc0 = 0.0f; }
        if (id1 == win) { id1 = 0x7FFFFFFF; ky1 = -FLT_MAX; sc1 = 0.0f; }
    }

    if(tasks.pool && tid<K){
        int i=t*K+tid;
        auto p=tasks.pool+ids[tid]*tasks.stride;
        tasks.a[i]=p;tasks.b[i]=p+tasks.s1;
        tasks.c[i]=p+tasks.w2;tasks.d[i]=p+tasks.s2;
        tasks.tok[i]=t;
    }
    if (tid == 0) {
        float inv = (sum_w > 0.0f) ? (routed_scale / sum_w) : 0.0f;
        for (int k = 0; k < K; ++k) wts[k] = s_out_w[k] * inv;
    }
}

// sp-trunk: one WARP per token (E <= 512: 16 candidates per lane, no __syncthreads). The winner of each round is the same as in the block version
// ((key, id) is a total order), the weights are summed in the same order, so ids and weights are bit-identical; ~3 us instead of ~10 us for K = 10.
__global__ void __launch_bounds__(32) k_moe_router_topk_warp(const float* __restrict__ logits, const float* __restrict__ biases,
                                                             int32_t* __restrict__ topk_ids, float* __restrict__ topk_weights, int E, int K,
                                                             float routed_scale, bool bias_in_score_space) {
    ncpdl::trigger();
    ncpdl::wait();
    const int t = blockIdx.x;
    const int lane = threadIdx.x;
    const float* l_row = logits + (int64_t)t * E;
    float ky[16], sc[16];
    int32_t id[16];
    #pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int e = lane + 32 * j;
        id[j] = (e < E) ? e : 0x7FFFFFFF;
        ky[j] = -FLT_MAX;
        sc[j] = 0.0f;
        if (e < E) {
            const float lg = l_row[e];
            sc[j] = nc_safe_sigmoid(lg);
            float b = biases ? biases[e] : 0.0f;
            if (nc_f32_isnan_bits(b)) b = 0.0f;
            ky[j] = nc_sanitize_router_key(bias_in_score_space ? (sc[j] + b) : (lg + b));
        }
    }
    float sum_w = 0.0f;
    float out_w[16];
    int32_t* ids = topk_ids + (int64_t)t * K;
    float* wts = topk_weights + (int64_t)t * K;
    for (int k = 0; k < K; ++k) {
        float bv = ky[0];
        int32_t bi = id[0];
        float bs = sc[0];
        #pragma unroll
        for (int j = 1; j < 16; ++j)
            if (better_pair(ky[j], id[j], bv, bi)) { bv = ky[j]; bi = id[j]; bs = sc[j]; }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            const float os = __shfl_xor_sync(0xFFFFFFFFu, bs, off);
            if (better_pair(ov, oi, bv, bi)) { bv = ov; bi = oi; bs = os; }
        }
        const bool valid_win = (bi >= 0 && bi < E);
        const float safe_ws = valid_win ? bs : 0.0f;
        sum_w += safe_ws;
        if (lane == 0) ids[k] = valid_win ? bi : 0;
        if (k < 16 && lane == 0) out_w[k & 15] = safe_ws;
        #pragma unroll
        for (int j = 0; j < 16; ++j)
            if (id[j] == bi) { id[j] = 0x7FFFFFFF; ky[j] = -FLT_MAX; sc[j] = 0.0f; }
    }
    if (lane == 0) {
        const float inv = (sum_w > 0.0f) ? (routed_scale / sum_w) : 0.0f;
        for (int k = 0; k < K; ++k) wts[k] = out_w[k & 15] * inv;
    }
}

void nc_moe_router_topk(const float* router_logits, const float* router_biases,
                        int32_t* topk_ids, float* topk_weights,
                        int T, int E, int K, float routed_scale,
                        bool bias_in_score_space, cudaStream_t stream, NcRouteTasks tasks) {
    static const bool warp_ok = std::getenv("NCX_TOPK_WARP") != nullptr;  // measured slower than the block kernel on the PRO 6000 (147 vs 151.6 tok/s): opt-in
    if (!tasks.pool && warp_ok && E <= 512 && K <= 16) {
        ncpdl::launch(k_moe_router_topk_warp, dim3(T), dim3(32), 0, stream,
            router_logits, router_biases, topk_ids, topk_weights, E, K, routed_scale, bias_in_score_space);
        return;
    }
    ncpdl::launch(k_moe_router_topk_par, dim3(T), dim3(256), 0, stream,
        router_logits, router_biases, topk_ids, topk_weights,
        E, K, routed_scale, bias_in_score_space, tasks);
}

// ============================================================================
// 6b. Roofline 0B-SMEM, 128-bit uint4, Register-Only E2M1 Native CUDA MXFP4 Experts
//     - Zero constant-memory serialization (3-instruction 0xC8643210u ALU decode)
//     - Zero shared memory (100% SM occupancy), L2-cached uint4 activations
//     - W1 (L=768/1536): 8 lanes/row (16 rows/block, exact 128B cache-line coalescing)
//     - W2 (I=4096/7168): 32 lanes/row (4 rows/block, 512B coalesced loads)
