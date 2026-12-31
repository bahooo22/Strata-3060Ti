// qsa: qsa_decode_attn - the PR #540 pre-sm_75/Daily block: the STRATA_ATTN_PRE75_BUILT macro, shfl_x/warp_sum_x/warp_max_x/reduce12, the pre75 chunk/slots/slots64/rows kernels and the attn_chunk_pre75_c128_r97_kernel with its inner guard.

#pragma once


// PR #540 (sskver): the same attention with fewer shuffles and less shared-memory traffic, bit for bit the kernel
// above (same operands, same order); +7% prompt speed on a V100, where this kernel reads every prompt chunk.  It
// uses more registers (80 vs 38 on sm_70), so on CUDA it runs on cards below sm_75 only, and exists only in the
// experimental build (-DSTRATA_EXPERIMENTAL_SM60=ON).  HIP: built for wave32 cards (not the gfx906 wave64 backend) and
// run on gfx103x (RDNA2), with 8 cells per step and the butterfly's lane exchanges in registers (DPP / permlanex16)
// instead of ds_bpermute: there the score loop is bound by the LDS pipe (the q reads and ds_bpermute share it), not by
// occupancy - 8 cells per step at 7 waves/SIMD beat 1 cell at 9.  Every other card keeps exactly the kernel above.
// Fork (lab/upsync): built on every CUDA build too, for STRATA_ATTN_DAILY=1 (see daily_attn below).  With NC 2 and
// no DPP it is the Daily's (be4cf1c) attn_chunk_kernel line for line - the same reduce12 scores, the same cell-major
// probabilities and the same four-cell value fold - except that `spt` shares `sq`'s storage here (no arithmetic
// change).  Without the variable nothing selects it on a card at or above sm_75.
#if defined(STRATA_EXPERIMENTAL_SM60) || !defined(__HIPCC__) || !defined(STRATA_HIP_GFX906)
#define STRATA_ATTN_PRE75_BUILT 1
#endif
#if defined(STRATA_ATTN_PRE75_BUILT)
// A butterfly step's lane exchange, `M` = 1, 2, 4, 8 or 16.  DPP (HIP, wave32): in registers - DPP row_xmask within a
// 16-lane row, v_permlanex16 across the two rows - instead of ds_bpermute; the same value moves, so every sum is
// unchanged bit for bit.
template <bool DPP, int M> __device__ __forceinline__ float shfl_x(float v) {
#if defined(__HIPCC__)
    if constexpr (DPP) {
        const int x = __float_as_int(v);
        if constexpr (M == 16) return __int_as_float(__builtin_amdgcn_permlanex16(x, x, 0x76543210, 0xfedcba98, false, false));
        else return __int_as_float(__builtin_amdgcn_mov_dpp(x, 0x160 | M, 0xF, 0xF, false));   // row_xmask:M
    }
#endif
    return __shfl_xor_sync(0xffffffffu, v, M);
}
// warp_sum / warp_max with the same pairing order (xor 16, 8, 4, 2, 1)
template <bool DPP> __device__ __forceinline__ float warp_sum_x(float v) {
    v += shfl_x<DPP, 16>(v); v += shfl_x<DPP, 8>(v); v += shfl_x<DPP, 4>(v); v += shfl_x<DPP, 2>(v); v += shfl_x<DPP, 1>(v);
    return v;
}
template <bool DPP> __device__ __forceinline__ float warp_max_x(float v) {
    v = fmaxf(v, shfl_x<DPP, 16>(v)); v = fmaxf(v, shfl_x<DPP, 8>(v)); v = fmaxf(v, shfl_x<DPP, 4>(v));
    v = fmaxf(v, shfl_x<DPP, 2>(v)); v = fmaxf(v, shfl_x<DPP, 1>(v));
    return v;
}
// The 12 heads' lane sums (`part[12..15]` zero), reduce-scattered with warp_sum's pairing order (xor 16, 8, 4, 2, 1):
// every output adds the same two operands at every level, so each sum is bit for bit warp_sum's (float add commutes),
// for 16 shuffles instead of 12 x 5.  Lane l ends holding head head_of_lane(l); lanes l and l^1 agree.
template <bool DPP, int P_SZ> __device__ __forceinline__ float reduce12(const float (&part)[P_SZ], int lane) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool hi = (lane & 16) != 0;
        const float p_lo = part[i];
        const float p_hi = (i + 8 < P_SZ) ? part[i + 8] : 0.0f;
        r8[i] = (hi ? p_hi : p_lo) + shfl_x<DPP, 16>(hi ? p_lo : p_hi);
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 8) != 0;
        r4[i] = (hi ? r8[i + 4] : r8[i]) + shfl_x<DPP, 8>(hi ? r8[i] : r8[i + 4]);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 4) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + shfl_x<DPP, 4>(hi ? r4[i] : r4[i + 2]);
    }
    const bool hi2 = (lane & 2) != 0;
    const float r1 = (hi2 ? r2[1] : r2[0]) + shfl_x<DPP, 2>(hi2 ? r2[0] : r2[1]);
    return r1 + shfl_x<DPP, 1>(r1);
}
__device__ __forceinline__ int head_of_lane(int lane) {
    return ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 + ((lane >> 1) & 1);
}

// One V element of pool row `row`, dimension `d` (the value loop's own thread index), per KV format.
template <int KV_MODE>
__device__ __forceinline__ float load_v1(const QsaAttnPools& p, long long row, int d) {
    if constexpr (KV_MODE == 0) {
        return __half2float(__ushort_as_half(p.v_pool[row * HD + d]));
    } else if constexpr (KV_MODE == kKvModeBf16) {
        return kv16::read_bf16(p.v_pool[row * HD + d]);
    } else if constexpr (KV_MODE == 1 || KV_MODE == kKvModeFp8) {
        const float sc = __half2float(__ushort_as_half(p.v_scale[row * (HD / KV_Q8_GROUP) + d / KV_Q8_GROUP]));
        return q8_code<KV_MODE == kKvModeFp8>(p.v_q[row * HD + d]) * sc;
    } else {   // modes 2 and 3: V is rotated Q4_0 (kv_q4.hpp); the caller rotates the output back
        constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
        const int b = d / QK4_0;
        const int rem = d % QK4_0;
        const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + row * bytes_per_head) + b;
        const float dd = __half2float(__ushort_as_half(blk->d));
        const int j = rem < 16 ? rem : (rem - 16);
        const uint8_t byte = blk->qs[j];
        const int nibble = (rem < 16) ? ((byte & 0x0F) - 8) : ((byte >> 4) - 8);
        return (float) nibble * dd;
    }
}

template <int KV_MODE, int NC_ = 2, bool DPP_ = false, bool SWAP_XZ = false, int VC_ = 4>
__device__ __forceinline__ void attn_chunk_pre75_body(const float* STRATA_PDL_RESTRICT_SM90 q, const QsaAttnPools& p,
                                                      const int32_t* STRATA_PDL_RESTRICT_SM90 ids,
                                                      const int32_t* STRATA_PDL_RESTRICT_SM90 step, int n_kv_heads,
                                                      int page_size, float scale, float* STRATA_PDL_RESTRICT_SM90 part_acc,
                                                      float* STRATA_PDL_RESTRICT_SM90 part_m, float* STRATA_PDL_RESTRICT_SM90 part_l,
                                                      int n_chunks, int cap, long long scratch_stride) {
    // PDL (sm_90+): wait for predecessor writes before reading q/ids/step or writing partials, then wake the merge.
    pdl_wait();
    pdl_trigger();
    // batched form: query qi, with its own q row, selection, step and scratch
    const int qi_b = SWAP_XZ ? (int) blockIdx.x : (int) blockIdx.z;
    q += (size_t) qi_b * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) qi_b * (size_t) cap;
    step += (size_t) qi_b * kStepCount;
    part_acc += (size_t) qi_b * (size_t) scratch_stride;
    part_m += (size_t) qi_b * (size_t) scratch_stride;
    part_l += (size_t) qi_b * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];     // 12 KB: this KV head's query heads (dead once the scores are done)
    __shared__ float sp[G][CHUNK];                // scores
    __shared__ long long srow[CHUNK];             // pool row of each cell (page, kv head, slot)
    // probabilities, cell-major: the value loop reads one cell's 12 as three float4.  They are first written after the
    // __syncthreads that ends the score phase, the last reader of sq, so they share its storage (64 x 12 of its 256 x 12
    // floats) and the block's shared memory stays what it was before the cell-major layout.
    float (*const spt)[G] = reinterpret_cast<float (*)[G]>(&sq[0][0]);
    static_assert(CHUNK * G <= G * HD, "spt must fit in sq");
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    const int n_ids = step[kStepWidth];
#else
    const int n_ids = __ldg(step + kStepWidth);
#endif
    const int chunk = SWAP_XZ ? (int) blockIdx.z : (int) blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * CHUNK;
    const int n_here = min(CHUNK, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    for (int i = t; i < G * HD; i += THREADS) sq[i / HD][i % HD] = q[(size_t) (kvh * G) * HD + i];
    if (t < CHUNK) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t];
            const long long page = (long long) p.page_table[cell / page_size];
            // a block the KV streaming could not make resident keeps page -1 (ctl[3]); its cells are masked
            // (score -FLT_MAX, weight 0) instead of being read from before the pool.
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();
    // scores: each warp takes cells warp, warp+8, ...; each lane holds 8 of the 256 dimensions.  NC cells per step
    // (warp + 8 * (i + j)): a lane's q slice comes out of shared memory once for all of them, which cuts the traffic
    // that bounds this phase (24 x 16 B per lane per cell, against the FMAs) by NC; every dot product is the same
    // expression as for a single cell, so the scores are unchanged.
    constexpr int NC = (NC_ == 8) ? 4 : NC_;   // Phase 5: compile-time 2x4 passes cut VGPR 140->~84 (2x occupancy, PRIV=0, 0-ULP!)
    const int hd = head_of_lane(lane);
    auto score_pass = [&](int i_base) {
        int cc[NC];
        bool all_ok = true;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            cc[j] = warp + WARPS * (i_base + j);
            all_ok = all_ok && cc[j] < n_here && srow[cc[j]] >= 0;
        }
        if (all_ok) {
            float kk[NC][8];
#pragma unroll
            for (int j = 0; j < NC; ++j) load8<KV_MODE>(p, false, srow[cc[j]], lane * 8, kk[j]);
            float pp[NC][G];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
#pragma unroll
                for (int j = 0; j < NC; ++j)
                    pp[j][h] = kk[j][0] * qa.x + kk[j][1] * qa.y + kk[j][2] * qa.z + kk[j][3] * qa.w +
                               kk[j][4] * qb.x + kk[j][5] * qb.y + kk[j][6] * qb.z + kk[j][7] * qb.w;
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                const float sj = reduce12<DPP_>(pp[j], lane);
                if ((lane & 1) == 0 && hd < G) sp[hd][cc[j]] = sj * scale;
            }
        } else {
            for (int k = 0; k < NC; ++k) {
                const int c = cc[k];
                if (c >= n_here || srow[c] < 0) {
                    if (lane < G) sp[lane][c] = -FLT_MAX;
                    continue;
                }
                float k8[8];
                load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
                float part[G];
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
                    part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                }
                const float s = reduce12<DPP_>(part, lane);
                if ((lane & 1) == 0 && hd < G) sp[hd][c] = s * scale;
            }
        }
    };
    if constexpr (NC_ == 8 && (CHUNK / WARPS) == 8) {
        score_pass(0);
        score_pass(4);
    } else {
        for (int i = 0; i < CHUNK / WARPS; i += NC) score_pass(i);
    }
    __syncthreads();
    // per-head chunk max and exp-sum: warp w handles heads w and w+8.
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32];
        const float m = warp_max_x<DPP_>(fmaxf(a, b));
        const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        spt[lane][h] = ea;
        spt[lane + 32][h] = eb;
        const float l = warp_sum_x<DPP_>(ea + eb);
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();
    // values: thread t owns dimension t for all 12 heads.
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    // One cell's 12 weights (three broadcast float4 loads) into the 12 accumulators; the cells are folded in
    // ascending order, so the sums are the plain loop's, bit for bit.
    const auto fold = [&](int c, float v) {
        fold_cell<G>(acc, spt[c], v);
    };
    int c = 0;
    if constexpr (VC_ > 4) {
        // STRATA_ATTN_PF (sm_86): VC_ cells' V loads in flight together, then folded one by one in ascending
        // order - the same sums as the four-cell loop below, with a quarter of its waits for memory
        for (; c + VC_ <= n_here; c += VC_) {
            long long r[VC_];
            long long any = 0;
#pragma unroll
            for (int j = 0; j < VC_; ++j) { r[j] = srow[c + j]; any |= r[j]; }
            if (any < 0) break;
            float v[VC_];
#pragma unroll
            for (int j = 0; j < VC_; ++j) v[j] = load_v1<KV_MODE>(p, r[j], t);
#pragma unroll
            for (int j = 0; j < VC_; ++j) fold(c + j, v[j]);
        }
    }
    // four cells at a time with their V loads issued together (the loop was one dependent load chain per cell);
    // a group holding a masked cell (page -1, rare) leaves this loop and the scalar one below finishes the chunk.
    if (c + 4 <= n_here) {
        long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
        if ((r0 | r1 | r2 | r3) >= 0) {
            float v0 = load_v1<KV_MODE>(p, r0, t), v1 = load_v1<KV_MODE>(p, r1, t);
            float v2 = load_v1<KV_MODE>(p, r2, t), v3 = load_v1<KV_MODE>(p, r3, t);
            for (; c + 8 <= n_here; c += 4) {
                const long long nr0 = srow[c + 4], nr1 = srow[c + 5], nr2 = srow[c + 6], nr3 = srow[c + 7];
                if ((nr0 | nr1 | nr2 | nr3) < 0) break;
                const float nv0 = load_v1<KV_MODE>(p, nr0, t), nv1 = load_v1<KV_MODE>(p, nr1, t);
                const float nv2 = load_v1<KV_MODE>(p, nr2, t), nv3 = load_v1<KV_MODE>(p, nr3, t);
                fold(c, v0); fold(c + 1, v1); fold(c + 2, v2); fold(c + 3, v3);
                v0 = nv0; v1 = nv1; v2 = nv2; v3 = nv3;
            }
            fold(c, v0); fold(c + 1, v1); fold(c + 2, v2); fold(c + 3, v3);
            c += 4;
        }
    }
    for (; c < n_here; ++c) {
        if (srow[c] < 0) continue;   // masked above, weight 0
        fold(c, load_v1<KV_MODE>(p, srow[c], t));
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}

template <int KV_MODE, int NC_ = 2, bool DPP_ = false, bool SWAP_XZ = false, int VC_ = 4>
__global__ void __launch_bounds__(THREADS, 4) attn_chunk_kernel_pre75(const float* q, QsaAttnPools p,
                                                                   const int32_t* ids,
                                                                   const int32_t* step, int n_kv_heads,
                                                                   int page_size, float scale,
                                                                   float* part_acc,
                                                                   float* part_m,
                                                                   float* part_l, int n_chunks,
                                                                   int cap = 0, long long scratch_stride = 0) {
#if defined(__CUDA_ARCH__) && !defined(__HIPCC__)
    // STRATA_ATTN_PF's instance (VC_ != 4) is launched on sm_86 in the q4_lite build only: its body is compiled for that alone
    // (at 247 registers it would spill elsewhere)
    if constexpr (VC_ != 4) {
#if __CUDA_ARCH__ != 860 || !defined(STRATA_Q4_OPT)
        return;
#endif
    }
#endif
    attn_chunk_pre75_body<KV_MODE, NC_, DPP_, SWAP_XZ, VC_>(q, p, ids, step, n_kv_heads, page_size, scale, part_acc, part_m, part_l,
                                                            n_chunks, cap, scratch_stride);
}

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && defined(STRATA_Q4_LITE)
template <bool DPP, int H>
__device__ __forceinline__ float reduce_pre75(const float (&p)[H], int lane) {
    if constexpr (H == 8) {
        float r8[8];
#pragma unroll
        for (int h = 0; h < 8; ++h) r8[h] = p[h] + shfl_x<DPP, 16>(p[h]);
        const bool b8 = (lane & 8) != 0;
        float r4[4];
#pragma unroll
        for (int h = 0; h < 4; ++h)
            r4[h] = (b8 ? r8[h + 4] : r8[h]) + shfl_x<DPP, 8>(b8 ? r8[h] : r8[h + 4]);
        const bool b4 = (lane & 4) != 0;
        float r2[2];
#pragma unroll
        for (int h = 0; h < 2; ++h)
            r2[h] = (b4 ? r4[h + 2] : r4[h]) + shfl_x<DPP, 4>(b4 ? r4[h] : r4[h + 2]);
        const bool b2 = (lane & 2) != 0;
        const float r1 = (b2 ? r2[1] : r2[0]) + shfl_x<DPP, 2>(b2 ? r2[0] : r2[1]);
        return r1 + shfl_x<DPP, 1>(r1);
    } else {
        return reduce12<DPP>(p, lane);
    }
}

// Packed-FP16 (v_pk_fma_f16) Q4_0 attention chunk kernel (#10777, STRATA_ATTN_PRE75_F16).
// Exact offset-binary nibble->FP16 unpack (1024 + n - 1032, 0 ULP for n in 0..15), align-2 safe.
__device__ __forceinline__ void load8_q4_h2(const QsaAttnPools& p, long long row, int d0, __half2 (&kh)[4], float& dk) {
    constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
    const int b = d0 / QK4_0;
    const int rem = d0 % QK4_0;
    const uint8_t* bp = p.k_q4 + row * bytes_per_head + b * sizeof(block_q4_0);
    dk = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(bp)));
    const uint8_t* qs = bp + 2 + ((rem == 0 || rem == 16) ? 0 : 8);
    typedef uint32_t u32_a2 __attribute__((aligned(2)));
    const uint32_t w0 = *reinterpret_cast<const u32_a2*>(qs);
    const uint32_t w1 = *reinterpret_cast<const u32_a2*>(qs + 4);
    const uint32_t m0 = (rem < 16) ? (w0 & 0x0F0F0F0Fu) : ((w0 >> 4) & 0x0F0F0F0Fu);
    const uint32_t m1 = (rem < 16) ? (w1 & 0x0F0F0F0Fu) : ((w1 >> 4) & 0x0F0F0F0Fu);
    const uint32_t u0 = __byte_perm(m0, 0x64646464u, 0x4140u);
    const uint32_t u1 = __byte_perm(m0, 0x64646464u, 0x4342u);
    const uint32_t u2 = __byte_perm(m1, 0x64646464u, 0x4140u);
    const uint32_t u3 = __byte_perm(m1, 0x64646464u, 0x4342u);
    const __half2 c1032 = __float2half2_rn(1032.0f);
    kh[0] = __hsub2(*reinterpret_cast<const __half2*>(&u0), c1032);
    kh[1] = __hsub2(*reinterpret_cast<const __half2*>(&u1), c1032);
    kh[2] = __hsub2(*reinterpret_cast<const __half2*>(&u2), c1032);
    kh[3] = __hsub2(*reinterpret_cast<const __half2*>(&u3), c1032);
}

__device__ __forceinline__ __half load_v1_q4_h(const QsaAttnPools& p, long long row, int d) {
    constexpr int bytes_per_head = (HD / QK4_0) * sizeof(block_q4_0);
    const int b = d / QK4_0;
    const int rem = d % QK4_0;
    const block_q4_0* blk = reinterpret_cast<const block_q4_0*>(p.v_q4 + row * bytes_per_head) + b;
    const __half dd = __ushort_as_half(blk->d);
    const int j = rem < 16 ? rem : (rem - 16);
    const uint8_t byte = blk->qs[j];
    const uint16_t nib_u = (rem < 16) ? (uint16_t) (byte & 0x0Fu) : (uint16_t) (byte >> 4);
    const __half nh = __hsub(__ushort_as_half((uint16_t) (nib_u | 0x6400u)), __float2half(1032.0f));
    return __hmul(nh, dd);
}

template <bool SWAP_XZ = true>
__global__ void __launch_bounds__(THREADS, 4) attn_chunk_kernel_pre75_q4_f16(
    const float* q, QsaAttnPools p, const int32_t* ids, const int32_t* step, int n_kv_heads,
    int page_size, float scale, float* part_acc, float* part_m, float* part_l,
    int n_chunks, int cap = 0, long long scratch_stride = 0) {
    if constexpr (G == 8 && HD == 256) {
        const int qi_b = SWAP_XZ ? (int) blockIdx.x : (int) blockIdx.z;
        q += (size_t) qi_b * (size_t) (n_kv_heads * G) * HD;
        ids += (size_t) qi_b * (size_t) cap;
        step += (size_t) qi_b * kStepCount;
        part_acc += (size_t) qi_b * (size_t) scratch_stride;
        part_m += (size_t) qi_b * (size_t) scratch_stride;
        part_l += (size_t) qi_b * (size_t) scratch_stride;

        __shared__ __align__(16) __half2 sq2[G][HD / 2];   // 4 KB
        __shared__ float sp[G][CHUNK];                      // 2 KB
        __shared__ long long srow[CHUNK];                   // 512 B
        __half (*const spt_h)[G] = reinterpret_cast<__half (*)[G]>(&sq2[0][0]);

        const int n_ids = __ldg(step + kStepWidth);
        const int chunk = SWAP_XZ ? (int) blockIdx.z : (int) blockIdx.x, kvh = blockIdx.y;
        const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
        const int c0 = chunk * CHUNK;
        const int n_here = min(CHUNK, n_ids - c0);
        const int slot = kvh * n_chunks + chunk;
        if (n_here <= 0) {
            if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
            return;
        }
        const float2* q2_src = reinterpret_cast<const float2*>(q + (size_t) (kvh * G) * HD);
        for (int i = t; i < G * (HD / 2); i += THREADS) {
            sq2[i / (HD / 2)][i % (HD / 2)] = __float22half2_rn(q2_src[i]);
        }
        if (t < CHUNK) {
            long long r = -1;
            if (t < n_here) {
                const int cell = ids[c0 + t];
                const long long page = (long long) p.page_table[cell / page_size];
                if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
            }
            srow[t] = r;
        }
        __syncthreads();

        constexpr int NC = 8;
        const int hd = head_of_lane(lane);
        auto score_pass = [&](int i_base) {
            int cc[NC];
            bool all_ok = true;
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                cc[j] = warp + WARPS * (i_base + j);
                all_ok = all_ok && cc[j] < n_here && srow[cc[j]] >= 0;
            }
            if (all_ok) {
                __half2 kh[NC][4];
                float dk[NC];
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    load8_q4_h2(p, srow[cc[j]], lane * 8, kh[j], dk[j]);
                    dk[j] *= scale;
                }
                float pp[NC][G];
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const uint4 qv = *reinterpret_cast<const uint4*>(&sq2[h][lane * 4]);
                    const __half2 q0 = *reinterpret_cast<const __half2*>(&qv.x);
                    const __half2 q1 = *reinterpret_cast<const __half2*>(&qv.y);
                    const __half2 q2 = *reinterpret_cast<const __half2*>(&qv.z);
                    const __half2 q3 = *reinterpret_cast<const __half2*>(&qv.w);
#pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        __half2 s2 = __hmul2(kh[j][0], q0);
                        s2 = __hfma2(kh[j][1], q1, s2);
                        s2 = __hfma2(kh[j][2], q2, s2);
                        s2 = __hfma2(kh[j][3], q3, s2);
                        pp[j][h] = __half2float(__hadd(__low2half(s2), __high2half(s2))) * dk[j];
                    }
                }
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    const float sj = reduce_pre75<true>(pp[j], lane);
                    if ((lane & 1) == 0 && hd < G) sp[hd][cc[j]] = sj;
                }
            } else {
                for (int k = 0; k < NC; ++k) {
                    const int c = cc[k];
                    if (c >= n_here || srow[c] < 0) {
                        if (lane < G) sp[lane][c] = -FLT_MAX;
                        continue;
                    }
                    __half2 kh[4];
                    float dk;
                    load8_q4_h2(p, srow[c], lane * 8, kh, dk);
                    dk *= scale;
                    float part[G];
#pragma unroll
                    for (int h = 0; h < G; ++h) {
                        const uint4 qv = *reinterpret_cast<const uint4*>(&sq2[h][lane * 4]);
                        const __half2 q0 = *reinterpret_cast<const __half2*>(&qv.x);
                        const __half2 q1 = *reinterpret_cast<const __half2*>(&qv.y);
                        const __half2 q2 = *reinterpret_cast<const __half2*>(&qv.z);
                        const __half2 q3 = *reinterpret_cast<const __half2*>(&qv.w);
                        __half2 s2 = __hmul2(kh[0], q0);
                        s2 = __hfma2(kh[1], q1, s2);
                        s2 = __hfma2(kh[2], q2, s2);
                        s2 = __hfma2(kh[3], q3, s2);
                        part[h] = __half2float(__hadd(__low2half(s2), __high2half(s2))) * dk;
                    }
                    const float s = reduce_pre75<true>(part, lane);
                    if ((lane & 1) == 0 && hd < G) sp[hd][c] = s;
                }
            }
        };
        score_pass(0);
        __syncthreads();

        for (int h = warp; h < G; h += WARPS) {
            const float a = sp[h][lane], b = sp[h][lane + 32];
            const float m = warp_max_x<true>(fmaxf(a, b));
            const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m) : 0.0f;
            const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
            spt_h[lane][h] = __float2half(ea);
            spt_h[lane + 32][h] = __float2half(eb);
            const float l = warp_sum_x<true>(ea + eb);
            if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
        }
        __syncthreads();

        __half2 acc2[4];
        const __half2 zero2 = __float2half2_rn(0.0f);
        acc2[0] = zero2; acc2[1] = zero2; acc2[2] = zero2; acc2[3] = zero2;
        auto fold_h2 = [&](int c, __half vh) {
            const uint4 wv = *reinterpret_cast<const uint4*>(&spt_h[c][0]);
            const __half2 v2 = __half2half2(vh);
            acc2[0] = __hfma2(*reinterpret_cast<const __half2*>(&wv.x), v2, acc2[0]);
            acc2[1] = __hfma2(*reinterpret_cast<const __half2*>(&wv.y), v2, acc2[1]);
            acc2[2] = __hfma2(*reinterpret_cast<const __half2*>(&wv.z), v2, acc2[2]);
            acc2[3] = __hfma2(*reinterpret_cast<const __half2*>(&wv.w), v2, acc2[3]);
        };
        int c = 0;
        if (c + 8 <= n_here) {
            long long r[8], any = 0;
#pragma unroll
            for (int j = 0; j < 8; ++j) { r[j] = srow[c + j]; any |= r[j]; }
            if (any >= 0) {
                __half v[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) v[j] = load_v1_q4_h(p, r[j], t);
                for (; c + 16 <= n_here; c += 8) {
                    long long nr[8], nany = 0;
#pragma unroll
                    for (int j = 0; j < 8; ++j) { nr[j] = srow[c + 8 + j]; nany |= nr[j]; }
                    if (nany < 0) break;
                    __half nv[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) nv[j] = load_v1_q4_h(p, nr[j], t);
#pragma unroll
                    for (int j = 0; j < 8; ++j) fold_h2(c + j, v[j]);
#pragma unroll
                    for (int j = 0; j < 8; ++j) v[j] = nv[j];
                }
#pragma unroll
                for (int j = 0; j < 8; ++j) fold_h2(c + j, v[j]);
                c += 8;
            }
        }
        for (; c < n_here; ++c) {
            if (srow[c] < 0) continue;
            fold_h2(c, load_v1_q4_h(p, srow[c], t));
        }
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 af = __half22float2(acc2[i]);
            part_acc[((size_t) slot * G + 2 * i + 0) * HD + t] = af.x;
            part_acc[((size_t) slot * G + 2 * i + 1) * HD + t] = af.y;
        }
    }
}

// Single-pass online-softmax packed-FP16 Q4_0 prompt attention kernel (1 block per (query, kv_head)).
template <bool FUSE_EPILOGUE, bool KV_ROT>
__global__ void __launch_bounds__(THREADS, 2) qsa_prompt_attn_q4_f16_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids, const int32_t* __restrict__ steps,
    int n_kv_heads, int page_size, float scale, float* __restrict__ attn, int cap,
    const float* __restrict__ q_full = nullptr, uint16_t* __restrict__ out16 = nullptr, int64_t ld16 = 0) {
    if constexpr (G == 8 && HD == 256) {
        const int qi = (int) blockIdx.x;
        const int kvh = (int) blockIdx.y;
        const int t = (int) threadIdx.x;
        const int lane = t & 31, warp = t >> 5;
        const int n_head = n_kv_heads * G;

        const float* qm = q + (size_t) qi * (size_t) n_head * HD + (size_t) (kvh * G) * HD;
        const int32_t* idsm = ids + (size_t) qi * (size_t) cap;
        const int n_ids = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);

        __shared__ __align__(16) __half2 sq2[G][HD / 2];
        __shared__ float sp[G][CHUNK];
        __shared__ __align__(16) __half spt_h[CHUNK][G];
        __shared__ long long srow[CHUNK];
        __shared__ float s_m[G];
        __shared__ float s_l[G];
        __shared__ float s_alpha[G];

        const float2* q2_src = reinterpret_cast<const float2*>(qm);
        for (int i = t; i < G * (HD / 2); i += THREADS) {
            sq2[i / (HD / 2)][i % (HD / 2)] = __float22half2_rn(q2_src[i]);
        }
        if (t < G) {
            s_m[t] = -FLT_MAX;
            s_l[t] = 0.0f;
            s_alpha[t] = 0.0f;
        }
        float acc[G];
#pragma unroll
        for (int h = 0; h < G; ++h) acc[h] = 0.0f;

        const int hd = head_of_lane(lane);
        const __half2 zero2 = __float2half2_rn(0.0f);

        for (int c0 = 0; c0 < n_ids; c0 += CHUNK) {
            const int n_here = min(CHUNK, n_ids - c0);
            if (t < CHUNK) {
                long long r = -1;
                if (t < n_here) {
                    const int cell = idsm[c0 + t];
                    const long long page = (long long) p.page_table[cell / page_size];
                    if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
                }
                srow[t] = r;
            }
            __syncthreads();

            constexpr int NC = 4;
            for (int grp = 0; grp < 2; ++grp) {
                int cc[NC];
                bool all_ok = true;
#pragma unroll
                for (int j = 0; j < NC; ++j) {
                    cc[j] = warp + WARPS * (grp * NC + j);
                    all_ok = all_ok && cc[j] < n_here && srow[cc[j]] >= 0;
                }
                if (all_ok) {
                    __half2 kh[NC][4];
                    float dk[NC];
#pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        load8_q4_h2(p, srow[cc[j]], lane * 8, kh[j], dk[j]);
                        dk[j] *= scale;
                    }
                    float pp[NC][G];
#pragma unroll
                    for (int h = 0; h < G; ++h) {
                        const uint4 qv = *reinterpret_cast<const uint4*>(&sq2[h][lane * 4]);
                        const __half2 q0 = *reinterpret_cast<const __half2*>(&qv.x);
                        const __half2 q1 = *reinterpret_cast<const __half2*>(&qv.y);
                        const __half2 q2 = *reinterpret_cast<const __half2*>(&qv.z);
                        const __half2 q3 = *reinterpret_cast<const __half2*>(&qv.w);
#pragma unroll
                        for (int j = 0; j < NC; ++j) {
                            __half2 s2 = __hmul2(kh[j][0], q0);
                            s2 = __hfma2(kh[j][1], q1, s2);
                            s2 = __hfma2(kh[j][2], q2, s2);
                            s2 = __hfma2(kh[j][3], q3, s2);
                            pp[j][h] = __half2float(__hadd(__low2half(s2), __high2half(s2))) * dk[j];
                        }
                    }
#pragma unroll
                    for (int j = 0; j < NC; ++j) {
                        const float sj = reduce_pre75<true>(pp[j], lane);
                        if ((lane & 1) == 0 && hd < G) sp[hd][cc[j]] = sj;
                    }
                } else {
                    for (int k = 0; k < NC; ++k) {
                        const int c = cc[k];
                        if (c >= n_here || srow[c] < 0) {
                            if (lane < G) sp[lane][c] = -FLT_MAX;
                            continue;
                        }
                        __half2 kh[4];
                        float dk;
                        load8_q4_h2(p, srow[c], lane * 8, kh, dk);
                        dk *= scale;
                        float part[G];
#pragma unroll
                        for (int h = 0; h < G; ++h) {
                            const uint4 qv = *reinterpret_cast<const uint4*>(&sq2[h][lane * 4]);
                            const __half2 q0 = *reinterpret_cast<const __half2*>(&qv.x);
                            const __half2 q1 = *reinterpret_cast<const __half2*>(&qv.y);
                            const __half2 q2 = *reinterpret_cast<const __half2*>(&qv.z);
                            const __half2 q3 = *reinterpret_cast<const __half2*>(&qv.w);
                            __half2 s2 = __hmul2(kh[0], q0);
                            s2 = __hfma2(kh[1], q1, s2);
                            s2 = __hfma2(kh[2], q2, s2);
                            s2 = __hfma2(kh[3], q3, s2);
                            part[h] = __half2float(__hadd(__low2half(s2), __high2half(s2))) * dk;
                        }
                        const float s = reduce_pre75<true>(part, lane);
                        if ((lane & 1) == 0 && hd < G) sp[hd][c] = s;
                    }
                }
            }
            __syncthreads();

            for (int h = warp; h < G; h += WARPS) {
                const float a = sp[h][lane], b = sp[h][lane + 32];
                const float m_c = warp_max_x<true>(fmaxf(a, b));
                const float m_old = s_m[h];
                const float m_new = fmaxf(m_old, m_c);
                const float alpha = (m_old == -FLT_MAX) ? 0.0f : __expf(m_old - m_new);
                const float ea = (lane < n_here && srow[lane] >= 0) ? __expf(a - m_new) : 0.0f;
                const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m_new) : 0.0f;
                spt_h[lane][h] = __float2half(ea);
                spt_h[lane + 32][h] = __float2half(eb);
                const float l_c = warp_sum_x<true>(ea + eb);
                if (lane == 0) {
                    s_m[h] = m_new;
                    s_l[h] = s_l[h] * alpha + l_c;
                    s_alpha[h] = alpha;
                }
            }
            __syncthreads();

            __half2 c_acc2[4];
            c_acc2[0] = zero2; c_acc2[1] = zero2; c_acc2[2] = zero2; c_acc2[3] = zero2;
            auto fold_h2 = [&](int c, __half vh) {
                const uint4 wv = *reinterpret_cast<const uint4*>(&spt_h[c][0]);
                const __half2 v2 = __half2half2(vh);
                c_acc2[0] = __hfma2(*reinterpret_cast<const __half2*>(&wv.x), v2, c_acc2[0]);
                c_acc2[1] = __hfma2(*reinterpret_cast<const __half2*>(&wv.y), v2, c_acc2[1]);
                c_acc2[2] = __hfma2(*reinterpret_cast<const __half2*>(&wv.z), v2, c_acc2[2]);
                c_acc2[3] = __hfma2(*reinterpret_cast<const __half2*>(&wv.w), v2, c_acc2[3]);
            };
            int c = 0;
            if (c + 8 <= n_here) {
                long long r[8], any = 0;
#pragma unroll
                for (int j = 0; j < 8; ++j) { r[j] = srow[c + j]; any |= r[j]; }
                if (any >= 0) {
                    __half v[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) v[j] = load_v1_q4_h(p, r[j], t);
                    for (; c + 16 <= n_here; c += 8) {
                        long long nr[8], nany = 0;
#pragma unroll
                        for (int j = 0; j < 8; ++j) { nr[j] = srow[c + 8 + j]; nany |= nr[j]; }
                        if (nany < 0) break;
                        __half nv[8];
#pragma unroll
                        for (int j = 0; j < 8; ++j) nv[j] = load_v1_q4_h(p, nr[j], t);
#pragma unroll
                        for (int j = 0; j < 8; ++j) fold_h2(c + j, v[j]);
#pragma unroll
                        for (int j = 0; j < 8; ++j) v[j] = nv[j];
                    }
#pragma unroll
                    for (int j = 0; j < 8; ++j) fold_h2(c + j, v[j]);
                    c += 8;
                }
            }
            for (; c < n_here; ++c) {
                if (srow[c] < 0) continue;
                fold_h2(c, load_v1_q4_h(p, srow[c], t));
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 af = __half22float2(c_acc2[i]);
                acc[2 * i + 0] = fmaf(acc[2 * i + 0], s_alpha[2 * i + 0], af.x);
                acc[2 * i + 1] = fmaf(acc[2 * i + 1], s_alpha[2 * i + 1], af.y);
            }
            __syncthreads();
        }

        if constexpr (FUSE_EPILOGUE) {
            float* const s_out = reinterpret_cast<float*>(&sq2[0][0]);
            const int64_t out_stride = ld16 > 0 ? ld16 : (int64_t) n_head * HD;
            for (int hb = 0; hb < G; hb += 4) {
#pragma unroll
                for (int hi = 0; hi < 4; ++hi) {
                    const int h = hb + hi;
                    const float inv_l = s_l[h] > 0.0f ? (1.0f / s_l[h]) : 0.0f;
                    const float sc = KV_ROT ? (inv_l * 0.0625f) : inv_l;
                    s_out[hi * HD + t] = acc[h] * sc;
                }
                __syncthreads();
                if (warp < 4) {
                    const int h = hb + warp;
                    const int gh = kvh * G + h;
                    float reg[8];
#pragma unroll
                    for (int j = 0; j < 8; ++j) reg[j] = s_out[warp * HD + j * 32 + lane];
                    if constexpr (KV_ROT) {
#pragma unroll
                        for (int step = 1; step < 32; step <<= 1) {
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                const float val = reg[j];
                                const float val2 = __shfl_xor_sync(0xffffffffu, val, step, 32);
                                reg[j] = (lane & step) == 0 ? (val + val2) : (val2 - val);
                            }
                        }
#pragma unroll
                        for (int step = 1; step < 8; step <<= 1) {
#pragma unroll
                            for (int j = 0; j < 8; j += 2 * step) {
#pragma unroll
                                for (int k = 0; k < step; ++k) {
                                    const float x = reg[j + k];
                                    const float y = reg[j + k + step];
                                    reg[j + k] = x + y;
                                    reg[j + k + step] = x - y;
                                }
                            }
                        }
                    }
                    const float* qf_row = q_full + ((size_t) qi * (size_t) n_head + (size_t) gh) * (2 * HD) + HD;
                    uint16_t* dst_row = out16 + (size_t) qi * (size_t) out_stride + (size_t) gh * HD;
#pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        const int d = j * 32 + lane;
                        const float gate = qf_row[d];
                        const float gated_v = reg[j] * (1.0f / (1.0f + expf(-gate)));
                        dst_row[d] = __half_as_ushort(__float2half(gated_v));
                    }
                }
                __syncthreads();
            }
        } else {
            float* outm = attn + (size_t) qi * (size_t) n_head * HD + (size_t) (kvh * G) * HD;
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float inv_l = s_l[h] > 0.0f ? (1.0f / s_l[h]) : 0.0f;
                outm[(size_t) h * HD + t] = acc[h] * inv_l;
            }
        }
    }
}
#endif

// Multi-slot batched form of attn_chunk_kernel_pre75: query blockIdx.z attends over ps.p[blockIdx.z]
// with the exact pre75 arithmetic and accumulation order (bitwise identical to per-query attn_chunk_kernel_pre75).
template <int KV_MODE, int NC_ = 2, bool DPP_ = false>
__global__ void __launch_bounds__(THREADS) attn_chunk_slots_pre75_kernel(
    const float* q, QsaAttnLegacySlots ps, const int32_t* ids,
    const int32_t* step, int n_kv_heads, int page_size, float scale, float* part_acc,
    float* part_m, float* part_l, int n_chunks, int cap, long long scratch_stride) {
    attn_chunk_pre75_body<KV_MODE, NC_, DPP_>(q, ps.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale, part_acc,
                                              part_m, part_l, n_chunks, cap, scratch_stride);
}

template <int KV_MODE, int NC_ = 2, bool DPP_ = false>
__global__ void __launch_bounds__(THREADS) attn_chunk_slots64_pre75_kernel(
    const float* q, STRATA_ATTN_GRID_CONSTANT QsaAttnSlotPtrs64 ps, const int32_t* ids,
    const int32_t* step, int n_kv_heads, int page_size, float scale, float* part_acc,
    float* part_m, float* part_l, int n_chunks, int cap, long long stride) {
    const QsaAttnPools p = unpack_attn_slot<KV_MODE>(ps.p[blockIdx.z], ps.storage);
    attn_chunk_pre75_body<KV_MODE, NC_, DPP_>(q, p, ids, step, n_kv_heads, page_size, scale, part_acc, part_m, part_l,
                                              n_chunks, cap, stride);
}

// Graph-capturable indirect pre75 / Daily (sm_120 Blackwell default) slot pools kernel: reads pools_d[blockIdx.z]
// from device memory with bit-identical math to attn_chunk_slots_pre75_kernel.
template <int KV_MODE, int NC_ = 2, bool DPP_ = false>
__global__ void __launch_bounds__(THREADS) attn_chunk_slots_indirect_pre75_kernel(
    const float* __restrict__ q, const QsaAttnPools* __restrict__ pools_d, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ step, int n_kv_heads, int page_size, float scale, float* __restrict__ part_acc,
    float* __restrict__ part_m, float* __restrict__ part_l, int n_chunks, int cap, long long stride) {
    const QsaAttnPools p = pools_d[blockIdx.z];
    attn_chunk_pre75_body<KV_MODE, NC_, DPP_>(q, p, ids, step, n_kv_heads, page_size, scale, part_acc, part_m, part_l,
                                              n_chunks, cap, stride);
}

// Per-row batched form of attn_chunk_kernel_pre75 (STRATA_BATCH_ATTN_ROWS=1 with STRATA_ATTN_DAILY=1).
template <int KV_MODE, int NC_ = 2, bool DPP_ = false>
__global__ void __launch_bounds__(THREADS) attn_chunk_rows_pre75_kernel(
    const float* q, QsaAttnPoolsRows rows, const int32_t* ids,
    const int32_t* step, int n_kv_heads, int page_size, float scale, float* part_acc,
    float* part_m, float* part_l, int n_chunks, int cap, long long scratch_stride) {
    attn_chunk_pre75_body<KV_MODE, NC_, DPP_>(q, rows.p[blockIdx.z], ids, step, n_kv_heads, page_size, scale, part_acc,
                                              part_m, part_l, n_chunks, cap, scratch_stride);
}
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
// R9700 (gfx1201) CHUNK=128, NC=8, DPP=true pre75 chunk kernel:
// Halves part_acc R+W traffic (168 -> 84 MB), halves CTA count (1024 -> 512 = 8 CTAs/CU), halves merge loop (32 -> 16)!
template <int KV_MODE>
__global__ void __launch_bounds__(THREADS) attn_chunk_pre75_c128_r97_kernel(
    const float* __restrict__ q, QsaAttnPools p, const int32_t* __restrict__ ids,
    const int32_t* __restrict__ step, int n_kv_heads, int page_size, float scale,
    float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l,
    int n_chunks, int cap, long long scratch_stride) {
    constexpr int C128 = 128;
    constexpr int NC = 8;
    q += (size_t) blockIdx.z * (size_t) (n_kv_heads * G) * HD;
    ids += (size_t) blockIdx.z * (size_t) cap;
    step += (size_t) blockIdx.z * kStepCount;
    part_acc += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_m   += (size_t) blockIdx.z * (size_t) scratch_stride;
    part_l   += (size_t) blockIdx.z * (size_t) scratch_stride;
    __shared__ __align__(16) float sq[G][HD];
    __shared__ float sp[G][C128];
    __shared__ long long srow[C128];
    float (*const spt)[G] = reinterpret_cast<float (*)[G]>(&sq[0][0]);
    static_assert(C128 * G <= G * HD, "spt[128][G] must fit in sq[G][HD]");
    const int n_ids = __ldg(step + kStepWidth);
    const int chunk = blockIdx.x, kvh = blockIdx.y;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * C128;
    const int n_here = min(C128, n_ids - c0);
    const int slot = kvh * n_chunks + chunk;
    if (n_here <= 0) {
        if (t < G) { part_m[slot * G + t] = -FLT_MAX; part_l[slot * G + t] = 0.0f; }
        return;
    }
    for (int i = t; i < G * HD; i += THREADS) sq[i / HD][i % HD] = q[(size_t) (kvh * G) * HD + i];
    if (t < C128) {
        long long r = -1;
        if (t < n_here) {
            const int cell = ids[c0 + t];
            const long long page = (long long) p.page_table[cell / page_size];
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + (cell % page_size);
        }
        srow[t] = r;
    }
    __syncthreads();
    const int hd = head_of_lane(lane);
#pragma unroll 1
    for (int i = 0; i < C128 / WARPS; i += NC) {
        int cc[NC];
        bool all_ok = true;
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            cc[j] = warp + WARPS * (i + j);
            all_ok = all_ok && cc[j] < n_here && srow[cc[j]] >= 0;
        }
        if (all_ok) {
            float kk[NC][8];
#pragma unroll
            for (int j = 0; j < NC; ++j) load8<KV_MODE>(p, false, srow[cc[j]], lane * 8, kk[j]);
            float pp[NC][16];
#pragma unroll
            for (int h = 0; h < G; ++h) {
                const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
#pragma unroll
                for (int j = 0; j < NC; ++j)
                    pp[j][h] = kk[j][0] * qa.x + kk[j][1] * qa.y + kk[j][2] * qa.z + kk[j][3] * qa.w +
                               kk[j][4] * qb.x + kk[j][5] * qb.y + kk[j][6] * qb.z + kk[j][7] * qb.w;
            }
#pragma unroll
            for (int j = 0; j < NC; ++j) {
#pragma unroll
                for (int h = G; h < 16; ++h) pp[j][h] = 0.0f;
                const float sj = reduce12<true>(pp[j], lane);
                if ((lane & 1) == 0 && hd < G) sp[hd][cc[j]] = sj * scale;
            }
        } else {
            for (int k = 0; k < NC; ++k) {
                const int c = cc[k];
                if (c >= n_here || srow[c] < 0) {
                    if (lane < G) sp[lane][c] = -FLT_MAX;
                    continue;
                }
                float k8[8];
                load8<KV_MODE>(p, false, srow[c], lane * 8, k8);
                float part[16];
#pragma unroll
                for (int h = 0; h < G; ++h) {
                    const float4 qa = *reinterpret_cast<const float4*>(&sq[h][lane * 8]);
                    const float4 qb = *reinterpret_cast<const float4*>(&sq[h][lane * 8 + 4]);
                    part[h] = k8[0] * qa.x + k8[1] * qa.y + k8[2] * qa.z + k8[3] * qa.w +
                              k8[4] * qb.x + k8[5] * qb.y + k8[6] * qb.z + k8[7] * qb.w;
                }
#pragma unroll
                for (int h = G; h < 16; ++h) part[h] = 0.0f;
                const float s = reduce12<true>(part, lane);
                if ((lane & 1) == 0 && hd < G) sp[hd][c] = s * scale;
            }
        }
    }
    __syncthreads();
    for (int h = warp; h < G; h += WARPS) {
        const float a = sp[h][lane], b = sp[h][lane + 32], c = sp[h][lane + 64], d = sp[h][lane + 96];
        const float m = warp_max_x<true>(fmaxf(fmaxf(a, b), fmaxf(c, d)));
        const float ea = (lane      < n_here && srow[lane]      >= 0) ? __expf(a - m) : 0.0f;
        const float eb = (lane + 32 < n_here && srow[lane + 32] >= 0) ? __expf(b - m) : 0.0f;
        const float ec = (lane + 64 < n_here && srow[lane + 64] >= 0) ? __expf(c - m) : 0.0f;
        const float ed = (lane + 96 < n_here && srow[lane + 96] >= 0) ? __expf(d - m) : 0.0f;
        spt[lane][h] = ea; spt[lane + 32][h] = eb; spt[lane + 64][h] = ec; spt[lane + 96][h] = ed;
        const float l = warp_sum_x<true>((ea + eb) + (ec + ed));
        if (lane == 0) { part_m[slot * G + h] = m; part_l[slot * G + h] = l; }
    }
    __syncthreads();
    float acc[G];
#pragma unroll
    for (int h = 0; h < G; ++h) acc[h] = 0.0f;
    const auto fold = [&](int c, float v) { fold_cell<G>(acc, spt[c], v); };
    int c = 0;
    for (; c + 4 <= n_here; c += 4) {
        const long long r0 = srow[c], r1 = srow[c + 1], r2 = srow[c + 2], r3 = srow[c + 3];
        if ((r0 | r1 | r2 | r3) < 0) break;
        const float v0 = load_v1<KV_MODE>(p, r0, t), v1 = load_v1<KV_MODE>(p, r1, t);
        const float v2 = load_v1<KV_MODE>(p, r2, t), v3 = load_v1<KV_MODE>(p, r3, t);
        fold(c, v0); fold(c + 1, v1); fold(c + 2, v2); fold(c + 3, v3);
    }
    for (; c < n_here; ++c) {
        if (srow[c] < 0) continue;
        fold(c, load_v1<KV_MODE>(p, srow[c], t));
    }
#pragma unroll
    for (int h = 0; h < G; ++h) part_acc[((size_t) slot * G + h) * HD + t] = acc[h];
}
#endif
#endif  // STRATA_ATTN_PRE75_BUILT
