// dflash2: the tail public API - df2_gather_2br_rows, df2_mtp_qsa_sparse_ids, df2_attention_bf16_sparse, df2_eagle_gather_quant and df2_eagle_inject.

#pragma once


void df2_gather_2br_rows(const float* fn, int n_prefix, int m, int N, float* out, void* stream) {
    gather_2br_rows_kernel<<<dim3((unsigned) (2 * m)), 256, 0, (cudaStream_t) stream>>>(fn, n_prefix, m, N, out);
    check("gather_2br_rows");
}

void df2_mtp_qsa_sparse_ids(int32_t* steps, int n, const int32_t* qsa_sel_row, int sel_cap,
                            int max_sparse, int local_win, int32_t* ids, int64_t ids_stride,
                            const int32_t* floor_cell, void* stream) {
    mtp_qsa_sparse_ids_kernel<<<dim3(1u, (unsigned) n), 256, 0, (cudaStream_t) stream>>>(
        steps, qsa_sel_row, sel_cap, max_sparse, local_win, ids, (long long) ids_stride, floor_cell);
    check("mtp_qsa_sparse_ids");
}

void df2_attention_bf16_sparse(const float* q, const uint16_t* kring, const uint16_t* vring,
                               const uint16_t* kpool, const uint16_t* vpool, int pool_cap,
                               const int32_t* sparse_slots, const int32_t* n_long_ptr, int local_keep,
                               const float* kdraft, const float* vdraft, const int32_t* n_draft_kv_ptr,
                               const float* kblk, const float* vblk, const int32_t* anchor_pos,
                               int ring_slots, int window, int q_heads, int kv_heads,
                               float* part, void* xq, float* xd, void* stream,
                               const int64_t* tag, const int32_t* epoch, bool causal, int n_branches) {
#if defined(__HIP_PLATFORM_AMD__)
    const int groups = q_heads / 4;
    if (q_heads < 4 || q_heads % 4 || kv_heads < 1 || groups % kv_heads || n_branches < 1 || n_branches > 2)
        throw std::invalid_argument("df2_attention_bf16_sparse: invalid head geometry");
    const int groups_per_kv = groups / kv_heads;
    const dim3 grid(groups, kDf2MaxChunks, (unsigned) n_branches);
    cudaStream_t st = (cudaStream_t) stream;
    attn_part_wmma_gfx12_sparse_kernel<<<grid, 128, 0, st>>>(
        q, kring, vring, kpool, vpool, pool_cap, sparse_slots, n_long_ptr, local_keep,
        kdraft, vdraft, n_draft_kv_ptr, kblk, vblk, anchor_pos, ring_slots, window, kv_heads, groups_per_kv,
        part, tag, epoch, causal);
    check("attn_part_wmma_gfx12_sparse");
    attn_merge_sparse_kernel<<<dim3((unsigned) (groups * 32), (unsigned) n_branches), dim3(HD), 0, st>>>(
        part, anchor_pos, n_long_ptr, local_keep, n_draft_kv_ptr, window, static_cast<int8_t*>(xq), xd);
    check("attn_merge_sparse");
#else
    (void) kpool; (void) vpool; (void) pool_cap; (void) sparse_slots; (void) n_long_ptr; (void) local_keep;
    (void) kdraft; (void) vdraft; (void) n_draft_kv_ptr; (void) n_branches;
    df2_attention_bf16(q, kring, vring, kblk, vblk, anchor_pos, ring_slots, window, q_heads, kv_heads, part, xq, xd, stream, tag, epoch, causal);
#endif
}

void df2_eagle_gather_quant(const float* fn, const int32_t* src_row0_ptr, const int32_t* n_prefix_ptr, int N,
                            void* xq, float* xd, void* stream) {
    eagle_gather_quant_kernel<<<dim3((unsigned) ((N / 32 + 7) / 8), 4u), 256, 0, (cudaStream_t) stream>>>(
        fn, src_row0_ptr, n_prefix_ptr, N, static_cast<int8_t*>(xq), xd);
    check("eagle_gather_quant");
}

void df2_eagle_inject(float* h, const float* feat, const int32_t* n_prefix_ptr, int N, void* stream) {
    eagle_inject_kernel<<<dim3((unsigned) ((N + 255) / 256), 4u), 256, 0, (cudaStream_t) stream>>>(
        h, feat, n_prefix_ptr, N);
    check("eagle_inject");
}

#if !defined(__HIPCC__)
namespace {

__device__ __forceinline__ float df2_ld_fp16_b2(const uint8_t* p) {
    const uint16_t bits = __ldg(reinterpret_cast<const uint16_t*>(p));
    return __half2float(__ushort_as_half(bits));
}

__device__ __forceinline__ void df2_cp_async16(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(dst), "l"(gmem_src));
#else
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}

__device__ __forceinline__ void df2_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N_WAIT>
__device__ __forceinline__ void df2_cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" : : "n"(N_WAIT) : "memory");
#endif
}

__device__ __forceinline__ void df2_head_mma_s8_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                         uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void) d; (void) a0; (void) a1; (void) a2; (void) a3; (void) b0; (void) b1;
#endif
}

__global__ void df2_head_repack_q8_0_kernel(const uint8_t* __restrict__ w_q8, const int32_t* __restrict__ row_ids,
                                            int n_rows, int n_in, int8_t* __restrict__ out_i8,
                                            float* __restrict__ out_sc) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = (int) blockIdx.x * 8 + warp;
    if (r >= n_rows) return;
    const int src_r = row_ids ? row_ids[r] : r;
    const int nb = n_in >> 5;
    const uint8_t* rptr = w_q8 + (size_t) src_r * (size_t) nb * 34u;
    float amax = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = rptr + (size_t) b * 34u;
        const float d = fabsf(df2_ld_fp16_b2(blk));
        amax = fmaxf(amax, d * fabsf((float) reinterpret_cast<const int8_t*>(blk + 2)[lane]));
    }
    amax = df2_wave_max(amax);
    const float sc = isfinite(amax) ? (amax / 127.0f) : 0.0f;
    const float inv = (amax > 0.0f && isfinite(amax)) ? (127.0f / amax) : 0.0f;
    if (lane == 0) out_sc[r] = sc;
    int8_t* dst = out_i8 + (size_t) r * (size_t) n_in;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = rptr + (size_t) b * 34u;
        const float v = df2_ld_fp16_b2(blk) * (float) reinterpret_cast<const int8_t*>(blk + 2)[lane];
        dst[b * 32 + lane] = (int8_t) ((inv > 0.0f) ? max(-127, min(127, __float2int_rn(v * inv))) : 0);
    }
}

__global__ void df2_head_repack_q4_0_kernel(const uint8_t* __restrict__ w_q4, const int32_t* __restrict__ row_ids,
                                            int n_rows, int n_in, int8_t* __restrict__ out_i8,
                                            float* __restrict__ out_sc) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = (int) blockIdx.x * 8 + warp;
    if (r >= n_rows) return;
    const int src_r = row_ids ? row_ids[r] : r;
    const int nb = n_in >> 5;
    const uint8_t* rptr = w_q4 + (size_t) src_r * (size_t) nb * 18u;
    float amax = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = rptr + (size_t) b * 18u;
        const float d = fabsf(df2_ld_fp16_b2(blk));
        const uint8_t byte = __ldg(blk + 2 + (lane & 15));
        const int q = (lane < 16) ? ((int) (byte & 0x0Fu) - 8) : ((int) (byte >> 4) - 8);
        amax = fmaxf(amax, d * fabsf((float) q));
    }
    amax = df2_wave_max(amax);
    const float sc = isfinite(amax) ? (amax / 127.0f) : 0.0f;
    const float inv = (amax > 0.0f && isfinite(amax)) ? (127.0f / amax) : 0.0f;
    if (lane == 0) out_sc[r] = sc;
    int8_t* dst = out_i8 + (size_t) r * (size_t) n_in;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = rptr + (size_t) b * 18u;
        const float d = df2_ld_fp16_b2(blk);
        const uint8_t byte = __ldg(blk + 2 + (lane & 15));
        const int q = (lane < 16) ? ((int) (byte & 0x0Fu) - 8) : ((int) (byte >> 4) - 8);
        dst[b * 32 + lane] = (int8_t) ((inv > 0.0f) ? max(-127, min(127, __float2int_rn(d * (float) q * inv))) : 0);
    }
}

__global__ void df2_head_repack_q6_k_kernel(const uint8_t* __restrict__ w_q6k, const int32_t* __restrict__ row_ids,
                                            int n_rows, int n_in, int8_t* __restrict__ out_i8,
                                            float* __restrict__ out_sc) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int r = (int) blockIdx.x * 8 + warp;
    if (r >= n_rows) return;
    const int src_r = row_ids ? row_ids[r] : r;
    const int nsb = n_in >> 8;
    const uint8_t* rptr = w_q6k + (size_t) src_r * (size_t) nsb * 210u;
    float amax = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = rptr + (size_t) sb * 210u;
        const float d = df2_ld_fp16_b2(blk + 208);
        const int8_t* sc_p = reinterpret_cast<const int8_t*>(blk + 192);
        const uint8_t* ql_p = blk;
        const uint8_t* qh_p = blk + 128;
        for (int n = 0; n < 2; ++n) {
            const uint8_t* ql = ql_p + n * 64;
            const uint8_t* qh = qh_p + n * 32;
            const int8_t* sc = sc_p + n * 8;
            const int is = lane >> 4;
            const int q1 = (int) ((ql[lane] & 0xFu) | (((qh[lane] >> 0) & 3u) << 4)) - 32;
            const int q2 = (int) ((ql[lane + 32] & 0xFu) | (((qh[lane] >> 2) & 3u) << 4)) - 32;
            const int q3 = (int) ((ql[lane] >> 4) | (((qh[lane] >> 4) & 3u) << 4)) - 32;
            const int q4 = (int) ((ql[lane + 32] >> 4) | (((qh[lane] >> 6) & 3u) << 4)) - 32;
            amax = fmaxf(amax, fabsf(d * (float) sc[is + 0] * (float) q1));
            amax = fmaxf(amax, fabsf(d * (float) sc[is + 2] * (float) q2));
            amax = fmaxf(amax, fabsf(d * (float) sc[is + 4] * (float) q3));
            amax = fmaxf(amax, fabsf(d * (float) sc[is + 6] * (float) q4));
        }
    }
    amax = df2_wave_max(amax);
    const float sc_out = isfinite(amax) ? (amax / 127.0f) : 0.0f;
    const float inv = (amax > 0.0f && isfinite(amax)) ? (127.0f / amax) : 0.0f;
    if (lane == 0) out_sc[r] = sc_out;
    int8_t* dst = out_i8 + (size_t) r * (size_t) n_in;
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = rptr + (size_t) sb * 210u;
        const float d = df2_ld_fp16_b2(blk + 208);
        const int8_t* sc_p = reinterpret_cast<const int8_t*>(blk + 192);
        const uint8_t* ql_p = blk;
        const uint8_t* qh_p = blk + 128;
        for (int n = 0; n < 2; ++n) {
            const uint8_t* ql = ql_p + n * 64;
            const uint8_t* qh = qh_p + n * 32;
            const int8_t* sc = sc_p + n * 8;
            const int is = lane >> 4;
            const int q1 = (int) ((ql[lane] & 0xFu) | (((qh[lane] >> 0) & 3u) << 4)) - 32;
            const int q2 = (int) ((ql[lane + 32] & 0xFu) | (((qh[lane] >> 2) & 3u) << 4)) - 32;
            const int q3 = (int) ((ql[lane] >> 4) | (((qh[lane] >> 4) & 3u) << 4)) - 32;
            const int q4 = (int) ((ql[lane + 32] >> 4) | (((qh[lane] >> 6) & 3u) << 4)) - 32;
            int8_t* o = dst + sb * 256 + n * 128;
            o[lane + 0]  = (int8_t) ((inv > 0.0f) ? max(-127, min(127, __float2int_rn(d * (float) sc[is + 0] * (float) q1 * inv))) : 0);
            o[lane + 32] = (int8_t) ((inv > 0.0f) ? max(-127, min(127, __float2int_rn(d * (float) sc[is + 2] * (float) q2 * inv))) : 0);
            o[lane + 64] = (int8_t) ((inv > 0.0f) ? max(-127, min(127, __float2int_rn(d * (float) sc[is + 4] * (float) q3 * inv))) : 0);
            o[lane + 96] = (int8_t) ((inv > 0.0f) ? max(-127, min(127, __float2int_rn(d * (float) sc[is + 6] * (float) q4 * inv))) : 0);
        }
    }
}

__global__ void df2_head_quant_x_kernel(const float* __restrict__ fn_rows, int n_in, int ndraft,
                                        int8_t* __restrict__ x_i8, float* __restrict__ x_sc) {
    const int r = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float sm[8];
    const float* src = fn_rows + (size_t) r * (size_t) n_in;
    float amax = 0.0f;
    for (int i = tid; i < n_in; i += 256) amax = fmaxf(amax, fabsf(src[i]));
    amax = df2_wave_max(amax);
    if (lane == 0) sm[warp] = amax;
    __syncthreads();
    if (warp == 0) {
        amax = (lane < 8) ? sm[lane] : 0.0f;
        amax = df2_wave_max(amax);
        if (lane == 0) {
            sm[0] = amax;
            x_sc[r] = isfinite(amax) ? (amax / 127.0f) : 0.0f;
        }
    }
    __syncthreads();
    const float row_amax = sm[0];
    const float inv = (row_amax > 0.0f && isfinite(row_amax)) ? (127.0f / row_amax) : 0.0f;
    int8_t* dst = x_i8 + (size_t) r * (size_t) n_in;
    for (int i = tid; i < n_in; i += 256) {
        dst[i] = (int8_t) ((inv > 0.0f) ? max(-127, min(127, __float2int_rn(src[i] * inv))) : 0);
    }
    pdl_trigger();
}

// Fused 64-row/CTA INT8 MMA (m16n8k32) + direct SMEM top-16 producer (0 global FP32 logits writes!)
__global__ void __launch_bounds__(128) df2_head_i8_mma_top16_stage1_kernel(
    const int8_t* __restrict__ w_i8, const float* __restrict__ w_sc, const int32_t* __restrict__ idx_map,
    int max_rows, const int32_t* __restrict__ n_rows_dev,
    const int8_t* x_i8_, const float* x_sc_, int n_in, int ndraft, int n_blocks,
    float* __restrict__ out_vals, int32_t* __restrict__ out_toks) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BM = 64;
    constexpr int BK = 64;
    const int blk = (int) blockIdx.x;
    const int r_base = blk * BM;
    const int n_rows = n_rows_dev ? min(max_rows, __ldg(n_rows_dev)) : max_rows;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (r_base >= n_rows) {
        if (tid < 16) {
            for (int c = 0; c < ndraft; ++c) {
                const size_t off = ((size_t) c * (size_t) n_blocks + (size_t) blk) * 16u + (size_t) tid;
                out_vals[off] = -FLT_MAX;
                out_toks[off] = 0;
            }
        }
        return;
    }

    __shared__ alignas(16) int8_t s_w[2][BM][BK];
    __shared__ alignas(16) int8_t s_x[8][BK];
    __shared__ float s_wsc[BM];
    __shared__ float s_xsc[8];
    __shared__ int32_t s_tok[BM];
    __shared__ float s_scores[7][BM];

    if (tid < BM) {
        const int r = r_base + tid;
        const bool ok = (r < n_rows);
        s_wsc[tid] = ok ? __ldg(w_sc + r) : 0.0f;
        s_tok[tid] = ok ? (idx_map ? __ldg(idx_map + r) : r) : 0;
    }
    auto stage_w = [&](int st, int k0) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 128;
            const int r_loc = idx >> 2;
            const int c16 = (idx & 3) << 4;
            const int r_glb = r_base + r_loc;
            if (r_glb < n_rows) {
                df2_cp_async16(&s_w[st][r_loc][c16], w_i8 + (size_t) r_glb * (size_t) n_in + k0 + c16);
            } else {
                *reinterpret_cast<uint4*>(&s_w[st][r_loc][c16]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        df2_cp_async_commit();
    };
    stage_w(0, 0);

    pdl_wait();
    const int8_t* DF2_PDL_RESTRICT x_i8 = x_i8_;
    const float* DF2_PDL_RESTRICT x_sc = x_sc_;
    if (tid < 8) s_xsc[tid] = (tid < ndraft) ? x_sc[tid] : 0.0f;

    int32_t acc[4] = {0, 0, 0, 0};
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int wr0 = warp * 16 + g;
    const int wr1 = wr0 + 8;
    int cur = 0;
    for (int k0 = 0; k0 < n_in; k0 += BK) {
        const int nxt = cur ^ 1;
        const bool has_next = (k0 + BK < n_in);
        if (has_next) stage_w(nxt, k0 + BK);

        if (tid < 32) {   // 8 rows x 4 uint4s = 32 x 16B
            const int xr = tid >> 2;
            const int c16 = (tid & 3) << 4;
            if (xr < ndraft) {
                *reinterpret_cast<uint4*>(&s_x[xr][c16]) =
                    *reinterpret_cast<const uint4*>(x_i8 + (size_t) xr * (size_t) n_in + k0 + c16);
            } else {
                *reinterpret_cast<uint4*>(&s_x[xr][c16]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (has_next) df2_cp_async_wait<1>();
        else df2_cp_async_wait<0>();
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int koff = ks * 32;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_w[cur][wr0][koff + tig * 4]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_w[cur][wr0][koff + 16 + tig * 4]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_w[cur][wr1][koff + tig * 4]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_w[cur][wr1][koff + 16 + tig * 4]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_x[g][koff + tig * 4]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_x[g][koff + 16 + tig * 4]);
            df2_head_mma_s8_m16n8k32(acc, a0, a1, a2, a3, b0, b1);
        }
        __syncthreads();
        cur = nxt;
    }

    const int c0 = 2 * tig;
    const int c1 = c0 + 1;
    const bool v0 = (r_base + wr0 < n_rows);
    const bool v1 = (r_base + wr1 < n_rows);
    if (c0 < ndraft) {
        s_scores[c0][wr0] = v0 ? ((float) acc[0] * (s_wsc[wr0] * s_xsc[c0])) : -FLT_MAX;
        s_scores[c0][wr1] = v1 ? ((float) acc[2] * (s_wsc[wr1] * s_xsc[c0])) : -FLT_MAX;
    }
    if (c1 < ndraft) {
        s_scores[c1][wr0] = v0 ? ((float) acc[1] * (s_wsc[wr0] * s_xsc[c1])) : -FLT_MAX;
        s_scores[c1][wr1] = v1 ? ((float) acc[3] * (s_wsc[wr1] * s_xsc[c1])) : -FLT_MAX;
    }
    __syncthreads();

    // Per-column warp top-8 over 64 rows in registers (2 rows per lane, 0 global logits traffic!)
    constexpr int K_S1 = 8;
    for (int c = warp; c < ndraft; c += 4) {
        float v_a = s_scores[c][lane];
        int t_a = s_tok[lane];
        float v_b = s_scores[c][lane + 32];
        int t_b = s_tok[lane + 32];
        const size_t base_off = ((size_t) c * (size_t) n_blocks + (size_t) blk) * (size_t) K_S1;
        for (int k = 0; k < K_S1; ++k) {
            float bv = v_a;
            int bt = t_a;
            int bp = lane;
            if (v_b > bv || (v_b == bv && t_b < bt)) { bv = v_b; bt = t_b; bp = lane + 32; }
            df2_topk_step3<16>(bv, bt, bp);
            df2_topk_step3<8>(bv, bt, bp);
            df2_topk_step3<4>(bv, bt, bp);
            df2_topk_step3<2>(bv, bt, bp);
            df2_topk_step3<1>(bv, bt, bp);
            if (lane == 0) {
                out_vals[base_off + k] = bv;
                out_toks[base_off + k] = bt;
            }
            if (bp == lane) v_a = -FLT_MAX;
            else if (bp == lane + 32) v_b = -FLT_MAX;
        }
    }
#endif
}

__global__ void __launch_bounds__(256) df2_head_top16_merge_kernel(
    const float* __restrict__ in_vals, const int32_t* __restrict__ in_toks,
    int n_blocks, float* __restrict__ top_val, int32_t* __restrict__ top_tok) {
    constexpr int K_S1 = 8;
    const int c = (int) blockIdx.x;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int total = n_blocks * K_S1;
    const float* vals = in_vals + (size_t) c * (size_t) total;
    const int32_t* toks = in_toks + (size_t) c * (size_t) total;

    __shared__ float sw_v[8];
    __shared__ int32_t sw_t[8];
    __shared__ int32_t sw_p[8];

    // Fast register-resident path for <= 4096 candidates (<= 16 items/thread, covers <= 32K shortlist with ZERO repeat GMEM reads!)
    constexpr int kMaxReg = 16;
    if (total <= 256 * kMaxReg) {
        float rv[kMaxReg];
        int32_t rt[kMaxReg];
#pragma unroll
        for (int j = 0; j < kMaxReg; ++j) {
            const int idx = tid + j * 256;
            rv[j] = (idx < total) ? vals[idx] : -FLT_MAX;
            rt[j] = (idx < total) ? toks[idx] : 0x7fffffff;
        }
        for (int k = 0; k < 16; ++k) {
            float bv = -FLT_MAX;
            int bt = 0x7fffffff;
            int bj = -1;
#pragma unroll
            for (int j = 0; j < kMaxReg; ++j) {
                if (rv[j] > bv || (rv[j] == bv && rt[j] < bt)) { bv = rv[j]; bt = rt[j]; bj = j; }
            }
            int bp = (bj >= 0) ? (tid + bj * 256) : -1;
            df2_topk_step3<16>(bv, bt, bp);
            df2_topk_step3<8>(bv, bt, bp);
            df2_topk_step3<4>(bv, bt, bp);
            df2_topk_step3<2>(bv, bt, bp);
            df2_topk_step3<1>(bv, bt, bp);
            if (lane == 0) { sw_v[warp] = bv; sw_t[warp] = bt; sw_p[warp] = bp; }
            __syncthreads();
            if (warp == 0) {
                float gv = (lane < 8) ? sw_v[lane] : -FLT_MAX;
                int gt = (lane < 8) ? sw_t[lane] : 0x7fffffff;
                int gp = (lane < 8) ? sw_p[lane] : -1;
                df2_topk_step3<4>(gv, gt, gp);
                df2_topk_step3<2>(gv, gt, gp);
                df2_topk_step3<1>(gv, gt, gp);
                if (lane == 0) {
                    sw_p[0] = gp;
                    top_val[c * 16 + k] = gv;
                    top_tok[c * 16 + k] = (gp >= 0) ? gt : 0;
                }
            }
            __syncthreads();
            const int win_p = sw_p[0];
            if (win_p >= 0 && (win_p & 255) == tid) {
                const int wj = win_p >> 8;
                if (wj >= 0 && wj < kMaxReg) rv[wj] = -FLT_MAX;
            }
        }
        return;
    }

    __shared__ int32_t s_picked[16];
    for (int k = 0; k < 16; ++k) {
        float bv = -FLT_MAX;
        int bt = 0x7fffffff;
        int bp = -1;
        for (int i = tid; i < total; i += 256) {
            bool skip = false;
            for (int j = 0; j < k; ++j) if (s_picked[j] == i) { skip = true; break; }
            if (skip) continue;
            const float v = vals[i];
            const int t = toks[i];
            if (v > bv || (v == bv && t < bt)) { bv = v; bt = t; bp = i; }
        }
        df2_topk_step3<16>(bv, bt, bp);
        df2_topk_step3<8>(bv, bt, bp);
        df2_topk_step3<4>(bv, bt, bp);
        df2_topk_step3<2>(bv, bt, bp);
        df2_topk_step3<1>(bv, bt, bp);
        if (lane == 0) { sw_v[warp] = bv; sw_t[warp] = bt; sw_p[warp] = bp; }
        __syncthreads();
        if (warp == 0) {
            float gv = (lane < 8) ? sw_v[lane] : -FLT_MAX;
            int gt = (lane < 8) ? sw_t[lane] : 0x7fffffff;
            int gp = (lane < 8) ? sw_p[lane] : -1;
            df2_topk_step3<4>(gv, gt, gp);
            df2_topk_step3<2>(gv, gt, gp);
            df2_topk_step3<1>(gv, gt, gp);
            if (lane == 0) {
                s_picked[k] = gp;
                top_val[c * 16 + k] = gv;
                top_tok[c * 16 + k] = (gp >= 0) ? gt : 0;
            }
        }
        __syncthreads();
    }
}

}  // namespace
#endif

bool df2_head_repack_i8(int head_type, const void* head_w, const int32_t* row_ids, int n_rows, int n_in,
                        int8_t* out_i8, float* out_sc, void* stream) {
#if !defined(__HIPCC__)
    if (!head_w || !out_i8 || !out_sc || n_rows <= 0 || n_in <= 0 || (n_in % 64) != 0) return false;
    if (head_type != 2 && head_type != 8 && head_type != 14) return false;
    if (head_type == 14 && (n_in % 256) != 0) return false;
    const unsigned grid = (unsigned) ((n_rows + 7) / 8);
    cudaStream_t st = (cudaStream_t) stream;
    if (head_type == 8) {
        df2_head_repack_q8_0_kernel<<<grid, 256, 0, st>>>(static_cast<const uint8_t*>(head_w), row_ids, n_rows, n_in, out_i8, out_sc);
    } else if (head_type == 2) {
        df2_head_repack_q4_0_kernel<<<grid, 256, 0, st>>>(static_cast<const uint8_t*>(head_w), row_ids, n_rows, n_in, out_i8, out_sc);
    } else {
        df2_head_repack_q6_k_kernel<<<grid, 256, 0, st>>>(static_cast<const uint8_t*>(head_w), row_ids, n_rows, n_in, out_i8, out_sc);
    }
    return cudaGetLastError() == cudaSuccess;
#else
    (void) head_type; (void) head_w; (void) row_ids; (void) n_rows; (void) n_in; (void) out_i8; (void) out_sc; (void) stream;
    return false;
#endif
}

bool df2_head_i8_mma_topk(const int8_t* w_i8, const float* w_sc, const int32_t* idx_map,
                          int max_rows, const int32_t* n_rows_dev,
                          const float* fn_rows, int n_in, int ndraft,
                          uint32_t* scratch, float* top_val, int32_t* top_tok, void* stream) {
#if !defined(__HIPCC__)
    if (!w_i8 || !w_sc || !fn_rows || !scratch || !top_val || !top_tok) return false;
    if (max_rows <= 0 || n_in <= 0 || (n_in % 64) != 0 || ndraft < 1 || ndraft > 7) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    static strata::core::PerDeviceFlag<> sm80_ok;
    const bool ok = sm80_ok.get(dev, [](int d) {
        int maj = 0;
        cudaFuncAttributes fa{};
        const bool good = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, d) == cudaSuccess &&
                          maj >= 8 &&
                          cudaFuncGetAttributes(&fa, df2_head_i8_mma_top16_stage1_kernel) == cudaSuccess &&
                          fa.binaryVersion >= 80 && fa.ptxVersion >= 80;
        if (!good) (void) cudaGetLastError();
        return good;
    });
    if (!ok) return false;
    const int n_blocks = (max_rows + 63) / 64;
    if (n_blocks > 4096) return false;
    // Layout inside caller's `topscratch_` (>= kDrafts * 4096 * 16 * 2 words = 3.5 MiB for 7 drafts):
    //   [0 .. ndraft*n_blocks*16 floats): stage1 values
    //   [next ndraft*n_blocks*16 int32s): stage1 tokens
    //   [next aligned 256B]: x_i8[8][n_in] + x_sc[8]
    const size_t blk_elems = (size_t) ndraft * (size_t) n_blocks * 16u;
    float* s1_vals = reinterpret_cast<float*>(scratch);
    int32_t* s1_toks = reinterpret_cast<int32_t*>(s1_vals + blk_elems);
    uint8_t* x_base = reinterpret_cast<uint8_t*>(((uintptr_t) (s1_toks + blk_elems) + 255u) & ~uintptr_t(255u));
    int8_t* x_i8 = reinterpret_cast<int8_t*>(x_base);
    float* x_sc = reinterpret_cast<float*>(x_base + (((size_t) 8 * (size_t) n_in + 255u) & ~size_t(255u)));
    cudaStream_t st = (cudaStream_t) stream;
    launch_pdl(df2_head_quant_x_kernel, dim3((unsigned) ndraft), dim3(256), 0, st, fn_rows, n_in, ndraft, x_i8, x_sc);
    launch_pdl(df2_head_i8_mma_top16_stage1_kernel, dim3((unsigned) n_blocks), dim3(128), 0, st,
               w_i8, w_sc, idx_map, max_rows, n_rows_dev, x_i8, x_sc, n_in, ndraft, n_blocks, s1_vals, s1_toks);
    df2_head_top16_merge_kernel<<<dim3((unsigned) ndraft), 256, 0, st>>>(s1_vals, s1_toks, n_blocks, top_val, top_tok);
    return cudaGetLastError() == cudaSuccess;
#else
    (void) w_i8; (void) w_sc; (void) idx_map; (void) max_rows; (void) n_rows_dev; (void) fn_rows;
    (void) n_in; (void) ndraft; (void) scratch; (void) top_val; (void) top_tok; (void) stream;
    return false;
#endif
}

