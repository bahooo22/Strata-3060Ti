// kernels: kernels_mxfp4_grouped.cuh - part 11 of the kernels split. grouped mxfp4 experts, fwht64 q8_1 quant, sk gemv
__global__ void __launch_bounds__(64, 8) k_mxfp4_w2_tc_grouped(
    const __nv_bfloat16* __restrict__ inter_in,
    const GpuExpertGroup* __restrict__ groups,
    const int32_t* __restrict__ group_tok_ids,
    const float* __restrict__ group_weights,
    float* __restrict__ latent_accum,
    int latent_dim, int inter_dim) {
#if !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH_FEAT_SM120_ALL)
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int row0 = blockIdx.x * 32;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int cnt  = grp.count;
    if (row0 >= latent_dim || cnt <= 0) return;

    __shared__ int32_t s_toks[64];
    __shared__ float s_wts[64];
    if (tid < cnt) {
        s_toks[tid] = group_tok_ids[grp.tok_offset + tid];
        s_wts[tid]  = group_weights[grp.tok_offset + tid];
    }
    __syncthreads();

    __shared__ uint8_t s_A_q[16][32];
    __shared__ uint8_t s_A_sc[16];
    __shared__ uint8_t s_W_q[32][32];
    __shared__ uint8_t s_W_sc[32];

    const int g      = lane >> 2;
    const int tig    = lane & 3;
    const int lm     = lane >> 3;
    const int l8     = lane & 7;
    const int tidx_a = g + (tig & 1) * 8;
    const int n_blocks = inter_dim >> 5;

    for (int t0 = 0; t0 < cnt; t0 += 16) {
        const int tc = (cnt - t0 < 16) ? (cnt - t0) : 16;
        float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};

        for (int blk = 0; blk < n_blocks; ++blk) {
            {
                const int r = tid >> 2;
                const int ql = tid & 3;
                float f[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                float amax = 0.0f;
                if (r < tc) {
                    const uint4 v = __ldg(reinterpret_cast<const uint4*>(
                        inter_in + (int64_t)(grp.tok_offset + t0 + r) * inter_dim + blk * 32 + ql * 8));
                    float2 p0 = nc_bf162_to_f32x2_dev(v.x);
                    float2 p1 = nc_bf162_to_f32x2_dev(v.y);
                    float2 p2 = nc_bf162_to_f32x2_dev(v.z);
                    float2 p3 = nc_bf162_to_f32x2_dev(v.w);
                    f[0] = p0.x; f[1] = p0.y; f[2] = p1.x; f[3] = p1.y;
                    f[4] = p2.x; f[5] = p2.y; f[6] = p3.x; f[7] = p3.y;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) amax = fmaxf(amax, fabsf(f[i]));
                }
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                uint8_t ue8 = 1u;
                float inv = 0.0f;
                nc_amax_to_ue8m0(amax, ue8, inv);
                if (ql == 0) s_A_sc[r] = ue8;
                *reinterpret_cast<uint2*>(&s_A_q[r][ql * 8]) = make_uint2(
                    nc_pack_e4m3x4(f[0] * inv, f[1] * inv, f[2] * inv, f[3] * inv),
                    nc_pack_e4m3x4(f[4] * inv, f[5] * inv, f[6] * inv, f[7] * inv));
            }
            {
                const int rr = tid >> 1;
                const int half = tid & 1;
                const int gr = row0 + rr;
                if (gr < latent_dim) {
                    if (half == 0) s_W_sc[rr] = __ldg(grp.w2_scale + (int64_t)gr * n_blocks + blk);
                    const uint8_t* wp = grp.w2_packed + (int64_t)gr * (inter_dim >> 1) + blk * 16 + half * 8;
                    const uint2 w2 = *reinterpret_cast<const uint2*>(wp);
                    const uint32_t ww[2] = {w2.x, w2.y};
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        uint32_t p = ww[u];
                        uint32_t out0 = (uint32_t)nc_e2m1_to_e4m3_u8(p) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 4) << 8) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 8) << 16) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 12) << 24);
                        uint32_t out1 = (uint32_t)nc_e2m1_to_e4m3_u8(p >> 16) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 20) << 8) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 24) << 16) |
                                        ((uint32_t)nc_e2m1_to_e4m3_u8(p >> 28) << 24);
                        *reinterpret_cast<uint2*>(&s_W_q[rr][half * 16 + u * 8]) = make_uint2(out0, out1);
                    }
                } else {
                    if (half == 0) s_W_sc[rr] = 1u;
                    *reinterpret_cast<uint4*>(&s_W_q[rr][half * 16]) = make_uint4(0, 0, 0, 0);
                }
            }
            __syncthreads();

            uint32_t a[4], bq[4];
            nc_ldsm4(a,  &s_W_q[wid * 16 + 8 * (lm & 1) + l8][(lm >> 1) * 16]);
            nc_ldsm4(bq, &s_A_q[8 * (lm >> 1) + l8][16 * (lm & 1)]);
            const uint32_t sfa  = (uint32_t)s_W_sc[wid * 16 + tidx_a];
            const uint32_t sfb0 = (uint32_t)s_A_sc[g];
            const uint32_t sfb1 = (uint32_t)s_A_sc[8 + g];
            nc_mma_mxfp8_m16n8k32(acc0, a, bq[0], bq[1], sfa, sfb0);
            nc_mma_mxfp8_m16n8k32(acc1, a, bq[2], bq[3], sfa, sfb1);
            __syncthreads();
        }

        const int r0 = row0 + wid * 16 + g;
        const int r1 = r0 + 8;
        const int c0 = 2 * tig;
        const int c1 = c0 + 1;
        if (r0 < latent_dim) {
            if (c0 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + c0] * latent_dim + r0], s_wts[t0 + c0] * acc0[0]);
            if (c1 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + c1] * latent_dim + r0], s_wts[t0 + c1] * acc0[1]);
            if (8 + c0 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + 8 + c0] * latent_dim + r0], s_wts[t0 + 8 + c0] * acc1[0]);
            if (8 + c1 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + 8 + c1] * latent_dim + r0], s_wts[t0 + 8 + c1] * acc1[1]);
        }
        if (r1 < latent_dim) {
            if (c0 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + c0] * latent_dim + r1], s_wts[t0 + c0] * acc0[2]);
            if (c1 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + c1] * latent_dim + r1], s_wts[t0 + c1] * acc0[3]);
            if (8 + c0 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + 8 + c0] * latent_dim + r1], s_wts[t0 + 8 + c0] * acc1[2]);
            if (8 + c1 < tc) atomicAdd(&latent_accum[(int64_t)s_toks[t0 + 8 + c1] * latent_dim + r1], s_wts[t0 + 8 + c1] * acc1[3]);
        }
    }
#elif !defined(STRATA_USE_HIP) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    const GpuExpertGroup grp = groups[blockIdx.y];
    const int row0 = blockIdx.x * 32;
    const int tid  = threadIdx.x;       // 0..63
    const int wid  = tid >> 5;          // 0..1
    const int cnt  = grp.count;
    if (row0 >= latent_dim || cnt <= 0) return;

    __shared__ int32_t s_toks[64];
    __shared__ float s_wts[64];
    if (tid < cnt) {
        s_toks[tid] = group_tok_ids[grp.tok_offset + tid];
        s_wts[tid]  = group_weights[grp.tok_offset + tid];
    }
    __syncthreads();

    __shared__ __nv_bfloat16 s_A[16][32];
    __shared__ __nv_bfloat16 s_W[32][32];
    __shared__ float s_C[16][32];

    const int n_blocks = inter_dim >> 5;
    for (int t0 = 0; t0 < cnt; t0 += 16) {
        const int tc = (cnt - t0 < 16) ? (cnt - t0) : 16;
        nvcuda::wmma::fragment<nvcuda::wmma::accumulator, 16, 16, 16, float> c_frag;
        nvcuda::wmma::fill_fragment(c_frag, 0.0f);

        for (int blk = 0; blk < n_blocks; ++blk) {
            {
                const int r = tid >> 2;
                const int c = (tid & 3) << 3;
                if (r < tc) {
                    const uint4 v = __ldg(reinterpret_cast<const uint4*>(
                        inter_in + (int64_t)(grp.tok_offset + t0 + r) * inter_dim + blk * 32 + c));
                    *reinterpret_cast<uint4*>(&s_A[r][c]) = v;
                } else {
                    *reinterpret_cast<uint4*>(&s_A[r][c]) = make_uint4(0, 0, 0, 0);
                }
            }
            {
                const int rr = tid >> 1;
                const int half = tid & 1;
                const int gr = row0 + rr;
                if (gr < latent_dim) {
                    const uint8_t* wp = grp.w2_packed + (int64_t)gr * (inter_dim >> 1) + blk * 16 + half * 8;
                    const float sc_half = 0.5f * d_e8m0_to_f32(__ldg(grp.w2_scale + (int64_t)gr * n_blocks + blk));
                    const uint2 w2 = *reinterpret_cast<const uint2*>(wp);
                    const uint32_t ww[2] = {w2.x, w2.y};
                    #pragma unroll
                    for (int u = 0; u < 2; ++u) {
                        uint32_t p = ww[u];
                        #pragma unroll
                        for (int b = 0; b < 8; ++b) {
                            s_W[rr][half * 16 + u * 8 + b] = nc_f32_to_bf16_dev(d_e2m1_2x_reg(p >> (b * 4)) * sc_half);
                        }
                    }
                } else {
                    *reinterpret_cast<uint4*>(&s_W[rr][half * 16]) = make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(&s_W[rr][half * 16 + 8]) = make_uint4(0, 0, 0, 0);
                }
            }
            __syncthreads();

            nvcuda::wmma::fragment<nvcuda::wmma::matrix_a, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::row_major> a0, a1;
            nvcuda::wmma::fragment<nvcuda::wmma::matrix_b, 16, 16, 16, __nv_bfloat16, nvcuda::wmma::col_major> b0, b1;
            nvcuda::wmma::load_matrix_sync(a0, &s_A[0][0], 32);
            nvcuda::wmma::load_matrix_sync(b0, &s_W[wid * 16][0], 32);
            nvcuda::wmma::mma_sync(c_frag, a0, b0, c_frag);
            nvcuda::wmma::load_matrix_sync(a1, &s_A[0][16], 32);
            nvcuda::wmma::load_matrix_sync(b1, &s_W[wid * 16][16], 32);
            nvcuda::wmma::mma_sync(c_frag, a1, b1, c_frag);
            __syncthreads();
        }

        nvcuda::wmma::store_matrix_sync(&s_C[0][wid * 16], c_frag, 32, nvcuda::wmma::mem_row_major);
        __syncthreads();

        for (int idx = tid; idx < tc * 32; idx += 64) {
            const int r = idx >> 5;
            const int c = idx & 31;
            if (row0 + c < latent_dim) {
                atomicAdd(&latent_accum[(int64_t)s_toks[t0 + r] * latent_dim + row0 + c], s_wts[t0 + r] * s_C[r][c]);
            }
        }
        __syncthreads();
    }
#else
    (void)inter_in; (void)groups; (void)group_tok_ids; (void)group_weights;
    (void)latent_accum; (void)latent_dim; (void)inter_dim;
#endif
}

void nc_mxfp4_experts_gpu_grouped(
    const __nv_bfloat16* latent_in,
    const GpuExpertGroup* d_groups, int n_groups,
    const int32_t* d_group_tok_ids, const float* d_group_weights,
    __nv_bfloat16* inter_scratch, float* latent_accum,
    int latent_dim, int inter_dim, float clamp_scale, cudaStream_t stream,
    bool use_tc, float* partial) {
    if (n_groups <= 0) return;
#if defined(STRATA_USE_HIP)
    use_tc = false;  // the WMMA grouped kernels are compiled out (empty) on HIP
#endif
    if (use_tc && !partial && (latent_dim & 31) == 0 && (inter_dim & 31) == 0) {
        dim3 g1((inter_dim + 31) / 32, n_groups);
        k_mxfp4_w1_tc_grouped<<<g1, 64, 0, stream>>>(
            latent_in, d_groups, d_group_tok_ids, inter_scratch,
            inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);

        dim3 g2((latent_dim + 31) / 32, n_groups);
        k_mxfp4_w2_tc_grouped<<<g2, 64, 0, stream>>>(
            inter_scratch, d_groups, d_group_tok_ids, d_group_weights, latent_accum,
            latent_dim, inter_dim);
        return;
    }
    dim3 g1((inter_dim + 15) / 16, n_groups);
    k_mxfp4_w1_act_grouped<<<g1, 128, 0, stream>>>(
        latent_in, d_groups, d_group_tok_ids, inter_scratch,
        inter_dim, latent_dim, clamp_scale, 1.0f / clamp_scale);

    dim3 g2((latent_dim + 3) / 4, n_groups);
    k_mxfp4_w2_accum_grouped<<<g2, 128, 0, stream>>>(
        inter_scratch, d_groups, d_group_tok_ids, d_group_weights, latent_accum,
        latent_dim, inter_dim, partial);
}

// ============================================================================
// 6c. Native CUDA Strata S_K (S4_K / S3_K / S2_K) fwht64 + Q8_1_G64 + STRATA_DP4A
//     Bit-compatible with engine/src/quant/sk_codecs.cpp for Flash-422B!
// ============================================================================
__global__ void k_fwht64_quant_q8_1(const float* __restrict__ x,
                                    NcBlockQ8_1_G64* __restrict__ out,
                                    int n_blocks_total) {
    // 1 warp (32 lanes) per 64-element block (2 elements per lane: v0 = idx, v1 = idx + 32)
    const int blk  = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (blk >= n_blocks_total) return;

    const float* xb = x + (int64_t)blk * 64;
    float v0 = xb[lane];
    float v1 = xb[lane + 32];

    // Stage 0..4 (stride 1, 2, 4, 8, 16) within each half [0..31] and [32..63]
    #pragma unroll
    for (int stride = 1; stride <= 16; stride <<= 1) {
        float o0 = __shfl_xor_sync(0xFFFFFFFFu, v0, stride);
        float o1 = __shfl_xor_sync(0xFFFFFFFFu, v1, stride);
        bool hi = (lane & stride) != 0;
        v0 = hi ? (o0 - v0) : (v0 + o0);
        v1 = hi ? (o1 - v1) : (v1 + o1);
    }
    // Stage 5 (stride 32 between v0 and v1) + normalize by 1/sqrt(64) = 0.125
    float t0 = (v0 + v1) * 0.125f;
    float t1 = (v0 - v1) * 0.125f;

    float amax = warp_reduce_max(fmaxf(fabsf(t0), fabsf(t1)));
    const bool live = (amax >= 1e-30f);
    const float d = live ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float inv_d = live ? (127.0f / amax) : 0.0f;
    int q0 = max(-127, min(127, __float2int_rn(t0 * inv_d)));
    int q1 = max(-127, min(127, __float2int_rn(t1 * inv_d)));

    float s_part = (float)(q0 + q1) * d;
    float s_tot  = warp_reduce_sum(s_part);

    NcBlockQ8_1_G64& dst = out[blk];
    dst.qs[lane]      = static_cast<int8_t>(q0);
    dst.qs[lane + 32] = static_cast<int8_t>(q1);
    if (lane == 0) {
        dst.d = d;
        dst.s = s_tot;
    }
}

void nc_fwht64_quant_q8_1_gpu(const float* x, NcBlockQ8_1_G64* out, int T, int K, cudaStream_t stream) {
    int n_blocks = T * (K >> 6);
    int warps_per_blk = 4;
    int grid = (n_blocks + warps_per_blk - 1) / warps_per_blk;
    k_fwht64_quant_q8_1<<<grid, 128, 0, stream>>>(x, out, n_blocks);
}

template <int SK_BITS>
__global__ void k_sk_gemv_dp4a(const uint8_t* __restrict__ weights,
                               const NcBlockQ8_1_G64* __restrict__ x_q8,
                               float* __restrict__ out,
                               int nrows, int ncols) {
    const int row  = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= nrows) return;

    constexpr int SB_BYTES = (SK_BITS == 4) ? 134 : (SK_BITS == 3 ? 102 : 70);
    constexpr float HALF_OFF = (SK_BITS == 4) ? 7.5f : (SK_BITS == 3 ? 3.5f : 1.5f);

    const int n_sb = ncols >> 8; // / 256
    const uint8_t* row_ptr = weights + (int64_t)row * n_sb * SB_BYTES;

    const int g    = lane >> 3;        // 0..3 sub-group of 64 weights
    const int in_g = (lane & 7) << 3;  // 0,8,..,56 within sub-group (8 weights per lane)
    float acc = 0.0f;

    for (int s = 0; s < n_sb; ++s) {
        const uint8_t* blk = row_ptr + s * SB_BYTES;
        __half D_h;
        memcpy(&D_h, blk, 2);
        const float D = __half2float(D_h);
        const uint8_t* u  = blk + 2;
        const uint8_t* pl = blk + 6;

        const NcBlockQ8_1_G64& xb = x_q8[s * 4 + g];
        const float eff = D * ((float)u[g] * (1.0f / 255.0f));

        int w4_0 = 0, w4_1 = 0;
        if constexpr (SK_BITS == 4) {
            const int bo = g * 32 + (in_g >> 1);
            uint8_t b0 = pl[bo + 0], b1 = pl[bo + 1], b2 = pl[bo + 2], b3 = pl[bo + 3];
            w4_0 = (int)(b0 & 0x0F) | ((int)(b0 >> 4) << 8) | ((int)(b1 & 0x0F) << 16) | ((int)(b1 >> 4) << 24);
            w4_1 = (int)(b2 & 0x0F) | ((int)(b2 >> 4) << 8) | ((int)(b3 & 0x0F) << 16) | ((int)(b3 >> 4) << 24);
        } else if constexpr (SK_BITS == 2) {
            const int bo = g * 16 + (in_g >> 2);
            uint8_t b0 = pl[bo + 0], b1 = pl[bo + 1];
            w4_0 = (int)(b0 & 3) | ((int)((b0 >> 2) & 3) << 8) | ((int)((b0 >> 4) & 3) << 16) | ((int)(b0 >> 6) << 24);
            w4_1 = (int)(b1 & 3) | ((int)((b1 >> 2) & 3) << 8) | ((int)((b1 >> 4) & 3) << 16) | ((int)(b1 >> 6) << 24);
        } else {
            // S3_K: 64 bytes low 2 bits + 32 bytes high 1 bit
            const int bo = g * 16 + (in_g >> 2);
            uint8_t b0 = pl[bo + 0], b1 = pl[bo + 1];
            uint8_t hb = pl[64 + g * 8 + (in_g >> 3)];
            w4_0 = (int)((b0 & 3)        | (((hb >> 0) & 1) << 2))
                 | ((int)(((b0 >> 2) & 3) | (((hb >> 1) & 1) << 2)) << 8)
                 | ((int)(((b0 >> 4) & 3) | (((hb >> 2) & 1) << 2)) << 16)
                 | ((int)((b0 >> 6)       | (((hb >> 3) & 1) << 2)) << 24);
            w4_1 = (int)((b1 & 3)        | (((hb >> 4) & 1) << 2))
                 | ((int)(((b1 >> 2) & 3) | (((hb >> 5) & 1) << 2)) << 8)
                 | ((int)(((b1 >> 4) & 3) | (((hb >> 6) & 1) << 2)) << 16)
                 | ((int)((b1 >> 6)       | (((hb >> 7) & 1) << 2)) << 24);
        }

        int x4_0, x4_1;
        memcpy(&x4_0, xb.qs + in_g + 0, 4);
        memcpy(&x4_1, xb.qs + in_g + 4, 4);
        int isum = STRATA_DP4A(w4_0, x4_0, 0);
        isum     = STRATA_DP4A(w4_1, x4_1, isum);

        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 4);
        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 2);
        isum += __shfl_xor_sync(0xFFFFFFFFu, isum, 1);
        if ((lane & 7) == 0) {
            acc += eff * (xb.d * (float)isum - HALF_OFF * xb.s);
        }
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 16);
    if (lane == 0) out[row] = acc;
}

void nc_sk_gemv_gpu(const uint8_t* weights, int sk_bits,
                    const NcBlockQ8_1_G64* x_q8, float* out,
                    int nrows, int ncols, cudaStream_t stream) {
    int blocks = (nrows + 3) / 4;
    if (sk_bits == 4)      k_sk_gemv_dp4a<4><<<blocks, 128, 0, stream>>>(weights, x_q8, out, nrows, ncols);
    else if (sk_bits == 3) k_sk_gemv_dp4a<3><<<blocks, 128, 0, stream>>>(weights, x_q8, out, nrows, ncols);
    else                   k_sk_gemv_dp4a<2><<<blocks, 128, 0, stream>>>(weights, x_q8, out, nrows, ncols);
}

// ============================================================================
// 7. Fast GPU Argmax over FP32 logits [V=262144]
