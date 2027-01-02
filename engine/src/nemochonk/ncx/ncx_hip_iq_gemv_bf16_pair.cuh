// ncx: ncx_hip_iq_gemv_bf16_pair.cuh - k_gemv_bf16_pair_hip

#pragma once

template <int MT>
__global__ void __launch_bounds__(256) k_gemv_bf16_pair_hip(
    const __nv_bfloat16* __restrict__ w0, int n0, int off0,
    const __nv_bfloat16* __restrict__ w1, int n1, int off1,
    const __nv_bfloat16* __restrict__ x, int M, int K, int ld_y, __nv_bfloat16* __restrict__ dst) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g = static_cast<int>(blockIdx.x) * 8 + warp;
    const int tot = n0 + n1;
    if (g >= tot) return;
    const bool is1 = (g >= n0);
    const int r = is1 ? (g - n0) : g;
    const int y_col = is1 ? (off1 + r) : (off0 + r);
    const __nv_bfloat16* wr = (is1 ? w1 : w0) + static_cast<size_t>(r) * static_cast<size_t>(K);
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
    for (int k = lane * 8; k < K; k += 256) {
        const uint4 wv = *reinterpret_cast<const uint4*>(wr + k);
        const __nv_bfloat16* wb = reinterpret_cast<const __nv_bfloat16*>(&wv);
        float wf[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) wf[j] = __bfloat162float(wb[j]);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < M) {
                const uint4 xv = *reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K + k);
                const __nv_bfloat16* xb = reinterpret_cast<const __nv_bfloat16*>(&xv);
                #pragma unroll
                for (int j = 0; j < 8; ++j) acc[m] = fmaf(wf[j], __bfloat162float(xb[j]), acc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (m < M) {
            const float v = wsum32(acc[m]);
            if (lane == 0) dst[static_cast<size_t>(m) * static_cast<size_t>(ld_y) + y_col] = __float2bfloat16(v);
        }
    }
}

inline void launch_gdp_in_iq6_hip(
    const int codes[4], const uint8_t* const raws[4], const int ns[4],
    const __nv_bfloat16* w_decay, int n_decay, const __nv_bfloat16* w_beta, int n_beta,
    const __nv_bfloat16* x, int M, int K, __nv_bfloat16* dst, cudaStream_t st, bool x_prequant = false) {
    const int ld_y = ns[0] + ns[1] + ns[2] + ns[3] + n_decay + n_beta;
    static const bool preq_on = !std::getenv("NCX_HIP_PREQ") || std::atoi(std::getenv("NCX_HIP_PREQ")) != 0;
    auto& ab = cur_act_buf();
    const bool preq = preq_on && K <= 3072 && M <= 8 && ab.xq && ab.xsc;
    if (preq && !x_prequant) k_quant_x_hip<false><<<M * (K >> 8), 32, 0, st>>>(x, M, K, 0.0f, ab.xq, ab.xsc);
    const int offs[4] = {0, ns[0], ns[0] + ns[1], ns[0] + ns[1] + ns[2]};
    const bool aligned16 = ((ns[0] | ns[1] | ns[2] | ns[3]) & 15) == 0;
    if (preq && aligned16) {
        bool done[4] = {false, false, false, false};
        for (int p = 0; p < 4; ++p) {
            if (done[p]) continue;
            GdpIqGroup grp{};
            const int c = codes[p];
            for (int q = p; q < 4; ++q) {
                if (!done[q] && codes[q] == c) {
                    grp.raw[grp.count] = raws[q];
                    grp.n[grp.count] = ns[q];
                    grp.y_off[grp.count] = offs[q];
                    grp.total_n += ns[q];
                    ++grp.count;
                    done[q] = true;
                }
            }
            switch (c) {
                case DC_IQ1_S:     dispatch_gemv_iq_grp<DC_IQ1_S>(grp, M, K, dst, ld_y, st); break;
                case DC_IQ1_M:     dispatch_gemv_iq_grp<DC_IQ1_M>(grp, M, K, dst, ld_y, st); break;
                case DC_IQ2_XXS:   dispatch_gemv_iq_grp<DC_IQ2_XXS>(grp, M, K, dst, ld_y, st); break;
                case DC_IQ2_XS:    dispatch_gemv_iq_grp<DC_IQ2_XS>(grp, M, K, dst, ld_y, st); break;
                case DC_IQ2_S:     dispatch_gemv_iq_grp<DC_IQ2_S>(grp, M, K, dst, ld_y, st); break;
                case DC_IQ3_XXS:   dispatch_gemv_iq_grp<DC_IQ3_XXS>(grp, M, K, dst, ld_y, st); break;
                case DC_IQ3_S:     dispatch_gemv_iq_grp<DC_IQ3_S>(grp, M, K, dst, ld_y, st); break;
                case DC_IQ4_XS:    dispatch_gemv_iq_grp<DC_IQ4_XS>(grp, M, K, dst, ld_y, st); break;
                case DC_Q4_K:      dispatch_gemv_iq_grp<DC_Q4_K>(grp, M, K, dst, ld_y, st); break;
                case DC_Q8_0:      dispatch_gemv_iq_grp<DC_Q8_0>(grp, M, K, dst, ld_y, st); break;
                case DC_R4_IQ3S:   dispatch_gemv_iq_grp<DC_R4_IQ3S>(grp, M, K, dst, ld_y, st); break;
                case DC_R4_IQ3XXS: dispatch_gemv_iq_grp<DC_R4_IQ3XXS>(grp, M, K, dst, ld_y, st); break;
                case DC_R4_IQ2_32: dispatch_gemv_iq_grp<DC_R4_IQ2_32>(grp, M, K, dst, ld_y, st); break;
                case DC_R4_IQ2_16: dispatch_gemv_iq_grp<DC_R4_IQ2_16>(grp, M, K, dst, ld_y, st); break;
                case DC_R4_IQ1_16: dispatch_gemv_iq_grp<DC_R4_IQ1_16>(grp, M, K, dst, ld_y, st); break;
                case DC_R4_IQ1_32: dispatch_gemv_iq_grp<DC_R4_IQ1_32>(grp, M, K, dst, ld_y, st); break;
                default:
                    for (int k = 0; k < grp.count; ++k)
                        launch_gemv_iq_hip<false, __nv_bfloat16>(c, grp.raw[k], x, M, grp.n[k], K, 0.0f, dst, st, ld_y, grp.y_off[k], preq);
                    break;
            }
        }
    } else {
        for (int p = 0; p < 4; ++p) {
            launch_gemv_iq_hip<false, __nv_bfloat16>(codes[p], raws[p], x, M, ns[p], K, 0.0f, dst, st, ld_y, offs[p], preq);
        }
    }
    const int off_d = ns[0] + ns[1] + ns[2] + ns[3];
    const dim3 g_db(static_cast<unsigned>((n_decay + n_beta + 7) / 8));
    if (M <= 1)      k_gemv_bf16_pair_hip<1><<<g_db, 256, 0, st>>>(w_decay, n_decay, off_d, w_beta, n_beta, off_d + n_decay, x, M, K, ld_y, dst);
    else if (M == 2) k_gemv_bf16_pair_hip<2><<<g_db, 256, 0, st>>>(w_decay, n_decay, off_d, w_beta, n_beta, off_d + n_decay, x, M, K, ld_y, dst);
    else if (M == 3) k_gemv_bf16_pair_hip<3><<<g_db, 256, 0, st>>>(w_decay, n_decay, off_d, w_beta, n_beta, off_d + n_decay, x, M, K, ld_y, dst);
    else if (M == 4) k_gemv_bf16_pair_hip<4><<<g_db, 256, 0, st>>>(w_decay, n_decay, off_d, w_beta, n_beta, off_d + n_decay, x, M, K, ld_y, dst);
    else if (M == 5) k_gemv_bf16_pair_hip<5><<<g_db, 256, 0, st>>>(w_decay, n_decay, off_d, w_beta, n_beta, off_d + n_decay, x, M, K, ld_y, dst);
    else if (M == 6) k_gemv_bf16_pair_hip<6><<<g_db, 256, 0, st>>>(w_decay, n_decay, off_d, w_beta, n_beta, off_d + n_decay, x, M, K, ld_y, dst);
    else             k_gemv_bf16_pair_hip<8><<<g_db, 256, 0, st>>>(w_decay, n_decay, off_d, w_beta, n_beta, off_d + n_decay, x, M, K, ld_y, dst);
}

// ============================================================================
// 2. Fast Superblock-Parallel R4 -> BF16 / F32 Decoder (for M > 8 trunk prefill)
// ============================================================================
template <int CODE>
__global__ void __launch_bounds__(256) k_decode_iq_h_hip(const uint8_t* __restrict__ src, int n_sb, __half* __restrict__ out) {
    constexpr int SBB = (CODE >= DC_R4_IQ3S && CODE <= DC_R4_IQ1_32) ? 144 :
                        (CODE == DC_IQ1_S ? 50 : CODE == DC_IQ1_M ? 56 : CODE == DC_IQ2_XXS ? 66 : CODE == DC_IQ2_XS ? 74 :
                         CODE == DC_IQ2_S ? 82 : CODE == DC_IQ3_XXS ? 98 : CODE == DC_IQ3_S ? 110 :
                         CODE == DC_IQ4_XS ? 136 : CODE == DC_Q4_K ? 144 : 272);
    const int sb_idx = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (sb_idx >= n_sb) return;
    const int lane = threadIdx.x & 31;
    const uint8_t* sb = src + static_cast<size_t>(sb_idx) * static_cast<size_t>(SBB);
    int w0 = 0, w1 = 0;
    float wsc = 0.0f, wmin = 0.0f;
    dec8_i8<CODE>(sb, lane, w0, w1, wsc, wmin);
    const int8_t* p0 = reinterpret_cast<const int8_t*>(&w0);
    const int8_t* p1 = reinterpret_cast<const int8_t*>(&w1);
    __half2 h[4];
    if constexpr (CODE == DC_Q4_K) {
        h[0] = __floats2half2_rn(wsc * static_cast<float>(p0[0]) - wmin, wsc * static_cast<float>(p0[1]) - wmin);
        h[1] = __floats2half2_rn(wsc * static_cast<float>(p0[2]) - wmin, wsc * static_cast<float>(p0[3]) - wmin);
        h[2] = __floats2half2_rn(wsc * static_cast<float>(p1[0]) - wmin, wsc * static_cast<float>(p1[1]) - wmin);
        h[3] = __floats2half2_rn(wsc * static_cast<float>(p1[2]) - wmin, wsc * static_cast<float>(p1[3]) - wmin);
    } else {
        h[0] = __floats2half2_rn(wsc * static_cast<float>(p0[0]), wsc * static_cast<float>(p0[1]));
        h[1] = __floats2half2_rn(wsc * static_cast<float>(p0[2]), wsc * static_cast<float>(p0[3]));
        h[2] = __floats2half2_rn(wsc * static_cast<float>(p1[0]), wsc * static_cast<float>(p1[1]));
        h[3] = __floats2half2_rn(wsc * static_cast<float>(p1[2]), wsc * static_cast<float>(p1[3]));
    }
    *reinterpret_cast<uint4*>(out + static_cast<size_t>(sb_idx) * 256u + lane * 8) = *reinterpret_cast<const uint4*>(h);
}

inline bool launch_decode_iq_h_hip(int code, const uint8_t* src, int n_sb, __half* out, cudaStream_t st) {
    const int grid = (n_sb + 7) / 8;
    switch (code) {
        case DC_IQ1_S:     k_decode_iq_h_hip<DC_IQ1_S><<<grid, 256, 0, st>>>(src, n_sb, out);     return true;
        case DC_IQ1_M:     k_decode_iq_h_hip<DC_IQ1_M><<<grid, 256, 0, st>>>(src, n_sb, out);     return true;
        case DC_IQ2_XXS:   k_decode_iq_h_hip<DC_IQ2_XXS><<<grid, 256, 0, st>>>(src, n_sb, out);   return true;
        case DC_IQ2_XS:    k_decode_iq_h_hip<DC_IQ2_XS><<<grid, 256, 0, st>>>(src, n_sb, out);    return true;
        case DC_IQ2_S:     k_decode_iq_h_hip<DC_IQ2_S><<<grid, 256, 0, st>>>(src, n_sb, out);     return true;
        case DC_IQ3_XXS:   k_decode_iq_h_hip<DC_IQ3_XXS><<<grid, 256, 0, st>>>(src, n_sb, out);   return true;
        case DC_IQ3_S:     k_decode_iq_h_hip<DC_IQ3_S><<<grid, 256, 0, st>>>(src, n_sb, out);     return true;
        case DC_IQ4_XS:    k_decode_iq_h_hip<DC_IQ4_XS><<<grid, 256, 0, st>>>(src, n_sb, out);    return true;
        case DC_Q4_K:      k_decode_iq_h_hip<DC_Q4_K><<<grid, 256, 0, st>>>(src, n_sb, out);      return true;
        case DC_Q8_0:      k_decode_iq_h_hip<DC_Q8_0><<<grid, 256, 0, st>>>(src, n_sb, out);      return true;
        case DC_R4_IQ3S:   k_decode_iq_h_hip<DC_R4_IQ3S><<<grid, 256, 0, st>>>(src, n_sb, out);   return true;
        case DC_R4_IQ3XXS: k_decode_iq_h_hip<DC_R4_IQ3XXS><<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        case DC_R4_IQ2_32: k_decode_iq_h_hip<DC_R4_IQ2_32><<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        case DC_R4_IQ2_16: k_decode_iq_h_hip<DC_R4_IQ2_16><<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        case DC_R4_IQ1_16: k_decode_iq_h_hip<DC_R4_IQ1_16><<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        case DC_R4_IQ1_32: k_decode_iq_h_hip<DC_R4_IQ1_32><<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        default: return false;
    }
}

template <int CODE, typename OutT>
__global__ void __launch_bounds__(256) k_decode_r4_mat(const uint8_t* __restrict__ src, int n_sb, OutT* __restrict__ out) {
    const int sb_idx = static_cast<int>(blockIdx.x) * 8 + (threadIdx.x >> 5);
    if (sb_idx >= n_sb) return;
    const int lane = threadIdx.x & 31;
    const uint8_t* sb = src + static_cast<size_t>(sb_idx) * 144u;
    int w0 = 0, w1 = 0;
    float wsc = 0.0f, wmin = 0.0f;
    dec8_i8<CODE>(sb, lane, w0, w1, wsc, wmin);
    OutT* dst = out + static_cast<size_t>(sb_idx) * 256u + lane * 8;
    const uint32_t mw[2] = {static_cast<uint32_t>(w0), static_cast<uint32_t>(w1)};
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int8_t q = static_cast<int8_t>((mw[k >> 2] >> (8 * (k & 3))) & 0xFFu);
        dst[k] = cvt_out<OutT>(static_cast<float>(q) * wsc);
    }
}

template <typename OutT>
inline bool launch_decode_r4(int code, const uint8_t* src, int rows, int cols, OutT* out, cudaStream_t st) {
    if (!is_r4_code(code)) return false;
    const int n_sb = static_cast<int>((static_cast<int64_t>(rows) * cols) >> 8);
    const dim3 grid(static_cast<unsigned>((n_sb + 7) / 8));
    switch (code) {
        case DC_R4_IQ3S:   k_decode_r4_mat<DC_R4_IQ3S,   OutT><<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        case DC_R4_IQ3XXS: k_decode_r4_mat<DC_R4_IQ3XXS, OutT><<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        case DC_R4_IQ2_32: k_decode_r4_mat<DC_R4_IQ2_32, OutT><<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        case DC_R4_IQ2_16: k_decode_r4_mat<DC_R4_IQ2_16, OutT><<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        case DC_R4_IQ1_16: k_decode_r4_mat<DC_R4_IQ1_16, OutT><<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        case DC_R4_IQ1_32: k_decode_r4_mat<DC_R4_IQ1_32, OutT><<<grid, 256, 0, st>>>(src, n_sb, out); return true;
        default: return false;
    }
}
inline bool launch_decode_r4_bf16(int code, const uint8_t* src, int rows, int cols, __nv_bfloat16* out, cudaStream_t st) {
    return launch_decode_r4<__nv_bfloat16>(code, src, rows, cols, out, st);
}
inline bool launch_decode_r4_f32(int code, const uint8_t* src, int rows, int cols, float* out, cudaStream_t st) {
    return launch_decode_r4<float>(code, src, rows, cols, out, st);
}

// ============================================================================
// 3. Wave32 DP4A Single-Pair Routed Experts (W1 with fused relu^2 + q32 epilogue, W2)
//    Stores quantized intermediate activations directly inside existing sc.h:
//      pair p slot [p*4096 floats = 16384 B]:
//        bytes [0 .. 4095]    = int8_t aq[4096]
//        bytes [4096 .. 4607] = float  asc[128] (per-32 subblock scales!)
//    Zero extra VRAM, zero extra launches, eliminates 1.15M tanhf calls/token!
// ============================================================================
__device__ __forceinline__ int8_t* hbuf_aq_ptr(float* hbuf, int p) {
    return reinterpret_cast<int8_t*>(hbuf + static_cast<size_t>(p) * 4096u);
}
__device__ __forceinline__ const int8_t* hbuf_aq_cptr(const float* hbuf, int p) {
    return reinterpret_cast<const int8_t*>(hbuf + static_cast<size_t>(p) * 4096u);
}
__device__ __forceinline__ float* hbuf_as_ptr(float* hbuf, int p) {
    return hbuf + static_cast<size_t>(p) * 4096u + 1024u;
}
__device__ __forceinline__ const float* hbuf_as_cptr(const float* hbuf, int p) {
    return hbuf + static_cast<size_t>(p) * 4096u + 1024u;
}

// Quantize 128 floats in hs[0..127] with fused act_relu2 -> 128 int8 + 4 float per-32 scales (1 warp = 32 lanes x 4 elems!)
__device__ __forceinline__ void epilogue_act_q32_128(
    const float* hs, int lane, float clamp_scale, int8_t* dst_aq128, float* dst_as4) {
    const float4 hv = *reinterpret_cast<const float4*>(hs + lane * 4);
    float v[4] = {act_relu2(hv.x, clamp_scale), act_relu2(hv.y, clamp_scale),
                  act_relu2(hv.z, clamp_scale), act_relu2(hv.w, clamp_scale)};
    // 8 consecutive lanes = 32 elements -> 3 shuffles (xor 1, 2, 4)!
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
    m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 4));
    const float sc = (m > 0.0f) ? (m * (1.0f / 127.0f)) : 0.0f;
    const float inv = (m > 0.0f) ? (127.0f / m) : 0.0f;
    uint32_t pk = 0u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int q = __float2int_rn(v[k] * inv);
        q = max(-127, min(127, q));
        pk |= (static_cast<uint32_t>(q & 0xFF) << (8 * k));
    }
    *reinterpret_cast<uint32_t*>(dst_aq128 + lane * 4) = pk;
    if ((lane & 7) == 0) dst_as4[lane >> 3] = sc;
}

// Single-launch latent pre-quantizer for routed experts (K=768 = 3 superblocks, 96 threads = 3 warps per token).
__global__ void __launch_bounds__(96) k_quant_zb_hip(
    const __nv_bfloat16* __restrict__ zb, int T, int8_t* __restrict__ zq, float* __restrict__ zsc) {
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= T) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const __nv_bfloat16* zr = zb + static_cast<size_t>(tok) * 768u + warp * 256 + lane * 8;
    float v[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) v[k] = __bfloat162float(zr[k]);
    int2 q2;
    float sc;
    quant8_sub32(v, q2, sc);
    *reinterpret_cast<int2*>(zq + static_cast<size_t>(tok) * 768u + warp * 256 + lane * 8) = q2;
    if ((lane & 3) == 0) zsc[static_cast<size_t>(tok) * 24u + warp * 8 + (lane >> 2)] = sc;
}

// All-8-warps-parallel 256-row/block pre-quantized W1 (16 blocks/pair, 1 tanhf/lane, 100% bit-exact!)
template <int CODE>
__global__ void __launch_bounds__(256) k_expert_iq_w1_hip_preq(
    const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
    const int8_t* __restrict__ zq, const float* __restrict__ zsc, int K10, float clamp_scale, float* __restrict__ hbuf) {
    constexpr int COLS = 768;
    constexpr int SBB = sb_bytes_const(CODE);
    alignas(16) __shared__ int8_t s_xq[COLS];
    __shared__ float s_xsc[24];
    alignas(16) __shared__ float hs[8][32];
    __shared__ IqLdsLut<CODE> s_lut;

    const int p = pl ? pl[blockIdx.y] : static_cast<int>(blockIdx.y);
    const int tok = p / K10;
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int chunk = static_cast<int>(blockIdx.x);

    s_lut.load(tid);
    if (tid < 48) {
        *reinterpret_cast<uint4*>(&s_xq[tid * 16]) =
            *reinterpret_cast<const uint4*>(zq + static_cast<size_t>(tok) * COLS + tid * 16);
    }
    if (tid < 24) s_xsc[tid] = zsc[static_cast<size_t>(tok) * 24u + tid];
    __syncthreads();

    int2 xq[3];
    float xs[3];
    #pragma unroll
    for (int sbi = 0; sbi < 3; ++sbi) {
        xq[sbi] = *reinterpret_cast<const int2*>(&s_xq[sbi * 256 + lane * 8]);
        xs[sbi] = s_xsc[sbi * 8 + (lane >> 2)];
    }

    #pragma unroll 1
    for (int g = 0; g < 16; ++g) {
        const int r0 = chunk * 256 + warp * 32 + g * 2;
        const uint8_t* row0 = d.base + static_cast<size_t>(r0) * static_cast<size_t>(3 * SBB);
        const uint8_t* row1 = row0 + static_cast<size_t>(3 * SBB);
        float a0 = 0.0f, a1 = 0.0f;
        #pragma unroll
        for (int sbi = 0; sbi < 3; ++sbi) {
            int w0, w1;
            float wsc, wmin;
            dec8_i8_lds<CODE>(row0 + static_cast<size_t>(sbi * SBB), lane, s_lut, w0, w1, wsc, wmin);
            a0 += dot8_dp4a<CODE>(w0, w1, wsc, wmin, xq[sbi], xs[sbi]);
            dec8_i8_lds<CODE>(row1 + static_cast<size_t>(sbi * SBB), lane, s_lut, w0, w1, wsc, wmin);
            a1 += dot8_dp4a<CODE>(w0, w1, wsc, wmin, xq[sbi], xs[sbi]);
        }
        const float v0 = wsum32(a0);
        const float v1 = wsum32(a1);
        if (lane == 0) {
            hs[warp][g * 2 + 0] = v0;
            hs[warp][g * 2 + 1] = v1;
        }
    }
    __syncthreads();

    const float v = act_relu2(hs[warp][lane], clamp_scale);
    float m = fabsf(v);
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1150__) || defined(__gfx1151__) || defined(__gfx1200__) || defined(__gfx1201__))
    m = fmaxf(m, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(m), 0x161, 0xf, 0xf, false)));
    m = fmaxf(m, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(m), 0x162, 0xf, 0xf, false)));
    m = fmaxf(m, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(m), 0x164, 0xf, 0xf, false)));
    m = fmaxf(m, __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(m), 0x168, 0xf, 0xf, false)));
    m = fmaxf(m, __int_as_float(__builtin_amdgcn_permlanex16(0, __float_as_int(m), 0x76543210, 0xfedcba98, false, false)));
#else
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
#endif
    const float sc = (m > 0.0f) ? (m * (1.0f / 127.0f)) : 0.0f;
    const float inv = (m > 0.0f) ? (127.0f / m) : 0.0f;
    int q = __float2int_rn(v * inv);
    q = max(-127, min(127, q));
    hbuf_aq_ptr(hbuf, p)[chunk * 256 + warp * 32 + lane] = static_cast<int8_t>(q);
    if (lane == 0) hbuf_as_ptr(hbuf, p)[chunk * 8 + warp] = sc;
}

__global__ void __launch_bounds__(256) k_w2_zstat_hip(
    const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
    const float* __restrict__ hbuf, uint64_t* __restrict__ zstat) {
    const int p = pl ? pl[blockIdx.x] : static_cast<int>(blockIdx.x);
    if (tab[ids[p]].base == nullptr) return;
    const int8_t* aq = hbuf_aq_cptr(hbuf, p);
    const int tid = threadIdx.x;
    uint32_t z = 0u;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (aq[tid * 16 + i] == 0) ++z;
    }
    __shared__ uint32_t sz;
    if (tid == 0) sz = 0u;
    __syncthreads();
    if (z) atomicAdd(&sz, z);
    __syncthreads();
    if (tid == 0) {
        atomicAdd(reinterpret_cast<unsigned long long*>(&zstat[0]), (unsigned long long)sz);
        atomicAdd(reinterpret_cast<unsigned long long*>(&zstat[1]), 4096ull);
    }
}

template <int CODE>
__global__ void __launch_bounds__(256) k_expert_iq_w1_hip(
    const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
    const __nv_bfloat16* __restrict__ zb, int K10, float clamp_scale, float* __restrict__ hbuf) {
    constexpr int COLS = 768;
    constexpr int SBB = (CODE >= DC_R4_IQ3S && CODE <= DC_R4_IQ1_32) ? 144 :
                        (CODE == DC_IQ1_S ? 50 : CODE == DC_IQ1_M ? 56 : CODE == DC_IQ2_XXS ? 66 : CODE == DC_IQ2_XS ? 74 :
                         CODE == DC_IQ2_S ? 82 : CODE == DC_IQ3_XXS ? 98 : CODE == DC_IQ3_S ? 110 :
                         CODE == DC_IQ4_XS ? 136 : CODE == DC_Q4_K ? 144 : 272);
    alignas(16) __shared__ int8_t s_xq[COLS];
    __shared__ float s_xsc[24];
    alignas(16) __shared__ float hs[128];
    __shared__ IqLdsLut<CODE> s_lut;

    const int p = pl ? pl[blockIdx.y] : static_cast<int>(blockIdx.y);
    const int tok = p / K10;
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;

    s_lut.load(static_cast<int>(threadIdx.x));
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int chunk = static_cast<int>(blockIdx.x);

    // 3 warps quantize the 3 superblocks (768 elems = 24 subblocks of 32)
    if (warp < 3) {
        const __nv_bfloat16* zr = zb + static_cast<size_t>(tok) * COLS + warp * 256 + lane * 8;
        float v[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = __bfloat162float(zr[k]);
        int2 q2;
        float sc;
        quant8_sub32(v, q2, sc);
        *reinterpret_cast<int2*>(&s_xq[warp * 256 + lane * 8]) = q2;
        if ((lane & 3) == 0) s_xsc[warp * 8 + (lane >> 2)] = sc;
    }
    __syncthreads();

    int2 xq[3];
    float xs[3];
    #pragma unroll
    for (int sbi = 0; sbi < 3; ++sbi) {
        xq[sbi] = *reinterpret_cast<const int2*>(&s_xq[sbi * 256 + lane * 8]);
        xs[sbi] = s_xsc[sbi * 8 + (lane >> 2)];
    }

    // Each warp owns 16 output rows (8 steps of RW=2 interleaved for 2x memory-level parallelism!)
    #pragma unroll 1
    for (int g = 0; g < 8; ++g) {
        const int r0 = chunk * 128 + warp * 16 + g * 2;
        const uint8_t* row0 = d.base + static_cast<size_t>(r0) * static_cast<size_t>(3 * SBB);
        const uint8_t* row1 = row0 + static_cast<size_t>(3 * SBB);
        float a0 = 0.0f, a1 = 0.0f;
        #pragma unroll
        for (int sbi = 0; sbi < 3; ++sbi) {
            int w0, w1;
            float wsc, wmin;
            dec8_i8_lds<CODE>(row0 + static_cast<size_t>(sbi * SBB), lane, s_lut, w0, w1, wsc, wmin);
            a0 += dot8_dp4a<CODE>(w0, w1, wsc, wmin, xq[sbi], xs[sbi]);
            dec8_i8_lds<CODE>(row1 + static_cast<size_t>(sbi * SBB), lane, s_lut, w0, w1, wsc, wmin);
            a1 += dot8_dp4a<CODE>(w0, w1, wsc, wmin, xq[sbi], xs[sbi]);
        }
        const float v0 = wsum32(a0);
        const float v1 = wsum32(a1);
        if (lane == 0) {
            hs[warp * 16 + g * 2 + 0] = v0;
            hs[warp * 16 + g * 2 + 1] = v1;
        }
    }
    __syncthreads();

    if (warp == 0) {
        epilogue_act_q32_128(hs, lane, clamp_scale, hbuf_aq_ptr(hbuf, p) + chunk * 128, hbuf_as_ptr(hbuf, p) + chunk * 4);
    }
}

template <int CODE>
__global__ void __launch_bounds__(256) k_expert_iq_w2_hip(
    const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
    const float* __restrict__ hbuf, float* __restrict__ y) {
    constexpr int ROWS = 768;
    constexpr int SBB = (CODE >= DC_R4_IQ3S && CODE <= DC_R4_IQ1_32) ? 144 :
                        (CODE == DC_IQ1_S ? 50 : CODE == DC_IQ1_M ? 56 : CODE == DC_IQ2_XXS ? 66 : CODE == DC_IQ2_XS ? 74 :
                         CODE == DC_IQ2_S ? 82 : CODE == DC_IQ3_XXS ? 98 : CODE == DC_IQ3_S ? 110 :
                         CODE == DC_IQ4_XS ? 136 : CODE == DC_Q4_K ? 144 : 272);
    alignas(16) __shared__ int8_t s_xq[4096];
    __shared__ float s_xsc[128];
    __shared__ IqLdsLut<CODE> s_lut;

    const int p = pl ? pl[blockIdx.y] : static_cast<int>(blockIdx.y);
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    s_lut.load(tid);
    // 256 threads load 4096 int8 (1 uint4/thread) + 128 float scales -> 4.5 KiB LDS!
    const int8_t* aq = hbuf_aq_cptr(hbuf, p);
    const float* as = hbuf_as_cptr(hbuf, p);
    *reinterpret_cast<uint4*>(&s_xq[tid * 16]) = *reinterpret_cast<const uint4*>(aq + tid * 16);
    if (tid < 128) s_xsc[tid] = as[tid];
    __syncthreads();

    const uint8_t* base = d.base + d.w2off;
    const int r0 = (static_cast<int>(blockIdx.x) * 8 + warp) * 2;
    const uint8_t* row0 = base + static_cast<size_t>(r0) * static_cast<size_t>(16 * SBB);
    const uint8_t* row1 = row0 + static_cast<size_t>(16 * SBB);

    float a0 = 0.0f, a1 = 0.0f;
    #pragma unroll 1
    for (int sbi = 0; sbi < 16; ++sbi) {
        const int2 xq = *reinterpret_cast<const int2*>(&s_xq[sbi * 256 + lane * 8]);
        const float xs = s_xsc[sbi * 8 + (lane >> 2)];
        int w0, w1;
        float wsc, wmin;
        dec8_i8_lds<CODE>(row0 + static_cast<size_t>(sbi * SBB), lane, s_lut, w0, w1, wsc, wmin);
        a0 += dot8_dp4a<CODE>(w0, w1, wsc, wmin, xq, xs);
        dec8_i8_lds<CODE>(row1 + static_cast<size_t>(sbi * SBB), lane, s_lut, w0, w1, wsc, wmin);
        a1 += dot8_dp4a<CODE>(w0, w1, wsc, wmin, xq, xs);
    }
    const float v0 = wsum32(a0);
    const float v1 = wsum32(a1);
    if (lane == 0) {
        y[static_cast<size_t>(p) * ROWS + r0 + 0] = v0;
        y[static_cast<size_t>(p) * ROWS + r0 + 1] = v1;
    }
}

// ============================================================================
// 4. Deduplicated T = 2..8 Verify Routed Experts (1..4 pairs share weight loads & decode)
//    100% BIT-IDENTICAL to single-pair k_expert_iq_w1_hip / k_expert_iq_w2_hip!
// ============================================================================
template <int CODE>
__global__ void __launch_bounds__(256) k_expert_iq_w1_dedup_hip(
    const ExpDesc* __restrict__ tab, const int* __restrict__ it_exp, const int* __restrict__ it_cnt,
    const int* __restrict__ it_p, const int* __restrict__ n_it,
    const __nv_bfloat16* __restrict__ zb, int K10, float clamp_scale, float* __restrict__ hbuf) {
    constexpr int COLS = 768;
    constexpr int SBB = (CODE >= DC_R4_IQ3S && CODE <= DC_R4_IQ1_32) ? 144 :
                        (CODE == DC_IQ1_S ? 50 : CODE == DC_IQ1_M ? 56 : CODE == DC_IQ2_XXS ? 66 : CODE == DC_IQ2_XS ? 74 :
                         CODE == DC_IQ2_S ? 82 : CODE == DC_IQ3_XXS ? 98 : CODE == DC_IQ3_S ? 110 :
                         CODE == DC_IQ4_XS ? 136 : CODE == DC_Q4_K ? 144 : 272);
    const int it = static_cast<int>(blockIdx.y);
    if (it >= *n_it) return;
    const ExpDesc d = tab[it_exp[it]];
    if (d.base == nullptr) return;
    const int cnt = it_cnt[it];

    alignas(16) __shared__ int8_t s_xq[4][COLS];
    __shared__ float s_xsc[4][24];
    alignas(16) __shared__ float hs[4][128];
    __shared__ IqLdsLut<CODE> s_lut;

    s_lut.load(static_cast<int>(threadIdx.x));
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int chunk = static_cast<int>(blockIdx.x);

    // 3 warps quantize all cnt (1..4) token latent vectors identically to single-pair W1
    if (warp < 3) {
        #pragma unroll 1
        for (int q = 0; q < cnt; ++q) {
            const int tok = it_p[it * 4 + q] / K10;
            const __nv_bfloat16* zr = zb + static_cast<size_t>(tok) * COLS + warp * 256 + lane * 8;
            float v[8];
            #pragma unroll
            for (int k = 0; k < 8; ++k) v[k] = __bfloat162float(zr[k]);
            int2 q2;
            float sc;
            quant8_sub32(v, q2, sc);
            *reinterpret_cast<int2*>(&s_xq[q][warp * 256 + lane * 8]) = q2;
            if ((lane & 3) == 0) s_xsc[q][warp * 8 + (lane >> 2)] = sc;
        }
    }
    __syncthreads();

    #pragma unroll 1
    for (int g = 0; g < 8; ++g) {
        const int r0 = chunk * 128 + warp * 16 + g * 2;
        const uint8_t* row0 = d.base + static_cast<size_t>(r0) * static_cast<size_t>(3 * SBB);
        const uint8_t* row1 = row0 + static_cast<size_t>(3 * SBB);
        float a0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float a1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int sbi = 0; sbi < 3; ++sbi) {
            int w00, w01, w10, w11;
            float ws0, wm0, ws1, wm1;
            dec8_i8_lds<CODE>(row0 + static_cast<size_t>(sbi * SBB), lane, s_lut, w00, w01, ws0, wm0);
            dec8_i8_lds<CODE>(row1 + static_cast<size_t>(sbi * SBB), lane, s_lut, w10, w11, ws1, wm1);
            #pragma unroll 1
            for (int q = 0; q < cnt; ++q) {
                const int2 xq = *reinterpret_cast<const int2*>(&s_xq[q][sbi * 256 + lane * 8]);
                const float xs = s_xsc[q][sbi * 8 + (lane >> 2)];
                a0[q] += dot8_dp4a<CODE>(w00, w01, ws0, wm0, xq, xs);
                a1[q] += dot8_dp4a<CODE>(w10, w11, ws1, wm1, xq, xs);
            }
        }
        #pragma unroll 1
        for (int q = 0; q < cnt; ++q) {
            const float v0 = wsum32(a0[q]);
            const float v1 = wsum32(a1[q]);
            if (lane == 0) {
                hs[q][warp * 16 + g * 2 + 0] = v0;
                hs[q][warp * 16 + g * 2 + 1] = v1;
            }
        }
    }
    __syncthreads();

    // Warps 0..cnt-1 concurrently run the exact same epilogue as single-pair W1
    if (warp < cnt) {
        const int p = it_p[it * 4 + warp];
        epilogue_act_q32_128(hs[warp], lane, clamp_scale, hbuf_aq_ptr(hbuf, p) + chunk * 128, hbuf_as_ptr(hbuf, p) + chunk * 4);
    }
}

