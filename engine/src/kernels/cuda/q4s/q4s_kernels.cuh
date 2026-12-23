// q4s: part of the Q4S expert monolith: the scalar decode and prefill kernels (monolith lines 271-677)
// q4s_kernels.cuh - part of the Q4S expert monolith: the scalar decode and prefill kernels (monolith lines 271-677)

#pragma once

// -----------------------------------------------------------------------------
// Kernel 1: FWHT-128 rotation (M rows x K floats, K % 128 == 0)
// -----------------------------------------------------------------------------
__global__ void __launch_bounds__(128)
k_q4s_fwht128(const float* x, float* y, int n128) {
    const int blk = static_cast<int>(blockIdx.x) * (static_cast<int>(blockDim.x) >> 5) +
                    (static_cast<int>(threadIdx.x) >> 5);
    const int lane = static_cast<int>(threadIdx.x) & 31;
    if (blk >= n128) return;
    const size_t off = static_cast<size_t>(blk) * 128 + static_cast<size_t>(lane) * 4;
    const float4 f = *reinterpret_cast<const float4*>(x + off);
    float v0 = f.x, v1 = f.y, v2 = f.z, v3 = f.w;
    fwht128_warp(v0, v1, v2, v3, lane);
    *reinterpret_cast<float4*>(y + off) = make_float4(v0, v1, v2, v3);
}

// -----------------------------------------------------------------------------
// Kernel 2 & 3: Decode / Verify Grouped Q4S (GU, Act, DN)
// 100% CUDA/HIP Graph capturable, 0-ULP bit-identical, 0 stack / 0 local arrays.
// -----------------------------------------------------------------------------
template <bool DN>
__global__ void __launch_bounds__(128, 6)
k_q4s_grouped_gemv(const unsigned long long* __restrict__ grp_ptr,
                   const int32_t* __restrict__ grp_start,
                   const int32_t* __restrict__ n_groups_dev,
                   int cap_groups,
                   const int32_t* __restrict__ ent_dst,
                   const int32_t* __restrict__ ent_tok,
                   const float* __restrict__ act_in,
                   float* __restrict__ out,
                   int rows,
                   int K,
                   const uint32_t* __restrict__ e8p,
                   const uint32_t* __restrict__ trit) {
    __shared__ __align__(16) uint32_t s_tab[512];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;
    const int ng = n_groups_dev ? min(n_groups_dev[0], cap_groups) : cap_groups;
    const int nsb = K >> 8;
    const int g_sub = lane >> 3;
    const int idx0 = lane * 8;
    int tab_kind = 0;

    for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        if (!blob) continue;
        const int s0 = grp_start[g];
        const int s1 = grp_start[g + 1];
        if (s1 <= s0) continue;

        const Q4sBlobHeader* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
        const int code = DN ? static_cast<int>(hdr->dn_code) : static_cast<int>(hdr->gu_code);
        const int sbb = sb_bytes(code);
        if (sbb == 0) continue;

        ensure_tab_dyn(code, tab_kind, s_tab, e8p, trit, tid, 128);

        const uint8_t* body = blob + kQ4sHeaderBytes;
        const uint8_t* wbase = body + (DN ? hdr->dn_off : hdr->gu_off);
        const int safe_row = (row < rows) ? row : (rows - 1);
        const uint8_t* rowp = wbase + static_cast<size_t>(safe_row) * static_cast<size_t>(nsb) * static_cast<size_t>(sbb);
        const bool is_sgn = code_signed(code);
        const float half = sk_half(code);

        for (int e0 = s0; e0 < s1; e0 += 4) {
            const int cnt = min(4, s1 - e0);
            const int o0 = (DN ? (e0 + 0) : ent_tok[e0 + 0]) * K;
            const int o1 = (cnt > 1) ? ((DN ? (e0 + 1) : ent_tok[e0 + 1]) * K) : o0;
            const int o2 = (cnt > 2) ? ((DN ? (e0 + 2) : ent_tok[e0 + 2]) * K) : o0;
            const int o3 = (cnt > 3) ? ((DN ? (e0 + 3) : ent_tok[e0 + 3]) * K) : o0;

            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            if (row < rows) {
#pragma unroll 1
                for (int sb = 0; sb < nsb; ++sb) {
                    const uint8_t* blk = rowp + static_cast<size_t>(sb) * static_cast<size_t>(sbb);
                    const float D = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16_u(blk))));
                    const float eff = D * div255(blk[2 + g_sub]);
                    uint32_t w0, w1;
                    unpack8_dyn(code, blk, lane, s_tab, w0, w1);
                    float q0, q1, q2, q3, q4, q5, q6, q7;
                    decode_q8_f32(w0, w1, is_sgn, half, q0, q1, q2, q3, q4, q5, q6, q7);
                    const int xoff = sb * 256 + idx0;
                    a0 = fmaf(eff, dot8_fma(q0, q1, q2, q3, q4, q5, q6, q7, act_in + (o0 + xoff)), a0);
                    if (cnt > 1) a1 = fmaf(eff, dot8_fma(q0, q1, q2, q3, q4, q5, q6, q7, act_in + (o1 + xoff)), a1);
                    if (cnt > 2) a2 = fmaf(eff, dot8_fma(q0, q1, q2, q3, q4, q5, q6, q7, act_in + (o2 + xoff)), a2);
                    if (cnt > 3) a3 = fmaf(eff, dot8_fma(q0, q1, q2, q3, q4, q5, q6, q7, act_in + (o3 + xoff)), a3);
                }
            }
            a0 = warp_sum(a0);
            if (cnt > 1) a1 = warp_sum(a1);
            if (cnt > 2) a2 = warp_sum(a2);
            if (cnt > 3) a3 = warp_sum(a3);

            if (lane == 0 && row < rows) {
                if constexpr (DN) {
                    const size_t d0 = static_cast<size_t>(ent_dst ? ent_dst[e0 + 0] : (e0 + 0));
                    out[d0 * static_cast<size_t>(rows) + row] = a0;
                    if (cnt > 1) {
                        const size_t d1 = static_cast<size_t>(ent_dst ? ent_dst[e0 + 1] : (e0 + 1));
                        out[d1 * static_cast<size_t>(rows) + row] = a1;
                    }
                    if (cnt > 2) {
                        const size_t d2 = static_cast<size_t>(ent_dst ? ent_dst[e0 + 2] : (e0 + 2));
                        out[d2 * static_cast<size_t>(rows) + row] = a2;
                    }
                    if (cnt > 3) {
                        const size_t d3 = static_cast<size_t>(ent_dst ? ent_dst[e0 + 3] : (e0 + 3));
                        out[d3 * static_cast<size_t>(rows) + row] = a3;
                    }
                } else {
                    out[static_cast<size_t>(e0 + 0) * static_cast<size_t>(rows) + row] = a0;
                    if (cnt > 1) out[static_cast<size_t>(e0 + 1) * static_cast<size_t>(rows) + row] = a1;
                    if (cnt > 2) out[static_cast<size_t>(e0 + 2) * static_cast<size_t>(rows) + row] = a2;
                    if (cnt > 3) out[static_cast<size_t>(e0 + 3) * static_cast<size_t>(rows) + row] = a3;
                }
            }
        }
    }
}

// Stage 2 for decode / verify: per group g, for e in [grp_start[g], grp_start[g+1]),
// computes a = FWHT128( (silu(gate) * up) / S_xd ) (dividing by 1 when !has_sxd).
__global__ void __launch_bounds__(256)
k_q4s_grouped_act(const unsigned long long* __restrict__ grp_ptr,
                  const int32_t* __restrict__ grp_start,
                  const int32_t* __restrict__ n_groups_dev,
                  int cap_groups,
                  const float* __restrict__ gu_scratch,
                  float* __restrict__ act_scratch,
                  int n_ff) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int nwarps = static_cast<int>(blockDim.x) >> 5;
    const int n128 = n_ff >> 7;
    const int ng = n_groups_dev ? min(n_groups_dev[0], cap_groups) : cap_groups;

    for (int g = static_cast<int>(blockIdx.x); g < ng; g += static_cast<int>(gridDim.x)) {
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        if (!blob) continue;
        const int s0 = grp_start[g];
        const int s1 = grp_start[g + 1];
        if (s1 <= s0) continue;

        const Q4sBlobHeader* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
        const bool has_sxd = ((hdr->flags & kQ4sFlagHasSxd) != 0) && (hdr->sxd_off >= 0);
        const __half* sxd = has_sxd ? reinterpret_cast<const __half*>(blob + kQ4sHeaderBytes + hdr->sxd_off) : nullptr;

        for (int e = s0; e < s1; ++e) {
            const float* g_row = gu_scratch + static_cast<size_t>(e) * static_cast<size_t>(2 * n_ff);
            float* a_row = act_scratch + static_cast<size_t>(e) * static_cast<size_t>(n_ff);
            for (int b = warp; b < n128; b += nwarps) {
                const int idx = b * 128 + lane * 4;
                float v0 = q4_silu(g_row[idx + 0]) * g_row[n_ff + idx + 0];
                float v1 = q4_silu(g_row[idx + 1]) * g_row[n_ff + idx + 1];
                float v2 = q4_silu(g_row[idx + 2]) * g_row[n_ff + idx + 2];
                float v3 = q4_silu(g_row[idx + 3]) * g_row[n_ff + idx + 3];
                if (sxd != nullptr) {
                    v0 /= __half2float(sxd[idx + 0]);
                    v1 /= __half2float(sxd[idx + 1]);
                    v2 /= __half2float(sxd[idx + 2]);
                    v3 /= __half2float(sxd[idx + 3]);
                }
                fwht128_warp(v0, v1, v2, v3, lane);
                *reinterpret_cast<float4*>(a_row + idx) = make_float4(v0, v1, v2, v3);
            }
        }
    }
}

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
// -----------------------------------------------------------------------------
// Cleanroom zero-I2F dp4a (0x4B400000) Q4S Decode / Verify Kernels (CUDA sm_61+)
// 2 rows/warp (8 rows/CTA), cooperative SMEM int8 activation staging, fused
// SwiGLU + FWHT-128 + int8 quantization in Stage 2. 100% Graph-capturable, 0 spills.
// -----------------------------------------------------------------------------
template <bool DN>
__global__ void __launch_bounds__(128, 4)
k_q4s_grouped_dp4a(const unsigned long long* __restrict__ grp_ptr,
                   const int32_t* __restrict__ grp_start,
                   const int32_t* __restrict__ n_groups_dev,
                   int cap_groups,
                   const int32_t* __restrict__ ent_dst,
                   const int32_t* __restrict__ ent_tok,
                   const void* __restrict__ act_in,
                   size_t dn_xs_byte_off,
                   float* __restrict__ out,
                   int rows,
                   int K,
                   const uint32_t* __restrict__ e8p,
                   const uint32_t* __restrict__ trit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 610
    (void) grp_ptr; (void) grp_start; (void) n_groups_dev; (void) cap_groups;
    (void) ent_dst; (void) ent_tok; (void) act_in; (void) dn_xs_byte_off;
    (void) out; (void) rows; (void) K; (void) e8p; (void) trit;
    __trap();
#else
    __shared__ __align__(16) uint32_t s_tab[512];
    __shared__ __align__(16) uint32_t s_xq[4][512];   // up to 4 entries x 2048 int8
    __shared__ __align__(16) float s_xs[4][32];       // up to 4 entries x 32 64-elem group scales
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r0 = static_cast<int>(blockIdx.x) * 8 + warp * 2;
    const int r1 = r0 + 1;
    const int ng = n_groups_dev ? min(n_groups_dev[0], cap_groups) : cap_groups;
    const int nsb = K >> 8;
    const int ngr = K >> 6;
    const int nw_row = K >> 2;
    const int g_sub = lane >> 3;
    int tab_kind = 0;

    for (int g = static_cast<int>(blockIdx.y); g < ng; g += static_cast<int>(gridDim.y)) {
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        if (!blob) continue;
        const int s0 = grp_start[g];
        const int s1 = grp_start[g + 1];
        if (s1 <= s0) continue;

        const Q4sBlobHeader* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
        const int code = DN ? static_cast<int>(hdr->dn_code) : static_cast<int>(hdr->gu_code);
        const int sbb = sb_bytes(code);
        if (sbb == 0) continue;

        ensure_tab_dyn(code, tab_kind, s_tab, e8p, trit, tid, 128);

        const uint8_t* body = blob + kQ4sHeaderBytes;
        const uint8_t* wbase = body + (DN ? hdr->dn_off : hdr->gu_off);
        const int sr0 = (r0 < rows) ? r0 : (rows - 1);
        const int sr1 = (r1 < rows) ? r1 : (rows - 1);
        const size_t row_stride = static_cast<size_t>(nsb) * static_cast<size_t>(sbb);
        const uint8_t* rowp0 = wbase + static_cast<size_t>(sr0) * row_stride;
        const uint8_t* rowp1 = wbase + static_cast<size_t>(sr1) * row_stride;
        const bool is_sgn = code_signed(code);
        const uint32_t kC = is_sgn ? 0u : (((1u << code) - 1u) * 0x01010101u);
        const float hscale = is_sgn ? 1.0f : 0.5f;

        for (int e0 = s0; e0 < s1; e0 += 4) {
            const int cnt = min(4, s1 - e0);
            if constexpr (!DN) {
                const float* xr = reinterpret_cast<const float*>(act_in);
                const int total_g = cnt * ngr;
                for (int idx = warp; idx < total_g; idx += 4) {
                    const int j = idx / ngr;
                    const int gi = idx - j * ngr;
                    const int tok = ent_tok[e0 + j];
                    const float2 v = *reinterpret_cast<const float2*>(
                        xr + static_cast<size_t>(tok) * static_cast<size_t>(K) + gi * 64 + lane * 2);
                    float am = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
                    for (int off = 16; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(kFullMask, am, off));
                    const float sc = (am > 0.0f && isfinite(am)) ? (am * (1.0f / 127.0f)) : 0.0f;
                    const float inv = (am > 0.0f && isfinite(am)) ? (127.0f / am) : 0.0f;
                    const int q0 = max(-127, min(127, __float2int_rn(v.x * inv)));
                    const int q1 = max(-127, min(127, __float2int_rn(v.y * inv)));
                    const uint32_t lo16 = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q0))) |
                                          (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q1))) << 8);
                    const uint32_t hi16 = __shfl_xor_sync(kFullMask, lo16, 1);
                    if ((lane & 1) == 0) s_xq[j][gi * 16 + (lane >> 1)] = lo16 | (hi16 << 16);
                    if (lane == 0) s_xs[j][gi] = sc;
                }
            } else {
                const uint32_t* xq_all = reinterpret_cast<const uint32_t*>(act_in);
                const float* xs_all = reinterpret_cast<const float*>(
                    reinterpret_cast<const uint8_t*>(act_in) + dn_xs_byte_off);
                const int total_w = cnt * nw_row;
                for (int idx = tid; idx < total_w; idx += 128) {
                    const int j = idx / nw_row;
                    const int wi = idx - j * nw_row;
                    s_xq[j][wi] = xq_all[static_cast<size_t>(e0 + j) * static_cast<size_t>(nw_row) + wi];
                }
                const int total_g = cnt * ngr;
                for (int idx = tid; idx < total_g; idx += 128) {
                    const int j = idx / ngr;
                    const int gi = idx - j * ngr;
                    s_xs[j][gi] = xs_all[static_cast<size_t>(e0 + j) * static_cast<size_t>(ngr) + gi];
                }
            }
            __syncthreads();

            float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
            float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;
            if (r0 < rows) {
#pragma unroll 1
                for (int sb = 0; sb < nsb; ++sb) {
                    const uint8_t* blk0 = rowp0 + static_cast<size_t>(sb) * static_cast<size_t>(sbb);
                    const uint8_t* blk1 = rowp1 + static_cast<size_t>(sb) * static_cast<size_t>(sbb);
                    const float D0 = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16_u(blk0))));
                    const float D1 = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16_u(blk1))));
                    const float eff0 = D0 * div255(blk0[2 + g_sub]) * hscale;
                    const float eff1 = D1 * div255(blk1[2 + g_sub]) * hscale;
                    uint32_t w0a, w1a, w0b, w1b;
                    unpack8_dyn(code, blk0, lane, s_tab, w0a, w1a);
                    unpack8_dyn(code, blk1, lane, s_tab, w0b, w1b);
                    if (!is_sgn) {
                        w0a = swar_sub4(w0a << 1, kC);
                        w1a = swar_sub4(w1a << 1, kC);
                        w0b = swar_sub4(w0b << 1, kC);
                        w1b = swar_sub4(w1b << 1, kC);
                    }
                    const int gi = sb * 4 + g_sub;
                    const int wi = sb * 64 + lane * 2;
                    {
                        const int x0 = static_cast<int>(s_xq[0][wi]);
                        const int x1 = static_cast<int>(s_xq[0][wi + 1]);
                        const float xs = s_xs[0][gi];
                        int sa = __dp4a(static_cast<int>(w0a), x0, 0x4B400000);
                        sa = __dp4a(static_cast<int>(w1a), x1, sa);
                        a00 = fmaf(eff0 * xs, __uint_as_float(static_cast<uint32_t>(sa)) - 12582912.0f, a00);
                        int sb_v = __dp4a(static_cast<int>(w0b), x0, 0x4B400000);
                        sb_v = __dp4a(static_cast<int>(w1b), x1, sb_v);
                        a10 = fmaf(eff1 * xs, __uint_as_float(static_cast<uint32_t>(sb_v)) - 12582912.0f, a10);
                    }
                    if (cnt > 1) {
                        const int x0 = static_cast<int>(s_xq[1][wi]);
                        const int x1 = static_cast<int>(s_xq[1][wi + 1]);
                        const float xs = s_xs[1][gi];
                        int sa = __dp4a(static_cast<int>(w0a), x0, 0x4B400000);
                        sa = __dp4a(static_cast<int>(w1a), x1, sa);
                        a01 = fmaf(eff0 * xs, __uint_as_float(static_cast<uint32_t>(sa)) - 12582912.0f, a01);
                        int sb_v = __dp4a(static_cast<int>(w0b), x0, 0x4B400000);
                        sb_v = __dp4a(static_cast<int>(w1b), x1, sb_v);
                        a11 = fmaf(eff1 * xs, __uint_as_float(static_cast<uint32_t>(sb_v)) - 12582912.0f, a11);
                    }
                    if (cnt > 2) {
                        const int x0 = static_cast<int>(s_xq[2][wi]);
                        const int x1 = static_cast<int>(s_xq[2][wi + 1]);
                        const float xs = s_xs[2][gi];
                        int sa = __dp4a(static_cast<int>(w0a), x0, 0x4B400000);
                        sa = __dp4a(static_cast<int>(w1a), x1, sa);
                        a02 = fmaf(eff0 * xs, __uint_as_float(static_cast<uint32_t>(sa)) - 12582912.0f, a02);
                        int sb_v = __dp4a(static_cast<int>(w0b), x0, 0x4B400000);
                        sb_v = __dp4a(static_cast<int>(w1b), x1, sb_v);
                        a12 = fmaf(eff1 * xs, __uint_as_float(static_cast<uint32_t>(sb_v)) - 12582912.0f, a12);
                    }
                    if (cnt > 3) {
                        const int x0 = static_cast<int>(s_xq[3][wi]);
                        const int x1 = static_cast<int>(s_xq[3][wi + 1]);
                        const float xs = s_xs[3][gi];
                        int sa = __dp4a(static_cast<int>(w0a), x0, 0x4B400000);
                        sa = __dp4a(static_cast<int>(w1a), x1, sa);
                        a03 = fmaf(eff0 * xs, __uint_as_float(static_cast<uint32_t>(sa)) - 12582912.0f, a03);
                        int sb_v = __dp4a(static_cast<int>(w0b), x0, 0x4B400000);
                        sb_v = __dp4a(static_cast<int>(w1b), x1, sb_v);
                        a13 = fmaf(eff1 * xs, __uint_as_float(static_cast<uint32_t>(sb_v)) - 12582912.0f, a13);
                    }
                }
            }
            a00 = warp_sum(a00); a10 = warp_sum(a10);
            if (cnt > 1) { a01 = warp_sum(a01); a11 = warp_sum(a11); }
            if (cnt > 2) { a02 = warp_sum(a02); a12 = warp_sum(a12); }
            if (cnt > 3) { a03 = warp_sum(a03); a13 = warp_sum(a13); }

            if (lane == 0 && r0 < rows) {
                const bool has_r1 = (r1 < rows);
                if constexpr (DN) {
                    const size_t d0 = static_cast<size_t>(ent_dst ? ent_dst[e0 + 0] : (e0 + 0)) * static_cast<size_t>(rows);
                    out[d0 + r0] = a00; if (has_r1) out[d0 + r1] = a10;
                    if (cnt > 1) {
                        const size_t d1 = static_cast<size_t>(ent_dst ? ent_dst[e0 + 1] : (e0 + 1)) * static_cast<size_t>(rows);
                        out[d1 + r0] = a01; if (has_r1) out[d1 + r1] = a11;
                    }
                    if (cnt > 2) {
                        const size_t d2 = static_cast<size_t>(ent_dst ? ent_dst[e0 + 2] : (e0 + 2)) * static_cast<size_t>(rows);
                        out[d2 + r0] = a02; if (has_r1) out[d2 + r1] = a12;
                    }
                    if (cnt > 3) {
                        const size_t d3 = static_cast<size_t>(ent_dst ? ent_dst[e0 + 3] : (e0 + 3)) * static_cast<size_t>(rows);
                        out[d3 + r0] = a03; if (has_r1) out[d3 + r1] = a13;
                    }
                } else {
                    out[static_cast<size_t>(e0 + 0) * static_cast<size_t>(rows) + r0] = a00;
                    if (has_r1) out[static_cast<size_t>(e0 + 0) * static_cast<size_t>(rows) + r1] = a10;
                    if (cnt > 1) {
                        out[static_cast<size_t>(e0 + 1) * static_cast<size_t>(rows) + r0] = a01;
                        if (has_r1) out[static_cast<size_t>(e0 + 1) * static_cast<size_t>(rows) + r1] = a11;
                    }
                    if (cnt > 2) {
                        out[static_cast<size_t>(e0 + 2) * static_cast<size_t>(rows) + r0] = a02;
                        if (has_r1) out[static_cast<size_t>(e0 + 2) * static_cast<size_t>(rows) + r1] = a12;
                    }
                    if (cnt > 3) {
                        out[static_cast<size_t>(e0 + 3) * static_cast<size_t>(rows) + r0] = a03;
                        if (has_r1) out[static_cast<size_t>(e0 + 3) * static_cast<size_t>(rows) + r1] = a13;
                    }
                }
            }
            __syncthreads();
        }
    }
#endif
}

// Fused Stage 2 for dp4a decode: SwiGLU / S_xd -> FWHT-128 -> in-register 64-elem int8 quantization into act_scratch.
__global__ void __launch_bounds__(256)
k_q4s_grouped_act_dp4a(const unsigned long long* __restrict__ grp_ptr,
                       const int32_t* __restrict__ grp_start,
                       const int32_t* __restrict__ n_groups_dev,
                       int cap_groups,
                       const float* __restrict__ gu_scratch,
                       void* __restrict__ act_scratch,
                       size_t dn_xs_byte_off,
                       int n_ff) {
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int nwarps = static_cast<int>(blockDim.x) >> 5;
    const int n128 = n_ff >> 7;
    const int ngr = n_ff >> 6;
    const int ng = n_groups_dev ? min(n_groups_dev[0], cap_groups) : cap_groups;
    uint8_t* xq_base = reinterpret_cast<uint8_t*>(act_scratch);
    float* xs_base = reinterpret_cast<float*>(xq_base + dn_xs_byte_off);

    for (int g = static_cast<int>(blockIdx.x); g < ng; g += static_cast<int>(gridDim.x)) {
        const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
        if (!blob) continue;
        const int s0 = grp_start[g];
        const int s1 = grp_start[g + 1];
        if (s1 <= s0) continue;

        const Q4sBlobHeader* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
        const bool has_sxd = ((hdr->flags & kQ4sFlagHasSxd) != 0) && (hdr->sxd_off >= 0);
        const __half* sxd = has_sxd ? reinterpret_cast<const __half*>(blob + kQ4sHeaderBytes + hdr->sxd_off) : nullptr;

        for (int e = s0; e < s1; ++e) {
            const float* g_row = gu_scratch + static_cast<size_t>(e) * static_cast<size_t>(2 * n_ff);
            uint8_t* xq_row = xq_base + static_cast<size_t>(e) * static_cast<size_t>(n_ff);
            float* xs_row = xs_base + static_cast<size_t>(e) * static_cast<size_t>(ngr);
            for (int b = warp; b < n128; b += nwarps) {
                const int idx = b * 128 + lane * 4;
                float v0 = q4_silu(g_row[idx + 0]) * g_row[n_ff + idx + 0];
                float v1 = q4_silu(g_row[idx + 1]) * g_row[n_ff + idx + 1];
                float v2 = q4_silu(g_row[idx + 2]) * g_row[n_ff + idx + 2];
                float v3 = q4_silu(g_row[idx + 3]) * g_row[n_ff + idx + 3];
                if (sxd != nullptr) {
                    v0 /= __half2float(sxd[idx + 0]);
                    v1 /= __half2float(sxd[idx + 1]);
                    v2 /= __half2float(sxd[idx + 2]);
                    v3 /= __half2float(sxd[idx + 3]);
                }
                fwht128_warp(v0, v1, v2, v3, lane);
                // 16 consecutive lanes x 4 floats = 64 floats = 1 quantization group (half-warp reduce).
                float am = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
                for (int off = 8; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(kFullMask, am, off));
                const float sc = (am > 0.0f && isfinite(am)) ? (am * (1.0f / 127.0f)) : 0.0f;
                const float inv = (am > 0.0f && isfinite(am)) ? (127.0f / am) : 0.0f;
                const uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v0 * inv)))));
                const uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v1 * inv)))));
                const uint32_t q2 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v2 * inv)))));
                const uint32_t q3 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(v3 * inv)))));
                *reinterpret_cast<uint32_t*>(xq_row + idx) = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
                if ((lane & 15) == 0) xs_row[b * 2 + (lane >> 4)] = sc;
            }
        }
    }
}
#endif  // !STRATA_USE_HIP && !__HIPCC__

// -----------------------------------------------------------------------------
// Prefill kernels: tile builder, parallel Stage 2, 0-ULP scalar tiled fallback,
// and CUDA sm_70+ exact-integer FP16 Tensor-Core kernels.
// -----------------------------------------------------------------------------

constexpr int kScalarTileN = 16;
constexpr int kTcM = 64;
constexpr int kTcN = 32;
constexpr int kTcLd = 72;
constexpr int kTcCl = kTcM + 4;

// Small copy kernel for mapped host -> device group table upload (zero copy-engine stall, zero stack frame).
__global__ void __launch_bounds__(128)
k_q4s_copy_u32(uint32_t* __restrict__ dst, const uint32_t* __restrict__ src, int nw) {
    for (int i = static_cast<int>(threadIdx.x); i < nw; i += static_cast<int>(blockDim.x)) {
        dst[i] = src[i];
    }
}

// Build tile lists for prefill on device (1 block of 256 threads).
// If by_code == false: builds a single unified tile list (tile_n = 16) in slot 0.
// If by_code == true: builds per-code compacted tile lists for c in 1..8 (tile_n = 32 for TC codes {1,3..8},
// tile_n = 16 for code 2 S2_K) at offsets c * tile_stride, with counts in code_ntiles[c].
// Also populates ent_grp[e] = g when ent_grp != nullptr.
__global__ void __launch_bounds__(256)
k_q4s_build_tiles(const unsigned long long* __restrict__ grp_ptr,
                  const int32_t* __restrict__ grp_start,
                  int n_groups,
                  int n_entries,
                  int is_dn,
                  int by_code,
                  int tile_stride,
                  int32_t* __restrict__ tile_g,
                  int32_t* __restrict__ tile_j,
                  int32_t* __restrict__ code_ntiles,
                  int32_t* __restrict__ ent_grp,
                  int tc_tile_n = kTcN) {
    __shared__ int32_t s_off[16];
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 16) s_off[tid] = 0;
    __syncthreads();

    if (tid == 0) {
        if (!by_code) {
            int nt = 0;
            for (int g = 0; g < n_groups; ++g) {
                const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
                const int s0 = grp_start[g];
                const int s1 = grp_start[g + 1];
                if (!blob || s1 <= s0) continue;
                const int cnt = s1 - s0;
                const int ntg = (cnt + kScalarTileN - 1) / kScalarTileN;
                for (int j = 0; j < ntg; ++j) {
                    if (nt < tile_stride) {
                        tile_g[nt] = g;
                        tile_j[nt] = j;
                    }
                    ++nt;
                }
            }
            code_ntiles[0] = min(nt, tile_stride);
        } else {
            for (int g = 0; g < n_groups; ++g) {
                const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
                const int s0 = grp_start[g];
                const int s1 = grp_start[g + 1];
                if (!blob || s1 <= s0) continue;
                const Q4sBlobHeader* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
                const int c = (is_dn ? static_cast<int>(hdr->dn_code) : static_cast<int>(hdr->gu_code)) & 15;
                if (c < 1 || c > 8) continue;
                const int tn = (by_code == 3) ? 192 : ((by_code == 1 && c == 2) ? kScalarTileN : tc_tile_n);
                const int cnt = s1 - s0;
                const int ntg = (cnt + tn - 1) / tn;
                const int base = c * tile_stride;
                int pos = s_off[c];
                for (int j = 0; j < ntg; ++j) {
                    if (pos < tile_stride) {
                        tile_g[base + pos] = g;
                        tile_j[base + pos] = j;
                        ++pos;
                    }
                }
                s_off[c] = pos;
            }
            for (int c = 0; c < 9; ++c) code_ntiles[c] = s_off[c];
        }
    }

    if (ent_grp != nullptr) {
        for (int g = 0; g < n_groups; ++g) {
            const int s0 = grp_start[g];
            const int s1 = grp_start[g + 1];
            for (int e = s0 + tid; e < s1; e += 256) {
                if (e >= 0 && e < n_entries) ent_grp[e] = g;
            }
        }
    }
}

// Parallel Stage 2 for prefill: 1 block per entry e in [0, n_entries).
__global__ void __launch_bounds__(256)
k_q4s_prefill_act(const unsigned long long* __restrict__ grp_ptr,
                  const int32_t* __restrict__ ent_grp,
                  int n_entries,
                  const float* __restrict__ gu_scratch,
                  float* __restrict__ act_scratch,
                  int n_ff) {
    const int e = static_cast<int>(blockIdx.x);
    if (e >= n_entries) return;
    const int g = ent_grp[e];
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    if (!blob) return;

    const Q4sBlobHeader* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
    const bool has_sxd = ((hdr->flags & kQ4sFlagHasSxd) != 0) && (hdr->sxd_off >= 0);
    const __half* sxd = has_sxd ? reinterpret_cast<const __half*>(blob + kQ4sHeaderBytes + hdr->sxd_off) : nullptr;

    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int nwarps = static_cast<int>(blockDim.x) >> 5;
    const int n128 = n_ff >> 7;
    const float* g_row = gu_scratch + static_cast<size_t>(e) * static_cast<size_t>(2 * n_ff);
    float* a_row = act_scratch + static_cast<size_t>(e) * static_cast<size_t>(n_ff);

    for (int b = warp; b < n128; b += nwarps) {
        const int idx = b * 128 + lane * 4;
        float v0 = q4_silu(g_row[idx + 0]) * g_row[n_ff + idx + 0];
        float v1 = q4_silu(g_row[idx + 1]) * g_row[n_ff + idx + 1];
        float v2 = q4_silu(g_row[idx + 2]) * g_row[n_ff + idx + 2];
        float v3 = q4_silu(g_row[idx + 3]) * g_row[n_ff + idx + 3];
        if (sxd != nullptr) {
            v0 /= __half2float(sxd[idx + 0]);
            v1 /= __half2float(sxd[idx + 1]);
            v2 /= __half2float(sxd[idx + 2]);
            v3 /= __half2float(sxd[idx + 3]);
        }
        fwht128_warp(v0, v1, v2, v3, lane);
        *reinterpret_cast<float4*>(a_row + idx) = make_float4(v0, v1, v2, v3);
    }
}

// 0-ULP scalar tile-grouped kernel (weights read once per tile of up to 16 entries).
// Shared-memory accumulators s_acc[4][16][33] (8.25 KiB, zero bank conflicts) -> ZERO local arrays, ~40 regs.
template <bool DN>
__global__ void __launch_bounds__(128)
k_q4s_scalar_tile(const unsigned long long* __restrict__ grp_ptr,
                  const int32_t* __restrict__ grp_start,
                  const int32_t* __restrict__ tile_g,
                  const int32_t* __restrict__ tile_j,
                  const int32_t* __restrict__ ntiles_ptr,
                  const int32_t* __restrict__ ent_dst,
                  const int32_t* __restrict__ ent_tok,
                  const float* __restrict__ act_in,
                  float* __restrict__ out,
                  int rows,
                  int K,
                  const uint32_t* __restrict__ e8p,
                  const uint32_t* __restrict__ trit) {
    __shared__ __align__(16) uint32_t s_tab[512];
    __shared__ float s_acc[4][kScalarTileN][33];
    __shared__ int32_t s_idx[kScalarTileN];
    __shared__ int32_t s_dst[kScalarTileN];

    const int tile = static_cast<int>(blockIdx.y);
    if (tile >= ntiles_ptr[0]) return;
    const int g = tile_g[tile];
    const int jt = tile_j[tile];
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g]);
    if (!blob) return;

    const int s0 = grp_start[g];
    const int s1 = grp_start[g + 1];
    const int first = s0 + jt * kScalarTileN;
    const int cnt = min(kScalarTileN, s1 - first);
    if (cnt <= 0) return;

    const Q4sBlobHeader* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
    const int code = DN ? static_cast<int>(hdr->dn_code) : static_cast<int>(hdr->gu_code);
    const int sbb = sb_bytes(code);
    if (sbb == 0) return;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row = static_cast<int>(blockIdx.x) * 4 + warp;

    if (tid < cnt) {
        const int e = first + tid;
        s_idx[tid] = DN ? e : ent_tok[e];
        s_dst[tid] = DN ? (ent_dst ? ent_dst[e] : e) : e;
    }
    if (code == 7) {
        for (int i = tid; i < 512; i += 128) s_tab[i] = e8p[i];
    } else if (code == 1) {
        for (int i = tid; i < 512; i += 128) s_tab[i] = trit[i];
    }
    for (int t = 0; t < cnt; ++t) {
        s_acc[warp][t][lane] = 0.0f;
    }
    __syncthreads();

    if (row < rows) {
        const uint8_t* body = blob + kQ4sHeaderBytes;
        const uint8_t* wbase = body + (DN ? hdr->dn_off : hdr->gu_off);
        const int nsb = K >> 8;
        const int g_sub = lane >> 3;
        const int idx0 = lane * 8;
        const uint8_t* rowp = wbase + static_cast<size_t>(row) * static_cast<size_t>(nsb) * static_cast<size_t>(sbb);
        const bool is_sgn = code_signed(code);
        const float half = sk_half(code);

#pragma unroll 1
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = rowp + static_cast<size_t>(sb) * static_cast<size_t>(sbb);
            const float D = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16_u(blk))));
            const float eff = D * div255(blk[2 + g_sub]);
            uint32_t w0, w1;
            unpack8_dyn(code, blk, lane, s_tab, w0, w1);
            float q0, q1, q2, q3, q4, q5, q6, q7;
            decode_q8_f32(w0, w1, is_sgn, half, q0, q1, q2, q3, q4, q5, q6, q7);
            const int xoff = sb * 256 + idx0;
            for (int t = 0; t < cnt; ++t) {
                const float* xptr = act_in + static_cast<size_t>(s_idx[t]) * static_cast<size_t>(K) + xoff;
                const float s = dot8_fma(q0, q1, q2, q3, q4, q5, q6, q7, xptr);
                s_acc[warp][t][lane] = fmaf(eff, s, s_acc[warp][t][lane]);
            }
        }
        for (int t = 0; t < cnt; ++t) {
            const float v = warp_sum(s_acc[warp][t][lane]);
            if (lane == 0) {
                out[static_cast<size_t>(s_dst[t]) * static_cast<size_t>(rows) + row] = v;
            }
        }
    }
}

