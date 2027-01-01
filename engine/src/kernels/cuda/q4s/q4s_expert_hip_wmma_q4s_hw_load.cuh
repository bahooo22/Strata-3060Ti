// q4s: q4s_expert_hip_wmma_q4s_hw_load.cuh - q4s_hw_load

#pragma once

#if defined(Q4S_HW_GFX12)
typedef _Float16 q4s_wfrag_t __attribute__((ext_vector_type(8)));
#else
typedef _Float16 q4s_wfrag_t __attribute__((ext_vector_type(16)));
#endif
typedef float q4s_wacc_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ q4s_wfrag_t q4s_hw_load(const __half* row_k0, int lane) {
    q4s_wfrag_t f;
#if defined(Q4S_HW_GFX12)
    const uint4 v = *reinterpret_cast<const uint4*>(row_k0 + (lane >> 4) * 8);
    __builtin_memcpy(&f, &v, 16);
#else
    (void) lane;
    const uint4 v0 = *reinterpret_cast<const uint4*>(row_k0);
    const uint4 v1 = *reinterpret_cast<const uint4*>(row_k0 + 8);
    __builtin_memcpy(reinterpret_cast<char*>(&f), &v0, 16);
    __builtin_memcpy(reinterpret_cast<char*>(&f) + 16, &v1, 16);
#endif
    return f;
}

__device__ __forceinline__ q4s_wacc_t q4s_hw_mma(const q4s_wfrag_t& a, const q4s_wfrag_t& b, const q4s_wacc_t& c) {
#if defined(Q4S_HW_GFX12)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#elif defined(Q4S_HW_GFX11)
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#else
    (void) a; (void) b;
    return c;   // host pass / targets without WMMA: never launched (q4s_prefill_tc_available is false there)
#endif
}

__device__ __forceinline__ int q4s_hw_row_of(int i, int lane) {
#if defined(Q4S_HW_GFX12)
    return 8 * (lane >> 4) + i;
#else
    return 2 * i + (lane >> 4);
#endif
}

__device__ __forceinline__ uint32_t q4s_hw_pk(float a, float b) {
    const __half2 p = __floats2half2_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&p);
}

// 8 weights (w0, w1) -> 8 exact integers as fp16: signed codes q, the others 2 u - (2^bits - 1) (the half offset doubled).
template <int C>
__device__ __forceinline__ uint4 q4s_hw_decode8(uint32_t w0, uint32_t w1) {
    float q[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const uint32_t byte = ((j < 4 ? w0 : w1) >> (8 * (j & 3))) & 0xFFu;
        if constexpr (code_signed(C)) {
            q[j] = static_cast<float>(static_cast<int8_t>(byte));
        } else {
            constexpr float kC = (C == 2) ? 3.0f : (C == 3) ? 7.0f : (C == 4) ? 15.0f : (C == 5) ? 31.0f : 63.0f;
            q[j] = 2.0f * static_cast<float>(byte) - kC;
        }
    }
    return make_uint4(q4s_hw_pk(q[0], q[1]), q4s_hw_pk(q[2], q[3]), q4s_hw_pk(q[4], q[5]), q4s_hw_pk(q[6], q[7]));
}

// The activation split (the same numbers as the CUDA k_q4s_split_act): per 64-group, a power of two brings the group
// maximum to [2^10, 2^11); hi = fp16(x sc), lo = fp16(x sc - hi), isc = 1 / sc.  One wave32 per group.
__global__ void __launch_bounds__(256)
k_q4s_hw_split_act(const float* __restrict__ x, size_t n_groups,
                   __half* __restrict__ xh, __half* __restrict__ xl, float* __restrict__ isc_out) {
    const size_t gi = static_cast<size_t>(blockIdx.x) * (static_cast<size_t>(blockDim.x) >> 5) +
                      static_cast<size_t>(threadIdx.x >> 5);
    if (gi >= n_groups) return;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const float2 v = *reinterpret_cast<const float2*>(x + gi * 64 + lane * 2);
    float am = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        am = fmaxf(am, __shfl_xor_sync(kFullMask, am, off));
    }
    int e = static_cast<int>((__float_as_uint(am) >> 23) & 255u) - 127;
    e = min(max(e, -100), 100);
    const float sc = __uint_as_float(static_cast<unsigned>(127 + 10 - e) << 23);
    const float isc = __uint_as_float(static_cast<unsigned>(127 + e - 10) << 23);
    const float vx = v.x * sc;
    const float vy = v.y * sc;
    const __half h0 = __float2half_rn(vx);
    const __half h1 = __float2half_rn(vy);
    const __half l0 = __float2half_rn(vx - __half2float(h0));
    const __half l1 = __float2half_rn(vy - __half2float(h1));
    const __half2 hh = __halves2half2(h0, h1);
    const __half2 ll = __halves2half2(l0, l1);
    *reinterpret_cast<uint32_t*>(xh + gi * 64 + lane * 2) = *reinterpret_cast<const uint32_t*>(&hh);
    *reinterpret_cast<uint32_t*>(xl + gi * 64 + lane * 2) = *reinterpret_cast<const uint32_t*>(&ll);
    if (lane == 0) isc_out[gi] = isc;
}

constexpr int kHwNQ = kTcN / 16;   // 16-token WMMA column blocks per tile (2)
constexpr size_t kHwWsBytes = static_cast<size_t>(kTcM) * kTcLd * 2;          // weight tile, fp16
constexpr size_t kHwXBytes = static_cast<size_t>(kTcN) * kTcLd * 2;            // one activation tile, fp16
constexpr size_t kHwSmemBytes = kHwWsBytes + 2 * kHwXBytes + 2048 + kTcN * 4;  // + s_tab (codes 1, 7) + Sx
static_assert(static_cast<size_t>(kTcN) * kTcCl * 4 <= kHwWsBytes, "the epilogue tile Cb must fit in the weight tile");

// grid (ceil(rows / 64), tiles of code C), block 128 = 4 waves x 16 weight rows.  The weights are decoded straight from
// global memory (no staging); the activation tile of the next 64-group is prefetched into registers.
template <int C, bool DN>
__global__ void __launch_bounds__(128)
k_q4s_hw(const unsigned long long* __restrict__ grp_ptr,
         const int32_t* __restrict__ grp_start,
         const int32_t* __restrict__ tile_g,
         const int32_t* __restrict__ tile_j,
         const int32_t* __restrict__ ntiles_ptr,
         const int32_t* __restrict__ ent_dst,
         const int32_t* __restrict__ ent_tok,
         const __half* __restrict__ xh,
         const __half* __restrict__ xl,
         const float* __restrict__ xs,
         float* __restrict__ out,
         int rows,
         int K,
         const uint32_t* __restrict__ e8p,
         const uint32_t* __restrict__ trit) {
    __shared__ __align__(16) uint8_t smem[kHwSmemBytes];
    const int tile = static_cast<int>(blockIdx.y);
    if (tile >= ntiles_ptr[0]) return;
    const int g_id = tile_g[tile];
    const int jt = tile_j[tile];
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g_id]);
    if (!blob) return;
    const int s0 = grp_start[g_id];
    const int s1 = grp_start[g_id + 1];
    const int first = s0 + jt * kTcN;
    const int nt = min(kTcN, s1 - first);
    if (nt <= 0) return;

    const Q4sBlobHeader* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
    const uint8_t* wbase = blob + kQ4sHeaderBytes + (DN ? hdr->dn_off : hdr->gu_off);
    constexpr int SBB = sb_bytes(C);

    __half* Ws = reinterpret_cast<__half*>(smem);
    __half* Xh = reinterpret_cast<__half*>(smem + kHwWsBytes);
    __half* Xl = reinterpret_cast<__half*>(smem + kHwWsBytes + kHwXBytes);
    uint32_t* s_tab = reinterpret_cast<uint32_t*>(smem + kHwWsBytes + 2 * kHwXBytes);
    float* Sx = reinterpret_cast<float*>(smem + kHwWsBytes + 2 * kHwXBytes + 2048);
    float* Cb = reinterpret_cast<float*>(smem);   // the weight tile again, after the last group

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = static_cast<int>(blockIdx.x) * kTcM;
    const int nsb = K >> 8;
    const int ngr = K >> 6;
    const int wr = tid >> 1;
    const int grow = (row0 + wr < rows) ? (row0 + wr) : row0;
    const uint8_t* wrow = wbase + static_cast<size_t>(grow) * static_cast<size_t>(nsb) * SBB;

    const int xc8 = (tid & 7) * 8;
    const int xr0 = tid >> 3;  // 0..15
    const int xrow0 = (xr0 < nt) ? (DN ? (first + xr0) : ent_tok[first + xr0]) : -1;
    const int xrow1 = (xr0 + 16 < nt) ? (DN ? (first + xr0 + 16) : ent_tok[first + xr0 + 16]) : -1;
    const int sxrow = (tid < nt) ? (DN ? (first + tid) : ent_tok[first + tid]) : -1;

    fill_tab_static<C>(s_tab, e8p, trit, tid, 128);

    int arow[8];
    bool aok[8];
    const uint8_t* abase[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        arow[i] = warp * 16 + q4s_hw_row_of(i, lane);
        aok[i] = row0 + arow[i] < rows;
        abase[i] = wbase + static_cast<size_t>(aok[i] ? row0 + arow[i] : row0) * static_cast<size_t>(nsb) * SBB;
    }
    float tot[kHwNQ][8];
#pragma unroll
    for (int q = 0; q < kHwNQ; ++q)
#pragma unroll
        for (int i = 0; i < 8; ++i) tot[q][i] = 0.0f;

    uint4 rh0 = make_uint4(0, 0, 0, 0), rh1 = make_uint4(0, 0, 0, 0);
    uint4 rl0 = make_uint4(0, 0, 0, 0), rl1 = make_uint4(0, 0, 0, 0);
    float rs = 1.0f;
    auto fetch_x = [&](int gi) {
        if (xrow0 >= 0) {
            const size_t o = static_cast<size_t>(xrow0) * static_cast<size_t>(K) + static_cast<size_t>(gi) * 64 + xc8;
            rh0 = *reinterpret_cast<const uint4*>(xh + o);
            rl0 = *reinterpret_cast<const uint4*>(xl + o);
        }
        if (xrow1 >= 0) {
            const size_t o = static_cast<size_t>(xrow1) * static_cast<size_t>(K) + static_cast<size_t>(gi) * 64 + xc8;
            rh1 = *reinterpret_cast<const uint4*>(xh + o);
            rl1 = *reinterpret_cast<const uint4*>(xl + o);
        }
        if (tid < kTcN) {
            rs = (sxrow >= 0) ? xs[static_cast<size_t>(sxrow) * static_cast<size_t>(ngr) + gi] : 1.0f;
        }
    };
    auto store_x = [&]() {
        *reinterpret_cast<uint4*>(Xh + xr0 * kTcLd + xc8) = rh0;
        *reinterpret_cast<uint4*>(Xl + xr0 * kTcLd + xc8) = rl0;
        *reinterpret_cast<uint4*>(Xh + (xr0 + 16) * kTcLd + xc8) = rh1;
        *reinterpret_cast<uint4*>(Xl + (xr0 + 16) * kTcLd + xc8) = rl1;
        if (tid < kTcN) Sx[tid] = rs;
    };
    fetch_x(0);
    store_x();

    constexpr float kHalfScale = code_signed(C) ? 1.0f : 0.5f;

#pragma unroll 1
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = wrow + static_cast<size_t>(sb) * SBB;
        float Dh[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            Dh[i] = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16_u(abase[i] + static_cast<size_t>(sb) * SBB))));
        }
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int gi = sb * 4 + g;
            if (gi + 1 < nsb * 4) fetch_x(gi + 1);
            uint4* wd = reinterpret_cast<uint4*>(Ws + wr * kTcLd + (tid & 1) * 32);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t w0, w1;
                unpack8<C>(blk, g * 8 + (tid & 1) * 4 + c, s_tab, w0, w1);
                wd[c] = q4s_hw_decode8<C>(w0, w1);
            }
            __syncthreads();   // the group's weight tile and activation tile are complete

            q4s_wacc_t cg[kHwNQ];
#pragma unroll
            for (int q = 0; q < kHwNQ; ++q) cg[q] = q4s_wacc_t{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
            for (int k16 = 0; k16 < 4; ++k16) {
                const q4s_wfrag_t a = q4s_hw_load(Ws + (warp * 16 + (lane & 15)) * kTcLd + k16 * 16, lane);
#pragma unroll
                for (int q = 0; q < kHwNQ; ++q) {
                    if (q * 16 < nt) {   // block-uniform
                        const int off = (q * 16 + (lane & 15)) * kTcLd + k16 * 16;
                        cg[q] = q4s_hw_mma(a, q4s_hw_load(Xh + off, lane), cg[q]);
                        cg[q] = q4s_hw_mma(a, q4s_hw_load(Xl + off, lane), cg[q]);
                    }
                }
            }
            float eff[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                eff[i] = aok[i] ? (Dh[i] * div255(abase[i][static_cast<size_t>(sb) * SBB + 2 + g]) * kHalfScale) : 0.0f;
            }
#pragma unroll
            for (int q = 0; q < kHwNQ; ++q) {
                const float sx = Sx[q * 16 + (lane & 15)];
#pragma unroll
                for (int i = 0; i < 8; ++i) tot[q][i] += (eff[i] * sx) * cg[q][i];
            }
            __syncthreads();   // the weight and activation tiles are free again
            if (gi + 1 < nsb * 4) store_x();
        }
    }

#pragma unroll
    for (int q = 0; q < kHwNQ; ++q)
#pragma unroll
        for (int i = 0; i < 8; ++i) Cb[(q * 16 + (lane & 15)) * kTcCl + arow[i]] = tot[q][i];
    __syncthreads();

    for (int i = tid; i < kTcN * kTcM; i += 128) {
        const int c = i / kTcM;
        const int r = i - c * kTcM;
        if (c < nt && row0 + r < rows) {
            const int e = first + c;
            const size_t dst_row = DN ? static_cast<size_t>(ent_dst ? ent_dst[e] : e) : static_cast<size_t>(e);
            out[dst_row * static_cast<size_t>(rows) + row0 + r] = Cb[c * kTcCl + r];
        }
    }
}

template <int C, bool DN>
void launch_hw_code(const unsigned long long* grp_ptr, const int32_t* grp_start,
                    const int32_t* tile_g, const int32_t* tile_j, const int32_t* code_ntiles,
                    int tile_stride, int max_tiles_tc,
                    const int32_t* ent_dst, const int32_t* ent_tok,
                    const __half* xh, const __half* xl, const float* xs,
                    float* out, int rows, int K,
                    const uint32_t* e8p, const uint32_t* trit, cudaStream_t s) {
    const dim3 grid((rows + kTcM - 1) / kTcM, max_tiles_tc);
    k_q4s_hw<C, DN><<<grid, 128, 0, s>>>(
        grp_ptr, grp_start, tile_g + C * tile_stride, tile_j + C * tile_stride, code_ntiles + C,
        ent_dst, ent_tok, xh, xl, xs, out, rows, K, e8p, trit);
}

// The runtime gate: gfx11 / gfx12 Wave32 INT8 WMMA (or FP16 split if STRATA_Q4S_I8_WMMA=0), and gfx1030/1031/1032
// RDNA2 zero-spill fdot2 prefill. STRATA_Q4S_EXACT=1 or STRATA_Q4S_WMMA=0 keep the scalar tile.

#if defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__)
#define Q4S_HW_RDNA2 1
#endif

typedef int32_t q4s_i2_t __attribute__((ext_vector_type(2)));
typedef int32_t q4s_i4_t __attribute__((ext_vector_type(4)));
typedef int32_t q4s_i8_t __attribute__((ext_vector_type(8)));
typedef _Float16 q4s_h2_t __attribute__((ext_vector_type(2)));

// Carry-free SWAR decode of 8 weights -> 2 packed uint32 words of signed int8_t.
// Signed codes (1, 7, 8) are already exact signed int8 in w0, w1.
// Unsigned codes (3..6): 2*u - (2^C - 1) fits in [-63, +63]; adding (128 - kC) stays in [65, 191] (zero carry),
// then XOR 0x80 produces exact two's complement signed int8.
template <int C>
__device__ __forceinline__ uint2 q4s_hw_decode8_i8(uint32_t w0, uint32_t w1) {
    if constexpr (code_signed(C)) {
        return make_uint2(w0, w1);
    } else {
        constexpr uint32_t kC = (C == 2) ? 3u : (C == 3) ? 7u : (C == 4) ? 15u : (C == 5) ? 31u : 63u;
        constexpr uint32_t kBias = (128u - kC) * 0x01010101u;
        return make_uint2((((w0 << 1) + kBias) ^ 0x80808080u),
                          (((w1 << 1) + kBias) ^ 0x80808080u));
    }
}

// Fused Stage-2 prefill for HIP INT8 WMMA / RDNA2 sdot4: SwiGLU / S_xd -> FWHT-128 -> in-register per-64 INT8 quant
// directly into (xq_dn, xqs_dn), eliminating the FP32 act_scratch round-trip and separate k_q4s_hw_quant_i8 launch.
__global__ void __launch_bounds__(256)
k_q4s_prefill_act_i8(const unsigned long long* __restrict__ grp_ptr,
                     const int32_t* __restrict__ ent_grp,
                     int n_entries,
                     const float* __restrict__ gu_scratch,
                     int8_t* __restrict__ xq_dn,
                     float* __restrict__ xqs_dn,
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
    const int ngr = n_ff >> 6;
    const float* g_row = gu_scratch + static_cast<size_t>(e) * static_cast<size_t>(2 * n_ff);
    int8_t* xq_row = xq_dn + static_cast<size_t>(e) * static_cast<size_t>(n_ff);
    float* xs_row = xqs_dn + static_cast<size_t>(e) * static_cast<size_t>(ngr);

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

// Symmetric per-64-group activation quantizer for Wave32 INT8 WMMA: 1 wave32 per 64 floats -> int8[64] + float scale.
__global__ void __launch_bounds__(256)
k_q4s_hw_quant_i8(const float* __restrict__ x, size_t n_groups,
                  int8_t* __restrict__ xq, float* __restrict__ xqs) {
    const size_t gi = static_cast<size_t>(blockIdx.x) * (static_cast<size_t>(blockDim.x) >> 5) +
                      static_cast<size_t>(threadIdx.x >> 5);
    if (gi >= n_groups) return;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const float2 v = *reinterpret_cast<const float2*>(x + gi * 64 + lane * 2);
    float am = fmaxf(fabsf(v.x), fabsf(v.y));
#pragma unroll
    for (int off = 16; off >= 1; off >>= 1) {
        am = fmaxf(am, __shfl_xor_sync(kFullMask, am, off));
    }
    const float sc = am * (1.0f / 127.0f);
    const float inv_sc = (am > 0.0f) ? (127.0f / am) : 0.0f;
    const int q0 = max(-127, min(127, __float2int_rn(v.x * inv_sc)));
    const int q1 = max(-127, min(127, __float2int_rn(v.y * inv_sc)));
    int8_t* dst = xq + gi * 64 + lane * 2;
    dst[0] = static_cast<int8_t>(q0);
    dst[1] = static_cast<int8_t>(q1);
    if (lane == 0) xqs[gi] = sc;
}

#if defined(Q4S_HW_GFX12)
constexpr int kHwI8Ld = 72;   // 18 banks: zero bank conflicts on ds_read_b64 (v2i32) across 16 rows on RDNA4
#else
constexpr int kHwI8Ld = 80;   // 20 banks: zero bank conflicts on ds_read_b128 (v4i32) across 8 rows on RDNA3/3.5
#endif

// 1-pass Wave32 INT8 WMMA Q4S grouped prefill (RDNA4 gfx120x & RDNA3/3.5 gfx11xx):
// TN=64 for large prompts (2x weight/unpack/barrier reuse, 4 WMMAs per weight load) and TN=32 for small prompts.
// Caches per-superblock row scales s_eff[64][4] in LDS (zero global scale loads inside the inner group loop).
