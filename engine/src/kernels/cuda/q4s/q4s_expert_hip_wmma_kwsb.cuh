// q4s: q4s_expert_hip_wmma_kwsb.cuh - kwsb

#pragma once

template <int C, bool DN, int TN>
__global__ void __launch_bounds__(128, TN == 64 ? 2 : 4)
k_q4s_hw_i8(const unsigned long long* __restrict__ grp_ptr,
            const int32_t* __restrict__ grp_start,
            const int32_t* __restrict__ tile_g,
            const int32_t* __restrict__ tile_j,
            const int32_t* __restrict__ ntiles_ptr,
            const int32_t* __restrict__ ent_dst,
            const int32_t* __restrict__ ent_tok,
            const int8_t* __restrict__ xq,
            const float* __restrict__ xs,
            float* __restrict__ out,
            int rows,
            int K,
            const uint32_t* __restrict__ e8p,
            const uint32_t* __restrict__ trit) {
#if defined(Q4S_HW_GFX12) || defined(Q4S_HW_GFX11)
    constexpr int NQ = TN / 16;   // 2 (TN=32) or 4 (TN=64)
    constexpr size_t kWsB = static_cast<size_t>(kTcM) * kHwI8Ld;
    constexpr size_t kXsB = static_cast<size_t>(TN) * kHwI8Ld;
    constexpr size_t kWorkB = kWsB + kXsB + 2048 + static_cast<size_t>(kTcM) * 4 * 4 + static_cast<size_t>(TN) * 4;
    constexpr size_t kCbB = static_cast<size_t>(32) * kTcCl * 4;   // 32-col output flush chunk (8.3 KiB)
    constexpr size_t kSmemB = (kWorkB > kCbB) ? kWorkB : kCbB;
    __shared__ __align__(16) uint8_t smem[kSmemB];

    const int tile = static_cast<int>(blockIdx.y);
    if (tile >= ntiles_ptr[0]) return;
    const int g_id = tile_g[tile];
    const int jt = tile_j[tile];
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g_id]);
    if (!blob) return;
    const int s0 = grp_start[g_id];
    const int s1 = grp_start[g_id + 1];
    const int first = s0 + jt * TN;
    const int nt = min(TN, s1 - first);
    if (nt <= 0) return;

    const Q4sBlobHeader* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
    const uint8_t* wbase = blob + kQ4sHeaderBytes + (DN ? hdr->dn_off : hdr->gu_off);
    constexpr int SBB = sb_bytes(C);

    int8_t* Ws = reinterpret_cast<int8_t*>(smem);
    int8_t* Xs = reinterpret_cast<int8_t*>(smem + kWsB);
    uint32_t* s_tab = reinterpret_cast<uint32_t*>(smem + kWsB + kXsB);
    float* s_eff = reinterpret_cast<float*>(smem + kWsB + kXsB + 2048);   // [64][4]
    float* Sx = s_eff + kTcM * 4;
    float* Cb = reinterpret_cast<float*>(smem);

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int row0 = static_cast<int>(blockIdx.x) * kTcM;
    const int nsb = K >> 8;
    const int ngr = K >> 6;
    const int wr = tid >> 1;
    const bool wok = (row0 + wr < rows);
    const int grow = wok ? (row0 + wr) : row0;
    const uint8_t* wrow = wbase + static_cast<size_t>(grow) * static_cast<size_t>(nsb) * SBB;

    // 128 threads load TN token rows x 64 bytes: 1 uint4/thread for TN=32, 2 uint4/thread for TN=64
    const int xr0 = tid >> 2;        // 0..31
    const int xc16 = (tid & 3) * 16;
    const int xrow0 = (xr0 < nt) ? (DN ? (first + xr0) : ent_tok[first + xr0]) : -1;
    const int xrow1 = (TN == 64 && xr0 + 32 < nt) ? (DN ? (first + xr0 + 32) : ent_tok[first + xr0 + 32]) : -1;
    const int sxrow = (tid < TN && tid < nt) ? (DN ? (first + tid) : ent_tok[first + tid]) : -1;

    fill_tab_static<C>(s_tab, e8p, trit, tid, 128);

    int arow[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        arow[i] = warp * 16 + q4s_hw_row_of(i, lane);
    }
    float tot[NQ][8];
#pragma unroll
    for (int q = 0; q < NQ; ++q)
#pragma unroll
        for (int i = 0; i < 8; ++i) tot[q][i] = 0.0f;

    uint4 rx0 = make_uint4(0u, 0u, 0u, 0u);
    uint4 rx1 = make_uint4(0u, 0u, 0u, 0u);
    float rs = 0.0f;
    auto fetch_x = [&](int gi) {
        if (xrow0 >= 0) {
            rx0 = *reinterpret_cast<const uint4*>(xq + static_cast<size_t>(xrow0) * static_cast<size_t>(K) +
                                                  static_cast<size_t>(gi) * 64 + xc16);
        }
        if constexpr (TN == 64) {
            if (xrow1 >= 0) {
                rx1 = *reinterpret_cast<const uint4*>(xq + static_cast<size_t>(xrow1) * static_cast<size_t>(K) +
                                                      static_cast<size_t>(gi) * 64 + xc16);
            }
        }
        if (tid < TN) {
            rs = (sxrow >= 0) ? xs[static_cast<size_t>(sxrow) * static_cast<size_t>(ngr) + gi] : 0.0f;
        }
    };
    auto store_x = [&]() {
        int8_t* dst0 = Xs + xr0 * kHwI8Ld + xc16;
        *reinterpret_cast<uint2*>(dst0) = make_uint2(rx0.x, rx0.y);
        *reinterpret_cast<uint2*>(dst0 + 8) = make_uint2(rx0.z, rx0.w);
        if constexpr (TN == 64) {
            int8_t* dst1 = Xs + (xr0 + 32) * kHwI8Ld + xc16;
            *reinterpret_cast<uint2*>(dst1) = make_uint2(rx1.x, rx1.y);
            *reinterpret_cast<uint2*>(dst1 + 8) = make_uint2(rx1.z, rx1.w);
        }
        if (tid < TN) Sx[tid] = rs;
    };
    fetch_x(0);
    store_x();

    constexpr float kHalfScale = code_signed(C) ? 1.0f : 0.5f;
#if defined(Q4S_HW_GFX12)
    const int l_hk = (lane >> 4) * 8;
#endif

#pragma unroll 1
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = wrow + static_cast<size_t>(sb) * SBB;
        // One thread per weight row populates all 4 group effective scales in LDS (zero redundant global loads!)
        if ((tid & 1) == 0) {
            const float dh = wok ? (__half2float(__ushort_as_half(static_cast<unsigned short>(ld16_u(blk)))) * kHalfScale) : 0.0f;
            const uint32_t u4 = static_cast<uint32_t>(blk[2]) |
                                (static_cast<uint32_t>(blk[3]) << 8) |
                                (static_cast<uint32_t>(blk[4]) << 16) |
                                (static_cast<uint32_t>(blk[5]) << 24);
            s_eff[wr * 4 + 0] = dh * div255(u4 & 0xFFu);
            s_eff[wr * 4 + 1] = dh * div255((u4 >> 8) & 0xFFu);
            s_eff[wr * 4 + 2] = dh * div255((u4 >> 16) & 0xFFu);
            s_eff[wr * 4 + 3] = dh * div255((u4 >> 24) & 0xFFu);
        }
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int gi = sb * 4 + g;
            if (gi + 1 < nsb * 4) fetch_x(gi + 1);
            uint2* wd = reinterpret_cast<uint2*>(Ws + wr * kHwI8Ld + (tid & 1) * 32);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t w0, w1;
                unpack8<C>(blk, g * 8 + (tid & 1) * 4 + c, s_tab, w0, w1);
                wd[c] = q4s_hw_decode8_i8<C>(w0, w1);
            }
            __syncthreads();

            q4s_i8_t ig[NQ];
#pragma unroll
            for (int q = 0; q < NQ; ++q) ig[q] = q4s_i8_t{0, 0, 0, 0, 0, 0, 0, 0};

#if defined(Q4S_HW_GFX12)
#pragma unroll
            for (int k16 = 0; k16 < 4; ++k16) {
                const q4s_i2_t a = *reinterpret_cast<const q4s_i2_t*>(
                    Ws + (warp * 16 + l16) * kHwI8Ld + k16 * 16 + l_hk);
                const q4s_i2_t b0 = *reinterpret_cast<const q4s_i2_t*>(
                    Xs + l16 * kHwI8Ld + k16 * 16 + l_hk);
                __builtin_amdgcn_s_setprio(1);
                ig[0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b0, ig[0], false);
                if (16 < nt) {
                    const q4s_i2_t b1 = *reinterpret_cast<const q4s_i2_t*>(
                        Xs + (16 + l16) * kHwI8Ld + k16 * 16 + l_hk);
                    ig[1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b1, ig[1], false);
                }
                if constexpr (NQ == 4) {
                    if (32 < nt) {
                        const q4s_i2_t b2 = *reinterpret_cast<const q4s_i2_t*>(
                            Xs + (32 + l16) * kHwI8Ld + k16 * 16 + l_hk);
                        ig[2] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b2, ig[2], false);
                    }
                    if (48 < nt) {
                        const q4s_i2_t b3 = *reinterpret_cast<const q4s_i2_t*>(
                            Xs + (48 + l16) * kHwI8Ld + k16 * 16 + l_hk);
                        ig[3] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b3, ig[3], false);
                    }
                }
                __builtin_amdgcn_s_setprio(0);
            }
#else
#pragma unroll 2
            for (int k16 = 0; k16 < 4; ++k16) {
                const q4s_i4_t a = *reinterpret_cast<const q4s_i4_t*>(
                    Ws + (warp * 16 + l16) * kHwI8Ld + k16 * 16);
                const q4s_i4_t b0 = *reinterpret_cast<const q4s_i4_t*>(
                    Xs + l16 * kHwI8Ld + k16 * 16);
                ig[0] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b0, ig[0], false);
                if (16 < nt) {
                    const q4s_i4_t b1 = *reinterpret_cast<const q4s_i4_t*>(
                        Xs + (16 + l16) * kHwI8Ld + k16 * 16);
                    ig[1] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b1, ig[1], false);
                }
                if constexpr (NQ == 4) {
                    if (32 < nt) {
                        const q4s_i4_t b2 = *reinterpret_cast<const q4s_i4_t*>(
                            Xs + (32 + l16) * kHwI8Ld + k16 * 16);
                        ig[2] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b2, ig[2], false);
                    }
                    if (48 < nt) {
                        const q4s_i4_t b3 = *reinterpret_cast<const q4s_i4_t*>(
                            Xs + (48 + l16) * kHwI8Ld + k16 * 16);
                        ig[3] = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b3, ig[3], false);
                    }
                }
            }
#endif
            float eff[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) eff[i] = s_eff[arow[i] * 4 + g];
#pragma unroll
            for (int q = 0; q < NQ; ++q) {
                if (q * 16 < nt) {
                    const float sx = Sx[q * 16 + l16];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        tot[q][i] = fmaf(eff[i] * sx, static_cast<float>(ig[q][i]), tot[q][i]);
                    }
                }
            }
            __syncthreads();
            if (gi + 1 < nsb * 4) store_x();
        }
    }

    // Flush output via 32-col Cb staging buffer (keeps LDS <= 12.8 KiB even for TN=64)
#pragma unroll
    for (int half_q = 0; half_q < NQ; half_q += 2) {
        if (half_q * 16 >= nt) break;
        if (half_q > 0) __syncthreads();
#pragma unroll
        for (int q = 0; q < 2; ++q)
#pragma unroll
            for (int i = 0; i < 8; ++i) Cb[(q * 16 + l16) * kTcCl + arow[i]] = tot[half_q + q][i];
        __syncthreads();
        const int c_base = half_q * 16;
        const int c_lim = min(32, nt - c_base);
        for (int i = tid; i < c_lim * kTcM; i += 128) {
            const int c = i / kTcM;
            const int r = i - c * kTcM;
            if (row0 + r < rows) {
                const int e = first + c_base + c;
                const size_t dst_row = DN ? static_cast<size_t>(ent_dst ? ent_dst[e] : e) : static_cast<size_t>(e);
                out[dst_row * static_cast<size_t>(rows) + row0 + r] = Cb[c * kTcCl + r];
            }
        }
    }
#else
    (void) grp_ptr; (void) grp_start; (void) tile_g; (void) tile_j; (void) ntiles_ptr;
    (void) ent_dst; (void) ent_tok; (void) xq; (void) xs; (void) out;
    (void) rows; (void) K; (void) e8p; (void) trit;
#endif
}

template <int C, bool DN>
void launch_hw_i8_code(const unsigned long long* grp_ptr, const int32_t* grp_start,
                       const int32_t* tile_g, const int32_t* tile_j, const int32_t* code_ntiles,
                       int tile_stride, int max_tiles_tc, int tn,
                       const int32_t* ent_dst, const int32_t* ent_tok,
                       const int8_t* xq, const float* xs,
                       float* out, int rows, int K,
                       const uint32_t* e8p, const uint32_t* trit, cudaStream_t s) {
    const dim3 grid((rows + kTcM - 1) / kTcM, max_tiles_tc);
    if (tn == 64) {
        k_q4s_hw_i8<C, DN, 64><<<grid, 128, 0, s>>>(
            grp_ptr, grp_start, tile_g + C * tile_stride, tile_j + C * tile_stride, code_ntiles + C,
            ent_dst, ent_tok, xq, xs, out, rows, K, e8p, trit);
    } else {
        k_q4s_hw_i8<C, DN, 32><<<grid, 128, 0, s>>>(
            grp_ptr, grp_start, tile_g + C * tile_stride, tile_j + C * tile_stride, code_ntiles + C,
            ent_dst, ent_tok, xq, xs, out, rows, K, e8p, trit);
    }
}

// ------------------------------------------------------------------------------------------------
// RDNA4 (gfx1200 / gfx1201) dedicated 128x64 Wave32 INT8 WMMA Q4S grouped prefill:
//   - 256 threads = 8 waves (4 M-warps x 2 N-warps), each warp computes 32x32 (2x2 WMMA tiles)
//   - 2x activation LDS reuse & 2x fewer codebook/activation loads vs 64x64
//   - kHwI8Ld = 72 (18 banks -> 0 bank conflicts on ds_read_b64), s_setprio(1/0) around full k16 loop
//   - Zero-LDS direct coalesced float4 epilogue stores (gfx12 accumulator rows are 8-contiguous!)
// ------------------------------------------------------------------------------------------------
template <int C, bool DN>
__global__ void __launch_bounds__(256, 2)
k_q4s_hw_i8_r97_128x64(const unsigned long long* __restrict__ grp_ptr,
                       const int32_t* __restrict__ grp_start,
                       const int32_t* __restrict__ tile_g,
                       const int32_t* __restrict__ tile_j,
                       const int32_t* __restrict__ ntiles_ptr,
                       const int32_t* __restrict__ ent_dst,
                       const int32_t* __restrict__ ent_tok,
                       const int8_t* __restrict__ xq,
                       const float* __restrict__ xs,
                       float* __restrict__ out,
                       int rows,
                       int K,
                       const uint32_t* __restrict__ e8p,
                       const uint32_t* __restrict__ trit) {
#if defined(Q4S_HW_GFX12)
    constexpr int TM = 128;
    constexpr int TN = 64;
    constexpr size_t kWsB = static_cast<size_t>(TM) * kHwI8Ld;
    constexpr size_t kXsB = static_cast<size_t>(TN) * kHwI8Ld;
    constexpr size_t kSmemB = kWsB + kXsB + 2048 + static_cast<size_t>(TM) * 4 * 4 + static_cast<size_t>(TN) * 4;
    __shared__ __align__(16) uint8_t smem[kSmemB];

    const int tile = static_cast<int>(blockIdx.y);
    if (tile >= ntiles_ptr[0]) return;
    const int g_id = tile_g[tile];
    const int jt = tile_j[tile];
    const uint8_t* blob = reinterpret_cast<const uint8_t*>(grp_ptr[g_id]);
    if (!blob) return;
    const int s0 = grp_start[g_id];
    const int s1 = grp_start[g_id + 1];
    const int first = s0 + jt * TN;
    const int nt = min(TN, s1 - first);
    if (nt <= 0) return;

    const Q4sBlobHeader* hdr = reinterpret_cast<const Q4sBlobHeader*>(blob);
    const uint8_t* wbase = blob + kQ4sHeaderBytes + (DN ? hdr->dn_off : hdr->gu_off);
    constexpr int SBB = sb_bytes(C);

    int8_t* Ws = reinterpret_cast<int8_t*>(smem);
    int8_t* Xs = reinterpret_cast<int8_t*>(smem + kWsB);
    uint32_t* s_tab = reinterpret_cast<uint32_t*>(smem + kWsB + kXsB);
    float* s_eff = reinterpret_cast<float*>(smem + kWsB + kXsB + 2048);   // [128][4]
    float* Sx = s_eff + TM * 4;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;   // 0..7
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int l_hk = (lane >> 4) * 8;
    const int wm = warp >> 1;    // 0..3 -> 32 rows each
    const int wn = warp & 1;     // 0..1 -> 32 cols each
    const int row0 = static_cast<int>(blockIdx.x) * TM;
    const int nsb = K >> 8;
    const int ngr = K >> 6;

    // 256 threads cooperatively unpack 128 weight rows x 64 bytes (2 threads/row)
    const int wr = tid >> 1;
    const int wh = tid & 1;
    const bool wok = (row0 + wr < rows);
    const int grow = wok ? (row0 + wr) : row0;
    const uint8_t* wrow = wbase + static_cast<size_t>(grow) * static_cast<size_t>(nsb) * SBB;

    // 256 threads cooperatively load 64 token rows x 64 bytes (1 uint4/thread!)
    const int xr = tid >> 2;
    const int xc16 = (tid & 3) * 16;
    const int xrow = (xr < nt) ? (DN ? (first + xr) : ent_tok[first + xr]) : -1;
    const int sxrow = (tid < TN && tid < nt) ? (DN ? (first + tid) : ent_tok[first + tid]) : -1;

    fill_tab_static<C>(s_tab, e8p, trit, tid, 256);

    float tot[2][2][8];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
        for (int n = 0; n < 2; ++n)
#pragma unroll
            for (int i = 0; i < 8; ++i) tot[m][n][i] = 0.0f;

    uint4 rx = make_uint4(0u, 0u, 0u, 0u);
    float rs = 0.0f;
    auto fetch_x = [&](int gi) {
        if (xrow >= 0) {
            rx = *reinterpret_cast<const uint4*>(xq + static_cast<size_t>(xrow) * static_cast<size_t>(K) +
                                                 static_cast<size_t>(gi) * 64 + xc16);
        }
        if (tid < TN) {
            rs = (sxrow >= 0) ? xs[static_cast<size_t>(sxrow) * static_cast<size_t>(ngr) + gi] : 0.0f;
        }
    };
    auto store_x = [&]() {
        int8_t* dst = Xs + xr * kHwI8Ld + xc16;
        *reinterpret_cast<uint2*>(dst) = make_uint2(rx.x, rx.y);
        *reinterpret_cast<uint2*>(dst + 8) = make_uint2(rx.z, rx.w);
        if (tid < TN) Sx[tid] = rs;
    };
    fetch_x(0);
    store_x();

    constexpr float kHalfScale = code_signed(C) ? 1.0f : 0.5f;
    const bool has_n0 = (wn * 32 < nt);
    const bool has_n1 = (wn * 32 + 16 < nt);
    const int ar0_base = wm * 32 + l_hk;
    const int ar1_base = wm * 32 + 16 + l_hk;

#pragma unroll 1
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = wrow + static_cast<size_t>(sb) * SBB;
        if (wh == 0) {
            const float dh = wok ? (__half2float(__ushort_as_half(static_cast<unsigned short>(ld16_u(blk)))) * kHalfScale) : 0.0f;
            const uint32_t u4 = static_cast<uint32_t>(blk[2]) |
                                (static_cast<uint32_t>(blk[3]) << 8) |
                                (static_cast<uint32_t>(blk[4]) << 16) |
                                (static_cast<uint32_t>(blk[5]) << 24);
            s_eff[wr * 4 + 0] = dh * div255(u4 & 0xFFu);
            s_eff[wr * 4 + 1] = dh * div255((u4 >> 8) & 0xFFu);
            s_eff[wr * 4 + 2] = dh * div255((u4 >> 16) & 0xFFu);
            s_eff[wr * 4 + 3] = dh * div255((u4 >> 24) & 0xFFu);
        }
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int gi = sb * 4 + g;
            if (gi + 1 < nsb * 4) fetch_x(gi + 1);
            uint2* wd = reinterpret_cast<uint2*>(Ws + wr * kHwI8Ld + wh * 32);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t w0, w1;
                unpack8<C>(blk, g * 8 + wh * 4 + c, s_tab, w0, w1);
                wd[c] = q4s_hw_decode8_i8<C>(w0, w1);
            }
            __syncthreads();

            if (has_n0) {
                q4s_i8_t ig00 = {0, 0, 0, 0, 0, 0, 0, 0};
                q4s_i8_t ig10 = {0, 0, 0, 0, 0, 0, 0, 0};
                q4s_i8_t ig01 = {0, 0, 0, 0, 0, 0, 0, 0};
                q4s_i8_t ig11 = {0, 0, 0, 0, 0, 0, 0, 0};

                __builtin_amdgcn_s_setprio(1);
#pragma unroll
                for (int k16 = 0; k16 < 4; ++k16) {
                    const int koff = k16 * 16 + l_hk;
                    const q4s_i2_t a0 = *reinterpret_cast<const q4s_i2_t*>(Ws + (wm * 32 + l16) * kHwI8Ld + koff);
                    const q4s_i2_t a1 = *reinterpret_cast<const q4s_i2_t*>(Ws + (wm * 32 + 16 + l16) * kHwI8Ld + koff);
                    const q4s_i2_t b0 = *reinterpret_cast<const q4s_i2_t*>(Xs + (wn * 32 + l16) * kHwI8Ld + koff);
                    ig00 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b0, ig00, false);
                    ig10 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b0, ig10, false);
                    if (has_n1) {
                        const q4s_i2_t b1 = *reinterpret_cast<const q4s_i2_t*>(Xs + (wn * 32 + 16 + l16) * kHwI8Ld + koff);
                        ig01 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a0, true, b1, ig01, false);
                        ig11 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a1, true, b1, ig11, false);
                    }
                }
                __builtin_amdgcn_s_setprio(0);

                float eff0[8], eff1[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    eff0[i] = s_eff[(ar0_base + i) * 4 + g];
                    eff1[i] = s_eff[(ar1_base + i) * 4 + g];
                }
                const float sx0 = Sx[wn * 32 + l16];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    tot[0][0][i] = fmaf(eff0[i] * sx0, static_cast<float>(ig00[i]), tot[0][0][i]);
                    tot[1][0][i] = fmaf(eff1[i] * sx0, static_cast<float>(ig10[i]), tot[1][0][i]);
                }
                if (has_n1) {
                    const float sx1 = Sx[wn * 32 + 16 + l16];
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        tot[0][1][i] = fmaf(eff0[i] * sx1, static_cast<float>(ig01[i]), tot[0][1][i]);
                        tot[1][1][i] = fmaf(eff1[i] * sx1, static_cast<float>(ig11[i]), tot[1][1][i]);
                    }
                }
            }
            __syncthreads();
            if (gi + 1 < nsb * 4) store_x();
        }
    }

    // Zero-LDS direct coalesced float4 epilogue: gfx12 accumulator i=0..7 is 8 contiguous output rows!
    auto store8 = [&](int lc, int r_local, const float v[8]) {
        if (lc >= nt) return;
        const int gr = row0 + r_local;
        if (gr >= rows) return;
        const int e = first + lc;
        const size_t dst_row = DN ? static_cast<size_t>(ent_dst ? ent_dst[e] : e) : static_cast<size_t>(e);
        float* dst = out + dst_row * static_cast<size_t>(rows) + gr;
        if (gr + 7 < rows && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
            *reinterpret_cast<float4*>(dst) = make_float4(v[0], v[1], v[2], v[3]);
            *reinterpret_cast<float4*>(dst + 4) = make_float4(v[4], v[5], v[6], v[7]);
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                if (gr + i < rows) dst[i] = v[i];
            }
        }
    };
    if (has_n0) {
        const int lc0 = wn * 32 + l16;
        store8(lc0, ar0_base, tot[0][0]);
        store8(lc0, ar1_base, tot[1][0]);
    }
    if (has_n1) {
        const int lc1 = wn * 32 + 16 + l16;
        store8(lc1, ar0_base, tot[0][1]);
        store8(lc1, ar1_base, tot[1][1]);
    }
#else
    (void) grp_ptr; (void) grp_start; (void) tile_g; (void) tile_j; (void) ntiles_ptr;
    (void) ent_dst; (void) ent_tok; (void) xq; (void) xs; (void) out;
    (void) rows; (void) K; (void) e8p; (void) trit;
#endif
}

template <int C, bool DN>
void launch_hw_i8_r97_code(const unsigned long long* grp_ptr, const int32_t* grp_start,
                           const int32_t* tile_g, const int32_t* tile_j, const int32_t* code_ntiles,
                           int tile_stride, int max_tiles_tc, int tn,
                           const int32_t* ent_dst, const int32_t* ent_tok,
                           const int8_t* xq, const float* xs,
                           float* out, int rows, int K,
                           const uint32_t* e8p, const uint32_t* trit, cudaStream_t s) {
    if (tn == 64) {
        const dim3 grid((rows + 127) / 128, max_tiles_tc);
        k_q4s_hw_i8_r97_128x64<C, DN><<<grid, 256, 0, s>>>(
            grp_ptr, grp_start, tile_g + C * tile_stride, tile_j + C * tile_stride, code_ntiles + C,
            ent_dst, ent_tok, xq, xs, out, rows, K, e8p, trit);
    } else {
        const dim3 grid((rows + kTcM - 1) / kTcM, max_tiles_tc);
        k_q4s_hw_i8<C, DN, 32><<<grid, 128, 0, s>>>(
            grp_ptr, grp_start, tile_g + C * tile_stride, tile_j + C * tile_stride, code_ntiles + C,
            ent_dst, ent_tok, xq, xs, out, rows, K, e8p, trit);
    }
}

