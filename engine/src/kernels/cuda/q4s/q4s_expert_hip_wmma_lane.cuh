// q4s: q4s_expert_hip_wmma_lane.cuh - lane

#pragma once

__global__ void __launch_bounds__(256)
k_q4s_rdna2_act_f16(const float* __restrict__ x, size_t n_groups,
                    __half* __restrict__ xh, float* __restrict__ isc_out) {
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
    const __half2 hh = __floats2half2_rn(v.x * sc, v.y * sc);
    *reinterpret_cast<uint32_t*>(xh + gi * 64 + lane * 2) = *reinterpret_cast<const uint32_t*>(&hh);
    if (lane == 0) isc_out[gi] = isc;
}

constexpr int kRdna2Ld = 72;   // 144 bytes = 16-byte aligned, bank-conflict-free for fdot2 LDS reads
constexpr size_t kRdna2WsBytes = static_cast<size_t>(kTcM) * kRdna2Ld * 2;
constexpr size_t kRdna2XsBytes = static_cast<size_t>(kTcN) * kRdna2Ld * 2;
constexpr size_t kRdna2SmemBytes = kRdna2WsBytes + kRdna2XsBytes + 2048 + kTcN * 4;

template <int C, bool DN>
__global__ void __launch_bounds__(128, 4)
k_q4s_rdna2_fdot2(const unsigned long long* __restrict__ grp_ptr,
                  const int32_t* __restrict__ grp_start,
                  const int32_t* __restrict__ tile_g,
                  const int32_t* __restrict__ tile_j,
                  const int32_t* __restrict__ ntiles_ptr,
                  const int32_t* __restrict__ ent_dst,
                  const int32_t* __restrict__ ent_tok,
                  const __half* __restrict__ xh,
                  const float* __restrict__ xs,
                  float* __restrict__ out,
                  int rows,
                  int K,
                  const uint32_t* __restrict__ e8p,
                  const uint32_t* __restrict__ trit) {
#if defined(Q4S_HW_RDNA2)
    __shared__ __align__(16) uint8_t smem[kRdna2SmemBytes];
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

    _Float16* Ws = reinterpret_cast<_Float16*>(smem);
    _Float16* Xs = reinterpret_cast<_Float16*>(smem + kRdna2WsBytes);
    uint32_t* s_tab = reinterpret_cast<uint32_t*>(smem + kRdna2WsBytes + kRdna2XsBytes);
    float* Sx = reinterpret_cast<float*>(smem + kRdna2WsBytes + kRdna2XsBytes + 2048);

    const int tid = static_cast<int>(threadIdx.x);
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
    const int sxrow = (tid < kTcN && tid < nt) ? (DN ? (first + tid) : ent_tok[first + tid]) : -1;

    fill_tab_static<C>(s_tab, e8p, trit, tid, 128);

    const int tr = tid >> 3;  // 0..15 -> rows tr*4 + 0..3
    const int tc = tid & 7;   // 0..7  -> cols tc*4 + 0..3
    bool aok[4];
    const uint8_t* abase[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int gr = row0 + tr * 4 + r;
        aok[r] = gr < rows;
        abase[r] = wbase + static_cast<size_t>(aok[r] ? gr : row0) * static_cast<size_t>(nsb) * SBB;
    }

    float tot[4][4];
#pragma unroll
    for (int r = 0; r < 4; ++r)
#pragma unroll
        for (int c = 0; c < 4; ++c) tot[r][c] = 0.0f;

    uint4 rh0 = make_uint4(0, 0, 0, 0), rh1 = make_uint4(0, 0, 0, 0);
    float rs = 0.0f;
    auto fetch_x = [&](int gi) {
        if (xrow0 >= 0) rh0 = *reinterpret_cast<const uint4*>(xh + static_cast<size_t>(xrow0) * K + static_cast<size_t>(gi) * 64 + xc8);
        if (xrow1 >= 0) rh1 = *reinterpret_cast<const uint4*>(xh + static_cast<size_t>(xrow1) * K + static_cast<size_t>(gi) * 64 + xc8);
        if (tid < kTcN) rs = (sxrow >= 0) ? xs[static_cast<size_t>(sxrow) * ngr + gi] : 0.0f;
    };
    auto store_x = [&]() {
        *reinterpret_cast<uint4*>(Xs + xr0 * kRdna2Ld + xc8) = rh0;
        *reinterpret_cast<uint4*>(Xs + (xr0 + 16) * kRdna2Ld + xc8) = rh1;
        if (tid < kTcN) Sx[tid] = rs;
    };
    fetch_x(0);
    store_x();

    constexpr float kHalfScale = code_signed(C) ? 1.0f : 0.5f;

#pragma unroll 1
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = wrow + static_cast<size_t>(sb) * SBB;
        float Dh[4];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            Dh[r] = __half2float(__ushort_as_half(static_cast<unsigned short>(ld16_u(abase[r] + static_cast<size_t>(sb) * SBB))));
        }
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const int gi = sb * 4 + g;
            if (gi + 1 < nsb * 4) fetch_x(gi + 1);
            uint4* wd = reinterpret_cast<uint4*>(Ws + wr * kRdna2Ld + (tid & 1) * 32);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t w0, w1;
                unpack8<C>(blk, g * 8 + (tid & 1) * 4 + c, s_tab, w0, w1);
                wd[c] = q4s_hw_decode8<C>(w0, w1);
            }
            __syncthreads();

            float gacc[4][4];
#pragma unroll
            for (int r = 0; r < 4; ++r)
#pragma unroll
                for (int c = 0; c < 4; ++c) gacc[r][c] = 0.0f;

#pragma unroll 2
            for (int k2 = 0; k2 < 64; k2 += 2) {
                q4s_h2_t wv[4], xv[4];
#pragma unroll
                for (int r = 0; r < 4; ++r) wv[r] = *reinterpret_cast<const q4s_h2_t*>(Ws + (tr * 4 + r) * kRdna2Ld + k2);
#pragma unroll
                for (int c = 0; c < 4; ++c) xv[c] = *reinterpret_cast<const q4s_h2_t*>(Xs + (tc * 4 + c) * kRdna2Ld + k2);
#pragma unroll
                for (int r = 0; r < 4; ++r)
#pragma unroll
                    for (int c = 0; c < 4; ++c)
                        gacc[r][c] = __builtin_amdgcn_fdot2(wv[r], xv[c], gacc[r][c], false);
            }

            float eff[4], sx[4];
#pragma unroll
            for (int r = 0; r < 4; ++r) eff[r] = aok[r] ? (Dh[r] * div255(abase[r][static_cast<size_t>(sb) * SBB + 2 + g]) * kHalfScale) : 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c) sx[c] = Sx[tc * 4 + c];
#pragma unroll
            for (int r = 0; r < 4; ++r)
#pragma unroll
                for (int c = 0; c < 4; ++c) tot[r][c] = fmaf(eff[r] * sx[c], gacc[r][c], tot[r][c]);

            __syncthreads();
            if (gi + 1 < nsb * 4) store_x();
        }
    }

#pragma unroll
    for (int c = 0; c < 4; ++c) {
        const int lc = tc * 4 + c;
        if (lc < nt) {
            const int e = first + lc;
            const size_t dst_row = DN ? static_cast<size_t>(ent_dst ? ent_dst[e] : e) : static_cast<size_t>(e);
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int gr = row0 + tr * 4 + r;
                if (gr < rows) out[dst_row * static_cast<size_t>(rows) + gr] = tot[r][c];
            }
        }
    }
#else
    (void) grp_ptr; (void) grp_start; (void) tile_g; (void) tile_j; (void) ntiles_ptr;
    (void) ent_dst; (void) ent_tok; (void) xh; (void) xs; (void) out;
    (void) rows; (void) K; (void) e8p; (void) trit;
#endif
}

template <int C, bool DN>
void launch_rdna2_fdot2_code(const unsigned long long* grp_ptr, const int32_t* grp_start,
                             const int32_t* tile_g, const int32_t* tile_j, const int32_t* code_ntiles,
                             int tile_stride, int max_tiles_tc,
                             const int32_t* ent_dst, const int32_t* ent_tok,
                             const __half* xh, const float* xs,
                             float* out, int rows, int K,
                             const uint32_t* e8p, const uint32_t* trit, cudaStream_t s) {
    const dim3 grid((rows + kTcM - 1) / kTcM, max_tiles_tc);
    k_q4s_rdna2_fdot2<C, DN><<<grid, 128, 0, s>>>(
        grp_ptr, grp_start, tile_g + C * tile_stride, tile_j + C * tile_stride, code_ntiles + C,
        ent_dst, ent_tok, xh, xs, out, rows, K, e8p, trit);
}

bool q4s_hw_env_off() {
    static const bool off = [] {
        const char* v = std::getenv("STRATA_Q4S_WMMA");
        return v != nullptr && v[0] == '0';
    }();
    return off;
}

bool q4s_hw_i8_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_Q4S_I8_WMMA");
        return v == nullptr || v[0] != '0';
    }();
    return on;
}

// Returns: 0 = scalar fallback, 1 = gfx11 (RDNA3/3.5) Wave32 WMMA, 2 = gfx1030/1031/1032 RDNA2, 3 = gfx12 (RDNA4) Wave32 WMMA
int q4s_hw_arch_mode(int dev) {
    static std::atomic<int> cached[kMaxDevices] = {};   // 0 unknown, 1 none, 2 gfx11, 3 rdna2, 4 gfx12
    const int slot = dev & (kMaxDevices - 1);
    int v = cached[slot].load(std::memory_order_acquire);
    if (v == 0) {
        cudaDeviceProp p{};
        int mode = 1;
        if (cudaGetDeviceProperties(&p, dev) == cudaSuccess) {
            if (strata::kernels::gfx_arch_is_gfx12_wmma(p.gcnArchName)) {
                mode = 4;
            } else if (strata::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName)) {
                mode = 2;
            } else if (strata::kernels::gfx_arch_is(p.gcnArchName, "gfx1030") ||
                       strata::kernels::gfx_arch_is(p.gcnArchName, "gfx1031") ||
                       strata::kernels::gfx_arch_is(p.gcnArchName, "gfx1032")) {
                mode = 3;
            }
        } else {
            (void) cudaGetLastError();
        }
        v = mode;
        cached[slot].store(v, std::memory_order_release);
    }
    return v - 1;
}

bool q4s_hw_arch_ok(int dev) {
    return q4s_hw_arch_mode(dev) != 0;
}
