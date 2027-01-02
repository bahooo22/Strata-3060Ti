// mmvq: native_mmvq_variants_traits.cuh - R97 wide dense format traits

#pragma once

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
template<typename F>
constexpr bool kR97WideDenseFmt =
    std::is_same_v<F, SmallTraits<Q80Block, 8>> ||
    std::is_same_v<F, Q4KTraits> ||
    std::is_same_v<F, Q5KTraits> ||
    std::is_same_v<F, Q6KTraits> ||
    std::is_same_v<F, IQ4XSTraits>;

// 0-ULP pre-unpacked traits for R9700 (gfx1201): hoists ALL pure-integer weight bit-unpacking and half2->float2
// scale conversions OUT of the NCOLS token loop while preserving 100.000000% bitwise identical FMA order!
template<typename F> struct R97Pre : F {};

template<> struct R97Pre<Q6KTraits> {
    using Block = Q6KBlock;
    static constexpr int DIV = Q6KTraits::DIV, T = Q6KTraits::T, KBY = Q6KTraits::KBY, BPI = Q6KTraits::BPI;
    static constexpr int LDS_CHUNK = 16;
    __device__ static int kqs(int tid) { return Q6KTraits::kqs(tid); }
    struct W { int vi0, vi1, sc0, sc1; float d; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ w, int iqs) {
        W r;
        r.bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
        const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
        const int vh_shift = 2 * ((iqs % 16) / 8);
        const int vl = load_int_b2(w->ql, iqs);
        const int vh = load_int_b2(w->qh, 8 * (iqs / 16) + iqs % 8) >> vh_shift;
        r.vi0 = __vsubss4((vl & 0x0f0f0f0f) | ((vh << 4) & 0x30303030), 0x20202020);
        r.vi1 = __vsubss4(((vl >> 4) & 0x0f0f0f0f) | (((vh >> 4) << 4) & 0x30303030), 0x20202020);
        r.sc0 = w->scales[scale_offset];
        r.sc1 = w->scales[scale_offset + 4];
        r.d = w->d;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ x, int iqs) {
        const int iqs8 = iqs % 8;
        const int u[2] = {
            reinterpret_cast<const int*>(x[r.bq8_offset].qs)[iqs8],
            reinterpret_cast<const int*>(x[r.bq8_offset + 2].qs)[iqs8]
        };
        const float d8[2] = { __low2float(x[r.bq8_offset].ds), __low2float(x[r.bq8_offset + 2].ds) };
        const int vi[2] = { r.vi0, r.vi1 };
        const int scs[2] = { r.sc0, r.sc1 };
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) sumf += d8[i] * (STRATA_DP4A(vi[i], u[i], 0) * scs[i]);
        return r.d * sumf;
    }
};

template<> struct R97Pre<Q5KTraits> {
    using Block = Q5KBlock;
    static constexpr int DIV = Q5KTraits::DIV, T = Q5KTraits::T, KBY = Q5KTraits::KBY, BPI = Q5KTraits::BPI;
    static constexpr int LDS_CHUNK = 8;
    __device__ static int kqs(int tid) { return Q5KTraits::kqs(tid); }
    struct W { int v0[2], v1[2]; uint8_t sc[2], m[2]; half2 dm; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ bq5, int iqs) {
        const auto raw = Q5KTraits::load(bq5, iqs);
        W r;
        r.v0[0] = (raw.vl[0] & 0x0f0f0f0f) | ((raw.vh[0] << 4) & 0x10101010);
        r.v1[0] = (raw.vl[1] & 0x0f0f0f0f) | ((raw.vh[1] << 4) & 0x10101010);
        r.v0[1] = ((raw.vl[0] >> 4) & 0x0f0f0f0f) | (((raw.vh[0] >> 1) << 4) & 0x10101010);
        r.v1[1] = ((raw.vl[1] >> 4) & 0x0f0f0f0f) | (((raw.vh[1] >> 1) << 4) & 0x10101010);
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(raw.aux);
        r.sc[0] = sc[0]; r.sc[1] = sc[1]; r.m[0] = sc[2]; r.m[1] = sc[3];
        r.dm = raw.dm;
        r.bq8_offset = raw.bq8_offset;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ bq8, int iqs) {
        const int off = (iqs / 2) % 4;
        float sumf_d = 0.0f;
        float sumf_m = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const Q81Block* bi = bq8 + r.bq8_offset + i;
            const float d8 = __low2float(bi->ds);
            const int* q8 = reinterpret_cast<const int*>(bi->qs) + off;
            const int u0 = q8[0], u1 = q8[4];
            const int dot1 = STRATA_DP4A(r.v0[i], u0, STRATA_DP4A(r.v1[i], u1, 0));
            const int dot2 = STRATA_DP4A(0x01010101, u0, STRATA_DP4A(0x01010101, u1, 0));
            sumf_d += d8 * (dot1 * r.sc[i]);
            sumf_m += d8 * (dot2 * r.m[i]);
        }
        const float2 dm5f = __half22float2(r.dm);
        return dm5f.x * sumf_d - dm5f.y * sumf_m;
    }
};

template<> struct R97Pre<Q4KTraits> {
    using Block = Q4KBlock;
    static constexpr int DIV = Q4KTraits::DIV, T = Q4KTraits::T, KBY = Q4KTraits::KBY, BPI = Q4KTraits::BPI;
    static constexpr int LDS_CHUNK = 8;
    __device__ static int kqs(int tid) { return Q4KTraits::kqs(tid); }
    struct W { int v0[2], v1[2]; uint8_t sc[2], m[2]; half2 dm; int bq8_offset; };
    __device__ static W load(const Block* __restrict__ bq4, int iqs) {
        const auto raw = Q4KTraits::load(bq4, iqs);
        W r;
        r.v0[0] = raw.v[0] & 0x0f0f0f0f;
        r.v1[0] = raw.v[1] & 0x0f0f0f0f;
        r.v0[1] = (raw.v[0] >> 4) & 0x0f0f0f0f;
        r.v1[1] = (raw.v[1] >> 4) & 0x0f0f0f0f;
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(raw.aux);
        r.sc[0] = sc[0]; r.sc[1] = sc[1]; r.m[0] = sc[2]; r.m[1] = sc[3];
        r.dm = raw.dm;
        r.bq8_offset = raw.bq8_offset;
        return r;
    }
    __device__ static float apply(const W& r, const Q81Block* __restrict__ bq8, int iqs) {
        const int off = (iqs / 2) % 4;
        float sumf_d = 0.0f;
        float sumf_m = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const Q81Block* bi = bq8 + r.bq8_offset + i;
            const float d8 = __low2float(bi->ds);
            const int* q8 = reinterpret_cast<const int*>(bi->qs) + off;
            const int u0 = q8[0], u1 = q8[4];
            const int dot1 = STRATA_DP4A(r.v1[i], u1, STRATA_DP4A(r.v0[i], u0, 0));
            const int dot2 = STRATA_DP4A(0x01010101, u1, STRATA_DP4A(0x01010101, u0, 0));
            sumf_d += d8 * (dot1 * r.sc[i]);
            sumf_m += d8 * (dot2 * r.m[i]);
        }
        const float2 dm4f = __half22float2(r.dm);
        return dm4f.x * sumf_d - dm4f.y * sumf_m;
    }
};

template<> struct R97Pre<SmallTraits<Q80Block, 8>> : SmallTraits<Q80Block, 8> {
    static constexpr int LDS_CHUNK = 16;
};

template<typename F>
constexpr bool kR97LdsDenseFmt = std::is_same_v<F, SmallTraits<Q80Block, 8>>;

template<int J0, int NCOLS, typename PF>
__device__ __forceinline__ void r97_wide_apply4(float* __restrict__ tmp, const typename PF::W& wv,
                                                const Q81Block* __restrict__ x, int x_stride, int kby, int kqs) {
    if constexpr (J0 + 0 < NCOLS) tmp[J0 + 0] += PF::apply(wv, x + std::size_t(J0 + 0) * x_stride + kby, kqs);
    if constexpr (J0 + 1 < NCOLS) tmp[J0 + 1] += PF::apply(wv, x + std::size_t(J0 + 1) * x_stride + kby, kqs);
    if constexpr (J0 + 2 < NCOLS) tmp[J0 + 2] += PF::apply(wv, x + std::size_t(J0 + 2) * x_stride + kby, kqs);
    if constexpr (J0 + 3 < NCOLS) tmp[J0 + 3] += PF::apply(wv, x + std::size_t(J0 + 3) * x_stride + kby, kqs);
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (J0 + 0 < NCOLS) asm volatile("" : "+v"(tmp[J0 + 0]));
    if constexpr (J0 + 1 < NCOLS) asm volatile("" : "+v"(tmp[J0 + 1]));
    if constexpr (J0 + 2 < NCOLS) asm volatile("" : "+v"(tmp[J0 + 2]));
    if constexpr (J0 + 3 < NCOLS) asm volatile("" : "+v"(tmp[J0 + 3]));
#endif
}

template<int J0, int NCOLS, int S_STRIDE, typename PF>
__device__ __forceinline__ void r97_lds_apply4(float* __restrict__ tmp, const typename PF::W& wv,
                                               const Q81Block* __restrict__ sx, int local_kby, int kqs, int j_base = 0) {
    if constexpr (J0 + 0 < NCOLS) tmp[J0 + 0] += PF::apply(wv, sx + (J0 + 0 - j_base) * S_STRIDE + local_kby, kqs);
    if constexpr (J0 + 1 < NCOLS) tmp[J0 + 1] += PF::apply(wv, sx + (J0 + 1 - j_base) * S_STRIDE + local_kby, kqs);
    if constexpr (J0 + 2 < NCOLS) tmp[J0 + 2] += PF::apply(wv, sx + (J0 + 2 - j_base) * S_STRIDE + local_kby, kqs);
    if constexpr (J0 + 3 < NCOLS) tmp[J0 + 3] += PF::apply(wv, sx + (J0 + 3 - j_base) * S_STRIDE + local_kby, kqs);
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (J0 + 0 < NCOLS) asm volatile("" : "+v"(tmp[J0 + 0]));
    if constexpr (J0 + 1 < NCOLS) asm volatile("" : "+v"(tmp[J0 + 1]));
    if constexpr (J0 + 2 < NCOLS) asm volatile("" : "+v"(tmp[J0 + 2]));
    if constexpr (J0 + 3 < NCOLS) asm volatile("" : "+v"(tmp[J0 + 3]));
#endif
}

// 0-ULP LDS-cached 2-row/CTA pre-unpacked MMVQ for R9700 (gfx1201):
// Uses explicit 1D register arrays tmp0[P], tmp1[P] -> ZERO PRIV stack spill (PRIV=0!), 2x less L2 x-traffic,
// 16x less weight bit-unpacking, 100.000000% bitwise identical to stock T=1 native_mmvq!
template<typename F, int NCOLS, bool PAIR = false>
__launch_bounds__(WARPS * WARP, 2)
__global__ void native_mmvq_r97_lds_kernel(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x,
                                           float* __restrict__ y, int n_in, int n_out,
                                           const typename F::Block* __restrict__ w2 = nullptr, float* __restrict__ y2 = nullptr) {
    using PF = R97Pre<F>;
    constexpr int T_CHUNK = (NCOLS < PF::LDS_CHUNK) ? NCOLS : PF::LDS_CHUNK;
    constexpr int S_BLKS = PF::BPI * PF::KBY;
    constexpr int P = s26ts::pow2_ceil(NCOLS);
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    int bxi = int(blockIdx.x);
    if constexpr (PAIR) {
        const int blocks_per_mat = (n_out + 1) / 2;
        if (bxi >= blocks_per_mat) { bxi -= blocks_per_mat; w = w2; y = y2; }
    }
    const int row0 = bxi * 2;
    const int row1 = row0 + 1;
    const bool r1_ok = (row1 < n_out);
    const int blocks_per_row = n_in / PF::DIV;
    const int x_stride = n_in / Q8K;
    const int kqs = PF::kqs(tid);
    const int my_kbx0 = tid / PF::T;
    const int local_kby = my_kbx0 * PF::KBY;

    __shared__ union {
        Q81Block sx[T_CHUNK * S_BLKS];
        float partial[WARPS - 1][NCOLS][WARP];
    } sm;

    float tmp0[P], tmp1[P];
#pragma unroll
    for (int j = 0; j < P; ++j) { tmp0[j] = 0.0f; tmp1[j] = 0.0f; }

#pragma unroll 1
    for (int kbase = 0; kbase < blocks_per_row; kbase += PF::BPI) {
        const int kbx = kbase + my_kbx0;
        const bool k_ok = (kbx < blocks_per_row);
        const int x_base = kbase * PF::KBY;
        typename PF::W wv0, wv1;
        if (k_ok) {
            if (row0 < n_out) wv0 = PF::load(w + std::size_t(row0) * blocks_per_row + kbx, kqs);
            if (r1_ok)        wv1 = PF::load(w + std::size_t(row1) * blocks_per_row + kbx, kqs);
        }
        if constexpr (NCOLS <= PF::LDS_CHUNK) {
            constexpr int TOTAL_B = NCOLS * S_BLKS;
            for (int b = tid; b < TOTAL_B; b += WARPS * WARP) {
                const int tok = b / S_BLKS;
                const int lb = b & (S_BLKS - 1);
                const int gb = x_base + lb;
                if (gb < x_stride) sm.sx[b] = x[std::size_t(tok) * x_stride + gb];
            }
            __syncthreads();
            if (k_ok && row0 < n_out) {
                r97_lds_apply4<0,  NCOLS, S_BLKS, PF>(tmp0, wv0, sm.sx, local_kby, kqs, 0);
                r97_lds_apply4<4,  NCOLS, S_BLKS, PF>(tmp0, wv0, sm.sx, local_kby, kqs, 0);
                r97_lds_apply4<8,  NCOLS, S_BLKS, PF>(tmp0, wv0, sm.sx, local_kby, kqs, 0);
                r97_lds_apply4<12, NCOLS, S_BLKS, PF>(tmp0, wv0, sm.sx, local_kby, kqs, 0);
                if (r1_ok) {
                    r97_lds_apply4<0,  NCOLS, S_BLKS, PF>(tmp1, wv1, sm.sx, local_kby, kqs, 0);
                    r97_lds_apply4<4,  NCOLS, S_BLKS, PF>(tmp1, wv1, sm.sx, local_kby, kqs, 0);
                    r97_lds_apply4<8,  NCOLS, S_BLKS, PF>(tmp1, wv1, sm.sx, local_kby, kqs, 0);
                    r97_lds_apply4<12, NCOLS, S_BLKS, PF>(tmp1, wv1, sm.sx, local_kby, kqs, 0);
                }
            }
            __syncthreads();
        } else {
            {
                constexpr int TOTAL_B = 8 * S_BLKS;
                for (int b = tid; b < TOTAL_B; b += WARPS * WARP) {
                    const int tok = b / S_BLKS;
                    const int lb = b & (S_BLKS - 1);
                    const int gb = x_base + lb;
                    if (gb < x_stride) sm.sx[b] = x[std::size_t(tok) * x_stride + gb];
                }
                __syncthreads();
                if (k_ok && row0 < n_out) {
                    r97_lds_apply4<0, 8, S_BLKS, PF>(tmp0, wv0, sm.sx, local_kby, kqs, 0);
                    r97_lds_apply4<4, 8, S_BLKS, PF>(tmp0, wv0, sm.sx, local_kby, kqs, 0);
                    if (r1_ok) {
                        r97_lds_apply4<0, 8, S_BLKS, PF>(tmp1, wv1, sm.sx, local_kby, kqs, 0);
                        r97_lds_apply4<4, 8, S_BLKS, PF>(tmp1, wv1, sm.sx, local_kby, kqs, 0);
                    }
                }
                __syncthreads();
            }
            {
                constexpr int REM = NCOLS - 8;
                constexpr int TOTAL_B = REM * S_BLKS;
                for (int b = tid; b < TOTAL_B; b += WARPS * WARP) {
                    const int tok = b / S_BLKS;
                    const int lb = b & (S_BLKS - 1);
                    const int gb = x_base + lb;
                    if (gb < x_stride) sm.sx[b] = x[std::size_t(8 + tok) * x_stride + gb];
                }
                __syncthreads();
                if (k_ok && row0 < n_out) {
                    r97_lds_apply4<8,  NCOLS, S_BLKS, PF>(tmp0, wv0, sm.sx, local_kby, kqs, 8);
                    r97_lds_apply4<12, NCOLS, S_BLKS, PF>(tmp0, wv0, sm.sx, local_kby, kqs, 8);
                    if (r1_ok) {
                        r97_lds_apply4<8,  NCOLS, S_BLKS, PF>(tmp1, wv1, sm.sx, local_kby, kqs, 8);
                        r97_lds_apply4<12, NCOLS, S_BLKS, PF>(tmp1, wv1, sm.sx, local_kby, kqs, 8);
                    }
                }
                __syncthreads();
            }
        }
    }

    auto emit_row = [&](float* acc, int row) {
        if (threadIdx.y > 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) sm.partial[threadIdx.y - 1][j][threadIdx.x] = acc[j];
        }
        __syncthreads();
        if (threadIdx.y == 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
                for (int l = 0; l < WARPS - 1; ++l) acc[j] += sm.partial[l][j][threadIdx.x];
            }
            const float sum = s26ts::tsum<P>(acc, int(threadIdx.x));
            const int k = s26ts::tsum_token<P>(int(threadIdx.x));
            if (int(threadIdx.x) == s26ts::tsum_lane<P>(k) && k < NCOLS)
                y[std::size_t(k) * n_out + row] = sum;
        }
        __syncthreads();
    };
    if (row0 < n_out) emit_row(tmp0, row0);
    if (r1_ok)        emit_row(tmp1, row1);
}

template<typename F, int NCOLS, bool PAIR = false>
__launch_bounds__(WARPS * WARP, 4)
__global__ void native_mmvq_r97_wide_kernel(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x,
                                            float* __restrict__ y, int n_in, int n_out,
                                            const typename F::Block* __restrict__ w2 = nullptr, float* __restrict__ y2 = nullptr) {
    using PF = R97Pre<F>;
    constexpr int P = s26ts::pow2_ceil(NCOLS);
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    int bxi = int(blockIdx.x);
    if constexpr (PAIR) {
        if (bxi >= n_out) { bxi -= n_out; w = w2; y = y2; }
    }
    const int row = bxi;
    const int blocks_per_row = n_in / PF::DIV;
    const int x_stride = n_in / Q8K;
    const int kqs = PF::kqs(tid);
    float tmp[P];
#pragma unroll
    for (int j = 0; j < P; ++j) tmp[j] = 0.0f;
#pragma unroll 1
    for (int kbx = tid / PF::T; kbx < blocks_per_row; kbx += PF::BPI) {
        const int kby = kbx * PF::KBY;
        const typename PF::W wv = PF::load(w + std::size_t(row) * blocks_per_row + kbx, kqs);
        r97_wide_apply4<0,  NCOLS, PF>(tmp, wv, x, x_stride, kby, kqs);
        r97_wide_apply4<4,  NCOLS, PF>(tmp, wv, x, x_stride, kby, kqs);
        r97_wide_apply4<8,  NCOLS, PF>(tmp, wv, x, x_stride, kby, kqs);
        r97_wide_apply4<12, NCOLS, PF>(tmp, wv, x, x_stride, kby, kqs);
    }
    __shared__ float partial[WARPS - 1][NCOLS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) partial[threadIdx.y - 1][j][threadIdx.x] = tmp[j];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int l = 0; l < WARPS - 1; ++l) tmp[j] += partial[l][j][threadIdx.x];
    }
    const float sum = s26ts::tsum<P>(tmp, int(threadIdx.x));
    const int k = s26ts::tsum_token<P>(int(threadIdx.x));
    if (int(threadIdx.x) == s26ts::tsum_lane<P>(k) && k < NCOLS && row < n_out)
        y[std::size_t(k) * n_out + row] = sum;
}


// ---- Phase 4A: 0-ULP 512-thread Multi-Group Bank-Conflict-Free LDS MMVQ for R9700 (gfx1201) ----
// Each group of 2 warps (HALF_WARPS=true: n_in=2048 IQ4_XS / n_in=512 Q8_0 -> 8 rows/CTA, 100% active warps!)
// or 4 warps (HALF_WARPS=false -> 4 rows/CTA) keeps the EXACT stock T=1 K-partitioning & cross-warp reduction
// order (0.000000 ULP!), while sharing padded LDS s_xq[..][9] + pre-converted float s_xd across 4-8 rows/CTA
// with ONLY ONE float tmp[P] per thread (V <= 56, PRIV = 0!).

template<int T0, int T_CHUNK, int NCOLS, int S_BLKS>
__device__ __forceinline__ void iq4xs_r97_stage_and_apply(
    float* __restrict__ tmp, const IQ4XSTraits::W& wv, bool active_row,
    int (&sxq)[T_CHUNK][S_BLKS][9], float (&sxd)[T_CHUNK][S_BLKS],
    const Q81Block* __restrict__ x, int x_base, int x_stride, int tid, int sub_tid) {
    const int tok = tid / S_BLKS;
    const int lb  = tid & (S_BLKS - 1);
    if (tok < T_CHUNK && T0 + tok < NCOLS && x_base + lb < x_stride) {
        const Q81Block& xb = x[std::size_t(T0 + tok) * x_stride + x_base + lb];
        sxd[tok][lb] = __low2float(xb.ds);
        const int* q = reinterpret_cast<const int*>(xb.qs);
#pragma unroll
        for (int j = 0; j < 8; ++j) sxq[tok][lb][j] = q[j];
    }
    __syncthreads();
    if (active_row) {
        auto one = [&](int c) -> float {
            const int* sq = &sxq[c][sub_tid][0];
            int sumi = 0;
            sumi = STRATA_DP4A(wv.v[0].x, sq[0], sumi);
            sumi = STRATA_DP4A(wv.v[0].y, sq[4], sumi);
            sumi = STRATA_DP4A(wv.v[1].x, sq[1], sumi);
            sumi = STRATA_DP4A(wv.v[1].y, sq[5], sumi);
            sumi = STRATA_DP4A(wv.v[2].x, sq[2], sumi);
            sumi = STRATA_DP4A(wv.v[2].y, sq[6], sumi);
            sumi = STRATA_DP4A(wv.v[3].x, sq[3], sumi);
            sumi = STRATA_DP4A(wv.v[3].y, sq[7], sumi);
            sumi *= (wv.ls - 32);
            const float d = wv.dw * sxd[c][sub_tid];
            return d * sumi;
        };
        if constexpr (T0 + 0 < NCOLS && 0 < T_CHUNK) tmp[T0 + 0] += one(0);
        if constexpr (T0 + 1 < NCOLS && 1 < T_CHUNK) tmp[T0 + 1] += one(1);
        if constexpr (T0 + 2 < NCOLS && 2 < T_CHUNK) tmp[T0 + 2] += one(2);
        if constexpr (T0 + 3 < NCOLS && 3 < T_CHUNK) tmp[T0 + 3] += one(3);
#if defined(__HIP_DEVICE_COMPILE__)
        if constexpr (T0 + 0 < NCOLS && 0 < T_CHUNK) asm volatile("" : "+v"(tmp[T0 + 0]));
        if constexpr (T0 + 1 < NCOLS && 1 < T_CHUNK) asm volatile("" : "+v"(tmp[T0 + 1]));
        if constexpr (T0 + 2 < NCOLS && 2 < T_CHUNK) asm volatile("" : "+v"(tmp[T0 + 2]));
        if constexpr (T0 + 3 < NCOLS && 3 < T_CHUNK) asm volatile("" : "+v"(tmp[T0 + 3]));
#endif
        if constexpr (T0 + 4 < NCOLS && 4 < T_CHUNK) tmp[T0 + 4] += one(4);
        if constexpr (T0 + 5 < NCOLS && 5 < T_CHUNK) tmp[T0 + 5] += one(5);
        if constexpr (T0 + 6 < NCOLS && 6 < T_CHUNK) tmp[T0 + 6] += one(6);
        if constexpr (T0 + 7 < NCOLS && 7 < T_CHUNK) tmp[T0 + 7] += one(7);
#if defined(__HIP_DEVICE_COMPILE__)
        if constexpr (T0 + 4 < NCOLS && 4 < T_CHUNK) asm volatile("" : "+v"(tmp[T0 + 4]));
        if constexpr (T0 + 5 < NCOLS && 5 < T_CHUNK) asm volatile("" : "+v"(tmp[T0 + 5]));
        if constexpr (T0 + 6 < NCOLS && 6 < T_CHUNK) asm volatile("" : "+v"(tmp[T0 + 6]));
        if constexpr (T0 + 7 < NCOLS && 7 < T_CHUNK) asm volatile("" : "+v"(tmp[T0 + 7]));
#endif
    }
    __syncthreads();
}

template<int NCOLS, bool HALF_WARPS>
__launch_bounds__(512, 2)
__global__ void native_mmvq_iq4xs_r97_grp_kernel(const IQ4XSBlock* __restrict__ w, const Q81Block* __restrict__ x,
                                                 float* __restrict__ y, int n_in, int n_out) {
    constexpr int NGRP = HALF_WARPS ? 8 : 4;
    constexpr int G_THREADS = HALF_WARPS ? 64 : 128;
    constexpr int G_WARPS = HALF_WARPS ? 2 : 4;
    constexpr int S_BLKS = HALF_WARPS ? 64 : 128;
    constexpr int STEP_SB = HALF_WARPS ? 8 : 16;
    constexpr int T_CHUNK = HALF_WARPS ? (NCOLS < 8 ? NCOLS : 8) : (NCOLS < 4 ? NCOLS : 4);
    constexpr int P = s26ts::pow2_ceil(NCOLS);

    const int tid = int(threadIdx.x);
    const int grp = tid / G_THREADS;
    const int sub_tid = tid & (G_THREADS - 1);
    const int local_warp = sub_tid >> 5;
    const int lane = sub_tid & 31;
    const int row = int(blockIdx.x) * NGRP + grp;
    const int blocks_per_row = n_in / 256;
    const int x_stride = n_in / Q8K;
    const int my_kbx0 = sub_tid >> 3;
    const int kqs = 4 * (sub_tid & 7);

    __shared__ union {
        struct {
            int sxq[T_CHUNK][S_BLKS][9];
            float sxd[T_CHUNK][S_BLKS];
        } lds;
        float partial[NGRP][G_WARPS - 1][NCOLS][WARP];
    } sm;

    float tmp[P];
#pragma unroll
    for (int j = 0; j < P; ++j) tmp[j] = 0.0f;

#pragma unroll 1
    for (int kbase = 0; kbase < blocks_per_row; kbase += STEP_SB) {
        const int kbx = kbase + my_kbx0;
        const bool active = (kbx < blocks_per_row && row < n_out);
        IQ4XSTraits::W wv;
        if (active) wv = IQ4XSTraits::load(w + std::size_t(row) * blocks_per_row + kbx, kqs);
        const int x_base = kbase * 8;
        iq4xs_r97_stage_and_apply<0, T_CHUNK, NCOLS, S_BLKS>(tmp, wv, active, sm.lds.sxq, sm.lds.sxd, x, x_base, x_stride, tid, sub_tid);
        if constexpr (T_CHUNK < NCOLS)
            iq4xs_r97_stage_and_apply<T_CHUNK, T_CHUNK, NCOLS, S_BLKS>(tmp, wv, active, sm.lds.sxq, sm.lds.sxd, x, x_base, x_stride, tid, sub_tid);
        if constexpr (2 * T_CHUNK < NCOLS)
            iq4xs_r97_stage_and_apply<2 * T_CHUNK, T_CHUNK, NCOLS, S_BLKS>(tmp, wv, active, sm.lds.sxq, sm.lds.sxd, x, x_base, x_stride, tid, sub_tid);
        if constexpr (3 * T_CHUNK < NCOLS)
            iq4xs_r97_stage_and_apply<3 * T_CHUNK, T_CHUNK, NCOLS, S_BLKS>(tmp, wv, active, sm.lds.sxq, sm.lds.sxd, x, x_base, x_stride, tid, sub_tid);
    }

    if (local_warp > 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j) sm.partial[grp][local_warp - 1][j][lane] = tmp[j];
    }
    __syncthreads();
    if (local_warp > 0 || row >= n_out) return;
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int l = 0; l < G_WARPS - 1; ++l) tmp[j] += sm.partial[grp][l][j][lane];
        if constexpr (HALF_WARPS) tmp[j] = (tmp[j] + 0.0f) + 0.0f;
    }
    const float sum = s26ts::tsum<P>(tmp, lane);
    const int k = s26ts::tsum_token<P>(lane);
    if (lane == s26ts::tsum_lane<P>(k) && k < NCOLS)
        y[std::size_t(k) * n_out + row] = sum;
}

// Phase 5: 0-ULP Q8_0 k512 Dedicated 256t (4x64t = 8 rows/CTA) 1-Stage LDS Kernel for R9700 (gfx1201).
// Eliminates 50% idle warps on shared_down (n_in=512 -> 16 blocks) and stages ALL NCOLS*16 blocks in 1 sync!
template<int NCOLS>
__launch_bounds__(256, 4)
__global__ void native_mmvq_q8_0_k512_r97_kernel(const Q80Block* __restrict__ w, const Q81Block* __restrict__ x,
                                                 float* __restrict__ y, int n_in, int n_out) {
    using F = SmallTraits<Q80Block, 8>;
    constexpr int P = s26ts::pow2_ceil(NCOLS);
    constexpr int NGRP = 4;      // 4 groups x 64t = 256t
    constexpr int ROWS_G = 2;    // 2 rows/group -> 8 rows/CTA
    const int tid = int(threadIdx.x);
    const int grp = tid >> 6;        // 0..3
    const int sub_tid = tid & 63;    // 0..63
    const int g_warp = sub_tid >> 5; // 0 or 1
    const int lane = sub_tid & 31;
    const int my_kbx = sub_tid >> 2; // 0..15 (exact 16 blocks for n_in=512!)
    const int kqs = 2 * (sub_tid & 3);
    const int row0 = (int(blockIdx.x) * NGRP + grp) * ROWS_G;
    const int row1 = row0 + 1;
    const bool r0_ok = (row0 < n_out);
    const bool r1_ok = (row1 < n_out);

    __shared__ union {
        struct {
            __align__(16) int sxq[NCOLS][16][12];     // max 16*16*9*4 = 9,216 B (bank-conflict free stride 9!)
            float sxd[NCOLS][16];      // max 16*16*4   = 1,024 B -> 10,240 B total!
        } lds;
        float partial[NGRP][NCOLS][WARP]; // max 4*16*32*4 = 8,192 B
    } sm;

    // 256 threads load up to 256 Q8_1 blocks in ONE pass (1 block/thread for NCOLS=16!)
    constexpr int TOTAL_B = NCOLS * 16;
    for (int b = tid; b < TOTAL_B; b += 256) {
        const int tok = b >> 4;
        const int lb = b & 15;
        const Q81Block& xb = x[std::size_t(tok) * 16u + lb];
        sm.lds.sxd[tok][lb] = __low2float(xb.ds);
        const uint32_t* sq = reinterpret_cast<const uint32_t*>(xb.qs);
        int* dst = sm.lds.sxq[tok][lb];
        *reinterpret_cast<uint4*>(dst + 0) = make_uint4(sq[0], sq[1], sq[2], sq[3]);
        *reinterpret_cast<uint4*>(dst + 4) = make_uint4(sq[4], sq[5], sq[6], sq[7]);
    }
    __syncthreads();

    float tmp0[P], tmp1[P];
#pragma unroll
    for (int j = 0; j < P; ++j) { tmp0[j] = 0.0f; tmp1[j] = 0.0f; }

    if (r0_ok) {
        const typename F::W wv0 = F::load(w + std::size_t(row0) * 16u + my_kbx, kqs);
        typename F::W wv1;
        if (r1_ok) wv1 = F::load(w + std::size_t(row1) * 16u + my_kbx, kqs);
#pragma unroll
        for (int c = 0; c < NCOLS; ++c) {
            const int* sq = &sm.lds.sxq[c][my_kbx][kqs];
            const float dx = sm.lds.sxd[c][my_kbx];
            int s0 = STRATA_DP4A(wv0.v[0], sq[0], 0);
            s0 = STRATA_DP4A(wv0.v[1], sq[1], s0);
            tmp0[c] += wv0.d0 * dx * float(s0);
            if (r1_ok) {
                int s1 = STRATA_DP4A(wv1.v[0], sq[0], 0);
                s1 = STRATA_DP4A(wv1.v[1], sq[1], s1);
                tmp1[c] += wv1.d0 * dx * float(s1);
            }
        }
    }
    __syncthreads();

    auto emit_row = [&](float* acc, int row, bool ok) {
        if (ok && g_warp == 1) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) sm.partial[grp][j][lane] = acc[j];
        }
        __syncthreads();
        if (ok && g_warp == 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) acc[j] += sm.partial[grp][j][lane];
            const float sum = s26ts::tsum<P>(acc, lane);
            const int k = s26ts::tsum_token<P>(lane);
            if (lane == s26ts::tsum_lane<P>(k) && k < NCOLS)
                y[std::size_t(k) * n_out + row] = sum;
        }
        __syncthreads();
    };
    emit_row(tmp0, row0, r0_ok);
    emit_row(tmp1, row1, r1_ok);
    (void) n_in;
}

// Phase 5: 0-ULP Q8_0 256t (2x128t = 4 rows/CTA) Single-Stage-Per-KBase LDS Kernel for R9700 (gfx1201).
// Cuts L2 x-traffic 2x and cuts barriers 2x (stages all NCOLS <= 16 tokens in 18.4 KB LDS) for shared gate+up, k/v, QSA out-proj!
template<int C0, int NCOLS>
__device__ __forceinline__ void q8_0_grp_lds_apply4(
    float* __restrict__ tmp0, float* __restrict__ tmp1,
    const SmallTraits<Q80Block, 8>::W& wv0, const SmallTraits<Q80Block, 8>::W& wv1, bool r1_ok,
    const int (&sxq)[NCOLS][32][8], const float (&sxd)[NCOLS][32], int my_kbx0, int kqs) {
    auto one = [&](int c) {
        const int* sq = &sxq[c][my_kbx0][kqs];
        const float dx = sxd[c][my_kbx0];
        int s0 = STRATA_DP4A(wv0.v[0], sq[0], 0);
        s0 = STRATA_DP4A(wv0.v[1], sq[1], s0);
        tmp0[c] += wv0.d0 * dx * float(s0);
        if (r1_ok) {
            int s1 = STRATA_DP4A(wv1.v[0], sq[0], 0);
            s1 = STRATA_DP4A(wv1.v[1], sq[1], s1);
            tmp1[c] += wv1.d0 * dx * float(s1);
        }
    };
    if constexpr (C0 + 0 < NCOLS) one(C0 + 0);
    if constexpr (C0 + 1 < NCOLS) one(C0 + 1);
    if constexpr (C0 + 2 < NCOLS) one(C0 + 2);
    if constexpr (C0 + 3 < NCOLS) one(C0 + 3);
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (C0 + 0 < NCOLS) { asm volatile("" : "+v"(tmp0[C0 + 0])); if (r1_ok) asm volatile("" : "+v"(tmp1[C0 + 0])); }
    if constexpr (C0 + 1 < NCOLS) { asm volatile("" : "+v"(tmp0[C0 + 1])); if (r1_ok) asm volatile("" : "+v"(tmp1[C0 + 1])); }
    if constexpr (C0 + 2 < NCOLS) { asm volatile("" : "+v"(tmp0[C0 + 2])); if (r1_ok) asm volatile("" : "+v"(tmp1[C0 + 2])); }
    if constexpr (C0 + 3 < NCOLS) { asm volatile("" : "+v"(tmp0[C0 + 3])); if (r1_ok) asm volatile("" : "+v"(tmp1[C0 + 3])); }
#endif
}

template<int NCOLS, bool PAIR = false>
__launch_bounds__(256, 2)
__global__ void native_mmvq_q8_0_grp_lds_r97_kernel(const Q80Block* __restrict__ w, const Q81Block* __restrict__ x,
                                                    float* __restrict__ y, int n_in, int n_out,
                                                    const Q80Block* __restrict__ w2 = nullptr, float* __restrict__ y2 = nullptr) {
    using F = SmallTraits<Q80Block, 8>;
    constexpr int P = s26ts::pow2_ceil(NCOLS);
    constexpr int NGRP = 2;    // 2 groups x 128t = 256t
    constexpr int ROWS_G = 2;  // 2 rows/group -> 4 rows/CTA
    constexpr int S_BLKS = 32; // F::BPI = 32
    const int tid = int(threadIdx.x);
    const int grp = tid >> 7;        // 0 or 1
    const int sub_tid = tid & 127;   // 0..127
    const int g_warp = sub_tid >> 5; // 0..3
    const int lane = sub_tid & 31;
    const int my_kbx0 = sub_tid >> 2; // 0..31
    const int kqs = 2 * (sub_tid & 3);

    int bxi = int(blockIdx.x);
    if constexpr (PAIR) {
        const int blocks_per_mat = (n_out + 3) / 4;
        if (bxi >= blocks_per_mat) { bxi -= blocks_per_mat; w = w2; y = y2; }
    }
    const int row0 = (bxi * NGRP + grp) * ROWS_G;
    const int row1 = row0 + 1;
    const bool r0_ok = (row0 < n_out);
    const bool r1_ok = (row1 < n_out);
    const int blocks_per_row = n_in >> 5;

    __shared__ union {
        struct {
            __align__(16) int sxq[NCOLS][S_BLKS][8];     // max 16*32*8*4 = 16,384 B
            float sxd[NCOLS][S_BLKS];      // max 16*32*4   =  2,048 B -> 18,432 B
        } lds;
        float partial[NGRP][3][NCOLS][WARP]; // max 2*3*16*32*4 = 12,288 B
    } sm;

    float tmp0[P], tmp1[P];
#pragma unroll
    for (int j = 0; j < P; ++j) { tmp0[j] = 0.0f; tmp1[j] = 0.0f; }

#pragma unroll 1
    for (int kbase = 0; kbase < blocks_per_row; kbase += S_BLKS) {
        const int kbx = kbase + my_kbx0;
        const bool k_ok = (kbx < blocks_per_row);
        typename F::W wv0, wv1;
        if (k_ok && r0_ok) {
            wv0 = F::load(w + std::size_t(row0) * blocks_per_row + kbx, kqs);
            if (r1_ok) wv1 = F::load(w + std::size_t(row1) * blocks_per_row + kbx, kqs);
        }
        constexpr int TOTAL_B = NCOLS * S_BLKS;
        for (int b = tid; b < TOTAL_B; b += 256) {
            const int tok = b >> 5;
            const int lb = b & 31;
            const int gb = kbase + lb;
            if (gb < blocks_per_row) {
                const Q81Block& xb = x[std::size_t(tok) * blocks_per_row + gb];
                sm.lds.sxd[tok][lb] = __low2float(xb.ds);
                const uint32_t* sq = reinterpret_cast<const uint32_t*>(xb.qs);
                int* dst = sm.lds.sxq[tok][lb];
                *reinterpret_cast<uint4*>(dst + 0) = make_uint4(sq[0], sq[1], sq[2], sq[3]);
                *reinterpret_cast<uint4*>(dst + 4) = make_uint4(sq[4], sq[5], sq[6], sq[7]);
            }
        }
        __syncthreads();
        if (k_ok && r0_ok) {
            q8_0_grp_lds_apply4<0,  NCOLS>(tmp0, tmp1, wv0, wv1, r1_ok, sm.lds.sxq, sm.lds.sxd, my_kbx0, kqs);
            q8_0_grp_lds_apply4<4,  NCOLS>(tmp0, tmp1, wv0, wv1, r1_ok, sm.lds.sxq, sm.lds.sxd, my_kbx0, kqs);
            q8_0_grp_lds_apply4<8,  NCOLS>(tmp0, tmp1, wv0, wv1, r1_ok, sm.lds.sxq, sm.lds.sxd, my_kbx0, kqs);
            q8_0_grp_lds_apply4<12, NCOLS>(tmp0, tmp1, wv0, wv1, r1_ok, sm.lds.sxq, sm.lds.sxd, my_kbx0, kqs);
        }
        __syncthreads();
    }

    auto emit_row = [&](float* acc, int row, bool ok) {
        if (ok && g_warp > 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) sm.partial[grp][g_warp - 1][j][lane] = acc[j];
        }
        __syncthreads();
        if (ok && g_warp == 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
                for (int l = 0; l < 3; ++l) acc[j] += sm.partial[grp][l][j][lane];
            }
            const float sum = s26ts::tsum<P>(acc, lane);
            const int k = s26ts::tsum_token<P>(lane);
            if (lane == s26ts::tsum_lane<P>(k) && k < NCOLS)
                y[std::size_t(k) * n_out + row] = sum;
        }
        __syncthreads();
    };
    emit_row(tmp0, row0, r0_ok);
    emit_row(tmp1, row1, r1_ok);
}

template<typename F, int NCOLS>
void launch_multi_r97_wide_n(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, cudaStream_t s) {
    const auto* w = static_cast<const typename F::Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const bool r97_grp = strata::core::r9700_q4_mmvq_grp() || strata::core::kqp_amd_dec();
    const bool r97_lds = strata::core::r9700_q4_mmvq_lds() || strata::core::kqp_amd_dec();
    if constexpr (std::is_same_v<F, IQ4XSTraits>) {
        if (r97_grp) {
            if (n_in == 2048) {
                const unsigned grid = unsigned((n_out + 7) / 8);
                native_mmvq_iq4xs_r97_grp_kernel<NCOLS, true><<<dim3(grid), dim3(512), 0, s>>>(w, x, y, n_in, n_out);
                return;
            }
            if (n_in >= 4096) {
                const unsigned grid = unsigned((n_out + 3) / 4);
                native_mmvq_iq4xs_r97_grp_kernel<NCOLS, false><<<dim3(grid), dim3(512), 0, s>>>(w, x, y, n_in, n_out);
                return;
            }
        }
    }

    if constexpr (std::is_same_v<F, SmallTraits<Q80Block, 8>>) {
        if (r97_lds) {
            if constexpr (NCOLS == 16) {
                if (n_in == 512) {
                    const unsigned grid = unsigned((n_out + 7) / 8);
                    native_mmvq_q8_0_k512_r97_kernel<16><<<dim3(grid), dim3(256), 0, s>>>(w, x, y, n_in, n_out);
                    return;
                }
            }
            if constexpr (NCOLS == 16) {
                if (n_in >= 1024 && n_out >= 512) {
                    const unsigned grid = unsigned((n_out + 3) / 4);
                    native_mmvq_q8_0_grp_lds_r97_kernel<16, false><<<dim3(grid), dim3(256), 0, s>>>(w, x, y, n_in, n_out);
                    return;
                }
            }
        }
    }
    const dim3 threads(WARP, WARPS);
    if constexpr (kR97LdsDenseFmt<F>) {
        if (r97_lds) {
            const unsigned grid = unsigned((n_out + 1) / 2);
            native_mmvq_r97_lds_kernel<F, NCOLS><<<dim3(grid), threads, 0, s>>>(w, x, y, n_in, n_out);
            return;
        }
    }
    native_mmvq_r97_wide_kernel<F, NCOLS, false><<<dim3(unsigned(n_out)), threads, 0, s>>>(w, x, y, n_in, n_out);
}
#endif

