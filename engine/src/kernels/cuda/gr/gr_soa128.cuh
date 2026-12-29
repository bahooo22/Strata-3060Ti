// gr: STRATA_HC_SOA128=1 (K1+K1b) - the SoA128 repack path: coalesced LDG.128 down and SoA16 up kernels

#pragma once



// =================================================================================================
// K1 + K1b (opt-in STRATA_HC_SOA128=1, CUDA sm_80+ q4_lite):
// Warp-coalesced 16B SoA LDG.128 HC Q8_0 down + 512-CTA UP_COLS=4 SoA16 direct-to-MMA up.
// Warp-coalesced uint4 loader + warp-broadcast scale inspired by PcificLtd/perence V17 (MIT).
// 0-ULP bitwise identical to gr_down_q8_fast_kernel + gr_up_q8_tc_kernel (origin/main default).
// =================================================================================================
#if defined(STRATA_Q4_OPT) && !defined(__HIPCC__)

namespace {
std::mutex& hc_soa128_mu() {
    static std::mutex mu;
    return mu;
}
std::unordered_map<const void*, int>& hc_soa128_map() {
    static std::unordered_map<const void*, int> m;
    return m;
}
int hc_soa128_lookup(const void* ptr) {
    if (!ptr) return 0;
    std::lock_guard<std::mutex> lk(hc_soa128_mu());
    const auto it = hc_soa128_map().find(ptr);
    return it == hc_soa128_map().end() ? 0 : it->second;
}

__device__ __forceinline__ uint4 hc_soa_ld_u4_cs(const uint4* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    return __ldcs(p);
#else
    return __ldg(p);
#endif
}

__device__ __forceinline__ uint32_t hc_soa_ld_u16_cs(const uint16_t* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    return (uint32_t) __ldcs(p);
#else
    return (uint32_t) __ldg(p);
#endif
}

__global__ void __launch_bounds__(256)
gr_repack_hc_down_soa128_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst) {
    // Grid: dim3(LR, Q8_NKC), Block: 32 threads (1 warp per (row, kc)).
    // Actually launch dim3(LR, Q8_NKC) with 32 threads, or 256 threads handling 8 (row, kc) pairs.
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = tid & 31;
    const int rk = tid >> 5;
    if (rk >= LR * Q8_NKC) return;
    const int r = rk / Q8_NKC;
    const int kc = rk - r * Q8_NKC;
    const int sub = lane & 7, bl = lane >> 3;
    const uint8_t* src_kc = src + (size_t) r * (D / 32) * Q8B + (size_t) kc * (Q8_KC / 32) * Q8B;
    uint4* dst4 = reinterpret_cast<uint4*>(dst + (size_t) r * D + (size_t) kc * Q8_KC);
    uint16_t* dst_d = reinterpret_cast<uint16_t*>(dst + (size_t) LR * D) + (size_t) r * (D / 32) + (size_t) kc * (Q8_KC / 32);

    uint32_t words[8];
#pragma unroll
    for (int s = 0; s < 8; ++s) {
        const uint8_t* blk = src_kc + (4 * s + bl) * Q8B;
        const uint32_t lo = (uint32_t) blk[2 + 4 * sub] | ((uint32_t) blk[3 + 4 * sub] << 8);
        const uint32_t hi = (uint32_t) blk[4 + 4 * sub] | ((uint32_t) blk[5 + 4 * sub] << 8);
        words[s] = lo | (hi << 16);
    }
    dst4[lane] = make_uint4(words[0], words[1], words[2], words[3]);
    dst4[32 + lane] = make_uint4(words[4], words[5], words[6], words[7]);
    const uint8_t* dblk = src_kc + lane * Q8B;
    dst_d[lane] = (uint16_t) ((uint32_t) dblk[0] | ((uint32_t) dblk[1] << 8));
}

__global__ void __launch_bounds__(128)
gr_repack_hc_up4_soa128_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst) {
    // Grid: N / 4 = 512 blocks, Block: 128 threads (4 warps).
    constexpr int NB_UP = LR / 32;
    const int blk = blockIdx.x;
    const int d0 = blk * 4;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int b0 = warp * 2, b1 = b0 + 1;
    const size_t base_w = ((size_t) blk * 4 + warp) * 32;
    const int g = lane >> 2, tig = lane & 3;
    const int s0 = g >> 2, s1 = 2 + s0, dd = g & 3;

    auto read_u32 = [&](int sc, int col, int b, int off) -> uint32_t {
        const uint8_t* p = src + ((size_t) (sc * N + col) * NB_UP + b) * Q8B + off;
        return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
    };
    auto read_u16 = [&](int sc, int col, int b) -> uint16_t {
        const uint8_t* p = src + ((size_t) (sc * N + col) * NB_UP + b) * Q8B;
        return (uint16_t) ((uint32_t) p[0] | ((uint32_t) p[1] << 8));
    };

    uint4* dst_q = reinterpret_cast<uint4*>(dst);
    uint16_t* dst_d = reinterpret_cast<uint16_t*>(dst + (size_t) HC * N * LR);
    dst_q[(base_w + lane) * 2 + 0] = make_uint4(
        read_u32(s0, d0 + dd, b0, 2 + tig * 4),
        read_u32(s1, d0 + dd, b0, 2 + tig * 4),
        read_u32(s0, d0 + dd, b0, 18 + tig * 4),
        read_u32(s1, d0 + dd, b0, 18 + tig * 4));
    dst_q[(base_w + lane) * 2 + 1] = make_uint4(
        read_u32(s0, d0 + dd, b1, 2 + tig * 4),
        read_u32(s1, d0 + dd, b1, 2 + tig * 4),
        read_u32(s0, d0 + dd, b1, 18 + tig * 4),
        read_u32(s1, d0 + dd, b1, 18 + tig * 4));
    const int bb = (lane < 16) ? b0 : b1;
    const int half_g = lane & 15;
    const int ss = half_g >> 2;
    const int cd = half_g & 3;
    dst_d[base_w + lane] = read_u16(ss, d0 + cd, bb);
}

__global__ void __launch_bounds__(256)
gr_dequant_hc_soa_down_kernel(const uint8_t* __restrict__ soa, uint16_t* __restrict__ out, int64_t nb) {
    const int64_t b = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    const int elem = threadIdx.x & 31;
    if (b >= nb) return;
    const int r = (int) (b / (D / 32));
    const int b_row = (int) (b - (int64_t) r * (D / 32));
    const int kc = b_row >> 5;
    const int b_kc = b_row & 31;
    const int s = b_kc >> 2;
    const int bl = b_kc & 3;
    const int sub = elem >> 2;
    const int byte_i = elem & 3;
    const int lane = (bl << 3) | sub;
    const uint16_t* soa_d = reinterpret_cast<const uint16_t*>(soa + (size_t) LR * D);
    const float d = __half2float(__ushort_as_half(soa_d[b]));
    const uint32_t* w32 = reinterpret_cast<const uint32_t*>(soa + (size_t) r * D + (size_t) kc * Q8_KC) +
                          ((s >= 4 ? 32 : 0) + lane) * 4 + (s & 3);
    const int8_t qv = (int8_t) (((*w32) >> (byte_i * 8)) & 0xffu);
    out[b * 32 + elem] = bf16_from_f32(d * (float) qv);
}

__global__ void __launch_bounds__(256)
gr_dequant_hc_soa_up4_kernel(const uint8_t* __restrict__ soa, uint16_t* __restrict__ out, int64_t nb) {
    constexpr int NB_UP = LR / 32;
    const int64_t b_glob = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    const int elem = threadIdx.x & 31;
    if (b_glob >= nb) return;
    const int row = (int) (b_glob / NB_UP);
    const int b = (int) (b_glob - (int64_t) row * NB_UP);
    const int sc = row / N;
    const int col = row - sc * N;
    const int blk = col >> 2;
    const int dd = col & 3;
    const int warp = b >> 1;
    const int b_par = b & 1;
    const int s_hi = sc >> 1;
    const int s_lo = sc & 1;
    const int g = (s_lo << 2) | dd;
    const int half16 = elem >> 4;
    const int tig = (elem >> 2) & 3;
    const int byte_i = elem & 3;
    const int lane = (g << 2) | tig;
    const size_t base_w = ((size_t) blk * 4 + warp) * 32;
    const uint32_t* q32 = reinterpret_cast<const uint32_t*>(soa) + ((base_w + lane) * 2 + b_par) * 4;
    const uint32_t word = q32[half16 * 2 + s_hi];
    const int8_t qv = (int8_t) ((word >> (byte_i * 8)) & 0xffu);
    const uint16_t* soa_d = reinterpret_cast<const uint16_t*>(soa + (size_t) HC * N * LR);
    const int d_lane = (b_par << 4) | (sc << 2) | dd;
    const float d = __half2float(__ushort_as_half(soa_d[base_w + d_lane]));
    out[b_glob * 32 + elem] = bf16_from_f32(d * (float) qv);
}

// sm_75 FP32-exact coalesced SoA128 up layout (kind=3, STRATA_HC_SOA128_SM75=1, q4_lite N=2048 HC=4 LR=256).
// 64 CTAs (UP_SOA_COLS=32), 16 warps (512 threads), 8 rows/warp: 4x less part/L2 traffic + ZERO-atomic fused Q8_1!
static constexpr int UP_SOA_COLS = 32;
static constexpr int UP_SOA_BLOCKS = N / UP_SOA_COLS;
static constexpr int UP_SOA_THREADS = 512;
static constexpr int UP_SOA_WARPS = UP_SOA_THREADS / 32;

__global__ void __launch_bounds__(UP_SOA_THREADS)
gr_repack_hc_up_fp32_soa128_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst) {
    constexpr int NB_UP = LR / 32;
    const int blk = blockIdx.x;
    const int d0 = blk * UP_SOA_COLS;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int bl = lane >> 3, sub = lane & 7;
    const int off = 2 + 4 * sub;

    auto row_of = [&](int qq) -> int {
        const int r = warp + qq * UP_SOA_WARPS;
        const int c = r / UP_SOA_COLS;
        const int dd = r - c * UP_SOA_COLS;
        return c * N + d0 + dd;
    };
    auto read_u32 = [&](int row, int b, int boff) -> uint32_t {
        const uint8_t* p = src + ((size_t) row * NB_UP + b) * Q8B + boff;
        return (uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24);
    };
    auto read_u16 = [&](int row, int b) -> uint16_t {
        const uint8_t* p = src + ((size_t) row * NB_UP + b) * Q8B;
        return (uint16_t) ((uint32_t) p[0] | ((uint32_t) p[1] << 8));
    };

    uint4* dst_q = reinterpret_cast<uint4*>(dst) + (((size_t) blk * UP_SOA_WARPS + warp) * 4) * 32;
    uint16_t* dst_d = reinterpret_cast<uint16_t*>(dst + (size_t) HC * N * LR) + ((size_t) blk * UP_SOA_WARPS + warp) * 64;
#pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int rA = row_of(2 * p);
        const int rB = row_of(2 * p + 1);
        dst_q[p * 32 + lane] = make_uint4(
            read_u32(rA, bl, off), read_u32(rA, 4 + bl, off),
            read_u32(rB, bl, off), read_u32(rB, 4 + bl, off));
    }
    dst_d[lane] = read_u16(row_of(lane >> 3), lane & 7);
    dst_d[32 + lane] = read_u16(row_of(4 + (lane >> 3)), lane & 7);
}

__global__ void __launch_bounds__(THREADS)
gr_dequant_hc_soa_up_fp32_kernel(const uint8_t* __restrict__ soa, uint16_t* __restrict__ out, int64_t nb) {
    constexpr int NB_UP = LR / 32;
    const int64_t b_glob = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    const int elem = threadIdx.x & 31;
    if (b_glob >= nb) return;
    const int row = (int) (b_glob / NB_UP);
    const int b = (int) (b_glob - (int64_t) row * NB_UP);
    const int sc = row / N;
    const int col = row - sc * N;
    const int blk = col / UP_SOA_COLS;
    const int dd = col - blk * UP_SOA_COLS;
    const int r = sc * UP_SOA_COLS + dd;
    const int warp = r & (UP_SOA_WARPS - 1);
    const int qq = r / UP_SOA_WARPS;
    const int p = qq >> 1;
    const int is_B = qq & 1;
    const int s = b >> 2;
    const int sub = elem >> 2;
    const int byte_i = elem & 3;
    const int lane = ((b & 3) << 3) | sub;
    const size_t q_idx = (((size_t) blk * UP_SOA_WARPS + warp) * 4 + p) * 32 + lane;
    const uint32_t* q32 = reinterpret_cast<const uint32_t*>(soa) + q_idx * 4;
    const uint32_t word = q32[is_B * 2 + s];
    const int8_t qv = (int8_t) ((word >> (byte_i * 8)) & 0xffu);
    const uint16_t* soa_d = reinterpret_cast<const uint16_t*>(soa + (size_t) HC * N * LR);
    const float d = __half2float(__ushort_as_half(soa_d[((size_t) blk * UP_SOA_WARPS + warp) * 64 + (qq * 8 + b)]));
    out[b_glob * 32 + elem] = bf16_from_f32(d * (float) qv);
}

// K1 Winner: LAYOUT=2 (SoA16_LDG128), STAGE=0 (inline PFS), RPW=2, WARPS=8, MINBLK=2, EVICT=1 (__ldcs), XSCACHE=1
// 0-ULP bitwise identical to gr_down_q8_fast_kernel (exact ssp[k] += r.x*r.x + ... order!).
template <int T>
__global__ void __launch_bounds__(THREADS, 2)
gr_down_q8_soa128_kernel(GrMulti m, float* __restrict__ part, float* __restrict__ ssg) {
    constexpr int P = pow2_ceil(T);
    constexpr int RPW = 2;
    constexpr int RG_ = LR / (WARPS * RPW);
    __shared__ __align__(16) float xs[T][Q8_KC];
    __shared__ float red[WARPS][T];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int rg = blockIdx.x, kc = blockIdx.y, c = kc / Q8_CPS;
    const bool inj = rg == RG_;
    const bool inj_bf16 = inj && m.a[0].q8_inject == nullptr;
    const int nrows = inj ? (((m.a[0].q8_inject != nullptr || m.a[0].w_inject != nullptr) && warp < HC) ? 1 : 0) : RPW;
    const int row0 = inj ? warp : (rg * WARPS + warp) * RPW;
    const int sub = lane & 7, bl = lane >> 3;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;

    // 4-token chunked staging to keep REG<=118, STACK:0 at T=8 with exact gr_down_q8_fast_kernel ssp order.
    float ssp[P];
#pragma unroll
    for (int k = 0; k < P; ++k) ssp[k] = 0.0f;
    static_assert(Q8_KC / 4 <= THREADS, "one staging chunk per thread");
    if (t < Q8_KC / 4) {
        const int col = kc * Q8_KC + 4 * t;
        const float4 g = __ldg(reinterpret_cast<const float4*>(m.a[0].w_norm + col));
#pragma unroll
        for (int k0 = 0; k0 < T; k0 += 4) {
            float4 rr[4], bb[4];
            float gwk[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int k = k0 + j;
                if (k < T) {
                    const FusedGrArgs& a = m.a[k];
                    rr[j] = *reinterpret_cast<const float4*>(a.R + col);
                    gwk[j] = 0.0f;
                    if (a.apply) {
                        bb[j] = *reinterpret_cast<const float4*>(a.bo_prev + (col - c * N));
                        gwk[j] = 2.0f * sigmoidf_(a.inj_prev[c] / (float) HC);
                    }
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int k = k0 + j;
                if (k < T) {
                    float4 r = rr[j];
                    if (m.a[k].apply) {
                        const float4 b = bb[j];
                        r.x = fmaf(b.x, gwk[j], r.x); r.y = fmaf(b.y, gwk[j], r.y);
                        r.z = fmaf(b.z, gwk[j], r.z); r.w = fmaf(b.w, gwk[j], r.w);
                    }
#if STRATA_GR_FAST_SSP_LOCKED
                    if (rg == 0) ssp[k] = gr_ssp4_locked(r, GR_SSP_X_FIRST && T <= 2);   // locked FMA order (prevents CUDA 13.x contraction drift)
#else
                    if (rg == 0) {
                        if constexpr (GR_SSP_X_FIRST && T <= 2) ssp[k] = gr_ssp4_locked(r, true);
                        else ssp[k] += gr_ssp4_released(r);
                    }
#endif
                    *reinterpret_cast<float4*>(&xs[k][4 * t]) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
                }
            }
        }
    }
    if (rg == 0) {
        const float v = tsum<P>(ssp, lane);
        if (owner) red[warp][tk] = v;
    }
    __syncthreads();
    if (rg == 0 && t < T) {
        float s = 0.0f;
        for (int w = 0; w < WARPS; ++w) s += red[w][t];
        ssg[t * Q8_NKC + kc] = s;
    }
    if (nrows == 0) return;

    const uint8_t* soa_q_base = m.a[0].q8_down;
    const uint16_t* soa_d_base = reinterpret_cast<const uint16_t*>(m.a[0].q8_down + (size_t) LR * D);

#pragma unroll 1
    for (int r = 0; r < RPW; ++r) {
        if (r >= nrows) break;
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
        if (inj) {
#pragma unroll
            for (int s = 0; s < Q8_SPB; ++s) {
                const int v = 32 * (4 * s + bl) + 4 * sub;
                float4 w;
                if (inj_bf16) {
                    const uint2 b = *reinterpret_cast<const uint2*>(m.a[0].w_inject + (size_t) row0 * D + (size_t) kc * Q8_KC + v);
                    w = make_float4(__uint_as_float(b.x << 16), __uint_as_float(b.x & 0xffff0000u),
                                    __uint_as_float(b.y << 16), __uint_as_float(b.y & 0xffff0000u));
                } else {
                    const uint8_t* blk = m.a[0].q8_inject + (size_t) row0 * (D / 32) * Q8B +
                                         (size_t) kc * (Q8_KC / 32) * Q8B + (4 * s + bl) * Q8B;
                    const float dw = q8_half(q8_ld16(blk));
                    const uint32_t qv = q8_ld16(blk + 2 + 4 * sub) | (q8_ld16(blk + 4 + 4 * sub) << 16);
                    w = q8_four(qv, dw);
                }
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                    acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                    acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
                }
            }
        } else {
            const uint4* q4_base = reinterpret_cast<const uint4*>(
                soa_q_base + (size_t) (row0 + r) * D + (size_t) kc * Q8_KC);
            const uint16_t* d_base = soa_d_base + (size_t) (row0 + r) * (D / 32) + (size_t) kc * (Q8_KC / 32);
            const uint4 c0 = hc_soa_ld_u4_cs(q4_base + lane);
            const uint4 c1 = hc_soa_ld_u4_cs(q4_base + 32 + lane);
            const float my_d = q8_half(hc_soa_ld_u16_cs(d_base + lane));
            const uint32_t qs[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
            for (int s = 0; s < Q8_SPB; ++s) {
                const int bidx = 4 * s + bl;
                const float dw = __shfl_sync(0xffffffffu, my_d, bidx);
                const float4 w = q8_four(qs[s], dw);
                const int v = 32 * bidx + 4 * sub;
#pragma unroll
                for (int k = 0; k < T; ++k) {
                    const float4 x = *reinterpret_cast<const float4*>(&xs[k][v]);
                    acc[k] = fmaf(w.x, x.x, acc[k]); acc[k] = fmaf(w.y, x.y, acc[k]);
                    acc[k] = fmaf(w.z, x.z, acc[k]); acc[k] = fmaf(w.w, x.w, acc[k]);
                }
            }
        }
        const int prow = inj ? LR + warp : row0 + r;
        const float v = tsum<P>(acc, lane);
        if (owner) part[((size_t) tk * Q8_NKC + kc) * PR + prow] = v;
    }
}

template <int T>
__global__ void __launch_bounds__(UP_SOA_THREADS, 1)
gr_up_q8_soa128_fp32_kernel(GrMulti m, const float* __restrict__ part, const float* __restrict__ ssg) {
    constexpr int P = pow2_ceil(T);
    constexpr int RPW8 = HC * UP_SOA_COLS / UP_SOA_WARPS;
    static_assert(RPW8 == 8 && Q8_UPS == 2 && LR == 256, "sm75 SoA128 up geometry");
    __shared__ __align__(16) float lo[T][LR];
    __shared__ float rsS[T][HC];
    __shared__ float g[T][HC][UP_SOA_COLS];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * UP_SOA_COLS;
    const int bl = lane >> 3;
    const int tk = tsum_token<P>(lane);
    const bool owner = lane == tsum_lane<P>(tk) && tk < T;

    const uint4* q_base = reinterpret_cast<const uint4*>(m.a[0].q8_up) + (((size_t) blockIdx.x * UP_SOA_WARPS + warp) * 4) * 32;
    const uint16_t* d_base = reinterpret_cast<const uint16_t*>(m.a[0].q8_up + (size_t) HC * N * LR) +
                             ((size_t) blockIdx.x * UP_SOA_WARPS + warp) * 64;
    const uint4 pair0 = hc_soa_ld_u4_cs(q_base + lane);
    const uint4 pair1 = hc_soa_ld_u4_cs(q_base + 32 + lane);
    const float my_d0 = q8_half(hc_soa_ld_u16_cs(d_base + lane));
    const float my_d1 = q8_half(hc_soa_ld_u16_cs(d_base + 32 + lane));

    if (t < T * HC) {
        const int k = t / HC, c = t - k * HC;
        float ss = 0.0f;
#pragma unroll
        for (int j = 0; j < Q8_CPS; ++j) ss += ssg[k * Q8_NKC + c * Q8_CPS + j];
        const float r = rsqrtf(ss / (float) N + m.a[k].eps);
        rsS[k][c] = r;
        if (blockIdx.x == 0) m.a[k].rs[c] = r;
    }
    __syncthreads();
    for (int i = t; i < T * PR; i += UP_SOA_THREADS) {
        const int k = i / PR, r = i - k * PR;
        if (r >= LR && (blockIdx.x != 0 || (m.a[k].w_inject == nullptr && m.a[k].q8_inject == nullptr))) continue;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) {
            float p = 0.0f;
#pragma unroll
            for (int j = 0; j < Q8_CPS; ++j) p += part[((size_t) k * Q8_NKC + c * Q8_CPS + j) * PR + r];
            sum = fmaf(rsS[k][c], p, sum);
        }
        if (r < LR) {
            const float x = sum / (float) HC;
            lo[k][r] = x / (1.0f + __expf(-x));
        } else {
            m.a[k].inject_out[r - LR] = sum;
        }
    }
    __syncthreads();
    const uint4 pair2 = hc_soa_ld_u4_cs(q_base + 64 + lane);
    const uint4 pair3 = hc_soa_ld_u4_cs(q_base + 96 + lane);

    auto eval_row = [&](int qq, uint32_t q0, uint32_t q1, float my_d) {
        const int r = warp + qq * UP_SOA_WARPS;
        const int c = r / UP_SOA_COLS, dd = r - c * UP_SOA_COLS, i = c * N + d0 + dd;
        const int dqq = (qq & 3) * 8;
        const float d0_w = __shfl_sync(0xffffffffu, my_d, dqq + bl);
        const float d1_w = __shfl_sync(0xffffffffu, my_d, dqq + 4 + bl);
        const float4 w0 = q8_four(q0, d0_w);
        const float4 w1 = q8_four(q1, d1_w);
        float rv = 0.0f, wn = 0.0f, bo = 0.0f, ip = 0.0f;
        bool apply = false;
        if (owner) {
            const FusedGrArgs& a = m.a[tk];
            rv = a.R[i];
            wn = a.w_norm[i];
            apply = a.apply;
            if (apply) { bo = a.bo_prev[d0 + dd]; ip = a.inj_prev[c]; }
        }
        float acc[P];
#pragma unroll
        for (int k = 0; k < P; ++k) acc[k] = 0.0f;
#pragma unroll
        for (int k = 0; k < T; ++k) {
            const float4 x0 = *reinterpret_cast<const float4*>(&lo[k][4 * lane]);
            acc[k] = fmaf(w0.x, x0.x, acc[k]); acc[k] = fmaf(w0.y, x0.y, acc[k]);
            acc[k] = fmaf(w0.z, x0.z, acc[k]); acc[k] = fmaf(w0.w, x0.w, acc[k]);
            const float4 x1 = *reinterpret_cast<const float4*>(&lo[k][128 + 4 * lane]);
            acc[k] = fmaf(w1.x, x1.x, acc[k]); acc[k] = fmaf(w1.y, x1.y, acc[k]);
            acc[k] = fmaf(w1.z, x1.z, acc[k]); acc[k] = fmaf(w1.w, x1.w, acc[k]);
        }
        const float mine = tsum<P>(acc, lane);
        if (owner) {
            if (apply) {
                rv = fmaf(bo, 2.0f * sigmoidf_(ip / (float) HC), rv);
                m.a[tk].R_out[i] = rv;
            }
            const float x = rv * wn * rsS[tk][c];
            g[tk][c][dd] = x * sigmoidf_(mine);
        }
    };
    eval_row(0, pair0.x, pair0.y, my_d0);
    eval_row(1, pair0.z, pair0.w, my_d0);
    eval_row(2, pair1.x, pair1.y, my_d0);
    eval_row(3, pair1.z, pair1.w, my_d0);
    eval_row(4, pair2.x, pair2.y, my_d1);
    eval_row(5, pair2.z, pair2.w, my_d1);
    eval_row(6, pair3.x, pair3.y, my_d1);
    eval_row(7, pair3.z, pair3.w, my_d1);

    __syncthreads();
    const bool want_q8 = (m.a[0].q8_mixed != nullptr);
    for (int i = t; i < T * UP_SOA_COLS; i += UP_SOA_THREADS) {
        const int k = i >> 5, col = i & 31;
        float sum = 0.0f;
#pragma unroll
        for (int c = 0; c < HC; ++c) sum += g[k][c][col];
        const float mv = sum / (float) HC;
        m.a[k].mixed[d0 + col] = mv;
        if (want_q8) g[k][0][col] = mv;
    }
    if (want_q8) {
        __syncthreads();
        if (warp < T) {
            const float xi = g[warp][0][lane];
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            const float d = q8_1_finite(q81_div(amax, 127.0f));
            const int8_t q = q8_1_quant(xi, d, amax);
            GrQ81* y = reinterpret_cast<GrQ81*>(m.a[warp].q8_mixed) + d0 / 32;
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
    }
}

// K1b Winner: UP_COLS=4 (512 CTAs, 4 warps = 128 threads), MINBLK=4, SoA16_DIRECT (0 weight SMEM),
// EVICT=1 (__ldcs before pdl_wait), LO_CACHE=0 (direct L2 read of mid_* after pdl_wait),
// + 8-CTA DSM cluster Q8_1 epilogue (or 4-warp fallback). 0-ULP bitwise identical to gr_up_q8_tc_kernel.
template <int T, bool CLUSTER_Q8>
__global__ void __launch_bounds__(128, 4)
gr_up_q8_soa4_kernel(GrMulti m, const float* part, const float* ssg) {
#if STRATA_GR_Q8_TC_SM80
    (void) part;
    constexpr int NB_UP = LR / 32;  // 8
    __shared__ float p_acc[4][HC][T][4];
    __shared__ float s_mix[CLUSTER_Q8 ? T : 1][CLUSTER_Q8 ? 4 : 1];

    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int d0 = blockIdx.x * 4;
    const int kh = warp;
    const int b0 = kh * 2, b1 = b0 + 1;
    const int g = lane >> 2, tig = lane & 3;
    const int t0 = 2 * tig, t1 = t0 + 1;

    // 1. Issue 2x coalesced 16B LDG.128 + 1x warp-coalesced scale load BEFORE pdl_wait()!
    const size_t widx = ((size_t) blockIdx.x * 4 + warp) * 32 + lane;
    const uint4* qptr = reinterpret_cast<const uint4*>(m.a[0].q8_up) + widx * 2;
    const uint16_t* dptr = reinterpret_cast<const uint16_t*>(m.a[0].q8_up + (size_t) HC * N * LR) +
                           ((size_t) blockIdx.x * 4 + warp) * 32;
    const uint4 frag_b0 = hc_soa_ld_u4_cs(qptr);
    const uint4 frag_b1 = hc_soa_ld_u4_cs(qptr + 1);
    const float my_d = q8_half(hc_soa_ld_u16_cs(dptr + lane));

    pdl_wait();

    // 2. Direct L2 reads of mid_rs / mid_lod / mid_loq (non-__ldg so compiler never hoists above pdl_wait!).
    const float* STRATA_PDL_RESTRICT mid_rs = ssg + (size_t) T * Q8_NKC;
    const float* STRATA_PDL_RESTRICT mid_lod = mid_rs + (size_t) T * HC;
    const int8_t* STRATA_PDL_RESTRICT mid_loq = reinterpret_cast<const int8_t*>(mid_lod + (size_t) T * NB_UP);

    const float dw0_b0 = __shfl_sync(0xffffffffu, my_d, g);
    const float dw1_b0 = __shfl_sync(0xffffffffu, my_d, 8 + g);
    const float dw0_b1 = __shfl_sync(0xffffffffu, my_d, 16 + g);
    const float dw1_b1 = __shfl_sync(0xffffffffu, my_d, 24 + g);

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    {
        const uint32_t bv0 = (g < T) ? *reinterpret_cast<const uint32_t*>(mid_loq + (size_t) g * LR + b0 * 32 + tig * 4) : 0u;
        const uint32_t bv1 = (g < T) ? *reinterpret_cast<const uint32_t*>(mid_loq + (size_t) g * LR + b0 * 32 + 16 + tig * 4) : 0u;
        int32_t d[4] = {0, 0, 0, 0};
        gr_mma_s8_m16n8k32(d, frag_b0.x, frag_b0.y, frag_b0.z, frag_b0.w, bv0, bv1);
        if (t0 < T) { const float dx0 = mid_lod[t0 * NB_UP + b0]; acc[0] = fmaf(dw0_b0 * dx0, (float) d[0], acc[0]); acc[2] = fmaf(dw1_b0 * dx0, (float) d[2], acc[2]); }
        if (t1 < T) { const float dx1 = mid_lod[t1 * NB_UP + b0]; acc[1] = fmaf(dw0_b0 * dx1, (float) d[1], acc[1]); acc[3] = fmaf(dw1_b0 * dx1, (float) d[3], acc[3]); }
    }
    {
        const uint32_t bv0 = (g < T) ? *reinterpret_cast<const uint32_t*>(mid_loq + (size_t) g * LR + b1 * 32 + tig * 4) : 0u;
        const uint32_t bv1 = (g < T) ? *reinterpret_cast<const uint32_t*>(mid_loq + (size_t) g * LR + b1 * 32 + 16 + tig * 4) : 0u;
        int32_t d[4] = {0, 0, 0, 0};
        gr_mma_s8_m16n8k32(d, frag_b1.x, frag_b1.y, frag_b1.z, frag_b1.w, bv0, bv1);
        if (t0 < T) { const float dx0 = mid_lod[t0 * NB_UP + b1]; acc[0] = fmaf(dw0_b1 * dx0, (float) d[0], acc[0]); acc[2] = fmaf(dw1_b1 * dx0, (float) d[2], acc[2]); }
        if (t1 < T) { const float dx1 = mid_lod[t1 * NB_UP + b1]; acc[1] = fmaf(dw0_b1 * dx1, (float) d[1], acc[1]); acc[3] = fmaf(dw1_b1 * dx1, (float) d[3], acc[3]); }
    }

    const int s0 = g >> 2;
    const int s1 = 2 + s0;
    const int dd_m = g & 3;
    if (t0 < T) { p_acc[kh][s0][t0][dd_m] = acc[0]; p_acc[kh][s1][t0][dd_m] = acc[2]; }
    if (t1 < T) { p_acc[kh][s0][t1][dd_m] = acc[1]; p_acc[kh][s1][t1][dd_m] = acc[3]; }
    __syncthreads();

    // 3. Epilogue: 1 half-warp (16 threads) per token (4 streams x 4 cols).
    const int tk = t >> 4;
    if (tk < T) {
        const int sc = (t >> 2) & 3;
        const int dd = t & 3;
        const int r_idx = sc * N + d0 + dd;
        const float dot = (p_acc[0][sc][tk][dd] + p_acc[1][sc][tk][dd]) +
                          (p_acc[2][sc][tk][dd] + p_acc[3][sc][tk][dd]);
        const FusedGrArgs& a = m.a[tk];
        float rv = a.R[r_idx];
        if (a.apply) {
            const float gw = 2.0f * sigmoidf_(a.inj_prev[sc] / (float) HC);
            rv = fmaf(a.bo_prev[d0 + dd], gw, rv);
            a.R_out[r_idx] = rv;
        }
        const float wn = __ldg(a.w_norm + r_idx);
        const float rs = mid_rs[tk * HC + sc];
        const float g0 = (rv * wn * rs) * sigmoidf_(dot);
        const unsigned hm = (lane < 16) ? 0x0000ffffu : 0xffff0000u;
        const float g1 = __shfl_down_sync(hm, g0, 4, 16);
        const float g2 = __shfl_down_sync(hm, g0, 8, 16);
        const float g3 = __shfl_down_sync(hm, g0, 12, 16);
        if (sc == 0) {
            float sum = 0.0f;
            sum += g0; sum += g1; sum += g2; sum += g3;
            const float mv = sum / (float) HC;
            a.mixed[d0 + dd] = mv;
            if constexpr (CLUSTER_Q8) s_mix[tk][dd] = mv;
        }
    }

    // 4. Q8_1 epilogue: 8-CTA DSM cluster (zero atomics, zero __threadfence, zero DRAM readback).
    if constexpr (CLUSTER_Q8) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
        gr_cl_arrive();
        gr_cl_wait();
        const unsigned rank = gr_cl_rank();
        float xi0 = 0.0f, xi1 = 0.0f;
        if (rank == 0u) {
            const unsigned sr = (unsigned) (lane >> 2);
            const int dd = lane & 3;
            if (warp < T) {
                const float* pm = (sr == 0u) ? &s_mix[warp][0] : gr_cl_map(&s_mix[warp][0], sr);
                xi0 = pm[dd];
            }
            if constexpr (T > 4) {
                if (warp + 4 < T) {
                    const float* pm = (sr == 0u) ? &s_mix[warp + 4][0] : gr_cl_map(&s_mix[warp + 4][0], sr);
                    xi1 = pm[dd];
                }
            }
        }
        gr_cl_arrive();
        gr_cl_wait();
        if (rank == 0u) {
            auto quant_store = [&](int tok_i, float xi) {
                float amax = fabsf(xi), sum = xi;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                const float d = q8_1_finite(q81_div(amax, 127.0f));
                const int8_t q = q8_1_quant(xi, d, amax);
                GrQ81* y = reinterpret_cast<GrQ81*>(m.a[tok_i].q8_mixed) + (d0 / 32);
                y->qs[lane] = q;
                if (lane == 0) y->ds = q8_1_ds(d, sum);
            };
            if (warp < T) quant_store(warp, xi0);
            if constexpr (T > 4) {
                if (warp + 4 < T) quant_store(warp + 4, xi1);
            }
        }
#else
        __trap();
#endif
    } else {
        if (m.a[0].q8_mixed != nullptr) gr_q8_tail_n_4w<8>(m, d0);
    }
#else
    (void) m; (void) part; (void) ssg;
#endif
}

template <int T>
static bool gr_up_soa4_cluster_ok() {
    static std::atomic<int> ok[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int cur = ok[dev].load(std::memory_order_acquire);
    if (cur == 0) {
        cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
        int major = 0, clusters = 0;
        cudaFuncAttributes fa{};
        cudaLaunchConfig_t probe{};
        cudaLaunchAttribute pat[1];
        pat[0].id = cudaLaunchAttributeClusterDimension;
        pat[0].val.clusterDim.x = 8;
        pat[0].val.clusterDim.y = 1;
        pat[0].val.clusterDim.z = 1;
        probe.gridDim = dim3(N / 4, 1, 1);
        probe.blockDim = dim3(128, 1, 1);
        probe.dynamicSmemBytes = 0;
        probe.attrs = pat;
        probe.numAttrs = 1;
        const bool good = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          strata::cc_major_of(major) >= 9 &&
                          cudaFuncGetAttributes(&fa, gr_up_q8_soa4_kernel<T, true>) == cudaSuccess &&
                          fa.ptxVersion >= 90 && fa.binaryVersion >= 90 &&
                          cudaOccupancyMaxActiveClusters(&clusters, gr_up_q8_soa4_kernel<T, true>, &probe) == cudaSuccess &&
                          clusters >= 1;
        if (!good) (void) cudaGetLastError();
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&prev_mode);
        cur = good ? 1 : -1;
        ok[dev].store(cur, std::memory_order_release);
    }
    return cur > 0;
}

template <int T>
static void launch_gr_up_soa4(const GrMulti& m, const float* part, const float* ssg, cudaStream_t st) {
    constexpr int BLOCKS = N / 4;
    if (m.a[0].q8_mixed != nullptr && (BLOCKS % 8 == 0) && gr_up_soa4_cluster_ok<T>()) {
        cudaLaunchConfig_t cfg{};
        cudaLaunchAttribute at[2];
        int n_attr = 0;
        at[n_attr].id = cudaLaunchAttributeClusterDimension;
        at[n_attr].val.clusterDim.x = 8;
        at[n_attr].val.clusterDim.y = 1;
        at[n_attr].val.clusterDim.z = 1;
        ++n_attr;
        if (pdl_scope() && pdl_launch_ok((const void*) gr_up_q8_soa4_kernel<T, true>, st)) {
            at[n_attr].id = cudaLaunchAttributeProgrammaticStreamSerialization;
            at[n_attr].val.programmaticStreamSerializationAllowed = 1;
            ++n_attr;
        }
        cfg.gridDim = dim3(BLOCKS, 1, 1);
        cfg.blockDim = dim3(128, 1, 1);
        cfg.dynamicSmemBytes = 0;
        cfg.stream = st;
        cfg.attrs = at;
        cfg.numAttrs = n_attr;
        if (cudaLaunchKernelEx(&cfg, gr_up_q8_soa4_kernel<T, true>, m, part, ssg) == cudaSuccess) {
            return;
        }
        (void) cudaGetLastError();
    }
    launch_pdl(gr_up_q8_soa4_kernel<T, false>, dim3(BLOCKS), dim3(128), 0, st, m, part, ssg);
}

static bool hc_soa128_device_ok() {
    if constexpr (N != 2048 || HC != 4 || LR != 256) return false;
    static std::atomic<int> ok[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int cur = ok[dev].load(std::memory_order_acquire);
    if (cur == 0) {
        cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
        int ma = 0;
        cudaFuncAttributes fa{};
        const bool good = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          strata::cc_major_of(ma) >= 8 &&
                          cudaFuncGetAttributes(&fa, gr_up_q8_soa4_kernel<1, false>) == cudaSuccess &&
                          fa.ptxVersion >= 80 && fa.binaryVersion >= 80;
        if (!good) (void) cudaGetLastError();
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&prev_mode);
        cur = good ? 1 : -1;
        ok[dev].store(cur, std::memory_order_release);
    }
    return cur > 0;
}
}  // namespace
#endif
