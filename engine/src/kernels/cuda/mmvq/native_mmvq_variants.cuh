// mmvq: format variants - Q8_V70, R97 LDS/wide/group, interleaved IL, wave64, packed Q8_0/Q6_K

#pragma once

#if !defined(__HIPCC__)
// ---- STRATA_Q8_V70=1 (opt-in, sm_70, sm_75, and sm_86 in the q4_lite build): the dense Q8_0 GEMV of 2..4 columns with its block loop unrolled.
// The default multi-column kernel (native_mmvq_multi_kernel<SmallTraits<Q80Block, 8>, NCOLS, WARPS, 2>) walks a row's
// blocks in a loop whose trip count is only known at run time, so a thread has one block of weights in flight at a time;
// with the 34-byte blocks (16-bit loads) a V100 reads Flash-Next's 6144 -> 2560 projections (ssm_out, attn_output) at
// 540-570 GB/s for 3 columns.  Here the trip count NIT = n_in / 1024 is a template parameter and every iteration's
// weights are loaded (F::load) before the first dot.  Each thread keeps the default kernel's blocks (kbx = tid / 4 +
// 32 it, the same two ints), adds F::apply's values in the same order per (column, row), and the cross-warp sum and xor
// tree are the default's, so every output is bitwise the default kernel's (and so a single-column call's).
// Taken for 2..4 columns, n_in a multiple of 1024 (2..8 x 1024) and an even n_out, not with STRATA_TSUM (another
// reduction; STRATA_B6_MMVQ_ROWS has no Q8_0 kernel, b6_launch declines it first).  Device code for sm_70, sm_75, and
// sm_86 (q4_lite) only (an empty kernel elsewhere, never launched).
// PAIR: blocks n_out / 2.. compute the same rows of w2 into y2, as native_mmvq_pair's kernel.
template<typename F, int NCOLS, int NIT, bool PAIR = false>
__launch_bounds__(WARPS * WARP, 4)
__global__ void q8_v70_kernel(const typename F::Block* __restrict__ w_, const Q81Block* __restrict__ x, float* __restrict__ y_,
                              int n_in, int n_out, const typename F::Block* __restrict__ w2 = nullptr, float* __restrict__ y2 = nullptr) {
    static_assert(F::BPI == 32 && F::T == 4, "the Q8_0 traits' thread layout");
    static_assert(NCOLS >= 2 && NCOLS <= 4 && NIT >= 2 && NIT <= 8, "q8_v70_launch's instantiations");
#if defined(STRATA_Q4_OPT)
#define STRATA_Q8_V70_86 1
#else
#define STRATA_Q8_V70_86 0
#endif
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 700 && __CUDA_ARCH__ != 750 && !(STRATA_Q8_V70_86 && __CUDA_ARCH__ == 860)
    (void) w_; (void) x; (void) y_; (void) n_in; (void) n_out; (void) w2; (void) y2;
#else
    constexpr int ROWS = 2;
    const typename F::Block* w = w_;
    float* y = y_;
    int bxi = int(blockIdx.x);
    if constexpr (PAIR) {
        if (bxi >= n_out / ROWS) { bxi -= n_out / ROWS; w = w2; y = y2; }
    }
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int row0 = ROWS * bxi;
    const int blocks_per_row = n_in / F::DIV;
    const int x_stride = n_in / Q8K;
    const int kqs = F::kqs(tid);
    typename F::W wv[NIT][ROWS];
#pragma unroll
    for (int it = 0; it < NIT; ++it)
#pragma unroll
        for (int i = 0; i < ROWS; ++i)
            wv[it][i] = F::load(w + std::size_t(row0 + i) * blocks_per_row + tid / F::T + it * F::BPI, kqs);
    float tmp[NCOLS][ROWS] = {};
#pragma unroll
    for (int it = 0; it < NIT; ++it) {
        const int kby = (tid / F::T + it * F::BPI) * F::KBY;
#pragma unroll
        for (int i = 0; i < ROWS; ++i)
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) tmp[j][i] += F::apply(wv[it][i], x + std::size_t(j) * x_stride + kby, kqs);
    }
    __shared__ float partial[WARPS - 1][NCOLS][ROWS][WARP];
    if (threadIdx.y > 0) {
#pragma unroll
        for (int j = 0; j < NCOLS; ++j)
#pragma unroll
            for (int i = 0; i < ROWS; ++i) partial[threadIdx.y - 1][j][i][threadIdx.x] = tmp[j][i];
    }
    __syncthreads();
    if (threadIdx.y > 0) return;
#pragma unroll
    for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
        for (int i = 0; i < ROWS; ++i) {
#pragma unroll
            for (int l = 0; l < WARPS - 1; ++l) tmp[j][i] += partial[l][j][i][threadIdx.x];
            tmp[j][i] = warp_sum(tmp[j][i]);
            if (threadIdx.x == i && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = tmp[j][i];
        }
    }
#endif
}
int g_q8v_force = -1;   // native_mmvq_set_q8_unroll (tests): 0 / 1 forces the unrolled Q8_0 kernel off / on (its shapes only)
bool q8_v70_on() {
    // STRATA_Q8_V70=1 (opt-in): Volta (sm_70), and sm_86 with the Qwen4 path (the measured configuration)
    static const bool env = [] { const char* v = std::getenv("STRATA_Q8_V70"); return v != nullptr && std::atoi(v) != 0; }();
    if (g_q8v_force == 0 || (g_q8v_force < 0 && !env)) return false;
    static std::atomic<int> cap[16];   // the cards whose device code has the kernel: 0 unknown, 1 none, 2 sm_70, 3 sm_86
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) { cudaGetLastError(); return false; }
    int c = cap[dev].load(std::memory_order_relaxed);
    if (c == 0) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess;
        if (!ok) cudaGetLastError();
        c = !ok ? 1 : (maj == 7 && (mnr == 0 || mnr == 5)) ? 2 : (STRATA_Q8_V70_86 && maj == 8 && mnr == 6) ? 3 : 1;
        if (c != 1) {
            cudaFuncAttributes fa{};
            if (cudaFuncGetAttributes(&fa, q8_v70_kernel<SmallTraits<Q80Block, 8>, 2, 2>) != cudaSuccess) {
                cudaGetLastError();
                c = 1;
            } else if (fa.ptxVersion != maj * 10 + mnr) {
                c = 1;
            }
        }
        cap[dev].store(c, std::memory_order_relaxed);   // once, with the final answer
        if (c == 2 && env) std::fprintf(stderr, "strata: STRATA_Q8_V70=1: the unrolled Q8_0 GEMV for 2-4 columns on CUDA%d "
                                                "(bitwise the default kernel)\n", dev);
    }
    if (c == 1) return false;
    return g_q8v_force == 1 || c == 2 || strata::core::q4_opt_enabled();   // the tests; Volta; sm_86
}
template<typename F, int NCOLS>
bool q8_v70_launch(const typename F::Block* w, const Q81Block* x, float* y, int n_in, int n_out, cudaStream_t s) {
    if constexpr (!std::is_same_v<F, SmallTraits<Q80Block, 8>> || NCOLS < 2 || NCOLS > 4) {
        (void) w; (void) x; (void) y; (void) n_in; (void) n_out; (void) s;
        return false;
    } else {
        if (!g_multi_exact || s26_tsum_on() || n_in % 1024 != 0 || n_out % 2 != 0) return false;
        const int nit = n_in / 1024;
        if (nit < 2 || nit > 8 || !q8_v70_on()) return false;
        const dim3 threads(WARP, WARPS), blocks(unsigned(n_out / 2));
        switch (nit) {
        case 2: q8_v70_kernel<F, NCOLS, 2><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out); break;
        case 3: q8_v70_kernel<F, NCOLS, 3><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out); break;
        case 4: q8_v70_kernel<F, NCOLS, 4><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out); break;
        case 5: q8_v70_kernel<F, NCOLS, 5><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out); break;
        case 6: q8_v70_kernel<F, NCOLS, 6><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out); break;
        case 7: q8_v70_kernel<F, NCOLS, 7><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out); break;
        case 8: q8_v70_kernel<F, NCOLS, 8><<<blocks, threads, 0, s>>>(w, x, y, n_in, n_out); break;
        default: return false;
        }
        return true;
    }
}
// native_mmvq_pair's form: two Q8_0 matrices of one shape on one input (n_in 2048, the Qwen4-35B-A3B width, 2-4 columns)
template<int NCOLS>
bool q8_v70_pair_launch(const Q80Block* w1, const Q80Block* w2, const Q81Block* x, float* y1, float* y2, int n_in, int n_out,
                        cudaStream_t s) {
    using F = SmallTraits<Q80Block, 8>;
    // sm_86 only: Volta's STRATA_Q8_V70=1 opt-in keeps the pair call on q8_0_pair_launch, as before the pair form
    if (s26_tsum_on() || n_out % 2 != 0 || n_in != 2048 || !q8_v70_on() || dev_class() != 2) return false;
    const dim3 threads(WARP, WARPS), blocks{unsigned(n_out)};   // n_out / 2 blocks a matrix
    q8_v70_kernel<F, NCOLS, 2, true><<<blocks, threads, 0, s>>>(w1, x, y1, n_in, n_out, w2, y2);
    return true;
}
#endif
template<typename F, int NCOLS>
void launch_multi_n(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, cudaStream_t s) {
    const auto* w = static_cast<const typename F::Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    if (b6_launch<F, NCOLS>(w, x, y, n_in, n_out, s)) return;   // STRATA_B6_MMVQ_ROWS
#if !defined(__HIPCC__)
    if (q8_v70_launch<F, NCOLS>(w, x, y, n_in, n_out, s)) return;   // STRATA_Q8_V70
#endif
    if (!g_multi_exact) {
        constexpr int NW = NCOLS <= 4 ? 4 : 2;
        const unsigned blocks = unsigned((std::size_t(n_out) + 1) / 2);
        launch_pdl(native_mmvq_multi_kernel<F, NCOLS, NW, 2, false, false>,
            dim3(grid_pad(blocks, WARP * NW)), dim3(WARP, NW), 0, s, w, x, y, n_in, n_out,
                   (const typename F::Block*) nullptr, (float*) nullptr);
        return;
    }
    const dim3 threads(WARP, WARPS);
    // the PAIR arguments, unused here (launch_pdl passes every parameter)
    const typename F::Block* const no_w2 = nullptr;
    float* const no_y2 = nullptr;
    // #783 PR-h (stuchapin909): two rows per block for every K, not only small K - each row keeps its own partial sums and
    // reduction, so a row's result does not depend on its neighbour; STRATA_NO_MMVQ_ROWS2=1 keeps one row for large K
    static const bool rows1 = [] {
        const char* v = std::getenv("STRATA_NO_MMVQ_ROWS2");
        return v != nullptr && v[0] != '\0' && v[0] != '0';
    }();
    if ((rows1 || q8_0_rows1<F>(n_in, n_out)) && n_in / F::DIV >= F::BPI) {
        const dim3 grid(grid_pad(unsigned(n_out), WARP * WARPS));
        if (s26_tsum_on())
            launch_pdl(native_mmvq_multi_kernel<F, NCOLS, WARPS, 1, true, false>,
                grid, threads, 0, s, w, x, y, n_in, n_out, no_w2, no_y2);
        else
            launch_pdl(native_mmvq_multi_kernel<F, NCOLS, WARPS, 1, false, false>,
                grid, threads, 0, s, w, x, y, n_in, n_out, no_w2, no_y2);
        return;
    }
    constexpr int ROWS = 2;
    const dim3 grid(grid_pad(unsigned((std::size_t(n_out) + ROWS - 1) / ROWS), WARP * WARPS));
    if (s26_tsum_on())
        launch_pdl(native_mmvq_multi_kernel<F, NCOLS, WARPS, ROWS, true, false>,
            grid, threads, 0, s, w, x, y, n_in, n_out, no_w2, no_y2);
    else
        launch_pdl(native_mmvq_multi_kernel<F, NCOLS, WARPS, ROWS, false, false>,
            grid, threads, 0, s, w, x, y, n_in, n_out, no_w2, no_y2);
}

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

#if STRATA_VERIFY_MAX_T > 8
// Opt-in STRATA_MMVQ_WIDE_EXACT=1 (default 0 = off): single-pass 0-ULP ncols = 9..16 for Q8_0, Q4_K, Q5_K, Q6_K,
// IQ4_XS via native_mmvq_multi_kernel<F, NCOLS, WARPS, 1, TS, false> + launch_pdl.  Never instantiated when
// STRATA_VERIFY_MAX_T == 8.
template<typename F>
struct WideExactTraits {
    static constexpr bool ok = false;
    static constexpr int type = 0;
};
template<> struct WideExactTraits<SmallTraits<Q80Block, 8>> { static constexpr bool ok = true; static constexpr int type = 8; };
template<> struct WideExactTraits<Q4KTraits>                { static constexpr bool ok = true; static constexpr int type = 12; };
template<> struct WideExactTraits<Q5KTraits>                { static constexpr bool ok = true; static constexpr int type = 13; };
template<> struct WideExactTraits<Q6KTraits>                { static constexpr bool ok = true; static constexpr int type = 14; };
template<> struct WideExactTraits<IQ4XSTraits>              { static constexpr bool ok = true; static constexpr int type = 23; };

int mmvq_wide_exact_mode() {
    static const int mode = mmvq_wide_exact_parse(std::getenv("STRATA_MMVQ_WIDE_EXACT"));
    return mode;
}

template<typename F, int NCOLS>
void launch_wide_exact_n(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, cudaStream_t s) {
    const auto* w = static_cast<const typename F::Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const dim3 threads(WARP, WARPS);
    const typename F::Block* const no_w2 = nullptr;
    float* const no_y2 = nullptr;
    strata::dispatch::Stats::get().note("mmvq_wide_exact");
    if (s26_tsum_on())
        launch_pdl(native_mmvq_multi_kernel<F, NCOLS, WARPS, 1, true, false>, dim3(unsigned(n_out)), threads, 0, s,
                   w, x, y, n_in, n_out, no_w2, no_y2);
    else
        launch_pdl(native_mmvq_multi_kernel<F, NCOLS, WARPS, 1, false, false>, dim3(unsigned(n_out)), threads, 0, s,
                   w, x, y, n_in, n_out, no_w2, no_y2);
}

template<typename F>
bool try_launch_wide_exact(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                           cudaStream_t s) {
    if constexpr (!WideExactTraits<F>::ok) {
        (void) weights; (void) x_q8_1; (void) y; (void) n_in; (void) n_out; (void) ncols; (void) s;
        return false;
    } else {
        const int mode = mmvq_wide_exact_mode();
        if (!mmvq_wide_exact_eligible(mode, g_multi_exact, WideExactTraits<F>::type, ncols, MAX_NCOLS)) return false;
        switch (ncols) {
            case 9:  launch_wide_exact_n<F, 9>(weights, x_q8_1, y, n_in, n_out, s); return true;
            case 10: launch_wide_exact_n<F, 10>(weights, x_q8_1, y, n_in, n_out, s); return true;
            case 11: launch_wide_exact_n<F, 11>(weights, x_q8_1, y, n_in, n_out, s); return true;
            case 12: launch_wide_exact_n<F, 12>(weights, x_q8_1, y, n_in, n_out, s); return true;
#if STRATA_VERIFY_MAX_T > 12
            case 13: launch_wide_exact_n<F, 13>(weights, x_q8_1, y, n_in, n_out, s); return true;
            case 14: launch_wide_exact_n<F, 14>(weights, x_q8_1, y, n_in, n_out, s); return true;
            case 15: launch_wide_exact_n<F, 15>(weights, x_q8_1, y, n_in, n_out, s); return true;
            case 16: launch_wide_exact_n<F, 16>(weights, x_q8_1, y, n_in, n_out, s); return true;
#endif
            default: return false;
        }
    }
}
#endif

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
template<int NCOLS>
static void launch_q8_0_k512_rdna2(const Q80Block* w, const Q81Block* x, float* y, int n_in, int n_out, cudaStream_t s) {
    const unsigned grid = unsigned((n_out + 7) / 8);
    native_mmvq_q8_0_k512_r97_kernel<NCOLS><<<dim3(grid), dim3(256), 0, s>>>(w, x, y, n_in, n_out);
}
#endif
template<typename F>
void launch_multi(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols,
                  void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if constexpr (std::is_same_v<F, SmallTraits<Q80Block, 8>>) {
        if (g_multi_exact && n_in == 512 && ncols >= 2 && ncols <= 8 && strata::core::rdna23_active()) {
            const auto* w = static_cast<const Q80Block*>(weights);
            const auto* x = static_cast<const Q81Block*>(x_q8_1);
            switch (ncols) {
                case 2: launch_q8_0_k512_rdna2<2>(w, x, y, n_in, n_out, s); return;
                case 3: launch_q8_0_k512_rdna2<3>(w, x, y, n_in, n_out, s); return;
                case 4: launch_q8_0_k512_rdna2<4>(w, x, y, n_in, n_out, s); return;
                case 5: launch_q8_0_k512_rdna2<5>(w, x, y, n_in, n_out, s); return;
                case 6: launch_q8_0_k512_rdna2<6>(w, x, y, n_in, n_out, s); return;
                case 7: launch_q8_0_k512_rdna2<7>(w, x, y, n_in, n_out, s); return;
                case 8: launch_q8_0_k512_rdna2<8>(w, x, y, n_in, n_out, s); return;
                default: break;
            }
        }
    }
    if constexpr (kR97WideDenseFmt<F>) {
        const bool r97_wide = strata::core::r9700_q4_mmvq_wide() || strata::core::kqp_amd_dec();
        const bool r97_grp  = strata::core::r9700_q4_mmvq_grp()  || strata::core::kqp_amd_dec();
        const bool r97_lds  = strata::core::r9700_q4_mmvq_lds()  || strata::core::kqp_amd_dec();
        if (ncols > 16 && g_multi_exact && r97_wide) {
            const std::size_t x_col_bytes = std::size_t(n_in / 32) * sizeof(Q81Block);
            const auto* xb = static_cast<const uint8_t*>(x_q8_1);
            for (int c0 = 0; c0 < ncols; c0 += 16) {
                const int chunk = (ncols - c0 > 16) ? 16 : (ncols - c0);
                launch_multi<F>(weights, xb + std::size_t(c0) * x_col_bytes, y + std::size_t(c0) * std::size_t(n_out),
                                n_in, n_out, chunk, stream);
            }
            return;
        }
        constexpr bool kR97GrpFmt = std::is_same_v<F, SmallTraits<Q80Block, 8>> || std::is_same_v<F, IQ4XSTraits>;
        if (g_multi_exact && r97_wide &&
            ((ncols >= 9 && ncols <= 16) ||
             (ncols >= 4 && ncols <= 8 && ((kR97GrpFmt && r97_grp) ||
                                           (kR97LdsDenseFmt<F> && r97_lds))))) {
            switch (ncols) {
                case 4:  launch_multi_r97_wide_n<F, 4> (weights, x_q8_1, y, n_in, n_out, s); return;
                case 5:  launch_multi_r97_wide_n<F, 5> (weights, x_q8_1, y, n_in, n_out, s); return;
                case 6:  launch_multi_r97_wide_n<F, 6> (weights, x_q8_1, y, n_in, n_out, s); return;
                case 7:  launch_multi_r97_wide_n<F, 7> (weights, x_q8_1, y, n_in, n_out, s); return;
                case 8:  launch_multi_r97_wide_n<F, 8> (weights, x_q8_1, y, n_in, n_out, s); return;
                case 9:  launch_multi_r97_wide_n<F, 9> (weights, x_q8_1, y, n_in, n_out, s); return;
                case 10: launch_multi_r97_wide_n<F, 10>(weights, x_q8_1, y, n_in, n_out, s); return;
                case 11: launch_multi_r97_wide_n<F, 11>(weights, x_q8_1, y, n_in, n_out, s); return;
                case 12: launch_multi_r97_wide_n<F, 12>(weights, x_q8_1, y, n_in, n_out, s); return;
                case 13: launch_multi_r97_wide_n<F, 13>(weights, x_q8_1, y, n_in, n_out, s); return;
                case 14: launch_multi_r97_wide_n<F, 14>(weights, x_q8_1, y, n_in, n_out, s); return;
                case 15: launch_multi_r97_wide_n<F, 15>(weights, x_q8_1, y, n_in, n_out, s); return;
                case 16: launch_multi_r97_wide_n<F, 16>(weights, x_q8_1, y, n_in, n_out, s); return;
                default: break;
            }
        }
    }
#endif
#if STRATA_VERIFY_MAX_T > 8
    if (ncols > 8 && try_launch_wide_exact<F>(weights, x_q8_1, y, n_in, n_out, ncols, s)) return;
#endif
    // Avoid instantiating NCOLS=9..16 (which spill registers in b6_mmvq_rows_kernel / native_mmvq_multi_kernel).
    // Supported dense formats (Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS) already run single-pass ncols=9..16 in dense_i8_tc_mmvq;
    // any remaining fallback splits ncols > 8 into <= 8-column chunks (2..8 here, or single-column if rem == 1).
    if (ncols > 8) {
        const std::size_t x_col_bytes = std::size_t(n_in / 32) * sizeof(Q81Block);
        const auto* xb = static_cast<const uint8_t*>(x_q8_1);
        int c0 = 0;
        while (c0 < ncols) {
            int rem = ncols - c0;
            int chunk = rem > 8 ? (rem == 9 ? 5 : 8) : rem;
            launch_multi<F>(weights, xb + std::size_t(c0) * x_col_bytes, y + std::size_t(c0) * std::size_t(n_out),
                            n_in, n_out, chunk, stream);
            c0 += chunk;
        }
        return;
    }
    switch (ncols) {
        case 2: launch_multi_n<F, 2>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 3: launch_multi_n<F, 3>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 4: launch_multi_n<F, 4>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 5: launch_multi_n<F, 5>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 6: launch_multi_n<F, 6>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 7: launch_multi_n<F, 7>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 8: launch_multi_n<F, 8>(weights, x_q8_1, y, n_in, n_out, s); break;
        default: throw std::invalid_argument("native MMVQ multi-column launch requires 2 <= ncols <= MAX_NCOLS");
    }
}

#if !defined(STRATA_HIP_GFX906)   // Wave32 (CUDA + HIP RDNA Wave32 opt-in)
// ============================ ncols = 2..4 from interleaved activations (fork F4, Eddoursul) ============================
//
// `native_quantize_q8_1_il` also writes the columns interleaved (native_mmvq.hpp), so one load reads the same int of
// every column. A warp takes R rows and walks their blocks in the chunks of the exact layout above - its lane l's chunk
// m is what thread 32 (m % 4) + l does in iteration m / 4 - with a sum per virtual warp, added in warp order before the
// xor tree; each weight block is decoded once (the traits' `load`) and every column takes the single-column dot's own
// expression (the same *_q8_dot_impl calls), so each value is bitwise the multi-column kernel's. K-quants read the
// block-major copy; IQ4_XS, whose lanes read the same int of consecutive blocks, the position-major one.
struct IlIQ4XS {
    using F = IQ4XSTraits;
    static constexpr bool PM = true;
    template <int NC, class X>
    __device__ static void apply(const F::W& r, const X& x, int kby, int iqs, float (&out)[NC]) {
        const int b = kby + iqs / 4;
        int u0[4][NC], u1[4][NC];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            x.u(b, j, u0[j]);
            x.u(b, j + 4, u1[j]);
        }
        float d8[NC];
        x.scales(b, d8);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            int sumi = 0;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                sumi = STRATA_DP4A(r.v[j].x, u0[j][c], sumi);
                sumi = STRATA_DP4A(r.v[j].y, u1[j][c], sumi);
            }
            sumi *= r.ls - 32;
            const float d = r.dw * d8[c];
            out[c] = d * sumi;
        }
    }
    // P1 (native_mmvq_il_pf_kernel): the block's bytes as loaded, the table lookup and the scale decode deferred to
    // applyr so the loads of a whole group issue before any of them is consumed; the same integers and floats as apply
    static constexpr bool HAS_PF = true;
    struct RP { const uint8_t *qs, *sl, *blk; };   // a row's blocks for this lane: its qs ints, its scales_l byte, the block
    __device__ static RP rowptrs(const F::Block* __restrict__ row, int iqs) {
        const auto* b = reinterpret_cast<const uint8_t*>(row);
        return {b + 8 + 4 * iqs, b + 4 + iqs / 8, b};
    }
    struct WR { int q[4]; int sl, sh, d; };
    // the pointers of block kbx (RP::at), and the loads of block kbx + dv from them (dv a compile-time offset, so the
    // group's loads share one pointer set and differ by an immediate)
    __device__ static RP at(const RP& rp, int kbx) {
        constexpr int S = int(sizeof(F::Block));
        return {static_cast<const uint8_t*>(madw(rp.qs, kbx, S)), static_cast<const uint8_t*>(madw(rp.sl, kbx, S)),
                static_cast<const uint8_t*>(madw(rp.blk, kbx, S))};
    }
    __device__ static WR loadr(const RP& rp, int dv) {
        constexpr int S = int(sizeof(F::Block));
        const auto* qs = reinterpret_cast<const int*>(rp.qs + dv * S);
        WR r;
#pragma unroll
        for (int j = 0; j < 4; ++j) r.q[j] = ldg_nc_s32(qs + j);
        r.sl = ldg_nc_u8(rp.sl + dv * S);
        r.sh = ldg_nc_u16(rp.blk + dv * S + 2);
        r.d = ldg_nc_u16(rp.blk + dv * S);
        return r;
    }
    // the activations: position-major (every int of the 8 at a stride of nb), so the kernel's block pointers are not used
    __device__ static int xb(int) { return 0; }
    __device__ static int xp(int) { return 0; }
    template <int NC, bool FAST, class X>
    __device__ static void applyr(const WR& rr, const X& x, const int*, const float*, int kby, int iqs, float (&out)[NC]) {
        F::W r;
#pragma unroll
        for (int j = 0; j < 4; ++j) r.v[j] = iq4_table_lookup(rr.q[j]);
        r.ls = ((rr.sl >> (iqs & 0x04)) & 0x0f) | (((rr.sh >> (iqs / 2)) & 0x03) << 4);
        r.dw = __half2float(__ushort_as_half((unsigned short) rr.d));
        if constexpr (!FAST) {
            apply<NC>(r, x, kby, iqs, out);
        } else {
            // P2: sumi (|sumi| <= 32 * 127 * 127 = 516K < 2^22) through i2f_small, then times (float)(ls - 32): the product
            // |sumi * (ls - 32)| < 2^24 is exact in fp32, so it is the float of the int apply() converts; the same d * sumi
            const int b = kby + iqs / 4;
            int u0[4][NC], u1[4][NC];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                x.u(b, j, u0[j]);
                x.u(b, j + 4, u1[j]);
            }
            float d8[NC];
            x.scales(b, d8);
            const float fls = float(r.ls - 32);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                int sumi = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    sumi = STRATA_DP4A(r.v[j].x, u0[j][c], sumi);
                    sumi = STRATA_DP4A(r.v[j].y, u1[j][c], sumi);
                }
                const float fsumi = i2f_small(sumi + kI2fMagic) * fls;
                const float d = r.dw * d8[c];
                out[c] = d * fsumi;
            }
        }
    }
};
struct IlQ4K {
    using F = Q4KTraits;
    static constexpr bool PM = false;
    static constexpr bool HAS_PF = true;   // P1: F::W holds every byte of the block already (no pointer into it)
    struct RP { const uint8_t *qs, *sc, *blk; int iqs; };   // this lane's ql ints, its scale words, the block (dm)
    __device__ static RP rowptrs(const F::Block* __restrict__ row, int iqs) {
        const auto* b = reinterpret_cast<const uint8_t*>(row);
        const int bq8_offset = 2 * ((iqs / 2) / 4), jm = (bq8_offset / 2) & 1;
        return {b + 16 + 16 * bq8_offset + 4 * ((iqs / 2) % 4), b + 4 + 2 * jm, b, iqs};
    }
    using WR = F::W;
    __device__ static RP at(const RP& rp, int kbx) {
        constexpr int S = int(sizeof(F::Block));
        return {static_cast<const uint8_t*>(madw(rp.qs, kbx, S)), static_cast<const uint8_t*>(madw(rp.sc, kbx, S)),
                static_cast<const uint8_t*>(madw(rp.blk, kbx, S)), rp.iqs};
    }
    __device__ static WR loadr(const RP& rp, int dv) {   // F::load's bytes and aux arithmetic, block dv past rp's
        constexpr int S = int(sizeof(F::Block));
        const auto* ql = reinterpret_cast<const int*>(rp.qs + dv * S);
        const auto* sc = rp.sc + dv * S;
        WR r;
        r.bq8_offset = 2 * ((rp.iqs / 2) / 4);
        r.v[0] = ldg_nc_s32(ql);
        r.v[1] = ldg_nc_s32(ql + 4);
        const uint32_t s0 = ldg_nc_u16(sc), s2 = ldg_nc_u16(sc + 4), s4 = ldg_nc_u16(sc + 8);
        const int dm = ldg_nc_s32(rp.blk + dv * S);
        const int j = r.bq8_offset / 2;
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        r.aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
#if defined(__HIPCC__) && defined(_WIN32)  // the Windows HIP clang refuses std::memcpy in device code
        { half2 h; __builtin_memcpy(&h, &dm, 4); r.dm = h; }
#else
        { half2 h; std::memcpy(&h, &dm, 4); r.dm = h; }
#endif
        return r;
    }
    __device__ static int xb(int iqs) { return 2 * ((iqs / 2) / 4); }   // the lane's q8_1 block and int within a 256-chunk
    __device__ static int xp(int iqs) { return (iqs / 2) % 4; }
    template <int NC, bool FAST, class X>
    __device__ static void applyr(const WR& r, const X& x, const int* qb, const float* db, int kby, int iqs, float (&out)[NC]) {
        if constexpr (!FAST) {
            apply<NC>(r, x, kby, iqs, out);
        } else {   // P2: q4_q8_dot_impl with (dot1 * sc), (dot2 * m) through i2f_small (|dot1 * sc| <= 15240 * 63, |dot2 * m| <= 1016 * 63)
            int u[4][NC];
            float d8[2][NC];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                x.qat(qb + i * X::QB, u[2 * i]);
                x.qat(qb + i * X::QB + x.qp(4), u[2 * i + 1]);
                x.dat(db + i * X::DB, d8[i]);
            }
            const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
            const uint8_t* m = sc + 2;
            const float2 dm4f = __half22float2(r.dm);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float sumf_d = 0.0f;
                float sumf_m = 0.0f;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int v0i = (r.v[0] >> (4 * i)) & 0x0f0f0f0f;
                    const int v1i = (r.v[1] >> (4 * i)) & 0x0f0f0f0f;
                    const int dot1 = STRATA_DP4A(v1i, u[2 * i + 1][c], STRATA_DP4A(v0i, u[2 * i][c], 0));
                    const int dot2 = strata_bytesum2(u[2 * i + 1][c], u[2 * i][c]);
                    sumf_d += d8[i][c] * i2f_small(dot1 * sc[i] + kI2fMagic);
                    sumf_m += d8[i][c] * i2f_small(dot2 * m[i] + kI2fMagic);
                }
                out[c] = dm4f.x * sumf_d - dm4f.y * sumf_m;
            }
        }
    }
    template <int NC, class X>
    __device__ static void apply(const F::W& r, const X& x, int kby, int iqs, float (&out)[NC]) {
        int u[4][NC];
        float d8[2][NC];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int b = kby + r.bq8_offset + i;
            x.u(b, (iqs / 2) % 4, u[2 * i]);
            x.u(b, (iqs / 2) % 4 + 4, u[2 * i + 1]);
            x.scales(b, d8[i]);
        }
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int uc[4] = {u[0][c], u[1][c], u[2][c], u[3][c]};
            const float dc[2] = {d8[0][c], d8[1][c]};
            out[c] = q4_q8_dot_impl(r.v, uc, sc, sc + 2, r.dm, dc);
        }
    }
};
struct IlQ5K {
    using F = Q5KTraits;
    static constexpr bool PM = false;
    static constexpr bool HAS_PF = true;   // P1: as IlQ4K
    struct RP { const uint8_t *qs, *qh, *sc, *blk; int iqs; };
    __device__ static RP rowptrs(const F::Block* __restrict__ row, int iqs) {
        const auto* b = reinterpret_cast<const uint8_t*>(row);
        const int bq8_offset = 2 * ((iqs / 2) / 4), jm = (bq8_offset / 2) & 1;
        return {b + 48 + 16 * bq8_offset + 4 * ((iqs / 2) % 4), b + 16 + 4 * ((iqs / 2) % 4), b + 4 + 2 * jm, b, iqs};
    }
    using WR = F::W;
    __device__ static RP at(const RP& rp, int kbx) {
        constexpr int S = int(sizeof(F::Block));
        return {static_cast<const uint8_t*>(madw(rp.qs, kbx, S)), static_cast<const uint8_t*>(madw(rp.qh, kbx, S)),
                static_cast<const uint8_t*>(madw(rp.sc, kbx, S)), static_cast<const uint8_t*>(madw(rp.blk, kbx, S)), rp.iqs};
    }
    __device__ static WR loadr(const RP& rp, int dv) {   // F::load's bytes and aux arithmetic, block dv past rp's
        constexpr int S = int(sizeof(F::Block));
        const auto* ql = reinterpret_cast<const int*>(rp.qs + dv * S);
        const auto* qh = reinterpret_cast<const int*>(rp.qh + dv * S);
        const auto* sc = rp.sc + dv * S;
        WR r;
        r.bq8_offset = 2 * ((rp.iqs / 2) / 4);
        r.vl[0] = ldg_nc_s32(ql);
        r.vl[1] = ldg_nc_s32(ql + 4);
        r.vh[0] = ldg_nc_s32(qh) >> r.bq8_offset;
        r.vh[1] = ldg_nc_s32(qh + 4) >> r.bq8_offset;
        const uint32_t s0 = ldg_nc_u16(sc), s2 = ldg_nc_u16(sc + 4), s4 = ldg_nc_u16(sc + 8);
        const int dm = ldg_nc_s32(rp.blk + dv * S);
        const int j = r.bq8_offset / 2;
        const uint32_t hi = uint32_t(-int32_t(j >= 2));
        r.aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi));
        r.aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi));
#if defined(__HIPCC__) && defined(_WIN32)  // the Windows HIP clang refuses std::memcpy in device code
        { half2 h; __builtin_memcpy(&h, &dm, 4); r.dm = h; }
#else
        { half2 h; std::memcpy(&h, &dm, 4); r.dm = h; }
#endif
        return r;
    }
    __device__ static int xb(int iqs) { return 2 * ((iqs / 2) / 4); }
    __device__ static int xp(int iqs) { return (iqs / 2) % 4; }
    template <int NC, bool FAST, class X>
    __device__ static void applyr(const WR& r, const X& x, const int* qb, const float* db, int kby, int iqs, float (&out)[NC]) {
        if constexpr (!FAST) {
            apply<NC>(r, x, kby, iqs, out);
        } else {   // P2: q5_q8_dot_impl with (dot1 * sc), (dot2 * m) through i2f_small (|dot1 * sc| <= 31496 * 63 < 2^22)
            int u[4][NC];
            float d8[2][NC];
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                x.qat(qb + i * X::QB, u[2 * i]);
                x.qat(qb + i * X::QB + x.qp(4), u[2 * i + 1]);
                x.dat(db + i * X::DB, d8[i]);
            }
            const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
            const uint8_t* m = sc + 2;
            const float2 dm5f = __half22float2(r.dm);
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float sumf_d = 0.0f;
                float sumf_m = 0.0f;
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int vl0i = (r.vl[0] >> (4 * i)) & 0x0f0f0f0f;
                    const int vl1i = (r.vl[1] >> (4 * i)) & 0x0f0f0f0f;
                    const int vh0i = ((r.vh[0] >> i) << 4) & 0x10101010;
                    const int vh1i = ((r.vh[1] >> i) << 4) & 0x10101010;
                    const int v0i = vl0i | vh0i;
                    const int v1i = vl1i | vh1i;
                    const int dot1 = STRATA_DP4A(v0i, u[2 * i][c], STRATA_DP4A(v1i, u[2 * i + 1][c], 0));
                    const int dot2 = strata_bytesum2(u[2 * i][c], u[2 * i + 1][c]);
                    sumf_d += d8[i][c] * i2f_small(dot1 * sc[i] + kI2fMagic);
                    sumf_m += d8[i][c] * i2f_small(dot2 * m[i] + kI2fMagic);
                }
                out[c] = dm5f.x * sumf_d - dm5f.y * sumf_m;
            }
        }
    }
    template <int NC, class X>
    __device__ static void apply(const F::W& r, const X& x, int kby, int iqs, float (&out)[NC]) {
        int u[4][NC];
        float d8[2][NC];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int b = kby + r.bq8_offset + i;
            x.u(b, (iqs / 2) % 4, u[2 * i]);
            x.u(b, (iqs / 2) % 4 + 4, u[2 * i + 1]);
            x.scales(b, d8[i]);
        }
        const uint8_t* sc = reinterpret_cast<const uint8_t*>(r.aux);
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int uc[4] = {u[0][c], u[1][c], u[2][c], u[3][c]};
            const float dc[2] = {d8[0][c], d8[1][c]};
            out[c] = q5_q8_dot_impl(r.vl, r.vh, uc, sc, sc + 2, r.dm, dc);
        }
    }
};
// Q3_K (143-dense): the Q2_0 pack's dense projections are mostly Q3_K, which only had the exact layout's kernel. The
// dot is q3_q8_dot_impl, the multi-column kernel's own call, on the same four blocks' ints and scales.
struct IlQ3K {
    using F = Q3KTraits;
    static constexpr bool PM = false;
    static constexpr bool HAS_PF = false;   // the Q2_0 pack's type: keeps native_mmvq_il_kernel (F::W points into the block)
    template <int NC, class X>
    __device__ static void apply(const F::W& r, const X& x, int kby, int iqs, float (&out)[NC]) {
        int u[4][NC];
        float d8[4][NC];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int b = kby + r.bq8_offset + i;
            x.u(b, iqs % 8, u[i]);
            x.scales(b, d8[i]);
        }
        // q3_q8_dot_impl's arithmetic with the column-independent part done once: the four scales, and the four sets of
        // signed values (vil - vih, vih = 4 where the high bit is set, is vil | 0xFC in that byte: vil is 0..3, so nothing
        // saturates and it is __vsubss4's result)
        int vi[4], sc[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int isc = r.scale_offset + 2 * i;
            const int isc_low = isc % 8;
            const int sc_shift_low = 4 * (isc / 8);
            const int sc_low = (r.scales[isc_low] >> sc_shift_low) & 0xf;
            const int isc_high = isc % 4;
            const int sc_shift_high = 2 * (isc / 4);
            const int sc_high = ((r.scales[8 + isc_high] >> sc_shift_high) & 3) << 4;
            sc[i] = (sc_low | sc_high) - 32;
            vi[i] = ((r.vl >> (2 * i)) & 0x03030303) | (((r.vh >> i) & 0x01010101) * 252);
        }
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            float sumf = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) sumf += d8[i][c] * (STRATA_DP4A(vi[i], u[i][c], 0) * sc[i]);
            out[c] = r.d * sumf;
        }
    }
};
struct IlQ6K {
    using F = Q6KTraits;
    static constexpr bool PM = false;
    template <int NC, class X>
    __device__ static void apply(const F::W& r, const X& x, int kby, int iqs, float (&out)[NC]) {
        int u[2][NC];
        float d8[2][NC];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            x.u(kby + r.bq8_offset + 2 * i, iqs % 8, u[i]);
            x.scales(kby + r.bq8_offset + 2 * i, d8[i]);
        }
#if defined(__HIPCC__)
        const int vi0 = sub32_bytes((r.vl & 0x0f0f0f0f) | ((r.vh << 4) & 0x30303030));
        const int vi1 = sub32_bytes(((r.vl >> 4) & 0x0f0f0f0f) | (r.vh & 0x30303030));
#pragma unroll
        for (int c = 0; c < NC; ++c) {
#if defined(STRATA_Q4_LITE)
            const float p0 = d8[0][c] * float(__mul24(STRATA_DP4A(vi0, u[0][c], 0), r.sc0));
            const float sumf = __fmaf_rn(d8[1][c], float(__mul24(STRATA_DP4A(vi1, u[1][c], 0), r.sc1)), p0);
#else
            float sumf = d8[0][c] * float(__mul24(STRATA_DP4A(vi0, u[0][c], 0), r.sc0));
            sumf += d8[1][c] * float(__mul24(STRATA_DP4A(vi1, u[1][c], 0), r.sc1));
#endif
            out[c] = r.d * sumf;
        }
#else
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int uc[2] = {u[0][c], u[1][c]};
            const float dc[2] = {d8[0][c], d8[1][c]};
            out[c] = q6_q8_dot_sc(r.vl, r.vh, uc, r.sc0, r.sc1, r.d, dc);
        }
#endif
    }
    // P1: the two scale bytes loaded with the rest (F::W keeps a pointer into the block, which would put their loads
    // in the compute phase); q6_q8_dot_sc is q6_q8_dot_impl's expression
    static constexpr bool HAS_PF = true;
    // a row's four lane-adjusted byte pointers (ql, qh, scales, d): a block's loads are then one IMAD.WIDE each from kbx
    struct RP { const uint8_t *ql, *qh, *sc, *d; };
    __device__ static RP rowptrs(const F::Block* __restrict__ row, int iqs) {
        const auto* b = reinterpret_cast<const uint8_t*>(row);
        const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
        return {b + 4 * iqs, b + 128 + 4 * (8 * (iqs / 16) + iqs % 8), b + 192 + scale_offset, b + 208};   // load_int_b2's int iqs
    }
    struct WR { int vl, vh, sc0, sc1, d; };
    __device__ static RP at(const RP& rp, int kbx) {
        constexpr int S = int(sizeof(F::Block));
        return {static_cast<const uint8_t*>(madw(rp.ql, kbx, S)), static_cast<const uint8_t*>(madw(rp.qh, kbx, S)),
                static_cast<const uint8_t*>(madw(rp.sc, kbx, S)), static_cast<const uint8_t*>(madw(rp.d, kbx, S))};
    }
    __device__ static WR loadr(const RP& rp, int dv) {   // block dv past rp's: immediates off its four pointers
        constexpr int S = int(sizeof(F::Block));
        WR r;
        r.vl = ldg_nc_b2(rp.ql + dv * S, 0);
        r.vh = ldg_nc_b2(rp.qh + dv * S, 0);
        r.sc0 = ldg_nc_s8(rp.sc + dv * S);
        r.sc1 = ldg_nc_s8(rp.sc + dv * S + 4);
        r.d = ldg_nc_u16(rp.d + dv * S);
        return r;
    }
    __device__ static int xb(int iqs) { return 4 * (iqs / 16) + (iqs % 16) / 8; }
    __device__ static int xp(int iqs) { return iqs % 8; }
    template <int NC, bool FAST, class X>
    __device__ static void applyr(const WR& r, const X& x, const int* qb, const float* db, int kby, int iqs, float (&out)[NC]) {
        const int vh = r.vh >> (2 * ((iqs % 16) / 8));
        int u[2][NC];
        float d8[2][NC];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            x.qat(qb + 2 * i * X::QB, u[i]);
            x.dat(db + 2 * i * X::DB, d8[i]);
        }
        const float d = __half2float(__ushort_as_half((unsigned short) r.d));
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int uc[2] = {u[0][c], u[1][c]};
            const float dc[2] = {d8[0][c], d8[1][c]};
            out[c] = FAST ? q6_q8_dot_fast(r.vl, vh, uc, r.sc0, r.sc1, d, dc) : q6_q8_dot_sc(r.vl, vh, uc, r.sc0, r.sc1, d, dc);
        }
    }
};

// P1: native_mmvq_il_kernel with every weight load of a group (the 4 virtual warps x R rows) issued
// before any of the group's dots - the four `if (kbx < bpr)` sections of the kernel below each sit behind their own
// branch, so a warp had one 2-row x 1-block group in flight (ncu: 432 GB/s on the qkv Q6_K matrix).  The addresses are
// clamped to the row's last block (a tail re-reads it; its dot is skipped), and with DB the next group's loads are
// issued before this group's dots (two register sets, ping-pong, no copies).  The per-lane accumulation order is the
// kernel below's: acc[v] += block(4m + v) in ascending m, ((acc0 + acc1) + acc2) + acc3, warp_sum - the same bits.
// STRATA_MMVQ_IL_PF=1: hoisted group loads (4 blocks a SM); =3: + P2's exact integer forms (the traits' applyr<FAST>);
// =4: as 3 at 5 blocks a SM; =2 / =5: as 3 / 4 with the ring (DB 2: a section's registers reloaded with the next group's
// blocks right after its dots); unset / 0: the kernel below.
template <typename I, int NC, int R, int DB, int MINB, bool FAST>
__launch_bounds__(4 * WARP, MINB)
__global__ void native_mmvq_il_pf_kernel(const typename I::F::Block* __restrict__ w, const int* __restrict__ xq,
                                         const float* __restrict__ xd, float* __restrict__ y, int n_in, int n_out) {
    using F = typename I::F;
    using WR = typename I::WR;
    constexpr int SUB = WARP / F::T;   // weight blocks a chunk covers
    const int lane = int(threadIdx.x) & (WARP - 1);
    const auto x = q8_1_cols<NC, I::PM>(xq, xd, n_in / Q8K);
    using X = std::remove_const_t<decltype(x)>;
    const int bpr = n_in / F::DIV;
    const int kqs = F::kqs(lane);
    const int sub = lane / F::T;
    const int nm = (bpr + SUB - 1) / SUB;
    for (int grp = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5); grp * R < n_out; grp += int(gridDim.x) * 4) {
        const int row0 = grp * R;
        typename I::RP wr[R];
#pragma unroll
        for (int i = 0; i < R; ++i) wr[i] = I::rowptrs(w + std::size_t(min(row0 + i, n_out - 1)) * bpr, kqs);   // a partial last group recomputes its last row
        float acc[4][R][NC];
#pragma unroll
        for (int v = 0; v < 4; ++v)
#pragma unroll
            for (int i = 0; i < R; ++i)
#pragma unroll
                for (int c = 0; c < NC; ++c) acc[v][i][c] = 0.0f;
        // the groups whose four chunks are whole blocks for every lane run with no branch at all (ptxas sinks a load
        // whose only use sits behind a branch into it, which is what put the scale loads back into the dot sections);
        // the tail group clamps its loads and predicates its dots
        const int m_full = bpr / SUB;
        // a full group's 4 x R blocks: one pointer set per row at the group's first block, the other three at immediates
        // (v * SUB blocks on); a clamped (tail) group addresses each block on its own
        auto load_group = [&](int m0, bool clamp, WR (&wv)[4][R]) {
            if (!clamp) {
#pragma unroll
                for (int i = 0; i < R; ++i) {
                    const typename I::RP p0 = I::at(wr[i], SUB * m0 + sub);
#pragma unroll
                    for (int v = 0; v < 4; ++v) wv[v][i] = I::loadr(p0, v * SUB);
                }
            } else {
#pragma unroll
                for (int v = 0; v < 4; ++v) {
                    const int kbx = min(SUB * (m0 + v) + sub, bpr - 1);
#pragma unroll
                    for (int i = 0; i < R; ++i) wv[v][i] = I::loadr(I::at(wr[i], kbx), 0);
                }
            }
        };
        // the lane's activation ints and scales of the group's first chunk; a section's are an immediate on
        const int* xq0 = x.qbase(I::xb(kqs) + sub * F::KBY, I::xp(kqs));
        const float* xd0 = x.dbase(I::xb(kqs) + sub * F::KBY);
        auto dot_group = [&](int m0, bool pred, const WR (&wv)[4][R]) {
            const int* qg = static_cast<const int*>(madw(xq0, SUB * m0 * F::KBY, X::QB * 4));
            const float* dg = static_cast<const float*>(madw(xd0, SUB * m0 * F::KBY, X::DB * 4));
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const int kbx = SUB * (m0 + v) + sub;
                if (!pred || kbx < bpr) {
#pragma unroll
                    for (int i = 0; i < R; ++i) {
                        float o[NC];
                        I::template applyr<NC, FAST>(wv[v][i], x, qg + v * SUB * F::KBY * X::QB, dg + v * SUB * F::KBY * X::DB,
                                                     kbx * F::KBY, kqs, o);
#pragma unroll
                        for (int c = 0; c < NC; ++c) acc[v][i][c] += o[c];
                    }
                }
            }
        };
        int m0 = 0;
        if constexpr (DB == 0) {
            for (; m0 + 4 <= m_full; m0 += 4) {
                WR wv[4][R];
                load_group(m0, false, wv);
                dot_group(m0, false, wv);
            }
        } else if constexpr (DB == 2) {
            // a ring: after a section's dots its registers take the next group's blocks of that section, so the warp
            // always has about a group's worth of loads in flight at the register cost of one group (the loads sit
            // behind a uniform branch whose consumers are in the next iteration, so nothing can sink)
            WR wv[4][R];
            if (m0 + 4 <= m_full) load_group(0, false, wv);
            for (; m0 + 4 <= m_full; m0 += 4) {
                const bool more = m0 + 8 <= m_full;
                typename I::RP pn[R];
                if (more) {
#pragma unroll
                    for (int i = 0; i < R; ++i) pn[i] = I::at(wr[i], SUB * (m0 + 4) + sub);
                }
                const int* qg = static_cast<const int*>(madw(xq0, SUB * m0 * F::KBY, X::QB * 4));
                const float* dg = static_cast<const float*>(madw(xd0, SUB * m0 * F::KBY, X::DB * 4));
#pragma unroll
                for (int v = 0; v < 4; ++v) {
                    const int kbx = SUB * (m0 + v) + sub;
#pragma unroll
                    for (int i = 0; i < R; ++i) {
                        float o[NC];
                        I::template applyr<NC, FAST>(wv[v][i], x, qg + v * SUB * F::KBY * X::QB, dg + v * SUB * F::KBY * X::DB,
                                                     kbx * F::KBY, kqs, o);
#pragma unroll
                        for (int c = 0; c < NC; ++c) acc[v][i][c] += o[c];
                    }
                    if (more) {
#pragma unroll
                        for (int i = 0; i < R; ++i) wv[v][i] = I::loadr(pn[i], v * SUB);
                    }
                }
            }
        } else {   // two register sets: a group's loads issue before the previous group's dots; no branch inside the loop
            WR wa[4][R], wb[4][R];
            if (m0 + 4 <= m_full) load_group(0, false, wa);
            for (; m0 + 12 <= m_full; m0 += 8) {
                load_group(m0 + 4, false, wb);
                dot_group(m0, false, wa);
                load_group(m0 + 8, false, wa);
                dot_group(m0 + 4, false, wb);
            }
            if (m0 + 8 <= m_full) {
                load_group(m0 + 4, false, wb);
                dot_group(m0, false, wa);
                dot_group(m0 + 4, false, wb);
                m0 += 8;
            } else if (m0 + 4 <= m_full) {
                dot_group(m0, false, wa);
                m0 += 4;
            }
        }
        if (m0 < nm) {
            WR wv[4][R];
            load_group(m0, true, wv);
            dot_group(m0, true, wv);
        }
#pragma unroll
        for (int i = 0; i < R; ++i)
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float s = acc[0][i][c];
                s += acc[1][i][c];
                s += acc[2][i][c];
                s += acc[3][i][c];
                s = warp_sum(s);
                if (lane == 0 && row0 + i < n_out) y[std::size_t(c) * n_out + row0 + i] = s;
            }
    }
}

// NOUT < NC (BW-NEXT, STRATA_IL_PAD): the kernel of NC columns computes a column that is not wanted and stores only the first NOUT; each column's value is
// its own sum, so the stored ones are bitwise those of the NOUT-column kernel.  5 columns of IQ4_XS run as 6 (the 5-column instantiation is 15-40% slower).
template <typename I, int NC, int R, int NOUT = NC>
__launch_bounds__(4 * WARP)
__global__ void native_mmvq_il_kernel(const typename I::F::Block* __restrict__ w, const int* __restrict__ xq,
                                      const float* __restrict__ xd, float* __restrict__ y, int n_in, int n_out) {
    using F = typename I::F;
    constexpr int SUB = WARP / F::T;   // weight blocks a chunk covers
    const int lane = int(threadIdx.x) & (WARP - 1);
    const auto x = q8_1_cols<NC, I::PM>(xq, xd, n_in / Q8K);
    const int bpr = n_in / F::DIV;
    const int kqs = F::kqs(lane);
    const int nm = (bpr + SUB - 1) / SUB;
    // A grid-stride loop over the row groups, though the grid gives each warp one: without it ptxas gives several
    // instances fewer registers (the fork measured Q6_K's at 3 columns 10-50% slower).
    for (int grp = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5); grp * R < n_out; grp += int(gridDim.x) * 4) {
        const int row0 = grp * R;
        float acc[4][R][NC];
#pragma unroll
        for (int v = 0; v < 4; ++v)
#pragma unroll
            for (int i = 0; i < R; ++i)
#pragma unroll
                for (int c = 0; c < NC; ++c) acc[v][i][c] = 0.0f;
        for (int m0 = 0; m0 < nm; m0 += 4) {
#pragma unroll
            for (int v = 0; v < 4; ++v) {
                const int kbx = SUB * (m0 + v) + lane / F::T;
                if (kbx < bpr) {
#pragma unroll
                    for (int i = 0; i < R; ++i) {
                        const int row = min(row0 + i, n_out - 1);   // a partial last group recomputes its last row
                        const typename F::W wv = F::load(w + std::size_t(row) * bpr + kbx, kqs);
                        float o[NC];
                        I::template apply<NC>(wv, x, kbx * F::KBY, kqs, o);
#pragma unroll
                        for (int c = 0; c < NC; ++c) acc[v][i][c] += o[c];
                    }
                }
            }
        }
#pragma unroll
        for (int i = 0; i < R; ++i)
#pragma unroll
            for (int c = 0; c < NC; ++c) {
                float s = acc[0][i][c];
                s += acc[1][i][c];
                s += acc[2][i][c];
                s += acc[3][i][c];
                s = warp_sum(s);
                if (c < NOUT && lane == 0 && row0 + i < n_out) y[std::size_t(c) * n_out + row0 + i] = s;
            }
    }
}

int g_il_pf = -1;   // native_mmvq_il_pf (tests, benchmarks): the variant for every launch; -1: STRATA_MMVQ_IL_PF
int il_pf_env() {
    static const int env = [] { const char* v = std::getenv("STRATA_MMVQ_IL_PF"); return v ? std::atoi(v) : -1; }();
    return env;
}
int il_pf_table(int type, int ncols, int n_out);   // per-arch table below: pf << 4 | rows, 0 = today's kernel and table
bool il_pf_default_on(int type, int ncols);
int il_pf_86_q4(int type, int ncols, int n_out);   // the sm_86 Qwen4 cells below (STRATA_MMVQ_IL_86Q=1)
// the variant of one launch (g_il_pf, else STRATA_MMVQ_IL_PF: 0 today's kernel, 1 the measured table, 2-6 that variant
// for every type and shape; unset takes the card's default table where enabled), and with the table its rows a warp
int il_pf_for(int type, int ncols, int n_out, int* rows) {
    *rows = 0;
    if (g_il_pf >= 0) return g_il_pf;
    const int env = il_pf_env();
    if (const int t = il_pf_86_q4(type, ncols, n_out); t != 0) {   // 0 on every other card and shape: the rules below
        *rows = t & 15;
        return t >> 4;
    }
    if (env >= 0) {
        if (env != 1) return env;
    } else if (!il_pf_default_on(type, ncols)) {
        return 0;
    }
    const int t = il_pf_table(type, ncols, n_out);
    *rows = t & 15;
    return t >> 4;
}
// one (type, columns, rows) launch: today's kernel, or the variant il_pf_for names for a type that has them
template <typename I, int NC, int R, int NOUT = NC>
void launch_il_one(unsigned blocks, const typename I::F::Block* w, const int* xq, const float* xd, float* y, int n_in, int n_out,
                   cudaStream_t s, int pf) {
    if constexpr (I::HAS_PF && NOUT == NC) {
        switch (pf) {
        case 6: native_mmvq_il_pf_kernel<I, NC, R, 0, 4, false><<<blocks, 4 * WARP, 0, s>>>(w, xq, xd, y, n_in, n_out); return;
        case 2: native_mmvq_il_pf_kernel<I, NC, R, 2, 4, true><<<blocks, 4 * WARP, 0, s>>>(w, xq, xd, y, n_in, n_out); return;
        case 3: native_mmvq_il_pf_kernel<I, NC, R, 0, 4, true><<<blocks, 4 * WARP, 0, s>>>(w, xq, xd, y, n_in, n_out); return;
        case 4: native_mmvq_il_pf_kernel<I, NC, R, 0, 5, true><<<blocks, 4 * WARP, 0, s>>>(w, xq, xd, y, n_in, n_out); return;
        case 5: native_mmvq_il_pf_kernel<I, NC, R, 2, 5, true><<<blocks, 4 * WARP, 0, s>>>(w, xq, xd, y, n_in, n_out); return;
        default: break;
        }
    }
    native_mmvq_il_kernel<I, NC, R, NOUT><<<blocks, 4 * WARP, 0, s>>>(w, xq, xd, y, n_in, n_out);
}

// STRATA_IL_PAD (bit 0: IQ4_XS 5 columns as 6; default on, 0 off): bitwise, see native_mmvq_il_kernel
int il_pad() {
    static const int v = [] { const char* e = std::getenv("STRATA_IL_PAD"); return e != nullptr ? std::atoi(e) : 1; }();
    return v;
}

template <typename I, int R>
void launch_il(const void* weights, const void* x_il, float* y, int n_in, int n_out, int ncols, cudaStream_t s, int pf) {
    const auto* w = static_cast<const typename I::F::Block*>(weights);
    const unsigned blocks = unsigned(((n_out + R - 1) / R + 3) / 4);
    if (ncols == 1) {   // 143-dense: one column reads the plain q8_1 blocks (x_il is then the caller's x_q8_1)
        launch_il_one<I, 1, R>(blocks, w, static_cast<const int*>(x_il), nullptr, y, n_in, n_out, s, pf);
        return;
    }
    const Q81IlParts parts = q8_1_il_parts(x_il, n_in, ncols);
    const int* xq = I::PM ? parts.pm : parts.bm;
    const float* xd = parts.d;
    switch (ncols) {
#define STRATA_IL_CASE(N) case N: launch_il_one<I, N, R>(blocks, w, xq, xd, y, n_in, n_out, s, pf); break;
        STRATA_IL_CASE(2) STRATA_IL_CASE(3) STRATA_IL_CASE(4)
#undef STRATA_IL_CASE
        // 147-verify: 5..8 columns (the cp = 8 copy) at 1 or 2 rows a warp; launch_il_rows maps 4 rows to 2 there
#define STRATA_IL_CASE(N) case N: if constexpr (R <= 2) launch_il_one<I, N, R>(blocks, w, xq, xd, y, n_in, n_out, s, pf); break;
        STRATA_IL_CASE(6) STRATA_IL_CASE(7) STRATA_IL_CASE(8)
#undef STRATA_IL_CASE
    case 5:
        if constexpr (R <= 2) {
            if constexpr (std::is_same_v<I, IlIQ4XS>) {
                if ((il_pad() & 1) != 0) { launch_il_one<I, 6, R, 5>(blocks, w, xq, xd, y, n_in, n_out, s, 0); break; }
            }
            launch_il_one<I, 5, R>(blocks, w, xq, xd, y, n_in, n_out, s, pf);
        }
        break;
        default: throw std::invalid_argument("native_mmvq_il requires 1 <= ncols <= 8");
    }
}

template <typename I>
void launch_il_rows(int r, const void* weights, const void* x_il, float* y, int n_in, int n_out, int ncols, cudaStream_t s) {
    int pf_rows = 0;
    const int pf = il_pf_for(I::F::TYPE, ncols, n_out, &pf_rows);
    if (pf_rows != 0) r = pf_rows;   // the pf table measured its rows with its kernel
    if (ncols > 4 && r == 4) r = 2;   // 5..8 columns: 1 or 2 rows a warp
    switch (r) {
    case 1: launch_il<I, 1>(weights, x_il, y, n_in, n_out, ncols, s, pf); break;
    case 4: launch_il<I, 4>(weights, x_il, y, n_in, n_out, ncols, s, pf); break;
    default: launch_il<I, 2>(weights, x_il, y, n_in, n_out, ncols, s, pf); break;
    }
}

// The interleaved copy (native_mmvq.hpp) of columns already quantized into plain q8_1 blocks, whoever wrote them (the
// quantizer, a fused norm): the same bytes, one int of a block a thread.
__global__ void native_q8_1_interleave_kernel(const Q81Block* __restrict__ y, int* __restrict__ bm, int* __restrict__ pm,
                                              float* __restrict__ dl, int nb, int n_total, int cp) {
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i >= n_total) return;
    const int c = i / (nb * 8), r = i - c * nb * 8, b = r / 8, p = r % 8;
    const Q81Block& blk = y[std::size_t(c) * nb + b];
    const int q = reinterpret_cast<const int*>(blk.qs)[p];
    bm[(std::size_t(b) * 8 + p) * cp + c] = q;
    pm[(std::size_t(p) * nb + b) * cp + c] = q;
    if (p == 0) dl[std::size_t(b) * cp + c] = __low2float(blk.ds);
}

// native_quantize_q8_1_kernel and native_q8_1_interleave_kernel in one launch: the same q8_1 blocks, and the
// interleaved copy's ints and scales (an int is four codes, gathered from lanes 4p..4p+3 with two shuffles).
__global__ void native_quantize_q8_1_il_kernel(const float* __restrict__ x, Q81Block* __restrict__ y,
                                               int* __restrict__ bm, int* __restrict__ pm, float* __restrict__ dl,
                                               int n_in, int n_total, int cp) {
    const int i = int(blockIdx.x) * QUANT_THREADS + int(threadIdx.x);
    if (i >= n_total) return;   // n_total is a multiple of 32: only whole warps return
    const float xi = x[i];
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = q8_1_finite(amax / 127.0f);
    const int8_t q = q8_1_quant(xi, d, amax);
    y[i / Q8K].qs[i % Q8K] = q;
    const auto ds = q8_1_ds(d, sum);
    if (i % Q8K == 0) y[i / Q8K].ds = ds;
    const int lane = int(threadIdx.x) & 31;
    unsigned v = unsigned(uint8_t(q)) << (8 * (lane & 3));
    v |= __shfl_xor_sync(0xffffffffu, v, 1);
    v |= __shfl_xor_sync(0xffffffffu, v, 2);
    const int nb = n_in / Q8K, c = i / n_in, b = (i - c * n_in) / Q8K, pp = lane >> 2;
    if ((lane & 3) == 0) {
        bm[(std::size_t(b) * 8 + pp) * cp + c] = int(v);
        pm[(std::size_t(pp) * nb + b) * cp + c] = int(v);
    }
    if (lane == 0) dl[std::size_t(b) * cp + c] = __low2float(ds);
}

#endif  // !STRATA_HIP_GFX906

void validate_shape(int n_in, int ncols, int block_elems = Q8K, int max_cols = MAX_NCOLS) {
    if (n_in <= 0 || n_in % block_elems != 0) {
        throw std::invalid_argument("native MMVQ requires n_in > 0 and divisible by its block element count");
    }
    if (ncols < 1 || ncols > max_cols) throw std::invalid_argument("native MMVQ requires 1 <= ncols <= MAX_NCOLS");
}
void validate_pointer(const void* p) {
    if (!p || reinterpret_cast<std::uintptr_t>(p) % 4 != 0) {
        throw std::invalid_argument("native MMVQ requires non-null 4-byte aligned device pointers");
    }
}
void validate_stream(void* stream) {
    if (!stream) throw std::invalid_argument("native MMVQ requires an explicit non-null CUDA stream");
}
void launch_check() {
    const auto error = cudaGetLastError();
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string("native MMVQ launch: ") + cudaGetErrorString(error));
    }
}


#if defined(STRATA_HIP_GFX906)
// ---- AMD (wave64) layout: one wavefront per R rows, four wavefronts per block, the row's blocks strided over the
// 64 lanes exactly as the CUDA kernels stride them over a block (kbx = lane / T, stride 64 / T), and a 64-lane
// butterfly instead of the LDS partials and __syncthreads of the one-block-per-row layout: on gfx906 a block per
// 2 KB row spent most of its time being launched and joined.  The SAME kernel serves every column count 1..8, so a
// column's sums do not depend on how many columns (verify tokens) ride along.  STRATA_MMVQ_WAVE=0: the CUDA layout.
bool g_wave_off = std::getenv("STRATA_MMVQ_WAVE") && std::string(std::getenv("STRATA_MMVQ_WAVE")) == "0";
template<typename F, int NCOLS, int R>
__launch_bounds__(256)
__global__ void native_mmvq_wave_kernel(const typename F::Block* __restrict__ w, const Q81Block* __restrict__ x,
                                        float* __restrict__ y, int n_in, int n_out) {
    constexpr int BPIW = 64 / F::T;
    static_assert(64 % F::T == 0, "a block's threads must tile the wavefront");
    const int lane = int(threadIdx.x) & 63;
    const int row0 = (int(blockIdx.x) * 4 + (int(threadIdx.x) >> 6)) * R;
    if (row0 >= n_out) return;
    const int blocks_per_row = n_in / F::DIV;
    const int x_stride = n_in / Q8K;
    const int kqs = F::kqs(lane);
    float tmp[NCOLS][R] = {};
    for (int kbx = lane / F::T; kbx < blocks_per_row; kbx += BPIW) {
        const int kby = kbx * F::KBY;
#pragma unroll
        for (int i = 0; i < R; ++i) {
            if (row0 + i < n_out) {
                const typename F::W wv = F::load(w + std::size_t(row0 + i) * blocks_per_row + kbx, kqs);
#pragma unroll
                for (int j = 0; j < NCOLS; ++j) tmp[j][i] += F::apply(wv, x + std::size_t(j) * x_stride + kby, kqs);
            }
        }
    }
#pragma unroll
    for (int j = 0; j < NCOLS; ++j)
#pragma unroll
        for (int i = 0; i < R; ++i) {
            float v = tmp[j][i];
#pragma unroll
            for (int off = 32; off > 0; off >>= 1) v += __shfl_xor(v, off, 64);
            if (lane == 0 && row0 + i < n_out) y[std::size_t(j) * n_out + row0 + i] = v;
        }
}
template<typename F, int NCOLS>
void wave_launch_n(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, cudaStream_t s) {
    const auto* w = static_cast<const typename F::Block*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    // R rows a wavefront (S30 experiment, gfx906): the per-row arithmetic and its k order do not depend on R, so
    // every row's sum is bitwise the R=1 output (mmvq_multi_parity).  R > 1 cuts the wave count and lets a wave
    // keep several rows' weight loads in flight; the q8_1 activation words are then read once per row (L1 hits).
    // STRATA_MMVQ_WAVE_R=2 or 4 (default 1) applies where the row count pays (n_out >= 2560; the test
    // hook STRATA_MMVQ_WAVE_R_MINOUT=<n>, default 2560, lets mmvq_multi_parity exercise the wide shapes too).
    static const int g_wave_r = [] {
        const char* v = std::getenv("STRATA_MMVQ_WAVE_R");
#if defined(STRATA_Q4_LITE)
        const int r = v != nullptr ? std::atoi(v) : 2;
#else
        const int r = v != nullptr ? std::atoi(v) : 1;
#endif
        return (r == 2 || r == 4) ? r : 1;
    }();
    static const int g_wave_r_minout = [] {
        const char* v = std::getenv("STRATA_MMVQ_WAVE_R_MINOUT");
#if defined(STRATA_Q4_LITE)
        const int n = v != nullptr ? std::atoi(v) : 2048;
#else
        const int n = v != nullptr ? std::atoi(v) : 2560;
#endif
        return n > 0 ? n : 1;
    }();
    const int rows = (g_wave_r > 1 && n_out >= g_wave_r_minout) ? g_wave_r : 1;
    if (rows == 4) {
        const unsigned blocks = unsigned((std::size_t(n_out) + 4 * 4 - 1) / (4 * 4));
        native_mmvq_wave_kernel<F, NCOLS, 4><<<blocks, 256, 0, s>>>(w, x, y, n_in, n_out);
    } else if (rows == 2) {
        const unsigned blocks = unsigned((std::size_t(n_out) + 4 * 2 - 1) / (4 * 2));
        native_mmvq_wave_kernel<F, NCOLS, 2><<<blocks, 256, 0, s>>>(w, x, y, n_in, n_out);
    } else {
        const unsigned blocks = unsigned((std::size_t(n_out) + 4 - 1) / 4);
        native_mmvq_wave_kernel<F, NCOLS, 1><<<blocks, 256, 0, s>>>(w, x, y, n_in, n_out);
    }
}
template<typename F>
void wave_launch(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    const auto s = static_cast<cudaStream_t>(stream);
    switch (ncols) {
        case 1: wave_launch_n<F, 1>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 2: wave_launch_n<F, 2>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 3: wave_launch_n<F, 3>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 4: wave_launch_n<F, 4>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 5: wave_launch_n<F, 5>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 6: wave_launch_n<F, 6>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 7: wave_launch_n<F, 7>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 8: wave_launch_n<F, 8>(weights, x_q8_1, y, n_in, n_out, s); break;
#if STRATA_VERIFY_MAX_T > 8
        case 9: wave_launch_n<F, 9>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 10: wave_launch_n<F, 10>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 11: wave_launch_n<F, 11>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 12: wave_launch_n<F, 12>(weights, x_q8_1, y, n_in, n_out, s); break;
#if STRATA_VERIFY_MAX_T > 12
        case 13: wave_launch_n<F, 13>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 14: wave_launch_n<F, 14>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 15: wave_launch_n<F, 15>(weights, x_q8_1, y, n_in, n_out, s); break;
        case 16: wave_launch_n<F, 16>(weights, x_q8_1, y, n_in, n_out, s); break;
#endif
#endif
        default: throw std::invalid_argument("native MMVQ (wave) requires 1 <= ncols <= MAX_NCOLS");
    }
}
#define STRATA_WAVE_MMVQ(...) \
    if (!g_wave_off) { wave_launch<__VA_ARGS__>(weights, x_q8_1, y, n_in, n_out, ncols, stream); launch_check(); return; }
#else
#define STRATA_WAVE_MMVQ(...)
#endif

template<typename Weight, int Qi>
void small_mmvq(const void* weights, const void* x_q8_1, float* y,
                int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 32);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
#if defined(STRATA_Q4_LITE)
    // gfx906 (PR #11785): wave R=2 is slower than the legacy rows-1 layout for a single 2048-wide Q8_0 column
    // at n_out >= 2048 (2048->8192: 47.2 vs 26.7 us), so that exact case stays on the legacy path.
    bool wave_skip = false;
    if constexpr (std::is_same_v<Weight, Q80Block>) wave_skip = (ncols == 1 && n_in == 2048 && n_out >= 2048);
    if (!wave_skip) STRATA_WAVE_MMVQ(SmallTraits<Weight, Qi>)
#else
    STRATA_WAVE_MMVQ(SmallTraits<Weight, Qi>)
#endif
    if (ncols > 1) {
        launch_multi<SmallTraits<Weight, Qi>>(weights, x_q8_1, y, n_in, n_out, ncols, stream);
        launch_check();
        return;
    }
    const auto* w = static_cast<const Weight*>(weights);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    const dim3 threads(WARP, WARPS);
    if (n_in / 32 < 2 * WARPS * WARP / Qi) {
        const unsigned blocks = unsigned((std::size_t(n_out) + WARPS - 1) / WARPS);
        native_small_mmvq_kernel<Weight, Qi, true><<<grid_pad(blocks, WARP * WARPS), threads, 0, s>>>(
            w, x, y, n_in, n_out);
    } else {
        native_small_mmvq_kernel<Weight, Qi, false><<<grid_pad(unsigned(n_out), WARP * WARPS), threads, 0, s>>>(
            w, x, y, n_in, n_out);
    }
    launch_check();
}

template<typename Weight, int Qi>
void small_f32(const void* weights, const float* x, void* scratch_q8_1,
               float* y, int n_in, int n_out, int ncols, void* stream) {
    validate_shape(n_in, ncols, 32);
    if (n_out <= 0) throw std::invalid_argument("native MMVQ requires n_out > 0");
    validate_pointer(weights);
    validate_pointer(x);
    validate_pointer(scratch_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    native_quantize_q8_1(x, scratch_q8_1, n_in, ncols, stream);
    small_mmvq<Weight, Qi>(weights, scratch_q8_1, y, n_in, n_out, ncols, stream);
}

// STRATA_Q8_SM60=1 (opt-in, written for Pascal GP100): every Q8_0 dense matrix and the head get the packed planes
// below and run q8sm60::kernel on them (q8_sm60.cuh) instead of the exact kernels.
bool q8_sm60_on() {
#if defined(__HIPCC__)
    return false;   // a CUDA kernel for one NVIDIA chip: HIP builds never compile it
#else
    static const bool on = [] {
        const char* v = std::getenv("STRATA_Q8_SM60");
        const bool yes = v && v[0] == '1' && v[1] == '\0';
        if (yes) std::fprintf(stderr, "strata q8 sm60: Q8_0 decode GEMVs on the Pascal kernel (STRATA_Q8_SM60=1)\n");
        return yes;
    }();
    return on;
#endif
}
bool q8_inplace_on() {
    // HIP: the matrices STRATA_Q8_PACKED=1 would copy, packed in their own allocation and read by
    // native_q8_0_packed_kernel (bitwise the packed copy's outputs; see native_q8_0_inplace_eligible)
    static const bool on = [] {
        const char* v = std::getenv("STRATA_Q8_INPLACE");
        const bool yes = v && v[0] == '1' && v[1] == '\0';
        if (yes) std::fprintf(stderr, "strata q8 inplace: eligible dense Q8_0 matrices packed in-place (+0 MiB VRAM)\n");
        return yes;
    }();
    return on;
}
int q8_inplace_min_out() {
    static const int v = [] {
        const char* e = std::getenv("STRATA_Q8_INPLACE_MIN_OUT");
        const int n = e ? std::atoi(e) : 0;
        return n >= 1 ? n : 640;
    }();
    return v;
}
#if !defined(__HIPCC__)
#include "q8_sm60.cuh"
#endif

// ============================ STRATA_Q8_PACKED=1: the packed Q8_0 decode layout (opt-in) ============================
//
// A lossless load-time repack of a Q8_0 matrix: the SAME int8 values in a qs plane (row-major, n_in bytes per row)
// followed by the SAME fp16 scales in a d plane (row-major, n_in / 32 per row) - no requantization, same bytes.
// The GGUF's 34-byte blocks leave every int 2-byte aligned (load_int_b2 = two 16-bit loads); the planes give each
// thread one aligned 8-byte run, read with streaming (non-temporal) loads. Every thread owns exactly the bytes of
// the ncols = 1 / multi-column EXACT layout (block kbx = tid / 4 + 32 i, ints 2 (tid % 4) and +1), accumulates them
// in the same order with the same expression, and the cross-warp sum and XOR tree are the same: every output is
// BITWISE equal to native_small_mmvq_kernel / native_mmvq_multi_kernel<SmallTraits<Q80Block, 8>, NC, 4, 1>.
// Eligible: 1024 <= n_in <= 4096 and n_out >= 2048, run as 640 persistent workgroups (a grid-stride over rows, two
// partial buffers). Measured on gfx1151 (S26, 8 real UD-IQ4_XS layers per shape, paired, 1-5 columns): 2560 ->
// 6144/10240/12288 +10-12% per call (engine trace: -10.7% on those calls). 6144 -> 2560 (one workgroup per row)
// was +2-4% standalone but -3% in the engine, and rows < 2048 lose: neither is packed.
#if defined(__HIPCC__)
#define STRATA_Q8P_LOAD(p) __builtin_nontemporal_load(p)
#else
#define STRATA_Q8P_LOAD(p) __ldcs(p)
#endif
constexpr int Q8P_PERSIST_GRID = 640;
constexpr int Q8P_PERSIST_MAX_IN = 4096;

template<int NCOLS, bool TS = false>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q8_0_packed_kernel(const int8_t* __restrict__ qs, const half* __restrict__ dpl,
                                          const Q81Block* __restrict__ x, float* __restrict__ y,
                                          int n_in, int n_out, int row_step) {
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int nb = n_in / 32;
    const int kqs = 2 * (tid % 4);
    __shared__ float partial[2][WARPS - 1][NCOLS][WARP];
    int buf = 0;
    for (int row = int(blockIdx.x); row < n_out; row += row_step, buf ^= 1) {
        float tmp[NCOLS] = {};
        for (int kbx = tid / 4; kbx < nb; kbx += 2 * WARPS * WARP / 8) {
            const std::size_t block = std::size_t(row) * nb + kbx;
            const int* p = reinterpret_cast<const int*>(qs + block * 32) + kqs;
            const int v0 = STRATA_Q8P_LOAD(p);
            const int v1 = STRATA_Q8P_LOAD(p + 1);
            const float d0 = dpl[block];
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const Q81Block* xb = x + std::size_t(j) * nb + kbx;
                const int* u = reinterpret_cast<const int*>(xb->qs);
                int sumi = 0;
                sumi = STRATA_DP4A(v0, u[kqs], sumi);
                sumi = STRATA_DP4A(v1, u[kqs + 1], sumi);
                const float d1 = __low2float(xb->ds);
                tmp[j] += d0 * d1 * float(sumi);
            }
        }
        if (threadIdx.y > 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) partial[buf][threadIdx.y - 1][j][threadIdx.x] = tmp[j];
        }
        __syncthreads();
        if (TS && threadIdx.y == 0) {   // S26 STRATA_TSUM=1: one transposed butterfly, bitwise the same sums
            constexpr int P = s26ts::pow2_ceil(NCOLS);
            float v[P];
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
                for (int l = 0; l < WARPS - 1; ++l) tmp[j] += partial[buf][l][j][threadIdx.x];
                v[j] = tmp[j];
            }
#pragma unroll
            for (int j = NCOLS; j < P; ++j) v[j] = 0.0f;
            const float sum = s26ts::tsum<P>(v, int(threadIdx.x));
            const int j = s26ts::tsum_token<P>(int(threadIdx.x));
            if (int(threadIdx.x) == s26ts::tsum_lane<P>(j) && j < NCOLS) y[std::size_t(j) * n_out + row] = sum;
        } else if (threadIdx.y == 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
                for (int l = 0; l < WARPS - 1; ++l) tmp[j] += partial[buf][l][j][threadIdx.x];
                tmp[j] = warp_sum(tmp[j]);
                if (threadIdx.x == 0) y[std::size_t(j) * n_out + row] = tmp[j];
            }
        }
    }
}

struct Q8Packed { const int8_t* qs; const half* d; int n_in, n_out; };
std::unordered_map<const void*, Q8Packed>& q8_packed_registry() {
    static std::unordered_map<const void*, Q8Packed> registry;
    return registry;
}

template<int NCOLS>
void q8_packed_launch(const Q8Packed& w, const Q81Block* x, float* y, cudaStream_t s) {
    const bool persist = w.n_in <= Q8P_PERSIST_MAX_IN;
    const int grid = persist ? (std::min)(w.n_out, Q8P_PERSIST_GRID) : w.n_out;
    if (s26_tsum_on())
        native_q8_0_packed_kernel<NCOLS, true><<<unsigned(grid), dim3(WARP, WARPS), 0, s>>>(w.qs, w.d, x, y, w.n_in, w.n_out,
                                                                                          persist ? grid : w.n_out);
    else
        native_q8_0_packed_kernel<NCOLS><<<unsigned(grid), dim3(WARP, WARPS), 0, s>>>(w.qs, w.d, x, y, w.n_in, w.n_out,
                                                                                    persist ? grid : w.n_out);
}

bool q8_packed_shape(int n_in, int n_out) {   // the shapes native_q8_0_packed_kernel was measured on
    return n_in > 0 && n_in % 32 == 0 && n_in / 32 >= 2 * WARPS * WARP / 8 && n_in <= Q8P_PERSIST_MAX_IN &&
           n_out >= 2048;
}

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION)
[[maybe_unused]] static int q8_soa_sm120_mode();
[[maybe_unused]] static bool q8_soa_sm120_launch_single(
    const void* weights, const void* x_q8_1, float* y,
    int n_in, int n_out, int ncols, void* stream);
#endif

bool q8_packed_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    auto& registry = q8_packed_registry();
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL) && !defined(SYCL_LANGUAGE_VERSION)
    if (q8_soa_sm120_mode() > 0 && !registry.empty()) {
        if (q8_soa_sm120_launch_single(weights, x_q8_1, y, n_in, n_out, ncols, stream)) {
            return true;
        }
    }
#endif
#if !defined(__HIPCC__)
    if ((q8_sm60_on() || q8_inplace_on()) && !registry.empty()) {
        const auto found = registry.find(weights);
        if (found != registry.end() && found->second.n_in == n_in && found->second.n_out == n_out) {
            validate_pointer(x_q8_1);
            validate_pointer(y);
            validate_stream(stream);
            // (the kernel takes at most q8sm60::MAX_COLS columns; a 9..16-row window is run in passes, each column bitwise
            // the one-column result, as native_mmvq does for more than MAX_NCOLS)
            bool all = true;
            for (int j = 0; all && j < ncols; j += q8sm60::MAX_COLS) {
                const int nj = ncols - j < q8sm60::MAX_COLS ? ncols - j : q8sm60::MAX_COLS;
                all = q8sm60::launch(found->second.qs, found->second.d,
                                     static_cast<const Q81Block*>(x_q8_1) + std::size_t(j) * std::size_t(n_in / Q8K),
                                     y + std::size_t(j) * std::size_t(n_out), n_in, n_out, nj, static_cast<cudaStream_t>(stream));
            }
            if (all) {
                launch_check();
                return true;
            }
            if (static_cast<const void*>(found->second.qs) == weights) {
                std::fprintf(stderr, "strata q8 inplace: q8sm60 declined in-place tensor (%d x %d, ncols=%d)\n",
                             n_out, n_in, ncols);
                std::abort();
            }
            // a shape the Pascal kernel declines: the exact packed kernel only where it was measured, else the GGUF layout
            if (!q8_packed_shape(n_in, n_out)) return false;
        }
    }
#endif
    if (registry.empty()) return false;
    const auto found = registry.find(weights);
    if (found == registry.end()) return false;
    // STRATA_Q8_INPLACE=1 on HIP: the planes replaced the GGUF blocks, so the GGUF-layout kernels cannot read this matrix -
    // the packed kernel runs it whatever the column count (with the exact multi-column layout, the default, that is what a
    // packed copy runs too: the same bits)
    const bool in_place = static_cast<const void*>(found->second.qs) == weights;
    if (found->second.n_in != n_in || found->second.n_out != n_out) {
        if (!in_place) return false;
        std::fprintf(stderr, "strata q8 inplace: in-place tensor (%d x %d) read as %d x %d\n", found->second.n_out,
                     found->second.n_in, n_out, n_in);
        std::abort();
    }
    if (ncols > 1 && !g_multi_exact && !in_place) return false;   // packed = the EXACT layout only
    validate_shape(n_in, ncols, 32);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
    switch (ncols) {
        case 1: q8_packed_launch<1>(found->second, x, y, s); break;
        case 2: q8_packed_launch<2>(found->second, x, y, s); break;
        case 3: q8_packed_launch<3>(found->second, x, y, s); break;
        case 4: q8_packed_launch<4>(found->second, x, y, s); break;
        case 5: q8_packed_launch<5>(found->second, x, y, s); break;
        case 6: q8_packed_launch<6>(found->second, x, y, s); break;
        case 7: q8_packed_launch<7>(found->second, x, y, s); break;
        case 8: q8_packed_launch<8>(found->second, x, y, s); break;
#if STRATA_VERIFY_MAX_T > 8
        case 9: q8_packed_launch<9>(found->second, x, y, s); break;
        case 10: q8_packed_launch<10>(found->second, x, y, s); break;
        case 11: q8_packed_launch<11>(found->second, x, y, s); break;
        case 12: q8_packed_launch<12>(found->second, x, y, s); break;
#if STRATA_VERIFY_MAX_T > 12
        case 13: q8_packed_launch<13>(found->second, x, y, s); break;
        case 14: q8_packed_launch<14>(found->second, x, y, s); break;
        case 15: q8_packed_launch<15>(found->second, x, y, s); break;
        case 16: q8_packed_launch<16>(found->second, x, y, s); break;
#endif
#endif
        default: throw std::invalid_argument("native MMVQ requires 1 <= ncols <= MAX_NCOLS");
    }
    launch_check();
    return true;
}



// ============================ STRATA_Q6_PACKED=1: the packed Q6_K head layout (opt-in) ============================
//
// The output heads (the main head, 248320 rows, and the MTP draft head's row subset) are Q6_K matrices of 2560-wide
// rows: 10 blocks of 210 bytes each, so every int load is 2-byte aligned and a row is 2100 bytes. The packed copy
// holds the SAME bytes as four planes - ql (128 B per block), qh (64 B), scales (16 B), d (2 B) - so a thread's
// two words are aligned dword loads (non-temporal). Thread ownership (block tid / 32 + 4 i, word tid % 32), the
// q6_q8_dot_impl expression, the per-thread order and the reduction are those of native_q6_k_mmvq_kernel<false> /
// native_mmvq_multi_kernel<Q6KTraits, NC, 4, 1>: every output is bitwise equal. Persistent workgroups.
int g_q6p_grid_override = 0;   // the self-test's grid sweep (STRATA_Q6P_SELFTEST=2)
int q6p_grid() {
    if (g_q6p_grid_override > 0) return g_q6p_grid_override;
    static const int grid = [] {
        const char* v = std::getenv("STRATA_Q6P_GRID");
        const int g = v ? std::atoi(v) : 0;
        return g > 0 ? g : 640;
    }();
    return grid;
}

template<int NCOLS, bool TS = false>
__launch_bounds__(WARPS * WARP, 1)
__global__ void native_q6_k_packed_kernel(const int* __restrict__ ql, const int* __restrict__ qh,
                                          const int8_t* __restrict__ sc, const half* __restrict__ dpl,
                                          const Q81Block* __restrict__ x, float* __restrict__ y,
                                          int n_in, int n_out, int row_step) {
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int nb = n_in / 256;
    const int x_stride = n_in / Q8K;
    const int iqs = tid % 32;
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    const int qh_word = 8 * (iqs / 16) + iqs % 8;
    __shared__ float partial[2][WARPS - 1][NCOLS][WARP];
    int buf = 0;
    for (int row = int(blockIdx.x); row < n_out; row += row_step, buf ^= 1) {
        float tmp[NCOLS] = {};
        for (int kbx = tid / 32; kbx < nb; kbx += WARPS * WARP / 32) {
            const std::size_t block = std::size_t(row) * nb + kbx;
            const int vl = STRATA_Q8P_LOAD(ql + block * 32 + iqs);
            const int vh = STRATA_Q8P_LOAD(qh + block * 16 + qh_word) >> vh_shift;
            const int8_t* scales = sc + block * 16 + scale_offset;
            const float d = dpl[block];
            const int kby = kbx * 8;
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
                const Q81Block* xb = x + std::size_t(j) * x_stride + kby;
                int u[2];
                float d8[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    u[i] = reinterpret_cast<const int*>(xb[bq8_offset + 2 * i].qs)[iqs % 8];
                    d8[i] = __low2float(xb[bq8_offset + 2 * i].ds);
                }
                tmp[j] += q6_q8_dot_impl(vl, vh, u, scales, d, d8);
            }
        }
        if (threadIdx.y > 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) partial[buf][threadIdx.y - 1][j][threadIdx.x] = tmp[j];
        }
        __syncthreads();
        if (TS && threadIdx.y == 0) {   // S26 STRATA_TSUM=1: one transposed butterfly, bitwise the same sums
            constexpr int P = s26ts::pow2_ceil(NCOLS);
            float v[P];
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
                for (int l = 0; l < WARPS - 1; ++l) tmp[j] += partial[buf][l][j][threadIdx.x];
                v[j] = tmp[j];
            }
#pragma unroll
            for (int j = NCOLS; j < P; ++j) v[j] = 0.0f;
            const float sum = s26ts::tsum<P>(v, int(threadIdx.x));
            const int j = s26ts::tsum_token<P>(int(threadIdx.x));
            if (int(threadIdx.x) == s26ts::tsum_lane<P>(j) && j < NCOLS) y[std::size_t(j) * n_out + row] = sum;
        } else if (threadIdx.y == 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
                for (int l = 0; l < WARPS - 1; ++l) tmp[j] += partial[buf][l][j][threadIdx.x];
                tmp[j] = warp_sum(tmp[j]);
                if (threadIdx.x == 0) y[std::size_t(j) * n_out + row] = tmp[j];
            }
        }
    }
}

bool g_q6_bypass = false;   // the load-time self-test times the GGUF-layout kernels with the copy registered

// the packed planes of one Q6_K matrix (base != nullptr: owned by native_q6_k_pack, freed by native_q6_k_unpack;
// base == nullptr: caller-owned via native_q6_k_packed_register, only erased by native_q6_k_packed_unregister)
struct Q6Packed { void* base; const int* ql; const int* qh; const int8_t* sc; const half* d; int n_in, n_out; };
std::unordered_map<const void*, Q6Packed>& q6_packed_registry() {
    static std::unordered_map<const void*, Q6Packed> registry;
    return registry;
}

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
template<int J0, int NCOLS>
__device__ __forceinline__ void r97_q6p_apply4_lds(float* __restrict__ tmp, int vi0, int vi1, int sc0, int sc1, float d,
                                                   const Q81Block* __restrict__ sx, int local_kby, int bq8_offset, int iqs8) {
    auto one = [&](int j) {
        const Q81Block* xj = sx + j * 32 + local_kby;
        const int u[2] = {
            reinterpret_cast<const int*>(xj[bq8_offset].qs)[iqs8],
            reinterpret_cast<const int*>(xj[bq8_offset + 2].qs)[iqs8]
        };
        const float d8[2] = { __low2float(xj[bq8_offset].ds), __low2float(xj[bq8_offset + 2].ds) };
        const int vi[2] = { vi0, vi1 };
        const int scs[2] = { sc0, sc1 };
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) sumf += d8[i] * (STRATA_DP4A(vi[i], u[i], 0) * scs[i]);
        tmp[j] += d * sumf;
    };
    if constexpr (J0 + 0 < NCOLS) one(J0 + 0);
    if constexpr (J0 + 1 < NCOLS) one(J0 + 1);
    if constexpr (J0 + 2 < NCOLS) one(J0 + 2);
    if constexpr (J0 + 3 < NCOLS) one(J0 + 3);
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (J0 + 0 < NCOLS) asm volatile("" : "+v"(tmp[J0 + 0]));
    if constexpr (J0 + 1 < NCOLS) asm volatile("" : "+v"(tmp[J0 + 1]));
    if constexpr (J0 + 2 < NCOLS) asm volatile("" : "+v"(tmp[J0 + 2]));
    if constexpr (J0 + 3 < NCOLS) asm volatile("" : "+v"(tmp[J0 + 3]));
#endif
}

template<int NCOLS>
__launch_bounds__(WARPS * WARP, 2)
__global__ void native_q6_k_packed_r97_kernel(const int* __restrict__ ql, const int* __restrict__ qh,
                                              const int8_t* __restrict__ sc, const half* __restrict__ dpl,
                                              const Q81Block* __restrict__ x, float* __restrict__ y,
                                              int n_in, int n_out, int row_step) {
    constexpr int P = s26ts::pow2_ceil(NCOLS);
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int nb = n_in / 256;
    const int x_stride = n_in / Q8K;
    const int iqs = tid % 32;
    const int iqs8 = iqs % 8;
    const int my_kbx0 = tid / 32;
    const int local_kby = my_kbx0 * 8;
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    const int qh_word = 8 * (iqs / 16) + iqs8;
    __shared__ union {
        Q81Block sx[NCOLS * 32];
        float partial[WARPS - 1][NCOLS][WARP];
    } sm;
    for (int row0 = int(blockIdx.x) * 2; row0 < n_out; row0 += row_step * 2) {
        const int row1 = row0 + 1;
        const bool r1_ok = (row1 < n_out);
        float tmp0[P], tmp1[P];
#pragma unroll
        for (int j = 0; j < P; ++j) { tmp0[j] = 0.0f; tmp1[j] = 0.0f; }
#pragma unroll 1
        for (int kbase = 0; kbase < nb; kbase += 4) {
            const int x_base = kbase * 8;
            constexpr int TOTAL_B = NCOLS * 32;
            for (int b = tid; b < TOTAL_B; b += WARPS * WARP) {
                const int tok = b >> 5;
                const int lb = b & 31;
                const int gb = x_base + lb;
                if (gb < x_stride) sm.sx[b] = x[std::size_t(tok) * x_stride + gb];
            }
            __syncthreads();
            const int kbx = kbase + my_kbx0;
            if (kbx < nb) {
                {
                    const std::size_t block = std::size_t(row0) * nb + kbx;
                    const int vl = STRATA_Q8P_LOAD(ql + block * 32 + iqs);
                    const int vh = STRATA_Q8P_LOAD(qh + block * 16 + qh_word) >> vh_shift;
                    const int vi0 = __vsubss4((vl & 0x0f0f0f0f) | ((vh << 4) & 0x30303030), 0x20202020);
                    const int vi1 = __vsubss4(((vl >> 4) & 0x0f0f0f0f) | (((vh >> 4) << 4) & 0x30303030), 0x20202020);
                    const int8_t* scales = sc + block * 16 + scale_offset;
                    const int sc0 = scales[0], sc1 = scales[4];
                    const float d = dpl[block];
                    r97_q6p_apply4_lds<0,  NCOLS>(tmp0, vi0, vi1, sc0, sc1, d, sm.sx, local_kby, bq8_offset, iqs8);
                    r97_q6p_apply4_lds<4,  NCOLS>(tmp0, vi0, vi1, sc0, sc1, d, sm.sx, local_kby, bq8_offset, iqs8);
                    r97_q6p_apply4_lds<8,  NCOLS>(tmp0, vi0, vi1, sc0, sc1, d, sm.sx, local_kby, bq8_offset, iqs8);
                    r97_q6p_apply4_lds<12, NCOLS>(tmp0, vi0, vi1, sc0, sc1, d, sm.sx, local_kby, bq8_offset, iqs8);
                }
                if (r1_ok) {
                    const std::size_t block = std::size_t(row1) * nb + kbx;
                    const int vl = STRATA_Q8P_LOAD(ql + block * 32 + iqs);
                    const int vh = STRATA_Q8P_LOAD(qh + block * 16 + qh_word) >> vh_shift;
                    const int vi0 = __vsubss4((vl & 0x0f0f0f0f) | ((vh << 4) & 0x30303030), 0x20202020);
                    const int vi1 = __vsubss4(((vl >> 4) & 0x0f0f0f0f) | (((vh >> 4) << 4) & 0x30303030), 0x20202020);
                    const int8_t* scales = sc + block * 16 + scale_offset;
                    const int sc0 = scales[0], sc1 = scales[4];
                    const float d = dpl[block];
                    r97_q6p_apply4_lds<0,  NCOLS>(tmp1, vi0, vi1, sc0, sc1, d, sm.sx, local_kby, bq8_offset, iqs8);
                    r97_q6p_apply4_lds<4,  NCOLS>(tmp1, vi0, vi1, sc0, sc1, d, sm.sx, local_kby, bq8_offset, iqs8);
                    r97_q6p_apply4_lds<8,  NCOLS>(tmp1, vi0, vi1, sc0, sc1, d, sm.sx, local_kby, bq8_offset, iqs8);
                    r97_q6p_apply4_lds<12, NCOLS>(tmp1, vi0, vi1, sc0, sc1, d, sm.sx, local_kby, bq8_offset, iqs8);
                }
            }
            __syncthreads();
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
                const int j = s26ts::tsum_token<P>(int(threadIdx.x));
                if (int(threadIdx.x) == s26ts::tsum_lane<P>(j) && j < NCOLS) y[std::size_t(j) * n_out + row] = sum;
            }
            __syncthreads();
        };
        emit_row(tmp0, row0);
        if (r1_ok) emit_row(tmp1, row1);
    }
}

template<int J0, int NCOLS>
__device__ __forceinline__ void r97_q6p_apply4_dir(float* __restrict__ tmp, int vi0, int vi1, int sc0, int sc1, float d,
                                                   const Q81Block* __restrict__ x, int x_stride, int kby,
                                                   int bq8_offset, int iqs8) {
    auto one = [&](int j) {
        const Q81Block* xj = x + std::size_t(j) * x_stride + kby;
        const int u[2] = {
            reinterpret_cast<const int*>(xj[bq8_offset].qs)[iqs8],
            reinterpret_cast<const int*>(xj[bq8_offset + 2].qs)[iqs8]
        };
        const float d8[2] = { __low2float(xj[bq8_offset].ds), __low2float(xj[bq8_offset + 2].ds) };
        const int vi[2] = { vi0, vi1 };
        const int scs[2] = { sc0, sc1 };
        float sumf = 0.0f;
#pragma unroll
        for (int i = 0; i < 2; ++i) sumf += d8[i] * (STRATA_DP4A(vi[i], u[i], 0) * scs[i]);
        tmp[j] += d * sumf;
    };
    if constexpr (J0 + 0 < NCOLS) one(J0 + 0);
    if constexpr (J0 + 1 < NCOLS) one(J0 + 1);
    if constexpr (J0 + 2 < NCOLS) one(J0 + 2);
    if constexpr (J0 + 3 < NCOLS) one(J0 + 3);
#if defined(__HIP_DEVICE_COMPILE__)
    if constexpr (J0 + 0 < NCOLS) asm volatile("" : "+v"(tmp[J0 + 0]));
    if constexpr (J0 + 1 < NCOLS) asm volatile("" : "+v"(tmp[J0 + 1]));
    if constexpr (J0 + 2 < NCOLS) asm volatile("" : "+v"(tmp[J0 + 2]));
    if constexpr (J0 + 3 < NCOLS) asm volatile("" : "+v"(tmp[J0 + 3]));
#endif
}

template<int NCOLS>
__launch_bounds__(WARPS * WARP, 4)
__global__ void native_q6_k_packed_r97_direct_kernel(const int* __restrict__ ql, const int* __restrict__ qh,
                                                     const int8_t* __restrict__ sc, const half* __restrict__ dpl,
                                                     const Q81Block* __restrict__ x, float* __restrict__ y,
                                                     int n_in, int n_out, int row_step) {
    constexpr int P = s26ts::pow2_ceil(NCOLS);
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int nb = n_in / 256;
    const int x_stride = n_in / Q8K;
    const int iqs = tid % 32;
    const int iqs8 = iqs % 8;
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    const int qh_word = 8 * (iqs / 16) + iqs8;
    __shared__ float partial[WARPS - 1][NCOLS][WARP];
    for (int row = int(blockIdx.x); row < n_out; row += row_step) {
        float tmp[P];
#pragma unroll
        for (int j = 0; j < P; ++j) tmp[j] = 0.0f;
#pragma unroll 1
        for (int kbx = tid / 32; kbx < nb; kbx += WARPS * WARP / 32) {
            const std::size_t block = std::size_t(row) * nb + kbx;
            const int vl = STRATA_Q8P_LOAD(ql + block * 32 + iqs);
            const int vh = STRATA_Q8P_LOAD(qh + block * 16 + qh_word) >> vh_shift;
            const int vi0 = __vsubss4((vl & 0x0f0f0f0f) | ((vh << 4) & 0x30303030), 0x20202020);
            const int vi1 = __vsubss4(((vl >> 4) & 0x0f0f0f0f) | (((vh >> 4) << 4) & 0x30303030), 0x20202020);
            const int8_t* scales = sc + block * 16 + scale_offset;
            const int sc0 = scales[0], sc1 = scales[4];
            const float d = dpl[block];
            const int kby = kbx * 8;
            r97_q6p_apply4_dir<0,  NCOLS>(tmp, vi0, vi1, sc0, sc1, d, x, x_stride, kby, bq8_offset, iqs8);
            r97_q6p_apply4_dir<4,  NCOLS>(tmp, vi0, vi1, sc0, sc1, d, x, x_stride, kby, bq8_offset, iqs8);
            r97_q6p_apply4_dir<8,  NCOLS>(tmp, vi0, vi1, sc0, sc1, d, x, x_stride, kby, bq8_offset, iqs8);
            r97_q6p_apply4_dir<12, NCOLS>(tmp, vi0, vi1, sc0, sc1, d, x, x_stride, kby, bq8_offset, iqs8);
        }
        if (threadIdx.y > 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) partial[threadIdx.y - 1][j][threadIdx.x] = tmp[j];
        }
        __syncthreads();
        if (threadIdx.y == 0) {
#pragma unroll
            for (int j = 0; j < NCOLS; ++j) {
#pragma unroll
                for (int l = 0; l < WARPS - 1; ++l) tmp[j] += partial[l][j][threadIdx.x];
            }
            const float sum = s26ts::tsum<P>(tmp, int(threadIdx.x));
            const int j = s26ts::tsum_token<P>(int(threadIdx.x));
            if (int(threadIdx.x) == s26ts::tsum_lane<P>(j) && j < NCOLS) y[std::size_t(j) * n_out + row] = sum;
        }
        __syncthreads();
    }
}
__launch_bounds__(WARPS * WARP, 2)
__global__ void native_q6_k_packed_r97_t32_kernel(const int* __restrict__ ql, const int* __restrict__ qh,
                                                  const int8_t* __restrict__ sc, const half* __restrict__ dpl,
                                                  const Q81Block* __restrict__ x, float* __restrict__ y,
                                                  int n_in, int n_out, int ncols, int row_step) {
    const int tid = WARP * int(threadIdx.y) + int(threadIdx.x);
    const int nb = n_in / 256;
    const int x_stride = n_in / Q8K;
    const int iqs = tid % 32;
    const int iqs8 = iqs % 8;
    const int bq8_offset = 4 * (iqs / 16) + (iqs % 16) / 8;
    const int scale_offset = 8 * (iqs / 16) + (iqs % 16) / 4;
    const int vh_shift = 2 * ((iqs % 16) / 8);
    const int qh_word = 8 * (iqs / 16) + iqs8;
    const int hi_cols = ncols - 16;
    __shared__ float partial[WARPS - 1][16][WARP];
    for (int row = int(blockIdx.x); row < n_out; row += row_step) {
        float tmp0[16], tmp1[16];
#pragma unroll
        for (int j = 0; j < 16; ++j) { tmp0[j] = 0.0f; tmp1[j] = 0.0f; }
#pragma unroll 1
        for (int kbx = tid / 32; kbx < nb; kbx += WARPS * WARP / 32) {
            const std::size_t block = std::size_t(row) * nb + kbx;
            const int vl = STRATA_Q8P_LOAD(ql + block * 32 + iqs);
            const int vh = STRATA_Q8P_LOAD(qh + block * 16 + qh_word) >> vh_shift;
            const int vi0 = __vsubss4((vl & 0x0f0f0f0f) | ((vh << 4) & 0x30303030), 0x20202020);
            const int vi1 = __vsubss4(((vl >> 4) & 0x0f0f0f0f) | (((vh >> 4) << 4) & 0x30303030), 0x20202020);
            const int8_t* scales = sc + block * 16 + scale_offset;
            const int sc0 = scales[0], sc1 = scales[4];
            const float d = dpl[block];
            const int kby = kbx * 8;
            r97_q6p_apply4_dir<0,  16>(tmp0, vi0, vi1, sc0, sc1, d, x, x_stride, kby, bq8_offset, iqs8);
            r97_q6p_apply4_dir<4,  16>(tmp0, vi0, vi1, sc0, sc1, d, x, x_stride, kby, bq8_offset, iqs8);
            r97_q6p_apply4_dir<8,  16>(tmp0, vi0, vi1, sc0, sc1, d, x, x_stride, kby, bq8_offset, iqs8);
            r97_q6p_apply4_dir<12, 16>(tmp0, vi0, vi1, sc0, sc1, d, x, x_stride, kby, bq8_offset, iqs8);
            const Q81Block* x_hi = x + std::size_t(16) * x_stride;
            if (hi_cols == 16) {
                r97_q6p_apply4_dir<0,  16>(tmp1, vi0, vi1, sc0, sc1, d, x_hi, x_stride, kby, bq8_offset, iqs8);
                r97_q6p_apply4_dir<4,  16>(tmp1, vi0, vi1, sc0, sc1, d, x_hi, x_stride, kby, bq8_offset, iqs8);
                r97_q6p_apply4_dir<8,  16>(tmp1, vi0, vi1, sc0, sc1, d, x_hi, x_stride, kby, bq8_offset, iqs8);
                r97_q6p_apply4_dir<12, 16>(tmp1, vi0, vi1, sc0, sc1, d, x_hi, x_stride, kby, bq8_offset, iqs8);
            } else {
                for (int j = 0; j < hi_cols; ++j) {
                    const Q81Block* xj = x_hi + std::size_t(j) * x_stride + kby;
                    const int u0 = reinterpret_cast<const int*>(xj[bq8_offset].qs)[iqs8];
                    const int u1 = reinterpret_cast<const int*>(xj[bq8_offset + 2].qs)[iqs8];
                    const float d80 = __low2float(xj[bq8_offset].ds);
                    const float d81 = __low2float(xj[bq8_offset + 2].ds);
                    float sumf = 0.0f;
                    sumf += d80 * (STRATA_DP4A(vi0, u0, 0) * sc0);
                    sumf += d81 * (STRATA_DP4A(vi1, u1, 0) * sc1);
                    tmp1[j] += d * sumf;
                }
            }
        }
        auto emit16 = [&](float (&acc)[16], int j_off, int n_valid) {
            if (threadIdx.y > 0) {
#pragma unroll
                for (int j = 0; j < 16; ++j) partial[threadIdx.y - 1][j][threadIdx.x] = acc[j];
            }
            __syncthreads();
            if (threadIdx.y == 0) {
#pragma unroll
                for (int j = 0; j < 16; ++j) {
#pragma unroll
                    for (int l = 0; l < WARPS - 1; ++l) acc[j] += partial[l][j][threadIdx.x];
                }
                const float sum = s26ts::tsum<16>(acc, int(threadIdx.x));
                const int j = s26ts::tsum_token<16>(int(threadIdx.x));
                if (int(threadIdx.x) == s26ts::tsum_lane<16>(j) && j < n_valid)
                    y[std::size_t(j_off + j) * n_out + row] = sum;
            }
            __syncthreads();
        };
        emit16(tmp0, 0, 16);
        emit16(tmp1, 16, hi_cols);
    }
}
#endif

#if !defined(__HIPCC__)
__device__ __forceinline__ int ld_cs_s32(const void* p) {
    int r;
    asm("ld.global.cs.s32 %0, [%1];" : "=r"(r) : "l"(p));
    return r;
}
__device__ __forceinline__ int ld_cs_s8(const void* p) {
    int r;
    asm("ld.global.cs.s8 %0, [%1];" : "=r"(r) : "l"(p));
    return r;
}
__device__ __forceinline__ int ld_cs_u16(const void* p) {
    int r;
    asm("ld.global.cs.u16 %0, [%1];" : "=r"(r) : "l"(p));
    return r;
}
__device__ __forceinline__ uint2 ld_cs_u2(const void* p) {
    uint2 v;
    asm("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}
__device__ __forceinline__ uint4 ld_cs_u4(const void* p) {
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

// 1-warp-per-row packed Q6_K interleaved kernel (H2 2-block hoist + ld.global.cs streaming weight loads):
// 0 __syncthreads, 0 shared memory, 100% coalesced 128B ql / 64B qh loads, vectorized x_il (NC=2..8) or plain x_q8_1 (NC=1).
// Same 4-lane virtual-warp accumulation tree ((acc[0]+acc[1])+acc[2])+acc[3] + warp_sum -> bitwise identical to IlQ6K and
// native_q6_k_mmvq_kernel. Measured 224-231.5 GB/s across T=1..6 on GB10 (sm_121).
template<int NC>
__launch_bounds__(4 * WARP, 4)
__global__ void native_q6_k_packed_w1_il_kernel(const int* __restrict__ ql, const int* __restrict__ qh,
                                                const int8_t* __restrict__ sc, const half* __restrict__ dpl,
                                                const int* __restrict__ xq, const float* __restrict__ xd,
                                                float* __restrict__ y, int n_in, int n_out) {
    const int lane = int(threadIdx.x) & (WARP - 1);
    const int row = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5);
    if (row >= n_out) return;
    const auto x = q8_1_cols<NC, false>(xq, xd, n_in / Q8K);
    const int bpr = n_in / 256;
    const std::size_t blk0 = std::size_t(row) * std::size_t(bpr);
    const int scale_offset = 8 * (lane / 16) + (lane % 16) / 4;
    const int qh_word = 8 * (lane / 16) + lane % 8;
    const int vh_shift = 2 * ((lane % 16) / 8);
    const int xb = 4 * (lane / 16) + (lane % 16) / 8;
    const int xp = lane % 8;
    float acc[4][NC];
#pragma unroll
    for (int v = 0; v < 4; ++v)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[v][c] = 0.0f;
    for (int k0 = 0; k0 < bpr; k0 += 4) {
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            int vl[2], vh[2], sc0[2], sc1[2], du[2];
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int kbx = min(k0 + pair * 2 + q, bpr - 1);
                const std::size_t blk = blk0 + std::size_t(kbx);
                vl[q] = ld_cs_s32(ql + blk * 32 + lane);
                vh[q] = ld_cs_s32(qh + blk * 16 + qh_word) >> vh_shift;
                sc0[q] = ld_cs_s8(sc + blk * 16 + scale_offset);
                sc1[q] = ld_cs_s8(sc + blk * 16 + scale_offset + 4);
                du[q] = ld_cs_u16(dpl + blk);
            }
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int v = pair * 2 + q;
                const int kbx = k0 + v;
                if (kbx < bpr) {
                    const float d = __half2float(__ushort_as_half((unsigned short) du[q]));
                    const int b0 = kbx * 8 + xb;
                    int u0[NC], u1[NC];
                    float d0[NC], d1[NC];
                    x.qat(x.qbase(b0, xp), u0);
                    x.qat(x.qbase(b0 + 2, xp), u1);
                    x.dat(x.dbase(b0), d0);
                    x.dat(x.dbase(b0 + 2), d1);
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        const int uc[2] = {u0[c], u1[c]};
                        const float dc[2] = {d0[c], d1[c]};
                        acc[v][c] += q6_q8_dot_fast(vl[q], vh[q], uc, sc0[q], sc1[q], d, dc);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float s = ((acc[0][c] + acc[1][c]) + acc[2][c]) + acc[3][c];
        s = warp_sum(s);
        if (lane == 0) y[std::size_t(c) * std::size_t(n_out) + row] = s;
    }
}

bool q6_packed_w1_on() {
    static int per_dev[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!per_dev[dev]) {
        int maj = 0, mnr = 0;
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev);
        per_dev[dev] = strata::is_sm121(maj, mnr) ? 2 : 1;
    }
    return per_dev[dev] == 2;
}

template<int NC>
void q6_packed_w1_launch(const Q6Packed& w, const int* xq, const float* xd, float* y, cudaStream_t s) {
    const unsigned grid = unsigned((w.n_out + 3) / 4);
    native_q6_k_packed_w1_il_kernel<NC><<<grid, 4 * WARP, 0, s>>>(w.ql, w.qh, w.sc, w.d, xq, xd, y, w.n_in, w.n_out);
}

bool q6_packed_mmvq_il(const void* weights, const void* x_q8_1, const void* x_il, float* y,
                       int n_in, int n_out, int ncols, void* stream) {
    auto& registry = q6_packed_registry();
    if (registry.empty() || g_q6_bypass || ncols < 1 || ncols > 8 || (ncols > 1 && !g_multi_exact)) return false;
    const auto found = registry.find(weights);
    if (found == registry.end() || found->second.n_in != n_in || found->second.n_out != n_out) return false;
    validate_shape(n_in, ncols, 256);
    validate_pointer(y);
    validate_stream(stream);
    const auto s = static_cast<cudaStream_t>(stream);
    if (ncols == 1) {
        validate_pointer(x_q8_1);
        q6_packed_w1_launch<1>(found->second, static_cast<const int*>(x_q8_1), nullptr, y, s);
        launch_check();
        return true;
    }
    validate_pointer(x_il);
    const Q81IlParts parts = q8_1_il_parts(x_il, n_in, ncols);
    switch (ncols) {
        case 2: q6_packed_w1_launch<2>(found->second, parts.bm, parts.d, y, s); break;
        case 3: q6_packed_w1_launch<3>(found->second, parts.bm, parts.d, y, s); break;
        case 4: q6_packed_w1_launch<4>(found->second, parts.bm, parts.d, y, s); break;
        case 5: q6_packed_w1_launch<5>(found->second, parts.bm, parts.d, y, s); break;
        case 6: q6_packed_w1_launch<6>(found->second, parts.bm, parts.d, y, s); break;
        case 7: q6_packed_w1_launch<7>(found->second, parts.bm, parts.d, y, s); break;
        case 8: q6_packed_w1_launch<8>(found->second, parts.bm, parts.d, y, s); break;
        default: return false;
    }
    launch_check();
    return true;
}

// ============================ STRATA_Q45_PACKED=1: planar Q4_K / Q5_K decode layout ============================
// Planar per-block layout (exact same byte count as GGUF: 144 B/block Q4_K, 176 B/block Q5_K, each plane 256-byte
// aligned):
//   qs_u2: [nb_total][16] uint2, indexed by l16 = lane & 15 -> 16 consecutive lanes read 128 contiguous bytes via
//          ld.global.cs.v2.u32 (100% coalesced).
//   qh   : [nb_total][8] uint32_t (Q5_K only; nullptr for Q4_K).
//   sc   : [nb_total][3] uint32_t (12-byte scales).
//   dm   : [nb_total] uint32_t (half2 dm).
// 1-warp-per-row kernel with 4 virtual warps (acc[4][NC], ((acc[0]+acc[1])+acc[2])+acc[3] + warp_sum) and H2 2-block
// hoist -> bitwise identical to native_q4_k_mmvq_kernel / native_q5_k_mmvq_kernel / native_mmvq_multi_kernel / IlQ4K / IlQ5K.
struct Q45Packed {
    int type;
    const uint2* qs;
    const uint32_t* qh;
    const uint32_t* sc;
    const uint32_t* dm;
    int n_in, n_out;
};
std::unordered_map<const void*, Q45Packed>& q45_packed_registry() {
    static std::unordered_map<const void*, Q45Packed> registry;
    return registry;
}

template<bool IS_Q5, int NC, bool PLAIN_X>
__launch_bounds__(4 * WARP, 4)
__global__ void native_q45_k_packed_w1_il_kernel(const uint2* __restrict__ qs, const uint32_t* __restrict__ qh,
                                                 const uint32_t* __restrict__ sc, const uint32_t* __restrict__ dm,
                                                 const void* __restrict__ xq_or_plain, const float* __restrict__ xd,
                                                 float* __restrict__ y, int n_in, int n_out) {
    const int lane = int(threadIdx.x) & (WARP - 1);
    const int row = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5);
    if (row >= n_out) return;
    const int bpr = n_in / 256;
    const int x_stride = n_in / Q8K;
    const std::size_t blk0 = std::size_t(row) * std::size_t(bpr);
    const int l16 = lane & 15;
    const int half_w = lane >> 4;        // 0 or 1
    const int bq8_off = 2 * (l16 >> 2);  // 0, 2, 4, 6
    const int qp = l16 & 3;              // 0..3
    const int j = bq8_off >> 1;          // 0..3
    const uint32_t hi_mask = uint32_t(-int32_t(j >= 2));

    float acc[4][NC];
#pragma unroll
    for (int v = 0; v < 4; ++v)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[v][c] = 0.0f;

    const auto x_il_acc = q8_1_cols<NC, false>(PLAIN_X ? nullptr : static_cast<const int*>(xq_or_plain), xd, x_stride);
    const auto* x_plain = static_cast<const Q81Block*>(xq_or_plain);

    for (int k0 = 0; k0 < bpr; k0 += 8) {
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            uint2 vl[2];
            int vh0[2], vh1[2];
            uint32_t w0[2], w1[2], w2[2], dmi[2];
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int v = pair * 2 + q;
                const int kbx = min(k0 + 2 * v + half_w, bpr - 1);
                const std::size_t blk = blk0 + std::size_t(kbx);
                vl[q] = ld_cs_u2(qs + blk * 16 + l16);
                if constexpr (IS_Q5) {
                    vh0[q] = int(ld_cs_s32(qh + blk * 8 + qp)) >> bq8_off;
                    vh1[q] = int(ld_cs_s32(qh + blk * 8 + qp + 4)) >> bq8_off;
                }
                w0[q] = uint32_t(ld_cs_s32(sc + blk * 3 + 0));
                w1[q] = uint32_t(ld_cs_s32(sc + blk * 3 + 1));
                w2[q] = uint32_t(ld_cs_s32(sc + blk * 3 + 2));
                dmi[q] = uint32_t(ld_cs_s32(dm + blk));
            }
#pragma unroll
            for (int q = 0; q < 2; ++q) {
                const int v = pair * 2 + q;
                const int kbx = k0 + 2 * v + half_w;
                if (kbx < bpr) {
                    const uint32_t s0 = (j & 1) ? (w0[q] >> 16) : (w0[q] & 0xFFFFu);
                    const uint32_t s2 = (j & 1) ? (w1[q] >> 16) : (w1[q] & 0xFFFFu);
                    const uint32_t s4 = (j & 1) ? (w2[q] >> 16) : (w2[q] & 0xFFFFu);
                    uint16_t aux[2];
                    aux[0] = uint16_t(((s0 & 0x3f3f) & ~hi_mask) | ((((s4 >> 0) & 0x0f0f) | ((s0 & 0xc0c0) >> 2)) & hi_mask));
                    aux[1] = uint16_t(((s2 & 0x3f3f) & ~hi_mask) | ((((s4 >> 4) & 0x0f0f) | ((s2 & 0xc0c0) >> 2)) & hi_mask));
                    const uint8_t* scb = reinterpret_cast<const uint8_t*>(aux);
                    half2 hdm;
                    std::memcpy(&hdm, &dmi[q], 4);
                    const int v_arr[2] = {int(vl[q].x), int(vl[q].y)};
                    const int vh_arr[2] = {IS_Q5 ? vh0[q] : 0, IS_Q5 ? vh1[q] : 0};
                    const int kby = kbx * 8 + bq8_off;
                    if constexpr (PLAIN_X) {
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            int uc[4];
                            float dc[2];
#pragma unroll
                            for (int i = 0; i < 2; ++i) {
                                const Q81Block* xb = x_plain + std::size_t(c) * std::size_t(x_stride) + kby + i;
                                dc[i] = __low2float(__ldg(&xb->ds));
                                const int* q8 = reinterpret_cast<const int*>(xb->qs) + qp;
                                uc[2 * i + 0] = __ldg(q8 + 0);
                                uc[2 * i + 1] = __ldg(q8 + 4);
                            }
                            if constexpr (IS_Q5) acc[v][c] += q5_q8_dot_impl(v_arr, vh_arr, uc, scb, scb + 2, hdm, dc);
                            else acc[v][c] += q4_q8_dot_impl(v_arr, uc, scb, scb + 2, hdm, dc);
                        }
                    } else {
                        int u0[2][NC], u1[2][NC];
                        float d8[2][NC];
#pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            x_il_acc.qat(x_il_acc.qbase(kby + i, qp), u0[i]);
                            x_il_acc.qat(x_il_acc.qbase(kby + i, qp + 4), u1[i]);
                            x_il_acc.dat(x_il_acc.dbase(kby + i), d8[i]);
                        }
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            const int uc[4] = {u0[0][c], u1[0][c], u0[1][c], u1[1][c]};
                            const float dc[2] = {d8[0][c], d8[1][c]};
                            if constexpr (IS_Q5) acc[v][c] += q5_q8_dot_impl(v_arr, vh_arr, uc, scb, scb + 2, hdm, dc);
                            else acc[v][c] += q4_q8_dot_impl(v_arr, uc, scb, scb + 2, hdm, dc);
                        }
                    }
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float s = ((acc[0][c] + acc[1][c]) + acc[2][c]) + acc[3][c];
        s = warp_sum(s);
        if (lane == 0) y[std::size_t(c) * std::size_t(n_out) + row] = s;
    }
}

template<bool IS_Q5, int NC, bool PLAIN_X>
void q45_packed_w1_launch(const Q45Packed& w, const void* xq, const float* xd, float* y, cudaStream_t s) {
    const unsigned grid = unsigned((w.n_out + 3) / 4);
    native_q45_k_packed_w1_il_kernel<IS_Q5, NC, PLAIN_X><<<grid, 4 * WARP, 0, s>>>(
        w.qs, w.qh, w.sc, w.dm, xq, xd, y, w.n_in, w.n_out);
}

template<bool IS_Q5>
bool q45_packed_mmvq_dispatch(const void* weights, const void* x_q8_1, const void* x_il, float* y,
                              int n_in, int n_out, int ncols, void* stream) {
    auto& registry = q45_packed_registry();
    if (registry.empty() || ncols < 1 || ncols > 8 || (ncols > 1 && !g_multi_exact)) return false;
    const auto found = registry.find(weights);
    const int want_type = IS_Q5 ? 13 : 12;
    if (found == registry.end() || found->second.type != want_type ||
        found->second.n_in != n_in || found->second.n_out != n_out) return false;
    validate_shape(n_in, ncols, 256);
    validate_pointer(y);
    validate_stream(stream);
    const auto s = static_cast<cudaStream_t>(stream);
    if (ncols == 1 || x_il == nullptr) {
        validate_pointer(x_q8_1);
        switch (ncols) {
            case 1: q45_packed_w1_launch<IS_Q5, 1, true>(found->second, x_q8_1, nullptr, y, s); break;
            case 2: q45_packed_w1_launch<IS_Q5, 2, true>(found->second, x_q8_1, nullptr, y, s); break;
            case 3: q45_packed_w1_launch<IS_Q5, 3, true>(found->second, x_q8_1, nullptr, y, s); break;
            case 4: q45_packed_w1_launch<IS_Q5, 4, true>(found->second, x_q8_1, nullptr, y, s); break;
            case 5: q45_packed_w1_launch<IS_Q5, 5, true>(found->second, x_q8_1, nullptr, y, s); break;
            case 6: q45_packed_w1_launch<IS_Q5, 6, true>(found->second, x_q8_1, nullptr, y, s); break;
            case 7: q45_packed_w1_launch<IS_Q5, 7, true>(found->second, x_q8_1, nullptr, y, s); break;
            case 8: q45_packed_w1_launch<IS_Q5, 8, true>(found->second, x_q8_1, nullptr, y, s); break;
            default: return false;
        }
        launch_check();
        return true;
    }
    const Q81IlParts parts = q8_1_il_parts(x_il, n_in, ncols);
    switch (ncols) {
        case 2: q45_packed_w1_launch<IS_Q5, 2, false>(found->second, parts.bm, parts.d, y, s); break;
        case 3: q45_packed_w1_launch<IS_Q5, 3, false>(found->second, parts.bm, parts.d, y, s); break;
        case 4: q45_packed_w1_launch<IS_Q5, 4, false>(found->second, parts.bm, parts.d, y, s); break;
        case 5: q45_packed_w1_launch<IS_Q5, 5, false>(found->second, parts.bm, parts.d, y, s); break;
        case 6: q45_packed_w1_launch<IS_Q5, 6, false>(found->second, parts.bm, parts.d, y, s); break;
        case 7: q45_packed_w1_launch<IS_Q5, 7, false>(found->second, parts.bm, parts.d, y, s); break;
        case 8: q45_packed_w1_launch<IS_Q5, 8, false>(found->second, parts.bm, parts.d, y, s); break;
        default: return false;
    }
    launch_check();
    return true;
}

// Planar IQ4_XS: qs_u4 [nb][8] (128 B/block, 256-B aligned -> 32 lanes read 512 contiguous bytes via ld.global.cs.v4.u32),
// meta_u2 [nb] ({half d, uint16_t scales_h, uint8_t scales_l[4]} = 8 B/block via ld.global.cs.v2.u32).
// Exact 4 virtual warps (step 16 blocks) + warp_sum -> bitwise identical to native_iq4_xs_mmvq_kernel / IQ4XSTraits / IlIQ4XS.
template<int NC, bool PLAIN_X>
__launch_bounds__(4 * WARP, 4)
__global__ void native_iq4_xs_packed_w1_il_kernel(const uint4* __restrict__ qs, const uint2* __restrict__ meta,
                                                  const void* __restrict__ xq_or_plain, const float* __restrict__ xd,
                                                  float* __restrict__ y, int n_in, int n_out) {
    const int lane = int(threadIdx.x) & (WARP - 1);
    const int row = int(blockIdx.x) * 4 + (int(threadIdx.x) >> 5);
    if (row >= n_out) return;
    const int bpr = n_in / 256;
    const int x_stride = n_in / Q8K;
    const std::size_t blk0 = std::size_t(row) * std::size_t(bpr);
    const int sb = lane & 7;      // 0..7 (32-elem subblock)
    const int grp = lane >> 3;    // 0..3 (block within 4-block group)

    float acc[4][NC];
#pragma unroll
    for (int v = 0; v < 4; ++v)
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[v][c] = 0.0f;

    const auto x_il_acc = q8_1_cols<NC, true>(PLAIN_X ? nullptr : static_cast<const int*>(xq_or_plain), xd, x_stride);
    const auto* x_plain = static_cast<const Q81Block*>(xq_or_plain);

    for (int k0 = 0; k0 < bpr; k0 += 16) {
#pragma unroll
        for (int v = 0; v < 4; ++v) {
            const int kbx = k0 + 4 * v + grp;
            if (kbx < bpr) {
                const std::size_t blk = blk0 + std::size_t(kbx);
                const uint4 qv = ld_cs_u4(qs + blk * 8 + sb);
                const uint2 mv = ld_cs_u2(meta + blk);
                half dh;
                const uint16_t dh_u = uint16_t(mv.x & 0xffffu);
                std::memcpy(&dh, &dh_u, 2);
                const float dw = __half2float(dh);
                const uint32_t sh = mv.x >> 16;
                const int ls = int((mv.y >> (4 * sb)) & 0x0fu) | int(((sh >> (2 * sb)) & 0x03u) << 4);
                const int scale_i = ls - 32;
                const int2 v_arr[4] = {
                    iq4_table_lookup(int(qv.x)),
                    iq4_table_lookup(int(qv.y)),
                    iq4_table_lookup(int(qv.z)),
                    iq4_table_lookup(int(qv.w)),
                };
                const int kby = kbx * 8 + sb;
                if constexpr (PLAIN_X) {
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        const Q81Block* xb = x_plain + std::size_t(c) * std::size_t(x_stride) + kby;
                        const int* q8 = reinterpret_cast<const int*>(xb->qs);
                        int sumi = 0;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            sumi = STRATA_DP4A(v_arr[j].x, __ldg(q8 + j), sumi);
                            sumi = STRATA_DP4A(v_arr[j].y, __ldg(q8 + j + 4), sumi);
                        }
                        sumi *= scale_i;
                        acc[v][c] += (dw * __low2float(__ldg(&xb->ds))) * sumi;
                    }
                } else {
                    int sumi[NC];
#pragma unroll
                    for (int c = 0; c < NC; ++c) sumi[c] = 0;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int u0[NC], u1[NC];
                        x_il_acc.u(kby, j, u0);
                        x_il_acc.u(kby, j + 4, u1);
#pragma unroll
                        for (int c = 0; c < NC; ++c) {
                            sumi[c] = STRATA_DP4A(v_arr[j].x, u0[c], sumi[c]);
                            sumi[c] = STRATA_DP4A(v_arr[j].y, u1[c], sumi[c]);
                        }
                    }
                    float d8[NC];
                    x_il_acc.scales(kby, d8);
#pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        sumi[c] *= scale_i;
                        acc[v][c] += (dw * d8[c]) * sumi[c];
                    }
                }
            }
        }
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        float s = ((acc[0][c] + acc[1][c]) + acc[2][c]) + acc[3][c];
        s = warp_sum(s);
        if (lane == 0) y[std::size_t(c) * std::size_t(n_out) + row] = s;
    }
}

template<int NC, bool PLAIN_X>
void iq4_xs_packed_w1_launch(const Q45Packed& w, const void* xq, const float* xd, float* y, cudaStream_t s) {
    const unsigned grid = unsigned((w.n_out + 3) / 4);
    native_iq4_xs_packed_w1_il_kernel<NC, PLAIN_X><<<grid, 4 * WARP, 0, s>>>(
        reinterpret_cast<const uint4*>(w.qs), reinterpret_cast<const uint2*>(w.sc), xq, xd, y, w.n_in, w.n_out);
}

bool iq4_xs_packed_mmvq_dispatch(const void* weights, const void* x_q8_1, const void* x_il, float* y,
                                 int n_in, int n_out, int ncols, void* stream) {
    auto& registry = q45_packed_registry();
    if (registry.empty() || ncols < 1 || ncols > 8 || (ncols > 1 && !g_multi_exact)) return false;
    const auto found = registry.find(weights);
    if (found == registry.end() || found->second.type != 23 ||
        found->second.n_in != n_in || found->second.n_out != n_out) return false;
    validate_shape(n_in, ncols, 256);
    validate_pointer(y);
    validate_stream(stream);
    const auto s = static_cast<cudaStream_t>(stream);
    if (ncols == 1 || x_il == nullptr) {
        validate_pointer(x_q8_1);
        switch (ncols) {
            case 1: iq4_xs_packed_w1_launch<1, true>(found->second, x_q8_1, nullptr, y, s); break;
            case 2: iq4_xs_packed_w1_launch<2, true>(found->second, x_q8_1, nullptr, y, s); break;
            case 3: iq4_xs_packed_w1_launch<3, true>(found->second, x_q8_1, nullptr, y, s); break;
            case 4: iq4_xs_packed_w1_launch<4, true>(found->second, x_q8_1, nullptr, y, s); break;
            case 5: iq4_xs_packed_w1_launch<5, true>(found->second, x_q8_1, nullptr, y, s); break;
            case 6: iq4_xs_packed_w1_launch<6, true>(found->second, x_q8_1, nullptr, y, s); break;
            case 7: iq4_xs_packed_w1_launch<7, true>(found->second, x_q8_1, nullptr, y, s); break;
            case 8: iq4_xs_packed_w1_launch<8, true>(found->second, x_q8_1, nullptr, y, s); break;
            default: return false;
        }
        launch_check();
        return true;
    }
    const Q81IlParts parts = q8_1_il_parts(x_il, n_in, ncols);
    switch (ncols) {
        case 2: iq4_xs_packed_w1_launch<2, false>(found->second, parts.pm, parts.d, y, s); break;
        case 3: iq4_xs_packed_w1_launch<3, false>(found->second, parts.pm, parts.d, y, s); break;
        case 4: iq4_xs_packed_w1_launch<4, false>(found->second, parts.pm, parts.d, y, s); break;
        case 5: iq4_xs_packed_w1_launch<5, false>(found->second, parts.pm, parts.d, y, s); break;
        case 6: iq4_xs_packed_w1_launch<6, false>(found->second, parts.pm, parts.d, y, s); break;
        case 7: iq4_xs_packed_w1_launch<7, false>(found->second, parts.pm, parts.d, y, s); break;
        case 8: iq4_xs_packed_w1_launch<8, false>(found->second, parts.pm, parts.d, y, s); break;
        default: return false;
    }
    launch_check();
    return true;
}
#endif

template<int NCOLS>
void q6_packed_launch(const Q6Packed& w, const Q81Block* x, float* y, cudaStream_t s) {
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if constexpr (NCOLS >= 4 && NCOLS <= 16) {
        if (strata::core::r9700_q4_q6p_r97() || strata::core::kqp_amd_dec()) {
            const int grid = (std::min)(w.n_out, q6p_grid());
            native_q6_k_packed_r97_direct_kernel<NCOLS><<<unsigned(grid), dim3(WARP, WARPS), 0, s>>>(
                w.ql, w.qh, w.sc, w.d, x, y, w.n_in, w.n_out, grid);
            return;
        }
    }
#endif
    const int grid = (std::min)(w.n_out, q6p_grid());
    if (s26_tsum_on())
        native_q6_k_packed_kernel<NCOLS, true><<<unsigned(grid), dim3(WARP, WARPS), 0, s>>>(w.ql, w.qh, w.sc, w.d, x, y, w.n_in,
                                                                                          w.n_out, grid);
    else
        native_q6_k_packed_kernel<NCOLS><<<unsigned(grid), dim3(WARP, WARPS), 0, s>>>(w.ql, w.qh, w.sc, w.d, x, y, w.n_in,
                                                                                    w.n_out, grid);
}

bool q6_packed_mmvq(const void* weights, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    auto& registry = q6_packed_registry();
    if (registry.empty() || g_q6_bypass || (ncols > 1 && !g_multi_exact)) return false;
    const auto found = registry.find(weights);
    if (found == registry.end() || found->second.n_in != n_in || found->second.n_out != n_out) return false;
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    const int q6_max_cols = (strata::core::r9700_q4_q6p_r97() || strata::core::kqp_amd_dec()) ? 128 : MAX_NCOLS;
#else
    const int q6_max_cols = MAX_NCOLS;
#endif
    validate_shape(n_in, ncols, 256, q6_max_cols);
    validate_pointer(x_q8_1);
    validate_pointer(y);
    validate_stream(stream);
    const auto* x = static_cast<const Q81Block*>(x_q8_1);
    const auto s = static_cast<cudaStream_t>(stream);
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
    if (ncols > 16 && (strata::core::r9700_q4_q6p_r97() || strata::core::kqp_amd_dec())) {
        const auto& w = found->second;
        const int grid = (std::min)(w.n_out, q6p_grid());
        const std::size_t x_col_blk = std::size_t(n_in / Q8K);
        for (int c0 = 0; c0 < ncols; c0 += 32) {
            const int rem = ncols - c0;
            const int chunk = rem > 32 ? 32 : rem;
            const Q81Block* xc = x + std::size_t(c0) * x_col_blk;
            float* yc = y + std::size_t(c0) * std::size_t(n_out);
            if (chunk > 16) {
                native_q6_k_packed_r97_t32_kernel<<<unsigned(grid), dim3(WARP, WARPS), 0, s>>>(
                    w.ql, w.qh, w.sc, w.d, xc, yc, w.n_in, w.n_out, chunk, grid);
            } else {
                q6_packed_mmvq(weights, xc, yc, n_in, n_out, chunk, stream);
            }
        }
        launch_check();
        return true;
    }
#endif
#if !defined(__HIPCC__)
    if (ncols == 1 && q6_packed_w1_on()) {
        q6_packed_w1_launch<1>(found->second, static_cast<const int*>(x_q8_1), nullptr, y, s);
        launch_check();
        return true;
    }
#endif
    switch (ncols) {
        case 1: q6_packed_launch<1>(found->second, x, y, s); break;
        case 2: q6_packed_launch<2>(found->second, x, y, s); break;
        case 3: q6_packed_launch<3>(found->second, x, y, s); break;
        case 4: q6_packed_launch<4>(found->second, x, y, s); break;
        case 5: q6_packed_launch<5>(found->second, x, y, s); break;
        case 6: q6_packed_launch<6>(found->second, x, y, s); break;
        case 7: q6_packed_launch<7>(found->second, x, y, s); break;
        case 8: q6_packed_launch<8>(found->second, x, y, s); break;
#if STRATA_VERIFY_MAX_T > 8
        case 9: q6_packed_launch<9>(found->second, x, y, s); break;
        case 10: q6_packed_launch<10>(found->second, x, y, s); break;
        case 11: q6_packed_launch<11>(found->second, x, y, s); break;
        case 12: q6_packed_launch<12>(found->second, x, y, s); break;
#if STRATA_VERIFY_MAX_T > 12
        case 13: q6_packed_launch<13>(found->second, x, y, s); break;
        case 14: q6_packed_launch<14>(found->second, x, y, s); break;
        case 15: q6_packed_launch<15>(found->second, x, y, s); break;
        case 16: q6_packed_launch<16>(found->second, x, y, s); break;
#endif
#endif
        default: throw std::invalid_argument("native MMVQ requires 1 <= ncols <= MAX_NCOLS");
    }
    launch_check();
    return true;
}

