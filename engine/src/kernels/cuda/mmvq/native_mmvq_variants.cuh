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

#include "native_mmvq_variants_traits.cuh"
#include "native_mmvq_variants_wide_exact_traits.cuh"
#include "native_mmvq_variants_il_iq4xs.cuh"
#include "native_mmvq_variants_validate.cuh"
#include "native_mmvq_variants_r97_q6p.cuh"
#include "native_mmvq_variants_ld_cs.cuh"
#include "native_mmvq_variants_q6_packed.cuh"

