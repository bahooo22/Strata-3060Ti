// iq: see include/strata/kernels/iq_kernels.hpp.
// src/kernels/cuda/iq_kernels.cu - see include/strata/kernels/iq_kernels.hpp.
//
// The dot products (vec_dot_*_q8_1), the dequantizers and the q8_1 quantizer are transcribed from llama.cpp
// (ggml/src/ggml-cuda/vecdotq.cuh, dequantize.cuh, quantize.cu at the commit in third_party/ggml/VERSION.txt;
// MIT license, third_party/ggml/LICENSE).  The block structs and codebook grids come from its ggml-common.h,
// included unchanged.
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/window_limits.hpp"
#include "strata/kernels/nvfp4_decode_sm120.hpp"
#include "strata/core/defaults_026.hpp"
#include "strata/core/q4_opt.hpp"
#include "strata/core/r9700_q4_pf.hpp"
#if defined(STRATA_HAVE_Q4S)
#include "strata/core/q4s_header.hpp"
#endif
#include "strata/core/rdna23_opt.hpp"
#include "strata/core/halo_q4.hpp"
#include "strata/core/r9700_q4.hpp"
#ifdef STRATA_RTX30_CUDA
#include "strata/core/rtx30_q4.hpp"
#endif  // STRATA_RTX30_CUDA
#include "strata/core/kqp_amd.hpp"
#include "strata/core/expert_nibble.hpp"
#include "strata/core/sm75_series.hpp"
#include "strata/core/sm120_series.hpp"
#include "strata/core/nv8211.hpp"
#include "strata/core/kqp_parallel.hpp"
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
#include "strata/core/scratch_lane.hpp"
#include "strata/core/sm120_fill_stats.hpp"
#endif
#include "strata/program/batch_window_planner.hpp"
#include "strata/core/dispatch_stats.hpp"
#include "strata/kernels/gfx_arch.hpp"
#include "strata/kernels/i8_expert_rule.hpp"
#include "strata/kernels/i8_q2k.hpp"
#include "strata/kernels/i8_q3k.hpp"
#include "strata/kernels/dp4a.hpp"
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/q3_k_scale.hpp"
#include "strata/kernels/pdl.hpp"
#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
#include "strata/kernels/hip_unsloth_wmma.hpp"
#endif
#include "../common/s26_tsum.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#ifdef STRATA_RTX30_CUDA
#include "strata/core/rtx30_q4.hpp"
#endif  // STRATA_RTX30_CUDA
#include "strata/core/kqp_cuda.hpp"

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "ggml-common.h"
#include "ggml-common-tq.h"   // APR trellis types (agention llama.cpp fork)
#include "tq_lut_i8.cuh"       // int8 copy of the trellis codebook (one global scale) for the dp4a dot

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <utility>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <tuple>
#include <type_traits>

namespace strata::kernels {
namespace {

void check(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) { std::fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}

// #8706 (A24.1): decode null-expert pointer guard.
// Every CUDA grouped-expert decode kernel validates grp_ptr[g] before dereferencing;
// if null, it records the hit and zeros this CTA's slice of the output buffer so
// downstream SwiGLU / routed-combine sees exact 0.0f without an illegal address fault.
__device__ unsigned int g_decode_null_expert_hits = 0u;
#ifdef STRATA_Q4_LITE
__device__ unsigned int* g_decode_null_expert_mapped = nullptr;
#endif

__device__ __forceinline__ void iq_record_null_expert() {
    if (blockIdx.x == 0u && threadIdx.x == 0u) {
        atomicAdd(&g_decode_null_expert_hits, 1u);
#ifdef STRATA_Q4_LITE
        if (g_decode_null_expert_mapped != nullptr) {
            atomicAdd(g_decode_null_expert_mapped, 1u);
        }
#endif
    }
}

__device__ __forceinline__ void iq_zero_hq_tile(block_q8_1* hq, int hb, int b_col, int e0, int e1,
                                                int tid, int nthreads) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int nwarps = nthreads >> 5;
    for (int e = e0 + warp; e < e1; e += nwarps) {
        block_q8_1* y = hq + (size_t) e * (size_t) hb + (size_t) b_col;
        y->qs[lane] = 0;
        if (lane == 0) y->ds = __halves2half2(__float2half(0.0f), __float2half(0.0f));
    }
}

__device__ __forceinline__ void iq_zero_down_rows(float* out, const int32_t* ent_dst, int n_embd,
                                                  int row0, int nrow, int e0, int e1, int tid, int nthreads) {
    const int count = (e1 - e0) * nrow;
    for (int i = tid; i < count; i += nthreads) {
        const int e = e0 + i / nrow;
        const int r = row0 + i % nrow;
        if (r < n_embd) out[(size_t) ent_dst[e] * (size_t) n_embd + (size_t) r] = 0.0f;
    }
}

__device__ __forceinline__ void iq_zero_gu_rows(float* gate, float* up, int n_ff,
                                                int row0, int nrow, int e0, int e1, int tid, int nthreads) {
    const int total_rows = 2 * n_ff;
    const int count = (e1 - e0) * nrow;
    for (int i = tid; i < count; i += nthreads) {
        const int e = e0 + i / nrow;
        const int row = row0 + i % nrow;
        if (row < total_rows) {
            const bool is_up = row >= n_ff;
            const int r = is_up ? row - n_ff : row;
            (is_up ? up : gate)[(size_t) e * (size_t) n_ff + (size_t) r] = 0.0f;
        }
    }
}

#include "iq_vecdot.cuh"
#include "iq_ud.cuh"
#include "iq_tq.cuh"
#include "iq_fmt.cuh"
#include "iq_mmvq.cuh"
#include "iq_experts.cuh"
#include "iq_expdec.cuh"
#include "iq_q8_1.cuh"
#include "iq_dequant.cuh"
#include "iq_s26.cuh"
#include "iq_stream_b.cuh"
#include "iq_expdec_launch.cuh"
#include "iq_down_ws.cuh"
#include "iq_nibble.cuh"
}  // namespace

void iq_set_old_kernels(bool old) { g_old_kernels = old; }
bool iq_old_kernels() { return g_old_kernels; }

bool iq_supported(int t) noexcept { return is_iq(t); }
// BF16 and Q6_K: embedding only (dq_dispatch has them; no expert or prompt-path kernels take them)
bool embed_type_supported(int t) noexcept { return is_iq(t) || t == 30 || t == 14; }

size_t iq_row_bytes(int t, int64_t n) noexcept {
    switch (t) {
        case 16: return (size_t) (n / 256) * sizeof(block_iq2_xxs);
        case 17: return (size_t) (n / 256) * sizeof(block_iq2_xs);
        case 18: return (size_t) (n / 256) * sizeof(block_iq3_xxs);
        case 20: return (size_t) (n / 32) * sizeof(block_iq4_nl);
        case 21: return (size_t) (n / 256) * sizeof(block_iq3_s);
        case 22: return (size_t) (n / 256) * sizeof(block_iq2_s);
        case 19: return (size_t) (n / 256) * sizeof(block_iq1_s);
        case 29: return (size_t) (n / 256) * sizeof(block_iq1_m);
        case 23: return (size_t) (n / 256) * sizeof(block_iq4_xs);
        case 10: return (size_t) (n / 256) * sizeof(block_q2_K);
        case 11: return (size_t) (n / 256) * sizeof(block_q3_K);
        case 42: return (size_t) (n / 64) * sizeof(block_q2_0);
        case 12: return (size_t) (n / 256) * sizeof(block_q4_K);
        case 13: return (size_t) (n / 256) * sizeof(block_q5_K);
        case 14: return (size_t) (n / 256) * sizeof(block_q6_K);
        case 7: return (size_t) (n / 32) * sizeof(block_q5_1);
        case 6: return (size_t) (n / 32) * sizeof(block_q5_0);
        case 2: return (size_t) (n / 32) * sizeof(block_q4_0);
        case 3: return (size_t) (n / 32) * sizeof(block_q4_1);
        case 40: return (size_t) (n / 64) * sizeof(block_nvfp4);
        case 8: return (size_t) (n / 32) * sizeof(block_q8_0);
        case 30: return (size_t) n * 2;   // BF16: the token embedding only (iq_embed_rows, iq_dequant_f32)
        case 144: return (size_t) (n / 128) * sizeof(block_tq2_t);   // APR trellis types
        case 145: return (size_t) (n / 128) * sizeof(block_tqk6);
        case 146: return (size_t) (n / 128) * sizeof(block_tqk7);
        case 147: return (size_t) (n / 128) * sizeof(block_tqp5);
        case 148: return (size_t) (n / 128) * sizeof(block_tqp6);
        case 149: return (size_t) (n / 128) * sizeof(block_tqp7);
        default: return 0;
    }
}

void quantize_q8_1_rows(const float* x, int64_t n_rows, int64_t n_cols, void* y, void* stream) {
    const long long n = (long long) n_rows * n_cols;
    if (n <= 0) return;
    launch_pdl(quantize_q8_1_kernel, dim3((unsigned) ((n + 255) / 256)), dim3(256), 0, (cudaStream_t) stream,
               x, (block_q8_1*) y, n);
    check("quantize_q8_1_rows");
}

void iq_mmvq(int t, const void* w, const void* x_q8_1, float* y, int n_in, int n_out, int ncols, void* stream) {
    const size_t rb = iq_row_bytes(t, n_in);
    cudaStream_t s = (cudaStream_t) stream;
    const auto* W = (const uint8_t*) w;
    const auto* X = (const block_q8_1*) x_q8_1;
    switch (t) {
#define STRATA_MMVQ(T) case T: launch_mmvq<T>(W, rb, X, y, n_in, n_out, ncols, s); break;
        STRATA_MMVQ_FMTS(STRATA_MMVQ)
#undef STRATA_MMVQ
        default: std::fprintf(stderr, "iq_mmvq: type %d is not supported\n", t); std::exit(1);
    }
    check("iq_mmvq");
}

#if defined(__HIPCC__)
namespace {
template <int TY>
__device__ __forceinline__ void dq_one_f16_r9700(const void* __restrict__ vx, int64_t ibs, __half* __restrict__ y,
                                                 int lane, const uint32_t* __restrict__ s_iq3s) {
    if constexpr (TY == 21) {
        const block_iq3_s* x = (const block_iq3_s*) vx;
        const int il = lane >> 3, ib = lane & 7;
        const uint8_t* qs = x[ibs].qs + 8 * ib;
        const uint32_t g1w = s_iq3s[qs[2 * il + 0] | ((x[ibs].qh[ib] << (8 - 2 * il)) & 256)];
        const uint32_t g2w = s_iq3s[qs[2 * il + 1] | ((x[ibs].qh[ib] << (7 - 2 * il)) & 256)];
        const float d = (float) x[ibs].d * (1 + 2 * ((x[ibs].scales[ib >> 1] >> (4 * (ib & 1))) & 0xf));
        const uint8_t signs = x[ibs].signs[4 * ib + il];
        __half out[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint8_t b1 = (uint8_t) ((g1w >> (8 * j)) & 0xffu);
            const uint8_t b2 = (uint8_t) ((g2w >> (8 * j)) & 0xffu);
            out[j + 0] = cvt<__half>(d * b1 * (signs & kmask_iq2xs[j + 0] ? -1.f : 1.f));
            out[j + 4] = cvt<__half>(d * b2 * (signs & kmask_iq2xs[j + 4] ? -1.f : 1.f));
        }
        *reinterpret_cast<uint4*>(y + 32 * ib + 8 * il) = *reinterpret_cast<const uint4*>(out);
    } else {
        dq_dispatch<__half>(TY, vx, ibs, y, lane);
    }
}

template <int TY>
__global__ void __launch_bounds__(256)
dequant_flat_f16_r9700_kernel(const void* __restrict__ vx, __half* __restrict__ y, int64_t n_sb) {
    __shared__ uint32_t s_iq3s[TY == 21 ? 512 : 1];
    if constexpr (TY == 21) {
        s_iq3s[threadIdx.x] = iq3s_grid[threadIdx.x];
        s_iq3s[threadIdx.x + 256] = iq3s_grid[threadIdx.x + 256];
        __syncthreads();
    }
    const int64_t ibs = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (ibs >= n_sb) return;
    dq_one_f16_r9700<TY>(vx, ibs, y + ibs * QK_K, threadIdx.x & 31, s_iq3s);
}

template <int TY>
__global__ void __launch_bounds__(256)
dequant_gu_f16_r9700_kernel(const void* __restrict__ gate, const void* __restrict__ up,
                            int64_t per_row, int64_t n_sb, __half* __restrict__ y) {
    __shared__ uint32_t s_iq3s[TY == 21 ? 512 : 1];
    if constexpr (TY == 21) {
        s_iq3s[threadIdx.x] = iq3s_grid[threadIdx.x];
        s_iq3s[threadIdx.x + 256] = iq3s_grid[threadIdx.x + 256];
        __syncthreads();
    }
    const int64_t i = (int64_t) blockIdx.x * 8 + (threadIdx.x >> 5);
    if (i >= n_sb) return;
    const int parity = blockIdx.y;
    const int64_t r = i / per_row, c = i % per_row;
    __half* dst = y + ((2 * r + parity) * per_row + c) * QK_K;
    dq_one_f16_r9700<TY>(parity ? up : gate, i, dst, threadIdx.x & 31, s_iq3s);
}

bool launch_dequant_flat_f16_r9700(int t, const void* src, int64_t n_sb, __half* dst, cudaStream_t st) {
    const unsigned grid = (unsigned) ((n_sb + 7) / 8);
    switch (t) {
        case 16: dequant_flat_f16_r9700_kernel<16><<<grid, 256, 0, st>>>(src, dst, n_sb); return true;
        case 17: dequant_flat_f16_r9700_kernel<17><<<grid, 256, 0, st>>>(src, dst, n_sb); return true;
        case 18: dequant_flat_f16_r9700_kernel<18><<<grid, 256, 0, st>>>(src, dst, n_sb); return true;
        case 21: dequant_flat_f16_r9700_kernel<21><<<grid, 256, 0, st>>>(src, dst, n_sb); return true;
        case 22: dequant_flat_f16_r9700_kernel<22><<<grid, 256, 0, st>>>(src, dst, n_sb); return true;
        case 29: dequant_flat_f16_r9700_kernel<29><<<grid, 256, 0, st>>>(src, dst, n_sb); return true;
        case 12: dequant_flat_f16_r9700_kernel<12><<<grid, 256, 0, st>>>(src, dst, n_sb); return true;
        case 13: dequant_flat_f16_r9700_kernel<13><<<grid, 256, 0, st>>>(src, dst, n_sb); return true;
        case 14: dequant_flat_f16_r9700_kernel<14><<<grid, 256, 0, st>>>(src, dst, n_sb); return true;
        case 8:  dequant_flat_f16_r9700_kernel<8> <<<grid, 256, 0, st>>>(src, dst, n_sb); return true;
        default: return false;
    }
}

bool launch_dequant_gu_f16_r9700(int t, const void* gate, const void* up, int64_t per_row, int64_t n_sb, __half* dst, cudaStream_t st) {
    const dim3 grid((unsigned) ((n_sb + 7) / 8), 2);
    switch (t) {
        case 16: dequant_gu_f16_r9700_kernel<16><<<grid, 256, 0, st>>>(gate, up, per_row, n_sb, dst); return true;
        case 17: dequant_gu_f16_r9700_kernel<17><<<grid, 256, 0, st>>>(gate, up, per_row, n_sb, dst); return true;
        case 18: dequant_gu_f16_r9700_kernel<18><<<grid, 256, 0, st>>>(gate, up, per_row, n_sb, dst); return true;
        case 21: dequant_gu_f16_r9700_kernel<21><<<grid, 256, 0, st>>>(gate, up, per_row, n_sb, dst); return true;
        case 22: dequant_gu_f16_r9700_kernel<22><<<grid, 256, 0, st>>>(gate, up, per_row, n_sb, dst); return true;
        case 29: dequant_gu_f16_r9700_kernel<29><<<grid, 256, 0, st>>>(gate, up, per_row, n_sb, dst); return true;
        case 12: dequant_gu_f16_r9700_kernel<12><<<grid, 256, 0, st>>>(gate, up, per_row, n_sb, dst); return true;
        case 13: dequant_gu_f16_r9700_kernel<13><<<grid, 256, 0, st>>>(gate, up, per_row, n_sb, dst); return true;
        case 14: dequant_gu_f16_r9700_kernel<14><<<grid, 256, 0, st>>>(gate, up, per_row, n_sb, dst); return true;
        case 8:  dequant_gu_f16_r9700_kernel<8> <<<grid, 256, 0, st>>>(gate, up, per_row, n_sb, dst); return true;
        default: return false;
    }
}
}  // namespace
#endif

void iq_dequant_f16(int t, const void* src, int64_t n, uint16_t* dst, void* stream, const float* scale) {
    if (n % 256 != 0 || !is_iq(t)) { std::fprintf(stderr, "iq_dequant_f16: bad arguments\n"); std::exit(1); }
#if defined(__HIPCC__)
    static const bool r97_dq = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_DEQUANT", true);
    if (scale == nullptr && r97_dq && strata::core::r9700_pf_active() &&
        launch_dequant_flat_f16_r9700(t, src, n / 256, (__half*) dst, (cudaStream_t) stream)) {
        check("iq_dequant_f16");
        return;
    }
#endif
    dequant_flat_kernel<__half><<<(unsigned) (n / 256), 32, 0, (cudaStream_t) stream>>>(t, src, (__half*) dst, scale);
    check("iq_dequant_f16");
}

namespace {
#if defined(STRATA_Q4_LITE) && !defined(__HIPCC__)
// The IQ4_NL row layout packs sixteen low values and sixteen high
// values around a shared half scale. Four adjacent lanes own a block.
// PRMT implements the existing 16-entry lookup on four packed bytes,
// and each aligned float4 store covers four consecutive output values.
__device__ __forceinline__ float4 iq4nl_scale_four(unsigned v, float d) {
    return make_float4(d * int8_t(v), d * int8_t(v >> 8),
                       d * int8_t(v >> 16), d * int8_t(v >> 24));
}

__global__ void iq4nl_gather_vec_kernel(const uint8_t* __restrict__ table, size_t row_bytes,
                                         const int32_t* __restrict__ tokens, int64_t n_embd,
                                         float* __restrict__ y) {
    static_assert(QK4_NL == 32 && QK_K == 8 * QK4_NL);
    const int t = blockIdx.y;
    const int32_t tok = tokens[t];
    if (tok < 0) return;
    const int lane = threadIdx.x;
    const size_t b = size_t(blockIdx.x) * (QK_K / QK4_NL) + (lane >> 2);
    const auto* row = reinterpret_cast<const block_iq4_nl*>(table + size_t(tok) * row_bytes);
    const auto& src = row[b];
    const int2 v = get_int_from_table_16(get_int_b2(src.qs, lane & 3), kvalues_iq4nl);
    const float d = float(src.d);
    auto* dst = reinterpret_cast<float4*>(y + size_t(t) * n_embd + b * QK4_NL);
    dst[lane & 3] = iq4nl_scale_four(v.x, d);
    dst[(lane & 3) + 4] = iq4nl_scale_four(v.y, d);
}
#endif

__global__ void embed_rows_kernel(int ty, const uint8_t* __restrict__ table, size_t row_bytes,
                                  const int32_t* __restrict__ tokens, int64_t n_embd, float* __restrict__ y) {
    const int64_t t = (int64_t) blockIdx.y;
    const int64_t b = (int64_t) blockIdx.x;
    const int64_t tok = (int64_t) tokens[t];
    if (tok < 0) return;
    const uint8_t* row = table + (size_t) tok * row_bytes;
    dq_dispatch<float>(ty, row, b, y + (size_t) t * (size_t) n_embd + (size_t) b * (size_t) QK_K, threadIdx.x);
}
}  // namespace

#if defined(__HIPCC__)
void iq_embed_prewarm_hip() {
    static std::atomic<bool> done{false};
    if (done.load(std::memory_order_acquire)) return;
    hipFuncAttributes attr{};
    (void) hipFuncGetAttributes(&attr, (const void*) embed_rows_kernel);
    (void) hipGetLastError();
    done.store(true, std::memory_order_release);
}
#endif

void iq_embed_rows(int t, const void* table, size_t row_bytes, const int32_t* tokens, int64_t n_tok, int64_t n_embd,
                   float* out, void* stream) {
    if (n_tok <= 0) return;
    if (table == nullptr || tokens == nullptr || out == nullptr || row_bytes == 0 ||
        n_embd <= 0 || n_embd % 256 != 0 || !embed_type_supported(t)) {
        std::fprintf(stderr, "iq_embed_rows: bad arguments (type=%d n_tok=%lld n_embd=%lld row_bytes=%zu)\n",
                     t, (long long) n_tok, (long long) n_embd, row_bytes);
        std::exit(1);
    }
    // grid.y is at most 65535: one row per token failed the launch ("invalid configuration argument") for a longer token
    // list.  The prompt path keeps its chunks under that (generate.cpp, #2743), so this guards other callers: the list is
    // launched in pieces of at most 65535 rows.  n_tok <= 65535 is the one launch as before.
    constexpr int64_t kMaxGridY = 65535;
    for (int64_t t0 = 0; t0 < n_tok; t0 += kMaxGridY) {
        const int64_t nt = std::min<int64_t>(kMaxGridY, n_tok - t0);
#if defined(STRATA_Q4_LITE) && !defined(__HIPCC__)
        static const bool vector_gather = env_int_or("STRATA_IQ4NL_GATHER_VECTOR", 0) == 1;
        if (vector_gather && t == 20 && (reinterpret_cast<uintptr_t>(out) % alignof(float4)) == 0 &&
            ((reinterpret_cast<uintptr_t>(table) | row_bytes) % alignof(block_iq4_nl)) == 0) {
            static std::atomic<uint64_t> g_iq4nl_vec_hits{0};
            static const bool reg = [] {
                std::atexit([] {
                    const uint64_t h = g_iq4nl_vec_hits.load(std::memory_order_relaxed);
                    if (h > 0) std::fprintf(stderr, "strata q4-dispatch: iq4nl_gather_vec=%llu\n", (unsigned long long) h);
                });
                return true;
            }();
            (void) reg;
            g_iq4nl_vec_hits.fetch_add(1, std::memory_order_relaxed);
            iq4nl_gather_vec_kernel<<<dim3(unsigned(n_embd / QK_K), unsigned(nt)), 32, 0, (cudaStream_t) stream>>>(
                (const uint8_t*) table, row_bytes, tokens + t0, n_embd, out + size_t(t0) * size_t(n_embd));
            check("iq_embed_rows");
            continue;
        }
#endif
        embed_rows_kernel<<<dim3((unsigned) (n_embd / 256), (unsigned) nt), 32, 0, (cudaStream_t) stream>>>(
            t, (const uint8_t*) table, row_bytes, tokens + t0, n_embd, out + (size_t) t0 * (size_t) n_embd);
        check("iq_embed_rows");
    }
}

void iq_dequant_f32(int t, const void* src, int64_t n, float* dst, void* stream) {
    if (n % 256 != 0 || !embed_type_supported(t)) { std::fprintf(stderr, "iq_dequant_f32: bad arguments\n"); std::exit(1); }
    dequant_flat_kernel<float><<<(unsigned) (n / 256), 32, 0, (cudaStream_t) stream>>>(t, src, dst, nullptr);
    check("iq_dequant_f32");
}

void iq_dequant_gu_f16(int t, const void* gate, const void* up, int64_t n_ff, int64_t n_embd, uint16_t* dst, void* stream,
                       const float* tail) {
    // checked like the other entry points: an unknown type used to leave `dst` unwritten, a wrong prompt and no error
    if (n_embd % 256 != 0 || !is_iq(t)) { std::fprintf(stderr, "iq_dequant_gu_f16: type %d / %lld\n", t, (long long) n_embd); std::exit(1); }
    const int64_t per_row = n_embd / 256;
#if defined(__HIPCC__)
    static const bool r97_dq = strata::core::r9700_pf_sub("STRATA_R9700_Q4_PF_DEQUANT", true);
    if (tail == nullptr && r97_dq && strata::core::r9700_pf_active() &&
        launch_dequant_gu_f16_r9700(t, gate, up, per_row, n_ff * per_row, (__half*) dst, (cudaStream_t) stream)) {
        check("iq_dequant_gu_f16");
        return;
    }
#endif
    dequant_gu_kernel<<<dim3((unsigned) (n_ff * per_row), 2), 32, 0, (cudaStream_t) stream>>>(t, gate, up, per_row,
                                                                                           (__half*) dst, tail);
    check("iq_dequant_gu_f16");
}

// A bad block is a pack or caller error (expert_layout_load already refuses a block that does not divide the expert
// widths): it exits with a message, like check() does for a failed launch.
namespace {
void hadamard_bad_block(const char* what, int block, int64_t width) {
    std::fprintf(stderr, "%s: Hadamard block %d is not a power of two in [2, 1024] dividing the row width %lld "
                         "(hadamard.txt's block and the expert widths disagree)\n", what, block, (long long) width);
    std::exit(1);
}
constexpr int64_t kHadamardMaxRows = 65535;   // gridDim.y
bool hadamard_block_ok(int block, int64_t width) {
    return block >= 2 && block <= 1024 && (block & (block - 1)) == 0 && width % block == 0;
}
}  // namespace

void hadamard_rows(const float* x, float* y, int64_t rows, int64_t width, int block, const float* signs, void* stream) {
    if (rows <= 0) return;
    if (!hadamard_block_ok(block, width)) hadamard_bad_block("hadamard_rows", block, width);
    // gridDim.y is limited to 65535: a prompt chunk's T * K rows (16K tokens x 10 experts) go up in slices
    for (int64_t r0 = 0; r0 < rows; r0 += kHadamardMaxRows) {
        const int64_t n = std::min<int64_t>(kHadamardMaxRows, rows - r0);
        hadamard_rows_kernel<float><<<dim3((unsigned) (width / block), (unsigned) n), block, block * sizeof(float),
                                      (cudaStream_t) stream>>>(x + r0 * width, y + r0 * width, width, signs,
                                                               1.0f / std::sqrt((float) block));
    }
    check("hadamard_rows");
}

void hadamard_rows_f16(uint16_t* x, int64_t rows, int64_t width, int block, const float* signs, void* stream) {
    if (rows <= 0) return;
    if (!hadamard_block_ok(block, width)) hadamard_bad_block("hadamard_rows_f16", block, width);
    for (int64_t r0 = 0; r0 < rows; r0 += kHadamardMaxRows) {   // gridDim.y <= 65535, as in hadamard_rows
        const int64_t n = std::min<int64_t>(kHadamardMaxRows, rows - r0);
        hadamard_rows_kernel<__half><<<dim3((unsigned) (width / block), (unsigned) n), block, block * sizeof(float),
                                       (cudaStream_t) stream>>>((const __half*) x + r0 * width, (__half*) x + r0 * width,
                                                                width, signs, 1.0f / std::sqrt((float) block));
    }
    check("hadamard_rows_f16");
}

const float* hadamard_device_signs(const float* host, int width) {
    if (host == nullptr || width <= 0) return nullptr;
    static std::mutex mu;
    static std::map<std::tuple<int, const float*, int>, float*> table;   // (device, host vector, width)
    int dev = 0;
    cudaGetDevice(&dev);
    std::lock_guard<std::mutex> lock(mu);
    float*& d = table[std::make_tuple(dev, host, width)];
    if (d == nullptr) {
        if (cudaMalloc((void**) &d, (size_t) width * sizeof(float)) != cudaSuccess ||
            cudaMemcpy(d, host, (size_t) width * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            std::fprintf(stderr, "hadamard_device_signs: %s\n", cudaGetErrorString(cudaGetLastError()));
            std::exit(1);
        }
    }
    return d;
}

bool native_expert_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) noexcept {
#if defined(STRATA_HAVE_Q4S)
    if (gu_type == strata::core::kNativeTypeQ4s && d_type == strata::core::kNativeTypeQ4s) {
        return n_embd > 0 && n_ff > 0 && (n_embd % 256) == 0 && (n_ff % 128) == 0;
    }
#endif
    const int qg = gu_qk(gu_type), qd = d_qk(d_type);
    // a type without row bytes would make every row (and the up/down offsets) 0: refused, not run wrong
    return qg > 0 && qd > 0 && iq_row_bytes(gu_type, n_embd) > 0 && iq_row_bytes(d_type, n_ff) > 0 && is_iq(gu_type) && is_iq(d_type) && n_embd % qg == 0 && n_ff % qd == 0 &&
           n_embd % 256 == 0 && (n_ff * n_embd) % 256 == 0;
}

NativeExpertLayout native_expert_layout(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) {
    NativeExpertLayout L;
    L.gu_type = gu_type;
    L.d_type = d_type;
    L.n_embd = n_embd;
    L.n_ff = n_ff;
#if defined(STRATA_HAVE_Q4S)
    if (gu_type == strata::core::kNativeTypeQ4s && d_type == strata::core::kNativeTypeQ4s) {
        // Per-expert mixed-code S_K blobs (.strata): layout and byte sizes live in Q4sBlobHeader + ExpertLayout.
        return L;
    }
#endif
    L.gu_row = iq_row_bytes(gu_type, n_embd);
    L.d_row = iq_row_bytes(d_type, n_ff);
    L.up_off = (size_t) n_ff * L.gu_row;
    L.down_off = 2 * L.up_off;
    L.bytes = L.down_off + (size_t) n_embd * L.d_row;
    // NVFP4: {s_gate, s_up, s_down, 0} after down (tools/iq_pack.py) whenever any projection is NVFP4; a mixed
    // expert's other projection has 1.0 there, so the kernels below multiply by it unconditionally
    if (gu_type == 40 || d_type == 40) {
        L.tail_off = L.bytes;
        L.bytes += 16;
    }
    return L;
}

NativeExpertLayout native_expert_layout_nib(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) {
    namespace nb = strata::core::nibble;
    NativeExpertLayout L = native_expert_layout(gu_type, d_type, n_embd, n_ff);
    L.gu_nib = true;
    L.gu_row = (size_t) (nb::kItems * nb::kItemBytes);   // a row's codes (the scales and d follow all the codes)
    L.up_off = nb::kUpCodesOff;
    L.down_off = nb::kDownOff;
    L.bytes = nb::slot_bytes_for((uint64_t) n_embd * L.d_row);
    return L;
}

bool native_expert_nib_supported(int gu_type, int d_type, int64_t n_embd, int64_t n_ff) noexcept {
#if STRATA_EXPERT_NIBBLE_BUILT
    namespace nb = strata::core::nibble;
    return nb::fmt_built(gu_type) && n_embd == nb::kNEmbd && n_ff == nb::kNFf && d_type != 40 &&
           native_expert_supported(gu_type, d_type, n_embd, n_ff);
#else
    (void) gu_type; (void) d_type; (void) n_embd; (void) n_ff;
    return false;
#endif
}

void native_expert_nib_set_variant(int v) {
#if STRATA_EXPERT_NIBBLE_BUILT
    g_nib_variant = v;
#else
    (void) v;
#endif
}

bool native_expert_nib_variant_attr(int v, int gu_type, int* regs, int* local_bytes, int* blocks_per_sm) {
#if STRATA_EXPERT_NIBBLE_BUILT
    cudaFuncAttributes a{};
    if (!nibx_launch(gu_type, v, dim3(80, 1), nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, &a)) return false;
    *regs = a.numRegs;
    *local_bytes = (int) a.localSizeBytes;
    *blocks_per_sm = g_nibx_occ;
    return true;
#else
    (void) v; (void) gu_type; (void) regs; (void) local_bytes; (void) blocks_per_sm;
    return false;
#endif
}

size_t native_expert_scratch_bytes(int64_t cap, int64_t n_ff) {
    const size_t f = (size_t) cap * (size_t) n_ff * sizeof(float);
    return 3 * ((f + 255) & ~(size_t) 255) + (((size_t) cap * (size_t) (n_ff / 32) * sizeof(block_q8_1) + 255) & ~(size_t) 255);
}


// The AMD layouts below (STRATA_EXP_MODE) also build for CUDA: Volta takes mode 8 by default (exp_mode), every
// other CUDA card keeps mode 0, the CUDA layout above.
#if 1  // dflash2-kern: the layouts build for every HIP arch too (default mode stays 0 off gfx906; STRATA_EXP_MODE picks one)
#define STRATA_EXP_LAYOUTS 1
#else
#define STRATA_EXP_LAYOUTS 0
#endif
#if defined(STRATA_HIP_GFX906)
constexpr int kExpModeDefault = 7;
constexpr int kExpFallback = 2;   // modes 5-8 on a format without an LDS kernel: R2
constexpr bool kExpLds16 = false; // IQ2_XXS gate/up: R2 as measured on gfx906
#else
constexpr int kExpModeDefault = 0;
constexpr int kExpFallback = 0;   // ... the CUDA layout (V100, IQ2_XXS gate/up: R2 183 us vs 113)
constexpr bool kExpLds16 = true;  // IQ2_XXS gate/up in LDS too
#endif
#include "iq_amd.cuh"

uint32_t native_expert_null_hits_take() noexcept {
    unsigned int prev = 0u;
    if (cudaMemcpyFromSymbol(&prev, g_decode_null_expert_hits, sizeof(prev)) != cudaSuccess) {
        cudaGetLastError();
        return 0u;
    }
    if (prev != 0u) {
        unsigned int zero = 0u;
        if (cudaMemcpyToSymbol(g_decode_null_expert_hits, &zero, sizeof(zero)) != cudaSuccess) {
            cudaGetLastError();
        }
    }
    return static_cast<uint32_t>(prev);
}
#ifdef STRATA_Q4_LITE
volatile uint32_t* native_expert_null_hits_mapped(int device) noexcept {
    if (device < 0 || device >= 16) return nullptr;
    static std::mutex mu;
    static uint32_t* host_ptrs[16] = {};
    static bool tried[16] = {};
    std::lock_guard<std::mutex> lk(mu);
    if (!tried[device]) {
        tried[device] = true;
        int prev_dev = -1;
        (void) cudaGetDevice(&prev_dev);
        if (cudaSetDevice(device) == cudaSuccess) {
            uint32_t* h = nullptr;
            void* m = nullptr;
            if (cudaHostAlloc(reinterpret_cast<void**>(&h), sizeof(uint32_t) * 4u, cudaHostAllocMapped) == cudaSuccess &&
                cudaHostGetDevicePointer(&m, h, 0) == cudaSuccess) {
                h[0] = 0u;
                unsigned int* dev_p = reinterpret_cast<unsigned int*>(m);
                if (cudaMemcpyToSymbol(g_decode_null_expert_mapped, &dev_p, sizeof(dev_p)) == cudaSuccess) {
                    host_ptrs[device] = h;
                } else {
                    cudaGetLastError();
                    cudaFreeHost(h);
                }
            } else {
                cudaGetLastError();
                if (h != nullptr) cudaFreeHost(h);
            }
            if (prev_dev >= 0 && prev_dev != device) (void) cudaSetDevice(prev_dev);
        } else {
            cudaGetLastError();
        }
    }
    return host_ptrs[device];
}
#endif
namespace {
bool g_grouped_v1 = env_on("STRATA_GROUPED_V1");
#include "i8_expert.cuh"   // OWN-I8: our own int8 dot-product kernels (native_expert_i8 below)
#include "moe_sh9_q4.cuh"   // w4-moe-shared-9th: 9th-route Q8_0 shared expert in q4_lite MoE
#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
#include "../expert_fast.cuh"   // STRATA_EXPERT_FAST=1: the same two kernels for IQ4_XS with fewer loads
#endif
// OWN-I8: STRATA_EXPERT_I8, read once: 1 = on, 0 = off, -1 = not set (then the card class decides: i8_expert_rule.hpp)
std::atomic<bool> g_i8_mmq_free{false};   // set before main by a build without MMQ (native_expert_i8_set_mmq_free)
int i8_switch_raw() {
    static const int s = strata::kernels::i8_switch_parse(std::getenv("STRATA_EXPERT_I8"));
    return s;
}
int i8_switch_state() { return strata::kernels::i8_switch_effective(i8_switch_raw(), g_i8_mmq_free.load(std::memory_order_relaxed)); }
// the current device's gcnArchName, read once per device (a HIP card; "" on a CUDA card)
const char* i8_device_gcn() {
#if defined(__HIPCC__)
    static std::mutex mu;
    static char names[16][64];
    static bool done[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return "";
    std::lock_guard<std::mutex> lk(mu);
    if (!done[dev]) {
        cudaDeviceProp p{};
        if (cudaGetDeviceProperties(&p, dev) == cudaSuccess) std::snprintf(names[dev], sizeof(names[dev]), "%s", p.gcnArchName);
        done[dev] = true;
    }
    return names[dev];
#else
    return "";
#endif
}
// TUNE-0216: the Volta rule of the int8 kernels (i8_expert_rule.hpp, i8_tile_two_blocks; the global grid of I8Smem GG) - on for a compute capability 7.0 card unless
// STRATA_I8_SM70=0; the multiprocessor's shared memory and the per-block reservation read once per device.  A HIP card: off.
struct I8Volta {
    bool on = false;
    size_t smem_sm = 0, reserved = 0;
    bool pascal_grid = false;
};
I8Volta i8_volta() {
#if defined(__HIPCC__)
    return {};
#else
    static const bool volta = strata::kernels::i8_volta_rule_on(strata::kernels::i8_switch_parse(std::getenv("STRATA_I8_SM70")));
    static const bool pascal = [] {
        const char* v = std::getenv("STRATA_I8_PASCAL_GRID");
        return v && v[0] == '1';
    }();
    static std::mutex mu;
    static I8Volta per[64];
    static bool done[64] = {};
    int dev = 0;
    if ((!volta && !pascal) || cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return {};
    std::lock_guard<std::mutex> lk(mu);
    if (!done[dev]) {
        done[dev] = true;
        int major = 0, minor = 0, sm = 0, res = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
        cudaDeviceGetAttribute(&sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev);
        if (cudaDeviceGetAttribute(&res, cudaDevAttrReservedSharedMemoryPerBlock, dev) != cudaSuccess) { cudaGetLastError(); res = 0; }
        per[dev] = {volta && strata::cc_of(major, minor) == 70 && sm > 0, (size_t) sm, (size_t) res, pascal && major == 6 && minor == 1};
    }
    return per[dev];
#endif
}
}  // namespace

void native_grouped_set_v1(bool v1) { g_grouped_v1 = v1; }

size_t native_expert_i8_smem_limit() noexcept { return i8_smem_limit(); }

NativeExpertI8Launch native_expert_i8_last_launch() noexcept {
    return {g_i8_last.tile, g_i8_last.gu_bytes, g_i8_last.down_bytes, g_i8_last.gu_err, g_i8_last.down_err};
}

int native_expert_i8_probe_launch(size_t bytes) noexcept {
#if !defined(__HIPCC__)
    return i8_smem_launches(bytes) ? 1 : 0;
#else
    (void) bytes;
    return -1;
#endif
}

bool native_expert_i8_prompt(const NativeExpertLayout& L, int64_t group_entries) noexcept {
    const int st = i8_switch_state();
    if (st == 0 || group_entries < kI8MinGroupEntries) return false;   // before any device query
    return i8_expert_takes(st, i8_device_gcn(), group_entries, native_expert_i8_supported(L));
}

bool native_expert_i8_by_default() noexcept { return i8_expert_class_default(i8_switch_raw(), i8_device_gcn(), g_i8_mmq_free.load(std::memory_order_relaxed)); }
void native_expert_i8_set_mmq_free() noexcept { g_i8_mmq_free.store(true, std::memory_order_relaxed); }
// The P100 class rule (i8_expert_rule.hpp, i8_chunk_default_allows; declared in prefill.cpp, the one caller): is the int8 DEFAULT of this process the one that gives way to the FP16
// path from the stream floor up?  True only on a Tesla P100 (compute capability 6.0) in a build without MMQ with STRATA_EXPERT_I8 not set; a set value, a build with MMQ, any other
// card and a HIP card: false (no size limit).
bool native_expert_i8_floor_gated() noexcept {
    if (i8_switch_raw() != -1 || !g_i8_mmq_free.load(std::memory_order_relaxed)) return false;   // before any device query
#if !defined(__HIPCC__)
    int dev = 0, major = 0, minor = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    return major == 6 && minor == 0;
#else
    return false;
#endif
}

// OWN-I8 few-rows route: STRATA_I8_FEWROWS read once (not set = the card's class default, 0 = off, N = a limit of N rows per expert); the class default asks the
// current device's compute capability (a HIP card has none that matters: the CUDA rule's 10)
int native_expert_i8_few_rows_limit() noexcept {
    static const char* const text = std::getenv("STRATA_I8_FEWROWS");
    if (i8_switch_state() == 0) return 0;
    int major = 0, minor = 0;
#if !defined(__HIPCC__)
    int dev = 0;
    if (cudaGetDevice(&dev) == cudaSuccess) {
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    }
#endif
    return i8_fewrows_limit(text, i8_fewrows_class_default(major, minor));
}

size_t native_expert_i8_scratch_bytes(int64_t cap_entries, int64_t cap_groups, int64_t n_ff) {
    const size_t hqb = ((size_t) cap_entries * (size_t) (n_ff / 32) * sizeof(block_q8_1) + 255) & ~(size_t) 255;   // as native_expert_i8 carves it
    return hqb + (size_t) (cap_groups + 1) * sizeof(int32_t);
}

bool native_expert_i8_supported(const NativeExpertLayout& L) noexcept {
#ifdef STRATA_Q4_OPT   // qwen4-opt: Q4_K (type 12) as the down type, needs a whole number of 256-value super-blocks like Q5_K / Q6_K, and STRATA_Q4_OPT != 0
#if defined(__HIPCC__)
    // R4 + X5: Q4_K down (type 12) is unlocked on all AMD HIP targets (including gfx906 MI50/MI60, RDNA2, RDNA3, RDNA4)
    // whenever STRATA_Q4_OPT != 0 and exact arch lock (q4_arch_exact / halo_q4_exact) is not set.
    // X5 decouples STRATA_RDNA23_EXACT=1 (exact decode preset) from shutting off R4 int8 prompts.
    static const char* const q4_opt_env = std::getenv("STRATA_Q4_OPT");
    const bool q4_d12_ok = strata::core::q4_opt_lossy() ||
                           (L.d_type == 12 && !(q4_opt_env != nullptr && q4_opt_env[0] == '0') &&
                            !strata::core::q4_arch_exact() && !strata::core::halo_q4_exact());
#else
    const bool q4_d12_ok = strata::core::q4_opt_lossy();
#endif
    if (L.d_type == 12 && !q4_d12_ok) return false;
    const bool need_q2k = L.gu_type == 10 || L.d_type == 10;
    const bool need_q3k = L.gu_type == 11 || L.d_type == 11;
    if (need_q2k || need_q3k) {
        // Q2_K and Q3_K can run on generic HIP without opting into other Q4 optimizations.
        // Respect an explicit rollback and exact prompt modes (X5 keeps STRATA_RDNA23_EXACT decoupled from R4 prompts).
        const char* kq = std::getenv("STRATA_EXPERT_I8_KQUANTS");
        const char* opt = std::getenv("STRATA_Q4_OPT");
        const bool kq_ok = (!need_q2k || i8_q2k_enabled(kq, L.n_embd, L.n_ff)) &&
                           (!need_q3k || i8_q3k_enabled(kq, L.n_embd, L.n_ff));
        if (!kq_ok || (opt && opt[0] == '0') || strata::core::q4_arch_exact()) return false;
#if defined(__HIPCC__)
        if (strata::core::r9700_q4_exact() || strata::core::halo_q4_exact()) return false;
#endif
    }
#endif
    return i8_gu_type(L.gu_type) && i8_d_type(L.d_type) && !L.gu_nib && L.tail_off == 0 && L.had_block == 0 && L.n_embd % 256 == 0 &&
           L.n_ff % 128 == 0 && L.n_ff % i8_block_vals(L.d_type) == 0 && L.n_embd % 64 == 0 && L.bytes < ((size_t) 1 << 32) &&   // 32-bit byte offsets inside one expert's blob
           i8_smem_bytes(L.gu_type, L.d_type, 2) <= i8_smem_limit();                  // the smallest tile fits the device's shared memory per block
}

void native_expert_i8_quantize(const float* x, int64_t n_rows, int64_t n_cols, void* y, void* stream) {
    const long long n = (long long) n_rows * n_cols;
    if (n <= 0) return;
    if (n_cols % 32 != 0) { std::fprintf(stderr, "native_expert_i8_quantize: %lld columns\n", (long long) n_cols); std::exit(1); }
    i8_quantize_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(x, (block_q8_1*) y, n);
    check("native_expert_i8_quantize");
}

namespace {
struct I8RecArg {
    uint32_t w[kI8PutRecordMax / 4];
};
__global__ void i8_put_record_kernel(const I8RecArg a, uint32_t* __restrict__ dst, int nw) {
    for (int i = threadIdx.x; i < nw; i += blockDim.x) dst[i] = a.w[i];
}
}  // namespace
#include "iq_i8_sh9.cuh"
#include "iq_r97_wmma.cuh"
#include "iq_grouped.cuh"
}  // namespace strata::kernels

// ---------------------------------------------------------------- STRATA_EXPERT_NIBBLE: expert_nibble.hpp's functions
namespace strata::core::nibble {

#if STRATA_EXPERT_NIBBLE_BUILT
namespace {
int g_rev_ready[64];   // per device: 0 not built, 1 built, 2 a grid entry not unique (refused)

bool rev_ready() {
    int dev = 0;
    return cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < 64 && g_rev_ready[dev] == 1;
}
}  // namespace
#endif

int prepare(void* stream) {
#if STRATA_EXPERT_NIBBLE_BUILT
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return (int) cudaErrorInvalidDevice;
    if (g_rev_ready[dev] == 1) return 0;
    if (g_rev_ready[dev] == 2) return (int) cudaErrorInvalidValue;
    cudaStream_t s = (cudaStream_t) stream;
    strata::kernels::nib_rev_clear_kernel<<<(strata::kernels::kNibRev22 + 255) / 256, 256, 0, s>>>();
    strata::kernels::nib_rev_fill_kernel<<<(1024 + 256 + 512 + 255) / 256, 256, 0, s>>>();
    cudaError_t e = cudaGetLastError();
    unsigned long long bad = 0;
    if (e == cudaSuccess) e = cudaStreamSynchronize(s);
    if (e == cudaSuccess) e = cudaMemcpyFromSymbol(&bad, strata::kernels::g_nib_rev_bad, sizeof bad);
    if (e != cudaSuccess) return (int) e;
    g_rev_ready[dev] = bad == 0 ? 1 : 2;
    return bad == 0 ? 0 : (int) cudaErrorInvalidValue;
#else
    (void) stream;
    return 1;   // cudaErrorInvalidValue: not in this build
#endif
}

int transcode(const LayerVram& L, const void* staging, int64_t n, const unsigned long long* slot_ptrs,
              unsigned long long* bad, void* stream) {
#if STRATA_EXPERT_NIBBLE_BUILT
    if (n <= 0) return 0;
    if (!L.on || !fmt_built(L.gu_type) || L.raw_gu_row != raw_gu_row(L.gu_type) ||
        L.raw_up_off != (uint64_t) kNFf * L.raw_gu_row || L.raw_bytes < 2 * L.raw_up_off)
        return (int) cudaErrorInvalidValue;
    const long long nthr = (long long) n * kRows * kItems;
    const dim3 grid((unsigned) ((nthr + 255) / 256));
    cudaStream_t s = (cudaStream_t) stream;
    const uint8_t* src = (const uint8_t*) staging;
#define STRATA_NIB_TC(TG) \
    strata::kernels::nib_transcode_kernel<TG><<<grid, 256, 0, s>>>(src, L.raw_bytes, L.raw_gu_row, L.raw_up_off, slot_ptrs, n, bad)
    switch (L.gu_type) {
        case kIQ2_S: STRATA_NIB_TC(22); break;
        case kIQ3_XXS: STRATA_NIB_TC(18); break;
        case kIQ3_S: STRATA_NIB_TC(21); break;
        default: return (int) cudaErrorInvalidValue;
    }
#undef STRATA_NIB_TC
    return (int) cudaGetLastError();
#else
    (void) L; (void) staging; (void) n; (void) slot_ptrs; (void) bad; (void) stream;
    return 1;   // cudaErrorInvalidValue: not in this build
#endif
}

#if STRATA_EXPERT_NIBBLE_BUILT
namespace {
int launch_gguf(const LayerVram& L, strata::kernels::NibGgufArgs& a, bool check, cudaStream_t s) {
    namespace K = strata::kernels;
    if (!L.on || !fmt_built(L.gu_type) || L.raw_gu_row != raw_gu_row(L.gu_type) || L.down_bytes % 16 != 0 ||
        L.raw_up_off != (uint64_t) kNFf * L.raw_gu_row || L.raw_down_off != 2 * L.raw_up_off)
        return (int) cudaErrorInvalidValue;
    if (!rev_ready()) return (int) cudaErrorNotReady;   // prepare() was not run on this device
    a.gu_row = L.raw_gu_row;
    a.down16 = L.down_bytes / 16;
    const int64_t tail = (int64_t) (a.down16 + 2 * a.zero16);
    const int64_t per = (int64_t) K::kNibGgufThreads * K::kNibGgufWords;
    const dim3 grid((unsigned) (kRows / K::kNibGgufRows + (tail + per - 1) / per), (unsigned) (a.n - a.first));
#define STRATA_NIB_GG(TG) \
    (check ? K::nib_gguf_kernel<TG, true><<<grid, K::kNibGgufThreads, 0, s>>>(a) \
           : K::nib_gguf_kernel<TG, false><<<grid, K::kNibGgufThreads, 0, s>>>(a))
    switch (L.gu_type) {
        case kIQ2_S: STRATA_NIB_GG(22); break;
        case kIQ3_XXS: STRATA_NIB_GG(18); break;
        case kIQ3_S: STRATA_NIB_GG(21); break;
        default: return (int) cudaErrorInvalidValue;
    }
#undef STRATA_NIB_GG
    return (int) cudaGetLastError();
}
}  // namespace
#endif

int check_gguf(const LayerVram& L, const void* staging, int64_t n, const unsigned long long* slot_ptrs,
               unsigned long long* bad, void* stream) {
#if STRATA_EXPERT_NIBBLE_BUILT
    if (n <= 0) return 0;
    if (n > 65535) return (int) cudaErrorInvalidValue;
    strata::kernels::NibGgufArgs a{};
    a.dev = slot_ptrs;
    a.first = 0;
    a.n = (int) n;
    a.gu = (uint8_t*) staging;
    a.gu_stride = L.raw_bytes;
    a.d = (uint8_t*) staging + L.raw_down_off;
    a.d_stride = L.raw_bytes;
    a.zero16 = 0;
    a.bad = bad;
    if (((uintptr_t) staging | L.raw_bytes) % 16 != 0) return (int) cudaErrorInvalidValue;
    return launch_gguf(L, a, true, (cudaStream_t) stream);
#else
    (void) L; (void) staging; (void) n; (void) slot_ptrs; (void) bad; (void) stream;
    return 1;   // cudaErrorInvalidValue: not in this build
#endif
}

int gather_gguf(const LayerVram& L, const uint8_t* const* slots, int first, int n, void* gu_dst, uint64_t gu_stride,
                void* d_dst, uint64_t d_stride, uint64_t zero_bytes, void* stream) {
#if STRATA_EXPERT_NIBBLE_BUILT
    if (first < 0 || n <= first || n > 16) return (int) cudaErrorInvalidValue;
    uintptr_t al = (uintptr_t) gu_dst | (uintptr_t) d_dst | gu_stride | d_stride | zero_bytes;
    for (int q = first; q < n; ++q) al |= (uintptr_t) slots[q];
    if (al % 16 != 0 || gu_stride < (uint64_t) kRows * L.raw_gu_row || d_stride < L.down_bytes) return (int) cudaErrorInvalidValue;
    strata::kernels::NibGgufArgs a{};
    a.dev = nullptr;
    for (int q = first; q < n; ++q) a.p[q] = slots[q];
    a.first = first;
    a.n = n;
    a.gu = (uint8_t*) gu_dst;
    a.gu_stride = gu_stride;
    a.d = (uint8_t*) d_dst;
    a.d_stride = d_stride;
    a.zero16 = zero_bytes / 16;
    a.bad = nullptr;
    return launch_gguf(L, a, false, (cudaStream_t) stream);
#else
    (void) L; (void) slots; (void) first; (void) n; (void) gu_dst; (void) gu_stride; (void) d_dst; (void) d_stride;
    (void) zero_bytes; (void) stream;
    return 1;   // cudaErrorInvalidValue: not in this build
#endif
}

int hash_slots(const LayerVram& L, const unsigned long long* slot_ptrs, int64_t n, unsigned long long* out, void* stream) {
#if STRATA_EXPERT_NIBBLE_BUILT
    if (n <= 0) return 0;
    if (L.hashed == 0) return (int) cudaErrorInvalidValue;
    cudaStream_t s = (cudaStream_t) stream;
    const cudaError_t e = cudaMemsetAsync(out, 0, (size_t) n * sizeof(unsigned long long), s);
    if (e != cudaSuccess) return (int) e;
    // ~2.7 MB a slot: 32 blocks of 256 threads each, ~21 16-byte loads a thread
    strata::kernels::nib_hash_kernel<<<dim3(32, (unsigned) n), 256, 0, s>>>(slot_ptrs, L.hashed, out);
    return (int) cudaGetLastError();
#else
    (void) L; (void) slot_ptrs; (void) n; (void) out; (void) stream;
    return 1;   // cudaErrorInvalidValue: not in this build
#endif
}

}  // namespace strata::core::nibble

// ---- Volta prompt experts (STRATA_PF_WMMA): a group's experts as one launch of FP16 tensor-core tiles, the weights
// dequantized into shared memory by dq_dispatch (the FP16 path's own formulas), the activations FP16, FP32 sums.
// Replaces MMQ's dp4a products on sm_70, and the FP16 path's dequantize-to-global + one cuBLAS call per expert.
#if !defined(__HIPCC__)
#include <mma.h>
namespace strata::kernels {
namespace {
constexpr int WG_BM = 64, WG_BN = 128, WG_THREADS = 256, WG_XK = 128, WG_MT = 4;
// A block: BN = 128 weight rows of one expert x up to WG_MT * BM = 256 of its token rows (blockIdx.y walks an expert's
// rows in such chunks), so every weight superblock is dequantized ONCE per chunk into shared memory (WK 256: an IQ
// superblock through dq_dispatch; WK 128: two Q2_0 blocks, or four IQ4_NL blocks); the activations stream through a
// BM x 128 tile.  8 warps of 32 x 32 per m-tile (2 x 2 fragments), FP32 accumulators for the chunk's m-tiles in registers.
template<int WK, bool Q20, bool IQNL = false>
__global__ void __launch_bounds__(WG_THREADS) gemm_iq_f16_grouped_kernel(int ty, const uint8_t* __restrict__ W,
                                                                         size_t expert_bytes, size_t row_bytes, int K,
                                                                         const __half* __restrict__ X, int ldx,
                                                                         const int32_t* __restrict__ bounds, int ch_per_e,
                                                                         float* __restrict__ Y, int ldy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700   // the sm_60 pass of a multi-arch build has no nvcuda::wmma (the host never launches these there)
    using namespace nvcuda;
    constexpr int LDW = WK + 8, LDX = WG_XK + 8;
    extern __shared__ __align__(16) unsigned char wg_smem[];
    __half* sw = reinterpret_cast<__half*>(wg_smem);            // [BN][LDW]
    __half* sx = sw + WG_BN * LDW;                               // [BM][LDX]
    const int e = blockIdx.y / ch_per_e, ch = blockIdx.y % ch_per_e;
    const int c0 = bounds[e] + ch * WG_MT * WG_BM, r1 = bounds[e + 1];
    if (c0 >= r1) return;
    const int crow = min(WG_MT * WG_BM, r1 - c0);
    const int nmt = (crow + WG_BM - 1) / WG_BM;
    const int n0 = blockIdx.x * WG_BN;
    const uint8_t* we = W + (size_t) e * expert_bytes;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 2, wn = warp & 3;                     // rows wm*32, cols wn*32 of an m-tile
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[WG_MT][2][2];
#pragma unroll
    for (int t = 0; t < WG_MT; ++t)
#pragma unroll
        for (int a = 0; a < 2; ++a)
#pragma unroll
            for (int b = 0; b < 2; ++b) wmma::fill_fragment(acc[t][a][b], 0.0f);
    // the activation tiles in order (k0, m-tile, half): the next one's 4 uint4 per thread are loaded into registers
    // while the current one is multiplied (the first before the weights' dequantization)
    constexpr int XQ = WG_BM * (WG_XK / 8) / WG_THREADS;        // 4
    const int nx = WK / WG_XK, per_k = nmt * nx, total = (K / WK) * per_k;
    uint4 xr[XQ];
    auto load_x = [&](int it) {
        const int kb = it / per_k, rem = it % per_k, t = rem / nx, xh = rem % nx;
        const int rows = min(WG_BM, crow - t * WG_BM);
#pragma unroll
        for (int q = 0; q < XQ; ++q) {
            const int i = tid + q * WG_THREADS, r = i / (WG_XK / 8), c = (i % (WG_XK / 8)) * 8;
            xr[q] = r < rows ? *reinterpret_cast<const uint4*>(X + (size_t) (c0 + t * WG_BM + r) * ldx + kb * WK + xh * WG_XK + c)
                             : make_uint4(0, 0, 0, 0);
        }
    };
    load_x(0);
    int it = 0;
    for (int k0 = 0; k0 < K; k0 += WK) {
        if constexpr (IQNL) {
            // IQ4_NL down (WK 128 = 4 x block_iq4_nl): one thread per (row, 64-value half) - the four blocks of the
            // 128-value window sit in two halves of two blocks, and each thread's values are exactly dq_iq4_nl's
            const int r = tid >> 1, half = tid & 1;
            const block_iq4_nl* bp = reinterpret_cast<const block_iq4_nl*>(we + (size_t) (n0 + r) * row_bytes) + k0 / 32 + half * 2;
            __half* o = sw + r * LDW + half * 64;
#pragma unroll
            for (int bl = 0; bl < 2; ++bl) {
                const block_iq4_nl* b = bp + bl;
                const float d = (float) b->d;
#pragma unroll
                for (int p = 0; p < 16; ++p) {
                    o[bl * 32 + p] = cvt<__half>(d * kvalues_iq4nl[b->qs[p] & 0xf]);
                    o[bl * 32 + p + 16] = cvt<__half>(d * kvalues_iq4nl[b->qs[p] >> 4]);
                }
            }
        } else if constexpr (!Q20) {
            for (int r = warp; r < WG_BN; r += WG_THREADS / 32)
                dq_dispatch<__half>(ty, we + (size_t) (n0 + r) * row_bytes, k0 / 256, sw + r * LDW, lane);
        } else {
            const int r = tid >> 1, blk = tid & 1;   // one thread per (row, 64-value block)
            const block_q2_0* b = reinterpret_cast<const block_q2_0*>(we + (size_t) (n0 + r) * row_bytes) + k0 / 64 + blk;
            const float d = (float) b->d;
            uint4 q4;
            memcpy(&q4, b->qs, 16);
            const uint8_t* qb = reinterpret_cast<const uint8_t*>(&q4);
            __half* o = sw + r * LDW + blk * 64;
#pragma unroll
            for (int c = 0; c < 16; ++c) {
                const int v = qb[c];
                *reinterpret_cast<__half2*>(o + 4 * c) = __floats2half2_rn(d * (float) ((v & 3) - 1), d * (float) (((v >> 2) & 3) - 1));
                *reinterpret_cast<__half2*>(o + 4 * c + 2) = __floats2half2_rn(d * (float) (((v >> 4) & 3) - 1), d * (float) (((v >> 6) & 3) - 1));
            }
        }
#pragma unroll
        for (int t = 0; t < WG_MT; ++t) {
            if (t >= nmt) break;
#pragma unroll 1
            for (int xh = 0; xh < WK / WG_XK; ++xh, ++it) {
                __syncthreads();                                 // the previous X tile is consumed (and W is written)
#pragma unroll
                for (int q = 0; q < XQ; ++q) {
                    const int i = tid + q * WG_THREADS, r = i / (WG_XK / 8), c = (i % (WG_XK / 8)) * 8;
                    *reinterpret_cast<uint4*>(sx + r * LDX + c) = xr[q];
                }
                __syncthreads();
                if (it + 1 < total) load_x(it + 1);
#pragma unroll
                for (int kk = 0; kk < WG_XK; kk += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[2];
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b[2];
#pragma unroll
                    for (int f = 0; f < 2; ++f) {
                        wmma::load_matrix_sync(a[f], sx + (wm * 32 + f * 16) * LDX + kk, LDX);
                        wmma::load_matrix_sync(b[f], sw + (wn * 32 + f * 16) * LDW + xh * WG_XK + kk, LDW);
                    }
#pragma unroll
                    for (int fa = 0; fa < 2; ++fa)
#pragma unroll
                        for (int fb = 0; fb < 2; ++fb) wmma::mma_sync(acc[t][fa][fb], a[fa], b[fb], acc[t][fa][fb]);
                }
            }
        }
        __syncthreads();                                         // W is consumed before the next superblock
    }
    float* so = reinterpret_cast<float*>(wg_smem);               // [BM][BN + 4] per m-tile
    constexpr int LDO = WG_BN + 4;
#pragma unroll
    for (int t = 0; t < WG_MT; ++t) {
        if (t >= nmt) break;
        const int rows = min(WG_BM, crow - t * WG_BM);
#pragma unroll
        for (int fa = 0; fa < 2; ++fa)
#pragma unroll
            for (int fb = 0; fb < 2; ++fb)
                wmma::store_matrix_sync(so + (wm * 32 + fa * 16) * LDO + wn * 32 + fb * 16, acc[t][fa][fb], LDO, wmma::mem_row_major);
        __syncthreads();
        for (int i = tid; i < rows * (WG_BN / 4); i += WG_THREADS) {
            const int r = i / (WG_BN / 4), c = (i % (WG_BN / 4)) * 4;
            *reinterpret_cast<float4*>(Y + (size_t) (c0 + t * WG_BM + r) * ldy + n0 + c) = *reinterpret_cast<const float4*>(so + r * LDO + c);
        }
        __syncthreads();
    }
#endif
}

// ---- STRATA_PF_WMMA2=1 (opt-in): IQ2_S gate/up and IQ4_NL down, tiled like a Volta MoE kernel in the
// PR author's own unpublished llama.cpp patches.
// A block: W2_RB = 128 weight rows of one expert x W2_CB = 64 of its sorted rows, K stages of W2_KT = 64. Thread t dequantizes
// row t % 128, 32-value sub-block t / 128 of each K stage from the raw stage in shared memory (one IQ2_S super-block or four IQ4_NL
// blocks per row, read by the whole block as 4-byte words, the next one already in registers). 8 warps = 4 (32 weight rows) x 2
// (32 sorted rows), 2 x 2 wmma 16x16x16 fragments each, FP32 sums.
constexpr int W2_RB = 128, W2_CB = 64, W2_KT = 64, W2_NT = 256, W2_LD = W2_KT + 8;
template <int TY> struct w2_traits;
template <> struct w2_traits<22> { static constexpr int raw_k = 256, raw_b = 82, segw = 21, segw_s = 21, ntab = 1024 + 16; };
template <> struct w2_traits<20> { static constexpr int raw_k = 128, raw_b = 72, segw = 18, segw_s = 19, ntab = 128; };
template <int TY> __host__ __device__ constexpr int w2_nl() { return (W2_RB * w2_traits<TY>::segw + W2_NT - 1) / W2_NT; }

__device__ __forceinline__ uint32_t w2_ld_b2(const uint8_t* p) {   // 4 bytes at a 2-byte aligned address
    const uint16_t* q = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t) q[0] | ((uint32_t) q[1] << 16);
}
__device__ __forceinline__ half2 w2_h2(uint32_t v) { half2 h; memcpy(&h, &v, 4); return h; }
__device__ __forceinline__ uint32_t w2_u32(half2 h) { uint32_t v; memcpy(&v, &h, 4); return v; }

// the raw stage rs of the block's 128 rows: segw words per row from the 4-byte aligned start at or below rs * raw_b
template <int TY>
__device__ __forceinline__ void w2_raw_ld(uint32_t (&R)[w2_nl<TY>()], const uint8_t* __restrict__ xb, size_t row_bytes, int rs, int tid) {
    using tr = w2_traits<TY>;
    const int off = (rs * tr::raw_b) & ~3;
#pragma unroll
    for (int i = 0; i < w2_nl<TY>(); ++i) {
        const int w = tid + i * W2_NT;
        if ((W2_RB * tr::segw) % W2_NT == 0 || w < W2_RB * tr::segw)
            R[i] = *reinterpret_cast<const uint32_t*>(xb + (size_t) (w / tr::segw) * row_bytes + off + 4 * (w % tr::segw));
    }
}
template <int TY>
__device__ __forceinline__ void w2_raw_st(const uint32_t (&R)[w2_nl<TY>()], uint32_t* __restrict__ raw, int tid) {
    using tr = w2_traits<TY>;
#pragma unroll
    for (int i = 0; i < w2_nl<TY>(); ++i) {
        const int w = tid + i * W2_NT;
        if ((W2_RB * tr::segw) % W2_NT == 0 || w < W2_RB * tr::segw) raw[(w / tr::segw) * tr::segw_s + w % tr::segw] = R[i];
    }
}

// sub-block `sb` (0..7) of the IQ2_S super-block at rr -> 32 halves at o, natural order, bit for bit dq_iq2_s's values:
// cvt<__half>(dl * grid[j] * +-1) with dl = d * (0.5 + scale) * 0.25 in FP32 (the sign flips the rounded half, which is the same)
__device__ __forceinline__ float w2_b2f(uint32_t w, int j) { return __int_as_float(0x4B000000 | ((w >> 8 * j) & 0xff)) - 8388608.0f; }
__device__ __forceinline__ void w2_dq_iq2_s(const uint8_t* rr, int sb, __half* o, const uint2* __restrict__ tab) {
    const uint2* sgn = tab + 1024;
    const uint32_t sc = rr[2 + 64 + 8 + sb], qh = rr[2 + 64 + sb];
    const uint32_t qs = w2_ld_b2(rr + 2 + 4 * sb), sg = w2_ld_b2(rr + 2 + 32 + 4 * sb);
    const float d = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(rr)));
    const float dl0 = d * (0.5f + (float) (sc & 0xf)) * 0.25f;
    const float dl1 = d * (0.5f + (float) (sc >> 4)) * 0.25f;
#pragma unroll
    for (int il = 0; il < 4; ++il) {
        const float dl = il < 2 ? dl0 : dl1;
        const int idx = (int) (((qs >> 8 * il) & 0xff) | ((qh << (8 - 2 * il)) & 0x300));
        const uint2 gw = tab[idx];
        const uint32_t sbits = (sg >> 8 * il) & 0xff;
        const uint2 s0 = sgn[sbits & 15], s1 = sgn[sbits >> 4];
        uint4 out;
        out.x = w2_u32(__floats2half2_rn(dl * w2_b2f(gw.x, 0), dl * w2_b2f(gw.x, 1))) ^ s0.x;
        out.y = w2_u32(__floats2half2_rn(dl * w2_b2f(gw.x, 2), dl * w2_b2f(gw.x, 3))) ^ s0.y;
        out.z = w2_u32(__floats2half2_rn(dl * w2_b2f(gw.y, 0), dl * w2_b2f(gw.y, 1))) ^ s1.x;
        out.w = w2_u32(__floats2half2_rn(dl * w2_b2f(gw.y, 2), dl * w2_b2f(gw.y, 3))) ^ s1.y;
        *reinterpret_cast<uint4*>(o + 8 * il) = out;
    }
}
// IQ4_NL block at b -> 32 halves at o, natural order (value j: the low nibble of byte j, value j + 16: its high nibble); the product
// of two exact halves rounded once, as cvt<__half>(d * kvalues_iq4nl[q])
__device__ __forceinline__ void w2_dq_iq4_nl(const uint8_t* b, __half* o, const half2* __restrict__ kv) {
    const half2 d2 = __half2half2(__ushort_as_half(*reinterpret_cast<const uint16_t*>(b)));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t q = w2_ld_b2(b + 2 + 4 * i);
        const half2 t0 = kv[q & 0xff], t1 = kv[(q >> 8) & 0xff], t2 = kv[(q >> 16) & 0xff], t3 = kv[q >> 24];
        uint2 lo, hi;
        lo.x = w2_u32(__hmul2(__lows2half2(t0, t1), d2));
        lo.y = w2_u32(__hmul2(__lows2half2(t2, t3), d2));
        hi.x = w2_u32(__hmul2(__highs2half2(t0, t1), d2));
        hi.y = w2_u32(__hmul2(__highs2half2(t2, t3), d2));
        *reinterpret_cast<uint2*>(o + 4 * i) = lo;
        *reinterpret_cast<uint2*>(o + 16 + 4 * i) = hi;
    }
}

template <int TY>
__global__ void __launch_bounds__(W2_NT, 2) gemm_iq_f16_w2_kernel(const uint8_t* __restrict__ W, size_t expert_bytes, size_t row_bytes,
                                                                  int K, const __half* __restrict__ X, int ldx,
                                                                  const int32_t* __restrict__ bounds, int ch_per_e,
                                                                  float* __restrict__ Y, int ldy) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700   // the sm_60 pass of a multi-arch build has no nvcuda::wmma (the host never launches these there)
    using namespace nvcuda;
    using tr = w2_traits<TY>;
    constexpr int NL = w2_nl<TY>(), NSUB = tr::raw_k / W2_KT;
    __shared__ __align__(128) __half xs[W2_RB * W2_LD];
    __shared__ __align__(128) __half ys[W2_CB * W2_LD];
    __shared__ uint2 tab[tr::ntab];
    __shared__ uint32_t raw[W2_RB * tr::segw_s];

    const int e = blockIdx.y / ch_per_e, ch = blockIdx.y % ch_per_e;
    const int c0 = bounds[e] + ch * W2_CB, r1 = bounds[e + 1];
    if (c0 >= r1) return;
    const int ncol = min(W2_CB, r1 - c0);
    const int n0 = blockIdx.x * W2_RB;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wr = warp & 3, wc = warp >> 2;                     // weight rows wr*32, sorted rows wc*32
    const uint8_t* xb = W + (size_t) e * expert_bytes + (size_t) n0 * row_bytes;
    const int nrs = K / tr::raw_k;

    uint32_t R[NL];
    w2_raw_ld<TY>(R, xb, row_bytes, 0, tid);
    const int yq = tid & 7, yc = tid >> 3;                       // 16-byte part yq of sorted rows yc and yc + 32
    uint4 Yr[2];
    auto load_y = [&](int k0) {
#pragma unroll
        for (int u = 0; u < 2; ++u) {
            const int c = yc + 32 * u;
            Yr[u] = c < ncol ? *reinterpret_cast<const uint4*>(X + (size_t) (c0 + c) * ldx + k0 + 8 * yq) : make_uint4(0, 0, 0, 0);
        }
    };
    load_y(0);
    if constexpr (TY == 20) {
        reinterpret_cast<half2*>(tab)[tid] = __halves2half2(__int2half_rn(kvalues_iq4nl[tid & 15]), __int2half_rn(kvalues_iq4nl[tid >> 4]));
    } else {
        for (int i = tid; i < 1024; i += W2_NT) tab[i] = reinterpret_cast<const uint2*>(iq2s_grid)[i];
        if (tid < 16)   // a sign nibble -> masks of its bits 0-1 and 2-3 (bit 2p -> bit 15, bit 2p + 1 -> bit 31)
            tab[1024 + tid] = make_uint2(((tid >> 0) & 1u) << 15 | ((tid >> 1) & 1u) << 31, ((tid >> 2) & 1u) << 15 | ((tid >> 3) & 1u) << 31);
    }
    w2_raw_st<TY>(R, raw, tid);
    if (nrs > 1) w2_raw_ld<TY>(R, xb, row_bytes, 1, tid);
    __syncthreads();

    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc[2][2];
#pragma unroll
    for (int a = 0; a < 2; ++a)
#pragma unroll
        for (int b = 0; b < 2; ++b) wmma::fill_fragment(acc[a][b], 0.0f);
    const int xr = tid % W2_RB, sub = tid / W2_RB;
    __half* xrow = xs + xr * W2_LD + 32 * sub;
    const uint8_t* rawrow = reinterpret_cast<const uint8_t*>(raw + xr * tr::segw_s);

    for (int rs = 0; rs < nrs; ++rs) {
        const uint8_t* rr = rawrow + ((rs * tr::raw_b) & 3);
#pragma unroll
        for (int h = 0; h < NSUB; ++h) {
            const int k0 = (rs * NSUB + h) * W2_KT;
            if constexpr (TY == 20) w2_dq_iq4_nl(rr + 18 * (2 * h + sub), xrow, reinterpret_cast<const half2*>(tab));
            else w2_dq_iq2_s(rr, 2 * h + sub, xrow, tab);
#pragma unroll
            for (int u = 0; u < 2; ++u) *reinterpret_cast<uint4*>(ys + (yc + 32 * u) * W2_LD + 8 * yq) = Yr[u];
            __syncthreads();
            if (k0 + W2_KT < K) load_y(k0 + W2_KT);
            if (wc * 32 < ncol) {                                // warp-uniform: sorted rows past the expert's skip their mma
#pragma unroll
                for (int kk = 0; kk < W2_KT; kk += 16) {
                    wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a[2];
                    wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b[2];
#pragma unroll
                    for (int f = 0; f < 2; ++f) {
                        wmma::load_matrix_sync(a[f], ys + (wc * 32 + f * 16) * W2_LD + kk, W2_LD);
                        wmma::load_matrix_sync(b[f], xs + (wr * 32 + f * 16) * W2_LD + kk, W2_LD);
                    }
#pragma unroll
                    for (int fa = 0; fa < 2; ++fa) {
                        if (wc * 32 + fa * 16 >= ncol) break;
#pragma unroll
                        for (int fb = 0; fb < 2; ++fb) wmma::mma_sync(acc[fa][fb], a[fa], b[fb], acc[fa][fb]);
                    }
                }
            }
            if (h == NSUB - 1 && rs + 1 < nrs) {                 // nobody reads raw between the barrier above and the one below
                w2_raw_st<TY>(R, raw, tid);
                if (rs + 2 < nrs) w2_raw_ld<TY>(R, xb, row_bytes, rs + 2, tid);
            }
            __syncthreads();
        }
    }
    // full 16-row tiles straight to Y; the expert's last partial one through the warp's 16 x 16 scratch (ys is free now)
    float* scr = reinterpret_cast<float*>(ys) + warp * 256;
#pragma unroll
    for (int fa = 0; fa < 2; ++fa) {
        const int t0 = wc * 32 + fa * 16;
        if (t0 >= ncol) break;
#pragma unroll
        for (int fb = 0; fb < 2; ++fb) {
            const int nb = n0 + wr * 32 + fb * 16;
            if (t0 + 16 <= ncol) {
                wmma::store_matrix_sync(Y + (size_t) (c0 + t0) * ldy + nb, acc[fa][fb], ldy, wmma::mem_row_major);
            } else {
                wmma::store_matrix_sync(scr, acc[fa][fb], 16, wmma::mem_row_major);
                __syncwarp();
                for (int i = lane; i < 256; i += 32)
                    if (t0 + i / 16 < ncol) Y[(size_t) (c0 + t0 + i / 16) * ldy + nb + i % 16] = scr[i];
                __syncwarp();
            }
        }
    }
#endif
}

bool w2_on() {
    static const bool v = [] { const char* e = std::getenv("STRATA_PF_WMMA2"); return e && e[0] == '1'; }();
    return v;
}
}  // namespace

bool gemm_iq_f16_grouped(int ty, const void* W, size_t expert_bytes, int n_out, int K, const void* X, int ldx,
                         const int32_t* bounds, int n_experts, int max_rows, float* Y, int ldy, void* stream) {
    if (n_out % WG_BN != 0 || n_experts <= 0 || max_rows <= 0 || ldy % 4 != 0) return false;
    {   // the tiles are tensor-core kernels: a pre-Volta card has no body for them (the sm_60 pass compiles them empty)
        int cur = 0, major = 0;
        if (cudaGetDevice(&cur) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, cur) != cudaSuccess ||
            major < 7)
            return false;
    }
    // STRATA_PF_WMMA2=1 (opt-in): IQ2_S gate/up and IQ4_NL down through gemm_iq_f16_w2_kernel (above)
    if (w2_on() && n_out % W2_RB == 0 && ldx % 8 == 0 && ldy % 8 == 0 && (uintptr_t) X % 16 == 0 && (uintptr_t) Y % 32 == 0 &&
        (uintptr_t) W % 4 == 0 && expert_bytes % 4 == 0 && ((ty == 22 && K % 512 == 0) || (ty == 20 && K % 128 == 0))) {
        const size_t rb = iq_row_bytes(ty, K);
        const int ch = (max_rows + W2_CB - 1) / W2_CB;
        if (rb % 4 == 0 && (long long) n_experts * ch <= 65535) {
            const dim3 grid2((unsigned) (n_out / W2_RB), (unsigned) (n_experts * ch));
            cudaStream_t s2 = (cudaStream_t) stream;
            if (ty == 22)
                gemm_iq_f16_w2_kernel<22><<<grid2, W2_NT, 0, s2>>>((const uint8_t*) W, expert_bytes, rb, K, (const __half*) X, ldx, bounds, ch, Y, ldy);
            else
                gemm_iq_f16_w2_kernel<20><<<grid2, W2_NT, 0, s2>>>((const uint8_t*) W, expert_bytes, rb, K, (const __half*) X, ldx, bounds, ch, Y, ldy);
            return cudaGetLastError() == cudaSuccess;
        }
    }
    const bool q20 = ty == 42;
    const bool nl = ty == 20 && K % 256 != 0;   // IQ4_NL down (K=640): there is no WK=256 path for this K
    if (q20 || nl ? K % 128 != 0 : (K % 256 != 0 || !is_iq(ty))) return false;
    const size_t row_bytes = iq_row_bytes(ty, K);
    const int mt = (max_rows + WG_MT * WG_BM - 1) / (WG_MT * WG_BM);   // row chunks per expert
    const dim3 grid((unsigned) (n_out / WG_BN), (unsigned) (n_experts * mt));
    cudaStream_t s = (cudaStream_t) stream;
    auto smem = [](int wk) { return (size_t) WG_BN * (wk + 8) * 2 + (size_t) WG_BM * (WG_XK + 8) * 2; };
    // the shared-memory attribute belongs to the current device, so it is set on each card: with one flag for the
    // process a layer split's second card launched without it and the prompt stopped ("the WMMA expert tiles could not launch")
    static bool attr[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (!attr[dev]) {
        cudaFuncSetAttribute(gemm_iq_f16_grouped_kernel<256, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem(256));
        cudaFuncSetAttribute(gemm_iq_f16_grouped_kernel<128, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem(128));
        cudaFuncSetAttribute(gemm_iq_f16_grouped_kernel<128, false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem(128));
        attr[dev] = true;
    }
    if (q20)
        gemm_iq_f16_grouped_kernel<128, true><<<grid, WG_THREADS, smem(128), s>>>(ty, (const uint8_t*) W, expert_bytes, row_bytes, K,
                                                                                 (const __half*) X, ldx, bounds, mt, Y, ldy);
    else if (nl)
        gemm_iq_f16_grouped_kernel<128, false, true><<<grid, WG_THREADS, smem(128), s>>>(ty, (const uint8_t*) W, expert_bytes, row_bytes, K,
                                                                                         (const __half*) X, ldx, bounds, mt, Y, ldy);
    else
        gemm_iq_f16_grouped_kernel<256, false><<<grid, WG_THREADS, smem(256), s>>>(ty, (const uint8_t*) W, expert_bytes, row_bytes, K,
                                                                                  (const __half*) X, ldx, bounds, mt, Y, ldy);
    return cudaGetLastError() == cudaSuccess;
}
}  // namespace strata::kernels
#else
namespace strata::kernels {
bool gemm_iq_f16_grouped(int, const void*, size_t, int, int, const void*, int, const int32_t*, int, int, float*, int, void*) {
    return false;
}
}  // namespace strata::kernels
#endif

#if defined(STRATA_MOE_PROVIDER) && STRATA_MOE_PROVIDER
#include "../../../backends/cuda/prepared_moe.hpp"
#define launch_routed launch_routed_stock_impl
#include "../../../backends/cuda/routed_launch.cuh"
#undef launch_routed

namespace strata::cuda_provider {
bool launch_routed(const PreparedRoutedOp& op, const kernels::NativeExpertLayout& L,
                   const unsigned long long* ptr, const int32_t* start, const int32_t* count,
                   const int32_t* dst, const int32_t* tok, int64_t cap, int64_t entries,
                   const void* x, void* scratch, float* out, void* stream, int64_t grid) {
#if !defined(__HIPCC__) && !defined(__HIP_PLATFORM_AMD__) && STRATA_EXP_LAYOUTS
    if (op.path == RoutedPath::nvfp4_subwarp_m8 &&
        op.gu_type == 40 && op.down_type == 40 &&
        L.gu_type == 40 && L.d_type == 40 && L.n_ff == 512 && L.n_embd == 2048 &&
        L.tail_off != 0 && !L.had_block && !L.gu_nib &&
        op.threads == 256 && grid == op.grid && grid >= 0 && (!grid || grid >= cap) && !op.streaming &&
        cap == op.capacity && entries == cap && cap > 0 &&
        ptr && start && count && dst && tok && x && scratch && out && stream) {
        using namespace strata::kernels;
        const auto s = static_cast<cudaStream_t>(stream);
        const auto* X = static_cast<const block_q8_1*>(x);
        const size_t stride = (size_t(entries) * L.n_ff * sizeof(float) + 255) & ~size_t(255);
        auto* hq = reinterpret_cast<block_q8_1*>(static_cast<uint8_t*>(scratch) + 3 * stride);
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
        if (iq_nvfp4_wide_tc_try(L, ptr, start, count, dst, tok, cap, entries, cap, X, hq, out, s)) {
            dispatch::kernel(dispatch::kExpert, 0, L.gu_type, (int) L.n_embd, (int) L.n_ff, L.d_type);
            dispatch::kernel(dispatch::kExpert, 2, L.gu_type, (int) L.n_embd, (int) L.n_ff, L.d_type);
            check("routed/nvfp4_wide_tc");
            return true;
        }
#endif
        if (iq_nvfp4_fused_gud_try(L, ptr, start, count, dst, tok, cap, entries, X, hq, out, s)) {
            dispatch::kernel(dispatch::kExpert, 0, L.gu_type, (int) L.n_embd, (int) L.n_ff, L.d_type);
            dispatch::kernel(dispatch::kExpert, 1, L.gu_type, (int) L.n_embd, (int) L.n_ff, L.d_type);
            check("routed/nvfp4_fused_gud");
            return true;
        }
        if (iq_nvfp4_fast_unpack_on()) {
            dispatch::kernel(dispatch::kExpert, 0, L.gu_type, (int) L.n_embd, (int) L.n_ff, L.d_type);
            const dim3 gg(16, unsigned(cap)), gd(32, unsigned(cap)), nt(256);
            const size_t sg = LDS_NT * 64 * sizeof(block_q8_1), sd = LDS_NT * 16 * sizeof(block_q8_1);
            const int32_t* index = nullptr;
            launch_pdl(native_gu_fused_kernel<40, 256, false, true, false, LDS_NT, 99999, true>,
                       gg, nt, sg, s, ptr, start, count, tok, X, L, hq, index);
            check("routed/nvfp4_gu");
            dispatch::kernel(dispatch::kExpert, 1, L.gu_type, (int) L.n_embd, (int) L.n_ff, L.d_type);
            launch_pdl(native_down_lds_kernel<40, 256, false, true, false, LDS_NT, false, 99999, false, true>,
                       gd, nt, sd, s, ptr, start, count, dst, hq, L, out, index);
            check("routed/down");
            return true;
        }
    }
#endif
    return launch_routed_stock_impl(op, L, ptr, start, count, dst, tok, cap, entries, x, scratch, out, stream, grid);
}
}  // namespace strata::cuda_provider
#endif
