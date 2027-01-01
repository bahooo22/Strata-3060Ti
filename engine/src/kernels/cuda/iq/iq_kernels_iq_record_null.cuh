// iq: iq_kernels_iq_record_null.cuh - iq_record_null

#pragma once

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
