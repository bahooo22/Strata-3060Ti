// src/nemotron/nemotron_gpu.cu - the first CUDA decode path for Nemotron 3.5 Lightning (see nemotron_gpu.hpp).
// The arithmetic matches the CPU reference (nemotron_forward.cpp); quantized matvecs use the strata_kernels
// native_mmvq family (IQ4_NL / IQ4_XS / Q8_0 via q8_1 activations), attention is three small kernels over an fp16
// K/V cache; Mamba-2 conv/scan and RMSNorm stay on the CPU.
#include "nemotron_gpu.hpp"
#include "nemotron_fa.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include <thread>
#include <mutex>
#include <condition_variable>

#include "nemotron_tensor.hpp"
#define STRATA_Q81_FASTMATH_DIV 1
#include "strata/kernels/q8_1_finite.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/kernels/dense_i8_tc.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/quant/types.hpp"

namespace strata::nemotron {

namespace {


void cu(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("nemotron gpu: ") + what + ": " + cudaGetErrorString(e));
}

// ---------------------------------------------------------------- sync-free phase profiler
// Phase boundaries are CUDA events on the compute stream; a sample is read only after its last event has
// completed, so profiling never forces a cudaStreamSynchronize and the measured run keeps the same host/GPU
// overlap as the plain run.  Durations come back in record order (g[i] = stream time, h[i] = host wall time
// between the same two boundaries).  Used by STRATA_NEMOTRON_PROF_MOE / PROF_MAMBA.
struct EvProf {
    static const int kMaxPh = 56;   // boundaries per sample: MoE needs 1 + 3 * 16 + 2
    static const int kSlots = 4;    // samples in flight before the profiler starts skipping

    cudaEvent_t ev[kSlots][kMaxPh];
    double hms[kSlots][kMaxPh];
    int nph[kSlots] = {0, 0, 0, 0};
    bool armed[kSlots] = {false, false, false, false};
    int next = 0, live = 0, made = 0;

    EvProf() { for (int s = 0; s < kSlots; ++s) for (int i = 0; i < kMaxPh; ++i) ev[s][i] = nullptr; }
    ~EvProf() {
        if (!made) return;
        for (int s = 0; s < kSlots; ++s)
            for (int i = 0; i < kMaxPh; ++i)
                if (ev[s][i]) cudaEventDestroy(ev[s][i]);
    }
    static double now_ms() {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    /// Starts a sample and records the first boundary; -1 when all slots are still in flight.
    int begin(cudaStream_t st) {
        if (!made) {
            for (int s = 0; s < kSlots; ++s)
                for (int i = 0; i < kMaxPh; ++i)
                    if (cudaEventCreateWithFlags(&ev[s][i], cudaEventDefault) != cudaSuccess) { cudaGetLastError(); return -1; }
            made = 1;
        }
        if (live >= kSlots || armed[next]) return -1;
        const int s = next;
        next = (next + 1) % kSlots;
        if (cudaEventRecord(ev[s][0], st) != cudaSuccess) { cudaGetLastError(); return -1; }
        hms[s][0] = now_ms();
        nph[s] = 1; armed[s] = true; ++live;
        return s;
    }
    void mark(int s, cudaStream_t st) {
        if (s < 0 || !armed[s] || nph[s] >= kMaxPh) return;
        const int i = nph[s];
        if (cudaEventRecord(ev[s][i], st) != cudaSuccess) { cudaGetLastError(); return; }
        hms[s][i] = now_ms();
        ++nph[s];
    }
    /// Hands every finished sample to f(gpu_ms, host_ms, n_durations) and releases its slot.
    template <class F>
    void drain(F f) {
        for (int s = 0; s < kSlots; ++s) {
            if (!armed[s] || nph[s] < 2) continue;
            if (cudaEventQuery(ev[s][nph[s] - 1]) != cudaSuccess) { cudaGetLastError(); continue; }
            double g[kMaxPh - 1], h[kMaxPh - 1];
            int n = nph[s] - 1;
            bool ok = true;
            for (int i = 0; i < n; ++i) {
                float ms = 0;
                if (cudaEventElapsedTime(&ms, ev[s][i], ev[s][i + 1]) != cudaSuccess) { cudaGetLastError(); ok = false; break; }
                g[i] = ms;
                h[i] = hms[s][i + 1] - hms[s][i];
            }
            armed[s] = false; --live;
            if (ok) f(g, h, n);
        }
    }
};

/// Host span accumulator for the staging profile: every call is free while the profile is off.
struct SpanTimer {
    const bool on;
    double t0, start;
    explicit SpanTimer(bool p) : on(p), t0(p ? EvProf::now_ms() : 0.0), start(t0) {}
    double stop() {
        if (!on) return 0.0;
        const double n = EvProf::now_ms();
        const double d = n - t0;
        t0 = n;
        return d;
    }
    double total() const { return on ? EvProf::now_ms() - start : 0.0; }
};

// the phase profile is the only reader of the staging timers, and PROF_NOSYNC asks for the unmeasured path
static bool stage_prof_on() {
    static const bool v = std::getenv("STRATA_NEMOTRON_PROF_MOE") != nullptr &&
                          std::getenv("STRATA_NEMOTRON_PROF_NOSYNC") == nullptr;
    return v;
}

// STRATA_NEMOTRON_NOSYNC_ROUTING=0 restores the blocking routing read-back and the shared chain after the groups
static bool route_async_on() {
    static const bool v = [] {
        const char* s = std::getenv("STRATA_NEMOTRON_NOSYNC_ROUTING");
        return !(s && std::atoi(s) == 0);
    }();
    return v;
}

// experts whose pinned staging runs ahead of the compute; STRATA_NEMOTRON_PREFETCH=0 restores the serial path
static int prefetch_depth() {
    static const int v = [] {
        const char* s = std::getenv("STRATA_NEMOTRON_PREFETCH");
        return s ? std::max(0, std::atoi(s)) : 8;
    }();
    return v;
}

// chunks a band holds in VRAM while the layers sweep it; STRATA_NEMOTRON_BAND=0 (default) keeps the
// chunk-sequential prefill, where every chunk re-reads the whole expert set over PCIe
static int band_chunks() {
    static const int v = [] {
        const char* s = std::getenv("STRATA_NEMOTRON_BAND");
        return s ? std::max(0, std::atoi(s)) : 0;
    }();
    return v;
}

// ---------------------------------------------------------------- kernels
__global__ void k_kv_store(const float* k, const float* v, __half* kc, __half* vc, int kv_dim) {
    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < kv_dim) {
        kc[i] = __float2half(k[i]);
        vc[i] = __float2half(v[i]);
    }
}

// batched: n tokens of kv_dim each -> one launch per layer instead of n
__global__ void k_kv_store_b(const float* k, const float* v, __half* kc, __half* vc, int kv_dim, int n) {
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t total = (size_t)n * (size_t)kv_dim;
    if (idx >= total) return;
    kc[idx] = __float2half(k[idx]);
    vc[idx] = __float2half(v[idx]);
}

__global__ void k_attn_scores(const float* q, const __half* kc, float* scores, int n_head, int kvh, int klen,
                              int n_pos, float scale) {
    const int h = blockIdx.x;
    const int t = blockIdx.y * blockDim.x + threadIdx.x;
    if (t >= n_pos) return;
    const int kv = h / (n_head / kvh);
    const float* qh = q + h * klen;
    const __half* kt = kc + ((size_t)t * kvh + kv) * klen;
    float s = 0.0f;
    for (int d = 0; d < klen; ++d) s += qh[d] * __half2float(kt[d]);
    scores[(size_t)h * n_pos + t] = s * scale;
}

__global__ void k_attn_softmax(float* scores, int n_pos, int n_head) {
    const int h = blockIdx.x;
    float* s = scores + (size_t)h * n_pos;
    __shared__ float red[256];
    const int tid = threadIdx.x;
    float mx = -INFINITY;
    for (int t = tid; t < n_pos; t += blockDim.x) mx = fmaxf(mx, s[t]);
    red[tid] = mx;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) red[tid] = fmaxf(red[tid], red[tid + off]);
        __syncthreads();
    }
    const float m = red[0];
    __syncthreads();
    float sum = 0.0f;
    for (int t = tid; t < n_pos; t += blockDim.x) {
        const float e = __expf(s[t] - m);
        s[t] = e;
        sum += e;
    }
    red[tid] = sum;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) red[tid] += red[tid + off];
        __syncthreads();
    }
    const float inv = 1.0f / red[0];
    __syncthreads();
    for (int t = tid; t < n_pos; t += blockDim.x) s[t] *= inv;
}

__global__ void k_attn_out(const float* scores, const __half* vc, float* out, int n_head, int kvh, int vlen, int n_pos) {
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    if (d >= vlen) return;
    const int kv = h / (n_head / kvh);
    const float* p = scores + (size_t)h * n_pos;
    const size_t stride = (size_t)kvh * vlen;
    const __half* v = vc + (size_t)kv * vlen + d;
    float acc = 0.0f;
    for (int t = 0; t < n_pos; ++t) acc += p[t] * __half2float(v[(size_t)t * stride]);
    out[h * vlen + d] = acc;
}

__global__ void k_relu_sqr(float* x, int n) {
    const int i = threadIdx.x + blockIdx.x * blockDim.x;
    if (i < n) {
        const float v = x[i];
        x[i] = v > 0.0f ? v * v : 0.0f;
    }
}

// ---- decode attention, split over the KV prefix
// The old per-token path read K/V with a stride of kv_dim halfs between neighbouring threads (no coalescing: the
// 200k prefix cost ~150 ms of a ~170 ms decode step). Here the prefix is split across blocks: a block (512
// threads = 16 warps) owns one kv head, warp g is query head g and its 32 lanes cover the 128 head_dim as 4
// contiguous values each, so a warp reads a full 256-byte K/V row coalesced. Online softmax per head; the
// partial (m, l, acc) are combined in a second kernel.
__global__ void k_decode_attn_split(const float* __restrict__ q, const __half* __restrict__ kc,
                                    const __half* __restrict__ vc, int kv_dim, int n_pos, int split, float scale,
                                    float* __restrict__ part_acc, float* __restrict__ part_m, float* __restrict__ part_l) {
    const int s = blockIdx.x, hkv = blockIdx.y;
    const int g = threadIdx.x >> 4, l = threadIdx.x & 15;   // 16 heads: a 16-lane sub-warp owns one head, 8 dims each
    const int h = hkv * 16 + g;
    const int d0 = l * 8;
    const float* qh = q + h * 128 + d0;
    float qv[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) qv[k] = qh[k];
    const int per = (n_pos + split - 1) / split;
    const int p0 = s * per;
    const int p1 = p0 + per < n_pos ? p0 + per : n_pos;
    float m = -INFINITY, lsum = 0.0f, ac[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) ac[k] = 0.0f;
    const int base = hkv * 128 + d0;
    int p = p0;
    // 4 positions per iteration (ILP 4 on the 4-step shuffle tree); 8 dims per lane = one 128-bit load per row
    for (; p + 3 < p1; p += 4) {
        float dv[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint4 ku = *reinterpret_cast<const uint4*>(kc + (size_t)(p + j) * kv_dim + base);
            const __half2* h2 = reinterpret_cast<const __half2*>(&ku);
            float acc_ = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __half22float2(h2[i]);
                acc_ += qv[2 * i] * f.x + qv[2 * i + 1] * f.y;
            }
            dv[j] = acc_;
        }
#pragma unroll
        for (int st_ = 8; st_ > 0; st_ >>= 1) {
            dv[0] += __shfl_xor_sync(0xffffffffu, dv[0], st_);
            dv[1] += __shfl_xor_sync(0xffffffffu, dv[1], st_);
            dv[2] += __shfl_xor_sync(0xffffffffu, dv[2], st_);
            dv[3] += __shfl_xor_sync(0xffffffffu, dv[3], st_);
        }
        dv[0] *= scale; dv[1] *= scale; dv[2] *= scale; dv[3] *= scale;
        const float mn = fmaxf(m, fmaxf(fmaxf(dv[0], dv[1]), fmaxf(dv[2], dv[3])));
        const float alpha = m == -INFINITY ? 0.0f : __expf(m - mn);
        const float e0 = __expf(dv[0] - mn), e1 = __expf(dv[1] - mn), e2 = __expf(dv[2] - mn), e3 = __expf(dv[3] - mn);
        lsum = lsum * alpha + (e0 + e1) + (e2 + e3);
        const float ev[4] = {e0, e1, e2, e3};
#pragma unroll
        for (int k = 0; k < 8; ++k) ac[k] *= alpha;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint4 vu = *reinterpret_cast<const uint4*>(vc + (size_t)(p + j) * kv_dim + base);
            const __half2* h2 = reinterpret_cast<const __half2*>(&vu);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float2 f = __half22float2(h2[i]);
                ac[2 * i] += ev[j] * f.x;
                ac[2 * i + 1] += ev[j] * f.y;
            }
        }
        m = mn;
    }
    for (; p < p1; ++p) {
        const uint4 ku = *reinterpret_cast<const uint4*>(kc + (size_t)p * kv_dim + base);
        const __half2* h2 = reinterpret_cast<const __half2*>(&ku);
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(h2[i]);
            dot += qv[2 * i] * f.x + qv[2 * i + 1] * f.y;
        }
        dot += __shfl_xor_sync(0xffffffffu, dot, 8);
        dot += __shfl_xor_sync(0xffffffffu, dot, 4);
        dot += __shfl_xor_sync(0xffffffffu, dot, 2);
        dot += __shfl_xor_sync(0xffffffffu, dot, 1);
        const float sc = dot * scale;
        const float mn = fmaxf(m, sc);
        const float alpha = m == -INFINITY ? 0.0f : __expf(m - mn);
        const float pv = __expf(sc - mn);
        lsum = lsum * alpha + pv;
        const uint4 vu = *reinterpret_cast<const uint4*>(vc + (size_t)p * kv_dim + base);
        const __half2* vh = reinterpret_cast<const __half2*>(&vu);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float2 f = __half22float2(vh[i]);
            ac[2 * i] = ac[2 * i] * alpha + pv * f.x;
            ac[2 * i + 1] = ac[2 * i + 1] * alpha + pv * f.y;
        }
        m = mn;
    }
    const size_t idx = (size_t)(s * (int)gridDim.y + hkv) * 16 + (size_t)g;
    float* pa = part_acc + idx * 128 + d0;
#pragma unroll
    for (int k = 0; k < 8; ++k) pa[k] = ac[k];
    if (l == 0) {
        part_m[idx] = m;
        part_l[idx] = lsum;
    }
}

__global__ void k_decode_attn_combine(const float* __restrict__ part_acc, const float* __restrict__ part_m,
                                      const float* __restrict__ part_l, int split, int kvh, float* __restrict__ out) {
    const int hkv = blockIdx.x;
    const int dim = threadIdx.x;   // 0..127
    for (int g = 0; g < 16; ++g) {
        const int h = hkv * 16 + g;
        float mx = -INFINITY;
        for (int s = 0; s < split; ++s) mx = fmaxf(mx, part_m[(size_t)(s * kvh + hkv) * 16 + g]);
        float l = 0.0f, acc = 0.0f;
        for (int s = 0; s < split; ++s) {
            const size_t idx = (size_t)(s * kvh + hkv) * 16 + g;
            const float w = __expf(part_m[idx] - mx);
            l += part_l[idx] * w;
            acc += w * part_acc[idx * 128 + dim];
        }
        out[h * 128 + dim] = acc / l;
    }
}

// Fused relu(x)^2 -> q8_1 (the same block layout and arithmetic as native_quantize_q8_1_kernel: one warp per
// 32-element block, warp max/sum via xor shfl, q8_1_finite/q8_1_quant/q8_1_ds; n must be a multiple of 32).
struct NemQ81 {
    __half2 ds;
    int8_t qs[32];
};
__device__ __forceinline__ float d_warp_sum(float x) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) x += __shfl_xor_sync(0xffffffffu, x, off, 32);
    return x;
}
__device__ __forceinline__ float d_warp_max(float x) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) x = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, off, 32));
    return x;
}
__launch_bounds__(256, 1)
__global__ void k_relu_sqr_quantize_q8_1(const float* x_, NemQ81* y_, int n) {
    const int i = int(blockIdx.x) * 256 + int(threadIdx.x);
    if (i >= n) return;
    const float x0 = x_[i];
    const float xi = x0 > 0.0f ? x0 * x0 : 0.0f;
    const float amax = d_warp_max(fabsf(xi));
    const float sum = d_warp_sum(xi);
    const float d = strata::kernels::q8_1_finite(amax / 127.0f);
    const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
    y_[i >> 5].qs[i & 31] = q;
    if ((i & 31) == 0) y_[i >> 5].ds = strata::kernels::q8_1_ds(d, sum);
}

__device__ __forceinline__ float d_silu(float x) { return x / (1.0f + __expf(-x)); }

// Mamba-2 step on the GPU: conv1d (kernel d_conv) + bias + SiLU, the per-head scalar-decay scan, and the
// silu(z) * y + grouped RMSNorm post-op.  Same arithmetic as the CPU reference (proj is the d_in_proj vector).
// MoE grouping: gather the q8_1 activation columns of the tokens that chose one expert, and scatter the
// weighted expert outputs back into the residual stream.
// Pack the visible prefix of K/V for the flash-attention kernel: it wants [kv head][position][head dim],
// while the context keeps them by position ([position][kv head][head dim]).
__global__ void k_pack_kv(const __half* src, __half* dst, int kv_dim, int HKV, int HD, int P) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int d = idx % HD;
    const int j = (idx / HD) % P;
    const int kvh = idx / (HD * P);
    if (kvh >= HKV) return;
    // the visible prefix starts at position 0, so the source is read from the first position
    dst[idx] = src[(size_t)j * (size_t)kv_dim + (size_t)kvh * (size_t)HD + (size_t)d];
}

__global__ void k_f32_to_f16(const float* src, __half* dst, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = __float2half(src[i]);
}

// Flash-attention for the batched prefill (FP32): a block keeps 16 query tokens, every thread owns one key and
// walks the visible prefix, so the K/V pages are read once per 16 queries instead of once per query.
#define FA_TT 16
#define FA_KB 128
#define FA_HD 128
#define FA_VD 128
__global__ void k_fa_batched(const float* __restrict__ q, const __half* __restrict__ kc, const __half* __restrict__ vc,
                             float* __restrict__ out, int T, int P, int p0, int H, int HD, int VD, int kv_dim, int kvh,
                             float scale) {
    const int h = blockIdx.x;
    const int i0 = blockIdx.y * FA_TT;
    const int tid = threadIdx.x;
    __shared__ float sq[FA_TT][FA_HD];
    __shared__ float sp[FA_TT][FA_KB];
    __shared__ float so[FA_TT][FA_VD];
    __shared__ float sm[FA_TT], sl[FA_TT];

    for (int idx = tid; idx < FA_TT * FA_HD; idx += blockDim.x) {
        const int t = idx / FA_HD, c = idx % FA_HD;
        const int i = i0 + t;
        sq[t][c] = (i < T) ? q[((size_t)i * H + h) * HD + c] : 0.0f;
    }
    if (tid < FA_TT) { sm[tid] = -INFINITY; sl[tid] = 0.0f; }
    __syncthreads();

    for (int j0 = 0; j0 < P; j0 += FA_KB) {
        const int j = j0 + tid;
        float acc[FA_TT];
#pragma unroll
        for (int t = 0; t < FA_TT; ++t) acc[t] = 0.0f;
        if (j < P) {
            const __half* krow = kc + (size_t)j * (size_t)kv_dim + (size_t)kvh * (size_t)HD;
            for (int c = 0; c < HD; ++c) {
                const float kv = __half2float(krow[c]);
#pragma unroll
                for (int t = 0; t < FA_TT; ++t) acc[t] += sq[t][c] * kv;
            }
        }
#pragma unroll
        for (int t = 0; t < FA_TT; ++t) {
            const int i = i0 + t;
            const bool vis = (i < T) && (j <= p0 + i);
            sp[t][tid] = (j < P && vis) ? acc[t] * scale : -INFINITY;
        }
        __syncthreads();

        for (int t = tid; t < FA_TT; t += blockDim.x) {
            float m = -INFINITY;
            for (int c = 0; c < FA_KB; ++c) {
                const int j = j0 + c;
                if (j < P && sp[t][c] > m) m = sp[t][c];
            }
            float sum = 0.0f;
            const float m_new = fmaxf(sm[t], m);
            if (m_new > -INFINITY) {
                const float corr = (sm[t] > -INFINITY) ? __expf(sm[t] - m_new) : 0.0f;
                for (int c = 0; c < FA_KB; ++c) {
                    const int j = j0 + c;
                    if (j < P) {
                        const float p = __expf(sp[t][c] - m_new);
                        sp[t][c] = p;
                        sum += p;
                    }
                }
                sl[t] = sl[t] * corr + sum;
            }
            sm[t] = m_new;
        }
        __syncthreads();

        if (j < P) {
            const __half* vrow = vc + (size_t)j * (size_t)kv_dim + (size_t)kvh * (size_t)VD;
            for (int c = 0; c < VD; ++c) {
                const float vv = __half2float(vrow[c]);
#pragma unroll
                for (int t = 0; t < FA_TT; ++t) so[t][c] += sp[t][tid] * vv;
            }
        }
        __syncthreads();
    }

    for (int idx = tid; idx < FA_TT * FA_VD; idx += blockDim.x) {
        const int t = idx / FA_VD, c = idx % FA_VD;
        const int i = i0 + t;
        if (i < T) out[((size_t)i * H + h) * VD + c] = (sl[t] > 0.0f) ? so[t][c] / sl[t] : 0.0f;
    }
}

// One block gathers one 256-byte column window of one grouped row. The row index goes through blockIdx.x
// because gridDim.y caps at 65535: a batch above 10922 rows x used silently fails to launch, and an
// unlaunched gather leaves d_gxq holding the previous layer's columns instead of reporting an error.
__global__ void k_gather_cols(const uint8_t* src, uint8_t* dst, const int* tok, int n_pairs, int colbytes, int blocks_per_row) {
    const int r = blockIdx.x / blocks_per_row;
    if (r >= n_pairs) return;
    const int b = (blockIdx.x - r * blocks_per_row) * blockDim.x + threadIdx.x;
    if (b >= colbytes) return;
    dst[(size_t)r * (size_t)colbytes + b] = src[(size_t)tok[r] * (size_t)colbytes + b];
}

// Add the grouped expert outputs into the residual stream: one thread per (token, column), the token's
// `used` contributions come from the grouped rows listed in `inv` (original pair -> grouped row).
__global__ void k_moe_group_accum(const float* Y, const int* inv, const float* w, float* X, int used, int e) {
    const int row = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= e) return;
    float acc = 0.0f;
    for (int j = 0; j < used; ++j) {
        const int r = inv[(size_t)row * (size_t)used + (size_t)j];
        acc += w[(size_t)row * (size_t)used + (size_t)j] * Y[(size_t)r * (size_t)e + (size_t)i];
    }
    X[(size_t)row * (size_t)e + (size_t)i] += acc;
}

// Copy the grouped expert outputs back into the original (token, top-k) pair order (kept for the old path).
__global__ void k_group_rows_to_pairs(const float* src, const int* old_pos, float* dst, int n_pairs, int e) {
    const int r = blockIdx.y;
    if (r >= n_pairs) return;
    const int p = old_pos[r];
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= e) return;
    dst[(size_t)p * (size_t)e + (size_t)i] = src[(size_t)r * (size_t)e + (size_t)i];
}

__global__ void k_mamba_conv(const float* proj, const float* cw, const float* cb, float* state, float* xbc,
                             int d_inner, int conv_dim, int d_conv) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    float acc = cb[c];
    for (int k = 0; k < d_conv - 1; ++k) acc += state[k * conv_dim + c] * cw[c * d_conv + k];
    const float cur = proj[d_inner + c];
    acc += cur * cw[c * d_conv + (d_conv - 1)];
    for (int k = 0; k + 1 < d_conv - 1; ++k) state[k * conv_dim + c] = state[(k + 1) * conv_dim + c];
    state[(d_conv - 2) * conv_dim + c] = cur;
    xbc[c] = d_silu(acc);
}

__global__ void k_mamba_scan(const float* proj, const float* xbc, const float* dt_b, const float* A, const float* D,
                             float* ss, float* yraw, int n_head, int head_dim, int d_state, int n_group, int dt_off,
                             int b_base, int c_base) {
    const int h = blockIdx.x;
    const int d = threadIdx.x;
    if (d >= head_dim) return;
    const float dt = proj[dt_off + h] + dt_b[h];
    const float dt_sp = dt > 20.0f ? dt : log1pf(__expf(dt));
    const float dA = __expf(dt_sp * A[h]);
    const int grp = h / (n_head / n_group);
    const float* B = xbc + b_base + grp * d_state;
    const float* C = xbc + c_base + grp * d_state;
    const int i = h * head_dim + d;
    const float x = xbc[i];
    const float xd = x * dt_sp;
    float* row = ss + (size_t)i * d_state;
    float sum = 0.0f;
    for (int s = 0; s < d_state; ++s) {
        const float v = row[s] * dA + xd * B[s];
        row[s] = v;
        sum += v * C[s];
    }
    yraw[i] = sum + x * D[h];
}

// batched Mamba-2: one call per layer over n tokens — conv walks the tokens inside the block (state is sequential),
// the scan keeps one block per head and loops over tokens, the norm is one block per (group, token).
__global__ void k_mamba_conv_b(const float* projb, const float* cw, const float* cb, float* state, float* xbcb, int n_tok,
                               int d_inner, int conv_dim, int d_conv, int d_in_proj) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= conv_dim) return;
    if (d_conv == 4) {
        // the 3-tap shift register stays in registers (the generic loop re-reads it from global every token)
        const float w0 = cw[c * 4 + 0], w1 = cw[c * 4 + 1], w2 = cw[c * 4 + 2], w3 = cw[c * 4 + 3];
        float s0 = state[0 * conv_dim + c], s1 = state[1 * conv_dim + c], s2 = state[2 * conv_dim + c];
        const float b0 = cb[c];
        for (int t = 0; t < n_tok; ++t) {
            const float cur = projb[(size_t)t * d_in_proj + d_inner + c];
            const float acc = b0 + s0 * w0 + s1 * w1 + s2 * w2 + cur * w3;
            xbcb[(size_t)t * conv_dim + c] = d_silu(acc);
            s0 = s1; s1 = s2; s2 = cur;
        }
        state[0 * conv_dim + c] = s0;
        state[1 * conv_dim + c] = s1;
        state[2 * conv_dim + c] = s2;
        return;
    }
    for (int t = 0; t < n_tok; ++t) {
        const float* proj = projb + (size_t)t * d_in_proj;
        float acc = cb[c];
        for (int k = 0; k < d_conv - 1; ++k) acc += state[k * conv_dim + c] * cw[c * d_conv + k];
        const float cur = proj[d_inner + c];
        acc += cur * cw[c * d_conv + (d_conv - 1)];
        for (int k = 0; k + 1 < d_conv - 1; ++k) state[k * conv_dim + c] = state[(k + 1) * conv_dim + c];
        state[(d_conv - 2) * conv_dim + c] = cur;
        xbcb[(size_t)t * conv_dim + c] = d_silu(acc);
    }
}

// The state scan: 4 threads share one (head, dim) row, each owning a quarter of the d_state entries in
// registers; the sum over the state is reduced across the quad with two shuffles.
__global__ void k_mamba_scan_b(const float* projb, const float* xbcb, const float* dt_b, const float* A, const float* D,
                               float* ss, float* yrawb, int n_tok, int n_head, int head_dim, int d_state, int n_group,
                               int dt_off, int b_base, int c_base, int d_in_proj, int conv_dim) {
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int d = tid >> 4, p = tid & 15;
    if (d >= head_dim) return;
    const int grp = h / (n_head / n_group);
    const int i = h * head_dim + d;
    float* row = ss + (size_t)i * d_state;
    const int SB = d_state >> 4;
    float st[64];
    for (int c = 0; c < SB; ++c) st[c] = row[p * SB + c];
    const float Ah = A[h], Dh = D[h];
    for (int t = 0; t < n_tok; ++t) {
        const float* proj = projb + (size_t)t * d_in_proj;
        const float* xbc = xbcb + (size_t)t * conv_dim;
        const float dt = proj[dt_off + h] + dt_b[h];
        const float dt_sp = dt > 20.0f ? dt : log1pf(__expf(dt));
        const float dA = __expf(dt_sp * Ah);
        const float* B = xbc + b_base + grp * d_state + p * SB;
        const float* C = xbc + c_base + grp * d_state + p * SB;
        const float x = xbc[i];
        const float xd = x * dt_sp;
        float sum = 0.0f;
        for (int c = 0; c < SB; ++c) {
            const float v = st[c] * dA + xd * B[c];
            st[c] = v;
            sum += v * C[c];
        }
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        sum += __shfl_xor_sync(0xffffffffu, sum, 4);
        sum += __shfl_xor_sync(0xffffffffu, sum, 8);
        if (p == 0) yrawb[(size_t)t * (n_head * head_dim) + i] = sum + x * Dh;
    }
    for (int c = 0; c < SB; ++c) row[p * SB + c] = st[c];
}

// d_state = 128 fast path: 8 threads per (head, dim) row, each owns 16 state entries in registers (the generic
// kernel above keeps st[] in local memory because SB is a runtime value), 512 threads per block so that the 64
// heads of the 8192-token prefill fit one wave on the 38 SMs instead of two.
__global__ void k_mamba_scan_b_128(const float* projb, const float* xbcb, const float* dt_b, const float* A, const float* D,
                                   float* ss, float* yrawb, int n_tok, int n_head, int head_dim, int n_group,
                                   int dt_off, int b_base, int c_base, int d_in_proj, int conv_dim) {
    constexpr int SB = 16, PP = 8;
    const int h = blockIdx.x;
    const int tid = threadIdx.x;
    const int d = tid >> 3, p = tid & 7;
    if (d >= head_dim) return;
    const int grp = h / (n_head / n_group);
    const int i = h * head_dim + d;
    float* row = ss + (size_t)i * 128;
    float st[SB];
#pragma unroll
    for (int c = 0; c < SB; ++c) st[c] = row[p * SB + c];
    const float Ah = A[h], Dh = D[h];
    for (int t = 0; t < n_tok; ++t) {
        const float* proj = projb + (size_t)t * d_in_proj;
        const float* xbc = xbcb + (size_t)t * conv_dim;
        // dt_sp (log1pf = ~50 instructions) belongs to the head, not to the lane: one lane per 8-group computes
        // it and broadcasts it; the other 7 lanes only get the shuffle
        float dt_sp = 0.0f;
        if (p == 0) {
            const float dt = proj[dt_off + h] + dt_b[h];
            dt_sp = dt > 20.0f ? dt : log1pf(__expf(dt));
        }
        dt_sp = __shfl_sync(0xffffffffu, dt_sp, (tid & 31) & ~7);
        const float dA = __expf(dt_sp * Ah);
        const float* B = xbc + b_base + grp * 128 + p * SB;
        const float* C = xbc + c_base + grp * 128 + p * SB;
        const float x = xbc[i];
        const float xd = x * dt_sp;
        // the partial sums keep the generic kernel's association: this thread holds what used to be lanes 2p and
        // 2p+1 (8 entries each); summing them as lo+hi and reducing 8 lanes with xor 1,2,4 reproduces the old
        // 16-lane xor 1,2,4,8 tree bit for bit
        float lo = 0.0f, hi = 0.0f;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const float v = st[c] * dA + xd * B[c];
            st[c] = v;
            lo += v * C[c];
        }
#pragma unroll
        for (int c = 8; c < 16; ++c) {
            const float v = st[c] * dA + xd * B[c];
            st[c] = v;
            hi += v * C[c];
        }
        float sum = lo + hi;
        sum += __shfl_xor_sync(0xffffffffu, sum, 1);
        sum += __shfl_xor_sync(0xffffffffu, sum, 2);
        sum += __shfl_xor_sync(0xffffffffu, sum, 4);
        if (p == 0) yrawb[(size_t)t * (n_head * head_dim) + i] = sum + x * Dh;
    }
#pragma unroll
    for (int c = 0; c < SB; ++c) row[p * SB + c] = st[c];
}

__global__ void k_mamba_norm_b(const float* projb, const float* yrawb, const float* nw, float* outb, int n_tok,
                               int d_inner, int gs, float eps, int d_in_proj) {
    const int grp = blockIdx.x;
    const int row = blockIdx.y;
    const int j = threadIdx.x;
    const int i = grp * gs + j;
    const float v = d_silu(projb[(size_t)row * d_in_proj + i]) * yrawb[(size_t)row * d_inner + i];
    __shared__ float red[1024];
    red[j] = v * v;
    __syncthreads();
    for (int off = (gs >> 1); off > 0; off >>= 1) {
        if (j < off) red[j] += red[j + off];
        __syncthreads();
    }
    const float inv = rsqrtf(red[0] / (float)gs + eps);
    outb[(size_t)row * d_inner + i] = v * inv * nw[i];
}

__global__ void k_mamba_norm(const float* proj, const float* yraw, const float* nw, float* out, int gs, float eps) {
    const int grp = blockIdx.x;
    const int j = threadIdx.x;
    const int i = grp * gs + j;
    const float v = d_silu(proj[i]) * yraw[i];
    __shared__ float red[1024];
    red[j] = v * v;
    __syncthreads();
    for (int off = (gs >> 1); off > 0; off >>= 1) {
        if (j < off) red[j] += red[j + off];
        __syncthreads();
    }
    const float inv = rsqrtf(red[0] / (float)gs + eps);
    out[i] = v * inv * nw[i];
}

// ---- whole-layer device path: rmsnorm, F32 gate, top-k router, MoE accumulation
__global__ void k_rmsnorm_rows(const float* X, const float* w, float* Y, int n, float eps) {
    const int row = blockIdx.x;
    const float* x = X + (size_t)row * n;
    float* y = Y + (size_t)row * n;
    __shared__ float red[256];
    const int t = threadIdx.x;
    float ss = 0.0f;
    for (int i = t; i < n; i += blockDim.x) {
        const float v = x[i];
        ss += v * v;
    }
    red[t] = ss;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (t < off) red[t] += red[t + off];
        __syncthreads();
    }
    const float inv = rsqrtf(red[0] / (float)n + eps);
    for (int i = t; i < n; i += blockDim.x) y[i] = x[i] * inv * w[i];
}

__global__ void k_add_dev(float* x, const float* y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

// one block per expert row; threads walk n_in coalesced, then a shared-memory sum
__global__ void k_gate_f32(const float* w, const float* x, float* y, int n_in, int n_out) {
    const int r = blockIdx.x;
    if (r >= n_out) return;
    const float* row = w + (size_t)r * n_in;
    float s = 0.0f;
    for (int j = threadIdx.x; j < n_in; j += blockDim.x) s += row[j] * x[j];
    __shared__ float red[256];
    red[threadIdx.x] = s;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) red[threadIdx.x] += red[threadIdx.x + off];
        __syncthreads();
    }
    if (threadIdx.x == 0) y[r] = red[0];
}

// sigmoid gating, selection bias, top-`used` by the biased probabilities, weights = probs[sel] / sum * scale
__global__ void k_moe_topk(const float* logits_all, const float* bias, int* idx_all, float* w_all, int n_exp, int used,
                           float wscale, int wnorm) {
    __shared__ float probs[256];
    __shared__ float sel[256];
    __shared__ float bval[256];
    __shared__ int bidx[256];
    const int r0 = blockIdx.x;
    const float* logits = logits_all + (size_t)r0 * n_exp;
    int* idx_out = idx_all + (size_t)r0 * used;
    float* w_out = w_all + (size_t)r0 * used;
    const int i = threadIdx.x;
    if (i < n_exp) {
        const float l = logits[i];
        const float p = 1.0f / (1.0f + __expf(-l));
        probs[i] = p;
        sel[i] = p + bias[i];
    }
    __syncthreads();
    for (int k = 0; k < used; ++k) {
        float best = -1e30f;
        int bi = 0;
        if (i < n_exp && sel[i] > best) {
            best = sel[i];
            bi = i;
        }
        bval[i] = best;
        bidx[i] = bi;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (i < off && bval[i + off] > bval[i]) {
                bval[i] = bval[i + off];
                bidx[i] = bidx[i + off];
            }
            __syncthreads();
        }
        const int ex = bidx[0];
        if (i == 0) {
            idx_out[k] = ex;
            w_out[k] = probs[ex];
        }
        __syncthreads();
        if (i == ex) sel[i] = -1e30f;
        __syncthreads();
    }
    if (i == 0) {
        float s = 0.0f;
        for (int k = 0; k < used; ++k) s += w_out[k];
        if (wnorm) {
            if (s < 6.103515625e-5f) s = 6.103515625e-5f;
        } else {
            s = 1.0f;
        }
        for (int k = 0; k < used; ++k) w_out[k] = w_out[k] * wscale / s;
    }
}

__global__ void k_moe_accum(const float* rows, const float* w, float* x, int used, int e) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= e) return;
    float v = rows[(size_t)used * (size_t)e + i];
    for (int k = 0; k < used; ++k) v += w[k] * rows[(size_t)k * (size_t)e + i];
    x[i] += v;
}

// ---- batched prefill (up to 8 tokens): grid.y = token row
__global__ void k_gate_f32_b(const float* w, const float* X, float* Y, int n_in, int n_out) {
    const int r = blockIdx.x, i = blockIdx.y;
    const float* row = w + (size_t)r * n_in;
    const float* x = X + (size_t)i * n_in;
    float s = 0.0f;
    for (int j = threadIdx.x; j < n_in; j += blockDim.x) s += row[j] * x[j];
    __shared__ float red[256];
    red[threadIdx.x] = s;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (threadIdx.x < off) red[threadIdx.x] += red[threadIdx.x + off];
        __syncthreads();
    }
    if (threadIdx.x == 0) Y[(size_t)i * n_out + r] = red[0];
}

__global__ void k_moe_accum_b(const float* sh, const float* ex, const float* w, float* X, int used, int e) {
    const int row = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= e) return;
    float v = sh[(size_t)row * e + i];
    for (int k = 0; k < used; ++k) v += w[(size_t)row * used + k] * ex[((size_t)row * used + k) * (size_t)e + i];
    X[(size_t)row * e + i] += v;
}

}  // namespace

// ---------------------------------------------------------------- Impl
struct GpuForward::Impl {
    struct Mat {
        const void* w = nullptr;
        int type = 0;
        int n_in = 0;
        int n_out = 0;
    };
    struct Layer {
        Mat ssm_in, ssm_out;
        Mat aq, ak, av, ao;
        Mat up_shexp, down_shexp;
        int mamba_slot = -1;
        int attn_slot = -1;
        // mamba-2 parameters and state in VRAM
        float *cw = nullptr, *cb = nullptr, *dt_b = nullptr, *A = nullptr, *D = nullptr, *nw = nullptr;
        float *conv_st = nullptr, *ssm_st = nullptr;
        // device-resident layer path: attn_norm (all layers), MoE gate + selection bias (MoE layers), F32 in VRAM
        float *norm = nullptr, *gate = nullptr, *gbias = nullptr;
        bool expert_pinned = false;   // the layer's expert tensors are registered host memory (direct H2D DMA)
    };

    const Geometry* g = nullptr;
    const Weights* w = nullptr;
    const GgufFile* f = nullptr;
    int64_t max_ctx = 0;
    int64_t pos = 0;
    cudaStream_t st = nullptr;

    std::vector<Layer> layers;
    Mat head;                 // lm_head in VRAM (Q8_0)
    Matrix embed_cpu;         // token_embd (host dequant_row)

    // device scratch
    float* d_x = nullptr;     // n_embd (max n_in)
    void* d_xq = nullptr;     // q8_1 blocks for n_embd / d_inner
    void* d_xq2 = nullptr;    // q8_1 blocks for expert ff / shared_ff / d_inner
    float* d_y = nullptr;     // max n_out (n_vocab)
    float* d_ff = nullptr;    // expert ff / shared_ff scratch
    float* d_q = nullptr;     // n_head * klen
    float* d_k = nullptr;     // kv_dim
    float* d_v = nullptr;     // kv_dim
    float* d_attn = nullptr;  // n_head * vlen
    float* d_scores = nullptr; // n_head * max_ctx
    float *d_dec_acc = nullptr, *d_dec_m = nullptr, *d_dec_l = nullptr;  // decode attention partials (split-KV)
    float* d_moe_out = nullptr; // 8 * n_embd (one row per active expert + shared)
    float *d_proj = nullptr, *d_xbc = nullptr, *d_yraw = nullptr, *d_ynorm = nullptr;
    float *d_xn = nullptr, *d_outnorm = nullptr, *d_router = nullptr;
    int* d_idx = nullptr;
    float* d_w = nullptr;
    std::vector<int> idx_host;

    // batched prefill buffers (up to kMaxBatch tokens)
    static constexpr int kMaxBatch = 32768;
    int batch_cap = kMaxBatch;
    float *d_xb = nullptr, *d_xnb = nullptr, *d_xqb = nullptr, *d_xq2b = nullptr;
    // MoE grouping buffers: per (token, expert) pair rows of the gathered q8_1 columns and of the expert outputs
    uint8_t* d_gxq = nullptr;     // n_pairs x (e/32*36)  q8_1 columns
    uint8_t* d_gxq2 = nullptr;    // n_pairs x (ff/32*36) q8_1 columns
    float* d_gff = nullptr;       // n_pairs x ff
    float* d_ge = nullptr;        // n_pairs x e
    int* d_list_tok = nullptr;
    int* d_old_pos = nullptr;
    int* d_inv_pair = nullptr;     // n_pairs: the original (token, top-k) pair index of every grouped row
    float *d_projb = nullptr, *d_ynormb = nullptr, *d_yb = nullptr, *d_xbcm = nullptr;
    float *d_qb = nullptr, *d_kb = nullptr, *d_vb = nullptr, *d_attnb = nullptr;
    float *d_routerb = nullptr, *d_wb = nullptr;
    int* d_idxb = nullptr;
    float *d_ffb = nullptr, *d_moesb = nullptr;
    std::vector<int> idx_host_b;
    std::vector<int> list_tok, old_pos, inv_pair;
    // Pinned routing read-back: with pageable vectors the D2H of the expert ids and the H2D of the grouping block
    // the host, so the GPU has nothing queued while the counting sort runs. The side stream lets the host wait for
    // the routing alone, not for the compute stream behind it.
    int *idx_pin = nullptr, *list_pin = nullptr, *old_pin = nullptr, *inv_pin = nullptr;
    size_t pin_pairs = 0;
    cudaStream_t st_route = nullptr;
    cudaEvent_t route_ev = nullptr, route_d2h = nullptr;

    void route_pins(int64_t pairs) {
        if (pairs <= 0 || (size_t)pairs <= pin_pairs) return;
        const size_t want = (size_t)pairs + (size_t)pairs / 4 + 4096;
        if (!st_route) cu(cudaStreamCreateWithFlags(&st_route, cudaStreamNonBlocking), "st_route");
        if (!route_ev) cu(cudaEventCreateWithFlags(&route_ev, cudaEventDisableTiming), "route_ev");
        if (!route_d2h) cu(cudaEventCreateWithFlags(&route_d2h, cudaEventDisableTiming), "route_d2h");
        int *ip = nullptr, *lp = nullptr, *op = nullptr, *vp = nullptr;
        cu(cudaMallocHost((void**)&ip, want * sizeof(int)), "idx_pin");
        cu(cudaMallocHost((void**)&lp, want * sizeof(int)), "list_pin");
        cu(cudaMallocHost((void**)&op, want * sizeof(int)), "old_pin");
        cu(cudaMallocHost((void**)&vp, want * sizeof(int)), "inv_pin");
        if (idx_pin) cudaFreeHost(idx_pin);
        if (list_pin) cudaFreeHost(list_pin);
        if (old_pin) cudaFreeHost(old_pin);
        if (inv_pin) cudaFreeHost(inv_pin);
        idx_pin = ip; list_pin = lp; old_pin = op; inv_pin = vp; pin_pairs = want;
    }
    bool route_ready() const { return route_async_on() && idx_pin != nullptr && st_route != nullptr; }

    std::vector<int> moe_il;             // the MoE layers, in order

    // pinned staging ring for the expert uploads (host memcpy -> pinned -> H2D DMA)
    static constexpr int kStage = 64;   // deep ring: the host never waits for the previous slot uploads
    uint8_t* h_stage[kStage] = {};
    cudaEvent_t stage_ev[kStage] = {};
    int stage_next = 0;
    cudaStream_t st_copy = nullptr;      // the uploads run here, the compute waits for them
    static constexpr int kCopyWorkers = 4;  // up and down are each halved across 4 threads
    std::thread copy_workers[kCopyWorkers];
    std::mutex copy_mu;
    std::condition_variable copy_cv;
    // one job stages one expert: worker w copies segment w, and every worker walks the jobs in publication order,
    // so the copies of the next experts are already running while the GPU still chews on the current one
    struct StageJob { uint8_t* dst[kCopyWorkers]; const uint8_t* src[kCopyWorkers]; size_t sz[kCopyWorkers]; int ring; };
    static constexpr int kStageJobs = 128;   // bounded by the staging ring depth, this only wraps the queue
    StageJob stage_jobs[kStageJobs];
    int64_t job_pub = 0;                     // next job id handed to the workers
    int64_t job_cur[kCopyWorkers] = {};      // per worker: first job id whose segment is not copied yet
    bool copy_stop = false;
    double slot_host_ms = 0.0;           // host time spent inside expert_slot (profile)
    double stage_wait_ms = 0.0;          // host wait for a pinned ring buffer to become reusable (profile)
    double copy_wait_ms = 0.0;           // host wait for the four staging memcpy workers (profile)
    double dma_enq_ms = 0.0;             // H2D cudaMemcpyAsync + event records on the copy stream (profile)
    double stream_wait_ms = 0.0;         // cudaStreamWaitEvent enqueues for the slot (profile)
    long long staged_bytes = 0;          // expert-slot H2D bytes since the last report (profile)
    EvProf moe_ev, mamba_ev;             // sync-free phase samples (touched only when profiling is on)
    std::vector<cudaEvent_t> slot_ev;    // per slot: the upload of that expert finished
    cudaEvent_t slots_free_ev = nullptr; // the compute of the previous layer finished, the slots may be rewritten

    // optional per-layer profile (STRATA_NEMOTRON_PROFILE=1): CUDA events around each trunk layer
    bool prof = false;
    int prof_left = 0;
    std::vector<cudaEvent_t> prof_ev;
    float* d_conv_st = nullptr;  // n_mamba * conv_state_per
    float* d_ssm_st = nullptr;   // n_mamba * ssm_state_per
    int64_t conv_state_per = 0, ssm_state_per = 0;

    __half* d_kc = nullptr;   // n_attn * max_ctx * kv_dim
    __half* d_vc = nullptr;
    __half* d_qh = nullptr;   // n_batch * n_head * head_dim, the half activations for the TC attention
    __half* d_kpack = nullptr;  // kv head * max_ctx * head_dim: the visible prefix packed for that kernel
    __half* d_vpack = nullptr;
    int64_t kv_dim = 0;
    int64_t kv_stride = 0;    // max_ctx * kv_dim

    uint8_t* d_slots = nullptr;
    int64_t slot_bytes = 0;
    int64_t n_slots = 0;
    int64_t n_loaded = 0;
    std::vector<int> slot_key;
    std::vector<uint64_t> slot_stamp;
    std::unordered_map<int, int> slot_map;
    uint64_t tick = 0;
    double vfrac = 0.98;        // vram_fraction of init: the slot budget of batch_set follows it
    int64_t mamba_slots = 0;    // mamba layers (the rows of d_conv_st / d_ssm_st)

    // prefix cache: the mamba state after snap_pos tokens plus those tokens (save_prefix_snapshot)
    int64_t snap_pos = -1;
    std::vector<int32_t> snap_tokens;
    std::vector<float> snap_conv, snap_ssm;


    size_t dense_bytes = 0;
    size_t kv_bytes = 0;
    size_t slots_bytes = 0;
    size_t slices_free_b = 0, slices_total_b = 0;

    // host state / scratch
    std::vector<float> x_, xn_, proj_, xbc_, y_, hff_, tmp_, out_, router_, probs_;
    std::vector<int> top_idx_;
    uint64_t hits = 0, misses = 0;
    int pinned_moe_layers = 0;
    bool pin_mmap = false;   // cudaHostRegister on the mmap-ed expert weights fails (OOM) and leaves the pages half-pinned

    // helpers ------------------------------------------------------------
    void upload(void** dst, const void* src, size_t bytes) {
        if (bytes == 0) return;
        cu(cudaMalloc(dst, bytes), "cudaMalloc");
        // The source is a page of the mmap-ed GGUF.  A pageable DMA straight from that mapping makes the
        // driver pin the file pages, which fails on this host and leaves them half-pinned, so later reads
        // of the file corrupt the heap.  Copy through a pinned staging buffer instead.
        void* pinned = nullptr;
        cu(cudaHostAlloc(&pinned, bytes, cudaHostAllocDefault), "pinned upload");
        std::memcpy(pinned, src, bytes);
        cu(cudaMemcpy(*dst, pinned, bytes, cudaMemcpyHostToDevice), "cudaMemcpy");
        cu(cudaFreeHost(pinned), "pinned upload free");
        dense_bytes += bytes;
    }
    Mat upload_mat(const TensorInfo& t) {
        Mat m;
        m.type = (int)t.type;
        m.n_in = (int)t.shape[0];
        m.n_out = 1;
        for (size_t i = 1; i < t.shape.size(); ++i) m.n_out *= (int)t.shape[i];
        const size_t bytes = t.type == 0 ? (size_t)t.elements() * sizeof(float)
                                         : (size_t)strata::quant::row_bytes(m.type, m.n_in) * (size_t)m.n_out;
        void* p = nullptr;
        upload(&p, f->tensor_data(t), bytes);
        m.w = p;
        return m;
    }
    float* upload_f32(const TensorInfo& t) {
        if (t.type != 0) throw std::runtime_error("nemotron gpu: expected an F32 tensor, got " + t.name);
        void* p = nullptr;
        upload(&p, f->tensor_data(t), (size_t)t.elements() * sizeof(float));
        return reinterpret_cast<float*>(p);
    }
    // register the tensor's mmap pages for direct H2D DMA (page-aligned span); false if the driver refuses
    bool try_pin(const TensorInfo& t) {
        if (!pin_mmap) return false;
        const uint8_t* p = f->tensor_data(t);
        const size_t rb = strata::quant::row_bytes((int)t.type, (int64_t)t.shape[0]);
        const size_t bytes = rb * (size_t)(t.elements() / t.shape[0]);
        const uintptr_t a = (uintptr_t)p;
        const uintptr_t p0 = a & ~(uintptr_t)4095;
        const size_t add = (size_t)(a - p0);
        const cudaError_t e = cudaHostRegister(reinterpret_cast<void*>(p0), add + bytes, cudaHostRegisterPortable);
        if (e != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        return true;
    }
    void rmsnorm(const float* x, const float* wgt, float* outv, float eps) const {
        const int64_t n = (int64_t)g->n_embd;
        double ss = 0.0;
        for (int64_t i = 0; i < n; ++i) ss += (double)x[i] * (double)x[i];
        const float sc = 1.0f / std::sqrt((float)(ss / (double)n) + eps);
        for (int64_t i = 0; i < n; ++i) outv[i] = x[i] * sc * wgt[i];
    }
    void quant_from_host(const void* xh, int n) {
        cu(cudaMemcpyAsync(d_x, xh, (size_t)n * sizeof(float), cudaMemcpyHostToDevice, st), "x h2d");
        strata::kernels::native_quantize_q8_1(d_x, d_xq, n, 1, st);
    }
    void mmvq_q1(const Mat& m, float* ydev) const {
        strata::kernels::native_mmvq(m.type, m.w, d_xq, ydev, m.n_in, m.n_out, 1, st);
    }
    // n columns in passes of up to 8 (the native_mmvq / native_quantize_q8_1 validated column limit)
    void quantize_cols(const float* X, void* XQ, int n_in, int n) const {
        const size_t colq = (size_t)(n_in / 32) * 36;
        for (int j = 0; j < n; j += 8) {
            const int nj = std::min(8, n - j);
            strata::kernels::native_quantize_q8_1(X + (size_t)j * n_in, reinterpret_cast<uint8_t*>(XQ) + (size_t)j * colq,
                                                  n_in, nj, st);
        }
    }
    // one INT8 TC GEMM for the whole batch (T rows of q8_1), falling back to the per-column path
    void tc_prefill_cols(const Mat& m, const void* XQ, float* Y, int n) const {
        if (n >= 3) {
            const auto stt = strata::kernels::dense_i8_tc_prefill_from_q8(
                XQ, m.type, m.w, Y, n, m.n_out, m.n_in, m.n_out, 0.0f, st);
            if (stt == strata::kernels::DenseI8PrefillStatus::Submitted) return;
        }
        mmvq_cols(m, XQ, Y, n);
    }
    void mmvq_cols(const Mat& m, const void* XQ, float* Y, int n) const {
        const size_t colq = (size_t)(m.n_in / 32) * 36;
        int j = 0;
        while (j < n) {
            const int tcT = std::min(16, n - j);
            if (tcT >= 3 &&
                strata::kernels::dense_i8_tc_mmvq(m.type, m.w, reinterpret_cast<const uint8_t*>(XQ) + (size_t)j * colq,
                                                  Y + (size_t)j * (size_t)m.n_out, m.n_in, m.n_out, tcT, st)) {
                j += tcT;
                continue;
            }
            const int nj = std::min(8, n - j);
            strata::kernels::native_mmvq(m.type, m.w, reinterpret_cast<const uint8_t*>(XQ) + (size_t)j * colq,
                                         Y + (size_t)j * (size_t)m.n_out, m.n_in, m.n_out, nj, st);
            j += nj;
        }
    }
        void d2h(float* dst, const float* src, int n) const {
        cu(cudaMemcpyAsync(dst, src, (size_t)n * sizeof(float), cudaMemcpyDeviceToHost, st), "d2h");
    }
    void sync() const { cu(cudaStreamSynchronize(st), "sync"); }

    int expert_slot(uint64_t il, int ex);
    // the upload of one expert split in three so several of them can be in flight: pick the slot and take it out
    // of the LRU, hand the pinned staging to the workers, then wait for the copies and put the H2D on the stream
    int slot_reserve(uint64_t il, int ex, bool* fresh);
    int64_t slot_publish(uint64_t il, int ex, int s);
    void slot_finish(int s, int64_t job);
    void mamba(uint64_t il);
    void attn(uint64_t il);
    void moe(uint64_t il);
    void mamba_batch(uint64_t il, int n);
    void attn_batch(uint64_t il, int n);
    void moe_batch(uint64_t il, int n);
    void moe_batch_old(uint64_t il, int n);
    void batch_set(int nb_new);
};

/// Picks the slot for (il, ex) and books it in the LRU; a hit leaves the maps untouched and sets *fresh=false.
int GpuForward::Impl::slot_reserve(uint64_t il, int ex, bool* fresh) {
    const int key = (int)il * (int)g->n_expert + ex;
    auto it = slot_map.find(key);
    if (it != slot_map.end()) {
        ++hits;
        slot_stamp[(size_t)it->second] = ++tick;
        *fresh = false;
        return it->second;
    }
    ++misses;
    if (n_slots <= 0) throw std::runtime_error("nemotron gpu: no expert slots (VRAM budget too small)");
    int s;
    if (n_loaded < n_slots) {
        s = (int)n_loaded++;
    } else {
        s = (int)(std::min_element(slot_stamp.begin(), slot_stamp.end()) - slot_stamp.begin());
        slot_map.erase(slot_key[(size_t)s]);
    }
    slot_key[(size_t)s] = key;
    slot_map[key] = s;
    slot_stamp[(size_t)s] = ++tick;
    *fresh = true;
    return s;
}

/// Splits the expert into kCopyWorkers segments and hands them to the staging workers; returns the job id.
/// The pinned buffer is taken here, so the LRU slot stays unwritten until slot_finish.
int64_t GpuForward::Impl::slot_publish(uint64_t il, int ex, int s) {
    const bool sp = stage_prof_on();
    SpanTimer tm(sp);
    const LayerWeights& lw = w->layers[(size_t)il];
    const int64_t e = (int64_t)g->n_embd;
    const int64_t ff = (int64_t)g->expert_ff;
    const size_t up_row = strata::quant::row_bytes((int)lw.ffn_up_exps->type, e);
    const size_t dn_row = strata::quant::row_bytes((int)lw.ffn_down_exps->type, ff);
    if ((int64_t)up_row * ff + (int64_t)dn_row * e != slot_bytes)
        throw std::runtime_error("nemotron gpu: expert slot size mismatch in layer " + std::to_string(il));
    const uint8_t* up = f->tensor_data(*lw.ffn_up_exps) + (size_t)ex * (size_t)ff * up_row;
    const uint8_t* dn = f->tensor_data(*lw.ffn_down_exps) + (size_t)ex * (size_t)e * dn_row;
    // the expert weights live in an mmap-ed file: stage them through a pinned ring so the H2D DMA never touches
    // pageable pages (a pageable async DMA from a file mapping makes the driver register those pages, which fails
    // on this host and leaves them half-pinned)
    const size_t up_bytes = (size_t)ff * up_row;
    const size_t dn_bytes = (size_t)e * dn_row;
    const int k = stage_next++ % kStage;
    cu(cudaEventSynchronize(stage_ev[k]), "stage wait");
    if (sp) stage_wait_ms += tm.stop();
    // the host copy is the bottleneck (5.35 MiB per expert): up and down are each halved across the workers
    const size_t uh = up_bytes / 2, dh = dn_bytes / 2;
    StageJob& jb = stage_jobs[(size_t)(job_pub % kStageJobs)];
    jb.dst[0] = h_stage[k];                     jb.src[0] = up;        jb.sz[0] = uh;
    jb.dst[1] = h_stage[k] + uh;                jb.src[1] = up + uh;   jb.sz[1] = up_bytes - uh;
    jb.dst[2] = h_stage[k] + up_bytes;          jb.src[2] = dn;        jb.sz[2] = dh;
    jb.dst[3] = h_stage[k] + up_bytes + dh;     jb.src[3] = dn + dh;   jb.sz[3] = dn_bytes - dh;
    jb.ring = k;
    {
        std::lock_guard<std::mutex> lk(copy_mu);
        ++job_pub;
    }
    copy_cv.notify_all();
    if (sp) slot_host_ms += tm.total();
    return job_pub - 1;
}

/// Waits for the four staging segments of the job, then uploads the slot and makes the compute stream wait for it.
void GpuForward::Impl::slot_finish(int s, int64_t job) {
    const bool sp = stage_prof_on();
    SpanTimer tm(sp);
    {
        std::unique_lock<std::mutex> lk(copy_mu);
        copy_cv.wait(lk, [&] {
            for (int w = 0; w < kCopyWorkers; ++w)
                if (job_cur[w] <= job) return false;
            return true;
        });
    }
    if (sp) copy_wait_ms += tm.stop();
    const int k = stage_jobs[(size_t)(job % kStageJobs)].ring;
    uint8_t* dst = d_slots + (size_t)s * (size_t)slot_bytes;
    cu(cudaStreamWaitEvent(st_copy, slots_free_ev, 0), "slot free wait");
    if (sp) stream_wait_ms += tm.stop();
    cu(cudaMemcpyAsync(dst, h_stage[k], (size_t)slot_bytes, cudaMemcpyHostToDevice, st_copy), "slot h2d");
    cu(cudaEventRecord(stage_ev[k], st_copy), "stage ev");
    cu(cudaEventRecord(slot_ev[(size_t)s], st_copy), "slot ev");
    if (sp) { dma_enq_ms += tm.stop(); staged_bytes += (long long)slot_bytes; }
    cu(cudaStreamWaitEvent(st, slot_ev[(size_t)s], 0), "slot ready wait");
    if (sp) { stream_wait_ms += tm.stop(); slot_host_ms += tm.total(); }
}

int GpuForward::Impl::expert_slot(uint64_t il, int ex) {
    bool fresh = false;
    const int s = slot_reserve(il, ex, &fresh);
    if (!fresh) return s;
    slot_finish(s, slot_publish(il, ex, s));
    return s;
}

void GpuForward::Impl::mamba(uint64_t il) {
    const Layer& L = layers[(size_t)il];
    const int64_t e = (int64_t)g->n_embd;
    const int64_t d_inner = (int64_t)g->ssm_inner;
    const int64_t d_state = (int64_t)g->ssm_state;
    const int64_t n_group = (int64_t)g->ssm_group;
    const int64_t n_head = (int64_t)g->ssm_dt_rank;
    const int64_t d_conv = (int64_t)g->ssm_conv;
    const int64_t head_dim = d_inner / n_head;
    const int64_t conv_dim = d_inner + 2 * n_group * d_state;
    const int64_t gs = d_inner / n_group;

    mmvq_q1(L.ssm_in, d_proj);
    k_mamba_conv<<<(unsigned)((conv_dim + 255) / 256), 256, 0, st>>>(d_proj, L.cw, L.cb, L.conv_st, d_xbc, (int)d_inner,
                                                                    (int)conv_dim, (int)d_conv);
    k_mamba_scan<<<(unsigned)n_head, (unsigned)head_dim, 0, st>>>(d_proj, d_xbc, L.dt_b, L.A, L.D, L.ssm_st, d_yraw,
                                                                 (int)n_head, (int)head_dim, (int)d_state, (int)n_group,
                                                                 (int)(d_inner + conv_dim), (int)d_inner,
                                                                 (int)(d_inner + n_group * d_state));
    k_mamba_norm<<<(unsigned)n_group, (unsigned)gs, 0, st>>>(d_proj, d_yraw, L.nw, d_ynorm, (int)gs, (float)g->eps);
    strata::kernels::native_quantize_q8_1(d_ynorm, d_xq, (int)d_inner, 1, st);
    strata::kernels::native_mmvq(L.ssm_out.type, L.ssm_out.w, d_xq, d_y, (int)d_inner, (int)e, 1, st);
    k_add_dev<<<(unsigned)((e + 255) / 256), 256, 0, st>>>(d_x, d_y, (int)e);
}

void GpuForward::Impl::attn(uint64_t il) {
    const Layer& L = layers[(size_t)il];
    const int64_t e = (int64_t)g->n_embd;
    const int64_t n_head = (int64_t)g->n_head;
    const int64_t kvh = (int64_t)g->kv_heads[(size_t)il];
    const int64_t klen = (int64_t)g->key_len;
    const int64_t vlen = (int64_t)g->value_len;
    const int64_t kvd = kvh * klen;
    const int64_t n_pos = pos + 1;
    __half* kc = d_kc + (size_t)L.attn_slot * (size_t)kv_stride;
    __half* vc = d_vc + (size_t)L.attn_slot * (size_t)kv_stride;
    __half* kc_pos = kc + (size_t)pos * (size_t)kvd;
    __half* vc_pos = vc + (size_t)pos * (size_t)kvd;

    mmvq_q1(L.aq, d_q);
    mmvq_q1(L.ak, d_k);
    mmvq_q1(L.av, d_v);
    k_kv_store<<<(unsigned int)((kvd + 255) / 256), 256, 0, st>>>(d_k, d_v, kc_pos, vc_pos, (int)kvd);
    const float kq_scale = 1.0f / std::sqrt((float)klen);
    if (std::getenv("STRATA_NEMOTRON_OLD_DEC") != nullptr) {
        const unsigned int tb = (unsigned int)((n_pos + 127) / 128);
        k_attn_scores<<<dim3((unsigned int)n_head, tb), 128, 0, st>>>(d_q, kc, d_scores, (int)n_head, (int)kvh, (int)klen,
                                                                     (int)n_pos, kq_scale);
        k_attn_softmax<<<(unsigned int)n_head, 256, 0, st>>>(d_scores, (int)n_pos, (int)n_head);
        k_attn_out<<<(unsigned int)n_head, (unsigned int)vlen, 0, st>>>(d_scores, vc, d_attn, (int)n_head, (int)kvh,
                                                                      (int)vlen, (int)n_pos);
    } else {
        // TC decode attention (nemofa k1x64: the 16 heads in the m16 of mma) split over the prefix; the partials
        // (acc, m, l) combine with k_decode_attn_combine exactly like the float path's
        static const bool fa_dec_on = std::getenv("STRATA_NEMOTRON_NO_FA_DEC") == nullptr;
        static const int dec_split_env = std::getenv("STRATA_NEMOTRON_DEC_SPLIT") ? std::atoi(std::getenv("STRATA_NEMOTRON_DEC_SPLIT")) : 76;
        const int dec_split = dec_split_env > 0 ? dec_split_env : 76;   // 76 x 2 kv heads = 152 blocks: four 64-thread blocks per SM (shared 24 KiB each)
        const int per = ((int)n_pos + dec_split - 1) / dec_split;
        const size_t n_part = (size_t)dec_split * (size_t)kvh * 16;
        if (!d_dec_acc) {
            cu(cudaMalloc((void**)&d_dec_acc, n_part * 128 * sizeof(float)), "dec acc");
            cu(cudaMalloc((void**)&d_dec_m, n_part * sizeof(float)), "dec m");
            cu(cudaMalloc((void**)&d_dec_l, n_part * sizeof(float)), "dec l");
        }
        bool fa_dec = false;
        if (fa_dec_on) {
            k_f32_to_f16<<<(unsigned)((n_head * klen + 255) / 256), 256, 0, st>>>(d_q, d_qh, (int)(n_head * klen));
            fa_dec = nemofa::nemofa_launch(dim3((unsigned)dec_split, (unsigned)kvh), dim3(64), st, d_qh, kc, vc, d_attn, 1,
                                           (int)n_pos, (int)pos, (int)n_head, (int)kvh, (int)klen, (int)max_ctx, kq_scale,
                                           nemofa::k1x64, nullptr, (int)kvd, (int)klen, per, d_dec_acc, d_dec_m, d_dec_l);
        }
        if (!fa_dec) {
            k_decode_attn_split<<<dim3((unsigned)dec_split, (unsigned)kvh), 256, 0, st>>>(d_q, kc, vc, (int)kvd, (int)n_pos,
                                                                                          dec_split, kq_scale, d_dec_acc,
                                                                                          d_dec_m, d_dec_l);
        }
        k_decode_attn_combine<<<(unsigned)kvh, 128, 0, st>>>(d_dec_acc, d_dec_m, d_dec_l, dec_split, (int)kvh, d_attn);
    }
    strata::kernels::native_quantize_q8_1(d_attn, d_xq, (int)(n_head * vlen), 1, st);
    strata::kernels::native_mmvq(L.ao.type, L.ao.w, d_xq, d_y, (int)L.ao.n_in, (int)L.ao.n_out, 1, st);
    k_add_dev<<<(unsigned)((e + 255) / 256), 256, 0, st>>>(d_x, d_y, (int)e);
}

void GpuForward::Impl::moe(uint64_t il) {
    const Layer& L = layers[(size_t)il];
    const LayerWeights& lw = w->layers[(size_t)il];
    const int64_t e = (int64_t)g->n_embd;
    const int64_t n_exp = (int64_t)g->n_expert;
    const int64_t used = (int64_t)g->n_expert_used;
    const int64_t ff = (int64_t)g->expert_ff;
    const int64_t sff = (int64_t)g->shared_ff;

    k_gate_f32<<<(unsigned)n_exp, 256, 0, st>>>(L.gate, d_xn, d_router, (int)e, (int)n_exp);
    k_moe_topk<<<1, 256, 0, st>>>(d_router, L.gbias, d_idx, d_w, (int)n_exp, (int)used, (float)g->expert_weights_scale,
                                  (int)g->expert_weights_norm);
    cu(cudaMemcpyAsync(idx_host.data(), d_idx, (size_t)used * sizeof(int), cudaMemcpyDeviceToHost, st), "idx d2h");
    sync();
    const size_t up_rb = strata::quant::row_bytes((int)lw.ffn_up_exps->type, e);
    // hits first: their mmvq runs on the GPU while the host copies the missed experts and queues their DMA.  The
    // misses are published as a batch, so all four workers start on them before the first hit kernel is enqueued.
    {
        int hit_i[16], miss_i[16];
        int dslot[16];
        int64_t djob[16];
        const bool pf = n_slots >= n_exp;
        int nh = 0, nm = 0;
        for (int64_t i = 0; i < used; ++i) {
            bool fresh = false;
            const int ex = idx_host[(size_t)i];
            dslot[i] = slot_reserve(il, ex, &fresh);
            if (!fresh) hit_i[nh++] = (int)i;
            else {
                djob[i] = pf ? slot_publish(il, ex, dslot[i]) : -1;
                miss_i[nm++] = (int)i;
            }
        }
        for (int pass = 0; pass < 2; ++pass) {
            const int cnt = pass == 0 ? nh : nm;
            const int* lst = pass == 0 ? hit_i : miss_i;
            for (int q = 0; q < cnt; ++q) {
                const int64_t i = (int64_t)lst[q];
                const int s = dslot[i];
                if (pass) {   // only the misses upload; their staging started during the hit kernels when slots allow
                    if (djob[i] < 0) djob[i] = slot_publish(il, idx_host[(size_t)i], s);
                    slot_finish(s, djob[i]);
                }
                const uint8_t* slot = d_slots + (size_t)s * (size_t)slot_bytes;
                const uint8_t* dn_ptr = slot + (size_t)ff * up_rb;
                strata::kernels::native_mmvq((int)lw.ffn_up_exps->type, slot, d_xq, d_ff, (int)e, (int)ff, 1, st);
                k_relu_sqr_quantize_q8_1<<<(unsigned)((ff + 255) / 256), 256, 0, st>>>(d_ff, reinterpret_cast<NemQ81*>(d_xq2), (int)ff);
                strata::kernels::native_mmvq((int)lw.ffn_down_exps->type, dn_ptr, d_xq2, d_moe_out + (size_t)i * (size_t)e,
                                             (int)ff, (int)e, 1, st);
            }
        }
    }
    // shared expert: up_shexp -> relu^2 -> down_shexp
    strata::kernels::native_mmvq(L.up_shexp.type, L.up_shexp.w, d_xq, d_ff, (int)e, (int)sff, 1, st);
    k_relu_sqr_quantize_q8_1<<<(unsigned)((sff + 255) / 256), 256, 0, st>>>(d_ff, reinterpret_cast<NemQ81*>(d_xq2), (int)sff);
    strata::kernels::native_mmvq(L.down_shexp.type, L.down_shexp.w, d_xq2, d_moe_out + (size_t)used * (size_t)e,
                                 (int)sff, (int)e, 1, st);
    k_moe_accum<<<(unsigned)((e + 255) / 256), 256, 0, st>>>(d_moe_out, d_w, d_x, (int)used, (int)e);
}

// ---------------------------------------------------------------- GpuForward
GpuForward::GpuForward() = default;
GpuForward::~GpuForward() {
    if (impl_) {
        Impl& I = *impl_;
        if (I.d_qh) cudaFree(I.d_qh);
        if (I.d_kpack) cudaFree(I.d_kpack);
        if (I.d_vpack) cudaFree(I.d_vpack);
        if (I.d_kc) cudaFree(I.d_kc);
        if (I.d_vc) cudaFree(I.d_vc);
        for (int k = 0; k < Impl::kStage; ++k) {
            if (I.h_stage[k]) cudaFreeHost(I.h_stage[k]);
            if (I.stage_ev[k]) cudaEventDestroy(I.stage_ev[k]);
        }
        for (int* p : {I.idx_pin, I.list_pin, I.old_pin, I.inv_pin}) if (p) cudaFreeHost(p);
        if (I.st_route) cudaStreamDestroy(I.st_route);
        if (I.route_ev) cudaEventDestroy(I.route_ev);
        if (I.route_d2h) cudaEventDestroy(I.route_d2h);
        {
            std::lock_guard<std::mutex> lk(I.copy_mu);
            I.copy_stop = true;
        }
        I.copy_cv.notify_all();
        for (int w = 0; w < Impl::kCopyWorkers; ++w) if (I.copy_workers[w].joinable()) I.copy_workers[w].join();
        for (auto& ev : I.slot_ev) if (ev) cudaEventDestroy(ev);
        if (I.slots_free_ev) cudaEventDestroy(I.slots_free_ev);
        if (I.st_copy) cudaStreamDestroy(I.st_copy);
        if (I.d_slots) cudaFree(I.d_slots);
        if (I.d_scores) cudaFree(I.d_scores);
        if (I.d_dec_acc) cudaFree(I.d_dec_acc);
        if (I.d_dec_m) cudaFree(I.d_dec_m);
        if (I.d_dec_l) cudaFree(I.d_dec_l);
        if (I.d_moe_out) cudaFree(I.d_moe_out);
        if (I.d_x) cudaFree(I.d_x);
        if (I.d_xq) cudaFree(I.d_xq);
        if (I.d_xq2) cudaFree(I.d_xq2);
        if (I.d_y) cudaFree(I.d_y);
        if (I.d_ff) cudaFree(I.d_ff);
        if (I.d_q) cudaFree(I.d_q);
        if (I.d_k) cudaFree(I.d_k);
        if (I.d_v) cudaFree(I.d_v);
        for (auto& e : I.prof_ev) if (e) cudaEventDestroy(e);
        if (I.d_attn) cudaFree(I.d_attn);
        if (I.d_proj) cudaFree(I.d_proj);
        if (I.d_xbc) cudaFree(I.d_xbc);
        if (I.d_yraw) cudaFree(I.d_yraw);
        if (I.d_ynorm) cudaFree(I.d_ynorm);
        if (I.d_conv_st) cudaFree(I.d_conv_st);
        if (I.d_ssm_st) cudaFree(I.d_ssm_st);
        if (I.d_xn) cudaFree(I.d_xn);
        if (I.d_outnorm) cudaFree(I.d_outnorm);
        if (I.d_router) cudaFree(I.d_router);
        if (I.d_idx) cudaFree(I.d_idx);
        if (I.d_w) cudaFree(I.d_w);
        if (I.d_xb) cudaFree(I.d_xb);
        if (I.d_xnb) cudaFree(I.d_xnb);
        if (I.d_xqb) cudaFree(I.d_xqb);
        if (I.d_xq2b) cudaFree(I.d_xq2b);
        if (I.d_projb) cudaFree(I.d_projb);
        if (I.d_ynormb) cudaFree(I.d_ynormb);
        if (I.d_xbcm) cudaFree(I.d_xbcm);
        if (I.d_gxq) cudaFree(I.d_gxq);
        if (I.d_gxq2) cudaFree(I.d_gxq2);
        if (I.d_gff) cudaFree(I.d_gff);
        if (I.d_ge) cudaFree(I.d_ge);
        if (I.d_list_tok) cudaFree(I.d_list_tok);
        if (I.d_old_pos) cudaFree(I.d_old_pos);
        if (I.d_inv_pair) cudaFree(I.d_inv_pair);
        if (I.d_yb) cudaFree(I.d_yb);
        if (I.d_qb) cudaFree(I.d_qb);
        if (I.d_kb) cudaFree(I.d_kb);
        if (I.d_vb) cudaFree(I.d_vb);
        if (I.d_attnb) cudaFree(I.d_attnb);
        if (I.d_routerb) cudaFree(I.d_routerb);
        if (I.d_wb) cudaFree(I.d_wb);
        if (I.d_idxb) cudaFree(I.d_idxb);
        if (I.d_ffb) cudaFree(I.d_ffb);
        if (I.d_moesb) cudaFree(I.d_moesb);
        for (auto& L : I.layers) {
            if (L.cw) cudaFree(L.cw);
            if (L.cb) cudaFree(L.cb);
            if (L.dt_b) cudaFree(L.dt_b);
            if (L.A) cudaFree(L.A);
            if (L.D) cudaFree(L.D);
            if (L.nw) cudaFree(L.nw);
            if (L.norm) cudaFree(L.norm);
            if (L.gate) cudaFree(L.gate);
            if (L.gbias) cudaFree(L.gbias);
        }
        if (I.st) cudaStreamDestroy(I.st);
        delete impl_;
        impl_ = nullptr;
    }
}

// Re-allocates the batch buffers for a new cap and re-budgets the expert slots from the free VRAM: a small cap
// after the prefill (the per-token decode does not touch the batch buffers) leaves ~3 GB more for the slots.
void GpuForward::Impl::batch_set(int nb_new) {
    if (nb_new <= 0) return;
    if (nb_new == batch_cap && d_xb != nullptr) return;
    try {
        sync();
        auto fv = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
        fv(d_xb); fv(d_xnb); fv(d_xqb); fv(d_xq2b); fv(d_projb); fv(d_ynormb); fv(d_xbcm);
        fv(d_gxq); fv(d_gxq2); fv(d_gff); fv(d_ge); fv(d_list_tok); fv(d_old_pos); fv(d_inv_pair);
        fv(d_yb); fv(d_qb); fv(d_kb); fv(d_vb); fv(d_attnb); fv(d_routerb); fv(d_wb); fv(d_idxb); fv(d_ffb); fv(d_moesb);
        fv(d_qh);
        // the TC attention pack buffers (kv_max * max_ctx * head_dim halfs each, ~252 MiB at the 200k window) are
        // only used by the batched prefill: a decode-sized cap frees them for the expert slots (before the budget)
        if (nb_new < 256) {
            fv(d_kpack);
            fv(d_vpack);
        } else if (!d_kpack) {
            int64_t kv_max = 1;
            for (size_t k2 = 0; k2 < g->kv_heads.size(); ++k2)
                if ((int64_t)g->kv_heads[k2] > kv_max) kv_max = (int64_t)g->kv_heads[k2];
            cu(cudaMalloc((void**)&d_kpack, (size_t)kv_max * (size_t)max_ctx * (size_t)g->key_len * sizeof(__half)), "d_kpack");
            cu(cudaMalloc((void**)&d_vpack, (size_t)kv_max * (size_t)max_ctx * (size_t)g->value_len * sizeof(__half)), "d_vpack");
        }
        if (d_slots) { cudaFree(d_slots); d_slots = nullptr; }
        for (auto& ev : slot_ev) if (ev) cudaEventDestroy(ev);
        slot_ev.clear();
        slot_map.clear();
        n_loaded = 0;
        slot_key.clear();
        slot_stamp.clear();
        tick = 0;
        const int nb = nb_new;
        const int64_t e = (int64_t)g->n_embd;
        const int64_t max_in = std::max<int64_t>({e, (int64_t)g->ssm_inner, (int64_t)g->n_head * (int64_t)g->key_len,
                                                  (int64_t)g->shared_ff});
        cu(cudaMalloc((void**)&d_qh, (size_t)nb * (size_t)g->n_head * (size_t)g->key_len * sizeof(__half)), "d_qh");
        const size_t qe = (size_t)nb * (size_t)(max_in / 32) * 36;
        cu(cudaMalloc((void**)&d_xb, (size_t)nb * (size_t)e * sizeof(float)), "d_xb");
        cu(cudaMalloc((void**)&d_xnb, (size_t)nb * (size_t)e * sizeof(float)), "d_xnb");
        cu(cudaMalloc((void**)&d_xqb, qe), "d_xqb");
        cu(cudaMalloc((void**)&d_xq2b, qe), "d_xq2b");
        cu(cudaMalloc((void**)&d_projb, (size_t)nb * (size_t)(2 * g->ssm_inner + 2 * g->ssm_group * g->ssm_state + g->ssm_dt_rank) * sizeof(float)), "d_projb");
        cu(cudaMalloc((void**)&d_ynormb, (size_t)nb * (size_t)g->ssm_inner * sizeof(float)), "d_ynormb");
        cu(cudaMalloc((void**)&d_xbcm, (size_t)nb * (size_t)(g->ssm_inner + 2 * g->ssm_group * g->ssm_state) * sizeof(float)), "d_xbcm");
        const size_t pairs = (size_t)nb * (size_t)g->n_expert_used;
        const size_t colq = (size_t)(g->n_embd / 32) * 36;
        const size_t colq2 = (size_t)(g->expert_ff / 32) * 36;
        cu(cudaMalloc((void**)&d_gxq, pairs * colq), "d_gxq");
        cu(cudaMalloc((void**)&d_gxq2, pairs * colq2), "d_gxq2");
        cu(cudaMalloc((void**)&d_gff, pairs * (size_t)g->expert_ff * sizeof(float)), "d_gff");
        cu(cudaMalloc((void**)&d_ge, pairs * (size_t)g->n_embd * sizeof(float)), "d_ge");
        cu(cudaMalloc((void**)&d_list_tok, pairs * sizeof(int)), "d_list_tok");
        cu(cudaMalloc((void**)&d_old_pos, pairs * sizeof(int)), "d_old_pos");
        cu(cudaMalloc((void**)&d_inv_pair, pairs * sizeof(int)), "d_inv_pair");
        idx_host_b.assign(pairs, 0);
        list_tok.assign(pairs, 0);
        old_pos.assign(pairs, 0);
        inv_pair.assign(pairs, 0);
        route_pins((int64_t)pairs);
        cu(cudaMalloc((void**)&d_yb, (size_t)nb * (size_t)e * sizeof(float)), "d_yb");
        cu(cudaMalloc((void**)&d_qb, (size_t)nb * (size_t)(g->n_head * g->key_len) * sizeof(float)), "d_qb");
        cu(cudaMalloc((void**)&d_kb, (size_t)nb * (size_t)kv_dim * sizeof(float)), "d_kb");
        cu(cudaMalloc((void**)&d_vb, (size_t)nb * (size_t)kv_dim * sizeof(float)), "d_vb");
        cu(cudaMalloc((void**)&d_attnb, (size_t)nb * (size_t)(g->n_head * g->value_len) * sizeof(float)), "d_attnb");
        cu(cudaMalloc((void**)&d_routerb, (size_t)nb * (size_t)g->n_expert * sizeof(float)), "d_routerb");
        cu(cudaMalloc((void**)&d_wb, (size_t)nb * (size_t)g->n_expert_used * sizeof(float)), "d_wb");
        cu(cudaMalloc((void**)&d_idxb, (size_t)nb * (size_t)g->n_expert_used * sizeof(int)), "d_idxb");
        cu(cudaMalloc((void**)&d_ffb, (size_t)nb * (size_t)std::max(g->expert_ff, g->shared_ff) * sizeof(float)), "d_ffb");
        cu(cudaMalloc((void**)&d_moesb, (size_t)nb * (size_t)e * sizeof(float)), "d_moesb");
        idx_host_b.assign((size_t)nb * (size_t)g->n_expert_used, 0);
        route_pins((int64_t)((size_t)nb * (size_t)g->n_expert_used));
        size_t free_b = 0, total_b = 0;
        cu(cudaMemGetInfo(&free_b, &total_b), "mem info");
        const size_t reserve = (size_t)(64ull << 20);
        const size_t budget = free_b > reserve ? (size_t)(vfrac * (double)(free_b - reserve)) : 0;
        n_slots = slot_bytes ? (int64_t)(budget / (size_t)slot_bytes) : 0;
        slot_ev.resize((size_t)n_slots);
        for (size_t k = 0; k < slot_ev.size(); ++k) cu(cudaEventCreateWithFlags(&slot_ev[k], cudaEventDisableTiming), "slot ev");
        if (n_slots > 0) {
            cu(cudaMalloc((void**)&d_slots, (size_t)n_slots * (size_t)slot_bytes), "d_slots");
            slots_bytes = (size_t)n_slots * (size_t)slot_bytes;
        }
        slot_key.assign((size_t)n_slots, -1);
        slot_stamp.assign((size_t)n_slots, 0);
        batch_cap = nb_new;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "nemotron gpu batch_set(%d): %s\n", nb_new, ex.what());
        throw;
    }
}

bool GpuForward::init(const Geometry& g, const Weights& w, int64_t max_ctx, double vram_fraction, std::string& err) {
    try {
        if (impl_) { delete impl_; impl_ = nullptr; }
        impl_ = new Impl();
        if (batch_cap_ > 0) impl_->batch_cap = std::min(Impl::kMaxBatch, std::max(1, batch_cap_));
    Impl& I = *impl_;
        I.g = &g;
        I.w = &w;
        I.f = w.file;
        I.max_ctx = max_ctx;
        cu(cudaStreamCreate(&I.st), "stream create");

        const int64_t e = (int64_t)g.n_embd;
        I.embed_cpu = matrix_of(*w.file, *w.token_embd);
        I.head = I.upload_mat(*w.output);

        // verify uniform kv heads and supported types
        int64_t kvh0 = -1;
        for (uint64_t il = 0; il < g.n_trunk; ++il) {
            const LayerWeights& lw = w.layers[(size_t)il];
            if (lw.is_attn) {
                if (kvh0 < 0) kvh0 = (int64_t)g.kv_heads[(size_t)il];
                if ((int64_t)g.kv_heads[(size_t)il] != kvh0) { err = "nemotron gpu: per-layer kv heads differ"; return false; }
            }
        }
        I.kv_dim = kvh0 * (int64_t)g.key_len;
        I.kv_stride = max_ctx * I.kv_dim;

        if (const char* pm = std::getenv("STRATA_NEMOTRON_PIN_MMAP")) I.pin_mmap = std::atoi(pm) != 0;
        I.layers.resize((size_t)g.n_trunk);
        int mamba_slot = 0, attn_slot = 0;
        const int64_t ff = (int64_t)g.expert_ff;
        size_t slot_bytes = 0;
        for (uint64_t il = 0; il < g.n_trunk; ++il) {
            const LayerWeights& lw = w.layers[(size_t)il];
            Impl::Layer& L = I.layers[(size_t)il];
            L.norm = I.upload_f32(*lw.attn_norm);
            if (lw.is_mamba) {
                L.mamba_slot = mamba_slot++;
                L.ssm_in = I.upload_mat(*lw.ssm_in);
                L.ssm_out = I.upload_mat(*lw.ssm_out);
                L.cw = I.upload_f32(*lw.ssm_conv1d);
                L.cb = I.upload_f32(*lw.ssm_conv1d_b);
                L.dt_b = I.upload_f32(*lw.ssm_dt_b);
                L.A = I.upload_f32(*lw.ssm_a);
                L.D = I.upload_f32(*lw.ssm_d);
                L.nw = I.upload_f32(*lw.ssm_norm);
                if (!strata::kernels::native_mmvq_supported(L.ssm_in.type) ||
                    !strata::kernels::native_mmvq_supported(L.ssm_out.type)) {
                    err = "nemotron gpu: unsupported quant type in mamba layer " + std::to_string(il);
                    return false;
                }
            } else if (lw.is_attn) {
                L.attn_slot = attn_slot++;
                L.aq = I.upload_mat(*lw.attn_q);
                L.ak = I.upload_mat(*lw.attn_k);
                L.av = I.upload_mat(*lw.attn_v);
                L.ao = I.upload_mat(*lw.attn_output);
                if (!strata::kernels::native_mmvq_supported(L.aq.type) || !strata::kernels::native_mmvq_supported(L.ak.type) ||
                    !strata::kernels::native_mmvq_supported(L.av.type) || !strata::kernels::native_mmvq_supported(L.ao.type)) {
                    err = "nemotron gpu: unsupported quant type in attention layer " + std::to_string(il);
                    return false;
                }
            } else {
                I.moe_il.push_back((int) il);
                L.gate = I.upload_f32(*lw.ffn_gate_inp);
                L.gbias = I.upload_f32(*lw.exp_probs_b);
                L.up_shexp = I.upload_mat(*lw.ffn_up_shexp);
                L.down_shexp = I.upload_mat(*lw.ffn_down_shexp);
                L.expert_pinned = I.try_pin(*lw.ffn_up_exps) && I.try_pin(*lw.ffn_down_exps);
                if (L.expert_pinned) ++I.pinned_moe_layers;
                if (slot_bytes == 0) {
                    slot_bytes = (size_t)ff * strata::quant::row_bytes((int)lw.ffn_up_exps->type, e) +
                                 (size_t)e * strata::quant::row_bytes((int)lw.ffn_down_exps->type, ff);
                } else {
                    const size_t sb = (size_t)ff * strata::quant::row_bytes((int)lw.ffn_up_exps->type, e) +
                                      (size_t)e * strata::quant::row_bytes((int)lw.ffn_down_exps->type, ff);
                    if (sb != slot_bytes) { err = "nemotron gpu: mixed expert slot sizes are not supported"; return false; }
                }
                if (!strata::kernels::native_mmvq_supported(L.up_shexp.type) ||
                    !strata::kernels::native_mmvq_supported(L.down_shexp.type)) {
                    err = "nemotron gpu: unsupported quant type in moe layer " + std::to_string(il);
                    return false;
                }
            }
        }
        I.slot_bytes = (int64_t)slot_bytes;
        I.mamba_slots = mamba_slot;
        I.vfrac = vram_fraction;

        for (int k = 0; k < Impl::kStage; ++k) {
            cu(cudaHostAlloc((void**)&I.h_stage[k], (size_t)slot_bytes, cudaHostAllocDefault), "h_stage");
            cu(cudaEventCreateWithFlags(&I.stage_ev[k], cudaEventDisableTiming), "stage_ev");
        }

        // scratch
        const int64_t max_in = std::max<int64_t>({e, (int64_t)g.ssm_inner, (int64_t)g.n_head * (int64_t)g.key_len,
                                                  (int64_t)g.shared_ff});
        cu(cudaMalloc((void**)&I.d_x, (size_t)max_in * sizeof(float)), "d_x");
        cu(cudaMalloc((void**)&I.d_xq, (size_t)strata::kernels::native_q8_1_bytes((int)max_in, 1)), "d_xq");
        cu(cudaMalloc((void**)&I.d_xq2, (size_t)strata::kernels::native_q8_1_bytes((int)max_in, 1)), "d_xq2");
        cu(cudaMalloc((void**)&I.d_y, (size_t)g.n_vocab * sizeof(float)), "d_y");
        cu(cudaMalloc((void**)&I.d_ff, (size_t)std::max(g.expert_ff, g.shared_ff) * sizeof(float)), "d_ff");
        cu(cudaMalloc((void**)&I.d_q, (size_t)(g.n_head * g.key_len) * sizeof(float)), "d_q");
        cu(cudaMalloc((void**)&I.d_k, (size_t)I.kv_dim * sizeof(float)), "d_k");
        cu(cudaMalloc((void**)&I.d_v, (size_t)I.kv_dim * sizeof(float)), "d_v");
        cu(cudaMalloc((void**)&I.d_attn, (size_t)(g.n_head * g.value_len) * sizeof(float)), "d_attn");
        cu(cudaMalloc((void**)&I.d_scores, (size_t)g.n_head * (size_t)max_ctx * sizeof(float)), "d_scores");
        cu(cudaMalloc((void**)&I.d_moe_out, (size_t)(g.n_expert_used + 1) * (size_t)e * sizeof(float)), "d_moe_out");
        cu(cudaMalloc((void**)&I.d_proj, (size_t)(2 * g.ssm_inner + 2 * g.ssm_group * g.ssm_state + g.ssm_dt_rank) * sizeof(float)), "d_proj");
        cu(cudaMalloc((void**)&I.d_xbc, (size_t)(g.ssm_inner + 2 * g.ssm_group * g.ssm_state) * sizeof(float)), "d_xbc");
        cu(cudaMalloc((void**)&I.d_yraw, (size_t)g.ssm_inner * sizeof(float)), "d_yraw");
        cu(cudaMalloc((void**)&I.d_ynorm, (size_t)g.ssm_inner * sizeof(float)), "d_ynorm");
        cu(cudaMalloc((void**)&I.d_xn, (size_t)e * sizeof(float)), "d_xn");
        cu(cudaMalloc((void**)&I.d_router, (size_t)g.n_expert * sizeof(float)), "d_router");
        cu(cudaMalloc((void**)&I.d_idx, (size_t)g.n_expert_used * sizeof(int)), "d_idx");
        cu(cudaMalloc((void**)&I.d_w, (size_t)g.n_expert_used * sizeof(float)), "d_w");
        I.d_outnorm = I.upload_f32(*w.output_norm);
        I.idx_host.assign((size_t)g.n_expert_used, 0);
        if (std::getenv("STRATA_NEMOTRON_PROFILE") != nullptr) {
            I.prof = true;
            I.prof_left = 3;
            I.prof_ev.resize((size_t)g.n_trunk + 1);
            for (auto& e : I.prof_ev) cu(cudaEventCreate(&e), "event create");
        }
        {
            const int nb = I.batch_cap;
            cu(cudaMalloc((void**)&I.d_qh, (size_t)nb * (size_t)g.n_head * (size_t)g.key_len * sizeof(__half)), "d_qh");
            int64_t kv_max = 1;
            for (size_t k = 0; k < g.kv_heads.size(); ++k)
                if ((int64_t) g.kv_heads[k] > kv_max) kv_max = (int64_t) g.kv_heads[k];
            cu(cudaMalloc((void**)&I.d_kpack, (size_t)kv_max * (size_t)max_ctx * (size_t)g.key_len * sizeof(__half)), "d_kpack");
            cu(cudaMalloc((void**)&I.d_vpack, (size_t)kv_max * (size_t)max_ctx * (size_t)g.value_len * sizeof(__half)), "d_vpack");
            const size_t qe = (size_t)nb * (size_t)(max_in / 32) * 36;   // q8_1 columns are quantized in passes of 8
            cu(cudaMalloc((void**)&I.d_xb, (size_t)nb * (size_t)e * sizeof(float)), "d_xb");
            cu(cudaMalloc((void**)&I.d_xnb, (size_t)nb * (size_t)e * sizeof(float)), "d_xnb");
            cu(cudaMalloc((void**)&I.d_xqb, qe), "d_xqb");
            cu(cudaMalloc((void**)&I.d_xq2b, qe), "d_xq2b");
            cu(cudaMalloc((void**)&I.d_projb, (size_t)nb * (size_t)(2 * g.ssm_inner + 2 * g.ssm_group * g.ssm_state + g.ssm_dt_rank) * sizeof(float)), "d_projb");
            cu(cudaMalloc((void**)&I.d_ynormb, (size_t)nb * (size_t)g.ssm_inner * sizeof(float)), "d_ynormb");
            cu(cudaMalloc((void**)&I.d_xbcm, (size_t)nb * (size_t)(g.ssm_inner + 2 * g.ssm_group * g.ssm_state) * sizeof(float)), "d_xbcm");
            const size_t pairs = (size_t)nb * (size_t)g.n_expert_used;
            const size_t colq = (size_t)(g.n_embd / 32) * 36;
            const size_t colq2 = (size_t)(g.expert_ff / 32) * 36;
            cu(cudaMalloc((void**)&I.d_gxq, pairs * colq), "d_gxq");
            cu(cudaMalloc((void**)&I.d_gxq2, pairs * colq2), "d_gxq2");
            cu(cudaMalloc((void**)&I.d_gff, pairs * (size_t)g.expert_ff * sizeof(float)), "d_gff");
            cu(cudaMalloc((void**)&I.d_ge, pairs * (size_t)g.n_embd * sizeof(float)), "d_ge");
            cu(cudaMalloc((void**)&I.d_list_tok, pairs * sizeof(int)), "d_list_tok");
            cu(cudaMalloc((void**)&I.d_old_pos, pairs * sizeof(int)), "d_old_pos");
            cu(cudaMalloc((void**)&I.d_inv_pair, pairs * sizeof(int)), "d_inv_pair");
            I.idx_host_b.assign(pairs, 0);
            I.list_tok.assign(pairs, 0);
            I.old_pos.assign(pairs, 0);
            I.inv_pair.assign(pairs, 0);
            I.route_pins((int64_t)pairs);
            cu(cudaMalloc((void**)&I.d_yb, (size_t)nb * (size_t)e * sizeof(float)), "d_yb");
            cu(cudaMalloc((void**)&I.d_qb, (size_t)nb * (size_t)(g.n_head * g.key_len) * sizeof(float)), "d_qb");
            cu(cudaMalloc((void**)&I.d_kb, (size_t)nb * (size_t)I.kv_dim * sizeof(float)), "d_kb");
            cu(cudaMalloc((void**)&I.d_vb, (size_t)nb * (size_t)I.kv_dim * sizeof(float)), "d_vb");
            cu(cudaMalloc((void**)&I.d_attnb, (size_t)nb * (size_t)(g.n_head * g.value_len) * sizeof(float)), "d_attnb");
            cu(cudaMalloc((void**)&I.d_routerb, (size_t)nb * (size_t)g.n_expert * sizeof(float)), "d_routerb");
            cu(cudaMalloc((void**)&I.d_wb, (size_t)nb * (size_t)g.n_expert_used * sizeof(float)), "d_wb");
            cu(cudaMalloc((void**)&I.d_idxb, (size_t)nb * (size_t)g.n_expert_used * sizeof(int)), "d_idxb");
            cu(cudaMalloc((void**)&I.d_ffb, (size_t)nb * (size_t)std::max(g.expert_ff, g.shared_ff) * sizeof(float)), "d_ffb");
            cu(cudaMalloc((void**)&I.d_moesb, (size_t)nb * (size_t)e * sizeof(float)), "d_moesb");
            I.idx_host_b.assign((size_t)nb * (size_t)g.n_expert_used, 0);
            I.route_pins((int64_t)((size_t)nb * (size_t)g.n_expert_used));
        }
        I.kv_bytes = (size_t)attn_slot * (size_t)I.kv_stride * sizeof(__half) * 2;
        cu(cudaMalloc((void**)&I.d_kc, I.kv_bytes / 2), "d_kc");
        cu(cudaMalloc((void**)&I.d_vc, I.kv_bytes / 2), "d_vc");

        // expert slots from the free VRAM
        size_t free_b = 0, total_b = 0;
        cu(cudaMemGetInfo(&free_b, &total_b), "mem info");
        const size_t reserve = (size_t)(64ull << 20);
        const size_t budget = free_b > reserve ? (size_t)(vram_fraction * (double)(free_b - reserve)) : 0;
        I.n_slots = slot_bytes ? (int64_t)(budget / slot_bytes) : 0;
        cu(cudaStreamCreate(&I.st_copy), "copy stream");
        I.slot_ev.resize((size_t)I.n_slots);
        for (size_t k = 0; k < I.slot_ev.size(); ++k)
            cu(cudaEventCreateWithFlags(&I.slot_ev[k], cudaEventDisableTiming), "slot ev");
        cu(cudaEventCreateWithFlags(&I.slots_free_ev, cudaEventDisableTiming), "slots free ev");
        cu(cudaEventRecord(I.slots_free_ev, I.st), "slots free rec");
        for (int w = 0; w < Impl::kCopyWorkers; ++w) {
            I.copy_workers[w] = std::thread([&I, w]() {
                int64_t cur = 0;
                for (;;) {
                    Impl::StageJob job;
                    {
                        std::unique_lock<std::mutex> lk(I.copy_mu);
                        I.copy_cv.wait(lk, [&] { return I.copy_stop || I.job_pub > cur; });
                        if (I.copy_stop) return;
                        job = I.stage_jobs[(size_t)(cur % Impl::kStageJobs)];
                    }
                    std::memcpy(job.dst[w], job.src[w], job.sz[w]);
                    {
                        std::lock_guard<std::mutex> lk(I.copy_mu);
                        I.job_cur[w] = ++cur;
                    }
                    I.copy_cv.notify_all();
                }
            });
        }
        I.slices_free_b = free_b;
        I.slices_total_b = total_b;
        if (I.n_slots > 0) {
            cu(cudaMalloc((void**)&I.d_slots, (size_t)I.n_slots * slot_bytes), "d_slots");
            I.slots_bytes = (size_t)I.n_slots * slot_bytes;
        }
        I.slot_key.assign((size_t)I.n_slots, -1);
        I.slot_stamp.assign((size_t)I.n_slots, 0);
        slots_ = (uint64_t)I.n_slots;

        // mamba-2 state in VRAM: conv state [d_conv-1][conv_dim], ssm state [n_head][head_dim][d_state]
        {
            const int64_t conv_dim = (int64_t)g.ssm_inner + 2 * (int64_t)g.ssm_group * (int64_t)g.ssm_state;
            const int64_t head_dim = (int64_t)g.ssm_inner / (int64_t)g.ssm_dt_rank;
            I.conv_state_per = ((int64_t)g.ssm_conv - 1) * conv_dim;
            I.ssm_state_per = head_dim * (int64_t)g.ssm_dt_rank * (int64_t)g.ssm_state;
            if (mamba_slot > 0) {
                cu(cudaMalloc((void**)&I.d_conv_st, (size_t)mamba_slot * (size_t)I.conv_state_per * sizeof(float)), "d_conv_st");
                cu(cudaMalloc((void**)&I.d_ssm_st, (size_t)mamba_slot * (size_t)I.ssm_state_per * sizeof(float)), "d_ssm_st");
                cu(cudaMemsetAsync(I.d_conv_st, 0, (size_t)mamba_slot * (size_t)I.conv_state_per * sizeof(float), I.st), "zero conv_st");
                cu(cudaMemsetAsync(I.d_ssm_st, 0, (size_t)mamba_slot * (size_t)I.ssm_state_per * sizeof(float), I.st), "zero ssm_st");
                for (uint64_t il = 0; il < g.n_trunk; ++il) {
                    const int ms = I.layers[(size_t)il].mamba_slot;
                    if (ms >= 0) {
                        I.layers[(size_t)il].conv_st = I.d_conv_st + (size_t)ms * (size_t)I.conv_state_per;
                        I.layers[(size_t)il].ssm_st = I.d_ssm_st + (size_t)ms * (size_t)I.ssm_state_per;
                    }
                }
            }
        }
        // host state
        I.x_.assign((size_t)e, 0.0f);
        I.xn_.assign((size_t)e, 0.0f);
        I.out_.assign((size_t)e, 0.0f);
        I.tmp_.assign((size_t)((g.n_expert_used + 1) * e), 0.0f);
        I.router_.assign((size_t)g.n_expert, 0.0f);
        I.probs_.assign((size_t)g.n_expert, 0.0f);
        I.top_idx_.assign((size_t)g.n_expert, 0);
        logits_.assign((size_t)g.n_vocab, 0.0f);

        // warm the kernels' lazy bits once
        cu(cudaStreamSynchronize(I.st), "sync after init");
        (void)e;
        return true;
    } catch (const std::exception& ex) {
        err = ex.what();
        if (impl_) { delete impl_; impl_ = nullptr; }
        return false;
    }
}

void GpuForward::reset() {
    pos_ = 0;
    if (!impl_) return;
    Impl& I = *impl_;
    for (const auto& L : I.layers) {
        if (L.conv_st)
            cu(cudaMemsetAsync(L.conv_st, 0, (size_t)I.conv_state_per * sizeof(float), I.st), "zero conv_st");
        if (L.ssm_st)
            cu(cudaMemsetAsync(L.ssm_st, 0, (size_t)I.ssm_state_per * sizeof(float), I.st), "zero ssm_st");
    }
    I.slot_map.clear();
    I.n_loaded = 0;
    std::fill(I.slot_key.begin(), I.slot_key.end(), -1);
    std::fill(I.slot_stamp.begin(), I.slot_stamp.end(), 0);
    I.tick = 0;
    I.hits = 0;
    I.misses = 0;
    hits_ = misses_ = 0;
}

void GpuForward::step(int32_t token) {
    Impl& I = *impl_;
    const auto t0 = std::chrono::steady_clock::now();
    const Geometry& g = *I.g;
    const Weights& w = *I.w;
    I.pos = pos_;
    dequant_row_to(I.embed_cpu, token, I.x_.data());
    cu(cudaMemcpyAsync(I.d_x, I.x_.data(), (size_t)g.n_embd * sizeof(float), cudaMemcpyHostToDevice, I.st), "embed h2d");
    static const bool sprof = std::getenv("STRATA_NEMOTRON_STEP_PROF") != nullptr;
    double sp_attn = 0.0, sp_moe = 0.0, sp_mamba = 0.0;
    if (sprof) I.slot_host_ms = 0.0;
    for (uint64_t il = 0; il < g.n_trunk; ++il) {
        const LayerWeights& lw = w.layers[(size_t)il];
        k_rmsnorm_rows<<<1, 256, 0, I.st>>>(I.d_x, I.layers[(size_t)il].norm, I.d_xn, (int)g.n_embd, (float)g.eps);
        strata::kernels::native_quantize_q8_1(I.d_xn, I.d_xq, (int)g.n_embd, 1, I.st);
        if (sprof) I.sync();
        const auto ts0 = std::chrono::steady_clock::now();
        if (lw.is_mamba) I.mamba(il);
        else if (lw.is_attn) I.attn(il);
        else I.moe(il);
        if (sprof) {
            I.sync();
            const double dt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
            if (lw.is_attn) sp_attn += dt;
            else if (lw.is_mamba) sp_mamba += dt;
            else sp_moe += dt;
        }
    }
    k_rmsnorm_rows<<<1, 256, 0, I.st>>>(I.d_x, I.d_outnorm, I.d_xn, (int)g.n_embd, (float)g.eps);
    strata::kernels::native_quantize_q8_1(I.d_xn, I.d_xq, (int)g.n_embd, 1, I.st);
    strata::kernels::native_mmvq(I.head.type, I.head.w, I.d_xq, I.d_y, (int)I.head.n_in, (int)I.head.n_out, 1, I.st);
    I.d2h(logits_.data(), I.d_y, (int)g.n_vocab);
    I.d2h(I.x_.data(), I.d_x, (int)g.n_embd);
    I.sync();
    ++pos_;
    hits_ = I.hits;
    misses_ = I.misses;
    last_step_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (sprof) {
        std::printf("step prof: attn %.2f moe %.2f mamba %.2f (sum %.2f) total %.2f ms; hits %llu misses %llu slots %lld; slot_host %.2f ms\n",
                    sp_attn, sp_moe, sp_mamba, sp_attn + sp_moe + sp_mamba, last_step_ms_,
                    (unsigned long long)hits_, (unsigned long long)misses_, (long long)slots_, I.slot_host_ms);
        std::fflush(stdout);
    }
}


// ---------------------------------------------------------------- batched prefill (up to kMaxBatch tokens per call)
void GpuForward::Impl::mamba_batch(uint64_t il, int n) {
    const Layer& L = layers[(size_t)il];
    const int64_t e = (int64_t)g->n_embd;
    const int64_t d_inner = (int64_t)g->ssm_inner;
    const int64_t d_state = (int64_t)g->ssm_state;
    const int64_t n_group = (int64_t)g->ssm_group;
    const int64_t n_head = (int64_t)g->ssm_dt_rank;
    const int64_t d_conv = (int64_t)g->ssm_conv;
    const int64_t head_dim = d_inner / n_head;
    const int64_t conv_dim = d_inner + 2 * n_group * d_state;
    const int64_t d_in_proj = 2 * d_inner + 2 * n_group * d_state + n_head;
    const int64_t gs = d_inner / n_group;

    static const bool prof_m = std::getenv("STRATA_NEMOTRON_PROF_MAMBA") != nullptr &&
                               std::getenv("STRATA_NEMOTRON_PROF_NOSYNC") == nullptr;
    static double gacc[7] = {0, 0, 0, 0, 0, 0, 0}, hacc[7] = {0, 0, 0, 0, 0, 0, 0};
    static int msample = 0, mbatch = 0;
    int ms = -1;
    if (prof_m) {
        mamba_ev.drain([&](const double* g, const double* h, int n) {
            for (int k = 0; k < 7 && k < n; ++k) { gacc[k] += g[k]; hacc[k] += h[k]; }
            ++msample;
        });
        ms = mamba_ev.begin(st);
    }
    auto pm = [&](int) { if (ms >= 0) mamba_ev.mark(ms, st); };
    pm(-1);
    tc_prefill_cols(L.ssm_in, d_xqb, d_projb, n);
    pm(0);
    k_mamba_conv_b<<<(unsigned)((conv_dim + 255) / 256), 256, 0, st>>>(d_projb, L.cw, L.cb, L.conv_st, d_xbcm, n, (int)d_inner,
                                                                     (int)conv_dim, (int)d_conv, (int)d_in_proj);
    pm(1);
    if (d_state == 128 && head_dim * 8 <= 1024) {
        k_mamba_scan_b_128<<<(unsigned)n_head, (unsigned)(head_dim * 8), 0, st>>>(d_projb, d_xbcm, L.dt_b, L.A, L.D, L.ssm_st, d_attnb,
                                                                              n, (int)n_head, (int)head_dim, (int)n_group,
                                                                              (int)(d_inner + conv_dim), (int)d_inner,
                                                                              (int)(d_inner + n_group * d_state), (int)d_in_proj,
                                                                              (int)conv_dim);
    } else {
        k_mamba_scan_b<<<(unsigned)n_head, (unsigned)(head_dim * 16), 0, st>>>(d_projb, d_xbcm, L.dt_b, L.A, L.D, L.ssm_st, d_attnb, n,
                                                                      (int)n_head, (int)head_dim, (int)d_state, (int)n_group,
                                                                      (int)(d_inner + conv_dim), (int)d_inner,
                                                                      (int)(d_inner + n_group * d_state), (int)d_in_proj,
                                                                      (int)conv_dim);
    }
    pm(2);
    k_mamba_norm_b<<<dim3((unsigned)n_group, (unsigned)n), (unsigned)gs, 0, st>>>(d_projb, d_attnb, L.nw, d_ynormb, n,
                                                                                (int)d_inner, (int)gs, (float)g->eps,
                                                                                (int)d_in_proj);
    pm(3);
    strata::kernels::quantize_q8_1_rows(d_ynormb, n, d_inner, d_xqb, st);
    pm(4);
    tc_prefill_cols(L.ssm_out, d_xqb, d_yb, n);
    pm(5);
    k_add_dev<<<(unsigned)((n * e + 255) / 256), 256, 0, st>>>(d_xb, d_yb, (int)(n * e));
    pm(7);
    if (prof_m && ++mbatch % 23 == 0 && msample) {
        const double d = (double)msample;
        std::printf("mamba gpu ms/batch: in=%.1f conv=%.1f scan=%.1f norm=%.1f quant=%.1f out=%.1f add=%.1f (%d samples)\n",
                    gacc[0] / d, gacc[1] / d, gacc[2] / d, gacc[3] / d, gacc[4] / d, gacc[5] / d, gacc[6] / d, msample);
        std::printf("mamba host ms/batch: in=%.1f conv=%.1f scan=%.1f norm=%.1f quant=%.1f out=%.1f add=%.1f\n",
                    hacc[0] / d, hacc[1] / d, hacc[2] / d, hacc[3] / d, hacc[4] / d, hacc[5] / d, hacc[6] / d);
        std::fflush(stdout);
        for (int k = 0; k < 7; ++k) { gacc[k] = 0.0; hacc[k] = 0.0; }
        msample = 0;
    }
}

void GpuForward::Impl::attn_batch(uint64_t il, int n) {
    const Layer& L = layers[(size_t)il];
    const int64_t e = (int64_t)g->n_embd;
    const int64_t n_head = (int64_t)g->n_head;
    const int64_t kvh = (int64_t)g->kv_heads[(size_t)il];
    const int64_t klen = (int64_t)g->key_len;
    const int64_t vlen = (int64_t)g->value_len;
    const int64_t kvd = kvh * klen;
    const int64_t qdim = n_head * klen;
    __half* kc = d_kc + (size_t)L.attn_slot * (size_t)kv_stride;
    __half* vc = d_vc + (size_t)L.attn_slot * (size_t)kv_stride;

    mmvq_cols(L.aq, d_xqb, d_qb, n);
    mmvq_cols(L.ak, d_xqb, d_kb, n);
    mmvq_cols(L.av, d_xqb, d_vb, n);
    if (const char* dd = std::getenv("STRATA_NEMOTRON_LAYERDUMP")) {
        if (*dd) {
            sync();
            auto dmp = [&](const void* src, size_t count, const char* suf) {
                std::vector<float> h(count);
                cu(cudaMemcpy(h.data(), src, count * sizeof(float), cudaMemcpyDeviceToHost), "ldump qkv");
                char path[1024];
                std::snprintf(path, sizeof path, "%s/gpu_l%02d_%s.bin", dd, (int)il, suf);
                FILE* fp = std::fopen(path, "wb");
                if (fp) { std::fwrite(h.data(), sizeof(float), count, fp); std::fclose(fp); }
            };
            dmp(d_xnb, (size_t)n * (size_t)e, "attn_xn");
            dmp(d_qb, (size_t)n * (size_t)qdim, "attn_q");
            dmp(d_kb, (size_t)n * (size_t)kvd, "attn_k");
            dmp(d_vb, (size_t)n * (size_t)kvd, "attn_v");
        }
    }
    {
        const size_t total = (size_t)n * (size_t)kvd;
        k_kv_store_b<<<(unsigned)((total + 255) / 256), 256, 0, st>>>(d_kb, d_vb, kc + (size_t)pos * (size_t)kvd,
                                                                      vc + (size_t)pos * (size_t)kvd, (int)kvd, n);
    }
    const float kq_scale = 1.0f / std::sqrt((float)klen);
    // the TC flash-attention kernel wants the visible prefix packed by KV head
    {
        const int P = pos + n;
        const int pack_elems = (int)kvh * P * (int)klen;
        const unsigned pg = (unsigned)((pack_elems + 255) / 256);
        const int qelems = n * (int)qdim;
        const bool fa_on = std::getenv("STRATA_NEMOTRON_NO_FA") == nullptr;
        if (fa_on && !d_kpack) {
            // the decode-sized batch_set freed the pack buffers (see batch_set): a short step_many re-makes them
            int64_t kv_max = 1;
            for (size_t k2 = 0; k2 < g->kv_heads.size(); ++k2)
                if ((int64_t)g->kv_heads[k2] > kv_max) kv_max = (int64_t)g->kv_heads[k2];
            cu(cudaMalloc((void**)&d_kpack, (size_t)kv_max * (size_t)max_ctx * (size_t)g->key_len * sizeof(__half)), "d_kpack");
            cu(cudaMalloc((void**)&d_vpack, (size_t)kv_max * (size_t)max_ctx * (size_t)g->value_len * sizeof(__half)), "d_vpack");
        }
        if (fa_on) {
            k_pack_kv<<<pg, 256, 0, st>>>(kc, d_kpack, (int)kvd, (int)kvh, (int)klen, P);
            k_pack_kv<<<pg, 256, 0, st>>>(vc, d_vpack, (int)kvd, (int)kvh, (int)vlen, P);
            k_f32_to_f16<<<(unsigned)((qelems + 255) / 256), 256, 0, st>>>(d_qb, d_qh, qelems);
        }
        static const nemofa::Variant fa_tile = [] {
            const char* fv = std::getenv("STRATA_NEMOTRON_FA_TILE");
            // 4x32 over 16x32, measured 2026-12-18 on two rounds each: 200k prefill 895.8 vs 831.9 tok/s, 32k plain
            // 1265.7 vs 1232.9. 4x32 takes 41 216 B of shared per 256-thread block against 98 816 B for the single
            // 1024-thread 16x32 block, so two blocks stay resident on an SM and one covers the other's slice barriers.
            if (!fv) return nemofa::k4x32;
            if (std::strcmp(fv, "8x32") == 0) return nemofa::k8x32;
            if (std::strcmp(fv, "8x64") == 0) return nemofa::k8x64;
            if (std::strcmp(fv, "4x32") == 0) return nemofa::k4x32;
            if (std::strcmp(fv, "4x64") == 0) return nemofa::k4x64;
            if (std::strcmp(fv, "16x16") == 0) return nemofa::k16x16;
            if (std::strcmp(fv, "12x64") == 0) return nemofa::k12x64;
            if (std::strcmp(fv, "8x16") == 0) return nemofa::k8x16;
            if (std::strcmp(fv, "4x16") == 0) return nemofa::k4x16;
            if (std::strcmp(fv, "2x32") == 0) return nemofa::k2x32;
            return nemofa::k16x32;
        }();
        nemofa::Shape fsh;
        const bool fsh_ok = nemofa::nemofa_shape(fa_tile, n, (int)kvh, &fsh);
        const dim3 grid = fsh.grid, block = fsh.block;
        static unsigned long long* d_faprof = nullptr;
        static unsigned long long* h_faprof = nullptr;   // pinned: the counters are fetched without a stream sync
        static cudaEvent_t fa_ev = nullptr;
        static bool fa_pending = false;
        static const bool fa_prof = std::getenv("STRATA_NEMOTRON_FA_PROF") != nullptr &&
                                    std::getenv("STRATA_NEMOTRON_PROF_NOSYNC") == nullptr;
        unsigned long long* fa_counters = nullptr;
        if (fa_prof) {
            if (fa_pending && cudaEventQuery(fa_ev) == cudaSuccess) {
                fa_pending = false;
                unsigned long long hp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
                std::memcpy(hp, h_faprof, sizeof hp);
                const double ft = (double)(hp[0] + hp[1] + hp[2] + hp[3] + hp[4]) + 1.0;
                std::printf("fa prof n=%d P=%d: Kload %.1f%% QK %.1f%% Vload %.1f%% softmax %.1f%% PV %.1f%%\n", n, P,
                            100.0 * hp[0] / ft, 100.0 * hp[1] / ft, 100.0 * hp[2] / ft, 100.0 * hp[3] / ft,
                            100.0 * hp[4] / ft);
                std::fflush(stdout);
            }
            if (!fa_pending) {
                if (!d_faprof) {
                    cu(cudaMalloc((void**)&d_faprof, 8 * sizeof(unsigned long long)), "fa prof");
                    cu(cudaHostAlloc((void**)&h_faprof, 8 * sizeof(unsigned long long), cudaHostAllocDefault), "fa prof pin");
                    cu(cudaEventCreate(&fa_ev), "fa prof ev");
                }
                cu(cudaMemsetAsync(d_faprof, 0, 8 * sizeof(unsigned long long), st), "fa prof zero");
                fa_counters = d_faprof;
            }
        }
        const bool ok = fa_on && fsh_ok && nemofa::nemofa_launch(grid, block, st, d_qh, d_kpack, d_vpack, d_attnb, n, P, pos,
                                                       (int)n_head, (int)kvh, (int)klen, (int)max_ctx, kq_scale,
                                                       fa_tile, fa_counters);
        if (fa_counters && ok) {
            cu(cudaMemcpyAsync(h_faprof, d_faprof, 8 * sizeof(unsigned long long), cudaMemcpyDeviceToHost, st), "fa prof d2h");
            cu(cudaEventRecord(fa_ev, st), "fa prof ev");
            fa_pending = true;
        }
        if (!ok) {
            // the kernel could not serve this geometry: the per-token path stays as the fallback
            for (int i = 0; i < n; ++i) {
                const int64_t n_pos = pos + i + 1;
                const unsigned tb = (unsigned)((n_pos + 127) / 128);
                k_attn_scores<<<dim3((unsigned)n_head, tb), 128, 0, st>>>(d_qb + (size_t)i * (size_t)qdim, kc, d_scores, (int)n_head,
                                                                  (int)kvh, (int)klen, (int)n_pos, kq_scale);
                k_attn_softmax<<<(unsigned)n_head, 256, 0, st>>>(d_scores, (int)n_pos, (int)n_head);
                k_attn_out<<<(unsigned)n_head, (unsigned)vlen, 0, st>>>(d_scores, vc, d_attnb + (size_t)i * (size_t)(n_head * vlen),
                                                               (int)n_head, (int)kvh, (int)vlen, (int)n_pos);
            }
        }
    }
    if (const char* dd = std::getenv("STRATA_NEMOTRON_LAYERDUMP")) {
        if (*dd) {
            sync();
            const size_t cnt = (size_t)n * (size_t)(n_head * vlen);
            std::vector<float> h(cnt);
            cu(cudaMemcpy(h.data(), d_attnb, cnt * sizeof(float), cudaMemcpyDeviceToHost), "ldump pv");
            char path[1024];
            std::snprintf(path, sizeof path, "%s/gpu_l%02d_attn_pv.bin", dd, (int)il);
            FILE* fp = std::fopen(path, "wb");
            if (fp) { std::fwrite(h.data(), sizeof(float), cnt, fp); std::fclose(fp); }
        }
    }
    strata::kernels::quantize_q8_1_rows(d_attnb, n, n_head * vlen, d_xqb, st);
    mmvq_cols(L.ao, d_xqb, d_yb, n);
    if (const char* dd = std::getenv("STRATA_NEMOTRON_LAYERDUMP")) {
        if (*dd) {
            sync();
            std::vector<float> h((size_t)n * (size_t)e);
            cu(cudaMemcpy(h.data(), d_yb, h.size() * sizeof(float), cudaMemcpyDeviceToHost), "ldump attnout");
            char path[1024];
            std::snprintf(path, sizeof path, "%s/gpu_l%02d_attnout.bin", dd, (int)il);
            FILE* fp = std::fopen(path, "wb");
            if (fp) { std::fwrite(h.data(), sizeof(float), h.size(), fp); std::fclose(fp); }
        }
    }
    k_add_dev<<<(unsigned)((n * e + 255) / 256), 256, 0, st>>>(d_xb, d_yb, (int)(n * e));
}

void GpuForward::Impl::moe_batch_old(uint64_t il, int n) {
    const Layer& L = layers[(size_t)il];
    const LayerWeights& lw = w->layers[(size_t)il];
    const int64_t e = (int64_t)g->n_embd;
    const int64_t n_exp = (int64_t)g->n_expert;
    const int64_t used = (int64_t)g->n_expert_used;
    const int64_t ff = (int64_t)g->expert_ff;
    const int64_t sff = (int64_t)g->shared_ff;

    k_gate_f32_b<<<dim3((unsigned)n_exp, (unsigned)n), 256, 0, st>>>(L.gate, d_xnb, d_routerb, (int)e, (int)n_exp);
    k_moe_topk<<<(unsigned)n, 256, 0, st>>>(d_routerb, L.gbias, d_idxb, d_wb, (int)n_exp, (int)used,
                                            (float)g->expert_weights_scale, (int)g->expert_weights_norm);
    cu(cudaMemcpyAsync(idx_host_b.data(), d_idxb, (size_t)n * (size_t)used * sizeof(int), cudaMemcpyDeviceToHost, st), "idx d2h");
    sync();

    const size_t up_rb = strata::quant::row_bytes((int)lw.ffn_up_exps->type, e);
    const size_t xq_col = (size_t)(e / 32) * 36;   // one q8_1 column of the e-wide activation
    for (int i = 0; i < n; ++i) {
        const uint8_t* xcol = reinterpret_cast<const uint8_t*>(d_xqb) + (size_t)i * xq_col;
        for (int64_t j = 0; j < used; ++j) {
            const int ex = idx_host_b[(size_t)i * (size_t)used + (size_t)j];
            const int s = expert_slot(il, ex);
            const uint8_t* slot = d_slots + (size_t)s * (size_t)slot_bytes;
            const uint8_t* dn_ptr = slot + (size_t)ff * up_rb;
            strata::kernels::native_mmvq((int)lw.ffn_up_exps->type, slot, xcol, d_ff, (int)e, (int)ff, 1, st);
            k_relu_sqr_quantize_q8_1<<<(unsigned)((ff + 255) / 256), 256, 0, st>>>(d_ff, reinterpret_cast<NemQ81*>(d_xq2), (int)ff);
            strata::kernels::native_mmvq((int)lw.ffn_down_exps->type, dn_ptr, d_xq2,
                                         d_ge + ((size_t)i * (size_t)used + (size_t)j) * (size_t)e, (int)ff, (int)e, 1, st);
        }
    }
    // shared expert for all n tokens at once
    mmvq_cols(L.up_shexp, d_xqb, d_ffb, n);
    k_relu_sqr_quantize_q8_1<<<(unsigned)((n * sff + 255) / 256), 256, 0, st>>>(d_ffb, reinterpret_cast<NemQ81*>(d_xq2b),
                                                                               (int)(n * sff));
    mmvq_cols(L.down_shexp, d_xq2b, d_moesb, n);
    k_moe_accum_b<<<dim3((unsigned)((e + 255) / 256), (unsigned)n), 256, 0, st>>>(d_moesb, d_ge, d_wb, d_xb, (int)used, (int)e);
}

void GpuForward::Impl::moe_batch(uint64_t il, int n) {
    static const int moe_mode = std::getenv("STRATA_NEMOTRON_MOE_MODE") ? std::atoi(std::getenv("STRATA_NEMOTRON_MOE_MODE")) : 1;
    if (moe_mode == 0) return moe_batch_old(il, n);
    {
        // diagnostic: router input dump (gpu_lNN_xn.bin) and CPU-input force (STRATA_NEMOTRON_GATE_FORCE_X=DIR)
        const char* ls = std::getenv("STRATA_NEMOTRON_MOE_DUMP_LAYERS");
        bool want = !ls || !*ls;
        if (ls && *ls) {
            for (const char* p = ls; *p;) {
                char* ep = nullptr;
                const long v = std::strtol(p, &ep, 10);
                if (ep == p) break;
                if (v == (long)il) want = true;
                p = (*ep == ',') ? ep + 1 : ep;
            }
        }
        const int64_t e_ = (int64_t)g->n_embd;
        const char* dd = std::getenv("STRATA_NEMOTRON_MOE_DUMP");
        if (want && dd && *dd) {
            std::vector<float> hx((size_t)n * (size_t)e_);
            cu(cudaMemcpy(hx.data(), d_xnb, hx.size() * sizeof(float), cudaMemcpyDeviceToHost), "mdump xn");
            char path[1024];
            std::snprintf(path, sizeof path, "%s/gpu_l%02d_xn.bin", dd, (int)il);
            FILE* fp = std::fopen(path, "wb");
            if (fp) { std::fwrite(hx.data(), 1, hx.size() * sizeof(float), fp); std::fclose(fp); }
        }
        const char* fx = std::getenv("STRATA_NEMOTRON_GATE_FORCE_X");
        if (want && fx && *fx) {
            std::vector<float> hx((size_t)n * (size_t)e_);
            bool okf = true;
            for (int i = 0; i < n && okf; ++i) {
                char path[1024];
                std::snprintf(path, sizeof path, "%s/cpu_l%02d_p%d_xn.bin", fx, (int)il, i);
                FILE* fp = std::fopen(path, "rb");
                if (fp) {
                    okf = std::fread(hx.data() + (size_t)i * (size_t)e_, sizeof(float), (size_t)e_, fp) == (size_t)e_;
                    std::fclose(fp);
                } else {
                    okf = false;
                }
            }
            if (okf) cu(cudaMemcpy(d_xnb, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "force xn");
            else std::fprintf(stderr, "gate force-x: no cpu xn for layer %llu\n", (unsigned long long)il);
        }
    }
    const Layer& L = layers[(size_t)il];
    const LayerWeights& lw = w->layers[(size_t)il];
    const int64_t e = (int64_t)g->n_embd;
    const int64_t n_exp = (int64_t)g->n_expert;
    const int64_t used = (int64_t)g->n_expert_used;
    const int64_t ff = (int64_t)g->expert_ff;
    const int64_t sff = (int64_t)g->shared_ff;

    k_gate_f32_b<<<dim3((unsigned)n_exp, (unsigned)n), 256, 0, st>>>(L.gate, d_xnb, d_routerb, (int)e, (int)n_exp);
    k_moe_topk<<<(unsigned)n, 256, 0, st>>>(d_routerb, L.gbias, d_idxb, d_wb, (int)n_exp, (int)used,
                                            (float)g->expert_weights_scale, (int)g->expert_weights_norm);
    const int64_t pairs = (int64_t)n * used;
    const size_t colq = (size_t)(e / 32) * 36;
    const size_t colq2 = (size_t)(ff / 32) * 36;
    static const bool prof_mo = std::getenv("STRATA_NEMOTRON_PROF_MOE") != nullptr &&
                                std::getenv("STRATA_NEMOTRON_PROF_NOSYNC") == nullptr;
    static const long kMoeTrack = 16;   // expert groups whose up/relu/down get their own events
    static double mgacc[7] = {0, 0, 0, 0, 0, 0, 0}, mhacc[7] = {0, 0, 0, 0, 0, 0, 0}, mgspan = 0.0;
    static long mtracked = 0;
    // the kernel curve is steep below T=256 (8.38 TF/s at T=64 against 14.66 at T=384), so a layer whose groups are
    // uneven costs time the average-T estimate hides; this histogram says which side of the cliff the real batches run
    static long long k_hist[5] = {0, 0, 0, 0, 0};   // k<64, 64..127, 128..255, 256..511, >=512
    static long long k_rows = 0, k_groups = 0, k_rows_b[5] = {0, 0, 0, 0, 0};
    static int k_min = 2147483647, k_max = 0;
    static int msamples = 0;
    int mslot = -1;
    if (prof_mo) {
        moe_ev.drain([&](const double* g, const double* h, int n) {
            if (n < 4) return;
            // slot layout: [pre-shared when the routing is async] gather | (up,relu,down) x tr | rest | accum | tail
            const int off = route_async_on() ? 1 : 0;
            const int tr = (n - 4 - off) / 3;
            if (off) { mgacc[6] += g[0]; mhacc[6] += h[0]; }   // the shared chain now runs before the host sort
            mgacc[0] += g[off]; mhacc[0] += h[off];
            for (int i = 0; i < tr; ++i) {
                mgacc[1] += g[off + 1 + 3 * i]; mhacc[1] += h[off + 1 + 3 * i];
                mgacc[2] += g[off + 2 + 3 * i]; mhacc[2] += h[off + 2 + 3 * i];
                mgacc[3] += g[off + 3 + 3 * i]; mhacc[3] += h[off + 3 + 3 * i];
            }
            mgacc[4] += g[off + 1 + 3 * tr]; mhacc[4] += h[off + 1 + 3 * tr];   // the groups after the tracked window
            mgacc[5] += g[off + 2 + 3 * tr]; mhacc[5] += h[off + 2 + 3 * tr];   // group accumulation
            if (!off) { mgacc[6] += g[3 + 3 * tr]; mhacc[6] += h[3 + 3 * tr]; } // shared expert + residual add
            double gs = 0.0;
            for (int i = 0; i < n; ++i) gs += g[i];
            mgspan += gs;
            mtracked += tr; ++msamples;
        });
        mslot = moe_ev.begin(st);
    }
    // the buckets follow the chronological slot order, not the argument: the shared chain runs before the group loop
    // in the async routing arm and after it in the serial one, and the labels must mean the same thing in both
    auto mm = [&](int) { if (mslot >= 0) moe_ev.mark(mslot, st); };
    // The shared chain reads d_xqb and writes d_moesb, none of which the grouped path touches, so it can occupy the
    // GPU while the host reads the expert ids back; the pinned copies keep the read-back off the compute stream, so
    // the wait covers gate+topk only instead of everything queued before it.
    const bool route_async = route_ready();
    if (route_async) {
        cu(cudaEventRecord(route_ev, st), "route ev");
        cu(cudaStreamWaitEvent(st_route, route_ev, 0), "route ev wait");
        cu(cudaMemcpyAsync(idx_pin, d_idxb, (size_t)pairs * sizeof(int), cudaMemcpyDeviceToHost, st_route), "idx d2h pin");
        cu(cudaEventRecord(route_d2h, st_route), "route d2h");
        tc_prefill_cols(L.up_shexp, d_xqb, d_ffb, n);
        k_relu_sqr_quantize_q8_1<<<(unsigned)((n * sff + 255) / 256), 256, 0, st>>>(d_ffb, reinterpret_cast<NemQ81*>(d_xq2b),
                                                                                   (int)(n * sff));
        tc_prefill_cols(L.down_shexp, d_xq2b, d_moesb, n);
        mm(6);
        cu(cudaEventSynchronize(route_d2h), "route d2h sync");
        std::memcpy(idx_host_b.data(), idx_pin, (size_t)pairs * sizeof(int));
    } else {
        cu(cudaMemcpyAsync(idx_host_b.data(), d_idxb, (size_t)pairs * sizeof(int), cudaMemcpyDeviceToHost, st), "idx d2h");
        sync();
    }
    // diagnostic: MoE routing dump (STRATA_NEMOTRON_MOE_DUMP=DIR, STRATA_NEMOTRON_MOE_DUMP_LAYERS=24,27)
    if (const char* dd = std::getenv("STRATA_NEMOTRON_MOE_DUMP")) {
        if (*dd) {
            const char* ls = std::getenv("STRATA_NEMOTRON_MOE_DUMP_LAYERS");
            bool want = !ls || !*ls;
            if (ls && *ls) {
                for (const char* p = ls; *p;) {
                    char* ep = nullptr;
                    const long v = std::strtol(p, &ep, 10);
                    if (ep == p) break;
                    if (v == (long)il) want = true;
                    p = (*ep == ',') ? ep + 1 : ep;
                }
            }
            if (want) {
                std::vector<float> hr((size_t)n * (size_t)n_exp), hw((size_t)n * (size_t)used);
                std::vector<int> hi((size_t)n * (size_t)used);
                cu(cudaMemcpy(hr.data(), d_routerb, hr.size() * sizeof(float), cudaMemcpyDeviceToHost), "mdump router");
                cu(cudaMemcpy(hi.data(), d_idxb, hi.size() * sizeof(int), cudaMemcpyDeviceToHost), "mdump idx");
                cu(cudaMemcpy(hw.data(), d_wb, hw.size() * sizeof(float), cudaMemcpyDeviceToHost), "mdump w");
                auto wr = [&](const char* suf, const void* data, size_t bytes) {
                    char path[1024];
                    std::snprintf(path, sizeof path, "%s/gpu_l%02d_%s.bin", dd, (int)il, suf);
                    FILE* fp = std::fopen(path, "wb");
                    if (fp) { std::fwrite(data, 1, bytes, fp); std::fclose(fp); }
                };
                wr("router", hr.data(), hr.size() * sizeof(float));
                wr("idx", hi.data(), hi.size() * sizeof(int));
                wr("w", hw.data(), hw.size() * sizeof(float));
            }
        }
    }

    // diagnostic A: force the CPU router (indices + weights) for the listed layers, GPU expert math unchanged
    if (const char* fd = std::getenv("STRATA_NEMOTRON_MOE_FORCE_DIR")) {
        if (*fd) {
            const char* ls = std::getenv("STRATA_NEMOTRON_MOE_FORCE_LAYERS");
            bool want = !ls || !*ls;
            if (ls && *ls) {
                for (const char* p = ls; *p;) {
                    char* ep = nullptr;
                    const long v = std::strtol(p, &ep, 10);
                    if (ep == p) break;
                    if (v == (long)il) want = true;
                    p = (*ep == ',') ? ep + 1 : ep;
                }
            }
            if (want) {
                std::vector<float> hw((size_t)n * (size_t)used);
                bool okf = true;
                for (int i = 0; i < n && okf; ++i) {
                    char p1[1024], p2[1024];
                    std::snprintf(p1, sizeof p1, "%s/cpu_l%02d_p%d_idx.bin", fd, (int)il, i);
                    std::snprintf(p2, sizeof p2, "%s/cpu_l%02d_p%d_w.bin", fd, (int)il, i);
                    FILE* f1 = std::fopen(p1, "rb");
                    FILE* f2 = std::fopen(p2, "rb");
                    if (f1 && f2) {
                        okf = std::fread(idx_host_b.data() + (size_t)i * used, sizeof(int), (size_t)used, f1) == (size_t)used &&
                              std::fread(hw.data() + (size_t)i * used, sizeof(float), (size_t)used, f2) == (size_t)used;
                    } else {
                        okf = false;
                    }
                    if (f1) std::fclose(f1);
                    if (f2) std::fclose(f2);
                }
                if (okf) {
                    cu(cudaMemcpy(d_wb, hw.data(), hw.size() * sizeof(float), cudaMemcpyHostToDevice), "force w");
                } else {
                    std::fprintf(stderr, "force-cpu routing: no dump for layer %llu\n", (unsigned long long)il);
                }
            }
        }
    }
    // group the (token, expert) pairs by expert: the grouped row r holds the original pair order[r], and
    // the expert groups are the runs of equal expert ids inside it. Counting sort over the n_exp buckets keeps
    // the stable order of std::stable_sort (pairs of an expert stay in pair order) at O(pairs).
    std::vector<int> cnt((size_t)n_exp + 1, 0);
    for (int64_t p = 0; p < pairs; ++p) cnt[(size_t)idx_host_b[(size_t)p] + 1]++;
    for (int64_t ex = 0; ex < n_exp; ++ex) cnt[(size_t)ex + 1] += cnt[(size_t)ex];
    // the grouped rows are runs of equal expert ids, and the pins are reused one layer later: the routing wait of
    // that layer happens before this sort writes them again, so no in-flight H2D can be overwritten
    int* lt = route_async ? list_pin : list_tok.data();
    int* op = route_async ? old_pin : old_pos.data();
    int* ip = route_async ? inv_pin : inv_pair.data();
    for (int64_t p = 0; p < pairs; ++p) {
        const int ex = idx_host_b[(size_t)p];
        const int r = cnt[(size_t)ex]++;
        lt[(size_t)r] = (int)(p / used);
        op[(size_t)r] = (int)p;
        ip[(size_t)p] = r;
    }
    cu(cudaMemcpyAsync(d_list_tok, lt, (size_t)pairs * sizeof(int), cudaMemcpyHostToDevice, st), "list tok");
    cu(cudaMemcpyAsync(d_old_pos, op, (size_t)pairs * sizeof(int), cudaMemcpyHostToDevice, st), "old pos");
    cu(cudaMemcpyAsync(d_inv_pair, ip, (size_t)pairs * sizeof(int), cudaMemcpyHostToDevice, st), "inv pair");

    const double loop_t0 = prof_mo ? EvProf::now_ms() : 0.0;
    long ngrp = 0;
    const int gather_bpr = (int)((colq + 255) / 256);
    k_gather_cols<<<(unsigned)((size_t)pairs * (size_t)gather_bpr), 256, 0, st>>>((const uint8_t*)d_xqb, d_gxq, d_list_tok,
                                                                                 (int)pairs, (int)colq, gather_bpr);
    // a rejected launch used to be invisible here: the gather is the first kernel after the routing sort, so an
    // oversized grid left the previous group's columns in d_gxq and the layer produced plausible-looking garbage
    if (const cudaError_t le = cudaGetLastError(); le != cudaSuccess) {
        static bool warned_launch = false;
        if (!warned_launch) {
            warned_launch = true;
            std::fprintf(stderr, "nemotron gpu: moe batch %lld x %d gather launch failed: %s\n",
                         (long long)pairs, (int)used, cudaGetErrorString(le));
        }
    }
    mm(0);

    const size_t up_rb = strata::quant::row_bytes((int)lw.ffn_up_exps->type, e);
    static const bool no_tc = std::getenv("STRATA_NEMOTRON_NO_TC") != nullptr;
    // the grouped rows are runs of equal expert ids in increasing ex and cnt holds the run ends, so the whole
    // expert sequence is known before the first upload — that is what lets the staging run ahead of the compute
    std::vector<int> g_ex;
    std::vector<int64_t> g_r0;
    g_ex.reserve((size_t)n_exp);
    g_r0.reserve((size_t)n_exp);
    for (int64_t ex = 0; ex < n_exp; ++ex) {
        const int64_t a = ex ? (int64_t)cnt[(size_t)ex - 1] : 0;
        if ((int64_t)cnt[(size_t)ex] > a) { g_ex.push_back((int)ex); g_r0.push_back(a); }
    }
    const int ngroups = (int)g_ex.size();
    // a prefetched slot may only be overwritten when it holds another layer's weights: with fewer slots than experts
    // the LRU would evict weights that the already queued kernels of this layer still read
    int depth = std::min(prefetch_depth(), kStage - 2);
    if (depth > 0 && n_slots < n_exp) {
        static bool warned_narrow = false;
        if (!warned_narrow) {
            std::fprintf(stderr, "nemotron gpu: %lld expert slots below %lld experts, slot prefetch disabled\n",
                         (long long)n_slots, (long long)n_exp);
            warned_narrow = true;
        }
        depth = 0;
    }
    std::vector<int> g_slot((size_t)ngroups, -1);
    std::vector<int64_t> g_job((size_t)ngroups, -1);
    int pf = 0;
    for (int gi = 0; gi < ngroups; ++gi) {
        while (pf < ngroups && pf <= gi + depth) {
            bool fresh = false;
            g_slot[(size_t)pf] = slot_reserve(il, g_ex[(size_t)pf], &fresh);
            if (fresh) g_job[(size_t)pf] = slot_publish(il, g_ex[(size_t)pf], g_slot[(size_t)pf]);
            ++pf;
        }
        const int64_t r0 = g_r0[(size_t)gi];
        const int64_t r1 = gi + 1 < ngroups ? g_r0[(size_t)gi + 1] : pairs;
        const int64_t k = r1 - r0;
        if (prof_mo) {
            static const int kBEdges[] = {64, 128, 256, 512};
            int b = 0;
            while (b < 4 && k >= kBEdges[b]) ++b;
            ++k_hist[b];
            k_rows_b[b] += (long long)k;
            k_rows += (long long)k;
            ++k_groups;
            k_min = std::min(k_min, (int)k);
            k_max = std::max(k_max, (int)k);
        }
        const int64_t off = r0;
        const int sl = g_slot[(size_t)gi];
        if (g_job[(size_t)gi] >= 0) slot_finish(sl, g_job[(size_t)gi]);
        const uint8_t* slot = d_slots + (size_t)sl * (size_t)slot_bytes;
        const uint8_t* dn_ptr = slot + (size_t)ff * up_rb;
        const auto st_up = strata::kernels::dense_i8_tc_prefill_from_q8(
            d_gxq + (size_t)off * colq, (int)lw.ffn_up_exps->type, slot, d_gff + (size_t)off * (size_t)ff, k, ff, e, ff, 0.0f, st);
        if (std::getenv("STRATA_NEMOTRON_PROF_MOE") != nullptr && st_up != strata::kernels::DenseI8PrefillStatus::Submitted) {
            static int fb_up_n = 0;
            if (fb_up_n++ < 5) {
                std::printf("UP fallback: status=%d k=%lld type=%d\n", (int)st_up, (long long)k, (int)lw.ffn_up_exps->type);
                std::fflush(stdout);
            }
        }
        if (no_tc || st_up != strata::kernels::DenseI8PrefillStatus::Submitted) {
            for (int64_t r = 0; r < k; ++r)
                strata::kernels::native_mmvq((int)lw.ffn_up_exps->type, slot,
                                             d_gxq + (size_t)(off + r) * colq, d_gff + (size_t)(off + r) * (size_t)ff,
                                             (int)e, (int)ff, 1, st);
        }
        const bool mtrack = mslot >= 0 && ngrp < kMoeTrack;
        if (mtrack) mm(2);
        k_relu_sqr_quantize_q8_1<<<(unsigned)(((size_t)k * (size_t)ff + 255) / 256), 256, 0, st>>>(
            d_gff + (size_t)off * (size_t)ff, reinterpret_cast<NemQ81*>(d_gxq2 + (size_t)off * colq2), (int)(k * ff));
        if (mtrack) mm(1);
        const auto st_dn = strata::kernels::dense_i8_tc_prefill_from_q8(
            d_gxq2 + (size_t)off * colq2, (int)lw.ffn_down_exps->type, dn_ptr, d_ge + (size_t)off * (size_t)e, k, e, ff, e, 0.0f, st);
        if (no_tc || st_dn != strata::kernels::DenseI8PrefillStatus::Submitted) {
            for (int64_t r = 0; r < k; ++r)
                strata::kernels::native_mmvq((int)lw.ffn_down_exps->type, dn_ptr,
                                             d_gxq2 + (size_t)(off + r) * colq2, d_ge + (size_t)(off + r) * (size_t)e,
                                             (int)ff, (int)e, 1, st);
        }
        if (mtrack) mm(3);
        if (prof_mo) ++ngrp;
    }
                                // the grouped rows go back into the original (token, top-k) pair order, so the proven accumulation
    // (shared expert + weighted expert rows) can be reused unchanged
    mm(5);
    k_moe_group_accum<<<dim3((unsigned)((e + 255) / 256), (unsigned)n), 256, 0, st>>>(d_ge, d_inv_pair, d_wb, d_xb,
                                                                                     (int)used, (int)e);
    if (const char* dd = std::getenv("STRATA_NEMOTRON_LAYERDUMP")) {
        if (*dd) {
            sync();
            std::vector<float> h((size_t)n * (size_t)e);
            cu(cudaMemcpy(h.data(), d_xb, h.size() * sizeof(float), cudaMemcpyDeviceToHost), "ldump moexb1");
            char path[1024];
            std::snprintf(path, sizeof path, "%s/gpu_l%02d_moexb1.bin", dd, (int)il);
            FILE* fp = std::fopen(path, "wb");
            if (fp) { std::fwrite(h.data(), sizeof(float), h.size(), fp); std::fclose(fp); }
        }
    }
    mm(4);
    if (!route_async) {
        tc_prefill_cols(L.up_shexp, d_xqb, d_ffb, n);
        k_relu_sqr_quantize_q8_1<<<(unsigned)((n * sff + 255) / 256), 256, 0, st>>>(d_ffb, reinterpret_cast<NemQ81*>(d_xq2b),
                                                                               (int)(n * sff));
        tc_prefill_cols(L.down_shexp, d_xq2b, d_moesb, n);
    }
    if (const char* dd = std::getenv("STRATA_NEMOTRON_LAYERDUMP")) {
        if (*dd) {
            sync();
            std::vector<float> h((size_t)n * (size_t)e);
            cu(cudaMemcpy(h.data(), d_moesb, h.size() * sizeof(float), cudaMemcpyDeviceToHost), "ldump shared");
            char path[1024];
            std::snprintf(path, sizeof path, "%s/gpu_l%02d_shared.bin", dd, (int)il);
            FILE* fp = std::fopen(path, "wb");
            if (fp) { std::fwrite(h.data(), sizeof(float), h.size(), fp); std::fclose(fp); }
        }
    }
    k_add_dev<<<(unsigned)((n * e + 255) / 256), 256, 0, st>>>(d_xb, d_moesb, (int)(n * e));
    mm(9);
    if (prof_mo) {
        static int mwin = 0;
        static double w_loop = 0.0, p_slot = 0.0, p_stage = 0.0, p_copy = 0.0, p_dma = 0.0, p_sw = 0.0;
        static long long w_groups = 0, p_bytes = 0;
        w_loop += EvProf::now_ms() - loop_t0;
        w_groups += ngrp;
        if (++mwin % 23 == 0 && msamples) {
            const double d = (double)msamples, wd = (double)mwin;
            std::printf("moe gpu ms/batch: gather=%.1f up+slot=%.1f relu=%.1f down=%.1f rest=%.1f accum=%.1f shared=%.1f "
                        "| span=%.1f  (%d samples, %.1f of %.1f groups tracked)\n",
                        mgacc[0] / d, mgacc[1] / d, mgacc[2] / d, mgacc[3] / d, mgacc[4] / d, mgacc[5] / d, mgacc[6] / d,
                        mgspan / d, msamples, (double)mtracked / d, (double)w_groups / wd);
            std::printf("moe host ms/batch: gather=%.1f up+slot=%.1f relu=%.1f down=%.1f rest=%.1f accum=%.1f shared=%.1f "
                        "| loop=%.1f\n",
                        mhacc[0] / d, mhacc[1] / d, mhacc[2] / d, mhacc[3] / d, mhacc[4] / d, mhacc[5] / d, mhacc[6] / d,
                        w_loop / wd);
            std::printf("moe staging ms/batch: slot_host=%.1f stage_wait=%.1f copy_wait=%.1f dma_enq=%.1f stream_wait=%.1f "
                        "| h2d=%.2f GB\n",
                        (slot_host_ms - p_slot) / wd, (stage_wait_ms - p_stage) / wd, (copy_wait_ms - p_copy) / wd,
                        (dma_enq_ms - p_dma) / wd, (stream_wait_ms - p_sw) / wd,
                        (double)(staged_bytes - p_bytes) / (wd * 1073741824.0));
            const double mean_k = k_groups ? (double)k_rows / (double)k_groups : 0.0;
            std::printf("moe group k: %lld groups, mean %.0f, min %d, max %d, buckets <64/%lld 64-127/%lld "
                        "128-255/%lld 256-511/%lld >=512/%lld\n",
                        k_groups, mean_k, k_min == 2147483647 ? 0 : k_min, k_max,
                        k_hist[0], k_hist[1], k_hist[2], k_hist[3], k_hist[4]);
            std::printf("moe group rows: %lld%% in k<64, %lld%% in 64-127, %lld%% in 128-255, %lld%% in 256-511, "
                        "%lld%% in >=512\n",
                        k_rows ? 100 * k_rows_b[0] / k_rows : 0, k_rows ? 100 * k_rows_b[1] / k_rows : 0,
                        k_rows ? 100 * k_rows_b[2] / k_rows : 0, k_rows ? 100 * k_rows_b[3] / k_rows : 0,
                        k_rows ? 100 * k_rows_b[4] / k_rows : 0);
            std::fflush(stdout);
            p_slot = slot_host_ms; p_stage = stage_wait_ms; p_copy = copy_wait_ms; p_dma = dma_enq_ms; p_sw = stream_wait_ms;
            p_bytes = staged_bytes;
            for (int k = 0; k < 7; ++k) { mgacc[k] = 0.0; mhacc[k] = 0.0; }
            mgspan = 0.0; mtracked = 0; msamples = 0; mwin = 0; w_loop = 0.0; w_groups = 0;
            k_rows = 0; k_groups = 0; k_min = 2147483647; k_max = 0;
            for (int b = 0; b < 5; ++b) { k_hist[b] = 0; k_rows_b[b] = 0; }
        }
    }
    }

void GpuForward::set_batch_cap(int n) {
    batch_cap_ = n;
    if (impl_) impl_->batch_cap = n;
}

void GpuForward::resize_batch(int n) {
    if (!impl_ || n <= 0) return;
    impl_->batch_set(n);
    batch_cap_ = impl_->batch_cap;
    slots_ = (uint64_t)impl_->n_slots;
}

void GpuForward::save_prefix_snapshot(const int32_t* tokens, int64_t n) {
    if (!impl_ || n <= 0) return;
    Impl& I = *impl_;
    I.sync();
    const size_t nc = (size_t)I.mamba_slots * (size_t)I.conv_state_per;
    const size_t ns = (size_t)I.mamba_slots * (size_t)I.ssm_state_per;
    I.snap_conv.resize(nc);
    I.snap_ssm.resize(ns);
    if (nc) cu(cudaMemcpy(I.snap_conv.data(), I.d_conv_st, nc * sizeof(float), cudaMemcpyDeviceToHost), "snap conv");
    if (ns) cu(cudaMemcpy(I.snap_ssm.data(), I.d_ssm_st, ns * sizeof(float), cudaMemcpyDeviceToHost), "snap ssm");
    I.snap_tokens.assign(tokens, tokens + n);
    I.snap_pos = n;
}

int64_t GpuForward::try_resume_prefix(const int32_t* tokens, int64_t n) {
    if (!impl_ || n <= 0) return 0;
    Impl& I = *impl_;
    const int64_t m = I.snap_pos;
    if (m <= 0 || n < m || (int64_t)I.snap_tokens.size() != m) return 0;
    if (std::memcmp(I.snap_tokens.data(), tokens, (size_t)m * sizeof(int32_t)) != 0) return 0;
    const size_t nc = (size_t)I.mamba_slots * (size_t)I.conv_state_per;
    const size_t ns = (size_t)I.mamba_slots * (size_t)I.ssm_state_per;
    if (nc) cu(cudaMemcpyAsync(I.d_conv_st, I.snap_conv.data(), nc * sizeof(float), cudaMemcpyHostToDevice, I.st), "restore conv");
    if (ns) cu(cudaMemcpyAsync(I.d_ssm_st, I.snap_ssm.data(), ns * sizeof(float), cudaMemcpyHostToDevice, I.st), "restore ssm");
    pos_ = m;
    I.pos = m;
    return m;
}

void GpuForward::step_many(const int32_t* tokens, int n) {
    if (n <= 0) return;
    if (n == 1) {
        step(tokens[0]);
        return;
    }
    Impl& I = *impl_;
    if (n > I.batch_cap) {
        prefill(tokens, n, false);   // STRATA_NEMOTRON_BAND makes a whole-prompt call sweep the layers band-major
        return;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const Geometry& g = *I.g;
    const Weights& w = *I.w;
    const int64_t e = (int64_t)g.n_embd;
    I.pos = pos_;
    for (int i = 0; i < n; ++i) {
        dequant_row_to(I.embed_cpu, tokens[i], I.x_.data());
        cu(cudaMemcpyAsync(I.d_xb + (size_t)i * (size_t)e, I.x_.data(), (size_t)e * sizeof(float), cudaMemcpyHostToDevice, I.st),
           "embed h2d");
    }
    // diagnostic: dump the batch residual stream rows as raw float32 (STRATA_NEMOTRON_LAYERDUMP=DIR)
    static const char* ldump = std::getenv("STRATA_NEMOTRON_LAYERDUMP");
    auto dump_xb = [&](const char* what) {
        if (!ldump || !*ldump) return;
        I.sync();
        std::vector<float> hb((size_t)n * (size_t)e);
        cu(cudaMemcpy(hb.data(), I.d_xb, hb.size() * sizeof(float), cudaMemcpyDeviceToHost), "ldump xb");
        char path[1024];
        std::snprintf(path, sizeof path, "%s/gpu_%s.bin", ldump, what);
        FILE* fp = std::fopen(path, "wb");
        if (fp) { std::fwrite(hb.data(), sizeof(float), hb.size(), fp); std::fclose(fp); }
    };
    dump_xb("e");
    const bool prof_on = I.prof && I.prof_left > 0;
    if (prof_on) cu(cudaEventRecord(I.prof_ev[0], I.st), "prof ev0");
    for (uint64_t il = 0; il < g.n_trunk; ++il) {
        const LayerWeights& lw = w.layers[(size_t)il];
        k_rmsnorm_rows<<<(unsigned)n, 256, 0, I.st>>>(I.d_xb, I.layers[(size_t)il].norm, I.d_xnb, (int)e, (float)g.eps);
        if (const char* fx = std::getenv("STRATA_NEMOTRON_ATTN_FORCE_X")) {
            if (*fx) {
                const char* fl = std::getenv("STRATA_NEMOTRON_ATTN_FORCE_LAYER");
                const int flayer = fl ? std::atoi(fl) : 42;
                if ((int)il == flayer) {
                    std::vector<float> hx((size_t)n * (size_t)e);
                    bool okf = true;
                    for (int i = 0; i < n && okf; ++i) {
                        char path[1024];
                        std::snprintf(path, sizeof path, "%s/cpu_p%d_l%02d_attn_xn.bin", fx, i, (int)il);
                        FILE* fp = std::fopen(path, "rb");
                        if (fp) {
                            okf = std::fread(hx.data() + (size_t)i * (size_t)e, sizeof(float), (size_t)e, fp) == (size_t)e;
                            std::fclose(fp);
                        } else {
                            okf = false;
                        }
                    }
                    if (okf) cu(cudaMemcpy(I.d_xnb, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "attn force xn");
                    else std::fprintf(stderr, "attn force-x: no cpu xn for layer %llu\n", (unsigned long long)il);
                }
            }
        }
        strata::kernels::quantize_q8_1_rows(I.d_xnb, n, e, I.d_xqb, I.st);
        if (lw.is_mamba) I.mamba_batch(il, n);
        else if (lw.is_attn) I.attn_batch(il, n);
        else I.moe_batch(il, n);
        cu(cudaEventRecord(I.slots_free_ev, I.st), "slots free");
        {
            char dnm[16];
            std::snprintf(dnm, sizeof dnm, "l%02d", (int)il);
            dump_xb(dnm);
        }
        if (std::getenv("STRATA_NEMOTRON_TRACE") != nullptr) {
            I.sync();
            const cudaError_t ce = cudaGetLastError();
            if (ce != cudaSuccess) {
                std::printf("CUDA ERR at layer %llu: %s\n", (unsigned long long)il, cudaGetErrorString(ce));
                std::fflush(stdout);
                return;
            }
        }
        if (prof_on) cu(cudaEventRecord(I.prof_ev[(size_t)il + 1], I.st), "prof ev");
    }
    // final norm for all rows; logits only for the last token
    k_rmsnorm_rows<<<(unsigned)n, 256, 0, I.st>>>(I.d_xb, I.d_outnorm, I.d_xnb, (int)e, (float)g.eps);
    strata::kernels::quantize_q8_1_rows(I.d_xnb, n, e, I.d_xqb, I.st);
    {
        const int i = n - 1;
        const void* xq_last = reinterpret_cast<const uint8_t*>(I.d_xqb) + (size_t)i * (size_t)(e / 32) * 36;
        strata::kernels::native_mmvq(I.head.type, I.head.w, xq_last, I.d_y, (int)I.head.n_in, (int)I.head.n_out, 1, I.st);
    }
    I.d2h(logits_.data(), I.d_y, (int)g.n_vocab);
    I.d2h(I.x_.data(), I.d_xb + (size_t)(n - 1) * (size_t)e, (int)e);
    I.sync();
    if (prof_on) {
        double sm = 0, sa = 0, sf = 0;
        for (uint64_t il = 0; il < g.n_trunk; ++il) {
            float ms = 0.0f;
            cu(cudaEventElapsedTime(&ms, I.prof_ev[(size_t)il], I.prof_ev[(size_t)il + 1]), "elapsed");
            const LayerWeights& lw = w.layers[(size_t)il];
            if (lw.is_mamba) sm += ms;
            else if (lw.is_attn) sa += ms;
            else sf += ms;
        }
        const double tot = sm + sa + sf;
        std::printf("profile batch n=%d: mamba %.2f ms (%.2f/tok), attn %.2f (%.2f/tok), moe %.2f (%.2f/tok), total %.2f (%.2f/tok); hits %llu misses %llu\n",
                    n, sm, sm / n, sa, sa / n, sf, sf / n, tot, tot / n, (unsigned long long)I.hits, (unsigned long long)I.misses);
        std::fflush(stdout);
        if (std::getenv("STRATA_NEMOTRON_PROFILE_ALL") == nullptr && --I.prof_left == 0) I.prof = false;
    }
    pos_ += n;
    I.pos = pos_;
    hits_ = I.hits;
    misses_ = I.misses;
    last_step_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

void GpuForward::prefill(const int32_t* tokens, int64_t n, bool timing) {
    Impl& I = *impl_;
    // STRATA_NEMOTRON_PBATCH widens the batched-prefill buffers for the whole prompt, which puts more rows into
    // every expert group: batch_cap * n_expert_used / n_expert, so 8192 is T=384 per expert where the kernel bench
    // measures 14.66/15.81 TFLOP/s against 16.08/19.60 at T=1024. It does not pay: the buffers are linear in
    // batch_cap and batch_set takes the expert slots out of whatever the wider buffers leave, so at ctx 40960 the
    // 508 prefill slots fall to 33 - below the 128 experts of one layer, which is what the band relies on. Measured
    // on the band: 32k prompt 1301 -> 1561 tok/s, 200k 921 -> 919. Shifting the chunk boundary is also not
    // bit-exact (32k logits cos 0.994, argmax stable): an experiment knob, not a faster default. A failed resize
    // restores the previous cap.
    if (const char* pb = std::getenv("STRATA_NEMOTRON_PBATCH")) {
        const int want = std::atoi(pb);
        if (want > I.batch_cap && want <= Impl::kMaxBatch) {
            const int old = I.batch_cap;
            try {
                resize_batch(want);
            } catch (...) {
                resize_batch(old);
            }
            if (timing) std::printf("pbatch %d -> %d (slots %lld)\n", old, I.batch_cap, (long long)I.n_slots);
        }
    }
    const int band = band_chunks();
    if (band >= 2 && n >= (int64_t)band * I.batch_cap && prefill_band(tokens, n, band, timing)) return;
    using clk = std::chrono::steady_clock;
    for (int64_t off = 0; off < n; off += I.batch_cap) {
        const int cn = (int)std::min<int64_t>(I.batch_cap, n - off);
        const auto ts = clk::now();
        step_many(tokens + off, cn);
        if (timing) {
            const double dt = std::chrono::duration<double>(clk::now() - ts).count();
            std::printf("prompt[%lld..%lld] %d tok %.2fs (%.1f ms/tok)\n", (long long)off, (long long)(off + cn - 1),
                        cn, dt, dt * 1000.0 / (double)cn);
        }
    }
}

// Band prefill: inside a band of chunks the layer loop runs outside the chunk loop, so an MoE layer meets all its
// chunks while its experts are resident once. The weights then cross PCIe once per band (128 experts x 9 MoE
// layers x 5.35 MiB = 6.09 GiB) instead of once per chunk (2836 slot misses x 5.35 MiB x 25 chunks = 419 GiB at
// 200k, measured 2026-12-18); the staging path is DRAM-bound at 6.4 GiB/s, so only the volume can be cut. The
// band's residual stream is what this costs in VRAM. No mamba snapshot is needed: each layer owns its own slot
// row, so the sweep leaves every layer at the band boundary, which is where the next band resumes. Chunk sizes,
// positions and per-chunk kernels are unchanged, so the logits must stay bit-exact.
bool GpuForward::prefill_band(const int32_t* tokens, int64_t n, int band, bool timing) {
    Impl& I = *impl_;
    const Geometry& g = *I.g;
    const Weights& w = *I.w;
    const int64_t e = (int64_t)g.n_embd;
    const int C = I.batch_cap;
    using clk = std::chrono::steady_clock;
    const auto t_all = clk::now();
    float* d_stream = nullptr;
    int nb = band;
    for (; nb >= 2; nb /= 2) {
        if (cudaMalloc((void**)&d_stream, (size_t)nb * C * (size_t)e * sizeof(float)) == cudaSuccess) break;
        cudaGetLastError();
        d_stream = nullptr;
    }
    if (!d_stream) {
        std::printf("band prefill: no room for a %d-chunk stream, using chunk-sequential\n", band);
        std::fflush(stdout);
        return false;
    }
    const bool prof_on = I.prof && I.prof_left > 0;
    double sm = 0, sa = 0, sf = 0;
    if (timing)
        std::printf("band prefill: %d chunks x %d tok = %.0f MiB, %lld bands for %lld tok\n", nb, C,
                    (double)nb * C * (double)e * 4.0 / 1048576.0,
                    (long long)((n + (int64_t)nb * C - 1) / ((int64_t)nb * C)), (long long)n);
    std::fflush(stdout);
    int64_t done = 0;
    while (done < n) {
        const int64_t left = n - done;
        const int64_t bt = left < (int64_t)nb * C ? left : (int64_t)nb * C;
        const int nch = (int)((bt + C - 1) / C);
        const auto ts = clk::now();
        for (int j = 0; j < nch; ++j) {
            const int64_t base = done + (int64_t)j * C;
            const int cn = (int)std::min<int64_t>(C, bt - (int64_t)j * C);
            for (int i = 0; i < cn; ++i) {
                dequant_row_to(I.embed_cpu, tokens[base + i], I.x_.data());
                cu(cudaMemcpyAsync(d_stream + ((size_t)j * C + i) * (size_t)e, I.x_.data(), (size_t)e * sizeof(float),
                                   cudaMemcpyHostToDevice, I.st), "band embed");
            }
        }
        if (prof_on) cu(cudaEventRecord(I.prof_ev[0], I.st), "band ev0");
        for (uint64_t il = 0; il < g.n_trunk; ++il) {
            const LayerWeights& lw = w.layers[(size_t)il];
            for (int j = 0; j < nch; ++j) {
                const int cn = (int)std::min<int64_t>(C, bt - (int64_t)j * C);
                float* rows = d_stream + (size_t)j * C * (size_t)e;
                cu(cudaMemcpyAsync(I.d_xb, rows, (size_t)cn * (size_t)e * sizeof(float), cudaMemcpyDeviceToDevice, I.st),
                   "band in");
                I.pos = pos_ + (int64_t)j * C;   // pos_ is the position at the start of this band
                k_rmsnorm_rows<<<(unsigned)cn, 256, 0, I.st>>>(I.d_xb, I.layers[(size_t)il].norm, I.d_xnb, (int)e, (float)g.eps);
                strata::kernels::quantize_q8_1_rows(I.d_xnb, cn, e, I.d_xqb, I.st);
                if (lw.is_mamba) I.mamba_batch(il, cn);
                else if (lw.is_attn) I.attn_batch(il, cn);
                else I.moe_batch(il, cn);
                cu(cudaEventRecord(I.slots_free_ev, I.st), "slots free");
                cu(cudaMemcpyAsync(rows, I.d_xb, (size_t)cn * (size_t)e * sizeof(float), cudaMemcpyDeviceToDevice, I.st),
                   "band out");
            }
            if (prof_on) cu(cudaEventRecord(I.prof_ev[(size_t)il + 1], I.st), "band ev");
        }
        // final norm and head for the last chunk of the band, as the chunk-sequential path does for every chunk
        const int j_last = nch - 1;
        const int cn_last = (int)std::min<int64_t>(C, bt - (int64_t)j_last * C);
        cu(cudaMemcpyAsync(I.d_xb, d_stream + (size_t)j_last * C * (size_t)e, (size_t)cn_last * (size_t)e * sizeof(float),
                           cudaMemcpyDeviceToDevice, I.st), "band tail");
        k_rmsnorm_rows<<<(unsigned)cn_last, 256, 0, I.st>>>(I.d_xb, I.d_outnorm, I.d_xnb, (int)e, (float)g.eps);
        strata::kernels::quantize_q8_1_rows(I.d_xnb, cn_last, e, I.d_xqb, I.st);
        {
            const void* xq_last = reinterpret_cast<const uint8_t*>(I.d_xqb) + (size_t)(cn_last - 1) * (size_t)(e / 32) * 36;
            strata::kernels::native_mmvq(I.head.type, I.head.w, xq_last, I.d_y, (int)I.head.n_in, (int)I.head.n_out, 1, I.st);
        }
        I.d2h(logits_.data(), I.d_y, (int)g.n_vocab);
        I.d2h(I.x_.data(), I.d_xb + (size_t)(cn_last - 1) * (size_t)e, (int)e);
        I.sync();
        if (prof_on) {
            for (uint64_t il = 0; il < g.n_trunk; ++il) {
                float ms = 0.0f;
                cu(cudaEventElapsedTime(&ms, I.prof_ev[(size_t)il], I.prof_ev[(size_t)il + 1]), "elapsed");
                const LayerWeights& lw = w.layers[(size_t)il];
                if (lw.is_mamba) sm += ms;
                else if (lw.is_attn) sa += ms;
                else sf += ms;
            }
        }
        const int64_t band_first = done;
        pos_ += bt;
        I.pos = pos_;
        done += bt;
        if (timing) {
            const double dt = std::chrono::duration<double>(clk::now() - ts).count();
            std::printf("band[%lld..%lld] %lld tok %.2fs (%.1f ms/tok)\n", (long long)band_first,
                        (long long)(done - 1), (long long)bt, dt, dt * 1000.0 / (double)bt);
            std::fflush(stdout);
        }
    }
    cudaFree(d_stream);
    if (prof_on) {
        const double tot = sm + sa + sf;
        std::printf("profile batch n=%lld: mamba %.2f ms (%.2f/tok), attn %.2f (%.2f/tok), moe %.2f (%.2f/tok), total %.2f (%.2f/tok); hits %llu misses %llu\n",
                    (long long)n, sm, sm / (double)n, sa, sa / (double)n, sf, sf / (double)n, tot, tot / (double)n,
                    (unsigned long long)I.hits, (unsigned long long)I.misses);
        std::fflush(stdout);
        if (std::getenv("STRATA_NEMOTRON_PROFILE_ALL") == nullptr && --I.prof_left == 0) I.prof = false;
    }
    hits_ = I.hits;
    misses_ = I.misses;
    if (timing) {
        const double dt = std::chrono::duration<double>(clk::now() - t_all).count();
        std::printf("band prefill total: %.2fs (%lld tokens, %.1f tok/s)\n", dt, (long long)n, (double)n / (dt > 0.0 ? dt : 1.0));
        std::fflush(stdout);
    }
    return true;
}

const std::vector<float>& GpuForward::hidden() const {
    static const std::vector<float> empty;
    return impl_ ? impl_->x_ : empty;
}

std::string GpuForward::vram_report() const {    if (!impl_) return "";
    const Impl& I = *impl_;
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "gpu: dense %.1f MiB, kv %.1f MiB (max_ctx %lld), slots %lld x %.2f MiB = %.1f MiB; free at init %.0f MiB of %.0f MiB; hits %llu misses %llu; pinned moe layers %d",
                  I.dense_bytes / 1048576.0, I.kv_bytes / 1048576.0, (long long)I.max_ctx, (long long)I.n_slots,
                  I.slot_bytes / 1048576.0, I.slots_bytes / 1048576.0, I.slices_free_b / 1048576.0,
                  I.slices_total_b / 1048576.0, (unsigned long long)I.hits, (unsigned long long)I.misses,
                  I.pinned_moe_layers);
    return buf;
}


// ---------------------------------------------------------------- diagnostic micro-benchmark (--bench-gpu)
void gpu_microbench(const Geometry& g, const Weights& w, int iters) {
    const GgufFile& f = *w.file;
    const LayerWeights* ml = nullptr;
    for (const auto& lw : w.layers) if (lw.is_moe) { ml = &lw; break; }
    if (!ml) return;
    const int64_t e = (int64_t)g.n_embd, ff = (int64_t)g.expert_ff;
    const int up_type = (int)ml->ffn_up_exps->type;
    const size_t up_rb = strata::quant::row_bytes(up_type, e);
    const size_t up_bytes = (size_t)ff * up_rb;
    cudaStream_t st = nullptr;
    cu(cudaStreamCreate(&st), "bench stream");
    void* d_up = nullptr;
    cu(cudaMalloc(&d_up, up_bytes), "d_up");
    cu(cudaMemcpy(d_up, f.tensor_data(*ml->ffn_up_exps), up_bytes, cudaMemcpyHostToDevice), "up copy");
    float* d_x = nullptr;
    cu(cudaMalloc(&d_x, (size_t)e * sizeof(float)), "d_x");
    {
        float* h_x = nullptr;
        cu(cudaHostAlloc((void**)&h_x, (size_t)e * sizeof(float), cudaHostAllocDefault), "h_x");
        for (int64_t i = 0; i < e; ++i) h_x[i] = (float)((i % 17) - 8) * 0.01f;
        cu(cudaMemcpy(d_x, h_x, (size_t)e * sizeof(float), cudaMemcpyHostToDevice), "x copy");
        cu(cudaFreeHost(h_x), "h_x");
    }
    void* d_xq = nullptr;
    cu(cudaMalloc(&d_xq, strata::kernels::native_q8_1_bytes((int)e, 1)), "d_xq1");
    void* d_xq8 = nullptr;
    cu(cudaMalloc(&d_xq8, strata::kernels::native_q8_1_bytes((int)e, 8)), "d_xq8");
    float* d_x8 = nullptr;
    cu(cudaMalloc(&d_x8, (size_t)8 * (size_t)e * sizeof(float)), "d_x8");
    for (int k = 0; k < 8; ++k)
        cu(cudaMemcpy(d_x8 + (size_t)k * (size_t)e, d_x, (size_t)e * sizeof(float), cudaMemcpyDeviceToDevice), "x8 col");
    strata::kernels::native_quantize_q8_1(d_x, d_xq, (int)e, 1, st);
    strata::kernels::native_quantize_q8_1(d_x8, d_xq8, (int)e, 8, st);
    float* d_y = nullptr;
    cu(cudaMalloc(&d_y, (size_t)8 * (size_t)e * sizeof(float)), "d_y");
    cu(cudaStreamSynchronize(st), "bench sync");
    cudaEvent_t a, b;
    cu(cudaEventCreate(&a), "ev a");
    cu(cudaEventCreate(&b), "ev b");
    auto report = [&](const char* what, double bytes_per_call) {
        float ms = 0;
        cu(cudaEventElapsedTime(&ms, a, b), "elapsed");
        const double us = ms * 1000.0 / iters;
        std::printf("bench %-10s: %8.1f us/call  %7.2f GB/s  (%.2f MB/call)\n", what, us, bytes_per_call / (us * 1e3), bytes_per_call / 1048576.0);
        std::fflush(stdout);
    };
    cu(cudaEventRecord(a, st), "ev");
    for (int i = 0; i < iters; ++i) strata::kernels::native_mmvq(up_type, d_up, d_xq, d_y, (int)e, (int)ff, 1, st);
    cu(cudaEventRecord(b, st), "ev");
    cu(cudaStreamSynchronize(st), "sync");
    report("mmvq1", (double)up_bytes);
    cu(cudaEventRecord(a, st), "ev");
    for (int i = 0; i < iters; ++i) strata::kernels::native_mmvq(up_type, d_up, d_xq8, d_y, (int)e, (int)ff, 8, st);
    cu(cudaEventRecord(b, st), "ev");
    cu(cudaStreamSynchronize(st), "sync");
    report("mmvq8", 8.0 * (double)up_bytes);
    cu(cudaEventRecord(a, st), "ev");
    for (int i = 0; i < iters; ++i) strata::kernels::native_quantize_q8_1(d_x, d_xq, (int)e, 1, st);
    cu(cudaEventRecord(b, st), "ev");
    cu(cudaStreamSynchronize(st), "sync");
    report("quant1", (double)e * 4.0);
    void* h_pin = nullptr;
    cu(cudaHostAlloc(&h_pin, up_bytes, cudaHostAllocDefault), "h_pin");
    std::memset(h_pin, 0, up_bytes);
    void* h_page = std::malloc(up_bytes);
    std::memset(h_page, 0, up_bytes);
    cu(cudaEventRecord(a, st), "ev");
    for (int i = 0; i < iters; ++i) cudaMemcpyAsync(d_up, h_page, up_bytes, cudaMemcpyHostToDevice, st);
    cu(cudaEventRecord(b, st), "ev");
    cu(cudaStreamSynchronize(st), "sync");
    report("h2d_page", (double)up_bytes);
    cu(cudaEventRecord(a, st), "ev");
    for (int i = 0; i < iters; ++i) cudaMemcpyAsync(d_up, h_pin, up_bytes, cudaMemcpyHostToDevice, st);
    cu(cudaEventRecord(b, st), "ev");
    cu(cudaStreamSynchronize(st), "sync");
    report("h2d_pin", (double)up_bytes);
    std::free(h_page);
    cu(cudaFreeHost(h_pin), "h_pin");
    {
        // TC prefill GEMM: the up shape (N=ff, K=e) against the down shape (N=e, K=ff)
        const int dn_type = (int)ml->ffn_down_exps->type;
        const size_t dn_rb = strata::quant::row_bytes(dn_type, ff);
        const size_t dn_bytes = (size_t)e * dn_rb;
        void* d_dn = nullptr;
        cu(cudaMalloc(&d_dn, dn_bytes), "d_dn");
        cu(cudaMemcpy(d_dn, f.tensor_data(*ml->ffn_down_exps), dn_bytes, cudaMemcpyHostToDevice), "dn copy");
        static const int kBenchTs[] = {64, 128, 256, 384, 512};
        int tList[5], nT = 0;
        if (const char* bs = std::getenv("STRATA_NEMOTRON_BENCH_T")) {
            const int v = std::atoi(bs);
            if (v > 0) tList[nT++] = v;
        }
        if (!nT) { nT = (int)(sizeof kBenchTs / sizeof *kBenchTs); for (int i = 0; i < nT; ++i) tList[i] = kBenchTs[i]; }
        const int T = tList[nT - 1];
        const size_t xqe = (size_t)T * (e / 32) * 36, xqf = (size_t)T * (ff / 32) * 36;
        void *d_xqe = nullptr, *d_xqf = nullptr;
        float *d_yf = nullptr, *d_ye = nullptr;
        cu(cudaMalloc(&d_xqe, xqe), "xqe"); cu(cudaMalloc(&d_xqf, xqf), "xqf");
        cu(cudaMalloc(&d_yf, (size_t)T * ff * sizeof(float)), "yf"); cu(cudaMalloc(&d_ye, (size_t)T * e * sizeof(float)), "ye");
        cu(cudaMemset(d_xqe, 0, xqe), "m1"); cu(cudaMemset(d_xqf, 0, xqf), "m2");
        // STRATA_NEMOTRON_BENCH_POOL=n replays the n expert weight blocks of a layer instead of one: the engine
        // hands every group a different block, and if the in-situ rate drop is L2 or DRAM behaviour, the curve
        // follows the pool size while a single reused block stays at the peak the plan quotes.
        int pool = 1;
        if (const char* ps = std::getenv("STRATA_NEMOTRON_BENCH_POOL")) pool = std::max(1, std::atoi(ps));
        std::vector<void*> up_pool, dn_pool;
        for (int i = 0; i < pool; ++i) {
            void* u = nullptr;
            void* d = nullptr;
            if (cudaMalloc(&u, up_bytes) != cudaSuccess || cudaMalloc(&d, dn_bytes) != cudaSuccess) break;
            cu(cudaMemcpy(u, f.tensor_data(*ml->ffn_up_exps), up_bytes, cudaMemcpyHostToDevice), "up pool copy");
            cu(cudaMemcpy(d, f.tensor_data(*ml->ffn_down_exps), dn_bytes, cudaMemcpyHostToDevice), "dn pool copy");
            up_pool.push_back(u);
            dn_pool.push_back(d);
        }
        auto prefill = [&](void* xq, int ty, void* w, float* y, int64_t N, int64_t K, const char* tag, int rows,
                           const std::vector<void*>& wp) {
            cu(cudaEventRecord(a, st), "ev");
            for (int i = 0; i < iters; ++i)
                strata::kernels::dense_i8_tc_prefill_from_q8(xq, ty, wp.empty() ? w : wp[(size_t)i % wp.size()],
                                                             y, rows, N, K, N, 0.0f, st);
            cu(cudaEventRecord(b, st), "ev");
            cu(cudaStreamSynchronize(st), "sync");
            float ms = 0; cu(cudaEventElapsedTime(&ms, a, b), "el");
            const double us = ms * 1000.0 / iters;
            const double tflops = 2.0 * rows * (double)N * (double)K / (us * 1e-6) / 1e12;
            std::printf("bench %-10s: %8.1f us/call (T=%d N=%lld K=%lld pool=%d) %6.2f TFLOP/s  %6.2f GB/s\n",
                        tag, us, rows, (long long)N, (long long)K, (int)wp.size() ? (int)wp.size() : 1, tflops,
                        (double)(rows * (size_t)(N / 32) * 36 + (size_t)N * strata::quant::row_bytes(ty, K)
                                 + (size_t)rows * N * sizeof(float)) / (us * 1e3));
            std::fflush(stdout);
        };
        for (int ti = 0; ti < nT; ++ti) {
            const int rows = tList[ti];
            prefill(d_xqe, up_type, d_up, d_yf, ff, e, "tc_up", rows, up_pool);
            prefill(d_xqf, dn_type, d_dn, d_ye, e, ff, "tc_down", rows, dn_pool);
        }
        for (void* p : up_pool) cudaFree(p);
        for (void* p : dn_pool) cudaFree(p);
        cudaFree(d_dn); cudaFree(d_xqe); cudaFree(d_xqf); cudaFree(d_yf); cudaFree(d_ye);
    }
    cu(cudaEventDestroy(a), "ev");
    cu(cudaEventDestroy(b), "ev");
}

}  // namespace strata::nemotron
