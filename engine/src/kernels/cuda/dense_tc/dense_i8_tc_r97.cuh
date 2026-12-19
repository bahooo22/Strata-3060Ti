// dense_tc: R97 (gfx1200/gfx1201) WMMA dense path - kernels, split-k infra, launchers

#pragma once

#if defined(__HIPCC__)
namespace r97_dense {

#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
#define R97_DENSE_HAS_WMMA 1
using i8x8_t  = int __attribute__((ext_vector_type(2)));
using i32x8_t = int __attribute__((ext_vector_type(8)));
__device__ __forceinline__ i32x8_t wmma_s8(i8x8_t a, i8x8_t b, i32x8_t c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}
#else
#define R97_DENSE_HAS_WMMA 0
#endif

constexpr int kMaxSplitK = 8;
constexpr int kMaxSplitOut = 2048;
constexpr int kMaxSplitT = 16;
constexpr int kSplitSlots = 8;
constexpr int kActPad = 264;  // 256B + 8B pad for low-conflict LDS reads

static float* g_split_part[64] = {};
static std::atomic<int> g_split_init[64]{};
static std::atomic<uintptr_t> g_split_stream_key[64][kSplitSlots]{};

static int split_slot_for_stream(int dev, cudaStream_t st) {
    const uintptr_t key = reinterpret_cast<uintptr_t>(st) + 1u;
    for (int i = 0; i < kSplitSlots; ++i) {
        uintptr_t cur = g_split_stream_key[dev][i].load(std::memory_order_acquire);
        if (cur == key) return i;
        if (cur == 0u) {
            uintptr_t expected = 0u;
            if (g_split_stream_key[dev][i].compare_exchange_strong(expected, key, std::memory_order_acq_rel)) {
                return i;
            }
            if (expected == key) return i;
        }
    }
    return -1;
}

static float* ensure_split_part(int dev, cudaStream_t st) {
    if (dev < 0 || dev >= 64) return nullptr;
    const size_t slot_floats = (size_t) kMaxSplitK * (size_t) kMaxSplitT * (size_t) kMaxSplitOut;
    int state = g_split_init[dev].load(std::memory_order_acquire);
    if (state == 1) {
        const int slot = split_slot_for_stream(dev, st);
        return slot >= 0 ? (g_split_part[dev] + (size_t) slot * slot_floats) : nullptr;
    }
    if (state == 2) return nullptr;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (st != nullptr && cudaStreamIsCapturing(st, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone)
        return nullptr;
    int exp = 0;
    if (!g_split_init[dev].compare_exchange_strong(exp, 3, std::memory_order_acq_rel)) {
        if (g_split_init[dev].load(std::memory_order_acquire) != 1) return nullptr;
        const int slot = split_slot_for_stream(dev, st);
        return slot >= 0 ? (g_split_part[dev] + (size_t) slot * slot_floats) : nullptr;
    }
    float* buf = nullptr;
    const size_t bytes = (size_t) kSplitSlots * slot_floats * sizeof(float);
    if (cudaMalloc(&buf, bytes) == cudaSuccess && buf != nullptr) {
        g_split_part[dev] = buf;
        g_split_init[dev].store(1, std::memory_order_release);
        const int slot = split_slot_for_stream(dev, st);
        return slot >= 0 ? (buf + (size_t) slot * slot_floats) : nullptr;
    }
    (void) cudaGetLastError();
    g_split_init[dev].store(2, std::memory_order_release);
    return nullptr;
}

__global__ void __launch_bounds__(256) reduce_split_k_kernel(
    const float* __restrict__ part, float* __restrict__ y, int n_out, int T, int split_k) {
    const int idx = (int) blockIdx.x * 256 + (int) threadIdx.x;
    const int tot = T * n_out;
    if (idx >= tot) return;
    const size_t stride = (size_t) tot;
    float sum = 0.0f;
#pragma unroll
    for (int ks = 0; ks < kMaxSplitK; ++ks) {
        if (ks < split_k) sum += part[(size_t) ks * stride + idx];
    }
    y[idx] = sum;
}

template <int GTYPE>
__device__ __forceinline__ size_t row_bytes_of(int n_in) {
    if constexpr (GTYPE == kTypeQ8_0) return (size_t) (n_in / 32) * 34u;
    else if constexpr (GTYPE == kTypeQ4_K) return (size_t) (n_in / 256) * 144u;
    else if constexpr (GTYPE == kTypeQ5_K) return (size_t) (n_in / 256) * 176u;
    else if constexpr (GTYPE == kTypeQ6_K) return (size_t) (n_in / 256) * 210u;
    else if constexpr (GTYPE == kTypeIQ4_XS) return (size_t) (n_in / 256) * 136u;
    else return 0u;
}

// gfx1201 Wave32 16x16x16 INT8 WMMA single-pass dense verify kernel (T = 1..16).
// 4 waves/CTA = 64 output rows x <=16 tokens per CTA; LDS = 5.25 KB; ~60 VGPRs, 0 spills.
__device__ __forceinline__ uint2 ld64_u(const uint8_t* p) {
    uint2 v;
    __builtin_memcpy(&v, p, 8);
    return v;
}
__device__ __forceinline__ uint32_t ld32_u(const uint8_t* p) {
    uint32_t v;
    __builtin_memcpy(&v, p, 4);
    return v;
}

template <int GTYPE, int WAVES>
__global__ void __launch_bounds__(WAVES * 32) dense_i8_wmma_r97_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    float* __restrict__ out, int n_in, int n_out, int T, int split_k) {
#if R97_DENSE_HAS_WMMA
    __shared__ __align__(8) int8_t s_xq[16][kActPad];
    __shared__ float s_xd[16][8];
    __shared__ float s_xs[16][8];

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    const int row_cta = (int) blockIdx.x * (WAVES * 16);
    const int ks      = (int) blockIdx.y;
    const int row_w   = row_cta + wave * 16;
    const int r_my    = row_w + l16;
    const bool r_ok   = (r_my < n_out);

    const int nb32   = n_in >> 5;
    const int nchunks = (nb32 + 7) >> 3;
    const int c_per  = (nchunks + split_k - 1) / split_k;
    const int c0     = ks * c_per;
    const int c1     = min(nchunks, c0 + c_per);

    for (int i = tid; i < 16 * 32; i += WAVES * 32) {
        const int tk = i >> 5;
        const int c8 = i & 31;
        if (tk >= T) {
            *reinterpret_cast<uint2*>(&s_xq[tk][c8 * 8]) = make_uint2(0u, 0u);
        }
    }
    for (int i = tid; i < 16 * 8; i += WAVES * 32) {
        const int tk = i >> 3;
        const int b  = i & 7;
        if (tk >= T) {
            s_xd[tk][b] = 0.0f;
            s_xs[tk][b] = 0.0f;
        }
    }

    const size_t rbytes = row_bytes_of<GTYPE>(n_in);
    const uint8_t* w_my = r_ok ? (weights + (size_t) r_my * rbytes) : nullptr;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int ch = c0; ch < c1; ++ch) {
        const int kb0 = ch << 3;
        const int nb_here = min(8, nb32 - kb0);

        for (int idx = tid; idx < T * 8; idx += WAVES * 32) {
            const int tk = idx >> 3;
            const int b  = idx & 7;
            if (b < nb_here) {
                const Q81Block& xb = xq[(size_t) tk * nb32 + (size_t) (kb0 + b)];
                const float2 ds = __half22float2(xb.ds);
                s_xd[tk][b] = ds.x;
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                const uint32_t q0 = s32[0], q1 = s32[1], q2 = s32[2], q3 = s32[3];
                const uint32_t q4 = s32[4], q5 = s32[5], q6 = s32[6], q7 = s32[7];
                uint2* d2 = reinterpret_cast<uint2*>(&s_xq[tk][b * 32]);
                d2[0] = make_uint2(q0, q1);
                d2[1] = make_uint2(q2, q3);
                d2[2] = make_uint2(q4, q5);
                d2[3] = make_uint2(q6, q7);
                if constexpr (GTYPE == kTypeQ4_K || GTYPE == kTypeQ5_K) {
                    // Exact integer sum(qs[0..31]) * ds.x matches native_mmvq.cu q4/q5_q8_dot_impl bit-for-bit!
                    int qsum = 0;
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q0, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q1, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q2, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q3, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q4, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q5, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q6, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q7, qsum, false);
                    s_xs[tk][b] = ds.x * (float) qsum;
                } else {
                    s_xs[tk][b] = ds.y;
                }
            } else {
                s_xd[tk][b] = 0.0f;
                s_xs[tk][b] = 0.0f;
                uint2* d2 = reinterpret_cast<uint2*>(&s_xq[tk][b * 32]);
                d2[0] = make_uint2(0u, 0u);
                d2[1] = make_uint2(0u, 0u);
                d2[2] = make_uint2(0u, 0u);
                d2[3] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();

        if constexpr (GTYPE == kTypeQ8_0) {
#pragma unroll 1
            for (int b = 0; b < nb_here; ++b) {
                const uint8_t* blk = r_ok ? (w_my + (size_t) (kb0 + b) * 34u) : nullptr;
                const float dw_my = r_ok ? ld_fp16_b2(blk) : 0.0f;
                const uint2 a0 = r_ok ? ld64_u(blk + 2 + hi * 8) : make_uint2(0u, 0u);
                const uint2 a1 = r_ok ? ld64_u(blk + 18 + hi * 8) : make_uint2(0u, 0u);
                const int2 bv0 = *reinterpret_cast<const int2*>(&s_xq[l16][b * 32 + hi * 8]);
                const int2 bv1 = *reinterpret_cast<const int2*>(&s_xq[l16][b * 32 + 16 + hi * 8]);
                i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = wmma_s8(i8x8_t{(int) a0.x, (int) a0.y}, i8x8_t{bv0.x, bv0.y}, dot);
                dot = wmma_s8(i8x8_t{(int) a1.x, (int) a1.y}, i8x8_t{bv1.x, bv1.y}, dot);
                const float dx = s_xd[l16][b];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float dw = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
                    acc[k] = fmaf(dw * dx, (float) dot[k], acc[k]);
                }
            }
        } else if constexpr (GTYPE == kTypeQ4_K) {
            const uint8_t* blk = r_ok ? (w_my + (size_t) ch * 144u) : nullptr;
            const half2 dm = r_ok ? *reinterpret_cast<const half2*>(blk) : __floats2half2_rn(0.0f, 0.0f);
            const float d_all = __low2float(dm), m_all = __high2float(dm);
            const uint8_t* sc_p = blk + 4;
            const uint8_t* qs_p = blk + 16;
#pragma unroll 1
            for (int j = 0; j < 4; ++j) {
                const uint2 r0 = r_ok ? ld64_u(qs_p + 32 * j + hi * 8) : make_uint2(0u, 0u);
                const uint2 r1 = r_ok ? ld64_u(qs_p + 32 * j + 16 + hi * 8) : make_uint2(0u, 0u);
#pragma unroll
                for (int hn = 0; hn < 2; ++hn) {
                    const int b = 2 * j + hn;
                    float sc = 0.0f, mn = 0.0f;
                    if (r_ok) decode_k4_scale_min(sc_p, b, sc, mn);
                    const float ds_my = d_all * sc, ms_my = m_all * mn;
                    const uint32_t a00 = (hn == 0) ? (r0.x & 0x0F0F0F0Fu) : ((r0.x >> 4) & 0x0F0F0F0Fu);
                    const uint32_t a01 = (hn == 0) ? (r0.y & 0x0F0F0F0Fu) : ((r0.y >> 4) & 0x0F0F0F0Fu);
                    const uint32_t a10 = (hn == 0) ? (r1.x & 0x0F0F0F0Fu) : ((r1.x >> 4) & 0x0F0F0F0Fu);
                    const uint32_t a11 = (hn == 0) ? (r1.y & 0x0F0F0F0Fu) : ((r1.y >> 4) & 0x0F0F0F0Fu);
                    const int2 bv0 = *reinterpret_cast<const int2*>(&s_xq[l16][b * 32 + hi * 8]);
                    const int2 bv1 = *reinterpret_cast<const int2*>(&s_xq[l16][b * 32 + 16 + hi * 8]);
                    i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                    dot = wmma_s8(i8x8_t{(int) a00, (int) a01}, i8x8_t{bv0.x, bv0.y}, dot);
                    dot = wmma_s8(i8x8_t{(int) a10, (int) a11}, i8x8_t{bv1.x, bv1.y}, dot);
                    const float dx = s_xd[l16][b], sx = s_xs[l16][b];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float ds = __shfl_sync(0xFFFFFFFFu, ds_my, hi * 8 + k);
                        const float ms = __shfl_sync(0xFFFFFFFFu, ms_my, hi * 8 + k);
                        acc[k] = fmaf(ds * dx, (float) dot[k], fmaf(-ms, sx, acc[k]));
                    }
                }
            }
        } else if constexpr (GTYPE == kTypeQ5_K) {
            const uint8_t* blk = r_ok ? (w_my + (size_t) ch * 176u) : nullptr;
            const half2 dm = r_ok ? *reinterpret_cast<const half2*>(blk) : __floats2half2_rn(0.0f, 0.0f);
            const float d_all = __low2float(dm), m_all = __high2float(dm);
            const uint8_t* sc_p = blk + 4;
            const uint2 qh0 = r_ok ? ld64_u(blk + 16 + hi * 8) : make_uint2(0u, 0u);
            const uint2 qh1 = r_ok ? ld64_u(blk + 32 + hi * 8) : make_uint2(0u, 0u);
            const uint8_t* qs_p = blk + 48;
#pragma unroll 1
            for (int j = 0; j < 4; ++j) {
                const uint2 r0 = r_ok ? ld64_u(qs_p + 32 * j + hi * 8) : make_uint2(0u, 0u);
                const uint2 r1 = r_ok ? ld64_u(qs_p + 32 * j + 16 + hi * 8) : make_uint2(0u, 0u);
#pragma unroll
                for (int hn = 0; hn < 2; ++hn) {
                    const int b = 2 * j + hn;
                    float sc = 0.0f, mn = 0.0f;
                    if (r_ok) decode_k4_scale_min(sc_p, b, sc, mn);
                    const float ds_my = d_all * sc, ms_my = m_all * mn;
                    const uint32_t a00 = ((hn == 0) ? (r0.x & 0x0F0F0F0Fu) : ((r0.x >> 4) & 0x0F0F0F0Fu)) | (((qh0.x >> b) & 0x01010101u) << 4);
                    const uint32_t a01 = ((hn == 0) ? (r0.y & 0x0F0F0F0Fu) : ((r0.y >> 4) & 0x0F0F0F0Fu)) | (((qh0.y >> b) & 0x01010101u) << 4);
                    const uint32_t a10 = ((hn == 0) ? (r1.x & 0x0F0F0F0Fu) : ((r1.x >> 4) & 0x0F0F0F0Fu)) | (((qh1.x >> b) & 0x01010101u) << 4);
                    const uint32_t a11 = ((hn == 0) ? (r1.y & 0x0F0F0F0Fu) : ((r1.y >> 4) & 0x0F0F0F0Fu)) | (((qh1.y >> b) & 0x01010101u) << 4);
                    const int2 bv0 = *reinterpret_cast<const int2*>(&s_xq[l16][b * 32 + hi * 8]);
                    const int2 bv1 = *reinterpret_cast<const int2*>(&s_xq[l16][b * 32 + 16 + hi * 8]);
                    i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                    dot = wmma_s8(i8x8_t{(int) a00, (int) a01}, i8x8_t{bv0.x, bv0.y}, dot);
                    dot = wmma_s8(i8x8_t{(int) a10, (int) a11}, i8x8_t{bv1.x, bv1.y}, dot);
                    const float dx = s_xd[l16][b], sx = s_xs[l16][b];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float ds = __shfl_sync(0xFFFFFFFFu, ds_my, hi * 8 + k);
                        const float ms = __shfl_sync(0xFFFFFFFFu, ms_my, hi * 8 + k);
                        acc[k] = fmaf(ds * dx, (float) dot[k], fmaf(-ms, sx, acc[k]));
                    }
                }
            }
        } else if constexpr (GTYPE == kTypeQ6_K) {
            const uint8_t* blk = r_ok ? (w_my + (size_t) ch * 210u) : nullptr;
            const float d_all = r_ok ? ld_fp16_b2(blk + 208) : 0.0f;
            const int8_t* sc_p = reinterpret_cast<const int8_t*>(blk + 192);
#pragma unroll 1
            for (int n = 0; n < 2; ++n) {
#pragma unroll 1
                for (int half16 = 0; half16 < 2; ++half16) {
                    const int l0 = half16 * 16;
                    const uint2 qh = r_ok ? ld64_u(blk + 128 + 32 * n + l0 + hi * 8) : make_uint2(0u, 0u);
                    const uint2 qa = r_ok ? ld64_u(blk + 64 * n + l0 + hi * 8) : make_uint2(0u, 0u);
                    const uint2 qb = r_ok ? ld64_u(blk + 64 * n + 32 + l0 + hi * 8) : make_uint2(0u, 0u);
#pragma unroll
                    for (int qid = 0; qid < 4; ++qid) {
                        const int sub = 8 * n + 2 * qid + half16;
                        const int b32 = sub >> 1;
                        const float dw_my = r_ok ? (d_all * (float) sc_p[sub]) : 0.0f;
                        const uint32_t s0 = (qid & 1) ? qb.x : qa.x;
                        const uint32_t s1 = (qid & 1) ? qb.y : qa.y;
                        const uint32_t lo0 = (qid < 2) ? (s0 & 0x0F0F0F0Fu) : ((s0 >> 4) & 0x0F0F0F0Fu);
                        const uint32_t lo1 = (qid < 2) ? (s1 & 0x0F0F0F0Fu) : ((s1 >> 4) & 0x0F0F0F0Fu);
                        const uint32_t u0 = lo0 | (((qh.x >> (2 * qid)) & 0x03030303u) << 4);
                        const uint32_t u1 = lo1 | (((qh.y >> (2 * qid)) & 0x03030303u) << 4);
                        const uint32_t a0 = ((u0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
                        const uint32_t a1 = ((u1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
                        const int2 bv = *reinterpret_cast<const int2*>(&s_xq[l16][b32 * 32 + half16 * 16 + hi * 8]);
                        i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                        dot = wmma_s8(i8x8_t{(int) a0, (int) a1}, i8x8_t{bv.x, bv.y}, dot);
                        const float dx = s_xd[l16][b32];
#pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            const float dw = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
                            acc[k] = fmaf(dw * dx, (float) dot[k], acc[k]);
                        }
                    }
                }
            }
        } else if constexpr (GTYPE == kTypeIQ4_XS) {
            const uint8_t* blk = r_ok ? (w_my + (size_t) ch * 136u) : nullptr;
            const float d_all = r_ok ? ld_fp16_b2(blk) : 0.0f;
            const uint16_t sh = r_ok ? *reinterpret_cast<const uint16_t*>(blk + 2) : (uint16_t) 0u;
            const uint32_t sl = r_ok ? ld32_u(blk + 4) : 0u;
#pragma unroll 1
            for (int b = 0; b < 8; ++b) {
                const int ls = (int) (((sl >> (4 * b)) & 0x0Fu) | (((sh >> (2 * b)) & 3u) << 4)) - 32;
                const float dw_my = r_ok ? (d_all * (float) ls) : 0.0f;
                const uint2 r = r_ok ? ld64_u(blk + 8 + b * 16 + hi * 8) : make_uint2(0u, 0u);
                const uint2 w0 = iq4nl_lut8(r.x);
                const uint2 w1 = iq4nl_lut8(r.y);
                const int2 bv0 = *reinterpret_cast<const int2*>(&s_xq[l16][b * 32 + hi * 8]);
                const int2 bv1 = *reinterpret_cast<const int2*>(&s_xq[l16][b * 32 + 16 + hi * 8]);
                i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = wmma_s8(i8x8_t{(int) w0.x, (int) w1.x}, i8x8_t{bv0.x, bv0.y}, dot);
                dot = wmma_s8(i8x8_t{(int) w0.y, (int) w1.y}, i8x8_t{bv1.x, bv1.y}, dot);
                const float dx = s_xd[l16][b];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float dw = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
                    acc[k] = fmaf(dw * dx, (float) dot[k], acc[k]);
                }
            }
        }
        __syncthreads();
    }

    if (l16 < T) {
        float* dst_base = out + ((size_t) ks * (size_t) T + (size_t) l16) * (size_t) n_out + row_w + hi * 8;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (row_w + hi * 8 + k < n_out) dst_base[k] = acc[k];
        }
    }
#else
    (void) weights; (void) xq; (void) out; (void) n_in; (void) n_out; (void) T; (void) split_k;
#endif
}


// gfx1201 Wave32 Intra-CTA 4-way sub-block K-split INT8 WMMA kernel (T = 1..16).
// 4 waves (128 threads) share ONE 16-row tile (row0 = blockIdx.x * 16) and split each 256-elem chunk
// 4 ways across waves: 5.25 KB LDS (max occupancy!), 4x L0 cache-line sharing across all 4 waves,
// and 4x higher CTA/wave count for n_out <= 8192 (out-proj, z, qkv, q) with ZERO reduce_split_k for split_k=1!
template <int GTYPE>
__global__ void __launch_bounds__(128) dense_i8_wmma_ks4_r97_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    float* __restrict__ out, int n_in, int n_out, int T, int split_k) {
#if R97_DENSE_HAS_WMMA
    __shared__ union {
        struct {
            __align__(8) int8_t s_xq[16][kActPad];
            float s_xd[16][8];
            float s_xs[16][8];
        } x;
        float s_red[4][16][16];
    } u;

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    const int row0 = (int) blockIdx.x * 16;
    const int ks   = (int) blockIdx.y;
    const int r_my = row0 + l16;
    const bool r_ok = (r_my < n_out);

    const int nb32    = n_in >> 5;
    const int nchunks = (nb32 + 7) >> 3;
    const int c_per   = (nchunks + split_k - 1) / split_k;
    const int c0      = ks * c_per;
    const int c1      = min(nchunks, c0 + c_per);

    // Zero inactive token slots once
    for (int i = tid; i < 16 * 32; i += 128) {
        const int tk = i >> 5;
        if (tk >= T) *reinterpret_cast<uint2*>(&u.x.s_xq[tk][(i & 31) * 8]) = make_uint2(0u, 0u);
    }
    {
        const int tk = tid >> 3;
        const int b  = tid & 7;
        if (tk >= T) {
            u.x.s_xd[tk][b] = 0.0f;
            u.x.s_xs[tk][b] = 0.0f;
        }
    }

    const size_t rbytes = row_bytes_of<GTYPE>(n_in);
    const uint8_t* w_my = r_ok ? (weights + (size_t) r_my * rbytes) : nullptr;

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    for (int ch = c0; ch < c1; ++ch) {
        const int kb0 = ch << 3;
        const int nb_here = min(8, nb32 - kb0);

        {
            const int tk = tid >> 3;
            const int b  = tid & 7;
            if (tk < T) {
                if (b < nb_here) {
                    const Q81Block& xb = xq[(size_t) tk * nb32 + (size_t) (kb0 + b)];
                    const float2 ds = __half22float2(xb.ds);
                    u.x.s_xd[tk][b] = ds.x;
                    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                    const uint32_t q0 = s32[0], q1 = s32[1], q2 = s32[2], q3 = s32[3];
                    const uint32_t q4 = s32[4], q5 = s32[5], q6 = s32[6], q7 = s32[7];
                    uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                    d2[0] = make_uint2(q0, q1);
                    d2[1] = make_uint2(q2, q3);
                    d2[2] = make_uint2(q4, q5);
                    d2[3] = make_uint2(q6, q7);
                    if constexpr (GTYPE == kTypeQ4_K || GTYPE == kTypeQ5_K) {
                        int qsum = 0;
                        qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q0, qsum, false);
                        qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q1, qsum, false);
                        qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q2, qsum, false);
                        qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q3, qsum, false);
                        qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q4, qsum, false);
                        qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q5, qsum, false);
                        qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q6, qsum, false);
                        qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q7, qsum, false);
                        u.x.s_xs[tk][b] = ds.x * (float) qsum;
                    } else {
                        u.x.s_xs[tk][b] = ds.y;
                    }
                } else {
                    u.x.s_xd[tk][b] = 0.0f;
                    u.x.s_xs[tk][b] = 0.0f;
                    uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                    d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
                    d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
                }
            }
        }
        __syncthreads();

        if constexpr (GTYPE == kTypeQ8_0) {
#pragma unroll
            for (int bi = 0; bi < 2; ++bi) {
                const int b = wave * 2 + bi;
                if (b < nb_here) {
                    const uint8_t* blk = r_ok ? (w_my + (size_t) (kb0 + b) * 34u) : nullptr;
                    const float dw_my = r_ok ? ld_fp16_b2(blk) : 0.0f;
                    const uint2 a0 = r_ok ? ld64_u(blk + 2 + hi * 8) : make_uint2(0u, 0u);
                    const uint2 a1 = r_ok ? ld64_u(blk + 18 + hi * 8) : make_uint2(0u, 0u);
                    const int2 bv0 = *reinterpret_cast<const int2*>(&u.x.s_xq[l16][b * 32 + hi * 8]);
                    const int2 bv1 = *reinterpret_cast<const int2*>(&u.x.s_xq[l16][b * 32 + 16 + hi * 8]);
                    i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                    dot = wmma_s8(i8x8_t{(int) a0.x, (int) a0.y}, i8x8_t{bv0.x, bv0.y}, dot);
                    dot = wmma_s8(i8x8_t{(int) a1.x, (int) a1.y}, i8x8_t{bv1.x, bv1.y}, dot);
                    const float dx = u.x.s_xd[l16][b];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float dw = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
                        acc[k] = fmaf(dw * dx, (float) dot[k], acc[k]);
                    }
                }
            }
        } else if constexpr (GTYPE == kTypeQ4_K) {
            const uint8_t* blk = r_ok ? (w_my + (size_t) ch * 144u) : nullptr;
            const half2 dm = r_ok ? *reinterpret_cast<const half2*>(blk) : __floats2half2_rn(0.0f, 0.0f);
            const float d_all = __low2float(dm), m_all = __high2float(dm);
            const uint8_t* sc_p = blk + 4;
            const uint8_t* qs_p = blk + 16;
            const int j = wave;
            const uint2 r0 = r_ok ? ld64_u(qs_p + 32 * j + hi * 8) : make_uint2(0u, 0u);
            const uint2 r1 = r_ok ? ld64_u(qs_p + 32 * j + 16 + hi * 8) : make_uint2(0u, 0u);
#pragma unroll
            for (int hn = 0; hn < 2; ++hn) {
                const int b = 2 * j + hn;
                float sc = 0.0f, mn = 0.0f;
                if (r_ok) decode_k4_scale_min(sc_p, b, sc, mn);
                const float ds_my = d_all * sc, ms_my = m_all * mn;
                const uint32_t a00 = (hn == 0) ? (r0.x & 0x0F0F0F0Fu) : ((r0.x >> 4) & 0x0F0F0F0Fu);
                const uint32_t a01 = (hn == 0) ? (r0.y & 0x0F0F0F0Fu) : ((r0.y >> 4) & 0x0F0F0F0Fu);
                const uint32_t a10 = (hn == 0) ? (r1.x & 0x0F0F0F0Fu) : ((r1.x >> 4) & 0x0F0F0F0Fu);
                const uint32_t a11 = (hn == 0) ? (r1.y & 0x0F0F0F0Fu) : ((r1.y >> 4) & 0x0F0F0F0Fu);
                const int2 bv0 = *reinterpret_cast<const int2*>(&u.x.s_xq[l16][b * 32 + hi * 8]);
                const int2 bv1 = *reinterpret_cast<const int2*>(&u.x.s_xq[l16][b * 32 + 16 + hi * 8]);
                i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = wmma_s8(i8x8_t{(int) a00, (int) a01}, i8x8_t{bv0.x, bv0.y}, dot);
                dot = wmma_s8(i8x8_t{(int) a10, (int) a11}, i8x8_t{bv1.x, bv1.y}, dot);
                const float dx = u.x.s_xd[l16][b], sx = u.x.s_xs[l16][b];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float ds = __shfl_sync(0xFFFFFFFFu, ds_my, hi * 8 + k);
                    const float ms = __shfl_sync(0xFFFFFFFFu, ms_my, hi * 8 + k);
                    acc[k] = fmaf(ds * dx, (float) dot[k], fmaf(-ms, sx, acc[k]));
                }
            }
        } else if constexpr (GTYPE == kTypeQ5_K) {
            const uint8_t* blk = r_ok ? (w_my + (size_t) ch * 176u) : nullptr;
            const half2 dm = r_ok ? *reinterpret_cast<const half2*>(blk) : __floats2half2_rn(0.0f, 0.0f);
            const float d_all = __low2float(dm), m_all = __high2float(dm);
            const uint8_t* sc_p = blk + 4;
            const uint2 qh0 = r_ok ? ld64_u(blk + 16 + hi * 8) : make_uint2(0u, 0u);
            const uint2 qh1 = r_ok ? ld64_u(blk + 32 + hi * 8) : make_uint2(0u, 0u);
            const uint8_t* qs_p = blk + 48;
            const int j = wave;
            const uint2 r0 = r_ok ? ld64_u(qs_p + 32 * j + hi * 8) : make_uint2(0u, 0u);
            const uint2 r1 = r_ok ? ld64_u(qs_p + 32 * j + 16 + hi * 8) : make_uint2(0u, 0u);
#pragma unroll
            for (int hn = 0; hn < 2; ++hn) {
                const int b = 2 * j + hn;
                float sc = 0.0f, mn = 0.0f;
                if (r_ok) decode_k4_scale_min(sc_p, b, sc, mn);
                const float ds_my = d_all * sc, ms_my = m_all * mn;
                const uint32_t a00 = ((hn == 0) ? (r0.x & 0x0F0F0F0Fu) : ((r0.x >> 4) & 0x0F0F0F0Fu)) | (((qh0.x >> b) & 0x01010101u) << 4);
                const uint32_t a01 = ((hn == 0) ? (r0.y & 0x0F0F0F0Fu) : ((r0.y >> 4) & 0x0F0F0F0Fu)) | (((qh0.y >> b) & 0x01010101u) << 4);
                const uint32_t a10 = ((hn == 0) ? (r1.x & 0x0F0F0F0Fu) : ((r1.x >> 4) & 0x0F0F0F0Fu)) | (((qh1.x >> b) & 0x01010101u) << 4);
                const uint32_t a11 = ((hn == 0) ? (r1.y & 0x0F0F0F0Fu) : ((r1.y >> 4) & 0x0F0F0F0Fu)) | (((qh1.y >> b) & 0x01010101u) << 4);
                const int2 bv0 = *reinterpret_cast<const int2*>(&u.x.s_xq[l16][b * 32 + hi * 8]);
                const int2 bv1 = *reinterpret_cast<const int2*>(&u.x.s_xq[l16][b * 32 + 16 + hi * 8]);
                i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = wmma_s8(i8x8_t{(int) a00, (int) a01}, i8x8_t{bv0.x, bv0.y}, dot);
                dot = wmma_s8(i8x8_t{(int) a10, (int) a11}, i8x8_t{bv1.x, bv1.y}, dot);
                const float dx = u.x.s_xd[l16][b], sx = u.x.s_xs[l16][b];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float ds = __shfl_sync(0xFFFFFFFFu, ds_my, hi * 8 + k);
                    const float ms = __shfl_sync(0xFFFFFFFFu, ms_my, hi * 8 + k);
                    acc[k] = fmaf(ds * dx, (float) dot[k], fmaf(-ms, sx, acc[k]));
                }
            }
        } else if constexpr (GTYPE == kTypeQ6_K) {
            const uint8_t* blk = r_ok ? (w_my + (size_t) ch * 210u) : nullptr;
            const float d_all = r_ok ? ld_fp16_b2(blk + 208) : 0.0f;
            const int8_t* sc_p = reinterpret_cast<const int8_t*>(blk + 192);
            const int n = wave >> 1;
            const int half16 = wave & 1;
            const int l0 = half16 * 16;
            const uint2 qh = r_ok ? ld64_u(blk + 128 + 32 * n + l0 + hi * 8) : make_uint2(0u, 0u);
            const uint2 qa = r_ok ? ld64_u(blk + 64 * n + l0 + hi * 8) : make_uint2(0u, 0u);
            const uint2 qb = r_ok ? ld64_u(blk + 64 * n + 32 + l0 + hi * 8) : make_uint2(0u, 0u);
#pragma unroll
            for (int qid = 0; qid < 4; ++qid) {
                const int sub = 8 * n + 2 * qid + half16;
                const int b32 = sub >> 1;
                const float dw_my = r_ok ? (d_all * (float) sc_p[sub]) : 0.0f;
                const uint32_t s0 = (qid & 1) ? qb.x : qa.x;
                const uint32_t s1 = (qid & 1) ? qb.y : qa.y;
                const uint32_t lo0 = (qid < 2) ? (s0 & 0x0F0F0F0Fu) : ((s0 >> 4) & 0x0F0F0F0Fu);
                const uint32_t lo1 = (qid < 2) ? (s1 & 0x0F0F0F0Fu) : ((s1 >> 4) & 0x0F0F0F0Fu);
                const uint32_t u0 = lo0 | (((qh.x >> (2 * qid)) & 0x03030303u) << 4);
                const uint32_t u1 = lo1 | (((qh.y >> (2 * qid)) & 0x03030303u) << 4);
                const uint32_t a0 = ((u0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
                const uint32_t a1 = ((u1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
                const int2 bv = *reinterpret_cast<const int2*>(&u.x.s_xq[l16][b32 * 32 + half16 * 16 + hi * 8]);
                i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = wmma_s8(i8x8_t{(int) a0, (int) a1}, i8x8_t{bv.x, bv.y}, dot);
                const float dx = u.x.s_xd[l16][b32];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float dw = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
                    acc[k] = fmaf(dw * dx, (float) dot[k], acc[k]);
                }
            }
        } else if constexpr (GTYPE == kTypeIQ4_XS) {
            const uint8_t* blk = r_ok ? (w_my + (size_t) ch * 136u) : nullptr;
            const float d_all = r_ok ? ld_fp16_b2(blk) : 0.0f;
            const uint16_t sh = r_ok ? *reinterpret_cast<const uint16_t*>(blk + 2) : (uint16_t) 0u;
            const uint32_t sl = r_ok ? ld32_u(blk + 4) : 0u;
#pragma unroll
            for (int bi = 0; bi < 2; ++bi) {
                const int b = wave * 2 + bi;
                const int ls = (int) (((sl >> (4 * b)) & 0x0Fu) | (((sh >> (2 * b)) & 3u) << 4)) - 32;
                const float dw_my = r_ok ? (d_all * (float) ls) : 0.0f;
                const uint2 r = r_ok ? ld64_u(blk + 8 + b * 16 + hi * 8) : make_uint2(0u, 0u);
                const uint2 w0 = iq4nl_lut8(r.x);
                const uint2 w1 = iq4nl_lut8(r.y);
                const int2 bv0 = *reinterpret_cast<const int2*>(&u.x.s_xq[l16][b * 32 + hi * 8]);
                const int2 bv1 = *reinterpret_cast<const int2*>(&u.x.s_xq[l16][b * 32 + 16 + hi * 8]);
                i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = wmma_s8(i8x8_t{(int) w0.x, (int) w1.x}, i8x8_t{bv0.x, bv0.y}, dot);
                dot = wmma_s8(i8x8_t{(int) w0.y, (int) w1.y}, i8x8_t{bv1.x, bv1.y}, dot);
                const float dx = u.x.s_xd[l16][b];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float dw = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
                    acc[k] = fmaf(dw * dx, (float) dot[k], acc[k]);
                }
            }
        }
        __syncthreads();
    }

    if (l16 < T) {
#pragma unroll
        for (int k = 0; k < 8; ++k) u.s_red[wave][l16][hi * 8 + k] = acc[k];
    }
    __syncthreads();
    for (int idx = tid; idx < T * 16; idx += 128) {
        const int tk = idx >> 4;
        const int rr = idx & 15;
        if (row0 + rr < n_out) {
            out[((size_t) ks * (size_t) T + (size_t) tk) * (size_t) n_out + row0 + rr] =
                (u.s_red[0][tk][rr] + u.s_red[1][tk][rr]) + (u.s_red[2][tk][rr] + u.s_red[3][tk][rr]);
        }
    }
#else
    (void) weights; (void) xq; (void) out; (void) n_in; (void) n_out; (void) T; (void) split_k;
#endif
}


// ---- Addition 2 Stage 1: Native MTILE=2 (T=17..32 single weight-read!) & Multi-Segment Horizontal Fusion ----
template <int GTYPE, int MTILE>
__device__ __forceinline__ void ks4_accum_chunk_r97(
    const uint8_t* __restrict__ w_my, bool r_ok, int ch, int kb0, int nb_here,
    const int8_t (*s_xq)[kActPad], const float (*s_xd)[8], const float (*s_xs)[8],
    int wave, int l16, int hi, float (&acc)[MTILE][8]) {
#if R97_DENSE_HAS_WMMA
    if constexpr (GTYPE == kTypeQ8_0) {
#pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            const int b = wave * 2 + bi;
            if (b < nb_here) {
                const uint8_t* blk = r_ok ? (w_my + (size_t) (kb0 + b) * 34u) : nullptr;
                const float dw_my = r_ok ? ld_fp16_b2(blk) : 0.0f;
                const uint2 a0 = r_ok ? ld64_u(blk + 2 + hi * 8) : make_uint2(0u, 0u);
                const uint2 a1 = r_ok ? ld64_u(blk + 18 + hi * 8) : make_uint2(0u, 0u);
                float dw_v[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) dw_v[k] = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
#pragma unroll
                for (int mt = 0; mt < MTILE; ++mt) {
                    const int tk = mt * 16 + l16;
                    const int2 bv0 = *reinterpret_cast<const int2*>(&s_xq[tk][b * 32 + hi * 8]);
                    const int2 bv1 = *reinterpret_cast<const int2*>(&s_xq[tk][b * 32 + 16 + hi * 8]);
                    i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                    dot = wmma_s8(i8x8_t{(int) a0.x, (int) a0.y}, i8x8_t{bv0.x, bv0.y}, dot);
                    dot = wmma_s8(i8x8_t{(int) a1.x, (int) a1.y}, i8x8_t{bv1.x, bv1.y}, dot);
                    const float dx = s_xd[tk][b];
#pragma unroll
                    for (int k = 0; k < 8; ++k) acc[mt][k] = fmaf(dw_v[k] * dx, (float) dot[k], acc[mt][k]);
                }
            }
        }
    } else if constexpr (GTYPE == kTypeQ4_K) {
        const uint8_t* blk = r_ok ? (w_my + (size_t) ch * 144u) : nullptr;
        const half2 dm = r_ok ? *reinterpret_cast<const half2*>(blk) : __floats2half2_rn(0.0f, 0.0f);
        const float d_all = __low2float(dm), m_all = __high2float(dm);
        const uint8_t* sc_p = blk + 4;
        const uint8_t* qs_p = blk + 16;
        const int j = wave;
        const uint2 r0 = r_ok ? ld64_u(qs_p + 32 * j + hi * 8) : make_uint2(0u, 0u);
        const uint2 r1 = r_ok ? ld64_u(qs_p + 32 * j + 16 + hi * 8) : make_uint2(0u, 0u);
#pragma unroll
        for (int hn = 0; hn < 2; ++hn) {
            const int b = 2 * j + hn;
            float sc = 0.0f, mn = 0.0f;
            if (r_ok) decode_k4_scale_min(sc_p, b, sc, mn);
            const float ds_my = d_all * sc, ms_my = m_all * mn;
            const uint32_t a00 = (hn == 0) ? (r0.x & 0x0F0F0F0Fu) : ((r0.x >> 4) & 0x0F0F0F0Fu);
            const uint32_t a01 = (hn == 0) ? (r0.y & 0x0F0F0F0Fu) : ((r0.y >> 4) & 0x0F0F0F0Fu);
            const uint32_t a10 = (hn == 0) ? (r1.x & 0x0F0F0F0Fu) : ((r1.x >> 4) & 0x0F0F0F0Fu);
            const uint32_t a11 = (hn == 0) ? (r1.y & 0x0F0F0F0Fu) : ((r1.y >> 4) & 0x0F0F0F0Fu);
            float ds_v[8], ms_v[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                ds_v[k] = __shfl_sync(0xFFFFFFFFu, ds_my, hi * 8 + k);
                ms_v[k] = __shfl_sync(0xFFFFFFFFu, ms_my, hi * 8 + k);
            }
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                const int tk = mt * 16 + l16;
                const int2 bv0 = *reinterpret_cast<const int2*>(&s_xq[tk][b * 32 + hi * 8]);
                const int2 bv1 = *reinterpret_cast<const int2*>(&s_xq[tk][b * 32 + 16 + hi * 8]);
                i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = wmma_s8(i8x8_t{(int) a00, (int) a01}, i8x8_t{bv0.x, bv0.y}, dot);
                dot = wmma_s8(i8x8_t{(int) a10, (int) a11}, i8x8_t{bv1.x, bv1.y}, dot);
                const float dx = s_xd[tk][b], sx = s_xs[tk][b];
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[mt][k] = fmaf(ds_v[k] * dx, (float) dot[k], fmaf(-ms_v[k], sx, acc[mt][k]));
            }
        }
    } else if constexpr (GTYPE == kTypeQ5_K) {
        const uint8_t* blk = r_ok ? (w_my + (size_t) ch * 176u) : nullptr;
        const half2 dm = r_ok ? *reinterpret_cast<const half2*>(blk) : __floats2half2_rn(0.0f, 0.0f);
        const float d_all = __low2float(dm), m_all = __high2float(dm);
        const uint8_t* sc_p = blk + 4;
        const uint2 qh0 = r_ok ? ld64_u(blk + 16 + hi * 8) : make_uint2(0u, 0u);
        const uint2 qh1 = r_ok ? ld64_u(blk + 32 + hi * 8) : make_uint2(0u, 0u);
        const uint8_t* qs_p = blk + 48;
        const int j = wave;
        const uint2 r0 = r_ok ? ld64_u(qs_p + 32 * j + hi * 8) : make_uint2(0u, 0u);
        const uint2 r1 = r_ok ? ld64_u(qs_p + 32 * j + 16 + hi * 8) : make_uint2(0u, 0u);
#pragma unroll
        for (int hn = 0; hn < 2; ++hn) {
            const int b = 2 * j + hn;
            float sc = 0.0f, mn = 0.0f;
            if (r_ok) decode_k4_scale_min(sc_p, b, sc, mn);
            const float ds_my = d_all * sc, ms_my = m_all * mn;
            const uint32_t a00 = ((hn == 0) ? (r0.x & 0x0F0F0F0Fu) : ((r0.x >> 4) & 0x0F0F0F0Fu)) | (((qh0.x >> b) & 0x01010101u) << 4);
            const uint32_t a01 = ((hn == 0) ? (r0.y & 0x0F0F0F0Fu) : ((r0.y >> 4) & 0x0F0F0F0Fu)) | (((qh0.y >> b) & 0x01010101u) << 4);
            const uint32_t a10 = ((hn == 0) ? (r1.x & 0x0F0F0F0Fu) : ((r1.x >> 4) & 0x0F0F0F0Fu)) | (((qh1.x >> b) & 0x01010101u) << 4);
            const uint32_t a11 = ((hn == 0) ? (r1.y & 0x0F0F0F0Fu) : ((r1.y >> 4) & 0x0F0F0F0Fu)) | (((qh1.y >> b) & 0x01010101u) << 4);
            float ds_v[8], ms_v[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                ds_v[k] = __shfl_sync(0xFFFFFFFFu, ds_my, hi * 8 + k);
                ms_v[k] = __shfl_sync(0xFFFFFFFFu, ms_my, hi * 8 + k);
            }
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                const int tk = mt * 16 + l16;
                const int2 bv0 = *reinterpret_cast<const int2*>(&s_xq[tk][b * 32 + hi * 8]);
                const int2 bv1 = *reinterpret_cast<const int2*>(&s_xq[tk][b * 32 + 16 + hi * 8]);
                i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = wmma_s8(i8x8_t{(int) a00, (int) a01}, i8x8_t{bv0.x, bv0.y}, dot);
                dot = wmma_s8(i8x8_t{(int) a10, (int) a11}, i8x8_t{bv1.x, bv1.y}, dot);
                const float dx = s_xd[tk][b], sx = s_xs[tk][b];
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[mt][k] = fmaf(ds_v[k] * dx, (float) dot[k], fmaf(-ms_v[k], sx, acc[mt][k]));
            }
        }
    } else if constexpr (GTYPE == kTypeQ6_K) {
        const uint8_t* blk = r_ok ? (w_my + (size_t) ch * 210u) : nullptr;
        const float d_all = r_ok ? ld_fp16_b2(blk + 208) : 0.0f;
        const int8_t* sc_p = reinterpret_cast<const int8_t*>(blk + 192);
        const int n = wave >> 1;
        const int half16 = wave & 1;
        const int l0 = half16 * 16;
        const uint2 qh = r_ok ? ld64_u(blk + 128 + 32 * n + l0 + hi * 8) : make_uint2(0u, 0u);
        const uint2 qa = r_ok ? ld64_u(blk + 64 * n + l0 + hi * 8) : make_uint2(0u, 0u);
        const uint2 qb = r_ok ? ld64_u(blk + 64 * n + 32 + l0 + hi * 8) : make_uint2(0u, 0u);
#pragma unroll
        for (int qid = 0; qid < 4; ++qid) {
            const int sub = 8 * n + 2 * qid + half16;
            const int b32 = sub >> 1;
            const float dw_my = r_ok ? (d_all * (float) sc_p[sub]) : 0.0f;
            const uint32_t s0 = (qid & 1) ? qb.x : qa.x;
            const uint32_t s1 = (qid & 1) ? qb.y : qa.y;
            const uint32_t lo0 = (qid < 2) ? (s0 & 0x0F0F0F0Fu) : ((s0 >> 4) & 0x0F0F0F0Fu);
            const uint32_t lo1 = (qid < 2) ? (s1 & 0x0F0F0F0Fu) : ((s1 >> 4) & 0x0F0F0F0Fu);
            const uint32_t u0 = lo0 | (((qh.x >> (2 * qid)) & 0x03030303u) << 4);
            const uint32_t u1 = lo1 | (((qh.y >> (2 * qid)) & 0x03030303u) << 4);
            const uint32_t a0 = ((u0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
            const uint32_t a1 = ((u1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
            float dw_v[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) dw_v[k] = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                const int tk = mt * 16 + l16;
                const int2 bv = *reinterpret_cast<const int2*>(&s_xq[tk][b32 * 32 + half16 * 16 + hi * 8]);
                i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = wmma_s8(i8x8_t{(int) a0, (int) a1}, i8x8_t{bv.x, bv.y}, dot);
                const float dx = s_xd[tk][b32];
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[mt][k] = fmaf(dw_v[k] * dx, (float) dot[k], acc[mt][k]);
            }
        }
    } else if constexpr (GTYPE == kTypeIQ4_XS) {
        const uint8_t* blk = r_ok ? (w_my + (size_t) ch * 136u) : nullptr;
        const float d_all = r_ok ? ld_fp16_b2(blk) : 0.0f;
        const uint16_t sh = r_ok ? *reinterpret_cast<const uint16_t*>(blk + 2) : (uint16_t) 0u;
        const uint32_t sl = r_ok ? ld32_u(blk + 4) : 0u;
#pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            const int b = wave * 2 + bi;
            const int ls = (int) (((sl >> (4 * b)) & 0x0Fu) | (((sh >> (2 * b)) & 3u) << 4)) - 32;
            const float dw_my = r_ok ? (d_all * (float) ls) : 0.0f;
            const uint2 r = r_ok ? ld64_u(blk + 8 + b * 16 + hi * 8) : make_uint2(0u, 0u);
            const uint2 w0 = iq4nl_lut8(r.x);
            const uint2 w1 = iq4nl_lut8(r.y);
            float dw_v[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) dw_v[k] = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt) {
                const int tk = mt * 16 + l16;
                const int2 bv0 = *reinterpret_cast<const int2*>(&s_xq[tk][b * 32 + hi * 8]);
                const int2 bv1 = *reinterpret_cast<const int2*>(&s_xq[tk][b * 32 + 16 + hi * 8]);
                i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = wmma_s8(i8x8_t{(int) w0.x, (int) w1.x}, i8x8_t{bv0.x, bv0.y}, dot);
                dot = wmma_s8(i8x8_t{(int) w0.y, (int) w1.y}, i8x8_t{bv1.x, bv1.y}, dot);
                const float dx = s_xd[tk][b];
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[mt][k] = fmaf(dw_v[k] * dx, (float) dot[k], acc[mt][k]);
            }
        }
    }
#else
    (void) w_my; (void) r_ok; (void) ch; (void) kb0; (void) nb_here;
    (void) s_xq; (void) s_xd; (void) s_xs; (void) wave; (void) l16; (void) hi; (void) acc;
#endif
}

template <int GTYPE>
__global__ void __launch_bounds__(128) dense_i8_wmma_ks4_t32_r97_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    float* __restrict__ out, int n_in, int n_out, int T, int split_k) {
#if R97_DENSE_HAS_WMMA
    constexpr int MTILE = 2;
    constexpr int kRows = 32;
    __shared__ union {
        struct {
            __align__(8) int8_t s_xq[kRows][kActPad];
            float s_xd[kRows][8];
            float s_xs[kRows][8];
        } x;
        float s_red[4][kRows][16];
    } u;

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int row0 = (int) blockIdx.x * 16;
    const int ks   = (int) blockIdx.y;
    const int r_my = row0 + l16;
    const bool r_ok = (r_my < n_out);

    const int nb32    = n_in >> 5;
    const int nchunks = (nb32 + 7) >> 3;
    const int c_per   = (nchunks + split_k - 1) / split_k;
    const int c0      = ks * c_per;
    const int c1      = min(nchunks, c0 + c_per);

    for (int i = tid; i < kRows * 32; i += 128) {
        const int tk = i >> 5;
        if (tk >= T) *reinterpret_cast<uint2*>(&u.x.s_xq[tk][(i & 31) * 8]) = make_uint2(0u, 0u);
    }
    for (int i = tid; i < kRows * 8; i += 128) {
        const int tk = i >> 3;
        if (tk >= T) { u.x.s_xd[tk][i & 7] = 0.0f; u.x.s_xs[tk][i & 7] = 0.0f; }
    }

    const size_t rbytes = row_bytes_of<GTYPE>(n_in);
    const uint8_t* w_my = r_ok ? (weights + (size_t) r_my * rbytes) : nullptr;
    float acc[MTILE][8] = {{0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}};

    for (int ch = c0; ch < c1; ++ch) {
        const int kb0 = ch << 3;
        const int nb_here = min(8, nb32 - kb0);
        for (int idx = tid; idx < T * 8; idx += 128) {
            const int tk = idx >> 3;
            const int b  = idx & 7;
            if (b < nb_here) {
                const Q81Block& xb = xq[(size_t) tk * nb32 + (size_t) (kb0 + b)];
                const float2 ds = __half22float2(xb.ds);
                u.x.s_xd[tk][b] = ds.x;
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                const uint32_t q0 = s32[0], q1 = s32[1], q2 = s32[2], q3 = s32[3];
                const uint32_t q4 = s32[4], q5 = s32[5], q6 = s32[6], q7 = s32[7];
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                d2[0] = make_uint2(q0, q1); d2[1] = make_uint2(q2, q3);
                d2[2] = make_uint2(q4, q5); d2[3] = make_uint2(q6, q7);
                if constexpr (GTYPE == kTypeQ4_K || GTYPE == kTypeQ5_K) {
                    int qsum = 0;
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q0, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q1, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q2, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q3, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q4, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q5, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q6, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q7, qsum, false);
                    u.x.s_xs[tk][b] = ds.x * (float) qsum;
                } else {
                    u.x.s_xs[tk][b] = ds.y;
                }
            } else {
                u.x.s_xd[tk][b] = 0.0f; u.x.s_xs[tk][b] = 0.0f;
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
                d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();
        ks4_accum_chunk_r97<GTYPE, 2>(w_my, r_ok, ch, kb0, nb_here, u.x.s_xq, u.x.s_xd, u.x.s_xs, wave, l16, hi, acc);
        __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int tk = mt * 16 + l16;
        if (tk < T) {
#pragma unroll
            for (int k = 0; k < 8; ++k) u.s_red[wave][tk][hi * 8 + k] = acc[mt][k];
        }
    }
    __syncthreads();
    for (int idx = tid; idx < T * 16; idx += 128) {
        const int tk = idx >> 4;
        const int rr = idx & 15;
        if (row0 + rr < n_out) {
            out[((size_t) ks * (size_t) T + (size_t) tk) * (size_t) n_out + row0 + rr] =
                (u.s_red[0][tk][rr] + u.s_red[1][tk][rr]) + (u.s_red[2][tk][rr] + u.s_red[3][tk][rr]);
        }
    }
#else
    (void) weights; (void) xq; (void) out; (void) n_in; (void) n_out; (void) T; (void) split_k;
#endif
}

struct MultiSegParamR97 {
    int type[3];
    const uint8_t* w[3];
    float* out[3];
    int n_out[3];
    int blk_end[3];
    int n_segs;
};


// Addition 2 Milestone 3: Format-specialized horizontal multi-segment INT8 WMMA kernel!
// Eliminates runtime 5-way gtype switch inside the K-loop -> drops VGPRs from 122/166 to ~75/105 (2x occupancy!).
template <int GTYPE, int MTILE>
__global__ void __launch_bounds__(128) dense_i8_wmma_multi_same_r97_kernel(
    MultiSegParamR97 p, const Q81Block* __restrict__ xq, int n_in, int T) {
#if R97_DENSE_HAS_WMMA
    constexpr int kRows = MTILE * 16;
    __shared__ union {
        struct {
            __align__(8) int8_t s_xq[kRows][kActPad];
            float s_xd[kRows][8];
            float s_xs[kRows][8];
        } x;
        float s_red[4][kRows][16];
    } u;

    const int bx = (int) blockIdx.x;
    int s = 0;
    int blk_base = 0;
    if (bx >= p.blk_end[0]) {
        s = 1; blk_base = p.blk_end[0];
        if (p.n_segs > 2 && bx >= p.blk_end[1]) { s = 2; blk_base = p.blk_end[1]; }
    }
    const uint8_t* weights = p.w[s];
    float* out = p.out[s];
    const int n_out = p.n_out[s];
    const int row0 = (bx - blk_base) * 16;

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int r_my = row0 + l16;
    const bool r_ok = (r_my < n_out);

    const int nb32    = n_in >> 5;
    const int nchunks = (nb32 + 7) >> 3;

    for (int i = tid; i < kRows * 32; i += 128) {
        const int tk = i >> 5;
        if (tk >= T) *reinterpret_cast<uint2*>(&u.x.s_xq[tk][(i & 31) * 8]) = make_uint2(0u, 0u);
    }
    for (int i = tid; i < kRows * 8; i += 128) {
        const int tk = i >> 3;
        if (tk >= T) { u.x.s_xd[tk][i & 7] = 0.0f; u.x.s_xs[tk][i & 7] = 0.0f; }
    }

    const size_t rbytes = row_bytes_of<GTYPE>(n_in);
    const uint8_t* w_my = r_ok ? (weights + (size_t) r_my * rbytes) : nullptr;

    float acc[MTILE][8];
#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt)
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[mt][k] = 0.0f;

    for (int ch = 0; ch < nchunks; ++ch) {
        const int kb0 = ch << 3;
        const int nb_here = min(8, nb32 - kb0);
        for (int idx = tid; idx < T * 8; idx += 128) {
            const int tk = idx >> 3;
            const int b  = idx & 7;
            if (b < nb_here) {
                const Q81Block& xb = xq[(size_t) tk * nb32 + (size_t) (kb0 + b)];
                const float2 ds = __half22float2(xb.ds);
                u.x.s_xd[tk][b] = ds.x;
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                const uint32_t q0 = s32[0], q1 = s32[1], q2 = s32[2], q3 = s32[3];
                const uint32_t q4 = s32[4], q5 = s32[5], q6 = s32[6], q7 = s32[7];
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                d2[0] = make_uint2(q0, q1); d2[1] = make_uint2(q2, q3);
                d2[2] = make_uint2(q4, q5); d2[3] = make_uint2(q6, q7);
                if constexpr (GTYPE == kTypeQ4_K || GTYPE == kTypeQ5_K) {
                    int qsum = 0;
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q0, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q1, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q2, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q3, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q4, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q5, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q6, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q7, qsum, false);
                    u.x.s_xs[tk][b] = ds.x * (float) qsum;
                } else {
                    u.x.s_xs[tk][b] = ds.y;
                }
            } else {
                u.x.s_xd[tk][b] = 0.0f; u.x.s_xs[tk][b] = 0.0f;
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
                d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();
        ks4_accum_chunk_r97<GTYPE, MTILE>(w_my, r_ok, ch, kb0, nb_here, u.x.s_xq, u.x.s_xd, u.x.s_xs, wave, l16, hi, acc);
        __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt) {
        const int tk = mt * 16 + l16;
        if (tk < T) {
#pragma unroll
            for (int k = 0; k < 8; ++k) u.s_red[wave][tk][hi * 8 + k] = acc[mt][k];
        }
    }
    __syncthreads();
    for (int idx = tid; idx < T * 16; idx += 128) {
        const int tk = idx >> 4;
        const int rr = idx & 15;
        const int r  = row0 + rr;
        if (r < n_out) {
            out[(size_t) tk * n_out + r] =
                (u.s_red[0][tk][rr] + u.s_red[1][tk][rr]) + (u.s_red[2][tk][rr] + u.s_red[3][tk][rr]);
        }
    }
#else
    (void) p; (void) xq; (void) n_in; (void) T;
#endif
}

template <int MTILE>
__global__ void __launch_bounds__(128) dense_i8_wmma_multi_r97_kernel(
    MultiSegParamR97 p, const Q81Block* __restrict__ xq, int n_in, int T) {
#if R97_DENSE_HAS_WMMA
    constexpr int kRows = MTILE * 16;
    __shared__ union {
        struct {
            __align__(8) int8_t s_xq[kRows][kActPad];
            float s_xd[kRows][8];
            float s_xs[kRows][8];
        } x;
        float s_red[4][kRows][16];
    } u;

    const int bx = (int) blockIdx.x;
    int s = 0;
    int blk_base = 0;
    if (bx >= p.blk_end[0]) {
        s = 1; blk_base = p.blk_end[0];
        if (p.n_segs > 2 && bx >= p.blk_end[1]) { s = 2; blk_base = p.blk_end[1]; }
    }
    const int gtype = p.type[s];
    const uint8_t* weights = p.w[s];
    float* out = p.out[s];
    const int n_out = p.n_out[s];
    const int row0 = (bx - blk_base) * 16;

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int r_my = row0 + l16;
    const bool r_ok = (r_my < n_out);

    const int nb32    = n_in >> 5;
    const int nchunks = (nb32 + 7) >> 3;
    const bool need_qsum = (gtype == kTypeQ4_K || gtype == kTypeQ5_K);

    for (int i = tid; i < kRows * 32; i += 128) {
        const int tk = i >> 5;
        if (tk >= T) *reinterpret_cast<uint2*>(&u.x.s_xq[tk][(i & 31) * 8]) = make_uint2(0u, 0u);
    }
    for (int i = tid; i < kRows * 8; i += 128) {
        const int tk = i >> 3;
        if (tk >= T) { u.x.s_xd[tk][i & 7] = 0.0f; u.x.s_xs[tk][i & 7] = 0.0f; }
    }

    size_t rbytes = 0;
    if (gtype == kTypeQ8_0)       rbytes = row_bytes_of<kTypeQ8_0>(n_in);
    else if (gtype == kTypeQ4_K)  rbytes = row_bytes_of<kTypeQ4_K>(n_in);
    else if (gtype == kTypeQ5_K)  rbytes = row_bytes_of<kTypeQ5_K>(n_in);
    else if (gtype == kTypeQ6_K)  rbytes = row_bytes_of<kTypeQ6_K>(n_in);
    else                          rbytes = row_bytes_of<kTypeIQ4_XS>(n_in);
    const uint8_t* w_my = r_ok ? (weights + (size_t) r_my * rbytes) : nullptr;

    float acc[MTILE][8];
#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt)
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[mt][k] = 0.0f;

    auto run_loop = [&](auto gtype_tag) {
        constexpr int GT = decltype(gtype_tag)::value;
        for (int ch = 0; ch < nchunks; ++ch) {
            const int kb0 = ch << 3;
            const int nb_here = min(8, nb32 - kb0);
            for (int idx = tid; idx < T * 8; idx += 128) {
                const int tk = idx >> 3;
                const int b  = idx & 7;
                if (b < nb_here) {
                    const Q81Block& xb = xq[(size_t) tk * nb32 + (size_t) (kb0 + b)];
                    const float2 ds = __half22float2(xb.ds);
                    u.x.s_xd[tk][b] = ds.x;
                    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                    const uint32_t q0 = s32[0], q1 = s32[1], q2 = s32[2], q3 = s32[3];
                    const uint32_t q4 = s32[4], q5 = s32[5], q6 = s32[6], q7 = s32[7];
                    uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                    d2[0] = make_uint2(q0, q1); d2[1] = make_uint2(q2, q3);
                    d2[2] = make_uint2(q4, q5); d2[3] = make_uint2(q6, q7);
                    if constexpr (GT == kTypeQ4_K || GT == kTypeQ5_K) {
                        int qsum = 0;
                        qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q0, qsum, false);
                        qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q1, qsum, false);
                        qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q2, qsum, false);
                        qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q3, qsum, false);
                        qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q4, qsum, false);
                        qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q5, qsum, false);
                        qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q6, qsum, false);
                        qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q7, qsum, false);
                        u.x.s_xs[tk][b] = ds.x * (float) qsum;
                    } else {
                        u.x.s_xs[tk][b] = ds.y;
                    }
                } else {
                    u.x.s_xd[tk][b] = 0.0f; u.x.s_xs[tk][b] = 0.0f;
                    uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                    d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
                    d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
                }
            }
            __syncthreads();
            ks4_accum_chunk_r97<GT, MTILE>(w_my, r_ok, ch, kb0, nb_here, u.x.s_xq, u.x.s_xd, u.x.s_xs, wave, l16, hi, acc);
            __syncthreads();
        }
    };
    (void) need_qsum;
    if (gtype == kTypeQ8_0)       run_loop(std::integral_constant<int, kTypeQ8_0>{});
    else if (gtype == kTypeQ4_K)  run_loop(std::integral_constant<int, kTypeQ4_K>{});
    else if (gtype == kTypeQ5_K)  run_loop(std::integral_constant<int, kTypeQ5_K>{});
    else if (gtype == kTypeQ6_K)  run_loop(std::integral_constant<int, kTypeQ6_K>{});
    else                          run_loop(std::integral_constant<int, kTypeIQ4_XS>{});

#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt) {
        const int tk = mt * 16 + l16;
        if (tk < T) {
#pragma unroll
            for (int k = 0; k < 8; ++k) u.s_red[wave][tk][hi * 8 + k] = acc[mt][k];
        }
    }
    __syncthreads();
    for (int idx = tid; idx < T * 16; idx += 128) {
        const int tk = idx >> 4;
        const int rr = idx & 15;
        if (row0 + rr < n_out) {
            out[(size_t) tk * (size_t) n_out + row0 + rr] =
                (u.s_red[0][tk][rr] + u.s_red[1][tk][rr]) + (u.s_red[2][tk][rr] + u.s_red[3][tk][rr]);
        }
    }
#else
    (void) p; (void) xq; (void) n_in; (void) T;
#endif
}

// Addition 2 Milestone 5: 256-thread (8-wave = 2 wave-groups of 4 waves) INT8 WMMA kernel for out-proj (n_out <= 2048)!
// Doubles occupancy on all 40 GDN/QSA out-proj layers (8 -> 16 waves/CU) with ZERO split_k reduce kernel launch!
template <int GTYPE, int MTILE>
__global__ void __launch_bounds__(256) dense_i8_wmma_ks8_r97_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    float* __restrict__ out, int n_in, int n_out, int T) {
#if R97_DENSE_HAS_WMMA
    constexpr int kRows = MTILE * 16;
    __shared__ union {
        struct {
            __align__(8) int8_t s_xq[2][kRows][kActPad];
            float s_xd[2][kRows][8];
            float s_xs[2][kRows][8];
        } x;
        float s_red[4][kRows][16];
    } u;

    const int tid  = (int) threadIdx.x;  // 0..255
    const int wave = tid >> 5;           // 0..7
    const int wg   = wave >> 2;          // 0 or 1 (2 chunk-groups in parallel!)
    const int lw   = wave & 3;           // 0..3
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    const int row0 = (int) blockIdx.x * 16;
    const int r_my = row0 + l16;
    const bool r_ok = (r_my < n_out);

    const int nb32    = n_in >> 5;
    const int nchunks = (nb32 + 7) >> 3;

    for (int i = tid; i < 2 * kRows * 32; i += 256) {
        const int tmp = i >> 5;
        const int g = tmp / kRows;
        const int tk = tmp - g * kRows;
        if (tk >= T) *reinterpret_cast<uint2*>(&u.x.s_xq[g][tk][(i & 31) * 8]) = make_uint2(0u, 0u);
    }
    for (int i = tid; i < 2 * kRows * 8; i += 256) {
        const int tmp = i >> 3;
        const int g = tmp / kRows;
        const int tk = tmp - g * kRows;
        if (tk >= T) { u.x.s_xd[g][tk][i & 7] = 0.0f; u.x.s_xs[g][tk][i & 7] = 0.0f; }
    }

    const size_t rbytes = row_bytes_of<GTYPE>(n_in);
    const uint8_t* w_my = r_ok ? (weights + (size_t) r_my * rbytes) : nullptr;

    float acc[MTILE][8];
#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt)
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[mt][k] = 0.0f;

    for (int ch0 = 0; ch0 < nchunks; ch0 += 2) {
        // Wave-group wg loads chunk ch0 + wg (128 threads per chunk!)
        const int ch_my = ch0 + wg;
        const int kb0_my = ch_my << 3;
        const int nb_my = (ch_my < nchunks) ? min(8, nb32 - kb0_my) : 0;
        const int ltid = tid & 127;
        for (int idx = ltid; idx < T * 8; idx += 128) {
            const int tk = idx >> 3;
            const int b  = idx & 7;
            if (b < nb_my) {
                const Q81Block& xb = xq[(size_t) tk * nb32 + (size_t) (kb0_my + b)];
                const float2 ds = __half22float2(xb.ds);
                u.x.s_xd[wg][tk][b] = ds.x;
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                const uint32_t q0 = s32[0], q1 = s32[1], q2 = s32[2], q3 = s32[3];
                const uint32_t q4 = s32[4], q5 = s32[5], q6 = s32[6], q7 = s32[7];
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[wg][tk][b * 32]);
                d2[0] = make_uint2(q0, q1); d2[1] = make_uint2(q2, q3);
                d2[2] = make_uint2(q4, q5); d2[3] = make_uint2(q6, q7);
                if constexpr (GTYPE == kTypeQ4_K || GTYPE == kTypeQ5_K) {
                    int qsum = 0;
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q0, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q1, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q2, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q3, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q4, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q5, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q6, qsum, false);
                    qsum = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) q7, qsum, false);
                    u.x.s_xs[wg][tk][b] = ds.x * (float) qsum;
                } else {
                    u.x.s_xs[wg][tk][b] = ds.y;
                }
            } else {
                u.x.s_xd[wg][tk][b] = 0.0f; u.x.s_xs[wg][tk][b] = 0.0f;
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[wg][tk][b * 32]);
                d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
                d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
            }
        }
        __syncthreads();
        if (ch_my < nchunks) {
            ks4_accum_chunk_r97<GTYPE, MTILE>(w_my, r_ok, ch_my, kb0_my, nb_my, u.x.s_xq[wg], u.x.s_xd[wg], u.x.s_xs[wg], lw, l16, hi, acc);
        }
        __syncthreads();
    }

    // 2-step 8-wave -> 4-slot LDS reduction (keeps u.s_red tiny!)
    if (wg == 0) {
#pragma unroll
        for (int mt = 0; mt < MTILE; ++mt) {
            const int tk = mt * 16 + l16;
            if (tk < T) {
#pragma unroll
                for (int k = 0; k < 8; ++k) u.s_red[lw][tk][hi * 8 + k] = acc[mt][k];
            }
        }
    }
    __syncthreads();
    if (wg == 1) {
#pragma unroll
        for (int mt = 0; mt < MTILE; ++mt) {
            const int tk = mt * 16 + l16;
            if (tk < T) {
#pragma unroll
                for (int k = 0; k < 8; ++k) u.s_red[lw][tk][hi * 8 + k] += acc[mt][k];
            }
        }
    }
    __syncthreads();
    for (int idx = tid; idx < T * 16; idx += 256) {
        const int tk = idx >> 4;
        const int rr = idx & 15;
        if (row0 + rr < n_out) {
            out[(size_t) tk * (size_t) n_out + row0 + rr] =
                (u.s_red[0][tk][rr] + u.s_red[1][tk][rr]) + (u.s_red[2][tk][rr] + u.s_red[3][tk][rr]);
        }
    }
#else
    (void) weights; (void) xq; (void) out; (void) n_in; (void) n_out; (void) T;
#endif
}

template <int GTYPE>
static bool dispatch_type(const uint8_t* w, const Q81Block* xq, float* y,
                          int n_in, int n_out, int T, cudaStream_t s) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    const int nchunks = ((n_in >> 5) + 7) >> 3;
    const size_t x_col_blk = (size_t) (n_in >> 5);

    static const bool use_t32 = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_DENSE_T32", true);
    static const bool use_ks8 = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_DENSE_KS8", true);
    static const bool use_ks4 = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_DENSE_KS4", true);
    static const bool use_t64 = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_DENSE_T64", true);
    if (T > 32) {
        if (use_t64 && use_ks8 && n_out >= 1024 && n_out <= 2048 && nchunks >= 8 && T <= 64) {
            const unsigned nb = (unsigned) ((n_out + 15) / 16);
            dense_i8_wmma_ks8_r97_kernel<GTYPE, 4><<<nb, 256u, 0, s>>>(w, xq, y, n_in, n_out, T);
            return cudaGetLastError() == cudaSuccess;
        }
        for (int t0 = 0; t0 < T; t0 += 32) {
            const int nt = (T - t0 > 32) ? 32 : (T - t0);
            if (!dispatch_type<GTYPE>(w, xq + (size_t) t0 * x_col_blk, y + (size_t) t0 * (size_t) n_out, n_in, n_out, nt, s))
                return false;
        }
        return true;
    }

    if (use_ks8 && n_out >= 1024 && n_out <= 2048 && nchunks >= 8 && T >= 1 && T <= 32) {
        const unsigned nb = (unsigned) ((n_out + 15) / 16);
        if (T <= 16) dense_i8_wmma_ks8_r97_kernel<GTYPE, 1><<<nb, 256u, 0, s>>>(w, xq, y, n_in, n_out, T);
        else         dense_i8_wmma_ks8_r97_kernel<GTYPE, 2><<<nb, 256u, 0, s>>>(w, xq, y, n_in, n_out, T);
        return cudaGetLastError() == cudaSuccess;
    }
    static const int ks4_max_n = strata::core::r9700_q4_env_int("STRATA_R9700_Q4_DENSE_KS4_MAX_N", 4096);
    static const int out_sk    = strata::core::r9700_q4_env_int("STRATA_R9700_Q4_DENSE_OUT_SK", 1);
    static const bool allow_split = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_DENSE_SPLITK", true);

    if (use_t32 && T > 16 && T <= 32 && n_out <= 8192) {
        int split_k = 1;
        float* part = nullptr;
        if (allow_split && n_out <= 512 && nchunks >= 4) {
            part = ensure_split_part(dev, s);
            if (part != nullptr) {
                split_k = (n_out <= 256 && nchunks >= 4) ? 4 : 2;
                if (split_k > nchunks) split_k = nchunks;
            }
        }
        const dim3 grid((unsigned) ((n_out + 15) / 16), (unsigned) split_k);
        if (split_k > 1) {
            dense_i8_wmma_ks4_t32_r97_kernel<GTYPE><<<grid, 128, 0, s>>>(w, xq, part, n_in, n_out, T, split_k);
            const unsigned rblk = (unsigned) ((T * n_out + 255) / 256);
            reduce_split_k_kernel<<<rblk, 256, 0, s>>>(part, y, n_out, T, split_k);
        } else {
            dense_i8_wmma_ks4_t32_r97_kernel<GTYPE><<<grid, 128, 0, s>>>(w, xq, y, n_in, n_out, T, 1);
        }
        return cudaGetLastError() == cudaSuccess;
    }

    for (int t0 = 0; t0 < T; t0 += 16) {
        const int nt = (T - t0 < 16) ? (T - t0) : 16;
        const Q81Block* x_sub = xq + (size_t) t0 * x_col_blk;
        float* y_sub = y + (size_t) t0 * (size_t) n_out;

        if (use_ks4 && n_out <= ks4_max_n) {
            int split_k = 1;
            float* part = nullptr;
            if (allow_split && n_out <= kMaxSplitOut) {
                if (n_out <= 512 && nchunks >= 4) {
                    part = ensure_split_part(dev, s);
                    if (part != nullptr) {
                        split_k = (n_out <= 256 && nchunks >= 4) ? 4 : 2;
                        if (split_k > nchunks) split_k = nchunks;
                    }
                } else if (n_out <= 2048 && nchunks >= 8 && out_sk > 1) {
                    part = ensure_split_part(dev, s);
                    if (part != nullptr) {
                        split_k = (out_sk > kMaxSplitK) ? kMaxSplitK : out_sk;
                        if (split_k > nchunks) split_k = nchunks;
                    }
                }
            }
            const dim3 grid((unsigned) ((n_out + 15) / 16), (unsigned) split_k);
            if (split_k > 1) {
                dense_i8_wmma_ks4_r97_kernel<GTYPE><<<grid, 128, 0, s>>>(w, x_sub, part, n_in, n_out, nt, split_k);
                const unsigned rblk = (unsigned) ((nt * n_out + 255) / 256);
                reduce_split_k_kernel<<<rblk, 256, 0, s>>>(part, y_sub, n_out, nt, split_k);
            } else {
                dense_i8_wmma_ks4_r97_kernel<GTYPE><<<grid, 128, 0, s>>>(w, x_sub, y_sub, n_in, n_out, nt, 1);
            }
            continue;
        }

        int split_k = 1;
        float* part = nullptr;
        if (allow_split && n_out <= kMaxSplitOut && ((n_out <= 512 && nchunks >= 4) || (n_out <= 2048 && nchunks >= 8))) {
            part = ensure_split_part(dev, s);
            if (part != nullptr) {
                if (n_out <= 256 && nchunks >= 8) split_k = 8;
                else if (n_out <= 512) split_k = 4;
                else split_k = (nchunks >= 16) ? 4 : 2;
                if (split_k > nchunks) split_k = nchunks;
            }
        }

        if (split_k > 1) {
            const dim3 grid((unsigned) ((n_out + 63) / 64), (unsigned) split_k);
            dense_i8_wmma_r97_kernel<GTYPE, 4><<<grid, 128, 0, s>>>(w, x_sub, part, n_in, n_out, nt, split_k);
            const unsigned rblk = (unsigned) ((nt * n_out + 255) / 256);
            reduce_split_k_kernel<<<rblk, 256, 0, s>>>(part, y_sub, n_out, nt, split_k);
        } else if (n_out <= 512) {
            const dim3 grid((unsigned) ((n_out + 15) / 16), 1u);
            dense_i8_wmma_r97_kernel<GTYPE, 1><<<grid, 32, 0, s>>>(w, x_sub, y_sub, n_in, n_out, nt, 1);
        } else if (n_out <= 2048) {
            const dim3 grid((unsigned) ((n_out + 31) / 32), 1u);
            dense_i8_wmma_r97_kernel<GTYPE, 2><<<grid, 64, 0, s>>>(w, x_sub, y_sub, n_in, n_out, nt, 1);
        } else {
            const dim3 grid((unsigned) ((n_out + 63) / 64), 1u);
            dense_i8_wmma_r97_kernel<GTYPE, 4><<<grid, 128, 0, s>>>(w, x_sub, y_sub, n_in, n_out, nt, 1);
        }
    }
    return cudaGetLastError() == cudaSuccess;
}


#include "dense_i8_tc_r97_exact.cuh"

}  // namespace r97_dense
#endif  // __HIPCC__
