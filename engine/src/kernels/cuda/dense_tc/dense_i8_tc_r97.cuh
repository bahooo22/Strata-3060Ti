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


// ---- Phase 4F-Final: Single-Pass Sequential-Weight 0-ULP Exact-Tree INT8 WMMA IQ4_XS Kernel (gfx1201) ----
// Matches Q4=1 ks4's sequential single-read weight loop (100% cache-line utilization, ZERO weight re-reads!)
// with NGRP=2 (256t = 32 rows/CTA for n_out>=4096 -> 2x less L2 x traffic!) and NGRP=1 (128t = 16 rows/CTA
// for n_out<=2048 -> 128 CTAs on 64-CU R9700!).
// Fused (gw, gw+4) shuffle loop packs (ls_a, ls_b) and shares d_all -> 16 shuffles/sb (50% fewer shuffles!),
// exact 4-warp + warp_sum(xor 16,8,4,2,1) binary tree with v0 barrier -> 0.000000 ULP vs T=1 native_mmvq!

template <int N_IN, int NGRP>
__global__ void __launch_bounds__(NGRP * 128, 2) dense_i8_wmma_iq4xs_exact_r97_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    float* __restrict__ out, int n_out, int T) {
#if R97_DENSE_HAS_WMMA
    static_assert(N_IN == 2048 || N_IN == 4096, "IQ4_XS exact WMMA supports n_in 2048 or 4096");
    static_assert(NGRP == 1 || NGRP == 2, "IQ4_XS exact WMMA supports NGRP=1 or 2");
    constexpr int NTHREADS = NGRP * 128;
    constexpr int NB32     = N_IN >> 5;
    constexpr int NSB      = N_IN >> 8;
    constexpr int NW4      = NSB / 4;   // 2 for 2048, 4 for 4096
    constexpr size_t RBYTES = (size_t) NSB * 136u;

    __shared__ union {
        struct {
            __align__(16) int8_t s_xq[2][16][kActPad];  // 8,448 B
            float s_xd[2][16][8];                       // 1,024 B -> 9,472 B
        } x;
        float s_red[NGRP][4][16][16];                   // 4,096 B (NGRP=1) or 8,192 B (NGRP=2)
    } u;

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int grp  = wave >> 2;  // 0 or 1
    const int gw   = wave & 3;   // 0..3 -> owns sub-blocks b_a = gw, b_b = gw + 4!
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int row0 = ((int) blockIdx.x * NGRP + grp) * 16;
    const int r_my = row0 + l16;
    const bool r_ok = (r_my < n_out);
    const uint8_t* w_my = r_ok ? (weights + (size_t) r_my * RBYTES) : nullptr;

    // Zero pad inactive tokens (tk >= T) once in both ping-pong buffers
    if (T < 16) {
        for (int i = tid; i < 16 * 32; i += NTHREADS) {
            const int tk = i >> 5;
            const int c8 = i & 31;
            if (tk >= T) {
                *reinterpret_cast<uint2*>(&u.x.s_xq[0][tk][c8 * 8]) = make_uint2(0u, 0u);
                *reinterpret_cast<uint2*>(&u.x.s_xq[1][tk][c8 * 8]) = make_uint2(0u, 0u);
            }
        }
        for (int i = tid; i < 128; i += NTHREADS) {
            const int tk = i >> 3;
            const int b  = i & 7;
            if (tk >= T) { u.x.s_xd[0][tk][b] = 0.0f; u.x.s_xd[1][tk][b] = 0.0f; }
        }
    }

    auto stage_ch = [&](int ch, int buf) {
        if constexpr (NGRP == 2) {
            const int st_blk  = tid >> 1;
            const int st_half = tid & 1;
            const int st_tk   = st_blk >> 3;
            const int st_b    = st_blk & 7;
            if (st_tk < T) {
                const Q81Block& xb = xq[(size_t) st_tk * NB32 + (size_t) ((ch << 3) + st_b)];
                if (st_half == 0) u.x.s_xd[buf][st_tk][st_b] = __low2float(xb.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs) + st_half * 4;
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[buf][st_tk][st_b * 32 + st_half * 16]);
                d2[0] = make_uint2(s32[0], s32[1]);
                d2[1] = make_uint2(s32[2], s32[3]);
            }
        } else {
            const int st_tk = tid >> 3;
            const int st_b  = tid & 7;
            if (st_tk < T) {
                const Q81Block& xb = xq[(size_t) st_tk * NB32 + (size_t) ((ch << 3) + st_b)];
                u.x.s_xd[buf][st_tk][st_b] = __low2float(xb.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[buf][st_tk][st_b * 32]);
                d2[0] = make_uint2(s32[0], s32[1]);
                d2[1] = make_uint2(s32[2], s32[3]);
                d2[2] = make_uint2(s32[4], s32[5]);
                d2[3] = make_uint2(s32[6], s32[7]);
            }
        }
    };

    float b0_a[8], b1_a[8], b0_b[8], b1_b[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) { b0_a[k] = 0.0f; b1_a[k] = 0.0f; b0_b[k] = 0.0f; b1_b[k] = 0.0f; }

    constexpr int kChBase[4] = {0, 2, 1, 3};
    int step = 0;
    stage_ch(kChBase[0], 0);
    __syncthreads();

#pragma unroll 1
    for (int g4 = 0; g4 < 4; ++g4) {
        const int cb = kChBase[g4];
        float p_a[8], p_b[8];
#pragma unroll 1
        for (int w4 = 0; w4 < NW4; ++w4) {
            const int cur_buf  = step & 1;
            const int nxt_step = step + 1;
            if (nxt_step < NSB) {
                const int ng4 = (NW4 == 2) ? (nxt_step >> 1) : (nxt_step >> 2);
                const int nw4 = (NW4 == 2) ? (nxt_step & 1)  : (nxt_step & 3);
                stage_ch(kChBase[ng4] + (nw4 << 2), nxt_step & 1);
            }
            const int ch = cb + (w4 << 2);
            const uint8_t* blk = r_ok ? (w_my + (size_t) ch * 136u) : nullptr;
            const float d_all_my = r_ok ? ld_fp16_b2(blk) : 0.0f;
            const uint16_t sh = r_ok ? *reinterpret_cast<const uint16_t*>(blk + 2) : (uint16_t) 0u;
            const uint32_t sl = r_ok ? ld32_u(blk + 4) : 0u;
            const int ba = gw, bb = gw + 4;
            const uint32_t ls_au = ((sl >> (4 * ba)) & 0x0Fu) | (((sh >> (2 * ba)) & 3u) << 4);
            const uint32_t ls_bu = ((sl >> (4 * bb)) & 0x0Fu) | (((sh >> (2 * bb)) & 3u) << 4);
            const uint32_t ls_ab_my = r_ok ? (ls_au | (ls_bu << 8)) : (32u | (32u << 8));

            const uint2 ra = r_ok ? ld64_u(blk + 8 + ba * 16 + hi * 8) : make_uint2(0u, 0u);
            const uint2 w0a = iq4nl_lut8(ra.x), w1a = iq4nl_lut8(ra.y);
            const int2 bv0a = *reinterpret_cast<const int2*>(&u.x.s_xq[cur_buf][l16][ba * 32 + hi * 8]);
            const int2 bv1a = *reinterpret_cast<const int2*>(&u.x.s_xq[cur_buf][l16][ba * 32 + 16 + hi * 8]);
            i32x8_t dota = {0, 0, 0, 0, 0, 0, 0, 0};
            dota = wmma_s8(i8x8_t{(int) w0a.x, (int) w1a.x}, i8x8_t{bv0a.x, bv0a.y}, dota);
            dota = wmma_s8(i8x8_t{(int) w0a.y, (int) w1a.y}, i8x8_t{bv1a.x, bv1a.y}, dota);

            const uint2 rb = r_ok ? ld64_u(blk + 8 + bb * 16 + hi * 8) : make_uint2(0u, 0u);
            const uint2 w0b = iq4nl_lut8(rb.x), w1b = iq4nl_lut8(rb.y);
            const int2 bv0b = *reinterpret_cast<const int2*>(&u.x.s_xq[cur_buf][l16][bb * 32 + hi * 8]);
            const int2 bv1b = *reinterpret_cast<const int2*>(&u.x.s_xq[cur_buf][l16][bb * 32 + 16 + hi * 8]);
            i32x8_t dotb = {0, 0, 0, 0, 0, 0, 0, 0};
            dotb = wmma_s8(i8x8_t{(int) w0b.x, (int) w1b.x}, i8x8_t{bv0b.x, bv0b.y}, dotb);
            dotb = wmma_s8(i8x8_t{(int) w0b.y, (int) w1b.y}, i8x8_t{bv1b.x, bv1b.y}, dotb);

            const float dxa = u.x.s_xd[cur_buf][l16][ba];
            const float dxb = u.x.s_xd[cur_buf][l16][bb];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float d_all    = __shfl_sync(0xFFFFFFFFu, d_all_my, hi * 8 + k);
                const uint32_t ls_ab = __shfl_sync(0xFFFFFFFFu, ls_ab_my, hi * 8 + k);
                const int ls_a = (int) (ls_ab & 0xFFu) - 32;
                const int ls_b = (int) ((ls_ab >> 8) & 0xFFu) - 32;
                const float va = __fadd_rn(0.0f, __fmul_rn(__fmul_rn(d_all, dxa), (float) (dota[k] * ls_a)));
                const float vb = __fadd_rn(0.0f, __fmul_rn(__fmul_rn(d_all, dxb), (float) (dotb[k] * ls_b)));
                p_a[k] = (w4 == 0) ? va : __fadd_rn(p_a[k], va);
                p_b[k] = (w4 == 0) ? vb : __fadd_rn(p_b[k], vb);
            }

            step = nxt_step;
            __syncthreads();
        }
        if (g4 == 0) {
#pragma unroll
            for (int k = 0; k < 8; ++k) { b0_a[k] = p_a[k]; b0_b[k] = p_b[k]; }
        } else if (g4 == 1) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                b0_a[k] = __fadd_rn(b0_a[k], p_a[k]);
                b0_b[k] = __fadd_rn(b0_b[k], p_b[k]);
            }
        } else if (g4 == 2) {
#pragma unroll
            for (int k = 0; k < 8; ++k) { b1_a[k] = p_a[k]; b1_b[k] = p_b[k]; }
        } else {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                b1_a[k] = __fadd_rn(b1_a[k], p_a[k]);
                b1_b[k] = __fadd_rn(b1_b[k], p_b[k]);
            }
        }
    }

    // Write d_gw = C(gw) + C(gw+4) into u.s_red[grp][gw][tk][rr]
    if (l16 < T) {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float ca = __fadd_rn(b0_a[k], b1_a[k]);
            const float cb = __fadd_rn(b0_b[k], b1_b[k]);
            u.s_red[grp][gw][l16][hi * 8 + k] = __fadd_rn(ca, cb);
        }
    }
    __syncthreads();

    const int g_tid = tid & 127;
    for (int idx = g_tid; idx < T * 16; idx += 128) {
        const int tk = idx >> 4;
        const int rr = idx & 15;
        if (row0 + rr < n_out) {
            const float e0 = __fadd_rn(u.s_red[grp][0][tk][rr], u.s_red[grp][2][tk][rr]);
            const float e1 = __fadd_rn(u.s_red[grp][1][tk][rr], u.s_red[grp][3][tk][rr]);
            out[(size_t) tk * (size_t) n_out + row0 + rr] = __fadd_rn(e0, e1);
        }
    }
#else
    (void) weights; (void) xq; (void) out; (void) n_out; (void) T;
#endif
}


// ---- Phase 3 Exact-Mode MTILE=2 (T=17..32) Single-Pass 0-ULP INT8 WMMA IQ4_XS Kernel ----
template <int N_IN>
__global__ void __launch_bounds__(128, 2) dense_i8_wmma_iq4xs_exact_t32_r97_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    float* __restrict__ out, int n_out, int T) {
#if R97_DENSE_HAS_WMMA
    static_assert(N_IN == 2048 || N_IN == 4096, "IQ4_XS exact T32 supports n_in 2048 or 4096");
    constexpr int NB32 = N_IN >> 5;
    constexpr int NSB  = N_IN >> 8;
    constexpr int NW4  = NSB / 4;
    constexpr size_t RBYTES = (size_t) NSB * 136u;

    __shared__ union {
        struct {
            __align__(16) int8_t s_xq[32][kActPad];
            float s_xd[32][8];
        } x;
        float s_red[4][32][16];
    } u;

    const int tid  = (int) threadIdx.x;
    const int gw   = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int row0 = (int) blockIdx.x * 16;
    const int r_my = row0 + l16;
    const bool r_ok = (r_my < n_out);
    const uint8_t* w_my = r_ok ? (weights + (size_t) r_my * RBYTES) : nullptr;

    if (T < 32) {
        for (int i = tid; i < 32 * 32; i += 128) {
            const int tk = i >> 5;
            if (tk >= T) *reinterpret_cast<uint2*>(&u.x.s_xq[tk][(i & 31) * 8]) = make_uint2(0u, 0u);
        }
        for (int i = tid; i < 256; i += 128) {
            const int tk = i >> 3;
            if (tk >= T) u.x.s_xd[tk][i & 7] = 0.0f;
        }
    }

    auto stage_ch = [&](int ch) {
        for (int idx = tid; idx < 32 * 8; idx += 128) {
            const int tk = idx >> 3;
            const int b  = idx & 7;
            if (tk < T) {
                const Q81Block& xb = xq[(size_t) tk * NB32 + (size_t) ((ch << 3) + b)];
                u.x.s_xd[tk][b] = __low2float(xb.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[tk][b * 32]);
                d2[0] = make_uint2(s32[0], s32[1]);
                d2[1] = make_uint2(s32[2], s32[3]);
                d2[2] = make_uint2(s32[4], s32[5]);
                d2[3] = make_uint2(s32[6], s32[7]);
            }
        }
    };

    float b0_a[2][8], b1_a[2][8], b0_b[2][8], b1_b[2][8];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            b0_a[mt][k] = 0.0f; b1_a[mt][k] = 0.0f; b0_b[mt][k] = 0.0f; b1_b[mt][k] = 0.0f;
        }

    constexpr int kChBase[4] = {0, 2, 1, 3};
#pragma unroll 1
    for (int g4 = 0; g4 < 4; ++g4) {
        const int cb = kChBase[g4];
        float p_a[2][8], p_b[2][8];
#pragma unroll 1
        for (int w4 = 0; w4 < NW4; ++w4) {
            const int ch = cb + (w4 << 2);
            stage_ch(ch);
            __syncthreads();

            const uint8_t* blk = r_ok ? (w_my + (size_t) ch * 136u) : nullptr;
            const float d_all_my = r_ok ? ld_fp16_b2(blk) : 0.0f;
            const uint16_t sh = r_ok ? *reinterpret_cast<const uint16_t*>(blk + 2) : (uint16_t) 0u;
            const uint32_t sl = r_ok ? ld32_u(blk + 4) : 0u;
            const int ba = gw, bb = gw + 4;
            const uint32_t ls_au = ((sl >> (4 * ba)) & 0x0Fu) | (((sh >> (2 * ba)) & 3u) << 4);
            const uint32_t ls_bu = ((sl >> (4 * bb)) & 0x0Fu) | (((sh >> (2 * bb)) & 3u) << 4);
            const uint32_t ls_ab_my = r_ok ? (ls_au | (ls_bu << 8)) : (32u | (32u << 8));

            const uint2 ra = r_ok ? ld64_u(blk + 8 + ba * 16 + hi * 8) : make_uint2(0u, 0u);
            const uint2 w0a = iq4nl_lut8(ra.x), w1a = iq4nl_lut8(ra.y);
            const uint2 rb = r_ok ? ld64_u(blk + 8 + bb * 16 + hi * 8) : make_uint2(0u, 0u);
            const uint2 w0b = iq4nl_lut8(rb.x), w1b = iq4nl_lut8(rb.y);

            float d_sh[8];
            int lsa_sh[8], lsb_sh[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                d_sh[k] = __shfl_sync(0xFFFFFFFFu, d_all_my, hi * 8 + k);
                const uint32_t ls_ab = __shfl_sync(0xFFFFFFFFu, ls_ab_my, hi * 8 + k);
                lsa_sh[k] = (int) (ls_ab & 0xFFu) - 32;
                lsb_sh[k] = (int) ((ls_ab >> 8) & 0xFFu) - 32;
            }

#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int tk = mt * 16 + l16;
                const int2 bv0a = *reinterpret_cast<const int2*>(&u.x.s_xq[tk][ba * 32 + hi * 8]);
                const int2 bv1a = *reinterpret_cast<const int2*>(&u.x.s_xq[tk][ba * 32 + 16 + hi * 8]);
                i32x8_t dota = {0, 0, 0, 0, 0, 0, 0, 0};
                dota = wmma_s8(i8x8_t{(int) w0a.x, (int) w1a.x}, i8x8_t{bv0a.x, bv0a.y}, dota);
                dota = wmma_s8(i8x8_t{(int) w0a.y, (int) w1a.y}, i8x8_t{bv1a.x, bv1a.y}, dota);

                const int2 bv0b = *reinterpret_cast<const int2*>(&u.x.s_xq[tk][bb * 32 + hi * 8]);
                const int2 bv1b = *reinterpret_cast<const int2*>(&u.x.s_xq[tk][bb * 32 + 16 + hi * 8]);
                i32x8_t dotb = {0, 0, 0, 0, 0, 0, 0, 0};
                dotb = wmma_s8(i8x8_t{(int) w0b.x, (int) w1b.x}, i8x8_t{bv0b.x, bv0b.y}, dotb);
                dotb = wmma_s8(i8x8_t{(int) w0b.y, (int) w1b.y}, i8x8_t{bv1b.x, bv1b.y}, dotb);

                const float dxa = u.x.s_xd[tk][ba];
                const float dxb = u.x.s_xd[tk][bb];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float va = __fadd_rn(0.0f, __fmul_rn(__fmul_rn(d_sh[k], dxa), (float) (dota[k] * lsa_sh[k])));
                    const float vb = __fadd_rn(0.0f, __fmul_rn(__fmul_rn(d_sh[k], dxb), (float) (dotb[k] * lsb_sh[k])));
                    p_a[mt][k] = (w4 == 0) ? va : __fadd_rn(p_a[mt][k], va);
                    p_b[mt][k] = (w4 == 0) ? vb : __fadd_rn(p_b[mt][k], vb);
                }
            }
            __syncthreads();
        }
        if (g4 == 0) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int k = 0; k < 8; ++k) { b0_a[mt][k] = p_a[mt][k]; b0_b[mt][k] = p_b[mt][k]; }
        } else if (g4 == 1) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    b0_a[mt][k] = __fadd_rn(b0_a[mt][k], p_a[mt][k]);
                    b0_b[mt][k] = __fadd_rn(b0_b[mt][k], p_b[mt][k]);
                }
        } else if (g4 == 2) {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int k = 0; k < 8; ++k) { b1_a[mt][k] = p_a[mt][k]; b1_b[mt][k] = p_b[mt][k]; }
        } else {
#pragma unroll
            for (int mt = 0; mt < 2; ++mt)
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    b1_a[mt][k] = __fadd_rn(b1_a[mt][k], p_a[mt][k]);
                    b1_b[mt][k] = __fadd_rn(b1_b[mt][k], p_b[mt][k]);
                }
        }
    }

#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int tk = mt * 16 + l16;
        if (tk < T) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float ca = __fadd_rn(b0_a[mt][k], b1_a[mt][k]);
                const float cb = __fadd_rn(b0_b[mt][k], b1_b[mt][k]);
                u.s_red[gw][tk][hi * 8 + k] = __fadd_rn(ca, cb);
            }
        }
    }
    __syncthreads();

    for (int idx = tid; idx < T * 16; idx += 128) {
        const int tk = idx >> 4;
        const int rr = idx & 15;
        if (row0 + rr < n_out) {
            const float e0 = __fadd_rn(u.s_red[0][tk][rr], u.s_red[2][tk][rr]);
            const float e1 = __fadd_rn(u.s_red[1][tk][rr], u.s_red[3][tk][rr]);
            out[(size_t) tk * (size_t) n_out + row0 + rr] = __fadd_rn(e0, e1);
        }
    }
#else
    (void) weights; (void) xq; (void) out; (void) n_out; (void) T;
#endif
}

// ---- Phase 3 v2: High-Bandwidth 0-ULP Exact-Tree INT8 WMMA Q5_K & Q4_K Kernel (n_in=2048/4096, MTILE=1/2, T=4..32) ----
// Hoists dm/scales decode & half2->float2 conversion outside (qi, mt), ping-pongs s_xq for N_IN=2048 (1 barrier/sb!),
// and preserves exact native_mmvq_multi_kernel<Q5K/Q4K, NC, 4, 2> warp-ascending + XOR-16,8,4,2,1 reduction (0 ULP, PRIV=0).
template <int N_IN, bool IS_Q5K, int MTILE>
__global__ void __launch_bounds__(256, (MTILE == 1 ? 2 : 1)) dense_i8_wmma_q45k_exact_r97_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    float* __restrict__ out, int n_out, int T) {
#if R97_DENSE_HAS_WMMA
    static_assert(N_IN == 2048 || N_IN == 4096, "Q4K/Q5K exact WMMA supports n_in 2048 or 4096");
    static_assert(MTILE == 1 || MTILE == 2, "MTILE must be 1 or 2");
    constexpr int kRows = MTILE * 16;
    constexpr int NB32  = N_IN >> 5;
    constexpr int NSB   = N_IN >> 8;
    constexpr int NITER = NSB >> 3;      // 1 for 2048, 2 for 4096
    constexpr int NBUF  = (N_IN == 2048) ? 2 : 1;
    constexpr size_t BSZ = IS_Q5K ? 176u : 144u;
    constexpr size_t RBYTES = (size_t) NSB * BSZ;

    __shared__ union {
        struct {
            __align__(8) int8_t s_xq[NBUF][NITER][kRows][kActPad];
            float s_xd[NBUF][NITER][kRows][8];
            int16_t s_xsum[NBUF][NITER][kRows][8][4];
        } x;
        float s_red[4][4][16][16];
    } u;

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int j    = wave >> 1;
    const int qp   = wave & 1;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int row0 = (int) blockIdx.x * 16;
    const int r_my = row0 + l16;
    const bool r_ok = (r_my < n_out);
    const uint8_t* w_my = r_ok ? (weights + (size_t) r_my * RBYTES) : nullptr;

    if (T < kRows) {
#pragma unroll
        for (int buf = 0; buf < NBUF; ++buf) {
#pragma unroll
            for (int it = 0; it < NITER; ++it) {
                for (int i = tid; i < kRows * 32; i += 256) {
                    const int tk = i >> 5;
                    if (tk >= T) *reinterpret_cast<uint2*>(&u.x.s_xq[buf][it][tk][(i & 31) * 8]) = make_uint2(0u, 0u);
                }
                for (int i = tid; i < kRows * 8; i += 256) {
                    const int tk = i >> 3;
                    const int b  = i & 7;
                    if (tk >= T) {
                        u.x.s_xd[buf][it][tk][b] = 0.0f;
                        u.x.s_xsum[buf][it][tk][b][0] = 0; u.x.s_xsum[buf][it][tk][b][1] = 0;
                        u.x.s_xsum[buf][it][tk][b][2] = 0; u.x.s_xsum[buf][it][tk][b][3] = 0;
                    }
                }
            }
        }
    }

    auto stage_sb = [&](int ch_base, int buf) {
#pragma unroll
        for (int it = 0; it < NITER; ++it) {
            const int ch = ch_base + (it << 3);
            for (int idx = tid; idx < kRows * 8; idx += 256) {
                const int tk = idx >> 3;
                const int b  = idx & 7;
                if (tk < T) {
                    const Q81Block& xb = xq[(size_t) tk * NB32 + (size_t) ((ch << 3) + b)];
                    u.x.s_xd[buf][it][tk][b] = __low2float(xb.ds);
                    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                    uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[buf][it][tk][b * 32]);
#pragma unroll
                    for (int q4 = 0; q4 < 4; ++q4) {
                        const uint32_t u0 = s32[q4];
                        const uint32_t u1 = s32[q4 + 4];
                        d2[q4] = make_uint2(u0, u1);
                        const int s0 = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) u0, 0, false);
                        const int s1 = __builtin_amdgcn_sudot4(true, 0x01010101, true, (int) u1, s0, false);
                        u.x.s_xsum[buf][it][tk][b][q4] = (int16_t) s1;
                    }
                }
            }
        }
    };

    float acc_e[MTILE][2][8];
    float acc_o[MTILE][2][8];
#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt)
#pragma unroll
        for (int qi = 0; qi < 2; ++qi)
#pragma unroll
            for (int k = 0; k < 8; ++k) { acc_e[mt][qi][k] = 0.0f; acc_o[mt][qi][k] = 0.0f; }

    const int b0 = 2 * j;
    const int jm = j & 1;
    const uint32_t j_hi = (uint32_t) (-int32_t(j >= 2));

    if constexpr (NBUF == 2) {
        stage_sb(0, 0);
        __syncthreads();
    }

#pragma unroll 1
    for (int step = 0; step < 8; ++step) {
        const int w  = step >> 1;
        const int eo = step & 1;
        const int buf = (NBUF == 2) ? (step & 1) : 0;
        if constexpr (NBUF == 2) {
            if (step + 1 < 8) stage_sb(step + 1, (step + 1) & 1);
        } else {
            stage_sb(step, 0);
            __syncthreads();
        }

        // Hoist per-superblock dm & scales decode + shuffle ONCE across both qi=0,1 and all MTILE!
        float dmx[NITER][8], dmy[NITER][8];
        uint32_t scm_sh[NITER][8];
#pragma unroll
        for (int it = 0; it < NITER; ++it) {
            const int ch = step + (it << 3);
            const uint8_t* blk = r_ok ? (w_my + (size_t) ch * BSZ) : nullptr;
            uint32_t dm_my = 0u, scm_my = 0u;
            if (r_ok) {
                dm_my = ld32_u(blk);
                const uint16_t* sc16 = reinterpret_cast<const uint16_t*>(blk + 4);
                const uint32_t s0 = sc16[jm];
                const uint32_t s2 = sc16[jm + 2];
                const uint32_t s4 = sc16[jm + 4];
                const uint16_t aux0 = (uint16_t) (((s0 & 0x3f3fu) & ~j_hi) |
                                      ((((s4 >> 0) & 0x0f0fu) | ((s0 & 0xc0c0u) >> 2)) & j_hi));
                const uint16_t aux1 = (uint16_t) (((s2 & 0x3f3fu) & ~j_hi) |
                                      ((((s4 >> 4) & 0x0f0fu) | ((s2 & 0xc0c0u) >> 2)) & j_hi));
                scm_my = (uint32_t) aux0 | ((uint32_t) aux1 << 16);
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const uint32_t dmp = __shfl_sync(0xFFFFFFFFu, dm_my, hi * 8 + k);
                const float2 dmf = __half22float2(*reinterpret_cast<const half2*>(&dmp));
                dmx[it][k] = dmf.x;
                dmy[it][k] = dmf.y;
                scm_sh[it][k] = __shfl_sync(0xFFFFFFFFu, scm_my, hi * 8 + k);
            }
        }

#pragma unroll
        for (int qi = 0; qi < 2; ++qi) {
            const int q4 = qp * 2 + qi;
            float sum_w[MTILE][8];

#pragma unroll
            for (int it = 0; it < NITER; ++it) {
                const int ch = step + (it << 3);
                const uint8_t* blk = r_ok ? (w_my + (size_t) ch * BSZ) : nullptr;
                uint32_t a0_0 = 0u, a0_1 = 0u, a1_0 = 0u, a1_1 = 0u;
                if (r_ok && hi == 0) {
                    const uint8_t* ql_p = blk + (IS_Q5K ? 48 : 16) + 16 * b0 + 4 * q4;
                    const uint32_t vl0 = ld32_u(ql_p);
                    const uint32_t vl1 = ld32_u(ql_p + 16);
                    a0_0 = vl0 & 0x0f0f0f0fu;
                    a0_1 = vl1 & 0x0f0f0f0fu;
                    a1_0 = (vl0 >> 4) & 0x0f0f0f0fu;
                    a1_1 = (vl1 >> 4) & 0x0f0f0f0fu;
                    if constexpr (IS_Q5K) {
                        const uint8_t* qh_p = blk + 16 + 4 * q4;
                        const uint32_t vh0 = ld32_u(qh_p) >> b0;
                        const uint32_t vh1 = ld32_u(qh_p + 16) >> b0;
                        a0_0 |= (vh0 << 4) & 0x10101010u;
                        a0_1 |= (vh1 << 4) & 0x10101010u;
                        a1_0 |= ((vh0 >> 1) << 4) & 0x10101010u;
                        a1_1 |= ((vh1 >> 1) << 4) & 0x10101010u;
                    }
                }

#pragma unroll
                for (int mt = 0; mt < MTILE; ++mt) {
                    const int tk = mt * 16 + l16;
                    const int2 b0v = (hi == 0) ? *reinterpret_cast<const int2*>(&u.x.s_xq[buf][it][tk][(b0 + 0) * 32 + q4 * 8]) : make_int2(0, 0);
                    const int2 b1v = (hi == 0) ? *reinterpret_cast<const int2*>(&u.x.s_xq[buf][it][tk][(b0 + 1) * 32 + q4 * 8]) : make_int2(0, 0);
                    i32x8_t dot0 = {0, 0, 0, 0, 0, 0, 0, 0};
                    i32x8_t dot1 = {0, 0, 0, 0, 0, 0, 0, 0};
                    dot0 = wmma_s8(i8x8_t{(int) a0_0, (int) a0_1}, i8x8_t{b0v.x, b0v.y}, dot0);
                    dot1 = wmma_s8(i8x8_t{(int) a1_0, (int) a1_1}, i8x8_t{b1v.x, b1v.y}, dot1);

                    const float d8_0 = u.x.s_xd[buf][it][tk][b0 + 0];
                    const float d8_1 = u.x.s_xd[buf][it][tk][b0 + 1];
                    const int s8_0 = (int) u.x.s_xsum[buf][it][tk][b0 + 0][q4];
                    const int s8_1 = (int) u.x.s_xsum[buf][it][tk][b0 + 1][q4];

#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const uint32_t sc_pack = scm_sh[it][k];
                        const int sc0 = (int) (sc_pack & 0xFFu);
                        const int sc1 = (int) ((sc_pack >> 8) & 0xFFu);
                        const int m0  = (int) ((sc_pack >> 16) & 0xFFu);
                        const int m1  = (int) ((sc_pack >> 24) & 0xFFu);
                        float sumf_d = 0.0f;
                        float sumf_m = 0.0f;
                        sumf_d += d8_0 * (float) (dot0[k] * sc0);
                        sumf_m += d8_0 * (float) (s8_0 * m0);
                        sumf_d += d8_1 * (float) (dot1[k] * sc1);
                        sumf_m += d8_1 * (float) (s8_1 * m1);
                        const float val = dmx[it][k] * sumf_d - dmy[it][k] * sumf_m;
                        sum_w[mt][k] = (it == 0) ? val : __fadd_rn(sum_w[mt][k], val);
                    }
                }
            }

            if (eo == 0) {
#pragma unroll
                for (int mt = 0; mt < MTILE; ++mt)
#pragma unroll
                    for (int k = 0; k < 8; ++k)
                        acc_e[mt][qi][k] = (w == 0) ? sum_w[mt][k] : __fadd_rn(acc_e[mt][qi][k], sum_w[mt][k]);
            } else {
#pragma unroll
                for (int mt = 0; mt < MTILE; ++mt)
#pragma unroll
                    for (int k = 0; k < 8; ++k)
                        acc_o[mt][qi][k] = (w == 0) ? sum_w[mt][k] : __fadd_rn(acc_o[mt][qi][k], sum_w[mt][k]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt) {
        const int tk = mt * 16 + l16;
        if (tk < T) {
#pragma unroll
            for (int qi = 0; qi < 2; ++qi) {
                const int q4 = qp * 2 + qi;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    u.s_red[j][q4][l16][hi * 8 + k] = __fadd_rn(acc_e[mt][qi][k], acc_o[mt][qi][k]);
                }
            }
        }
        __syncthreads();

        const int tk_end = (T - mt * 16 < 16) ? (T - mt * 16) : 16;
        if (tk_end > 0) {
            for (int idx = tid; idx < tk_end * 16; idx += 256) {
                const int t16 = idx >> 4;
                const int rr  = idx & 15;
                if (row0 + rr < n_out) {
                    float s4[4];
#pragma unroll
                    for (int q4 = 0; q4 < 4; ++q4) {
                        const float s8_0 = __fadd_rn(u.s_red[0][q4][t16][rr], u.s_red[2][q4][t16][rr]);
                        const float s8_1 = __fadd_rn(u.s_red[1][q4][t16][rr], u.s_red[3][q4][t16][rr]);
                        s4[q4] = __fadd_rn(s8_0, s8_1);
                    }
                    const float s2_0 = __fadd_rn(s4[0], s4[2]);
                    const float s2_1 = __fadd_rn(s4[1], s4[3]);
                    out[(size_t) (mt * 16 + t16) * (size_t) n_out + row0 + rr] = __fadd_rn(s2_0, s2_1);
                }
            }
        }
        if constexpr (MTILE == 2) {
            if (mt == 0) __syncthreads();
        }
    }
#else
    (void) weights; (void) xq; (void) out; (void) n_out; (void) T;
#endif
}

// ---- Phase 3 v2b: High-Bandwidth LDS-Staged 0-ULP Exact-Tree INT8 WMMA Q8_0 Kernel (n_in=512/2048/4096, MTILE=1/2) ----
// 8 waves (256t) / 16 rows: wave = b8 (0..7). Stages all NITER slots into LDS (1 barrier/w!),
// accumulates exact warp-ascending ((((w0+w1)+w2)+w3)) across NITER in registers with PRIV=0!
template <int N_IN, int MTILE>
__global__ void __launch_bounds__(256, (MTILE == 1 ? 2 : 1)) dense_i8_wmma_q80_exact_r97_kernel(
    const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq,
    float* __restrict__ out, int n_out, int T) {
#if R97_DENSE_HAS_WMMA
    static_assert(N_IN == 512 || N_IN == 2048 || N_IN == 4096, "Q8_0 exact WMMA supports n_in 512, 2048, or 4096");
    static_assert(MTILE == 1 || MTILE == 2, "MTILE must be 1 or 2");
    constexpr int kRows  = MTILE * 16;
    constexpr int NB32   = N_IN >> 5;
    constexpr int NW_ACT = (NB32 >= 32) ? 4 : (NB32 >> 3);  // 2 for 512, 4 for 2048/4096
    constexpr int NITER  = (NB32 >= 32) ? (NB32 >> 5) : 1;  // 1 for 512, 2 for 2048, 4 for 4096
    constexpr size_t RBYTES = (size_t) NB32 * 34u;

    __shared__ union {
        struct {
            __align__(8) int8_t s_xq[NITER][kRows][kActPad];
            float s_xd[NITER][kRows][8];
        } x;
        struct {
            float s_red[8][16][16];
            float s_q4[4][16][16];
        } r;
    } u;

    const int tid  = (int) threadIdx.x;
    const int b8   = tid >> 5;          // 0..7
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int row0 = (int) blockIdx.x * 16;
    const int r_my = row0 + l16;
    const bool r_ok = (r_my < n_out);
    const uint8_t* w_my = r_ok ? (weights + (size_t) r_my * RBYTES) : nullptr;

    if (T < kRows) {
#pragma unroll
        for (int st = 0; st < NITER; ++st) {
            for (int i = tid; i < kRows * 32; i += 256) {
                const int tk = i >> 5;
                if (tk >= T) *reinterpret_cast<uint2*>(&u.x.s_xq[st][tk][(i & 31) * 8]) = make_uint2(0u, 0u);
            }
            for (int i = tid; i < kRows * 8; i += 256) {
                const int tk = i >> 3;
                if (tk >= T) u.x.s_xd[st][tk][i & 7] = 0.0f;
            }
        }
    }

    auto stage_slot = [&](int slot, int kb0) {
        for (int idx = tid; idx < kRows * 8; idx += 256) {
            const int tk = idx >> 3;
            const int b  = idx & 7;
            if (tk < T) {
                const Q81Block& xb = xq[(size_t) tk * NB32 + (size_t) (kb0 + b)];
                u.x.s_xd[slot][tk][b] = __low2float(xb.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                uint2* d2 = reinterpret_cast<uint2*>(&u.x.s_xq[slot][tk][b * 32]);
                d2[0] = make_uint2(s32[0], s32[1]);
                d2[1] = make_uint2(s32[2], s32[3]);
                d2[2] = make_uint2(s32[4], s32[5]);
                d2[3] = make_uint2(s32[6], s32[7]);
            }
        }
    };

    float acc[MTILE][4][8];
#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt)
#pragma unroll
        for (int q4 = 0; q4 < 4; ++q4)
#pragma unroll
            for (int k = 0; k < 8; ++k) acc[mt][q4][k] = 0.0f;

#pragma unroll 1
    for (int w = 0; w < NW_ACT; ++w) {
#pragma unroll
        for (int it = 0; it < NITER; ++it) {
            stage_slot(it, w * 8 + it * 32);
        }
        __syncthreads();

#pragma unroll
        for (int q4 = 0; q4 < 4; ++q4) {
            float sw[MTILE][8];
#pragma unroll 1
            for (int it = 0; it < NITER; ++it) {
                const uint8_t* blk = r_ok ? (w_my + (size_t) (w * 8 + it * 32 + b8) * 34u) : nullptr;
                const float dw_my = r_ok ? ld_fp16_b2(blk) : 0.0f;
                const uint2 av = (r_ok && hi == 0) ? ld64_u(blk + 2 + q4 * 8) : make_uint2(0u, 0u);
                float dw_sh[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) dw_sh[k] = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
#pragma unroll
                for (int mt = 0; mt < MTILE; ++mt) {
                    const int tk = mt * 16 + l16;
                    const int2 bv = (hi == 0) ? *reinterpret_cast<const int2*>(&u.x.s_xq[it][tk][b8 * 32 + q4 * 8]) : make_int2(0, 0);
                    i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                    dot = wmma_s8(i8x8_t{(int) av.x, (int) av.y}, i8x8_t{bv.x, bv.y}, dot);
                    const float dx = u.x.s_xd[it][tk][b8];
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const float val = __fmul_rn(__fmul_rn(dw_sh[k], dx), (float) dot[k]);
                        sw[mt][k] = (it == 0) ? val : __fadd_rn(sw[mt][k], val);
                    }
                }
            }
#pragma unroll
            for (int mt = 0; mt < MTILE; ++mt)
#pragma unroll
                for (int k = 0; k < 8; ++k)
                    acc[mt][q4][k] = (w == 0) ? sw[mt][k] : __fadd_rn(acc[mt][q4][k], sw[mt][k]);
        }
        __syncthreads();
    }

    // Exact XOR-16, 8, 4 (over b8=0..7) then XOR-2, 1 (over q4=0..3)
#pragma unroll
    for (int mt = 0; mt < MTILE; ++mt) {
        const int tk = mt * 16 + l16;
        const int tk_end = (T - mt * 16 < 16) ? (T - mt * 16) : 16;
        if (tk_end > 0) {
#pragma unroll
            for (int q4 = 0; q4 < 4; ++q4) {
                if (tk < T) {
#pragma unroll
                    for (int k = 0; k < 8; ++k) u.r.s_red[b8][l16][hi * 8 + k] = acc[mt][q4][k];
                }
                __syncthreads();
                for (int idx = tid; idx < tk_end * 16; idx += 256) {
                    const int t16 = idx >> 4;
                    const int rr  = idx & 15;
                    const float p0 = __fadd_rn(u.r.s_red[0][t16][rr], u.r.s_red[4][t16][rr]);
                    const float p1 = __fadd_rn(u.r.s_red[1][t16][rr], u.r.s_red[5][t16][rr]);
                    const float p2 = __fadd_rn(u.r.s_red[2][t16][rr], u.r.s_red[6][t16][rr]);
                    const float p3 = __fadd_rn(u.r.s_red[3][t16][rr], u.r.s_red[7][t16][rr]);
                    const float e0 = __fadd_rn(p0, p2);
                    const float e1 = __fadd_rn(p1, p3);
                    u.r.s_q4[q4][t16][rr] = __fadd_rn(e0, e1);
                }
                __syncthreads();
            }
            for (int idx = tid; idx < tk_end * 16; idx += 256) {
                const int t16 = idx >> 4;
                const int rr  = idx & 15;
                if (row0 + rr < n_out) {
                    const float s2_0 = __fadd_rn(u.r.s_q4[0][t16][rr], u.r.s_q4[2][t16][rr]);
                    const float s2_1 = __fadd_rn(u.r.s_q4[1][t16][rr], u.r.s_q4[3][t16][rr]);
                    out[(size_t) (mt * 16 + t16) * (size_t) n_out + row0 + rr] = __fadd_rn(s2_0, s2_1);
                }
            }
            if constexpr (MTILE == 2) {
                if (mt == 0) __syncthreads();
            }
        }
    }
#else
    (void) weights; (void) xq; (void) out; (void) n_out; (void) T;
#endif
}

static bool launch_exact_r97(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                             int n_in, int n_out, int T, cudaStream_t s) {
    if (T < 1 || n_out <= 0) return false;
    const auto* w = reinterpret_cast<const uint8_t*>(weights);
    const auto* xq = reinterpret_cast<const Q81Block*>(x_q8_1);
    const size_t x_col_blk = (size_t) (n_in >> 5);

    if (ggml_type == kTypeIQ4_XS && (n_in == 2048 || n_in == 4096)) {
        static const bool iq4_on = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_IQ4XS_EXACT_WMMA", true);
        if (!iq4_on) return false;
        if (T > 16 && T <= 32) {
            const unsigned grid = (unsigned) ((n_out + 15) / 16);
            if (n_in == 2048)
                dense_i8_wmma_iq4xs_exact_t32_r97_kernel<2048><<<grid, 128u, 0, s>>>(w, xq, y, n_out, T);
            else
                dense_i8_wmma_iq4xs_exact_t32_r97_kernel<4096><<<grid, 128u, 0, s>>>(w, xq, y, n_out, T);
            return cudaGetLastError() == cudaSuccess;
        }
        const bool use_g2 = (n_out >= 4096);
        const unsigned grid = use_g2 ? (unsigned) ((n_out + 31) / 32) : (unsigned) ((n_out + 15) / 16);
        const unsigned tpb  = use_g2 ? 256u : 128u;
        for (int t0 = 0; t0 < T; t0 += 16) {
            const int nt = (T - t0 < 16) ? (T - t0) : 16;
            if (n_in == 2048) {
                if (use_g2)
                    dense_i8_wmma_iq4xs_exact_r97_kernel<2048, 2><<<grid, tpb, 0, s>>>(w, xq + (size_t) t0 * x_col_blk, y + (size_t) t0 * n_out, n_out, nt);
                else
                    dense_i8_wmma_iq4xs_exact_r97_kernel<2048, 1><<<grid, tpb, 0, s>>>(w, xq + (size_t) t0 * x_col_blk, y + (size_t) t0 * n_out, n_out, nt);
            } else {
                if (use_g2)
                    dense_i8_wmma_iq4xs_exact_r97_kernel<4096, 2><<<grid, tpb, 0, s>>>(w, xq + (size_t) t0 * x_col_blk, y + (size_t) t0 * n_out, n_out, nt);
                else
                    dense_i8_wmma_iq4xs_exact_r97_kernel<4096, 1><<<grid, tpb, 0, s>>>(w, xq + (size_t) t0 * x_col_blk, y + (size_t) t0 * n_out, n_out, nt);
            }
        }
        return cudaGetLastError() == cudaSuccess;
    }

    static const bool all_on = strata::core::r9700_q4_env_sub("STRATA_R9700_Q4_DENSE_EXACT_ALL", true);
    static const int min_t_q45 = strata::core::r9700_q4_env_int("STRATA_R9700_Q4_DENSE_EXACT_MIN_T", 9);
    if (!all_on || T < min_t_q45 || T > 32) return false;
    const unsigned grid16 = (unsigned) ((n_out + 15) / 16);

    if ((ggml_type == kTypeQ5_K || ggml_type == kTypeQ4_K) && (n_in == 2048 || n_in == 4096)) {
        if (ggml_type == kTypeQ5_K) {
            if (n_in == 2048) {
                if (T <= 16) dense_i8_wmma_q45k_exact_r97_kernel<2048, true, 1><<<grid16, 256u, 0, s>>>(w, xq, y, n_out, T);
                else         dense_i8_wmma_q45k_exact_r97_kernel<2048, true, 2><<<grid16, 256u, 0, s>>>(w, xq, y, n_out, T);
            } else {
                if (T <= 16) dense_i8_wmma_q45k_exact_r97_kernel<4096, true, 1><<<grid16, 256u, 0, s>>>(w, xq, y, n_out, T);
                else         dense_i8_wmma_q45k_exact_r97_kernel<4096, true, 2><<<grid16, 256u, 0, s>>>(w, xq, y, n_out, T);
            }
        } else {
            if (n_in == 2048) {
                if (T <= 16) dense_i8_wmma_q45k_exact_r97_kernel<2048, false, 1><<<grid16, 256u, 0, s>>>(w, xq, y, n_out, T);
                else         dense_i8_wmma_q45k_exact_r97_kernel<2048, false, 2><<<grid16, 256u, 0, s>>>(w, xq, y, n_out, T);
            } else {
                if (T <= 16) dense_i8_wmma_q45k_exact_r97_kernel<4096, false, 1><<<grid16, 256u, 0, s>>>(w, xq, y, n_out, T);
                else         dense_i8_wmma_q45k_exact_r97_kernel<4096, false, 2><<<grid16, 256u, 0, s>>>(w, xq, y, n_out, T);
            }
        }
        return cudaGetLastError() == cudaSuccess;
    }

    if (ggml_type == kTypeQ8_0 && T > 16 && (n_in == 2048 || n_in == 4096)) {
        if (n_in == 2048)
            dense_i8_wmma_q80_exact_r97_kernel<2048, 2><<<grid16, 256u, 0, s>>>(w, xq, y, n_out, T);
        else
            dense_i8_wmma_q80_exact_r97_kernel<4096, 2><<<grid16, 256u, 0, s>>>(w, xq, y, n_out, T);
        return cudaGetLastError() == cudaSuccess;
    }

    return false;
}

static bool launch_pair_exact_r97(int, const void*, const void*, const void*,
                                  float*, float*, int, int, int, cudaStream_t) {
    return false;
}

#include "dense_wmma_exact_hip.cuh"

static bool launch(int ggml_type, const void* weights, const void* x_q8_1, float* y,
                   int n_in, int n_out, int T, cudaStream_t s) {
    const auto* w = reinterpret_cast<const uint8_t*>(weights);
    const auto* xq = reinterpret_cast<const Q81Block*>(x_q8_1);
    switch (ggml_type) {
        case kTypeQ8_0:   return dispatch_type<kTypeQ8_0>(w, xq, y, n_in, n_out, T, s);
        case kTypeQ4_K:   return dispatch_type<kTypeQ4_K>(w, xq, y, n_in, n_out, T, s);
        case kTypeQ5_K:   return dispatch_type<kTypeQ5_K>(w, xq, y, n_in, n_out, T, s);
        case kTypeQ6_K:   return dispatch_type<kTypeQ6_K>(w, xq, y, n_in, n_out, T, s);
        case kTypeIQ4_XS: return dispatch_type<kTypeIQ4_XS>(w, xq, y, n_in, n_out, T, s);
        default:          return false;
    }
}

}  // namespace r97_dense
#endif  // __HIPCC__
