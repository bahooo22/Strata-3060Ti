// dense_tc: dense_i8_tc_r97_splitk_infra.cuh - split-k constants, scratch slots and the reduce kernel

#pragma once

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
