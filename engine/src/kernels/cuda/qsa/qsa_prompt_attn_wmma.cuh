// qsa: S6 (RDNA4 matrix cores, STRATA_HIP_WMMA) - the WMMA/GFX defines, SmemWT/SmemW, wmma_f16/i8_to_h/pa_lds_barrier and the prompt_attn_wmma_body.

#pragma once

// ---- S6: the int8-KV prompt attention on RDNA4 matrix cores (opt-in: STRATA_HIP_WMMA=1, gfx12 only). The design of
// the v2 kernel above with gfx12's v_wmma_f32_16x16x16_f16 (wave32) in place of m16n8k16: wave w owns dims
// [64w, 64w+64) (int8 scale group w) for q.k and p.v; q and p are split into FP16 hi + lo parts, the int8 codes enter
// exactly as FP16, the scales are applied in FP32 and the four groups' q.k partials are added in a fixed order.
// FP32-level accuracy, deterministic, but not bitwise equal to qsa_decode_attn_batch (another summation order).
// Fragment layout (16x16x16, wave32, checked on gfx1201): A lane l holds A[l % 16][(l / 16) * 8 + i], B lane l holds
// B[(l / 16) * 8 + i][l % 16], C/D lane l holds D[(l / 16) * 8 + i][l % 16], i = 0..7.
// gfx11 (RDNA3 / RDNA3.5: gfx110x, gfx115x) has the same instruction with another layout: A lane l holds all 16 k of
// row l % 16 (lanes 16..31 repeat lanes 0..15), B lane l all 16 k of column l % 16, and C/D lane l holds
// D[2 * i + l / 16][l % 16]. PA_KL is the k values per lane (8 or 16), PA_KOFF(half) the first one, PA_ROW the C row.
#if defined(__gfx1200__) || defined(__gfx1201__)
#define STRATA_PA_WMMA 1
#define STRATA_PA_GFX11 0
#elif defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || defined(__gfx1150__) || \
    defined(__gfx1151__) || defined(__gfx1152__)
#define STRATA_PA_WMMA 1
#define STRATA_PA_GFX11 1
#else
#define STRATA_PA_WMMA 0
#define STRATA_PA_GFX11 0
#endif
#if STRATA_PA_GFX11
constexpr int PA_KL = 16;
#define PA_KOFF(half) 0
#define PA_ROW(i, half) (2 * (i) + (half))
#else
constexpr int PA_KL = 8;
#define PA_KOFF(half) ((half) * 8)
#define PA_ROW(i, half) ((half) * 8 + (i))
#endif
typedef _Float16 wh8 __attribute__((ext_vector_type(PA_KL)));
typedef float wf8 __attribute__((ext_vector_type(8)));
constexpr int WCH = 32;          // cells per chunk (two 16-cell tiles)
constexpr int WVS = 80;          // staged V row stride in bytes (64 codes, 16-byte aligned, banks spread)
// TR (STRATA_PA_TRIM, experiment): rows = G (12) instead of 16 in part and p. The WMMA's rows 12..15 are zero queries whose scores
// nothing reads; the kernel never stores or reads them then, and the 12 real rows see the same values in the same order.
// Less LDS a block = more blocks resident (LDS, not VGPRs, limits the occupancy here: 5 waves a SIMD).
template <int R, int VS = WVS>
struct alignas(16) SmemWT {
    float part[4][R][WCH + 1];   // q.k per dim group
    float p[R][WCH + 1];
    float vs[4][WCH];            // V scale per (group, cell)
    int valid[WCH];              // the cell has a resident pool row
    uint8_t v[4][WCH][VS];       // per wave: the chunk's V codes of its group, one row per cell
    float qmax[4];
    float alpha[16];
    float lsum[16];
    float mrow[16];
};
// R9700 Phase 17 compact LDS (13,040 B <= 13,107 B -> 5 CTAs/CU = +25% occupancy, 0 ULP!):
// p aliases part[0] (guarded by sync before next chunk writes part), v has 64B rows (0-conflict uint4 swizzle).
template <int R>
struct alignas(16) SmemWCompact {
    float part[4][R][WCH];       // 4,096 B (p aliases part[0])
    float vs[4][WCH];            //   512 B
    uint8_t v[4][WCH][64];       // 8,192 B
    uint8_t valid[WCH];          //    32 B
    float qmax[4];               //    16 B
    float alpha[16];             //    64 B
    float lsum[16];              //    64 B
    float mrow[16];              //    64 B
};
template <int TR, int R> struct SmemWSelect { using Type = SmemWT<R, TR == 3 ? 80 : ((TR == 2 || TR == 5) ? 72 : WVS)>; };
template <int R> struct SmemWSelect<4, R> { using Type = SmemWCompact<R>; };
using SmemW = SmemWT<16>;

__device__ __forceinline__ wf8 wmma_f16(wh8 a, wh8 b, wf8 c) {
#if STRATA_PA_WMMA && STRATA_PA_GFX11
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
#elif STRATA_PA_WMMA
    return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32_gfx12(a, b, c);
#else
    __builtin_trap();
    return c;
#endif
}

__device__ __forceinline__ wh8 i8_to_h(const uint32_t* x) {   // PA_KL codes, exact: |code| <= 128
#if !STRATA_PA_GFX11 && defined(__GFX12__)
    typedef _Float16 wh2 __attribute__((ext_vector_type(2)));
    const wh2 off = {(_Float16) -1152.0f, (_Float16) -1152.0f};
    const uint32_t u0 = x[0] ^ 0x80808080u;
    const uint32_t u1 = x[1] ^ 0x80808080u;
    const wh2 h0 = __builtin_bit_cast(wh2, __builtin_amdgcn_perm(0x64646464u, u0, 0x07010700u)) + off;
    const wh2 h1 = __builtin_bit_cast(wh2, __builtin_amdgcn_perm(0x64646464u, u0, 0x07030702u)) + off;
    const wh2 h2 = __builtin_bit_cast(wh2, __builtin_amdgcn_perm(0x64646464u, u1, 0x07010700u)) + off;
    const wh2 h3 = __builtin_bit_cast(wh2, __builtin_amdgcn_perm(0x64646464u, u1, 0x07030702u)) + off;
    return wh8{h0[0], h0[1], h1[0], h1[1], h2[0], h2[1], h3[0], h3[1]};
#else
    wh8 h;
#pragma unroll
    for (int i = 0; i < PA_KL; ++i) h[i] = (_Float16) (int) (int8_t) (x[i / 4] >> (8 * (i % 4)));
    return h;
#endif
}

__device__ __forceinline__ void pa_lds_barrier() {
#if defined(__GFX12__)
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    asm volatile("s_wait_dscnt 0x0" ::: "memory");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
#else
    __syncthreads();
#endif
}

// SPLIT = true (default): q and p carried as FP16 hi + lo pairs (two WMMAs each: FP32-level). S23 (opt-in
// STRATA_PA_FAST=1): SPLIT = false, one FP16 image each - half the matrix work, rounding-level (FP16 attention as the
// usual flash-attention kernels), quality-gated
// GATE = true (STRATA_QSA_FUSE_GATE): the attention output gate of the QSA layer in the epilogue - o16[qi * ld16 + h * HD + d] =
// half(a * (1 / (1 + expf(-qf[qi * n_head * 2 * HD + h * 2 * HD + HD + d])))) with a the value `attn` would have held: the
// expressions of the prefill's gate_attn_kernel, so the FP16 image is the same bits and `attn` is neither written nor read back.
// RPF (STRATA_PA_RPF, experiment): chunk ci + 1's id and page-table reads are issued before chunk ci's compute.  The kernel
// body is shared by prompt_attn_wmma_kernel and the VGPR-capped copies prompt_attn_wmma_nv<N> (STRATA_PA_NV, experiment:
// amdgpu_num_vgpr(N) needs a literal, so one stamped kernel per cap).  They only move loads and registers around: the
// arithmetic, its order and the output bits are the same.
template <bool SPLIT, bool GATE, bool RPF, int TR, bool OUT_BF16 = false>
__device__ __forceinline__ void prompt_attn_wmma_body(const float* __restrict__ q, QsaAttnPools p,
                                                                   const int32_t* __restrict__ ids,
                                                                   const int32_t* __restrict__ steps, int n_kv_heads,
                                                                   int page_size, float scale_log2,
                                                                   float* __restrict__ attn, int cap,
                                                                   const float* __restrict__ qf,
                                                                   uint16_t* __restrict__ o16, int64_t ld16) {
#if STRATA_PA_WMMA
    __shared__ typename SmemWSelect<TR, TR ? G : 16>::Type S;
    const int qi = blockIdx.x, kvh = blockIdx.y;
    const int n_head = n_kv_heads * G;
    q += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    attn += (size_t) qi * n_head * HD + (size_t) kvh * G * HD;
    ids += (size_t) qi * cap;
    const int n = __ldg(steps + (size_t) qi * kStepCount + kStepWidth);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int col = lane & 15, half = lane >> 4;   // fragment column / k half
    const int dim0 = warp * 64;

    float qm = 0.0f;
    for (int i = t; i < G * HD; i += THREADS) qm = fmaxf(qm, fabsf(q[i]));
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) qm = fmaxf(qm, __shfl_xor_sync(0xffffffffu, qm, o));
    if (lane == 0) S.qmax[warp] = qm;
    if (t < 16) { S.mrow[t] = -INFINITY; S.lsum[t] = 0.0f; }
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 14 - qe), qdown = ldexpf(scale_log2, qe - 14);
    // q A fragments of this wave's 64 dims: row = col (heads 12..15 zero), k = dim0 + kk*16 + PA_KOFF(half) + i
    wh8 qh[4], ql[4];
#pragma unroll
    for (int kk = 0; kk < 4; ++kk) {
        float x[PA_KL];
        if (col < G) {
            const float4* src = reinterpret_cast<const float4*>(q + (size_t) col * HD + dim0 + kk * 16 + PA_KOFF(half));
#pragma unroll
            for (int j = 0; j < PA_KL / 4; ++j) {
                const float4 a = src[j];
                x[4 * j] = a.x; x[4 * j + 1] = a.y; x[4 * j + 2] = a.z; x[4 * j + 3] = a.w;
            }
        } else {
#pragma unroll
            for (int i = 0; i < PA_KL; ++i) x[i] = 0.0f;
        }
#pragma unroll
        for (int i = 0; i < PA_KL; ++i) {
            const float v = x[i] * qup;
            const _Float16 hi = (_Float16) v;
            qh[kk][i] = hi;
            ql[kk][i] = (_Float16) (v - (float) hi);
        }
    }

    wf8 acc[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int n_chunks = (n + WCH - 1) / WCH;
    const bool ps_pow2 = (page_size > 0) && ((page_size & (page_size - 1)) == 0);
    const int ps_shift = ps_pow2 ? (__ffs(page_size) - 1) : 0;
    const int ps_mask = page_size - 1;
    // chunk ci's cell for this lane (lane = cell index): its pool row, or -1 (past the selection, or a block the KV
    // streaming left non-resident: masked as in the decode kernel)
    auto row_of = [&](int ci) -> long long {
        const int c0 = ci * WCH;
        long long r = -1;
        if (c0 + lane < n) {
            const int cell = __ldg(ids + c0 + lane);
            const int pg_idx = ps_pow2 ? (cell >> ps_shift) : (cell / page_size);
            const int pg_off = ps_pow2 ? (cell & ps_mask)   : (cell % page_size);
            const long long page = (long long) __ldg(p.page_table + pg_idx);
            if (page >= 0) r = (page * n_kv_heads + kvh) * page_size + pg_off;
        }
        return r;
    };
    // a chunk's global reads: this wave's V slice (64 bytes of each row) and V scale, and the K fragments (8 or 16
    // consecutive codes per lane) and K scales of its two 16-cell tiles
    struct Chunk {
        long long row;
        uint4 v[4];
        float vsc, ksc[2];
        uint32_t kx[2][4][PA_KL / 4];
    };
    auto fetch_v = [&](long long row, Chunk& d) {
        d.row = row;
        d.v[0] = d.v[1] = d.v[2] = d.v[3] = make_uint4(0, 0, 0, 0);
        d.vsc = 0.0f;
        if (row >= 0) {
            const uint4* src = reinterpret_cast<const uint4*>(p.v_q + row * HD + dim0);
            d.v[0] = __ldg(src); d.v[1] = __ldg(src + 1); d.v[2] = __ldg(src + 2); d.v[3] = __ldg(src + 3);
            d.vsc = __half2float(__ushort_as_half(__ldg(p.v_scale + row * (HD / KV_Q8_GROUP) + warp)));
        }
    };
    auto fetch_k = [&](long long row, Chunk& d) {
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const long long rr = __shfl(row, nt * 16 + col);
            d.ksc[nt] = 0.0f;
            if (rr >= 0) d.ksc[nt] = __half2float(__ushort_as_half(__ldg(p.k_scale + rr * (HD / KV_Q8_GROUP) + warp)));
#if !STRATA_PA_GFX11
            if constexpr (TR == 5) {
                // R9700 Phase 20: 2 x uint4 (16B global_load_b128) + 1-cycle __shfl_xor(..., 16) instead of 4 x uint2!
                const uint4* kbase = rr >= 0 ? reinterpret_cast<const uint4*>(p.k_q + rr * HD + dim0 + half * 16) : nullptr;
                const uint4 v0 = kbase ? __ldg(kbase + 0) : make_uint4(0, 0, 0, 0);
                const uint4 v1 = kbase ? __ldg(kbase + 2) : make_uint4(0, 0, 0, 0);
                const uint32_t s0x = __shfl_xor(half == 0 ? v0.z : v0.x, 16);
                const uint32_t s0y = __shfl_xor(half == 0 ? v0.w : v0.y, 16);
                const uint32_t s1x = __shfl_xor(half == 0 ? v1.z : v1.x, 16);
                const uint32_t s1y = __shfl_xor(half == 0 ? v1.w : v1.y, 16);
                d.kx[nt][0][0] = half == 0 ? v0.x : s0x; d.kx[nt][0][1] = half == 0 ? v0.y : s0y;
                d.kx[nt][1][0] = half == 0 ? s0x : v0.z; d.kx[nt][1][1] = half == 0 ? s0y : v0.w;
                d.kx[nt][2][0] = half == 0 ? v1.x : s1x; d.kx[nt][2][1] = half == 0 ? v1.y : s1y;
                d.kx[nt][3][0] = half == 0 ? s1x : v1.z; d.kx[nt][3][1] = half == 0 ? s1y : v1.w;
            } else
#endif
            {
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
#pragma unroll
                    for (int i = 0; i < PA_KL / 4; ++i) d.kx[nt][kk][i] = 0;
                    if (rr >= 0) {
                        const uint32_t* src = reinterpret_cast<const uint32_t*>(p.k_q + rr * HD + dim0 + kk * 16 + PA_KOFF(half));
#if STRATA_PA_GFX11
                        const uint4 v = __ldg(reinterpret_cast<const uint4*>(src));
                        d.kx[nt][kk][0] = v.x; d.kx[nt][kk][1] = v.y; d.kx[nt][kk][2] = v.z; d.kx[nt][kk][3] = v.w;
#else
                        const uint2 v = __ldg(reinterpret_cast<const uint2*>(src));
                        d.kx[nt][kk][0] = v.x; d.kx[nt][kk][1] = v.y;
#endif
                    }
                }
            }
        }
    };
    auto fetch = [&](long long row, Chunk& d) { fetch_v(row, d); fetch_k(row, d); };
    auto chunk = [&](const Chunk& cd) {
        // stage this wave's V slice and scale
        {
            if constexpr (TR == 3) {
#if !STRATA_PA_GFX11 && defined(__GFX12__)
                // 4x4 in-register byte transpose: S.v[warp] reinterpreted as uint32_t[64][10] (stride 10 = 0 bank conflicts on ds_load_b64!)
                const int c4 = lane >> 2, sub = lane & 3;
                const uint32_t s_lo = (uint32_t) sub | ((uint32_t) (4 + sub) << 8);
                uint32_t* vt = reinterpret_cast<uint32_t*>(&S.v[warp][0][0]);
                uint32_t vw[16];
                vw[0] = cd.v[0].x; vw[1] = cd.v[0].y; vw[2] = cd.v[0].z; vw[3] = cd.v[0].w;
                vw[4] = cd.v[1].x; vw[5] = cd.v[1].y; vw[6] = cd.v[1].z; vw[7] = cd.v[1].w;
                vw[8] = cd.v[2].x; vw[9] = cd.v[2].y; vw[10] = cd.v[2].z; vw[11] = cd.v[2].w;
                vw[12] = cd.v[3].x; vw[13] = cd.v[3].y; vw[14] = cd.v[3].z; vw[15] = cd.v[3].w;
#pragma unroll
                for (int dw = 0; dw < 16; ++dw) {
                    const uint32_t w = vw[dw];
                    const uint32_t w0 = __shfl(w, (c4 << 2) | 0);
                    const uint32_t w1 = __shfl(w, (c4 << 2) | 1);
                    const uint32_t w2 = __shfl(w, (c4 << 2) | 2);
                    const uint32_t w3 = __shfl(w, (c4 << 2) | 3);
                    const uint32_t p01 = __builtin_amdgcn_perm(w1, w0, s_lo);
                    const uint32_t p23 = __builtin_amdgcn_perm(w3, w2, s_lo);
                    vt[(4 * dw + sub) * 10 + c4] = __builtin_amdgcn_perm(p23, p01, 0x05040100u);
                }
#else
                uint4* dst = reinterpret_cast<uint4*>(&S.v[warp][lane][0]);
                dst[0] = cd.v[0]; dst[1] = cd.v[1]; dst[2] = cd.v[2]; dst[3] = cd.v[3];
#endif
            } else if constexpr (TR == 2 || TR == 5) {   // 72-byte rows (8-byte aligned): 1,024 bytes less LDS a block
                uint2* dst = reinterpret_cast<uint2*>(&S.v[warp][lane][0]);
                dst[0] = make_uint2(cd.v[0].x, cd.v[0].y); dst[1] = make_uint2(cd.v[0].z, cd.v[0].w);
                dst[2] = make_uint2(cd.v[1].x, cd.v[1].y); dst[3] = make_uint2(cd.v[1].z, cd.v[1].w);
                dst[4] = make_uint2(cd.v[2].x, cd.v[2].y); dst[5] = make_uint2(cd.v[2].z, cd.v[2].w);
                dst[6] = make_uint2(cd.v[3].x, cd.v[3].y); dst[7] = make_uint2(cd.v[3].z, cd.v[3].w);
            } else if constexpr (TR == 4) {
                // 0-bank-conflict uint4 swizzle: 4 chunks of 16 bytes per cell, swizzled by (lane & 3)
                uint4* dst = reinterpret_cast<uint4*>(&S.v[warp][lane][0]);
                const int swz = lane & 3;
                dst[0 ^ swz] = cd.v[0]; dst[1 ^ swz] = cd.v[1]; dst[2 ^ swz] = cd.v[2]; dst[3 ^ swz] = cd.v[3];
            } else {
                uint4* dst = reinterpret_cast<uint4*>(&S.v[warp][lane][0]);
                dst[0] = cd.v[0]; dst[1] = cd.v[1]; dst[2] = cd.v[2]; dst[3] = cd.v[3];
            }
            S.vs[warp][lane] = cd.vsc;
            if (warp == 0) S.valid[lane] = cd.row >= 0;
        }
        // When TR == 4, S.p aliases S.part[0], so wait until all warps finish previous chunk's P*V before writing S.part.
        if constexpr (TR == 4) __syncthreads();
        // q.k over this wave's 64 dims for two 16-cell tiles, times the cell's K scale for this group
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            wf8 s = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const wh8 b = i8_to_h(cd.kx[nt][kk]);
                s = wmma_f16(qh[kk], b, s);
                if constexpr (SPLIT) s = wmma_f16(ql[kk], b, s);
            }
            // the WMMA needs the whole wave: pin s here, so a store guard that only one half of the wave passes
            // (G <= 8: rows 8..15 are all padding) cannot pull the WMMAs into that branch
#pragma unroll
            for (int i = 0; i < 8; ++i) asm volatile("" : "+v"(s[i]));
#pragma unroll
            for (int i = 0; i < 8; ++i) if (!TR || PA_ROW(i, half) < G) S.part[warp][PA_ROW(i, half)][nt * 16 + col] = s[i] * cd.ksc[nt];
        }
        if constexpr (TR == 5) pa_lds_barrier(); else __syncthreads();
        // online softmax over the four groups' sum (fixed order): row t/8, 4 cells per thread
        if (!TR || t < G * 8) {   // (TR: the 4th wave has only the padding rows 12..15 and skips: a whole wave, so the shuffles stay uniform)
            const int r = t >> 3, sub = t & 7;
            float x[4], mx = -INFINITY;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int c = sub * 4 + j;
                // past the selection, or a masked cell (non-resident page, as in the decode kernel): no weight
                x[j] = S.valid[c] ? (((S.part[0][r][c] + S.part[1][r][c]) + S.part[2][r][c]) + S.part[3][r][c]) * qdown
                                  : -INFINITY;
                mx = fmaxf(mx, x[j]);
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float m_old = S.mrow[r];
            const float m_new = fmaxf(m_old, mx);
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float e = x[j] == -INFINITY ? 0.0f : exp2f(x[j] - m_new);
                if constexpr (TR == 4) S.part[0][r][sub * 4 + j] = e;
                else S.p[r][sub * 4 + j] = e;
                sum += e;
            }
#pragma unroll
            for (int o = 1; o < 8; o <<= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            if (sub == 0) {
                const float a = m_old == -INFINITY ? 0.0f : exp2f(m_old - m_new);
                S.alpha[r] = a;
                S.lsum[r] = fmaf(S.lsum[r], a, sum);
                S.mrow[r] = m_new;
            }
        }
        if constexpr (TR == 5) pa_lds_barrier(); else __syncthreads();
        // p.v over this wave's 64 dims: 4 tiles of 16 dims, 2 k-steps of 16 cells
        {
            float vmax = S.vs[warp][lane];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) vmax = fmaxf(vmax, __shfl_xor_sync(0xffffffffu, vmax, o));
            const float vup = vmax > 0.0f ? 16384.0f / vmax : 0.0f, vdown = vmax * (1.0f / 16384.0f);
            wf8 tmp[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) tmp[j] = wf8{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int cb = ks * 16 + PA_KOFF(half);   // this lane's PA_KL cells
                wh8 ah, al;
#pragma unroll
                for (int i = 0; i < PA_KL; ++i) {
                    float pval = 0.0f;
                    if (!TR || col < G) {
                        if constexpr (TR == 4) pval = S.part[0][col][cb + i];
                        else pval = S.p[col][cb + i];
                    }
                    const float pv = pval * (S.vs[warp][cb + i] * vup);
                    const _Float16 hi = (_Float16) pv;
                    ah[i] = hi;
                    al[i] = (_Float16) (pv - (float) hi);
                }
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int d = j * 16 + col;
                    wh8 b;
                    if constexpr (TR == 4) {
#pragma unroll
                        for (int i = 0; i < PA_KL; ++i) {
                            const int cell = cb + i;
                            const int ds = ((j ^ (cell & 3)) << 4) + col;
                            b[i] = (_Float16) (int) (int8_t) S.v[warp][cell][ds];
                        }
                    } else if constexpr (TR == 3) {
#if !STRATA_PA_GFX11 && defined(__GFX12__)
                        const uint32_t* vt = reinterpret_cast<const uint32_t*>(&S.v[warp][0][0]);
                        const uint2 v2 = *reinterpret_cast<const uint2*>(&vt[d * 10 + 2 * (2 * ks + half)]);
                        const uint32_t vx[2] = {v2.x, v2.y};
                        b = i8_to_h(vx);
#else
#pragma unroll
                        for (int i = 0; i < PA_KL; ++i) b[i] = (_Float16) (int) (int8_t) S.v[warp][cb + i][d];
#endif
                    } else {
#pragma unroll
                        for (int i = 0; i < PA_KL; ++i) b[i] = (_Float16) (int) (int8_t) S.v[warp][cb + i][d];
                    }
                    tmp[j] = wmma_f16(ah, b, tmp[j]);
                    if constexpr (SPLIT) tmp[j] = wmma_f16(al, b, tmp[j]);
                }
            }
            float a[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) a[i] = S.alpha[PA_ROW(i, half)];
#pragma unroll
            for (int j = 0; j < 4; ++j)
#pragma unroll
                for (int i = 0; i < 8; ++i) acc[j][i] = fmaf(acc[j][i], a[i], tmp[j][i] * vdown);
        }
        // no barrier here: `v`/`vs` are this wave's own, and `p`/`alpha`/`valid` are rewritten only after the next
        // chunk's first barrier (which every wave reaches after its p.v)
    };
    // all of a chunk's reads are issued before its compute (they were interleaved with the q.k WMMAs and the V
    // staging): 32K context, 2,048 queries, gfx1151, STRATA_PA_FAST=1: 12.49 -> 11.27 ms; the same bits
    if constexpr (RPF) {
        long long nrow = n_chunks > 0 ? row_of(0) : -1;
        for (int ci = 0; ci < n_chunks; ++ci) {
            Chunk d;
            fetch(nrow, d);
            if (ci + 1 < n_chunks) nrow = row_of(ci + 1);
            chunk(d);
        }
    } else {
        for (int ci = 0; ci < n_chunks; ++ci) {
            Chunk d;
            fetch(row_of(ci), d);
            chunk(d);
        }
    }
    float inv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float l = S.lsum[PA_ROW(i, half)];
        inv[i] = l > 0.0f ? 1.0f / l : 0.0f;
    }
#pragma unroll
    for (int j = 0; j < 4; ++j)
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = PA_ROW(i, half);
            if (row < G) {
                if constexpr (GATE) {
                    const int h = kvh * G + row, d = dim0 + j * 16 + col;
                    const float a = acc[j][i] * inv[i];
                    const float qg = qf[(size_t) qi * n_head * 2 * HD + (size_t) h * 2 * HD + HD + d];
                    const float gv = a * (1.0f / (1.0f + expf(-qg)));
                    if constexpr (OUT_BF16) {
                        const uint32_t bits = __float_as_uint(gv);
                        o16[(size_t) qi * ld16 + (size_t) h * HD + d] = (uint16_t) ((bits + 0x7fffu + ((bits >> 16) & 1u)) >> 16);
                    } else {
                        o16[(size_t) qi * ld16 + (size_t) h * HD + d] = __half_as_ushort(__float2half_rn(gv));
                    }
                } else {
                    attn[(size_t) row * HD + dim0 + j * 16 + col] = acc[j][i] * inv[i];
                }
            }
        }
#else
    __builtin_trap();
#endif
}

