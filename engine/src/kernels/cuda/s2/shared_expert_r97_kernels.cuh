// s2: part of the shared_expert monolith: the R9700 WMMA shared-expert kernels (gu, down, down+SwiGLU, t32 variants) with launch() (monolith lines 709-1224)
// shared_expert_r97_kernels.cuh - part of the shared_expert monolith: the R9700 WMMA shared-expert kernels (gu, down, down+SwiGLU, t32 variants) with launch() (monolith lines 709-1224)

#pragma once

struct ShQ81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(ShQ81Block) == 36);

__device__ __forceinline__ uint2 sh_ld64_u(const uint8_t* p) {
    uint2 v;
    __builtin_memcpy(&v, p, 8);
    return v;
}
__device__ __forceinline__ float ld_fp16_b2(const uint8_t* p) {
    uint16_t h = *reinterpret_cast<const uint16_t*>(p);
    return __half2float(__ushort_as_half(h));
}

// 64 CTAs = dim3(512/16, 2) x 256 threads (8 waves = 512 waves = 8 waves/CU!).
// All 8 waves share ONE 4.7 KB s_xq[16][264] and split the 8 Q8_0 blocks (b = wave) -> 8x L0 cache-line sharing!
__global__ void __launch_bounds__(256) shared_gu_wmma_r97_kernel(
    const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_up,
    const ShQ81Block* __restrict__ xq, float* __restrict__ out_gate, float* __restrict__ out_up, int n_tok) {
#if R97_SH_HAS_WMMA
    constexpr int kPad = 264;
    __shared__ union {
        struct {
            __align__(8) int8_t s_xq[16][kPad];        // 4,224 B
            float s_xd[16][8];                         //   512 B
        } x;
        float s_red[8][16][16];                        // 8,192 B -> 8.2 KB total LDS!
    } u_sh;

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;   // 0..7: b = wave!
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const bool is_up = (blockIdx.y != 0);
    const int row0 = (int) blockIdx.x * 16;
    const int r_my = row0 + l16;
    const uint8_t* w_my = (is_up ? w_up : w_gate) + (size_t) r_my * 64u * 34u;
    float* dst = is_up ? out_up : out_gate;

    if (tid < 128) {
        const int tk = tid >> 3;
        const int b  = tid & 7;
        if (tk >= n_tok) {
            u_sh.x.s_xd[tk][b] = 0.0f;
            uint2* d2 = reinterpret_cast<uint2*>(&u_sh.x.s_xq[tk][b * 32]);
            d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
            d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
        }
    }

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int ch = 0; ch < 8; ++ch) {
        const int kb0 = ch * 8;
        if (tid < n_tok * 8) {
            const int tk = tid >> 3;
            const int b  = tid & 7;
            const ShQ81Block& xb = xq[(size_t) tk * 64u + (kb0 + b)];
            u_sh.x.s_xd[tk][b] = __low2float(xb.ds);
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
            uint2* d2 = reinterpret_cast<uint2*>(&u_sh.x.s_xq[tk][b * 32]);
            d2[0] = make_uint2(s32[0], s32[1]); d2[1] = make_uint2(s32[2], s32[3]);
            d2[2] = make_uint2(s32[4], s32[5]); d2[3] = make_uint2(s32[6], s32[7]);
        }
        __syncthreads();
        const uint8_t* blk = w_my + (size_t) (kb0 + wave) * 34u;
        const float dw_my = ld_fp16_b2(blk);
        const uint2 a0 = sh_ld64_u(blk + 2 + hi * 8);
        const uint2 a1 = sh_ld64_u(blk + 18 + hi * 8);
        const int2 bv0 = *reinterpret_cast<const int2*>(&u_sh.x.s_xq[l16][wave * 32 + hi * 8]);
        const int2 bv1 = *reinterpret_cast<const int2*>(&u_sh.x.s_xq[l16][wave * 32 + 16 + hi * 8]);
        i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
        dot = wmma_s8(i8x8_t{(int) a0.x, (int) a0.y}, i8x8_t{bv0.x, bv0.y}, dot);
        dot = wmma_s8(i8x8_t{(int) a1.x, (int) a1.y}, i8x8_t{bv1.x, bv1.y}, dot);
        const float dx = u_sh.x.s_xd[l16][wave];
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float dw = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
            acc[k] = fmaf(dw * dx, (float) dot[k], acc[k]);
        }
        __syncthreads();
    }
    if (l16 < n_tok) {
#pragma unroll
        for (int k = 0; k < 8; ++k) u_sh.s_red[wave][l16][hi * 8 + k] = acc[k];
    }
    __syncthreads();
    if (tid < n_tok * 16) {
        const int tk = tid >> 4;
        const int rr = tid & 15;
        dst[(size_t) tk * 512u + row0 + rr] =
            ((u_sh.s_red[0][tk][rr] + u_sh.s_red[1][tk][rr]) + (u_sh.s_red[2][tk][rr] + u_sh.s_red[3][tk][rr])) +
            ((u_sh.s_red[4][tk][rr] + u_sh.s_red[5][tk][rr]) + (u_sh.s_red[6][tk][rr] + u_sh.s_red[7][tk][rr]));
    }
#else
    (void) w_gate; (void) w_up; (void) xq; (void) out_gate; (void) out_up; (void) n_tok;
#endif
}

// 128 CTAs = 2048/16 (2 CTAs/CU!) x 128 threads (4 waves = 512 waves = 8 waves/CU!).
// All 4 waves share ONE 4.7 KB s_xq[16][264] and split b=2*wave, 2*wave+1 -> 4x L0 cache-line sharing!
__global__ void __launch_bounds__(128) shared_down_wmma_r97_kernel(
    const uint8_t* __restrict__ w_down, const ShQ81Block* __restrict__ hq,
    float* __restrict__ out, int n_tok) {
#if R97_SH_HAS_WMMA
    constexpr int kPad = 264;
    __shared__ union {
        struct {
            __align__(8) int8_t s_xq[16][kPad];        // 4,224 B
            float s_xd[16][8];                         //   512 B
        } x;
        float s_red[4][16][16];                        // 4,096 B -> 4.7 KB total LDS!
    } u_dn;

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int row0 = (int) blockIdx.x * 16;
    const uint8_t* w_my = w_down + (size_t) (row0 + l16) * 16u * 34u;

    const int tk = tid >> 3;
    const int b_ld = tid & 7;
    if (tk >= n_tok) {
        u_dn.x.s_xd[tk][b_ld] = 0.0f;
        uint2* d2 = reinterpret_cast<uint2*>(&u_dn.x.s_xq[tk][b_ld * 32]);
        d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
        d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
    }

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int ch = 0; ch < 2; ++ch) {
        const int kb0 = ch * 8;
        if (tk < n_tok) {
            const ShQ81Block& xb = hq[(size_t) tk * 16u + (kb0 + b_ld)];
            u_dn.x.s_xd[tk][b_ld] = __low2float(xb.ds);
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
            uint2* d2 = reinterpret_cast<uint2*>(&u_dn.x.s_xq[tk][b_ld * 32]);
            d2[0] = make_uint2(s32[0], s32[1]); d2[1] = make_uint2(s32[2], s32[3]);
            d2[2] = make_uint2(s32[4], s32[5]); d2[3] = make_uint2(s32[6], s32[7]);
        }
        __syncthreads();
#pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            const int b = wave * 2 + bi;
            const uint8_t* blk = w_my + (size_t) (kb0 + b) * 34u;
            const float dw_my = ld_fp16_b2(blk);
            const uint2 a0 = sh_ld64_u(blk + 2 + hi * 8);
            const uint2 a1 = sh_ld64_u(blk + 18 + hi * 8);
            const int2 bv0 = *reinterpret_cast<const int2*>(&u_dn.x.s_xq[l16][b * 32 + hi * 8]);
            const int2 bv1 = *reinterpret_cast<const int2*>(&u_dn.x.s_xq[l16][b * 32 + 16 + hi * 8]);
            i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
            dot = wmma_s8(i8x8_t{(int) a0.x, (int) a0.y}, i8x8_t{bv0.x, bv0.y}, dot);
            dot = wmma_s8(i8x8_t{(int) a1.x, (int) a1.y}, i8x8_t{bv1.x, bv1.y}, dot);
            const float dx = u_dn.x.s_xd[l16][b];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float dw = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
                acc[k] = fmaf(dw * dx, (float) dot[k], acc[k]);
            }
        }
        __syncthreads();
    }
    if (l16 < n_tok) {
#pragma unroll
        for (int k = 0; k < 8; ++k) u_dn.s_red[wave][l16][hi * 8 + k] = acc[k];
    }
    __syncthreads();
    for (int idx = tid; idx < n_tok * 16; idx += 128) {
        const int tk_o = idx >> 4;
        const int rr = idx & 15;
        out[(size_t) tk_o * 2048u + row0 + rr] =
            (u_dn.s_red[0][tk_o][rr] + u_dn.s_red[1][tk_o][rr]) +
            (u_dn.s_red[2][tk_o][rr] + u_dn.s_red[3][tk_o][rr]);
    }
#else
    (void) w_down; (void) hq; (void) out; (void) n_tok;
#endif
}

__global__ void __launch_bounds__(128, 4) shared_down_swiglu_wmma_r97_kernel(
    const uint8_t* __restrict__ w_down, const float* __restrict__ gate, const float* __restrict__ up,
    float* __restrict__ out, int n_tok) {
#if R97_SH_HAS_WMMA
    constexpr int kPad = 264;
    __shared__ union {
        struct {
            __align__(8) int8_t s_xq[16][kPad];        // 4,224 B
            float s_xd[16][8];                         //   512 B
        } x;
        float s_red[4][16][16];                        // 4,096 B -> 4.7 KB total LDS!
    } u_dn;

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int row0 = (int) blockIdx.x * 16;
    const uint8_t* w_my = w_down + (size_t) (row0 + l16) * 16u * 34u;

    {
        const int tk0 = tid >> 3;
        const int b0  = tid & 7;
        if (tk0 >= n_tok) {
            u_dn.x.s_xd[tk0][b0] = 0.0f;
            uint2* d2 = reinterpret_cast<uint2*>(&u_dn.x.s_xq[tk0][b0 * 32]);
            d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
            d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
        }
    }

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
    for (int ch = 0; ch < 2; ++ch) {
        const int kb0 = ch * 8;
        const int total_blks = n_tok * 8;
        for (int idx = wave; idx < total_blks; idx += 4) {
            const int tk = idx >> 3;
            const int b  = idx & 7;
            const size_t off = (size_t) tk * 512u + (size_t) (kb0 + b) * 32u + (size_t) lane;
            const float gi = gate[off];
            const float ui = up[off];
            const float xi = __fmul_rn(__fdividef(gi, __fadd_rn(1.0f, __expf(-gi))), ui);
            float amax = fabsf(xi);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float d = q8_1_finite(amax / 127.0f);
            const int8_t q = q8_1_quant(xi, d, amax);
            u_dn.x.s_xq[tk][b * 32 + lane] = q;
            if (lane == 0) u_dn.x.s_xd[tk][b] = __half2float(__float2half(d));
        }
        __syncthreads();
#pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            const int b = wave * 2 + bi;
            const uint8_t* blk = w_my + (size_t) (kb0 + b) * 34u;
            const float dw_my = ld_fp16_b2(blk);
            const uint2 a0 = sh_ld64_u(blk + 2 + hi * 8);
            const uint2 a1 = sh_ld64_u(blk + 18 + hi * 8);
            const int2 bv0 = *reinterpret_cast<const int2*>(&u_dn.x.s_xq[l16][b * 32 + hi * 8]);
            const int2 bv1 = *reinterpret_cast<const int2*>(&u_dn.x.s_xq[l16][b * 32 + 16 + hi * 8]);
            i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
            dot = wmma_s8(i8x8_t{(int) a0.x, (int) a0.y}, i8x8_t{bv0.x, bv0.y}, dot);
            dot = wmma_s8(i8x8_t{(int) a1.x, (int) a1.y}, i8x8_t{bv1.x, bv1.y}, dot);
            const float dx = u_dn.x.s_xd[l16][b];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float dw = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
                acc[k] = fmaf(dw * dx, (float) dot[k], acc[k]);
            }
        }
        __syncthreads();
    }
    if (l16 < n_tok) {
#pragma unroll
        for (int k = 0; k < 8; ++k) u_dn.s_red[wave][l16][hi * 8 + k] = acc[k];
    }
    __syncthreads();
    for (int idx = tid; idx < n_tok * 16; idx += 128) {
        const int tk_o = idx >> 4;
        const int rr = idx & 15;
        out[(size_t) tk_o * 2048u + row0 + rr] =
            (u_dn.s_red[0][tk_o][rr] + u_dn.s_red[1][tk_o][rr]) +
            (u_dn.s_red[2][tk_o][rr] + u_dn.s_red[3][tk_o][rr]);
    }
#else
    (void) w_down; (void) gate; (void) up; (void) out; (void) n_tok;
#endif
}


__global__ void __launch_bounds__(256) shared_gu_wmma_t32_r97_kernel(
    const uint8_t* __restrict__ w_gate, const uint8_t* __restrict__ w_up,
    const ShQ81Block* __restrict__ xq, float* __restrict__ out_gate, float* __restrict__ out_up, int n_tok) {
#if R97_SH_HAS_WMMA
    constexpr int kPad = 264;
    __shared__ union {
        struct {
            __align__(8) int8_t s_xq[32][kPad];        // 8,448 B
            float s_xd[32][8];                         // 1,024 B
        } x;
        float s_red[8][32][16];                        // 16,384 B -> 16 KB LDS (4 CTAs/CU!)
    } u_sh;

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const bool is_up = (blockIdx.y != 0);
    const int row0 = (int) blockIdx.x * 16;
    const int r_my = row0 + l16;
    const uint8_t* w_my = (is_up ? w_up : w_gate) + (size_t) r_my * 64u * 34u;
    float* dst = is_up ? out_up : out_gate;

    {
        const int tk = tid >> 3;
        const int b  = tid & 7;
        if (tk >= n_tok) {
            u_sh.x.s_xd[tk][b] = 0.0f;
            uint2* d2 = reinterpret_cast<uint2*>(&u_sh.x.s_xq[tk][b * 32]);
            d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
            d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
        }
    }

    float acc[2][8] = {{0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}};
    for (int ch = 0; ch < 8; ++ch) {
        const int kb0 = ch * 8;
        if (tid < n_tok * 8) {
            const int tk = tid >> 3;
            const int b  = tid & 7;
            const ShQ81Block& xb = xq[(size_t) tk * 64u + (kb0 + b)];
            u_sh.x.s_xd[tk][b] = __low2float(xb.ds);
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
            uint2* d2 = reinterpret_cast<uint2*>(&u_sh.x.s_xq[tk][b * 32]);
            d2[0] = make_uint2(s32[0], s32[1]); d2[1] = make_uint2(s32[2], s32[3]);
            d2[2] = make_uint2(s32[4], s32[5]); d2[3] = make_uint2(s32[6], s32[7]);
        }
        __syncthreads();
        const uint8_t* blk = w_my + (size_t) (kb0 + wave) * 34u;
        const float dw_my = ld_fp16_b2(blk);
        const uint2 a0 = sh_ld64_u(blk + 2 + hi * 8);
        const uint2 a1 = sh_ld64_u(blk + 18 + hi * 8);
        float dw_v[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) dw_v[k] = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            const int tk = mt * 16 + l16;
            const int2 bv0 = *reinterpret_cast<const int2*>(&u_sh.x.s_xq[tk][wave * 32 + hi * 8]);
            const int2 bv1 = *reinterpret_cast<const int2*>(&u_sh.x.s_xq[tk][wave * 32 + 16 + hi * 8]);
            i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
            dot = wmma_s8(i8x8_t{(int) a0.x, (int) a0.y}, i8x8_t{bv0.x, bv0.y}, dot);
            dot = wmma_s8(i8x8_t{(int) a1.x, (int) a1.y}, i8x8_t{bv1.x, bv1.y}, dot);
            const float dx = u_sh.x.s_xd[tk][wave];
#pragma unroll
            for (int k = 0; k < 8; ++k) acc[mt][k] = fmaf(dw_v[k] * dx, (float) dot[k], acc[mt][k]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int tk = mt * 16 + l16;
        if (tk < n_tok) {
#pragma unroll
            for (int k = 0; k < 8; ++k) u_sh.s_red[wave][tk][hi * 8 + k] = acc[mt][k];
        }
    }
    __syncthreads();
    for (int idx = tid; idx < n_tok * 16; idx += 256) {
        const int tk = idx >> 4;
        const int rr = idx & 15;
        dst[(size_t) tk * 512u + row0 + rr] =
            ((u_sh.s_red[0][tk][rr] + u_sh.s_red[1][tk][rr]) + (u_sh.s_red[2][tk][rr] + u_sh.s_red[3][tk][rr])) +
            ((u_sh.s_red[4][tk][rr] + u_sh.s_red[5][tk][rr]) + (u_sh.s_red[6][tk][rr] + u_sh.s_red[7][tk][rr]));
    }
#else
    (void) w_gate; (void) w_up; (void) xq; (void) out_gate; (void) out_up; (void) n_tok;
#endif
}

__global__ void __launch_bounds__(128) shared_down_wmma_t32_r97_kernel(
    const uint8_t* __restrict__ w_down, const ShQ81Block* __restrict__ hq,
    float* __restrict__ out, int n_tok) {
#if R97_SH_HAS_WMMA
    constexpr int kPad = 264;
    __shared__ union {
        struct {
            __align__(8) int8_t s_xq[32][kPad];        // 8,448 B
            float s_xd[32][8];                         // 1,024 B
        } x;
        float s_red[4][32][16];                        // 8,192 B -> 9.5 KB LDS!
    } u_dn;

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int row0 = (int) blockIdx.x * 16;
    const uint8_t* w_my = w_down + (size_t) (row0 + l16) * 16u * 34u;

    for (int idx = tid; idx < 32 * 8; idx += 128) {
        const int tk = idx >> 3;
        const int b  = idx & 7;
        if (tk >= n_tok) {
            u_dn.x.s_xd[tk][b] = 0.0f;
            uint2* d2 = reinterpret_cast<uint2*>(&u_dn.x.s_xq[tk][b * 32]);
            d2[0] = make_uint2(0u, 0u); d2[1] = make_uint2(0u, 0u);
            d2[2] = make_uint2(0u, 0u); d2[3] = make_uint2(0u, 0u);
        }
    }

    float acc[2][8] = {{0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f},{0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f}};
    for (int ch = 0; ch < 2; ++ch) {
        const int kb0 = ch * 8;
        for (int idx = tid; idx < n_tok * 8; idx += 128) {
            const int tk = idx >> 3;
            const int b  = idx & 7;
            const ShQ81Block& xb = hq[(size_t) tk * 16u + (kb0 + b)];
            u_dn.x.s_xd[tk][b] = __low2float(xb.ds);
            const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
            uint2* d2 = reinterpret_cast<uint2*>(&u_dn.x.s_xq[tk][b * 32]);
            d2[0] = make_uint2(s32[0], s32[1]); d2[1] = make_uint2(s32[2], s32[3]);
            d2[2] = make_uint2(s32[4], s32[5]); d2[3] = make_uint2(s32[6], s32[7]);
        }
        __syncthreads();
#pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
            const int b = wave * 2 + bi;
            const uint8_t* blk = w_my + (size_t) (kb0 + b) * 34u;
            const float dw_my = ld_fp16_b2(blk);
            const uint2 a0 = sh_ld64_u(blk + 2 + hi * 8);
            const uint2 a1 = sh_ld64_u(blk + 18 + hi * 8);
            float dw_v[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) dw_v[k] = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const int tk = mt * 16 + l16;
                const int2 bv0 = *reinterpret_cast<const int2*>(&u_dn.x.s_xq[tk][b * 32 + hi * 8]);
                const int2 bv1 = *reinterpret_cast<const int2*>(&u_dn.x.s_xq[tk][b * 32 + 16 + hi * 8]);
                i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = wmma_s8(i8x8_t{(int) a0.x, (int) a0.y}, i8x8_t{bv0.x, bv0.y}, dot);
                dot = wmma_s8(i8x8_t{(int) a1.x, (int) a1.y}, i8x8_t{bv1.x, bv1.y}, dot);
                const float dx = u_dn.x.s_xd[tk][b];
#pragma unroll
                for (int k = 0; k < 8; ++k) acc[mt][k] = fmaf(dw_v[k] * dx, (float) dot[k], acc[mt][k]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
        const int tk = mt * 16 + l16;
        if (tk < n_tok) {
#pragma unroll
            for (int k = 0; k < 8; ++k) u_dn.s_red[wave][tk][hi * 8 + k] = acc[mt][k];
        }
    }
    __syncthreads();
    for (int idx = tid; idx < n_tok * 16; idx += 128) {
        const int tk_o = idx >> 4;
        const int rr = idx & 15;
        out[(size_t) tk_o * 2048u + row0 + rr] =
            (u_dn.s_red[0][tk_o][rr] + u_dn.s_red[1][tk_o][rr]) +
            (u_dn.s_red[2][tk_o][rr] + u_dn.s_red[3][tk_o][rr]);
    }
#else
    (void) w_down; (void) hq; (void) out; (void) n_tok;
#endif
}

static bool launch(int n_tok, const NativeSharedWeights& nw, const void* x_q8_1,
                   float* gate, float* up, float* out, int64_t n_embd, int64_t n_ff, cudaStream_t cs) {
    if (!strata::core::r9700_q4_sh_wmma()) return false;
    if (n_tok < strata::core::r9700_q4_dense_wmma_min_t() || n_tok > 64 || n_embd != 2048 || n_ff != 512) return false;
    if (nw.gate_type != 8 || nw.up_type != 8 || nw.down_type != 8) return false;
#ifdef STRATA_Q4_LITE
    if (native_q8_0_is_inplace(nw.gate_data) || native_q8_0_is_inplace(nw.up_data) ||
        native_q8_0_is_inplace(nw.down_data)) return false;
#endif
    const auto* xq_all = static_cast<const ShQ81Block*>(x_q8_1);
    if (n_tok > 16 && n_tok <= 64) {
        for (int t0 = 0; t0 < n_tok; t0 += 32) {
            const int nt = (n_tok - t0 > 32) ? 32 : (n_tok - t0);
            const ShQ81Block* xq_sub = xq_all + (size_t) t0 * (2048u / 32u);
            float* g_sub = gate + (size_t) t0 * 512u;
            float* u_sub = up + (size_t) t0 * 512u;
            float* o_sub = out + (size_t) t0 * 2048u;
            if (nt > 16) {
                shared_gu_wmma_t32_r97_kernel<<<dim3(32u, 2u), 256u, 0, cs>>>(
                    static_cast<const uint8_t*>(nw.gate_data), static_cast<const uint8_t*>(nw.up_data),
                    xq_sub, g_sub, u_sub, nt);
                native_swiglu_quantize_q8_1(g_sub, u_sub, nw.q8_1, 512, nt, cs);
                shared_down_wmma_t32_r97_kernel<<<128u, 128u, 0, cs>>>(
                    static_cast<const uint8_t*>(nw.down_data), static_cast<const ShQ81Block*>(nw.q8_1), o_sub, nt);
            } else {
                shared_gu_wmma_r97_kernel<<<dim3(32u, 2u), 256u, 0, cs>>>(
                    static_cast<const uint8_t*>(nw.gate_data), static_cast<const uint8_t*>(nw.up_data),
                    xq_sub, g_sub, u_sub, nt);
                if (strata::core::r9700_q4_sh_fuse_swiglu()) {
                    shared_down_swiglu_wmma_r97_kernel<<<128u, 128u, 0, cs>>>(
                        static_cast<const uint8_t*>(nw.down_data), g_sub, u_sub, o_sub, nt);
                } else {
                    native_swiglu_quantize_q8_1(g_sub, u_sub, nw.q8_1, 512, nt, cs);
                    shared_down_wmma_r97_kernel<<<128u, 128u, 0, cs>>>(
                        static_cast<const uint8_t*>(nw.down_data), static_cast<const ShQ81Block*>(nw.q8_1), o_sub, nt);
                }
            }
        }
        return cudaGetLastError() == cudaSuccess;
    }
    for (int t0 = 0; t0 < n_tok; t0 += 16) {
        const int nt = (n_tok - t0 > 16) ? 16 : (n_tok - t0);
        const ShQ81Block* xq_sub = xq_all + (size_t) t0 * (2048u / 32u);
        float* g_sub = gate + (size_t) t0 * 512u;
        float* u_sub = up + (size_t) t0 * 512u;
        float* o_sub = out + (size_t) t0 * 2048u;
        shared_gu_wmma_r97_kernel<<<dim3(32u, 2u), 256u, 0, cs>>>(
            static_cast<const uint8_t*>(nw.gate_data), static_cast<const uint8_t*>(nw.up_data),
            xq_sub, g_sub, u_sub, nt);
        if (strata::core::r9700_q4_sh_fuse_swiglu()) {
            shared_down_swiglu_wmma_r97_kernel<<<128u, 128u, 0, cs>>>(
                static_cast<const uint8_t*>(nw.down_data), g_sub, u_sub, o_sub, nt);
        } else {
            native_swiglu_quantize_q8_1(g_sub, u_sub, nw.q8_1, 512, nt, cs);
            shared_down_wmma_r97_kernel<<<128u, 128u, 0, cs>>>(
                static_cast<const uint8_t*>(nw.down_data), static_cast<const ShQ81Block*>(nw.q8_1), o_sub, nt);
        }
    }
    return cudaGetLastError() == cudaSuccess;
}


