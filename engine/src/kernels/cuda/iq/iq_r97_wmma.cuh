// iq: gfx1200/gfx1201 Wave32 INT8 WMMA grouped IQ3_S MoE kernels

#pragma once

#if defined(__HIPCC__) && !defined(STRATA_HIP_GFX906)
// ============================================================================
// gfx1201 Wave32 16x16x16 INT8 WMMA Grouped IQ3_S MoE (up to 16 tokens/expert in ONE weight pass!)
// Eliminates LDS_NT=4 2x-4x repeated weight reads on hot experts and replaces scalar dp4a with WMMA.
// ============================================================================
#if defined(__HIP_DEVICE_COMPILE__) && (defined(__gfx1200__) || defined(__gfx1201__))
#define R97_MOE_HAS_WMMA 1
using r97_moe_i8x8_t  = int __attribute__((ext_vector_type(2)));
using r97_moe_i32x8_t = int __attribute__((ext_vector_type(8)));
__device__ __forceinline__ r97_moe_i32x8_t r97_moe_wmma_s8(r97_moe_i8x8_t a, r97_moe_i8x8_t b, r97_moe_i32x8_t c) {
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
}
#else
#define R97_MOE_HAS_WMMA 0
#endif

constexpr int kR97MoeActPad = 264;

template<int MIN_CNT = 1, int MAX_CNT = 99999>
__global__ void __launch_bounds__(128) native_gu_wmma_iq3s_r97_kernel(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups,
    const int32_t* __restrict__ ent_tok,
    const block_q8_1* __restrict__ xq,
    NativeExpertLayout L,
    block_q8_1* __restrict__ hq) {
#if R97_MOE_HAS_WMMA
    const int g = (int) blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const int cnt = e1 - e0;
    if (cnt < MIN_CNT || cnt > MAX_CNT) return;

    __shared__ uint32_t sgrid[1024];                   // 4,096 B: iq3s_grid[512] + nib_mask lo/hi[512]
    __shared__ __align__(8) int8_t s_xq[16][kR97MoeActPad]; // 4,224 B
    __shared__ float s_xd[16][8];                      //   512 B
    __shared__ float s_gu[16][64];                     // 4,096 B -> 12.9 KB total LDS (5 CTAs/CU!)

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    for (int i = tid; i < 512; i += 128) sgrid[i] = iq3s_grid[i];
    for (int i = tid; i < 256; i += 128) {
        sgrid[512 + i] = (uint32_t) nib_mask((uint32_t) i);
        sgrid[768 + i] = (uint32_t) nib_mask((uint32_t) i >> 4);
    }

    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int nb256 = (int) (L.n_embd >> 8);
    const int xb    = (int) (L.n_embd >> 5);
    const int hb    = (int) (L.n_ff >> 5);
    const int r0    = (int) blockIdx.x * 32;

    // Waves 0,1 = gate rows r0 + 0..31; Waves 2,3 = up rows r0 + 0..31
    const bool is_up = (wave >= 2);
    const int row_local = (wave & 1) * 16 + l16;
    const uint8_t* w_my = blob + (is_up ? L.up_off : (size_t) 0) + (size_t) (r0 + row_local) * L.gu_row;

    for (int c0 = e0; c0 < e1; c0 += 16) {
        const int cn = min(16, e1 - c0);
        // Zero inactive token rows once per 16-entry slice
        for (int i = tid; i < 16 * 32; i += 128) {
            const int tk = i >> 5;
            if (tk >= cn) *reinterpret_cast<uint2*>(&s_xq[tk][(i & 31) * 8]) = make_uint2(0u, 0u);
        }
        for (int i = tid; i < 16 * 8; i += 128) {
            const int tk = i >> 3;
            if (tk >= cn) s_xd[tk][i & 7] = 0.0f;
        }
        __syncthreads();

        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        for (int ch = 0; ch < nb256; ++ch) {
            const int kb0 = ch << 3;
            for (int idx = tid; idx < cn * 8; idx += 128) {
                const int tk = idx >> 3;
                const int b  = idx & 7;
                const block_q8_1& xb_blk = xq[(size_t) ent_tok[c0 + tk] * xb + (size_t) (kb0 + b)];
                s_xd[tk][b] = __low2float(xb_blk.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb_blk.qs);
                uint2* d2 = reinterpret_cast<uint2*>(&s_xq[tk][b * 32]);
                d2[0] = make_uint2(s32[0], s32[1]);
                d2[1] = make_uint2(s32[2], s32[3]);
                d2[2] = make_uint2(s32[4], s32[5]);
                d2[3] = make_uint2(s32[6], s32[7]);
            }
            __syncthreads();

            const block_iq3_s* bq = reinterpret_cast<const block_iq3_s*>(w_my + (size_t) ch * 110u);
            const float d_all = __half2float(bq->d);
            const uint8_t* qs_base = bq->qs;
            const uint8_t* qh_base = bq->qh;
            const uint8_t* sg_base = bq->signs;
            const uint8_t* sc_base = bq->scales;

#pragma unroll 1
            for (int b = 0; b < 8; ++b) {
                const int sc = 1 + 2 * ((sc_base[b >> 1] >> (4 * (b & 1))) & 0x0F);
                const float dw_my = d_all * (float) sc;
                const uint32_t qh = qh_base[b];
                const uint8_t* qp = qs_base + b * 8;
                const uint8_t* sp = sg_base + b * 4;

                const int l0 = hi * 2;
                const uint32_t g0 = sgrid[qp[l0 + 0] | (((qh >> (l0 + 0)) & 1u) << 8)];
                const uint32_t g1 = sgrid[qp[l0 + 1] | (((qh >> (l0 + 1)) & 1u) << 8)];
                const uint32_t sb0 = sp[hi];
                const uint32_t m0 = sgrid[512 + sb0];
                const uint32_t m1 = sgrid[768 + sb0];
                const int w0 = __vsub4((int) (g0 ^ m0), (int) m0);
                const int w1 = __vsub4((int) (g1 ^ m1), (int) m1);

                const int l1 = 4 + hi * 2;
                const uint32_t g2 = sgrid[qp[l1 + 0] | (((qh >> (l1 + 0)) & 1u) << 8)];
                const uint32_t g3 = sgrid[qp[l1 + 1] | (((qh >> (l1 + 1)) & 1u) << 8)];
                const uint32_t sb1 = sp[2 + hi];
                const uint32_t m2 = sgrid[512 + sb1];
                const uint32_t m3 = sgrid[768 + sb1];
                const int w2 = __vsub4((int) (g2 ^ m2), (int) m2);
                const int w3 = __vsub4((int) (g3 ^ m3), (int) m3);

                const int2 bv0 = *reinterpret_cast<const int2*>(&s_xq[l16][b * 32 + hi * 8]);
                const int2 bv1 = *reinterpret_cast<const int2*>(&s_xq[l16][b * 32 + 16 + hi * 8]);
                r97_moe_i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = r97_moe_wmma_s8(r97_moe_i8x8_t{w0, w1}, r97_moe_i8x8_t{bv0.x, bv0.y}, dot);
                dot = r97_moe_wmma_s8(r97_moe_i8x8_t{w2, w3}, r97_moe_i8x8_t{bv1.x, bv1.y}, dot);
                const float dx = s_xd[l16][b];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float dw = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
                    acc[k] = fmaf(dw * dx, (float) dot[k], acc[k]);
                }
            }
            __syncthreads();
        }

        if (l16 < cn) {
            const int base_col = (is_up ? 32 : 0) + (wave & 1) * 16 + hi * 8;
#pragma unroll
            for (int k = 0; k < 8; ++k) s_gu[l16][base_col + k] = acc[k];
        }
        __syncthreads();

        // Fused SwiGLU + Q8_1 quantize across cn entries (4 waves cover 16 entries in <=4 steps!)
        for (int j = wave; j < cn; j += 4) {
            const float gg = s_gu[j][lane], uu = s_gu[j][32 + lane];
            const float xi = (gg / (1.0f + __expf(-gg))) * uu;
            float amax = fabsf(xi), sum = xi;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                sum += __shfl_xor_sync(0xffffffffu, sum, o);
            }
            const float d = q8_1_finite(amax / 127.0f);
            const int8_t q = q8_1_quant(xi, d, amax);
            block_q8_1* y = hq + (size_t) (c0 + j) * hb + blockIdx.x;
            y->qs[lane] = q;
            if (lane == 0) y->ds = q8_1_ds(d, sum);
        }
        __syncthreads();
    }
#else
    (void)grp_ptr; (void)grp_start; (void)n_groups; (void)ent_tok; (void)xq; (void)L; (void)hq;
#endif
}

template<int MIN_CNT = 1, int MAX_CNT = 99999, bool ATOMIC_COMBINE = false>
__global__ void __launch_bounds__(128) native_down_wmma_iq3s_r97_kernel(
    const unsigned long long* __restrict__ grp_ptr,
    const int32_t* __restrict__ grp_start,
    const int32_t* __restrict__ n_groups,
    const int32_t* __restrict__ ent_dst,
    const block_q8_1* __restrict__ hq,
    NativeExpertLayout L,
    float* __restrict__ out,
    const int32_t* __restrict__ ent_tok = nullptr,
    const float* __restrict__ ent_w = nullptr) {
#if R97_MOE_HAS_WMMA
    const int g = (int) blockIdx.y;
    if (g >= *n_groups) return;
    const int e0 = grp_start[g], e1 = grp_start[g + 1];
    const int cnt = e1 - e0;
    if (cnt < MIN_CNT || cnt > MAX_CNT) return;

    __shared__ uint32_t sgrid[1024];                   // 4,096 B
    __shared__ __align__(8) int8_t s_xq[16][kR97MoeActPad]; // 4,224 B
    __shared__ float s_xd[16][8];                      //   512 B -> 8.8 KB total LDS (7 CTAs/CU!)

    const int tid  = (int) threadIdx.x;
    const int wave = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;

    for (int i = tid; i < 512; i += 128) sgrid[i] = iq3s_grid[i];
    for (int i = tid; i < 256; i += 128) {
        sgrid[512 + i] = (uint32_t) nib_mask((uint32_t) i);
        sgrid[768 + i] = (uint32_t) nib_mask((uint32_t) i >> 4);
    }

    const uint8_t* blob = (const uint8_t*) grp_ptr[g];
    const int nb256 = (int) (L.n_ff >> 8);
    const int hb    = (int) (L.n_ff >> 5);
    const int row_w = (int) blockIdx.x * 64 + wave * 16;
    const int r_my  = row_w + l16;
    const bool r_ok = (r_my < (int) L.n_embd);
    const uint8_t* w_my = r_ok ? (blob + L.down_off + (size_t) r_my * L.d_row) : nullptr;

    for (int c0 = e0; c0 < e1; c0 += 16) {
        const int cn = min(16, e1 - c0);
        for (int i = tid; i < 16 * 32; i += 128) {
            const int tk = i >> 5;
            if (tk >= cn) *reinterpret_cast<uint2*>(&s_xq[tk][(i & 31) * 8]) = make_uint2(0u, 0u);
        }
        for (int i = tid; i < 16 * 8; i += 128) {
            const int tk = i >> 3;
            if (tk >= cn) s_xd[tk][i & 7] = 0.0f;
        }
        __syncthreads();

        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        for (int ch = 0; ch < nb256; ++ch) {
            const int kb0 = ch << 3;
            for (int idx = tid; idx < cn * 8; idx += 128) {
                const int tk = idx >> 3;
                const int b  = idx & 7;
                const block_q8_1& hb_blk = hq[(size_t) (c0 + tk) * hb + (size_t) (kb0 + b)];
                s_xd[tk][b] = __low2float(hb_blk.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(hb_blk.qs);
                uint2* d2 = reinterpret_cast<uint2*>(&s_xq[tk][b * 32]);
                d2[0] = make_uint2(s32[0], s32[1]);
                d2[1] = make_uint2(s32[2], s32[3]);
                d2[2] = make_uint2(s32[4], s32[5]);
                d2[3] = make_uint2(s32[6], s32[7]);
            }
            __syncthreads();

            const block_iq3_s* bq = r_ok ? reinterpret_cast<const block_iq3_s*>(w_my + (size_t) ch * 110u) : nullptr;
            const float d_all = r_ok ? __half2float(bq->d) : 0.0f;

#pragma unroll 1
            for (int b = 0; b < 8; ++b) {
                const int sc = r_ok ? (1 + 2 * ((bq->scales[b >> 1] >> (4 * (b & 1))) & 0x0F)) : 0;
                const float dw_my = d_all * (float) sc;
                int w0 = 0, w1 = 0, w2 = 0, w3 = 0;
                if (r_ok) {
                    const uint32_t qh = bq->qh[b];
                    const uint8_t* qp = bq->qs + b * 8;
                    const uint8_t* sp = bq->signs + b * 4;
                    const int l0 = hi * 2;
                    const uint32_t g0 = sgrid[qp[l0 + 0] | (((qh >> (l0 + 0)) & 1u) << 8)];
                    const uint32_t g1 = sgrid[qp[l0 + 1] | (((qh >> (l0 + 1)) & 1u) << 8)];
                    const uint32_t sb0 = sp[hi];
                    const uint32_t m0 = sgrid[512 + sb0];
                    const uint32_t m1 = sgrid[768 + sb0];
                    w0 = __vsub4((int) (g0 ^ m0), (int) m0);
                    w1 = __vsub4((int) (g1 ^ m1), (int) m1);

                    const int l1 = 4 + hi * 2;
                    const uint32_t g2 = sgrid[qp[l1 + 0] | (((qh >> (l1 + 0)) & 1u) << 8)];
                    const uint32_t g3 = sgrid[qp[l1 + 1] | (((qh >> (l1 + 1)) & 1u) << 8)];
                    const uint32_t sb1 = sp[2 + hi];
                    const uint32_t m2 = sgrid[512 + sb1];
                    const uint32_t m3 = sgrid[768 + sb1];
                    w2 = __vsub4((int) (g2 ^ m2), (int) m2);
                    w3 = __vsub4((int) (g3 ^ m3), (int) m3);
                }

                const int2 bv0 = *reinterpret_cast<const int2*>(&s_xq[l16][b * 32 + hi * 8]);
                const int2 bv1 = *reinterpret_cast<const int2*>(&s_xq[l16][b * 32 + 16 + hi * 8]);
                r97_moe_i32x8_t dot = {0, 0, 0, 0, 0, 0, 0, 0};
                dot = r97_moe_wmma_s8(r97_moe_i8x8_t{w0, w1}, r97_moe_i8x8_t{bv0.x, bv0.y}, dot);
                dot = r97_moe_wmma_s8(r97_moe_i8x8_t{w2, w3}, r97_moe_i8x8_t{bv1.x, bv1.y}, dot);
                const float dx = s_xd[l16][b];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float dw = __shfl_sync(0xFFFFFFFFu, dw_my, hi * 8 + k);
                    acc[k] = fmaf(dw * dx, (float) dot[k], acc[k]);
                }
            }
            __syncthreads();
        }

        if (l16 < cn) {
            if constexpr (ATOMIC_COMBINE) {
                const int d_idx = ent_dst[c0 + l16];
                const int tk_out = ent_tok[c0 + l16];
                const float wt = ent_w[d_idx];
                float* bo = out + (size_t) tk_out * L.n_embd + row_w + hi * 8;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if (row_w + hi * 8 + k < (int) L.n_embd) atomicAdd(bo + k, acc[k] * wt);
                }
            } else {
                float* dst = out + (size_t) ent_dst[c0 + l16] * L.n_embd + row_w + hi * 8;
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    if (row_w + hi * 8 + k < (int) L.n_embd) dst[k] = acc[k];
                }
            }
        }
        __syncthreads();
    }
#else
    (void)grp_ptr; (void)grp_start; (void)n_groups; (void)ent_dst; (void)hq; (void)L; (void)out;
#endif
}
#include "moe_wmma_kq_exact_hip.cuh"
#endif
