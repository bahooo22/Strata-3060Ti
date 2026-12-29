// dflash2: the opt-in STRATA_DF2_KV_FUSE=1 all-layer INT8 TC K/V projection - gemm_kv_all_kernel (own CUDA-only guard).

#pragma once

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
// Opt-in STRATA_DF2_KV_FUSE=1: all-layer INT8 TC K/V projection (1 launch across all n_layers, STACK:0 LOCAL:0 on sm_86 & sm_120).
// Preserves the exact 4-warp stride-4 (s0+s1)+(s2+s3) reduction order of gemm_tc_kernel and gemm_batch_tc_kernel (0-ULP bitwise identical).
template <bool Q4>
__global__ void __launch_bounds__(128)
gemm_kv_all_kernel(const Df2KvLayerDesc* __restrict__ layers, int n_layers, int heads,
                   const int8_t* xq_, const float* xd_, int n_in, int ncols) {
#if STRATA_DF2_TC_SM80
    const int8_t* DF2_PDL_RESTRICT xq = xq_;
    const float* DF2_PDL_RESTRICT xd = xd_;
    __shared__ alignas(16) int8_t s_xq[8][512];
    __shared__ float s_xd[8][16];
    __shared__ float s_out[4][16][8];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;

    const int n_out = heads * HD;
    const int tiles_per_mat = n_out >> 4;
    const int tiles_per_layer = tiles_per_mat << 1;
    const int bid = blockIdx.x;
    const int c_base = (int) blockIdx.y * 8;
    const int nc = (ncols - c_base < 8) ? (ncols - c_base) : 8;
    const int l = bid / tiles_per_layer;
    if (l >= n_layers || nc <= 0) { pdl_trigger(); return; }
    const int rem = bid - l * tiles_per_layer;
    const bool is_v = rem >= tiles_per_mat;
    const int tile_in_mat = is_v ? (rem - tiles_per_mat) : rem;
    const int row0 = tile_in_mat << 4;

    const Df2KvLayerDesc desc = layers[l];
    const uint8_t* wq_base = static_cast<const uint8_t*>(is_v ? desc.vq : desc.kq);
    const __half* wd_base = static_cast<const __half*>(is_v ? desc.vd : desc.kd);

    const int nb = n_in >> 5;
    const int steps = nb >> 4;
    const uint8_t* base_q0 = wq_base + (size_t) row0 * (Q4 ? (n_in >> 1) : n_in);
    const uint8_t* base_q1 = base_q0 + (size_t) 8 * (Q4 ? (n_in >> 1) : n_in);
    const __half* base_d0 = wd_base + (size_t) row0 * nb;
    const __half* base_d1 = base_d0 + (size_t) 8 * nb;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int n_in_i4 = n_in >> 4;
    const int4* DF2_PDL_RESTRICT xq4 = reinterpret_cast<const int4*>(xq);

    pdl_wait();
    for (int st = 0; st < steps; ++st) {
        const int tot_i4 = nc * 32;
        for (int i = tid; i < tot_i4; i += 128) {
            const int c = i >> 5;
            const int k4 = i & 31;
            *reinterpret_cast<int4*>(&s_xq[c][k4 * 16]) = xq4[(size_t) (c_base + c) * n_in_i4 + st * 32 + k4];
        }
        if (tid < nc * 16) {
            const int c = tid >> 4;
            const int bi = tid & 15;
            s_xd[c][bi] = xd[(size_t) (c_base + c) * nb + st * 16 + bi];
        }
        __syncthreads();

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int bi = warp + s * 4;
            uint32_t a0, a1, a2, a3;
            if constexpr (Q4) {
                const uint4 r0 = *reinterpret_cast<const uint4*>(base_q0 + (size_t) st * 2048 + g * 256 + bi * 16);
                const uint4 r1 = *reinterpret_cast<const uint4*>(base_q1 + (size_t) st * 2048 + g * 256 + bi * 16);
                const uint32_t w0_lo = (tig < 2) ? r0.x : r0.y;
                const uint32_t w0_hi = (tig < 2) ? r0.z : r0.w;
                const uint32_t w1_lo = (tig < 2) ? r1.x : r1.y;
                const uint32_t w1_hi = (tig < 2) ? r1.z : r1.w;
                const int sh = (tig & 1) ? 4 : 0;
                a0 = df2_u4x4_to_s8x4((w0_lo >> sh) & 0x0F0F0F0Fu);
                a2 = df2_u4x4_to_s8x4((w0_hi >> sh) & 0x0F0F0F0Fu);
                a1 = df2_u4x4_to_s8x4((w1_lo >> sh) & 0x0F0F0F0Fu);
                a3 = df2_u4x4_to_s8x4((w1_hi >> sh) & 0x0F0F0F0Fu);
            } else {
                const uint8_t* p0 = base_q0 + (size_t) st * 4096 + g * 512 + bi * 32;
                const uint8_t* p1 = base_q1 + (size_t) st * 4096 + g * 512 + bi * 32;
                a0 = *reinterpret_cast<const uint32_t*>(p0 + tig * 4);
                a2 = *reinterpret_cast<const uint32_t*>(p0 + 16 + tig * 4);
                a1 = *reinterpret_cast<const uint32_t*>(p1 + tig * 4);
                a3 = *reinterpret_cast<const uint32_t*>(p1 + 16 + tig * 4);
            }
            const float dw0 = __half2float(base_d0[(size_t) st * 128 + g * 16 + bi]);
            const float dw1 = __half2float(base_d1[(size_t) st * 128 + g * 16 + bi]);
            const uint32_t b0 = (g < nc) ? *reinterpret_cast<const uint32_t*>(&s_xq[g][bi * 32 + tig * 4]) : 0u;
            const uint32_t b1 = (g < nc) ? *reinterpret_cast<const uint32_t*>(&s_xq[g][bi * 32 + 16 + tig * 4]) : 0u;
            int32_t d[4] = {0, 0, 0, 0};
            df2_mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
            if (t0 < nc) {
                const float dx0 = s_xd[t0][bi];
                acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
                acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
            }
            if (t1 < nc) {
                const float dx1 = s_xd[t1][bi];
                acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
                acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
            }
        }
        __syncthreads();
    }

    s_out[warp][g][t0] = acc[0];
    s_out[warp][g][t1] = acc[1];
    s_out[warp][8 + g][t0] = acc[2];
    s_out[warp][8 + g][t1] = acc[3];
    __syncthreads();

    pdl_trigger();
    const int r = tid >> 3;
    const int c = tid & 7;
    if (c < nc) {
        const float sum = (s_out[0][r][c] + s_out[1][r][c]) + (s_out[2][r][c] + s_out[3][r][c]);
        float* dst = is_v ? desc.vc_scratch : desc.kc_scratch;
        dst[(size_t) (c_base + c) * n_out + row0 + r] = sum;
    }
#else
    (void) layers; (void) n_layers; (void) heads; (void) xq_; (void) xd_; (void) n_in; (void) ncols;
#endif
}
#endif

