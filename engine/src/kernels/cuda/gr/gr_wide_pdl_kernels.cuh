// gr: gr_wide_pdl_kernels.cuh - the PDL wide kernels (down_inj, silu_inj, up_mix)

#pragma once

#if !defined(__HIPCC__)
#if STRATA_VERIFY_MAX_T >= 16
// ================================ Spec K11-A: Fused Wide-64 HC Pipeline (T = 9..64) ================================
// 1. gr_wide_norm_q8_smem_kernel: stages R_post*w_norm in SMEM (8 KiB for N=2048), eliminating 336 MB xnp DRAM bounce,
//    and emits pdl_trigger() after rsqrtf so gr_wide_down_inj prefetches static weights during Pass 2. (0-ULP exact)
// 2. gr_wide_down_inj_q8_pdl_kernel: double-buffered cp.async.cg + pre-pdl_wait() weight prefetch + folded HC=4 inject
//    (both BF16 w_inject and Q8_0 q8_inject evaluated directly against FP32 xn_scratch once across all 4 rows!).
// 3. gr_wide_silu_inj_q8_pdl_kernel: entry pdl_trigger() + pdl_wait() (hides all 80 silu launches behind up_mix DMA!)
//    reducing both LR lo_q8 (0-ULP exact) and HC inject_out.
// 4. gr_wide_up_mix_q8_pdl_{16,32}_kernel: pre-pdl_wait() cp.async.cg of static q8_up (<= 27.6 KiB <= 32 KiB SMEM,
//    0 carveout cliffs!), unrolled (b_even, b_odd) aligned LDS.32 + __funnelshift_r in exact sequential b=0..7 order
//    (0-ULP bit-exact with dense_i8_tc_mmvq + gr_wide_mix_q8_kernel!), fused HC mix + direct warp Q8_1!

__global__ void __launch_bounds__(256) gr_wide_norm_q8_smem_kernel(
    const float* R_base, float* R_out_base,
    const float* __restrict__ bo_base, const float* __restrict__ inj_base, bool apply,
    const float* __restrict__ w_norm, float eps,
    float* __restrict__ rs_base, float* __restrict__ xn_base,
    WideGrQ81Block* __restrict__ xn_q8) {
    const int c = (int) blockIdx.x;
    const int t = (int) blockIdx.y;
    const int tid = (int) threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ alignas(16) float s_x[N];
    __shared__ float s_wsum[8];
    __shared__ float s_r;

    const float gw = apply ? (2.0f * sigmoidf_(inj_base[t * HC + c] / (float) HC)) : 0.0f;
    const float* Rp = R_base + (size_t) t * D + (size_t) c * N;
    float* Rop = apply ? (R_out_base + (size_t) t * D + (size_t) c * N) : nullptr;
    const float* bop = apply ? (bo_base + (size_t) t * N) : nullptr;
    const float* wnp = w_norm + (size_t) c * N;
    float* xnp = xn_base + (size_t) t * D + (size_t) c * N;

    float ss = 0.0f;
    for (int i = tid * 4; i < N; i += 256 * 4) {
        const float4 g = __ldg(reinterpret_cast<const float4*>(wnp + i));
        float4 r = *reinterpret_cast<const float4*>(Rp + i);
        if (apply) {
            const float4 b = *reinterpret_cast<const float4*>(bop + i);
            r.x = fmaf(b.x, gw, r.x); r.y = fmaf(b.y, gw, r.y);
            r.z = fmaf(b.z, gw, r.z); r.w = fmaf(b.w, gw, r.w);
            *reinterpret_cast<float4*>(Rop + i) = r;
        }
        ss += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
        *reinterpret_cast<float4*>(s_x + i) = make_float4(r.x * g.x, r.y * g.y, r.z * g.z, r.w * g.w);
    }
    ss = warp_sum(ss);
    if (lane == 0) s_wsum[warp] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_wsum[w];
        const float r = rsqrtf(tot / (float) N + eps);
        s_r = r;
        rs_base[t * HC + c] = r;
    }
    __syncthreads();
    const float r = s_r;
    pdl_trigger();

    constexpr int NB_N = N / 32;
    constexpr int NB_D = D / 32;
    for (int b = warp; b < NB_N; b += 8) {
        const int idx = b * 32 + lane;
        const float v = s_x[idx] * r;
        xnp[idx] = v;
        float amax = fabsf(v), sum = v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t q = q8_1_quant(v, d, amax);
        WideGrQ81Block& dst = xn_q8[(size_t) t * NB_D + (size_t) c * NB_N + b];
        dst.qs[lane] = q;
        if (lane == 0) dst.ds = q8_1_ds(d, sum);
    }
}

template <int KW, int TW, int NTILES, int KS>
__global__ void __launch_bounds__(256) gr_wide_down_inj_q8_pdl_kernel(
    const uint8_t* q8_down_, const uint8_t* q8_inj_, const uint16_t* bf_inj_,
    const float* xn_base_, const WideGrQ81Block* xn_q8_,
    float* down_part_, int n_tok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (LR == 256 && HC == 4 && (N % 32) == 0 && ((D / 32) % (KS * 8)) == 0) {
        static_assert(KW * TW == 8, "8 warps per CTA");
        static_assert(KS == 4 || KS == 8, "KS must be 4 or 8");
        constexpr int B_PER_W = 8 / KW;
        constexpr int BN_W = NTILES * 8;
        constexpr int BN = TW * BN_W;
        constexpr int NB_D = D / 32;
        constexpr size_t RBYTES = (size_t) NB_D * 34u;
        constexpr int B_PER_KS = NB_D / KS;            // 32 (KS=8) or 64 (KS=4)
        constexpr int CHUNK_B = 32;                    // 1024 cols per BF16/Q8_0 inject chunk (fits 8 KiB ws.bf!)
        constexpr int CHUNK_COLS = CHUNK_B * 32;       // 1024
        constexpr int CHUNK_Q8_BYTES = CHUNK_B * 34;   // 1088 B = 68 x 16 B
        constexpr int DP_STRIDE = LR + HC;

        const int tid = (int) threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int r_base = (int) blockIdx.x * 16;
        const int ks = (int) blockIdx.y;
        const int t_slice = (int) blockIdx.z * BN;     // 0 for single-slice, 0 or 32 for 2-slice KS=4!
        const int n_tok_here = (n_tok > t_slice) ? ((n_tok - t_slice < BN) ? (n_tok - t_slice) : BN) : 0;
        const int b0 = ks * B_PER_KS;
        const int b1 = b0 + B_PER_KS;

        __shared__ union {
            alignas(16) uint8_t sw[2][16 * 272];       // 8,704 B (also holds HC * CHUNK_Q8_BYTES = 4,352 B in sw[0])
            alignas(16) uint16_t bf[HC][CHUNK_COLS];   // 8,192 B (for HC=4, CHUNK_COLS=1024)
        } ws;
        __shared__ union {
            struct {
                alignas(16) int8_t xq[BN * 256];
                float dx[BN * 8];
            } x;
            float red[KW * BN * 16];
        } u;

        // Folded HC=4 inject CTAs (blockIdx.x >= LR/16):
        // Split across ceil(n_tok_here / 16) CTAs per (ks, slice) so each warp handles at most 2 tokens even at T=64
        // (eliminating the 8-CTA straggler tail!). Handles both BF16 w_inject and Q8_0 q8_inject FP32-exact!
        if (r_base >= LR) {
            const int inj_tile = (int) blockIdx.x - (LR / 16);
            const int tk0 = t_slice + inj_tile * 16;
            const int tk1 = (tk0 + 16 < n_tok) ? (tk0 + 16) : n_tok;
            const bool is_q8 = (q8_inj_ != nullptr);
            auto stage_inj_chunk = [&](int cb) {
                if (is_q8) {
                    constexpr int Q8_VECS = (HC * CHUNK_Q8_BYTES) / 16;   // 272 uint4s
                    for (int idx = tid; idx < Q8_VECS; idx += 256) {
                        const int row = idx / (CHUNK_Q8_BYTES / 16);
                        const int v = idx - row * (CHUNK_Q8_BYTES / 16);
                        cp_async16(ws.sw[0] + row * CHUNK_Q8_BYTES + v * 16,
                                   q8_inj_ + (size_t) row * RBYTES + (size_t) cb * 34u + (size_t) v * 16u);
                    }
                } else {
                    constexpr int BF_VECS = (HC * CHUNK_COLS) / 8;        // 512 uint4s
                    for (int idx = tid; idx < BF_VECS; idx += 256) {
                        const int row = idx / (CHUNK_COLS / 8);
                        const int v = idx - row * (CHUNK_COLS / 8);
                        cp_async16(&ws.bf[row][v * 8],
                                   bf_inj_ + (size_t) row * D + (size_t) cb * 32u + (size_t) v * 8u);
                    }
                }
                cp_async_commit();
            };

            stage_inj_chunk(b0);
            pdl_wait();
            const float* STRATA_PDL_RESTRICT xn_base = xn_base_;
            float* STRATA_PDL_RESTRICT down_part = down_part_;
            constexpr int N_CHUNKS = B_PER_KS / CHUNK_B;   // 1 (KS=8) or 2 (KS=4)
            float acc_t[2][HC];
#pragma unroll
            for (int ti = 0; ti < 2; ++ti)
#pragma unroll
                for (int r = 0; r < HC; ++r) acc_t[ti][r] = 0.0f;

#pragma unroll
            for (int ch = 0; ch < N_CHUNKS; ++ch) {
                const int cb = b0 + ch * CHUNK_B;
                if (ch > 0) stage_inj_chunk(cb);
                cp_async_wait0();
                __syncthreads();
#pragma unroll
                for (int ti = 0; ti < 2; ++ti) {
                    const int tk = tk0 + warp + ti * 8;
                    if (tk < tk1) {
                        const float* xnp = xn_base + (size_t) tk * D + (size_t) cb * 32u;
                        if (is_q8) {
                            for (int bi = 0; bi < CHUNK_B; ++bi) {
                                const float xv = xnp[bi * 32 + lane];
#pragma unroll
                                for (int r = 0; r < HC; ++r) {
                                    const uint8_t* blk = ws.sw[0] + r * CHUNK_Q8_BYTES + bi * 34;
                                    const float dw = __half2float(__ushort_as_half(*reinterpret_cast<const uint16_t*>(blk)));
                                    const int8_t wv = (int8_t) blk[2 + lane];
                                    acc_t[ti][r] = fmaf(dw * (float) wv, xv, acc_t[ti][r]);
                                }
                            }
                        } else {
                            for (int j = lane * 4; j < CHUNK_COLS; j += 128) {
                                const float4 xv = *reinterpret_cast<const float4*>(xnp + j);
#pragma unroll
                                for (int r = 0; r < HC; ++r) {
                                    const uint2 w2 = *reinterpret_cast<const uint2*>(&ws.bf[r][j]);
                                    acc_t[ti][r] = fmaf(__uint_as_float(w2.x << 16), xv.x, acc_t[ti][r]);
                                    acc_t[ti][r] = fmaf(__uint_as_float(w2.x & 0xffff0000u), xv.y, acc_t[ti][r]);
                                    acc_t[ti][r] = fmaf(__uint_as_float(w2.y << 16), xv.z, acc_t[ti][r]);
                                    acc_t[ti][r] = fmaf(__uint_as_float(w2.y & 0xffff0000u), xv.w, acc_t[ti][r]);
                                }
                            }
                        }
                    }
                }
                if constexpr (N_CHUNKS > 1) {
                    if (ch + 1 < N_CHUNKS) __syncthreads();
                }
            }
            pdl_trigger();
#pragma unroll
            for (int ti = 0; ti < 2; ++ti) {
                const int tk = tk0 + warp + ti * 8;
                if (tk < tk1) {
#pragma unroll
                    for (int r = 0; r < HC; ++r) {
                        const float tot = warp_sum(acc_t[ti][r]);
                        if (lane == 0)
                            down_part[((size_t) ks * (size_t) n_tok + (size_t) tk) * DP_STRIDE + LR + r] = tot;
                    }
                }
            }
            return;
        }

        const int g = lane >> 2;
        const int tig = lane & 3;
        const int kw = (TW == 2) ? (warp >> 1) : warp;
        const int tw = (TW == 2) ? (warp & 1) : 0;
        const uint8_t* w_base = q8_down_ + (size_t) r_base * RBYTES;

        const int w_row = tid >> 4;
        const int w_vec = tid & 15;
        auto stage_w = [&](int slot, int bk) {
            const uint8_t* src0 = w_base + (size_t) w_row * RBYTES + (size_t) bk * 34u;
            cp_async16(ws.sw[slot] + w_row * 272 + w_vec * 16, src0 + w_vec * 16);
            if (tid < 16) {
                const uint8_t* src1 = w_base + (size_t) tid * RBYTES + (size_t) bk * 34u;
                cp_async16(ws.sw[slot] + tid * 272 + 256, src1 + 256);
            }
            cp_async_commit();
        };

        // Issue chunk 0 static weight DMA BEFORE pdl_wait()!
        stage_w(0, b0);
        pdl_wait();
        const WideGrQ81Block* STRATA_PDL_RESTRICT xn_q8 = xn_q8_;
        float* STRATA_PDL_RESTRICT down_part = down_part_;

        const int tok_base = tw * BN_W;
        const int8_t* my_xq = u.x.xq + tok_base * 256;
        const float* my_dx = u.x.dx + tok_base * 8;
        const int b_start = kw * B_PER_W;

        float acc[NTILES][4];
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
        }

        int slot = 0;
        for (int bk = b0; bk < b1; bk += 8) {
            const bool has_next = (bk + 8) < b1;
            if (has_next) stage_w(slot ^ 1, bk + 8);
            for (int idx = tid; idx < BN * 8; idx += 256) {
                const int ti = idx >> 3;
                const int b = idx & 7;
                const int tk = t_slice + ti;
                if (tk < n_tok) {
                    const WideGrQ81Block& xb = xn_q8[(size_t) tk * NB_D + (size_t) (bk + b)];
                    u.x.dx[idx] = __low2float(xb.ds);
                    const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                    uint4* d4 = reinterpret_cast<uint4*>(u.x.xq + idx * 32);
                    d4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                    d4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
                } else {
                    u.x.dx[idx] = 0.0f;
                    uint4* d4 = reinterpret_cast<uint4*>(u.x.xq + idx * 32);
                    d4[0] = make_uint4(0u, 0u, 0u, 0u);
                    d4[1] = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            if (has_next) cp_async_wait1();
            else cp_async_wait0();
            __syncthreads();

            const uint8_t* sw_cur = ws.sw[slot];
            if (tok_base < n_tok_here) {
                const uint8_t* w0 = sw_cur + g * 272;
                const uint8_t* w1 = sw_cur + (g + 8) * 272;
#pragma unroll
                for (int bi = 0; bi < B_PER_W; ++bi) {
                    const int b = b_start + bi;
                    float dw0, dw1;
                    uint32_t a0, a1, a2, a3;
                    if ((b & 1) == 0) {
                        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w0 + b * 34);
                        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w1 + b * 34);
                        dw0 = __half2float(__ushort_as_half((uint16_t) (p0[0] & 0xffffu)));
                        dw1 = __half2float(__ushort_as_half((uint16_t) (p1[0] & 0xffffu)));
                        a0 = __funnelshift_r(p0[tig], p0[tig + 1], 16);
                        a2 = __funnelshift_r(p0[4 + tig], p0[5 + tig], 16);
                        a1 = __funnelshift_r(p1[tig], p1[tig + 1], 16);
                        a3 = __funnelshift_r(p1[4 + tig], p1[5 + tig], 16);
                    } else {
                        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w0 + b * 34 - 2);
                        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w1 + b * 34 - 2);
                        dw0 = __half2float(__ushort_as_half((uint16_t) (p0[0] >> 16)));
                        dw1 = __half2float(__ushort_as_half((uint16_t) (p1[0] >> 16)));
                        a0 = p0[1 + tig];
                        a2 = p0[5 + tig];
                        a1 = p1[1 + tig];
                        a3 = p1[5 + tig];
                    }
#pragma unroll
                    for (int nt = 0; nt < NTILES; ++nt) {
                        const int tg = nt * 8 + g;
                        const uint32_t b0v = *reinterpret_cast<const uint32_t*>(my_xq + (tg * 8 + b) * 32 + tig * 4);
                        const uint32_t b1v = *reinterpret_cast<const uint32_t*>(my_xq + (tg * 8 + b) * 32 + 16 + tig * 4);
                        int32_t d[4] = {0, 0, 0, 0};
                        asm volatile(
                            "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                            "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                            : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0v), "r"(b1v));
                        const int t0 = nt * 8 + 2 * tig;
                        const int t1 = t0 + 1;
                        acc[nt][0] = fmaf(dw0 * my_dx[t0 * 8 + b], (float) d[0], acc[nt][0]);
                        acc[nt][1] = fmaf(dw0 * my_dx[t1 * 8 + b], (float) d[1], acc[nt][1]);
                        acc[nt][2] = fmaf(dw1 * my_dx[t0 * 8 + b], (float) d[2], acc[nt][2]);
                        acc[nt][3] = fmaf(dw1 * my_dx[t1 * 8 + b], (float) d[3], acc[nt][3]);
                    }
                }
            }
            __syncthreads();
            slot ^= 1;
        }

#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int t0 = tok_base + nt * 8 + 2 * tig;
            const int t1 = t0 + 1;
            u.red[(kw * BN + t0) * 16 + g] = acc[nt][0];
            u.red[(kw * BN + t1) * 16 + g] = acc[nt][1];
            u.red[(kw * BN + t0) * 16 + 8 + g] = acc[nt][2];
            u.red[(kw * BN + t1) * 16 + 8 + g] = acc[nt][3];
        }
        __syncthreads();

        pdl_trigger();
        for (int idx = tid; idx < n_tok_here * 16; idx += 256) {
            const int ti = idx >> 4;
            const int lr = idx & 15;
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < KW; ++k) sum += u.red[(k * BN + ti) * 16 + lr];
            down_part[((size_t) ks * (size_t) n_tok + (size_t) (t_slice + ti)) * DP_STRIDE + r_base + lr] = sum;
        }
    }
#else
    (void) q8_down_; (void) q8_inj_; (void) bf_inj_; (void) xn_base_; (void) xn_q8_; (void) down_part_; (void) n_tok;
#if defined(__CUDA_ARCH__)
    __trap();
#endif
#endif
}

template <int KS>
__global__ void __launch_bounds__(256) gr_wide_silu_inj_q8_pdl_kernel(
    float* lo_base_, const float* down_part_, int n_tok, WideGrQ81Block* lo_q8_, float* inj_out_) {
    // Emit pdl_trigger() at entry (12..64 CTAs on 170 SMs): gr_wide_up_mix launches onto idle SMs
    // and prefetches static q8_up via cp.async.cg while silu_inj runs, then waits at pdl_wait()!
    pdl_trigger();
    pdl_wait();
    float* STRATA_PDL_RESTRICT lo_base = lo_base_;
    const float* STRATA_PDL_RESTRICT down_part = down_part_;
    WideGrQ81Block* STRATA_PDL_RESTRICT lo_q8 = lo_q8_;
    float* STRATA_PDL_RESTRICT inj_out = inj_out_;

    const int t = (int) blockIdx.x;
    const int lane = (int) threadIdx.x & 31;
    const int warp = (int) threadIdx.x >> 5;
    constexpr int NB_LR = LR / 32;
    constexpr int DP_STRIDE = LR + HC;
    float* lop = lo_base + (size_t) t * LR;
    for (int b = warp; b < NB_LR; b += 8) {
        const int idx = b * 32 + lane;
        float raw = 0.0f;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks)
            raw += down_part[((size_t) ks * (size_t) n_tok + (size_t) t) * DP_STRIDE + idx];
        const float x = raw / (float) HC;
        const float v = x / (1.0f + __expf(-x));
        lop[idx] = v;
        float amax = fabsf(v), sum = v;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        const float d = q8_1_finite(q81_div(amax, 127.0f));
        const int8_t q = q8_1_quant(v, d, amax);
        WideGrQ81Block& dst = lo_q8[(size_t) t * NB_LR + b];
        dst.qs[lane] = q;
        if (lane == 0) dst.ds = q8_1_ds(d, sum);
    }
    if (inj_out != nullptr && warp == 0 && lane < HC) {
        float tot = 0.0f;
#pragma unroll
        for (int ks = 0; ks < KS; ++ks)
            tot += down_part[((size_t) ks * (size_t) n_tok + (size_t) t) * DP_STRIDE + LR + lane];
        inj_out[(size_t) t * HC + lane] = tot;
    }
}

// Helper: evaluate 16 rows (w0, w1) x 8 tokens (t_off..t_off+7) across K=LR=256 (b=0..7) in exact sequential
// order (0-ULP bit-exact with dense_i8_tc_mmvq!) using aligned 32-bit SMEM loads + __funnelshift_r.
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ void gr_wide_up_tile_k256(
    const uint8_t* w0, const uint8_t* w1, const int8_t* sx_q, const float* sx_d,
    int t_off, int g, int tig, float (&acc)[4]) {
    acc[0] = 0.0f; acc[1] = 0.0f; acc[2] = 0.0f; acc[3] = 0.0f;
    const int tg = t_off + g;
    const int t0 = t_off + 2 * tig;
    const int t1 = t0 + 1;
#pragma unroll
    for (int bp = 0; bp < 4; ++bp) {
        // b_even = 2*bp: (b_even * 34) % 4 == 0
        {
            const int b = bp * 2;
            const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w0 + b * 34);
            const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w1 + b * 34);
            const float dw0 = __half2float(__ushort_as_half((uint16_t) (p0[0] & 0xffffu)));
            const float dw1 = __half2float(__ushort_as_half((uint16_t) (p1[0] & 0xffffu)));
            const uint32_t a0 = __funnelshift_r(p0[tig], p0[tig + 1], 16);
            const uint32_t a2 = __funnelshift_r(p0[4 + tig], p0[5 + tig], 16);
            const uint32_t a1 = __funnelshift_r(p1[tig], p1[tig + 1], 16);
            const uint32_t a3 = __funnelshift_r(p1[4 + tig], p1[5 + tig], 16);
            const uint32_t b0v = *reinterpret_cast<const uint32_t*>(sx_q + (tg * 8 + b) * 32 + tig * 4);
            const uint32_t b1v = *reinterpret_cast<const uint32_t*>(sx_q + (tg * 8 + b) * 32 + 16 + tig * 4);
            int32_t d[4] = {0, 0, 0, 0};
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0v), "r"(b1v));
            const float dx0 = sx_d[t0 * 8 + b];
            const float dx1 = sx_d[t1 * 8 + b];
            acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
            acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
            acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
            acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
        }
        // b_odd = 2*bp + 1: (b_odd * 34 - 2) % 4 == 0, qs natively 4-byte aligned at p[1..8]
        {
            const int b = bp * 2 + 1;
            const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w0 + b * 34 - 2);
            const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w1 + b * 34 - 2);
            const float dw0 = __half2float(__ushort_as_half((uint16_t) (p0[0] >> 16)));
            const float dw1 = __half2float(__ushort_as_half((uint16_t) (p1[0] >> 16)));
            const uint32_t a0 = p0[1 + tig];
            const uint32_t a2 = p0[5 + tig];
            const uint32_t a1 = p1[1 + tig];
            const uint32_t a3 = p1[5 + tig];
            const uint32_t b0v = *reinterpret_cast<const uint32_t*>(sx_q + (tg * 8 + b) * 32 + tig * 4);
            const uint32_t b1v = *reinterpret_cast<const uint32_t*>(sx_q + (tg * 8 + b) * 32 + 16 + tig * 4);
            int32_t d[4] = {0, 0, 0, 0};
            asm volatile(
                "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0v), "r"(b1v));
            const float dx0 = sx_d[t0 * 8 + b];
            const float dx1 = sx_d[t1 * 8 + b];
            acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
            acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
            acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
            acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
        }
    }
}
#endif

// Fused Q8_0 up + HC mix + direct warp Q8_1 (BN_T = 16, T = 9..32):
// - 8 warps = 2 streams (w_c=0..1) x 2 M-halves (w_h=0..1) x 2 T-tiles (w_t=0..1) -> 0-ULP bit-exact b=0..7 order!
// - SMEM = 22,016 B user (+1 KiB sys = 23,040 B <= 32 KiB carveout, 0 SMEM bucket cliffs, 4 CTAs/SM!).
__global__ void __launch_bounds__(256) gr_wide_up_mix_q8_pdl_16_kernel(
    const uint8_t* q8_up_, const WideGrQ81Block* lo_q8_, const float* xn_base_,
    float* mixed_base_, WideGrQ81Block* q8_mixed_base_, int n_tok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (LR == 256 && HC == 4 && (N % 32) == 0) {
        constexpr int BN_T = 16;
        constexpr int NB_LR = 8;
        constexpr size_t RBYTES_UP = 8u * 34u;   // 272 B = 17 x 16 B

        const int tid = (int) threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int g = lane >> 2;
        const int tig = lane & 3;
        const int d0 = (int) blockIdx.x * 32;
        const int t_base = (int) blockIdx.y * BN_T;

        __shared__ union {
            alignas(16) uint8_t sw[64 * 272];    // 17,408 B: 2 streams x 32 cols x 272 B
            float s_u[4][BN_T][33];              // 8,448 B <= 17,408 B, bank-conflict-free!
        } u;
        __shared__ alignas(16) int8_t sx_q[BN_T * 256];
        __shared__ float sx_d[BN_T * 8];

        auto stage_pair = [&](int c_base) {
            constexpr int VECS = 64 * 17;        // 1,088 uint4s
            for (int idx = tid; idx < VECS; idx += 256) {
                const int row64 = idx / 17;
                const int seg = idx - row64 * 17;
                const int c = c_base + (row64 >> 5);
                const int col = row64 & 31;
                const uint8_t* src = q8_up_ + ((size_t) c * N + (size_t) (d0 + col)) * RBYTES_UP + (size_t) seg * 16u;
                cp_async16(u.sw + row64 * 272 + seg * 16, src);
            }
            cp_async_commit();
        };

        stage_pair(0);
        pdl_wait();
        const WideGrQ81Block* STRATA_PDL_RESTRICT lo_q8 = lo_q8_;
        const float* STRATA_PDL_RESTRICT xn_base = xn_base_;
        float* STRATA_PDL_RESTRICT mixed_base = mixed_base_;
        WideGrQ81Block* STRATA_PDL_RESTRICT q8_mixed_base = q8_mixed_base_;

        if (tid < BN_T * NB_LR) {
            const int ti = tid >> 3;
            const int b = tid & 7;
            const int tk = t_base + ti;
            if (tk < n_tok) {
                const WideGrQ81Block& xb = lo_q8[(size_t) tk * NB_LR + b];
                sx_d[tid] = __low2float(xb.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                uint4* d4 = reinterpret_cast<uint4*>(sx_q + tid * 32);
                d4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                d4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
            } else {
                sx_d[tid] = 0.0f;
                uint4* d4 = reinterpret_cast<uint4*>(sx_q + tid * 32);
                d4[0] = make_uint4(0u, 0u, 0u, 0u);
                d4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_async_wait0();
        __syncthreads();

        const int w_c = warp >> 2;
        const int w_h = (warp >> 1) & 1;
        const int w_t = warp & 1;
        const int t_off = w_t * 8;
        const uint8_t* w0 = u.sw + (w_c * 32 + w_h * 16 + g) * 272;
        const uint8_t* w1 = u.sw + (w_c * 32 + w_h * 16 + g + 8) * 272;

        float acc0[4], acc1[4];
        gr_wide_up_tile_k256(w0, w1, sx_q, sx_d, t_off, g, tig, acc0);
        __syncthreads();

        stage_pair(2);
        cp_async_wait0();
        __syncthreads();
        gr_wide_up_tile_k256(w0, w1, sx_q, sx_d, t_off, g, tig, acc1);
        __syncthreads();

        const int col0 = w_h * 16 + g;
        const int col1 = col0 + 8;
        const int t0 = t_off + 2 * tig;
        const int t1 = t0 + 1;
        u.s_u[w_c][t0][col0] = acc0[0];
        u.s_u[w_c][t1][col0] = acc0[1];
        u.s_u[w_c][t0][col1] = acc0[2];
        u.s_u[w_c][t1][col1] = acc0[3];
        u.s_u[2 + w_c][t0][col0] = acc1[0];
        u.s_u[2 + w_c][t1][col0] = acc1[1];
        u.s_u[2 + w_c][t0][col1] = acc1[2];
        u.s_u[2 + w_c][t1][col1] = acc1[3];
        __syncthreads();

        constexpr int NB_N = N / 32;
        for (int ti = warp; ti < BN_T; ti += 8) {
            const int tk = t_base + ti;
            if (tk >= n_tok) continue;
            const float* xnp = xn_base + (size_t) tk * D + d0 + lane;
            float s = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                s = fmaf(xnp[(size_t) c * N], sigmoidf_(u.s_u[c][ti][lane]), s);
            }
            const float m = s / 4.0f;
            mixed_base[(size_t) tk * N + d0 + lane] = m;
            if (q8_mixed_base != nullptr) {
                float amax = fabsf(m), sum = m;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                const float d = q8_1_finite(q81_div(amax, 127.0f));
                const int8_t q = q8_1_quant(m, d, amax);
                WideGrQ81Block& dst = q8_mixed_base[(size_t) tk * NB_N + (int) blockIdx.x];
                dst.qs[lane] = q;
                if (lane == 0) dst.ds = q8_1_ds(d, sum);
            }
        }
        pdl_trigger();
    }
#else
    (void) q8_up_; (void) lo_q8_; (void) xn_base_; (void) mixed_base_; (void) q8_mixed_base_; (void) n_tok;
#if defined(__CUDA_ARCH__)
    __trap();
#endif
#endif
}

// Double-buffered fused Q8_0 up + HC mix + direct warp Q8_1 (BN_T = 32, T = 33..64 -> 128 CTAs = 1 FULL WAVE!):
// - 8 warps = 2 M-halves (w_h=0..1) x 4 T-tiles (w_t=0..3, 8 tokens/warp) -> 0-ULP bit-exact b=0..7 order!
// - 2-slot double-buffered u.sw[2][32*272] = 17,408 B: prefetches stream 0 BEFORE pdl_wait(), overlaps stream c+1
//   cp.async.cg DMA behind stream c MMA compute -> ZERO mid-kernel DRAM stalls!
// - SMEM = 26,624 B user (+1 KiB sys = 27,648 B <= 32 KiB carveout, 0 SMEM bucket cliffs, 3 CTAs/SM!).
__global__ void __launch_bounds__(256) gr_wide_up_mix_q8_pdl_32_kernel(
    const uint8_t* q8_up_, const WideGrQ81Block* lo_q8_, const float* xn_base_,
    float* mixed_base_, WideGrQ81Block* q8_mixed_base_, int n_tok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (LR == 256 && HC == 4 && (N % 32) == 0) {
        constexpr int BN_T = 32;
        constexpr int NB_LR = 8;
        constexpr size_t RBYTES_UP = 8u * 34u;   // 272 B = 17 x 16 B

        const int tid = (int) threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const int g = lane >> 2;
        const int tig = lane & 3;
        const int d0 = (int) blockIdx.x * 32;
        const int t_base = (int) blockIdx.y * BN_T;

        __shared__ union {
            alignas(16) uint8_t sw[2][32 * 272]; // 17,408 B: 2 slots x 32 cols x 272 B (1 stream per slot)
            float s_u[4][BN_T][33];              // 16,896 B <= 17,408 B, bank-conflict-free!
        } u;
        __shared__ alignas(16) int8_t sx_q[BN_T * 256];
        __shared__ float sx_d[BN_T * 8];

        auto stage_stream = [&](int slot, int c) {
            constexpr int VECS = 32 * 17;        // 544 uint4s (2.125 per thread)
            for (int idx = tid; idx < VECS; idx += 256) {
                const int col = idx / 17;
                const int seg = idx - col * 17;
                const uint8_t* src = q8_up_ + ((size_t) c * N + (size_t) (d0 + col)) * RBYTES_UP + (size_t) seg * 16u;
                cp_async16(u.sw[slot] + col * 272 + seg * 16, src);
            }
            cp_async_commit();
        };

        // Pre-pdl_wait(): prefetch stream 0 static q8_up into slot 0!
        stage_stream(0, 0);
        pdl_wait();
        const WideGrQ81Block* STRATA_PDL_RESTRICT lo_q8 = lo_q8_;
        const float* STRATA_PDL_RESTRICT xn_base = xn_base_;
        float* STRATA_PDL_RESTRICT mixed_base = mixed_base_;
        WideGrQ81Block* STRATA_PDL_RESTRICT q8_mixed_base = q8_mixed_base_;

        // BN_T * NB_LR = 32 * 8 = 256 -> exactly 1 Q8_1 block per thread!
        {
            const int ti = tid >> 3;
            const int b = tid & 7;
            const int tk = t_base + ti;
            if (tk < n_tok) {
                const WideGrQ81Block& xb = lo_q8[(size_t) tk * NB_LR + b];
                sx_d[tid] = __low2float(xb.ds);
                const uint32_t* s32 = reinterpret_cast<const uint32_t*>(xb.qs);
                uint4* d4 = reinterpret_cast<uint4*>(sx_q + tid * 32);
                d4[0] = make_uint4(s32[0], s32[1], s32[2], s32[3]);
                d4[1] = make_uint4(s32[4], s32[5], s32[6], s32[7]);
            } else {
                sx_d[tid] = 0.0f;
                uint4* d4 = reinterpret_cast<uint4*>(sx_q + tid * 32);
                d4[0] = make_uint4(0u, 0u, 0u, 0u);
                d4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        // Kick off stream 1 into slot 1, then wait ONLY for stream 0 (slot 0)!
        stage_stream(1, 1);
        cp_async_wait1();
        __syncthreads();

        const int w_h = warp >> 2;
        const int w_t = warp & 3;
        const int t_off = w_t * 8;
        const int r0_off = (w_h * 16 + g) * 272;
        const int r1_off = (w_h * 16 + g + 8) * 272;

        float acc[4][4];
        // Stream 0 (slot 0), then kick off stream 2 into slot 0 while waiting for stream 1 (slot 1)
        gr_wide_up_tile_k256(u.sw[0] + r0_off, u.sw[0] + r1_off, sx_q, sx_d, t_off, g, tig, acc[0]);
        __syncthreads();
        stage_stream(0, 2);
        cp_async_wait1();
        __syncthreads();

        // Stream 1 (slot 1), then kick off stream 3 into slot 1 while waiting for stream 2 (slot 0)
        gr_wide_up_tile_k256(u.sw[1] + r0_off, u.sw[1] + r1_off, sx_q, sx_d, t_off, g, tig, acc[1]);
        __syncthreads();
        stage_stream(1, 3);
        cp_async_wait1();
        __syncthreads();

        // Stream 2 (slot 0), wait for stream 3 (slot 1)
        gr_wide_up_tile_k256(u.sw[0] + r0_off, u.sw[0] + r1_off, sx_q, sx_d, t_off, g, tig, acc[2]);
        cp_async_wait0();
        __syncthreads();

        // Stream 3 (slot 1), then switch union u.sw -> u.s_u
        gr_wide_up_tile_k256(u.sw[1] + r0_off, u.sw[1] + r1_off, sx_q, sx_d, t_off, g, tig, acc[3]);
        __syncthreads();

        const int col0 = w_h * 16 + g;
        const int col1 = col0 + 8;
        const int t0 = t_off + 2 * tig;
        const int t1 = t0 + 1;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            u.s_u[c][t0][col0] = acc[c][0];
            u.s_u[c][t1][col0] = acc[c][1];
            u.s_u[c][t0][col1] = acc[c][2];
            u.s_u[c][t1][col1] = acc[c][3];
        }
        __syncthreads();

        constexpr int NB_N = N / 32;
        for (int ti = warp; ti < BN_T; ti += 8) {
            const int tk = t_base + ti;
            if (tk >= n_tok) continue;
            const float* xnp = xn_base + (size_t) tk * D + d0 + lane;
            float s = 0.0f;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                s = fmaf(xnp[(size_t) c * N], sigmoidf_(u.s_u[c][ti][lane]), s);
            }
            const float m = s / 4.0f;
            mixed_base[(size_t) tk * N + d0 + lane] = m;
            if (q8_mixed_base != nullptr) {
                float amax = fabsf(m), sum = m;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                const float d = q8_1_finite(q81_div(amax, 127.0f));
                const int8_t q = q8_1_quant(m, d, amax);
                WideGrQ81Block& dst = q8_mixed_base[(size_t) tk * NB_N + (int) blockIdx.x];
                dst.qs[lane] = q;
                if (lane == 0) dst.ds = q8_1_ds(d, sum);
            }
        }
        pdl_trigger();
    }
#else
    (void) q8_up_; (void) lo_q8_; (void) xn_base_; (void) mixed_base_; (void) q8_mixed_base_; (void) n_tok;
#if defined(__CUDA_ARCH__)
    __trap();
#endif
#endif
}

static int hc_wide_fused_mode() {
    const char* v = std::getenv("STRATA_HC_WIDE_FUSED");
    const int env = (v == nullptr || v[0] == '\0') ? -1 : std::atoi(v);
    if (env == 0) return 0;
    static const bool bin_ok = [] {
        cudaFuncAttributes fa{};
        const bool ok = cudaFuncGetAttributes(&fa, gr_wide_up_mix_q8_pdl_16_kernel) == cudaSuccess &&
                        fa.binaryVersion >= 80;
        if (!ok) (void) cudaGetLastError();
        return ok;
    }();
    if (!bin_ok) return 0;
    if (env > 0) return env;
    static int dev_ok[64] = {};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return 0; }
    if (dev_ok[dev] == 0) {
        int ma = 0, mi = 0;
        const bool ok = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mi, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                        !strata::qwen_defaults_026() &&
                        ((strata::is_sm120(ma, mi) && strata::nv8211_device(dev)) ||
                         (ma == 8 && (mi == 6 || mi == 9)));
        if (!ok) (void) cudaGetLastError();
        dev_ok[dev] = ok ? 1 : -1;
    }
    return dev_ok[dev] > 0 ? 1 : 0;
}
#endif  // STRATA_VERIFY_MAX_T >= 16

static bool hc_wide_enabled() {
    static const int env = [] {
        const char* v = std::getenv("STRATA_HC_WIDE");
        return (v != nullptr && v[0] != '\0') ? std::atoi(v) : 1;
    }();
    return env != 0;
}
#endif  // !defined(__HIPCC__)

