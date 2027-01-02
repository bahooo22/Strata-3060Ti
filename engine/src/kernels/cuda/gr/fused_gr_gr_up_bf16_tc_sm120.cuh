// gr: fused_gr_gr_up_bf16_tc_sm120.cuh - gr_up_bf16_tc_sm120_kernel

#pragma once

#if !defined(__HIPCC__)
// 170-SM BF16TC up kernel (STRATA_HC_BF16TC_SM120=1/2, T=1..8):
// Grid = UP8_BLOCKS = 256 CTAs (8 cols/CTA -> 1.51 waves on 170 SMs), Block = 128 threads (4 warps):
// 2 stream-pairs (c0=0,c1=1 and c0=2,c1=3 -> 16 rows/MMA) x 2 K-halves (128 BF16 each) -> exact 2-way K-split
// order (0-ULP bit-exact to gr_up_bf16_tc_native_kernel!), 8.5-12.1 KiB SMEM, 4-CTA DSM cluster Q8_1 epilogue.
template <int T, bool USE_CLUSTER, bool PDL>
__global__ void __launch_bounds__(128) gr_up_bf16_tc_sm120_kernel(GrMulti m_) {
#if STRATA_GR_Q8_TC_SM80
    if constexpr (N == 2048 && HC == 4 && LR == 256) {
        static_assert(!(N == 2048 && HC == 4 && LR == 256) || (UP8_COLS == 8 && UP8_BLOCKS == 256 && (UP8_BLOCKS % 4) == 0), "sm120 BF16TC up geometry");
        struct Ep {
            float p_kh[2][8][HC][UP8_COLS];    // 2,048 B
            float s_mix[T][UP8_COLS];          // <= 256 B
        };
        union alignas(16) UpSmem {
            alignas(16) uint32_t s_w[4][16][32];   // 8,192 B (4 warps x 16 rows x 64 BF16, XOR-swizzled)
            Ep ep;                                 // <= 2,304 B
        };
        static_assert(sizeof(Ep) <= sizeof(UpSmem::s_w), "sm120 up epilogue exceeds s_w");
        __shared__ alignas(16) uint16_t lo_bf[T][LR];
        __shared__ float rsS[T][HC];
        __shared__ UpSmem u;

        const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
        const int d0 = blockIdx.x * UP8_COLS;
        const int pair = warp & 1;
        const int kh = warp >> 1;
        const int c0 = pair * 2;
        const int c1 = c0 + 1;
        const int g = lane >> 2;
        const int tig = lane & 3;
        const int t0 = 2 * tig;
        const int t1 = t0 + 1;
        const int ld_r = lane >> 3;
        const int ld_v = lane & 7;
        constexpr int K_HALF = LR / 2;   // 128 BF16 per warp (two 64-BF16 stages)
        const int k_warp = kh * K_HALF;

        const uint16_t* __restrict__ w_up0 = m_.a[0].w_up;
        const uint16_t* __restrict__ w_c0 = w_up0 + (size_t) (c0 * N + d0) * LR + k_warp;
        const uint16_t* __restrict__ w_c1 = w_up0 + (size_t) (c1 * N + d0) * LR + k_warp;

        // Prefetch stage-0 weights BEFORE pdl_wait() and lo_bf staging.
        uint4 pref[4];
        pref[0] = ldg_v4(reinterpret_cast<const uint4*>(w_c0 + (size_t) (0 + ld_r) * LR) + ld_v);
        pref[1] = ldg_v4(reinterpret_cast<const uint4*>(w_c0 + (size_t) (4 + ld_r) * LR) + ld_v);
        pref[2] = ldg_v4(reinterpret_cast<const uint4*>(w_c1 + (size_t) (0 + ld_r) * LR) + ld_v);
        pref[3] = ldg_v4(reinterpret_cast<const uint4*>(w_c1 + (size_t) (4 + ld_r) * LR) + ld_v);

        if constexpr (PDL) pdl_wait();
        const GrMulti& m = m_;

        if (t < T * HC) {
            const int k = t / HC, sc = t - k * HC;
            rsS[k][sc] = m.a[k].rs[sc];
        }
        for (int i = t; i < T * LR; i += 128) {
            const int k = i >> 8, r = i & 255;
            lo_bf[k][r] = __bfloat16_as_ushort(__float2bfloat16_rn(m.a[k].lo[r]));
        }
        __syncthreads();

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int stg = 0; stg < K_HALF; stg += 64) {
#pragma unroll
            for (int ri = 0; ri < 4; ++ri) {
                const int sr = ri * 4 + ld_r;
                const int sv = ld_v ^ (sr & 7);
                *reinterpret_cast<uint4*>(&u.s_w[warp][sr][sv * 4]) = pref[ri];
            }
            __syncwarp();
            if (stg + 64 < K_HALF) {
                const uint16_t* __restrict__ wn0 = w_c0 + (stg + 64);
                const uint16_t* __restrict__ wn1 = w_c1 + (stg + 64);
                pref[0] = ldg_v4(reinterpret_cast<const uint4*>(wn0 + (size_t) (0 + ld_r) * LR) + ld_v);
                pref[1] = ldg_v4(reinterpret_cast<const uint4*>(wn0 + (size_t) (4 + ld_r) * LR) + ld_v);
                pref[2] = ldg_v4(reinterpret_cast<const uint4*>(wn1 + (size_t) (0 + ld_r) * LR) + ld_v);
                pref[3] = ldg_v4(reinterpret_cast<const uint4*>(wn1 + (size_t) (4 + ld_r) * LR) + ld_v);
            }
#pragma unroll
            for (int ko = 0; ko < 64; ko += 16) {
                const int u_vec = ko >> 3;
                const int v0 = (u_vec ^ g) * 4 + tig;
                const int v1 = ((u_vec + 1) ^ g) * 4 + tig;
                const int k = k_warp + stg + ko;
                const uint32_t a0 = u.s_w[warp][g][v0];
                const uint32_t a1 = u.s_w[warp][8 + g][v0];
                const uint32_t a2 = u.s_w[warp][g][v1];
                const uint32_t a3 = u.s_w[warp][8 + g][v1];
                const uint32_t b0 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_bf[g][k + 2 * tig]) : 0u;
                const uint32_t b1 = (g < T) ? *reinterpret_cast<const uint32_t*>(&lo_bf[g][k + 8 + 2 * tig]) : 0u;
                gr_mma_bf16_m16n8k16(acc, a0, a1, a2, a3, b0, b1);
            }
            if (stg + 64 < K_HALF) __syncwarp();
        }
        __syncthreads();   // all 4 warps finished reading u.s_w before writing u.ep

        if (t0 < T) { u.ep.p_kh[kh][t0][c0][g] = acc[0]; u.ep.p_kh[kh][t0][c1][g] = acc[2]; }
        if (t1 < T) { u.ep.p_kh[kh][t1][c0][g] = acc[1]; u.ep.p_kh[kh][t1][c1][g] = acc[3]; }
        __syncthreads();

        // Coalesced 1-warp-per-token epilogue (4 streams x 8 cols = 32 lanes, warp-shuffle HC reduction).
        for (int tk = warp; tk < T; tk += 4) {
            const int sc = lane >> 3;
            const int dd = lane & 7;
            const int r_idx = sc * N + d0 + dd;
            const float dot = u.ep.p_kh[0][tk][sc][dd] + u.ep.p_kh[1][tk][sc][dd];
            const FusedGrArgs& a = m.a[tk];
            float rv = a.R[r_idx];
            if (a.apply) {
                const float gw = 2.0f * sigmoidf_(a.inj_prev[sc] / (float) HC);
                rv = fmaf(a.bo_prev[d0 + dd], gw, rv);
                a.R_out[r_idx] = rv;
            }
            const float g0 = (rv * a.w_norm[r_idx] * rsS[tk][sc]) * sigmoidf_(dot);
            const float g1 = __shfl_down_sync(0xffffffffu, g0, 8);
            const float g2 = __shfl_down_sync(0xffffffffu, g0, 16);
            const float g3 = __shfl_down_sync(0xffffffffu, g0, 24);
            if (sc == 0) {
                float sum = 0.0f;
                sum += g0; sum += g1; sum += g2; sum += g3;
                const float mv = sum / (float) HC;
                a.mixed[d0 + dd] = mv;
                if constexpr (USE_CLUSTER) u.ep.s_mix[tk][dd] = mv;
            }
        }

        if constexpr (PDL) pdl_trigger();
        if constexpr (USE_CLUSTER) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
            gr_cl_arrive();
            gr_cl_wait();
            const unsigned rank = gr_cl_rank();
            float xi0 = 0.0f, xi1 = 0.0f;
            if (rank == 0u) {
                const unsigned sr = (unsigned) (lane >> 3);
                const int dd = lane & 7;
                if (warp < T) {
                    const float* pm = (sr == 0u) ? &u.ep.s_mix[warp][0] : gr_cl_map(&u.ep.s_mix[warp][0], sr);
                    xi0 = pm[dd];
                }
                if constexpr (T > 4) {
                    if (warp + 4 < T) {
                        const float* pm = (sr == 0u) ? &u.ep.s_mix[warp + 4][0] : gr_cl_map(&u.ep.s_mix[warp + 4][0], sr);
                        xi1 = pm[dd];
                    }
                }
            }
            gr_cl_arrive();
            gr_cl_wait();
            if (rank == 0u) {
                auto quant_store = [&](int tok_i, float xi) {
                    float amax = fabsf(xi), sum = xi;
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
#pragma unroll
                    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
                    const float d = q8_1_finite(q81_div(amax, 127.0f));
                    const int8_t q = q8_1_quant(xi, d, amax);
                    GrQ81* y = reinterpret_cast<GrQ81*>(m.a[tok_i].q8_mixed) + (d0 / 32);
                    y->qs[lane] = q;
                    if (lane == 0) y->ds = q8_1_ds(d, sum);
                };
                if (warp < T) quant_store(warp, xi0);
                if constexpr (T > 4) {
                    if (warp + 4 < T) quant_store(warp + 4, xi1);
                }
            }
#else
            __trap();   // guarded on host by binaryVersion >= 90 && ptxVersion >= 90
#endif
        } else {
            if (m.a[0].q8_mixed != nullptr) gr_q8_tail_n_4w<4>(m, d0);
        }
    } else {
        (void) m_;
    }
#else
    (void) m_;
#endif
}

template <int T, bool PDL>
static bool hc_bf16tc_sm120_up_cluster_ok() {
    static std::atomic<int> ok[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int cur = ok[dev].load(std::memory_order_acquire);
    if (cur == 0) {
        cudaStreamCaptureMode prev_mode = cudaStreamCaptureModeRelaxed;
        const bool swapped = (cudaThreadExchangeStreamCaptureMode(&prev_mode) == cudaSuccess);
        int major = 0, clusters = 0;
        cudaFuncAttributes fa{};
        cudaLaunchConfig_t probe{};
        cudaLaunchAttribute pat[1];
        pat[0].id = cudaLaunchAttributeClusterDimension;
        pat[0].val.clusterDim.x = 4;
        pat[0].val.clusterDim.y = 1;
        pat[0].val.clusterDim.z = 1;
        probe.gridDim = dim3(UP8_BLOCKS, 1, 1);
        probe.blockDim = dim3(128, 1, 1);
        probe.dynamicSmemBytes = 0;
        probe.attrs = pat;
        probe.numAttrs = 1;
        const bool good = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          strata::cc_major_of(major) >= 9 &&
                          cudaFuncGetAttributes(&fa, gr_up_bf16_tc_sm120_kernel<T, true, PDL>) == cudaSuccess &&
                          fa.ptxVersion >= 90 && fa.binaryVersion >= 90 &&
                          cudaOccupancyMaxActiveClusters(&clusters, gr_up_bf16_tc_sm120_kernel<T, true, PDL>,
                                                         &probe) == cudaSuccess &&
                          clusters >= 1;
        if (!good) (void) cudaGetLastError();
        if (swapped) (void) cudaThreadExchangeStreamCaptureMode(&prev_mode);
        cur = good ? 1 : -1;
        ok[dev].store(cur, std::memory_order_release);
    }
    return cur > 0;
}

template <int T, bool PDL>
static void launch_bf16tc_sm120_up(const GrMulti& m, cudaStream_t st, bool use_cluster) {
    if (use_cluster && m.a[0].q8_mixed != nullptr && (UP8_BLOCKS % 4 == 0) &&
        hc_bf16tc_sm120_up_cluster_ok<T, PDL>()) {
        cudaLaunchConfig_t cfg{};
        cudaLaunchAttribute at[2];
        int n_attr = 0;
        at[n_attr].id = cudaLaunchAttributeClusterDimension;
        at[n_attr].val.clusterDim.x = 4;
        at[n_attr].val.clusterDim.y = 1;
        at[n_attr].val.clusterDim.z = 1;
        ++n_attr;
        if constexpr (PDL) {
            if (pdl_scope() && pdl_launch_ok((const void*) gr_up_bf16_tc_sm120_kernel<T, true, PDL>, st)) {
                at[n_attr].id = cudaLaunchAttributeProgrammaticStreamSerialization;
                at[n_attr].val.programmaticStreamSerializationAllowed = 1;
                ++n_attr;
            }
        }
        cfg.gridDim = dim3(UP8_BLOCKS, 1, 1);
        cfg.blockDim = dim3(128, 1, 1);
        cfg.dynamicSmemBytes = 0;
        cfg.stream = st;
        cfg.attrs = at;
        cfg.numAttrs = n_attr;
        if (cudaLaunchKernelEx(&cfg, gr_up_bf16_tc_sm120_kernel<T, true, PDL>, m) == cudaSuccess) {
            return;
        }
        (void) cudaGetLastError();
    }
    if constexpr (PDL) {
        launch_pdl(gr_up_bf16_tc_sm120_kernel<T, false, true>, dim3(UP8_BLOCKS), dim3(128), 0, st, m);
    } else {
        gr_up_bf16_tc_sm120_kernel<T, false, false><<<UP8_BLOCKS, 128, 0, st>>>(m);
    }
}
#endif

template <int T>
static void launch_bf16tc_native_t(const GrMulti& m, float* part, float* ssg, cudaStream_t st,
                                   unsigned long long* stamp_buf, int stamp_i0) {
    const bool pdl = hc_bf16tc_pdl_on();
#if !defined(__HIPCC__)
    const int sm120_mode = hc_bf16tc_sm120_mode();
    if (sm120_mode > 0) {
        if (unsigned* done_cnt = hc_bf16tc_fuse_done_ptr(st)) {
            record_hc_bf16tc_sm120_dispatch(sm120_mode);
            const bool use_cl = (sm120_mode == 1);
            const bool sm120_pdl = pdl || pdl_scope();
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
            if (sm120_pdl) {
                launch_pdl(gr_down_bf16_tc_fuse_red_kernel<T, true>, dim3(BF_RG64 + 1, BF_NKC), dim3(THREADS),
                           0, st, m, part, ssg, done_cnt);
            } else {
                gr_down_bf16_tc_fuse_red_kernel<T, false><<<dim3(BF_RG64 + 1, BF_NKC), THREADS, 0, st>>>(
                    m, part, ssg, done_cnt);
            }
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
            if (sm120_pdl) {
                launch_bf16tc_sm120_up<T, true>(m, st, use_cl);
            } else {
                launch_bf16tc_sm120_up<T, false>(m, st, use_cl);
            }
            return;
        }
    }
    if (hc_bf16tc_fuse_red_on()) {
        if (unsigned* done_cnt = hc_bf16tc_fuse_done_ptr(st)) {
            if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
            if (pdl) {
                launch_pdl(gr_down_bf16_tc_fuse_red_kernel<T, true>, dim3(BF_RG64 + 1, BF_NKC), dim3(THREADS), 0, st,
                           m, part, ssg, done_cnt);
                if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
                launch_pdl(gr_up_bf16_tc_pdl_kernel<T>, dim3(UPM_BLOCKS), dim3(THREADS), 0, st, m);
            } else {
                gr_down_bf16_tc_fuse_red_kernel<T, false><<<dim3(BF_RG64 + 1, BF_NKC), THREADS, 0, st>>>(
                    m, part, ssg, done_cnt);
                if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
                gr_up_bf16_tc_native_kernel<T><<<UPM_BLOCKS, THREADS, 0, st>>>(m);
            }
            return;
        }
    }
#endif
    if (pdl) {
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
        launch_pdl(gr_down_bf16_tc_pdl_kernel<T>, dim3(BF_RG64 + 1, BF_NKC), dim3(THREADS), 0, st, m, part, ssg);
        launch_pdl(gr_part_reduce_bf16_pdl_kernel<T>, dim3(T), dim3(THREADS), 0, st, m, part, ssg);
        if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
        launch_pdl(gr_up_bf16_tc_pdl_kernel<T>, dim3(UPM_BLOCKS), dim3(THREADS), 0, st, m);
        return;
    }
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0, (void*) st);
    gr_down_bf16_tc_native_kernel<T><<<dim3(BF_RG64 + 1, BF_NKC), THREADS, 0, st>>>(m, part, ssg);
    gr_part_reduce_bf16_kernel<T><<<T, THREADS, 0, st>>>(m, part, ssg);
    if (stamp_buf) gpu_stamp(stamp_buf, stamp_i0 + 1, (void*) st);
    gr_up_bf16_tc_native_kernel<T><<<UPM_BLOCKS, THREADS, 0, st>>>(m);
}

static void launch_bf16tc_native(const GrMulti& m, float* xn_scratch, cudaStream_t st,
                                 unsigned long long* stamp_buf, int stamp_i0) {
    float* part = xn_scratch;
    float* ssg = xn_scratch + (size_t) m.T * BF_NKC * PR;
    strata::dispatch::kernel(strata::dispatch::kHc, 40, 0, N, LR, m.T);
    switch (m.T) {
        case 1: launch_bf16tc_native_t<1>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 2: launch_bf16tc_native_t<2>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 3: launch_bf16tc_native_t<3>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 4: launch_bf16tc_native_t<4>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 5: launch_bf16tc_native_t<5>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 6: launch_bf16tc_native_t<6>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        case 7: launch_bf16tc_native_t<7>(m, part, ssg, st, stamp_buf, stamp_i0); break;
        default: launch_bf16tc_native_t<8>(m, part, ssg, st, stamp_buf, stamp_i0); break;
    }
}

