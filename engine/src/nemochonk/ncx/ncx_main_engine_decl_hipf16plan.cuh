// ncx: ncx_main_engine_decl_hipf16plan.cuh - part 04 of the ncx_main split. Hipf16plan

#pragma once

    size_t trunk_f32_floats = 0;
    bf16* trunk_f32_scratch(int N, int K, int M) {
#if !defined(STRATA_USE_HIP)
        static const bool trunk_f32_on = std::getenv("NCX_TRUNK_F32") && std::atoi(std::getenv("NCX_TRUNK_F32")) != 0;
        if (!trunk_f32_on || M <= 8 || bf16_f32_stream == nullptr || st != bf16_f32_stream) return nullptr;
        const size_t need = (size_t)N * K + (size_t)M * ((size_t)K + N);  // w_f32 + a_f32 + c_f32, as in nc_bf16_linear
        if (need > trunk_f32_floats) {
            float* p = nullptr;
            if (cudaMalloc((void**)&p, need * sizeof(float)) != cudaSuccess) { (void)cudaGetLastError(); return nullptr; }
            cudaFree(d_trunk_f32);
            d_trunk_f32 = p;
            trunk_f32_floats = need;
        }
        return reinterpret_cast<bf16*>(d_trunk_f32);
#else
        (void)N; (void)K; (void)M;
        return nullptr;
#endif
    }
#if defined(STRATA_USE_HIP)
    // Race-free scratch placement inside [xs.h, xs.h + h_cap*4): carves aligned a16[Mt*K] and c16[Mt*nsl]
    // strictly disjoint from both full input [x, x + M*K*2) and full output [y, y + M*y_ld*y_elem_bytes) so
    // aliased buffers (d_dense_inter, d_shared_inter, d_gdp_fused, d_dsa_*) never race with a16/c16 (#12600).
    // Picking the largest free segment keeps a16 invariant across gdp_in_f16() projections (a16_ready=true).
    struct HipF16Plan {
        __half* a16 = nullptr;
        __half* c16 = nullptr;
        int nsl = 0;
    };
    HipF16Plan hip_f16_place(const void* x, const void* y, int M, int N, int y_ld, int K, size_t y_elem_bytes, int M_tile) const {
        HipF16Plan plan{};
        if (!xs.h || M <= 0 || N <= 0 || y_ld <= 0 || K <= 0) return plan;
        const int Mt = (M_tile > 0 && M_tile < M) ? M_tile : M;
        const size_t h_cap = (size_t)Tcap * TOPK * IDIM;
        const uintptr_t h_lo = reinterpret_cast<uintptr_t>(xs.h);
        const uintptr_t h_hi = h_lo + h_cap * sizeof(float);
        const size_t a16_bytes = (((size_t)Mt * (size_t)K * sizeof(__half)) + 255u) & ~(size_t)255u;
        auto align_up = [](uintptr_t p) -> uintptr_t { return (p + 255u) & ~(uintptr_t)255u; };
        auto align_dn = [](uintptr_t p) -> uintptr_t { return p & ~(uintptr_t)255u; };

        struct Seg { uintptr_t lo, hi; };
        Seg segs[4] = {{h_lo, h_hi}};
        int nseg = 1;
        auto subtract = [&](const void* ptr, size_t bytes) {
            if (!ptr || bytes == 0) return;
            const uintptr_t flo = reinterpret_cast<uintptr_t>(ptr);
            const uintptr_t fhi = flo + bytes;
            Seg nxt[4];
            int nn = 0;
            for (int i = 0; i < nseg; ++i) {
                if (fhi <= segs[i].lo || flo >= segs[i].hi) {
                    if (nn < 4) nxt[nn++] = segs[i];
                } else {
                    if (flo > segs[i].lo && nn < 4) nxt[nn++] = {segs[i].lo, flo};
                    if (fhi < segs[i].hi && nn < 4) nxt[nn++] = {fhi, segs[i].hi};
                }
            }
            nseg = nn;
            for (int i = 0; i < nn; ++i) segs[i] = nxt[i];
        };
        const uintptr_t mix_lo = reinterpret_cast<uintptr_t>(d_gdp_fused);
        const uintptr_t gdp_hi = d_gdp_onorm ? (reinterpret_cast<uintptr_t>(d_gdp_onorm) + (size_t)Tcap * DG * sizeof(bf16)) : mix_lo;
        const uintptr_t dsa_hi = d_split_ml ? (reinterpret_cast<uintptr_t>(d_split_ml) + split_slots_cap * ATT_HEADS * 2u * sizeof(float)) : mix_lo;
        const uintptr_t mix_hi = std::min(h_hi, std::max(gdp_hi, dsa_hi));
        const uintptr_t x_lo = reinterpret_cast<uintptr_t>(x);
        const uintptr_t y_lo = reinterpret_cast<uintptr_t>(y);
        if (d_gdp_fused && mix_lo >= h_lo && mix_lo < mix_hi &&
            ((x_lo >= mix_lo && x_lo < mix_hi) || (y_lo >= mix_lo && y_lo < mix_hi))) {
            // Mixer GEMM (GDP or DSA): preserve all live aliased mixer intermediates (d_dsa_*, d_idx_*, d_gdp_*).
            subtract(reinterpret_cast<const void*>(mix_lo), (size_t)(mix_hi - mix_lo));
        }
        subtract(y, (size_t)M * (size_t)y_ld * y_elem_bytes);
        subtract(x, (size_t)M * (size_t)K * sizeof(bf16));

        uintptr_t best_lo = 0;
        size_t best_len = 0;
        for (int i = 0; i < nseg; ++i) {
            const uintptr_t s0 = align_up(segs[i].lo), s1 = align_dn(segs[i].hi);
            if (s1 > s0 && (size_t)(s1 - s0) >= a16_bytes) {
                const size_t c_len = (size_t)(s1 - s0) - a16_bytes;
                if (c_len > best_len) { best_lo = s0; best_len = c_len; }
            }
        }
        const int nsl = (int)std::min<size_t>((size_t)N, ((best_len / sizeof(__half)) / (size_t)Mt) & ~(size_t)7u);
        if (nsl > 0) {
            plan.a16 = reinterpret_cast<__half*>(best_lo);
            plan.c16 = reinterpret_cast<__half*>(best_lo + a16_bytes);
            plan.nsl = nsl;
        }
        return plan;
    }
    // RDNA2 rocBLAS/Tensile hits a performance cliff on FP16 GEMM when K > 4096 and M > 2048
    // (e.g. dense_ffn W2: N=3072, M=4096, K=12288). Tiling M <= 2048 stays on the fast fdot2 path,
    // halves a16 + c16 scratch, and preserves exact single-pass FP32 K-accumulation (beta = 0).
    static int hip_f16_m_step(int M, int K) { return (K > 4096 && M > 2048) ? 2048 : M; }
#endif
    // ld_y / y_off write the N outputs into columns [y_off, y_off + N) of a row-major [M, ld_y] matrix; a16_ready: a16 already holds x as FP16 (RDNA2 fast path only)
    void bf16_linear(const bf16* x, const bf16* w, bf16* y, int M, int N, int K, int ld_y = 0, int y_off = 0, bool a16_ready = false) {
        // E9: keep wide verify windows (T = 9..32) 0-ULP bit-identical to T = 1 row-invariant GEMV.
        if (record_hist && M > 8) {
            for (int r0 = 0; r0 < M; r0 += 8) {
                const int mm = std::min(8, M - r0);
                bf16_linear(x + (size_t)r0 * K, w, y + (size_t)r0 * N, mm, N, K);
            }
            return;
        }
#if defined(STRATA_USE_HIP)
        static const bool hip_f16_bf = !(std::getenv("NCX_F16_TRUNK") && std::atoi(std::getenv("NCX_F16_TRUNK")) == 0);
        if (hip_f16_bf && w != d_wscratch && arch.cls == ncx::ArchClass::RDNA2 && M > 8 && M <= Tcap && xs.h && (K & 7) == 0 && (size_t)N * (size_t)K <= wscratch_elems) {
            if (!d_wscratch) d_wscratch = dalloc<bf16>(std::max<size_t>(wscratch_elems, (size_t)N * (size_t)K));
            const int out_ld = ld_y > 0 ? ld_y : N;
            const int m_step = hip_f16_m_step(M, K);
            const HipF16Plan pl = hip_f16_place(x, y, M, N, out_ld, K, sizeof(bf16), m_step);
            if (pl.nsl > 0) {
                __half* w16 = reinterpret_cast<__half*>(d_wscratch);
                ncx::launch_bf16_to_h(w, w16, (size_t)N * (size_t)K, st);
                cublasSetStream(cb, st);
                const float one = 1.0f, zero = 0.0f;
                for (int m0 = 0; m0 < M; m0 += m_step) {
                    const int mm = std::min(m_step, M - m0);
                    if (!a16_ready || m_step < M) ncx::launch_bf16_to_h(x + (size_t)m0 * (size_t)K, pl.a16, (size_t)mm * (size_t)K, st);
                    for (int n0 = 0; n0 < N; n0 += pl.nsl) {
                        const int nn = std::min(pl.nsl, N - n0);
                        const cublasStatus_t s = cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, nn, mm, K, &one, w16 + (size_t)n0 * K, CUDA_R_16F, K, pl.a16, CUDA_R_16F, K, &zero,
                                                              pl.c16, CUDA_R_16F, nn, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                        if (s != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "[ncx] fp16 bf16_linear GEMM failed (%d)\n", (int)s); std::exit(2); }
                        ncx::launch_slice_out_h_bf16(pl.c16, mm, nn, out_ld, y_off + n0, y + (size_t)m0 * (size_t)out_ld, st);
                    }
                }
                return;
            }
        }
#else
        (void)ld_y; (void)y_off; (void)a16_ready;
        if (prefill_lt && M > 8) return prefill_projection(x, w, y, CUDA_R_16BF, M, N, K);
#endif
        bf16* sc = bf16_f32_scratch(w, M, N, K, true);
        nc_bf16_linear(cb, x, w, y, M, N, K, st, sc ? sc : trunk_f32_scratch(N, K, M));
    }
    void bf16_linear(const bf16* x, const bf16* w, float* y, int M, int N, int K) {
        if (record_hist && M > 8) {
            for (int r0 = 0; r0 < M; r0 += 8) {
                const int mm = std::min(8, M - r0);
                bf16_linear(x + (size_t)r0 * K, w, y + (size_t)r0 * N, mm, N, K);
            }
            return;
        }
#if !defined(STRATA_USE_HIP)
        if (prefill_lt && M > 8) return prefill_projection(x, w, y, CUDA_R_32F, M, N, K);
#endif
        nc_bf16_linear_f32(cb, x, w, y, M, N, K, st, bf16_f32_scratch(w, M, N, K, false));
    }

    // sp-pp-old: sm_70 / sm_75 have no BF16 / TF32 tensor cores and nc_bf16_linear without its sm_75 scratch loops 4-row GEMVs over the whole weight
    // matrix. Prefill rows (M > 8) of the trunk run on FP16 tensor cores instead: weights dequantised to FP16, activations bf16 -> fp16, FP32 accumulate.
    bool f16tc = false;             // NVIDIA sm_70 / sm_75, NCX_F16_TRUNK=0 turns it off
    __half* d_a16 = nullptr;        // [Tmax, 12288] activation rows as FP16
    float* d_c32 = nullptr;         // GEMM tile of the output (FP32), sliced over N when M * N does not fit
    size_t c32_elems = 0;
    bool trunk_f16(const QLin& w, const bf16* x, int M, bf16* yb, float* yf, void* wscr, int ld_y = 0, int y_off = 0, bool a16_ready = false) {
#if defined(STRATA_USE_HIP)
        static const bool hip_f16_on = !(std::getenv("NCX_F16_TRUNK") && std::atoi(std::getenv("NCX_F16_TRUNK")) == 0);
        if (!hip_f16_on || arch.cls != ncx::ArchClass::RDNA2 || !w.is_iq() || !xs.h || !wscr || M <= 8 || M > Tcap || (w.K & 7)) return false;
        const int out_ld = ld_y > 0 ? ld_y : w.N;
        const void* y_ptr = yb ? static_cast<const void*>(yb) : static_cast<const void*>(yf);
        const size_t y_eb = yb ? sizeof(bf16) : sizeof(float);
        const int m_step = hip_f16_m_step(M, w.K);
        const HipF16Plan pl = hip_f16_place(x, y_ptr, M, w.N, out_ld, w.K, y_eb, m_step);
        if (pl.nsl <= 0) return false;
        __half* w16 = reinterpret_cast<__half*>(wscr);
        ncx::launch_decode_iq_h(w.code, w.raw, w.N, w.K, w16, st);
        cublasSetStream(cb, st);
        const float one = 1.0f, zero = 0.0f;
        for (int m0 = 0; m0 < M; m0 += m_step) {
            const int mm = std::min(m_step, M - m0);
            if (!a16_ready || m_step < M) ncx::launch_bf16_to_h(x + (size_t)m0 * (size_t)w.K, pl.a16, (size_t)mm * (size_t)w.K, st);
            for (int n0 = 0; n0 < w.N; n0 += pl.nsl) {
                const int nn = std::min(pl.nsl, w.N - n0);
                const cublasStatus_t s = cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, nn, mm, w.K, &one, w16 + (size_t)n0 * w.K, CUDA_R_16F, w.K, pl.a16, CUDA_R_16F, w.K, &zero,
                                                      pl.c16, CUDA_R_16F, nn, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                if (s != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "[ncx] fp16 trunk GEMM failed (%d)\n", (int)s); std::exit(2); }
                if (yb) ncx::launch_slice_out_h_bf16(pl.c16, mm, nn, out_ld, y_off + n0, yb + (size_t)m0 * (size_t)out_ld, st);
                else ncx::launch_slice_out_h_f32(pl.c16, mm, nn, out_ld, y_off + n0, yf + (size_t)m0 * (size_t)out_ld, st);
            }
        }
        return true;
#else
        (void)ld_y; (void)y_off; (void)a16_ready;
        __half* a16 = xs.a ? reinterpret_cast<__half*>(xs.a) : d_a16;
        float* c32 = xs.h ? xs.h : d_c32;
        const size_t c32_cap = (xs.h ? (size_t)Tcap * TOPK * IDIM : c32_elems);
        if (!f16tc || !a16 || !c32 || !wscr || M > Tcap || w.K > 12288 || (w.K & 7)) return false;
        __half* w16 = reinterpret_cast<__half*>(wscr);
        if (w.is_iq()) ncx::launch_decode_iq_h(w.code, w.raw, w.N, w.K, w16, st);
        else if (w.is_qsub()) ncx::launch_dequant_qsub_h(w.code, w.raw, w.hi, w.sd, w.su, w.N, w.K, w.fwht, w16, st);
        else ncx::launch_dequant_q8_h(w.q, w.sc, w.N, w.K, w.fwht, w16, st);
        ncx::launch_bf16_to_h(x, a16, (size_t)M * w.K, st);
        cublasSetStream(cb, st);
        const float one = 1.0f, zero = 0.0f;
        const int nsl = (int)std::min<size_t>((size_t)w.N, (c32_cap / (size_t)M) & ~(size_t)7);
        for (int n0 = 0; n0 < w.N; n0 += nsl) {
            const int nn = std::min(nsl, w.N - n0);
            const cublasStatus_t s = cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, nn, M, w.K, &one, w16 + (size_t)n0 * w.K, CUDA_R_16F, w.K, a16, CUDA_R_16F, w.K, &zero,
                                                  c32, CUDA_R_32F, nn, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (s != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "[ncx] fp16 trunk GEMM failed (%d)\n", (int)s); std::exit(2); }
            if (yb) ncx::launch_slice_out_bf16(c32, M, nn, w.N, n0, yb, st);
            else ncx::launch_slice_out_f32(c32, M, nn, w.N, n0, yf, st);
        }
        return true;
#endif
    }
    // RDNA2 prefill of a split GDP input projection (q, k, v, gate IQ + decay, beta BF16): x goes to FP16 once and each projection is written straight
    // into its columns of the [T, GDP_FUSED] row, so the six separate outputs and the pack launch are not needed.
    bool gdp_in_f16(const Gdp& g, bf16* dst, int T) {
#if defined(STRATA_USE_HIP)
        static const bool f16_on = !(std::getenv("NCX_F16_TRUNK") && std::atoi(std::getenv("NCX_F16_TRUNK")) == 0);
        if (!f16_on || record_hist || arch.cls != ncx::ArchClass::RDNA2 || T <= 8 || T > Tcap || !xs.h || (H & 7)) return false;
        const QLin* p = g.w_in_parts;
        for (int i = 0; i < 4; ++i) if (!p[i].is_iq()) return false;
        if (!p[4].bf || !p[5].bf || (size_t)DB * H > wscratch_elems) return false;
        size_t need = 0;
        for (int i = 0; i < 4; ++i) need = std::max(need, (size_t)p[i].N * (size_t)p[i].K);
        if (need > wscratch_elems) return false;
        if (!d_wscratch) d_wscratch = dalloc<bf16>(std::max<size_t>(wscratch_elems, need));
        const int col[4] = {0, DQ, DQ + DK, DQ + DK + DV};
        if (!trunk_f16(p[0], d_normed, T, dst, nullptr, d_wscratch, GDP_FUSED, col[0], false)) return false;
        for (int i = 1; i < 4; ++i)
            if (!trunk_f16(p[i], d_normed, T, dst, nullptr, d_wscratch, GDP_FUSED, col[i], true)) return false;
        bf16_linear(d_normed, p[4].bf, dst, T, DD, H, GDP_FUSED, DQ + DK + DV + DG, true);
        bf16_linear(d_normed, p[5].bf, dst, T, DB, H, GDP_FUSED, DQ + DK + DV + DG + DD, true);
        return true;
#else
        (void)g; (void)dst; (void)T;
        return false;
#endif
    }
    // NCX_PP_TILE=1 (default ON on CUDA): reuse the PP workspace for oversized M via row tiling; same-stream launches serialize each tile.
    bool qlin_pp_tile(const QLin& w, const bf16* x, int M, bf16* y, bool act) {
        if (!pp_tile || w.bf || !use_pp || M < 9) return false;
        const int rows = ncx::pp_trunk_tile_rows(M, w.K);
        if (!rows) return false;
        for (int row0 = 0; row0 < M;) {
            const int m = std::min(rows, M - row0);
            if (w.is_qsub())
                ncx::launch_pp_gemm_qsub_bf16(w.code, w.raw, w.hi, w.sd, w.su, x + (size_t)row0 * w.K, m, w.N, w.K, w.fwht, act, CLAMP, y + (size_t)row0 * w.N, st);
            else
                ncx::launch_pp_gemm_bf16(w.q, w.sc, x + (size_t)row0 * w.K, m, w.N, w.K, w.fwht, act, CLAMP, y + (size_t)row0 * w.N, st);
            row0 += m;
        }
        return true;
    }
    // P18: direct INT8 prompt GEMM for GGUF IQ* shared trunk projections (eliminates BF16 dequant + cuBLAS/hipBLAS detour).
    // Uses existing d_wscratch (1.0625 * N * K bytes <= 2 * N * K bytes of BF16 scratch -> 0 extra VRAM).
    bool qlin_iq_int8(const QLin& w, const bf16* x, int M, bool act, bf16* y) {
        if (!iq_pp_int8 || M < 64 || (w.K % 256) != 0 || (w.N % 128) != 0) return false;
#if defined(STRATA_USE_HIP)
        if (!d_wscratch) d_wscratch = dalloc<bf16>(std::max<size_t>(wscratch_elems, (size_t)w.N * w.K));
        int8_t* wq = reinterpret_cast<int8_t*>(d_wscratch);
        const size_t sc_off = (((size_t)w.N * (size_t)w.K) + 255u) & ~size_t{255};
        float* wsc = reinterpret_cast<float*>(wq + sc_off);
        ncx::launch_decode_iq_to_q8_64(w.code, w.raw, w.N, w.K, wq, wsc, st);
        if (act) return ncx::launch_gemm_q8_wmma_act_bf16(wq, wsc, x, M, w.N, w.K, false, CLAMP, y, st);
        return ncx::launch_gemm_q8_wmma_bf16(wq, wsc, x, M, w.N, w.K, false, y, st);
#else
        if (!use_pp) return false;
        const int step = ncx::pp_trunk_ready(M, w.K) ? M : ncx::pp_trunk_tile_rows(M, w.K);
        if (step <= 0) return false;
        if (!d_wscratch) d_wscratch = dalloc<bf16>(std::max<size_t>(wscratch_elems, (size_t)w.N * w.K));
        int8_t* wq = reinterpret_cast<int8_t*>(d_wscratch);
        const size_t sc_off = (((size_t)w.N * (size_t)w.K) + 255u) & ~size_t{255};
        float* wsc = reinterpret_cast<float*>(wq + sc_off);
        ncx::launch_decode_iq_to_q8_64(w.code, w.raw, w.N, w.K, wq, wsc, st);
        for (int row0 = 0; row0 < M; row0 += step) {
            const int mc = std::min(step, M - row0);
            ncx::launch_pp_gemm_bf16(wq, wsc, x + (size_t)row0 * w.K, mc, w.N, w.K, false, act, CLAMP, y + (size_t)row0 * w.N, st);
        }
        return true;
#endif
    }
    // y[M,N] (bf16) = W x[M,K]
    void qlin(const QLin& w, const bf16* x, int M, bf16* y, bool x_prequant = false) {
        if (record_hist && M > 8) {
#if !defined(STRATA_USE_HIP)
            // E9: CUDA IQ trunk GEMV supports MT=16 single-pass weight reads (0-ULP bit-exact with M=1).
            if (w.is_iq() && !w.bf) {
                for (int r0 = 0; r0 < M; r0 += 16) {
                    const int mm = std::min(16, M - r0);
                    ncx::launch_gemv_iq_bf16(w.code, w.raw, x + (size_t)r0 * w.K, mm, w.N, w.K, false, CLAMP, y + (size_t)r0 * w.N, st);
                }
                return;
            }
#endif
            for (int r0 = 0; r0 < M; r0 += 8) {
                const int mm = std::min(8, M - r0);
                qlin(w, x + (size_t)r0 * w.K, mm, y + (size_t)r0 * w.N);
            }
            return;
        }
        if (w.bf) { bf16_linear(x, w.bf, y, M, w.N, w.K); return; }
        if (w.is_iq()) {
            if (M <= 8) {
                if (sm120_v3_trunk_on &&
                    ncx::sm120::v3_launch_iq_single_bf16(w.code, w.raw, x, M, w.N, w.K, false, CLAMP, y, st)) return;
                if (sm120_iq_single_on && (M == 1 || M == 4 || M == 8) &&
                    ncx::sm120::launch_iq_single_bf16(w.code, w.raw, x, M, w.N, w.K, false, CLAMP, y, st)) return;
                ncx::launch_gemv_iq_bf16(w.code, w.raw, x, M, w.N, w.K, false, CLAMP, y, st, x_prequant);
                return;
            }
            if (sm120_prefill_on && M >= 16 &&
                ncx::sm120::launch_prefill_dense_bf16(w.code, w.raw, x, M, w.N, w.K, false, CLAMP, y, st)) return;
            if (qlin_iq_int8(w, x, M, false, y)) return;
            if (!d_wscratch) d_wscratch = dalloc<bf16>(std::max<size_t>(wscratch_elems, (size_t)w.N * w.K));
            if (trunk_f16(w, x, M, y, nullptr, d_wscratch)) return;
            ncx::launch_decode_bf16(w.code, w.raw, w.N, w.K, false, nullptr, d_wscratch, st);
            bf16_linear(x, d_wscratch, y, M, w.N, w.K);
            return;
        }
        if (w.is_qsub()) {
            if (M <= 8) { ncx::launch_gemv_qsub_bf16(w.code, w.raw, w.hi, w.sd, w.su, x, M, w.N, w.K, w.fwht, false, CLAMP, y, st); return; }
            if (use_pp && M >= 9 && ncx::pp_trunk_ready(M, w.K)) { ncx::launch_pp_gemm_qsub_bf16(w.code, w.raw, w.hi, w.sd, w.su, x, M, w.N, w.K, w.fwht, false, CLAMP, y, st); return; }
            if (qlin_pp_tile(w, x, M, y, false)) return;
#if defined(STRATA_USE_HIP)
            if (w.code == ncx::C_S4_K && ncx::launch_gemm_q4_wmma_bf16(w.raw, w.sd, w.su, x, M, w.N, w.K, w.fwht, false, CLAMP, y, st)) return;
#endif
            if (!d_wscratch) d_wscratch = dalloc<bf16>(std::max<size_t>(wscratch_elems, (size_t)w.N * w.K));
            if (trunk_f16(w, x, M, y, nullptr, d_wscratch)) return;
            ncx::launch_dequant_qsub(w.code, w.raw, w.hi, w.sd, w.su, w.N, w.K, w.fwht, d_wscratch, st);
            bf16_linear(x, d_wscratch, y, M, w.N, w.K);
            return;
        }
        if (w.q && dp4a_ready(M, w.K)) {
            ncx::launch_pp_dp4a_gemm_bf16(w.q, w.sc, x, M, w.N, w.K, w.fwht, false, CLAMP, y, pp_dp4a_x16, d_wscratch, st);
            return;
        }
        if (use_pp && M >= 9 && ncx::pp_trunk_ready(M, w.K)) { ncx::launch_pp_gemm_bf16(w.q, w.sc, x, M, w.N, w.K, w.fwht, false, CLAMP, y, st); return; }
        if (qlin_pp_tile(w, x, M, y, false)) return;
        if (M <= 8 && ncx::gemv_dm_supported(w.K)) { ncx::launch_gemv_dm_bf16(w.q, w.sc, x, M, w.N, w.K, w.fwht, false, CLAMP, y, st); return; }
        if (M == 1 && use_fused && ncx::gemv_fused_supported(w.K)) { ncx::launch_gemv_q8f_bf16(w.q, w.sc, x, w.N, w.K, w.fwht, false, CLAMP, y, st); return; }
        if (M <= 8) {
            ncx::launch_xprep(x, M, w.K, w.fwht, d_xh, st);
            ncx::launch_gemv_q8_bf16(w.q, w.sc, d_xh, M, w.N, w.K, y, st);
        } else if (trunk_f16(w, x, M, y, nullptr, d_wscratch)) {
        } else {
#if defined(STRATA_USE_HIP)
            if (ncx::launch_gemm_q8_wmma_bf16(w.q, w.sc, x, M, w.N, w.K, w.fwht, y, st)) return;  // f16 WMMA straight from the int8 weights (no bf16 copy of the matrix)
#endif
            if (!d_wscratch) d_wscratch = dalloc<bf16>(std::max<size_t>(wscratch_elems, (size_t)w.N * w.K));
            ncx::launch_dequant_q8(w.q, w.sc, w.N, w.K, w.fwht, d_wscratch, st);
            bf16_linear(x, d_wscratch, y, M, w.N, w.K);
        }
    }
    // y = W relu2(x): the activation of the shared / dense expert middle layer fused into the GEMV when possible
    void qlin_act(const QLin& w, bf16* x, int M, bf16* y) {
        if (record_hist && M > 8) {
#if !defined(STRATA_USE_HIP)
            if (w.is_iq()) {
                for (int r0 = 0; r0 < M; r0 += 16) {
                    const int mm = std::min(16, M - r0);
                    ncx::launch_gemv_iq_bf16(w.code, w.raw, x + (size_t)r0 * w.K, mm, w.N, w.K, true, CLAMP, y + (size_t)r0 * w.N, st);
                }
                return;
            }
#endif
            for (int r0 = 0; r0 < M; r0 += 8) {
                const int mm = std::min(8, M - r0);
                qlin_act(w, x + (size_t)r0 * w.K, mm, y + (size_t)r0 * w.N);
            }
            return;
        }
        if (w.is_iq()) {
            if (M <= 8) {
                if (sm120_v3_trunk_on &&
                    ncx::sm120::v3_launch_iq_single_bf16(w.code, w.raw, x, M, w.N, w.K, true, CLAMP, y, st)) return;
                if (sm120_iq_single_on && (M == 1 || M == 4 || M == 8) &&
                    ncx::sm120::launch_iq_single_bf16(w.code, w.raw, x, M, w.N, w.K, true, CLAMP, y, st)) return;
                ncx::launch_gemv_iq_bf16(w.code, w.raw, x, M, w.N, w.K, true, CLAMP, y, st);
                return;
            }
            if (sm120_prefill_on && M >= 16 &&
                ncx::sm120::launch_prefill_dense_bf16(w.code, w.raw, x, M, w.N, w.K, true, CLAMP, y, st)) return;
            if (qlin_iq_int8(w, x, M, true, y)) return;
            nc_clamped_relu2_inplace(x, (int64_t)M * w.K, CLAMP, st);
            qlin(w, x, M, y);
            return;
        }
        if (w.is_qsub()) {
            if (M <= 8) { ncx::launch_gemv_qsub_bf16(w.code, w.raw, w.hi, w.sd, w.su, x, M, w.N, w.K, w.fwht, true, CLAMP, y, st); return; }
            if (use_pp && M >= 9 && ncx::pp_trunk_ready(M, w.K)) { ncx::launch_pp_gemm_qsub_bf16(w.code, w.raw, w.hi, w.sd, w.su, x, M, w.N, w.K, w.fwht, true, CLAMP, y, st); return; }
