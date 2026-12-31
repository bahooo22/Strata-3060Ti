// ncx: ncx_main_load.cuh - part 03 of the ncx_main split. Engine::load
            if (qlin_pp_tile(w, x, M, y, true)) return;
#if defined(STRATA_USE_HIP)
            if (w.code == ncx::C_S4_K && ncx::launch_gemm_q4_wmma_bf16(w.raw, w.sd, w.su, x, M, w.N, w.K, w.fwht, true, CLAMP, y, st)) return;
#endif
            nc_clamped_relu2_inplace(x, (int64_t)M * w.K, CLAMP, st);
            qlin(w, x, M, y);
            return;
        }
        if (w.q && dp4a_ready(M, w.K)) {
            ncx::launch_pp_dp4a_gemm_bf16(w.q, w.sc, x, M, w.N, w.K, w.fwht, true, CLAMP, y, pp_dp4a_x16, d_wscratch, st);
            return;
        }
        if (!w.bf && use_pp && M >= 9 && ncx::pp_trunk_ready(M, w.K)) { ncx::launch_pp_gemm_bf16(w.q, w.sc, x, M, w.N, w.K, w.fwht, true, CLAMP, y, st); return; }
        if (qlin_pp_tile(w, x, M, y, true)) return;
        if (!w.bf && M <= 8 && ncx::gemv_dm_supported(w.K)) { ncx::launch_gemv_dm_bf16(w.q, w.sc, x, M, w.N, w.K, w.fwht, true, CLAMP, y, st); return; }
        if (!w.bf && M == 1 && use_fused && ncx::gemv_fused_supported(w.K)) { ncx::launch_gemv_q8f_bf16(w.q, w.sc, x, w.N, w.K, w.fwht, true, CLAMP, y, st); return; }
        if (!w.bf && M >= 1 && M <= 8) {  // nc-fastmtp: window rows take the single-row GEMV's arithmetic (relu^2 in float, no bf16 round trip)
            ncx::launch_xprep_act(x, M, w.K, w.fwht, CLAMP, d_xh, st);
            ncx::launch_gemv_q8_bf16(w.q, w.sc, d_xh, M, w.N, w.K, y, st);
            return;
        }
#if defined(STRATA_USE_HIP)
        if (!w.bf && M > 8 && ncx::launch_gemm_q8_wmma_act_bf16(w.q, w.sc, x, M, w.N, w.K, w.fwht, CLAMP, y, st)) return;
#endif
        nc_clamped_relu2_inplace(x, (int64_t)M * w.K, CLAMP, st);
        qlin(w, x, M, y);
    }
    // sp-trunk: y = W [relu2] x, then the residual write of the wide streams (nc_wide_write). For one row the write is fused into the GEMV epilogue
    // (same per-element arithmetic, so the tokens are bit-identical); otherwise y goes to ybuf and nc_wide_write runs as before.
    // extra: optional second update row (the routed branch output), added to y in float.
    cudaStream_t stp = nullptr;  // sp-trunk: side stream of the L2 warm-up (next layer's weights are read while this layer's chain runs)
    cudaEvent_t ev_pf = nullptr, ev_pfj = nullptr;
    unsigned* d_pf_sink = nullptr;
    bool use_pf = false;
    int pf_blocks = 188;
    size_t pf_min = 0;
    int pf_mode = 0;
    bool pf_env_mode = false, pf_env_blocks = false;
    bool pf_pending = false;
    cudaEvent_t ev_rd = nullptr;  // the routed branch has read the wide streams (the mixer branch may update them)
    bool use_fuse2 = std::getenv("NCX_FUSE2") != nullptr && std::atoi(std::getenv("NCX_FUSE2")) != 0;  // fused route/up/epilogue kernels: off by default (tokens differ from the unfused path, gain < 1%)
    bool fuse_decode_ok(int T) const { return T == 1 && use_fuse2 && !sub_cb && !peer && !acfg.trunk_dp; }
    void qlin_write(const QLin& w, bf16* x, int T, bool act, const float* wp, const float* rp, bf16* ybuf, const bf16* extra, bool x_prequant = false) {
        if (!pack.is_gguf && !w.bf && !w.is_qsub() && !w.is_iq() && fuse_decode_ok(T) && use_fused && ncx::gemv_fused_supported(w.K) && w.N == H) {
            ncx::WrArgs wr;
            wr.streams = d_streams; wr.wp = wp; wr.rp = rp; wr.extra = extra; wr.mf = MAX_FORGET;
            ncx::launch_gemv_q8f_write(w.q, w.sc, x, w.N, w.K, w.fwht, act, CLAMP, wr, st);
            return;
        }
        if (act) qlin_act(w, x, T, ybuf); else qlin(w, x, T, ybuf, x_prequant);
        if (extra) nc_wide_write(d_streams, extra, ybuf, wp, rp, MAX_FORGET, T, H, R, st, pack.is_gguf);
        else nc_wide_write(d_streams, ybuf, nullptr, wp, rp, MAX_FORGET, T, H, R, st, pack.is_gguf);
    }
    // y[M,N] (float) = W relu2(x[M,K]): FP32 partial output for TP=2 column-sharded d_w2 / sh_w2
    void qlin_act_f32(const QLin& w, bf16* x, int M, float* y) {
        if (record_hist && M > 8) {
#if !defined(STRATA_USE_HIP)
            if (w.is_iq() && !w.bf) {
                for (int r0 = 0; r0 < M; r0 += 16) {
                    const int mm = std::min(16, M - r0);
                    ncx::launch_gemv_iq_f32(w.code, w.raw, x + (size_t)r0 * w.K, mm, w.N, w.K, y + (size_t)r0 * w.N, st, true, CLAMP);
                }
                return;
            }
#endif
            for (int r0 = 0; r0 < M; r0 += 8) {
                const int mm = std::min(8, M - r0);
                qlin_act_f32(w, x + (size_t)r0 * w.K, mm, y + (size_t)r0 * w.N);
            }
            return;
        }
        if (M <= 8) {
            if (w.bf) {
                nc_clamped_relu2_inplace(x, (int64_t)M * w.K, CLAMP, st);
                bf16_linear(x, w.bf, y, M, w.N, w.K);
                return;
            }
            if (w.is_iq()) {
                ncx::launch_gemv_iq_f32(w.code, w.raw, x, M, w.N, w.K, y, st, true, CLAMP);
                return;
            }
            if (w.is_qsub()) {
                ncx::launch_gemv_qsub_f32(w.code, w.raw, w.hi, w.sd, w.su, x, M, w.N, w.K, w.fwht, y, st, true, CLAMP);
                return;
            }
            if (ncx::gemv_dm_supported(w.K)) {
                ncx::launch_gemv_dm_f32(w.q, w.sc, x, M, w.N, w.K, w.fwht, y, st, true, CLAMP);
                return;
            }
            if (M == 1 && use_fused && ncx::gemv_fused_supported(w.K)) {
                ncx::launch_gemv_q8f_f32(w.q, w.sc, x, w.N, w.K, w.fwht, y, st, true, CLAMP);
                return;
            }
            ncx::launch_xprep_act(x, M, w.K, w.fwht, CLAMP, d_xh, st);
            ncx::launch_gemv_q8_f32(w.q, w.sc, d_xh, M, w.N, w.K, y, st);
            return;
        }
        nc_clamped_relu2_inplace(x, (int64_t)M * w.K, CLAMP, st);
        qlin_f32(w, x, M, y);
    }
    // y[M,N] (float) = W x[M,K]
    void qlin_f32(const QLin& w, const bf16* x, int M, float* y) {
        if (record_hist && M > 8) {
#if !defined(STRATA_USE_HIP)
            if (w.is_iq() && !w.bf) {
                for (int r0 = 0; r0 < M; r0 += 16) {
                    const int mm = std::min(16, M - r0);
                    ncx::launch_gemv_iq_f32(w.code, w.raw, x + (size_t)r0 * w.K, mm, w.N, w.K, y + (size_t)r0 * w.N, st);
                }
                return;
            }
#endif
            for (int r0 = 0; r0 < M; r0 += 8) {
                const int mm = std::min(8, M - r0);
                qlin_f32(w, x + (size_t)r0 * w.K, mm, y + (size_t)r0 * w.N);
            }
            return;
        }
        if (w.bf) { bf16_linear(x, w.bf, y, M, w.N, w.K); return; }
        if (w.is_iq()) {
            if (M <= 8) {
                if (sm120_v3_trunk_on &&
                    ncx::sm120::v3_launch_iq_single_f32(w.code, w.raw, x, M, w.N, w.K, y, st)) return;
                ncx::launch_gemv_iq_f32(w.code, w.raw, x, M, w.N, w.K, y, st);
                return;
            }
            constexpr int NCH = 32768;
            if (!d_lm_scratch) {
                if (cudaMalloc(&d_lm_scratch, (size_t)NCH * w.K * 2) != cudaSuccess ||
                    cudaMalloc(&d_lm_tmp, (size_t)std::max(M, logit_rows) * NCH * 4) != cudaSuccess) {
                    if (d_lm_scratch) { cudaFree(d_lm_scratch); d_lm_scratch = nullptr; }
                    if (d_lm_tmp) { cudaFree(d_lm_tmp); d_lm_tmp = nullptr; }
                    (void)cudaGetLastError();
                }
            }
            if (d_lm_scratch && d_lm_tmp) {
                const size_t rb = (size_t)ncx::matrix_bytes(w.code, 1, (uint64_t)w.K);
                for (int n0 = 0; n0 < w.N; n0 += NCH) {
                    const int nn = std::min(NCH, w.N - n0);
                    ncx::launch_decode_bf16(w.code, w.raw + (size_t)n0 * rb, nn, w.K, false, nullptr, d_lm_scratch, st);
                    bf16_linear(x, d_lm_scratch, d_lm_tmp, M, nn, w.K);
                    CK(cudaMemcpy2DAsync(y + n0, (size_t)w.N * 4, d_lm_tmp, (size_t)nn * 4, (size_t)nn * 4, (size_t)M, cudaMemcpyDeviceToDevice, st));
                }
            } else {
                for (int r0 = 0; r0 < M; r0 += 8) {
                    const int mm = std::min(8, M - r0);
                    ncx::launch_gemv_iq_f32(w.code, w.raw, x + (size_t)r0 * w.K, mm, w.N, w.K, y + (size_t)r0 * w.N, st);
                }
            }
            return;
        }
        if (w.is_qsub()) {
            if (M <= 8) { ncx::launch_gemv_qsub_f32(w.code, w.raw, w.hi, w.sd, w.su, x, M, w.N, w.K, w.fwht, y, st); return; }
            if (use_pp && M >= 9 && ncx::pp_trunk_ready(M, w.K)) { ncx::launch_pp_gemm_qsub_f32(w.code, w.raw, w.hi, w.sd, w.su, x, M, w.N, w.K, w.fwht, y, st); return; }
#if defined(STRATA_USE_HIP)
            if (w.code == ncx::C_S4_K && ncx::launch_gemm_q4_wmma_f32(w.raw, w.sd, w.su, x, M, w.N, w.K, w.fwht, y, st)) return;
            const bool sliced = true;
#else
            const bool sliced = !tier.full;
#endif
            if (sliced) {
                constexpr int NCH = 32768;
                if (!d_lm_scratch) {
                    if (cudaMalloc(&d_lm_scratch, (size_t)NCH * w.K * 2) != cudaSuccess ||
                        cudaMalloc(&d_lm_tmp, (size_t)std::max(M, logit_rows) * NCH * 4) != cudaSuccess) {
                        if (d_lm_scratch) { cudaFree(d_lm_scratch); d_lm_scratch = nullptr; }
                        if (d_lm_tmp) { cudaFree(d_lm_tmp); d_lm_tmp = nullptr; }
                        (void)cudaGetLastError();
                    }
                }
                if (d_lm_scratch && d_lm_tmp) {
                    for (int n0 = 0; n0 < w.N; n0 += NCH) {
                        const int nn = std::min(NCH, w.N - n0);
                        const uint8_t* rp = w.raw + (w.code == ncx::C_S3_K ? (size_t)n0 * (w.K / 4) : (size_t)n0 * (w.K / 2));
                        const uint8_t* hp = w.hi ? (w.hi + (w.code == ncx::C_S3_K ? (size_t)n0 * (w.K / 8) : (size_t)n0 * (w.K / 32))) : nullptr;
                        const uint16_t* sdp = w.sd ? (w.sd + (size_t)n0 * (w.K / 256)) : nullptr;
                        const uint32_t* sup = w.su ? (w.su + (size_t)n0 * (w.K / 256)) : nullptr;
                        ncx::launch_dequant_qsub(w.code, rp, hp, sdp, sup, nn, w.K, w.fwht, d_lm_scratch, st);
                        bf16_linear(x, d_lm_scratch, d_lm_tmp, M, nn, w.K);
                        CK(cudaMemcpy2DAsync(y + n0, (size_t)w.N * 4, d_lm_tmp, (size_t)nn * 4, (size_t)nn * 4, (size_t)M, cudaMemcpyDeviceToDevice, st));
                    }
                } else {
                    for (int r0 = 0; r0 < M; r0 += 8) {
                        const int mm = std::min(8, M - r0);
                        qlin_f32(w, x + (size_t)r0 * w.K, mm, y + (size_t)r0 * w.N);
                    }
                }
            } else {
                if (!d_lm_scratch) CK(cudaMalloc(&d_lm_scratch, (size_t)w.N * w.K * 2));
                ncx::launch_dequant_qsub(w.code, w.raw, w.hi, w.sd, w.su, w.N, w.K, w.fwht, d_lm_scratch, st);
                bf16_linear(x, d_lm_scratch, y, M, w.N, w.K);
            }
            return;
        }
        if (w.q && dp4a_ready(M, w.K)) {
            ncx::launch_pp_dp4a_gemm_f32(w.q, w.sc, x, M, w.N, w.K, w.fwht, y, pp_dp4a_x16, d_wscratch, st);
            return;
        }
        if (M <= 8 && ncx::gemv_dm_supported(w.K)) { ncx::launch_gemv_dm_f32(w.q, w.sc, x, M, w.N, w.K, w.fwht, y, st); return; }
        static const bool head_split = std::getenv("NCX_HEAD_SPLIT") != nullptr && std::atoi(std::getenv("NCX_HEAD_SPLIT")) != 0;
        if (M == 1 && w.N >= 65536 && head_split) {  // sp-trunk: the LM head prepares x once (the fused kernel repeats the prologue in each of its 32768 blocks)
            ncx::launch_xprep(x, M, w.K, w.fwht, d_xh, st);
            ncx::launch_gemv_q8_f32(w.q, w.sc, d_xh, M, w.N, w.K, y, st);
            return;
        }
        if (M == 1 && use_fused && ncx::gemv_fused_supported(w.K)) { ncx::launch_gemv_q8f_f32(w.q, w.sc, x, w.N, w.K, w.fwht, y, st); return; }
        if (M <= 8) {
            ncx::launch_xprep(x, M, w.K, w.fwht, d_xh, st);
            ncx::launch_gemv_q8_f32(w.q, w.sc, d_xh, M, w.N, w.K, y, st);
        } else {
#if defined(STRATA_USE_HIP)
            if (ncx::launch_gemm_q8_wmma_f32(w.q, w.sc, x, M, w.N, w.K, w.fwht, y, st)) return;
            const bool sliced = true;
#else
            const bool sliced = !tier.full;  // pool cards (8-24 GB): avoid 1.5 GiB full LM head dequant scratch (golden OOM)
#endif
            if (sliced) {
                // 32768-row slices (192 MiB scratch + [M, 32768] float tile) or 8-row GEMV loop if VRAM is very tight (8 GB golden).
                constexpr int NCH = 32768;
                if (!d_lm_scratch) {
                    if (cudaMalloc(&d_lm_scratch, (size_t)NCH * w.K * 2) != cudaSuccess ||
                        cudaMalloc(&d_lm_tmp, (size_t)std::max(M, logit_rows) * NCH * 4) != cudaSuccess) {
                        if (d_lm_scratch) { cudaFree(d_lm_scratch); d_lm_scratch = nullptr; }
                        if (d_lm_tmp) { cudaFree(d_lm_tmp); d_lm_tmp = nullptr; }
                        (void)cudaGetLastError();
                    }
                }
                if (d_lm_scratch && d_lm_tmp) {
                    for (int n0 = 0; n0 < w.N; n0 += NCH) {
                        const int nn = std::min(NCH, w.N - n0);
                        ncx::launch_dequant_q8(w.q + (size_t)n0 * w.K, w.sc + (size_t)n0 * (w.K / 64), nn, w.K, w.fwht, d_lm_scratch, st);
                        bf16_linear(x, d_lm_scratch, d_lm_tmp, M, nn, w.K);
                        CK(cudaMemcpy2DAsync(y + n0, (size_t)w.N * 4, d_lm_tmp, (size_t)nn * 4, (size_t)nn * 4, (size_t)M, cudaMemcpyDeviceToDevice, st));
                    }
                } else {
                    for (int r0 = 0; r0 < M; r0 += 8) {
                        const int mm = std::min(8, M - r0);
                        qlin_f32(w, x + (size_t)r0 * w.K, mm, y + (size_t)r0 * w.N);
                    }
                }
            } else {
                if (!d_lm_scratch) CK(cudaMalloc(&d_lm_scratch, (size_t)w.N * w.K * 2));
                if (trunk_f16(w, x, M, nullptr, y, d_lm_scratch)) return;
                ncx::launch_dequant_q8(w.q, w.sc, w.N, w.K, w.fwht, d_lm_scratch, st);
                bf16_linear(x, d_lm_scratch, y, M, w.N, w.K);
            }
        }
    }

    void embed_rows(const int* ids, int T) {
        if (emb_inflight && ev_emb_done) { CK(cudaEventSynchronize(ev_emb_done)); emb_inflight = false; }
        for (int t = 0; t < T; ++t) std::memcpy(h_emb_raw + (size_t)t * emb_row_bytes, emb_host.data() + (size_t)ids[t] * emb_row_bytes, emb_row_bytes);
        if (embed_t->code == ncx::C_BF16) {
            CK(cudaMemcpyAsync(d_emb, h_emb_raw, (size_t)T * emb_row_bytes, cudaMemcpyHostToDevice, st));
            if (ev_emb_done) { CK(cudaEventRecord(ev_emb_done, st)); emb_inflight = true; }
        } else {
            CK(cudaMemcpyAsync(d_emb_raw, h_emb_raw, (size_t)T * emb_row_bytes, cudaMemcpyHostToDevice, st));
            if (ev_emb_done) { CK(cudaEventRecord(ev_emb_done, st)); emb_inflight = true; }
            ncx::launch_decode_bf16(embed_t->code, d_emb_raw, T, H, embed_t->fwht, d_e8p, d_emb, st);
        }
        if (img_active)  // [IMG] (id 10) positions take the next row of the vision encoder output
            for (int t = 0; t < T; ++t)
                if (ids[t] == 10 && img_next < img_count) { CK(cudaMemcpyAsync(d_emb + (size_t)t * H, img_emb.data() + img_next * H, (size_t)H * 2, cudaMemcpyHostToDevice, st)); ++img_next; }
    }

    // Metadata-only plan of the start VRAM (no GPU needed): trunk + state + scratch + expert tier + CUDA context.
    // Calibrated against the measured READY footprint on the PRO 6000 (see logs-nc-cuda/plan_vs_ready.txt).
    struct Plan { double ctx_gib = 0, trunk = 0, state = 0, kv_max = 0, scratch = 0, experts = 0, total = 0; bool full = true, elastic_kv = false; int nslots = 0; double budget = 0; };
    static constexpr int MIN_POOL_SLOTS = 8;
    Plan plan(double total_gib, double cap_gib) const {
        Plan p;
        constexpr double GIB = 1073741824.0;
        const double budget = (cap_gib > 0 ? std::min(total_gib, cap_gib) : total_gib);
        const double ctx_overhead = 0.78 * GIB;  // CUDA context + cuBLAS + loaded kernel modules (calibrated)
        double trunk = 2048;
        for (const auto& t : pack.tensors) {
            if (t.name.rfind("sq.", 0) == 0 || t.name == "tok_embeddings.weight") continue;
            const double n = (double)t.numel();
            if (t.code == ncx::C_S8_K) trunk += n * 17.0 / 16.0;  // int8 + float per-64 scale
            else if (t.code == ncx::C_S4_K && (t.cols() % 512) == 0) trunk += n * 134.0 / 256.0;
            else if (t.code == ncx::C_S3_K && (t.cols() % 512) == 0) trunk += n * 102.0 / 256.0;
            else if (t.code == ncx::C_MXFP4 && (t.cols() % 512) == 0) trunk += n * 136.0 / 256.0;
            else if (ncx::code_is_gguf_iq(t.code) && (t.cols() % 256) == 0) trunk += (double)t.bytes;
            else if (t.code == ncx::C_F32 && (t.name.find("read_logit") != std::string::npos || t.name.find("write_logit") != std::string::npos ||
                                               t.name.find("retention_logit") != std::string::npos || t.name.find("A_log") != std::string::npos ||
                                               t.name.find("dt_bias") != std::string::npos || t.name.find("router_biases") != std::string::npos))
                trunk += n * 4;
            else trunk += n * 2;
        }
        trunk += 768 * 2;  // ones768
        const ncx::Tensor* et = pack.find("tok_embeddings.weight");
        const double emb_rb = et ? (double)ncx::matrix_bytes(et->code, 1, H) : 0.0;
        double wsc_elems = 1;
        for (const auto& t : pack.tensors)
            if ((t.code == ncx::C_S8_K || t.code == ncx::C_S4_K || t.code == ncx::C_S3_K || t.code == ncx::C_MXFP4 || ncx::code_is_gguf_iq(t.code)) &&
                t.name != "output.weight" && t.name != "tok_embeddings.weight")
                wsc_elems = std::max(wsc_elems, (double)t.numel());
        double state = 0;
        int ngdp = 0, ndsa = 0;
        for (int lid : pack.layer_ids) {
            const std::string pre = "layers." + std::to_string(lid) + ".";
            if (pack.find(pre + "attention.w_gdp_in.weight") || pack.find(pre + "attention.wgate.weight")) ++ngdp;
            else if (pack.find(pre + "attention.wq.weight")) ++ndsa;
        }
        if (want_hist) state += (double)gdp_history_bytes((size_t)ngdp);  // zero-history compact ver_fused for single-launch gdp_commit_kernel
        state += ngdp * ((double)(DQ + DK + DV) * 3 * 2 + (double)GDP_HEADS * GDP_V * GDP_QK * 4);
        const size_t kv_rb = nc_kv_row_bytes(ATT_HD, kv_type);
        const size_t kv_scale_extra = (kv_type == NcKvType::FP8) ? (2u * sizeof(float)) : 0u;
        const size_t idx_f16_extra = sm120_idx_on ? ((size_t)IDX_HD * 2u) : 0u;
        const double kv_full_bytes = ndsa * (double)max_ctx * (double)(2 * kv_rb + kv_scale_extra + (size_t)IDX_HD * 2 + idx_f16_extra);
        const bool elastic_plan = kv_elastic || (kv_grow_arg > 0) ||
                                  (kv_grow_arg != 0 && !kv_stream_on && want_elastic_kv_budget(budget, max_ctx, arch_ready && arch.integrated));
        p.elastic_kv = elastic_plan;
        p.kv_max = kv_full_bytes / GIB;
        if (kv_stream_on) {
            // Only the compact VRAM resident cells + tiny one-layer staging pool (if kv_host_dma) live in VRAM!
            const double res_kv_bytes = (double)ndsa * ((double)kv_resident_cells * 2.0 * (double)kv_rb +
                                                         (double)(ncx::KvStreamLayer::idx_vram_on() ? max_ctx : kv_resident_cells) * (double)IDX_HD * 2.0);
            const double stg_bytes = kv_host_dma ? ((double)std::max(Tmax, pp_max) * (2.0 * (double)kv_rb + (double)IDX_HD * 2.0)) : 0.0;
            state += res_kv_bytes + stg_bytes;
        } else if (!elastic_plan) {
            state += kv_full_bytes;  // elastic KV is mapped as the context grows (and trades tail hot pool slots if needed)
        }
        const double T = Tmax;
        double sc = 0;
        sc += T * R * H * 4 + T * 4;
        sc += T * H * 2 * 8;                         // emb, normed, shortcut, mixer, ffn_in, ffn_out, shared_out, routed_out
        sc += T * 12288.0 * 2;                       // max(shared_inter, dense_inter) aliased
        const double gdp_sc = T * (GDP_FUSED + DQ + DK + DV + DQ + DK + DV + DG + DD + DB + DG + DG) * 2;
        const double split = std::max<double>(T, 256);
        const double dsa_sc = T * (ATT_HEADS * ATT_HD + ATT_HD + ATT_HD + ATT_HEADS * ATT_HD) * 2 +
                              T * (H + IDX_HEADS * IDX_HD + IDX_HD + IDX_HD + IDX_HEADS) * 2 + T * DSA_TOPK * 4 +
                              split * ATT_HEADS * ATT_HD * 4 + split * ATT_HEADS * 2 * 4;
        sc += std::max(gdp_sc, dsa_sc);              // GDP and DSA scratch aliased
        if (acfg.gdp_wy) sc += (double)nc_gdp_wy_workspace_bytes(wy_sub(), GDP_HEADS);
        sc += (double)std::min(Tmax, idx_tile()) * max_ctx * 4 + (2052.0 + max_ctx) * 4;
        sc += T * NEXP * 4 + T * TOPK * 8 + T * LAT * 2 * 3 + T * LAT * 4 * 2 + T * TOPK * IDIM * 4 + T * TOPK * LAT * 4 + T * TOPK * (8192 + 32 * 4);
        sc += T * H * 2;                              // final_h
        sc += (double)(want_golden ? std::min(Tmax, 128) : 8) * VOCAB * 4;
        sc += 8.0 * 12288 * 4 + (double)NEXP * 24 + (double)Tmax * TOPK * 4;
#if !defined(STRATA_USE_HIP)
        const bool will_dp4a = Tmax >= 32 && pp_dp4a_requested(arch_ready && acfg.pp_dp4a);
        if (will_dp4a) wsc_elems = std::max(wsc_elems, (double)pp_scratch_elems(Tmax, pp_x16_requested(arch.cls)));
        const char* ppe = std::getenv("NCX_PP_TRUNK");
        const bool will_pp = !pack.is_gguf && !will_dp4a && Tmax >= 32 && !(ppe && std::atoi(ppe) == 0) && (!arch_ready || arch.sm >= 75);
        if (will_pp) sc += 2.0 * T * 12288 + (double)T * 12288 / 128 * 4;
        else sc += wsc_elems * (Tmax > 8 ? 2 : 0);
#else
        if (!acfg.wmma_gemm) sc += wsc_elems * (Tmax > 8 ? 2 : 0);
#endif
        sc += (double)Tmax * emb_rb;                  // device copy of the raw embedding rows
        sc += 48.0 * 1048576.0;                       // allocator slack / per-context buffers
        const double e_total = (double)pack.sec_len[4];
        p.ctx_gib = ctx_overhead / GIB;
        p.trunk = trunk / GIB;
        p.state = state / GIB;
        p.scratch = sc / GIB;
        p.budget = budget;
        const double fixed = p.ctx_gib + p.trunk + p.state + p.scratch + vision_gib_plan + mtp_gib_plan;
        const double avail = budget - fixed - acfg.reserve_gib;
        if (e_total / GIB + 0.0625 <= avail) { p.full = true; p.experts = e_total / GIB; }
        else {
            p.full = false;
            uint32_t mx = 0;
            for (auto& x : pack.experts) mx = std::max(mx, x.bytes);
            p.nslots = (int)std::min<double>((double)pack.experts.size(), std::max(0.0, avail) * GIB / (double)mx);
            p.experts = std::max(0.0, avail);  // exact-size slots: the whole budget is pool (see setup_experts)
        }
        p.total = fixed + p.experts;
        return p;
    }

    // ---- DMTP-5 speculative drafting (ncx_dmtp.inc) ----
    bool record_hist = false;
    std::function<void(int, int)> tap_cb;  // debug (ncx ident): called after each layer of an eager forward with (layer index, rows)
    bool overlap_in_graphs = false;  // the mixer on a 2nd stream inside the captured graphs of FULL mode: follows acfg.shortcut_overlap (sp-trunk: md5-identical to the 1-stream graphs); NCX_OVERLAP_GRAPH=0/1 overrides
    bool cpu_experts_on = true;  // false = pool misses are fetched and computed on the GPU only
    bool spec_allow_cpu_experts() const {
        if (const char* v = std::getenv("NCX_SPEC_CPU")) return std::atoi(v) != 0;
        if (acfg.spec_cpu_experts && cpool && cpu_calib && cpu_max_pinned > 0) return true;
        // Enable CPU miss compute during spec2/serve when PCIe H2D is slow OR the user explicitly requested CPU experts (#10586)
        // (on fast-PCIe cards with auto policy, GPU-only verify is +30% faster and 100% bit-exact).
        if (!cpool || (cpu_max_pinned <= 0 && cpu_max_pageable <= 0)) return false;
        const char* cpu_env = std::getenv("NCX_CPU_EXPERTS");
        if (cpu_threads > 0 || (cpu_env && std::atoi(cpu_env) > 0)) return true;
        if (cpu_max_pinned > 0 && cpu_max_pageable > 0 && tier.pageable_bytes > 0) return true;
        const double link_cut = acfg.cpu_off_link_gbs > 0.f ? (double)acfg.cpu_off_link_gbs : 18.0;
        return link_gbs > 0.0 && link_gbs < link_cut;
    }
    std::function<void(const char*, const void*, size_t)> sub_cb;  // debug (ncx ident): named intermediates of a layer, device pointer + bytes for all rows
    struct Mtp {
        bool loaded = false;
        ncx::Pack pack;
        Layer l;  // the MTP block: dsa (no indexer), attn_norm, sc_norm, ffn_norm, gate, router_bias, down, up, shared experts
        bf16 *norm_e = nullptr, *norm_h = nullptr, *norm_out = nullptr;
        QLin lin_e, lin_h;  // Split mtp_linear [H, 2H] -> W_e [H, H] + W_h [H, H]
        uint8_t* d_sec4 = nullptr;
        ncx::ExpDesc* d_exp = nullptr;
        uint8_t* d_res_mask = nullptr;  // [NEXP] 1 = resident hot expert, 0 = omitted cold expert (null = all 512 resident)
        int hot_experts = 64;           // NCX_MTP_HOT_EXPERTS (default 64 MXFP4-only; 512 = all experts)
        int topk = 6;                   // NCX_MTP_TOPK (default 6 for fast MTP)
        int router_mode = 0;            // NCX_MTP_ROUTER_MODE: 0 = resident-masked top-k, 1 = true top-k drop-cold
        int W_mtp = 8192;               // NCX_MTP_WINDOW (power-of-2 bounded INT8 NoPE KV ring)
        int scratch_rows = 128;         // MTP chunk cap for scratch buffers
        int8_t *kc_i8 = nullptr, *vc_i8 = nullptr;
        float *ks_f32 = nullptr, *vs_f32 = nullptr;
        ncx::MtpRingMeta* d_ring_meta = nullptr;
        ncx::MtpRingMeta* h_ring_meta = nullptr;
        // 2-Bit Unshrunk Proxy Draft Head (32,768 base + 512 dynamic context = 33,280 rows, ~30.5 MiB L2-resident)
        static constexpr int PROXY_BASE = 32768;
        static constexpr int PROXY_CTX = 512;
        static constexpr int PROXY_PROMPT = 384;
        static constexpr int PROXY_ROWS = PROXY_BASE + PROXY_CTX;  // 33280
        static constexpr int PROXY_TILES = PROXY_ROWS / 32;        // 1040
        int proxy_ctx = 512;
        int proxy_prompt = 384;
        int proxy_rows = PROXY_BASE + 512;
        int proxy_tiles = (PROXY_BASE + 512) / 32;
        int32_t* d_dvocab = nullptr;          // [PROXY_ROWS] global Tekken token IDs (-1 = masked)
        uint4* d_proxy_codes = nullptr;       // [PROXY_TILES * 48 * 32] packed 2-bit codes (12.375 MiB)
        __half2* d_proxy_scales = nullptr;    // [PROXY_TILES * 48 * 32] unshrunk FP16 scales (3.094 MiB)
        float* d_proxy_xrot = nullptr;        // [H] FWHT-rotated float activation for exact S8_K rescore
        ncx::MtpActBlk32* d_proxy_act = nullptr;  // [96] quantized activation blocks
        float *d_proxy_tm = nullptr, *d_proxy_tz = nullptr, *d_proxy_cval = nullptr;
        int32_t *d_proxy_crow = nullptr, *d_ctx_rows = nullptr, *d_ctx_toks = nullptr;
        int32_t *h_ctx_rows = nullptr, *h_ctx_toks = nullptr;
        ncx::MtpProxyResult *d_proxy_out = nullptr, *h_proxy_out = nullptr;
        std::vector<uint8_t> in_sub;          // [VOCAB]: 0 = absent, 1 = base 16K, 2 = dynamic context arena
        std::vector<int32_t> ctx_ids;         // [PROXY_CTX] active token IDs in dynamic context slots
        int ctx_prompt_used = 0, ctx_reply_cursor = 0;
        std::vector<int32_t> pend_rows, pend_toks;
        std::vector<int32_t> ids32k;
        int mpos = 0;
        int mpos_lo = 0;
        int ring_max_written = 0;
        bool anchor_ready = false;            // true when u0_anchor + x_attn_anchor hold precomputed anchor row a
        bf16 *pe = nullptr, *ph = nullptr, *u0_e = nullptr, *u0 = nullptr, *u1 = nullptr, *out = nullptr;
        bf16 *h_prev = nullptr, *out_b = nullptr, *u0_anchor = nullptr, *x_attn_anchor = nullptr;
        cudaGraphExec_t g_step0 = nullptr, g_reuse = nullptr, g_chain_ab = nullptr, g_chain_ba = nullptr;
        bool mtp_graphs_on = true;
        bool mtp_dual_stream = true;
        float dcut = 0.35f;
        uint64_t cycles = 0, drafted = 0, accepted = 0, emitted = 0;
        double t_draft = 0, t_verify = 0, t_post = 0;
        NcRollbackDesc* d_rb = nullptr;
        int n_rb = 0;
        size_t rb_max = 0;
        ncx::GdpCommitDesc* d_gdp_commit = nullptr;
        int n_gdp_commit = 0;
        void reset_ring(int p0 = 0) { mpos = p0; mpos_lo = p0; ring_max_written = p0; anchor_ready = false; }
    } mtp;
    bool load_dmtp(const std::string& path);
    void mtp_begin_request(const int* prompt, int n);
    void mtp_note_tokens(const int* toks, int n);
    void mtp_flush_ctx();
    ncx::MtpProxyResult mtp_score_head(const bf16* h_row);
    void mtp_step_graph_body(const bf16* h_in, bf16* h_out, bool reuse_row);
    ncx::MtpProxyResult mtp_draft_step(const int* tok_or_null, int cell_pos, int step_kind);
    void mtp_forward(const int* tok, const bf16* hidden, int N, const bf16* slot_off, bool commit);
    void argmax_rows(int n, int* out);
    void logits_argmax(int row0, int n, int* out);
    int spec_generate(const std::vector<int>& prompt, int max_new, std::vector<int>& out, bool use_spec);

    bool load(const std::string& path, int ctx, int tmax);
    void setup_experts();
    void run_moe_pool(Layer& l, int T, int phase = 0);  // phase 0: all at once; 1: request the router ids, 3: classify + start the copies, 2: finish (decode copy overlap)
    bool ensure_stage();
    void fetch_expert(int g, int slot, cudaStream_t s = nullptr);
    void fetch_prefill_readahead(const int* experts, int count, int base_g, int slot0);
    void pool_group(const std::vector<int>& experts, const std::vector<std::vector<int>>& by_e, int base_g, int T);
    int pick_victim(const std::vector<char>& protect, bool hot_region, uint32_t need);
    int pick_victim_heat(const std::vector<char>& protect, uint32_t need);
    void enqueue_async_promos(Layer& l, const std::vector<int>& candidates, std::vector<char>& protect);
    void forward(const int* ids, int T);
    void run_gdp(Layer& l, int T, bool skip_wo = false, bool x_prequant = false, bool* wo_preq_out = nullptr);  // skip_wo: stop before the output projection (the caller fuses it with the residual write)
    void run_dsa(Dsa& d, int p0, int T, bool skip_wo = false, bool x_prequant = false);
    void logits(int row0, int n);
    void reset();
};

bool Engine::load(const std::string& path, int ctx, int tmax) {
    max_ctx = ctx;
    Tmax = tmax;
    double t0 = now_s();
    std::string err;
    CK(cudaSetDevice(0));
#if !defined(STRATA_USE_HIP)
    sm120_ready = ncx::sm120::init(0);
    sm120_v3_ready = ncx::sm120::v3_init(0);
    if (sm120_v3_ready) {
        const char* v3r = std::getenv("NCX_SM120_V3_ROUTED");
        const char* v3t = std::getenv("NCX_SM120_V3_TRUNK");
        sm120_v3_routed_on = !v3r || std::atoi(v3r) != 0;
        // Measured on RTX 5090 (GSQ-RCO-IQ2_S): R4 trunk + fused gdp6_on beats iqd/iqm trunk by +23.5% (221 vs 179 tok/s)
        // and preserves M=1 vs M=2..8 bit-exact speculative parity (3/3 vs 0/3); keep v3_trunk opt-in only.
        sm120_v3_trunk_on = v3t && std::atoi(v3t) != 0;
        std::fprintf(stderr, "[ncx-sm120-v3] ACTIVE_FEATURES routed=%s trunk=%s\n",
                     sm120_v3_routed_on ? "ON" : "off", sm120_v3_trunk_on ? "ON" : "off");
    }
#endif
    {
        size_t fb_init = 0, tb_init = 0;
        ncx_mem_info(&fb_init, &tb_init);
        const double eff_budget_gib = vram_cap_gib > 0 ? std::min(vram_cap_gib, tb_init / 1073741824.0) : tb_init / 1073741824.0;
        int is_uma = 0;
        (void)cudaDeviceGetAttribute(&is_uma, cudaDevAttrIntegrated, 0);
        if (kv_resident_arg < 0) {
            if (const char* kr = std::getenv("NCX_KV_RESIDENT")) kv_resident_arg = std::atoi(kr);
        }
        if (kv_grow_arg < 0) {
            if (const char* kg = std::getenv("NCX_KV_GROW")) kv_grow_arg = std::atoi(kg) != 0 ? 1 : 0;
        }
        if (kv_type == NcKvType::FP8 && !sm120_ready) {
            std::fprintf(stderr, "[ncx] --kv fp8 requires Blackwell sm_120a; falling back to Q8_0 KV\n");
            kv_type = NcKvType::Q8_0;
        }
        const uint64_t os_host_pin_cap = ncx::kv_host_pin_ceiling_bytes();
        const uint64_t cap_ovr = ncx::kv_ssd_spill_cap_override_bytes();
        const uint64_t host_pin_cap = (cap_ovr > 0 && (os_host_pin_cap == 0 || cap_ovr < os_host_pin_cap)) ? cap_ovr : os_host_pin_cap;
        const size_t kv_rb_init = nc_kv_row_bytes(ATT_HD, kv_type);
        const ncx::KvStreamDecision ksd = ncx::kv_stream_plan(eff_budget_gib, ctx, kv_rb_init, 8, is_uma != 0, host_pin_cap,
                                                              kv_resident_arg, kv_grow_arg);
        if (ksd.enabled) {
            if (kv_type == NcKvType::FP8) {
                std::fprintf(stderr, "[ncx] --kv fp8 is not combined with --kv-resident host streaming; falling back to Q8_0 KV\n");
                kv_type = NcKvType::Q8_0;
            }
            kv_stream_on = true;
            kv_ssd_spill_on = ksd.ssd_spill;
            kv_resident_cells = ksd.resident_cells;
            kv_ram_cells = ksd.ram_cells;
#if defined(STRATA_USE_HIP)
            kv_host_dma = ncx::kv_host_dma_on(std::getenv("NCX_KV_HOST_DMA"), /*backend_default=*/false);
#else
            kv_host_dma = ncx::kv_host_dma_on(std::getenv("NCX_KV_HOST_DMA"), /*backend_default=*/true);
#endif
            if (kv_ssd_spill_on) {
                std::fprintf(stderr,
                             "[ncx] E12 DSA cold-KV SSD spill ON (%s): VRAM hot-ring=%d cells (%.1f MiB), Host RAM=%d cells (%.1f MiB, pin cap %.2f GiB), "
                             "SSD cold tier=%d cells (%.2f GiB max, selective top-K reads), kv=%s\n",
                             ksd.reason, kv_resident_cells, ksd.vram_res_bytes / 1048576.0,
                             kv_ram_cells, ksd.ram_host_bytes / 1048576.0, host_pin_cap / 1073741824.0,
                             ctx - kv_ram_cells, ksd.ssd_max_bytes / 1073741824.0, nc_kv_type_name(kv_type));
            } else {
                std::fprintf(stderr,
                             "[ncx] streamed DSA KV ON (%s): full %d cells in pinned host RAM (%.2f GiB max, lazy=%s, pin cap %.2f GiB) + "
                             "%d VRAM hot-page cells (%.1f MiB), bulk prompt DMA %s, kv=%s\n",
                             ksd.reason, ctx, ksd.full_host_bytes / 1073741824.0,
                             ncx::kv_host_lazy_on() ? "ON" : "off", host_pin_cap / 1073741824.0,
                             kv_resident_cells, ksd.vram_res_bytes / 1048576.0, kv_host_dma ? "ON" : "off",
                             nc_kv_type_name(kv_type));
            }
            if (ncx::KvStreamLayer::idx_vram_on())
                std::fprintf(stderr, "[ncx] streamed DSA KV: indexer keys of all %d cells in VRAM (%.1f MiB)\n", ctx, 8.0 * ctx * 256.0 / 1048576.0);
        } else if (kv_grow_arg > 0 || (kv_grow_arg != 0 && want_elastic_kv_budget(eff_budget_gib, ctx, is_uma != 0))) {
            kv_elastic = kv_arena.init(0, (size_t)ctx);
            std::fprintf(stderr, "[ncx] elastic KV (--kv-grow) %s (granule %.1f MiB, ctx=%d, kv=%s%s%s)\n",
                         kv_elastic ? "ON" : "unavailable: VMM not supported here, using a fixed allocation",
                         kv_arena.granule() / 1048576.0, ctx, nc_kv_type_name(kv_type),
                         kv_pinned ? " " : "", kv_pinned ? kv_source : "");
        } else if (kv_type != NcKvType::BF16 || kv_pinned) {
            std::fprintf(stderr, "[ncx] KV cache type: %s (%s)\n", nc_kv_type_name(kv_type), kv_source);
        }
        if (sm120_ready) {
            const char* kv120 = std::getenv("NCX_SM120_KV");
            const char* idx120 = std::getenv("NCX_SM120_IDX");
            const char* sg120 = std::getenv("NCX_SM120_IQ_SINGLE");
            const char* pf120 = std::getenv("NCX_SM120_PREFILL");
            // Q8_0 planar KV is opt-in (NCX_SM120_KV=1): RTX 5060 Ti silicon showed T==1 launch_gqa vs T>1 scalar prefill
            // broke DMTP-5 parity (0/2) and regressed -6.5%..-13.2% vs unified exact Q8_0 KV; FP8 KV still uses planar.
            sm120_kv_planar = !kv_stream_on && (kv_type == NcKvType::FP8 || (kv_type == NcKvType::Q8_0 && kv120 && std::atoi(kv120) != 0));
            sm120_idx_on = !kv_stream_on && (idx120 && std::atoi(idx120) != 0);
            sm120_iq_single_on = (sg120 && std::atoi(sg120) != 0);
            sm120_prefill_on = (pf120 && std::atoi(pf120) != 0);
        }
    }
    if (!pack.open(path, err)) {
        std::fprintf(stderr, "open %s: %s\n", path.c_str(), err.c_str());
        return false;
    }
    if (pack.is_gguf && pack.gguf_kind != ncx::Pack::GGUF_MODEL) {
        std::fprintf(stderr, "%s is a companion file (%s), not a model: give it with %s\n", path.c_str(),
                     pack.gguf_kind == ncx::Pack::GGUF_MTP ? "MTP draft layer" : "vision projector", pack.gguf_kind == ncx::Pack::GGUF_MTP ? "--dmtp5" : "--vision");
        return false;
    }
    if (!pack.have_e8p && !pack.is_gguf) {
        std::fprintf(stderr, "pack has no sq.e8p_tables\n");
        return false;
    }
    {
        const double ts = now_s();
        if (!pack.read_sec1(err)) { std::fprintf(stderr, "%s\n", err.c_str()); return false; }
        std::fprintf(stderr, "[ncx] Section 1 (%.2f GiB) read sequentially in %.1fs\n", pack.sec_len[1] / 1073741824.0, now_s() - ts);
    }
#if defined(STRATA_USE_HIP)
    // The pool path synchronizes the stream once per MoE layer (router ids to the host): spin-wait instead of the default blocking wait
    // (the wake-up latency of a blocking wait is paid 28 times per decoded token). NCX_SPIN=0 keeps the default.
    {
        const char* sp = std::getenv("NCX_SPIN");
        if (sp == nullptr || sp[0] != '0') (void)hipSetDeviceFlags(hipDeviceScheduleSpin);
    }
#endif
    CK(cudaSetDevice(0));
    {
        size_t fb0 = 0, tb0 = 0;
        ncx_mem_info(&fb0, &tb0);
        if (!arch_ready) { ncx::detect_arch(0, arch); acfg = ncx::arch_table(arch.cls); ncx::arch_vram_rules(acfg, arch, vram_cap_gib); ncx::arch_apply_env(acfg); if (g_vram_reserve_mib >= 0 && vram_cap_gib <= 0) acfg.reserve_gib = g_vram_reserve_mib / 1024.0;  /* with --vram-gib the host has already taken the person's reserve out of the cap (card less reserve): counting it again cut the pool 61% on a 5070 (0 slots with vision + 128K) */ ncx::set_expert_shapes(acfg.w1_rows_per_warp, acfg.w2_passes, acfg.expert_int8 ? 1 : 0); ncx::g_expert_i8 = acfg.expert_i8; ncx::g_trunk_dp = acfg.trunk_dp ? 1 : 0;
#if defined(STRATA_USE_HIP)
            ncx::set_gemm_wmma(acfg.wmma_gemm);
            ncx::set_hip_lds_tb(acfg.hip_lds_tb ? 1 : 0);
            const bool hip_pp_ok = (arch.cls == ncx::ArchClass::RDNA4 || arch.cls == ncx::ArchClass::RDNA3 || arch.cls == ncx::ArchClass::RDNA2)
                                   && (double)arch.vram_bytes >= 7.5 * 1073741824.0;
            if (!std::getenv("NCX_PP_CHUNK") && hip_pp_ok) pp_max = 4096;
            if (!std::getenv("NCX_PP_DEFER") && hip_pp_ok) pp_defer = true;
#endif
            ncx::set_grouped_dp4a(arch.sm >= 61 ? acfg.grouped_dp4a : 0);
            ncx::set_grouped_prefill(acfg.grouped_prefill); ncx::set_bw_experts(acfg.bw_experts);
#if !defined(STRATA_USE_HIP)
            ncx::set_expert_f16(acfg.expert_f16 && arch.cls == ncx::ArchClass::PASCAL_SM60);
#endif
            ncx::set_grouped_f16(acfg.grouped_f16); ncx::set_grouped_i8(acfg.grouped_i8); ncx::arch_print(arch, acfg); arch_ready = true;
            overlap_in_graphs = std::getenv("NCX_OVERLAP_GRAPH") ? std::atoi(std::getenv("NCX_OVERLAP_GRAPH")) != 0 : acfg.shortcut_overlap;
            ncpdl::g_on = (arch.sm >= 90 && !(std::getenv("NCX_PDL") && std::atoi(std::getenv("NCX_PDL")) == 0)) ? 1 : 0; }
#if defined(STRATA_USE_HIP)
        // Unified HIP VMM now routes through kv_arena / pool_arena (--kv-grow); legacy ekv stays off.
        elastic_kv = false;
#endif
        const double plan_base_gib = std::min((double)tb0, (double)fb0 + 0.78 * 1073741824.0) / 1073741824.0;
        Plan p = plan(plan_base_gib, vram_cap_gib);
#if defined(STRATA_USE_HIP)
        if (arch.cls == ncx::ArchClass::RDNA4 && !tmax_explicit && !std::getenv("NCX_TMAX") && Tmax < 4096 && p.full) {
            const int saved_tmax = Tmax;
            Tmax = 4096;
            Plan p4 = plan(plan_base_gib, vram_cap_gib);
            if (p4.full && p4.total + 0.5 <= p4.budget) {
                p = p4;
                std::fprintf(stderr, "[ncx] RDNA4 full-VRAM fit: raised prefill chunk Tmax %d -> %d (%.2f / %.2f GiB)\n", saved_tmax, Tmax, p.total, p.budget);
            } else {
                Tmax = saved_tmax;
            }
        }
#endif
        // Safe bounded long-context adaptation (128K/256K/512K/1M on 12-32 GB cards): if plain KV + scratch would starve the expert pool,
        // automatically step down KV precision (BF16 -> Q8_0 -> Q4_0 unless --kv or NCX_KV_TYPE is pinned) and/or clamp Tmax before allocating.
        auto plan_tight = [&](const Plan& q) {
            return !q.full && (q.nslots < MIN_POOL_SLOTS || q.experts < 0.35);
        };
        if (plan_tight(p)) {
            if (!kv_pinned && kv_type == NcKvType::BF16) {
                kv_type = NcKvType::Q8_0;
                std::fprintf(stderr, "[ncx] context %dK: auto-selected Q8_0 KV cache to preserve expert pool headroom\n", max_ctx / 1024);
                p = plan(plan_base_gib, vram_cap_gib);
            }
            if (plan_tight(p) && Tmax > 512) {
                std::fprintf(stderr, "[ncx] context %dK: clamping prefill chunk Tmax %d -> 512 to preserve expert pool headroom\n", max_ctx / 1024, Tmax);
                Tmax = 512;
                p = plan(plan_base_gib, vram_cap_gib);
            }
            if (plan_tight(p) && !kv_pinned && kv_type == NcKvType::Q8_0) {
                kv_type = NcKvType::Q4_0;
                std::fprintf(stderr, "[ncx] context %dK: auto-selected Q4_0 KV cache to preserve expert pool headroom\n", max_ctx / 1024);
                p = plan(plan_base_gib, vram_cap_gib);
            }
            if (plan_tight(p) && Tmax > 256) {
                std::fprintf(stderr, "[ncx] context %dK: clamping prefill chunk Tmax %d -> 256 to preserve expert pool headroom\n", max_ctx / 1024, Tmax);
                Tmax = 256;
                p = plan(plan_base_gib, vram_cap_gib);
            }
        }
        // Guard FULL mode + elastic long-context KV: non-shrinkable FULL expert allocation cannot shed VRAM to KvArena,
        // so when FULL + DMTP + full max_ctx KV exceeds budget (e.g., IQ2_XXS @ 512K on 32 GB RTX 5090), auto-engage
        // streamed --kv-resident (preserving FULL VRAM experts & short-chat speed) or fall back to shrinkable VMM POOL.
        if (p.full && kv_elastic && !kv_stream_on && !arch.integrated && peer_dev < 0 &&
            (p.total + p.kv_max + acfg.reserve_gib > p.budget)) {
            bool switched_to_stream = false;
            if (kv_resident_arg < 0 && kv_grow_arg <= 0) {
                const uint64_t os_pin = ncx::kv_host_pin_ceiling_bytes();
                const uint64_t ovr_pin = ncx::kv_ssd_spill_cap_override_bytes();
                const uint64_t eff_pin = (ovr_pin > 0 && (os_pin == 0 || ovr_pin < os_pin)) ? ovr_pin : os_pin;
                const size_t kv_rb_cur = nc_kv_row_bytes(ATT_HD, kv_type == NcKvType::FP8 ? NcKvType::Q8_0 : kv_type);
                const int want_res_cells = (p.budget <= 12.5) ? 8192 : 16384;
                const ncx::KvStreamDecision ksd_full = ncx::kv_stream_plan(p.budget, max_ctx, kv_rb_cur, 8, false, eff_pin,
                                                                           want_res_cells, 0);
                if (ksd_full.enabled) {
                    if (kv_type == NcKvType::FP8) kv_type = NcKvType::Q8_0;
                    kv_arena.release_all();
                    kv_elastic = false;
                    kv_stream_on = true;
                    kv_ssd_spill_on = ksd_full.ssd_spill;
                    kv_resident_cells = ksd_full.resident_cells;
                    kv_ram_cells = ksd_full.ram_cells;
#if defined(STRATA_USE_HIP)
                    kv_host_dma = ncx::kv_host_dma_on(std::getenv("NCX_KV_HOST_DMA"), /*backend_default=*/false);
#else
                    kv_host_dma = ncx::kv_host_dma_on(std::getenv("NCX_KV_HOST_DMA"), /*backend_default=*/true);
#endif
                    p = plan(plan_base_gib, vram_cap_gib);
                    switched_to_stream = true;
                    std::fprintf(stderr,
                                 "[ncx] FULL+long-ctx: auto-engaged --kv-resident %d (used+kv %.2f > budget %.2f GiB; full %d cells in pinned RAM%s, kv=%s)\n",
                                 kv_resident_cells, p.total + p.kv_max, p.budget, max_ctx,
                                 kv_ssd_spill_on ? "+SSD" : "", nc_kv_type_name(kv_type));
                }
            }
            if (!switched_to_stream) {
                force_pool_for_elastic_kv = true;
                std::fprintf(stderr,
                             "[ncx] FULL+long-ctx: switching experts to shrinkable elastic VMM POOL (used+kv %.2f > budget %.2f GiB)\n",
                             p.total + p.kv_max, p.budget);
            }
        }
        if (sm120_ready) {
            // Recompute sm120_kv_planar AFTER tight-VRAM auto-stepdown / FULL+long-ctx kv_stream adjustments.
            // Q8_0 planar KV remains opt-in (NCX_SM120_KV=1) for 100% lossless DMTP-5 parity and faster RTX 5060 Ti decode.
            const char* kv120 = std::getenv("NCX_SM120_KV");
            sm120_kv_planar = !kv_stream_on && (kv_type == NcKvType::FP8 || (kv_type == NcKvType::Q8_0 && kv120 && std::atoi(kv120) != 0));
            std::fprintf(stderr, "[ncx-sm120] ACTIVE_FEATURES arch=sm_120 planar_kv=%s(%s) idx_fp16=%s iq_single=%s prefill=%s\n",
                         sm120_kv_planar ? "ON" : "off", nc_kv_type_name(kv_type),
                         sm120_idx_on ? "ON" : "off",
                         sm120_iq_single_on ? "ON" : "off",
                         sm120_prefill_on ? "ON" : "off");
            if (sm120_kv_planar || sm120_idx_on || sm120_iq_single_on || sm120_prefill_on) {
                std::fprintf(stderr, "[ncx-sm120] Wave-2 ops: planar_kv=%s(%s) idx_fp16=%s iq_single=%s prefill=%s\n",
                             sm120_kv_planar ? "ON" : "off", nc_kv_type_name(kv_type),
                             sm120_idx_on ? "ON" : "off",
                             sm120_iq_single_on ? "ON" : "off",
                             sm120_prefill_on ? "ON" : "off");
            }
        }
        plan_total_gib = p.total;
        std::fprintf(stderr, "[ncx] PLAN: context %.2f + trunk %.2f + state %.2f (kv_max %.2f%s) + scratch %.2f + experts %.2f (%s%s) = %.2f GiB of budget %.2f GiB\n", p.ctx_gib, p.trunk,
                     p.state, p.kv_max, p.elastic_kv ? " elastic" : "", p.scratch, p.experts, p.full ? "full" : "pool ", p.full ? "" : std::to_string(p.nslots).c_str(), p.total, p.budget);
    }
    CK(cudaStreamCreate(&st));
    CK(cudaStreamCreateWithFlags(&st2, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&st3, cudaStreamNonBlocking));
    CK(cudaEventCreateWithFlags(&ev_da, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_db, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_rd, cudaEventDisableTiming));
    CK(cudaStreamCreateWithFlags(&stp, cudaStreamNonBlocking));
    ncx::dm_init_slots(st2);
    ncx::dm_set_global(acfg.dm_global);
    CK(cudaEventCreateWithFlags(&ev_pf, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_pfj, cudaEventDisableTiming));
    CK(cudaMalloc(&d_pf_sink, 64));
    use_pf = std::getenv("NCX_PF") ? std::atoi(std::getenv("NCX_PF")) != 0 : (arch.cls == ncx::ArchClass::BW_BIG);
    if (use_pf && !std::getenv("NCX_PF_MODE")) pf_mode = 3;  // 1 = this layer's shared experts, 2 = the next GDP layer's w_in (PRO 6000, 400-token decode: PF off 198.2, mode 2 214.2, mode 3 217.6-221.9)
    if (use_pf && !std::getenv("NCX_PF_BLOCKS")) pf_blocks = std::max(8, arch.sm_count * 11 / 50);  // 0.22 blocks per SM: 188 SMs -> 41 (PRO 6000 sweep: b16 143, b24 175, b32 210, b40 221.9, b44 221.8, b48 217.6, b56 212.3, b64 204.5)
    if (const char* v = std::getenv("NCX_PF_BLOCKS")) { pf_blocks = std::max(1, std::atoi(v)); pf_env_blocks = true; }
    if (const char* v = std::getenv("NCX_PF_MIN_MB")) pf_min = (size_t)std::atoi(v) << 20;
    if (const char* v = std::getenv("NCX_PF_MODE")) { pf_mode = std::atoi(v); pf_env_mode = true; }
    CK(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&ev_emb_done, cudaEventDisableTiming));
    if (cublasCreate(&cb) != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "cublasCreate failed\n"); return false; }
    cublasSetStream(cb, st);
    CK(cudaMalloc(&d_cublas_ws, 32u << 20));
    cublasSetWorkspace(cb, d_cublas_ws, 32u << 20);
    d_amax_id = dalloc<int32_t>(64);
    d_amax_val = dalloc<float>(64);
    d_e8p = dalloc<uint8_t>(2048);
    CK(cudaMemcpy(d_e8p, pack.e8p, 2048, cudaMemcpyHostToDevice));

    // ---------------- trunk ----------------
    size_t used0 = 0;
    {
        size_t fb = 0, tb = 0;
        ncx_mem_info(&fb, &tb);
        used0 = tb - fb;  // CUDA context + cuBLAS handle
    }
    ncx::set_gguf_iq_experts(pack.iq_experts());
    if (pack.iq_experts() && !std::getenv("NCX_W2P")) {
        // Measured across BW_BIG (5090), BW_SMALL (5060 Ti), ADA (4090), AMPERE (3090/3060), TURING (2080 Ti), VOLTA (V100):
        // W2P=2 wins for raw IQ experts (more CTAs/SM for LUT latency hiding); FULL 100% R4 overrides to W2P=4 in setup_experts().
        ncx::set_expert_shapes(acfg.w1_rows_per_warp, 2, acfg.expert_int8 ? 1 : 0);
    }
    embed_t = need("tok_embeddings.weight");
    emb_row_bytes = (size_t)ncx::matrix_bytes(embed_t->code, 1, H);
    emb_host.assign(pack.ptr(*embed_t), pack.ptr(*embed_t) + embed_t->bytes);  // the embedding table stays in RAM (rows are gathered per token)
    CK(cudaMallocHost(&h_emb_raw, (size_t)std::max(Tmax, pp_max) * emb_row_bytes));
    lm_head = up_q("output.weight", VOCAB, H);
    final_norm = up_bf16("norm.weight", 1, H);
    readout = up_f32("wide_residual_readout.read_logit", 3);
    {
        std::vector<uint16_t> ones(LAT, f2bf(1.0f));
        ones768 = dalloc<bf16>(LAT);
        CK(cudaMemcpy(ones768, ones.data(), LAT * 2, cudaMemcpyHostToDevice));
    }
    int moe_slot = 0;
    for (int lid : pack.layer_ids) {
        Layer l;
        l.lid = lid;
        const std::string p = "layers." + std::to_string(lid) + ".";
        if (tensor(p + "attention_norm.weight")) {
            l.attn_norm = up_bf16(p + "attention_norm.weight", 1, H);
            l.a_read = up_f32(p + "attention_connection.reader.read_logit", 3);
            l.a_write = up_f32(p + "attention_connection.writer.write_logit", 3);
            l.a_ret = up_f32(p + "attention_connection.writer.discount.retention_logit", 3);
            if (tensor(p + "attention.w_gdp_in.weight") || tensor(p + "attention.wgate.weight")) {
                l.mixer = 1;
                Gdp& g = l.gdp;
                const int dq_l = gdp_dq(), dk_l = gdp_dk(), dv_l = gdp_dv(), dg_l = gdp_dg();
                const int dd_l = gdp_dd(), db_l = gdp_db(), gh_l = gdp_heads();
                if (tensor(p + "attention.w_gdp_in.weight")) {
                    g.split_in = false;
                    if (tp_on()) {
                        std::vector<std::pair<int64_t, int64_t>> rgs = {
                            {(int64_t)tp_rank * dq_l, dq_l},
                            {(int64_t)DQ + (int64_t)tp_rank * dk_l, dk_l},
                            {(int64_t)(DQ + DK) + (int64_t)tp_rank * dv_l, dv_l},
                            {(int64_t)(DQ + DK + DV) + (int64_t)tp_rank * dg_l, dg_l},
                            {(int64_t)(DQ + DK + DV + DG) + (int64_t)tp_rank * dd_l, dd_l},
                            {(int64_t)(DQ + DK + DV + DG + DD) + (int64_t)tp_rank * db_l, db_l},
                        };
                        g.w_in = up_q_row_slices(p + "attention.w_gdp_in.weight", GDP_FUSED, H, rgs);
                    } else {
                        g.w_in = up_q(p + "attention.w_gdp_in.weight", GDP_FUSED, H);
                    }
                } else {
                    g.split_in = true;
                    g.w_in_parts[0] = up_q_row_slice(p + "attention.wq.weight", DQ, H, (int64_t)tp_rank * dq_l, dq_l);
                    g.w_in_parts[1] = up_q_row_slice(p + "attention.wk.weight", DK, H, (int64_t)tp_rank * dk_l, dk_l);
                    g.w_in_parts[2] = up_q_row_slice(p + "attention.wv.weight", DV, H, (int64_t)tp_rank * dv_l, dv_l);
                    g.w_in_parts[3] = up_q_row_slice(p + "attention.wgate.weight", DG, H, (int64_t)tp_rank * dg_l, dg_l);
                    g.w_in_parts[4] = up_q_row_slice(p + "attention.wdecay.weight", DD, H, (int64_t)tp_rank * dd_l, dd_l);
                    g.w_in_parts[5] = up_q_row_slice(p + "attention.wbeta.weight", DB, H, (int64_t)tp_rank * db_l, db_l);
                }

