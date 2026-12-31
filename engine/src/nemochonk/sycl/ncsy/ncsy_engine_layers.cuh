// ncsy: ncsy_engine_layers.cuh - part 03 of the ncsy_engine split. gdp/dsa/dense_ffn/moe layers, vram expert bookkeeping, promotions
void Engine::gdp_layer(int lid, int Tn) {
    const std::string pf = "layers." + std::to_string(lid) + ".attention.";
    const int gi = gdp_idx.at(lid);
    double tt = now_s();
    if (has(pf + "w_gdp_in.weight")) {
        GEMV_T(pf + "w_gdp_in.weight", xa, proj, Tn);
    } else {
        // Split GGUF GDP input projections: wq(3072), wk(9216), wv(4608), wgate(1536), wdecay(24), wbeta(72) = 18528
        // Quantize xa ONCE and share across all IQ/R4/SOA/Xe2 projections; when gemm2_jobs is enabled, run same-format groups in 1 launch!
        static const char* const kParts[6] = {"wq.weight", "wk.weight", "wv.weight", "wgate.weight", "wdecay.weight", "wbeta.weight"};
        static const int kOffs[6] = {0, 3072, 12288, 16896, 18432, 18456};
        bool quantized = false;
        bool xe2_q8k = false;
        bool xe2_q80 = false;
        const Tensor* pt[6];
        float* pdst[6];
        bool done[6] = {false, false, false, false, false, false};
        for (int p = 0; p < 6; ++p) {
            pt[p] = &T(pf + kParts[p]);
            pdst[p] = (Tn == 1) ? (proj + kOffs[p]) : (y1 + static_cast<size_t>(Tn) * static_cast<size_t>(kOffs[p]));
        }
        if (xe2.gemm2_jobs_on) {
            for (int i = 0; i < 6; ++i) {
                if (done[i] || pt[i]->fwht || !is_xe2_jobs_code(pt[i]->code)) continue;
                const int code = pt[i]->code;
                const int K = pt[i]->cols;
                Xe2State::JobSpec specs[6];
                int idx_map[6];
                int nj = 0;
                for (int j = i; j < 6; ++j) {
                    if (!done[j] && !pt[j]->fwht && pt[j]->code == code && pt[j]->cols == K) {
                        specs[nj] = Xe2State::JobSpec{pt[j]->dev, pdst[j], pt[j]->rows};
                        idx_map[nj] = j;
                        ++nj;
                    }
                }
                if (nj >= 2) {
                    if (xe2_uses_q8_0(code)) {
                        if (!xe2_q80) { xe2.quantize_q80(q, xa, Tn, K); xe2_q80 = true; }
                    } else {
                        if (!xe2_q8k) { xe2.quantize_q8k(q, xa, Tn, K); xe2_q8k = true; }
                    }
                    if (xe2.gemm2_jobs_prequant(q, qc, code, specs, nj, Tn, K)) {
                        for (int k = 0; k < nj; ++k) done[idx_map[k]] = true;
                    }
                }
            }
        }
        auto run_part = [&](int p, float* dst) {
            const Tensor& t = *pt[p];
            if (is_xe2_iq(t.code)) {
                if (xe2_uses_q8_0(t.code)) {
                    if (!xe2_q80) { xe2.quantize_q80(q, xa, Tn, t.cols); xe2_q80 = true; }
                } else {
                    if (!xe2_q8k) { xe2.quantize_q8k(q, xa, Tn, t.cols); xe2_q8k = true; }
                }
                xe2.iq_gemm_prequant(q, t.code, t.dev, dst, Tn, t.rows, t.cols);
            } else if (is_r4_soa(t.code) || is_native_soa(t.code)) {
                if (Tn == 1) {
                    if (!quantized) {
                        iq_quant_x(q, xa, 1, t.cols, iq_qraw, nullptr, nullptr);
                        quantized = true;
                    }
                    iq_esimd_dense(q, t.code, t.dev, t.rows, t.cols, 1, iq_qraw, nullptr, nullptr, dst, iq_tbl);
                } else {
                    if (!quantized) {
                        iq_quant_x(q, xa, Tn, t.cols, nullptr, iq_qt8, nullptr);
                        quantized = true;
                    }
                    iq_esimd_dense(q, t.code, t.dev, t.rows, t.cols, Tn, nullptr, iq_qt8, nullptr, dst, iq_tbl);
                }
            } else {
                mm(t.code, t.dev, t.rows, t.cols, xa, dst, Tn);
            }
        };
        for (int p = 0; p < 6; ++p) {
            if (!done[p]) run_part(p, pdst[p]);
        }
        if (Tn > 1) pack_gdp6_f32(q, y1, proj, Tn);
    }
    tick("gdp_in", tt); tt = now_s();
    static const int abl = std::getenv("NCSY_ABL") ? std::atoi(std::getenv("NCSY_ABL")) : 0;  // timing experiments only (wrong output)
    if (!(Tn == 1 && (abl & 16))) {
        const Tensor& wc = T(pf + "w_conv1d.weight");
        if (multi_slots != nullptr) {
            for (int b = 0; b < Tn; ++b) {
                const int s = multi_slots[b];
                if (wc.code == C_F32) gdp_conv_f32(q, proj + static_cast<size_t>(b) * 18528, 18528, slots[static_cast<size_t>(s)].gdp_prev[gi], reinterpret_cast<const float*>(wc.dev), co + static_cast<size_t>(b) * 16896, 1, 16896);
                else gdp_conv(q, proj + static_cast<size_t>(b) * 18528, 18528, slots[static_cast<size_t>(s)].gdp_prev[gi], reinterpret_cast<const uint16_t*>(wc.dev), co + static_cast<size_t>(b) * 16896, 1, 16896);
            }
            gdp_prep(q, co, proj, 18528, reinterpret_cast<const float*>(T(pf + "decay.A_log").dev), reinterpret_cast<const float*>(T(pf + "decay.dt_bias").dev), qn, kn, beta, decay, Tn);
            tick("gdp_conv_prep", tt); tt = now_s();
            for (int b = 0; b < Tn; ++b) {
                const int s = multi_slots[b];
                gdp_scan_esimd(q, slots[static_cast<size_t>(s)].gdp_S[gi],
                               qn + static_cast<size_t>(b) * 24 * 128,
                               kn + static_cast<size_t>(b) * 72 * 128,
                               co + static_cast<size_t>(b) * 16896,
                               beta + static_cast<size_t>(b) * 72,
                               decay + static_cast<size_t>(b) * 24,
                               gout + static_cast<size_t>(b) * 24 * 64, 1);
            }
            tick("gdp_scan", tt); tt = now_s();
        } else {
            const bool rec = record_hist && mtp.rb_ready && Tn <= MtpState::HIST_SLOTS;
            if (rec) {
                if (wc.code == C_F32) gdp_conv_hist_f32(q, proj, 18528, gdp_prev[gi], mtp.gdp_prev_hist[gi], reinterpret_cast<const float*>(wc.dev), co, Tn, 16896);
                else gdp_conv_hist(q, proj, 18528, gdp_prev[gi], mtp.gdp_prev_hist[gi], reinterpret_cast<const uint16_t*>(wc.dev), co, Tn, 16896);
                gdp_prep(q, co, proj, 18528, reinterpret_cast<const float*>(T(pf + "decay.A_log").dev), reinterpret_cast<const float*>(T(pf + "decay.dt_bias").dev), qn, kn, beta, decay, Tn);
                gdp_scan_hist_esimd(q, gdp_S[gi], mtp.gdp_S_hist[gi], qn, kn, co, beta, decay, gout, Tn);
            } else {
                if (wc.code == C_F32) gdp_conv_f32(q, proj, 18528, gdp_prev[gi], reinterpret_cast<const float*>(wc.dev), co, Tn, 16896);
                else gdp_conv(q, proj, 18528, gdp_prev[gi], reinterpret_cast<const uint16_t*>(wc.dev), co, Tn, 16896);
                gdp_prep(q, co, proj, 18528, reinterpret_cast<const float*>(T(pf + "decay.A_log").dev), reinterpret_cast<const float*>(T(pf + "decay.dt_bias").dev), qn, kn, beta, decay, Tn);
                tick("gdp_conv_prep", tt); tt = now_s();
                gdp_scan_esimd(q, gdp_S[gi], qn, kn, co, beta, decay, gout, Tn);
                tick("gdp_scan", tt); tt = now_s();
            }
        }
        gdp_post(q, gout, proj, 18528, reinterpret_cast<const float*>(T(pf + "o_norm.weight").dev), gu, Tn);
    }
    GEMV_T(pf + "wo.weight", gu, um, Tn);
    tick("gdp_wo", tt);
}

void Engine::dsa_layer(int lid, int Tn) {
    const std::string pf = "layers." + std::to_string(lid) + ".attention.";
    const int di = dsa_idx.at(lid);
    double tt = now_s();
    // xa holds the raw normalized input; wq only needs a rotated copy if fwht is set
    bool xa_quantized = false;
    bool xa_xe2_q8k = false;
    bool xa_xe2_q80 = false;
    auto run_xa_proj = [&](const Tensor& t, float* dst) {
        if (!t.fwht && is_xe2_iq(t.code)) {
            if (xe2_uses_q8_0(t.code)) {
                if (!xa_xe2_q80) { xe2.quantize_q80(q, xa, Tn, t.cols); xa_xe2_q80 = true; }
            } else {
                if (!xa_xe2_q8k) { xe2.quantize_q8k(q, xa, Tn, t.cols); xa_xe2_q8k = true; }
            }
            xe2.iq_gemm_prequant(q, t.code, t.dev, dst, Tn, t.rows, t.cols);
        } else if (!t.fwht && (is_r4_soa(t.code) || is_native_soa(t.code))) {
            if (Tn == 1) {
                if (!xa_quantized) {
                    iq_quant_x(q, xa, 1, t.cols, iq_qraw, nullptr, nullptr);
                    xa_quantized = true;
                }
                iq_esimd_dense(q, t.code, t.dev, t.rows, t.cols, 1, iq_qraw, nullptr, nullptr, dst, iq_tbl);
            } else {
                if (!xa_quantized) {
                    iq_quant_x(q, xa, Tn, t.cols, nullptr, iq_qt8, nullptr);
                    xa_quantized = true;
                }
                iq_esimd_dense(q, t.code, t.dev, t.rows, t.cols, Tn, nullptr, iq_qt8, nullptr, dst, iq_tbl);
            }
        } else if (t.fwht) {
            q.memcpy(xt, xa, sizeof(float) * static_cast<size_t>(Tn) * D);
            fwht128(q, xt, static_cast<size_t>(Tn) * (t.cols / 128));
            mm(t.code, t.dev, t.rows, t.cols, xt, dst, Tn);
        } else {
            mm(t.code, t.dev, t.rows, t.cols, xa, dst, Tn);
        }
    };
    {
        const Tensor& t_wq = T(pf + "wq.weight");
        const Tensor& t_wk = T(pf + "wk.weight");
        const Tensor& t_wv = T(pf + "wv.weight");
        const Tensor& t_ik = T(pf + "indexer.wk.weight");
        const Tensor* dsa_t[4] = {&t_wq, &t_wk, &t_wv, &t_ik};
        float* dsa_y[4] = {qd, kd_tmp, vd_tmp, ikr};
        bool dsa_done[4] = {false, false, false, false};
        if (xe2.gemm2_jobs_on) {
            for (int i = 0; i < 4; ++i) {
                if (dsa_done[i] || dsa_t[i]->fwht || !is_xe2_jobs_code(dsa_t[i]->code)) continue;
                const int code = dsa_t[i]->code;
                const int K = dsa_t[i]->cols;
                Xe2State::JobSpec specs[4];
                int idx_map[4];
                int nj = 0;
                for (int j = i; j < 4; ++j) {
                    if (!dsa_done[j] && !dsa_t[j]->fwht && dsa_t[j]->code == code && dsa_t[j]->cols == K) {
                        specs[nj] = Xe2State::JobSpec{dsa_t[j]->dev, dsa_y[j], dsa_t[j]->rows};
                        idx_map[nj] = j;
                        ++nj;
                    }
                }
                if (nj >= 2) {
                    if (xe2_uses_q8_0(code)) {
                        if (!xa_xe2_q80) { xe2.quantize_q80(q, xa, Tn, K); xa_xe2_q80 = true; }
                    } else {
                        if (!xa_xe2_q8k) { xe2.quantize_q8k(q, xa, Tn, K); xa_xe2_q8k = true; }
                    }
                    if (xe2.gemm2_jobs_prequant(q, qc, code, specs, nj, Tn, K)) {
                        for (int k = 0; k < nj; ++k) dsa_done[idx_map[k]] = true;
                    }
                }
            }
        }
        for (int i = 0; i < 4; ++i) {
            if (!dsa_done[i]) run_xa_proj(*dsa_t[i], dsa_y[i]);
        }
    }
    layernorm_rows(q, ikr, reinterpret_cast<const float*>(T(pf + "indexer.k_norm.weight").dev), reinterpret_cast<const float*>(T(pf + "indexer.k_norm.bias").dev),
                   ik_tmp, Tn, 128, 1e-6f);
    if (multi_slots != nullptr) {
        bool any_sparse = false;
        for (int b = 0; b < Tn; ++b) {
            const SlotState& st = slots[static_cast<size_t>(multi_slots[b])];
            const size_t sp = static_cast<size_t>(st.past);
            f32_to_bf16(q, kd_tmp + static_cast<size_t>(b) * 256, st.kc[di] + sp * 256, 256);
            f32_to_bf16(q, vd_tmp + static_cast<size_t>(b) * 256, st.vc[di] + sp * 256, 256);
            f32_to_bf16(q, ik_tmp + static_cast<size_t>(b) * 128, st.ikc[di] + sp * 128, 128);
            if (st.past + 1 > 2048) any_sparse = true;
        }
        tick("dsa_qkv", tt); tt = now_s();
        if (any_sparse) {
            layernorm_rows(q, xa, reinterpret_cast<const float*>(T(pf + "indexer.q_input_norm.weight").dev), reinterpret_cast<const float*>(T(pf + "indexer.q_input_norm.bias").dev), qin, Tn, D, 1e-6f);
            { const Tensor& t = T(pf + "indexer.wq_b.weight"); mm(t.code, t.dev, t.rows, t.cols, qin, qi, Tn); }
            { const Tensor& t = T(pf + "indexer.weights_proj.weight"); mm(t.code, t.dev, t.rows, t.cols, xa, wi, Tn); }
            scale_inplace(q, wi, static_cast<size_t>(Tn) * 4, 0.04419417382415922f);  // 512^-0.5
            for (int b = 0; b < Tn; ++b) {
                const SlotState& st = slots[static_cast<size_t>(multi_slots[b])];
                if (st.past + 1 > 2048) {
                    dsa_scores(q, qi + static_cast<size_t>(b) * 512, wi + static_cast<size_t>(b) * 4,
                               st.ikc[di], scores, static_cast<size_t>(o.max_ctx), 1, st.past);
                    dsa_topk(q, scores, static_cast<size_t>(o.max_ctx), sel_d + static_cast<size_t>(b) * 2048,
                             1, st.past, 2048, &topk_sc);
                }
            }
        }
        tick("dsa_indexer", tt); tt = now_s();
        static const bool old_dsa = std::getenv("NCSY_OLD_DSA") != nullptr;
        for (int b = 0; b < Tn; ++b) {
            const SlotState& st = slots[static_cast<size_t>(multi_slots[b])];
            const int32_t* sel_b = (st.past + 1 > 2048) ? (sel_d + static_cast<size_t>(b) * 2048) : nullptr;
            if (!old_dsa) {
                dsa_attn_decode2(q, qd + static_cast<size_t>(b) * 4096, st.kc[di], st.vc[di], sel_b, 2048,
                                 ato + static_cast<size_t>(b) * 4096, st.past, dsc, dpart);
            } else {
                dsa_attn_decode(q, qd + static_cast<size_t>(b) * 4096, st.kc[di], st.vc[di], sel_b, 2048,
                                ato + static_cast<size_t>(b) * 4096, st.past, dpart);
            }
        }
        tick("dsa_attn", tt); tt = now_s();
        GEMV_T(pf + "wo.weight", ato, um, Tn);
        tick("dsa_wo", tt);
        return;
    }
    if (!kv_stream_on) {
        uint16_t* Kp = kc[di] + static_cast<size_t>(past) * 256;
        uint16_t* Vp = vc[di] + static_cast<size_t>(past) * 256;
        uint16_t* IKp = ikc[di] + static_cast<size_t>(past) * 128;
        f32_to_bf16(q, kd_tmp, Kp, static_cast<size_t>(Tn) * 256);
        f32_to_bf16(q, vd_tmp, Vp, static_cast<size_t>(Tn) * 256);
        f32_to_bf16(q, ik_tmp, IKp, static_cast<size_t>(Tn) * 128);
    } else {
        const KvStreamLayer& ks = kv_stream[static_cast<size_t>(di)];
        if (ks.host_cap == 0) {
            // Lazy mode, context fits 100% inside VRAM hot window (identity-mapped, 0 host RAM, 0 PCIe traffic)
            f32_to_bf16(q, kd_tmp, ks.d_res_kc + static_cast<size_t>(past) * 256, static_cast<size_t>(Tn) * 256);
            f32_to_bf16(q, vd_tmp, ks.d_res_vc + static_cast<size_t>(past) * 256, static_cast<size_t>(Tn) * 256);
            f32_to_bf16(q, ik_tmp, ks.d_res_ikc + static_cast<size_t>(past) * 128, static_cast<size_t>(Tn) * 128);
        } else if (Tn == 1) {
            // Decode single token: write BF16 into VRAM hot slot + stream-ordered copy to authoritative pinned host USM
            const int slot = (past < ks.sink_cells) ? past : (ks.sink_cells + ((past - ks.sink_cells) & ks.recent_mask));
            uint16_t* dk = ks.d_res_kc + static_cast<size_t>(slot) * 256;
            uint16_t* dv = ks.d_res_vc + static_cast<size_t>(slot) * 256;
            uint16_t* di_p = ks.d_res_ikc + static_cast<size_t>(slot) * 128;
            f32_to_bf16(q, kd_tmp, dk, 256);
            f32_to_bf16(q, vd_tmp, dv, 256);
            f32_to_bf16(q, ik_tmp, di_p, 128);
            q.memcpy(ks.h_kc + static_cast<size_t>(past) * 256, dk, kKvKRowBytes);
            q.memcpy(ks.h_vc + static_cast<size_t>(past) * 256, dv, kKvVRowBytes);
            q.memcpy(ks.h_ikc + static_cast<size_t>(past) * 128, di_p, kKvIkRowBytes);
        } else if (kv_host_dma && kv_stage.valid()) {
            // Bulk prompt append: convert in VRAM stage + stream-ordered bulk D2H unstage_to_host + D2D hot-window mirror
            for (int off = 0; off < Tn; off += kv_stage.cap_rows) {
                const int cnt = std::min(kv_stage.cap_rows, Tn - off);
                f32_to_bf16(q, kd_tmp + static_cast<size_t>(off) * 256, kv_stage.d_kc, static_cast<size_t>(cnt) * 256);
                f32_to_bf16(q, vd_tmp + static_cast<size_t>(off) * 256, kv_stage.d_vc, static_cast<size_t>(cnt) * 256);
                f32_to_bf16(q, ik_tmp + static_cast<size_t>(off) * 128, kv_stage.d_ikc, static_cast<size_t>(cnt) * 128);
                kv_stage.unstage_to_host(q, ks, past + off, cnt);
            }
        } else {
            f32_to_bf16(q, kd_tmp, ks.h_kc + static_cast<size_t>(past) * 256, static_cast<size_t>(Tn) * 256);
            f32_to_bf16(q, vd_tmp, ks.h_vc + static_cast<size_t>(past) * 256, static_cast<size_t>(Tn) * 256);
            f32_to_bf16(q, ik_tmp, ks.h_ikc + static_cast<size_t>(past) * 128, static_cast<size_t>(Tn) * 128);
            ks.mirror_from_stage(q, ks.h_kc + static_cast<size_t>(past) * 256,
                                 ks.h_vc + static_cast<size_t>(past) * 256,
                                 ks.h_ikc + static_cast<size_t>(past) * 128, past, Tn);
        }
    }
    tick("dsa_qkv", tt); tt = now_s();
    const int kvlen = past + Tn;
    const bool use_stream_view = kv_stream_on && (kvlen > kv_stream[static_cast<size_t>(di)].res_cells);
    const uint16_t* flat_k = kv_stream_on ? kv_stream[static_cast<size_t>(di)].d_res_kc : kc[di];
    const uint16_t* flat_v = kv_stream_on ? kv_stream[static_cast<size_t>(di)].d_res_vc : vc[di];
    const uint16_t* flat_ik = kv_stream_on ? kv_stream[static_cast<size_t>(di)].d_res_ikc : ikc[di];
    KvStreamView k_sv{}, v_sv{}, ik_sv{};
    if (use_stream_view) {
        const KvStreamLayer& ks = kv_stream[static_cast<size_t>(di)];
        const int recent_lo = std::max(ks.sink_cells, kvlen - ks.recent_cells);
        k_sv = KvStreamView{ks.h_kc, ks.d_res_kc, ks.sink_cells, ks.recent_mask, recent_lo};
        v_sv = KvStreamView{ks.h_vc, ks.d_res_vc, ks.sink_cells, ks.recent_mask, recent_lo};
        ik_sv = KvStreamView{ks.h_ikc, ks.d_res_ikc, ks.sink_cells, ks.recent_mask, recent_lo};
    }
    const int32_t* sel = nullptr;
    if (kvlen > 2048) {
        layernorm_rows(q, xa, reinterpret_cast<const float*>(T(pf + "indexer.q_input_norm.weight").dev), reinterpret_cast<const float*>(T(pf + "indexer.q_input_norm.bias").dev), qin, Tn, D, 1e-6f);
        { const Tensor& t = T(pf + "indexer.wq_b.weight"); mm(t.code, t.dev, t.rows, t.cols, qin, qi, Tn); }
        { const Tensor& t = T(pf + "indexer.weights_proj.weight"); mm(t.code, t.dev, t.rows, t.cols, xa, wi, Tn); }
        scale_inplace(q, wi, static_cast<size_t>(Tn) * 4, 0.04419417382415922f);  // 512^-0.5
        for (int t0 = 0; t0 < Tn; t0 += scores_rows) {
            const int tn = std::min(scores_rows, Tn - t0);
            if (use_stream_view) {
                dsa_scores_streamed(q, qi + static_cast<size_t>(t0) * 512, wi + static_cast<size_t>(t0) * 4, ik_sv, scores, static_cast<size_t>(o.max_ctx), tn, past + t0);
            } else {
                dsa_scores(q, qi + static_cast<size_t>(t0) * 512, wi + static_cast<size_t>(t0) * 4, flat_ik, scores, static_cast<size_t>(o.max_ctx), tn, past + t0);
            }
            dsa_topk(q, scores, static_cast<size_t>(o.max_ctx), sel_d + static_cast<size_t>(t0) * 2048, tn, past + t0, 2048, &topk_sc);
        }
        sel = sel_d;
    }
    tick("dsa_indexer", tt); tt = now_s();
    static const int abl2 = std::getenv("NCSY_ABL") ? std::atoi(std::getenv("NCSY_ABL")) : 0;
    static const bool old_dsa = std::getenv("NCSY_OLD_DSA") != nullptr;
    if (Tn == 1 && (abl2 & 64)) {}
    else if (use_stream_view) {
        if (Tn == 1 && !old_dsa) dsa_attn_decode2_streamed(q, qd, k_sv, v_sv, sel, 2048, ato, past, dsc, dpart);
        else if (Tn >= 2 && Tn <= 8 && !old_dsa) dsa_attn_verify2_streamed(q, qd, k_sv, v_sv, sel, 2048, ato, past, Tn, dsc, dpart);
        else if (Tn == 1) dsa_attn_decode_streamed(q, qd, k_sv, v_sv, sel, 2048, ato, past, dpart);
        else dsa_attn_streamed(q, qd, k_sv, v_sv, sel, 2048, ato, Tn, past);
    }
    else if (Tn == 1 && !old_dsa) dsa_attn_decode2(q, qd, flat_k, flat_v, sel, 2048, ato, past, dsc, dpart);
    else if (Tn >= 2 && Tn <= 8 && !old_dsa) {
        // Single-launch multi-row bit-exact verify attention (matches T=1 dsa_attn_decode2 bit-for-bit!)
        dsa_attn_verify2(q, qd, flat_k, flat_v, sel, 2048, ato, past, Tn, dsc, dpart);
    }
    else if (Tn == 1) dsa_attn_decode(q, qd, flat_k, flat_v, sel, 2048, ato, past, dpart);
    else dsa_attn(q, qd, flat_k, flat_v, sel, 2048, ato, Tn, past);
    tick("dsa_attn", tt); tt = now_s();
    GEMV_T(pf + "wo.weight", ato, um, Tn);
    tick("dsa_wo", tt);
}

void Engine::dense_ffn(int lid, int Tn) {
    const std::string pf = "layers." + std::to_string(lid) + ".ffn.ffn.";
    GEMV_T(pf + "w1.weight", xb, hbuf, Tn);
    relu2(q, hbuf, static_cast<size_t>(Tn) * T(pf + "w1.weight").rows);
    GEMV_T(pf + "w2.weight", hbuf, uf, Tn);
}

void Engine::moe_layer_simple(int lid, int Tn) {
    // xa = routed-expert input (shortcut reader on the pre-mixer state), xb = shared-expert input
    const std::string pf = "layers." + std::to_string(lid) + ".";
    int slot = 0;
    for (size_t i = 0; i < moe_lids.size(); ++i) if (moe_lids[i] == lid) slot = static_cast<int>(i);
    double t0 = now_s();
    route_moe(pf, xa, Tn);
    { const Tensor& t = T(pf + "routed_expert_down_proj.weight"); mm(t.code, t.dev, t.rows, t.cols, xa, zin, Tn); }
    std::vector<int32_t> idx(static_cast<size_t>(Tn) * 10);
    q.memcpy(idx.data(), idx_d, idx.size() * 4).wait();
    tick("moe_route", t0);
    t0 = now_s();
    if (Tn == 1 && uniform_flags) {
        const ExpertEntry* en[10];
        uint8_t* slab[10];
        for (int j = 0; j < 10; ++j) slab[j] = expert_slab(slot, idx[j], en[j], j);
        for (int j = 0; j < 10; ++j) {
            items_h[j] = MultiItem{slab[j], xin10 + j * 768, h10 + j * 4096, en[j]->w1_code, 0};
            items_h[10 + j] = MultiItem{slab[j] + en[j]->w2_off, h10 + j * 4096, eo + j * 768, en[j]->w2_code, 0};
        }
        q.memcpy(items_d, items_h, 20 * sizeof(MultiItem));
        replicate_row(q, zin, xin10, 10, 768);
        uint32_t m1 = 0, m2 = 0;  // MXFP4 expert slabs are NOT rotated even though the pack sets flags=3 on every slab (found by nc-cuda)
        for (int j = 0; j < 10; ++j) {
            if ((en[j]->flags & 1) && en[j]->w1_code != C_MXFP4) m1 |= 1u << j;
            if ((en[j]->flags & 2) && en[j]->w2_code != C_MXFP4) m2 |= 1u << j;
        }
        fwht128(q, xin10, 10 * 6, m1, 6);
        gemv_multi(q, items_d, 10, 4096, 768, e8p);
        relu2(q, h10, 10 * 4096);
        fwht128(q, h10, 10 * 32, m2, 32);
        gemv_multi(q, items_d + 10, 10, 768, 4096, e8p);
    } else {
    // group (t,j) by expert; one upload of all row/position lists, then no host waits between experts (in-order queue)
    std::vector<std::vector<int32_t>> byexp(512);
    for (int t = 0; t < Tn; ++t) for (int j = 0; j < 10; ++j) byexp[idx[static_cast<size_t>(t) * 10 + j]].push_back(t * 10 + j);
    std::vector<int32_t> rows_all, pos_all;
    rows_all.reserve(static_cast<size_t>(Tn) * 10);
    pos_all.reserve(static_cast<size_t>(Tn) * 10);
    std::vector<int> off(513, 0);
    for (int e = 0; e < 512; ++e) {
        off[e] = static_cast<int>(rows_all.size());
        for (int p : byexp[e]) { rows_all.push_back(p / 10); pos_all.push_back(p); }
    }
    off[512] = static_cast<int>(rows_all.size());
    q.memcpy(rows_d, rows_all.data(), rows_all.size() * 4);
    q.memcpy(pos_d, pos_all.data(), pos_all.size() * 4);
    int miss_slot = 0;
    for (int e = 0; e < 512; ++e) {
        const int R = off[e + 1] - off[e];
        if (R == 0) continue;
        const ExpertEntry* en;
        const uint8_t* slab = expert_slab(slot, e, en, exp_dev[slot * 512 + e] ? -1 : (miss_slot++ % kScratch));
        gather_rows(q, zin, rows_d + off[e], xin, R, 768);
        if ((en->flags & 1) && en->w1_code != C_MXFP4) fwht128(q, xin, static_cast<size_t>(R) * 6);
        mm(en->w1_code, slab, 4096, 768, xin, hbuf, R);
        relu2(q, hbuf, static_cast<size_t>(R) * 4096);
        if ((en->flags & 2) && en->w2_code != C_MXFP4) fwht128(q, hbuf, static_cast<size_t>(R) * 32);
        mm(en->w2_code, slab + en->w2_off, 768, 4096, hbuf, obuf, R);
        scatter_rows(q, obuf, pos_d + off[e], eo, R, 768);
    }
    q.wait();
    }
    tick("moe_experts", t0);
    t0 = now_s();
    moe_combine(q, eo, wts, zr, Tn);
    rms_rows(q, zr, has(pf + "routed_expert_norm.weight") ? reinterpret_cast<const float*>(T(pf + "routed_expert_norm.weight").dev) : nullptr, zn, Tn, 768, 1e-5f);
    { const Tensor& t = T(pf + "routed_expert_up_proj.weight"); mm(t.code, t.dev, t.rows, t.cols, zn, ur, Tn); }
    GEMV_T(pf + "shared_experts.w1.weight", xb, hbuf, Tn);
    relu2(q, hbuf, static_cast<size_t>(Tn) * T(pf + "shared_experts.w1.weight").rows);
    GEMV_T(pf + "shared_experts.w2.weight", hbuf, us, Tn);
    add_inplace(q, ur, us, static_cast<size_t>(Tn) * D);
    q.memcpy(uf, ur, sizeof(float) * static_cast<size_t>(Tn) * D);
    tick("moe_shared", t0);
}

void Engine::touch_vram_expert(int i) {
    const int si = exp_slot_idx[i];
    if (si < 0) return;
    auto it = vram_classes.find(slab_class(i));
    if (it == vram_classes.end()) return;
    VramSlot& s = it->second[static_cast<size_t>(si)];
    s.last_use = cache_tick;
    if (s.hits < 65535u) ++s.hits;
    heat_add(i, 1.0);
}

void Engine::record_miss_expert(int i) {
    if (adaptive_on()) {
        heat_add(i, 1.0);
        if (exp_dev[i] == nullptr && !exp_in_promo[i] && !miss_seen[static_cast<size_t>(i)]) {
            miss_seen[static_cast<size_t>(i)] = 1;
            miss_list.push_back(i);
        }
        return;
    }
    if (!dyn_cache || exp_dev[i] != nullptr || exp_in_promo[i]) return;
    ++exp_miss_cnt[i];
    // Promote after 2 misses (strong temporal locality during generation) when the size class has VRAM slots
    if (exp_miss_cnt[i] >= 2u && pending_promos.size() < 4) {
        const uint32_t ck = slab_class(i);
        auto it = vram_classes.find(ck);
        if (it != vram_classes.end() && it->second.size() >= 8) {
            exp_in_promo[i] = 1;
            pending_promos.push_back(PromoReq{i, ck});
        }
    }
}

void Engine::heat_init() {
    if (!adaptive_cache || !dyn_cache || ents.empty() || n_resident == 0 || n_resident == static_cast<int>(ents.size())) return;
    exp_heat.assign(ents.size(), 0.0);
    miss_seen.assign(ents.size(), 0);
    moved.assign(ents.size(), 0);
    // Seed: the steady-state heat of an expert that is routed with its prior probability (10 of 512 per token and layer).
    const double steady = heat_half / 0.6931471805599453;
    for (size_t l = 0; l * 512 < ents.size(); ++l) {
        const size_t b = l * 512, e = std::min(ents.size(), b + 512);
        double sum = 0.0;
        for (size_t i = b; i < e && i < prior.size(); ++i) sum += std::max(0.f, prior[i]);
        for (size_t i = b; i < e; ++i)
            exp_heat[i] = steady * (sum > 0.0 ? 10.0 * std::max(0.f, prior[i]) / sum : 10.0 / 512.0);
    }
    for (auto& p : promo_pin) p = halloc<uint8_t>(scratch_bytes);
    if (!is_gguf)
        for (const auto& kv : vram_classes)
            for (int k = 0; k < kPromoPin; ++k)
                if (auto* p = static_cast<uint8_t*>(sycl::malloc_host(kv.first, q))) spare_slabs[kv.first].push_back(p);
    std::fprintf(stderr, "[ncsy] adaptive expert cache: on (half-life %.0f tokens, %d swaps per pass, %d after a prompt)\n",
                 heat_half, promo_step, promo_bulk);
}

void Engine::heat_advance(int tokens) {
    if (exp_heat.empty()) return;
    heat_time += tokens;
    if (heat_time > 512.0 * heat_half) {
        const double k = std::exp2(-heat_time / heat_half);
        for (double& h : exp_heat) h *= k;
        heat_time = 0.0;
    }
    heat_gain = std::exp2(heat_time / heat_half);
}

// Pair the hottest candidates with the coldest resident experts of the same slab size. `idle`: no kernel is in flight,
// so an expert used in the last pass may go as well. A victim keeps its RAM copy or trades places with the candidate.
void Engine::pick_swaps(std::vector<int>& cands, size_t max_n, bool idle, std::vector<Swap>& out) {
    out.clear();
    if (cands.empty() || max_n == 0) return;
    const size_t keep = std::min(cands.size(), max_n * 2);
    std::partial_sort(cands.begin(), cands.begin() + static_cast<std::ptrdiff_t>(keep), cands.end(),
                      [&](int a, int b) { return exp_heat[a] != exp_heat[b] ? exp_heat[a] > exp_heat[b] : a < b; });
    cands.resize(keep);
    std::unordered_map<uint32_t, std::vector<int>> by_class;
    for (int c : cands) by_class[slab_class(c)].push_back(c);
    std::vector<std::pair<double, int>> vic;
    for (auto& kv : by_class) {
        auto it = vram_classes.find(kv.first);
        if (it == vram_classes.end()) continue;
        const auto& vec = it->second;
        vic.clear();
        for (size_t s = 0; s < vec.size(); ++s) {
            const int o = vec[s].owner;
            if (!vec[s].ptr || o < 0 || (is_gguf && !backed(o))) continue;
            const ExpertEntry& oe = ents[static_cast<size_t>(o)];
            if (oe.w1_code == C_E8P4 || oe.w1_code == C_S3K4 || oe.w2_code == C_E8P4 || oe.w2_code == C_S3K4) continue;
            if (!idle && vec[s].last_use + 1 >= cache_tick) continue;
            vic.push_back({exp_heat[o], static_cast<int>(s)});
        }
        const size_t n = std::min(vic.size(), kv.second.size());
        std::partial_sort(vic.begin(), vic.begin() + static_cast<std::ptrdiff_t>(n), vic.end());
        for (size_t k = 0; k < n; ++k) {
            const double hc = exp_heat[kv.second[k]], hv = vic[k].first;
            if (hc <= 1.2 * hv + 2.0 * heat_gain) break;  // a swap costs one slab copy: it must save more than that
            // an exchange needs the pinned slab of the candidate; without one only a backed victim can go
            if (!backed(vec[static_cast<size_t>(vic[k].second)].owner) &&
                (!exp_host[kv.second[k]] || spare_slabs[kv.first].size() < static_cast<size_t>(kPromoPin))) continue;
            out.push_back(Swap{kv.second[k], vic[k].second, kv.first, hc - hv});
        }
    }
    std::sort(out.begin(), out.end(), [](const Swap& a, const Swap& b) { return a.gain != b.gain ? a.gain > b.gain : a.cand < b.cand; });
    if (out.size() > max_n) out.resize(max_n);
}

sycl::event Engine::start_swap(const Swap& s, uint8_t* staged) {
    VramSlot& vs = vram_classes.at(s.cls_key)[static_cast<size_t>(s.slot_idx)];
    if (!vs.ptr || vs.owner < 0) return qc.ext_oneapi_submit_barrier();
    const int victim = vs.owner;
    exp_dev[victim] = nullptr;
    exp_slot_idx[victim] = -1;
    exp_miss_cnt[victim] = 0;
    vs.owner = -1;
    exp_in_promo[s.cand] = 1;
    moved[static_cast<size_t>(victim)] = moved[static_cast<size_t>(s.cand)] = 1;
    const size_t bb = is_gguf ? static_cast<size_t>(layer_gpu_bytes[static_cast<size_t>(s.cand / 512)]) : static_cast<size_t>(ents[s.cand].body_bytes);
    uint8_t* out = nullptr;
    if (!backed(victim)) {
        auto& sp = spare_slabs.at(s.cls_key);
        out = sp.back();
        sp.pop_back();
        qc.memcpy(out, vs.ptr, static_cast<size_t>(ents[victim].body_bytes));  // qc is in-order: read out before the overwrite
    }
    sycl::event ev = qc.memcpy(vs.ptr, staged ? staged : exp_host[s.cand], bb);
    if (out) {
        exp_host[victim] = out;
        swapped_out.push_back({s.cls_key, exp_host[s.cand]});  // free once the copies are done (complete_active_promos)
        exp_host[s.cand] = nullptr;
    }
    active_promos.push_back(ActivePromo{s.cand, victim, s.cls_key, s.slot_idx, ev});
    return ev;
}

void Engine::verify_cache() {
    if (is_gguf || moved.empty()) return;
    complete_active_promos();
    q.wait();
    qc.wait();
    size_t n = 0, bad = 0, lost = 0;
    for (size_t i = 0; i < ents.size(); ++i) {
        if (!moved[i]) continue;
        ++n;
        const uint8_t* want = sec4 + ents[i].body_off;
        const size_t bb = ents[i].body_bytes;
        if (!exp_dev[i] && !backed(static_cast<int>(i))) ++lost;
        if (exp_host[i] && std::memcmp(exp_host[i], want, bb) != 0) ++bad;
        if (exp_dev[i]) {
            qc.memcpy(promo_pin[0], exp_dev[i], bb).wait();
            if (std::memcmp(promo_pin[0], want, bb) != 0) ++bad;
        }
    }
    std::fprintf(stderr, "[ncsy] [cache] verify: %zu moved experts, %zu wrong copies, %zu without a copy\n", n, bad, lost);
}

void Engine::bulk_exchange() {
    bulk_due = false;
    if (!adaptive_on() || promo_bulk <= 0) return;
    const double t0 = now_s();
    complete_active_promos();
    std::vector<int> cands;
    for (size_t i = 0; i < ents.size(); ++i) if (!exp_dev[i]) cands.push_back(static_cast<int>(i));
    std::vector<Swap> sw;
    pick_swaps(cands, static_cast<size_t>(promo_bulk), true, sw);
    if (sw.empty()) return;
    q.wait();
    qc.wait();
    auto direct = [&](int i) { return exp_host[i] != nullptr && (!is_gguf || exp_host_soa); };
    for (size_t b = 0; b < sw.size(); b += kPromoPin) {
        const int n = static_cast<int>(std::min<size_t>(kPromoPin, sw.size() - b));
        bool any = false;
        for (int k = 0; k < n; ++k) any = any || !direct(sw[b + static_cast<size_t>(k)].cand);
        if (any) {
            pool->run(n, [&](int k) {
                const int c = sw[b + static_cast<size_t>(k)].cand;
                if (direct(c)) return;
                if (is_gguf) gguf_stage_expert_host(c, promo_pin[k]);
                else std::memcpy(promo_pin[k], expert_host_ptr(c), ents[c].body_bytes);
            });
        }
        for (int k = 0; k < n; ++k) {
            const Swap& s = sw[b + static_cast<size_t>(k)];
            start_swap(s, direct(s.cand) ? nullptr : promo_pin[k]);
        }
        complete_active_promos();  // gives the spare slabs back for the next batch
    }
    n_bulk += static_cast<long>(sw.size());
    complete_active_promos();
    static const bool stats = std::getenv("NCSY_CACHE_STATS") != nullptr;
    if (stats) std::fprintf(stderr, "[ncsy] [cache] bulk exchange: %zu experts in %.0f ms\n", sw.size(), (now_s() - t0) * 1000.0);
}

void Engine::launch_pending_promos() {
    if (adaptive_on()) {
        if (miss_list.empty()) return;
        for (int c : miss_list) miss_seen[static_cast<size_t>(c)] = 0;
        std::vector<Swap> sw;
        // while a prompt borrows expert memory its slots are buffers, not experts
        if (active_promos.empty() && !pp_borrowed) pick_swaps(miss_list, static_cast<size_t>(promo_step), false, sw);
        miss_list.clear();
        for (size_t k = 0; k < sw.size(); ++k) {
            const int c = sw[k].cand;
            uint8_t* staged = nullptr;
            if (!exp_host[c] || (is_gguf && !exp_host_soa)) {
                staged = promo_pin[k];
                if (is_gguf) gguf_stage_expert_host(c, staged);
                else std::memcpy(staged, expert_host_ptr(c), ents[c].body_bytes);
            }
            start_swap(sw[k], staged);
        }
        return;
    }
    if (pending_promos.empty()) return;
    int pslot = 0;
    for (const PromoReq& req : pending_promos) {
        if (pslot >= 4 || exp_dev[req.cand] != nullptr) {
            exp_in_promo[req.cand] = 0;
            continue;
        }
        auto it = vram_classes.find(req.cls_key);
        if (it == vram_classes.end() || it->second.empty()) {
            exp_in_promo[req.cand] = 0;
            continue;
        }
        auto& vec = it->second;
        // Protect the hottest 75% prior-seeded head; only evict truly cold victims from the bottom 25% tail!
        const size_t tail_beg = fixed_slots(vec.size());
        const size_t tail_len = vec.size() - tail_beg;
        if (tail_len < 4) {
            exp_in_promo[req.cand] = 0;
            continue;
        }
        size_t& clk = vram_clock[req.cls_key];
        const size_t nscan = std::min<size_t>(16, tail_len);
        int best_idx = -1;
        double best_score = 1e30;
        for (size_t k = 0; k < nscan; ++k) {
            const size_t si = tail_beg + ((clk + k) % tail_len);
            const VramSlot& s = vec[si];
            if (!s.ptr || s.owner < 0) continue;  // trimmed or already in-flight
            if (s.last_use + 8 >= cache_tick) continue;  // used recently
            if (s.hits > 1) continue;  // actively hit in this session
            const double age = static_cast<double>(cache_tick - s.last_use);
            const double sc = static_cast<double>(s.hits) * 10.0 + static_cast<double>(prior[s.owner]) * 10000.0 - age * 0.05;
            if (sc < best_score) {
                best_score = sc;
                best_idx = static_cast<int>(si);
            }
        }
        clk = (clk + nscan) % tail_len;
        if (best_idx < 0) {
            exp_in_promo[req.cand] = 0;
            continue;
        }
        VramSlot& vs = vec[static_cast<size_t>(best_idx)];
        const int victim = vs.owner;
        exp_dev[victim] = nullptr;
        exp_slot_idx[victim] = -1;
        exp_miss_cnt[victim] = 0;
        vs.owner = -1;
        const size_t bb = is_gguf ? static_cast<size_t>(layer_gpu_bytes[static_cast<size_t>(req.cand / 512)]) : static_cast<size_t>(ents[req.cand].body_bytes);
        const uint8_t* src = (is_gguf && !exp_host_soa) ? nullptr : exp_host[req.cand];
        if (!src) {
            // Stage (and for GGUF, transpose to SOA-16) into a reserved pinned slot for async PCIe DMA
            uint8_t* pbuf = pin[kScratch - 1 - pslot];
            if (is_gguf) gguf_stage_expert_host(req.cand, pbuf);
            else std::memcpy(pbuf, expert_host_ptr(req.cand), bb);
            src = pbuf;
        }
        sycl::event ev = qc.memcpy(vs.ptr, src, bb);
        active_promos.push_back(ActivePromo{req.cand, victim, req.cls_key, best_idx, ev});
        ++pslot;
    }
    pending_promos.clear();
}

void Engine::complete_active_promos() {
    if (active_promos.empty()) return;
    size_t ed_upd_n = 0;
    const size_t ed_upd_cap = static_cast<size_t>(2 * kPromoPin);
    for (auto& ap : active_promos) {
        ap.ev.wait();
        auto& vec = vram_classes.at(ap.cls_key);
        VramSlot& vs = vec[static_cast<size_t>(ap.slot_idx)];
        vs.owner = ap.cand;
        vs.last_use = cache_tick;
        vs.hits = 2;
        exp_dev[ap.cand] = vs.ptr;
        exp_slot_idx[ap.cand] = ap.slot_idx;
        exp_miss_cnt[ap.cand] = 0;
        exp_in_promo[ap.cand] = 0;
        ++n_promotions;
        if (async_ok && ed_d) {
            auto fill_ed = [&](int id) {
                const ExpertEntry& e = ents[id];
                const size_t sl = static_cast<size_t>(id / 512);
                ExpDev d{};
                d.ptr = exp_dev[id] ? exp_dev[id] : exp_host[id];
                d.w2_off = is_gguf ? layer_w2_off[sl] : e.w2_off;
                d.w1_code = static_cast<uint8_t>(is_gguf ? layer_w1_code[sl] : e.w1_code);
                d.w2_code = static_cast<uint8_t>(is_gguf ? layer_w2_code[sl] : e.w2_code);
                d.rot1 = is_gguf ? 0 : (((e.flags & 1) && e.w1_code != C_MXFP4) ? 1 : 0);
                d.rot2 = is_gguf ? 0 : (((e.flags & 2) && e.w2_code != C_MXFP4) ? 1 : 0);
                d.vram = exp_dev[id] ? 1 : 0;
                return d;
            };
            if (ed_upd_n + 2 > ed_upd_cap) {
                q.wait();
                ed_upd_n = 0;
            }
            ed_upd_h[ed_upd_n] = fill_ed(ap.victim);
            ed_upd_h[ed_upd_n + 1] = fill_ed(ap.cand);
            q.memcpy(ed_d + ap.victim, &ed_upd_h[ed_upd_n], sizeof(ExpDev));
            q.memcpy(ed_d + ap.cand, &ed_upd_h[ed_upd_n + 1], sizeof(ExpDev));
            ed_upd_n += 2;
        }
    }
    if (ed_upd_n > 0) q.wait();
    active_promos.clear();
    for (const auto& p : swapped_out) spare_slabs[p.first].push_back(p.second);
    swapped_out.clear();
}

void Engine::run_block(int bi, int Tn, int) {
    const int lid = lids[bi];
    const std::string pf = "layers." + std::to_string(lid) + ".";
    float* pre = cur;
    float* mid = pre;
    double t0;
    const bool has_attn = has(pf + "attention_norm.weight");
    const bool has_ffn = has(pf + "ffn_norm.weight");
    const bool has_moe = has_ffn && !has(pf + "ffn.ffn.w1.weight");
    const bool do_early_moe = (Tn >= 1 && Tn <= 8 && has_attn && has_moe && uniform_flags && !async_ok && cpu_moe_on && !(g_abl & 32));
    static const bool simple_moe = std::getenv("NCSY_SIMPLE_MOE") != nullptr;
    const bool do_early_pf = (Tn > 8 && has_attn && has_moe && !simple_moe);

    if (do_early_moe) {
        // ShortcutMoE reads `pre` (pre-mixer state): route early BEFORE mixer runs on GPU (zero q.wait()!).
        float sa[3];
        for (int s = 0; s < 3; ++s) sa[s] = hc_read(pf + "shortcut_moe_reader.read_logit", s);
        wide_read_rms(q, pre, sa[0], sa[1], sa[2], reinterpret_cast<const float*>(T(pf + "shortcut_moe_pre_norm.weight").dev), xsc, Tn, D, 1e-5f);
        moe_early_start(lid, Tn);
    } else if (do_early_pf) {
        // Prefill early ShortcutMoE routing: compute gate + route + down_proj + async idx_h D2H BEFORE mixer overwrites xa!
        const double tr0 = now_s();
        float sa[3];
        for (int s = 0; s < 3; ++s) sa[s] = hc_read(pf + "shortcut_moe_reader.read_logit", s);
        wide_read_rms(q, pre, sa[0], sa[1], sa[2], reinterpret_cast<const float*>(T(pf + "shortcut_moe_pre_norm.weight").dev), xa, Tn, D, 1e-5f);
        route_moe(pf, xa, Tn);
        { const Tensor& t = T(pf + "routed_expert_down_proj.weight"); mm(t.code, t.dev, t.rows, t.cols, xa, zin, Tn); }
        ev_pf_route = q.memcpy(idx_h, idx_d, static_cast<size_t>(Tn) * 10 * sizeof(int32_t));
        pf_early_active = true;
        tick("moe_route", tr0);
    }

    if (has_attn) {
        float a[3], w[3], g[3];
        coeffs(*this, pf + "attention_connection.reader.read_logit", pf + "attention_connection.writer.write_logit", pf + "attention_connection.writer.discount.retention_logit", a, w, g);
        t0 = now_s();
        if (!(Tn == 1 && (g_abl & 32))) wide_read_rms(q, pre, a[0], a[1], a[2], reinterpret_cast<const float*>(T(pf + "attention_norm.weight").dev), xa, Tn, D, 1e-5f);
        if (is_gdp_layer(lid)) { gdp_layer(lid, Tn); tick("gdp", t0); }
        else { dsa_layer(lid, Tn); tick("dsa", t0); }
        if (!(Tn == 1 && (g_abl & 32))) wide_write(q, pre, um, st_m, w[0], w[1], w[2], g[0], g[1], g[2], Tn, D);
        mid = st_m;
    }
    if (has_ffn) {
        float a[3], w[3], g[3];
        coeffs(*this, pf + "ffn_connection.reader.read_logit", pf + "ffn_connection.writer.write_logit", pf + "ffn_connection.writer.discount.retention_logit", a, w, g);
        t0 = now_s();
        if (!(Tn == 1 && (g_abl & 32))) wide_read_rms(q, mid, a[0], a[1], a[2], reinterpret_cast<const float*>(T(pf + "ffn_norm.weight").dev), xb, Tn, D, 1e-5f);
        if (!has_moe) {
            dense_ffn(lid, Tn);
            tick("dense", t0);
        } else if (do_early_moe) {
            moe_early_finish(lid, Tn);
        } else if (do_early_pf) {
            moe_layer(lid, Tn);
        } else {
            float sa[3], sw[3], sg[3];
            for (int s = 0; s < 3; ++s) sa[s] = hc_read(pf + "shortcut_moe_reader.read_logit", s);
            (void)sw; (void)sg;
            if (!(Tn == 1 && (g_abl & 32))) wide_read_rms(q, pre, sa[0], sa[1], sa[2], reinterpret_cast<const float*>(T(pf + "shortcut_moe_pre_norm.weight").dev), xa, Tn, D, 1e-5f);
            moe_layer(lid, Tn);
        }
        if (mid == cur) {  // dense-only block: write into the other buffer
            if (!(Tn == 1 && (g_abl & 32))) wide_write(q, mid, uf, alt, w[0], w[1], w[2], g[0], g[1], g[2], Tn, D);
            std::swap(cur, alt);
        } else {  // `pre` (= cur) is no longer needed once the shortcut reader ran
            if (!(Tn == 1 && (g_abl & 32))) wide_write(q, mid, uf, cur, w[0], w[1], w[2], g[0], g[1], g[2], Tn, D);
        }
    } else {
        // M-only block: the new state is `mid`
        if (mid == st_m) std::swap(cur, st_m);
    }
}

static void trace_state(Engine& E, int lid, int Tn, const char* what) {
    std::vector<float> h(static_cast<size_t>(Tn) * 3 * E.D);
    E.q.memcpy(h.data(), E.cur, h.size() * 4).wait();
    double s = 0;
    for (float v : h) s += std::fabs(v);
    const float* last = h.data() + static_cast<size_t>(Tn - 1) * 3 * E.D;
    std::fprintf(stderr, "TRACE %s lid=%d meanabs=%.6f last_s0=[%.5f %.5f %.5f %.5f] last_s1=[%.5f %.5f]\n", what, lid, s / h.size(), last[0], last[1], last[2], last[3], last[E.D], last[E.D + 1]);
}

void Engine::gather_embed(const int32_t* ids, int n, float* dst_emb) {
    const Tensor& te = T("tok_embeddings.weight");
    if (te.dev) {
        q.memcpy(ids_d, ids, static_cast<size_t>(n) * 4);
        embed_rows(q, te.code, te.dev, ids_d, dst_emb, n, D, e8p);
    } else {
        for (int i = 0; i < n; ++i) {
            std::memcpy(emb_raw_h + static_cast<size_t>(i) * emb_row_bytes,
                        te.host + static_cast<size_t>(ids[i]) * emb_row_bytes, emb_row_bytes);
        }
        q.memcpy(emb_raw_d, emb_raw_h, static_cast<size_t>(n) * emb_row_bytes);
        embed_rows(q, te.code, emb_raw_d, nullptr, dst_emb, n, D, e8p);
    }
    if (te.fwht) fwht128(q, dst_emb, static_cast<size_t>(n) * (D / 128));
    if (img_rows && img_next < img_total) {
        // Splice Pixtral image embeddings over the [IMG] (token 10) placeholder rows, in order.
        // Runs after the FWHT above: encoder rows are plain embeddings, not FWHT-coded.
        // Copies are issued per contiguous run from the persistent img_stage buffer, then the
        // queue is waited on: async memcpy sources must stay alive until the copies complete
        // (a stack/heap temporary freed at return faults on the copy engine).
        size_t i = 0;
        while (i < static_cast<size_t>(n) && img_next < img_total) {
            if (ids[i] != 10) { ++i; continue; }
            const size_t run_start = i;
            const size_t row0 = img_next;
            while (i < static_cast<size_t>(n) && ids[i] == 10 && img_next < img_total) { ++i; ++img_next; }
            const size_t run = i - run_start;
            img_stage.resize(run * static_cast<size_t>(D));
            for (size_t r = 0; r < run; ++r) {
                const uint16_t* row = img_rows + (row0 + r) * static_cast<size_t>(D);
                float* dst = img_stage.data() + r * static_cast<size_t>(D);
                for (int j = 0; j < D; ++j) dst[j] = bf16f(row[j]);
            }
            q.memcpy(dst_emb + run_start * static_cast<size_t>(D), img_stage.data(), run * static_cast<size_t>(D) * sizeof(float));
        }
        q.wait();
    }
}

void Engine::run_block_pre_dsa(int bi, int Tn) {
    const int lid = lids[bi];
    const std::string pf = "layers." + std::to_string(lid) + ".";
    float a[3], w[3], g[3];
    coeffs(*this, pf + "attention_connection.reader.read_logit", pf + "attention_connection.writer.write_logit", pf + "attention_connection.writer.discount.retention_logit", a, w, g);
    wide_read_rms(q, cur, a[0], a[1], a[2], reinterpret_cast<const float*>(T(pf + "attention_norm.weight").dev), xa, Tn, D, 1e-5f);
}

void Engine::run_block_post_dsa(int bi, int Tn) {
    const int lid = lids[bi];
    const std::string pf = "layers." + std::to_string(lid) + ".";
    float* pre = cur;
    float a[3], w[3], g[3];
    coeffs(*this, pf + "attention_connection.reader.read_logit", pf + "attention_connection.writer.write_logit", pf + "attention_connection.writer.discount.retention_logit", a, w, g);
    wide_write(q, pre, um, st_m, w[0], w[1], w[2], g[0], g[1], g[2], Tn, D);
    float* mid = st_m;
    const bool has_ffn = has(pf + "ffn_norm.weight");
    const bool has_moe = has_ffn && !has(pf + "ffn.ffn.w1.weight");
    if (has_ffn) {
        coeffs(*this, pf + "ffn_connection.reader.read_logit", pf + "ffn_connection.writer.write_logit", pf + "ffn_connection.writer.discount.retention_logit", a, w, g);
        wide_read_rms(q, mid, a[0], a[1], a[2], reinterpret_cast<const float*>(T(pf + "ffn_norm.weight").dev), xb, Tn, D, 1e-5f);
        if (!has_moe) {
            dense_ffn(lid, Tn);
        } else {
            float sa[3];
            for (int s = 0; s < 3; ++s) sa[s] = hc_read(pf + "shortcut_moe_reader.read_logit", s);
            wide_read_rms(q, pre, sa[0], sa[1], sa[2], reinterpret_cast<const float*>(T(pf + "shortcut_moe_pre_norm.weight").dev), xa, Tn, D, 1e-5f);
            moe_layer(lid, Tn);
        }
        wide_write(q, mid, uf, cur, w[0], w[1], w[2], g[0], g[1], g[2], Tn, D);
    } else {
        if (mid == st_m) std::swap(cur, st_m);
    }
}

void Engine::run_readout_logits(int n, int nlog) {
    float a[3];
    for (int s = 0; s < 3; ++s) a[s] = hc_read("wide_residual_readout.read_logit", s);
    const int r0 = n - nlog;
    if (mtp.loaded && hfin_raw) {
        wide_read_rms(q, cur + static_cast<size_t>(r0) * 3 * D, a[0], a[1], a[2], reinterpret_cast<const float*>(T("norm.weight").dev), hfin_raw, nlog, D, 1e-5f);
        q.memcpy(hfin, hfin_raw, static_cast<size_t>(nlog) * D * 4);
    } else {
        wide_read_rms(q, cur + static_cast<size_t>(r0) * 3 * D, a[0], a[1], a[2], reinterpret_cast<const float*>(T("norm.weight").dev), hfin, nlog, D, 1e-5f);
    }
    const Tensor& to = T("output.weight");
    if (to.fwht) fwht128(q, hfin, static_cast<size_t>(nlog) * (D / 128));
    mm(to.code, to.dev, to.rows, to.cols, hfin, logits, nlog);
}

bool Engine::prefill_chunk_graphed(const int32_t* ids, int n) {
    const bool rec = record_hist && mtp.loaded && n <= MtpState::HIST_SLOTS;
    const int sidx = (n - 1) * 2 + (rec ? 1 : 0);
    auto& sl = tgraphs->slots[sidx];

    // Upload tiny input rows BEFORE graph replay (the graph decodes from emb_raw_d / ids_d)
    const Tensor& te = T("tok_embeddings.weight");
    if (te.dev) {
        q.memcpy(ids_d, ids, static_cast<size_t>(n) * 4);
    } else {
        for (int i = 0; i < n; ++i) {
            std::memcpy(emb_raw_h + static_cast<size_t>(i) * emb_row_bytes,
                        te.host + static_cast<size_t>(ids[i]) * emb_row_bytes, emb_row_bytes);
        }
        q.memcpy(emb_raw_d, emb_raw_h, static_cast<size_t>(n) * emb_row_bytes);
    }

    if (!sl.captured) {
        sl.dsa_bi.clear();
        for (size_t bi = 0; bi < lids.size(); ++bi) {
            const std::string pf = "layers." + std::to_string(lids[bi]) + ".";
            if (has(pf + "attention_norm.weight") && !is_gdp_layer(lids[bi])) {
                sl.dsa_bi.push_back(static_cast<int>(bi));
            }
        }
        const size_t nseg = sl.dsa_bi.size() + 1;
        sl.segs.clear();
        sl.segs.reserve(nseg);
        try {
            q.wait();
            for (size_t s = 0; s < nseg; ++s) {
                sx::command_graph<sx::graph_state::modifiable> g(q.get_context(), q.get_device());
                g.begin_recording(q);
                if (s == 0) {
                    if (te.dev) embed_rows(q, te.code, te.dev, ids_d, emb, n, D, e8p);
                    else embed_rows(q, te.code, emb_raw_d, nullptr, emb, n, D, e8p);
                    if (te.fwht) fwht128(q, emb, static_cast<size_t>(n) * (D / 128));
                    spread3(q, emb, cur, n, D);
                    const int bi_end = sl.dsa_bi.empty() ? static_cast<int>(lids.size()) : sl.dsa_bi[0];
                    for (int bi = 0; bi < bi_end; ++bi) run_block(bi, n, past);
                    if (!sl.dsa_bi.empty()) run_block_pre_dsa(sl.dsa_bi[0], n);
                } else {
                    const int prev_bi = sl.dsa_bi[s - 1];
                    run_block_post_dsa(prev_bi, n);
                    const int bi_end = (s < sl.dsa_bi.size()) ? sl.dsa_bi[s] : static_cast<int>(lids.size());
                    for (int bi = prev_bi + 1; bi < bi_end; ++bi) run_block(bi, n, past);
                    if (s < sl.dsa_bi.size()) run_block_pre_dsa(sl.dsa_bi[s], n);
                }
                if (s + 1 == nseg) run_readout_logits(n, n);
                g.end_recording();
                sl.segs.push_back(g.finalize());
                if (s + 1 == nseg) launch_pending_promos();
                q.ext_oneapi_graph(sl.segs.back());
                if (s < sl.dsa_bi.size()) dsa_layer(lids[sl.dsa_bi[s]], n);
            }
            sl.end_cur = cur;
            sl.end_alt = alt;
            sl.end_stm = st_m;
            sl.captured = true;
            past += n;
            if (kv_stream_on && past > kv_stream_high) kv_stream_high = past;
            return true;
        } catch (const std::exception& ex) {
            std::fprintf(stderr, "[ncsy] trunk graph capture unavailable (%s); falling back to eager\n", ex.what());
            sl.segs.clear();
            trunk_graph_on = false;
            return false;
        }
    }

    const size_t nseg = sl.segs.size();
    for (size_t s = 0; s < nseg; ++s) {
        if (s + 1 == nseg) launch_pending_promos();
        q.ext_oneapi_graph(sl.segs[s]);
        if (s < sl.dsa_bi.size()) dsa_layer(lids[sl.dsa_bi[s]], n);
    }
    cur = sl.end_cur;
    alt = sl.end_alt;
    st_m = sl.end_stm;
    past += n;
    if (kv_stream_on && past > kv_stream_high) kv_stream_high = past;
    return true;
}

void Engine::prefill_chunk(const int32_t* ids, int n, bool want_logits, int nlog) {
    complete_active_promos();
    if (n > 8) bulk_due = true;
    else if (bulk_due && !pp_borrowed) bulk_exchange();
    heat_advance(n);
    if (kv_stream_on && past < kv_stream_high) kv_stream_rewind(past);
    if (!kv_ensure_capacity(past + n)) {
        throw std::runtime_error("KV capacity growth failed (need " + std::to_string(past + n) + " cells, ctx=" + std::to_string(o.max_ctx) + ")");
    }
    ++cache_tick;
    cur = st_a;
    alt = st_b;
    st_m = st_m_base;
    static const bool trace = std::getenv("NCSY_TRACE") != nullptr;
    if (async_ok && trunk_graph_on && !o.prof && !trace && !all_cb && !g_abl && img_next >= img_total && want_logits && nlog == n && n >= 1 && n <= 8) {
        if (prefill_chunk_graphed(ids, n)) return;
        cur = st_a;
        alt = st_b;
        st_m = st_m_base;
    }
    gather_embed(ids, n, emb);
    spread3(q, emb, cur, n, D);
    if (trace) trace_state(*this, -1, n, "embed");
    for (size_t bi = 0; bi < lids.size(); ++bi) {
        run_block(static_cast<int>(bi), n, past);
        if (trace) trace_state(*this, lids[bi], n, "block");
    }
    past += n;
    if (!slots.empty()) slots[static_cast<size_t>(bound_slot)].past = past;
    if (kv_stream_on && past > kv_stream_high) kv_stream_high = past;
    if (n <= 8) launch_pending_promos();  // async PCIe promotions overlap completely with lm_head!
    if (all_cb) {
        // logits of every position of this chunk, 32 rows at a time (golden / KL runs)
        float a[3];
        for (int s = 0; s < 3; ++s) a[s] = hc_read("wide_residual_readout.read_logit", s);
        const Tensor& to = T("output.weight");
        std::vector<float> host(static_cast<size_t>(32) * V);
        for (int r0 = 0; r0 < n; r0 += 32) {
            const int nr = std::min(32, n - r0);
            wide_read_rms(q, cur + static_cast<size_t>(r0) * 3 * D, a[0], a[1], a[2], reinterpret_cast<const float*>(T("norm.weight").dev), hfin, nr, D, 1e-5f);
            if (to.fwht) fwht128(q, hfin, static_cast<size_t>(nr) * (D / 128));
            mm(to.code, to.dev, to.rows, to.cols, hfin, logits, nr);
            q.memcpy(host.data(), logits, static_cast<size_t>(nr) * V * 4).wait();
            all_cb(host.data(), past - n + r0, nr);
        }
        return;
    }
