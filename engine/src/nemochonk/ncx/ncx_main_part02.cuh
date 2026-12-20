// ncx: ncx_main_part02.cuh - part 02 of the ncx_main split
        bf16* d = dalloc<bf16>((size_t)(N * K), &bytes_trunk);
        const uint8_t* src = P->ptr(*t);
        if (t->code == ncx::C_BF16) {
            CK(cudaMemcpy(d, src, (size_t)(N * K) * 2, cudaMemcpyHostToDevice));
        } else if (t->code == ncx::C_F32) {
            std::vector<uint16_t> tmp((size_t)(N * K));
            const float* f = (const float*)src;
            for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = f2bf(f[i]);
            CK(cudaMemcpy(d, tmp.data(), tmp.size() * 2, cudaMemcpyHostToDevice));
        } else {
            ensure_stage(t->bytes);
            CK(cudaMemcpy(d_stage, src, t->bytes, cudaMemcpyHostToDevice));
            ncx::launch_decode_bf16(t->code, d_stage, (int)N, (int)K, t->fwht, d_e8p, d, st);
            CK(cudaStreamSynchronize(st));
        }
        return d;
    }
    float* up_f32(const std::string& name, int64_t n) {
        const ncx::Tensor* t = need(name);
        if (t->numel() != n || t->code != ncx::C_F32) {
            std::fprintf(stderr, "tensor %s: expected F32 x %lld\n", name.c_str(), (long long)n);
            std::exit(3);
        }
        float* d = dalloc<float>((size_t)n, &bytes_trunk);
        CK(cudaMemcpy(d, P->ptr(*t), (size_t)n * 4, cudaMemcpyHostToDevice));
        return d;
    }

    // trunk linear: S8_K -> int8 + scales on the GPU (no BF16 expansion), anything else -> BF16
    QLin up_q(const std::string& name, int64_t N, int64_t K) {
        const ncx::Tensor* t = need(name);
        QLin w;
        w.N = (int)N;
        w.K = (int)K;
        if (t->code != ncx::C_S8_K || (K % 512) != 0) {
            w.bf = up_bf16(name, N, K);
            return w;
        }
        if (t->numel() != N * K || K % 512) {
            std::fprintf(stderr, "tensor %s: bad shape for the int8 path\n", name.c_str());
            std::exit(3);
        }
        w.fwht = t->fwht;
        w.q = dalloc<int8_t>((size_t)(N * K), &bytes_trunk);
        w.sc = dalloc<float>((size_t)(N * K / 64), &bytes_trunk);
        ensure_stage(t->bytes);
        CK(cudaMemcpy(d_stage, P->ptr(*t), t->bytes, cudaMemcpyHostToDevice));
        ncx::launch_relayout_s8(d_stage, (size_t)(N * K / 256), w.q, w.sc, st);
        CK(cudaStreamSynchronize(st));
        if (name.find("layers.") == 0 || name == "output.weight") wscratch_elems = std::max(wscratch_elems, name == "output.weight" ? (size_t)0 : (size_t)(N * K));
        return w;
    }

    // sp-pp-old: sm_70 / sm_75 have no BF16 / TF32 tensor cores and nc_bf16_linear without its sm_75 scratch loops 4-row GEMVs over the whole weight
    // matrix. Prefill rows (M > 8) of the trunk run on FP16 tensor cores instead: weights dequantised to FP16, activations bf16 -> fp16, FP32 accumulate.
    bool f16tc = false;             // NVIDIA sm_70 / sm_75, NCX_F16_TRUNK=0 turns it off
    __half* d_a16 = nullptr;        // [Tmax, 12288] activation rows as FP16
    float* d_c32 = nullptr;         // GEMM tile of the output (FP32), sliced over N when M * N does not fit
    size_t c32_elems = 0;
    bool trunk_f16(const QLin& w, const bf16* x, int M, bf16* yb, float* yf, void* wscr) {
#if defined(STRATA_USE_HIP)
        (void)w; (void)x; (void)M; (void)yb; (void)yf; (void)wscr;
        return false;
#else
        if (!f16tc || !d_a16 || !d_c32 || !wscr || M > Tmax || w.K > 12288 || (w.K & 7)) return false;
        __half* w16 = reinterpret_cast<__half*>(wscr);
        ncx::launch_dequant_q8_h(w.q, w.sc, w.N, w.K, w.fwht, w16, st);
        ncx::launch_bf16_to_h(x, d_a16, (size_t)M * w.K, st);
        cublasSetStream(cb, st);
        const float one = 1.0f, zero = 0.0f;
        const int nsl = (int)std::min<size_t>((size_t)w.N, (c32_elems / (size_t)M) & ~(size_t)7);
        for (int n0 = 0; n0 < w.N; n0 += nsl) {
            const int nn = std::min(nsl, w.N - n0);
            const cublasStatus_t s = cublasGemmEx(cb, CUBLAS_OP_T, CUBLAS_OP_N, nn, M, w.K, &one, w16 + (size_t)n0 * w.K, CUDA_R_16F, w.K, d_a16, CUDA_R_16F, w.K, &zero,
                                                  d_c32, CUDA_R_32F, nn, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            if (s != CUBLAS_STATUS_SUCCESS) { std::fprintf(stderr, "[ncx] fp16 trunk GEMM failed (%d)\n", (int)s); std::exit(2); }
            if (yb) ncx::launch_slice_out_bf16(d_c32, M, nn, w.N, n0, yb, st);
            else ncx::launch_slice_out_f32(d_c32, M, nn, w.N, n0, yf, st);
        }
        return true;
#endif
    }
    // y[M,N] (bf16) = W x[M,K]
    void qlin(const QLin& w, const bf16* x, int M, bf16* y) {
        if (w.bf) { nc_bf16_linear(cb, x, w.bf, y, M, w.N, w.K, st); return; }
        if (use_pp && M >= 32 && ncx::pp_trunk_ready(M, w.K)) { ncx::launch_pp_gemm_bf16(w.q, w.sc, x, M, w.N, w.K, w.fwht, false, CLAMP, y, st); return; }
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
            ncx::launch_dequant_q8(w.q, w.sc, w.N, w.K, w.fwht, d_wscratch, st);
            nc_bf16_linear(cb, x, d_wscratch, y, M, w.N, w.K, st);
        }
    }
    // y = W relu2(x): the activation of the shared / dense expert middle layer fused into the GEMV when possible
    void qlin_act(const QLin& w, bf16* x, int M, bf16* y) {
        if (!w.bf && use_pp && M >= 32 && ncx::pp_trunk_ready(M, w.K)) { ncx::launch_pp_gemm_bf16(w.q, w.sc, x, M, w.N, w.K, w.fwht, true, CLAMP, y, st); return; }
        if (!w.bf && M <= 8 && ncx::gemv_dm_supported(w.K)) { ncx::launch_gemv_dm_bf16(w.q, w.sc, x, M, w.N, w.K, w.fwht, true, CLAMP, y, st); return; }
        if (!w.bf && M == 1 && use_fused && ncx::gemv_fused_supported(w.K)) { ncx::launch_gemv_q8f_bf16(w.q, w.sc, x, w.N, w.K, w.fwht, true, CLAMP, y, st); return; }
        if (!w.bf && M >= 1 && M <= 8) {  // nc-fastmtp: window rows take the single-row GEMV's arithmetic (relu^2 in float, no bf16 round trip)
            ncx::launch_xprep_act(x, M, w.K, w.fwht, CLAMP, d_xh, st);
            ncx::launch_gemv_q8_bf16(w.q, w.sc, d_xh, M, w.N, w.K, y, st);
            return;
        }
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
    void qlin_write(const QLin& w, bf16* x, int T, bool act, const float* wp, const float* rp, bf16* ybuf, const bf16* extra) {
        if (!w.bf && fuse_decode_ok(T) && use_fused && ncx::gemv_fused_supported(w.K) && w.N == H) {
            ncx::WrArgs wr;
            wr.streams = d_streams; wr.wp = wp; wr.rp = rp; wr.extra = extra; wr.mf = MAX_FORGET;
            ncx::launch_gemv_q8f_write(w.q, w.sc, x, w.N, w.K, w.fwht, act, CLAMP, wr, st);
            return;
        }
        if (act) qlin_act(w, x, T, ybuf); else qlin(w, x, T, ybuf);
        if (extra) nc_wide_write(d_streams, extra, ybuf, wp, rp, MAX_FORGET, T, H, R, st, false);
        else nc_wide_write(d_streams, ybuf, nullptr, wp, rp, MAX_FORGET, T, H, R, st, false);
    }
    // y[M,N] (float) = W x[M,K]
    void qlin_f32(const QLin& w, const bf16* x, int M, float* y) {
        if (w.bf) { nc_bf16_linear_f32(cb, x, w.bf, y, M, w.N, w.K, st); return; }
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
            // the whole dequantised head is 1.5 GiB: on a 20 GiB card that is a pool of experts. Do it in 32768-row slices (192 MiB scratch + a [M, 32768] float tile).
            constexpr int NCH = 32768;
            if (!d_lm_scratch) { CK(cudaMalloc(&d_lm_scratch, (size_t)NCH * w.K * 2)); CK(cudaMalloc(&d_lm_tmp, (size_t)Tmax * NCH * 4)); }
            for (int n0 = 0; n0 < w.N; n0 += NCH) {
                const int nn = std::min(NCH, w.N - n0);
                ncx::launch_dequant_q8(w.q + (size_t)n0 * w.K, w.sc + (size_t)n0 * (w.K / 64), nn, w.K, w.fwht, d_lm_scratch, st);
                nc_bf16_linear_f32(cb, x, d_lm_scratch, d_lm_tmp, M, nn, w.K, st);
                CK(cudaMemcpy2DAsync(y + n0, (size_t)w.N * 4, d_lm_tmp, (size_t)nn * 4, (size_t)nn * 4, (size_t)M, cudaMemcpyDeviceToDevice, st));
            }
#else
            if (!d_lm_scratch) CK(cudaMalloc(&d_lm_scratch, (size_t)w.N * w.K * 2));
            if (trunk_f16(w, x, M, nullptr, y, d_lm_scratch)) return;
            ncx::launch_dequant_q8(w.q, w.sc, w.N, w.K, w.fwht, d_lm_scratch, st);
            nc_bf16_linear_f32(cb, x, d_lm_scratch, y, M, w.N, w.K, st);
#endif
        }
    }

    void embed_rows(const int* ids, int T) {
        for (int t = 0; t < T; ++t) std::memcpy(h_emb_raw + (size_t)t * emb_row_bytes, emb_host.data() + (size_t)ids[t] * emb_row_bytes, emb_row_bytes);
        CK(cudaMemcpyAsync(d_emb_raw, h_emb_raw, (size_t)T * emb_row_bytes, cudaMemcpyHostToDevice, st));
        ncx::launch_decode_bf16(embed_t->code, d_emb_raw, T, H, embed_t->fwht, d_e8p, d_emb, st);
        if (img_active)  // [IMG] (id 10) positions take the next row of the vision encoder output
            for (int t = 0; t < T; ++t)
                if (ids[t] == 10 && img_next < img_count) { CK(cudaMemcpyAsync(d_emb + (size_t)t * H, img_emb.data() + img_next * H, (size_t)H * 2, cudaMemcpyHostToDevice, st)); ++img_next; }
    }

    // Metadata-only plan of the start VRAM (no GPU needed): trunk + state + scratch + expert tier + CUDA context.
    // Calibrated against the measured READY footprint on the PRO 6000 (see logs-nc-cuda/plan_vs_ready.txt).
    struct Plan { double ctx_gib = 0, trunk = 0, state = 0, scratch = 0, experts = 0, total = 0; bool full = true; int nslots = 0; double budget = 0; };
    Plan plan(double total_gib, double cap_gib) const {
        Plan p;
        constexpr double GIB = 1073741824.0;
        const double ctx_overhead = 0.78 * GIB;  // CUDA context + cuBLAS + loaded kernel modules (calibrated)
        double trunk = 2048;
        for (const auto& t : pack.tensors) {
            if (t.name.rfind("sq.", 0) == 0 || t.name == "tok_embeddings.weight") continue;
            const double n = (double)t.numel();
            if (t.code == ncx::C_S8_K) trunk += n * 17.0 / 16.0;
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
        for (const auto& t : pack.tensors) if (t.code == ncx::C_S8_K && t.name != "output.weight" && t.name != "tok_embeddings.weight") wsc_elems = std::max(wsc_elems, (double)t.numel());
        double state = 0;
        int ngdp = 0, ndsa = 0;
        for (int lid : pack.layer_ids) {
            const std::string pre = "layers." + std::to_string(lid) + ".";
            if (pack.find(pre + "attention.w_gdp_in.weight")) ++ngdp;
            else if (pack.find(pre + "attention.wq.weight")) ++ndsa;
        }
        if (want_hist) state += ngdp * (double)HIST_SLOTS * ((double)(DQ + DK + DV) * 3 * 2 + (double)GDP_HEADS * GDP_V * GDP_QK * 4);  // nc-fastmtp: verify-window state history
        state += ngdp * ((double)(DQ + DK + DV) * 3 * 2 + (double)GDP_HEADS * GDP_V * GDP_QK * 4);
        if (!std::getenv("NCX_ELASTIC_KV")) state += ndsa * (double)max_ctx * (ATT_HD + ATT_HD + IDX_HD) * 2;  // elastic KV is mapped as the context grows
        const double T = Tmax;
        double sc = 0;
        sc += T * R * H * 4 + T * 4;
        sc += T * H * 2 * 8;                         // emb, normed, shortcut, mixer, ffn_in, ffn_out, shared_out, routed_out
        sc += T * (IDIM + 12288) * 2;                // shared_inter, dense_inter
        sc += T * (GDP_FUSED + DQ + DK + DV + DQ + DK + DV + DG + DD + DB + DG + DG) * 2;
        sc += (double)nc_gdp_wy_workspace_bytes(wy_sub(), GDP_HEADS);
        sc += T * (ATT_HEADS * ATT_HD + ATT_HD + ATT_HD + ATT_HEADS * ATT_HD) * 2;
        sc += T * (H + IDX_HEADS * IDX_HD + IDX_HD + IDX_HD + IDX_HEADS) * 2;
        sc += (double)std::min(Tmax, IDX_TILE) * max_ctx * 4 + (2052.0 + max_ctx) * 4 + T * DSA_TOPK * 4;
        const double split = std::max<double>(T, 64);
        sc += split * ATT_HEADS * ATT_HD * 4 + split * ATT_HEADS * 2 * 4;
        sc += T * NEXP * 4 + T * TOPK * 8 + T * LAT * 2 * 3 + T * LAT * 4 * 2 + T * TOPK * IDIM * 4 * 2 + T * TOPK * LAT * 4;
        sc += T * H * 2;                              // final_h
        sc += (double)(want_golden ? std::min(Tmax, 128) : 1) * VOCAB * 4;
        sc += 8.0 * 12288 * 4 + (double)NEXP * 24 + (double)Tmax * TOPK * 4;
        sc += wsc_elems * (Tmax > 8 ? 2 : 0);
        sc += (double)Tmax * emb_rb;                  // device copy of the raw embedding rows
        sc += 64.0 * 1048576.0;                       // allocator slack / per-context buffers that grow with --ctx (measured +45..+105 MiB over 4K..256K)
        const double e_total = (double)pack.sec_len[4];
        p.ctx_gib = ctx_overhead / GIB;
        p.trunk = trunk / GIB;
        p.state = state / GIB;
        p.scratch = sc / GIB;
        const double budget = (cap_gib > 0 ? std::min(total_gib, cap_gib) : total_gib);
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
    bool cpu_experts_on = true;  // false = pool misses are fetched and computed on the GPU only (bit-identical to a resident expert); set while drafting
    std::function<void(const char*, const void*, size_t)> sub_cb;  // debug (ncx ident): named intermediates of a layer, device pointer + bytes for all rows
    struct Mtp {
        bool loaded = false;
        ncx::Pack pack;
        Layer l;  // the MTP block: dsa, attn_norm, sc_norm, ffn_norm, gate, router_bias, down, up, shared experts
        bf16 *norm_e = nullptr, *norm_h = nullptr, *norm_out = nullptr;
        QLin linear;
        uint8_t* d_sec4 = nullptr;
        ncx::ExpDesc* d_exp = nullptr;
        bf16 *slot_pos = nullptr, *lora_A = nullptr, *lora_B = nullptr, *w_tree = nullptr;
        std::vector<float> conf_w;
        float conf_b = 0.f;
        bf16* head = nullptr;  // [32768, 3072] bf16 (decoded MXFP4 draft head)
        std::vector<int32_t> ids32k;
        int mpos = 0;
        bf16 *pe = nullptr, *ph = nullptr, *pair = nullptr, *u0 = nullptr, *u1 = nullptr, *out = nullptr, *h_prev = nullptr, *hid4 = nullptr,
             *slot_off = nullptr, *pair1 = nullptr, *hlow = nullptr, *delta = nullptr, *qbuf = nullptr, *cproj = nullptr, *pall = nullptr;
        float* d_lg = nullptr;  // [4, 32768]
        int* d_tp = nullptr; float* d_tv = nullptr; float* d_pm = nullptr;
        int h_tp[32] = {}; float h_tv[32] = {}; float h_pm[4] = {};
        float dcut = 0.22f;
        uint64_t cycles = 0, drafted = 0, accepted = 0, emitted = 0;
        double t_draft = 0, t_verify = 0, t_post = 0;
        NcRollbackDesc* d_rb = nullptr;
        int n_rb = 0;
        size_t rb_max = 0;
    } mtp;
    bool load_dmtp(const std::string& path);
    void mtp_forward(const int* tok, const bf16* hidden, int N, const bf16* slot_off, bool commit);
    void argmax_rows(int n, int* out);
    int spec_generate(const std::vector<int>& prompt, int max_new, std::vector<int>& out, bool use_spec);

    bool load(const std::string& path, int ctx, int tmax);
    void setup_experts();
    void run_moe_pool(Layer& l, int T, int phase = 0);  // phase 0: all at once; 1: request the router ids, 3: classify + start the copies, 2: finish (decode copy overlap)
    void fetch_expert(int g, int slot, cudaStream_t s = nullptr);
    void pool_group(const std::vector<int>& experts, const std::vector<std::vector<int>>& by_e, int base_g, int T);
    int pick_victim(const std::vector<char>& protect, bool hot_region, uint32_t need);
    void forward(const int* ids, int T);
    void run_gdp(Layer& l, int T, bool skip_wo = false);  // skip_wo: stop before the output projection (the caller fuses it with the residual write)
    void run_dsa(Dsa& d, int p0, int T, bool skip_wo = false);
    void logits(int row0, int n);
    void reset();
};

bool Engine::load(const std::string& path, int ctx, int tmax) {
    max_ctx = ctx;
    Tmax = tmax;
    double t0 = now_s();
    std::string err;
    if (std::getenv("NCX_ELASTIC_KV")) {
        CK(cudaSetDevice(0));
        kv_elastic = kv_arena.init(0, (size_t)ctx);
        std::fprintf(stderr, "[ncx] elastic KV %s (granule %.1f MiB)\n", kv_elastic ? "ON" : "unavailable: CUDA VMM not supported here, using a fixed allocation",
                     kv_arena.granule() / 1048576.0);
    }
    if (!pack.open(path, err)) {
        std::fprintf(stderr, "open %s: %s\n", path.c_str(), err.c_str());
        return false;
    }
    if (!pack.have_e8p) {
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
#if defined(STRATA_USE_HIP)
    {
        const char* ek = std::getenv("NCX_ELASTIC_KV");
        elastic_kv = (ek != nullptr && ek[0] == '1') && ncx::ElasticBuf::supported(0);  // opt-in until the results match the plain allocation
        std::fprintf(stderr, "[ncx] KV cache: %s\n", elastic_kv ? "elastic (hipMemAddressReserve + 2 MiB chunks mapped as the context grows)" : "plain allocation");
    }
#endif
    {
        size_t fb0 = 0, tb0 = 0;
        ncx_mem_info(&fb0, &tb0);
        if (!arch_ready) { ncx::detect_arch(0, arch); acfg = ncx::arch_table(arch.cls); ncx::arch_vram_rules(acfg, arch); ncx::arch_apply_env(acfg); if (g_vram_reserve_mib >= 0 && vram_cap_gib <= 0) acfg.reserve_gib = g_vram_reserve_mib / 1024.0;  /* with --vram-gib the host has already taken the person's reserve out of the cap (card less reserve): counting it again cut the pool 61% on a 5070 (0 slots with vision + 128K) */ ncx::set_expert_shapes(acfg.w1_rows_per_warp, acfg.w2_passes, acfg.expert_int8 ? 1 : 0); ncx::g_expert_i8 = acfg.expert_i8; ncx::g_trunk_dp = acfg.trunk_dp ? 1 : 0;
#if defined(STRATA_USE_HIP)
            ncx::set_gemm_wmma(acfg.wmma_gemm);
#endif
            ncx::set_grouped_prefill(acfg.grouped_prefill); ncx::set_bw_experts(acfg.bw_experts); ncx::set_grouped_f16(acfg.grouped_f16); ncx::set_grouped_i8(acfg.grouped_i8); ncx::arch_print(arch, acfg); arch_ready = true;
            overlap_in_graphs = std::getenv("NCX_OVERLAP_GRAPH") ? std::atoi(std::getenv("NCX_OVERLAP_GRAPH")) != 0 : acfg.shortcut_overlap;
            ncpdl::g_on = (arch.sm >= 90 && !(std::getenv("NCX_PDL") && std::atoi(std::getenv("NCX_PDL")) == 0)) ? 1 : 0; }
        Plan p = plan(tb0 / 1073741824.0, vram_cap_gib);
        plan_total_gib = p.total;
        std::fprintf(stderr, "[ncx] PLAN: context %.2f + trunk %.2f + state %.2f + scratch %.2f + experts %.2f (%s%s) = %.2f GiB of budget %.2f GiB\n", p.ctx_gib, p.trunk,
                     p.state, p.scratch, p.experts, p.full ? "full" : "pool ", p.full ? "" : std::to_string(p.nslots).c_str(), p.total, p.budget);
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
    embed_t = need("tok_embeddings.weight");
    emb_row_bytes = (size_t)ncx::matrix_bytes(embed_t->code, 1, H);
    emb_host.assign(pack.ptr(*embed_t), pack.ptr(*embed_t) + embed_t->bytes);  // the embedding table stays in RAM (rows are gathered per token)
    CK(cudaMallocHost(&h_emb_raw, (size_t)std::max(tmax, pp_max) * emb_row_bytes));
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
            if (tensor(p + "attention.w_gdp_in.weight")) {
                l.mixer = 1;
                Gdp& g = l.gdp;
                g.w_in = up_q(p + "attention.w_gdp_in.weight", GDP_FUSED, H);
                g.wo = up_q(p + "attention.wo.weight", H, DG);
                g.conv_w = up_bf16(p + "attention.w_conv1d.weight", DQ + DK + DV, 4);
                g.A_log = up_f32(p + "attention.decay.A_log", GDP_HEADS);
                g.dt_bias = up_f32(p + "attention.decay.dt_bias", GDP_HEADS);
                g.o_norm = up_bf16(p + "attention.o_norm.weight", 1, DG);
                g.q_conv = dalloc<bf16>((size_t)DQ * 3, &bytes_state);
                g.k_conv = dalloc<bf16>((size_t)DK * 3, &bytes_state);
                g.v_conv = dalloc<bf16>((size_t)DV * 3, &bytes_state);
                g.ssm = dalloc<float>((size_t)GDP_HEADS * GDP_V * GDP_QK, &bytes_state);
            } else {
                l.mixer = 2;
                Dsa& d = l.dsa;
                d.wq = up_q(p + "attention.wq.weight", ATT_HEADS * ATT_HD, H);
                d.wk = up_bf16(p + "attention.wk.weight", ATT_HD, H);
                d.wv = up_bf16(p + "attention.wv.weight", ATT_HD, H);
                d.wo = up_q(p + "attention.wo.weight", H, ATT_HEADS * ATT_HD);
                d.qn_w = up_bf16(p + "attention.indexer.q_input_norm.weight", 1, H);
                d.qn_b = up_bf16(p + "attention.indexer.q_input_norm.bias", 1, H);
                d.idx_wq_b = up_bf16(p + "attention.indexer.wq_b.weight", IDX_HEADS * IDX_HD, H);
                d.idx_wk = up_bf16(p + "attention.indexer.wk.weight", IDX_HD, H);
                d.kn_w = up_bf16(p + "attention.indexer.k_norm.weight", 1, IDX_HD);
                d.kn_b = up_bf16(p + "attention.indexer.k_norm.bias", 1, IDX_HD);
                d.idx_wp = up_bf16(p + "attention.indexer.weights_proj.weight", IDX_HEADS, H);
                if (kv_elastic) {
                    d.kc = (bf16*)kv_arena.add((size_t)ATT_HD * 2);
                    d.vc = (bf16*)kv_arena.add((size_t)ATT_HD * 2);
                    d.ikc = (bf16*)kv_arena.add((size_t)IDX_HD * 2);
                    if (!d.kc || !d.vc || !d.ikc) { std::fprintf(stderr, "elastic KV: address reservation failed\n"); return false; }
                } else {
                d.kc = kv_alloc((size_t)max_ctx * ATT_HD, ATT_HD, &bytes_state);
                d.vc = kv_alloc((size_t)max_ctx * ATT_HD, ATT_HD, &bytes_state);
                d.ikc = kv_alloc((size_t)max_ctx * IDX_HD, IDX_HD, &bytes_state);
                }
            }
        }
        if (tensor(p + "ffn_norm.weight")) {
            l.ffn_norm = up_bf16(p + "ffn_norm.weight", 1, H);
            l.f_read = up_f32(p + "ffn_connection.reader.read_logit", 3);
            l.f_write = up_f32(p + "ffn_connection.writer.write_logit", 3);
            l.f_ret = up_f32(p + "ffn_connection.writer.discount.retention_logit", 3);
            if (tensor(p + "ffn.ffn.w1.weight")) {
                l.ffn = 1;
                l.d_w1 = up_q(p + "ffn.ffn.w1.weight", 12288, H);
                l.d_w2 = up_q(p + "ffn.ffn.w2.weight", H, 12288);
            } else {
                l.ffn = 2;
                l.moe_slot = moe_slot++;
                l.sc_read = up_f32(p + "shortcut_moe_reader.read_logit", 3);
                l.sc_norm = up_bf16(p + "shortcut_moe_pre_norm.weight", 1, H);
                l.gate = up_bf16(p + "gate.weight", NEXP, H);
                l.router_bias = up_f32(p + "router_biases", NEXP);
                l.down = up_bf16(p + "routed_expert_down_proj.weight", LAT, H);
                l.up = up_bf16(p + "routed_expert_up_proj.weight", H, LAT);
                l.sh_w1 = up_q(p + "shared_experts.w1.weight", IDIM, H);
                l.sh_w2 = up_q(p + "shared_experts.w2.weight", H, IDIM);
            }
        }
        {   // L2 warm-up ranges (sp-trunk)
            auto addq = [&](const QLin& w) {
                if (w.q) { l.pf.emplace_back(w.q, (size_t)w.N * w.K); l.pf.emplace_back(w.sc, (size_t)w.N * w.K / 64 * 4); }
                else if (w.bf) l.pf.emplace_back(w.bf, (size_t)w.N * w.K * 2);
            };
            if (l.mixer == 1) { addq(l.gdp.w_in); addq(l.gdp.wo); }
            if (l.mixer == 2) { addq(l.dsa.wq); addq(l.dsa.wo); }
            if (l.ffn == 1) { addq(l.d_w1); addq(l.d_w2); }
            if (l.ffn == 2) {
                addq(l.sh_w1); addq(l.sh_w2);
                l.pf.emplace_back(l.gate, (size_t)NEXP * H * 2);
                l.pf.emplace_back(l.down, (size_t)LAT * H * 2);
                l.pf.emplace_back(l.up, (size_t)H * LAT * 2);
            }
        }
        L.push_back(l);
    }
    if (moe_slot != (int)pack.moe_ids.size()) {
        std::fprintf(stderr, "moe layer count mismatch: found %d, manifest says %d\n", moe_slot, (int)pack.moe_ids.size());
        return false;
    }
    pack.release_sec1();
    double t1 = now_s();
    std::fprintf(stderr, "[ncx] trunk uploaded: %.2f GiB in %.1fs\n", bytes_trunk / 1073741824.0, t1 - t0);

    // ---------------- scratch ----------------
    alloc_row_scratch((size_t)Tmax);
    Tcap = Tmax;
    gdp_wy_bytes = nc_gdp_wy_workspace_bytes(wy_sub(), GDP_HEADS);
    CK(cudaMalloc(&d_gdp_wy, gdp_wy_bytes));
    d_idx_scores = dalloc<float>((size_t)std::min(Tmax, IDX_TILE) * (size_t)max_ctx);
    d_idx_topk_scratch = dalloc<uint32_t>((size_t)2052 + (size_t)max_ctx);
    logit_rows = want_golden ? std::min(Tmax, 128) : 8;
    d_logits = dalloc<float>((size_t)logit_rows * VOCAB);
    d_xh = dalloc<float>((size_t)8 * 12288);
    wscratch_elems = std::max<size_t>(wscratch_elems, 1);
    if (Tmax > 8) d_wscratch = dalloc<bf16>(wscratch_elems);
#if !defined(STRATA_USE_HIP)
    f16tc = Tmax > 8 && arch.sm >= 70 && arch.sm < 80 && !(std::getenv("NCX_F16_TRUNK") && std::atoi(std::getenv("NCX_F16_TRUNK")) == 0);
    if (f16tc) {
        // no VRAM of its own (a pool slot is worth more on a 11-16 GB card; decode must not change): the expert activation buffers are idle while a trunk GEMM
        // runs (all on stream `st` for prefill rows; the second stream only exists for T <= 8), so the FP16 activation rows and the FP32 output tile live in them
        d_a16 = reinterpret_cast<__half*>(xs.a);  // [Tmax * TOPK * IDIM] floats >= [Tmax, 12288] halves
        c32_elems = (size_t)Tmax * TOPK * IDIM;
        d_c32 = xs.h;
    }
#endif
#if !defined(STRATA_USE_HIP)
    {
        const char* ppe = std::getenv("NCX_PP_TRUNK");
        const char* ppx = std::getenv("NCX_PP_X16");
        if (Tmax >= 32 && !(ppe && std::atoi(ppe) == 0)) use_pp = ncx::pp_trunk_init(Tmax, 12288, ppx ? std::atoi(ppx) : 1);
    }
#endif
    d_tab = dalloc<ncx::ExpDesc>(NEXP);
    CK(cudaMallocHost(&h_cpidx_pin, (size_t)std::max(Tmax, pp_max) * TOPK * 4));
    CK(cudaMallocHost(&h_ids, (size_t)std::max(Tmax, pp_max) * TOPK * 4));
    CK(cudaMallocHost(&h_tab_ring, (size_t)16 * NEXP * sizeof(ncx::ExpDesc)));
    CK(cudaMallocHost(&h_pairs_ring, (size_t)16 * 128 * sizeof(int)));
    used_scratch = 0;
    {
        size_t fb = 0, tb = 0;
        ncx_mem_info(&fb, &tb);
        used_scratch = tb - fb;
    }
    (void)used0;
    if (d_stage) { CK(cudaFree(d_stage)); d_stage = nullptr; stage_cap = 0; }  // upload staging is not part of the steady footprint
    setup_experts();
    reset();
    size_t fb = 0, tb = 0;
    ncx_mem_info(&fb, &tb);
#if defined(STRATA_USE_HIP)
    {
        // HIP leaves a sticky "invalid argument" from an unchecked probe during setup; the per-block cudaGetLastError() checks would report it as a
        // kernel failure. Report it once (NCX_STALE_ERR_TRACE=1) and clear it so the checks only see real launch errors.
        const cudaError_t stale = cudaGetLastError();
        if (stale != cudaSuccess && std::getenv("NCX_STALE_ERR_TRACE") != nullptr)
            std::fprintf(stderr, "[ncx] stale runtime error after load: %s\n", cudaGetErrorString(stale));
    }
#endif
    std::fprintf(stderr,
                 "[ncx] READY: trunk %.2f GiB + experts %.2f GiB (%s) + state %.2f GiB; GPU used %.2f GiB of %.2f GiB (plan %.2f GiB, delta %.0f MiB); load %.1fs\n",
                 bytes_trunk / 1073741824.0, bytes_experts / 1073741824.0, tier.full ? "full" : "pool", bytes_state / 1073741824.0,
                 (tb - fb) / 1073741824.0, tb / 1073741824.0, plan_total_gib, ((double)(tb - fb) / 1073741824.0 - plan_total_gib) * 1024.0,
                 now_s() - t0);
    return true;
}

