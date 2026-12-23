// tests: unit_test_kquant.cuh - part 02 of the unit_test split. grouped mxfp4, SK parity, parallel router, kquant parity, fused q8 epilogues
    double rel = max_d / (std::sqrt(nrm) + 1e-12);
    std::printf("[PASS/CHECK] Grouped 5-tok AVX2 MXFP4 vs single-tok: rel=%.2e max_abs=%.6f\n", rel, max_d);
    if(nc_cpu_has_avx2()){
        CpuMxfp4Pool q(4,true,true);
        std::vector<float> row(T*L),bat(T*L);
        q.run_tasks(tasks.data(),T,row.data(),T,L,I,16.f);
        double diff=0;
        for(int m=1;m<=T;m++){
            grp.count=m;
            std::fill(bat.begin(),bat.end(),0.f);
            q.run_groups(&grp,1,lat.data(),bat.data(),m,L,I,16.f);
            if(!std::equal(bat.begin(),bat.begin()+m*L,row.begin()))return false;
        }
        for(int i=0;i<T*L;i++)diff+=std::pow(double(row[i])-out_single[i],2);
        double err=std::sqrt(diff/(nrm+1e-30));
        std::printf("[PASS/CHECK] CPU Q8 grouped M=1..5 exact, FP32 relative L2 %.6f\n",err);
        if(!(err<0.04))return false;
        // A 4-row verifier can route rows 0,2,3 to A and 1,3 to B.
        // B has different weights. Preserve expert order on the shared row.
        auto w2b=w2p;
        for(auto& b:w2b)b^=0x88;
        CpuExpertGroup grouped[2]={grp,grp};
        grouped[0].count=3;
        grouped[1].count=2;
        grouped[1].w2_packed=w2b.data();
        int tokens[2][3]={{0,2,3},{1,3,0}};
        CpuExpertTask hits[5];
        int next=0;
        for(int e=0;e<2;e++){
            auto& g=grouped[e];
            for(int j=0;j<g.count;j++){
                int t=tokens[e][j];
                g.token_idx[j]=t;
                g.weight[j]=0.125f*(1+t+e);
                hits[next++]={g.w1_packed,g.w1_scale,g.w2_packed,g.w2_scale,
                              lat.data()+t*L,g.weight[j],t};
            }
        }
        std::fill(row.begin(),row.end(),0.f);
        std::fill(bat.begin(),bat.end(),0.f);
        q.run_tasks(hits,5,row.data(),4,L,I,16.f);
        q.run_groups(grouped,2,lat.data(),bat.data(),4,L,I,16.f);
        if(row!=bat)return false;
        std::printf("[PASS/CHECK] Split Q8 dedup 5 hits to 2 groups, sparse rows and shared token exact\n");

    }
    return rel < 1e-5;
}

static bool test_grouped_gpu_vs_cpu_mxfp4() {
    // Verify 0B-SMEM uint4 grouped GPU MXFP4 (w1 8-lane + w2 32-lane) matches AVX2 CPU ref across 5 tokens!
    std::mt19937 rng(27182);
    const int T = 5, L = 768, I = 4096;
    std::vector<uint8_t> w1p(I * (L/2)), w1s(I * (L/32)), w2p(L * (I/2)), w2s(L * (I/32));
    for (auto& b : w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w1s) b = (uint8_t)(122 + (rng() % 5));
    for (auto& b : w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : w2s) b = (uint8_t)(122 + (rng() % 5));

    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> lat_f32(T * L);
    std::vector<__nv_bfloat16> lat_bf16(T * L);
    for (int i = 0; i < T * L; ++i) {
        lat_bf16[i] = __float2bfloat16(nd(rng));
        lat_f32[i] = __bfloat162float(lat_bf16[i]);
    }

    std::vector<int32_t> tok_ids = {0, 1, 2, 3, 4};
    std::vector<float> wts = {0.35f, 0.50f, 0.65f, 0.80f, 0.95f};

    CpuMxfp4Pool pool(4);
    CpuExpertGroup cg;
    cg.fmt = ExpertFmt::MXFP4;
    cg.w1_packed = w1p.data(); cg.w1_scale = w1s.data();
    cg.w2_packed = w2p.data(); cg.w2_scale = w2s.data();
    cg.count = T;
    for (int t = 0; t < T; ++t) { cg.token_idx[t] = tok_ids[t]; cg.weight[t] = wts[t]; }
    std::vector<float> cpu_out(T * L, 0.0f);
    pool.run_groups(&cg, 1, lat_f32.data(), cpu_out.data(), T, L, I, 16.0f);

    uint8_t *dw1p, *dw1s, *dw2p, *dw2s;
    __nv_bfloat16 *dlat, *dinter;
    int32_t *dtoks;
    float *dwts, *daccum;
    GpuExpertGroup *dgrp;
    cudaMalloc(&dw1p, w1p.size()); cudaMalloc(&dw1s, w1s.size());
    cudaMalloc(&dw2p, w2p.size()); cudaMalloc(&dw2s, w2s.size());
    cudaMalloc(&dlat, T * L * 2); cudaMalloc(&dinter, T * I * 2);
    cudaMalloc(&dtoks, T * 4); cudaMalloc(&dwts, T * 4); cudaMalloc(&daccum, T * L * 4);
    cudaMalloc(&dgrp, sizeof(GpuExpertGroup));
    cudaMemcpy(dw1p, w1p.data(), w1p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw1s, w1s.data(), w1s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2p, w2p.data(), w2p.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dw2s, w2s.data(), w2s.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dlat, lat_bf16.data(), T * L * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dtoks, tok_ids.data(), T * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dwts, wts.data(), T * 4, cudaMemcpyHostToDevice);
    cudaMemset(daccum, 0, T * L * 4);
    GpuExpertGroup hgrp{dw1p, dw1s, dw2p, dw2s, 0, T};
    cudaMemcpy(dgrp, &hgrp, sizeof(GpuExpertGroup), cudaMemcpyHostToDevice);

    nc_mxfp4_experts_gpu_grouped(dlat, dgrp, 1, dtoks, dwts, dinter, daccum, L, I, 16.0f, 0);
    cudaDeviceSynchronize();
    std::vector<float> gpu_out(T * L);
    cudaMemcpy(gpu_out.data(), daccum, T * L * 4, cudaMemcpyDeviceToHost);

    double dot = 0, na = 0, nb = 0, max_d = 0;
    for (int i = 0; i < T * L; ++i) {
        dot += (double)cpu_out[i] * gpu_out[i];
        na  += (double)cpu_out[i] * cpu_out[i];
        nb  += (double)gpu_out[i] * gpu_out[i];
        max_d = std::max(max_d, (double)std::abs(cpu_out[i] - gpu_out[i]));
    }
    double cos_v = dot / (std::sqrt(na * nb) + 1e-12);
    std::printf("[PASS/CHECK] Grouped 5-tok GPU(0B-smem uint4) vs CPU MXFP4: cos=%.7f max_abs=%.6f\n", cos_v, max_d);
    cudaFree(dw1p); cudaFree(dw1s); cudaFree(dw2p); cudaFree(dw2s);
    cudaFree(dlat); cudaFree(dinter); cudaFree(dtoks); cudaFree(dwts); cudaFree(daccum); cudaFree(dgrp);
    return cos_v > 0.999999;
}

static bool test_sk_gpu_vs_cpu_parity() {
    // Verify native CUDA fwht64 + Q8_1_G64 + STRATA_DP4A S4_K/S3_K/S2_K against Strata CPU sk_codecs.cpp!
    std::mt19937 rng(7777);
    const int N = 128, K = 1536; // Flash-422B exact latent_dim=1536 (6 superblocks of 256)
    std::normal_distribution<float> nd(0.0f, 0.5f);
    std::vector<float> x(K);
    for (auto& v : x) v = nd(rng);

    std::vector<float> rot(K);
    std::vector<strata::quant::sk::BlockQ8_1_G64> xq_cpu(K / 64);
    strata::quant::sk::fwht64_f32(x.data(), rot.data(), K);
    strata::quant::sk::quantize_q8_1_g64(rot.data(), xq_cpu.data(), K);

    float *dx, *dout;
    NcBlockQ8_1_G64* dxq;
    cudaMalloc(&dx, K * 4);
    cudaMalloc(&dxq, (K / 64) * sizeof(NcBlockQ8_1_G64));
    cudaMalloc(&dout, N * 4);
    cudaMemcpy(dx, x.data(), K * 4, cudaMemcpyHostToDevice);
    nc_fwht64_quant_q8_1_gpu(dx, dxq, 1, K, 0);

    bool all_ok = true;
    const int bits_list[3] = {4, 3, 2};
    const strata::quant::sk::SkCode codes[3] = {
        strata::quant::sk::SkCode::S4_K, strata::quant::sk::SkCode::S3_K, strata::quant::sk::SkCode::S2_K
    };
    for (int ci = 0; ci < 3; ++ci) {
        size_t sb = strata::quant::sk::superblock_bytes(codes[ci]);
        std::vector<uint8_t> w((size_t)N * (K / 256) * sb);
        for (int r = 0; r < N; ++r) {
            for (int s = 0; s < K / 256; ++s) {
                uint8_t* blk = w.data() + ((size_t)r * (K / 256) + s) * sb;
                __half dh = __float2half(0.15f + 0.02f * (rng() % 10));
                std::memcpy(blk, &dh, 2);
                for (int g = 0; g < 4; ++g) blk[2 + g] = (uint8_t)(40 + (rng() % 200));
                for (size_t j = 6; j < sb; ++j) blk[j] = (uint8_t)(rng() & 0xFF);
            }
        }
        std::vector<float> ref(N);
        for (int r = 0; r < N; ++r) {
            ref[r] = strata::quant::sk::dot_sk_q8_1_row(w.data() + (size_t)r * (K / 256) * sb, codes[ci], xq_cpu.data(), K);
        }
        uint8_t* dw;
        cudaMalloc(&dw, w.size());
        cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
        nc_sk_gemv_gpu(dw, bits_list[ci], dxq, dout, N, K, 0);
        cudaDeviceSynchronize();
        std::vector<float> got(N);
        cudaMemcpy(got.data(), dout, N * 4, cudaMemcpyDeviceToHost);
        cudaFree(dw);

        double dot = 0, na = 0, nb = 0, md = 0;
        for (int r = 0; r < N; ++r) {
            dot += (double)ref[r] * got[r];
            na += (double)ref[r] * ref[r];
            nb += (double)got[r] * got[r];
            md = std::max(md, (double)std::abs(ref[r] - got[r]));
        }
        double cos_v = dot / (std::sqrt(na * nb) + 1e-12);
        std::printf("[PASS/CHECK] CUDA S%d_K (fwht64+DP4A) vs CPU sk_codecs: cos=%.7f max_abs=%.6f\n", bits_list[ci], cos_v, md);
        if (cos_v < 0.99999) all_ok = false;
    }
    cudaFree(dx); cudaFree(dxq); cudaFree(dout);
    return all_ok;
}

static bool test_parallel_moe_router() {
    // Verify 256-thread parallel k_moe_router_topk_par matches CPU ref bit-for-bit in score AND logit bias spaces!
    std::mt19937 rng(999);
    const int T = 4, E = 512, K = 10;
    std::normal_distribution<float> nd(0.0f, 1.5f);
    std::vector<float> logits(T * E), bias(E);
    for (auto& v : logits) v = nd(rng);
    for (auto& v : bias) v = 0.05f * nd(rng);
    // Inject an exact tie to verify smaller-index deterministic tie-breaking!
    logits[10] = logits[400] = 3.0f;
    bias[10] = bias[400] = 0.0f;

    float *dl, *db, *dw;
    int32_t *di;
    cudaMalloc(&dl, T * E * 4); cudaMalloc(&db, E * 4);
    cudaMalloc(&di, T * K * 4); cudaMalloc(&dw, T * K * 4);
    cudaMemcpy(dl, logits.data(), T * E * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(db, bias.data(), E * 4, cudaMemcpyHostToDevice);

    bool ok = true;
    for (int mode = 0; mode < 2; ++mode) {
        bool score_space = (mode == 0);
        nc_moe_router_topk(dl, db, di, dw, T, E, K, 3.16f, score_space, 0);
        cudaDeviceSynchronize();
        std::vector<int32_t> gids(T * K);
        std::vector<float> gwts(T * K);
        cudaMemcpy(gids.data(), di, T * K * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(gwts.data(), dw, T * K * 4, cudaMemcpyDeviceToHost);

        int mismatches = 0;
        double max_wd = 0;
        for (int t = 0; t < T; ++t) {
            std::vector<std::pair<float, int>> keys(E);
            std::vector<float> sc(E);
            for (int e = 0; e < E; ++e) {
                float lg = logits[t * E + e];
                sc[e] = 1.0f / (1.0f + std::exp(-lg));
                keys[e] = {score_space ? (sc[e] + bias[e]) : (lg + bias[e]), -e};
            }
            std::sort(keys.begin(), keys.end(), std::greater<>());
            float sw = 0;
            for (int k = 0; k < K; ++k) sw += sc[-keys[k].second];
            for (int k = 0; k < K; ++k) {
                int re = -keys[k].second;
                float rw = sc[re] * (3.16f / sw);
                if (gids[t * K + k] != re) mismatches++;
                max_wd = std::max(max_wd, (double)std::abs(gwts[t * K + k] - rw));
            }
        }
        std::printf("[PASS/CHECK] Parallel MoE router (%s bias): id_mismatch=%d max_w_diff=%.2e\n",
                    score_space ? "score" : "logit", mismatches, max_wd);
        if (mismatches > 0 || max_wd > 1e-5) ok = false;
    }
    cudaFree(dl); cudaFree(db); cudaFree(di); cudaFree(dw);
    return ok;
}

// Helper: fill deterministic valid blocks for any K-quant format (valid non-NaN/Inf FP16 scales!)
static uint16_t ut_f32_to_f16(float x) {
    uint32_t u = 0; std::memcpy(&u, &x, 4);
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (u >> 13) & 0x03FFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

static void fill_valid_kquant(NcQuantType qt, uint8_t* dst, int rows, int K, std::mt19937& rng) {
    const size_t rb = nc_qtype_row_bytes(qt, K);
    std::uniform_int_distribution<int> bd(0, 255);
    std::uniform_real_distribution<float> sd(0.01f, 0.15f);
    for (int r = 0; r < rows; ++r) {
        uint8_t* row = dst + (size_t)r * rb;
        for (size_t i = 0; i < rb; ++i) row[i] = (uint8_t)bd(rng);
        if (qt == NcQuantType::Q4_K || qt == NcQuantType::Q5_K) {
            const size_t sb_b = (qt == NcQuantType::Q4_K) ? 144u : 176u;
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * sb_b;
                uint16_t d = ut_f32_to_f16(sd(rng)), dm = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 0, &d, 2);
                std::memcpy(p + 2, &dm, 2);
            }
        } else if (qt == NcQuantType::Q6_K) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * 210u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 208, &d, 2);
            }
        } else if (qt == NcQuantType::Q3_K) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * 110u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 108, &d, 2);
            }
        } else if (qt == NcQuantType::Q8_0) {
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* p = row + (size_t)b * 34u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 0, &d, 2);
            }
        } else if (qt == NcQuantType::Q4_0 || qt == NcQuantType::Q5_0) {
            const size_t bb = nc_qtype_block_bytes(qt);
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* p = row + (size_t)b * bb;
                uint16_t d = ut_f32_to_f16(sd(rng));
                std::memcpy(p + 0, &d, 2);
            }
        } else if (qt == NcQuantType::Q4_1 || qt == NcQuantType::Q5_1) {
            const size_t bb = nc_qtype_block_bytes(qt);
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* p = row + (size_t)b * bb;
                uint16_t d = ut_f32_to_f16(sd(rng));
                uint16_t m = ut_f32_to_f16(sd(rng) * 0.25f);
                std::memcpy(p + 0, &d, 2);
                std::memcpy(p + 2, &m, 2);
            }
        } else if (qt == NcQuantType::Q2_K) {
            for (int sb = 0; sb < K / 256; ++sb) {
                uint8_t* p = row + (size_t)sb * 84u;
                uint16_t d = ut_f32_to_f16(sd(rng));
                uint16_t dm = ut_f32_to_f16(sd(rng) * 0.25f);
                std::memcpy(p + 80, &d, 2);
                std::memcpy(p + 82, &dm, 2);
            }
        }
    }
}

static bool test_kquant_cuda_and_cpu_parity() {
    std::mt19937 rng(202607);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    cublasHandle_t cublas = nullptr;
    cublasCreate(&cublas);

    const NcQuantType qts[10] = {
        NcQuantType::Q4_K, NcQuantType::Q6_K, NcQuantType::Q5_K, NcQuantType::Q3_K, NcQuantType::Q8_0,
        NcQuantType::Q4_0, NcQuantType::Q4_1, NcQuantType::Q5_0, NcQuantType::Q5_1,
        NcQuantType::Q2_K
    };
    const int N = 128, K = 768;
    const int M_list[4] = {1, 4, 6, 16};
    bool ok = true;

    for (NcQuantType qt : qts) {
        const size_t rb = nc_qtype_row_bytes(qt, K);
        std::vector<uint8_t> h_w((size_t)N * rb);
        fill_valid_kquant(qt, h_w.data(), N, K, rng);

        // Reference FP32 weights
        std::vector<float> w_f32((size_t)N * K);
        for (int n = 0; n < N; ++n) {
            nc_dq::dequant_row_f32(qt, h_w.data() + (size_t)n * rb, w_f32.data() + (size_t)n * K, K);
        }

        uint8_t *d_w = nullptr, *d_act = nullptr;
        __nv_bfloat16 *d_a = nullptr, *d_c_bf16 = nullptr, *d_deq = nullptr;
        float *d_c_f32 = nullptr;
        cudaMalloc(&d_w, h_w.size());
        cudaMemcpy(d_w, h_w.data(), h_w.size(), cudaMemcpyHostToDevice);
        cudaMalloc(&d_a, 16 * K * 2);
        cudaMalloc(&d_c_bf16, 16 * N * 2);
        cudaMalloc(&d_c_f32, 16 * N * 4);
        cudaMalloc(&d_deq, ((size_t)N * K + 16 * (K + N)) * 4);
        cudaMalloc(&d_act, 6 * nc_act_img_col_bytes(K));

        NcLinearWeight lw;
        lw.qtype = qt; lw.raw = d_w; lw.N = N; lw.K = K;

        double min_cos = 1.0;
        for (int M : M_list) {
            if (M > 6 && qt != NcQuantType::Q4_K && qt != NcQuantType::Q6_K &&
                qt != NcQuantType::Q5_K && qt != NcQuantType::Q3_K && qt != NcQuantType::Q8_0) continue;
            std::vector<uint16_t> h_a((size_t)M * K);
            std::vector<float> a_f32((size_t)M * K);
            for (int i = 0; i < M * K; ++i) {
                h_a[i] = f32_to_bf16(dist(rng));
                a_f32[i] = bf16_to_f32(h_a[i]);
            }
            cudaMemcpy(d_a, h_a.data(), (size_t)M * K * 2, cudaMemcpyHostToDevice);

            // FP32 reference C = A @ W^T
            std::vector<float> ref((size_t)M * N, 0.0f);
            for (int m = 0; m < M; ++m) {
                for (int n = 0; n < N; ++n) {
                    double acc = 0.0;
                    for (int k = 0; k < K; ++k) acc += (double)a_f32[m * K + k] * (double)w_f32[n * K + k];
                    ref[m * N + n] = (float)acc;
                }
            }

            nc_linear(cublas, d_a, lw, d_c_bf16, M, d_deq, nullptr, nullptr, d_act);
            nc_linear_f32(cublas, d_a, lw, d_c_f32, M, d_deq, nullptr, nullptr, d_act);
            cudaDeviceSynchronize();

            std::vector<uint16_t> g_bf16((size_t)M * N);
            std::vector<float> g_f32((size_t)M * N);
            cudaMemcpy(g_bf16.data(), d_c_bf16, (size_t)M * N * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(g_f32.data(), d_c_f32, (size_t)M * N * 4, cudaMemcpyDeviceToHost);

            double dot1 = 0, na1 = 0, nb1 = 0, dot2 = 0, nb2 = 0;
            for (int i = 0; i < M * N; ++i) {
                double r = ref[i], b = bf16_to_f32(g_bf16[i]), f = g_f32[i];
                dot1 += r * b; na1 += r * r; nb1 += b * b;
                dot2 += r * f; nb2 += f * f;
            }
            double c1 = dot1 / (std::sqrt(na1 * nb1) + 1e-12);
            double c2 = dot2 / (std::sqrt(na1 * nb2) + 1e-12);
            min_cos = std::min(min_cos, std::min(c1, c2));
        }

        // Also test Batched (T=1), Shared-Memory 8-Warp Grouped (T=5), and CPU AVX2 MoE on (qt, qt)!
        const int L = 768, I = 1024, T = 5;
        const size_t w1b = (size_t)I * nc_qtype_row_bytes(qt, L);
        const size_t w2b = (size_t)L * nc_qtype_row_bytes(qt, I);
        std::vector<uint8_t> hw1(w1b), hw2(w2b);
        fill_valid_kquant(qt, hw1.data(), I, L, rng);
        fill_valid_kquant(qt, hw2.data(), L, I, rng);

        std::vector<uint16_t> h_lat_bf16((size_t)T * L);
        std::vector<float> h_lat_f32((size_t)T * L), cpu_out((size_t)T * L, 0.0f);
        for (int i = 0; i < T * L; ++i) {
            h_lat_bf16[i] = f32_to_bf16(dist(rng) * 0.5f);
            h_lat_f32[i] = bf16_to_f32(h_lat_bf16[i]);
        }

        CpuExpertGroup cg;
        cg.fmt = ExpertFmt::KQUANT; cg.w1_qtype = qt; cg.w2_qtype = qt;
        cg.w1_packed = hw1.data(); cg.w2_packed = hw2.data();
        cg.count = T;
        for (int t = 0; t < T; ++t) { cg.token_idx[t] = t; cg.weight[t] = 0.7f + 0.1f * t; }
        CpuMxfp4Pool pool(4);
        pool.run_groups(&cg, 1, h_lat_f32.data(), cpu_out.data(), T, L, I, 16.0f);

        uint8_t *dw1 = nullptr, *dw2 = nullptr, *d_lat_q8 = nullptr, *d_glat_q8 = nullptr, *d_inter_q8 = nullptr;
        __nv_bfloat16 *d_lat = nullptr, *d_inter = nullptr;
        float *d_acc = nullptr, *d_wt = nullptr;
        int32_t *d_tok = nullptr;
        GpuExpertGroup *d_grp = nullptr;
        const uint8_t **d_p1 = nullptr, **d_p2 = nullptr;
        cudaMalloc(&dw1, w1b); cudaMalloc(&dw2, w2b);
        cudaMemcpy(dw1, hw1.data(), w1b, cudaMemcpyHostToDevice);
        cudaMemcpy(dw2, hw2.data(), w2b, cudaMemcpyHostToDevice);
        cudaMalloc(&d_lat, (size_t)T * L * 2);
        cudaMemcpy(d_lat, h_lat_bf16.data(), (size_t)T * L * 2, cudaMemcpyHostToDevice);
        cudaMalloc(&d_inter, (size_t)T * I * 2);
        cudaMalloc(&d_acc, (size_t)T * L * 4);
        cudaMalloc(&d_lat_q8, (size_t)T * nc_act_img_col_bytes(L));
        cudaMalloc(&d_glat_q8, (size_t)T * nc_act_img_col_bytes(L));
        cudaMalloc(&d_inter_q8, (size_t)T * nc_act_img_col_bytes(I));
        cudaMalloc(&d_tok, (size_t)T * 4);
        cudaMalloc(&d_wt, (size_t)T * 4);
        cudaMalloc(&d_grp, sizeof(GpuExpertGroup));
        cudaMalloc(&d_p1, sizeof(void*)); cudaMalloc(&d_p2, sizeof(void*));

        // 1) Shared-memory 8-warp grouped MoE (T=5)
        cudaMemset(d_acc, 0, (size_t)T * L * 4);
        GpuExpertGroup hgrp{dw1, nullptr, dw2, nullptr, 0, T};
        cudaMemcpy(d_grp, &hgrp, sizeof(hgrp), cudaMemcpyHostToDevice);
        cudaMemcpy(d_tok, cg.token_idx, (size_t)T * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(d_wt, cg.weight, (size_t)T * 4, cudaMemcpyHostToDevice);
        nc_kquant_experts_gpu_grouped(qt, qt, d_lat, T, d_grp, 1, T, d_tok, d_wt,
                                      d_inter, d_lat_q8, d_glat_q8, d_inter_q8, d_acc, L, I, 16.0f, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> gpu_grp((size_t)T * L);
        cudaMemcpy(gpu_grp.data(), d_acc, (size_t)T * L * 4, cudaMemcpyDeviceToHost);

        // 2) Batched MoE (T=1, tok 0)
        cudaMemset(d_acc, 0, (size_t)L * 4);
        const uint8_t* p1v = dw1; const uint8_t* p2v = dw2;
        cudaMemcpy(d_p1, &p1v, sizeof(void*), cudaMemcpyHostToDevice);
        cudaMemcpy(d_p2, &p2v, sizeof(void*), cudaMemcpyHostToDevice);
        nc_kquant_experts_gpu_batched(qt, qt, d_lat, 1, d_p1, d_p2, d_tok, d_wt,
                                      d_inter, d_lat_q8, d_inter_q8, d_acc, 1, L, I, 16.0f, nullptr);
        cudaDeviceSynchronize();
        std::vector<float> gpu_bat(L);
        cudaMemcpy(gpu_bat.data(), d_acc, (size_t)L * 4, cudaMemcpyDeviceToHost);

        double dg = 0, na = 0, nb = 0, db = 0, na0 = 0, nb0 = 0;
        for (int i = 0; i < T * L; ++i) {
            dg += (double)cpu_out[i] * (double)gpu_grp[i];
            na += (double)cpu_out[i] * (double)cpu_out[i];
            nb += (double)gpu_grp[i] * (double)gpu_grp[i];
        }
        for (int i = 0; i < L; ++i) {
            db += (double)cpu_out[i] * (double)gpu_bat[i];
            na0 += (double)cpu_out[i] * (double)cpu_out[i];
            nb0 += (double)gpu_bat[i] * (double)gpu_bat[i];
        }
        double cos_grp = dg / (std::sqrt(na * nb) + 1e-12);
        double cos_bat = db / (std::sqrt(na0 * nb0) + 1e-12);
        std::printf("[PASS/CHECK] K-Quant %-4s CUDA(M=1/4/6/16) min_cos=%.7f | MoE batched=%.7f smem_grp5=%.7f\n",
                    nc_qtype_name(qt), min_cos, cos_bat, cos_grp);
        if (min_cos < 0.999 || cos_bat < 0.999 || cos_grp < 0.999) ok = false;

        cudaFree(d_w); cudaFree(d_a); cudaFree(d_c_bf16); cudaFree(d_c_f32); cudaFree(d_deq); cudaFree(d_act);
        cudaFree(dw1); cudaFree(dw2); cudaFree(d_lat); cudaFree(d_inter); cudaFree(d_acc);
        cudaFree(d_lat_q8); cudaFree(d_glat_q8); cudaFree(d_inter_q8); cudaFree(d_tok); cudaFree(d_wt);
        cudaFree(d_grp); cudaFree(d_p1); cudaFree(d_p2);
    }
    cublasDestroy(cublas);
    return ok;
}

static bool test_fused_q8_epilogues() {
    std::mt19937 rng(7771);
    std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
    const int H = 3072, R = 3;
    const size_t q8_bytes = nc_act_img_col_bytes(H);

    std::vector<float> h_streams(R * H), h_rp = {0.4f, 0.35f, 0.25f}, h_f32(H);
    std::vector<uint16_t> h_nw(H), h_nb(H), h_bf(H);
    for (int i = 0; i < R * H; ++i) h_streams[i] = dist(rng);
    for (int i = 0; i < H; ++i) {
        h_f32[i] = dist(rng);
        h_nw[i]  = f32_to_bf16(0.5f + 0.5f * std::abs(dist(rng)));
        h_nb[i]  = f32_to_bf16(0.1f * dist(rng));
        h_bf[i]  = f32_to_bf16(dist(rng));
    }

    float *d_streams = nullptr, *d_rp = nullptr, *d_f32 = nullptr;
    __nv_bfloat16 *d_nw = nullptr, *d_nb = nullptr, *d_in = nullptr, *d_out = nullptr;
    uint8_t *d_q8_fused = nullptr, *d_q8_ref = nullptr;
    cudaMalloc(&d_streams, R * H * 4); cudaMalloc(&d_rp, R * 4); cudaMalloc(&d_f32, H * 4);
    cudaMalloc(&d_nw, H * 2); cudaMalloc(&d_nb, H * 2); cudaMalloc(&d_in, H * 2); cudaMalloc(&d_out, H * 2);
    cudaMalloc(&d_q8_fused, q8_bytes); cudaMalloc(&d_q8_ref, q8_bytes);
    cudaMemcpy(d_streams, h_streams.data(), R * H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_rp, h_rp.data(), R * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_f32, h_f32.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_nw, h_nw.data(), H * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_nb, h_nb.data(), H * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_in, h_bf.data(), H * 2, cudaMemcpyHostToDevice);

    auto compare = [&](const char* label) -> bool {
        cudaDeviceSynchronize();
        std::vector<uint8_t> a(q8_bytes), b(q8_bytes);
        cudaMemcpy(a.data(), d_q8_fused, q8_bytes, cudaMemcpyDeviceToHost);
        cudaMemcpy(b.data(), d_q8_ref, q8_bytes, cudaMemcpyDeviceToHost);
        int bad = 0;
        for (size_t i = 0; i < q8_bytes; ++i) if (a[i] != b[i]) bad++;
        if (bad > 0) std::printf("[FAIL] Fused Q8_1 %s: byte_diff=%d\n", label, bad);
        return bad == 0;
    };

    bool ok = true;
    nc_wide_read_rmsnorm(d_streams, d_rp, d_nw, d_out, 1, H, R, 1e-5f, nullptr, true, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("wide_read_rmsnorm");

    nc_layernorm_bf16(d_in, d_nw, d_nb, d_out, 1, H, 1e-5f, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("layernorm_bf16");

    nc_rmsnorm_f32_to_bf16(d_f32, d_nw, d_out, 1, H, 1e-5f, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("rmsnorm_f32_to_bf16");

    cudaMemcpy(d_out, h_bf.data(), H * 2, cudaMemcpyHostToDevice);
    nc_clamped_relu2_inplace(d_out, H, 16.0f, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_out, d_q8_ref, 1, H, nullptr);
    ok &= compare("clamped_relu2");

    nc_bf16_to_f32(d_in, d_f32, H, nullptr, d_q8_fused);
    nc_quant_bf16_to_act_img(d_in, d_q8_ref, 1, H, nullptr);
    ok &= compare("bf16_to_f32");

    // Multi-token T=3 fused Q8_1 parity (MTP verify batching)
    {
        const int Tm = 3;
        std::vector<float> h_st3((size_t)Tm * R * H), h_f3((size_t)Tm * H);
        std::vector<uint16_t> h_bf3((size_t)Tm * H);
        for (auto& x : h_st3) x = dist(rng);
        for (auto& x : h_bf3) x = f32_to_bf16(dist(rng));
        float *dst3 = nullptr, *df3 = nullptr;
        __nv_bfloat16 *din3 = nullptr, *dout3 = nullptr;
        uint8_t *dqf3 = nullptr, *dqr3 = nullptr;
        cudaMalloc(&dst3, h_st3.size() * 4); cudaMalloc(&df3, h_f3.size() * 4);
        cudaMalloc(&din3, h_bf3.size() * 2); cudaMalloc(&dout3, h_bf3.size() * 2);
        cudaMalloc(&dqf3, Tm * q8_bytes);    cudaMalloc(&dqr3, Tm * q8_bytes);
        cudaMemcpy(dst3, h_st3.data(), h_st3.size() * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(din3, h_bf3.data(), h_bf3.size() * 2, cudaMemcpyHostToDevice);
        auto cmp3 = [&](const char* label) -> bool {
            cudaDeviceSynchronize();
            std::vector<uint8_t> a(Tm * q8_bytes), b(Tm * q8_bytes);
            cudaMemcpy(a.data(), dqf3, Tm * q8_bytes, cudaMemcpyDeviceToHost);
            cudaMemcpy(b.data(), dqr3, Tm * q8_bytes, cudaMemcpyDeviceToHost);
            int bad = 0;
            for (size_t i = 0; i < a.size(); ++i) if (a[i] != b[i]) bad++;
            if (bad > 0) std::printf("[FAIL] Fused Q8_1 %s (T=3): byte_diff=%d\n", label, bad);
            return bad == 0;
        };
        nc_wide_read_rmsnorm(dst3, d_rp, d_nw, dout3, Tm, H, R, 1e-5f, nullptr, true, dqf3);
        nc_quant_bf16_to_act_img(dout3, dqr3, Tm, H, nullptr);
        ok &= cmp3("wide_read_rmsnorm_T3");
        nc_bf16_to_f32(din3, df3, (int64_t)Tm * H, nullptr, dqf3, H);
        nc_quant_bf16_to_act_img(din3, dqr3, Tm, H, nullptr);
        ok &= cmp3("bf16_to_f32_T3");
        cudaFree(dst3); cudaFree(df3); cudaFree(din3); cudaFree(dout3); cudaFree(dqf3); cudaFree(dqr3);
    }

    std::printf("[PASS/CHECK] Fused Q8_1 epilogues (7 kernels vs standalone): %s\n", ok ? "0 byte diff" : "MISMATCH");
    cudaFree(d_streams); cudaFree(d_rp); cudaFree(d_f32);
    cudaFree(d_nw); cudaFree(d_nb); cudaFree(d_in); cudaFree(d_out);
    cudaFree(d_q8_fused); cudaFree(d_q8_ref);
    return ok;
}

