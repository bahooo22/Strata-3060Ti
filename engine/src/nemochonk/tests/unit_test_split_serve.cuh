// tests: unit_test_split_serve.cuh - part 06 of the unit_test split. gdp warp fast paths, prefix split, decode serve path, split q6/policy/refill/live
    bool ok = true;
    const int D = 256, topk = 2048;
    struct Case { int T; int pos_start; int H; bool sparse; const char* tag; };
    const Case cases[] = {
        {64,  2048, 16, false, "dense-H16"},
        {64,  1024, 32, false, "dense-H32"},
        {64,  4096, 16, true,  "sparse-H16"},
    };
    for (const auto& tc : cases) {
        const int kv_len = tc.pos_start + tc.T;
        std::mt19937 rng(88800 + tc.H + (tc.sparse ? 100 : 0));
        std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
        std::vector<uint16_t> hq((size_t)tc.T * tc.H * D);
        std::vector<uint16_t> hk((size_t)kv_len * D);
        std::vector<uint16_t> hv((size_t)kv_len * D);
        for (auto& x : hq) x = f32_to_bf16(dist(rng));
        for (auto& x : hk) x = f32_to_bf16(dist(rng));
        for (auto& x : hv) x = f32_to_bf16(dist(rng));
        std::vector<int32_t> hsp;
        if (tc.sparse) {
            hsp.resize((size_t)tc.T * topk);
            for (int t = 0; t < tc.T; ++t) {
                const int max_p = tc.pos_start + t;
                for (int i = 0; i < topk; ++i) {
                    hsp[(size_t)t * topk + i] = (i * 2) % (max_p + 1);
                }
            }
        }

        __nv_bfloat16 *dq, *dk, *dv, *do_ref, *do_tc;
        int32_t* dsp = nullptr;
        float *dso, *dsml;
        cudaMalloc(&dq, hq.size() * 2);
        cudaMalloc(&dk, hk.size() * 2);
        cudaMalloc(&dv, hv.size() * 2);
        cudaMalloc(&do_ref, hq.size() * 2);
        cudaMalloc(&do_tc,  hq.size() * 2);
        cudaMalloc(&dso, (size_t)tc.H * 32 * D * 4);
        cudaMalloc(&dsml, (size_t)tc.H * 32 * 2 * 4);
        if (tc.sparse) {
            cudaMalloc(&dsp, hsp.size() * 4);
            cudaMemcpy(dsp, hsp.data(), hsp.size() * 4, cudaMemcpyHostToDevice);
        }
        cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);

        nc_mqa_attention(dq, dk, dv, dsp, topk, do_ref, dso, dsml, tc.pos_start, tc.T, tc.H, D, nullptr, nullptr, NcKvType::BF16, false);
        nc_mqa_attention(dq, dk, dv, dsp, topk, do_tc,  dso, dsml, tc.pos_start, tc.T, tc.H, D, nullptr, nullptr, NcKvType::BF16, true);
        cudaDeviceSynchronize();

        std::vector<uint16_t> ho_ref(hq.size()), ho_tc(hq.size());
        cudaMemcpy(ho_ref.data(), do_ref, ho_ref.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(ho_tc.data(),  do_tc,  ho_tc.size() * 2,  cudaMemcpyDeviceToHost);

        double dot = 0, na = 0, nb = 0, max_d = 0;
        for (size_t i = 0; i < ho_ref.size(); ++i) {
            double a = bf16_to_f32(ho_ref[i]), b = bf16_to_f32(ho_tc[i]);
            dot += a * b; na += a * a; nb += b * b;
            max_d = std::max(max_d, std::abs(a - b));
        }
        double cos_s = dot / (std::sqrt(na * nb) + 1e-12);

        cudaEvent_t e0, e1, e2;
        cudaEventCreate(&e0); cudaEventCreate(&e1); cudaEventCreate(&e2);
        cudaEventRecord(e0);
        for (int it = 0; it < 5; ++it)
            nc_mqa_attention(dq, dk, dv, dsp, topk, do_ref, dso, dsml, tc.pos_start, tc.T, tc.H, D, nullptr, nullptr, NcKvType::BF16, false);
        cudaEventRecord(e1);
        for (int it = 0; it < 5; ++it)
            nc_mqa_attention(dq, dk, dv, dsp, topk, do_tc,  dso, dsml, tc.pos_start, tc.T, tc.H, D, nullptr, nullptr, NcKvType::BF16, true);
        cudaEventRecord(e2);
        cudaEventSynchronize(e2);
        float ms_ref = 0.0f, ms_tc = 0.0f;
        cudaEventElapsedTime(&ms_ref, e0, e1);
        cudaEventElapsedTime(&ms_tc,  e1, e2);
        cudaEventDestroy(e0); cudaEventDestroy(e1); cudaEventDestroy(e2);

        bool pass = (cos_s > 0.99999 && max_d < 2e-2);
        std::printf("[%s] MQA Tiled MMA TC (%s, T=%d, kv=%d): cos=%.7f max=%.5f | ref=%.3fms tc=%.3fms (%.2fx)\n",
                    pass ? "PASS/CHECK" : "FAIL", tc.tag, tc.T, kv_len, cos_s, max_d,
                    ms_ref * 0.2f, ms_tc * 0.2f, ms_ref / (ms_tc + 1e-6f));
        ok &= pass;

        cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(do_ref); cudaFree(do_tc);
        cudaFree(dso); cudaFree(dsml);
        if (dsp) cudaFree(dsp);
    }
    return ok;
}

static bool test_gdp_warp_fast_paths() {
    bool ok = true;
    /* 1. nc_gdp_recurrence with ssm_hist != nullptr (MTP rollback snapshots) + hh_outer + prebaked A */
    {
        const int T = 4, H = 24, dk = 128, dv = 64, n_hh = 3;
        const float decay_lb = -20.0f;
        std::mt19937 rng(4242);
        std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
        auto mk_bf16 = [&](size_t n) {
            std::vector<uint16_t> v(n);
            for (auto& x : v) x = f32_to_bf16(dist(rng));
            return v;
        };
        auto hq = mk_bf16((size_t)T * H * dk);
        auto hk = mk_bf16((size_t)T * H * n_hh * dk);
        auto hv = mk_bf16((size_t)T * H * n_hh * dv);
        auto hdec = mk_bf16((size_t)T * H);
        auto hbet = mk_bf16((size_t)T * H * n_hh);
        std::vector<float> hA(H), hdt(H), hssm0((size_t)H * dv * dk);
        for (int h = 0; h < H; ++h) { hA[h] = -std::exp(dist(rng)); hdt[h] = dist(rng); }
        for (auto& x : hssm0) x = dist(rng) * 0.25f;

        std::vector<float> ref_s = hssm0;
        std::vector<float> ref_hist((size_t)T * H * dv * dk, 0.0f);
        std::vector<float> ref_o((size_t)T * H * dv, 0.0f);
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < H; ++h) {
                float d_in = bf16_to_f32(hdec[(size_t)t * H + h]) + hdt[h];
                float sp = (d_in <= 20.0f) ? std::log1p(std::exp(d_in)) : d_in;
                float dec_f = std::exp(std::max(hA[h] * sp, decay_lb));
                float* S = ref_s.data() + (size_t)h * dv * dk;
                for (int i = 0; i < dv * dk; ++i) S[i] *= dec_f;
                for (int hh = 0; hh < n_hh; ++hh) {
                    size_t kh = ((size_t)t * n_hh + hh) * H + h;
                    double ksq = 0.0;
                    std::vector<double> kf(dk);
                    for (int i = 0; i < dk; ++i) { kf[i] = bf16_to_f32(hk[kh * dk + i]); ksq += kf[i] * kf[i]; }
                    double kinv = 1.0 / std::sqrt(ksq + 1e-6);
                    for (int i = 0; i < dk; ++i) kf[i] *= kinv;
                    double bet = 1.0 / (1.0 + std::exp(-(double)bf16_to_f32(hbet[kh])));
                    for (int r = 0; r < dv; ++r) {
                        double kv = 0.0;
                        for (int i = 0; i < dk; ++i) kv += (double)S[(size_t)r * dk + i] * kf[i];
                        double delta = ((double)bf16_to_f32(hv[kh * dv + r]) - kv) * bet;
                        for (int i = 0; i < dk; ++i) S[(size_t)r * dk + i] = (float)((double)S[(size_t)r * dk + i] + delta * kf[i]);
                    }
                }
                double qsq = 0.0;
                std::vector<double> qf(dk);
                for (int i = 0; i < dk; ++i) { qf[i] = bf16_to_f32(hq[((size_t)t * H + h) * dk + i]); qsq += qf[i] * qf[i]; }
                double qinv = 1.0 / (std::sqrt(qsq + 1e-6) * std::sqrt((double)dk));
                for (int i = 0; i < dk; ++i) qf[i] *= qinv;
                for (int r = 0; r < dv; ++r) {
                    double acc = 0.0;
                    for (int i = 0; i < dk; ++i) acc += (double)S[(size_t)r * dk + i] * qf[i];
                    ref_o[((size_t)t * H + h) * dv + r] = (float)acc;
                }
                std::memcpy(ref_hist.data() + ((size_t)t * H + h) * dv * dk, S, (size_t)dv * dk * sizeof(float));
            }
        }

        __nv_bfloat16 *dq, *dkp, *dvp, *ddec, *dbet, *dout;
        float *dA, *ddt, *dssm, *dhist;
        cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dkp, hk.size() * 2); cudaMalloc(&dvp, hv.size() * 2);
        cudaMalloc(&ddec, hdec.size() * 2); cudaMalloc(&dbet, hbet.size() * 2); cudaMalloc(&dout, ref_o.size() * 2);
        cudaMalloc(&dA, H * 4); cudaMalloc(&ddt, H * 4);
        cudaMalloc(&dssm, hssm0.size() * 4); cudaMalloc(&dhist, ref_hist.size() * 4);
        cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dkp, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dvp, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(ddec, hdec.data(), hdec.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dbet, hbet.data(), hbet.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dA, hA.data(), H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(ddt, hdt.data(), H * 4, cudaMemcpyHostToDevice);
        cudaMemcpy(dssm, hssm0.data(), hssm0.size() * 4, cudaMemcpyHostToDevice);

        nc_gdp_recurrence(dq, dkp, dvp, ddec, dbet, dA, ddt, dssm, dout,
                          T, H, dk, dv, n_hh, decay_lb, nullptr, dhist, true, true);
        cudaDeviceSynchronize();
        std::vector<uint16_t> go(ref_o.size());
        std::vector<float> gs(ref_s.size()), gh(ref_hist.size());
        cudaMemcpy(go.data(), dout, go.size() * 2, cudaMemcpyDeviceToHost);
        cudaMemcpy(gs.data(), dssm, gs.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(gh.data(), dhist, gh.size() * 4, cudaMemcpyDeviceToHost);
        double max_o = 0.0, max_s = 0.0, max_h = 0.0;
        for (size_t i = 0; i < go.size(); ++i)
            max_o = std::max(max_o, (double)std::abs(bf16_to_f32(go[i]) - bf16_to_f32(f32_to_bf16(ref_o[i]))));
        for (size_t i = 0; i < gs.size(); ++i) max_s = std::max(max_s, (double)std::abs(gs[i] - ref_s[i]));
        for (size_t i = 0; i < gh.size(); ++i) max_h = std::max(max_h, (double)std::abs(gh[i] - ref_hist[i]));
        bool pass = (max_o <= 1e-2 && max_s < 1e-4 && max_h < 1e-4);
        std::printf("[%s] GDP warp128x8 MTP+ssm_hist+hh_outer (T=4, H=24): max_o=%.6f max_s=%.2e max_hist=%.2e\n",
                    pass ? "PASS/CHECK" : "FAIL", max_o, max_s, max_h);
        ok &= pass;
        cudaFree(dhist); cudaFree(dssm); cudaFree(ddt); cudaFree(dA);
        cudaFree(dout); cudaFree(dbet); cudaFree(ddec); cudaFree(dvp); cudaFree(dkp); cudaFree(dq);
    }

    /* 2. nc_gdp_o_norm_gated prefill warp64 path (T=64, H=24, dv=64, out_act_q8=nullptr) */
    {
        const int T = 64, H = 24, dv = 64;
        const float eps = 1e-5f;
        std::mt19937 rng(5151);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        std::vector<uint16_t> hx((size_t)T * H * dv), hz((size_t)T * H * dv), hw((size_t)H * dv);
        for (auto& x : hx) x = f32_to_bf16(dist(rng));
        for (auto& x : hz) x = f32_to_bf16(dist(rng));
        for (auto& x : hw) x = f32_to_bf16(dist(rng) + 1.0f);
        __nv_bfloat16 *dx, *dz, *dw, *dout;
        cudaMalloc(&dx, hx.size() * 2); cudaMalloc(&dz, hz.size() * 2);
        cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dout, hx.size() * 2);
        cudaMemcpy(dx, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dz, hz.data(), hz.size() * 2, cudaMemcpyHostToDevice);
        cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
        nc_gdp_o_norm_gated(dx, dz, dw, dout, T, H, dv, eps, nullptr, nullptr);
        cudaDeviceSynchronize();
        std::vector<uint16_t> go(hx.size());
        cudaMemcpy(go.data(), dout, go.size() * 2, cudaMemcpyDeviceToHost);
        double max_d = 0.0;
        for (int t = 0; t < T; ++t) {
            for (int h = 0; h < H; ++h) {
                size_t base = ((size_t)t * H + h) * dv;
                double ss = 0.0;
                double g[64];
                for (int i = 0; i < dv; ++i) {
                    double zv = bf16_to_f32(hz[base + i]);
                    g[i] = bf16_to_f32(hx[base + i]) * (zv / (1.0 + std::exp(-zv)));
                    ss += g[i] * g[i];
                }
                double inv = 1.0 / std::sqrt(ss / (double)dv + (double)eps);
                for (int i = 0; i < dv; ++i) {
                    float ref = bf16_to_f32(f32_to_bf16((float)(g[i] * inv * (double)bf16_to_f32(hw[(size_t)h * dv + i]))));
                    max_d = std::max(max_d, (double)std::abs(bf16_to_f32(go[base + i]) - ref));
                }
            }
        }
        bool pass = (max_d <= 1e-2);
        std::printf("[%s] GDP o_norm_gated warp64 prefill (T=64, H=24, dv=64): max_abs=%.6f\n",
                    pass ? "PASS/CHECK" : "FAIL", max_d);
        ok &= pass;
        cudaFree(dout); cudaFree(dw); cudaFree(dz); cudaFree(dx);
    }
    return ok;
}

static bool test_prefix_split_pos() {
    constexpr int EOS = 2, INST = 3, INST_END = 4, THINK = 34, THINK_END = 35;
    bool ok = true;
    // Turn 1 reasoning_effort=none: ends with [/INST][THINK][/THINK] -> split right after [/INST]
    const std::vector<int> t1_none = {1, INST, 100, 101, INST_END, THINK, THINK_END};
    ok &= (nc_prefix_split_pos(t1_none.data(), (int)t1_none.size(), 0, EOS, INST_END) == 5);
    // Turn 2 reasoning_effort=none: prefers deeper Turn 2 [/INST] over Turn 1 EOS
    const std::vector<int> t2_none = {1, INST, 100, INST_END, 200, EOS, INST, 300, INST_END, THINK, THINK_END};
    ok &= (nc_prefix_split_pos(t2_none.data(), (int)t2_none.size(), 4, EOS, INST_END) == 9);
    // Turn 1 reasoning_effort=low: ends right on [/INST] -> 0 (end-of-prefill checkpoints it)
    const std::vector<int> t1_low = {1, INST, 100, 101, INST_END};
    ok &= (nc_prefix_split_pos(t1_low.data(), (int)t1_low.size(), 0, EOS, INST_END) == 0);
    // Turn 2 reasoning_effort=low: splits right after Turn 1 EOS
    const std::vector<int> t2_low = {1, INST, 100, INST_END, 200, EOS, INST, 300, INST_END};
    ok &= (nc_prefix_split_pos(t2_low.data(), (int)t2_low.size(), 4, EOS, INST_END) == 6);
    // Boundary/empty cases
    ok &= (nc_prefix_split_pos(nullptr, 0, 0, EOS, INST_END) == 0);
    ok &= (nc_prefix_split_pos(t1_low.data(), 2, 0, EOS, INST_END) == 0);
    std::printf("[%s] Prefix split boundary (reasoning=none / low, turn 1-2): %s\n",
                ok ? "PASS/CHECK" : "FAIL", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_http_image_route_11017() {
    constexpr int EOS = 2, INST = 3, INST_END = 4, THINK = 34, THINK_END = 35;
    bool ok = true;
    // reasoning_effort=none appends [THINK][/THINK] after [/INST], producing a valid split_pos < len.
    const std::vector<int> img_none = {1, INST, 100, 101, INST_END, THINK, THINK_END};
    const int sp = nc_prefix_split_pos(img_none.data(), (int)img_none.size(), 0, EOS, INST_END);
    ok &= (sp == 5);
    // Text-only request: reuses prefix and takes the split_pos checkpoint branch.
    ok &= nc_http_should_reuse_prefix(false);
    ok &= nc_http_should_split_prefix(false, sp, 0, (int)img_none.size());
    // Image request (#11017): must NOT reuse a text-only prefix and must NOT take the text-only split branch.
    ok &= !nc_http_should_reuse_prefix(true);
    ok &= !nc_http_should_split_prefix(true, sp, 0, (int)img_none.size());
    ok &= !nc_http_should_split_prefix(true, sp, 3, (int)img_none.size());
    std::printf("[%s] HTTP image routing on reasoning=none & cached prefix (#11017): %s\n",
                ok ? "PASS/CHECK" : "FAIL", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_gdp_halo_plan_11047() {
    bool ok = true;
    // Short prompts (6-8 tokens, T <= 256) route to dedicated fixed small halo buffer (never reallocated).
    ok &= ncx::gdppp::gdp_halo_use_small(6);
    ok &= ncx::gdppp::gdp_halo_use_small(8);
    ok &= ncx::gdppp::gdp_halo_use_small(256);
    ok &= !ncx::gdppp::gdp_halo_use_small(257);
    ok &= !ncx::gdppp::gdp_halo_use_small(4096);
    ok &= (ncx::gdppp::gdp_halo_small_elems() == (size_t)3 * 16896u);
    // Multi-tile halo floor is 16 tiles (4096 tokens) and grows cleanly past 4096.
    ok &= (ncx::gdppp::gdp_halo_target_cap(8) == (size_t)16 * 3 * 16896u);
    ok &= (ncx::gdppp::gdp_halo_target_cap(4096) == (size_t)16 * 3 * 16896u);
    ok &= (ncx::gdppp::gdp_halo_target_cap(4097) == (size_t)17 * 3 * 16896u);
    std::printf("[%s] GDP halo capture-safe sizing & small-tile isolation (#11047): %s\n",
                ok ? "PASS/CHECK" : "FAIL", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_decode_serve_path() {
    bool ok = true;
    ok &= (nc_decode_serve_path("/tmp/a.png") == "/tmp/a.png");
    ok &= (nc_decode_serve_path("/tmp/my%20pic%251.png") == "/tmp/my pic%1.png");
    // Single-pass decode: `%2520` must become literal `%20`, never a space.
    ok &= (nc_decode_serve_path("a%2520b") == "a%20b");
    ok &= (nc_decode_serve_path("trail%") == "trail%");
    ok &= (nc_decode_serve_path("") == "");
    std::printf("[%s] Serve image path percent-decoding: %s\n",
                ok ? "PASS/CHECK" : "FAIL", ok ? "OK" : "FAIL");
    return ok;
}

// Full-width GDP output and dense FFN dimensions, no TP tail dispatch.
static bool test_split_q6() {
    constexpr int M=5, N=32;
    cublasHandle_t h;
    if(cublasCreate(&h)!=CUBLAS_STATUS_SUCCESS)return false;
    bool ok=true;
    for(int K:{1536,3072,4096,12288}){
        std::vector<uint8_t> payload(size_t(N)*K*3/4);
        std::vector<__half> scales(size_t(N)*K/32,__float2half(1.f/128));
        std::vector<uint16_t> x(M*K);
        std::vector<float> ref(M*N),got(M*N);
        for(int i=0;i<M*K;i++)x[i]=f32_to_bf16(i%32 ? float(i%13-6) : 127.f);
        for(int i=0;i<N*K;i++){
            int q=i%63-31;
            unsigned u=q+32;
            payload[(i/8)*4+i%4]|=(u&15)<<((i/4%2)*4);
            payload[N*K/2+(i/16)*4+i%4]|=(u>>4)<<((i/4%4)*2);
            for(int m=0;m<M;m++)ref[m*N+i/K]+=bf16_to_f32(x[m*K+i%K])*q/128.f;
        }
        NcLinearWeight w{};
        w.K=K; w.N=N; w.bits=6; w.tp=false;
        __nv_bfloat16 *in=nullptr,*scratch=nullptr;
        float* out=nullptr;
        ok=ok && cudaMalloc(&w.q8,payload.size())==cudaSuccess &&
            cudaMalloc(&w.act,4*K*9/8)==cudaSuccess &&
            cudaMalloc(&w.scale,scales.size()*2)==cudaSuccess &&
            cudaMalloc(&in,x.size()*2)==cudaSuccess &&
            cudaMalloc(&out,M*N*4)==cudaSuccess &&
            cudaMalloc(&scratch,N*K*2)==cudaSuccess &&
            cudaMemcpy(w.q8,payload.data(),payload.size(),cudaMemcpyHostToDevice)==cudaSuccess &&
            cudaMemcpy(w.scale,scales.data(),scales.size()*2,cudaMemcpyHostToDevice)==cudaSuccess &&
            cudaMemcpy(in,x.data(),x.size()*2,cudaMemcpyHostToDevice)==cudaSuccess;
        for(int m=1;ok && m<=M;m++){
            nc_linear_f32(h,in,w,out,m,scratch,0);
            ok=cudaGetLastError()==cudaSuccess &&
               cudaMemcpy(got.data(),out,m*N*4,cudaMemcpyDeviceToHost)==cudaSuccess &&
               std::equal(ref.begin(),ref.begin()+m*N,got.begin());
        }
        cudaFree(in);cudaFree(out);cudaFree(scratch);
        cudaFree(w.act);cudaFree(w.q8);cudaFree(w.scale);
        std::printf("[PASS/CHECK] Split Q6 K=%d M=1..5 exact=%d\n",K,int(ok));
    }
    cublasDestroy(h);
    return ok;
}

static bool test_split_policy() {
    SplitArena a;
    if(SplitArena::extra(91,10,3,100)!=3 || SplitArena::extra(91,10,3,511)!=1 ||
       SplitArena::extra(91,10,0,100)!=0)return false;
    // Only the transition into small windows should request a refill.
    for(int i=0;i<2;i++){
        if(a.enter(1024) || a.decoding || a.enter(5) || !a.enter(4) ||
           !a.decoding || a.enter(1) || !a.decoding)return false;
    }
    float p[]={.8f,.5f,.3f};
    for(int k=0;k<4;k++){
        float floor[]={.9f,.65f,.5f,0.f};
        int n=0;
        for(float x:p){if(!draft_allowed(x,floor[k]))break;++n;}
        if(n!=k)return false;
    }
    std::printf("[PASS/CHECK] split arena two cycles, adaptive K=0..3 and threshold equality\n");
    return true;
}

// Optional checkpoint test on one 24 GiB card. Staging guarantees the same
// prefill arithmetic when four slots move between the fixed and borrowed sets.
// Each cycle appends to the existing state rather than resetting the engine.
static bool test_split_refill(const char* model, const char* profile) {
    NcEngineOpts o;
    o.model_dir=model; o.expert_profile=profile;
    o.max_ctx=8704; o.max_chunk=256; o.stage_min=64;
    o.placement="split"; o.dense_quant="q6all"; o.split_fast=true;
    o.stable=true; o.cpu_q8=true; o.cpu_threads=24; o.route_packet=true;
    o.split_early_cpu=true;
    o.load_mtp=true; o.draft_slots=183; o.tp_mx_q8=0;
    std::string err;
    std::vector<float> reference;
    std::vector<int> ids;
    for(int dynamic=0;dynamic<2;dynamic++){
        NcEngine eng;
        o.reclaim_prefill=dynamic; o.fixed_slots=dynamic?183:187;
        if(!eng.load(o,err)){std::fprintf(stderr,"%s\n",err.c_str());return false;}
        std::vector<float> logits;
        std::vector<int> pred;
        for(int cycle=0;cycle<2;cycle++){
            std::vector<int> p(97);
            for(int i=0;i<int(p.size());i++)p[i]=1000+cycle*311+i;
            int id;
            std::vector<float> v;
            if(!eng.forward_tokens(p.data(),int(p.size()),true,&v,&id,err))return false;
            logits.insert(logits.end(),v.begin(),v.end());
            eng.reset_stats();
            for(int k=1;k<=3;k++){
                if(!eng.set_mtp_floor(k==2?1.f:0.f))return false;
                if(!eng.score_mtp(id,k,v,id,err))return false;
                pred.push_back(id);
                logits.insert(logits.end(),v.begin(),v.end());
            }
            if(eng.stats().reload_bytes!=uint64_t(dynamic)*28*4*3342336)return false;
            if(eng.cur_pos()!=100*(cycle+1))return false;
        }
        if(!dynamic){
            reference=std::move(logits);ids=std::move(pred);
        }else if(logits.size()!=8*262144 || reference.size()!=logits.size() || pred!=ids ||
                 std::memcmp(logits.data(),reference.data(),logits.size()*sizeof(float)))return false;
    }
    std::printf("[PASS/CHECK] static vs borrowed WY+slab, 2 cached cycles, 2097152 bit-identical logits\n");
    return true;
}

// Same staged prompt and storage for both producers. Fixed D2D ranking
// must give identical answers. Async publication is timing dependent, so
// check its invariants and actual progress separately across two handoffs.
static bool test_split_live(const char* model,const char* profile) {
    NcEngineOpts o;
    o.model_dir=model; o.expert_profile=profile;
    o.max_ctx=8704; o.max_chunk=256; o.stage_min=128; o.stage_batch=4;
    o.placement="split"; o.dense_quant="q6all"; o.split_fast=true;
    o.stable=true; o.cpu_q8=true; o.cpu_threads=24; o.tp_mx_q8=0;
    o.load_mtp=true; o.mtp_floor=.65f; o.fixed_slots=203;
    o.vram_reserve_gib=.50; o.cache_warm=64;
    struct Hints { int calls=0; bool valid=true; } hints;
    std::vector<float> reference;
    for(int mode=0;mode<3;mode++){
        o.route_packet=o.split_early_cpu=mode!=0;
        o.cache_budget=mode==2?4:0;
        if(mode==1){
            o.hint_context=&hints;
            o.hint_sink=[](void* ptr,const NcExpertHint& h){
                auto& check=*static_cast<Hints*>(ptr);
                ++check.calls;
                check.valid &= h.target>=1 && h.target<28 && h.ahead==1 && h.row>=0 && h.row<4;
                for(int i=0;i<10;++i)
                    check.valid &= h.ids[i]>=0 && h.ids[i]<512 && std::isfinite(h.confidence[i]);
            };
        }else o.hint_sink=nullptr;
        NcEngine eng;
        std::string err;
        if(!eng.load(o,err)){std::fprintf(stderr,"%s\n",err.c_str());return false;}
        std::vector<float> values;
        for(int turn=0;turn<2;++turn){
            std::vector<int> p(259);
            for(int i=0;i<int(p.size());++i)p[i]=1300+turn*500+i%49;
            int id;
            if(!eng.forward_tokens(p.data(),int(p.size()),false,nullptr,&id,err))return false;
            for(int k=0;k<16;++k){
                std::vector<float> v;
                if(!eng.score_mtp(id,1+k%3,v,id,err) || v.size()!=262144 ||
                   !std::all_of(v.begin(),v.end(),[](float x){return std::isfinite(x);}))return false;
                values.insert(values.end(),v.begin(),v.end());
            }
            if(eng.cur_pos()!=(turn+1)*275)return false;
        }
        const auto& s=eng.stats();
        if(!s.cache_d2d || s.cache_commits>s.cache_submits || s.cache_submits>32*4 ||
           (mode==2)!=bool(s.cache_commits) || s.total_expert_lookups<s.vram_expert_hits)return false;
        if(!mode)reference=std::move(values);
        if(mode==1 && (values.size()!=reference.size() ||
           std::memcmp(reference.data(),values.data(),values.size()*sizeof(float))))return false;
        std::printf("[PASS/CHECK] live packet mode=%d D2D=%llu submitted=%llu published=%llu\n",
            mode,(unsigned long long)s.cache_d2d,(unsigned long long)s.cache_submits,
            (unsigned long long)s.cache_commits);
    }
    return hints.valid && hints.calls>0;
}

static bool test_live_cache() {
    NcEngineOpts opts;
    opts.stage_min=512; opts.stage_warm=8; opts.cache_warm=64;
    opts.cache_budget=4; opts.freeze_cache=true;
    opts.resolve_freeze();
    bool ok=opts.stage_min==512 && !opts.stage_warm && !opts.cache_warm &&
            !opts.cache_budget && !opts.promote_thresh;
    // The reclaimed arena has a second map, never expose it to mutable
    // admission. Rejection must happen before opening a model.
    for(int warm : {0,64}){
        NcEngineOpts bad;
        bad.placement="split"; bad.split_fast=true; bad.reclaim_prefill=true;
        bad.cache_warm=warm; bad.stage_min=64; bad.cache_budget=warm?0:4;
        NcEngine engine;
        std::string why;
        ok &= !engine.load(bad,why) && why.find("reclaim needs")!=std::string::npos;
    }
    live::Round round;
    for (int limit : {0,1,4,28}) for (int step=0;step<40;step++) {
        round.begin(limit);
        int issued=0;
        for (int i=0;i<32;i++) if(round.eligible()){ --round.left; ++issued; }
        ok &= issued==limit;
    }
    live::Policy p;
    std::vector<int> slots{0,1,-1},map(512,-1);
    map[0]=0; map[1]=1; p.spare=2;
    const int chunk[]={0,0,0,2,2,3};
    p.observe(chunk,6,6,true);
    p.observe(chunk,6,6,true);
    std::vector<int> cold{3,2}, victims=slots;
    p.rank(cold,victims);
    ok &= p.prompt[2]==4 && cold[0]==2 && victims.size()==2 && victims[0]==1;

    // Use full expert payloads, distinct byte patterns and a real delayed
    // nonblocking stream. Polling a busy event must leave both maps intact.
    constexpr size_t bytes=3342336;
    uint8_t *pool=nullptr,*slab=nullptr,*host=nullptr;
    cudaStream_t stream=nullptr,copy=nullptr;
    cudaEvent_t ready=nullptr;
    live::check(cudaMalloc(&pool,3*bytes));
    live::check(cudaMalloc(&slab,bytes));
    live::check(cudaMallocHost(&host,bytes));
    live::check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
    live::check(cudaStreamCreateWithFlags(&copy,cudaStreamNonBlocking));
    live::check(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming));
    live::check(cudaMemsetAsync(slab,0x32,bytes,stream));
    live::warm(pool+bytes,slab,bytes,stream,1,2,map,slots);
    live::check(cudaMemsetAsync(slab,0x91,bytes,stream));
    live::check(cudaMemcpyAsync(host,pool+bytes,bytes,cudaMemcpyDeviceToHost,stream));
    live::check(cudaStreamSynchronize(stream));
    ok &= map[1]<0 && map[2]==1 && slots[1]==2 &&
          std::all_of(host,host+bytes,[](uint8_t x){return x==0x32;});
    const int ids[]={2,3};
    p.observe(ids,2,1,false);
    ok &= p.choose(ids+1,1)<0 && p.choose(nullptr,0)<0;
    p.observe(ids,2,1,false);
    ok &= p.choose(ids+1,1)==3 && p.victim(slots,3)==0;
    std::memset(host,0x67,bytes);
    std::atomic<bool> go{false};
    live::check(cudaLaunchHostFunc(copy,[](void* ptr) {
        auto* flag=static_cast<std::atomic<bool>*>(ptr);
        auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(2);
        while(!flag->load() && std::chrono::steady_clock::now()<deadline)
            std::this_thread::yield();
    },&go));
    p.submit(3,pool+2*bytes,host,bytes,copy,ready);
    bool early=p.poll(ready,map,slots);
    go.store(true);
    ok &= !early && p.pending==3 && map[3]<0 && map[0]==0 && slots[2]<0;
    live::check(cudaEventSynchronize(ready));
    ok &= p.poll(ready,map,slots) && map[0]<0 && map[3]==2 && slots[2]==3 && p.spare==0;
    live::check(cudaMemcpy(host,pool+2*bytes,bytes,cudaMemcpyDeviceToHost));
    ok &= std::all_of(host,host+bytes,[](uint8_t x){return x==0x67;});
    p.rows=127;
    p.observe(ids,1,1,false);
    ok &= p.heat[3]==1 && p.heat[2]==2;
    cudaStreamDestroy(copy); cudaStreamDestroy(stream); cudaEventDestroy(ready);
    cudaFree(pool); cudaFree(slab); cudaFreeHost(host);
    std::printf("[PASS/CHECK] Live freeze, budget, eviction, D2D slab, delayed H2D, decay exact=%d\n",int(ok));
    return ok;
}

static bool test_serve_hold_bounds() {
    bool ok = true;
    int hn = -1, hid = -1;
    ok &= nc_parse_serve_hold("49152:35", hn, hid) && hn == 49152 && hid == 35;
    ok &= nc_parse_serve_hold("1:0", hn, hid) && hn == 1 && hid == 0;
    hn = 7; hid = 9;
    ok &= !nc_parse_serve_hold("0:35", hn, hid) && hn == 7 && hid == 9;
    ok &= !nc_parse_serve_hold("-5:35", hn, hid) && hn == 7 && hid == 9;
    ok &= !nc_parse_serve_hold("10:-1", hn, hid) && hn == 7 && hid == 9;
    ok &= !nc_parse_serve_hold("10", hn, hid) && hn == 7 && hid == 9;
    ok &= !nc_parse_serve_hold(":35", hn, hid) && hn == 7 && hid == 9;
    ok &= !nc_parse_serve_hold("10:", hn, hid) && hn == 7 && hid == 9;
    ok &= !nc_parse_serve_hold("10:abc", hn, hid) && hn == 7 && hid == 9;

    // Draft cap near hold / max_new: guarantees gen_cnt + k + 1 <= cap and cur_pos == prompt + cap - 1.
    ok &= (nc_serve_max_drafts(10, 10) == 0);
    ok &= (nc_serve_max_drafts(9, 10) == 0);   // 1 token left -> plain 1-token step, no draft
    ok &= (nc_serve_max_drafts(8, 10) == 1);   // 2 tokens left -> at most 1 draft (+ 1 bonus = 2)
    ok &= (nc_serve_max_drafts(7, 10) == 2);
    ok &= (nc_serve_max_drafts(4, 10) == 5);
    ok &= (nc_serve_max_drafts(0, 100) == 5);

    // Simulate hold lifecycle with SlotHold: stops at hold_n unless hold_id (35 = [/THINK]) is emitted first.
    auto h = strata::core::slot_hold_from(5, 35, true);
    ok &= (strata::core::slot_cap(64, h) == 5);
    ok &= !strata::core::slot_hold_reached(h, 4, 64);
    ok &= strata::core::slot_hold_reached(h, 5, 64);
    strata::core::slot_hold_emitted(h, 35);
    ok &= !h.on && (strata::core::slot_cap(64, h) == 64);
    ok &= !strata::core::slot_hold_reached(h, 5, 64);

    std::printf("[%s] Serve GEN hold=N:ID parse and draft cap: %s\n", ok ? "PASS/CHECK" : "FAIL", ok ? "OK" : "BAD");
    return ok;
}

static bool test_random_default_seed() {
    std::vector<uint64_t> seeds(64);
    for (uint64_t& s : seeds) s = nc_random_seed();
    std::sort(seeds.begin(), seeds.end());
    const size_t uniq = (size_t)(std::unique(seeds.begin(), seeds.end()) - seeds.begin());
    bool ok = (uniq == seeds.size());
    std::printf("[%s] Random default seed per serve/HTTP request (64 consecutive draws): unique=%zu/%zu\n",
                ok ? "PASS/CHECK" : "FAIL", uniq, seeds.size());
    return ok;
}

static bool test_ncx_tmax_clamp_11238() {
    bool ok = true;
    // Engine::load() clamped Tmax 512 -> 256 at 128K on tight VRAM; callers holding stale 512 must clamp to 256.
    ok &= (ncx::clamp_prefill_tmax(512, 256) == 256);
    ok &= (ncx::clamp_prefill_tmax(1024, 256) == 256);
    ok &= (ncx::clamp_prefill_tmax(128, 256) == 128);
    ok &= (ncx::clamp_prefill_tmax(0, 256) == 256);
    ok &= (ncx::clamp_prefill_tmax(-1, 256) == 256);

    // Cold prompts (reused = 0) across all #11238 failure lengths when pp_on = false and Tmax was clamped 512 -> 256.
    const int lens[] = {19, 62, 256, 282, 371, 512, 720, 4096, 4099, 35022};
    for (int n : lens) {
        int o = 0;
        const int pre_tail = (n >= 20) ? (n - 2) : -1;
        while (o < n) {
            // Even if caller mistakenly passed stale ppc=512, hard_cap=engine_tmax=256 clamps every chunk.
            const int T = ncx::next_serve_prefill_chunk(o, n, pre_tail, 512, 256, false, 0, 256);
            ok &= (T >= 1 && T <= 256 && o + T <= n);
            o += T;
        }
        ok &= (o == n);
    }

    // Borrowed pool active (pp_on = true, pp_cap = 1024): allows chunks up to 1024 and avoids T <= 8 mid-prefill.
    {
        int o = 0;
        const int n = 4100;
        while (o < n) {
            const int T = ncx::next_serve_prefill_chunk(o, n, -1, 1024, 256, true, 1024, 256);
            ok &= (T >= 1 && T <= 1024 && o + T <= n);
            o += T;
        }
        ok &= (o == n);
    }

    std::printf("[%s] ncx clamped Tmax prefill chunking (#11238): %s\n",
                ok ? "PASS/CHECK" : "FAIL", ok ? "OK" : "FAIL");
    return ok;
}

static bool test_iq1s_codec_parity() {
    bool ok = true;
    ok &= ncx::is_gguf_iq_code(ncx::DC_IQ1_S);
    ok &= (ncx::iq_sb_bytes(ncx::DC_IQ1_S) == 50);
    ok &= (ncx::iq_sb_bytes(ncx::DC_R4_IQ1_32) == 144);
#if !defined(__CUDACC__) && !defined(__HIP__)
    std::mt19937 rng(0x191919u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    double max_err = 0.0;
    for (int trial = 0; trial < 32; ++trial) {
        uint8_t sb[50];
        for (int i = 0; i < 50; ++i) sb[i] = static_cast<uint8_t>(rng() & 0xFFu);
        // Valid finite FP16 super-scale (0x3400 = 0.25f)
        sb[0] = 0x00; sb[1] = 0x34;
        // Exercise all 8 scale levels & both delta signs across the 8 sub-blocks
        for (int ib = 0; ib < 8; ++ib) {
            uint16_t hw = static_cast<uint16_t>((rng() & 0x0FFFu) | ((ib & 7) << 12) | ((ib & 1) ? 0x8000u : 0u));
            sb[34 + ib * 2 + 0] = static_cast<uint8_t>(hw & 0xFFu);
            sb[34 + ib * 2 + 1] = static_cast<uint8_t>(hw >> 8);
        }
        float x[256];
        for (int i = 0; i < 256; ++i) x[i] = dist(rng);

        // Independent bit-exact reference per GGUF IQ1_S (type 19) spec
        const double d = 0.25;
        double ref = 0.0;
        for (int ib = 0; ib < 8; ++ib) {
            const uint16_t hw = static_cast<uint16_t>(sb[34 + ib * 2]) | (static_cast<uint16_t>(sb[35 + ib * 2]) << 8);
            const double dl = d * static_cast<double>(2 * ((hw >> 12) & 7u) + 1);
            const double delta = (hw & 0x8000u) ? -0.125 : 0.125;
            for (int l = 0; l < 4; ++l) {
                const uint32_t idx = static_cast<uint32_t>(sb[2 + ib * 4 + l]) | (((static_cast<uint32_t>(hw) >> (3 * l)) & 7u) << 8);
                const uint64_t gv = ncx::iqtab::iq1s_grid[idx];
                const auto* b = reinterpret_cast<const int8_t*>(&gv);
                for (int j = 0; j < 8; ++j)
                    ref += dl * (static_cast<double>(b[j]) + delta) * static_cast<double>(x[ib * 32 + l * 8 + j]);
            }
        }
        const float got = ncx::iq_dot_sb_host(ncx::DC_IQ1_S, sb, x);
        max_err = std::max(max_err, std::fabs(static_cast<double>(got) - ref));
    }
    ok &= (max_err < 1e-4);
    std::printf("[%s] IQ1_S (type 19) host dequant+dot parity: max_err=%.3g\n",
                ok ? "PASS/CHECK" : "FAIL", max_err);
#else
    std::printf("[%s] IQ1_S (type 19) codec metadata check: %s\n",
                ok ? "PASS/CHECK" : "FAIL", ok ? "OK" : "FAIL");
#endif
    return ok;
}

int main(int argc,char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    if(argc==4 && !std::strcmp(argv[1],"--split-live"))
        return test_split_live(argv[2],argv[3]) ? 0 : 1;
    if(argc==4 && !std::strcmp(argv[1],"--split-refill"))
        return test_split_refill(argv[2],argv[3]) ? 0 : 1;
    bool ok = true;
    ok &= test_live_cache();
    ok &= test_cvec_project();
    ok &= test_auto_cpu_threads();
    ok &= test_f32_to_bf16_cpu();
    ok &= test_mxfp4_cpu_gpu_parity();
    ok &= test_grouped_gpu_vs_cpu_mxfp4();
    ok &= test_gdp_recurrence_parity();
    ok &= test_gdp_warp_fast_paths();
    ok &= test_gdp_wy_prefill_parity();
    ok &= test_dsa_radix_topk_and_mqa();
    ok &= test_dsa_ordered();
    ok &= test_fp8_block32_linear();
    ok &= test_q8_block32_linear();
    ok &= test_split_q6();
    ok &= test_split_policy();
    ok &= test_prefill_bf16_f16_linear();
    ok &= test_grouped_cpu_mxfp4();
    ok &= test_sk_gpu_vs_cpu_parity();
    ok &= test_parallel_moe_router();
    ok &= test_kquant_cuda_and_cpu_parity();
    ok &= test_fused_q8_epilogues();
    ok &= test_mqa16_and_256k_dsa_topk();
    ok &= test_mqa_tiled_tc_parity();
    ok &= test_q8_1_subnormal_zero();
    ok &= test_mxfp4_w1_grouped_non_mult16();
    ok &= test_router_topk_nonfinite_logits();
    ok &= test_prefix_kv_invalidation();
    ok &= test_elastic_vmm();
    ok &= test_eprof_peer_interleave_placement();
    ok &= test_gpu_sampling();
    ok &= test_gumbel_top_draw_clamp();
    ok &= test_mxfp4_tc_grouped_parity();
    ok &= test_mmproj_gguf();
    ok &= test_dsa_indexer_tc_parity();
    ok &= test_dense_bf16_prefill_cache();
    ok &= test_dsa_kv_quant_parity();
    ok &= test_mtp_spec_sampling_single_step();
    ok &= test_mtp_spec_sampling_chain();
    ok &= test_tekken_consecutive_turns();
    ok &= test_tekken_available_tools_placement();
    ok &= test_http_json_escape_utf8();
    ok &= test_peer_link_decision();
    ok &= test_max_verify_drafts();
    ok &= test_rollback_copy();
    ok &= test_prefix_split_pos();
    ok &= test_http_image_route_11017();
    ok &= test_gdp_halo_plan_11047();
    ok &= test_decode_serve_path();
    ok &= test_peer_direct_signal_mxfp4();
    ok &= test_serve_hold_bounds();
    ok &= test_random_default_seed();
    ok &= test_ncx_tmax_clamp_11238();
    ok &= test_iq1s_codec_parity();
    ok &= test_gdp_recurrence_block_11642();
    std::printf("ALL UNIT TESTS: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
}
