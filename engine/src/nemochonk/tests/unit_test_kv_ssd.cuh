// tests: unit_test_kv_ssd.cuh - part 07 of the unit_test split. k_gdp_recurrence_block (#11642) 8-tok Gram parity and the E12 cold-KV SSD spill planner/gather parity test

#pragma once

static bool test_gdp_recurrence_block_11642() {
    // Issue #11642: verify cleanroom 8-token blocked Gram-coupled k_gdp_recurrence_block
    // against exact sequential CPU reference across T=8, 13, 64 and all (hh_outer, prebaked) modes.
    std::mt19937 rng(11642u);
    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::uniform_real_distribution<float> ud(-1.5f, 0.5f);
    const int H = 4, DK = 128, DV = 64, NHH = 3;
    const int Ts[3] = {8, 13, 64};
    bool ok = true;
    double worst_o_err = 0.0, worst_s_err = 0.0;
    for (int ti = 0; ti < 3; ++ti) {
        const int T = Ts[ti];
        for (int mode = 0; mode < 4; ++mode) {
            const bool hh_outer = (mode & 1) != 0;
            const bool prebaked = (mode & 2) != 0;
            std::vector<uint16_t> hq((size_t)T * H * DK), hk((size_t)T * H * NHH * DK), hv((size_t)T * H * NHH * DV);
            std::vector<uint16_t> hdec((size_t)T * H), hbet((size_t)T * H * NHH);
            std::vector<float> hA((size_t)H), hdt((size_t)H), hS0((size_t)H * DV * DK);
            for (auto& x : hq)   x = f32_to_bf16(nd(rng));
            for (auto& x : hk)   x = f32_to_bf16(nd(rng));
            for (auto& x : hv)   x = f32_to_bf16(nd(rng));
            for (auto& x : hdec) x = f32_to_bf16(ud(rng));
            for (auto& x : hbet) x = f32_to_bf16(ud(rng));
            for (int h = 0; h < H; ++h) {
                hA[h] = prebaked ? -std::exp(ud(rng) * 0.5f) : (ud(rng) * 0.5f);
                hdt[h] = ud(rng) * 0.25f;
            }
            for (auto& x : hS0) x = nd(rng) * 0.2f;
            // Exact sequential CPU reference
            std::vector<float> ref_S = hS0;
            std::vector<float> ref_O((size_t)T * H * DV, 0.0f);
            for (int t = 0; t < T; ++t) {
                for (int h = 0; h < H; ++h) {
                    const float neg_ea = prebaked ? hA[h] : -std::exp(hA[h]);
                    const float x_d = bf16_to_f32(hdec[(size_t)t * H + h]) + hdt[h];
                    const float sp = (x_d > 20.0f) ? x_d : std::log1p(std::exp(x_d));
                    const float d_log = std::max(neg_ea * sp, -1e30f);
                    const float decay = std::exp(d_log);
                    float* Sh = ref_S.data() + (size_t)h * DV * DK;
                    for (int i = 0; i < DV * DK; ++i) Sh[i] *= decay;
                    for (int p = 0; p < NHH; ++p) {
                        const float b_in = bf16_to_f32(hbet[(size_t)t * H * NHH + (hh_outer ? (p * H + h) : (h * NHH + p))]);
                        const float beta = 1.0f / (1.0f + std::exp(-b_in));
                        const uint16_t* kptr = hk.data() + ((size_t)t * H * NHH + (hh_outer ? (p * H + h) : (h * NHH + p))) * DK;
                        const uint16_t* vptr = hv.data() + ((size_t)t * H * NHH + (hh_outer ? (p * H + h) : (h * NHH + p))) * DV;
                        double kn2 = 0.0;
                        float k_norm[DK];
                        for (int j = 0; j < DK; ++j) {
                            const float kf = bf16_to_f32(kptr[j]);
                            k_norm[j] = kf;
                            kn2 += (double)kf * (double)kf;
                        }
                        const float kinv = 1.0f / std::sqrt((float)kn2 + 1e-6f);
                        for (int j = 0; j < DK; ++j) k_norm[j] *= kinv;
                        for (int v = 0; v < DV; ++v) {
                            double sk = 0.0;
                            for (int j = 0; j < DK; ++j) sk += (double)Sh[v * DK + j] * (double)k_norm[j];
                            const float diff = bf16_to_f32(vptr[v]) - (float)sk;
                            const float upd = beta * diff;
                            for (int j = 0; j < DK; ++j) Sh[v * DK + j] += upd * k_norm[j];
                        }
                    }
                    const uint16_t* qptr = hq.data() + ((size_t)t * H + h) * DK;
                    double qn2 = 0.0;
                    float q_norm[DK];
                    for (int j = 0; j < DK; ++j) {
                        const float qf = bf16_to_f32(qptr[j]);
                        q_norm[j] = qf;
                        qn2 += (double)qf * (double)qf;
                    }
                    const float qinv = (1.0f / std::sqrt((float)qn2 + 1e-6f)) * (1.0f / std::sqrt((float)DK));
                    for (int j = 0; j < DK; ++j) q_norm[j] *= qinv;
                    for (int v = 0; v < DV; ++v) {
                        double acc = 0.0;
                        for (int j = 0; j < DK; ++j) acc += (double)Sh[v * DK + j] * (double)q_norm[j];
                        ref_O[((size_t)t * H + h) * DV + v] = bf16_to_f32(f32_to_bf16((float)acc));
                    }
                }
            }
            // GPU blocked recurrence (k_gdp_recurrence_block dispatched by nc_gdp_recurrence for T >= 8)
            __nv_bfloat16 *dq, *dk, *dv, *ddec, *dbet, *dout;
            float *dA, *ddt, *dS;
            cudaMalloc(&dq, hq.size() * 2);
            cudaMalloc(&dk, hk.size() * 2);
            cudaMalloc(&dv, hv.size() * 2);
            cudaMalloc(&ddec, hdec.size() * 2);
            cudaMalloc(&dbet, hbet.size() * 2);
            cudaMalloc(&dA, hA.size() * 4);
            cudaMalloc(&ddt, hdt.size() * 4);
            cudaMalloc(&dS, hS0.size() * 4);
            cudaMalloc(&dout, ref_O.size() * 2);
            cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dv, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(ddec, hdec.data(), hdec.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dbet, hbet.data(), hbet.size() * 2, cudaMemcpyHostToDevice);
            cudaMemcpy(dA, hA.data(), hA.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(ddt, hdt.data(), hdt.size() * 4, cudaMemcpyHostToDevice);
            cudaMemcpy(dS, hS0.data(), hS0.size() * 4, cudaMemcpyHostToDevice);
            nc_gdp_recurrence(dq, dk, dv, ddec, dbet, dA, ddt, dS, dout,
                              T, H, DK, DV, NHH, -1e30f, 0, nullptr, prebaked, hh_outer);
            cudaDeviceSynchronize();
            std::vector<uint16_t> got_Ob(ref_O.size());
            std::vector<float> got_S(hS0.size());
            cudaMemcpy(got_Ob.data(), dout, got_Ob.size() * 2, cudaMemcpyDeviceToHost);
            cudaMemcpy(got_S.data(), dS, got_S.size() * 4, cudaMemcpyDeviceToHost);
            cudaFree(dq); cudaFree(dk); cudaFree(dv); cudaFree(ddec); cudaFree(dbet);
            cudaFree(dA); cudaFree(ddt); cudaFree(dS); cudaFree(dout);
            for (size_t i = 0; i < ref_O.size(); ++i)
                worst_o_err = std::max(worst_o_err, std::fabs((double)bf16_to_f32(got_Ob[i]) - (double)ref_O[i]));
            for (size_t i = 0; i < ref_S.size(); ++i)
                worst_s_err = std::max(worst_s_err, std::fabs((double)got_S[i] - (double)ref_S[i]));
        }
    }
    ok &= (worst_o_err < 2e-2 && worst_s_err < 2e-3);
    std::printf("[%s] k_gdp_recurrence_block (#11642) 8-tok Gram parity (T=8,13,64 x 4 modes): max_o=%.3e max_s=%.3e\n",
                ok ? "PASS/CHECK" : "FAIL", worst_o_err, worst_s_err);
    return ok;
}

// The E12 test below drives ncx::kv_stream_plan / ncx::KvStreamLayer / ncx::KvSsdStage:
// unit_test_core.cuh carries the #include "ncx/ncx_kv_stream.hpp".

// E12: DSA-indexed cold-KV SSD spill planner + auto-cleaned spill file + coalesced selective top-K gather parity.
static bool test_kv_ssd_spill_e12() {
    bool ok = true;
    // 1) Planner: 8 GB VRAM + 16 GB RAM PC (~4.5 GiB host pin cap) at 512K BF16 (5.0 GiB KV) -> auto-engages E12 SSD spill!
    {
        const ncx::KvStreamDecision d = ncx::kv_stream_plan(
            /*budget_gib=*/7.8, /*max_ctx=*/524288, /*kv_row_bytes=*/512, /*n_dsa_layers=*/8,
            /*integrated=*/false, /*host_pin_cap=*/(uint64_t)(4.5 * 1073741824.0),
            /*cli_kv_resident=*/-1, /*cli_kv_grow=*/-1);
        ok &= d.enabled && d.ssd_spill && d.resident_cells == 8192 && d.ram_cells > 0 && d.ram_cells < 524288 &&
              d.ssd_max_bytes > 0 && d.ram_host_bytes <= (uint64_t)(4.5 * 1073741824.0);
    }
    // 2) Planner: ample RAM (64 GiB pin cap) at 512K BF16 -> RAM streaming only (ssd_spill=false)
    {
        const ncx::KvStreamDecision d = ncx::kv_stream_plan(
            /*budget_gib=*/7.8, /*max_ctx=*/524288, /*kv_row_bytes=*/512, /*n_dsa_layers=*/8,
            /*integrated=*/false, /*host_pin_cap=*/(uint64_t)(64.0 * 1073741824.0),
            /*cli_kv_resident=*/-1, /*cli_kv_grow=*/-1);
        ok &= d.enabled && !d.ssd_spill && d.ram_cells == 524288 && d.ssd_max_bytes == 0;
    }
    // 3) Planner: explicit --kv-resident 4096 with tight 16 MiB host pin cap @ 16K ctx -> E12 SSD spill
    {
        const ncx::KvStreamDecision d = ncx::kv_stream_plan(
            /*budget_gib=*/16.0, /*max_ctx=*/16384, /*kv_row_bytes=*/512, /*n_dsa_layers=*/8,
            /*integrated=*/false, /*host_pin_cap=*/(uint64_t)(16u << 20),
            /*cli_kv_resident=*/4096, /*cli_kv_grow=*/-1);
        ok &= d.enabled && d.ssd_spill && d.resident_cells == 4096 && d.ram_cells < 16384;
    }
    // 4) Live KvStreamLayer + KvSsdStage + KvSsdSpillFile round-trip: mixed RAM [0..1024) + SSD [1024..8192)
    //    Verifies 0-byte diff AND coalesced selective reads (pread_calls << row count).
    const int ctx = 8192, res = 4096, ram = 1024;
    const size_t kv_rb = 272;  // Q8_0 row bytes
    ncx::KvStreamLayer lay;
    ncx::KvSsdStage stg;
    size_t vram_b = 0, host_b = 0;
    ok &= lay.init(ctx, res, kv_rb, &vram_b, &host_b, ram);
    ok &= stg.init(2048, kv_rb, &vram_b, &host_b);
    if (ok) {
        std::vector<uint8_t> ref_k((size_t)ctx * kv_rb), ref_v((size_t)ctx * kv_rb);
        for (int r = 0; r < ctx; ++r) {
            for (size_t b = 0; b < kv_rb; ++b) {
                ref_k[(size_t)r * kv_rb + b] = (uint8_t)((r * 131u + b * 17u + 3u) & 0xFFu);
                ref_v[(size_t)r * kv_rb + b] = (uint8_t)((r * 197u + b * 29u + 7u) & 0xFFu);
            }
        }
        // Upload to device and spill through copy_dev_to_host (straddling ram_cells=1024!)
        void *dk = nullptr, *dv = nullptr;
        cudaMalloc(&dk, ref_k.size());
        cudaMalloc(&dv, ref_v.size());
        cudaMemcpy(dk, ref_k.data(), ref_k.size(), cudaMemcpyHostToDevice);
        cudaMemcpy(dv, ref_v.data(), ref_v.size(), cudaMemcpyHostToDevice);
        lay.copy_dev_to_host(0, ctx, dk, dv, nullptr, nullptr, &stg);
        cudaDeviceSynchronize();
        cudaFree(dk);
        cudaFree(dv);
        ok &= (lay.ssd_write_rows_cnt == (uint64_t)(ctx - ram));

        // Build 128 selective top-K misses: 32 RAM tokens + 3 contiguous SSD spans (32+32+32 = 96 SSD rows) in shuffled order
        std::vector<int32_t> miss;
        for (int i = 0; i < 32; ++i) miss.push_back(i * 17);              // RAM [0..527]
        for (int i = 0; i < 32; ++i) miss.push_back(2000 + i);            // SSD span 1
        for (int i = 0; i < 32; ++i) miss.push_back(5120 + i);            // SSD span 2
        for (int i = 0; i < 32; ++i) miss.push_back(7900 + i);            // SSD span 3
        std::mt19937 rng(121212);
        std::shuffle(miss.begin(), miss.end(), rng);

        ok &= lay.gather_misses_into_stage(miss.data(), (int)miss.size(), stg);
        int bad_bytes = 0;
        for (size_t i = 0; i < miss.size(); ++i) {
            const int tok = miss[i];
            if (std::memcmp(stg.h_k + i * kv_rb, ref_k.data() + (size_t)tok * kv_rb, kv_rb) != 0) ++bad_bytes;
            if (std::memcmp(stg.h_v + i * kv_rb, ref_v.data() + (size_t)tok * kv_rb, kv_rb) != 0) ++bad_bytes;
        }
        // 3 contiguous spans -> 6 pread calls (2 per span: K + V) instead of 192!
        ok &= (bad_bytes == 0 && lay.ssd_read_rows_cnt == 96 && lay.ssd_read_calls_cnt == 6);
        std::printf("[%s] E12 DSA cold-KV SSD spill (ram=%d ssd=%d): bad=%d writes=%llu reads=%llu pread_runs=%llu (16x coalesced)\n",
                    ok ? "PASS/CHECK" : "FAIL", ram, ctx - ram, bad_bytes,
                    (unsigned long long)lay.ssd_write_rows_cnt,
                    (unsigned long long)lay.ssd_read_rows_cnt,
                    (unsigned long long)lay.ssd_read_calls_cnt);
    }
    stg.release();
    lay.release();
    return ok;
}
