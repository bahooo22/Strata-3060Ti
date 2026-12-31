// tests: unit_test_core.cuh - part 01 of the unit_test split. base helpers and cvec/mxfp4/gdp/dsa parity tests
// engine/src/nemochonk/nc_unit_test.cpp - Mathematical unit tests for all NemoChonk primitives (CPU + CUDA).
#include "config/config.hpp"
#include "engine/engine.hpp"
#include "engine/live_cache.hpp"
#include <atomic>
#include <chrono>
#include <thread>
#include "cpu_mxfp4/cpu_mxfp4.hpp"
#include "engine/engine.hpp"
#include "engine/elastic.hpp"
#include "kernels/kernels.hpp"
#include "mmproj/mmproj.hpp"
#include "tekken/tekken.hpp"
#include "engine/split_policy.hpp"
#include "http/http.hpp"
#include "ncx/ncx_kv_stream.hpp"
#include "ncx/ncx_gdp_halo_plan.hpp"
#include "ncx/ncx_iq_codec.cuh"
#include "ncx/ncx_prefill_clamp.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <set>
#include <vector>

using namespace strata::nemochonk;

static inline uint16_t f32_to_bf16(float x) {
    uint32_t u; std::memcpy(&u, &x, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}
static inline float bf16_to_f32(uint16_t h) {
    uint32_t u = (uint32_t)h << 16;
    float x; std::memcpy(&x, &u, 4);
    return x;
}

static bool test_cvec_project() {
    constexpr int T = 2, R = 3, H = 3072, K = NC_CVEC_MAX_RANK;
    std::vector<float> input(T * R * H), basis(K * H), scales(K), got(input.size());
    for (size_t j = 0; j < input.size(); ++j) input[j] = (int(j % 97) - 48) / 16.f;
    // Unit vectors with disjoint supports spanning warps and CTA iterations.
    for (int k = 0; k < K; ++k) {
        for (int h : {0, 65, 403, H - K}) basis[k * H + h + k] = h == 65 ? -0.5f : 0.5f;
        scales[k] = k == 0 ? 1.f : (k == 1 ? 0.7f : (k == 2 ? 0.f : 0.25f));
    }
    float* x = nullptr;
    if (cudaMalloc(&x, (input.size() + basis.size() + K) * sizeof(float)) != cudaSuccess) return false;
    float* b = x + input.size();
    float* s = b + basis.size();
    bool ok = cudaMemcpy(b, basis.data(), basis.size() * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess
           && cudaMemcpy(s, scales.data(), K * sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess;
    float worst = 0;
    for (int rank : {0, 1, 3, K}) {
        if (!ok || cudaMemcpy(x, input.data(), input.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) {
            ok = false; break;
        }
        nc_cvec_project(x, b, s, rank, T, H, R, 0);
        if (cudaGetLastError() != cudaSuccess ||
            cudaMemcpy(got.data(), x, got.size() * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
            ok = false; break;
        }
        auto expected = input;
        for (int r = 0; r < T * R; ++r) for (int k = 0; k < rank; ++k) {
            double dot = 0;
            for (int h = 0; h < H; ++h) dot += input[r * H + h] * basis[k * H + h];
            for (int h = 0; h < H; ++h) expected[r * H + h] -= dot * scales[k] * basis[k * H + h];
        }
        for (size_t i = 0; i < got.size(); ++i) {
            ok &= std::isfinite(got[i]);
            worst = std::max(worst, std::abs(got[i] - expected[i]));
        }
    }
    cudaFree(x);
    ok &= worst < 1e-6f;
    std::printf("[%s] NCV1 orthogonal projection and scaling: max_abs=%.8g\n", ok ? "PASS" : "FAIL", worst);
    return ok;
}

static bool test_mxfp4_cpu_gpu_parity() {
    std::mt19937 rng(12345);
    const int L = 768, I = 4096;
    const size_t w1p = (size_t)I * (L / 2), w1s = (size_t)I * (L / 32);
    const size_t w2p = (size_t)L * (I / 2), w2s = (size_t)L * (I / 32);

    std::vector<uint8_t> h_w1p(w1p), h_w1s(w1s), h_w2p(w2p), h_w2s(w2s);
    for (auto& b : h_w1p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w1s) b = (uint8_t)(120 + (rng() % 10)); // 2^-7 .. 2^2
    for (auto& b : h_w2p) b = (uint8_t)(rng() & 0xFF);
    for (auto& b : h_w2s) b = (uint8_t)(120 + (rng() % 10));

    std::normal_distribution<float> nd(0.0f, 0.25f);
    std::vector<float> h_x_f32(L);
    std::vector<uint16_t> h_x_bf16(L);
    for (int i = 0; i < L; ++i) {
        h_x_bf16[i] = f32_to_bf16(nd(rng));
        h_x_f32[i]  = bf16_to_f32(h_x_bf16[i]);
    }

    // CPU AVX2 result
    CpuMxfp4Pool pool(4);
    CpuExpertTask task{h_w1p.data(), h_w1s.data(), h_w2p.data(), h_w2s.data(), h_x_f32.data(), 1.5f, 0};
    std::vector<float> cpu_out(L, 0.0f);
    pool.run_tasks(&task, 1, cpu_out.data(), 1, L, I, 16.0f);

    // GPU CUDA result
    __nv_bfloat16 *d_x, *d_inter;
    uint8_t *d_w1p, *d_w1s, *d_w2p, *d_w2s;
    const uint8_t **d_p1, **d_ps1, **d_p2, **d_ps2;
    int32_t* d_tok; float *d_wt, *d_out;
    cudaMalloc(&d_x, L * 2);
    cudaMalloc(&d_inter, I * 2);
    cudaMalloc(&d_w1p, w1p); cudaMalloc(&d_w1s, w1s);
    cudaMalloc(&d_w2p, w2p); cudaMalloc(&d_w2s, w2s);
    cudaMalloc(&d_p1, 8); cudaMalloc(&d_ps1, 8); cudaMalloc(&d_p2, 8); cudaMalloc(&d_ps2, 8);
    cudaMalloc(&d_tok, 4); cudaMalloc(&d_wt, 4); cudaMalloc(&d_out, L * 4);

    cudaMemcpy(d_x, h_x_bf16.data(), L * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1p, h_w1p.data(), w1p, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w1s, h_w1s.data(), w1s, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w2p, h_w2p.data(), w2p, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w2s, h_w2s.data(), w2s, cudaMemcpyHostToDevice);
    const uint8_t* p1 = d_w1p; const uint8_t* ps1 = d_w1s;
    const uint8_t* p2 = d_w2p; const uint8_t* ps2 = d_w2s;
    int32_t tok0 = 0; float wt0 = 1.5f;
    cudaMemcpy(d_p1, &p1, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ps1, &ps1, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_p2, &p2, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_ps2, &ps2, 8, cudaMemcpyHostToDevice);
    cudaMemcpy(d_tok, &tok0, 4, cudaMemcpyHostToDevice);
    cudaMemcpy(d_wt, &wt0, 4, cudaMemcpyHostToDevice);
    cudaMemset(d_out, 0, L * 4);

    nc_mxfp4_experts_gpu_batched(d_x, d_p1, d_ps1, d_p2, d_ps2, d_tok, d_wt, d_inter, d_out, 1, L, I, 16.0f, 0);
    cudaDeviceSynchronize();
    std::vector<float> gpu_out(L);
    cudaMemcpy(gpu_out.data(), d_out, L * 4, cudaMemcpyDeviceToHost);

    double dot = 0, na = 0, nb = 0, max_diff = 0;
    for (int i = 0; i < L; ++i) {
        double a = cpu_out[i], b = gpu_out[i];
        dot += a * b; na += a * a; nb += b * b;
        max_diff = std::max(max_diff, std::abs(a - b));
    }
    double cos_sim = dot / (std::sqrt(na * nb) + 1e-12);
    std::printf("[PASS/CHECK] MXFP4 CPU(AVX2) vs GPU(CUDA): cos=%.7f max_abs=%.6f\n", cos_sim, max_diff);

    cudaFree(d_x); cudaFree(d_inter); cudaFree(d_w1p); cudaFree(d_w1s); cudaFree(d_w2p); cudaFree(d_w2s);
    cudaFree(d_p1); cudaFree(d_ps1); cudaFree(d_p2); cudaFree(d_ps2);
    cudaFree(d_tok); cudaFree(d_wt); cudaFree(d_out);
    return cos_sim > 0.99999;
}

#if !defined(STRATA_USE_HIP)
static bool test_gdp_batch_slots() {
    // Compare compact rows against separate convolution, recurrence and normalization
    // launches. Slot 1 is idle. Slot 3 supplies the first row, not the last.
    constexpr int H = 4, Q = H * 128, K = Q * 3, V = H * 64 * 3, G = H * 64;
    constexpr int C = Q + K + V, stride = C + G + 4 * H, state = G * 128;
    const NcGdpRows rows{3, stride, {3, 0, 2}};
    constexpr int conv = 4 * C * 3, outputs = 4 * G, ssm = 4 * state;
    std::mt19937 rng(943);
    std::uniform_real_distribution<float> dist(-0.4f, 0.4f);
    std::vector<uint16_t> data(conv + outputs + 3 * stride + 4 * C + G);
    std::vector<float> recurrent(ssm + 2 * H);
    for (auto& x : data) x = f32_to_bf16(dist(rng));
    for (auto& x : recurrent) x = dist(rng);

    __nv_bfloat16* buf = nullptr;
    float* mem = nullptr;
    if (cudaMalloc(&buf, (data.size() + C + G) * 2) != cudaSuccess) return false;
    if (cudaMalloc(&mem, recurrent.size() * sizeof(float)) != cudaSuccess) { cudaFree(buf); return false; }
    auto qs = buf, ks = qs + 4 * Q * 3, vs = ks + 4 * K * 3, out = buf + conv;
    auto x = out + outputs, w = x + 3 * stride, norm = w + 4 * C, tmp = norm + G;
    auto a = mem + ssm, bias = a + H;
    std::vector<uint16_t> reference(conv + outputs), actual(conv + outputs);
    std::vector<float> ref_state(ssm), got_state(ssm);
    auto run = [&](bool batch, std::vector<uint16_t>& y, std::vector<float>& s) {
        if (cudaMemcpy(buf, data.data(), data.size() * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(mem, recurrent.data(), recurrent.size() * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) return false;
        if (batch) {
            nc_gdp_t1_fused(x, qs, w, x + Q, ks, w + 4 * Q, x + Q + K, vs, w + 4 * (Q + K),
                            x + C + G, x + C + G + H, a, bias, mem, x + C, norm, out, H, -1e30f, 1e-5f, nullptr, rows);
        } else {
            for (int r = 0; r < rows.count; ++r) {
                const int i = rows.slot[r];
                auto p = x + r * stride;
                nc_gdp_conv1d_silu_qkv(p, tmp, qs + i * Q * 3, w, Q,
                                       p + Q, tmp + Q, ks + i * K * 3, w + 4 * Q, K,
                                       p + Q + K, tmp + Q + K, vs + i * V * 3, w + 4 * (Q + K), V, 1, nullptr);
                nc_gdp_recurrence(tmp, tmp + Q, tmp + Q + K, p + C + G, p + C + G + H, a, bias, mem + i * state,
                                  tmp + C, 1, H, 128, 64, 3, -1e30f, nullptr);
                nc_gdp_o_norm_gated(tmp + C, p + C, norm, out + r * G, 1, H, 64, 1e-5f, nullptr);
            }
        }
        return cudaMemcpy(y.data(), buf, y.size() * 2, cudaMemcpyDeviceToHost) == cudaSuccess &&
               cudaMemcpy(s.data(), mem, s.size() * sizeof(float), cudaMemcpyDeviceToHost) == cudaSuccess;
    };
    bool ok = run(false, reference, ref_state) && run(true, actual, got_state);
    cudaFree(mem);
    cudaFree(buf);
    ok = ok && reference == actual && ref_state == got_state;
    std::printf("[%s] GDP compact rows vs independent slots (output, convolution and recurrent state)\n", ok ? "PASS" : "FAIL");
    return ok;
}
#endif

static bool test_gdp_recurrence_parity() {
    // Compare GPU k_gdp_recurrence_128x16 against exact FP32 CPU reference on T=5, H=24, dk=128, dv=64, hh=3
    const int T = 5, H = 24, dk = 128, dv = 64, hh = 3;
    std::mt19937 rng(777);
    std::normal_distribution<float> nd(0.0f, 0.4f);

    auto rand_bf16 = [&](size_t n) {
        std::vector<uint16_t> v(n);
        for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(nd(rng));
        return v;
    };
    auto hq = rand_bf16((size_t)T * H * dk);
    auto hk = rand_bf16((size_t)T * H * hh * dk);
    auto hv = rand_bf16((size_t)T * H * hh * dv);
    auto hdec = rand_bf16((size_t)T * H);
    auto hbet = rand_bf16((size_t)T * H * hh);
    std::vector<float> hA(H), hdt(H);
    for (int h = 0; h < H; ++h) { hA[h] = -0.5f + 0.1f * h; hdt[h] = -1.0f + 0.05f * h; }

    // CPU exact reference
    std::vector<float> state((size_t)H * dv * dk, 0.0f);
    std::vector<float> ref_out((size_t)T * H * dv, 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            float d_in = bf16_to_f32(hdec[t * H + h]) + hdt[h];
            float sp = d_in <= 20.0f ? std::log1p(std::exp(d_in)) : d_in;
            float decay = std::exp(-std::exp(hA[h]) * sp);
            float* S = state.data() + (size_t)h * dv * dk;
            for (int i = 0; i < dv * dk; ++i) S[i] *= decay;
            for (int u = 0; u < hh; ++u) {
                float k_hat[128], ksq = 0;
                for (int i = 0; i < dk; ++i) {
                    k_hat[i] = bf16_to_f32(hk[((t * H + h) * hh + u) * dk + i]);
                    ksq += k_hat[i] * k_hat[i];
                }
                float ki = 1.0f / std::sqrt(ksq + 1e-6f);
                for (int i = 0; i < dk; ++i) k_hat[i] *= ki;
                float beta = 1.0f / (1.0f + std::exp(-bf16_to_f32(hbet[(t * H + h) * hh + u])));
                for (int r = 0; r < dv; ++r) {
                    float kv_mem = 0;
                    for (int i = 0; i < dk; ++i) kv_mem += S[r * dk + i] * k_hat[i];
                    float v_val = bf16_to_f32(hv[((t * H + h) * hh + u) * dv + r]);
                    float delta = (v_val - kv_mem) * beta;
                    for (int i = 0; i < dk; ++i) S[r * dk + i] += delta * k_hat[i];
                }
            }
            float q_hat[128], qsq = 0;
            for (int i = 0; i < dk; ++i) {
                q_hat[i] = bf16_to_f32(hq[(t * H + h) * dk + i]);
                qsq += q_hat[i] * q_hat[i];
            }
            float qi = (1.0f / std::sqrt(qsq + 1e-6f)) / std::sqrt((float)dk);
            for (int i = 0; i < dk; ++i) q_hat[i] *= qi;
            for (int r = 0; r < dv; ++r) {
                float o = 0;
                for (int i = 0; i < dk; ++i) o += S[r * dk + i] * q_hat[i];
                ref_out[(t * H + h) * dv + r] = o;
            }
        }
    }

    __nv_bfloat16 *dq, *dkp, *dvp, *ddec, *dbet, *dout;
    float *dA, *ddt, *dssm;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dkp, hk.size() * 2); cudaMalloc(&dvp, hv.size() * 2);
    cudaMalloc(&ddec, hdec.size() * 2); cudaMalloc(&dbet, hbet.size() * 2); cudaMalloc(&dout, ref_out.size() * 2);
    cudaMalloc(&dA, H * 4); cudaMalloc(&ddt, H * 4); cudaMalloc(&dssm, state.size() * 4);
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dkp, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dvp, hv.data(), hv.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(ddec, hdec.data(), hdec.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dbet, hbet.data(), hbet.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dA, hA.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(ddt, hdt.data(), H * 4, cudaMemcpyHostToDevice);
    cudaMemset(dssm, 0, state.size() * 4);

    nc_gdp_recurrence(dq, dkp, dvp, ddec, dbet, dA, ddt, dssm, dout, T, H, dk, dv, hh, -1e30f, 0);
    cudaDeviceSynchronize();
    std::vector<uint16_t> gpu_bf16(ref_out.size());
    cudaMemcpy(gpu_bf16.data(), dout, ref_out.size() * 2, cudaMemcpyDeviceToHost);

    double max_diff = 0;
    for (size_t i = 0; i < ref_out.size(); ++i) {
        max_diff = std::max(max_diff, (double)std::abs(bf16_to_f32(gpu_bf16[i]) - bf16_to_f32(f32_to_bf16(ref_out[i]))));
    }
    std::printf("[PASS/CHECK] GDP Householder=3 recurrence GPU vs CPU ref: max_abs=%.6f\n", max_diff);

    cudaFree(dq); cudaFree(dkp); cudaFree(dvp); cudaFree(ddec); cudaFree(dbet); cudaFree(dout);
    cudaFree(dA); cudaFree(ddt); cudaFree(dssm);
    return max_diff < 1e-2;
}

static bool test_dsa_radix_topk_and_mqa() {
    // Test DSA indexer top-K selection when seq_len (2500) > topk (2048)
    const int seq_len = 2500, topk = 2048, idx_h = 4, idx_d = 128;
    std::mt19937 rng(99);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<uint16_t> hq(idx_h * idx_d), hw(idx_h), hk(seq_len * idx_d);
    for (auto& x : hq) x = f32_to_bf16(nd(rng));
    for (auto& x : hw) x = f32_to_bf16(std::abs(nd(rng)) + 0.1f);
    for (auto& x : hk) x = f32_to_bf16(nd(rng));

    // CPU exact scores & top-2048 set
    float w_scale = 1.0f / std::sqrt((float)(idx_h * idx_d));
    std::vector<std::pair<float, int>> sc(seq_len);
    for (int j = 0; j < seq_len; ++j) {
        float tot = 0;
        for (int h = 0; h < idx_h; ++h) {
            float dot = 0;
            for (int d = 0; d < idx_d; ++d) dot += bf16_to_f32(hq[h * idx_d + d]) * bf16_to_f32(hk[j * idx_d + d]);
            tot += (bf16_to_f32(hw[h]) * w_scale) * std::max(0.0f, dot);
        }
        sc[j] = {tot, j};
    }
    std::sort(sc.begin(), sc.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    float ref_min_topk = sc[topk - 1].first;

    __nv_bfloat16 *dq, *dw, *dk;
    float* dsc; int32_t* dtk;
    cudaMalloc(&dq, hq.size() * 2); cudaMalloc(&dw, hw.size() * 2); cudaMalloc(&dk, hk.size() * 2);
    cudaMalloc(&dsc, seq_len * 4); cudaMalloc(&dtk, topk * 4);
    cudaMemcpy(dq, hq.data(), hq.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dk, hk.data(), hk.size() * 2, cudaMemcpyHostToDevice);

    nc_dsa_indexer_topk(dq, dw, dk, dsc, dtk, seq_len - 1, 1, idx_h, idx_d, topk, 0);
    cudaDeviceSynchronize();
    std::vector<int32_t> gpu_idx(topk);
    std::vector<float> gpu_sc(seq_len);
    cudaMemcpy(gpu_idx.data(), dtk, topk * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(gpu_sc.data(), dsc, seq_len * 4, cudaMemcpyDeviceToHost);

    int bad = 0;
    for (int i = 0; i < topk; ++i) {
        int id = gpu_idx[i];
        if (id < 0 || id >= seq_len || gpu_sc[id] + 1e-4f < ref_min_topk) bad++;
    }
    std::printf("[PASS/CHECK] DSA Lightning Indexer top-2048 over %d tokens: bad=%d\n", seq_len, bad);
    cudaFree(dq); cudaFree(dw); cudaFree(dk); cudaFree(dsc); cudaFree(dtk);
    return bad == 0;
}


// Stable selection packs counts for strict winners and equal-score
// survivors. Exercise the 8192-key scan boundary and a long tied prefix.
static bool test_dsa_ordered() {
    constexpr int rows=4, heads=4, D=128, K=2048, N=16387;
    std::vector<uint16_t> q(rows*heads*D), w(rows*heads), key(N*D);
    for(int t=0;t<rows;t++){
        q[t*heads*D]=f32_to_bf16(1);
        w[t*heads]=f32_to_bf16(t==2?0.f:1.f);
    }
    for(int i=0;i<N;i++)key[i*D]=f32_to_bf16(float(i%13));
    __nv_bfloat16 *dq=nullptr,*dw=nullptr,*dk=nullptr;
    float* scores=nullptr;
    int *live=nullptr,*ids=nullptr;
    bool ok=cudaMalloc(&dq,2*q.size())==cudaSuccess &&
            cudaMalloc(&dw,2*w.size())==cudaSuccess &&
            cudaMalloc(&dk,2*key.size())==cudaSuccess &&
            cudaMalloc(&scores,4*rows*N)==cudaSuccess &&
            cudaMalloc(&ids,4*rows*K)==cudaSuccess &&
            cudaMalloc(&live,4)==cudaSuccess &&
            cudaMemcpy(dq,q.data(),2*q.size(),cudaMemcpyHostToDevice)==cudaSuccess &&
            cudaMemcpy(dw,w.data(),2*w.size(),cudaMemcpyHostToDevice)==cudaSuccess &&
            cudaMemcpy(dk,key.data(),2*key.size(),cudaMemcpyHostToDevice)==cudaSuccess;
    std::vector<int> result(rows*K);
    for(int pos:{2046,8190,16383}){
        if(!ok)break;
        ok=cudaMemcpy(live,&pos,4,cudaMemcpyHostToDevice)==cudaSuccess &&
           cudaMemset(ids,0xa5,rows*K*4)==cudaSuccess;
        if(!ok)break;
        nc_dsa_indexer_topk(dq,dw,dk,scores,ids,0,rows,heads,D,K,0,nullptr,false,false,live,N,true);
        ok=cudaGetLastError()==cudaSuccess &&
           cudaMemcpy(result.data(),ids,4*rows*K,cudaMemcpyDeviceToHost)==cudaSuccess;
        for(int t=0;t<rows && ok;t++){
            int n=pos+t+1;
            std::vector<int> ref,values(n);
            for(int j=0;j<n;j++)values[j]=t==2?0:j%13;
            if(n<=K){
                for(int j=0;j<n;j++)ref.push_back(j);
                ref.resize(K,-1);
            }else{
                auto sorted=values;
                std::sort(sorted.begin(),sorted.end());
                int threshold=sorted[n-K];
                for(int j=0;j<n;j++)if(values[j]>threshold)ref.push_back(j);
                for(int j=0;j<n && ref.size()<K;j++)if(values[j]==threshold)ref.push_back(j);
            }
            ok=ref.size()==K && std::equal(ref.begin(),ref.end(),result.begin()+t*K);
        }
    }
    cudaFree(dq);cudaFree(dw);cudaFree(dk);cudaFree(scores);cudaFree(ids);cudaFree(live);
    std::printf("[PASS/CHECK] Stable DSA ties and live cutoffs exact=%d\n",int(ok));
    return ok;
}

static bool test_q8_block32_linear() {
    // Small integer products and power-of-two scales make both CPU and GPU sums exact.
    constexpr int M = 8, N = 64, K = 256;
    std::mt19937 rng(805);
    std::vector<int8_t> w(N*K);
    std::vector<uint16_t> x(M*K);
    std::vector<__half> sc(N*K/32);
    for (auto& v : w) v = int(rng()%255)-127;
    for (auto& v : x) v = f32_to_bf16(float(int(rng()%9)-4));
    for (size_t b = 0; b < sc.size(); ++b)
        sc[b] = __float2half((b%7) ? float(1<<(b%4))/128.f : 0.f);
    std::vector<float> ref(M*N,0.f), got(M*N);
    for (int m=0; m<M; ++m) for (int r=0; r<N; ++r)
        for (int j=0; j<K; ++j)
            ref[m*N+r] += bf16_to_f32(x[m*K+j])*float(w[r*K+j])*__half2float(sc[(r*K+j)/32]);
    cublasHandle_t h;
    if (cublasCreate(&h)!=CUBLAS_STATUS_SUCCESS) return false;
    NcLinearWeight W{};
    W.K=K;
    W.N=N;
    __nv_bfloat16 *a=nullptr, *scratch=nullptr;
    float *out=nullptr;
    bool ok = cudaMalloc(&a,x.size()*2)==cudaSuccess &&
              cudaMalloc(&scratch,N*K*2)==cudaSuccess &&
              cudaMalloc(&out,M*N*4)==cudaSuccess &&
              cudaMalloc(&W.q8,w.size())==cudaSuccess &&
              cudaMalloc(&W.scale,sc.size()*2)==cudaSuccess &&
              cudaMemcpy(a,x.data(),x.size()*2,cudaMemcpyHostToDevice)==cudaSuccess &&
              cudaMemcpy(W.q8,w.data(),w.size(),cudaMemcpyHostToDevice)==cudaSuccess &&
              cudaMemcpy(W.scale,sc.data(),sc.size()*2,cudaMemcpyHostToDevice)==cudaSuccess;
    for (int rows : {1,2,3,4,M}) {
        if (!ok) break;
        nc_linear_f32(h,a,W,out,rows,scratch,0);
        ok = cudaGetLastError()==cudaSuccess &&
             cudaMemcpy(got.data(),out,rows*N*4,cudaMemcpyDeviceToHost)==cudaSuccess &&
             std::equal(ref.begin(),ref.begin()+rows*N,got.begin());
    }
    // DP4A must read each 32-value group at the matching scale for every
    // shape, including all-zero groups and the four-row verify tile tail.
    if(ok){
        for(int i=0;i<M*K;i++)
            x[i]=f32_to_bf16((i/32)%7==0?0.f:i%32?float(int(rng()%255)-127):127.f);
        std::fill(ref.begin(),ref.end(),0.f);
        for(int m=0;m<M;m++)for(int r=0;r<N;r++)for(int j=0;j<K;j++)
            ref[m*N+r]+=bf16_to_f32(x[m*K+j])*float(w[r*K+j])*__half2float(sc[(r*K+j)/32]);
        W.tp=true;
        ok=cudaMalloc(&W.act,4*K*9/8)==cudaSuccess &&
            cudaMemcpy(a,x.data(),x.size()*2,cudaMemcpyHostToDevice)==cudaSuccess;
        for(int rows=1;ok && rows<=6;rows++){
            nc_linear_f32(h,a,W,out,rows,scratch,0);
            ok=cudaGetLastError()==cudaSuccess &&
                cudaMemcpy(got.data(),out,rows*N*4,cudaMemcpyDeviceToHost)==cudaSuccess &&
                std::equal(ref.begin(),ref.begin()+rows*N,got.begin());
        }
        std::printf("[PASS/CHECK] DP4A symmetric activation, zero group, M=1..6 exact=%d\n",int(ok));
        // Inspect the complete byte/scale buffer, including zero groups.
        // The producer must pack the rounded value seen by standalone GEMV.
        __nv_bfloat16 *y=nullptr;
        float *streams=nullptr;
        ok=ok && cudaMalloc(&y,4*K*2)==cudaSuccess &&
           cudaMalloc(&streams,(4+12*K)*4)==cudaSuccess;
        if(ok){
            std::vector<float> residual(4+12*K);
            for(int i=4;i<4+12*K;i++)residual[i]=bf16_to_f32(x[(i-4)%(M*K)]);
            ok=cudaMemcpy(streams,residual.data(),residual.size()*4,cudaMemcpyHostToDevice)==cudaSuccess;
        }
        for(int rows=1;ok&&rows<=4;rows++){
            std::vector<int8_t> fused(rows*K*9/8),plain(fused.size());
            auto compare=[&](){
                if(cudaGetLastError()!=cudaSuccess ||
                   cudaMemcpy(fused.data(),W.act,fused.size(),cudaMemcpyDeviceToHost)!=cudaSuccess)
                    return false;
                nc_linear_f32(h,y,W,out,rows,scratch,0);
                return cudaGetLastError()==cudaSuccess &&
                    cudaMemcpy(plain.data(),W.act,plain.size(),cudaMemcpyDeviceToHost)==cudaSuccess &&
                    fused==plain;
            };
            nc_wide_read_rmsnorm(streams+4,streams,a,y,rows,K,3,1e-5f,0,false,nullptr,W.act);
            ok=ok&&compare();
            nc_rmsnorm_bf16(a,a+K,y,rows,K,1e-5f,0,W.act);
            ok=ok&&compare();
            nc_rmsnorm_f32_to_bf16(streams+4,a+K,y,rows,K,1e-5f,0,nullptr,W.act);
            ok=ok&&compare();
            nc_gdp_o_norm_gated(a,a+K,a+2*K,y,rows,4,64,1e-5f,0,nullptr,W.act);
            ok=ok&&compare();
        }
        cudaFree(streams);cudaFree(y);
        std::printf("[PASS/CHECK] Producer Q8 bytes and scales M=1..4 exact=%d\n",int(ok));
        // Independently encode Q6_B32 low nibbles and high pairs with
        // offset 32. Test DP4A, a split verify tail and BF16 expansion.
        std::vector<uint8_t> payload(N*K*3/4);
        for(int j=0;j<N*K;j++){
            w[j]=int(rng()%63)-31;
            unsigned u=w[j]+32;
            payload[(j/8)*4+j%4]|=(u&15)<<((j/4%2)*4);
            payload[N*K/2+(j/16)*4+j%4]|=(u>>4)<<((j/4%4)*2);
        }
        W.bits=6;
        ok=ok && cudaMemcpy(W.q8,payload.data(),payload.size(),cudaMemcpyHostToDevice)==cudaSuccess;
        std::fill(ref.begin(),ref.end(),0.f);
        for(int m=0;m<M;m++)for(int r=0;r<N;r++)for(int j=0;j<K;j++)
            ref[m*N+r]+=bf16_to_f32(x[m*K+j])*float(w[r*K+j])*__half2float(sc[(r*K+j)/32]);
        for(int rows:{1,2,3,4,5,6,8}){
            if(!ok)break;
            nc_linear_f32(h,a,W,out,rows,scratch,0);
            ok=cudaGetLastError()==cudaSuccess &&
               cudaMemcpy(got.data(),out,rows*N*4,cudaMemcpyDeviceToHost)==cudaSuccess &&
               std::equal(ref.begin(),ref.begin()+rows*N,got.begin());
        }
        std::printf("[PASS/CHECK] Q6_B32 DP4A and expansion M=1..6,8 exact=%d\n",int(ok));
        cudaFree(W.act);
    }
    cudaFree(a); cudaFree(scratch); cudaFree(out); cudaFree(W.q8); cudaFree(W.scale);
    cublasDestroy(h);
    std::printf("[PASS/CHECK] Q8 block-32 M=1,2,3,4,8 exact=%d\n", int(ok));
    return ok;
}

static bool test_fp8_block32_linear() {
    // Test native FP8-E4M3FN block-32 UE8M0 CUDA GEMV (M=1) and GEMM (M=8) against exact CPU reference!
    const int M = 8, N = 128, K = 256;
    std::mt19937 rng(4242);
    std::vector<uint8_t> h_fp8(N * K), h_e8m0(N * (K / 32));
    for (auto& b : h_fp8) {
        uint8_t u = (uint8_t)(rng() & 0xFF);
        if ((u & 0x7F) == 0x7F) u = 0x7E; // avoid E4M3FN NaN
        b = u;
    }
    for (auto& b : h_e8m0) b = (uint8_t)(122 + (rng() % 8));

    auto fp8_to_f32 = [](uint8_t b) -> float {
        uint32_t e = (b >> 3) & 0x0Fu, m = b & 0x07u;
        if (e == 0u) { float v = (float)m / 512.0f; return (b & 0x80u) ? -v : v; }
        uint32_t bits = ((uint32_t)(b & 0x80u) << 24) | ((e + 120u) << 23) | (m << 20);
        float f; std::memcpy(&f, &bits, 4); return f;
    };
    auto e8m0_f32 = [](uint8_t e) -> float {
        if (e == 0) return 0.0f;
        uint32_t bits = (uint32_t)e << 23;
        float f; std::memcpy(&f, &bits, 4); return f;
    };

    std::normal_distribution<float> nd(0.0f, 0.2f);
    std::vector<uint16_t> h_a(M * K);
    for (auto& x : h_a) x = f32_to_bf16(nd(rng));

    std::vector<float> ref(M * N, 0.0f);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                float w = fp8_to_f32(h_fp8[n * K + k]) * e8m0_f32(h_e8m0[n * (K / 32) + (k / 32)]);
                acc += bf16_to_f32(h_a[m * K + k]) * w;
            }
            ref[m * N + n] = acc;
        }
    }

    cublasHandle_t handle; cublasCreate(&handle);
    __nv_bfloat16 *da, *ddeq; uint8_t *dw, *ds; float *dc;
    cudaMalloc(&da, M * K * 2); cudaMalloc(&ddeq, ((size_t)N * K + (size_t)M * (K + N)) * 4);
    cudaMalloc(&dw, N * K); cudaMalloc(&ds, N * (K / 32)); cudaMalloc(&dc, M * N * 4);
    cudaMemcpy(da, h_a.data(), M * K * 2, cudaMemcpyHostToDevice);
    cudaMemcpy(dw, h_fp8.data(), N * K, cudaMemcpyHostToDevice);
    cudaMemcpy(ds, h_e8m0.data(), N * (K / 32), cudaMemcpyHostToDevice);

    NcLinearWeight W{}; W.qtype = NcQuantType::FP8_B32; W.fp8 = dw; W.e8m0 = ds; W.N = N; W.K = K; W.is_fp8 = true;
    // M=1 GEMV path
    nc_linear_f32(handle, da, W, dc, 1, ddeq, 0);
    cudaDeviceSynchronize();
    std::vector<float> g1(N);
    cudaMemcpy(g1.data(), dc, N * 4, cudaMemcpyDeviceToHost);
    double max_d1 = 0, norm1 = 0;
    for (int n = 0; n < N; ++n) { max_d1 = std::max(max_d1, (double)std::abs(g1[n] - ref[n])); norm1 += ref[n]*ref[n]; }

    // M=6 GEMV path with scratch=nullptr (verifies --mtp-depth 5 never touches d_fp8_deq!)
    nc_linear_f32(handle, da, W, dc, 6, nullptr, 0);
    cudaDeviceSynchronize();
    std::vector<float> g6(6 * N);
    cudaMemcpy(g6.data(), dc, 6 * N * 4, cudaMemcpyDeviceToHost);
    double dot6 = 0, na6 = 0, nb6 = 0;
    for (int i = 0; i < 6 * N; ++i) { dot6 += g6[i]*ref[i]; na6 += g6[i]*g6[i]; nb6 += ref[i]*ref[i]; }
    double cos6 = dot6 / (std::sqrt(na6 * nb6) + 1e-12);

    // M=8 GEMM dequant+cuBLAS path (both FP32 and BF16 output)
    const size_t deq_elems = ((size_t)N * K + (size_t)M * (K + N)) * 2u;
    nc_linear_f32(handle, da, W, dc, M, ddeq, 0, nullptr, nullptr, deq_elems);
    __nv_bfloat16* dc_bf16 = nullptr;
    cudaMalloc(&dc_bf16, M * N * 2);
    nc_linear(handle, da, W, dc_bf16, M, ddeq, 0, nullptr, nullptr, deq_elems);
    cudaDeviceSynchronize();
    std::vector<float> g8(M * N);
    std::vector<uint16_t> g8b(M * N);
    cudaMemcpy(g8.data(), dc, M * N * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(g8b.data(), dc_bf16, M * N * 2, cudaMemcpyDeviceToHost);
    double dot = 0, na = 0, nb = 0, dotb = 0, nab = 0;
    for (int i = 0; i < M * N; ++i) {
        dot += g8[i]*ref[i]; na += g8[i]*g8[i]; nb += ref[i]*ref[i];
        float bv = bf16_to_f32(g8b[i]);
        dotb += bv*ref[i]; nab += bv*bv;
    }
    double cos8 = dot / (std::sqrt(na * nb) + 1e-12);
    double cos8b = dotb / (std::sqrt(nab * nb) + 1e-12);

    std::printf("[PASS/CHECK] FP8-E4M3 block-32 CUDA GEMV(M=1) rel=%.2e | GEMV(M=6,null-scratch) cos=%.7f | GEMM(M=8) f32=%.7f bf16=%.7f\n",
                max_d1 / (std::sqrt(norm1) + 1e-12), cos6, cos8, cos8b);
    cudaFree(da); cudaFree(ddeq); cudaFree(dw); cudaFree(ds); cudaFree(dc); cudaFree(dc_bf16);
    cublasDestroy(handle);
    return (max_d1 / (std::sqrt(norm1) + 1e-12) < 1e-4) && (cos6 > 0.99999) && (cos8 > 0.99999) && (cos8b > 0.9999);
}

