// ncsy: ncsy_kernels.hpp
#pragma once
#include "ncsy_kernels_part01.cuh"
#include "ncsy_kernels_part02.cuh"
#include "ncsy_kernels_part03.cuh"
#include "ncsy_kernels_part04.cuh"
// ---------------------------------------------------------------------------------------------
inline void dsa_attn(sycl::queue& q, const float* qv, const uint16_t* K, const uint16_t* V, const int32_t* sel, int topk, float* out, int T, int past) {
    constexpr int BK = 16;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sm_k(sycl::range<1>(BK * 256), h);
        sycl::local_accessor<float, 1> sm_v(sycl::range<1>(BK * 256), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T) * 256, 256), [=](sycl::nd_item<1> it) NCSY_SG16 {
            const int t = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));
            auto sg = it.get_sub_group();
            const int hh = tid >> 4;  // 0..15
            const int l = static_cast<int>(sg.get_local_linear_id());
            const int n = past + t + 1;
            const bool use_sel = n > topk;
            const int S = use_sel ? topk : n;
            const float* qh = qv + (static_cast<size_t>(t) * 16 + hh) * 256;
            float qr[16], o[16];
#pragma unroll
            for (int e = 0; e < 16; ++e) {
                qr[e] = qh[l + 16 * e] * 0.0625f;
                o[e] = 0.f;
            }
            float m_i = -3.0e38f;
            float l_i = 0.f;
            for (int j0 = 0; j0 < S; j0 += BK) {
                const int cnt = sycl::min(BK, S - j0);
                // 16 sub-groups cooperatively load up to 16 BF16 K/V rows (each sub-group loads 1 row of 256 bf16)
                if (hh < cnt) {
                    const int key = use_sel ? sel[static_cast<size_t>(t) * topk + j0 + hh] : (j0 + hh);
                    const uint16_t* kr = K + static_cast<size_t>(key) * 256;
                    const uint16_t* vr = V + static_cast<size_t>(key) * 256;
#pragma unroll
                    for (int e = 0; e < 16; ++e) {
                        const int d = l + 16 * e;
                        sm_k[hh * 256 + d] = bf16f(kr[d]);
                        sm_v[hh * 256 + d] = bf16f(vr[d]);
                    }
                }
                sycl::group_barrier(it.get_group());
                for (int r = 0; r < cnt; ++r) {
                    const int row_off = r * 256;
                    float d = 0.f;
#pragma unroll
                    for (int e = 0; e < 16; ++e) d += qr[e] * sm_k[row_off + l + 16 * e];
                    d = sycl::reduce_over_group(sg, d, sycl::plus<float>());
                    const float m_new = sycl::fmax(m_i, d);
                    const float alpha = (m_i > -2.5e38f) ? sycl::exp(m_i - m_new) : 0.f;
                    const float p = sycl::exp(d - m_new);
                    l_i = l_i * alpha + p;
                    m_i = m_new;
#pragma unroll
                    for (int e = 0; e < 16; ++e) o[e] = o[e] * alpha + p * sm_v[row_off + l + 16 * e];
                }
                sycl::group_barrier(it.get_group());
            }
            const float inv = (l_i > 0.f) ? (1.0f / l_i) : 0.f;
            float* oh = out + (static_cast<size_t>(t) * 16 + hh) * 256;
#pragma unroll
            for (int e = 0; e < 16; ++e) oh[l + 16 * e] = o[e] * inv;
        });
    });
}

// decode (one token): the keys are split over chunks of 64, one work-group per (head, chunk), then a small combine kernel.
// part: [16][32][258] floats of scratch (m, l, o[256])
inline void dsa_attn_decode(sycl::queue& q, const float* qv, const uint16_t* K, const uint16_t* V, const int32_t* sel, int topk, float* out, int past, float* part) {
    const int n = past + 1;
    const bool use_sel = n > topk;
    const int S = use_sel ? topk : n;
    constexpr int KC = 64, MAXC = 32;  // keys per work-group chunk (short serial V loop) and the partial-result slots per head (topk <= 2048)
    const int nch = (S + KC - 1) / KC;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sc(sycl::range<1>(KC), h);
        sycl::local_accessor<float, 1> red(sycl::range<1>(32), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(nch) * 16 * 256, 256), [=](sycl::nd_item<1> it) NCSY_SG16 {
            const int grp = static_cast<int>(it.get_group(0));
            const int c = grp / 16, hh = grp % 16;
            const int tid = static_cast<int>(it.get_local_id(0));
            auto sg = it.get_sub_group();
            const int l = static_cast<int>(sg.get_local_linear_id());
            const int sgid = tid >> 4;
            const float* qh = qv + static_cast<size_t>(hh) * 256;
            float qr[16];
            for (int e = 0; e < 16; ++e) qr[e] = qh[l + 16 * e];
            const int j0 = c * KC, j1 = sycl::min(S, j0 + KC);
            float mx = -3.0e38f;
            for (int j = j0 + sgid; j < j1; j += 16) {
                const int key = use_sel ? sel[j] : j;
                const uint16_t* kr = K + static_cast<size_t>(key) * 256;
                float d = 0.f;
                for (int e = 0; e < 16; ++e) d += qr[e] * bf16f(kr[l + 16 * e]);
                d = sycl::reduce_over_group(sg, d, sycl::plus<float>()) * 0.0625f;
                if (l == 0) sc[j - j0] = d;
                mx = sycl::fmax(mx, d);
            }
            if (l == 0) red[sgid] = mx;
            sycl::group_barrier(it.get_group());
            float gm = -3.0e38f;
            for (int i = 0; i < 16; ++i) gm = sycl::fmax(gm, red[i]);
            sycl::group_barrier(it.get_group());
            float sum = 0.f;
            for (int j = tid; j < j1 - j0; j += 256) {
                const float e = sycl::exp(sc[j] - gm);
                sc[j] = e;
                sum += e;
            }
            sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
            if (l == 0) red[16 + sgid] = sum;
            sycl::group_barrier(it.get_group());
            float tot = 0.f;
            for (int i = 0; i < 16; ++i) tot += red[16 + i];
            float acc = 0.f;
            for (int j = j0; j < j1; ++j) {
                const int key = use_sel ? sel[j] : j;
                acc += sc[j - j0] * bf16f(V[static_cast<size_t>(key) * 256 + tid]);
            }
            float* po = part + (static_cast<size_t>(hh) * MAXC + c) * 258;
            po[2 + tid] = acc;
            if (tid == 0) { po[0] = gm; po[1] = tot; }
        });
    });
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(16 * 256, 256), [=](sycl::nd_item<1> it) {
            const int hh = static_cast<int>(it.get_group(0)), d = static_cast<int>(it.get_local_id(0));
            const float* base = part + static_cast<size_t>(hh) * MAXC * 258;
            float M = -3.0e38f;
            for (int c = 0; c < nch; ++c) M = sycl::fmax(M, base[c * 258]);
            float L = 0.f, acc = 0.f;
            for (int c = 0; c < nch; ++c) {
                const float w = sycl::exp(base[c * 258] - M);
                L += base[c * 258 + 1] * w;
                acc += base[c * 258 + 2 + d] * w;
            }
            out[static_cast<size_t>(hh) * 256 + d] = acc / L;
        });
    });
}

// Decode attention (T = 1), second version: every BF16 K row and every BF16 V row is read ONCE for all 16 heads (MQA).
// sc: [16][2048] floats, part: [32][16][256] floats.
inline void dsa_attn_decode2(sycl::queue& q, const float* qv, const uint16_t* K, const uint16_t* V, const int32_t* sel, int topk, float* out, int past, float* sc, float* part) {
    const int n = past + 1;
    const bool use_sel = n > topk;
    const int S = use_sel ? topk : n;
    constexpr int KC1 = 128, KC3 = 64, SCS = 2048;
    const int ng1 = (S + KC1 - 1) / KC1, ng3 = (S + KC3 - 1) / KC3;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> qs(sycl::range<1>(16 * 256), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(ng1) * 256, 256), [=](sycl::nd_item<1> it) NCSY_SG16 {
            const int grp = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));
            auto sg = it.get_sub_group();
            const int l = static_cast<int>(sg.get_local_linear_id());
            const int sgid = tid >> 4;
            for (int i = tid; i < 16 * 256; i += 256) qs[i] = qv[i];
            sycl::group_barrier(it.get_group());
            const int j0 = grp * KC1, j1 = sycl::min(S, j0 + KC1);
            for (int j = j0 + sgid; j < j1; j += 16) {
                const int key = use_sel ? sel[j] : j;
                const uint16_t* kr = K + static_cast<size_t>(key) * 256;
                float kv[16];
#pragma unroll
                for (int e = 0; e < 16; ++e) kv[e] = bf16f(kr[l + 16 * e]);
                // Process 4 heads per pass to stay strictly below Xe2 GRF budget (0 register spills)
                for (int h0 = 0; h0 < 16; h0 += 4) {
                    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
#pragma unroll
                    for (int e = 0; e < 16; ++e) {
                        const int d = l + 16 * e;
                        const float v = kv[e];
                        a0 += qs[(h0 + 0) * 256 + d] * v;
                        a1 += qs[(h0 + 1) * 256 + d] * v;
                        a2 += qs[(h0 + 2) * 256 + d] * v;
                        a3 += qs[(h0 + 3) * 256 + d] * v;
                    }
                    a0 = sycl::reduce_over_group(sg, a0, sycl::plus<float>()) * 0.0625f;
                    a1 = sycl::reduce_over_group(sg, a1, sycl::plus<float>()) * 0.0625f;
                    a2 = sycl::reduce_over_group(sg, a2, sycl::plus<float>()) * 0.0625f;
                    a3 = sycl::reduce_over_group(sg, a3, sycl::plus<float>()) * 0.0625f;
                    if (l == 0) {
                        sc[static_cast<size_t>(h0 + 0) * SCS + j] = a0;
                        sc[static_cast<size_t>(h0 + 1) * SCS + j] = a1;
                        sc[static_cast<size_t>(h0 + 2) * SCS + j] = a2;
                        sc[static_cast<size_t>(h0 + 3) * SCS + j] = a3;
                    }
                }
            }
        });
    });
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(16 * 256, 256), [=](sycl::nd_item<1> it) {
            const int hh = static_cast<int>(it.get_group(0)), tid = static_cast<int>(it.get_local_id(0));
            float* s = sc + static_cast<size_t>(hh) * SCS;
            float mx = -3.0e38f;
            for (int j = tid; j < S; j += 256) mx = sycl::fmax(mx, s[j]);
            mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
            float sum = 0.f;
            for (int j = tid; j < S; j += 256) { const float e = sycl::exp(s[j] - mx); s[j] = e; sum += e; }
            sum = sycl::reduce_over_group(it.get_group(), sum, sycl::plus<float>());
            const float inv = 1.0f / sum;
            for (int j = tid; j < S; j += 256) s[j] *= inv;
        });
    });
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> ps(sycl::range<1>(16 * KC3), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(ng3) * 256, 256), [=](sycl::nd_item<1> it) {
            const int c = static_cast<int>(it.get_group(0)), tid = static_cast<int>(it.get_local_id(0));
            const int j0 = c * KC3, j1 = sycl::min(S, j0 + KC3);
            for (int i = tid; i < 16 * KC3; i += 256) {
                const int hh = i / KC3, jj = i % KC3;
                ps[i] = (j0 + jj < S) ? sc[static_cast<size_t>(hh) * SCS + j0 + jj] : 0.f;
            }
            sycl::group_barrier(it.get_group());
            float acc[16];
#pragma unroll
            for (int hh = 0; hh < 16; ++hh) acc[hh] = 0.f;
            for (int jj = 0; jj < j1 - j0; ++jj) {
                const int key = use_sel ? sel[j0 + jj] : j0 + jj;
                const float v = bf16f(V[static_cast<size_t>(key) * 256 + tid]);
#pragma unroll
                for (int hh = 0; hh < 16; ++hh) acc[hh] += ps[hh * KC3 + jj] * v;
            }
#pragma unroll
            for (int hh = 0; hh < 16; ++hh) part[(static_cast<size_t>(c) * 16 + hh) * 256 + tid] = acc[hh];
        });
    });
    q.parallel_for(sycl::range<1>(16 * 256), [=](sycl::id<1> id) {
        const int hh = static_cast<int>(id[0] / 256), d = static_cast<int>(id[0] % 256);
        float a = 0.f;
        for (int c = 0; c < ng3; ++c) a += part[(static_cast<size_t>(c) * 16 + hh) * 256 + d];
        out[id[0]] = a;
    });
}

// ---------------------------------------------------------------------------------------------
// Lightning indexer: scores[t][j] = sum_h relu(qi[t][h] . IK[j]) * wi[t][h]   for j < n_t = past+t+1 (rows are padded to `stride`)
// qi [T][4][128], wi [T][4], IK [ctx][128] BF16
// ---------------------------------------------------------------------------------------------
inline void dsa_scores(sycl::queue& q, const float* qi, const float* wi, const uint16_t* IK, float* scores, size_t stride, int T, int past) {
    const int nmax = past + T;
    const size_t g1 = (static_cast<size_t>(nmax) + 3) / 4 * 4 * 16;
    // the SYCL id queries are 32-bit: keep (tokens per launch) x g1 below 2^31
    const int tb = static_cast<int>(std::max<size_t>(1, std::min<size_t>(static_cast<size_t>(T), (1ull << 30) / g1)));
    for (int t0 = 0; t0 < T; t0 += tb) {
        const int tn = std::min(tb, T - t0);
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(tn), g1), sycl::range<2>(1, 64)), [=](sycl::nd_item<2> it) NCSY_SG16 {
                auto sg = it.get_sub_group();
                const int t = t0 + static_cast<int>(it.get_global_id(0));
                const int j = static_cast<int>(it.get_global_id(1) >> 4);
                const int l = static_cast<int>(sg.get_local_linear_id());
                if (j >= past + t + 1) return;
                const uint16_t* kr = IK + static_cast<size_t>(j) * 128;
                float k8[8];
                for (int e = 0; e < 8; ++e) k8[e] = bf16f(kr[l + 16 * e]);
                const float* qt = qi + static_cast<size_t>(t) * 512;
                float tot = 0.f;
                for (int hh = 0; hh < 4; ++hh) {
                    float d = 0.f;
                    for (int e = 0; e < 8; ++e) d += qt[hh * 128 + l + 16 * e] * k8[e];
                    d = sycl::reduce_over_group(sg, d, sycl::plus<float>());
                    tot += (d > 0.f ? d : 0.f) * wi[t * 4 + hh];
                }
                if (l == 0) scores[static_cast<size_t>(t) * stride + j] = tot;
            });
        });
    }
}

// top-k (k = 2048) of scores[t][0..n_t) for tokens with n_t > k; deterministic: ties at the threshold go to the lowest index,
// selected indices are written in ascending index order.  Tokens with n_t <= k are skipped (sel untouched).
inline void dsa_topk(sycl::queue& q, const float* scores, size_t stride, int32_t* sel, int T, int past, int k) {
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int, 1> hist(sycl::range<1>(256), h);
        sycl::local_accessor<int, 1> scan(sycl::range<1>(1024), h);
        sycl::local_accessor<int, 1> misc(sycl::range<1>(8), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T) * 1024, 1024), [=](sycl::nd_item<1> it) {
            const int t = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));
            const int n = past + t + 1;
            if (n <= k) return;
            const float* sc = scores + static_cast<size_t>(t) * stride;
            auto key = [&](int j) -> uint32_t {
                const uint32_t b = sycl::bit_cast<uint32_t>(sc[j]);
                return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
            };
            // radix select of the k-th largest key
            uint32_t prefix = 0, pmask = 0;
            int remaining = k;
            for (int pass = 0; pass < 4; ++pass) {
                const int shift = 24 - 8 * pass;
                for (int i = tid; i < 256; i += 1024) hist[i] = 0;
                sycl::group_barrier(it.get_group());
                for (int j = tid; j < n; j += 1024) {
                    const uint32_t kk = key(j);
                    if ((kk & pmask) == prefix) {
                        sycl::atomic_ref<int, sycl::memory_order::relaxed, sycl::memory_scope::work_group, sycl::access::address_space::local_space> a(hist[(kk >> shift) & 255]);
                        a.fetch_add(1);
                    }
                }
                sycl::group_barrier(it.get_group());
                if (tid == 0) {
                    int cum = 0, bin = 255;
                    for (; bin >= 0; --bin) {
                        if (cum + hist[bin] >= remaining) break;
                        cum += hist[bin];
                    }
                    misc[0] = bin;
                    misc[1] = remaining - cum;
                }
                sycl::group_barrier(it.get_group());
                const int bin = misc[0];
                remaining = misc[1];
                prefix |= static_cast<uint32_t>(bin) << shift;
                pmask |= 0xFFu << shift;
                sycl::group_barrier(it.get_group());
            }
            const uint32_t thr = prefix;  // key of the k-th largest; `remaining` of the elements equal to it are taken (lowest indices)
            // per-thread contiguous segment
            const int seg = (n + 1023) / 1024;
            const int j0 = tid * seg, j1 = sycl::min(n, j0 + seg);
            int cgt = 0, ceq = 0;
            for (int j = j0; j < j1; ++j) {
                const uint32_t kk = key(j);
                cgt += (kk > thr);
                ceq += (kk == thr);
            }
            // exclusive scans (Hillis-Steele) of cgt and ceq
            scan[tid] = cgt;
            sycl::group_barrier(it.get_group());
            for (int off = 1; off < 1024; off <<= 1) {
                const int v = (tid >= off) ? scan[tid - off] : 0;
                sycl::group_barrier(it.get_group());
                scan[tid] += v;
                sycl::group_barrier(it.get_group());
            }
            const int gt_before = scan[tid] - cgt;
            const int gt_total = scan[1023];
            sycl::group_barrier(it.get_group());
            scan[tid] = ceq;
            sycl::group_barrier(it.get_group());
            for (int off = 1; off < 1024; off <<= 1) {
                const int v = (tid >= off) ? scan[tid - off] : 0;
                sycl::group_barrier(it.get_group());
                scan[tid] += v;
                sycl::group_barrier(it.get_group());
            }
            const int eq_before = scan[tid] - ceq;
            // positions: all > thr and the first `remaining` == thr are in ascending index order only within each class;
            // merge by writing greater elements first (positions 0..gt_total-1) and equal ones after: the attention does not depend on order
            int pg = gt_before, pe = gt_total + eq_before;
            int32_t* o = sel + static_cast<size_t>(t) * k;
            for (int j = j0; j < j1; ++j) {
                const uint32_t kk = key(j);
                if (kk > thr) o[pg++] = j;
                else if (kk == thr) { if (pe - gt_total < remaining) o[pe] = j; ++pe; }
            }
        });
    });
}

// ---------------------------------------------------------------------------------------------
// MoE router: logits [T][512] -> sigmoid; select top-10 by (sigmoid + bias) with lower index winning ties;
// idx[t][10], w[t][10] = sigmoid[idx] / max(sum, 1e-20) * routed_scale
// ---------------------------------------------------------------------------------------------
inline void moe_route(sycl::queue& q, const float* logits, const float* bias, int32_t* idx, float* w, int T, float scale) {
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sel(sycl::range<1>(512), h);
        sycl::local_accessor<float, 1> sg_v(sycl::range<1>(16), h);
        sycl::local_accessor<int, 1> sg_i(sycl::range<1>(16), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T) * 256, 256), [=](sycl::nd_item<1> it) NCSY_SG16 {
            const int t = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));
            auto sg = it.get_sub_group();
            const int l = static_cast<int>(sg.get_local_linear_id());
            const float* lg = logits + static_cast<size_t>(t) * 512;
            for (int e = tid; e < 512; e += 256) sel[e] = 1.0f / (1.0f + sycl::exp(-lg[e])) + bias[e];
            sycl::group_barrier(it.get_group());
            float wsum = 0.f;
            int chosen[10];
            float cw[10];
            for (int j = 0; j < 10; ++j) {
                float bv = -3.0e38f;
                int bi = 0x7fffffff;
                for (int e = tid; e < 512; e += 256) {
                    const float v = sel[e];
                    if (v > bv || (v == bv && e < bi)) { bv = v; bi = e; }
                }
                // sub-group arg-max (value desc, index asc)
                for (int s = 1; s < 16; s <<= 1) {
                    const float ov = sycl::permute_group_by_xor(sg, bv, static_cast<unsigned>(s));
                    const int oi = sycl::permute_group_by_xor(sg, bi, static_cast<unsigned>(s));
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (l == 0) { sg_v[tid >> 4] = bv; sg_i[tid >> 4] = bi; }
                sycl::group_barrier(it.get_group());
                float gv = -3.0e38f;
                int gi = 0x7fffffff;
                for (int i = 0; i < 16; ++i) {
                    if (sg_v[i] > gv || (sg_v[i] == gv && sg_i[i] < gi)) { gv = sg_v[i]; gi = sg_i[i]; }
                }
                sycl::group_barrier(it.get_group());
                chosen[j] = gi;
                if (tid == 0) sel[gi] = -3.4e38f;
                const float sgm = 1.0f / (1.0f + sycl::exp(-lg[gi]));
                cw[j] = sgm;
                wsum += sgm;
                sycl::group_barrier(it.get_group());
            }
            if (tid == 0) {
                const float den = sycl::fmax(wsum, 1e-20f);
                for (int j = 0; j < 10; ++j) {
                    idx[static_cast<size_t>(t) * 10 + j] = chosen[j];
                    w[static_cast<size_t>(t) * 10 + j] = cw[j] / den * scale;
                }
            }
        });
    });
}

// zr[t][d] = sum_j w[t][j] * eo[t*10+j][d]  (fixed j order), d < 768
inline void moe_combine(sycl::queue& q, const float* eo, const float* w, float* zr, int T) {
    q.parallel_for(sycl::range<1>(static_cast<size_t>(T) * 768), [=](sycl::id<1> id) {
        const int t = static_cast<int>(id[0] / 768), d = static_cast<int>(id[0] % 768);
        float acc = 0.f;
        for (int j = 0; j < 10; ++j) acc += w[t * 10 + j] * eo[(static_cast<size_t>(t) * 10 + j) * 768 + d];
        zr[id[0]] = acc;
    });
}

// decode (T = 1): moe_combine and the RMSNorm of its result in one launch (one work-group of 256 threads, 3 outputs per thread)
inline void moe_combine_rms1(sycl::queue& q, const float* eo, const float* w, float* zr, const float* nw, float* zn, float eps) {
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(16), h);
        h.parallel_for(sycl::nd_range<1>(256, 256), [=](sycl::nd_item<1> it) NCSY_SG16 {
            const int tid = static_cast<int>(it.get_local_id(0));
            float v[3];
            float ss = 0.f;
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                const int d = tid + 256 * k;
                float acc = 0.f;
                for (int j = 0; j < 10; ++j) acc += w[j] * eo[j * 768 + d];
                v[k] = acc;
                zr[d] = acc;
                ss += acc * acc;
            }
            auto sg = it.get_sub_group();
            ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
            if (sg.get_local_linear_id() == 0) red[tid >> 4] = ss;
            sycl::group_barrier(it.get_group());
            float tot = 0.f;
            for (int i = 0; i < 16; ++i) tot += red[i];
            const float inv = sycl::rsqrt(tot / 768.0f + eps);
#pragma unroll
            for (int k = 0; k < 3; ++k) {
                const int d = tid + 256 * k;
                zn[d] = v[k] * inv * (nw ? nw[d] : 1.0f);
            }
        });
    });
}

// gather rows: dst[r][:] = src[rows[r]][:]  (row length K)
inline void gather_rows(sycl::queue& q, const float* src, const int32_t* rows, float* dst, int R, int K) {
    q.parallel_for(sycl::range<1>(static_cast<size_t>(R) * K), [=](sycl::id<1> id) {
        const int r = static_cast<int>(id[0] / K), k = static_cast<int>(id[0] % K);
        dst[id[0]] = src[static_cast<size_t>(rows[r]) * K + k];
    });
}
// pack 6 contiguous GGUF GDP projection matrices (3072, 9216, 4608, 1536, 24, 72 = 18528 cols) from [6][T, c_i] into [T, 18528]
inline void pack_gdp6_f32(sycl::queue& q, const float* src_cat, float* dst_proj, int T) {
    constexpr int D0 = 3072, D1 = 9216, D2 = 4608, D3 = 1536, D4 = 24, D5 = 72;
    constexpr int TOT = 18528;
    const size_t n = static_cast<size_t>(T) * TOT;
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
        const size_t idx = id[0];
        const size_t t = idx / TOT;
        const int c = static_cast<int>(idx % TOT);
        const float* sp = src_cat;
        int off = 0, w = 0;
        if (c < D0) { off = 0; w = D0; }
        else if (c < D0 + D1) { sp += static_cast<size_t>(T) * D0; off = D0; w = D1; }
        else if (c < D0 + D1 + D2) { sp += static_cast<size_t>(T) * (D0 + D1); off = D0 + D1; w = D2; }
        else if (c < D0 + D1 + D2 + D3) { sp += static_cast<size_t>(T) * (D0 + D1 + D2); off = D0 + D1 + D2; w = D3; }
        else if (c < D0 + D1 + D2 + D3 + D4) { sp += static_cast<size_t>(T) * (D0 + D1 + D2 + D3); off = D0 + D1 + D2 + D3; w = D4; }
        else { sp += static_cast<size_t>(T) * (D0 + D1 + D2 + D3 + D4); off = D0 + D1 + D2 + D3 + D4; w = D5; }
        dst_proj[idx] = sp[t * static_cast<size_t>(w) + static_cast<size_t>(c - off)];
    });
}
// scatter rows: dst[pos[r]][:] = src[r][:]
inline void scatter_rows(sycl::queue& q, const float* src, const int32_t* pos, float* dst, int R, int K) {
    q.parallel_for(sycl::range<1>(static_cast<size_t>(R) * K), [=](sycl::id<1> id) {
        const int r = static_cast<int>(id[0] / K), k = static_cast<int>(id[0] % K);
        dst[static_cast<size_t>(pos[r]) * K + k] = src[id[0]];
    });
}

// argmax of logits [V] per row (one group of 1024 per row); out[row] = index (lowest index wins ties)
inline void argmax_rows(sycl::queue& q, const float* logits, int V, int32_t* out, int rows) {
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sv(sycl::range<1>(64), h);
        sycl::local_accessor<int, 1> si(sycl::range<1>(64), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(rows) * 1024, 1024), [=](sycl::nd_item<1> it) NCSY_SG16 {
            const int r = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));
            auto sg = it.get_sub_group();
            float bv = -3.4e38f;
            int bi = 0x7fffffff;
            for (int i = tid; i < V; i += 1024) {
                const float v = logits[static_cast<size_t>(r) * V + i];
                if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
            }
            for (int s = 1; s < 16; s <<= 1) {
                const float ov = sycl::permute_group_by_xor(sg, bv, static_cast<unsigned>(s));
                const int oi = sycl::permute_group_by_xor(sg, bi, static_cast<unsigned>(s));
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (sg.get_local_linear_id() == 0) { sv[tid >> 4] = bv; si[tid >> 4] = bi; }
            sycl::group_barrier(it.get_group());
            if (tid == 0) {
                float gv = -3.4e38f;
                int gi = 0x7fffffff;
                for (int i = 0; i < 64; ++i) if (sv[i] > gv || (sv[i] == gv && si[i] < gi)) { gv = sv[i]; gi = si[i]; }
                out[r] = gi;
            }
        });
    });
}

}  // namespace ncsy
