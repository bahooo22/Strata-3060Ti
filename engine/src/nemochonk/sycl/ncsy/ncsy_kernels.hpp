// ncsy: ncsy_kernels.hpp
#pragma once
#include "ncsy_kernels_types.cuh"
#include "ncsy_kernels_gemv_s4.cuh"
#include "ncsy_kernels_lc_dot.cuh"
#include "ncsy_kernels_ops.cuh"
// ---------------------------------------------------------------------------------------------
struct KvFlatView {
    const uint16_t* base;
    inline const uint16_t* row(int pos, int dim) const {
        return base + static_cast<size_t>(pos) * static_cast<size_t>(dim);
    }
};

struct KvStreamView {
    const uint16_t* host;
    const uint16_t* vram;
    int sink;
    int recent_mask;
    int recent_lo;
    inline const uint16_t* row(int pos, int dim) const {
        if (pos < sink) return vram + static_cast<size_t>(pos) * static_cast<size_t>(dim);
        if (pos >= recent_lo) return vram + static_cast<size_t>(sink + ((pos - sink) & recent_mask)) * static_cast<size_t>(dim);
        return host + static_cast<size_t>(pos) * static_cast<size_t>(dim);
    }
};

template <class View>
inline void dsa_attn_impl(sycl::queue& q, const float* qv, View K, View V, const int32_t* sel, int topk, float* out, int T, int past) {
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
                    const uint16_t* kr = K.row(key, 256);
                    const uint16_t* vr = V.row(key, 256);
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

inline void dsa_attn(sycl::queue& q, const float* qv, const uint16_t* K, const uint16_t* V, const int32_t* sel, int topk, float* out, int T, int past) {
    dsa_attn_impl(q, qv, KvFlatView{K}, KvFlatView{V}, sel, topk, out, T, past);
}
inline void dsa_attn_streamed(sycl::queue& q, const float* qv, KvStreamView K, KvStreamView V, const int32_t* sel, int topk, float* out, int T, int past) {
    dsa_attn_impl(q, qv, K, V, sel, topk, out, T, past);
}

// decode (one token): the keys are split over chunks of 64, one work-group per (head, chunk), then a small combine kernel.
// part: [16][32][258] floats of scratch (m, l, o[256])
template <class View>
inline void dsa_attn_decode_impl(sycl::queue& q, const float* qv, View K, View V, const int32_t* sel, int topk, float* out, int past, float* part) {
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
                const uint16_t* kr = K.row(key, 256);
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
                acc += sc[j - j0] * bf16f(V.row(key, 256)[tid]);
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

inline void dsa_attn_decode(sycl::queue& q, const float* qv, const uint16_t* K, const uint16_t* V, const int32_t* sel, int topk, float* out, int past, float* part) {
    dsa_attn_decode_impl(q, qv, KvFlatView{K}, KvFlatView{V}, sel, topk, out, past, part);
}
inline void dsa_attn_decode_streamed(sycl::queue& q, const float* qv, KvStreamView K, KvStreamView V, const int32_t* sel, int topk, float* out, int past, float* part) {
    dsa_attn_decode_impl(q, qv, K, V, sel, topk, out, past, part);
}

// Decode attention (T = 1), second version: every BF16 K row and every BF16 V row is read ONCE for all 16 heads (MQA).
// sc: [16][2048] floats, part: [32][16][256] floats.
template <class View>
inline void dsa_attn_decode2_impl(sycl::queue& q, const float* qv, View K, View V, const int32_t* sel, int topk, float* out, int past, float* sc, float* part) {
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
                const uint16_t* kr = K.row(key, 256);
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
                const float v = bf16f(V.row(key, 256)[tid]);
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

inline void dsa_attn_decode2(sycl::queue& q, const float* qv, const uint16_t* K, const uint16_t* V, const int32_t* sel, int topk, float* out, int past, float* sc, float* part) {
    dsa_attn_decode2_impl(q, qv, KvFlatView{K}, KvFlatView{V}, sel, topk, out, past, sc, part);
}
inline void dsa_attn_decode2_streamed(sycl::queue& q, const float* qv, KvStreamView K, KvStreamView V, const int32_t* sel, int topk, float* out, int past, float* sc, float* part) {
    dsa_attn_decode2_impl(q, qv, K, V, sel, topk, out, past, sc, part);
}

// Multi-row Verify attention (T = 2..8): launches ALL T rows in ONE 4-kernel sequence instead of 4*T launches!
// Every row t computes the EXACT same per-row arithmetic & reduction order as dsa_attn_decode2(..., past + t, ...).
// sc: [T][16][2048] floats, part: [T][32][16][256] floats.
template <class View>
inline void dsa_attn_verify2_impl(sycl::queue& q, const float* qv, View K, View V,
                                  const int32_t* sel, int topk, float* out, int past, int Tn, float* sc, float* part) {
    const int S_max = sycl::min(topk, past + Tn);
    constexpr int KC1 = 128, KC3 = 64, SCS = 2048;
    const int ng1 = (S_max + KC1 - 1) / KC1;
    const int ng3 = (S_max + KC3 - 1) / KC3;
    const size_t sc_stride = static_cast<size_t>(16) * SCS;
    const size_t part_stride = static_cast<size_t>(32) * 16 * 256;

    // 1. QK scores across all Tn rows (Tn * ng1 WGs x 256 threads)
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> qs(sycl::range<1>(16 * 256), h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(Tn), static_cast<size_t>(ng1) * 256), sycl::range<2>(1, 256)),
                       [=](sycl::nd_item<2> it) NCSY_SG16 {
            const int t = static_cast<int>(it.get_group(0));
            const int grp = static_cast<int>(it.get_group(1));
            const int tid = static_cast<int>(it.get_local_id(1));
            const int n_t = past + t + 1;
            const bool use_sel = (n_t > topk) && (sel != nullptr);
            const int S = use_sel ? topk : n_t;
            const int j0 = grp * KC1;
            if (j0 >= S) return;
            const int j1 = sycl::min(S, j0 + KC1);
            const float* qvt = qv + static_cast<size_t>(t) * 4096;
            const int32_t* selt = use_sel ? (sel + static_cast<size_t>(t) * topk) : nullptr;
            float* sct = sc + static_cast<size_t>(t) * sc_stride;
            auto sg = it.get_sub_group();
            const int l = static_cast<int>(sg.get_local_linear_id());
            const int sgid = tid >> 4;
            for (int i = tid; i < 16 * 256; i += 256) qs[i] = qvt[i];
            sycl::group_barrier(it.get_group());
            for (int j = j0 + sgid; j < j1; j += 16) {
                const int key = use_sel ? selt[j] : j;
                const uint16_t* kr = K.row(key, 256);
                float kv[16];
#pragma unroll
                for (int e = 0; e < 16; ++e) kv[e] = bf16f(kr[l + 16 * e]);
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
                        sct[static_cast<size_t>(h0 + 0) * SCS + j] = a0;
                        sct[static_cast<size_t>(h0 + 1) * SCS + j] = a1;
                        sct[static_cast<size_t>(h0 + 2) * SCS + j] = a2;
                        sct[static_cast<size_t>(h0 + 3) * SCS + j] = a3;
                    }
                }
            }
        });
    });

    // 2. Softmax across all Tn rows (Tn * 16 WGs x 256 threads)
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(Tn), 16 * 256), sycl::range<2>(1, 256)),
                       [=](sycl::nd_item<2> it) {
            const int t = static_cast<int>(it.get_group(0));
            const int hh = static_cast<int>(it.get_group(1));
            const int tid = static_cast<int>(it.get_local_id(1));
            const int n_t = past + t + 1;
            const int S = (n_t > topk && sel != nullptr) ? topk : n_t;
            float* s = sc + static_cast<size_t>(t) * sc_stride + static_cast<size_t>(hh) * SCS;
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

    // 3. Partial weighted V across all Tn rows (Tn * ng3 WGs x 256 threads)
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> ps(sycl::range<1>(16 * KC3), h);
        h.parallel_for(sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(Tn), static_cast<size_t>(ng3) * 256), sycl::range<2>(1, 256)),
                       [=](sycl::nd_item<2> it) {
            const int t = static_cast<int>(it.get_group(0));
            const int c = static_cast<int>(it.get_group(1));
            const int tid = static_cast<int>(it.get_local_id(1));
            const int n_t = past + t + 1;
            const bool use_sel = (n_t > topk) && (sel != nullptr);
            const int S = use_sel ? topk : n_t;
            const int j0 = c * KC3;
            if (j0 >= S) return;
            const int j1 = sycl::min(S, j0 + KC3);
            const int32_t* selt = use_sel ? (sel + static_cast<size_t>(t) * topk) : nullptr;
            const float* sct = sc + static_cast<size_t>(t) * sc_stride;
            float* partt = part + static_cast<size_t>(t) * part_stride;
            for (int i = tid; i < 16 * KC3; i += 256) {
                const int hh = i / KC3, jj = i % KC3;
                ps[i] = (j0 + jj < S) ? sct[static_cast<size_t>(hh) * SCS + j0 + jj] : 0.f;
            }
            sycl::group_barrier(it.get_group());
            float acc[16];
#pragma unroll
            for (int hh = 0; hh < 16; ++hh) acc[hh] = 0.f;
            for (int jj = 0; jj < j1 - j0; ++jj) {
                const int key = use_sel ? selt[j0 + jj] : j0 + jj;
                const float v = bf16f(V.row(key, 256)[tid]);
#pragma unroll
                for (int hh = 0; hh < 16; ++hh) acc[hh] += ps[hh * KC3 + jj] * v;
            }
#pragma unroll
            for (int hh = 0; hh < 16; ++hh) partt[(static_cast<size_t>(c) * 16 + hh) * 256 + tid] = acc[hh];
        });
    });

    // 4. Final reduction across all Tn rows (Tn * 4096 work-items)
    q.parallel_for(sycl::range<2>(static_cast<size_t>(Tn), 16 * 256), [=](sycl::id<2> id) {
        const int t = static_cast<int>(id[0]);
        const int idx = static_cast<int>(id[1]);
        const int hh = idx / 256, d = idx % 256;
        const int n_t = past + t + 1;
        const int S = (n_t > topk && sel != nullptr) ? topk : n_t;
        const int ng3_t = (S + KC3 - 1) / KC3;
        const float* partt = part + static_cast<size_t>(t) * part_stride;
        float a = 0.f;
        for (int c = 0; c < ng3_t; ++c) a += partt[(static_cast<size_t>(c) * 16 + hh) * 256 + d];
        out[static_cast<size_t>(t) * 4096 + idx] = a;
    });
}

inline void dsa_attn_verify2(sycl::queue& q, const float* qv, const uint16_t* K, const uint16_t* V,
                             const int32_t* sel, int topk, float* out, int past, int Tn, float* sc, float* part) {
    dsa_attn_verify2_impl(q, qv, KvFlatView{K}, KvFlatView{V}, sel, topk, out, past, Tn, sc, part);
}
inline void dsa_attn_verify2_streamed(sycl::queue& q, const float* qv, KvStreamView K, KvStreamView V,
                                      const int32_t* sel, int topk, float* out, int past, int Tn, float* sc, float* part) {
    dsa_attn_verify2_impl(q, qv, K, V, sel, topk, out, past, Tn, sc, part);
}

// ---------------------------------------------------------------------------------------------
// Lightning indexer: scores[t][j] = sum_h relu(qi[t][h] . IK[j]) * wi[t][h]   for j < n_t = past+t+1 (rows are padded to `stride`)
// qi [T][4][128], wi [T][4], IK [ctx][128] BF16
//   - Prefill (T >= 16): SLM-tiled (BT=16 queries x BK=32 keys): loads IK once per 16 queries and qi once per 32 keys!
//   - Decode/Verify (1 <= T < 16): NK=4 key-unrolled across all T rows in one launch (PR #10831 pattern + multi-row IK reuse)!
// Both preserve the EXACT floating-point accumulation order of the original kernel (100% bit-identical).
// ---------------------------------------------------------------------------------------------
template <class View>
inline void dsa_scores_impl(sycl::queue& q, const float* qi, const float* wi, View IK, float* scores, size_t stride, int T, int past) {
    const int nmax = past + T;
    if (T >= 16) {
        constexpr int BT = 16, BK = 32;
        const size_t nk_tiles = (static_cast<size_t>(nmax) + BK - 1) / BK;
        const size_t g1 = nk_tiles * 256;
        const size_t max_t_tiles = std::max<size_t>(1, (1ull << 30) / std::max<size_t>(1, g1));
        const int tb = static_cast<int>(std::min<size_t>(static_cast<size_t>(T), max_t_tiles * BT));
        for (int t0 = 0; t0 < T; t0 += tb) {
            const int tn = std::min(tb, T - t0);
            const size_t nt_tiles = (static_cast<size_t>(tn) + BT - 1) / BT;
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<float, 1> sk(sycl::range<1>(BK * 128), h);
                h.parallel_for(sycl::nd_range<2>(sycl::range<2>(nt_tiles, g1), sycl::range<2>(1, 256)), [=](sycl::nd_item<2> it) NCSY_SG16 {
                    const int wg_t = static_cast<int>(it.get_group(0));
                    const int wg_k = static_cast<int>(it.get_group(1));
                    const int tid = static_cast<int>(it.get_local_id(1));
                    const int t_base = t0 + wg_t * BT;
                    const int j_base = wg_k * BK;
                    if (j_base >= past + sycl::min(t_base + BT, T)) return;

                    // Cooperatively load BK=32 BF16 keys into SLM as F32 once for all 16 queries
                    for (int idx = tid; idx < BK * 128; idx += 256) {
                        const int kk = idx >> 7;
                        const int d = idx & 127;
                        const int gj = j_base + kk;
                        sk[idx] = (gj < nmax) ? bf16f(IK.row(gj, 128)[d]) : 0.f;
                    }
                    sycl::group_barrier(it.get_group());

                    auto sg = it.get_sub_group();
                    const int sgid = tid >> 4;
                    const int l = static_cast<int>(sg.get_local_linear_id());
                    const int t = t_base + sgid;
                    if (t >= T) return;
                    const int valid_k = sycl::min(BK, (past + t + 1) - j_base);
                    if (valid_k <= 0) return;

                    const float* qt = qi + static_cast<size_t>(t) * 512;
                    float q0[8], q1[8], q2[8], q3[8];
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const int d = l + 16 * e;
                        q0[e] = qt[0 * 128 + d];
                        q1[e] = qt[1 * 128 + d];
                        q2[e] = qt[2 * 128 + d];
                        q3[e] = qt[3 * 128 + d];
                    }
                    const float w0 = wi[static_cast<size_t>(t) * 4 + 0];
                    const float w1 = wi[static_cast<size_t>(t) * 4 + 1];
                    const float w2 = wi[static_cast<size_t>(t) * 4 + 2];
                    const float w3 = wi[static_cast<size_t>(t) * 4 + 3];

                    // Register-only coalesced score capture (zero SLM output buffer, zero subgroup SLM race!)
                    float out0 = 0.f, out1 = 0.f;
                    for (int k = 0; k < valid_k; ++k) {
                        const int kb = k * 128;
                        float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const float kv = sk[kb + l + 16 * e];
                            d0 += q0[e] * kv;
                            d1 += q1[e] * kv;
                            d2 += q2[e] * kv;
                            d3 += q3[e] * kv;
                        }
                        d0 = sycl::reduce_over_group(sg, d0, sycl::plus<float>());
                        d1 = sycl::reduce_over_group(sg, d1, sycl::plus<float>());
                        d2 = sycl::reduce_over_group(sg, d2, sycl::plus<float>());
                        d3 = sycl::reduce_over_group(sg, d3, sycl::plus<float>());
                        float tot = 0.f;
                        tot += (d0 > 0.f ? d0 : 0.f) * w0;
                        tot += (d1 > 0.f ? d1 : 0.f) * w1;
                        tot += (d2 > 0.f ? d2 : 0.f) * w2;
                        tot += (d3 > 0.f ? d3 : 0.f) * w3;
                        if (k == l) out0 = tot;
                        if (k == l + 16) out1 = tot;
                    }
                    float* dst = scores + static_cast<size_t>(t) * stride + j_base;
                    if (l < valid_k) dst[l] = out0;
                    if (l + 16 < valid_k) dst[l + 16] = out1;
                });
            });
        }
        return;
    }

    // Small-T path (T = 1..15, decode & verify): load NK=4 keys once and score all T rows (0 IK reload across verify rows!)
    constexpr int NK = 4;
    const size_t g1 = (static_cast<size_t>(nmax) + NK * 4 - 1) / (NK * 4) * 64;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(g1, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const int j = static_cast<int>(it.get_global_id(0) >> 4) * NK;
            const int l = static_cast<int>(sg.get_local_linear_id());
            if (j >= nmax) return;
            float keys[NK][8];
#pragma unroll
            for (int a = 0; a < NK; ++a) {
                const uint16_t* kr = IK.row(sycl::min(j + a, nmax - 1), 128);
#pragma unroll
                for (int e = 0; e < 8; ++e) keys[a][e] = bf16f(kr[l + 16 * e]);
            }
            for (int t = 0; t < T; ++t) {
                const int nt = past + t + 1;
                if (j >= nt) continue;
                const float* qt = qi + static_cast<size_t>(t) * 512;
                float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
#pragma unroll
                for (int hh = 0; hh < 4; ++hh) {
                    float d0 = 0.f, d1 = 0.f, d2 = 0.f, d3 = 0.f;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const float qv = qt[hh * 128 + l + 16 * e];
                        d0 += qv * keys[0][e];
                        d1 += qv * keys[1][e];
                        d2 += qv * keys[2][e];
                        d3 += qv * keys[3][e];
                    }
                    const float w = wi[static_cast<size_t>(t) * 4 + hh];
                    d0 = sycl::reduce_over_group(sg, d0, sycl::plus<float>());
                    d1 = sycl::reduce_over_group(sg, d1, sycl::plus<float>());
                    d2 = sycl::reduce_over_group(sg, d2, sycl::plus<float>());
                    d3 = sycl::reduce_over_group(sg, d3, sycl::plus<float>());
                    s0 += (d0 > 0.f ? d0 : 0.f) * w;
                    s1 += (d1 > 0.f ? d1 : 0.f) * w;
                    s2 += (d2 > 0.f ? d2 : 0.f) * w;
                    s3 += (d3 > 0.f ? d3 : 0.f) * w;
                }
                if (l == 0) {
                    float* dst = scores + static_cast<size_t>(t) * stride + j;
                    if (j + 0 < nt) dst[0] = s0;
                    if (j + 1 < nt) dst[1] = s1;
                    if (j + 2 < nt) dst[2] = s2;
                    if (j + 3 < nt) dst[3] = s3;
                }
            }
        });
    });
}

inline void dsa_scores(sycl::queue& q, const float* qi, const float* wi, const uint16_t* IK, float* scores, size_t stride, int T, int past) {
    dsa_scores_impl(q, qi, wi, KvFlatView{IK}, scores, stride, T, past);
}
inline void dsa_scores_streamed(sycl::queue& q, const float* qi, const float* wi, KvStreamView IK, float* scores, size_t stride, int T, int past) {
    dsa_scores_impl(q, qi, wi, IK, scores, stride, T, past);
}

struct TopkScratch {
    static constexpr int MAX_ROWS = 8;
    static constexpr int BINS = 2048;
    static constexpr int MAX_G = 32;
    uint32_t* hist = nullptr;       // [MAX_ROWS * 2048]
    int32_t* meta = nullptr;        // [MAX_ROWS * 8]: bin0, rem0, cnt_gt0, cnt_eq0, n_eq, thr, rem_final, fallback
    uint32_t* eq_k = nullptr;       // [MAX_ROWS * 2048]
    int32_t* wg_cgt = nullptr;      // [MAX_ROWS * MAX_G]
    int32_t* wg_ceq = nullptr;      // [MAX_ROWS * MAX_G]
    int32_t* wg_gt_off = nullptr;   // [MAX_ROWS * MAX_G]
    int32_t* wg_eq_off = nullptr;   // [MAX_ROWS * MAX_G]
    int32_t* gt_total = nullptr;    // [MAX_ROWS]
    bool valid() const { return hist && meta && eq_k && wg_cgt && wg_ceq && wg_gt_off && wg_eq_off && gt_total; }
};

namespace detail {

inline uint32_t topk_ord_key(float v) {
    const uint32_t b = sycl::bit_cast<uint32_t>(v);
    return (b & 0x80000000u) ? ~b : (b | 0x80000000u);
}

// Parallel 256-thread descending prefix-sum threshold finder over NBINS (1024 or 2048).
// Finds the unique bin `b` (scanning NBINS-1 down to 0) where cum + hist[b] >= target > cum.
// Replaces a 2048-iteration serial tid==0 loop with at most 8 iterations + 1 group scan!
template <int NBINS, typename HistPtr, typename OutPtr, typename Group>
inline void topk_find_bin_desc(Group grp, int tid, HistPtr hist, int target,
                               int32_t& out_bin, int32_t& out_rem, OutPtr s_out) {
    constexpr int C = NBINS / 256;
    const int base = (255 - tid) * C;
    int s = 0;
#pragma unroll
    for (int i = C - 1; i >= 0; --i) s += static_cast<int>(hist[base + i]);
    const int before = sycl::exclusive_scan_over_group(grp, s, sycl::plus<int>());
    if (before < target && before + s >= target) {
        int cum = before;
        int b = base + C - 1;
        for (; b >= base; --b) {
            const int c = static_cast<int>(hist[b]);
            if (cum + c >= target) break;
            cum += c;
        }
        s_out[0] = b;
        s_out[1] = target - cum;
    }
    sycl::group_barrier(grp);
    out_bin = s_out[0];
    out_rem = s_out[1];
    sycl::group_barrier(grp);
}

}  // namespace detail

// Exact deterministic top-k (k = 2048) of scores[t][0..n_t) for tokens with n_t > k.
// Zero bitonic sort: uses 11-bit top pass + SLM-only bit 20..0 refinement + exact contiguous exclusive_scan_over_group scatter!
//   - When T <= 8 && past + T > 2048 && k == 2048 && ts != nullptr: multi-workgroup top-k saturating all 32 Xe2 cores!
//   - Otherwise (prefill T >= 16): fast single-WG 11-bit SLM-refined top-k with exact contiguous scan scatter!
// 100.000% bit-for-bit identical output order to the reference 4-pass radix top-k.
inline void dsa_topk(sycl::queue& q, const float* scores, size_t stride, int32_t* sel, int T, int past, int k,
                     const TopkScratch* ts = nullptr) {
    if (ts && ts->valid() && T >= 1 && T <= TopkScratch::MAX_ROWS && k == 2048 && past + T >= 12288) {
        const int nmax = past + T;
        const int target_g = (nmax >= 16384) ? 32 : 16;
        const int G = std::max(4, std::min(TopkScratch::MAX_G, target_g / T));
        uint32_t* g_hist = ts->hist;
        int32_t* g_meta = ts->meta;
        uint32_t* g_eq_k = ts->eq_k;
        int32_t* g_wg_cgt = ts->wg_cgt;
        int32_t* g_wg_ceq = ts->wg_ceq;
        int32_t* g_wg_gt_off = ts->wg_gt_off;
        int32_t* g_wg_eq_off = ts->wg_eq_off;
        int32_t* g_gt_total = ts->gt_total;

        // Pass 0a: Zero per-row histograms and metadata
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T) * 256, 256), [=](sycl::nd_item<1> it) {
                const int t = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_id(0));
                for (int b = tid; b < 2048; b += 256) g_hist[t * 2048 + b] = 0u;
                if (tid < 8) g_meta[t * 8 + tid] = 0;
            });
        });

        // Pass 0b: Multi-WG 11-bit top histogram over scores[t][0..n)
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<uint32_t, 1> lh(sycl::range<1>(2048), h);
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T * G) * 256, 256), [=](sycl::nd_item<1> it) {
                const int wg = static_cast<int>(it.get_group(0));
                const int t = wg / G;
                const int g = wg % G;
                const int tid = static_cast<int>(it.get_local_id(0));
                const int n = past + t + 1;
                if (n <= k) return;
                for (int b = tid; b < 2048; b += 256) lh[b] = 0u;
                sycl::group_barrier(it.get_group());
                const int seg = (n + G - 1) / G;
                const int j0 = g * seg, j1 = sycl::min(n, j0 + seg);
                const float* sc = scores + static_cast<size_t>(t) * stride;
                for (int j = j0 + tid; j < j1; j += 256) {
                    const uint32_t b = detail::topk_ord_key(sc[j]) >> 21;
                    sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space>(lh[b]).fetch_add(1u);
                }
                sycl::group_barrier(it.get_group());
                for (int b = tid; b < 2048; b += 256) {
                    const uint32_t c = lh[b];
                    if (c) {
                        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                         sycl::access::address_space::global_space>(g_hist[t * 2048 + b]).fetch_add(c);
                    }
                }
            });
        });

        // Pass 0c: Parallel 256-thread resolve of bin0, rem0, cnt_gt0, cnt_eq0
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<int32_t, 1> sout(sycl::range<1>(2), h);
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T) * 256, 256), [=](sycl::nd_item<1> it) {
                const int t = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_id(0));
                const int n = past + t + 1;
                if (n <= k) return;
                int32_t bin0 = 0, rem0 = 0;
                detail::topk_find_bin_desc<2048>(it.get_group(), tid, g_hist + t * 2048, k, bin0, rem0, sout);
                if (tid == 0) {
                    const int cnt_gt0 = k - rem0;
                    const int cnt_eq0 = static_cast<int>(g_hist[t * 2048 + bin0]);
                    g_meta[t * 8 + 0] = bin0;
                    g_meta[t * 8 + 1] = rem0;
                    g_meta[t * 8 + 2] = cnt_gt0;
                    g_meta[t * 8 + 3] = cnt_eq0;
                    g_meta[t * 8 + 4] = 0;
                    g_meta[t * 8 + 7] = (cnt_eq0 > 2048) ? 1 : 0;
                }
            });
        });

        // Pass 1: Multi-WG gather of ONLY == bin0 keys (<= 2048 uint32s)
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T * G) * 256, 256), [=](sycl::nd_item<1> it) {
                const int wg = static_cast<int>(it.get_group(0));
                const int t = wg / G;
                const int g = wg % G;
                const int tid = static_cast<int>(it.get_local_id(0));
                const int n = past + t + 1;
                if (n <= k || g_meta[t * 8 + 7] != 0) return;
                const uint32_t bin0 = static_cast<uint32_t>(g_meta[t * 8 + 0]);
                const int seg = (n + G - 1) / G;
                const int j0 = g * seg, j1 = sycl::min(n, j0 + seg);
                const float* sc = scores + static_cast<size_t>(t) * stride;
                for (int j = j0 + tid; j < j1; j += 256) {
                    const uint32_t kk = detail::topk_ord_key(sc[j]);
                    if ((kk >> 21) == bin0) {
                        const int p = sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                                                       sycl::access::address_space::global_space>(g_meta[t * 8 + 4]).fetch_add(1);
                        g_eq_k[t * 2048 + p] = kk;
                    }
                }
            });
        });

        // Pass 2: Per-row SLM-only refinement of bits 20..0 -> exact (thr, rem_final) (with exact fallback if cnt_eq0 > 2048)
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<int32_t, 1> shist(sycl::range<1>(2048), h);
            sycl::local_accessor<uint32_t, 1> seqk(sycl::range<1>(2048), h);
            sycl::local_accessor<int32_t, 1> misc(sycl::range<1>(4), h);
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T) * 256, 256), [=](sycl::nd_item<1> it) {
                const int t = static_cast<int>(it.get_group(0));
                const int tid = static_cast<int>(it.get_local_id(0));
                const int n = past + t + 1;
                if (n <= k) return;
                const uint32_t bin0 = static_cast<uint32_t>(g_meta[t * 8 + 0]);
                const int rem0 = g_meta[t * 8 + 1];
                if (g_meta[t * 8 + 7] == 0) {
                    const int cnt_eq0 = g_meta[t * 8 + 3];
                    for (int i = tid; i < cnt_eq0; i += 256) seqk[i] = g_eq_k[t * 2048 + i];
                    for (int b = tid; b < 2048; b += 256) shist[b] = 0;
                    sycl::group_barrier(it.get_group());
                    for (int i = tid; i < cnt_eq0; i += 256) {
                        const uint32_t b = (seqk[i] >> 10) & 2047u;
                        sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                         sycl::access::address_space::local_space>(shist[b]).fetch_add(1);
                    }
                    sycl::group_barrier(it.get_group());
                    int32_t b1 = 0, rem1 = 0;
                    detail::topk_find_bin_desc<2048>(it.get_group(), tid, shist, rem0, b1, rem1, misc);
                    const uint32_t pfx1 = (bin0 << 21) | (static_cast<uint32_t>(b1) << 10);
                    for (int b = tid; b < 1024; b += 256) shist[b] = 0;
                    sycl::group_barrier(it.get_group());
                    for (int i = tid; i < cnt_eq0; i += 256) {
                        if ((seqk[i] & 0xFFFFFC00u) == pfx1) {
                            const uint32_t b = seqk[i] & 1023u;
                            sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                             sycl::access::address_space::local_space>(shist[b]).fetch_add(1);
                        }
                    }
                    sycl::group_barrier(it.get_group());
                    int32_t b2 = 0, rem2 = 0;
                    detail::topk_find_bin_desc<1024>(it.get_group(), tid, shist, rem1, b2, rem2, misc);
                    if (tid == 0) {
                        g_meta[t * 8 + 5] = static_cast<int32_t>(pfx1 | static_cast<uint32_t>(b2));
                        g_meta[t * 8 + 6] = rem2;
                    }
                } else {
                    // Exact fallback on global scores for degenerate > 2048 tie in bin0
                    const float* sc = scores + static_cast<size_t>(t) * stride;
                    uint32_t prefix = bin0 << 21, pmask = 0xFFE00000u;
                    int remaining = rem0;
                    const int shifts[2] = {10, 0};
                    const int nbins[2] = {2048, 1024};
                    const uint32_t masks[2] = {2047u, 1023u};
                    for (int pass = 0; pass < 2; ++pass) {
                        const int nb = nbins[pass], sh = shifts[pass];
                        const uint32_t mk = masks[pass];
                        for (int b = tid; b < nb; b += 256) shist[b] = 0;
                        sycl::group_barrier(it.get_group());
                        for (int j = tid; j < n; j += 256) {
                            const uint32_t kk = detail::topk_ord_key(sc[j]);
                            if ((kk & pmask) == prefix) {
                                sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                                 sycl::access::address_space::local_space>(shist[(kk >> sh) & mk]).fetch_add(1);
                            }
                        }
                        sycl::group_barrier(it.get_group());
                        if (tid == 0) {
                            int cum = 0, bin = nb - 1;
                            for (; bin >= 0; --bin) { if (cum + shist[bin] >= remaining) break; cum += shist[bin]; }
                            misc[0] = bin;
                            misc[1] = remaining - cum;
                        }
                        sycl::group_barrier(it.get_group());
                        prefix |= static_cast<uint32_t>(misc[0]) << sh;
                        pmask |= mk << sh;
                        remaining = misc[1];
                        sycl::group_barrier(it.get_group());
                    }
                    if (tid == 0) {
                        g_meta[t * 8 + 5] = static_cast<int32_t>(prefix);
                        g_meta[t * 8 + 6] = remaining;
                    }
                }
            });
        });

        // Pass 3: Multi-WG count of (gt, eq) per contiguous slice
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T * G) * 256, 256), [=](sycl::nd_item<1> it) {
                const int wg = static_cast<int>(it.get_group(0));
                const int t = wg / G;
                const int g = wg % G;
                const int tid = static_cast<int>(it.get_local_id(0));
                const int n = past + t + 1;
                if (n <= k) return;
                const uint32_t thr = static_cast<uint32_t>(g_meta[t * 8 + 5]);
                const int seg = (n + G - 1) / G;
                const int g0 = g * seg, g1 = sycl::min(n, g0 + seg);
                const float* sc = scores + static_cast<size_t>(t) * stride;
                int cgt = 0, ceq = 0;
                for (int j = g0 + tid; j < g1; j += 256) {
                    const uint32_t kk = detail::topk_ord_key(sc[j]);
                    cgt += (kk > thr);
                    ceq += (kk == thr);
                }
                const int wgt = sycl::reduce_over_group(it.get_group(), cgt, sycl::plus<int>());
                const int weq = sycl::reduce_over_group(it.get_group(), ceq, sycl::plus<int>());
                if (tid == 0) {
                    g_wg_cgt[t * TopkScratch::MAX_G + g] = wgt;
                    g_wg_ceq[t * TopkScratch::MAX_G + g] = weq;
                }
            });
        });

        // Pass 4: Prefix sum over G <= 32 slices per row
        q.parallel_for(sycl::range<1>(static_cast<size_t>(T)), [=](sycl::id<1> id) {
            const int t = static_cast<int>(id[0]);
            const int n = past + t + 1;
            if (n <= k) return;
            int sgt = 0, seq = 0;
            for (int g = 0; g < G; ++g) {
                g_wg_gt_off[t * TopkScratch::MAX_G + g] = sgt;
                g_wg_eq_off[t * TopkScratch::MAX_G + g] = seq;
                sgt += g_wg_cgt[t * TopkScratch::MAX_G + g];
                seq += g_wg_ceq[t * TopkScratch::MAX_G + g];
            }
            g_gt_total[t] = sgt;
        });

        // Pass 5: Multi-WG exact ascending-index 100%-coalesced single-pass scatter into sel[t][0..k-1]
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T * G) * 256, 256), [=](sycl::nd_item<1> it) {
                const int wg = static_cast<int>(it.get_group(0));
                const int t = wg / G;
                const int g = wg % G;
                const int tid = static_cast<int>(it.get_local_id(0));
                const int n = past + t + 1;
                if (n <= k) return;
                if (g_wg_cgt[t * TopkScratch::MAX_G + g] == 0 && g_wg_ceq[t * TopkScratch::MAX_G + g] == 0) return;
                const uint32_t thr = static_cast<uint32_t>(g_meta[t * 8 + 5]);
                const int remaining = g_meta[t * 8 + 6];
                const int seg = (n + G - 1) / G;
                const int g0 = g * seg, g1 = sycl::min(n, g0 + seg);
                const float* sc = scores + static_cast<size_t>(t) * stride;
                const int gt_tot = g_gt_total[t];
                int pg = g_wg_gt_off[t * TopkScratch::MAX_G + g];
                int pe = g_wg_eq_off[t * TopkScratch::MAX_G + g];
                int32_t* o = sel + static_cast<size_t>(t) * k;
                for (int base = g0; base < g1; base += 256) {
                    const int j = base + tid;
                    uint32_t is_gt = 0u, is_eq = 0u;
                    if (j < g1) {
                        const uint32_t kk = detail::topk_ord_key(sc[j]);
                        is_gt = (kk > thr) ? 1u : 0u;
                        is_eq = (kk == thr) ? 1u : 0u;
                    }
                    const uint32_t pk = (is_gt << 16) | is_eq;
                    const uint32_t off = sycl::exclusive_scan_over_group(it.get_group(), pk, sycl::plus<uint32_t>());
                    const uint32_t tot = sycl::group_broadcast(it.get_group(), off + pk, 255);
                    if (is_gt) o[pg + static_cast<int>(off >> 16)] = j;
                    else if (is_eq) {
                        const int epos = pe + static_cast<int>(off & 0xFFFFu);
                        if (epos < remaining) o[gt_tot + epos] = j;
                    }
                    pg += static_cast<int>(tot >> 16);
                    pe += static_cast<int>(tot & 0xFFFFu);
                }
            });
        });
        return;
    }

    // Single-WG 11-bit SLM-refined top-k + parallel 256-thread bin search + 100%-coalesced single-pass scatter
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<int32_t, 1> shist(sycl::range<1>(2048), h);
        sycl::local_accessor<uint32_t, 1> seqk(sycl::range<1>(2048), h);
        sycl::local_accessor<int32_t, 1> misc(sycl::range<1>(8), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T) * 256, 256), [=](sycl::nd_item<1> it) {
            const int t = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));
            const int n = past + t + 1;
            if (n <= k) return;
            const float* sc = scores + static_cast<size_t>(t) * stride;
            int32_t* o = sel + static_cast<size_t>(t) * k;

            // Pass 0: 11-bit top histogram (2048 bins) + 256-thread parallel bin search
            for (int b = tid; b < 2048; b += 256) shist[b] = 0;
            if (tid == 0) misc[3] = 0;
            sycl::group_barrier(it.get_group());
            for (int j = tid; j < n; j += 256) {
                const uint32_t b = detail::topk_ord_key(sc[j]) >> 21;
                sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                 sycl::access::address_space::local_space>(shist[b]).fetch_add(1);
            }
            sycl::group_barrier(it.get_group());
            int32_t bin0_i = 0, rem0 = 0;
            detail::topk_find_bin_desc<2048>(it.get_group(), tid, shist, k, bin0_i, rem0, misc);
            const uint32_t bin0 = static_cast<uint32_t>(bin0_i);
            const int cnt_eq0 = shist[bin0];
            sycl::group_barrier(it.get_group());  // MUST finish reading shist[bin0] before else branch zeroes shist[]!

            uint32_t thr = 0u;
            int remaining = rem0;
            if (cnt_eq0 <= 2048) {
                // Gather only == bin0 keys into SLM, then finish bits 20..0 purely in SLM (0 global reads!)
                for (int j = tid; j < n; j += 256) {
                    const uint32_t kk = detail::topk_ord_key(sc[j]);
                    if ((kk >> 21) == bin0) {
                        const int p = sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                                       sycl::access::address_space::local_space>(misc[3]).fetch_add(1);
                        seqk[p] = kk;
                    }
                }
                sycl::group_barrier(it.get_group());
                for (int b = tid; b < 2048; b += 256) shist[b] = 0;
                sycl::group_barrier(it.get_group());
                for (int i = tid; i < cnt_eq0; i += 256) {
                    const uint32_t b = (seqk[i] >> 10) & 2047u;
                    sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                     sycl::access::address_space::local_space>(shist[b]).fetch_add(1);
                }
                sycl::group_barrier(it.get_group());
                int32_t b1 = 0, rem1 = 0;
                detail::topk_find_bin_desc<2048>(it.get_group(), tid, shist, rem0, b1, rem1, misc);
                const uint32_t pfx1 = (bin0 << 21) | (static_cast<uint32_t>(b1) << 10);
                for (int b = tid; b < 1024; b += 256) shist[b] = 0;
                sycl::group_barrier(it.get_group());
                for (int i = tid; i < cnt_eq0; i += 256) {
                    if ((seqk[i] & 0xFFFFFC00u) == pfx1) {
                        const uint32_t b = seqk[i] & 1023u;
                        sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                         sycl::access::address_space::local_space>(shist[b]).fetch_add(1);
                    }
                }
                sycl::group_barrier(it.get_group());
                int32_t b2 = 0, rem2 = 0;
                detail::topk_find_bin_desc<1024>(it.get_group(), tid, shist, rem1, b2, rem2, misc);
                thr = pfx1 | static_cast<uint32_t>(b2);
                remaining = rem2;
            } else {
                // Exact fallback when > 2048 elements share top 11 bits
                uint32_t prefix = bin0 << 21, pmask = 0xFFE00000u;
                const int shifts[2] = {10, 0};
                const int nbins[2] = {2048, 1024};
                const uint32_t masks[2] = {2047u, 1023u};
                for (int pass = 0; pass < 2; ++pass) {
                    const int nb = nbins[pass], sh = shifts[pass];
                    const uint32_t mk = masks[pass];
                    for (int b = tid; b < nb; b += 256) shist[b] = 0;
                    sycl::group_barrier(it.get_group());
                    for (int j = tid; j < n; j += 256) {
                        const uint32_t kk = detail::topk_ord_key(sc[j]);
                        if ((kk & pmask) == prefix) {
                            sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                             sycl::access::address_space::local_space>(shist[(kk >> sh) & mk]).fetch_add(1);
                        }
                    }
                    sycl::group_barrier(it.get_group());
                    int32_t bin = 0, rem_next = 0;
                    if (nb == 2048) detail::topk_find_bin_desc<2048>(it.get_group(), tid, shist, remaining, bin, rem_next, misc);
                    else            detail::topk_find_bin_desc<1024>(it.get_group(), tid, shist, remaining, bin, rem_next, misc);
                    prefix |= static_cast<uint32_t>(bin) << sh;
                    pmask |= mk << sh;
                    remaining = rem_next;
                    sycl::group_barrier(it.get_group());
                }
                thr = prefix;
            }

            // Exact ascending-index 100%-coalesced single-pass scatter (gt_total == k - remaining!)
            const int gt_total = k - remaining;
            int pg = 0, pe = 0;
            for (int base = 0; base < n; base += 256) {
                const int j = base + tid;
                uint32_t is_gt = 0u, is_eq = 0u;
                if (j < n) {
                    const uint32_t kk = detail::topk_ord_key(sc[j]);
                    is_gt = (kk > thr) ? 1u : 0u;
                    is_eq = (kk == thr) ? 1u : 0u;
                }
                const uint32_t pk = (is_gt << 16) | is_eq;
                const uint32_t off = sycl::exclusive_scan_over_group(it.get_group(), pk, sycl::plus<uint32_t>());
                const uint32_t tot = sycl::group_broadcast(it.get_group(), off + pk, 255);
                if (is_gt) o[pg + static_cast<int>(off >> 16)] = j;
                else if (is_eq) {
                    const int epos = pe + static_cast<int>(off & 0xFFFFu);
                    if (epos < remaining) o[gt_total + epos] = j;
                }
                pg += static_cast<int>(tot >> 16);
                pe += static_cast<int>(tot & 0xFFFFu);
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
