// ncsy: ncsy_kernels.hpp
#pragma once
#include "ncsy_kernels_part01.cuh"
#include "ncsy_kernels_part02.cuh"
#include "ncsy_kernels_part03.cuh"
// ---------------------------------------------------------------------------------------------
inline void dsa_scores(sycl::queue& q, const float* qi, const float* wi, const float* IK, float* scores, size_t stride, int T, int past) {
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
                const float* kr = IK + static_cast<size_t>(j) * 128;
                float k8[8];
                for (int e = 0; e < 8; ++e) k8[e] = kr[l + 16 * e];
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
