// ncsy: ncsy_kernels_part03.cuh - part 03 of the ncsy_kernels split
// ---------------------------------------------------------------------------------------------
inline void wide_read_rms(sycl::queue& q, const float* st, float a0, float a1, float a2, const float* nw, float* out, int T, int D, float eps) {
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(16), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T) * 256, 256), [=](sycl::nd_item<1> it) NCSY_SG16 {
            const int t = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));
            const float* s0 = st + static_cast<size_t>(t) * 3 * D;
            float ss = 0.f;
            for (int d = tid; d < D; d += 256) {
                const float m = a0 * s0[d] + a1 * s0[D + d] + a2 * s0[2 * D + d];
                ss += m * m;
            }
            auto sg = it.get_sub_group();
            ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
            if (sg.get_local_linear_id() == 0) red[tid >> 4] = ss;
            sycl::group_barrier(it.get_group());
            float tot = 0.f;
            for (int i = 0; i < 16; ++i) tot += red[i];
            const float inv = sycl::rsqrt(tot / static_cast<float>(D) + eps);
            for (int d = tid; d < D; d += 256) {
                const float m = a0 * s0[d] + a1 * s0[D + d] + a2 * s0[2 * D + d];
                out[static_cast<size_t>(t) * D + d] = m * inv * (nw ? nw[d] : 1.0f);
            }
        });
    });
}

// plain RMSNorm of rows (one group per row): out = x * rsqrt(mean(x^2)+eps) * w
inline void rms_rows(sycl::queue& q, const float* x, const float* w, float* out, int T, int D, float eps) {
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(16), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T) * 256, 256), [=](sycl::nd_item<1> it) NCSY_SG16 {
            const int t = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));
            const float* xr = x + static_cast<size_t>(t) * D;
            float ss = 0.f;
            for (int d = tid; d < D; d += 256) ss += xr[d] * xr[d];
            auto sg = it.get_sub_group();
            ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
            if (sg.get_local_linear_id() == 0) red[tid >> 4] = ss;
            sycl::group_barrier(it.get_group());
            float tot = 0.f;
            for (int i = 0; i < 16; ++i) tot += red[i];
            const float inv = sycl::rsqrt(tot / static_cast<float>(D) + eps);
            for (int d = tid; d < D; d += 256) out[static_cast<size_t>(t) * D + d] = xr[d] * inv * (w ? w[d] : 1.0f);
        });
    });
}

// LayerNorm of rows (one group per row, D <= 4096): out = (x-mu)/sqrt(var+eps)*w + b
inline void layernorm_rows(sycl::queue& q, const float* x, const float* w, const float* b, float* out, int T, int D, float eps) {
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(32), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T) * 256, 256), [=](sycl::nd_item<1> it) NCSY_SG16 {
            const int t = static_cast<int>(it.get_group(0));
            const int tid = static_cast<int>(it.get_local_id(0));
            const float* xr = x + static_cast<size_t>(t) * D;
            auto sg = it.get_sub_group();
            float s = 0.f;
            for (int d = tid; d < D; d += 256) s += xr[d];
            s = sycl::reduce_over_group(sg, s, sycl::plus<float>());
            if (sg.get_local_linear_id() == 0) red[tid >> 4] = s;
            sycl::group_barrier(it.get_group());
            float tot = 0.f;
            for (int i = 0; i < 16; ++i) tot += red[i];
            const float mu = tot / static_cast<float>(D);
            float v = 0.f;
            for (int d = tid; d < D; d += 256) { const float c = xr[d] - mu; v += c * c; }
            v = sycl::reduce_over_group(sg, v, sycl::plus<float>());
            if (sg.get_local_linear_id() == 0) red[16 + (tid >> 4)] = v;
            sycl::group_barrier(it.get_group());
            float tv = 0.f;
            for (int i = 0; i < 16; ++i) tv += red[16 + i];
            const float inv = sycl::rsqrt(tv / static_cast<float>(D) + eps);
            for (int d = tid; d < D; d += 256) out[static_cast<size_t>(t) * D + d] = (xr[d] - mu) * inv * w[d] + b[d];
        });
    });
}

// st_out[t][s][d] = g[s]*st_pre[t][s][d] + w[s]*upd[t][d]
inline void wide_write(sycl::queue& q, const float* pre, const float* upd, float* out, float w0, float w1, float w2, float g0, float g1, float g2, int T, int D) {
    const size_t n = static_cast<size_t>(T) * D;
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
        const size_t i = id[0];
        const size_t t = i / D, d = i % D;
        const float u = upd[i];
        const size_t b = t * 3 * D + d;
        out[b] = g0 * pre[b] + w0 * u;
        out[b + D] = g1 * pre[b + D] + w1 * u;
        out[b + 2 * D] = g2 * pre[b + 2 * D] + w2 * u;
    });
}

inline void relu2(sycl::queue& q, float* x, size_t n) {
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
        const float v = x[id[0]];
        const float c = 16.0f * sycl::tanh(v * (1.0f / 16.0f));
        const float r = c > 0.f ? c : 0.f;
        x[id[0]] = r * r;
    });
}

inline void scale_inplace(sycl::queue& q, float* a, size_t n, float s) {
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) { a[id[0]] *= s; });
}

inline void add_out(sycl::queue& q, float* o, const float* a, const float* b, size_t n) {
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) { o[id[0]] = a[id[0]] + b[id[0]]; });
}

inline void add_inplace(sycl::queue& q, float* a, const float* b, size_t n) {
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) { a[id[0]] += b[id[0]]; });
}

// st[t][s][d] = embedding row (decoded from codec, FWHT applied by the caller) copied into the 3 streams
inline void spread3(sycl::queue& q, const float* emb, float* st, int T, int D) {
    const size_t n = static_cast<size_t>(T) * D;
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
        const size_t t = id[0] / D, d = id[0] % D;
        const float v = emb[id[0]];
        const size_t b = t * 3 * D + d;
        st[b] = v; st[b + D] = v; st[b + 2 * D] = v;
    });
}

// embedding rows: out[t][k] = decode(W[ids[t]][k]) (superblock codecs and BF16); the caller applies fwht128 afterwards
template <int CODE>
inline void embed_code(sycl::queue& q, const uint8_t* W, const int32_t* ids, float* out, int T, int K, const uint8_t* e8p) {
    const size_t n = static_cast<size_t>(T) * K;
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
        const int t = static_cast<int>(id[0] / K), k = static_cast<int>(id[0] % K);
        const size_t row = static_cast<size_t>(ids[t]);
        if constexpr (CODE >= 2 && CODE <= 8) {
            constexpr int BS = (CODE == 2) ? 70 : (CODE == 3) ? 102 : (CODE == 4) ? 134 : (CODE == 5) ? 166 : (CODE == 6) ? 198 : (CODE == 7) ? 70 : 262;
            const int nsb = K >> 8;
            const uint8_t* bp = W + (row * nsb + (k >> 8)) * BS;
            const int tt = k & 255;
            const float eff = rd_half(bp) * (div255(bp[2 + (tt >> 6)]));
            out[id[0]] = sb_weight<CODE>(bp + 6, tt, eff, e8p);
        } else {
            out[id[0]] = bf16f(reinterpret_cast<const uint16_t*>(W)[row * K + k]);
        }
    });
}
inline void embed_rows(sycl::queue& q, int code, const uint8_t* W, const int32_t* ids, float* out, int T, int K, const uint8_t* e8p) {
    switch (code) {
        case C_S8K: embed_code<C_S8K>(q, W, ids, out, T, K, e8p); break;
        case C_S6K: embed_code<C_S6K>(q, W, ids, out, T, K, e8p); break;
        case C_S5K: embed_code<C_S5K>(q, W, ids, out, T, K, e8p); break;
        case C_S4K: embed_code<C_S4K>(q, W, ids, out, T, K, e8p); break;
        case C_S3K: embed_code<C_S3K>(q, W, ids, out, T, K, e8p); break;
        case C_E8P: embed_code<C_E8P>(q, W, ids, out, T, K, e8p); break;
        default: embed_code<C_BF16>(q, W, ids, out, T, K, e8p); break;
    }
}

// ---------------------------------------------------------------------------------------------
// Gated DeltaProduct (P=3) mixer pieces
// ---------------------------------------------------------------------------------------------
// proj [T, 18528]; conv state prev [3][16896]; co[T][16896] = silu(sum_j full[t+j][c] * wc[c][j]); then prev <- last 3 rows
inline void gdp_conv(sycl::queue& q, const float* proj, int proj_stride, float* prev, const uint16_t* wc_bf16, float* co, int T, int C) {
    if (T == 1) {  // decode: the conv output and the state shift in one launch (channel c only touches column c of the state)
        q.parallel_for(sycl::range<1>(static_cast<size_t>(C)), [=](sycl::id<1> id) {
            const int c = static_cast<int>(id[0]);
            const float p0 = prev[c], p1 = prev[static_cast<size_t>(C) + c], p2 = prev[2 * static_cast<size_t>(C) + c], x = proj[c];
            const float acc = p0 * bf16f(wc_bf16[static_cast<size_t>(c) * 4 + 0]) + p1 * bf16f(wc_bf16[static_cast<size_t>(c) * 4 + 1]) + p2 * bf16f(wc_bf16[static_cast<size_t>(c) * 4 + 2]) +
                              x * bf16f(wc_bf16[static_cast<size_t>(c) * 4 + 3]);
            co[c] = acc / (1.0f + sycl::exp(-acc));
            prev[c] = p1;
            prev[static_cast<size_t>(C) + c] = p2;
            prev[2 * static_cast<size_t>(C) + c] = x;
        });
        return;
    }
    const size_t n = static_cast<size_t>(T) * C;
    q.parallel_for(sycl::range<1>(n), [=](sycl::id<1> id) {
        const int t = static_cast<int>(id[0] / C), c = static_cast<int>(id[0] % C);
        float acc = 0.f;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int r = t + j;  // row of full = concat(prev(3), proj(T))
            const float v = (r < 3) ? prev[static_cast<size_t>(r) * C + c] : proj[static_cast<size_t>(r - 3) * proj_stride + c];
            acc += v * bf16f(wc_bf16[static_cast<size_t>(c) * 4 + j]);
        }
        co[id[0]] = acc / (1.0f + sycl::exp(-acc));
    });
    q.parallel_for(sycl::range<1>(static_cast<size_t>(C)), [=](sycl::id<1> id) {
        const int c = static_cast<int>(id[0]);
        float nv[3];
        for (int r = 0; r < 3; ++r) {
            const int fr = T + r;
            nv[r] = (fr < 3) ? prev[static_cast<size_t>(fr) * C + c] : proj[static_cast<size_t>(fr - 3) * proj_stride + c];
        }
        for (int r = 0; r < 3; ++r) prev[static_cast<size_t>(r) * C + c] = nv[r];
    });
}

// per (t, vector of 128): normalize q (24x128, scale 128^-0.5) and k (24x3x128); beta, decay per (t,h)
inline void gdp_prep(sycl::queue& q, const float* co, const float* proj, int proj_stride, const float* Alog, const float* dtb, float* qn, float* kn, float* beta, float* decay, int T) {
    // 24 q vectors + 72 k vectors per token, one sub-group each
    const size_t nvec = static_cast<size_t>(T) * 96;
    if (T == 1) {  // decode: the beta / decay values ride on 6 extra sub-groups of the same launch
        const size_t gsz1 = ((nvec + 6) * 16 + 63) / 64 * 64;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::nd_range<1>(gsz1, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
                auto sg = it.get_sub_group();
                const size_t v = it.get_global_id(0) >> 4;
                const int l = static_cast<int>(sg.get_local_linear_id());
                if (v >= nvec) {
                    const int i = static_cast<int>(v - nvec) * 16 + l;  // 0..95: 72 betas then 24 decays
                    if (v >= nvec + 6) return;
                    if (i < 72) {
                        beta[i] = 1.0f / (1.0f + sycl::exp(-proj[18456 + i]));
                    } else {
                        const int r = i - 72;
                        const float a = proj[18432 + r] + dtb[r];
                        const float sp = a > 20.f ? a : sycl::log1p(sycl::exp(sycl::fmin(a, 20.f)));
                        decay[r] = sycl::exp(-sycl::exp(Alog[r]) * sp);
                    }
                    return;
                }
                const int r = static_cast<int>(v);
                const float* src = (r < 24) ? co + r * 128 : co + 3072 + (r - 24) * 128;
                float x[8];
                float ss = 0.f;
                for (int e = 0; e < 8; ++e) { x[e] = src[l + 16 * e]; ss += x[e] * x[e]; }
                ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
                float sc = sycl::rsqrt(ss + 1e-6f);
                float* dst;
                if (r < 24) { sc *= 0.08838834764831845f; dst = qn + r * 128; }
                else dst = kn + (r - 24) * 128;
                for (int e = 0; e < 8; ++e) dst[l + 16 * e] = x[e] * sc;
            });
        });
        return;
    }
    const size_t gsz = (nvec * 16 + 63) / 64 * 64;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gsz, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const size_t v = it.get_global_id(0) >> 4;
            const int l = static_cast<int>(sg.get_local_linear_id());
            if (v >= nvec) return;
            const int t = static_cast<int>(v / 96), r = static_cast<int>(v % 96);
            const float* src = (r < 24) ? co + static_cast<size_t>(t) * 16896 + r * 128 : co + static_cast<size_t>(t) * 16896 + 3072 + (r - 24) * 128;
            float x[8];
            float ss = 0.f;
            for (int e = 0; e < 8; ++e) { x[e] = src[l + 16 * e]; ss += x[e] * x[e]; }
            ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
            float sc = sycl::rsqrt(ss + 1e-6f);
            float* dst;
            if (r < 24) { sc *= 0.08838834764831845f; dst = qn + (static_cast<size_t>(t) * 24 + r) * 128; }
            else dst = kn + (static_cast<size_t>(t) * 72 + (r - 24)) * 128;
            for (int e = 0; e < 8; ++e) dst[l + 16 * e] = x[e] * sc;
        });
    });
    q.parallel_for(sycl::range<1>(static_cast<size_t>(T) * 72), [=](sycl::id<1> id) {
        const int t = static_cast<int>(id[0] / 72), r = static_cast<int>(id[0] % 72);
        const float b = proj[static_cast<size_t>(t) * proj_stride + 18456 + r];
        beta[id[0]] = 1.0f / (1.0f + sycl::exp(-b));
        if (r < 24) {
            const float a = proj[static_cast<size_t>(t) * proj_stride + 18432 + r] + dtb[r];
            const float sp = a > 20.f ? a : sycl::log1p(sycl::exp(sycl::fmin(a, 20.f)));
            decay[static_cast<size_t>(t) * 24 + r] = sycl::exp(-sycl::exp(Alog[r]) * sp);
        }
    });
}

// the row-decoupled recurrence: one sub-group per (head, v-row); state row S[h][v][0..127] lives in registers across all T tokens.
// v values: co[t][12288 + (h*3+p)*64 + v]; output out[t][h][v]
inline void gdp_scan(sycl::queue& q, float* S, const float* qn, const float* kn, const float* co, const float* beta, const float* decay, float* out, int T) {
    const size_t nrow = 24 * 64;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(nrow * 16, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const int row = static_cast<int>(it.get_global_id(0) >> 4);
            const int l = static_cast<int>(sg.get_local_linear_id());
            const int hh = row >> 6, v = row & 63;
            float s[8];
            float* Sr = S + static_cast<size_t>(row) * 128;
            for (int e = 0; e < 8; ++e) s[e] = Sr[l + 16 * e];
            for (int t = 0; t < T; ++t) {
                const float dc = decay[static_cast<size_t>(t) * 24 + hh];
                for (int e = 0; e < 8; ++e) s[e] *= dc;
                const float* kt = kn + (static_cast<size_t>(t) * 72 + hh * 3) * 128;
#pragma unroll
                for (int p = 0; p < 3; ++p) {
                    float pred = 0.f;
                    for (int e = 0; e < 8; ++e) pred += s[e] * kt[p * 128 + l + 16 * e];
                    pred = sycl::reduce_over_group(sg, pred, sycl::plus<float>());
                    const float vp = co[static_cast<size_t>(t) * 16896 + 12288 + (hh * 3 + p) * 64 + v];
                    const float bt = beta[static_cast<size_t>(t) * 72 + hh * 3 + p];
                    const float dlt = (vp - pred) * bt;
                    for (int e = 0; e < 8; ++e) s[e] += dlt * kt[p * 128 + l + 16 * e];
                }
                const float* qt = qn + (static_cast<size_t>(t) * 24 + hh) * 128;
                float o = 0.f;
                for (int e = 0; e < 8; ++e) o += s[e] * qt[l + 16 * e];
                o = sycl::reduce_over_group(sg, o, sycl::plus<float>());
                if (l == 0) out[(static_cast<size_t>(t) * 24 + hh) * 64 + v] = o;
            }
            for (int e = 0; e < 8; ++e) Sr[l + 16 * e] = s[e];
        });
    });
}

// u[t][h*64+v] = rms64(out[t][h][:] * silu(z)) * o_norm ; z = proj[t][16896 + h*64+v]
inline void gdp_post(sycl::queue& q, const float* out, const float* proj, int proj_stride, const float* onorm, float* u, int T) {
    const size_t nvec = static_cast<size_t>(T) * 24;
    const size_t gsz = (nvec * 16 + 63) / 64 * 64;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gsz, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const size_t v = it.get_global_id(0) >> 4;
            const int l = static_cast<int>(sg.get_local_linear_id());
            if (v >= nvec) return;
            const int t = static_cast<int>(v / 24), hh = static_cast<int>(v % 24);
            float x[4];
            float ss = 0.f;
            for (int e = 0; e < 4; ++e) {
                const int d = l + 16 * e;
                const float z = proj[static_cast<size_t>(t) * proj_stride + 16896 + hh * 64 + d];
                x[e] = out[v * 64 + d] * (z / (1.0f + sycl::exp(-z)));
                ss += x[e] * x[e];
            }
            ss = sycl::reduce_over_group(sg, ss, sycl::plus<float>());
            const float inv = sycl::rsqrt(ss * (1.0f / 64.0f) + 1e-5f);
            for (int e = 0; e < 4; ++e) {
                const int d = l + 16 * e;
                u[static_cast<size_t>(t) * 1536 + hh * 64 + d] = x[e] * inv * onorm[hh * 64 + d];
            }
        });
    });
}

// ---------------------------------------------------------------------------------------------
// Sparse-MQA (NoPE, 16 query heads share one 256-wide K and one 256-wide V per token)
// K,V [ctx][256], q [T][16][256]; token t sees n = past+t+1 keys (all of them when n <= 2048, else the 2048 listed in sel[t])
// ---------------------------------------------------------------------------------------------
inline void dsa_attn(sycl::queue& q, const float* qv, const float* K, const float* V, const int32_t* sel, int topk, float* out, int T, int past) {
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> sc(sycl::range<1>(2048), h);
        sycl::local_accessor<float, 1> red(sycl::range<1>(32), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(T) * 16 * 256, 256), [=](sycl::nd_item<1> it) NCSY_SG16 {
            const int grp = static_cast<int>(it.get_group(0));
            const int t = grp >> 4, hh = grp & 15;
            const int tid = static_cast<int>(it.get_local_id(0));
            auto sg = it.get_sub_group();
            const int l = static_cast<int>(sg.get_local_linear_id());
            const int sgid = tid >> 4;
            const int n = past + t + 1;
            const bool use_sel = n > topk;
            const int S = use_sel ? topk : n;
            const float* qh = qv + (static_cast<size_t>(t) * 16 + hh) * 256;
            float qr[16];
            for (int e = 0; e < 16; ++e) qr[e] = qh[l + 16 * e];
            const float scale = 0.0625f;
            float mx = -3.0e38f;
            for (int j = sgid; j < S; j += 16) {
                const int key = use_sel ? sel[static_cast<size_t>(t) * topk + j] : j;
                const float* kr = K + static_cast<size_t>(key) * 256;
                float d = 0.f;
                for (int e = 0; e < 16; ++e) d += qr[e] * kr[l + 16 * e];
                d = sycl::reduce_over_group(sg, d, sycl::plus<float>()) * scale;
                if (l == 0) sc[j] = d;
                mx = sycl::fmax(mx, d);
            }
            // group max
            if (l == 0) red[sgid] = mx;
            sycl::group_barrier(it.get_group());
            float gm = -3.0e38f;
            for (int i = 0; i < 16; ++i) gm = sycl::fmax(gm, red[i]);
            sycl::group_barrier(it.get_group());
            float sum = 0.f;
            for (int j = tid; j < S; j += 256) {
                const float e = sycl::exp(sc[j] - gm);
                sc[j] = e;
                sum += e;
            }
            sum = sycl::reduce_over_group(sg, sum, sycl::plus<float>());
            if (l == 0) red[16 + sgid] = sum;
            sycl::group_barrier(it.get_group());
            float tot = 0.f;
            for (int i = 0; i < 16; ++i) tot += red[16 + i];
            const float inv = 1.0f / tot;
            float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
            int j = 0;
            for (; j + 3 < S; j += 4) {  // four independent loads in flight
                const int k0 = use_sel ? sel[static_cast<size_t>(t) * topk + j] : j;
                const int k1 = use_sel ? sel[static_cast<size_t>(t) * topk + j + 1] : j + 1;
                const int k2 = use_sel ? sel[static_cast<size_t>(t) * topk + j + 2] : j + 2;
                const int k3 = use_sel ? sel[static_cast<size_t>(t) * topk + j + 3] : j + 3;
                const float v0 = V[static_cast<size_t>(k0) * 256 + tid], v1 = V[static_cast<size_t>(k1) * 256 + tid];
                const float v2 = V[static_cast<size_t>(k2) * 256 + tid], v3 = V[static_cast<size_t>(k3) * 256 + tid];
                a0 += sc[j] * v0; a1 += sc[j + 1] * v1; a2 += sc[j + 2] * v2; a3 += sc[j + 3] * v3;
            }
            for (; j < S; ++j) {
                const int key = use_sel ? sel[static_cast<size_t>(t) * topk + j] : j;
                a0 += sc[j] * V[static_cast<size_t>(key) * 256 + tid];
            }
            out[(static_cast<size_t>(t) * 16 + hh) * 256 + tid] = ((a0 + a1) + (a2 + a3)) * inv;
        });
    });
}

// decode (one token): the keys are split over chunks of 256, one work-group per (head, chunk), then a small combine kernel.
// part: [16][8][258] floats of scratch (m, l, o[256])
inline void dsa_attn_decode(sycl::queue& q, const float* qv, const float* K, const float* V, const int32_t* sel, int topk, float* out, int past, float* part) {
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
                const float* kr = K + static_cast<size_t>(key) * 256;
                float d = 0.f;
                for (int e = 0; e < 16; ++e) d += qr[e] * kr[l + 16 * e];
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
                acc += sc[j - j0] * V[static_cast<size_t>(key) * 256 + tid];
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

// Decode attention (T = 1), second version: every K row and every V row is read ONCE for all 16 heads (MQA: one 256-wide K and V per token).
//   K1 scores: 8 keys per sub-group; a lane holds 16 of the key's 256 values and 16 partial dot products (one per head), summed over the 16 lanes by a
//      reduce-scatter (15 shuffles instead of 16 x 4): afterwards lane h holds head h.   K2 softmax per head.   K3 probabilities x V per 64-key chunk
//      (thread = output dimension, 16 accumulators).   K4 sum of the chunks.
// sc: [16][2048] floats, part: [32][16][256] floats.
inline void dsa_attn_decode2(sycl::queue& q, const float* qv, const float* K, const float* V, const int32_t* sel, int topk, float* out, int past, float* sc, float* part) {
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
                const float* kr = K + static_cast<size_t>(key) * 256;
                float kv[16];
#pragma unroll
                for (int e = 0; e < 16; ++e) kv[e] = kr[l + 16 * e];
                float acc[16];
#pragma unroll
                for (int hh = 0; hh < 16; ++hh) {
                    float a = 0.f;
#pragma unroll
                    for (int e = 0; e < 16; ++e) a += qs[hh * 256 + l + 16 * e] * kv[e];
                    acc[hh] = a;
                }
#pragma unroll
                for (int s = 8; s >= 1; s >>= 1) {
#pragma unroll
                    for (int i = 0; i < s; ++i) {
                        const float lo = acc[i], hi = acc[i + s];
                        const bool upper = (l & s) != 0;
                        const float send = upper ? lo : hi, keep = upper ? hi : lo;
                        acc[i] = keep + sycl::permute_group_by_xor(sg, send, static_cast<unsigned>(s));
                    }
                }
                sc[static_cast<size_t>(l) * SCS + j] = acc[0] * 0.0625f;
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
                const float v = V[static_cast<size_t>(key) * 256 + tid];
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
// qi [T][4][128], wi [T][4], IK [ctx][128]
