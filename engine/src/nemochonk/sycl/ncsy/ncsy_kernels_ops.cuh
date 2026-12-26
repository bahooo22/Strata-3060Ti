// ncsy: ncsy_kernels_ops.cuh - part 04 of the ncsy_kernels split. wide read/rms/layernorm rows, wide write, relu2, scale/add ops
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
        const size_t row = ids ? static_cast<size_t>(ids[t]) : static_cast<size_t>(t);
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
inline void gdp_conv_f32(sycl::queue& q, const float* proj, int proj_stride, float* prev, const float* wc_f32, float* co, int T, int C) {
    if (T == 1) {
        q.parallel_for(sycl::range<1>(static_cast<size_t>(C)), [=](sycl::id<1> id) {
            const int c = static_cast<int>(id[0]);
            const float p0 = prev[c], p1 = prev[static_cast<size_t>(C) + c], p2 = prev[2 * static_cast<size_t>(C) + c], x = proj[c];
            const float acc = p0 * wc_f32[static_cast<size_t>(c) * 4 + 0] + p1 * wc_f32[static_cast<size_t>(c) * 4 + 1] +
                              p2 * wc_f32[static_cast<size_t>(c) * 4 + 2] + x * wc_f32[static_cast<size_t>(c) * 4 + 3];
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
            const int r = t + j;
            const float v = (r < 3) ? prev[static_cast<size_t>(r) * C + c] : proj[static_cast<size_t>(r - 3) * proj_stride + c];
            acc += v * wc_f32[static_cast<size_t>(c) * 4 + j];
        }
        co[id[0]] = acc / (1.0f + sycl::exp(-acc));
    });
    q.parallel_for(sycl::range<1>(static_cast<size_t>(C)), [=](sycl::id<1> id) {
        const int c = static_cast<int>(id[0]);
        float n0, n1, n2;
        if (T >= 3) {
            n0 = proj[static_cast<size_t>(T - 3) * proj_stride + c];
            n1 = proj[static_cast<size_t>(T - 2) * proj_stride + c];
            n2 = proj[static_cast<size_t>(T - 1) * proj_stride + c];
        } else if (T == 2) {
            n0 = prev[2 * static_cast<size_t>(C) + c];
            n1 = proj[c];
            n2 = proj[static_cast<size_t>(proj_stride) + c];
        } else {
            n0 = prev[static_cast<size_t>(C) + c];
            n1 = prev[2 * static_cast<size_t>(C) + c];
            n2 = proj[c];
        }
        prev[c] = n0;
        prev[static_cast<size_t>(C) + c] = n1;
        prev[2 * static_cast<size_t>(C) + c] = n2;
    });
}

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

// the row-decoupled recurrence: one sub-group per (head, v-row) for T < 16; for T >= 16, one work-group per head
// (32 sub-groups = 512 threads, 2 v-rows/sub-group) cooperatively buffers BT=8 tokens of kn/qn/v in SLM (64x less global reads).
// v values: co[t][12288 + (h*3+p)*64 + v]; output out[t][h][v]
inline void gdp_scan(sycl::queue& q, float* S, const float* qn, const float* kn, const float* co, const float* beta, const float* decay, float* out, int T) {
    if (T >= 16) {
        // 48 work-groups (2 per head x 24 heads) x 256 threads (16 SGs = 32 V-rows/WG) saturates all 32 Xe2 cores on B70!
        // Each V-row is completely independent -> 100% mathematically bit-exact to 24x512!
        constexpr int BT = 16;
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> sm_k(sycl::range<1>(BT * 3 * 128), h);
            sycl::local_accessor<float, 1> sm_q(sycl::range<1>(BT * 128), h);
            sycl::local_accessor<float, 1> sm_v(sycl::range<1>(BT * 3 * 32), h);
            sycl::local_accessor<float, 1> sm_b(sycl::range<1>(BT * 3), h);
            sycl::local_accessor<float, 1> sm_d(sycl::range<1>(BT), h);
            h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(48) * 256, 256), [=](sycl::nd_item<1> it) NCSY_SG16 {
                auto sg = it.get_sub_group();
                const int gid = static_cast<int>(it.get_group(0));
                const int hh = gid >> 1;
                const int vh = gid & 1;         // 0: V-rows 0..31, 1: V-rows 32..63
                const int tid = static_cast<int>(it.get_local_id(0));
                const int sgid = tid >> 4;      // 0..15
                const int l = static_cast<int>(sg.get_local_linear_id());
                const int vl0 = sgid * 2, vl1 = sgid * 2 + 1;
                const int v0 = vh * 32 + vl0, v1 = vh * 32 + vl1;
                float s0[8], s1[8];
                float* Sr0 = S + static_cast<size_t>(hh * 64 + v0) * 128;
                float* Sr1 = S + static_cast<size_t>(hh * 64 + v1) * 128;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    s0[e] = Sr0[l + 16 * e];
                    s1[e] = Sr1[l + 16 * e];
                }
                for (int t0 = 0; t0 < T; t0 += BT) {
                    const int cnt = sycl::min(BT, T - t0);
                    for (int idx = tid; idx < cnt * 3 * 128; idx += 256) {
                        const int tt = idx / 384, rem = idx % 384;
                        sm_k[idx] = kn[(static_cast<size_t>(t0 + tt) * 72 + hh * 3) * 128 + rem];
                    }
                    for (int idx = tid; idx < cnt * 128; idx += 256) {
                        const int tt = idx >> 7, d = idx & 127;
                        sm_q[idx] = qn[(static_cast<size_t>(t0 + tt) * 24 + hh) * 128 + d];
                    }
                    for (int idx = tid; idx < cnt * 96; idx += 256) {
                        const int tt = idx / 96, rem = idx % 96;
                        const int pp = rem >> 5, vl = rem & 31;
                        sm_v[idx] = co[static_cast<size_t>(t0 + tt) * 16896 + 12288 + hh * 192 + pp * 64 + vh * 32 + vl];
                    }
                    if (tid < cnt * 3) {
                        const int tt = tid / 3, pp = tid % 3;
                        sm_b[tid] = beta[static_cast<size_t>(t0 + tt) * 72 + hh * 3 + pp];
                    }
                    if (tid < cnt) sm_d[tid] = decay[static_cast<size_t>(t0 + tid) * 24 + hh];
                    sycl::group_barrier(it.get_group());
                    for (int tt = 0; tt < cnt; ++tt) {
                        const float dc = sm_d[tt];
#pragma unroll
                        for (int e = 0; e < 8; ++e) { s0[e] *= dc; s1[e] *= dc; }
                        const int kb = tt * 384;
#pragma unroll
                        for (int p = 0; p < 3; ++p) {
                            float kv[8];
#pragma unroll
                            for (int e = 0; e < 8; ++e) kv[e] = sm_k[kb + p * 128 + l + 16 * e];
                            float p0 = 0.f, p1 = 0.f;
#pragma unroll
                            for (int e = 0; e < 8; ++e) { p0 += s0[e] * kv[e]; p1 += s1[e] * kv[e]; }
                            p0 = sycl::reduce_over_group(sg, p0, sycl::plus<float>());
                            p1 = sycl::reduce_over_group(sg, p1, sycl::plus<float>());
                            const float bt = sm_b[tt * 3 + p];
                            const float d0 = (sm_v[tt * 96 + p * 32 + vl0] - p0) * bt;
                            const float d1 = (sm_v[tt * 96 + p * 32 + vl1] - p1) * bt;
#pragma unroll
                            for (int e = 0; e < 8; ++e) { s0[e] += d0 * kv[e]; s1[e] += d1 * kv[e]; }
                        }
                        const int qb = tt * 128;
                        float o0 = 0.f, o1 = 0.f;
#pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            const float qv = sm_q[qb + l + 16 * e];
                            o0 += s0[e] * qv;
                            o1 += s1[e] * qv;
                        }
                        o0 = sycl::reduce_over_group(sg, o0, sycl::plus<float>());
                        o1 = sycl::reduce_over_group(sg, o1, sycl::plus<float>());
                        if (l == 0) {
                            const size_t ob = (static_cast<size_t>(t0 + tt) * 24 + hh) * 64;
                            out[ob + v0] = o0;
                            out[ob + v1] = o1;
                        }
                    }
                    sycl::group_barrier(it.get_group());
                }
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    Sr0[l + 16 * e] = s0[e];
                    Sr1[l + 16 * e] = s1[e];
                }
            });
        });
        return;
    }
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
// Sparse-MQA (NoPE, 16 query heads share one 256-wide BF16 K and one 256-wide BF16 V per token)
// K,V [ctx][256] BF16, q [T][16][256]; token t sees n = past+t+1 keys (all of them when n <= 2048, else the 2048 listed in sel[t])
// One work-group of 256 threads (16 sub-groups = 16 heads) per token reads K and V ONCE into SLM (16x less KV bandwidth)
// and computes exact online-softmax FlashAttention across BK=16 tiles.
