// ncx: ncx_vision_cpu.cpp
#include "ncx_vision_cpu_impl.cuh"
// ------------------------------------------------------------------------------------------------
static const ncx::Tensor* need(const ncx::Pack& pk, const std::string& name, int code, std::string& err) {
    const ncx::Tensor* t = pk.find(name);
    if (!t) {
        if (err.empty()) err = "vision pack: missing tensor " + name;
        return nullptr;
    }
    if (code >= 0 && t->code != code) {
        if (err.empty()) err = "vision pack: " + name + " has format " + t->fmt;
        return nullptr;
    }
    return t;
}

int cpu_vision_threads(int requested, const char* limit, unsigned hardware, bool cap_70) {
    if (requested > 0) return requested;
    const int available = (int)std::max(1u, hardware);
    if (!limit) return cap_70 ? std::max(1, (available * 7) / 10) : available;
    const char* end = limit + std::strlen(limit);
    int n = 0;
    const auto result = std::from_chars(limit, end, n);
    if (result.ec != std::errc{} || result.ptr != end || n <= 0) return 0;
    return std::min(n, available);
}

bool CpuVision::load(const ncx::Pack& pk, std::string& err) {
    const char* limit = std::getenv("NCXV_THREADS");
    const int nth = cpu_vision_threads(threads, limit, std::thread::hardware_concurrency(), cap_70_default);
    if (!nth) {
        err = "NCXV_THREADS must be a positive integer";
        return false;
    }
    pool.reset(new Pool(nth));
    if ((limit || cap_70_default) && threads <= 0)
        std::fprintf(stderr, "[ncx] CPU vision: %d threads including caller%s\n", pool->size(),
                     (!limit && cap_70_default) ? " (70% auto cap)" : "");
    if (const char* e = std::getenv("NCXV_ATTN_GEMM_MIN")) attn_gemm_min_n = std::atoi(e);
    auto f32 = [&](const std::string& name, std::vector<float>& v) {
        const ncx::Tensor* t = need(pk, name, ncx::C_F32, err);
        if (!t) return;
        v.resize((size_t)t->numel());
        std::memcpy(v.data(), pk.ptr(*t), v.size() * 4);
    };
    struct Job {
        const ncx::Tensor* t;
        CpuMat* m;
        int N, K;
    };
    std::vector<Job> jobs;
    auto mat = [&](const std::string& name, CpuMat& m) {
        const ncx::Tensor* t = need(pk, name, -1, err);
        if (!t) return;
        if (t->code != ncx::C_S8_K && t->code != ncx::C_BF16) {
            if (err.empty()) err = "vision pack: " + name + " has unsupported format " + t->fmt;
            return;
        }
        const int N = (int)t->shape[0];
        const int K = (int)(t->numel() / N);
        if (N % 16 || (t->code == ncx::C_S8_K && K % 256)) {
            if (err.empty()) err = "vision pack: " + name + " has an unsupported shape";
            return;
        }
        jobs.push_back({t, &m, N, K});
    };
    mat("vision_encoder.patch_conv.weight", patch);
    f32("vision_encoder.ln_pre.weight", ln_pre);
    layers.resize(30);
    for (int l = 0; l < 30; ++l) {
        const std::string p = "vision_encoder.transformer.layers." + std::to_string(l) + ".";
        Layer& L = layers[(size_t)l];
        f32(p + "attention_norm.weight", L.attn_norm);
        f32(p + "ffn_norm.weight", L.ffn_norm);
        mat(p + "attention.wq.weight", L.wq);
        mat(p + "attention.wk.weight", L.wk);
        mat(p + "attention.wv.weight", L.wv);
        mat(p + "attention.wo.weight", L.wo);
        mat(p + "feed_forward.w1.weight", L.w1);
        mat(p + "feed_forward.w2.weight", L.w2);
        mat(p + "feed_forward.w3.weight", L.w3);
    }
    f32("pre_mm_projector_norm.weight", pre_mm);
    mat("patch_merger.merging_layer.weight", merger);
    mat("vision_language_adapter.w_in.weight", w_in);
    mat("vision_language_adapter.w_out.weight", w_out);
    if (!err.empty()) return false;
    pool->run((int)jobs.size(), [&](int i, int) {
        const Job& j = jobs[(size_t)i];
        const uint8_t* src = pk.ptr(*j.t);
        if (j.t->code == ncx::C_S8_K) pack_s8k(src, j.N, j.K, j.t->fwht, *j.m);
        else pack_bf16(reinterpret_cast<const uint16_t*>(src), j.N, j.K, *j.m);
    });
    return true;
}

size_t CpuVision::ram_bytes() const {
    size_t b = patch.bytes() + merger.bytes() + w_in.bytes() + w_out.bytes() + (ln_pre.size() + pre_mm.size()) * 4;
    for (auto& L : layers)
        b += L.wq.bytes() + L.wk.bytes() + L.wv.bytes() + L.wo.bytes() + L.w1.bytes() + L.w2.bytes() + L.w3.bytes() +
             (L.attn_norm.size() + L.ffn_norm.size()) * 4;
    return b + scratch_bytes;
}

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

bool CpuVision::encode(const float* chw, int h, int w, std::vector<uint16_t>& out, double ms[4], std::string& err,
                       const std::function<bool()>& cancel_fn) {
    if (h <= 0 || w <= 0 || h % 28 || w % 28) {
        err = "image size must be a positive multiple of 28";
        return false;
    }
    if (cancel_fn && cancel_fn()) { err = "cancelled"; return false; }
    Pool& P = *pool;
    const double t0 = now_ms();
    const int hp = h / 14, wp = w / 14, n = hp * wp;
    const int D = 2048, FF = 6144;
    const float eps = 1e-5f;
    const bool rb = round_bf16;
    std::vector<float> xs;            // linear input scratch
    std::vector<float> at_s, at_p, at_o;  // GEMM attention scratch
    // ---- patch conv as a GEMM: patches [n, 588] (pixels rounded to bf16 like img.to(bf16)), c-major then ky, kx
    std::vector<float> pt((size_t)n * 588);
    P.run(n, [&](int p, int) {
        const int py = p / wp, px = p % wp;
        float* d = pt.data() + (size_t)p * 588;
        for (int c = 0; c < 3; ++c)
            for (int ky = 0; ky < 14; ++ky)
                for (int kx = 0; kx < 14; ++kx)
                    d[c * 196 + ky * 14 + kx] = rnd(rb, chw[((size_t)c * h + (size_t)(py * 14 + ky)) * w + (size_t)(px * 14 + kx)]);
    });
    std::vector<float> hid((size_t)n * D), xn((size_t)n * D), q((size_t)n * D), k((size_t)n * D), v((size_t)n * D),
        ao((size_t)n * D), a((size_t)n * FF), b((size_t)n * FF);
    cpu_linear(P, patch, pt.data(), n, 588, a.data(), xs);  // a used as [n, 2048] scratch
    round_rows(P, a.data(), n, D, rb);
    rmsnorm_rows(P, a.data(), ln_pre.data(), n, D, eps, hid.data(), rb);
    // ---- 2D RoPE tables: pair i < 32 -> row * theta^(-4i/128), i >= 32 -> col * theta^(-(4(i-32)+2)/128)
    std::vector<float> rc((size_t)n * 64), rs((size_t)n * 64);
    {
        float fr[64];
        for (int j = 0; j < 64; ++j) fr[j] = 1.0f / std::pow(10000.0f, (float)(2 * j) / 128.0f);
        for (int p = 0; p < n; ++p) {
            const float gy = (float)(p / wp), gx = (float)(p % wp);
            for (int i = 0; i < 64; ++i) {
                const float ang = i < 32 ? gy * fr[2 * i] : gx * fr[2 * (i - 32) + 1];
                rc[(size_t)p * 64 + i] = std::cos(ang);
                rs[(size_t)p * 64 + i] = std::sin(ang);
            }
        }
    }
    auto rope = [&](float* t) {
        P.run(n, [&](int p, int) {
            float* r = t + (size_t)p * D;
            const float* c = rc.data() + (size_t)p * 64;
            const float* s = rs.data() + (size_t)p * 64;
            for (int hh = 0; hh < 16; ++hh)
                for (int i = 0; i < 64; ++i) {
                    float* e = r + hh * 128 + 2 * i;
                    const float t0v = e[0], t1v = e[1];
                    e[0] = rnd(rb, t0v * c[i] - t1v * s[i]);
                    e[1] = rnd(rb, t0v * s[i] + t1v * c[i]);
                }
        });
    };
    auto add_round = [&](float* dst, const float* src, size_t cnt) {
        const int chunks = 256;
        P.run(chunks, [&](int ci, int) {
            const size_t lo = cnt * (size_t)ci / chunks, hi = cnt * (size_t)(ci + 1) / chunks;
            for (size_t i = lo; i < hi; ++i) dst[i] = rnd(rb, dst[i] + rnd(rb, src[i]));
        });
    };
    const double t1 = now_ms();
    for (const Layer& L : layers) {
        if (cancel_fn && cancel_fn()) { err = "cancelled"; return false; }
        rmsnorm_rows(P, hid.data(), L.attn_norm.data(), n, D, eps, xn.data(), rb);
        cpu_linear(P, L.wq, xn.data(), n, D, q.data(), xs);
        cpu_linear(P, L.wk, xn.data(), n, D, k.data(), xs);
        cpu_linear(P, L.wv, xn.data(), n, D, v.data(), xs);
        round_rows(P, q.data(), n, D, rb);
        round_rows(P, k.data(), n, D, rb);
        round_rows(P, v.data(), n, D, rb);
        rope(q.data());
        rope(k.data());
        if (n >= attn_gemm_min_n) attention_gemm(P, q.data(), k.data(), v.data(), n, ao.data(), rb, at_s, at_p, at_o, xs);
        else attention(P, q.data(), k.data(), v.data(), n, ao.data(), rb);
        cpu_linear(P, L.wo, ao.data(), n, D, q.data(), xs);
        add_round(hid.data(), q.data(), (size_t)n * D);
        rmsnorm_rows(P, hid.data(), L.ffn_norm.data(), n, D, eps, xn.data(), rb);
        cpu_linear(P, L.w1, xn.data(), n, D, a.data(), xs);
        cpu_linear(P, L.w3, xn.data(), n, D, b.data(), xs);
        {
            const size_t cnt = (size_t)n * FF;
            const int chunks = 256;
            P.run(chunks, [&](int ci, int) {
                const size_t lo = cnt * (size_t)ci / chunks, hi = cnt * (size_t)(ci + 1) / chunks;
                for (size_t i = lo; i < hi; ++i) {
                    const float x1 = rnd(rb, a[i]), x3 = rnd(rb, b[i]);
                    const float sl = rnd(rb, x1 / (1.0f + std::exp(-x1)));
                    a[i] = rnd(rb, sl * x3);
                }
            });
        }
        cpu_linear(P, L.w2, a.data(), n, FF, q.data(), xs);
        add_round(hid.data(), q.data(), (size_t)n * D);
    }
    const double t2 = now_ms();
    if (cancel_fn && cancel_fn()) { err = "cancelled"; return false; }
    // ---- pre_mm norm, 2x2 unfold (channel-major: c*4 + ky*2 + kx), merger, adapter
    rmsnorm_rows(P, hid.data(), pre_mm.data(), n, D, eps, xn.data(), rb);
    const int gh = hp / 2, gw = wp / 2, nt = gh * gw;
    std::vector<float> unf((size_t)nt * 4 * D);
    P.run(nt, [&](int l, int) {
        const int i = l / gw, j = l % gw;
        float* d = unf.data() + (size_t)l * 4 * D;
        for (int ky = 0; ky < 2; ++ky)
            for (int kx = 0; kx < 2; ++kx) {
                const float* s = xn.data() + (size_t)((2 * i + ky) * wp + 2 * j + kx) * D;
                for (int c = 0; c < D; ++c) d[c * 4 + ky * 2 + kx] = s[c];
            }
    });
    std::vector<float> mg((size_t)nt * D), ai((size_t)nt * 3072), yo((size_t)nt * 3072);
    cpu_linear(P, merger, unf.data(), nt, (size_t)4 * D, mg.data(), xs);
    round_rows(P, mg.data(), nt, D, rb);
    cpu_linear(P, w_in, mg.data(), nt, D, ai.data(), xs);
    for (size_t i = 0; i < ai.size(); ++i) {
        const float x = rnd(rb, ai[i]);
        const float g = 0.5f * x * (1.0f + std::tanh(0.7978845608028654f * (x + 0.044715f * x * x * x)));
        ai[i] = rnd(rb, g);
    }
    cpu_linear(P, w_out, ai.data(), nt, 3072, yo.data(), xs);
    out.resize(yo.size());
    for (size_t i = 0; i < yo.size(); ++i) out[i] = f_to_bf16(yo[i]);
    const double t3 = now_ms();
    scratch_bytes = (pt.size() + hid.size() * 6 + a.size() * 2 + rc.size() * 2 + unf.size() + mg.size() + ai.size() * 2 +
                     xs.capacity() + at_s.capacity() + at_p.capacity() + at_o.capacity()) * 4;
    ms[0] = t1 - t0, ms[1] = t2 - t1, ms[2] = t3 - t2, ms[3] = t3 - t0;
    return true;
}

}  // namespace ncxv

const char* ncx_vision_cpu_isa() {
#if NCXV_X86
    if (ncxv::g_avx512) return "avx512";
    if (ncxv::g_avx2) return "avx2";
#endif
    return "scalar";
}
