// ncx: ncx_main_engine_decl_r4_env.cuh - part 03 of the ncx_main split. R4_env

#pragma once

    void ensure_stage(size_t n) {
        if (n <= stage_cap) return;
        if (d_stage) CK(cudaFree(d_stage));
        CK(cudaMalloc(&d_stage, n));
        stage_cap = n;
    }

    // tensor -> BF16 [N,K] on the GPU (decoding + inverse FWHT128 when the pack says so)
    bf16* up_bf16(const std::string& name, int64_t N, int64_t K) {
        const ncx::Tensor* t = need(name);
        if (t->numel() != N * K) {
            std::fprintf(stderr, "tensor %s has %lld elems, expected %lld x %lld\n", name.c_str(), (long long)t->numel(), (long long)N, (long long)K);
            std::exit(3);
        }
        bf16* d = dalloc<bf16>((size_t)(N * K), &bytes_trunk);
        const uint8_t* src = P->ptr(*t);
        if (t->code == ncx::C_BF16) {
            CK(cudaMemcpy(d, src, (size_t)(N * K) * 2, cudaMemcpyHostToDevice));
        } else if (t->code == ncx::C_F32) {
            std::vector<uint16_t> tmp((size_t)(N * K));
            const float* f = (const float*)src;
            for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = f2bf(f[i]);
            CK(cudaMemcpy(d, tmp.data(), tmp.size() * 2, cudaMemcpyHostToDevice));
        } else {
            ensure_stage(t->bytes);
            upload_dense(d_stage, *t);
            ncx::launch_decode_bf16(t->code, d_stage, (int)N, (int)K, t->fwht, d_e8p, d, st);
            CK(cudaStreamSynchronize(st));
        }
        return d;
    }
    float* up_f32(const std::string& name, int64_t n) {
        const ncx::Tensor* t = need(name);
        if (t->numel() != n || t->code != ncx::C_F32) {
            std::fprintf(stderr, "tensor %s: expected F32 x %lld\n", name.c_str(), (long long)n);
            std::exit(3);
        }
        float* d = dalloc<float>((size_t)n, &bytes_trunk);
        CK(cudaMemcpy(d, P->ptr(*t), (size_t)n * 4, cudaMemcpyHostToDevice));
        return d;
    }

    // trunk linear: S8_K / S4_K / S3_K / MXFP4 / GGUF IQ* stay quantized on the GPU (no BF16 expansion), anything else -> BF16
    QLin up_q(const std::string& name, int64_t N, int64_t K) {
        const ncx::Tensor* t = need(name);
        QLin w;
        w.N = (int)N;
        w.K = (int)K;
        if (ncx::code_is_gguf_iq(t->code) && (K % 256) == 0) {
            if (t->numel() != N * K) {
                std::fprintf(stderr, "tensor %s: bad shape for GGUF IQ trunk path\n", name.c_str());
                std::exit(3);
            }
#if defined(STRATA_USE_HIP)
            // Hardware A/B (R9700 RDNA4 + Strix Halo RDNA3.5): compressed native IQ* beats R4 on bandwidth-bound decode
            // (R9700 93.9 vs 92.0 tok/s, Strix Halo 48.9/847.6 vs 48.4/842.7); keep lossless R4 opt-in via NCX_HIP_R4=1|2.
            static const int r4_env = std::getenv("NCX_HIP_R4") ? std::atoi(std::getenv("NCX_HIP_R4")) : 0;
            const int r4c = ncx::hip_r4_code_for_iq(t->code);
            const bool want_trunk_r4 = (r4c != 0) && (r4_env >= 1);
            if (want_trunk_r4) {
                const int64_t n_sb = (N * K) >> 8;
                const size_t r4_bytes = (size_t)n_sb * 144u;
                w.code = r4c;
                w.fwht = false;
                w.raw = dalloc<uint8_t>(r4_bytes, &bytes_trunk);
                ensure_stage((size_t)t->bytes);
                CK(cudaMemcpy(d_stage, P->ptr(*t), (size_t)t->bytes, cudaMemcpyHostToDevice));
                ncx::launch_repack_iq_to_r4_hip(t->code, d_stage, w.raw, n_sb, st);
                CK(cudaStreamSynchronize(st));
                if (name.find("layers.") == 0 || name == "output.weight")
                    wscratch_elems = std::max(wscratch_elems, name == "output.weight" ? (size_t)0 : (size_t)(N * K));
                return w;
            }
            w.code = t->code;
            w.fwht = false;
            w.raw = dalloc<uint8_t>((size_t)t->bytes, &bytes_trunk);
            CK(cudaMemcpy(w.raw, P->ptr(*t), (size_t)t->bytes, cudaMemcpyHostToDevice));
#else
            const char* r4e = std::getenv("NCX_R4_TRUNK");
            const double eff_vram_gib = (vram_cap_gib > 0.0)
                ? std::min((double)arch.vram_bytes / 1073741824.0, vram_cap_gib)
                : (double)arch.vram_bytes / 1073741824.0;
            const bool keep_raw_sm120 = (sm120_v3_trunk_on && ncx::sm120::v3_supports_iq_code(t->code)) ||
                                        (sm120_iq_single_on && ncx::sm120::supports_iq_code(t->code)) ||
                                        (sm120_prefill_on && ncx::sm120::supports_prefill_code(t->code));
            const bool auto_r4_off = (!arch.integrated && eff_vram_gib <= 16.5 && is_iq2_xxs_build()) || keep_raw_sm120;
            const bool r4_trunk = r4e ? (std::atoi(r4e) != 0) : !auto_r4_off;
            const uint8_t r4c = r4_trunk ? ncx::r4_code_for(t->code) : 0;
            w.fwht = false;
            if (r4c != 0) {
                const size_t nsb = (size_t)(N * K / 256);
                w.code = r4c;
                w.raw = dalloc<uint8_t>(nsb * 144u, &bytes_trunk);
                ensure_stage(t->bytes);
                upload_dense(d_stage, *t);
                ncx::launch_repack_iq_to_r4(t->code, d_stage, w.raw, nsb, st);
                CK(cudaStreamSynchronize(st));
            } else {
                w.code = t->code;
                w.raw = dalloc<uint8_t>((size_t)t->bytes + 16u, &bytes_trunk);
                CK(cudaMemset(w.raw + (size_t)t->bytes, 0, 16u));
                upload_dense(w.raw, *t);
            }
#endif
            if (name.find("layers.") == 0 || name == "output.weight")
                wscratch_elems = std::max(wscratch_elems, name == "output.weight" ? (size_t)0 : (size_t)(N * K));
            return w;
        }
        const bool ok_qsub = (t->code == ncx::C_S4_K || t->code == ncx::C_S3_K || t->code == ncx::C_MXFP4);
        if ((t->code != ncx::C_S8_K && !ok_qsub) || (K % 256) != 0) {
            w.bf = up_bf16(name, N, K);
            return w;
        }
        if (t->numel() != N * K || K % 256) {
            std::fprintf(stderr, "tensor %s: bad shape for the quantized trunk path\n", name.c_str());
            std::exit(3);
        }
        w.code = t->code;
        w.fwht = (t->code == ncx::C_MXFP4) ? false : t->fwht;
        if (t->code == ncx::C_S8_K) {
            w.q = dalloc<int8_t>((size_t)(N * K), &bytes_trunk);
            w.sc = dalloc<float>((size_t)(N * K / 64), &bytes_trunk);
            ensure_stage(t->bytes);
            CK(cudaMemcpy(d_stage, P->ptr(*t), t->bytes, cudaMemcpyHostToDevice));
            ncx::launch_relayout_s8(d_stage, (size_t)(N * K / 256), w.q, w.sc, st);
            CK(cudaStreamSynchronize(st));
        } else if (t->code == ncx::C_S4_K) {
            const size_t nsb = (size_t)(N * K / 256);
            w.raw = dalloc<uint8_t>((size_t)(N * K / 2), &bytes_trunk);
            w.sd = dalloc<uint16_t>(nsb, &bytes_trunk);
            w.su = dalloc<uint32_t>(nsb, &bytes_trunk);
            ensure_stage(t->bytes);
            CK(cudaMemcpy(d_stage, P->ptr(*t), t->bytes, cudaMemcpyHostToDevice));
            ncx::launch_relayout_s4(d_stage, nsb, w.raw, w.sd, w.su, st);
            CK(cudaStreamSynchronize(st));
        } else if (t->code == ncx::C_S3_K) {
            const size_t nsb = (size_t)(N * K / 256);
            w.raw = dalloc<uint8_t>((size_t)(N * K / 4), &bytes_trunk);
            w.hi = dalloc<uint8_t>((size_t)(N * K / 8), &bytes_trunk);
            w.sd = dalloc<uint16_t>(nsb, &bytes_trunk);
            w.su = dalloc<uint32_t>(nsb, &bytes_trunk);
            ensure_stage(t->bytes);
            CK(cudaMemcpy(d_stage, P->ptr(*t), t->bytes, cudaMemcpyHostToDevice));
            ncx::launch_relayout_s3(d_stage, nsb, w.raw, w.hi, w.sd, w.su, st);
            CK(cudaStreamSynchronize(st));
        } else if (t->code == ncx::C_MXFP4) {
            const size_t wb = (size_t)(N * K / 2), sb = (size_t)(N * K / 32);
            w.raw = dalloc<uint8_t>(wb, &bytes_trunk);
            w.hi = dalloc<uint8_t>(sb, &bytes_trunk);
            const uint8_t* src = P->ptr(*t);
            CK(cudaMemcpy(w.raw, src, wb, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(w.hi, src + wb, sb, cudaMemcpyHostToDevice));
        }
        if (name.find("layers.") == 0 || name == "output.weight") wscratch_elems = std::max(wscratch_elems, name == "output.weight" ? (size_t)0 : (size_t)(N * K));
        return w;
    }

    // TP=2 cleanroom tensor slicing helpers (row-slice, multi-range row-slice, and 256-aligned column-slice across ALL codecs)
    QLin up_q_from_host(const std::string& name, int code, bool fwht,
                        const uint8_t* raw_src, size_t raw_bytes,
                        const uint8_t* mx_hi_src, size_t mx_hi_bytes,
                        int64_t N, int64_t K) {
        QLin w;
        w.N = (int)N;
        w.K = (int)K;
        if (ncx::code_is_gguf_iq(code) && (K % 256) == 0) {
#if defined(STRATA_USE_HIP)
            w.code = code;
            w.fwht = false;
            w.raw = dalloc<uint8_t>(raw_bytes, &bytes_trunk);
            CK(cudaMemcpy(w.raw, raw_src, raw_bytes, cudaMemcpyHostToDevice));
#else
            const char* r4e = std::getenv("NCX_R4_TRUNK");
            const double eff_vram_gib = (vram_cap_gib > 0.0)
                ? std::min((double)arch.vram_bytes / 1073741824.0, vram_cap_gib)
                : (double)arch.vram_bytes / 1073741824.0;
            const bool keep_raw_sm120 = (sm120_v3_trunk_on && ncx::sm120::v3_supports_iq_code(code)) ||
                                        (sm120_iq_single_on && ncx::sm120::supports_iq_code(code)) ||
                                        (sm120_prefill_on && ncx::sm120::supports_prefill_code(code));
            const bool auto_r4_off = (!arch.integrated && eff_vram_gib <= 16.5 && is_iq2_xxs_build()) || keep_raw_sm120;
            const bool r4_trunk = r4e ? (std::atoi(r4e) != 0) : !auto_r4_off;
            const uint8_t r4c = r4_trunk ? ncx::r4_code_for(code) : 0;
            w.fwht = false;
            if (r4c != 0) {
                const size_t nsb = (size_t)(N * K / 256);
                w.code = r4c;
                w.raw = dalloc<uint8_t>(nsb * 144u, &bytes_trunk);
                ensure_stage(raw_bytes);
                CK(cudaMemcpy(d_stage, raw_src, raw_bytes, cudaMemcpyHostToDevice));
                ncx::launch_repack_iq_to_r4(code, d_stage, w.raw, nsb, st);
                CK(cudaStreamSynchronize(st));
            } else {
                w.code = code;
                w.raw = dalloc<uint8_t>(raw_bytes + 16u, &bytes_trunk);
                CK(cudaMemset(w.raw + raw_bytes, 0, 16u));
                CK(cudaMemcpy(w.raw, raw_src, raw_bytes, cudaMemcpyHostToDevice));
            }
#endif
            if (name.find("layers.") == 0) wscratch_elems = std::max(wscratch_elems, (size_t)(N * K));
            return w;
        }
        const bool ok_qsub = (code == ncx::C_S4_K || code == ncx::C_S3_K || code == ncx::C_MXFP4);
        if ((code != ncx::C_S8_K && !ok_qsub) || (K % 256) != 0) {
            bf16* d = dalloc<bf16>((size_t)(N * K), &bytes_trunk);
            if (code == ncx::C_BF16) {
                CK(cudaMemcpy(d, raw_src, (size_t)(N * K) * 2, cudaMemcpyHostToDevice));
            } else if (code == ncx::C_F32) {
                std::vector<uint16_t> tmp((size_t)(N * K));
                const float* f = reinterpret_cast<const float*>(raw_src);
                for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = f2bf(f[i]);
                CK(cudaMemcpy(d, tmp.data(), tmp.size() * 2, cudaMemcpyHostToDevice));
            } else {
                ensure_stage(raw_bytes);
                CK(cudaMemcpy(d_stage, raw_src, raw_bytes, cudaMemcpyHostToDevice));
                ncx::launch_decode_bf16(code, d_stage, (int)N, (int)K, fwht, d_e8p, d, st);
                CK(cudaStreamSynchronize(st));
            }
            w.bf = d;
            return w;
        }
        w.code = code;
        w.fwht = (code == ncx::C_MXFP4) ? false : fwht;
        if (code == ncx::C_S8_K) {
            w.q = dalloc<int8_t>((size_t)(N * K), &bytes_trunk);
            w.sc = dalloc<float>((size_t)(N * K / 64), &bytes_trunk);
            ensure_stage(raw_bytes);
            CK(cudaMemcpy(d_stage, raw_src, raw_bytes, cudaMemcpyHostToDevice));
            ncx::launch_relayout_s8(d_stage, (size_t)(N * K / 256), w.q, w.sc, st);
            CK(cudaStreamSynchronize(st));
        } else if (code == ncx::C_S4_K) {
            const size_t nsb = (size_t)(N * K / 256);
            w.raw = dalloc<uint8_t>((size_t)(N * K / 2), &bytes_trunk);
            w.sd = dalloc<uint16_t>(nsb, &bytes_trunk);
            w.su = dalloc<uint32_t>(nsb, &bytes_trunk);
            ensure_stage(raw_bytes);
            CK(cudaMemcpy(d_stage, raw_src, raw_bytes, cudaMemcpyHostToDevice));
            ncx::launch_relayout_s4(d_stage, nsb, w.raw, w.sd, w.su, st);
            CK(cudaStreamSynchronize(st));
        } else if (code == ncx::C_S3_K) {
            const size_t nsb = (size_t)(N * K / 256);
            w.raw = dalloc<uint8_t>((size_t)(N * K / 4), &bytes_trunk);
            w.hi = dalloc<uint8_t>((size_t)(N * K / 8), &bytes_trunk);
            w.sd = dalloc<uint16_t>(nsb, &bytes_trunk);
            w.su = dalloc<uint32_t>(nsb, &bytes_trunk);
            ensure_stage(raw_bytes);
            CK(cudaMemcpy(d_stage, raw_src, raw_bytes, cudaMemcpyHostToDevice));
            ncx::launch_relayout_s3(d_stage, nsb, w.raw, w.hi, w.sd, w.su, st);
            CK(cudaStreamSynchronize(st));
        } else if (code == ncx::C_MXFP4) {
            w.raw = dalloc<uint8_t>(raw_bytes, &bytes_trunk);
            w.hi = dalloc<uint8_t>(mx_hi_bytes, &bytes_trunk);
            CK(cudaMemcpy(w.raw, raw_src, raw_bytes, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(w.hi, mx_hi_src, mx_hi_bytes, cudaMemcpyHostToDevice));
        }
        if (name.find("layers.") == 0) wscratch_elems = std::max(wscratch_elems, (size_t)(N * K));
        return w;
    }

    QLin up_q_row_slice(const std::string& name, int64_t N_full, int64_t K, int64_t row0, int64_t N_sub) {
        if (row0 == 0 && N_sub == N_full) return up_q(name, N_full, K);
        const ncx::Tensor* t = need(name);
        if (t->numel() != N_full * K) {
            std::fprintf(stderr, "tensor %s: bad shape for row slice (%lld != %lld x %lld)\n",
                         name.c_str(), (long long)t->numel(), (long long)N_full, (long long)K);
            std::exit(3);
        }
        const uint8_t* src = P->ptr(*t);
        if (t->code == ncx::C_MXFP4) {
            const size_t full_wb = (size_t)N_full * (size_t)K / 2u;
            const size_t wb = (size_t)N_sub * (size_t)K / 2u;
            const size_t sb = (size_t)N_sub * (size_t)K / 32u;
            return up_q_from_host(name, t->code, false,
                                  src + (size_t)row0 * (size_t)K / 2u, wb,
                                  src + full_wb + (size_t)row0 * (size_t)K / 32u, sb, N_sub, K);
        }
        const size_t rb = (size_t)ncx::matrix_bytes(t->code, 1, (uint64_t)K);
        return up_q_from_host(name, t->code, t->fwht,
                              src + (size_t)row0 * rb, (size_t)N_sub * rb, nullptr, 0, N_sub, K);
    }

    QLin up_q_row_slices(const std::string& name, int64_t N_full, int64_t K,
                         const std::vector<std::pair<int64_t, int64_t>>& ranges) {
        const ncx::Tensor* t = need(name);
        if (t->numel() != N_full * K) {
            std::fprintf(stderr, "tensor %s: bad shape for multi-range row slice\n", name.c_str());
            std::exit(3);
        }
        int64_t N_tot = 0;
        for (const auto& rg : ranges) N_tot += rg.second;
        const uint8_t* src = P->ptr(*t);
        if (t->code == ncx::C_MXFP4) {
            const size_t full_wb = (size_t)N_full * (size_t)K / 2u;
            std::vector<uint8_t> raw_buf((size_t)N_tot * (size_t)K / 2u);
            std::vector<uint8_t> hi_buf((size_t)N_tot * (size_t)K / 32u);
            size_t ro = 0, ho = 0;
            for (const auto& rg : ranges) {
                const size_t wb = (size_t)rg.second * (size_t)K / 2u;
                const size_t sb = (size_t)rg.second * (size_t)K / 32u;
                std::memcpy(raw_buf.data() + ro, src + (size_t)rg.first * (size_t)K / 2u, wb);
                std::memcpy(hi_buf.data() + ho, src + full_wb + (size_t)rg.first * (size_t)K / 32u, sb);
                ro += wb;
                ho += sb;
            }
            return up_q_from_host(name, t->code, false, raw_buf.data(), raw_buf.size(), hi_buf.data(), hi_buf.size(), N_tot, K);
        }
        const size_t rb = (size_t)ncx::matrix_bytes(t->code, 1, (uint64_t)K);
        std::vector<uint8_t> buf((size_t)N_tot * rb);
        size_t off = 0;
        for (const auto& rg : ranges) {
            const size_t nb = (size_t)rg.second * rb;
            std::memcpy(buf.data() + off, src + (size_t)rg.first * rb, nb);
            off += nb;
        }
        return up_q_from_host(name, t->code, t->fwht, buf.data(), buf.size(), nullptr, 0, N_tot, K);
    }

    QLin up_q_col_slice(const std::string& name, int64_t N, int64_t K_full, int64_t col0, int64_t K_sub) {
        if (col0 == 0 && K_sub == K_full) return up_q(name, N, K_full);
        const ncx::Tensor* t = need(name);
        if (t->numel() != N * K_full || (col0 % 256) != 0 || (K_sub % 256) != 0) {
            std::fprintf(stderr, "tensor %s: bad shape for col slice (col0=%lld K_sub=%lld K_full=%lld)\n",
                         name.c_str(), (long long)col0, (long long)K_sub, (long long)K_full);
            std::exit(3);
        }
        const uint8_t* src = P->ptr(*t);
        if (t->code == ncx::C_MXFP4) {
            const size_t full_wb = (size_t)N * (size_t)K_full / 2u;
            const size_t rwf = (size_t)K_full / 2u, rws = (size_t)K_sub / 2u, cwo = (size_t)col0 / 2u;
            const size_t rhf = (size_t)K_full / 32u, rhs = (size_t)K_sub / 32u, cho = (size_t)col0 / 32u;
            std::vector<uint8_t> raw_buf((size_t)N * rws);
            std::vector<uint8_t> hi_buf((size_t)N * rhs);
            for (int64_t r = 0; r < N; ++r) {
                std::memcpy(raw_buf.data() + (size_t)r * rws, src + (size_t)r * rwf + cwo, rws);
                std::memcpy(hi_buf.data() + (size_t)r * rhs, src + full_wb + (size_t)r * rhf + cho, rhs);
            }
            return up_q_from_host(name, t->code, false, raw_buf.data(), raw_buf.size(), hi_buf.data(), hi_buf.size(), N, K_sub);
        }
        const size_t sb_bytes = (size_t)ncx::matrix_bytes(t->code, 1, 256);
        const size_t sb_full = (size_t)(K_full / 256);
        const size_t sb0 = (size_t)(col0 / 256);
        const size_t sb_sub = (size_t)(K_sub / 256);
        if (sb_bytes == 0 || sb_full * sb_bytes != (size_t)ncx::matrix_bytes(t->code, 1, (uint64_t)K_full)) {
            // Non-block-256 fallback (e.g. BF16/F32): decode full to BF16 and slice columns on GPU
            const size_t esz = (t->code == ncx::C_F32) ? 4u : 2u;
            if (t->code == ncx::C_BF16 || t->code == ncx::C_F32) {
                std::vector<uint8_t> buf((size_t)N * (size_t)K_sub * esz);
                for (int64_t r = 0; r < N; ++r)
                    std::memcpy(buf.data() + (size_t)r * (size_t)K_sub * esz,
                                src + ((size_t)r * (size_t)K_full + (size_t)col0) * esz, (size_t)K_sub * esz);
                return up_q_from_host(name, t->code, false, buf.data(), buf.size(), nullptr, 0, N, K_sub);
            }
            std::fprintf(stderr, "tensor %s: unsupported codec %d for column slice\n", name.c_str(), t->code);
            std::exit(3);
        }
        const size_t row_sub_b = sb_sub * sb_bytes;
        const size_t row_full_b = sb_full * sb_bytes;
        const size_t col_off_b = sb0 * sb_bytes;
        std::vector<uint8_t> buf((size_t)N * row_sub_b);
        for (int64_t r = 0; r < N; ++r) {
            std::memcpy(buf.data() + (size_t)r * row_sub_b, src + (size_t)r * row_full_b + col_off_b, row_sub_b);
        }
        return up_q_from_host(name, t->code, t->fwht, buf.data(), buf.size(), nullptr, 0, N, K_sub);
    }

    bf16* up_bf16_slice(const std::string& name, int64_t N_full, int64_t K, int64_t row0, int64_t N_sub) {
        if (row0 == 0 && N_sub == N_full) return up_bf16(name, N_full, K);
        const ncx::Tensor* t = need(name);
        if (t->numel() != N_full * K) { std::fprintf(stderr, "tensor %s: bad shape for bf16 slice\n", name.c_str()); std::exit(3); }
        bf16* d = dalloc<bf16>((size_t)(N_sub * K), &bytes_trunk);
        const uint8_t* src = P->ptr(*t);
        if (t->code == ncx::C_BF16) {
            CK(cudaMemcpy(d, src + (size_t)(row0 * K) * 2u, (size_t)(N_sub * K) * 2u, cudaMemcpyHostToDevice));
        } else if (t->code == ncx::C_F32) {
            std::vector<uint16_t> tmp((size_t)(N_sub * K));
            const float* f = reinterpret_cast<const float*>(src) + (size_t)(row0 * K);
            for (size_t i = 0; i < tmp.size(); ++i) tmp[i] = f2bf(f[i]);
            CK(cudaMemcpy(d, tmp.data(), tmp.size() * 2u, cudaMemcpyHostToDevice));
        } else {
            bf16* full_d = dalloc<bf16>((size_t)(N_full * K));
            ensure_stage(t->bytes);
            upload_dense(d_stage, *t);
            ncx::launch_decode_bf16(t->code, d_stage, (int)N_full, (int)K, t->fwht, d_e8p, full_d, st);
            CK(cudaMemcpyAsync(d, full_d + (size_t)(row0 * K), (size_t)(N_sub * K) * 2u, cudaMemcpyDeviceToDevice, st));
            CK(cudaStreamSynchronize(st));
            CK(cudaFree(full_d));
        }
        return d;
    }

    bf16* up_bf16_row_slices(const std::string& name, int64_t N_full, int64_t K,
                             const std::vector<std::pair<int64_t, int64_t>>& ranges) {
        const ncx::Tensor* t = need(name);
        if (t->numel() != N_full * K) { std::fprintf(stderr, "tensor %s: bad shape for bf16 row slices\n", name.c_str()); std::exit(3); }
        int64_t N_tot = 0;
        for (const auto& rg : ranges) N_tot += rg.second;
        bf16* d = dalloc<bf16>((size_t)(N_tot * K), &bytes_trunk);
        const uint8_t* src = P->ptr(*t);
        if (t->code == ncx::C_BF16) {
            std::vector<uint16_t> buf((size_t)(N_tot * K));
            size_t off = 0;
            for (const auto& rg : ranges) {
                const size_t ne = (size_t)(rg.second * K);
                std::memcpy(buf.data() + off, src + (size_t)(rg.first * K) * 2u, ne * 2u);
                off += ne;
            }
            CK(cudaMemcpy(d, buf.data(), buf.size() * 2u, cudaMemcpyHostToDevice));
        } else if (t->code == ncx::C_F32) {
            std::vector<uint16_t> buf((size_t)(N_tot * K));
            size_t off = 0;
            const float* f = reinterpret_cast<const float*>(src);
            for (const auto& rg : ranges) {
                const size_t ne = (size_t)(rg.second * K);
                for (size_t i = 0; i < ne; ++i) buf[off + i] = f2bf(f[(size_t)(rg.first * K) + i]);
                off += ne;
            }
            CK(cudaMemcpy(d, buf.data(), buf.size() * 2u, cudaMemcpyHostToDevice));
        } else {
            bf16* full_d = dalloc<bf16>((size_t)(N_full * K));
            ensure_stage(t->bytes);
            upload_dense(d_stage, *t);
            ncx::launch_decode_bf16(t->code, d_stage, (int)N_full, (int)K, t->fwht, d_e8p, full_d, st);
            size_t off = 0;
            for (const auto& rg : ranges) {
                const size_t ne = (size_t)(rg.second * K);
                CK(cudaMemcpyAsync(d + off, full_d + (size_t)(rg.first * K), ne * 2u, cudaMemcpyDeviceToDevice, st));
                off += ne;
            }
            CK(cudaStreamSynchronize(st));
            CK(cudaFree(full_d));
        }
        return d;
    }

    float* up_f32_slice(const std::string& name, int64_t n_full, int64_t off, int64_t n_sub) {
        if (off == 0 && n_sub == n_full) return up_f32(name, n_full);
        const ncx::Tensor* t = need(name);
        if (t->numel() != n_full || t->code != ncx::C_F32) { std::fprintf(stderr, "tensor %s: expected F32 x %lld\n", name.c_str(), (long long)n_full); std::exit(3); }
        float* d = dalloc<float>((size_t)n_sub, &bytes_trunk);
        CK(cudaMemcpy(d, P->ptr(*t) + (size_t)off * 4u, (size_t)n_sub * 4u, cudaMemcpyHostToDevice));
        return d;
    }

    // Prefill can reuse the Q8 dequant buffer for FP32 cuBLAS on pre-Volta CUDA (PR #10399).
    // Keep the original stream handle: overlap code swaps st with st2 or st3.
#if !defined(STRATA_USE_HIP)
    cudaStream_t bf16_f32_stream = nullptr;
#endif
    bf16* bf16_f32_scratch(const bf16* w, int M, int N, int K, bool need_c) const {
#if !defined(STRATA_USE_HIP)
        if (M > 8 && bf16_f32_stream && st == bf16_f32_stream && st != st2 && st != st3 && d_wscratch && w != d_wscratch) {
            const size_t floats = (size_t)N * K + (size_t)M * K + (need_c ? (size_t)M * N : 0);
            if (floats <= wscratch_elems / (sizeof(float) / sizeof(bf16))) return d_wscratch;
        }
#else
        (void)w; (void)M; (void)N; (void)K; (void)need_c;
#endif
        return nullptr;
    }
#if !defined(STRATA_USE_HIP)
    // With split K, changing the number of prompt rows can change how partial
    // dot products are rounded, even for token zero. Exclude all such reductions
    // for reproducibility runs. The layouts describe W^T X in column-major order.
    void prefill_projection(const bf16* x, const bf16* w, void* y, cudaDataType_t out, int M, int N, int K) {
        cublasLtMatrixLayoutOpaque_t weights, input, output;
        cublasLtMatmulDescOpaque_t op;
        cublasLtMatmulPreferenceOpaque_t pref;
        cublasLtMatmulHeuristicResult_t plan;
        const cublasOperation_t transpose = CUBLAS_OP_T;
        const uint32_t mask = CUBLASLT_REDUCTION_SCHEME_NONE;
        const float one = 1.f, zero = 0.f;
        int count = 0;
        auto check = [&](cublasStatus_t status) {
            if (status != CUBLAS_STATUS_SUCCESS) {
                std::fprintf(stderr, "[ncx] no-split prefill failed (M=%d N=%d K=%d, cuBLASLt status %d)\n", M, N, K, (int)status);
                std::exit(2);
            }
        };
        check(cublasLtMatrixLayoutInit(&weights, CUDA_R_16BF, K, N, K));
        check(cublasLtMatrixLayoutInit(&input, CUDA_R_16BF, K, M, K));
        check(cublasLtMatrixLayoutInit(&output, out, N, M, N));
        check(cublasLtMatmulDescInit(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        check(cublasLtMatmulDescSetAttribute(&op, CUBLASLT_MATMUL_DESC_TRANSA, &transpose, sizeof(transpose)));
        check(cublasLtMatmulPreferenceInit(&pref));
        check(cublasLtMatmulPreferenceSetAttribute(&pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &mask, sizeof(mask)));
        check(cublasLtMatmulAlgoGetHeuristic(prefill_lt, &op, &weights, &input, &output, &output, &pref, 1, &plan, &count));
        if (!count) check(CUBLAS_STATUS_NOT_SUPPORTED);
        check(cublasLtMatmul(prefill_lt, &op, &one, w, &weights, x, &input, &zero, y, &output, y, &output,
                             &plan.algo, nullptr, 0, st));
    }
#endif
    // NCX_TRUNK_F32 (opt-in): on pre-Volta CUDA (sm < 70, arch bf16_f32) a dequantised trunk weight sits in
    // d_wscratch, so bf16_f32_scratch() refuses it (w == d_wscratch) and nc_bf16_linear() falls into its 4-row
    // GEMV loop, which re-reads the whole weight matrix once per 4 rows (M/4 weight passes per GEMM). A dedicated
    // FP32 scratch keeps the cuBLAS SGEMM path open for those calls. Same guard set as bf16_f32_scratch()
    // (M > 8, main stream only); on allocation failure the GEMV fallback stays. On sm_60 the FP16 trunk path
    // discussed in #12109 is the faster route; this one targets sm_61/62, where FP16 runs at a fraction of FP32.
    float* d_trunk_f32 = nullptr;
