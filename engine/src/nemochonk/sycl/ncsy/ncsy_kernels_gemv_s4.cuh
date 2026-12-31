// ncsy: ncsy_kernels_gemv_s4.cuh - part 02 of the ncsy_kernels split. S4 dequant dots and gemv launches (M=1 and multi-row)
// ---------------------------------------------------------------------------------------------
inline float s4_dot16(uint64_t w, const float* xv, float sx) {
    float s = 0.f;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const uint32_t q = static_cast<uint32_t>(w >> (4 * j)) & 15u;
        s += static_cast<float>(q) * xv[j];
    }
    return 2.0f * s - 15.0f * sx;
}

template <int R>
inline void gemv_s4r_m1_launch(sycl::queue& q, const uint8_t* W, int N, int K, const float* x, float* y) {
    const size_t nsg = static_cast<size_t>(N) / R;
    const size_t gsz = (nsg + 3) / 4 * 4 * 16;
    const size_t halfK = static_cast<size_t>(K) >> 1;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gsz, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const size_t sgi = it.get_global_id(0) >> 4;
            const int l = static_cast<int>(sg.get_local_linear_id());
            if (sgi >= static_cast<size_t>(N) / R) return;
            const int n0 = static_cast<int>(sgi) * R;
            const uint8_t* wq = W + static_cast<size_t>(n0) * halfK;
            const sycl::half* sc = reinterpret_cast<const sycl::half*>(W + static_cast<size_t>(N) * halfK) + static_cast<size_t>(n0) * (K >> 6);
            float acc[R];
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = 0.f;
            const int ns = K >> 8;
#pragma unroll 2
            for (int s = 0; s < ns; ++s) {
                const int k = (s << 8) + l * 16;
                float xv[16];
                const sycl::vec<float, 4>* xp = reinterpret_cast<const sycl::vec<float, 4>*>(x + k);
                float sx = 0.f;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const sycl::vec<float, 4> t = xp[j];
                    xv[4 * j] = t[0]; xv[4 * j + 1] = t[1]; xv[4 * j + 2] = t[2]; xv[4 * j + 3] = t[3];
                    sx += (t[0] + t[1]) + (t[2] + t[3]);
                }
                uint64_t wv[R];
                float sv[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    wv[r] = *reinterpret_cast<const uint64_t*>(wq + static_cast<size_t>(r) * halfK + (k >> 1));
                    sv[r] = static_cast<float>(sc[static_cast<size_t>(r) * (K >> 6) + (k >> 6)]);
                }
#pragma unroll
                for (int r = 0; r < R; ++r) acc[r] += s4_dot16(wv[r], xv, sx) * sv[r];
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float s = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
                if (l == 0) y[n0 + r] = s;
            }
        });
    });
}

// Row-invariant M activation rows (MB at a time), R output rows per sub-group.
// For MB <= 4: hoists xv[MB][16] + sx[MB] once and unpacks 16 4-bit weights ONCE per row across all MB tokens (4x fewer unpacks, bit-exact to M=1!).
template <int MB, int R = 1>
inline void gemv_s4r_mb_launch(sycl::queue& q, const uint8_t* W, int N, int K, const float* X, float* Y, int M0, int Mcnt) {
    const size_t nsg = static_cast<size_t>(N) / R;
    const size_t gsz = (nsg + 3) / 4 * 4 * 16;
    const size_t halfK = static_cast<size_t>(K) >> 1;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gsz, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const size_t sgi = it.get_global_id(0) >> 4;
            const int l = static_cast<int>(sg.get_local_linear_id());
            if (sgi >= nsg) return;
            const int n0 = static_cast<int>(sgi) * R;
            const uint8_t* wq = W + static_cast<size_t>(n0) * halfK;
            const sycl::half* sc = reinterpret_cast<const sycl::half*>(W + static_cast<size_t>(N) * halfK) + static_cast<size_t>(n0) * (K >> 6);
            float acc[R][MB];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int m = 0; m < MB; ++m) acc[r][m] = 0.f;
            const int ns = K >> 8;
            if constexpr (MB <= 4) {
                const float* xp_base[MB];
#pragma unroll
                for (int m = 0; m < MB; ++m) xp_base[m] = X + static_cast<size_t>(M0 + (m < Mcnt ? m : Mcnt - 1)) * K;
                for (int s = 0; s < ns; ++s) {
                    const int k = (s << 8) + l * 16;
                    float xv[MB][16];
                    float sx[MB];
#pragma unroll
                    for (int m = 0; m < MB; ++m) {
                        const sycl::vec<float, 4>* xp = reinterpret_cast<const sycl::vec<float, 4>*>(xp_base[m] + k);
                        float sm = 0.f;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const sycl::vec<float, 4> t = xp[j];
                            xv[m][4 * j] = t[0]; xv[m][4 * j + 1] = t[1]; xv[m][4 * j + 2] = t[2]; xv[m][4 * j + 3] = t[3];
                            sm += (t[0] + t[1]) + (t[2] + t[3]);
                        }
                        sx[m] = sm;
                    }
                    uint64_t wv[R];
                    float sv[R];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        wv[r] = *reinterpret_cast<const uint64_t*>(wq + static_cast<size_t>(r) * halfK + (k >> 1));
                        sv[r] = static_cast<float>(sc[static_cast<size_t>(r) * (K >> 6) + (k >> 6)]);
                    }
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        float wf[16];
                        const uint64_t w64 = wv[r];
#pragma unroll
                        for (int j = 0; j < 16; ++j) wf[j] = static_cast<float>(static_cast<uint32_t>(w64 >> (4 * j)) & 15u);
                        const float svr = sv[r];
#pragma unroll
                        for (int m = 0; m < MB; ++m) {
                            float p = 0.f;
#pragma unroll
                            for (int j = 0; j < 16; ++j) p += wf[j] * xv[m][j];
                            acc[r][m] += (2.0f * p - 15.0f * sx[m]) * svr;
                        }
                    }
                }
            } else {
                for (int s = 0; s < ns; ++s) {
                    const int k = (s << 8) + l * 16;
                    uint64_t wv[R];
                    float sv[R];
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        wv[r] = *reinterpret_cast<const uint64_t*>(wq + static_cast<size_t>(r) * halfK + (k >> 1));
                        sv[r] = static_cast<float>(sc[static_cast<size_t>(r) * (K >> 6) + (k >> 6)]);
                    }
#pragma unroll
                    for (int m = 0; m < MB; ++m) {
                        const float* xr = X + static_cast<size_t>(M0 + (m < Mcnt ? m : Mcnt - 1)) * K + k;
                        float xv[16];
                        const sycl::vec<float, 4>* xp = reinterpret_cast<const sycl::vec<float, 4>*>(xr);
                        float sx = 0.f;
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const sycl::vec<float, 4> t = xp[j];
                            xv[4 * j] = t[0]; xv[4 * j + 1] = t[1]; xv[4 * j + 2] = t[2]; xv[4 * j + 3] = t[3];
                            sx += (t[0] + t[1]) + (t[2] + t[3]);
                        }
#pragma unroll
                        for (int r = 0; r < R; ++r) acc[r][m] += s4_dot16(wv[r], xv, sx) * sv[r];
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int m = 0; m < MB; ++m) {
                    const float s = sycl::reduce_over_group(sg, acc[r][m], sycl::plus<float>());
                    if (l == 0 && m < Mcnt) Y[static_cast<size_t>(M0 + m) * N + n0 + r] = s;
                }
            }
        });
    });
}

inline void gemv_s4r(sycl::queue& q, const uint8_t* W, int N, int K, const float* X, float* Y, int M) {
    if (M == 1) {
        if (N % 4 == 0) gemv_s4r_m1_launch<4>(q, W, N, K, X, Y); else gemv_s4r_m1_launch<1>(q, W, N, K, X, Y);
        return;
    }
    int m0 = 0;
    while (m0 < M) {
        const int rem = M - m0;
        if (rem >= 5) { const int mc = std::min(8, rem); gemv_s4r_mb_launch<8, 1>(q, W, N, K, X, Y, m0, mc); m0 += mc; }
        else if (rem == 4) {
            if (N % 4 == 0) gemv_s4r_mb_launch<4, 4>(q, W, N, K, X, Y, m0, 4);
            else gemv_s4r_mb_launch<4, 1>(q, W, N, K, X, Y, m0, 4);
            m0 += 4;
        } else if (rem == 3) {
            if (N % 4 == 0) gemv_s4r_mb_launch<3, 4>(q, W, N, K, X, Y, m0, 3);
            else gemv_s4r_mb_launch<3, 1>(q, W, N, K, X, Y, m0, 3);
            m0 += 3;
        } else if (rem >= 2) {
            if (N % 4 == 0) gemv_s4r_mb_launch<2, 4>(q, W, N, K, X, Y, m0, 2);
            else gemv_s4r_mb_launch<2, 1>(q, W, N, K, X, Y, m0, 2);
            m0 += 2;
        } else {
            if (N % 4 == 0) gemv_s4r_m1_launch<4>(q, W, N, K, X + static_cast<size_t>(m0) * K, Y + static_cast<size_t>(m0) * N);
            else gemv_s4r_m1_launch<1>(q, W, N, K, X + static_cast<size_t>(m0) * K, Y + static_cast<size_t>(m0) * N);
            m0 += 1;
        }
    }
}

// Row-invariant vectorized F32 GEMV for M=1..8 (K % 64 == 0): 100% bit-exact across M=1 and M=2..8!
template <int MB, int R>
inline void gemv_f32_mb_launch(sycl::queue& q, const uint8_t* W, int N, int K, const float* X, float* Y, int M0, int Mcnt) {
    const size_t nsg = static_cast<size_t>(N / R);
    const size_t gsz = (nsg * 16 + 63) / 64 * 64;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gsz, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const size_t sgi = it.get_global_id(0) >> 4;
            const int l = static_cast<int>(sg.get_local_linear_id());
            if (sgi >= nsg) return;
            const int n0 = static_cast<int>(sgi) * R;
            const float* wf_base = reinterpret_cast<const float*>(W) + static_cast<size_t>(n0) * K;
            float acc[R][MB];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int m = 0; m < MB; ++m) acc[r][m] = 0.f;
            const int ns = K >> 6;
            for (int s = 0; s < ns; ++s) {
                const int k = (s << 6) + l * 4;
                sycl::vec<float, 4> wv[R];
#pragma unroll
                for (int r = 0; r < R; ++r)
                    wv[r] = *reinterpret_cast<const sycl::vec<float, 4>*>(wf_base + static_cast<size_t>(r) * K + k);
#pragma unroll
                for (int m = 0; m < MB; ++m) {
                    const sycl::vec<float, 4> xv = *reinterpret_cast<const sycl::vec<float, 4>*>(X + static_cast<size_t>(M0 + (m < Mcnt ? m : Mcnt - 1)) * K + k);
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        float p = 0.f;
                        p += wv[r][0] * xv[0];
                        p += wv[r][1] * xv[1];
                        p += wv[r][2] * xv[2];
                        p += wv[r][3] * xv[3];
                        acc[r][m] += p;
                    }
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
#pragma unroll
                for (int m = 0; m < MB; ++m) {
                    const float s = sycl::reduce_over_group(sg, acc[r][m], sycl::plus<float>());
                    if (l == 0 && m < Mcnt) Y[static_cast<size_t>(M0 + m) * N + n0 + r] = s;
                }
            }
        });
    });
}

inline void gemv_f32(sycl::queue& q, const uint8_t* W, int N, int K, const float* X, float* Y, int M) {
    int m0 = 0;
    while (m0 < M) {
        const int rem = M - m0;
        if (rem >= 5) { const int mc = std::min(8, rem); gemv_f32_mb_launch<8, 1>(q, W, N, K, X, Y, m0, mc); m0 += mc; }
        else if (rem == 4) { if (N % 4 == 0) gemv_f32_mb_launch<4, 4>(q, W, N, K, X, Y, m0, 4); else gemv_f32_mb_launch<4, 1>(q, W, N, K, X, Y, m0, 4); m0 += 4; }
        else if (rem == 3) { if (N % 4 == 0) gemv_f32_mb_launch<3, 4>(q, W, N, K, X, Y, m0, 3); else gemv_f32_mb_launch<3, 1>(q, W, N, K, X, Y, m0, 3); m0 += 3; }
        else if (rem == 2) { if (N % 4 == 0) gemv_f32_mb_launch<2, 4>(q, W, N, K, X, Y, m0, 2); else gemv_f32_mb_launch<2, 1>(q, W, N, K, X, Y, m0, 2); m0 += 2; }
        else { if (N % 4 == 0) gemv_f32_mb_launch<1, 4>(q, W, N, K, X, Y, m0, 1); else gemv_f32_mb_launch<1, 1>(q, W, N, K, X, Y, m0, 1); m0 += 1; }
    }
}

inline bool gemv1(sycl::queue& q, int code, const uint8_t* W, int N, int K, const float* x, float* y, const uint8_t* e8p);
inline void gemv(sycl::queue& q, int code, const uint8_t* W, int N, int K, const float* X, float* Y, int M, const uint8_t* e8p) {
    if (code == C_S8R) { gemv_s8r(q, W, N, K, X, Y, M); return; }
    if (code == C_S4R) { gemv_s4r(q, W, N, K, X, Y, M); return; }
    if (code == C_BF16 && M <= 8 && K % 128 == 0) {
        gemv_bf16(q, W, N, K, X, Y, M);
        return;
    }
    if (code == C_F32 && M <= 8 && K % 64 == 0) {
        gemv_f32(q, W, N, K, X, Y, M);
        return;
    }
    if (M == 1 && code != C_F32 && (code != C_S8K || N <= 1024) && gemv1(q, code, W, N, K, X, Y, e8p)) return;
    switch (code) {
        case C_S2K: gemv_code<C_S2K>(q, W, N, K, X, Y, M, e8p); break;
        case C_S3K: gemv_code<C_S3K>(q, W, N, K, X, Y, M, e8p); break;
        case C_S4K: gemv_code<C_S4K>(q, W, N, K, X, Y, M, e8p); break;
        case C_S5K: gemv_code<C_S5K>(q, W, N, K, X, Y, M, e8p); break;
        case C_S6K: gemv_code<C_S6K>(q, W, N, K, X, Y, M, e8p); break;
        case C_E8P: gemv_code<C_E8P>(q, W, N, K, X, Y, M, e8p); break;
        case C_S8K: gemv_code<C_S8K>(q, W, N, K, X, Y, M, e8p); break;
        case C_MXFP4: gemv_code<C_MXFP4>(q, W, N, K, X, Y, M, e8p); break;
        case C_BF16: gemv_code<C_BF16>(q, W, N, K, X, Y, M, e8p); break;
        case C_F32: gemv_code<C_F32>(q, W, N, K, X, Y, M, e8p); break;
        default: break;
    }
}

// ---------------------------------------------------------------------------------------------
// grouped small-M gemm for the routed experts of a prefill chunk: one launch covers every (expert, 8-row tile, output row)
//   tile: weights of one expert matrix, rows [row0, row0+nrows) of the expert-sorted activation buffer X[., K]
//   Y row = ymap ? ymap[row] : row ; Y[(row)*N + n] = W[n] . X[row]
// ---------------------------------------------------------------------------------------------
// Private device tags. Neither value is a wire format.
constexpr int C_E8P4 = 32, C_S3K4 = 33;
// Native routed projections are [4096,768] and [768,4096]. In the
// BMG working copy of E8P and S3K, one group holds the same 256 K
// positions for four consecutive output channels. Keep the low words,
// optional S3K high words, FP16 multipliers and byte scales in separate
// planes. This is a permutation of the original 70 or 102 bytes/block.
struct ExpertRows4 {
    static constexpr int blocks = 768 * 4096 / 256;
    static constexpr int groups = blocks / 4;
    static constexpr int lo_bytes = 64 * blocks;
    static int multipliers(int code) { return (code == C_S3K ? 96 : 64) * blocks; }
    static int group(int n, int K, int i) { return (n / 4) * (K / 256) + i; }
    static int word(int g, int l, int r) { return (g * 16 + l) * 4 + r; }
    static int scale(int g, int s, int r) { return (g * 4 + s) * 4 + r; }

    static void pack(const uint8_t* src, uint8_t* dst, int K, int code, int g, int l) {
        const bool s3 = code == C_S3K;
        const int step = K / 256;
        const int first = (g / step) * 4 * step + g % step;
        uint8_t* mult = dst + multipliers(code);
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint8_t* p = src + (first + r * step) * (s3 ? 102 : 70);
            const int idx = word(g, l, r);
            const auto* pair = reinterpret_cast<const uint16_t*>(p + 6 + 4 * l);
            reinterpret_cast<uint32_t*>(dst)[idx] = uint32_t(pair[0]) | (uint32_t(pair[1]) << 16);
            if (s3) reinterpret_cast<uint16_t*>(dst + lo_bytes)[idx] = reinterpret_cast<const uint16_t*>(p + 70)[l];
            if (!l) reinterpret_cast<uint16_t*>(mult)[g * 4 + r] = *reinterpret_cast<const uint16_t*>(p);
            if (l < 4) mult[2 * blocks + scale(g, l, r)] = p[2 + l];
        }
    }

    static float factor(const uint8_t* W, int code, int g, int s, int r) {
        const auto* mult = W + multipliers(code);
        return rd_half(mult + (4 * g + r) * 2) * div255(mult[2 * blocks + scale(g, s, r)]);
    }
};


struct Tile {
    const uint8_t* W;
    int32_t code;
    int32_t row0;
    int32_t nrows;
    int32_t pad;
};

template <int CODE, int MB>
inline void tile_body(const uint8_t* W, int N, int K, int n, const float* const* xp, float* acc, int l, const uint8_t* e8p) {
    if constexpr (CODE == C_E8P4 || CODE == C_S3K4) {
        constexpr int base = CODE == C_E8P4 ? C_E8P : C_S3K;
        const int r = n & 3;
        for (int i = 0; i < K / 256; ++i) {
            const int g = ExpertRows4::group(n, K, i);
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int index = ExpertRows4::word(g, j, r);
                const uint32_t lo = reinterpret_cast<const uint32_t*>(W)[index];
                const float scale = ExpertRows4::factor(W, base, g, j / 4, r);
                float weight;
                if constexpr (CODE == C_E8P4) {
                    const uint32_t enc = lo >> ((l >> 3) * 16);
                    const float mag = e8p[8 * (enc & 255) + (l & 7)];
                    weight = ((enc >> (8 + (l & 7))) & 1 ? -mag : mag) * scale;
                } else {
                    const uint32_t hi = reinterpret_cast<const uint16_t*>(W + ExpertRows4::lo_bytes)[index];
                    const uint32_t v = ((lo >> (2 * l)) & 3u) | (((hi >> l) & 1u) << 2);
                    weight = (static_cast<float>(v) - 3.5f) * scale;
                }
#pragma unroll
                for (int m = 0; m < MB; ++m) acc[m] += weight * xp[m][i * 256 + 16 * j + l];
            }
        }
    } else if constexpr (CODE >= 2 && CODE <= 8) {
        constexpr int BS = (CODE == 2) ? 70 : (CODE == 3) ? 102 : (CODE == 4) ? 134 : (CODE == 5) ? 166 : (CODE == 6) ? 198 : (CODE == 7) ? 70 : 262;
        const int nsb = K >> 8;
        const uint8_t* rp = W + static_cast<size_t>(n) * nsb * BS;
        for (int i = 0; i < nsb; ++i) {
            const uint8_t* bp = rp + static_cast<size_t>(i) * BS;
            const float D = rd_half(bp);
            const uint8_t* pl = bp + 6;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int t = l + 16 * j;
                const float eff = D * (div255(bp[2 + (j >> 2)]));
                const float w = sb_weight<CODE>(pl, t, eff, e8p);
#pragma unroll
                for (int m = 0; m < MB; ++m) acc[m] += w * xp[m][(i << 8) + t];
            }
        }
    } else {  // MXFP4
        const uint8_t* wr = W + static_cast<size_t>(n) * (K >> 1);
        const uint8_t* sr = W + static_cast<size_t>(N) * (K >> 1) + static_cast<size_t>(n) * (K >> 5);
        for (int k0 = 0; k0 < K; k0 += 32) {
            const int k = k0 + l * 2;
            const int byte = wr[k >> 1];
            const float sc = ue8m0(sr[k0 >> 5]);
            const float w0 = mx_lut(byte & 15) * sc, w1 = mx_lut(byte >> 4) * sc;
#pragma unroll
            for (int m = 0; m < MB; ++m) acc[m] += w0 * xp[m][k] + w1 * xp[m][k + 1];
        }
    }
}

inline void gemm_grouped(sycl::queue& q, const Tile* tiles, int ntiles, int N, int K, const float* X, float* Y, const int32_t* ymap, const uint8_t* e8p) {
    if (ntiles <= 0) return;
    const size_t gsz = (static_cast<size_t>(ntiles) * N * 16 + 63) / 64 * 64;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gsz, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const size_t row = it.get_global_id(0) >> 4;
            const int l = static_cast<int>(sg.get_local_linear_id());
            if (row >= static_cast<size_t>(ntiles) * N) return;
            const int ti = static_cast<int>(row / N), n = static_cast<int>(row % N);
            const Tile tl = tiles[ti];
            // two passes of 4 rows (keeps the register use of the 8-codec switch below the spill limit)
            for (int hb = 0; hb < 2; ++hb) {
                const int r0 = hb * 4;
                if (r0 >= tl.nrows) break;
                const int cnt = sycl::min(4, tl.nrows - r0);
                const float* xp[4];
                for (int m = 0; m < 4; ++m) xp[m] = X + static_cast<size_t>(tl.row0 + r0 + (m < cnt ? m : cnt - 1)) * K;
                float acc[4];
                for (int m = 0; m < 4; ++m) acc[m] = 0.f;
                switch (tl.code) {
                    case C_S2K: tile_body<C_S2K, 4>(tl.W, N, K, n, xp, acc, l, e8p); break;
                    case C_S3K: tile_body<C_S3K, 4>(tl.W, N, K, n, xp, acc, l, e8p); break;
                    case C_S3K4: tile_body<C_S3K4, 4>(tl.W, N, K, n, xp, acc, l, e8p); break;
                    case C_S4K: tile_body<C_S4K, 4>(tl.W, N, K, n, xp, acc, l, e8p); break;
                    case C_S5K: tile_body<C_S5K, 4>(tl.W, N, K, n, xp, acc, l, e8p); break;
                    case C_S6K: tile_body<C_S6K, 4>(tl.W, N, K, n, xp, acc, l, e8p); break;
                    case C_E8P: tile_body<C_E8P, 4>(tl.W, N, K, n, xp, acc, l, e8p); break;
                    case C_E8P4: tile_body<C_E8P4, 4>(tl.W, N, K, n, xp, acc, l, e8p); break;
                    case C_S8K: tile_body<C_S8K, 4>(tl.W, N, K, n, xp, acc, l, e8p); break;
                    default: tile_body<C_MXFP4, 4>(tl.W, N, K, n, xp, acc, l, e8p); break;
                }
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    const float s = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
                    if (l == 0 && m < cnt) {
                        const int r = tl.row0 + r0 + m;
                        Y[static_cast<size_t>(ymap ? ymap[r] : r) * N + n] = s;
                    }
                }
            }
        });
    });
}

// FWHT-128 of the 128-blocks of the rows of X whose flag is set (flags per row)
inline void fwht128_flagged(sycl::queue& q, float* X, int nrows, int blocks_per_row, const uint8_t* flag) {
    const size_t nblocks = static_cast<size_t>(nrows) * blocks_per_row;
    const size_t gsz = (nblocks * 16 + 63) / 64 * 64;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gsz, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const size_t b = it.get_global_id(0) >> 4;
            const int l = static_cast<int>(sg.get_local_linear_id());
            if (b >= nblocks) return;
            if (!flag[b / blocks_per_row]) return;
            float v[8];
            float* p = X + b * 128 + l * 8;
#pragma unroll
            for (int e = 0; e < 8; ++e) v[e] = p[e];
#pragma unroll
            for (int s = 1; s < 8; s <<= 1) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if ((e & s) == 0) { const float a = v[e], c = v[e + s]; v[e] = a + c; v[e + s] = a - c; }
                }
            }
#pragma unroll
            for (int s = 1; s < 16; s <<= 1) {
                const bool hi = (l & s) != 0;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float o = sycl::permute_group_by_xor(sg, v[e], static_cast<unsigned>(s));
                    v[e] = hi ? (o - v[e]) : (v[e] + o);
                }
            }
            constexpr float inv = 0.08838834764831845f;
#pragma unroll
            for (int e = 0; e < 8; ++e) p[e] = v[e] * inv;
        });
    });
}

// Fused prologue of the decode expert GEMVs: X[row] = [relu2](src[row * src_stride]) and then FWHT-128 of its 128-blocks when flag[row] is set.
// replicate (src_stride 0, no relu2) + rotate for the input of w1; relu2 (src = X, in place) + rotate for the input of w2.  One launch instead of two.
template <bool RELU2>
inline void fwht128_flagged_src(sycl::queue& q, const float* src, size_t src_stride, float* X, int nrows, int blocks_per_row, const uint8_t* flag) {
    const size_t nblocks = static_cast<size_t>(nrows) * blocks_per_row;
    const size_t gsz = (nblocks * 16 + 63) / 64 * 64;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gsz, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const size_t b = it.get_global_id(0) >> 4;
            const int l = static_cast<int>(sg.get_local_linear_id());
            if (b >= nblocks) return;
            const size_t row = b / blocks_per_row, blk = b % blocks_per_row;
            const float* sp = src + row * src_stride + blk * 128 + l * 8;
            float* p = X + b * 128 + l * 8;
            float v[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                v[e] = sp[e];
                if constexpr (RELU2) {
                    const float c = 16.0f * sycl::tanh(v[e] * (1.0f / 16.0f));
                    const float r = c > 0.f ? c : 0.f;
                    v[e] = r * r;
                }
            }
            if (flag[row]) {
#pragma unroll
                for (int s = 1; s < 8; s <<= 1) {
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        if ((e & s) == 0) { const float a = v[e], c = v[e + s]; v[e] = a + c; v[e + s] = a - c; }
                    }
                }
#pragma unroll
                for (int s = 1; s < 16; s <<= 1) {
                    const bool hi = (l & s) != 0;
#pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        const float o = sycl::permute_group_by_xor(sg, v[e], static_cast<unsigned>(s));
                        v[e] = hi ? (o - v[e]) : (v[e] + o);
                    }
                }
                constexpr float inv = 0.08838834764831845f;
#pragma unroll
                for (int e = 0; e < 8; ++e) v[e] *= inv;
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) p[e] = v[e];
        });
    });
}

// ---------------------------------------------------------------------------------------------
// batched single-row gemv over up to 10 items with different weights / codecs (one launch for all routed experts of a decode token)
// item i: y_i[n] = W_i[n] . x_i  (N and K are the same for all items of one call)
// ---------------------------------------------------------------------------------------------
struct MultiItem {
    const uint8_t* W;
    const float* x;
    float* y;
    int code;
    int pad;
};

// one output row of a single-row product, K split over nparts sub-groups (part = this sub-group's index)
template <int CODE>
inline float dot_row1(const uint8_t* W, int N, int K, int n, const float* x, int l, const uint8_t* e8p, int part = 0, int nparts = 1) {
    float acc = 0.f;
    if constexpr (CODE >= 2 && CODE <= 8) {
        constexpr int BS = (CODE == 2) ? 70 : (CODE == 3) ? 102 : (CODE == 4) ? 134 : (CODE == 5) ? 166 : (CODE == 6) ? 198 : (CODE == 7) ? 70 : 262;
        const int nsb = K >> 8;
        const uint8_t* rp = W + static_cast<size_t>(n) * nsb * BS;
        for (int i = part; i < nsb; i += nparts) {
            const uint8_t* bp = rp + static_cast<size_t>(i) * BS;
            const float D = rd_half(bp);
            const uint8_t* pl = bp + 6;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const int t = l + 16 * j;
                const float eff = D * (div255(bp[2 + (j >> 2)]));
                acc += sb_weight<CODE>(pl, t, eff, e8p) * x[(i << 8) + t];
            }
        }
    } else if constexpr (CODE == C_MXFP4) {
        const uint8_t* wr = W + static_cast<size_t>(n) * (K >> 1);
        const uint8_t* sr = W + static_cast<size_t>(N) * (K >> 1) + static_cast<size_t>(n) * (K >> 5);
        for (int k0 = part * 32; k0 < K; k0 += 32 * nparts) {  // 32-weight blocks (one scale each) per part, 2 weights per lane
            const int k = k0 + l * 2;
            const int byte = wr[k >> 1];
            const float sc = ue8m0(sr[k0 >> 5]);
            acc += (mx_lut(byte & 15) * x[k] + mx_lut(byte >> 4) * x[k + 1]) * sc;
        }
    } else if constexpr (CODE == C_BF16) {
        const uint16_t* wr = reinterpret_cast<const uint16_t*>(W) + static_cast<size_t>(n) * K;
        for (int k0 = part * 16; k0 < K; k0 += 16 * nparts) acc += bf16f(wr[k0 + l]) * x[k0 + l];
    } else {  // F32
        const float* wr = reinterpret_cast<const float*>(W) + static_cast<size_t>(n) * K;
        for (int k0 = part * 16; k0 < K; k0 += 16 * nparts) acc += wr[k0 + l] * x[k0 + l];
    }
    return acc;
}

constexpr int kSplit = 4;  // sub-groups per row in the single-row kernels

template <int CODE>
inline void gemv1_launch(sycl::queue& q, const uint8_t* W, int N, int K, const float* x, float* y, const uint8_t* e8p) {
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(16 * 4), h);
        h.parallel_for(sycl::nd_range<1>(static_cast<size_t>(N) * 16 * kSplit, 16 * kSplit), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const int n = static_cast<int>(it.get_group(0));
            const int l = static_cast<int>(sg.get_local_linear_id());
            const int part = static_cast<int>(it.get_local_id(0)) >> 4;
            float acc = dot_row1<CODE>(W, N, K, n, x, l, e8p, part, kSplit);
            acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (l == 0) red[part] = acc;
            sycl::group_barrier(it.get_group());
            if (it.get_local_id(0) == 0) y[n] = red[0] + red[1] + red[2] + red[3];
        });
    });
}

inline bool gemv1(sycl::queue& q, int code, const uint8_t* W, int N, int K, const float* x, float* y, const uint8_t* e8p) {
    switch (code) {
        case C_S2K: gemv1_launch<C_S2K>(q, W, N, K, x, y, e8p); break;
        case C_S3K: gemv1_launch<C_S3K>(q, W, N, K, x, y, e8p); break;
        case C_S4K: gemv1_launch<C_S4K>(q, W, N, K, x, y, e8p); break;
        case C_S5K: gemv1_launch<C_S5K>(q, W, N, K, x, y, e8p); break;
        case C_S6K: gemv1_launch<C_S6K>(q, W, N, K, x, y, e8p); break;
        case C_E8P: gemv1_launch<C_E8P>(q, W, N, K, x, y, e8p); break;
        case C_S8K: gemv1_launch<C_S8K>(q, W, N, K, x, y, e8p); break;
        case C_MXFP4: gemv1_launch<C_MXFP4>(q, W, N, K, x, y, e8p); break;
        case C_BF16: gemv1_launch<C_BF16>(q, W, N, K, x, y, e8p); break;
        case C_F32: gemv1_launch<C_F32>(q, W, N, K, x, y, e8p); break;
        default: return false;
    }
    return true;
}

// ---------------------------------------------------------------------------------------------
// Lane-contiguous decode of one row (K % 256 == 0 for the superblock codecs, K % 512 == 0 for MXFP4): in every step lane l owns the 16 consecutive weights
// [16 l, 16 l + 16) of the step's 256 (superblock codecs) or 16-weight run, reads their packed bytes with 16/32-bit loads and the 16 activations with four
// 128-bit loads.  Same arithmetic as dot_row1 (weight = eff * code), only the order of the additions differs.
