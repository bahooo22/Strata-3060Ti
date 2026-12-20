// ncsy: ncsy_kernels_part02.cuh - part 02 of the ncsy_kernels split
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
// ---------------------------------------------------------------------------------------------
inline float ld_f16(const uint8_t* p) { return static_cast<float>(sycl::bit_cast<sycl::half>(*reinterpret_cast<const uint16_t*>(p))); }
inline void ld_x16(const float* x, float* xv) {
    const sycl::vec<float, 4>* xp = reinterpret_cast<const sycl::vec<float, 4>*>(x);
#pragma unroll
    for (int j = 0; j < 4; ++j) { const sycl::vec<float, 4> t = xp[j]; xv[4 * j] = t[0]; xv[4 * j + 1] = t[1]; xv[4 * j + 2] = t[2]; xv[4 * j + 3] = t[3]; }
}
inline float xsign(float x, uint32_t neg) { return sycl::bit_cast<float>(sycl::bit_cast<uint32_t>(x) ^ (neg << 31)); }

template <int CODE>
inline float dot_lc(const uint8_t* W, int N, int K, int n, const float* x, int l, const uint8_t* e8p) {
    float acc = 0.f;
    if constexpr (CODE == C_E8P) {
        const int nsb = K >> 8;
        const uint8_t* rp = W + static_cast<size_t>(n) * nsb * 70;
        for (int i = 0; i < nsb; ++i) {
            const uint8_t* bp = rp + static_cast<size_t>(i) * 70;
            const float eff = ld_f16(bp) * (div255(bp[2 + (l >> 2)]));
            const uint32_t b0 = *reinterpret_cast<const uint16_t*>(bp + 6 + 4 * l), b1 = *reinterpret_cast<const uint16_t*>(bp + 6 + 4 * l + 2);
            const uint64_t m0 = *reinterpret_cast<const uint64_t*>(e8p + (b0 & 255u) * 8), m1 = *reinterpret_cast<const uint64_t*>(e8p + (b1 & 255u) * 8);
            const uint32_t s0 = b0 >> 8, s1 = b1 >> 8;
            float xv[16];
            ld_x16(x + (i << 8) + 16 * l, xv);
            float s = 0.f;
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                s += static_cast<float>(static_cast<uint32_t>(m0 >> (8 * k)) & 255u) * xsign(xv[k], (s0 >> k) & 1u);
                s += static_cast<float>(static_cast<uint32_t>(m1 >> (8 * k)) & 255u) * xsign(xv[8 + k], (s1 >> k) & 1u);
            }
            acc += s * eff;
        }
    } else if constexpr (CODE == C_S3K) {
        const int nsb = K >> 8;
        const uint8_t* rp = W + static_cast<size_t>(n) * nsb * 102;
        for (int i = 0; i < nsb; ++i) {
            const uint8_t* bp = rp + static_cast<size_t>(i) * 102;
            const float eff = ld_f16(bp) * (div255(bp[2 + (l >> 2)]));
            const uint8_t* pl = bp + 6;
            const uint32_t L = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pl + 4 * l)) | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pl + 4 * l + 2)) << 16);
            const uint32_t H = *reinterpret_cast<const uint16_t*>(pl + 64 + 2 * l);
            float xv[16];
            ld_x16(x + (i << 8) + 16 * l, xv);
            float s = 0.f, sx = 0.f;
#pragma unroll
            for (int m = 0; m < 16; ++m) {
                const uint32_t q = ((L >> (2 * m)) & 3u) | (((H >> m) & 1u) << 2);
                s += static_cast<float>(q) * xv[m];
                sx += xv[m];
            }
            acc += (s - 3.5f * sx) * eff;
        }
    } else if constexpr (CODE == C_MXFP4) {
        // 16 weights per lane and step, two lanes per 32-weight scale; E2M1 magnitudes are the fp16 values whose 3 low payload bits sit in the exponent / top mantissa
        // field, scaled by 2^-14 (folded into the scale as 2^14)
        const uint8_t* wr = W + static_cast<size_t>(n) * (K >> 1);
        const uint8_t* sr = W + static_cast<size_t>(N) * (K >> 1) + static_cast<size_t>(n) * (K >> 5);
        for (int k0 = 0; k0 < K; k0 += 256) {
            const int k = k0 + 16 * l;
            const uint64_t wv = *reinterpret_cast<const uint64_t*>(wr + (k >> 1));
            const float sc = ue8m0(sr[k >> 5]) * 16384.0f;
            float xv[16];
            ld_x16(x + k, xv);
            float s = 0.f;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint32_t nb = static_cast<uint32_t>(wv >> (4 * j)) & 15u;
                const uint16_t hb = static_cast<uint16_t>(((nb & 7u) << 9) | ((nb & 8u) << 12));
                s += static_cast<float>(sycl::bit_cast<sycl::half>(hb)) * xv[j];
            }
            acc += s * sc;
        }
    } else {
        acc = dot_row1<CODE>(W, N, K, n, x, l, e8p, 0, 1);
    }
    return acc;
}

// One 256-weight step (superblock `i`) of row n for lane l, with the lane's 16 activations xv already loaded; returns the lane's partial sum.
template <int CODE>
inline float step_lc(const uint8_t* W, int N, int K, int n, int i, const float* xv, int l, const uint8_t* e8p) {
    if constexpr (CODE == C_E8P) {
        const uint8_t* bp = W + (static_cast<size_t>(n) * (K >> 8) + i) * 70;
        const float eff = ld_f16(bp) * (div255(bp[2 + (l >> 2)]));
        const uint32_t b0 = *reinterpret_cast<const uint16_t*>(bp + 6 + 4 * l), b1 = *reinterpret_cast<const uint16_t*>(bp + 6 + 4 * l + 2);
        const uint64_t m0 = *reinterpret_cast<const uint64_t*>(e8p + (b0 & 255u) * 8), m1 = *reinterpret_cast<const uint64_t*>(e8p + (b1 & 255u) * 8);
        const uint32_t s0 = b0 >> 8, s1 = b1 >> 8;
        float s = 0.f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            s += static_cast<float>(static_cast<uint32_t>(m0 >> (8 * k)) & 255u) * xsign(xv[k], (s0 >> k) & 1u);
            s += static_cast<float>(static_cast<uint32_t>(m1 >> (8 * k)) & 255u) * xsign(xv[8 + k], (s1 >> k) & 1u);
        }
        return s * eff;
    } else if constexpr (CODE == C_S3K) {
        const uint8_t* bp = W + (static_cast<size_t>(n) * (K >> 8) + i) * 102;
        const float eff = ld_f16(bp) * (div255(bp[2 + (l >> 2)]));
        const uint8_t* pl = bp + 6;
        const uint32_t L = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pl + 4 * l)) | (static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(pl + 4 * l + 2)) << 16);
        const uint32_t H = *reinterpret_cast<const uint16_t*>(pl + 64 + 2 * l);
        float s = 0.f, sx = 0.f;
#pragma unroll
        for (int m = 0; m < 16; ++m) {
            const uint32_t q = ((L >> (2 * m)) & 3u) | (((H >> m) & 1u) << 2);
            s += static_cast<float>(q) * xv[m];
            sx += xv[m];
        }
        return (s - 3.5f * sx) * eff;
    } else {  // C_MXFP4
        const uint8_t* wr = W + static_cast<size_t>(n) * (K >> 1);
        const uint8_t* sr = W + static_cast<size_t>(N) * (K >> 1) + static_cast<size_t>(n) * (K >> 5);
        const int k = (i << 8) + 16 * l;
        const uint64_t wv = *reinterpret_cast<const uint64_t*>(wr + (k >> 1));
        const float sc = ue8m0(sr[k >> 5]) * 16384.0f;
        float s = 0.f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint32_t nb = static_cast<uint32_t>(wv >> (4 * j)) & 15u;
            const uint16_t hb = static_cast<uint16_t>(((nb & 7u) << 9) | ((nb & 8u) << 12));
            s += static_cast<float>(sycl::bit_cast<sycl::half>(hb)) * xv[j];
        }
        return s * sc;

    }
}

// R consecutive rows per sub-group: the lane's 16 activations are loaded once per step and used for all R rows (independent accumulators)
template <int CODE, int R>
inline void dot_lc_rows(const uint8_t* W, int N, int K, int n0, const float* x, int l, const uint8_t* e8p, float* acc) {
    const int nsb = K >> 8;
#pragma unroll
    for (int r = 0; r < R; ++r) acc[r] = 0.f;
    for (int i = 0; i < nsb; ++i) {
        float xv[16];
        ld_x16(x + (i << 8) + 16 * l, xv);
#pragma unroll
        for (int r = 0; r < R; ++r) acc[r] += step_lc<CODE>(W, N, K, n0 + r, i, xv, l, e8p);
    }
}

template <int R>
inline void gemv_multi_lcr(sycl::queue& q, const MultiItem* it_, int nitems, int N, int K, const uint8_t* e8p) {
    const size_t groups_per_item = static_cast<size_t>(N) / R;
    const size_t ngroups = static_cast<size_t>(nitems) * groups_per_item;
    const size_t gsz = (ngroups * 16 + 63) / 64 * 64;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gsz, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const size_t g = it.get_global_id(0) >> 4;
            const int l = static_cast<int>(sg.get_local_linear_id());
            if (g >= ngroups) return;
            const int idx = static_cast<int>(g / groups_per_item);
            const int n0 = static_cast<int>(g % groups_per_item) * R;
            const MultiItem& m = it_[idx];
            float acc[R];
            switch (m.code) {
                case C_E8P: dot_lc_rows<C_E8P, R>(m.W, N, K, n0, m.x, l, e8p, acc); break;
                case C_S3K: dot_lc_rows<C_S3K, R>(m.W, N, K, n0, m.x, l, e8p, acc); break;
                case C_MXFP4: dot_lc_rows<C_MXFP4, R>(m.W, N, K, n0, m.x, l, e8p, acc); break;
                default:
#pragma unroll
                    for (int r = 0; r < R; ++r) {
                        switch (m.code) {
                            case C_S2K: acc[r] = dot_row1<C_S2K>(m.W, N, K, n0 + r, m.x, l, e8p, 0, 1); break;
                            case C_S4K: acc[r] = dot_row1<C_S4K>(m.W, N, K, n0 + r, m.x, l, e8p, 0, 1); break;
                            case C_S5K: acc[r] = dot_row1<C_S5K>(m.W, N, K, n0 + r, m.x, l, e8p, 0, 1); break;
                            case C_S6K: acc[r] = dot_row1<C_S6K>(m.W, N, K, n0 + r, m.x, l, e8p, 0, 1); break;
                            default: acc[r] = dot_row1<C_S8K>(m.W, N, K, n0 + r, m.x, l, e8p, 0, 1); break;
                        }
                    }
                    break;
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float s = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
                if (l == 0) m.y[n0 + r] = s;
            }
        });
    });
}

inline bool lc_ok(int code, int K) { return (code == C_E8P || code == C_S3K) ? (K % 256 == 0) : (code == C_MXFP4 ? (K % 256 == 0) : false); }

// one sub-group per row; the codes E8P / S3K / MXFP4 take the lane-contiguous path, the rest dot_row1
inline void gemv_multi_lc(sycl::queue& q, const MultiItem* it_, int nitems, int N, int K, const uint8_t* e8p) {
    const size_t rows = static_cast<size_t>(nitems) * N;
    const size_t gsz = (rows * 16 + 63) / 64 * 64;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gsz, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const size_t row = it.get_global_id(0) >> 4;
            const int l = static_cast<int>(sg.get_local_linear_id());
            if (row >= rows) return;
            const int idx = static_cast<int>(row / N), n = static_cast<int>(row % N);
            const MultiItem& m = it_[idx];
            float acc = 0.f;
            switch (m.code) {
                case C_E8P: acc = dot_lc<C_E8P>(m.W, N, K, n, m.x, l, e8p); break;
                case C_S3K: acc = dot_lc<C_S3K>(m.W, N, K, n, m.x, l, e8p); break;
                case C_MXFP4: acc = dot_lc<C_MXFP4>(m.W, N, K, n, m.x, l, e8p); break;
                case C_S2K: acc = dot_row1<C_S2K>(m.W, N, K, n, m.x, l, e8p, 0, 1); break;
                case C_S4K: acc = dot_row1<C_S4K>(m.W, N, K, n, m.x, l, e8p, 0, 1); break;
                case C_S5K: acc = dot_row1<C_S5K>(m.W, N, K, n, m.x, l, e8p, 0, 1); break;
                case C_S6K: acc = dot_row1<C_S6K>(m.W, N, K, n, m.x, l, e8p, 0, 1); break;
                default: acc = dot_row1<C_S8K>(m.W, N, K, n, m.x, l, e8p, 0, 1); break;
            }
            acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (l == 0) m.y[n] = acc;
        });
    });
}

// short rows (K <= 1024: at most 4 superblocks): one sub-group per row, four rows per work-group
inline void gemv_multi_short(sycl::queue& q, const MultiItem* it_, int nitems, int N, int K, const uint8_t* e8p) {
    const size_t rows = static_cast<size_t>(nitems) * N;
    const size_t gsz = (rows * 16 + 63) / 64 * 64;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gsz, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const size_t row = it.get_global_id(0) >> 4;
            const int l = static_cast<int>(sg.get_local_linear_id());
            if (row >= rows) return;
            const int idx = static_cast<int>(row / N), n = static_cast<int>(row % N);
            const MultiItem& m = it_[idx];
            float acc = 0.f;
            switch (m.code) {
                case C_S2K: acc = dot_row1<C_S2K>(m.W, N, K, n, m.x, l, e8p, 0, 1); break;
                case C_S3K: acc = dot_row1<C_S3K>(m.W, N, K, n, m.x, l, e8p, 0, 1); break;
                case C_S4K: acc = dot_row1<C_S4K>(m.W, N, K, n, m.x, l, e8p, 0, 1); break;
                case C_S5K: acc = dot_row1<C_S5K>(m.W, N, K, n, m.x, l, e8p, 0, 1); break;
                case C_S6K: acc = dot_row1<C_S6K>(m.W, N, K, n, m.x, l, e8p, 0, 1); break;
                case C_E8P: acc = dot_row1<C_E8P>(m.W, N, K, n, m.x, l, e8p, 0, 1); break;
                case C_S8K: acc = dot_row1<C_S8K>(m.W, N, K, n, m.x, l, e8p, 0, 1); break;
                default: acc = dot_row1<C_MXFP4>(m.W, N, K, n, m.x, l, e8p, 0, 1); break;
            }
            acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (l == 0) m.y[n] = acc;
        });
    });
}

inline bool g_multi_lc = true;  // lane-contiguous expert GEMV (set false by the engine when the expert slabs are not 8-byte aligned, or by NCSY_OLD_MULTI)
inline void gemv_multi(sycl::queue& q, const MultiItem* it_, int nitems, int N, int K, const uint8_t* e8p) {
    if (g_multi_lc && K % 256 == 0) {
        static const int rw1 = std::getenv("NCSY_LCR1") ? std::atoi(std::getenv("NCSY_LCR1")) : 4, rw2 = std::getenv("NCSY_LCR2") ? std::atoi(std::getenv("NCSY_LCR2")) : 4;
        const int R = N >= 2048 ? rw1 : rw2;
        if (R == 4 && N % 4 == 0) gemv_multi_lcr<4>(q, it_, nitems, N, K, e8p);
        else if (R == 2 && N % 2 == 0) gemv_multi_lcr<2>(q, it_, nitems, N, K, e8p);
        else if (R == 8 && N % 8 == 0) gemv_multi_lcr<8>(q, it_, nitems, N, K, e8p);
        else if (R == 0) gemv_multi_lc(q, it_, nitems, N, K, e8p);
        else gemv_multi_lcr<1>(q, it_, nitems, N, K, e8p);
        return;
    }
    if (K <= 1024) { gemv_multi_short(q, it_, nitems, N, K, e8p); return; }
    const size_t rows = static_cast<size_t>(nitems) * N;
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<float, 1> red(sycl::range<1>(4), h);
        h.parallel_for(sycl::nd_range<1>(rows * 16 * kSplit, 16 * kSplit), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const size_t row = it.get_group(0);
            const int l = static_cast<int>(sg.get_local_linear_id());
            const int part = static_cast<int>(it.get_local_id(0)) >> 4;
            const int idx = static_cast<int>(row / N), n = static_cast<int>(row % N);
            const MultiItem& m = it_[idx];
            float acc = 0.f;
            switch (m.code) {
                case C_S2K: acc = dot_row1<C_S2K>(m.W, N, K, n, m.x, l, e8p, part, kSplit); break;
                case C_S3K: acc = dot_row1<C_S3K>(m.W, N, K, n, m.x, l, e8p, part, kSplit); break;
                case C_S4K: acc = dot_row1<C_S4K>(m.W, N, K, n, m.x, l, e8p, part, kSplit); break;
                case C_S5K: acc = dot_row1<C_S5K>(m.W, N, K, n, m.x, l, e8p, part, kSplit); break;
                case C_S6K: acc = dot_row1<C_S6K>(m.W, N, K, n, m.x, l, e8p, part, kSplit); break;
                case C_E8P: acc = dot_row1<C_E8P>(m.W, N, K, n, m.x, l, e8p, part, kSplit); break;
                case C_S8K: acc = dot_row1<C_S8K>(m.W, N, K, n, m.x, l, e8p, part, kSplit); break;
                default: acc = dot_row1<C_MXFP4>(m.W, N, K, n, m.x, l, e8p, part, kSplit); break;
            }
            acc = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
            if (l == 0) red[part] = acc;
            sycl::group_barrier(it.get_group());
            if (it.get_local_id(0) == 0) m.y[n] = red[0] + red[1] + red[2] + red[3];
        });
    });
}

// per-expert device table of the no-sync decode path: where the slab is (VRAM or pinned host RAM) and what is in it
struct ExpDev {
    uint8_t* ptr;
    uint32_t w2_off;
    uint8_t w1_code, w2_code;
    uint8_t rot1, rot2;  // the activations of w1 / w2 are FWHT-rotated (flag set, and the codec is not MXFP4)
    uint8_t vram, pad;
    uint32_t pad2;
};

// decode, one token: from the 10 routed ids build the 20 gemv items (w1 and w2 of every expert), the per-expert rotation flags and the hit counters
inline void moe_prep_items(sycl::queue& q, const int32_t* idx, const ExpDev* ed, MultiItem* items, float* xin10, float* h10, float* eo, uint8_t* f1, uint8_t* f2, unsigned long long* cnt) {
    q.parallel_for(sycl::range<1>(10), [=](sycl::id<1> id) {
        const int j = static_cast<int>(id[0]);
        const ExpDev d = ed[idx[j]];
        items[j] = MultiItem{d.ptr, xin10 + j * 768, h10 + j * 4096, d.w1_code, 0};
        items[10 + j] = MultiItem{d.ptr + d.w2_off, h10 + j * 4096, eo + j * 768, d.w2_code, 0};
        f1[j] = d.rot1;
        f2[j] = d.rot2;
        sycl::atomic_ref<unsigned long long, sycl::memory_order::relaxed, sycl::memory_scope::device, sycl::access::address_space::global_space> a0(cnt[0]), a1(cnt[1]);
        a1.fetch_add(1ull);
        if (d.vram) a0.fetch_add(1ull);
    });
}

// y[j][d] = x[d] for j < n (copy z to the per-expert input rows)
inline void replicate_row(sycl::queue& q, const float* x, float* y, int n, int K) {
    q.parallel_for(sycl::range<1>(static_cast<size_t>(n) * K), [=](sycl::id<1> id) { y[id[0]] = x[id[0] % K]; });
}

// ---------------------------------------------------------------------------------------------
// FWHT-128 of every 128-block of X [M,K] (in place, normalized by 1/sqrt(128)); one sub-group per block
// ---------------------------------------------------------------------------------------------
inline void fwht128(sycl::queue& q, float* X, size_t nblocks, uint32_t row_mask = 0xFFFFFFFFu, int blocks_per_row = 1) {
    const size_t gsz = (nblocks * 16 + 63) / 64 * 64;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gsz, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const size_t b = it.get_global_id(0) >> 4;
            const int l = static_cast<int>(sg.get_local_linear_id());
            if (b >= nblocks) return;
            if (row_mask != 0xFFFFFFFFu && !((row_mask >> static_cast<unsigned>((b / blocks_per_row) & 31)) & 1u)) return;
            float v[8];
            float* p = X + b * 128 + l * 8;
#pragma unroll
            for (int e = 0; e < 8; ++e) v[e] = p[e];
            // strides 1,2,4: inside the lane
#pragma unroll
            for (int s = 1; s < 8; s <<= 1) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if ((e & s) == 0) {
                        const float a = v[e], c = v[e + s];
                        v[e] = a + c;
                        v[e + s] = a - c;
                    }
                }
            }
            // strides 8,16,32,64: across lanes (lane xor 1,2,4,8)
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

// ---------------------------------------------------------------------------------------------
// WideResidual: x = rmsnorm(sum_s alpha[s] * st[t][s]) * nw   (one work-group of 256 per token)
