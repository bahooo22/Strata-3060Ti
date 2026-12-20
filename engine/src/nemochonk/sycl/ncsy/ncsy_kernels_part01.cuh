// ncsy: ncsy_kernels_part01.cuh - part 01 of the ncsy_kernels split
// =============================================================================
// ncsy_kernels.hpp - SYCL kernels of the NemoChonk-Nano-95B-A7B Intel engine ("ncsy").
// Written from the wire spec and the independent numpy reference (nc_ref.py); float32 activations.
// Every kernel is SG16; no FP64 anywhere (Arc Pro B70: FP64 is emulated and slow).
// =============================================================================
#include <sycl/sycl.hpp>
#include <algorithm>
#include <cstdint>
#include <cstddef>
#include <cstdlib>

namespace ncsy {

constexpr int kSg = 16;
#define NCSY_SG16 [[sycl::reqd_sub_group_size(16)]]

// codec ids (same numbers as the .strata wire format)
enum : int { C_S2K = 2, C_S3K = 3, C_S4K = 4, C_S5K = 5, C_S6K = 6, C_E8P = 7, C_S8K = 8, C_MXFP4 = 9, C_BF16 = 16, C_F32 = 17,
             C_S8R = 30 };  // C_S8R: internal, never in a pack: S8_K repacked at load = int8 [N][K] followed by fp16 group scales [N][K/64] (D * scale / 255)

inline int sb_bytes(int code) {
    switch (code) { case 2: return 70; case 3: return 102; case 4: return 134; case 5: return 166; case 6: return 198; case 7: return 70; case 8: return 262; default: return 0; }
}
// bytes of a [rows, cols] matrix in codec `code`
inline size_t mat_bytes(int code, size_t rows, size_t cols) {
    switch (code) {
        case C_F32: return rows * cols * 4;
        case C_BF16: return rows * cols * 2;
        case C_MXFP4: return rows * cols / 2 + rows * cols / 32;
        case C_S8R: return rows * cols + rows * (cols / 64) * 2;
        default: return rows * (cols / 256) * (size_t)sb_bytes(code);
    }
}

inline float bf16f(uint16_t v) { return sycl::bit_cast<float>(static_cast<uint32_t>(v) << 16); }
// u / 255 exactly as the reference rounds it (f32 of the double quotient): a 256-entry constant table
struct Div255Table {
    float v[256];
    constexpr Div255Table() : v() { for (int i = 0; i < 256; ++i) v[i] = static_cast<float>(static_cast<double>(i) / 255.0); }
};
inline constexpr Div255Table kDiv255{};
inline float div255(uint8_t u) { return kDiv255.v[u]; }
inline float rd_half(const uint8_t* p) { return static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(p[0] | (p[1] << 8)))); }

// weight t (0..255) of a superblock codec, eff = D * scale[g] / 255 of the weight's 64-group
template <int CODE>
inline float sb_weight(const uint8_t* pl, int t, float eff, const uint8_t* e8p) {
    if constexpr (CODE == C_S8K) {
        return eff * static_cast<float>(static_cast<int8_t>(pl[t]));
    } else if constexpr (CODE == C_S6K) {
        const int q = ((pl[t >> 1] >> (4 * (t & 1))) & 15) | (((pl[128 + (t >> 2)] >> (2 * (t & 3))) & 3) << 4);
        return eff * (static_cast<float>(q) - 31.5f);
    } else if constexpr (CODE == C_S5K) {
        const int q = ((pl[t >> 1] >> (4 * (t & 1))) & 15) | (((pl[128 + (t >> 3)] >> (t & 7)) & 1) << 4);
        return eff * (static_cast<float>(q) - 15.5f);
    } else if constexpr (CODE == C_S4K) {
        const int q = (pl[t >> 1] >> (4 * (t & 1))) & 15;
        return eff * (static_cast<float>(q) - 7.5f);
    } else if constexpr (CODE == C_S3K) {
        const int q = ((pl[t >> 2] >> (2 * (t & 3))) & 3) | (((pl[64 + (t >> 3)] >> (t & 7)) & 1) << 2);
        return eff * (static_cast<float>(q) - 3.5f);
    } else if constexpr (CODE == C_S2K) {
        const int q = (pl[t >> 2] >> (2 * (t & 3))) & 3;
        return eff * (static_cast<float>(q) - 1.5f);
    } else {  // C_E8P
        const int b = t >> 3, k = t & 7;
        const int idx8 = pl[2 * b], sgn8 = pl[2 * b + 1];
        const int mag = e8p[idx8 * 8 + k];
        return (mag == 0) ? 0.0f : eff * ((sgn8 & (1 << k)) ? -static_cast<float>(mag) : static_cast<float>(mag));
    }
}

// E2M1 value of a 4-bit code (branch-free arithmetic: no private-memory table lookups)
inline float mx_lut(int n) {
    const int m = n & 7;
    const float mag = (m < 4) ? 0.5f * static_cast<float>(m) : static_cast<float>((2 + (m & 1)) << ((m - 4) >> 1));
    return (n & 8) ? -mag : mag;
}
inline float ue8m0(uint8_t e) { return sycl::ldexp(1.0f, static_cast<int>(e) - 127); }

// ---------------------------------------------------------------------------------------------
// gemv / small-M gemm:  Y[m][n] = sum_k W[n][k] * X[m][k]   (X [M,K] f32, Y [M,N] f32), one sub-group per output row,
// MB activation rows per pass (the weights of a row are decoded once per MB rows).
// ---------------------------------------------------------------------------------------------
template <int CODE, int MB>
inline void gemv_launch(sycl::queue& q, const uint8_t* W, int N, int K, const float* X, float* Y, int M0, int Mcnt, int M, const uint8_t* e8p) {
    const size_t gsz = (static_cast<size_t>(N) * 16 + 63) / 64 * 64;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gsz, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const int n = static_cast<int>(it.get_global_id(0)) >> 4;
            const int l = static_cast<int>(sg.get_local_linear_id());
            if (n >= N) return;
            const float* xp[MB];
            for (int m = 0; m < MB; ++m) xp[m] = X + static_cast<size_t>(M0 + (m < Mcnt ? m : Mcnt - 1)) * K;
            float acc[MB];
            for (int m = 0; m < MB; ++m) acc[m] = 0.f;
            if constexpr (CODE >= 2 && CODE <= 8) {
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
            } else if constexpr (CODE == C_MXFP4) {
                const uint8_t* wr = W + static_cast<size_t>(n) * (K >> 1);
                const uint8_t* sr = W + static_cast<size_t>(N) * (K >> 1) + static_cast<size_t>(n) * (K >> 5);
                for (int k0 = 0; k0 < K; k0 += 16) {
                    const int k = k0 + l;
                    const int nib = (wr[k >> 1] >> (4 * (k & 1))) & 15;
                    const float w = mx_lut(nib) * ue8m0(sr[k >> 5]);
#pragma unroll
                    for (int m = 0; m < MB; ++m) acc[m] += w * xp[m][k];
                }
            } else if constexpr (CODE == C_BF16) {
                const uint16_t* wr = reinterpret_cast<const uint16_t*>(W) + static_cast<size_t>(n) * K;
                for (int k0 = 0; k0 < K; k0 += 16) {
                    const int k = k0 + l;
                    const float w = bf16f(wr[k]);
#pragma unroll
                    for (int m = 0; m < MB; ++m) acc[m] += w * xp[m][k];
                }
            } else {  // F32
                const float* wr = reinterpret_cast<const float*>(W) + static_cast<size_t>(n) * K;
                for (int k0 = 0; k0 < K; k0 += 16) {
                    const int k = k0 + l;
                    const float w = wr[k];
#pragma unroll
                    for (int m = 0; m < MB; ++m) acc[m] += w * xp[m][k];
                }
            }
#pragma unroll
            for (int m = 0; m < MB; ++m) {
                const float s = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
                if (l == 0 && m < Mcnt) Y[static_cast<size_t>(M0 + m) * N + n] = s;
            }
        });
    });
}

template <int CODE>
inline void gemv_code(sycl::queue& q, const uint8_t* W, int N, int K, const float* X, float* Y, int M, const uint8_t* e8p) {
    int m0 = 0;
    while (m0 < M) {
        const int rem = M - m0;
        if (rem >= 8) { gemv_launch<CODE, 8>(q, W, N, K, X, Y, m0, 8, M, e8p); m0 += 8; }
        else if (rem >= 4) { gemv_launch<CODE, 4>(q, W, N, K, X, Y, m0, 4, M, e8p); m0 += 4; }
        else if (rem >= 2) { gemv_launch<CODE, 2>(q, W, N, K, X, Y, m0, 2, M, e8p); m0 += 2; }
        else { gemv_launch<CODE, 1>(q, W, N, K, X, Y, m0, 1, M, e8p); m0 += 1; }
    }
}

// ---------------------------------------------------------------------------------------------
// S8R (repacked S8_K): int8 weights [N][K], K contiguous, then fp16 scales [N][K/64].  One sub-group per R output rows (R=4: each lane's 16 activations
// are read once for 4 rows); every lane reads 16 weight bytes per row and step with one 128-bit load.  K % 256 == 0.
// ---------------------------------------------------------------------------------------------
inline float s8_dot16(const sycl::vec<uint32_t, 4>& w, const float* xv) {
    float p = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const uint32_t u = w[j];
        p += static_cast<float>(static_cast<int32_t>(u << 24) >> 24) * xv[4 * j + 0];
        p += static_cast<float>(static_cast<int32_t>(u << 16) >> 24) * xv[4 * j + 1];
        p += static_cast<float>(static_cast<int32_t>(u << 8) >> 24) * xv[4 * j + 2];
        p += static_cast<float>(static_cast<int32_t>(u) >> 24) * xv[4 * j + 3];
    }
    return p;
}

template <int R>
inline void gemv_s8r_m1_launch(sycl::queue& q, const uint8_t* W, int N, int K, const float* x, float* y) {
    const size_t nsg = static_cast<size_t>(N) / R;
    const size_t gsz = (nsg + 3) / 4 * 4 * 16;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gsz, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const size_t sgi = it.get_global_id(0) >> 4;
            const int l = static_cast<int>(sg.get_local_linear_id());
            if (sgi >= static_cast<size_t>(N) / R) return;
            const int n0 = static_cast<int>(sgi) * R;
            const uint8_t* wq = W + static_cast<size_t>(n0) * K;
            const sycl::half* sc = reinterpret_cast<const sycl::half*>(W + static_cast<size_t>(N) * K) + static_cast<size_t>(n0) * (K >> 6);
            float acc[R];
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = 0.f;
            const int ns = K >> 8;
#pragma unroll 2
            for (int s = 0; s < ns; ++s) {
                const int k = (s << 8) + l * 16;
                float xv[16];
                const sycl::vec<float, 4>* xp = reinterpret_cast<const sycl::vec<float, 4>*>(x + k);
#pragma unroll
                for (int j = 0; j < 4; ++j) { const sycl::vec<float, 4> t = xp[j]; xv[4 * j] = t[0]; xv[4 * j + 1] = t[1]; xv[4 * j + 2] = t[2]; xv[4 * j + 3] = t[3]; }
                sycl::vec<uint32_t, 4> wv[R];
                float sv[R];
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    wv[r] = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(wq + static_cast<size_t>(r) * K + k);
                    sv[r] = static_cast<float>(sc[static_cast<size_t>(r) * (K >> 6) + (k >> 6)]);
                }
#pragma unroll
                for (int r = 0; r < R; ++r) acc[r] += s8_dot16(wv[r], xv) * sv[r];
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float s = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
                if (l == 0) y[n0 + r] = s;
            }
        });
    });
}

// M activation rows (MB at a time), one sub-group per output row
template <int MB>
inline void gemv_s8r_mb_launch(sycl::queue& q, const uint8_t* W, int N, int K, const float* X, float* Y, int M0, int Mcnt) {
    const size_t gsz = (static_cast<size_t>(N) * 16 + 63) / 64 * 64;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gsz, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const int n = static_cast<int>(it.get_global_id(0)) >> 4;
            const int l = static_cast<int>(sg.get_local_linear_id());
            if (n >= N) return;
            const uint8_t* wq = W + static_cast<size_t>(n) * K;
            const sycl::half* sc = reinterpret_cast<const sycl::half*>(W + static_cast<size_t>(N) * K) + static_cast<size_t>(n) * (K >> 6);
            float acc[MB];
#pragma unroll
            for (int m = 0; m < MB; ++m) acc[m] = 0.f;
            const int ns = K >> 8;
            for (int s = 0; s < ns; ++s) {
                const int k = (s << 8) + l * 16;
                const sycl::vec<uint32_t, 4> wv = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(wq + k);
                const float sv = static_cast<float>(sc[k >> 6]);
#pragma unroll
                for (int m = 0; m < MB; ++m) {
                    const float* xr = X + static_cast<size_t>(M0 + (m < Mcnt ? m : Mcnt - 1)) * K + k;
                    float xv[16];
                    const sycl::vec<float, 4>* xp = reinterpret_cast<const sycl::vec<float, 4>*>(xr);
#pragma unroll
                    for (int j = 0; j < 4; ++j) { const sycl::vec<float, 4> t = xp[j]; xv[4 * j] = t[0]; xv[4 * j + 1] = t[1]; xv[4 * j + 2] = t[2]; xv[4 * j + 3] = t[3]; }
                    acc[m] += s8_dot16(wv, xv) * sv;
                }
            }
#pragma unroll
            for (int m = 0; m < MB; ++m) {
                const float s = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
                if (l == 0 && m < Mcnt) Y[static_cast<size_t>(M0 + m) * N + n] = s;
            }
        });
    });
}

inline void gemv_s8r(sycl::queue& q, const uint8_t* W, int N, int K, const float* X, float* Y, int M) {
    if (M == 1) {
        if (N % 4 == 0) gemv_s8r_m1_launch<4>(q, W, N, K, X, Y); else gemv_s8r_m1_launch<1>(q, W, N, K, X, Y);
        return;
    }
    int m0 = 0;
    while (m0 < M) {
        const int rem = M - m0;
        if (rem >= 8) { gemv_s8r_mb_launch<8>(q, W, N, K, X, Y, m0, 8); m0 += 8; }
        else if (rem >= 4) { gemv_s8r_mb_launch<4>(q, W, N, K, X, Y, m0, 4); m0 += 4; }
        else if (rem >= 2) { gemv_s8r_mb_launch<2>(q, W, N, K, X, Y, m0, 2); m0 += 2; }
        else { gemv_s8r_mb_launch<1>(q, W, N, K, X, Y, m0, 1); m0 += 1; }
    }
}

// BF16 single-row product: one sub-group per R rows, every lane reads 8 weights (16 bytes) per row and step; K % 128 == 0
template <int R>
inline void gemv_bf16_m1_launch(sycl::queue& q, const uint8_t* W, int N, int K, const float* x, float* y) {
    const size_t nsg = static_cast<size_t>(N) / R;
    const size_t gsz = (nsg + 3) / 4 * 4 * 16;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<1>(gsz, 64), [=](sycl::nd_item<1> it) NCSY_SG16 {
            auto sg = it.get_sub_group();
            const size_t sgi = it.get_global_id(0) >> 4;
            const int l = static_cast<int>(sg.get_local_linear_id());
            if (sgi >= static_cast<size_t>(N) / R) return;
            const int n0 = static_cast<int>(sgi) * R;
            const uint8_t* wq = W + static_cast<size_t>(n0) * K * 2;
            float acc[R];
#pragma unroll
            for (int r = 0; r < R; ++r) acc[r] = 0.f;
            const int ns = K >> 7;
#pragma unroll 2
            for (int s = 0; s < ns; ++s) {
                const int k = (s << 7) + l * 8;
                const sycl::vec<float, 4>* xp = reinterpret_cast<const sycl::vec<float, 4>*>(x + k);
                const sycl::vec<float, 4> xa = xp[0], xb = xp[1];
                sycl::vec<uint32_t, 4> wv[R];
#pragma unroll
                for (int r = 0; r < R; ++r) wv[r] = *reinterpret_cast<const sycl::vec<uint32_t, 4>*>(wq + (static_cast<size_t>(r) * K + k) * 2);
#pragma unroll
                for (int r = 0; r < R; ++r) {
                    float p = 0.f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t u = wv[r][j];
                        const float x0 = j < 2 ? xa[2 * j] : xb[2 * (j - 2)], x1 = j < 2 ? xa[2 * j + 1] : xb[2 * (j - 2) + 1];
                        p += sycl::bit_cast<float>(u << 16) * x0 + sycl::bit_cast<float>(u & 0xFFFF0000u) * x1;
                    }
                    acc[r] += p;
                }
            }
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const float s = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
                if (l == 0) y[n0 + r] = s;
            }
        });
    });
}

inline bool gemv1(sycl::queue& q, int code, const uint8_t* W, int N, int K, const float* x, float* y, const uint8_t* e8p);
inline void gemv(sycl::queue& q, int code, const uint8_t* W, int N, int K, const float* X, float* Y, int M, const uint8_t* e8p) {
    if (code == C_S8R) { gemv_s8r(q, W, N, K, X, Y, M); return; }
    if (code == C_BF16 && M == 1 && K % 128 == 0) {
        if (N % 4 == 0) gemv_bf16_m1_launch<4>(q, W, N, K, X, Y); else gemv_bf16_m1_launch<1>(q, W, N, K, X, Y);
        return;
    }
    if (M == 1 && (code != C_S8K || N <= 1024) && gemv1(q, code, W, N, K, X, Y, e8p)) return;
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
struct Tile {
    const uint8_t* W;
    int32_t code;
    int32_t row0;
    int32_t nrows;
    int32_t pad;
};

template <int CODE, int MB>
inline void tile_body(const uint8_t* W, int N, int K, int n, const float* const* xp, float* acc, int l, const uint8_t* e8p) {
    if constexpr (CODE >= 2 && CODE <= 8) {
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
                    case C_S4K: tile_body<C_S4K, 4>(tl.W, N, K, n, xp, acc, l, e8p); break;
                    case C_S5K: tile_body<C_S5K, 4>(tl.W, N, K, n, xp, acc, l, e8p); break;
                    case C_S6K: tile_body<C_S6K, 4>(tl.W, N, K, n, xp, acc, l, e8p); break;
                    case C_E8P: tile_body<C_E8P, 4>(tl.W, N, K, n, xp, acc, l, e8p); break;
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
