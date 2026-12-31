// ncx: ncx_kernels_prep.cuh - part 03 of the ncx_kernels split. relayout S8, xprep, act prep, q8 gemv launches
// ------------------------------------------------------------------------------------------------
__global__ void k_relayout_s8(const uint8_t* __restrict__ raw, int8_t* __restrict__ q, float* __restrict__ sc) {
    const size_t sb = blockIdx.x;
    const int t = threadIdx.x;  // 256
    const uint8_t* p = raw + sb * 262;
    q[sb * 256 + t] = (int8_t)p[6 + t];
    if (t < 4) {
        const float D = ld_half_le(p);
        sc[sb * 4 + t] = D * ((float)p[2 + t] * (1.0f / 255.0f));
    }
}
void launch_relayout_s8(const uint8_t* raw, size_t nsb, int8_t* q, float* sc, cudaStream_t st) {
    k_relayout_s8<<<(unsigned)nsb, 256, 0, st>>>(raw, q, sc);
}

// x bf16 [M,K] -> xh float [M,K] (FWHT128 per block when fwht)
__global__ void k_xprep(const __nv_bfloat16* __restrict__ x, int K, int fwht, float* __restrict__ xh) {
    __shared__ float s[128];
    const int m = blockIdx.y, cb = blockIdx.x * 128, tid = threadIdx.x;
    float v = __bfloat162float(x[(size_t)m * K + cb + tid]);
    if (fwht) {
        s[tid] = v;
        __syncthreads();
        fwht128_smem(s, tid);
        v = s[tid];
    }
    xh[(size_t)m * K + cb + tid] = v;
}
void launch_xprep(const __nv_bfloat16* x, int M, int K, bool fwht, float* xh, cudaStream_t st) {
    k_xprep<<<dim3(K / 128, M), 128, 0, st>>>(x, K, fwht ? 1 : 0, xh);
}
// nc-fastmtp: the same with the clamped relu^2 applied in float before the transform, exactly as the fused single-row GEMV (k_gemv_q8f<ACT>) does,
// so a row of a window gives the bits it gives alone (the bf16 round trip of nc_clamped_relu2_inplace made them differ).
__global__ void k_xprep_act(const __nv_bfloat16* __restrict__ x, int K, int fwht, float cs, float* __restrict__ xh) {
    __shared__ float s[128];
    const int m = blockIdx.y, cb = blockIdx.x * 128, tid = threadIdx.x;
    float v = act_relu2(__bfloat162float(x[(size_t)m * K + cb + tid]), cs);
    if (fwht) {
        s[tid] = v;
        __syncthreads();
        fwht128_smem(s, tid);
        v = s[tid];
    }
    xh[(size_t)m * K + cb + tid] = v;
}
void launch_xprep_act(const __nv_bfloat16* x, int M, int K, bool fwht, float cs, float* xh, cudaStream_t st) {
    k_xprep_act<<<dim3(K / 128, M), 128, 0, st>>>(x, K, fwht ? 1 : 0, cs, xh);
}

// nc-fastmtp: RW weight rows per warp. A window's rows share every weight load AND every activation load across the RW rows, so the L1 traffic of
// the activations (the cost of an extra window row: 64 B of x per row per 16 weights) drops RW times. Each (row, m) keeps the exact arithmetic of the
// one-row kernel (same chunk order, same fmaf chain, same shuffle tree): the bits do not change.
template <int MT, int KT, int RW, typename OutT>
__global__ void k_gemv_q8(const int8_t* __restrict__ q, const float* __restrict__ sc, const float* __restrict__ xh, int M, int N,
                          int K_unused, OutT* __restrict__ y) {
    constexpr int K = KT;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row0 = (blockIdx.x * 8 + warp) * RW;
    if (row0 >= N) return;
    float acc[RW][MT];
    #pragma unroll
    for (int r = 0; r < RW; ++r) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) acc[r][m] = 0.f;
    }
    const int8_t* qr[RW];
    const float* sr[RW];
    #pragma unroll
    for (int r = 0; r < RW; ++r) {
        const int row = min(row0 + r, N - 1);  // rows past N read the last row and are not written
        qr[r] = q + (size_t)row * K;
        sr[r] = sc + (size_t)row * (K >> 6);
    }
    #pragma unroll
    for (int c = 0; c < (K & ~511); c += 512) {
        const int base = c + lane * 16;
        uint4 qq[RW];
        float e[RW];
        #pragma unroll
        for (int r = 0; r < RW; ++r) {
            qq[r] = ncx_ldcs_u4(reinterpret_cast<const uint4*>(qr[r] + base));
            e[r] = sr[r][base >> 6];
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < M) {
                const float4* xp = reinterpret_cast<const float4*>(xh + (size_t)m * K + base);
                float4 xv[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) xv[i] = xp[i];
                #pragma unroll
                for (int r = 0; r < RW; ++r) {
                    const int8_t* qb = reinterpret_cast<const int8_t*>(&qq[r]);
                    float s = 0.f;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        s = fmaf((float)qb[4 * i + 0], xv[i].x, s);
                        s = fmaf((float)qb[4 * i + 1], xv[i].y, s);
                        s = fmaf((float)qb[4 * i + 2], xv[i].z, s);
                        s = fmaf((float)qb[4 * i + 3], xv[i].w, s);
                    }
                    acc[r][m] = fmaf(e[r], s, acc[r][m]);
                }
            }
        }
    }
    if constexpr ((KT & 256) != 0) {
        if (lane < 16) {
            const int base = (K & ~511) + lane * 16;
            uint4 qq[RW];
            float e[RW];
            #pragma unroll
            for (int r = 0; r < RW; ++r) {
                qq[r] = ncx_ldcs_u4(reinterpret_cast<const uint4*>(qr[r] + base));
                e[r] = sr[r][base >> 6];
            }
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    const float4* xp = reinterpret_cast<const float4*>(xh + (size_t)m * K + base);
                    float4 xv[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) xv[i] = xp[i];
                    #pragma unroll
                    for (int r = 0; r < RW; ++r) {
                        const int8_t* qb = reinterpret_cast<const int8_t*>(&qq[r]);
                        float s = 0.f;
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) {
                            s = fmaf((float)qb[4 * i + 0], xv[i].x, s);
                            s = fmaf((float)qb[4 * i + 1], xv[i].y, s);
                            s = fmaf((float)qb[4 * i + 2], xv[i].z, s);
                            s = fmaf((float)qb[4 * i + 3], xv[i].w, s);
                        }
                        acc[r][m] = fmaf(e[r], s, acc[r][m]);
                    }
                }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < RW; ++r) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            float a = acc[r][m];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
            if (lane == 0 && m < M && row0 + r < N) y[(size_t)m * N + row0 + r] = cvt_out<OutT>(a);
        }
    }
}
template <typename OutT>
static void gemv_dispatch(const int8_t* q, const float* sc, const float* xh, int M, int N, int K, OutT* y, cudaStream_t st) {
    static const int rw_env = std::getenv("NCX_GEMV_RW") ? std::atoi(std::getenv("NCX_GEMV_RW")) : 4;
    const int RWV = (M >= 2 && rw_env >= 4) ? 4 : ((M >= 2 && rw_env >= 2) ? 2 : 1);
    const dim3 grid((N + 8 * RWV - 1) / (8 * RWV));
#define NCX_GEMV_MT(MTV, KTV)                                                                                \
    do {                                                                                                     \
        if (RWV == 4) k_gemv_q8<MTV, KTV, 4, OutT><<<grid, 256, 0, st>>>(q, sc, xh, M, N, K, y);           \
        else if (RWV == 2) k_gemv_q8<MTV, KTV, 2, OutT><<<grid, 256, 0, st>>>(q, sc, xh, M, N, K, y);      \
        else k_gemv_q8<MTV, KTV, 1, OutT><<<grid, 256, 0, st>>>(q, sc, xh, M, N, K, y);                    \
    } while (0)
#define NCX_GEMV_K(MTV)                                                                   \
    switch (K) {                                                                          \
        case 768: NCX_GEMV_MT(MTV, 768); break;                                           \
        case 1536: NCX_GEMV_MT(MTV, 1536); break;                                         \
        case 2048: NCX_GEMV_MT(MTV, 2048); break;                                         \
        case 3072: NCX_GEMV_MT(MTV, 3072); break;                                         \
        case 4096: NCX_GEMV_MT(MTV, 4096); break;                                         \
        case 6144: NCX_GEMV_MT(MTV, 6144); break;                                         \
        case 12288: NCX_GEMV_MT(MTV, 12288); break;                                       \
        default: std::fprintf(stderr, "gemv: unsupported K=%d\n", K); std::abort();       \
    }
    if (M <= 1) { NCX_GEMV_K(1) }
    else if (M <= 2) { NCX_GEMV_K(2) }
    else if (M <= 4) { NCX_GEMV_K(4) }
    else { NCX_GEMV_K(8) }
#undef NCX_GEMV_K
#undef NCX_GEMV_MT
}
void launch_gemv_q8_bf16(const int8_t* q, const float* sc, const float* xh, int M, int N, int K, __nv_bfloat16* y, cudaStream_t st) {
    gemv_dispatch<__nv_bfloat16>(q, sc, xh, M, N, K, y, st);
}
void launch_gemv_q8_f32(const int8_t* q, const float* sc, const float* xh, int M, int N, int K, float* y, cudaStream_t st) {
    gemv_dispatch<float>(q, sc, xh, M, N, K, y, st);
}

// Fused single-token GEMV: the block first turns x (bf16) into float in smem - optionally through the clamped relu^2 and the
// 128-point Hadamard transform - then every warp does its rows of the int8 matrix. Saves the xprep / relu^2 launches.
template <int KT, bool ACT, typename OutT, bool WR = false>
__global__ void k_gemv_q8f(const int8_t* __restrict__ q, const float* __restrict__ sc, const __nv_bfloat16* __restrict__ x, int N, int fwht,
                           float clamp_scale, OutT* __restrict__ y, WrArgs wr) {
    constexpr int K = KT, NC = K / 512;
    __shared__ __align__(16) float xs[K];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int row = blockIdx.x * 8 + warp;
    // sp-trunk: the weight words of the row are requested first, so the DRAM latency overlaps the activation prologue (same arithmetic as before)
    uint4 qq[NC];
    float ee[NC];
    if (row < N) {
        const int8_t* qr0 = q + (size_t)row * K;
        const float* sr0 = sc + (size_t)row * (K >> 6);
        #pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int base = c * 512 + lane * 16;
            qq[c] = ncx_ldcs_u4(reinterpret_cast<const uint4*>(qr0 + base));
            ee[c] = sr0[base >> 6];
        }
    }
    ncpdl::trigger();
    ncpdl::wait();  // PDL: x is the output of the previous kernel; the weights above are not
    for (int ch = warp; ch < K / 128; ch += 8) {
        float v[4];
        const __nv_bfloat16* xr = x + ch * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float f = __bfloat162float(xr[i]);
            v[i] = ACT ? act_relu2(f, clamp_scale) : f;
        }
        if (fwht) warp_fwht128(v, lane);
        *reinterpret_cast<float4*>(xs + ch * 128 + lane * 4) = make_float4(v[0], v[1], v[2], v[3]);
    }
    __syncthreads();
    if (row >= N) return;
    float acc = 0.f;
    #pragma unroll
    for (int cc = 0; cc < NC; ++cc) {
        const int c = cc * 512;
        const int base = c + lane * 16;
        const float e = ee[cc];
        const int8_t* qb = reinterpret_cast<const int8_t*>(&qq[cc]);
        const float4* xp = reinterpret_cast<const float4*>(xs + base);
        float s = 0.f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 xv = xp[i];
            s = fmaf((float)qb[4 * i + 0], xv.x, s);
            s = fmaf((float)qb[4 * i + 1], xv.y, s);
            s = fmaf((float)qb[4 * i + 2], xv.z, s);
            s = fmaf((float)qb[4 * i + 3], xv.w, s);
        }
        acc = fmaf(e, s, acc);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if (lane == 0) {
        if constexpr (WR) {
            // sp-trunk: the residual write of the wide streams (nc_wide_write, T = 1) fused into the epilogue: same per-element arithmetic as k_wide_write_v4
            float u = __bfloat162float(__float2bfloat16_rn(acc));
            if (wr.extra) u += __bfloat162float(wr.extra[row]);
            const float sg0 = 1.0f / (1.0f + expf(-wr.wp[0])), sg1 = 1.0f / (1.0f + expf(-wr.wp[1])), sg2 = 1.0f / (1.0f + expf(-wr.wp[2]));
            const float w0 = 2.0f * sg0, w1 = 2.0f * sg1, w2 = 2.0f * sg2;
            const float r0 = 1.0f - wr.mf + wr.mf * (1.0f / (1.0f + expf(-wr.rp[0])));
            const float r1 = 1.0f - wr.mf + wr.mf * (1.0f / (1.0f + expf(-wr.rp[1])));
            const float r2 = 1.0f - wr.mf + wr.mf * (1.0f / (1.0f + expf(-wr.rp[2])));
            wr.streams[row] = fmaf(wr.streams[row], r0, w0 * u);
            wr.streams[N + row] = fmaf(wr.streams[N + row], r1, w1 * u);
            wr.streams[2 * N + row] = fmaf(wr.streams[2 * N + row], r2, w2 * u);
        } else {
            y[row] = cvt_out<OutT>(acc);
        }
    }
}
// sp-trunk: L2 warm-up. A kernel on a side stream reads the weights of the NEXT layer while the current layer's latency-bound chain runs, so that
// the trunk GEMVs find their rows in L2 instead of paying the cold DRAM start (a cold 57 MB read costs 60 us, 20 us of it fixed ramp).
__global__ void __launch_bounds__(256) k_l2_prefetch(const uint4* __restrict__ p, size_t n16, unsigned* __restrict__ sink) {
    uint32_t acc = 0;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (; i + 3 * stride < n16; i += 4 * stride) {
        const uint4 a = p[i], b = p[i + stride], c = p[i + 2 * stride], d = p[i + 3 * stride];
        acc ^= a.x ^ a.y ^ a.z ^ a.w ^ b.x ^ b.y ^ b.z ^ b.w ^ c.x ^ c.y ^ c.z ^ c.w ^ d.x ^ d.y ^ d.z ^ d.w;
    }
    for (; i < n16; i += stride) { const uint4 a = p[i]; acc ^= a.x ^ a.y ^ a.z ^ a.w; }
    if (acc == 0x9e3779b9u) sink[0] = acc;
}
// variant with the PTX prefetch hint (no registers held, no waiting on the data): one 128 B line per request
__global__ void __launch_bounds__(256) k_l2_prefetch_ptx(const uint8_t* __restrict__ p, size_t nlines) {
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < nlines; i += stride)
#if !defined(STRATA_USE_HIP)  // PTX prefetch hint: NVIDIA only (HIP has no PTX; the hint is a no-op there, NCX_PF_PTX is opt-in anyway)
        asm volatile("prefetch.global.L2 [%0];" ::"l"(p + i * 128));
#else
        (void)p;
#endif
}
void launch_l2_prefetch(const void* p, size_t bytes, unsigned* sink, int blocks, cudaStream_t st) {
    static const bool use_ptx = std::getenv("NCX_PF_PTX") != nullptr && std::atoi(std::getenv("NCX_PF_PTX")) != 0;
    if (use_ptx) {
        if (bytes >= 128) k_l2_prefetch_ptx<<<blocks, 256, 0, st>>>(reinterpret_cast<const uint8_t*>(p), bytes / 128);
        return;
    }
    const size_t n16 = bytes / 16;
    if (n16 == 0) return;
    k_l2_prefetch<<<blocks, 256, 0, st>>>(reinterpret_cast<const uint4*>(p), n16, sink);
}
bool gemv_fused_supported(int K) { return K == 1536 || K == 2048 || K == 3072 || K == 4096 || K == 6144; }
#include "ncx_sm86_trunk.cuh"
#if !defined(STRATA_USE_HIP)
#include "ncx_oldtc.cuh"  // sp-pp-old: FP16 tensor-core prefill helpers for sm_70 / sm_75
#else
__global__ void k_bf16_to_h_hip(const __nv_bfloat16* x, __half* out, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = __float2half_rn(fminf(fmaxf(__bfloat162float(x[i]), -65504.f), 65504.f));
}
void launch_bf16_to_h(const __nv_bfloat16* x, __half* out, size_t n, cudaStream_t st) {
    if (n) k_bf16_to_h_hip<<<(unsigned)((n + 255) / 256), 256, 0, st>>>(x, out, n);
}
template <typename OutT>
__global__ void k_slice_out_hip(const float* __restrict__ c, int M, int nn, int N, int n0, OutT* __restrict__ y) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)M * (size_t)nn) return;
    const int row = (int)(i / (size_t)nn), col = (int)(i % (size_t)nn);
    const float v = c[i];
    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) y[(size_t)row * (size_t)N + n0 + col] = __float2bfloat16(v);
    else y[(size_t)row * (size_t)N + n0 + col] = v;
}
void launch_slice_out_bf16(const float* c, int M, int nn, int N, int n0, __nv_bfloat16* y, cudaStream_t st) {
    const size_t n = (size_t)M * (size_t)nn;
    if (n) k_slice_out_hip<__nv_bfloat16><<<(unsigned)((n + 255) / 256), 256, 0, st>>>(c, M, nn, N, n0, y);
}
void launch_slice_out_f32(const float* c, int M, int nn, int N, int n0, float* y, cudaStream_t st) {
    const size_t n = (size_t)M * (size_t)nn;
    if (n) k_slice_out_hip<float><<<(unsigned)((n + 255) / 256), 256, 0, st>>>(c, M, nn, N, n0, y);
}
template <typename OutT>
__global__ void k_slice_out_h_hip(const __half* __restrict__ c, int M, int nn, int N, int n0, OutT* __restrict__ y) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)M * (size_t)nn) return;
    const int row = (int)(i / (size_t)nn), col = (int)(i % (size_t)nn);
    const float v = __half2float(c[i]);
    if constexpr (std::is_same_v<OutT, __nv_bfloat16>) y[(size_t)row * (size_t)N + n0 + col] = __float2bfloat16(v);
    else y[(size_t)row * (size_t)N + n0 + col] = v;
}
void launch_slice_out_h_bf16(const __half* c, int M, int nn, int N, int n0, __nv_bfloat16* y, cudaStream_t st) {
    const size_t n = (size_t)M * (size_t)nn;
    if (n) k_slice_out_h_hip<__nv_bfloat16><<<(unsigned)((n + 255) / 256), 256, 0, st>>>(c, M, nn, N, n0, y);
}
void launch_slice_out_h_f32(const __half* c, int M, int nn, int N, int n0, float* y, cudaStream_t st) {
    const size_t n = (size_t)M * (size_t)nn;
    if (n) k_slice_out_h_hip<float><<<(unsigned)((n + 255) / 256), 256, 0, st>>>(c, M, nn, N, n0, y);
}
#endif
#include "ncx_pp_trunk.cuh"
#include "ncx_pp_trunk_dp4a.cuh"
#include "ncx_qsub_trunk.cuh"
#include "ncx_hip_trunk.cuh"
#if defined(STRATA_USE_HIP)
#include "ncx_hip_gemm.cuh"  // AMD: native Wave32 INT8 WMMA (gfx11/12) & fdot2 (gfx103x) prefill GEMM for S8_K and S4_K
#endif
void launch_gemv_qsub_bf16(int code, const uint8_t* raw, const uint8_t* hi, const uint16_t* sd, const uint32_t* su,
                           const __nv_bfloat16* x, int M, int N, int K, bool fwht, bool act, float cs, __nv_bfloat16* y, cudaStream_t st) {
#if defined(STRATA_USE_HIP)
    if (code == DC_S4) {
        if (act ? hipq::try_launch_lds_tb<DC_S4, true, __nv_bfloat16>(raw, nullptr, sd, su, x, M, N, K, fwht, cs, y, st)
                : hipq::try_launch_lds_tb<DC_S4, false, __nv_bfloat16>(raw, nullptr, sd, su, x, M, N, K, fwht, cs, y, st))
            return;
    }
#endif
    if (code == DC_S4) qsub::launch_dg_code<DC_S4, __nv_bfloat16>(raw, hi, sd, su, x, M, N, K, fwht, act, cs, y, st);
    else if (code == DC_S3) qsub::launch_dg_code<DC_S3, __nv_bfloat16>(raw, hi, sd, su, x, M, N, K, fwht, act, cs, y, st);
    else if (code == DC_MX) qsub::launch_dg_code<DC_MX, __nv_bfloat16>(raw, hi, sd, su, x, M, N, K, fwht, act, cs, y, st);
}
void launch_gemv_qsub_f32(int code, const uint8_t* raw, const uint8_t* hi, const uint16_t* sd, const uint32_t* su,
                          const __nv_bfloat16* x, int M, int N, int K, bool fwht, float* y, cudaStream_t st, bool act, float cs) {
#if defined(STRATA_USE_HIP)
    if (!act && code == DC_S4 && hipq::try_launch_lds_tb<DC_S4, false, float>(raw, nullptr, sd, su, x, M, N, K, fwht, 0.f, y, st)) return;
#endif
    if (code == DC_S4) qsub::launch_dg_code<DC_S4, float>(raw, hi, sd, su, x, M, N, K, fwht, act, cs, y, st);
    else if (code == DC_S3) qsub::launch_dg_code<DC_S3, float>(raw, hi, sd, su, x, M, N, K, fwht, act, cs, y, st);
    else if (code == DC_MX) qsub::launch_dg_code<DC_MX, float>(raw, hi, sd, su, x, M, N, K, fwht, act, cs, y, st);
}
template <bool ACT, typename OutT>
static void gemv_fused_dispatch(const int8_t* q, const float* sc, const __nv_bfloat16* x, int N, int K, bool fwht, float cs, OutT* y, cudaStream_t st) {
    const dim3 grid((N + 7) / 8);
    if (g_trunk_dp) { sm86q::launch_dm<ACT, OutT>(q, sc, x, 1, N, K, fwht, cs, y, st); return; }
    switch (K) {
        case 1536: ncpdl::launch(k_gemv_q8f<1536, ACT, OutT>, grid, dim3(256), 0, st, q, sc, x, N, fwht ? 1 : 0, cs, y, WrArgs{}); break;
        case 2048: ncpdl::launch(k_gemv_q8f<2048, ACT, OutT>, grid, dim3(256), 0, st, q, sc, x, N, fwht ? 1 : 0, cs, y, WrArgs{}); break;
        case 3072: ncpdl::launch(k_gemv_q8f<3072, ACT, OutT>, grid, dim3(256), 0, st, q, sc, x, N, fwht ? 1 : 0, cs, y, WrArgs{}); break;
        case 4096: ncpdl::launch(k_gemv_q8f<4096, ACT, OutT>, grid, dim3(256), 0, st, q, sc, x, N, fwht ? 1 : 0, cs, y, WrArgs{}); break;
        case 6144: ncpdl::launch(k_gemv_q8f<6144, ACT, OutT>, grid, dim3(256), 0, st, q, sc, x, N, fwht ? 1 : 0, cs, y, WrArgs{}); break;
        default: std::fprintf(stderr, "fused gemv: unsupported K=%d\n", K); std::abort();
    }
}
void launch_gemv_q8f_bf16(const int8_t* q, const float* sc, const __nv_bfloat16* x, int N, int K, bool fwht, bool act, float cs, __nv_bfloat16* y,
                          cudaStream_t st) {
    if (act) gemv_fused_dispatch<true, __nv_bfloat16>(q, sc, x, N, K, fwht, cs, y, st);
    else gemv_fused_dispatch<false, __nv_bfloat16>(q, sc, x, N, K, fwht, cs, y, st);
}
void launch_gemv_q8f_f32(const int8_t* q, const float* sc, const __nv_bfloat16* x, int N, int K, bool fwht, float* y, cudaStream_t st, bool act, float cs) {
    if (act) gemv_fused_dispatch<true, float>(q, sc, x, N, K, fwht, cs, y, st);
    else gemv_fused_dispatch<false, float>(q, sc, x, N, K, fwht, 0.f, y, st);
}
// sp-trunk: fused GEMV + residual write (x -> W x -> bf16 -> update of the wide streams); K = 1536 / 3072 / 4096 / 6144
template <bool ACT>
static void gemv_write_dispatch(const int8_t* q, const float* sc, const __nv_bfloat16* x, int N, int K, bool fwht, float cs, const WrArgs& wr, cudaStream_t st) {
    const dim3 grid((N + 7) / 8);
    __nv_bfloat16* yn = nullptr;
    switch (K) {
        case 1536: ncpdl::launch(k_gemv_q8f<1536, ACT, __nv_bfloat16, true>, grid, dim3(256), 0, st, q, sc, x, N, fwht ? 1 : 0, cs, yn, wr); break;
        case 3072: ncpdl::launch(k_gemv_q8f<3072, ACT, __nv_bfloat16, true>, grid, dim3(256), 0, st, q, sc, x, N, fwht ? 1 : 0, cs, yn, wr); break;
        case 4096: ncpdl::launch(k_gemv_q8f<4096, ACT, __nv_bfloat16, true>, grid, dim3(256), 0, st, q, sc, x, N, fwht ? 1 : 0, cs, yn, wr); break;
        case 6144: ncpdl::launch(k_gemv_q8f<6144, ACT, __nv_bfloat16, true>, grid, dim3(256), 0, st, q, sc, x, N, fwht ? 1 : 0, cs, yn, wr); break;
        default: std::fprintf(stderr, "fused gemv+write: unsupported K=%d\n", K); std::abort();
    }
}
void launch_gemv_q8f_write(const int8_t* q, const float* sc, const __nv_bfloat16* x, int N, int K, bool fwht, bool act, float cs, const WrArgs& wr, cudaStream_t st) {
    if (act) gemv_write_dispatch<true>(q, sc, x, N, K, fwht, cs, wr, st);
    else gemv_write_dispatch<false>(q, sc, x, N, K, fwht, cs, wr, st);
}
// Ampere class: 1..8 rows with dp4a (ncx_sm86_trunk.cuh); the same arithmetic for every row count (K = 1536 / 3072 / 4096 / 6144)
// sp-trunk: plane scratch of the dp4a trunk GEMV, one slot for `main_st` and one for `second_st` (the mixer branch); called once at load
void dm_set_global(bool on) { sm86q::g_dm_global = on; }
void dm_init_slots(cudaStream_t second_st) {
    const int dev = sm86q::dm_cur_dev();
    if (second_st) sm86q::g_dm_stream1[dev] = second_st;
    if (!sm86q::dm_slots_ready()) {
        for (int i = 0; i < 2; ++i) {
            sm86q::DmSlot& s = sm86q::g_dm_slot[dev][i];
            if (!s.xh) {
                cudaMalloc(&s.xh, (size_t)8 * 12288);
                cudaMalloc(&s.xl, (size_t)8 * 12288);
                cudaMalloc(&s.xsc, (size_t)8 * 96 * sizeof(float));
            }
        }
    }
#if !defined(STRATA_USE_HIP)
    iqtrunk::ensure_slots(second_st);
#endif
#if defined(STRATA_USE_HIP)
    (void)hipdedup::ensure_scratch();
#endif
    (void)0;
}
bool gemv_dm_supported(int K) { return g_trunk_dp && (K == 768 || K == 1536 || K == 2048 || K == 3072 || K == 4096 || K == 6144 || K == 12288); }
void launch_gemv_dm_bf16(const int8_t* q, const float* sc, const __nv_bfloat16* x, int M, int N, int K, bool fwht, bool act, float cs, __nv_bfloat16* y,
                         cudaStream_t st) {
#if defined(STRATA_USE_HIP)
    if (act ? hipq::try_launch_lds_tb<DC_S8, true, __nv_bfloat16>(q, sc, nullptr, nullptr, x, M, N, K, fwht, cs, y, st)
            : hipq::try_launch_lds_tb<DC_S8, false, __nv_bfloat16>(q, sc, nullptr, nullptr, x, M, N, K, fwht, cs, y, st))
        return;
#endif
    if (act) sm86q::launch_dm<true, __nv_bfloat16>(q, sc, x, M, N, K, fwht, cs, y, st);
    else sm86q::launch_dm<false, __nv_bfloat16>(q, sc, x, M, N, K, fwht, cs, y, st);
}
void launch_gemv_dm_f32(const int8_t* q, const float* sc, const __nv_bfloat16* x, int M, int N, int K, bool fwht, float* y, cudaStream_t st, bool act, float cs) {
#if defined(STRATA_USE_HIP)
    if (!act && hipq::try_launch_lds_tb<DC_S8, false, float>(q, sc, nullptr, nullptr, x, M, N, K, fwht, 0.f, y, st)) return;
#endif
    if (act) sm86q::launch_dm<true, float>(q, sc, x, M, N, K, fwht, cs, y, st);
    else sm86q::launch_dm<false, float>(q, sc, x, M, N, K, fwht, 0.f, y, st);
}

// ncx gbench: trunk GEMV variants on the real shapes with rotating weight buffers (the memory-side cache must not serve the repeats)
int gemv_bench_main() {
    struct Shape { int N, K; const char* what; };
    const Shape shapes[] = {{18528, 3072, "gdp in"}, {3072, 1536, "gdp wo"}, {4096, 3072, "dsa wq / shared w1"}, {3072, 4096, "dsa wo / shared w2"},
                            {12288, 3072, "dense w1"}, {3072, 12288, "dense w2"}, {262144, 3072, "lm head"}};
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    {   // host-side cost of one launch of a real kernel (tiny grid, so the GPU is never the limit)
        int8_t* q = nullptr; float* sc = nullptr; __nv_bfloat16 *x = nullptr, *y = nullptr;
        cudaMalloc(&q, 64 * 1536); cudaMalloc(&sc, 64 * 24 * 4); cudaMalloc(&x, 1536 * 2); cudaMalloc(&y, 64 * 2);
        cudaMemset(q, 1, 64 * 1536); cudaMemset(sc, 0, 64 * 24 * 4); cudaMemset(x, 0, 3072);
        for (int w = 0; w < 200; ++w) gemv_fused_dispatch<false, __nv_bfloat16>(q, sc, x, 64, 1536, true, 0.f, y, 0);
        cudaDeviceSynchronize();
        const int n = 3000;
        auto t0 = std::chrono::steady_clock::now();
        for (int w = 0; w < n; ++w) gemv_fused_dispatch<false, __nv_bfloat16>(q, sc, x, 64, 1536, true, 0.f, y, 0);
        auto t1 = std::chrono::steady_clock::now();
        cudaDeviceSynchronize();
        auto t2 = std::chrono::steady_clock::now();
        std::printf("host launch cost of k_gemv_q8f (tiny grid): issue %.2f us/launch, with sync %.2f us/launch\n",
                    std::chrono::duration<double, std::micro>(t1 - t0).count() / n, std::chrono::duration<double, std::micro>(t2 - t0).count() / n);
        cudaFree(q); cudaFree(sc); cudaFree(x); cudaFree(y);
    }
    for (const Shape& s : shapes) {
        if (!gemv_fused_supported(s.K)) continue;
        const size_t wb = (size_t)s.N * s.K;
        const int nb = (int)std::max<size_t>(1, (size_t)(std::getenv("NCX_GB_MB") ? std::atoi(std::getenv("NCX_GB_MB")) : 768) * (1u << 20) / wb);
        std::vector<int8_t*> q((size_t)nb);
        std::vector<float*> sc((size_t)nb);
        for (int i = 0; i < nb; ++i) {
            cudaMalloc(&q[(size_t)i], wb);
            cudaMalloc(&sc[(size_t)i], wb / 64 * 4);
            cudaMemset(q[(size_t)i], 0x11 + i, wb);
            std::vector<float> h(wb / 64, 0.01f);
            cudaMemcpy(sc[(size_t)i], h.data(), h.size() * 4, cudaMemcpyHostToDevice);
        }
        __nv_bfloat16 *x = nullptr, *y = nullptr;
        cudaMalloc(&x, (size_t)s.K * 2);
        cudaMalloc(&y, (size_t)s.N * 2);
        {
            std::vector<uint16_t> hx((size_t)s.K);
            for (size_t i = 0; i < hx.size(); ++i) { const float f = 0.5f * std::sin(0.37f * (float)i); uint32_t u; std::memcpy(&u, &f, 4); hx[i] = (uint16_t)(u >> 16); }
            cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice);
        }
        const double mb = (double)wb * (1.0 + 4.0 / 64.0) / 1e6;
        std::printf("N=%d K=%d (%s) %.1f MB\n", s.N, s.K, s.what, mb);
        auto run = [&](const char* name, auto&& fn) {
            const int it = 60;
            for (int w = 0; w < 6; ++w) fn(w % nb);
            cudaEventRecord(a, 0);
            for (int w = 0; w < it; ++w) fn(w % nb);
            cudaEventRecord(b, 0);
            cudaEventSynchronize(b);
            float ms = 0;
            cudaEventElapsedTime(&ms, a, b);
            std::vector<uint16_t> hy(8);
            cudaMemcpy(hy.data(), y, 16, cudaMemcpyDeviceToHost);
            std::printf("   %-28s %8.1f us  %6.0f GB/s\n", name, 1000.0 * ms / it, mb * 1e6 / (1e-3 * ms / it) / 1e9);
        };
        const bool fw = true;
        run("current k_gemv_q8f", [&](int i) { gemv_fused_dispatch<false, __nv_bfloat16>(q[(size_t)i], sc[(size_t)i], x, s.N, s.K, fw, 0.f, y, 0); });
        if (s.K != 12288) {
            run("sm86 dm (x16)", [&](int i) { sm86q::launch_dm<false, __nv_bfloat16>(q[(size_t)i], sc[(size_t)i], x, 1, s.N, s.K, fw, 0.f, y, 0); });
            for (int rw : {1, 2, 4})
                for (int x16 : {1, 0}) {
                    char nm[64];
                    std::snprintf(nm, sizeof nm, "hip q8h rw=%d %s", rw, x16 ? "x16" : "x8");
                    run(nm, [&](int i) { hipq::launch_h<false, __nv_bfloat16>(rw, x16 != 0, q[(size_t)i], sc[(size_t)i], x, s.N, s.K, fw, 0.f, y, 0); });
                }
        }
        for (int i = 0; i < nb; ++i) { cudaFree(q[(size_t)i]); cudaFree(sc[(size_t)i]); }
        cudaFree(x);
        cudaFree(y);
    }
    return 0;
}

// CPU-computed expert outputs go into their pair rows of the y buffer (the combine kernel then sums all ten per token)
__global__ void k_scatter_rows(const float* __restrict__ src, const int* __restrict__ pidx, int n, float* __restrict__ y) {
    const int r = blockIdx.x;
    if (r >= n) return;
    for (int j = threadIdx.x; j < 768; j += blockDim.x) y[(size_t)pidx[r] * 768 + j] = src[(size_t)r * 768 + j];
}
void launch_scatter_rows(const float* src, const int* pidx, int n, float* y, cudaStream_t st) {
    if (n > 0) k_scatter_rows<<<n, 256, 0, st>>>(src, pidx, n, y);
}

// kbench helper: plain 16-byte streaming read of the selected slabs (upper bound of what any expert kernel can reach at this size)
__global__ void k_stream_slabs(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, int np, const uint32_t* __restrict__ nbytes,
                               unsigned long long* __restrict__ sink) {
    const int p = blockIdx.y;
    if (p >= np) return;
    const uint4* b = reinterpret_cast<const uint4*>(tab[ids[p]].base);
    const uint32_t n16 = nbytes[p] / 16;
    unsigned long long acc = 0;
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += gridDim.x * blockDim.x) {
        const uint4 v = ncx_ldcs_u4(b + i);
        acc += v.x ^ v.y ^ v.z ^ v.w;
    }
    if (acc == 0x123456789ull) sink[0] = acc;
}
void launch_stream_slabs(const ExpDesc* tab, const int* ids, int np, const uint32_t* nbytes, unsigned long long* sink, int blocks_x, cudaStream_t st) {
    k_stream_slabs<<<dim3(blocks_x, np), 256, 0, st>>>(tab, ids, np, nbytes, sink);
}

// Draft head helper: per row of n floats -> top-8 positions + values (descending) and the softmax maximum 1 / sum(exp(x - max)).
// One block of 256 threads per row; 8 block-wide argmax rounds that skip the already chosen positions.
__global__ void k_top8_softmax(const float* __restrict__ lg, int n, int* __restrict__ top_pos, float* __restrict__ top_val, float* __restrict__ pmax) {
    __shared__ float sv[8];
    __shared__ int si[8];
    __shared__ int chosen[8];
    __shared__ float red[256];
    __shared__ int redi[256];
    const float* row = lg + (size_t)blockIdx.x * n;
    const int tid = threadIdx.x;
    for (int r = 0; r < 8; ++r) {
        float bv = -3.0e38f;
        int bi = -1;
        for (int i = tid; i < n; i += 256) {
            bool skip = false;
            for (int c = 0; c < r; ++c) skip |= (chosen[c] == i);
            const float v = row[i];
            if (!skip && v > bv) { bv = v; bi = i; }
        }
        red[tid] = bv;
        redi[tid] = bi;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (tid < s) {
                const float ov = red[tid + s];
                const int oi = redi[tid + s];
                if (ov > red[tid] || (ov == red[tid] && oi >= 0 && (redi[tid] < 0 || oi < redi[tid]))) { red[tid] = ov; redi[tid] = oi; }
            }
            __syncthreads();
        }
        if (tid == 0) { chosen[r] = redi[0]; sv[r] = red[0]; si[r] = redi[0]; }
        __syncthreads();
    }
    const float mx = sv[0];
    float se = 0.f;
    for (int i = tid; i < n; i += 256) se += __expf(row[i] - mx);
    red[tid] = se;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) red[tid] += red[tid + s];
        __syncthreads();
    }
    if (tid == 0) pmax[blockIdx.x] = 1.0f / red[0];
    if (tid < 8) {
        top_pos[blockIdx.x * 8 + tid] = si[tid];
        top_val[blockIdx.x * 8 + tid] = sv[tid];
    }
}
void launch_top8_softmax(const float* lg, int rows, int n, int* top_pos, float* top_val, float* pmax, cudaStream_t st) {
    k_top8_softmax<<<rows, 256, 0, st>>>(lg, n, top_pos, top_val, pmax);
}

// q8 -> BF16 [N,K] (with the inverse FWHT128 over the columns), block per row
__global__ void k_dequant_q8(const int8_t* __restrict__ q, const float* __restrict__ sc, int K, int fwht, __nv_bfloat16* __restrict__ out) {
    __shared__ float s[128];
    const int row = blockIdx.x, tid = threadIdx.x;
    for (int cb = 0; cb < K; cb += 128) {
        const size_t idx = (size_t)row * K + cb + tid;
        float v = (float)q[idx] * sc[idx >> 6];
        if (fwht) {
            s[tid] = v;
            __syncthreads();
            fwht128_smem(s, tid);
            v = s[tid];
        }
        out[idx] = __float2bfloat16_rn(v);
        __syncthreads();
    }
}
void launch_dequant_q8(const int8_t* q, const float* sc, int N, int K, bool fwht, __nv_bfloat16* out, cudaStream_t st) {
    k_dequant_q8<<<N, 128, 0, st>>>(q, sc, K, fwht ? 1 : 0, out);
}

// nc-fastmtp: the indexer's top-k rows come out of k_dsa_radix_topk / k_dsa_emit11 in the order threads won an atomicAdd, so the
// attention summed the chosen keys in a different order from run to run (and from a window to a single row). Sort every row ascending
// (the set is exact; invalid -1 entries go last) so the bits depend only on the data. One block per row, n <= 2048.
__global__ void k_sort_topk_rows(int32_t* __restrict__ rows, int topk) {
    __shared__ int32_t s[2048];
    int32_t* r = rows + (size_t)blockIdx.x * topk;
    const int tid = threadIdx.x;  // 1024 threads, two elements each
    for (int i = tid; i < 2048; i += 1024) {
        int32_t v = i < topk ? r[i] : 0x7fffffff;
        s[i] = v < 0 ? 0x7fffffff : v;
    }
    __syncthreads();
    for (int k = 2; k <= 2048; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < 2048; i += 1024) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool up = (i & k) == 0;
                    const int32_t a = s[i], b = s[ixj];
                    if ((a > b) == up) { s[i] = b; s[ixj] = a; }
                }
            }
            __syncthreads();
        }
    }
    for (int i = tid; i < topk; i += 1024) r[i] = s[i] == 0x7fffffff ? -1 : s[i];
}
void launch_sort_topk_rows(int32_t* rows, int nrows, int topk, cudaStream_t st) {
    if (topk > 2048) { std::fprintf(stderr, "launch_sort_topk_rows: topk %d > 2048\n", topk); std::abort(); }
    k_sort_topk_rows<<<nrows, 1024, 0, st>>>(rows, topk);
}

__device__ __forceinline__ uint32_t ncx_ord_u32(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}
// nc-fastmtp: deterministic exact top-k of the indexer scores, one block per row, rows up to 8192 keys.
// The indexer score is sum_h w_h relu(dot_h), so many positions score exactly 0 and tie at the k-th place; the library selection
// kept whichever tied positions won an atomicAdd, so a row's keys changed from run to run and between a window and a single row.
// Here: the same 4-pass radix search finds the threshold key and how many keys equal to it are needed, then ONE ordered pass emits
// the keys above the threshold and the FIRST needed tied keys by position, ascending. The output is sorted and tie-stable.
__global__ void k_topk_det(const float* __restrict__ scores, int stride, int32_t* __restrict__ topk_out, int pos_start, int topk) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;  // 256
    const int kv_len = pos_start + t + 1;
    int32_t* dst = topk_out + (int64_t)t * topk;
    if (kv_len <= topk) {
        for (int i = tid; i < topk; i += blockDim.x) dst[i] = (i < kv_len) ? i : -1;
        return;
    }
