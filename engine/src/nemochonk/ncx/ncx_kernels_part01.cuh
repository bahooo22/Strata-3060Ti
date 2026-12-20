// ncx: ncx_kernels_part01.cuh - part 01 of the ncx_kernels split
// ncx_kernels.cu - NemoChonk-on-.strata kernels that the PR-derived library (ncpr/) does not have:
// codec decode to BF16 (+ inverse FWHT128), embedding gather, and the codec-aware routed expert path.
#include "ncx_kernels.hpp"

#include "ncx_codec.cuh"
#include "kernels/pdl.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>


namespace ncx {

// ------------------------------------------------------------------------------------------------
// FWHT128 helper: all 128 threads of the block call it on s[0..127]
// ------------------------------------------------------------------------------------------------
__device__ __forceinline__ void fwht128_smem(float* s, int tid) {
    #pragma unroll
    for (int len = 1; len < 128; len <<= 1) {
        __syncthreads();
        const float a = s[tid];
        const float b = s[tid ^ len];
        __syncthreads();
        s[tid] = (tid & len) ? (b - a) : (a + b);
    }
    __syncthreads();
    s[tid] *= 0.08838834764831845f;  // 1/sqrt(128)
    __syncthreads();
}

// Normalised 128-point Walsh-Hadamard transform of 128 values held by one warp (lane owns elements 4*lane .. 4*lane+3)
__device__ __forceinline__ void warp_fwht128(float (&v)[4], int lane) {
    float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3];
    v[0] = a + c; v[2] = a - c; v[1] = b + d; v[3] = b - d;
    #pragma unroll
    for (int sh = 1; sh < 32; sh <<= 1) {
        const bool up = (lane & sh) != 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float o = __shfl_xor_sync(0xffffffffu, v[i], sh);
            v[i] = up ? (o - v[i]) : (v[i] + o);
        }
    }
    #pragma unroll
    for (int i = 0; i < 4; ++i) v[i] *= 0.08838834764831845f;
}

// sp-pp-bw: experts whose two matrices are MXFP4 / S3_K / E8P can run on the sm_120 block-scaled MMA kernels (ncx_expert_bw.inc)
__device__ __forceinline__ bool ncx_bw_ok(const ExpDesc& d) {
    return (d.c1 == DC_MX || d.c1 == DC_S3 || d.c1 == DC_E8P) && (d.c2 == DC_MX || d.c2 == DC_S3 || d.c2 == DC_E8P);
}

__device__ __forceinline__ float act_relu2(float x, float clamp_scale) {
    const float c = clamp_scale * tanhf(x / clamp_scale);
    const float r = c > 0.f ? c : 0.f;
    return __fmul_rn(r, r);  // nc-fastmtp: never contracted into the transform's first add (fma(r, r, x)), so fused and unfused paths round alike
}

template <typename OutT> __device__ __forceinline__ OutT cvt_out(float v);
template <> __device__ __forceinline__ float cvt_out<float>(float v) { return v; }
template <> __device__ __forceinline__ __nv_bfloat16 cvt_out<__nv_bfloat16>(float v) { return __float2bfloat16_rn(v); }

// one block (128 threads) per matrix row; W = decode(code) [ -> FWHT128 along the columns ]
template <typename OutT>
__global__ void k_decode_mat(int code, const uint8_t* __restrict__ src, int rows, int cols, int fwht,
                             const uint8_t* __restrict__ e8p, OutT* __restrict__ out) {
    __shared__ float s[128];
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    for (int cb = 0; cb < cols; cb += 128) {
        float v = mat_dec(code, src, rows, cols, row, cb + tid, e8p);
        s[tid] = v;
        if (fwht) {
            __syncthreads();
            fwht128_smem(s, tid);
            v = s[tid];
        }
        out[(size_t)row * cols + cb + tid] = cvt_out<OutT>(v);
        __syncthreads();
    }
}

void launch_decode_bf16(int code, const uint8_t* src, int rows, int cols, bool fwht, const uint8_t* e8p,
                        __nv_bfloat16* out, cudaStream_t st) {
    k_decode_mat<__nv_bfloat16><<<rows, 128, 0, st>>>(code, src, rows, cols, fwht ? 1 : 0, e8p, out);
}
void launch_decode_f32(int code, const uint8_t* src, int rows, int cols, bool fwht, const uint8_t* e8p,
                       float* out, cudaStream_t st) {
    k_decode_mat<float><<<rows, 128, 0, st>>>(code, src, rows, cols, fwht ? 1 : 0, e8p, out);
}

// ------------------------------------------------------------------------------------------------
__global__ void k_gather_embed(const __nv_bfloat16* __restrict__ table, const int* __restrict__ ids, int T, int H,
                               __nv_bfloat16* __restrict__ out) {
    const int t = blockIdx.x;
    const __nv_bfloat16* row = table + (size_t)ids[t] * H;
    for (int h = threadIdx.x; h < H; h += blockDim.x) out[(size_t)t * H + h] = row[h];
}
void launch_gather_embed(const __nv_bfloat16* table, const int* d_ids, int T, int H, __nv_bfloat16* out, cudaStream_t st) {
    k_gather_embed<<<T, 256, 0, st>>>(table, d_ids, T, H, out);
}

// ------------------------------------------------------------------------------------------------
// Routed experts. z [T,768] bf16 (the latent), ids [T*10], wts [T*10].
// ------------------------------------------------------------------------------------------------
// zp = plain float copy, zh = FWHT128 of z (per 128 block); block per token, 128 threads
__global__ void k_latent_prep(const __nv_bfloat16* __restrict__ z, int L, float* __restrict__ zp, float* __restrict__ zh) {
    __shared__ float s[128];
    const int t = blockIdx.x, tid = threadIdx.x;
    for (int cb = 0; cb < L; cb += 128) {
        const float v = __bfloat162float(z[(size_t)t * L + cb + tid]);
        zp[(size_t)t * L + cb + tid] = v;
        s[tid] = v;
        __syncthreads();
        fwht128_smem(s, tid);
        zh[(size_t)t * L + cb + tid] = s[tid];
        __syncthreads();
    }
}

// W1: h[p][r] = dot(row r of w1 (4096 x 768), x), one warp per row; grid (4096/8, P)
template <int NCX_W1R>
__global__ void k_expert_w1(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
                            const __nv_bfloat16* __restrict__ zb, const uint8_t* __restrict__ e8p, int K10,
                            float* __restrict__ h) {
    constexpr int ROWS = 4096, COLS = 768;
    __shared__ __align__(16) float xs[COLS];
    const int p = pl ? pl[blockIdx.y] : blockIdx.y;
    const int t = p / K10;
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;  // expert owned by another GPU (ncx_peer): the whole block skips
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp < COLS / 128) {  // latent chunk of 128 -> (optionally H-transformed) float in smem
        float v[4];
        const __nv_bfloat16* zr = zb + (size_t)t * COLS + warp * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(zr[i]);
        if (d.flags & 1) warp_fwht128(v, lane);
        *reinterpret_cast<float4*>(xs + warp * 128 + lane * 4) = make_float4(v[0], v[1], v[2], v[3]);
    }
    __syncthreads();
    const int r0 = (blockIdx.x * 8 + warp) * NCX_W1R;
    float acc[NCX_W1R];
    SbRaw rr[NCX_W1R][COLS / 256];
    #pragma unroll
    for (int j = 0; j < NCX_W1R; ++j)
        #pragma unroll
        for (int sbi = 0; sbi < COLS / 256; ++sbi) sb_load1(d.c1, d.base, ROWS, COLS, r0 + j, sbi, lane, rr[j][sbi]);
    #pragma unroll
    for (int j = 0; j < NCX_W1R; ++j)
        #pragma unroll
        for (int sbi = 0; sbi < COLS / 256; ++sbi) {
#if !defined(NCX_KDBG_LOADONLY) && !defined(NCX_KDBG_NOGATHER)
            sb_load2(d.c1, rr[j][sbi], e8p);
#endif
        }
    float xr[COLS / 256][8];
    #pragma unroll
    for (int sbi = 0; sbi < COLS / 256; ++sbi) load_x8(xs + sbi * 256, lane, xr[sbi]);
    #pragma unroll
    for (int j = 0; j < NCX_W1R; ++j) {
        acc[j] = 0.f;
        #pragma unroll
#ifdef NCX_KDBG_LOADONLY  // experiment: weight loads + prologue + reduction, no decode / dot
        for (int sbi = 0; sbi < COLS / 256; ++sbi) acc[j] += (float)(rr[j][sbi].a ^ rr[j][sbi].b ^ rr[j][sbi].c) * xr[sbi][0];
#else
        for (int sbi = 0; sbi < COLS / 256; ++sbi) acc[j] += sb_dot_x(d.c1, rr[j][sbi], xr[sbi]);
#endif
    }
    #pragma unroll
    for (int j = 0; j < NCX_W1R; ++j) {
        float v = acc[j];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) h[(size_t)p * ROWS + r0 + j] = v;
    }
}

// a = clamped relu^2 of h, then (when the w2 matrix wants it) FWHT128 over the 4096; block per pair, 128 threads
__global__ void k_expert_act(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
                             const float* __restrict__ h, float clamp_scale, float* __restrict__ a, int skip_mx = 0) {
    __shared__ float s[128];
    const int p = pl ? pl[blockIdx.y] : blockIdx.y;
    const int tid = threadIdx.x;

    if (skip_mx && ncx_bw_ok(tab[ids[p]])) return;  // sp-pp-bw: that expert's activation is made by k_bw_act
    const bool fw = (tab[ids[p]].flags & 2) != 0;
    {
        const int cb = blockIdx.x * 128;
        const float x = h[(size_t)p * 4096 + cb + tid];
        const float c = clamp_scale * tanhf(x / clamp_scale);
        const float r = c > 0.f ? c : 0.f;
        float v = r * r;
        if (fw) {
            s[tid] = v;
            __syncthreads();
            fwht128_smem(s, tid);
            v = s[tid];
            __syncthreads();
        }
        a[(size_t)p * 4096 + cb + tid] = v;
    }
}

// W2: y[p][r] = dot(row r of w2 (768 x 4096), a[p]); grid (768/8, P)
template <int NCX_W2P>
__global__ void k_expert_w2(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
                            const float* __restrict__ hbuf, float clamp_scale, const uint8_t* __restrict__ e8p, float* __restrict__ y) {
    constexpr int ROWS = 768, COLS = 4096;
    extern __shared__ __align__(16) float xs[];  // 4096 floats
    const int p = pl ? pl[blockIdx.y] : blockIdx.y;
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;  // expert owned by another GPU (ncx_peer): the whole block skips
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    // a = clamped relu^2 of the w1 output, (optionally) H-transformed per 128 chunk, straight into smem
    for (int ch = warp; ch < COLS / 128; ch += 8) {
        const float4 hv = *reinterpret_cast<const float4*>(hbuf + (size_t)p * COLS + ch * 128 + lane * 4);
        float v[4] = {act_relu2(hv.x, clamp_scale), act_relu2(hv.y, clamp_scale), act_relu2(hv.z, clamp_scale), act_relu2(hv.w, clamp_scale)};
        if (d.flags & 2) warp_fwht128(v, lane);
        *reinterpret_cast<float4*>(xs + ch * 128 + lane * 4) = make_float4(v[0], v[1], v[2], v[3]);
    }
    __syncthreads();
    const uint8_t* base = d.base + d.w2off;
    __shared__ float part[8][8];
    // warp w owns superblocks w and w+8 of the 16 of a row, for all 8 rows of a pass (16 independent load chains per pass)
    for (int ps = 0; ps < NCX_W2P; ++ps) {
        const int r0 = (blockIdx.x * NCX_W2P + ps) * 8;
        float acc[8];
        SbRaw rr[8][2];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            sb_load1(d.c2, base, ROWS, COLS, r0 + j, warp, lane, rr[j][0]);
            sb_load1(d.c2, base, ROWS, COLS, r0 + j, warp + 8, lane, rr[j][1]);
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            sb_load2(d.c2, rr[j][0], e8p);
            sb_load2(d.c2, rr[j][1], e8p);
        }
        float x0[8], x1[8];
        load_x8(xs + warp * 256, lane, x0);
        load_x8(xs + (warp + 8) * 256, lane, x1);
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = sb_dot_x(d.c2, rr[j][0], x0) + sb_dot_x(d.c2, rr[j][1], x1);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = acc[j];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) part[warp][j] = v;
        }
        __syncthreads();
        if (threadIdx.x < 8) {
            float s = 0.f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) s += part[w][threadIdx.x];
            y[(size_t)p * ROWS + r0 + threadIdx.x] = s;
        }
        __syncthreads();
    }
}

// ---- int8-activation variants (dp4a): the latent / the activation is quantised to int8 per 64-group in the prologue ----
template <int W1R>
__global__ void k_expert_w1q(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
                             const __nv_bfloat16* __restrict__ zb, const uint8_t* __restrict__ e8p, int K10, float* __restrict__ h) {
    constexpr int ROWS = 4096, COLS = 768;
    __shared__ __align__(16) int xq[COLS / 4];
    __shared__ float xsc[COLS / 64];
    const int p = pl ? pl[blockIdx.y] : blockIdx.y;
    const int t = p / K10;
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;  // expert owned by another GPU (ncx_peer): the whole block skips
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (warp < COLS / 128) {
        float v[4];
        const __nv_bfloat16* zr = zb + (size_t)t * COLS + warp * 128 + lane * 4;
        #pragma unroll
        for (int i = 0; i < 4; ++i) v[i] = __bfloat162float(zr[i]);
        if (d.flags & 1) warp_fwht128(v, lane);
        float sc;
        const uint32_t w = quant4_group(v, lane, &sc);
        xq[warp * 32 + lane] = (int)w;
        if ((lane & 15) == 0) xsc[warp * 2 + (lane >> 4)] = sc;
    }
    __syncthreads();
    const int r0 = (blockIdx.x * 8 + warp) * W1R;
    SbRaw rr[W1R][COLS / 256];
    #pragma unroll
    for (int j = 0; j < W1R; ++j)
        #pragma unroll
        for (int sbi = 0; sbi < COLS / 256; ++sbi) sb_load1(d.c1, d.base, ROWS, COLS, r0 + j, sbi, lane, rr[j][sbi]);
    #pragma unroll
    for (int j = 0; j < W1R; ++j)
        #pragma unroll
        for (int sbi = 0; sbi < COLS / 256; ++sbi) sb_load2(d.c1, rr[j][sbi], e8p);
    int x0[COLS / 256], x1[COLS / 256];
    float xs_[COLS / 256];
    #pragma unroll
    for (int sbi = 0; sbi < COLS / 256; ++sbi) {
        x0[sbi] = xq[sbi * 64 + 2 * lane];
        x1[sbi] = xq[sbi * 64 + 2 * lane + 1];
        xs_[sbi] = xsc[sbi * 4 + (lane >> 3)];
    }
    float acc[W1R];
    #pragma unroll
    for (int j = 0; j < W1R; ++j) {
        acc[j] = 0.f;
        #pragma unroll
        for (int sbi = 0; sbi < COLS / 256; ++sbi) acc[j] += sb_dot_q(d.c1, rr[j][sbi], x0[sbi], x1[sbi], xs_[sbi]);
    }
    #pragma unroll
    for (int j = 0; j < W1R; ++j) {
        float v = acc[j];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
        if (lane == 0) h[(size_t)p * ROWS + r0 + j] = v;
    }
}

template <int W2P>
__global__ void k_expert_w2q(const ExpDesc* __restrict__ tab, const int* __restrict__ ids, const int* __restrict__ pl,
                             const float* __restrict__ hbuf, float clamp_scale, const uint8_t* __restrict__ e8p, float* __restrict__ y) {
    constexpr int ROWS = 768, COLS = 4096;
    __shared__ __align__(16) int xq[COLS / 4];
    __shared__ float xsc[COLS / 64];
    const int p = pl ? pl[blockIdx.y] : blockIdx.y;
    const ExpDesc d = tab[ids[p]];
    if (d.base == nullptr) return;  // expert owned by another GPU (ncx_peer): the whole block skips
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int ch = warp; ch < COLS / 128; ch += 8) {
        const float4 hv = *reinterpret_cast<const float4*>(hbuf + (size_t)p * COLS + ch * 128 + lane * 4);
        float v[4] = {act_relu2(hv.x, clamp_scale), act_relu2(hv.y, clamp_scale), act_relu2(hv.z, clamp_scale), act_relu2(hv.w, clamp_scale)};
        if (d.flags & 2) warp_fwht128(v, lane);
        float sc;
        const uint32_t w = quant4_group(v, lane, &sc);
        xq[ch * 32 + lane] = (int)w;
        if ((lane & 15) == 0) xsc[ch * 2 + (lane >> 4)] = sc;
    }
    __syncthreads();
    const uint8_t* base = d.base + d.w2off;
    __shared__ float part[8][8];
    for (int ps = 0; ps < W2P; ++ps) {
        const int r0 = (blockIdx.x * W2P + ps) * 8;
        SbRaw rr[8][2];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            sb_load1(d.c2, base, ROWS, COLS, r0 + j, warp, lane, rr[j][0]);
            sb_load1(d.c2, base, ROWS, COLS, r0 + j, warp + 8, lane, rr[j][1]);
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            sb_load2(d.c2, rr[j][0], e8p);
            sb_load2(d.c2, rr[j][1], e8p);
        }
        const int xa0 = xq[warp * 64 + 2 * lane], xa1 = xq[warp * 64 + 2 * lane + 1];
        const int xb0 = xq[(warp + 8) * 64 + 2 * lane], xb1 = xq[(warp + 8) * 64 + 2 * lane + 1];
        const float sa = xsc[warp * 4 + (lane >> 3)], sb = xsc[(warp + 8) * 4 + (lane >> 3)];
        float acc[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = sb_dot_q(d.c2, rr[j][0], xa0, xa1, sa) + sb_dot_q(d.c2, rr[j][1], xb0, xb1, sb);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            float v = acc[j];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == 0) part[warp][j] = v;
        }
        __syncthreads();
        if (threadIdx.x < 8) {
            float s = 0.f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) s += part[w][threadIdx.x];
            y[(size_t)p * ROWS + r0 + threadIdx.x] = s;
        }
        __syncthreads();
    }
}

__global__ void k_expert_combine(const float* __restrict__ y, const float* __restrict__ wts, int K10,
                                 __nv_bfloat16* __restrict__ out) {
    const int t = blockIdx.x;
    for (int j = threadIdx.x; j < 768; j += blockDim.x) {
        float acc = 0.f;
        for (int k = 0; k < K10; ++k) acc = fmaf(y[((size_t)t * K10 + k) * 768 + j], wts[t * K10 + k], acc);
        out[(size_t)t * 768 + j] = __float2bfloat16_rn(acc);
    }
}

// int8 dp4a expert kernels (Ampere class); on AMD they run on v_dot4 (sudot4) through the hip_compat __dp4a, MXFP4 decode through v_perm
#include "ncx_sm86_experts.cuh"

void (*g_probe)(const char*) = nullptr;
int g_expert_i8 = 0;
int g_trunk_dp = 0;
int g_expert_mode = 0;  // kbench only: 1 = w1 kernel only, 2 = w2 kernel only
static int g_cur_T = 0;  // sp-moe: token rows of the forward call that launches the experts (set by the callers); the grouped TF32 path is a function of this ONLY, never of the pair count of a launch
#define NCX_GROUPED_MIN_T 32
static int g_grouped_on = 0;  // set from the arch table (set_grouped_prefill)
static int g_bw_on = 0;       // sp-pp-bw: sm_120 block-scaled MXFP4 experts in the grouped prefill path (set_bw_experts; needs the sm_120a image)
static int g_bw_x2 = 1;       // sp-pp-bw: 1 = activations as two fp8 planes (value + residual), 2x the MMAs, ~5 more bits (default; NCX_BW_X2=0 = one plane, per-pair relL2 0.034 instead of 0.0009)
#include "ncx_expert_grouped.inc"  // NVIDIA: TF32 / INT8 / sm_120 block-scaled mma.sync experts; AMD: f16 WMMA experts (ncx_expert_grouped_hip.inc)
#if defined(STRATA_USE_HIP)
#include "ncx_hip_gemm.cuh"  // AMD: f16 WMMA GEMM of the int8 trunk for prefill chunks
void set_grouped_f16(bool) {}
static bool launch_expert_pairs_grouped_h(const ExpDesc*, const int*, const int*, int, int, float, const uint8_t*, ExpertScratch&, cudaStream_t) { return false; }
#else
#include "ncx_oldtc_experts.cuh"  // sp-pp-old: FP16 wmma variant for sm_70 / sm_75
void set_grouped_f16(bool on) { g_grouped_h_on = on ? 1 : 0; }
#endif
int g_w1r = 4, g_w2p = 4;  // launch shapes from the arch table (ncx_arch.hpp)
int g_expert_int8 = 0;      // int8 activations + dp4a expert kernels (arch table / NCX_EXPERT_INT8)

void set_grouped_prefill(bool on) { g_grouped_on = on ? 1 : 0; }
#if !defined(STRATA_USE_HIP)
void set_grouped_i8(int mode) { g_grouped_i8 = mode; }
#else
void set_grouped_i8(int) {}
#endif
void set_bw_experts(bool on) {
    g_bw_on = 0;
    if (!on) return;
#if !defined(STRATA_USE_HIP)
    int dev = 0, major = 0, minor = 0, flag = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev);
    if (major != 12 || minor != 0) return;  // sm_120 (RTX 50, PRO 6000); GB10 (sm_121) would need its own image
    {   // does the image loaded for this GPU carry the sm_120a instructions? (a tiny kernel reports the feature macro of the pass it was compiled in)
        int* d = nullptr;
        if (cudaMalloc(&d, sizeof(int)) != cudaSuccess) { (void)cudaGetLastError(); return; }
        cudaMemset(d, 0, sizeof(int));
        k_bw_feat<<<1, 1>>>(d);
        if (cudaMemcpy(&flag, d, sizeof(int), cudaMemcpyDeviceToHost) != cudaSuccess) { (void)cudaGetLastError(); flag = 0; }
        cudaFree(d);
    }
    std::fprintf(stderr, "[ncx] BW experts (sm_120a block-scaled MXFP4 MMA): %s\n", flag == 1 ? "on" : "off (no sm_120a image)");
    if (flag != 1) return;
    g_bw_on = 1;
    g_bw_x2 = std::getenv("NCX_BW_X2") ? std::atoi(std::getenv("NCX_BW_X2")) : 1;
#endif
}
void set_expert_rows(int t) { g_cur_T = t; }
void set_expert_shapes(int w1r, int w2p, int int8) { g_w1r = w1r; g_w2p = w2p; g_expert_int8 = int8; }
void launch_expert_prep(const __nv_bfloat16* z, int T, ExpertScratch& sc, cudaStream_t st) {
    sc.z = z;  // the latent transform now happens inside the w1 kernel (no separate launch)
}
// run the pairs in d_pairs[0..np) (or all T*K10 pairs when d_pairs == nullptr); tab is indexed by expert id
void launch_expert_pairs(const ExpDesc* tab, const int* d_ids, const int* d_pairs, int np, int K10, float clamp_scale,
                         const uint8_t* e8p, ExpertScratch& sc, cudaStream_t st) {
    if (np <= 0) return;
    static const int x_skip = std::getenv("NCX_X_SKIP") ? std::atoi(std::getenv("NCX_X_SKIP")) : 0;  // sp-moe experiment: 1 = skip the expert kernels (garbage output, upper bound of what a faster kernel can give)
    if (x_skip == 1) return;
    if (launch_expert_pairs_grouped_h(tab, d_ids, d_pairs, np, K10, clamp_scale, e8p, sc, st)) return;
    if (launch_expert_pairs_grouped(tab, d_ids, d_pairs, np, K10, clamp_scale, e8p, sc, st)) return;
    if (g_probe) g_probe("x_prep");
    if (g_expert_i8 && sc.aq && sc.as) {
        sm86q::launch_pairs_q(tab, d_ids, d_pairs, np, K10, clamp_scale, e8p, sc, st, g_expert_mode, g_expert_i8);
        if (g_probe) g_probe("x_w2");
        return;
    }
    if (g_expert_mode != 2) {
        const dim3 g1(4096 / (8 * g_w1r), np);
        if (g_expert_int8) {
            switch (g_w1r) {
                case 1: k_expert_w1q<1><<<g1, 256, 0, st>>>(tab, d_ids, d_pairs, sc.z, e8p, K10, sc.h); break;
                case 2: k_expert_w1q<2><<<g1, 256, 0, st>>>(tab, d_ids, d_pairs, sc.z, e8p, K10, sc.h); break;
                default: k_expert_w1q<4><<<g1, 256, 0, st>>>(tab, d_ids, d_pairs, sc.z, e8p, K10, sc.h); break;
            }
        } else switch (g_w1r) {
            case 1: k_expert_w1<1><<<g1, 256, 0, st>>>(tab, d_ids, d_pairs, sc.z, e8p, K10, sc.h); break;
            case 2: k_expert_w1<2><<<g1, 256, 0, st>>>(tab, d_ids, d_pairs, sc.z, e8p, K10, sc.h); break;
            default: k_expert_w1<4><<<g1, 256, 0, st>>>(tab, d_ids, d_pairs, sc.z, e8p, K10, sc.h); break;
        }
    }
    if (g_probe) g_probe("x_w1");
    if (g_expert_mode != 1) {
        const dim3 g2(768 / (8 * g_w2p), np);
        if (g_expert_int8) {
            switch (g_w2p) {
                case 1: k_expert_w2q<1><<<g2, 256, 0, st>>>(tab, d_ids, d_pairs, sc.h, clamp_scale, e8p, sc.y); break;
                case 2: k_expert_w2q<2><<<g2, 256, 0, st>>>(tab, d_ids, d_pairs, sc.h, clamp_scale, e8p, sc.y); break;
                default: k_expert_w2q<4><<<g2, 256, 0, st>>>(tab, d_ids, d_pairs, sc.h, clamp_scale, e8p, sc.y); break;
            }
        } else switch (g_w2p) {
            case 1: k_expert_w2<1><<<g2, 256, 4096 * sizeof(float), st>>>(tab, d_ids, d_pairs, sc.h, clamp_scale, e8p, sc.y); break;
            case 2: k_expert_w2<2><<<g2, 256, 4096 * sizeof(float), st>>>(tab, d_ids, d_pairs, sc.h, clamp_scale, e8p, sc.y); break;
            default: k_expert_w2<4><<<g2, 256, 4096 * sizeof(float), st>>>(tab, d_ids, d_pairs, sc.h, clamp_scale, e8p, sc.y); break;
        }
    }
    if (g_probe) g_probe("x_w2");
}
void launch_expert_combine(const float* y, const float* wts, int T, int K10, __nv_bfloat16* z_out, cudaStream_t st) {
    k_expert_combine<<<T, 256, 0, st>>>(y, wts, K10, z_out);
    if (g_probe) g_probe("x_combine");
}
void launch_routed_experts(const ExpDesc* tab, const int* d_ids, const float* d_wts, const __nv_bfloat16* z, int T,
                           int K10, float clamp_scale, const uint8_t* e8p, ExpertScratch& sc, __nv_bfloat16* z_out,
                           cudaStream_t st) {
    g_cur_T = T;
    launch_expert_prep(z, T, sc, st);
    launch_expert_pairs(tab, d_ids, nullptr, T * K10, K10, clamp_scale, e8p, sc, st);
    launch_expert_combine(sc.y, d_wts, T, K10, z_out, st);
}

// ------------------------------------------------------------------------------------------------
// Compressed trunk: S8_K tensors are re-laid out on the GPU as int8 q[N][K] + float eff[N][K/64] and applied with
// an int8 GEMV (M <= 8 tokens) or dequantised to BF16 scratch for cuBLAS (M > 8). The tensor is stored FWHT-rotated:
// W x = W' (H x), so the activation gets the 128-block Walsh-Hadamard transform first.
