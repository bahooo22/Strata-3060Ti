// ncx: ncx_kernels_gdp_topk.cuh - part 04 of the ncx_kernels split. topk_det, gdp prefill/verify/commit launchers, wide-step kernels
    const float* s_row = scores + (int64_t)t * stride;
    __shared__ uint32_t hist[256];
    __shared__ uint32_t s_prefix, s_rem, s_out, s_ties;
    __shared__ uint32_t s_wsel[8], s_weq[8];
    if (tid == 0) { s_prefix = 0; s_rem = (uint32_t)topk; s_out = 0; s_ties = 0; }
    __syncthreads();
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        const uint32_t pref = s_prefix;
        const uint32_t mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        for (int j = tid; j < kv_len; j += blockDim.x) {
            const uint32_t key = ncx_ord_u32(s_row[j]);
            if ((key & mask) == pref) atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t rem = s_rem, chosen = 0;
            for (int b = 255; b >= 0; --b) {
                const uint32_t c = hist[b];
                if (c >= rem) { chosen = (uint32_t)b; break; }
                rem -= c;
            }
            s_prefix = pref | (chosen << shift);
            s_rem = rem;
        }
        __syncthreads();
    }
    const uint32_t thresh = s_prefix;
    const uint32_t need_ties = s_rem;
    const int lane = tid & 31, warp = tid >> 5;
    for (int base = 0; base < kv_len; base += blockDim.x) {
        const int j = base + tid;
        uint32_t gt = 0, eq = 0;
        if (j < kv_len) {
            const uint32_t key = ncx_ord_u32(s_row[j]);
            gt = key > thresh;
            eq = key == thresh;
        }
        const uint32_t bq = __ballot_sync(0xffffffffu, eq);
        const uint32_t bg = __ballot_sync(0xffffffffu, gt);
        const uint32_t below = (1u << lane) - 1u;
        if (lane == 0) { s_weq[warp] = __popc(bq); }
        __syncthreads();
        // ties taken before this thread = the chunk's ties in lower warps and lanes, on top of the earlier chunks'
        uint32_t eq_before = s_ties + __popc(bq & below);
        for (int w = 0; w < warp; ++w) eq_before += s_weq[w];
        const bool take_eq = eq && eq_before < need_ties;
        const uint32_t sel = gt || take_eq;
        const uint32_t bs = __ballot_sync(0xffffffffu, sel);
        if (lane == 0) s_wsel[warp] = __popc(bs);
        __syncthreads();
        uint32_t pos = s_out + __popc(bs & below);
        for (int w = 0; w < warp; ++w) pos += s_wsel[w];
        if (sel && (int)pos < topk) dst[pos] = j;
        (void)bg;
        __syncthreads();
        if (tid == 0) {
            uint32_t ts = 0, so = 0;
            for (int w = 0; w < 8; ++w) { ts += s_weq[w]; so += s_wsel[w]; }
            s_ties += ts;
            s_out += so;
        }
        __syncthreads();
    }
}
void launch_topk_det(const float* scores, int stride, int32_t* topk_out, int pos_start, int T, int topk, cudaStream_t st) {
    k_topk_det<<<T, 256, 0, st>>>(scores, stride, topk_out, pos_start, topk);
}
}  // namespace ncx
#include "ncx_hip_mqa_r2.cuh"  // RDNA2: one-wave dot2 prompt attention over a Q8_0 K/V cache (default ON on gfx103x, #12018)
namespace ncx {
bool launch_mqa_prefill_r2_q8(const __nv_bfloat16* q, const void* k_cache, const void* v_cache, const int32_t* sparse_idx, int topk, __nv_bfloat16* out,
                              int pos_start, int T, int n_heads, cudaStream_t st) {
#if defined(STRATA_USE_HIP)
    return mqar2::launch_impl(q, k_cache, v_cache, sparse_idx, topk, out, pos_start, T, n_heads, st);
#else
    (void)q; (void)k_cache; (void)v_cache; (void)sparse_idx; (void)topk; (void)out; (void)pos_start; (void)T; (void)n_heads; (void)st;
    return false;
#endif
}

#include "ncx_mtp_kernels.cuh"

// Section 5 helper: decode n elements of a [1, n] row into floats (and the fwht'ed x dot) - used by ncx s5check
}  // namespace ncx

#include "ncx_gdp_prefill.cuh"
#include "ncx_dsa_prefill.cuh"
#include "ncx_topk_par.cuh"

namespace ncx {

bool reserve_gdp_halo(int T) { return gdppp::reserve_gdp_halo(T); }

void launch_gdp_prefill_fused(__nv_bfloat16* d_fused, __nv_bfloat16* q_conv, __nv_bfloat16* k_conv, __nv_bfloat16* v_conv,
                              const __nv_bfloat16* conv_w, const float* A_log, const float* dt_bias,
                              float* ssm, const __nv_bfloat16* o_norm_w, __nv_bfloat16* d_o, __nv_bfloat16* d_onorm,
                              void* wy_ws, size_t wy_ws_bytes,
                              int T, int H, float decay_lower_bound, float eps, cudaStream_t st) {
    gdppp::launch_gdp_prefill_fused_impl(d_fused, q_conv, k_conv, v_conv, conv_w, A_log, dt_bias, ssm, o_norm_w, d_o, d_onorm,
                                         wy_ws, wy_ws_bytes, T, H, decay_lower_bound, eps, st);
}

void launch_gdp_verify_ro(const GdpCommitDesc& desc, const __nv_bfloat16* o_norm_w, __nv_bfloat16* d_o, __nv_bfloat16* d_onorm,
                          int T, int H, float decay_lower_bound, float eps, cudaStream_t st,
                          int8_t* xq_out, float* xsc_out) {
    gdppp::launch_gdp_verify_ro_impl(desc, o_norm_w, d_o, d_onorm, T, H, decay_lower_bound, eps, st, xq_out, xsc_out);
}

void launch_gdp_commit(const GdpCommitDesc* d_descs, int n_layers, int n_commit, int H, float decay_lower_bound, cudaStream_t st) {
    gdppp::launch_gdp_commit_impl(d_descs, n_layers, n_commit, H, decay_lower_bound, st);
}

// ------------------------------------------------------------------------------------------------
// Fused wide-residual step: write (update [+ extra_update]) into 3 wide streams + 0, 1, or 2
// wide-read + RMSNorm outputs from the updated register values in ONE PDL-overlapped launch.
// ------------------------------------------------------------------------------------------------
__device__ __forceinline__ float ws_bf16_round(float x) {
    return __bfloat162float(__float2bfloat16_rn(x));
}
__device__ __forceinline__ float2 ws_bf162_to_f32x2(uint32_t bits) {
    const __nv_bfloat16* p = reinterpret_cast<const __nv_bfloat16*>(&bits);
    return make_float2(__bfloat162float(p[0]), __bfloat162float(p[1]));
}
__device__ __forceinline__ uint32_t ws_f32x2_to_bf162(float a, float b) {
    __nv_bfloat16 p[2];
    p[0] = __float2bfloat16_rn(a);
    p[1] = __float2bfloat16_rn(b);
    uint32_t r;
    memcpy(&r, p, 4);
    return r;
}

template <int K4, int NREADS, bool DO_WRITE>
__global__ void __launch_bounds__(256) k_wide_step_v4(
    float* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ extra_update,
    const float* __restrict__ write_param,
    const float* __restrict__ ret_param,
    float max_forget,
    const float* __restrict__ rp0, const __nv_bfloat16* __restrict__ nw0, __nv_bfloat16* __restrict__ out0,
    const float* __restrict__ rp1, const __nv_bfloat16* __restrict__ nw1, __nv_bfloat16* __restrict__ out1,
    int H, float eps, bool prebaked) {
    const int t = blockIdx.x;
    const int tid = threadIdx.x;
    const int H4 = H >> 2;

    float w0 = 0.f, w1 = 0.f, w2 = 0.f, r0 = 1.f, r1 = 1.f, r2 = 1.f;
    if constexpr (DO_WRITE) {
        w0 = prebaked ? write_param[0] : (2.0f * gdppp::fm_sigmoid(write_param[0]));
        w1 = prebaked ? write_param[1] : (2.0f * gdppp::fm_sigmoid(write_param[1]));
        w2 = prebaked ? write_param[2] : (2.0f * gdppp::fm_sigmoid(write_param[2]));
        r0 = prebaked ? ret_param[0] : (1.0f - max_forget + max_forget * gdppp::fm_sigmoid(ret_param[0]));
        r1 = prebaked ? ret_param[1] : (1.0f - max_forget + max_forget * gdppp::fm_sigmoid(ret_param[1]));
        r2 = prebaked ? ret_param[2] : (1.0f - max_forget + max_forget * gdppp::fm_sigmoid(ret_param[2]));
    }
    float f0a = 0.f, f0b = 0.f, f0c = 0.f;
    float f1a = 0.f, f1b = 0.f, f1c = 0.f;
    uint2 wreg0[K4];
    uint2 wreg1[NREADS >= 2 ? K4 : 1];
    if constexpr (NREADS >= 1) {
        f0a = prebaked ? rp0[0] : gdppp::fm_sigmoid(rp0[0]);
        f0b = prebaked ? rp0[1] : gdppp::fm_sigmoid(rp0[1]);
        f0c = prebaked ? rp0[2] : gdppp::fm_sigmoid(rp0[2]);
        const uint2* p0 = reinterpret_cast<const uint2*>(nw0);
        #pragma unroll
        for (int k = 0; k < K4; ++k) {
            const int i = tid + k * 256;
            wreg0[k] = (i < H4) ? p0[i] : make_uint2(0u, 0u);
        }
    }
    if constexpr (NREADS >= 2) {
        f1a = prebaked ? rp1[0] : gdppp::fm_sigmoid(rp1[0]);
        f1b = prebaked ? rp1[1] : gdppp::fm_sigmoid(rp1[1]);
        f1c = prebaked ? rp1[2] : gdppp::fm_sigmoid(rp1[2]);
        const uint2* p1 = reinterpret_cast<const uint2*>(nw1);
        #pragma unroll
        for (int k = 0; k < K4; ++k) {
            const int i = tid + k * 256;
            wreg1[k] = (i < H4) ? p1[i] : make_uint2(0u, 0u);
        }
    }

    ncpdl::trigger();
    ncpdl::wait();

    float4* st0 = reinterpret_cast<float4*>(streams + (int64_t)t * 3 * H);
    float4* st1 = st0 + H4;
    float4* st2 = st1 + H4;
    const uint2* u4 = DO_WRITE ? (reinterpret_cast<const uint2*>(update) + (int64_t)t * H4) : nullptr;
    const uint2* e4 = (DO_WRITE && extra_update) ? (reinterpret_cast<const uint2*>(extra_update) + (int64_t)t * H4) : nullptr;

    float4 xr0[NREADS >= 1 ? K4 : 1];
    float4 xr1[NREADS >= 2 ? K4 : 1];
    float ssq0 = 0.0f, ssq1 = 0.0f;

    #pragma unroll
    for (int k = 0; k < K4; ++k) {
        const int i = tid + k * 256;
        if (i < H4) {
            float4 a = st0[i];
            float4 b = st1[i];
            float4 c = st2[i];
            if constexpr (DO_WRITE) {
                const uint2 ub = u4[i];
                float2 u01 = ws_bf162_to_f32x2(ub.x);
                float2 u23 = ws_bf162_to_f32x2(ub.y);
                if (e4 != nullptr) {
                    const uint2 eb = e4[i];
                    const float2 e01 = ws_bf162_to_f32x2(eb.x);
                    const float2 e23 = ws_bf162_to_f32x2(eb.y);
                    u01.x += e01.x; u01.y += e01.y;
                    u23.x += e23.x; u23.y += e23.y;
                }
                a.x = fmaf(a.x, r0, w0 * u01.x); a.y = fmaf(a.y, r0, w0 * u01.y);
                a.z = fmaf(a.z, r0, w0 * u23.x); a.w = fmaf(a.w, r0, w0 * u23.y);
                b.x = fmaf(b.x, r1, w1 * u01.x); b.y = fmaf(b.y, r1, w1 * u01.y);
                b.z = fmaf(b.z, r1, w1 * u23.x); b.w = fmaf(b.w, r1, w1 * u23.y);
                c.x = fmaf(c.x, r2, w2 * u01.x); c.y = fmaf(c.y, r2, w2 * u01.y);
                c.z = fmaf(c.z, r2, w2 * u23.x); c.w = fmaf(c.w, r2, w2 * u23.y);
                st0[i] = a; st1[i] = b; st2[i] = c;
            }
            if constexpr (NREADS >= 1) {
                float4 m;
                m.x = ws_bf16_round(fmaf(a.x, f0a, fmaf(b.x, f0b, c.x * f0c)));
                m.y = ws_bf16_round(fmaf(a.y, f0a, fmaf(b.y, f0b, c.y * f0c)));
                m.z = ws_bf16_round(fmaf(a.z, f0a, fmaf(b.z, f0b, c.z * f0c)));
                m.w = ws_bf16_round(fmaf(a.w, f0a, fmaf(b.w, f0b, c.w * f0c)));
                xr0[k] = m;
                ssq0 = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, fmaf(m.w, m.w, ssq0))));
            }
            if constexpr (NREADS >= 2) {
                float4 m;
                m.x = ws_bf16_round(fmaf(a.x, f1a, fmaf(b.x, f1b, c.x * f1c)));
                m.y = ws_bf16_round(fmaf(a.y, f1a, fmaf(b.y, f1b, c.y * f1c)));
                m.z = ws_bf16_round(fmaf(a.z, f1a, fmaf(b.z, f1b, c.z * f1c)));
                m.w = ws_bf16_round(fmaf(a.w, f1a, fmaf(b.w, f1b, c.w * f1c)));
                xr1[k] = m;
                ssq1 = fmaf(m.x, m.x, fmaf(m.y, m.y, fmaf(m.z, m.z, fmaf(m.w, m.w, ssq1))));
            }
        }
    }

    if constexpr (NREADS == 0) return;

    __shared__ float s_w0[8];
    __shared__ float s_w1[8];
    const int lane = tid & 31;
    const int wid = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ssq0 += __shfl_xor_sync(0xffffffffu, ssq0, off);
        if constexpr (NREADS >= 2) ssq1 += __shfl_xor_sync(0xffffffffu, ssq1, off);
    }
    if (lane == 0) {
        s_w0[wid] = ssq0;
        if constexpr (NREADS >= 2) s_w1[wid] = ssq1;
    }
    __syncthreads();
    if (wid == 0) {
        float t0 = (tid < 8) ? s_w0[tid] : 0.0f;
        float t1 = (NREADS >= 2 && tid < 8) ? s_w1[tid] : 0.0f;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            t0 += __shfl_xor_sync(0xffffffffu, t0, off);
            if constexpr (NREADS >= 2) t1 += __shfl_xor_sync(0xffffffffu, t1, off);
        }
        if (tid == 0) {
            s_w0[0] = gdppp::fm_rsqrtf(gdppp::fm_divf(t0, (float)H) + eps);
            if constexpr (NREADS >= 2) s_w1[0] = gdppp::fm_rsqrtf(gdppp::fm_divf(t1, (float)H) + eps);
        }
    }
    __syncthreads();

    if constexpr (NREADS >= 1) {
        const float inv0 = s_w0[0];
        uint2* o4 = reinterpret_cast<uint2*>(out0 + (int64_t)t * H);
        #pragma unroll
        for (int k = 0; k < K4; ++k) {
            const int i = tid + k * 256;
            if (i < H4) {
                const float2 w01 = ws_bf162_to_f32x2(wreg0[k].x);
                const float2 w23 = ws_bf162_to_f32x2(wreg0[k].y);
                const float4 m = xr0[k];
                uint2 ob;
                ob.x = ws_f32x2_to_bf162(m.x * inv0 * w01.x, m.y * inv0 * w01.y);
                ob.y = ws_f32x2_to_bf162(m.z * inv0 * w23.x, m.w * inv0 * w23.y);
                o4[i] = ob;
            }
        }
    }
    if constexpr (NREADS >= 2) {
        const float inv1 = s_w1[0];
        uint2* o4 = reinterpret_cast<uint2*>(out1 + (int64_t)t * H);
        #pragma unroll
        for (int k = 0; k < K4; ++k) {
            const int i = tid + k * 256;
            if (i < H4) {
                const float2 w01 = ws_bf162_to_f32x2(wreg1[k].x);
                const float2 w23 = ws_bf162_to_f32x2(wreg1[k].y);
                const float4 m = xr1[k];
                uint2 ob;
                ob.x = ws_f32x2_to_bf162(m.x * inv1 * w01.x, m.y * inv1 * w01.y);
                ob.y = ws_f32x2_to_bf162(m.z * inv1 * w23.x, m.w * inv1 * w23.y);
                o4[i] = ob;
            }
        }
    }
}

#if !defined(STRATA_USE_HIP)
// 4-CTA Hopper/Blackwell cluster fused wide_step for H = 3072 (H4 = 768 = 4 * 192 threads -> 1 float4/thread, zero loop, 4x SM parallelism at T=1..8)
template <int NREADS, bool DO_WRITE>
__global__ void __launch_bounds__(192) k_wide_step_c4(
    float* __restrict__ streams,
    const __nv_bfloat16* __restrict__ update,
    const __nv_bfloat16* __restrict__ extra_update,
    const float* __restrict__ write_param,
    const float* __restrict__ ret_param,
    float max_forget,
    const float* __restrict__ rp0, const __nv_bfloat16* __restrict__ nw0, __nv_bfloat16* __restrict__ out0,
    const float* __restrict__ rp1, const __nv_bfloat16* __restrict__ nw1, __nv_bfloat16* __restrict__ out1,
    int H, float eps, bool prebaked) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    namespace cg = cooperative_groups;
    cg::cluster_group cl = cg::this_cluster();
    const int cr = (int)cl.block_rank();
    const int t = blockIdx.y;
    const int tid = threadIdx.x;
    const int H4 = 768;
    const int i = cr * 192 + tid;

    float w0 = 0.f, w1 = 0.f, w2 = 0.f, r0 = 1.f, r1 = 1.f, r2 = 1.f;
    if constexpr (DO_WRITE) {
        w0 = prebaked ? write_param[0] : (2.0f * gdppp::fm_sigmoid(write_param[0]));
        w1 = prebaked ? write_param[1] : (2.0f * gdppp::fm_sigmoid(write_param[1]));
        w2 = prebaked ? write_param[2] : (2.0f * gdppp::fm_sigmoid(write_param[2]));
        r0 = prebaked ? ret_param[0] : (1.0f - max_forget + max_forget * gdppp::fm_sigmoid(ret_param[0]));
        r1 = prebaked ? ret_param[1] : (1.0f - max_forget + max_forget * gdppp::fm_sigmoid(ret_param[1]));
        r2 = prebaked ? ret_param[2] : (1.0f - max_forget + max_forget * gdppp::fm_sigmoid(ret_param[2]));
    }
    float f0a = 0.f, f0b = 0.f, f0c = 0.f;
    float f1a = 0.f, f1b = 0.f, f1c = 0.f;
    uint2 wreg0 = make_uint2(0u, 0u), wreg1 = make_uint2(0u, 0u);
    if constexpr (NREADS >= 1) {
        f0a = prebaked ? rp0[0] : gdppp::fm_sigmoid(rp0[0]);
        f0b = prebaked ? rp0[1] : gdppp::fm_sigmoid(rp0[1]);
        f0c = prebaked ? rp0[2] : gdppp::fm_sigmoid(rp0[2]);
        wreg0 = reinterpret_cast<const uint2*>(nw0)[i];
    }
    if constexpr (NREADS >= 2) {
        f1a = prebaked ? rp1[0] : gdppp::fm_sigmoid(rp1[0]);
        f1b = prebaked ? rp1[1] : gdppp::fm_sigmoid(rp1[1]);
        f1c = prebaked ? rp1[2] : gdppp::fm_sigmoid(rp1[2]);
        wreg1 = reinterpret_cast<const uint2*>(nw1)[i];
    }

    ncpdl::trigger();
    ncpdl::wait();

    float4* st0 = reinterpret_cast<float4*>(streams + (int64_t)t * 3 * H);
    float4* st1 = st0 + H4;
    float4* st2 = st1 + H4;
    float4 a = st0[i];
    float4 b = st1[i];
    float4 c = st2[i];
    if constexpr (DO_WRITE) {
        const uint2 ub = reinterpret_cast<const uint2*>(update)[(int64_t)t * H4 + i];
        float2 u01 = ws_bf162_to_f32x2(ub.x);
        float2 u23 = ws_bf162_to_f32x2(ub.y);
        if (extra_update != nullptr) {
            const uint2 eb = reinterpret_cast<const uint2*>(extra_update)[(int64_t)t * H4 + i];
            const float2 e01 = ws_bf162_to_f32x2(eb.x);
            const float2 e23 = ws_bf162_to_f32x2(eb.y);
            u01.x += e01.x; u01.y += e01.y;
            u23.x += e23.x; u23.y += e23.y;
        }
        a.x = fmaf(a.x, r0, w0 * u01.x); a.y = fmaf(a.y, r0, w0 * u01.y);
        a.z = fmaf(a.z, r0, w0 * u23.x); a.w = fmaf(a.w, r0, w0 * u23.y);
        b.x = fmaf(b.x, r1, w1 * u01.x); b.y = fmaf(b.y, r1, w1 * u01.y);
        b.z = fmaf(b.z, r1, w1 * u23.x); b.w = fmaf(b.w, r1, w1 * u23.y);
        c.x = fmaf(c.x, r2, w2 * u01.x); c.y = fmaf(c.y, r2, w2 * u01.y);
        c.z = fmaf(c.z, r2, w2 * u23.x); c.w = fmaf(c.w, r2, w2 * u23.y);
        st0[i] = a; st1[i] = b; st2[i] = c;
    }
    if constexpr (NREADS == 0) return;

    float4 m0 = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 m1 = make_float4(0.f, 0.f, 0.f, 0.f);
    float ssq0 = 0.0f, ssq1 = 0.0f;
    if constexpr (NREADS >= 1) {
        m0.x = ws_bf16_round(fmaf(a.x, f0a, fmaf(b.x, f0b, c.x * f0c)));
        m0.y = ws_bf16_round(fmaf(a.y, f0a, fmaf(b.y, f0b, c.y * f0c)));
        m0.z = ws_bf16_round(fmaf(a.z, f0a, fmaf(b.z, f0b, c.z * f0c)));
        m0.w = ws_bf16_round(fmaf(a.w, f0a, fmaf(b.w, f0b, c.w * f0c)));
        ssq0 = fmaf(m0.x, m0.x, fmaf(m0.y, m0.y, fmaf(m0.z, m0.z, m0.w * m0.w)));
    }
    if constexpr (NREADS >= 2) {
        m1.x = ws_bf16_round(fmaf(a.x, f1a, fmaf(b.x, f1b, c.x * f1c)));
        m1.y = ws_bf16_round(fmaf(a.y, f1a, fmaf(b.y, f1b, c.y * f1c)));
        m1.z = ws_bf16_round(fmaf(a.z, f1a, fmaf(b.z, f1b, c.z * f1c)));
        m1.w = ws_bf16_round(fmaf(a.w, f1a, fmaf(b.w, f1b, c.w * f1c)));
        ssq1 = fmaf(m1.x, m1.x, fmaf(m1.y, m1.y, fmaf(m1.z, m1.z, m1.w * m1.w)));
    }

    __shared__ float s_w0[6];
    __shared__ float s_w1[6];
    __shared__ float s_part[2];
    __shared__ float s_inv[2];
    const int lane = tid & 31;
    const int wid = tid >> 5;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        ssq0 += __shfl_xor_sync(0xffffffffu, ssq0, off);
        if constexpr (NREADS >= 2) ssq1 += __shfl_xor_sync(0xffffffffu, ssq1, off);
    }
    if (lane == 0) {
        s_w0[wid] = ssq0;
        if constexpr (NREADS >= 2) s_w1[wid] = ssq1;
    }
    __syncthreads();
    if (wid == 0) {
        float t0 = (tid < 6) ? s_w0[tid] : 0.0f;
        float t1 = (NREADS >= 2 && tid < 6) ? s_w1[tid] : 0.0f;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            t0 += __shfl_xor_sync(0xffffffffu, t0, off);
            if constexpr (NREADS >= 2) t1 += __shfl_xor_sync(0xffffffffu, t1, off);
        }
        if (tid == 0) {
            s_part[0] = t0;
            if constexpr (NREADS >= 2) s_part[1] = t1;
        }
    }
    cl.sync();
    if (tid == 0) {
        float g0 = 0.0f, g1 = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const float* peer = cl.map_shared_rank(s_part, r);
            g0 += peer[0];
            if constexpr (NREADS >= 2) g1 += peer[1];
        }
        s_inv[0] = gdppp::fm_rsqrtf(gdppp::fm_divf(g0, (float)H) + eps);
        if constexpr (NREADS >= 2) s_inv[1] = gdppp::fm_rsqrtf(gdppp::fm_divf(g1, (float)H) + eps);
    }
    __syncthreads();
    if constexpr (NREADS >= 1) {
        const float inv0 = s_inv[0];
        const float2 w01 = ws_bf162_to_f32x2(wreg0.x);
        const float2 w23 = ws_bf162_to_f32x2(wreg0.y);
        uint2 ob;
        ob.x = ws_f32x2_to_bf162(m0.x * inv0 * w01.x, m0.y * inv0 * w01.y);
        ob.y = ws_f32x2_to_bf162(m0.z * inv0 * w23.x, m0.w * inv0 * w23.y);
        reinterpret_cast<uint2*>(out0 + (int64_t)t * H)[i] = ob;
    }
    if constexpr (NREADS >= 2) {
        const float inv1 = s_inv[1];
        const float2 w01 = ws_bf162_to_f32x2(wreg1.x);
        const float2 w23 = ws_bf162_to_f32x2(wreg1.y);
        uint2 ob;
        ob.x = ws_f32x2_to_bf162(m1.x * inv1 * w01.x, m1.y * inv1 * w01.y);
        ob.y = ws_f32x2_to_bf162(m1.z * inv1 * w23.x, m1.w * inv1 * w23.y);
        reinterpret_cast<uint2*>(out1 + (int64_t)t * H)[i] = ob;
    }
    cl.sync();
#endif
}

template <typename... KArgs, typename... Args>
static inline void launch_c4(void (*kern)(KArgs...), int T, cudaStream_t st, Args... args) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(4, T);
    cfg.blockDim = dim3(192);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = st;
    cudaLaunchAttribute at[2];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = 4;
    at[0].val.clusterDim.y = 1;
    at[0].val.clusterDim.z = 1;
    int na = 1;
    if (ncpdl::g_on) {
        at[na].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        at[na].val.programmaticStreamSerializationAllowed = 1;
        ++na;
    }
    cfg.attrs = at;
    cfg.numAttrs = na;
    cudaLaunchKernelEx(&cfg, kern, static_cast<KArgs>(args)...);
}
#endif

void launch_wide_step(float* streams,
                      const __nv_bfloat16* update, const __nv_bfloat16* extra_update,
                      const float* write_param, const float* ret_param, float max_forget,
                      const float* read_param0, const __nv_bfloat16* norm_w0, __nv_bfloat16* out0,
                      const float* read_param1, const __nv_bfloat16* norm_w1, __nv_bfloat16* out1,
                      int T, int H, float eps, cudaStream_t st, bool prebaked) {
    if (T <= 0) return;
    const bool dw = (update != nullptr && write_param != nullptr && ret_param != nullptr);
    const int nr = (out0 != nullptr ? 1 : 0) + (out1 != nullptr ? 1 : 0);
#if !defined(STRATA_USE_HIP)
    static const bool use_c4 = [] {
        if (const char* v = std::getenv("NCX_WIDE_CLUSTER"); v && std::atoi(v) == 0) return false;
        int dev = 0, maj = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
        return maj >= 9;
    }();
    if (use_c4 && H == 3072) {
        if (dw) {
            if (nr == 2) launch_c4(k_wide_step_c4<2, true>, T, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps, prebaked);
            else if (nr == 1) launch_c4(k_wide_step_c4<1, true>, T, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps, prebaked);
            else launch_c4(k_wide_step_c4<0, true>, T, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps, prebaked);
        } else {
            if (nr == 2) launch_c4(k_wide_step_c4<2, false>, T, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps, prebaked);
            else if (nr == 1) launch_c4(k_wide_step_c4<1, false>, T, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps, prebaked);
        }
        return;
    }
#endif
    if (H <= 3072) {
        if (dw) {
            if (nr == 2) ncpdl::launch(k_wide_step_v4<3, 2, true>, dim3(T), dim3(256), 0, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps, prebaked);
            else if (nr == 1) ncpdl::launch(k_wide_step_v4<3, 1, true>, dim3(T), dim3(256), 0, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps, prebaked);
            else ncpdl::launch(k_wide_step_v4<3, 0, true>, dim3(T), dim3(256), 0, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps, prebaked);
        } else {
            if (nr == 2) ncpdl::launch(k_wide_step_v4<3, 2, false>, dim3(T), dim3(256), 0, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps, prebaked);
            else if (nr == 1) ncpdl::launch(k_wide_step_v4<3, 1, false>, dim3(T), dim3(256), 0, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps, prebaked);
        }
    } else {
        if (dw) {
            if (nr == 2) ncpdl::launch(k_wide_step_v4<6, 2, true>, dim3(T), dim3(256), 0, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps, prebaked);
            else if (nr == 1) ncpdl::launch(k_wide_step_v4<6, 1, true>, dim3(T), dim3(256), 0, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps, prebaked);
            else ncpdl::launch(k_wide_step_v4<6, 0, true>, dim3(T), dim3(256), 0, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps, prebaked);
        } else {
            if (nr == 2) ncpdl::launch(k_wide_step_v4<6, 2, false>, dim3(T), dim3(256), 0, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps, prebaked);
            else if (nr == 1) ncpdl::launch(k_wide_step_v4<6, 1, false>, dim3(T), dim3(256), 0, st, streams, update, extra_update, write_param, ret_param, max_forget, read_param0, norm_w0, out0, read_param1, norm_w1, out1, H, eps, prebaked);
        }
    }
}

bool launch_dsa_indexer_scores_fast(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                                    const __nv_bfloat16* idx_k_cache, float* scores,
                                    int pos_start, int T, int idx_heads, int idx_dim, int sm_ver, cudaStream_t st) {
    return dsapp::launch_dsa_indexer_scores_fast_impl(q_idx, w_idx, idx_k_cache, scores, pos_start, T, idx_heads, idx_dim, sm_ver, st);
}

bool launch_dsa_indexer_topk_filtered(const __nv_bfloat16* q_idx, const __nv_bfloat16* w_idx,
                                      const __nv_bfloat16* idx_k_cache, float* score_scratch, size_t score_scratch_elems,
                                      int32_t* topk_out, int pos_start, int T, int idx_heads, int idx_dim, int topk,
                                      int sm_ver, cudaStream_t st) {
    return dsapp::launch_dsa_indexer_topk_filtered_impl(q_idx, w_idx, idx_k_cache, score_scratch, score_scratch_elems,
                                                        topk_out, pos_start, T, idx_heads, idx_dim, topk, sm_ver, st);
}

bool launch_topk_par(const float* scores, int stride, int32_t* topk_out, int pos_start, int T, int topk,
                     uint32_t* scratch, size_t scratch_words, cudaStream_t st) {
    return dsapp::launch_topk_par(scores, stride, topk_out, pos_start, T, topk, scratch, scratch_words, st);
}

void launch_topk_det_fast(const float* scores, int stride, int32_t* topk_out, int pos_start, int T, int topk, cudaStream_t st) {
    dsapp::launch_topk_det_fast_impl(scores, stride, topk_out, pos_start, T, topk, st);
}

bool launch_topk_det_fast_mb(const float* scores, int stride, int32_t* topk_out, int pos_start, int T, int topk, cudaStream_t st) {
    return dsapp::launch_topk_det_fast_mb_impl(scores, stride, topk_out, pos_start, T, topk, st);
}

bool launch_mqa_prefill_whole_row(const __nv_bfloat16* q, const void* k_cache, const void* v_cache,
                                  const int32_t* sparse_idx, int topk, __nv_bfloat16* out,
                                  int pos_start, int T, int n_heads, int sm_ver, int kv_fmt, cudaStream_t st) {
    return dsapp::launch_mqa_prefill_whole_row_impl(q, k_cache, v_cache, sparse_idx, topk, out, pos_start, T, n_heads, sm_ver, kv_fmt, st);
}
bool launch_mqa_prefill_whole_row_q8(const __nv_bfloat16* q, const uint8_t* k_cache, const uint8_t* v_cache,
                                     const int32_t* sparse_idx, int topk, __nv_bfloat16* out,
                                     int pos_start, int T, int n_heads, cudaStream_t st) {
#if defined(STRATA_USE_HIP)
    return dsapp::launch_mqa_prefill_whole_row_q8_impl(q, k_cache, v_cache, sparse_idx, topk, out, pos_start, T, n_heads, st);
#else
    (void)q; (void)k_cache; (void)v_cache; (void)sparse_idx; (void)topk; (void)out; (void)pos_start; (void)T; (void)n_heads; (void)st;
    return false;
#endif
}

__global__ void k_logit_hist_topk(const float* __restrict__ logits, int vocab, const float* __restrict__ d_max_val,
                                  uint32_t* __restrict__ d_hist) {
    __shared__ uint32_t sh[256];
    for (int i = threadIdx.x; i < 256; i += blockDim.x) sh[i] = 0u;
    __syncthreads();
    const float max_l = d_max_val[0];
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int i = tid; i < vocab; i += stride) {
        const float v = logits[i];
        if (!isfinite(v)) continue;
        const float d = max_l - v;
        if (d < 32.0f) {
            int b = 255 - (int)(d * 8.0f);
            if (b < 0) b = 0;
            if (b > 255) b = 255;
            atomicAdd(&sh[b], 1u);
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 256; i += blockDim.x) {
        const uint32_t c = sh[i];
        if (c) atomicAdd(&d_hist[i], c);
    }
}

__global__ void k_hist_resolve_cut(const uint32_t* __restrict__ d_hist, int top_k, const float* __restrict__ d_max_val,
                                   float min_off, float* __restrict__ d_cut_out) {
    const float max_l = d_max_val[0];
    uint32_t cum = 0u;
    int chosen_b = 0;
    for (int b = 255; b >= 0; --b) {
        cum += d_hist[b];
        if ((int)cum >= top_k) { chosen_b = b; break; }
    }
    const float topk_cut = (chosen_b > 0) ? (max_l - (float)(256 - chosen_b) * 0.125f - 1e-4f) : -1e30f;
    const float minp_cut = (min_off > -1e29f) ? (max_l + min_off) : -1e30f;
    *d_cut_out = fmaxf(topk_cut, minp_cut);
}

