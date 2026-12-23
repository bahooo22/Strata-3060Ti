// pack: nemochonk_gdp_row_tile.cuh - part 01 of the nemochonk_gdp split. GDP row-tile kernels (device/cpu), conv1d row
// =============================================================================
// engine/src/nemochonk/nemochonk_gdp.cu
//
// Gated DeltaProduct (`GDP P=3` Householder) Sublayer Kernels:
//   - Fused `w_gdp_in` projection (`[M, dim] -> [M, gdp_fused_in_dim]`)
//   - 4-tap causal `conv1d + SiLU` (sequential, single-step, and tree `conv4_taps`)
//   - Per-head `L2` normalization (`q * dk^-0.5`, `k`), `decay`, and `beta`
//   - `[8, 128]` (`4 KiB` register tile) row-decoupled `GDP P=3` scan (`gdp_p3_forward`)
//   - Chunk-64 WY parallel representation scan (`gdp_p3_chunk64_wy_forward`)
//   - `gdp_commit_lazy` forked-stream state writeback
//   - Mamba2 post-SiLU gated `RMSNorm + wo`
//   - Graph warmup pad-row zeroing + `sanitize_gdp_warmup_state`
// =============================================================================

#if __has_include("strata/nemochonk/nemochonk_kernels.hpp")
#include "strata/nemochonk/nemochonk_kernels.hpp"
#else
#include "../../include/strata/nemochonk/nemochonk_kernels.hpp"
#endif

#include "nemochonk_cuda_stage.cuh"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <vector>

namespace strata::nemochonk {

// -----------------------------------------------------------------------------
// Real GPU Device Kernel (`__CUDA_ARCH__` / `__HIP_DEVICE_COMPILE__`)
// -----------------------------------------------------------------------------
#if (defined(__CUDACC__) || defined(__HIPCC__)) && !defined(NEMOCHONK_SIM_GPU)
namespace dev {

template <uint32_t BLOCK_V>
__global__ void gdp_p3_row_tile_kernel(
    const float* __restrict__ q_seq,
    const float* __restrict__ k_seq,
    const float* __restrict__ v_seq,
    const float* __restrict__ beta_seq,
    const float* __restrict__ decay_seq,
    const float* __restrict__ s_init,
    float*       __restrict__ out_seq,
    float*       __restrict__ s_final,
    uint32_t T,
    uint32_t H,
    uint32_t Dk,
    uint32_t Dv,
    uint32_t P
) {
    const uint32_t h = blockIdx.x;
    const uint32_t v_off = blockIdx.y * BLOCK_V;
    if (h >= H || v_off >= Dv) return;

    // Prefetch initial state pointers BEFORE `pdl_wait_primary()`!
    const float* __restrict__ s_src_h = s_init + static_cast<size_t>(h) * Dv * Dk;
    float*       __restrict__ s_dst_h = s_final + static_cast<size_t>(h) * Dv * Dk;

    gpu::pdl_wait_primary();

    const uint32_t lane = threadIdx.x;
    if (lane >= Dk) return;

    // Register-resident `[BLOCK_V]` column slice per lane (`[8, 128]` = 4 KiB across 128 lanes)
    float s_col[BLOCK_V];
#pragma unroll
    for (uint32_t r = 0u; r < BLOCK_V; ++r) {
        s_col[r] = (v_off + r < Dv) ? s_src_h[static_cast<size_t>(v_off + r) * Dk + lane] : 0.0f;
    }

    __shared__ float sm_reduce[BLOCK_V * 4u];
    const uint32_t warp_id = lane >> 5;
    const uint32_t warp_lane = lane & 31u;
    const uint32_t num_warps = (Dk + 31u) >> 5;

    for (uint32_t t = 0u; t < T; ++t) {
        const float dec = decay_seq[static_cast<size_t>(t) * H + h];
#pragma unroll
        for (uint32_t r = 0u; r < BLOCK_V; ++r) {
            s_col[r] *= dec;
        }

        for (uint32_t p = 0u; p < P; ++p) {
            const float* __restrict__ kp = k_seq + (static_cast<size_t>(t * H + h) * P + p) * Dk;
            const float* __restrict__ vp = v_seq + (static_cast<size_t>(t * H + h) * P + p) * Dv + v_off;
            const float bp = beta_seq[(static_cast<size_t>(t) * H + h) * P + p];
            const float k_val = kp[lane];

#pragma unroll
            for (uint32_t r = 0u; r < BLOCK_V; ++r) {
                float p_sum = s_col[r] * k_val;
#pragma unroll
                for (int off = 16; off >= 1; off >>= 1) {
#if defined(__HIP_DEVICE_COMPILE__)
                    p_sum += __shfl_xor(p_sum, off);
#else
                    p_sum += __shfl_xor_sync(0xFFFFFFFFu, p_sum, off);
#endif
                }
                if (warp_lane == 0u) sm_reduce[r * 4u + warp_id] = p_sum;
            }
            __syncthreads();

#pragma unroll
            for (uint32_t r = 0u; r < BLOCK_V; ++r) {
                if (v_off + r < Dv) {
                    float pred = 0.0f;
                    for (uint32_t w = 0u; w < num_warps; ++w) pred += sm_reduce[r * 4u + w];
                    const float delta = (vp[r] - pred) * bp;
                    s_col[r] += delta * k_val;
                }
            }
            __syncthreads();
        }

        const float* __restrict__ qt = q_seq + (static_cast<size_t>(t) * H + h) * Dk;
        const float q_val = qt[lane];
#pragma unroll
        for (uint32_t r = 0u; r < BLOCK_V; ++r) {
            float o_sum = s_col[r] * q_val;
#pragma unroll
            for (int off = 16; off >= 1; off >>= 1) {
#if defined(__HIP_DEVICE_COMPILE__)
                o_sum += __shfl_xor(o_sum, off);
#else
                o_sum += __shfl_xor_sync(0xFFFFFFFFu, o_sum, off);
#endif
            }
            if (warp_lane == 0u) sm_reduce[r * 4u + warp_id] = o_sum;
        }
        __syncthreads();

        if (lane < BLOCK_V && (v_off + lane) < Dv) {
            float acc = 0.0f;
            for (uint32_t w = 0u; w < num_warps; ++w) acc += sm_reduce[lane * 4u + w];
            out_seq[(static_cast<size_t>(t) * H + h) * Dv + v_off + lane] = acc;
        }
        __syncthreads();
    }

#pragma unroll
    for (uint32_t r = 0u; r < BLOCK_V; ++r) {
        if (v_off + r < Dv) {
            s_dst_h[static_cast<size_t>(v_off + r) * Dk + lane] = s_col[r];
        }
    }

    gpu::pdl_trigger_dependents();
}

} // namespace dev

namespace {

inline bool gdp_p3_device_shape_ok(uint32_t Dk, uint32_t Dv) noexcept {
    // One CTA per (head, 8-row V slice) with Dk lanes: full warps only, and at most 4
    // warps because `sm_reduce` holds 4 partials per row.
    return Dv % 8u == 0u && Dk % 32u == 0u && Dk >= 32u && Dk <= 128u;
}

// Real device GDP P=3 scan on host or device buffers. `s_init` may equal `s_final`
// (in-place single-step update): every CTA reads its own state slice into registers
// before writing the same slice back, so one shared device buffer is safe.
// Returns false if the shape is not supported or CUDA failed (host path then runs).
bool gdp_p3_device_scan(
    devstage::stream_t st,
    const float* q_seq, const float* k_seq, const float* v_seq,
    const float* beta_seq, const float* decay_seq,
    const float* s_init, float* out_seq, float* s_final,
    uint32_t T, uint32_t H, uint32_t Dk, uint32_t Dv, uint32_t P
) {
    if (T == 0u || H == 0u || !gdp_p3_device_shape_ok(Dk, Dv)) return false;
    devstage::Stager sg(st);
    const size_t state_n = static_cast<size_t>(H) * Dv * Dk;
    const float* d_q  = sg.in(q_seq, static_cast<size_t>(T) * H * Dk);
    const float* d_k  = sg.in(k_seq, static_cast<size_t>(T) * H * P * Dk);
    const float* d_v  = sg.in(v_seq, static_cast<size_t>(T) * H * P * Dv);
    const float* d_b  = sg.in(beta_seq, static_cast<size_t>(T) * H * P);
    const float* d_dc = sg.in(decay_seq, static_cast<size_t>(T) * H);
    const float* d_s0 = sg.in(s_init, state_n);
    float*       d_o  = sg.out(out_seq, static_cast<size_t>(T) * H * Dv);
    float*       d_s1 = sg.out(s_final, state_n);
    if (sg.ok()) {
        const dim3 grid(H, Dv / 8u);
        const dim3 block(Dk);
        dev::gdp_p3_row_tile_kernel<8u><<<grid, block, 0, st>>>(
            d_q, d_k, d_v, d_b, d_dc, d_s0, d_o, d_s1, T, H, Dk, Dv, P
        );
    }
    const bool ok = sg.finish("gdp_p3_row_tile_kernel");
    gpu::note_device_launch(ok);
    return ok;
}

} // namespace
#endif

namespace {

// Exact `[BLOCK_V, Dk]` row-decoupled scan body (portable C++20)
inline void gdp_p3_row_tile_cpu(
    const float* q_seq,
    const float* k_seq,
    const float* v_seq,
    const float* beta_seq,
    const float* decay_seq,
    const float* s_init_h,
    float*       out_seq,
    float*       s_final_h,
    uint32_t     T,
    uint32_t     h,
    uint32_t     H,
    uint32_t     Dk,
    uint32_t     Dv,
    uint32_t     P,
    uint32_t     v_off,
    uint32_t     block_v
) noexcept {
    // Stack buffer up to [8, 128] = 4 KiB register tile, or vector fallback for custom Dk > 256
    std::array<float, 8u * 256u> stack_tile{};
    std::vector<float> heap_tile;
    float* s_reg = nullptr;
    if (block_v <= 8u && Dk <= 256u) {
        s_reg = stack_tile.data();
    } else {
        heap_tile.resize(static_cast<size_t>(block_v) * Dk);
        s_reg = heap_tile.data();
    }

    for (uint32_t r = 0u; r < block_v; ++r) {
        const float* src = s_init_h + static_cast<size_t>(v_off + r) * Dk;
        std::copy_n(src, Dk, s_reg + static_cast<size_t>(r) * Dk);
    }

    for (uint32_t t = 0u; t < T; ++t) {
        const float dec = decay_seq[static_cast<size_t>(t) * H + h];
        for (uint32_t r = 0u; r < block_v; ++r) {
            float* sr = s_reg + static_cast<size_t>(r) * Dk;
            for (uint32_t c = 0u; c < Dk; ++c) {
                sr[c] *= dec;
            }
        }

        for (uint32_t p = 0u; p < P; ++p) {
            const float* kp = k_seq + (static_cast<size_t>(t * H + h) * P + p) * Dk;
            const float* vp = v_seq + (static_cast<size_t>(t * H + h) * P + p) * Dv + v_off;
            const float  bp = beta_seq[(static_cast<size_t>(t) * H + h) * P + p];

            for (uint32_t r = 0u; r < block_v; ++r) {
                float* sr = s_reg + static_cast<size_t>(r) * Dk;
                float pred = 0.0f;
                for (uint32_t c = 0u; c < Dk; ++c) {
                    pred += sr[c] * kp[c];
                }
                const float delta = (vp[r] - pred) * bp;
                for (uint32_t c = 0u; c < Dk; ++c) {
                    sr[c] += delta * kp[c];
                }
            }
        }

        const float* qt = q_seq + (static_cast<size_t>(t) * H + h) * Dk;
        float*       ot = out_seq + (static_cast<size_t>(t) * H + h) * Dv + v_off;
        for (uint32_t r = 0u; r < block_v; ++r) {
            const float* sr = s_reg + static_cast<size_t>(r) * Dk;
            float acc = 0.0f;
            for (uint32_t c = 0u; c < Dk; ++c) {
                acc += sr[c] * qt[c];
            }
            ot[r] = acc;
        }
    }

    for (uint32_t r = 0u; r < block_v; ++r) {
        float* dst = s_final_h + static_cast<size_t>(v_off + r) * Dk;
        std::copy_n(s_reg + static_cast<size_t>(r) * Dk, Dk, dst);
    }
}

inline void gdp_conv1d_row_cpu(
    const ModelConfig&    cfg,
    const GdpLayerParams& params,
    const float*          proj_all,
    const float*          proj_row,
    const float*          conv_state_in,
    uint32_t              row_idx,
    const int8_t*         taps_row, // nullable
    float*                q_norm_row,
    float*                k_norm_row,
    float*                v_conv_row,
    float*                beta_row,
    float*                decay_row
) noexcept {
    const uint32_t q_dim     = cfg.gdp_q_dim();
    const uint32_t k_dim     = cfg.gdp_k_dim();
    const uint32_t v_dim     = cfg.gdp_v_dim();
    const uint32_t conv_ch   = cfg.gdp_conv_channels();
    const uint32_t gate_dim  = cfg.gdp_gate_dim();
    const uint32_t H         = cfg.gdp_heads;
    const uint32_t Dk        = cfg.gdp_dk;
    const uint32_t Dv        = cfg.gdp_dv;
    const uint32_t P         = cfg.gdp_householder_p;
    const uint32_t fused_dim = cfg.gdp_fused_in_dim();

    std::vector<float> q_tmp(q_dim, 0.0f);
    std::vector<float> k_tmp(k_dim, 0.0f);

    std::array<float, 4> w_tap{0.0f, 0.0f, 0.0f, 1.0f};
    const bool has_conv_w = !params.w_conv.empty();

    for (uint32_t c = 0u; c < conv_ch; ++c) {
        if (has_conv_w) {
            builtin_dequantize_matrix_row(params.w_conv, c, w_tap.data());
        }
        float acc = 0.0f;
        for (uint32_t j = 0u; j < 4u; ++j) {
            float x_val = 0.0f;
            if (taps_row != nullptr) {
                const int8_t tap = taps_row[j];
                if (tap < 0) {
                    const int32_t hist_idx = 3 + static_cast<int32_t>(tap);
                    x_val = (conv_state_in != nullptr && hist_idx >= 0 && hist_idx < 3)
                          ? conv_state_in[static_cast<size_t>(c) * 3u + static_cast<size_t>(hist_idx)]
                          : 0.0f;
                } else {
                    x_val = proj_all[static_cast<size_t>(tap) * fused_dim + c];
                }
            } else {
                const int32_t rel = static_cast<int32_t>(row_idx) - 3 + static_cast<int32_t>(j);
                if (rel >= 0) {
                    x_val = proj_all[static_cast<size_t>(rel) * fused_dim + c];
                } else {
                    const int32_t hist_idx = 3 + rel;
                    x_val = (conv_state_in != nullptr && hist_idx >= 0 && hist_idx < 3)
                          ? conv_state_in[static_cast<size_t>(c) * 3u + static_cast<size_t>(hist_idx)]
                          : 0.0f;
                }
            }
            acc += w_tap[j] * x_val;
        }
        const float y = silu_f32(acc);
        if (c < q_dim) {
            q_tmp[c] = y;
        } else if (c < q_dim + k_dim) {
            k_tmp[c - q_dim] = y;
        } else {
            v_conv_row[c - q_dim - k_dim] = y;
        }
    }
    (void)v_dim;

    // L2 norm q * dk^-0.5, L2 norm k, decay, beta
    const float q_post = 1.0f / std::sqrt(static_cast<float>(Dk));
    for (uint32_t h = 0u; h < H; ++h) {
        const float* qh_in  = q_tmp.data() + h * Dk;
        float*       qh_out = q_norm_row + h * Dk;
        float sum_sq = 0.0f;
        for (uint32_t i = 0u; i < Dk; ++i) sum_sq += qh_in[i] * qh_in[i];
        const float inv_q = q_post / std::sqrt(sum_sq + 1e-6f);
        for (uint32_t i = 0u; i < Dk; ++i) qh_out[i] = qh_in[i] * inv_q;

        for (uint32_t p = 0u; p < P; ++p) {
            const float* kh_in  = k_tmp.data() + (static_cast<size_t>(h) * P + p) * Dk;
            float*       kh_out = k_norm_row + (static_cast<size_t>(h) * P + p) * Dk;
            float k_sq = 0.0f;
            for (uint32_t i = 0u; i < Dk; ++i) k_sq += kh_in[i] * kh_in[i];
            const float inv_k = 1.0f / std::sqrt(k_sq + 1e-6f);
            for (uint32_t i = 0u; i < Dk; ++i) kh_out[i] = kh_in[i] * inv_k;

            const float b_raw = proj_row[conv_ch + gate_dim + H + h * P + p];
            beta_row[h * P + p] = sigmoid_f32(b_raw);
        }

        const float a_raw   = proj_row[conv_ch + gate_dim + h];
        const float A_log   = (h < params.A_log.size()) ? params.A_log[h] : 0.0f;
        const float dt_bias = (h < params.dt_bias.size()) ? params.dt_bias[h] : 0.0f;
        decay_row[h] = std::exp(-std::exp(A_log) * softplus_f32(a_raw + dt_bias));
    }
    (void)Dv;
}

} // namespace

// -----------------------------------------------------------------------------
// Exported GDP Kernel Entry Points
