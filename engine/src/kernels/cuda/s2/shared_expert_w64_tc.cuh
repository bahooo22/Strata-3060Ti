// s2: part of the shared_expert monolith: the sm_80+ Q8_1 tensor-core shared-expert kernels (gu and down, w64) with the enabled() query (monolith lines 225-694)
// shared_expert_w64_tc.cuh - part of the shared_expert monolith: the sm_80+ Q8_1 tensor-core shared-expert kernels (gu and down, w64) with the enabled() query (monolith lines 225-694)

#pragma once

#if !defined(__HIPCC__) && (STRATA_VERIFY_MAX_T > 8)
namespace sh_w64_tc {

constexpr int kBN = 8;
[[maybe_unused]] constexpr int kQ8B = 34;          // sizeof(block_q8_0) = 2B half scale + 32B int8 qs
[[maybe_unused]] constexpr int kRowChunkB = 272;   // 8 Q8_0 blocks (256 K-elems) = 272 B = 17 x 16 B (16B aligned, 4-bank stagger!)
[[maybe_unused]] constexpr int kXRowStride = 272;  // 256 B + 16 B pad -> 4-bank stagger across tokens g=0..7 (0-way bank conflicts!)

struct alignas(4) ShQ81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(ShQ81Block) == 36, "ShQ81Block must match ggml block_q8_1");

__device__ __forceinline__ float sh_q8_half(uint32_t bits) {
    return __half2float(__ushort_as_half((uint16_t) bits));
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void sh_mma_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// Per-warp Swap-AB INT8 TC accumulate for 1 K-chunk (256 elems = 8 Q8_0 blocks) across 16 rows x <=8 tokens.
// Both w0/w1 (stride 272 B) and s_xq (stride 272 B) stagger by 4 banks across g=0..7 -> 0-way SMEM bank conflicts.
__device__ __forceinline__ void sh_mma_q8_256(
    const uint8_t* w0, const uint8_t* w1,
    const int8_t* s_xq, const float* s_dx,
    int g, int tig, float (&acc)[4]) {
    const int t0 = 2 * tig, t1 = t0 + 1;
    const int8_t* const x_tok = s_xq + g * kXRowStride + tig * 4;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        // b_even = 2*j: (b_even * 34) % 4 == 0
        {
            const int b = 2 * j;
            const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w0 + b * kQ8B);
            const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w1 + b * kQ8B);
            const float dw0 = sh_q8_half(p0[0] & 0xffffu);
            const float dw1 = sh_q8_half(p1[0] & 0xffffu);
            const uint32_t a0 = __funnelshift_r(p0[tig], p0[tig + 1], 16);
            const uint32_t a2 = __funnelshift_r(p0[4 + tig], p0[5 + tig], 16);
            const uint32_t a1 = __funnelshift_r(p1[tig], p1[tig + 1], 16);
            const uint32_t a3 = __funnelshift_r(p1[4 + tig], p1[5 + tig], 16);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(x_tok + b * 32);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(x_tok + b * 32 + 16);
            int32_t d[4] = {0, 0, 0, 0};
            sh_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
            const float dx0 = s_dx[t0 * 8 + b];
            const float dx1 = s_dx[t1 * 8 + b];
            acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
            acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
            acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
            acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
        }
        // b_odd = 2*j + 1: (b_odd * 34 - 2) % 4 == 0 -> qs are 32-bit aligned (zero funnelshift!)
        {
            const int b = 2 * j + 1;
            const uint32_t* p0 = reinterpret_cast<const uint32_t*>(w0 + b * kQ8B - 2);
            const uint32_t* p1 = reinterpret_cast<const uint32_t*>(w1 + b * kQ8B - 2);
            const float dw0 = sh_q8_half(p0[0] >> 16);
            const float dw1 = sh_q8_half(p1[0] >> 16);
            const uint32_t a0 = p0[1 + tig];
            const uint32_t a2 = p0[5 + tig];
            const uint32_t a1 = p1[1 + tig];
            const uint32_t a3 = p1[5 + tig];
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(x_tok + b * 32);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(x_tok + b * 32 + 16);
            int32_t d[4] = {0, 0, 0, 0};
            sh_mma_m16n8k32(d, a0, a1, a2, a3, b0, b1);
            const float dx0 = s_dx[t0 * 8 + b];
            const float dx1 = s_dx[t1 * 8 + b];
            acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]);
            acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
            acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]);
            acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
        }
    }
}
#endif

// Stage 1: Fused Q8_0 Gate+Up + SwiGLU + Q8_1 quantize (+ optional fused BF16 scalar gate dot in blockIdx.x == n_ff/32).
// Eliminates separate gate, up, swiglu_quant, and 1..4 sequential 1-CTA bf16_gemv_fp32_mmvf_multi launches,
// eliminates sh_gate/sh_up DRAM traffic, and scales 8 CTAs -> 136 CTAs at T=64 (17x SM fill on RTX 5090!).
__global__ void __launch_bounds__(128, 4) sh_gu_swiglu_q8_tc_w64_kernel(
    const uint8_t* w_gate_,
    const uint8_t* w_up_,
    const ShQ81Block* x_,
    ShQ81Block* hq_,
    const float* x_f32_,
    const uint16_t* gate_inp_bf16_,
    float* g_out_,
    int n_embd,
    int n_ff,
    int n_tok) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    pdl_wait();
    const uint8_t* STRATA_PDL_RESTRICT w_gate = w_gate_;
    const uint8_t* STRATA_PDL_RESTRICT w_up = w_up_;
    const ShQ81Block* STRATA_PDL_RESTRICT X = x_;
    ShQ81Block* STRATA_PDL_RESTRICT hq = hq_;
    const float* STRATA_PDL_RESTRICT x_f32 = x_f32_;
    const uint16_t* STRATA_PDL_RESTRICT gate_inp_bf16 = gate_inp_bf16_;
    float* STRATA_PDL_RESTRICT g_out = g_out_;

    __shared__ union {
        alignas(16) uint8_t sw[64 * kRowChunkB];      // 17,408 B
        struct {
            float gate[kBN][32];                      //  1,024 B
            float up[kBN][32];                        //  1,024 B
        } epi;
    } u;
    __shared__ alignas(16) int8_t s_xq[kBN * kXRowStride]; // 2,176 B
    __shared__ alignas(16) float s_dx[kBN * 8];            //   256 B

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;   // 0..1 gate [0..31], 2..3 up [0..31]
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int m_tile = (int) blockIdx.x;              // 0..n_ff/32-1 (GU), or n_ff/32 (optional scalar gate)
    const int m_tiles = n_ff >> 5;
    const int t_base = (int) blockIdx.y * kBN;        // 0, 8, 16, ...
    const int r_cnt = min(kBN, n_tok - t_base);
    if (r_cnt <= 0) {
        pdl_trigger();
        return;
    }

    // CTA-uniform branch: optional fused BF16 scalar gate (x @ gate_inp_bf16) for <=8 tokens in this T-tile.
    if (m_tile == m_tiles) {
        const int tk0 = warp;
        const int tk1 = warp + 4;
        float sum0 = 0.0f, sum1 = 0.0f;
        const int n_vec4 = n_embd >> 2;
        const uint2* const w4 = reinterpret_cast<const uint2*>(gate_inp_bf16);
        const float4* const x0 =
            (tk0 < r_cnt) ? reinterpret_cast<const float4*>(x_f32 + (size_t) (t_base + tk0) * (size_t) n_embd) : nullptr;
        const float4* const x1 =
            (tk1 < r_cnt) ? reinterpret_cast<const float4*>(x_f32 + (size_t) (t_base + tk1) * (size_t) n_embd) : nullptr;
        for (int k4 = lane; k4 < n_vec4; k4 += 32) {
            const uint2 wb = w4[k4];
            const float w0 = f32_from_bf16((uint16_t) (wb.x & 0xffffu));
            const float w1 = f32_from_bf16((uint16_t) (wb.x >> 16));
            const float w2 = f32_from_bf16((uint16_t) (wb.y & 0xffffu));
            const float w3 = f32_from_bf16((uint16_t) (wb.y >> 16));
            if (x0 != nullptr) {
                const float4 vx = x0[k4];
                sum0 = fmaf(vx.x, w0, sum0);
                sum0 = fmaf(vx.y, w1, sum0);
                sum0 = fmaf(vx.z, w2, sum0);
                sum0 = fmaf(vx.w, w3, sum0);
            }
            if (x1 != nullptr) {
                const float4 vx = x1[k4];
                sum1 = fmaf(vx.x, w0, sum1);
                sum1 = fmaf(vx.y, w1, sum1);
                sum1 = fmaf(vx.z, w2, sum1);
                sum1 = fmaf(vx.w, w3, sum1);
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sum0 += __shfl_xor_sync(0xffffffffu, sum0, o);
            sum1 += __shfl_xor_sync(0xffffffffu, sum1, o);
        }
        pdl_trigger();
        if (lane == 0) {
            if (tk0 < r_cnt) g_out[t_base + tk0] = sum0;
            if (tk1 < r_cnt) g_out[t_base + tk1] = sum1;
        }
        return;
    }

    const int n_chunks = n_embd >> 8;                 // n_embd / 256
    const int nb_x = n_embd >> 5;                     // n_embd / 32
    const size_t row_bytes = (size_t) nb_x * (size_t) kQ8B;
    const int m0 = m_tile * 32;
    const uint8_t* const wg_base = w_gate + (size_t) m0 * row_bytes;
    const uint8_t* const wu_base = w_up + (size_t) m0 * row_bytes;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int kc = 0; kc < n_chunks; ++kc) {
        // Load <=8 tokens x 8 Q8_1 blocks (64 blocks total; qs is 4-byte aligned in 36B struct)
        if (tid < 64) {
            const int tk = tid >> 3;
            const int b8 = tid & 7;
            uint32_t* dq = reinterpret_cast<uint32_t*>(s_xq + tk * kXRowStride + b8 * 32);
            if (tk < r_cnt) {
                const ShQ81Block* xb = X + (size_t) (t_base + tk) * (size_t) nb_x + kc * 8 + b8;
                s_dx[tid] = __low2float(xb->ds);
                const uint32_t* sq = reinterpret_cast<const uint32_t*>(xb->qs);
#pragma unroll
                for (int q = 0; q < 8; ++q) dq[q] = sq[q];
            } else {
                s_dx[tid] = 0.0f;
                uint4* dq4 = reinterpret_cast<uint4*>(dq);
                dq4[0] = make_uint4(0u, 0u, 0u, 0u);
                dq4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        // Coalesced 16-byte load of 32 gate rows (warps 0..1) + 32 up rows (warps 2..3), 17 uint4/row
        if (lane < 17) {
            const uint8_t* const base = (warp < 2) ? wg_base : wu_base;
            const int r0 = (warp & 1) * 16;
            const size_t k_off = (size_t) kc * (size_t) kRowChunkB + (size_t) lane * 16u;
#pragma unroll 4
            for (int i = 0; i < 16; ++i) {
                const int sr = warp * 16 + i;
                *reinterpret_cast<uint4*>(u.sw + (size_t) sr * kRowChunkB + (size_t) lane * 16u) =
                    *reinterpret_cast<const uint4*>(base + (size_t) (r0 + i) * row_bytes + k_off);
            }
        }
        __syncthreads();

        const int wr0 = warp * 16 + g;
        const int wr1 = wr0 + 8;
        sh_mma_q8_256(u.sw + (size_t) wr0 * kRowChunkB, u.sw + (size_t) wr1 * kRowChunkB,
                      s_xq, s_dx, g, tig, acc);
        __syncthreads();
    }

    pdl_trigger();

    // Union-SMEM epilogue -> exact native_swiglu_quantize_q8_1 formula + #606 finite guard
    const bool is_up = (warp >= 2);
    const int lr0 = (warp & 1) * 16 + g;
    const int lr1 = lr0 + 8;
    const int t0 = 2 * tig, t1 = t0 + 1;
    float (*dst_mat)[32] = is_up ? u.epi.up : u.epi.gate;
    if (t0 < r_cnt) { dst_mat[t0][lr0] = acc[0]; dst_mat[t0][lr1] = acc[2]; }
    if (t1 < r_cnt) { dst_mat[t1][lr0] = acc[1]; dst_mat[t1][lr1] = acc[3]; }
    __syncthreads();

    for (int t = warp; t < r_cnt; t += 4) {
        const float gi = u.epi.gate[t][lane];
        const float xi = __fmul_rn(__fdividef(gi, __fadd_rn(1.0f, __expf(-gi))), u.epi.up[t][lane]);
        float amax = fabsf(xi), sum = xi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            sum += __shfl_xor_sync(0xffffffffu, sum, o);
        }
        const float d = q8_1_finite(__fdividef(amax, 127.0f));
        const int8_t q = q8_1_quant(xi, d, amax);
        ShQ81Block* out_b = hq + (size_t) (t_base + t) * (size_t) m_tiles + m_tile;
        out_b->qs[lane] = q;
        if (lane == 0) out_b->ds = q8_1_ds(d, sum);
    }
#else
    (void) w_gate_; (void) w_up_; (void) x_; (void) hq_;
    (void) x_f32_; (void) gate_inp_bf16_; (void) g_out_;
    (void) n_embd; (void) n_ff; (void) n_tok;
    __trap();
#endif
}

// Stage 2: Lock-free Q8_0 Swap-AB INT8 TC Down projection (64 output rows x <=8 tokens, 128 threads, 19.8 KiB SMEM),
// with optional inline sigmoid(g_in[t]) epilogue scaling (eliminates launch_sigmoid_scale_rows + out DRAM RMW!).
__global__ void __launch_bounds__(128, 4) sh_down_q8_tc_w64_kernel(
    const uint8_t* w_down_,
    const ShQ81Block* hq_,
    const float* g_in_,
    float* out_,
    int n_ff,
    int n_embd,
    int n_tok) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    pdl_wait();
    const uint8_t* STRATA_PDL_RESTRICT w_down = w_down_;
    const ShQ81Block* STRATA_PDL_RESTRICT hq = hq_;
    const float* STRATA_PDL_RESTRICT g_in = g_in_;
    float* STRATA_PDL_RESTRICT out = out_;

    __shared__ union {
        alignas(16) uint8_t sw[64 * kRowChunkB];           // 17,408 B
        alignas(16) float sout[kBN][64];                   //  2,048 B
    } u;
    __shared__ alignas(16) int8_t s_xq[kBN * kXRowStride]; //  2,176 B
    __shared__ alignas(16) float s_dx[kBN * 8];            //    256 B

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;   // 0..3 -> 64 output rows
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int m_tile = (int) blockIdx.x;                   // 0 .. n_embd/64 - 1
    const int t_base = (int) blockIdx.y * kBN;
    const int r_cnt = min(kBN, n_tok - t_base);
    if (r_cnt <= 0) {
        pdl_trigger();
        return;
    }

    const int n_chunks = n_ff >> 8;                        // n_ff / 256
    const int nb_h = n_ff >> 5;                            // n_ff / 32
    const size_t row_bytes = (size_t) nb_h * (size_t) kQ8B;
    const int m0 = m_tile * 64;
    const uint8_t* const wd_base = w_down + (size_t) m0 * row_bytes;

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int kc = 0; kc < n_chunks; ++kc) {
        if (tid < 64) {
            const int tk = tid >> 3;
            const int b8 = tid & 7;
            uint32_t* dq = reinterpret_cast<uint32_t*>(s_xq + tk * kXRowStride + b8 * 32);
            if (tk < r_cnt) {
                const ShQ81Block* hb = hq + (size_t) (t_base + tk) * (size_t) nb_h + kc * 8 + b8;
                s_dx[tid] = __low2float(hb->ds);
                const uint32_t* sq = reinterpret_cast<const uint32_t*>(hb->qs);
#pragma unroll
                for (int q = 0; q < 8; ++q) dq[q] = sq[q];
            } else {
                s_dx[tid] = 0.0f;
                uint4* dq4 = reinterpret_cast<uint4*>(dq);
                dq4[0] = make_uint4(0u, 0u, 0u, 0u);
                dq4[1] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        if (lane < 17) {
            const int r0 = warp * 16;
            const size_t k_off = (size_t) kc * (size_t) kRowChunkB + (size_t) lane * 16u;
#pragma unroll 4
            for (int i = 0; i < 16; ++i) {
                const int sr = r0 + i;
                *reinterpret_cast<uint4*>(u.sw + (size_t) sr * kRowChunkB + (size_t) lane * 16u) =
                    *reinterpret_cast<const uint4*>(wd_base + (size_t) sr * row_bytes + k_off);
            }
        }
        __syncthreads();

        const int wr0 = warp * 16 + g;
        const int wr1 = wr0 + 8;
        sh_mma_q8_256(u.sw + (size_t) wr0 * kRowChunkB, u.sw + (size_t) wr1 * kRowChunkB,
                      s_xq, s_dx, g, tig, acc);
        __syncthreads();
    }

    pdl_trigger();

    const int lr0 = warp * 16 + g;
    const int lr1 = lr0 + 8;
    const int t0 = 2 * tig, t1 = t0 + 1;
    if (t0 < r_cnt) { u.sout[t0][lr0] = acc[0]; u.sout[t0][lr1] = acc[2]; }
    if (t1 < r_cnt) { u.sout[t1][lr0] = acc[1]; u.sout[t1][lr1] = acc[3]; }
    __syncthreads();

    // Coalesced float4 stores (+ inline sigmoid(g_in[t]) scaling when scalar gate was fused in Stage 1).
    const int r = tid >> 4;
    const int c = (tid & 15) << 2;
    if (r < r_cnt) {
        float4 v = *reinterpret_cast<const float4*>(&u.sout[r][c]);
        if (g_in != nullptr) {
            const float gt = __fdividef(1.0f, 1.0f + __expf(-g_in[t_base + r]));
            v.x *= gt;
            v.y *= gt;
            v.z *= gt;
            v.w *= gt;
        }
        *reinterpret_cast<float4*>(out + (size_t) (t_base + r) * (size_t) n_embd + m0 + c) = v;
    }
#else
    (void) w_down_; (void) hq_; (void) g_in_; (void) out_; (void) n_ff; (void) n_embd; (void) n_tok;
    __trap();
#endif
}

static int mode() {
    const char* e = std::getenv("STRATA_SH_W64_TC");
    int want = -1;
    if (e != nullptr && e[0] != '\0') {
        want = std::atoi(e);
        if (want <= 0) return 0;
    } else if (strata::core::kqp_cuda_active() || strata::core::kqp_parallel_exact()) {
        // In 0-ULP exact / KQP_CUDA mode, skip non-0-ULP sh_w64_tc so wide windows stay bit-exact with T<=8.
        return 0;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return 0; }
    static std::atomic<int> cap[64]{};   // 0=unknown, -1=unsupported, 1=sm80+ opt-in, 2=desktop sm_120 default ON
    int c = cap[dev].load(std::memory_order_acquire);
    if (c == 0) {
        int maj = 0, mnr = 0;
        cudaFuncAttributes fa{};
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                        strata::cc_major_of(maj) >= 8 &&
                        cudaFuncGetAttributes(&fa, sh_gu_swiglu_q8_tc_w64_kernel) == cudaSuccess &&
                        fa.binaryVersion >= 80 && fa.ptxVersion >= 80;
        if (!ok) {
            (void) cudaGetLastError();
            c = -1;
        } else {
            c = (strata::sm120_default(maj, mnr) && !strata::qwen_defaults_026() && strata::nv8211_device(dev)) ? 2 : 1;   // desktop sm_120, a #8211 part: opt-in (strata/core/nv8211.hpp); sm_121 Spark opt-in only
        }
        cap[dev].store(c, std::memory_order_release);
    }
    if (c <= 0) return 0;
    if (want > 0) return want;
    if (!strata::program::batch_window_planner::allow_tier2_w64_tc(
            want, strata::program::batch_window_planner::planner_mode())) return 0;
    return c == 2 ? 1 : 0;
}

static bool enabled() { return mode() > 0; }

static bool launch(int n_tok, const float* x_f32, const NativeSharedWeights& nw, const void* x_q8_1,
                   const uint16_t* gate_inp_bf16, float* gate_scratch, float* g_out, float* out,
                   int64_t n_embd, int64_t n_ff, bool want_fuse_gate, bool& fused_gate_done, cudaStream_t cs) {
    fused_gate_done = false;
    const int m = mode();
    if (m <= 0) return false;
    const int min_tok = (m >= 2) ? 9 : 24;   // Default mode 1: T>=24 (wins T=32/64, 0 overhead on T=12/16); mode 2: T>=9
    if (n_tok < min_tok || nw.gate_type != 8 || nw.up_type != 8 || nw.down_type != 8) return false;
    if ((n_embd % 256) != 0 || (n_ff % 256) != 0 || n_embd <= 0 || n_ff <= 0) return false;
    if ((reinterpret_cast<uintptr_t>(nw.gate_data) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(nw.up_data) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(nw.down_data) & 15u) != 0 ||
        (reinterpret_cast<uintptr_t>(out) & 15u) != 0) return false;
    // Prevent in-place multi-CTA read/write byte-range aliasing when caller passed x_q8_1_ready == nullptr
    // (x_q8_1 == nw.q8_1) or mtp.cpp passes x_q8_1_ready == nw.q8_1: redirect hq into unused `gate` buffer
    // (4*n_ff >= 1.125*n_ff B/tok) and verify zero byte-range overlap + 4B alignment on both x_q8_1 and hq_dst.
    const auto ranges_overlap = [](const void* a, size_t na, const void* b, size_t nb) -> bool {
        const uintptr_t ua = reinterpret_cast<uintptr_t>(a);
        const uintptr_t ub = reinterpret_cast<uintptr_t>(b);
        return (ua < ub + nb) && (ub < ua + na);
    };
    const size_t x_bytes = (size_t) n_tok * (size_t) (n_embd >> 5) * sizeof(ShQ81Block);
    const size_t h_bytes = (size_t) n_tok * (size_t) (n_ff >> 5) * sizeof(ShQ81Block);
    const size_t o_bytes = (size_t) n_tok * (size_t) n_embd * sizeof(float);
    if (x_q8_1 == nullptr || (reinterpret_cast<uintptr_t>(x_q8_1) & 3u) != 0) return false;
    void* hq_dst = (nw.q8_1 != nullptr && !ranges_overlap(x_q8_1, x_bytes, nw.q8_1, h_bytes))
                       ? nw.q8_1
                       : static_cast<void*>(gate_scratch);
    if (hq_dst == nullptr || (reinterpret_cast<uintptr_t>(hq_dst) & 3u) != 0 ||
        ranges_overlap(x_q8_1, x_bytes, hq_dst, h_bytes) ||
        ranges_overlap(out, o_bytes, hq_dst, h_bytes)) return false;

    const bool do_gate = want_fuse_gate && x_f32 != nullptr && gate_inp_bf16 != nullptr && g_out != nullptr &&
                         ((reinterpret_cast<uintptr_t>(x_f32) & 15u) == 0) &&
                         ((reinterpret_cast<uintptr_t>(gate_inp_bf16) & 7u) == 0);
    const unsigned nt_tiles = (unsigned) ((n_tok + kBN - 1) / kBN);
    const dim3 g_gu((unsigned) (n_ff >> 5) + (do_gate ? 1u : 0u), nt_tiles);
    const dim3 g_dn((unsigned) (n_embd >> 6), nt_tiles);
    launch_pdl(sh_gu_swiglu_q8_tc_w64_kernel, g_gu, dim3(128), 0, cs,
               static_cast<const uint8_t*>(nw.gate_data), static_cast<const uint8_t*>(nw.up_data),
               static_cast<const ShQ81Block*>(x_q8_1), static_cast<ShQ81Block*>(hq_dst),
               do_gate ? x_f32 : nullptr, do_gate ? gate_inp_bf16 : nullptr, do_gate ? g_out : nullptr,
               (int) n_embd, (int) n_ff, n_tok);
    launch_pdl(sh_down_q8_tc_w64_kernel, g_dn, dim3(128), 0, cs,
               static_cast<const uint8_t*>(nw.down_data), static_cast<const ShQ81Block*>(hq_dst),
               do_gate ? g_out : nullptr, out, (int) n_ff, (int) n_embd, n_tok);
    fused_gate_done = do_gate;
    return true;
}

}  // namespace sh_w64_tc
#endif

bool shared_expert_w64_tc_enabled() {
#if !defined(__HIPCC__) && (STRATA_VERIFY_MAX_T > 8)
    return sh_w64_tc::enabled();
#else
    return false;
#endif
}

