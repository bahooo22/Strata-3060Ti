// bf16: native_bf16 - the SM80+ BF16 tensor-core zone: the STRATA_BF16_TC_SM80 guard macro, f32_to_bf16_rn_tc, bf16_gemm_tc_kernel, bf16_zero_rows_kernel, bf16_gemm_tc_ksplit_kernel, the CUDART>=12000 DSM split-K block and bf16_tc_enabled.

#pragma once

#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define STRATA_BF16_TC_SM80 1
#else
#define STRATA_BF16_TC_SM80 0
#endif

__device__ __forceinline__ uint16_t f32_to_bf16_rn_tc(float v) {
#if STRATA_BF16_TC_SM80
    uint16_t out;
    asm("cvt.rn.bf16.f32 %0, %1;" : "=h"(out) : "f"(v));
    return out;
#else
    (void) v;
    return 0;
#endif
}

// SM80+ BF16 Tensor Core GEMM: Y[T, n_out] (stride ldy) = X_f32[T, n_in] (stride ldx) * W_bf16[n_out, n_in]^T
// 4 warps (128 threads), 16 output rows x (NTILES*8) tokens per CTA, K-split across 4 warps (K_CHUNK = 64).
template <int NTILES>
__global__ void __launch_bounds__(128) bf16_gemm_tc_kernel(
    const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w,
    float* __restrict__ y, int64_t ldy, int n_in, int n_out, int T) {
#if STRATA_BF16_TC_SM80
    constexpr int MAX_T = NTILES * 8;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;   // 0..3 -> k_sub = warp * 16 within 64-elem chunk
    const int lane = tid & 31;
    const int g = lane >> 2;     // 0..7
    const int tig = lane & 3;    // 0..3

    const int r_base = (int) blockIdx.x * 16;
    const int r0 = r_base + g;
    const int r1 = r_base + 8 + g;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    __shared__ alignas(16) uint16_t s_x[MAX_T][64];
    __shared__ float s_red[4][16][MAX_T];

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const uint16_t* wr0 = w + (size_t) (v0 ? r0 : 0) * (size_t) n_in;
    const uint16_t* wr1 = w + (size_t) (v1 ? r1 : 0) * (size_t) n_in;

    for (int k0 = 0; k0 < n_in; k0 += 64) {
        // Cooperatively load X[0..T-1][k0..k0+63] -> BF16 in s_x
        const int total_pairs = MAX_T * 32;
        for (int idx = tid; idx < total_pairs; idx += 128) {
            const int t_loc = idx >> 5;
            const int k_pair = (idx & 31) * 2;
            if (t_loc < T && k0 + k_pair < n_in) {
                const float2 xv = *reinterpret_cast<const float2*>(x + (size_t) t_loc * (size_t) ldx + k0 + k_pair);
                s_x[t_loc][k_pair] = f32_to_bf16_rn_tc(xv.x);
                s_x[t_loc][k_pair + 1] = f32_to_bf16_rn_tc(xv.y);
            } else {
                s_x[t_loc][k_pair] = 0;
                s_x[t_loc][k_pair + 1] = 0;
            }
        }
        __syncthreads();

        const int ks = k0 + warp * 16;
        if (ks < n_in) {
            // Load A fragment (16x16 BF16 weights): a0=(r0, ks+2*tig), a1=(r1, ks+2*tig), a2=(r0, ks+8+2*tig), a3=(r1, ks+8+2*tig)
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            if (v0) {
                a0 = *reinterpret_cast<const uint32_t*>(wr0 + ks + tig * 2);
                a2 = *reinterpret_cast<const uint32_t*>(wr0 + ks + 8 + tig * 2);
            }
            if (v1) {
                a1 = *reinterpret_cast<const uint32_t*>(wr1 + ks + tig * 2);
                a3 = *reinterpret_cast<const uint32_t*>(wr1 + ks + 8 + tig * 2);
            }
            const int xoff = warp * 16 + tig * 2;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tn = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_x[tn][xoff]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_x[tn][xoff + 8]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        __syncthreads();
    }

    // Store each warp's partial into s_red[warp][row][tok]
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        s_red[warp][g][t0] = acc[nt][0];
        s_red[warp][g][t0 + 1] = acc[nt][1];
        s_red[warp][8 + g][t0] = acc[nt][2];
        s_red[warp][8 + g][t0 + 1] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < 16 * MAX_T; idx += 128) {
        const int r_loc = idx / MAX_T;
        const int t_loc = idx - r_loc * MAX_T;
        const int r_glob = r_base + r_loc;
        if (r_glob < n_out && t_loc < T) {
            const float sum = s_red[0][r_loc][t_loc] + s_red[1][r_loc][t_loc] +
                              s_red[2][r_loc][t_loc] + s_red[3][r_loc][t_loc];
            y[(size_t) t_loc * (size_t) ldy + (size_t) r_glob] = sum;
        }
    }
#else
    (void) x; (void) ldx; (void) w; (void) y; (void) ldy; (void) n_in; (void) n_out; (void) T;
#endif
}

__global__ void bf16_zero_rows_kernel(float* __restrict__ y, int64_t ldy, int n_out, int n_tok) {
    const int idx = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= n_tok * n_out) return;
    const int t = idx / n_out;
    const int c = idx - t * n_out;
    y[(size_t) t * (size_t) ldy + (size_t) c] = 0.0f;
}

template <int NTILES, int KS>
__global__ void __launch_bounds__(128) bf16_gemm_tc_ksplit_kernel(
    const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w,
    float* __restrict__ y, int64_t ldy, int n_in, int n_out, int T) {
#if STRATA_BF16_TC_SM80
    constexpr int MAX_T = NTILES * 8;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int r_base = (int) blockIdx.x * 16;
    const int ks = (int) blockIdx.y;
    const int t_base = (int) blockIdx.z * 32;
    const int t_rem = min(32, T - t_base);
    if (t_rem <= 0) return;

    const int chunks = n_in / 64;
    const int c_per = (chunks + KS - 1) / KS;
    const int k_start = ks * c_per * 64;
    const int k_end = min(n_in, (ks + 1) * c_per * 64);
    if (k_start >= k_end) return;

    const int r0 = r_base + g;
    const int r1 = r_base + 8 + g;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    __shared__ alignas(16) uint16_t s_x[MAX_T][64];
    __shared__ float s_red[4][16][MAX_T];

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const uint16_t* wr0 = w + (size_t) (v0 ? r0 : 0) * (size_t) n_in;
    const uint16_t* wr1 = w + (size_t) (v1 ? r1 : 0) * (size_t) n_in;

    for (int k0 = k_start; k0 < k_end; k0 += 64) {
        const int total_pairs = MAX_T * 32;
        for (int idx = tid; idx < total_pairs; idx += 128) {
            const int t_loc = idx >> 5;
            const int k_pair = (idx & 31) * 2;
            if (t_loc < t_rem && k0 + k_pair < n_in) {
                const float2 xv = *reinterpret_cast<const float2*>(x + (size_t) (t_base + t_loc) * (size_t) ldx + k0 + k_pair);
                s_x[t_loc][k_pair] = f32_to_bf16_rn_tc(xv.x);
                s_x[t_loc][k_pair + 1] = f32_to_bf16_rn_tc(xv.y);
            } else {
                s_x[t_loc][k_pair] = 0;
                s_x[t_loc][k_pair + 1] = 0;
            }
        }
        __syncthreads();

        const int ks_off = k0 + warp * 16;
        if (ks_off < k_end) {
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            if (v0) {
                a0 = *reinterpret_cast<const uint32_t*>(wr0 + ks_off + tig * 2);
                a2 = *reinterpret_cast<const uint32_t*>(wr0 + ks_off + 8 + tig * 2);
            }
            if (v1) {
                a1 = *reinterpret_cast<const uint32_t*>(wr1 + ks_off + tig * 2);
                a3 = *reinterpret_cast<const uint32_t*>(wr1 + ks_off + 8 + tig * 2);
            }
            const int xoff = warp * 16 + tig * 2;
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tn = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_x[tn][xoff]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_x[tn][xoff + 8]);
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                    : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        s_red[warp][g][t0] = acc[nt][0];
        s_red[warp][g][t0 + 1] = acc[nt][1];
        s_red[warp][8 + g][t0] = acc[nt][2];
        s_red[warp][8 + g][t0 + 1] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < 16 * MAX_T; idx += 128) {
        const int r_loc = idx / MAX_T;
        const int t_loc = idx - r_loc * MAX_T;
        const int r_glob = r_base + r_loc;
        if (r_glob < n_out && t_loc < t_rem) {
            const float sum = s_red[0][r_loc][t_loc] + s_red[1][r_loc][t_loc] +
                              s_red[2][r_loc][t_loc] + s_red[3][r_loc][t_loc];
            atomicAdd(&y[(size_t) (t_base + t_loc) * (size_t) ldy + (size_t) r_glob], sum);
        }
    }
#else
    (void) x; (void) ldx; (void) w; (void) y; (void) ldy; (void) n_in; (void) n_out; (void) T;
#endif
}

#if !defined(__HIPCC__) && defined(CUDART_VERSION) && (CUDART_VERSION >= 12000) && (STRATA_VERIFY_MAX_T >= 16)
// Blackwell sm_120 (sm_90+) K8-A DSM-Cluster Split-K BF16 Tensor Core GEMM (n_tok = 9..64, n_out <= 512):
// Splits n_in/64 K-chunks evenly across KS in {4, 8} cluster ranks (grid = (n_tiles * KS, ceil(T/32), 1),
// clusterDim = (KS, 1, 1)). Reduces 16*MAX_T partial outputs across peers in fixed deterministic order
// via mapa.shared::cluster + ld.shared::cluster with double cluster barrier (0 B static BSS, 0 reduce launch,
// 0 CUDA-Graph multi-stream collision, 12 KiB SMEM via s_x/s_part union).
template <int NTILES, int KS>
__global__ void __launch_bounds__(128) bf16_gemm_tc_dsm_ks_kernel(
    const float* __restrict__ x, int64_t ldx, const uint16_t* __restrict__ w,
    float* __restrict__ y, int64_t ldy, int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    static_assert(KS == 4 || KS == 8, "KS must be 4 or 8");
    constexpr int MAX_T = NTILES * 8;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;

    const int tile = (int) blockIdx.x / KS;
    const int ks_rank = (int) blockIdx.x - tile * KS;
    const int r_base = tile * 16;
    const int t_base = (int) blockIdx.y * 32;
    const int t_rem = min(32, T - t_base);
    if (t_rem <= 0) return;   // cluster-uniform: all KS ranks share blockIdx.y

    const int chunks = n_in >> 6;   // n_in / 64; caller enforces (chunks % KS) == 0 && chunks >= KS
    const int chunks_per_rank = chunks / KS;
    const int k_start = ks_rank * chunks_per_rank * 64;
    const int k_end = k_start + chunks_per_rank * 64;

    const int r0 = r_base + g;
    const int r1 = r_base + 8 + g;
    const bool v0 = r0 < n_out;
    const bool v1 = r1 < n_out;

    __shared__ union {
        alignas(16) uint16_t s_x[MAX_T][64];
        alignas(16) float s_part[16 * MAX_T];
    } u;
    __shared__ float s_red[4][16][MAX_T];

    float acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0.0f; acc[nt][1] = 0.0f; acc[nt][2] = 0.0f; acc[nt][3] = 0.0f;
    }

    const uint16_t* wr0 = w + (size_t) (v0 ? r0 : 0) * (size_t) n_in;
    const uint16_t* wr1 = w + (size_t) (v1 ? r1 : 0) * (size_t) n_in;
    const float* x_tile = x + (size_t) t_base * (size_t) ldx;

    for (int k0 = k_start; k0 < k_end; k0 += 64) {
        const int total_pairs = MAX_T * 32;
        for (int idx = tid; idx < total_pairs; idx += 128) {
            const int t_loc = idx >> 5;
            const int k_pair = (idx & 31) * 2;
            if (t_loc < t_rem) {
                const float2 xv = *reinterpret_cast<const float2*>(x_tile + (size_t) t_loc * (size_t) ldx + k0 + k_pair);
                u.s_x[t_loc][k_pair] = f32_to_bf16_rn_tc(xv.x);
                u.s_x[t_loc][k_pair + 1] = f32_to_bf16_rn_tc(xv.y);
            } else {
                u.s_x[t_loc][k_pair] = 0;
                u.s_x[t_loc][k_pair + 1] = 0;
            }
        }
        __syncthreads();

        const int ks = k0 + warp * 16;
        uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
        if (v0) {
            a0 = *reinterpret_cast<const uint32_t*>(wr0 + ks + tig * 2);
            a2 = *reinterpret_cast<const uint32_t*>(wr0 + ks + 8 + tig * 2);
        }
        if (v1) {
            a1 = *reinterpret_cast<const uint32_t*>(wr1 + ks + tig * 2);
            a3 = *reinterpret_cast<const uint32_t*>(wr1 + ks + 8 + tig * 2);
        }
        const int xoff = warp * 16 + tig * 2;
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tn = nt * 8 + g;
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&u.s_x[tn][xoff]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&u.s_x[tn][xoff + 8]);
            asm volatile(
                "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
        }
        __syncthreads();
    }

#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        s_red[warp][g][t0] = acc[nt][0];
        s_red[warp][g][t0 + 1] = acc[nt][1];
        s_red[warp][8 + g][t0] = acc[nt][2];
        s_red[warp][8 + g][t0 + 1] = acc[nt][3];
    }
    __syncthreads();

    for (int idx = tid; idx < 16 * MAX_T; idx += 128) {
        const int t_loc = idx >> 4;
        const int r_loc = idx & 15;
        u.s_part[idx] = (s_red[0][r_loc][t_loc] + s_red[1][r_loc][t_loc]) +
                        (s_red[2][r_loc][t_loc] + s_red[3][r_loc][t_loc]);
    }
    __syncthreads();

    asm volatile("barrier.cluster.arrive.release.aligned;\n" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");

    if (ks_rank == 0) {
        for (int idx = tid; idx < 16 * MAX_T; idx += 128) {
            const int t_loc = idx >> 4;
            const int r_loc = idx & 15;
            const int r_glob = r_base + r_loc;
            if (r_glob < n_out && t_loc < t_rem) {
                float p[KS];
                p[0] = u.s_part[idx];
                const uint32_t local_smem = (uint32_t) __cvta_generic_to_shared(&u.s_part[idx]);
#pragma unroll
                for (int peer = 1; peer < KS; ++peer) {
                    uint32_t rem_smem;
                    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;\n" : "=r"(rem_smem) : "r"(local_smem), "r"(peer));
                    asm volatile("ld.shared::cluster.f32 %0, [%1];\n" : "=f"(p[peer]) : "r"(rem_smem));
                }
                float total;
                if constexpr (KS == 8) {
                    total = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
                } else {
                    total = (p[0] + p[1]) + (p[2] + p[3]);
                }
                y[(size_t) (t_base + t_loc) * (size_t) ldy + (size_t) r_glob] = total;
            }
        }
    }

    asm volatile("barrier.cluster.arrive.relaxed.aligned;\n" ::: "memory");
    asm volatile("barrier.cluster.wait.acquire.aligned;\n" ::: "memory");
#else
    (void) x; (void) ldx; (void) w; (void) y; (void) ldy; (void) n_in; (void) n_out; (void) T;
    __trap();
#endif
}

static int bf16_tc_dsm_ks_mode() {
    if (const char* v = std::getenv("STRATA_BF16_TC_KS"); v != nullptr && v[0] != '\0') {
        const int n = std::atoi(v);
        if (n <= 0) return 0;
        if (n == 4) return 4;
        return 8;
    }
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return 0; }
    static std::atomic<int> is_5090[64];
    int s = is_5090[dev].load(std::memory_order_acquire);
    if (s == 0) {
        int maj = 0, mnr = 0;
        const bool ok = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
                        strata::sm120_default(maj, mnr) && !strata::qwen_defaults_026() && strata::nv8211_device(dev);   // desktop sm_120, a #8211 part: opt-in (strata/core/nv8211.hpp); Spark sm_121 excluded
        if (!ok) (void) cudaGetLastError();
        s = ok ? 1 : -1;
        is_5090[dev].store(s, std::memory_order_release);
    }
    return s > 0 ? 8 : 0;
}

template <int NTILES, int KS>
static bool bf16_tc_dsm_ks_launch(const float* x, int64_t ldx, const uint16_t* w,
                                  float* y, int64_t ldy, int n_in, int n_out, int n_tok, cudaStream_t st) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    static std::atomic<int> cap[64];
    int v = cap[dev].load(std::memory_order_acquire);
    if (v == 0) {
        cudaFuncAttributes fa{};
        cudaLaunchConfig_t probe{};
        cudaLaunchAttribute pattr{};
        pattr.id = cudaLaunchAttributeClusterDimension;
        pattr.val.clusterDim = {(unsigned) KS, 1u, 1u};
        probe.gridDim = dim3((unsigned) KS, 1u, 1u);
        probe.blockDim = dim3(128u, 1u, 1u);
        probe.dynamicSmemBytes = 0;
        probe.attrs = &pattr;
        probe.numAttrs = 1;
        int ma = 0, max_c = 0;
        const bool ok = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                        strata::cc_major_of(ma) >= 9 &&
                        cudaFuncGetAttributes(&fa, bf16_gemm_tc_dsm_ks_kernel<NTILES, KS>) == cudaSuccess &&
                        fa.binaryVersion >= 90 && fa.ptxVersion >= 90 &&
                        cudaOccupancyMaxActiveClusters(&max_c, bf16_gemm_tc_dsm_ks_kernel<NTILES, KS>, &probe) == cudaSuccess &&
                        max_c >= 1;
        if (!ok) (void) cudaGetLastError();
        v = ok ? 1 : -1;
        cap[dev].store(v, std::memory_order_release);
    }
    if (v <= 0) return false;

    const unsigned g_tc = (unsigned) ((n_out + 15) / 16);
    const unsigned gz = (unsigned) ((n_tok + 31) / 32);
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = dim3(g_tc * (unsigned) KS, gz, 1u);
    cfg.blockDim = dim3(128u, 1u, 1u);
    cfg.dynamicSmemBytes = 0;
    cfg.stream = st;
    cudaLaunchAttribute attr{};
    attr.id = cudaLaunchAttributeClusterDimension;
    attr.val.clusterDim = {(unsigned) KS, 1u, 1u};
    cfg.attrs = &attr;
    cfg.numAttrs = 1;
    const cudaError_t err = cudaLaunchKernelEx(&cfg, bf16_gemm_tc_dsm_ks_kernel<NTILES, KS>,
                                               x, ldx, w, y, ldy, n_in, n_out, n_tok);
    if (err != cudaSuccess) { (void) cudaGetLastError(); return false; }
    return true;
}

template <int KS>
static bool bf16_tc_dsm_ks_run(const float* x, int64_t ldx, const uint16_t* w,
                               float* y, int64_t ldy, int n_in, int n_out, int n_tok, cudaStream_t st) {
    if ((n_in % (64 * KS)) != 0) return false;
    if (n_tok <= 16) return bf16_tc_dsm_ks_launch<2, KS>(x, ldx, w, y, ldy, n_in, n_out, n_tok, st);
    if (n_tok <= 24) return bf16_tc_dsm_ks_launch<3, KS>(x, ldx, w, y, ldy, n_in, n_out, n_tok, st);
    return bf16_tc_dsm_ks_launch<4, KS>(x, ldx, w, y, ldy, n_in, n_out, n_tok, st);
}

static bool bf16_tc_dsm_ks_dispatch(int ks_req, const float* x, int64_t ldx, const uint16_t* w,
                                    float* y, int64_t ldy, int n_in, int n_out, int n_tok, cudaStream_t st) {
    if (ks_req <= 0 || n_out > 512 || n_in < 1024) return false;
    if (ks_req == 8 && bf16_tc_dsm_ks_run<8>(x, ldx, w, y, ldy, n_in, n_out, n_tok, st)) return true;
    return bf16_tc_dsm_ks_run<4>(x, ldx, w, y, ldy, n_in, n_out, n_tok, st);
}
#endif

static bool bf16_kqp_exact() {
#if defined(__HIPCC__)
    return false;
#else
    return strata::core::kqp_parallel_exact()
#if STRATA_NATIVE_BF16_HAS_KQP_CUDA
           || strata::core::kqp_cuda_active()
#endif
        ;
#endif
}

static bool bf16_tc_enabled() {
#if defined(__HIPCC__)
    return false;
#else
    static const int env = [] {
        const char* v = std::getenv("STRATA_BF16_TC");
        return (v != nullptr && v[0] != '\0') ? std::atoi(v) : -1;
    }();
    if (env == 0) return false;
    if (env < 0 && bf16_kqp_exact()) return false;
    static std::atomic<int> ok[64]{};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    int st = ok[dev].load(std::memory_order_relaxed);
    if (st == 0) {
        int ma = 0;
        cudaFuncAttributes fa{};
        const bool good = cudaDeviceGetAttribute(&ma, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
                          strata::cc_major_of(ma) >= 8 &&
                          cudaFuncGetAttributes(&fa, bf16_gemm_tc_kernel<2>) == cudaSuccess &&
                          fa.binaryVersion >= 80;
        if (!good) (void) cudaGetLastError();
        st = good ? 1 : -1;
        ok[dev].store(st, std::memory_order_relaxed);
    }
    return st > 0;
#endif
}
