// dense_tc: dense_i8_tc_w8a8_row.cuh - row-scaled W8A8 dense trunk verify (PF_GEMM_W8A8): cp.async helpers, Q8_0/Q6_K row repack kernels, dense_w8a8_row_tc_kernel and dense_i8_tc_w8a8_prepare

#pragma once

#if !defined(__HIPCC__)
namespace {
// ---- Row-Scaled W8A8 Dense Trunk Verify (mma.sync.m16n8k32, zero inner-loop scale multiplies, cp.async.cg + PDL) ----
__device__ __forceinline__ void w8a8_cp_async16(void* smem_dst, const void* gmem_src) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const uint32_t dst = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" : : "r"(dst), "l"(gmem_src));
#else
    *reinterpret_cast<uint4*>(smem_dst) = *reinterpret_cast<const uint4*>(gmem_src);
#endif
}
__device__ __forceinline__ void w8a8_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}
template <int N_WAIT>
__device__ __forceinline__ void w8a8_cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" : : "n"(N_WAIT) : "memory");
#endif
}

__global__ void repack_q8_0_to_row_w8a8_kernel(const uint8_t* __restrict__ w_q8, int8_t* __restrict__ w_i8,
                                               float* __restrict__ w_sc, int n_in, int n_out) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = (int) blockIdx.x * 8 + warp;
    if (row >= n_out) return;
    const int nb = n_in >> 5;
    const uint8_t* rptr = w_q8 + (size_t) row * (size_t) nb * 34u;
    float amax = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = rptr + (size_t) b * 34u;
        const float d = fabsf(ld_fp16_b2(blk));
        const float v = d * fabsf((float) reinterpret_cast<const int8_t*>(blk + 2)[lane]);
        amax = fmaxf(amax, v);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float sc = isfinite(amax) ? (amax / 127.0f) : 0.0f;
    const float inv = (amax > 0.0f && isfinite(amax)) ? (127.0f / amax) : 0.0f;
    if (lane == 0) w_sc[row] = sc;
    int8_t* dst = w_i8 + (size_t) row * (size_t) n_in;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* blk = rptr + (size_t) b * 34u;
        const float d = ld_fp16_b2(blk);
        const float v = d * (float) reinterpret_cast<const int8_t*>(blk + 2)[lane];
        const int q = (inv > 0.0f) ? max(-127, min(127, __float2int_rn(v * inv))) : 0;
        dst[b * 32 + lane] = (int8_t) q;
    }
}

__global__ void repack_q6_k_to_row_w8a8_kernel(const uint8_t* __restrict__ w_q6k, int8_t* __restrict__ w_i8,
                                               float* __restrict__ w_sc, int n_in, int n_out) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = (int) blockIdx.x * 8 + warp;
    if (row >= n_out) return;
    const int nsb = n_in >> 8;
    const uint8_t* rptr = w_q6k + (size_t) row * (size_t) nsb * 210u;
    float amax = 0.0f;
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = rptr + (size_t) sb * 210u;
        const float d = ld_fp16_b2(blk + 208);
        const int8_t* sc_p = reinterpret_cast<const int8_t*>(blk + 192);
        const uint8_t* ql_p = blk;
        const uint8_t* qh_p = blk + 128;
        for (int n = 0; n < 2; ++n) {
            const uint8_t* ql = ql_p + n * 64;
            const uint8_t* qh = qh_p + n * 32;
            const int8_t* sc = sc_p + n * 8;
            const int is = lane >> 4;
            const int q1 = (int) ((ql[lane] & 0xFu) | (((qh[lane] >> 0) & 3u) << 4)) - 32;
            const int q2 = (int) ((ql[lane + 32] & 0xFu) | (((qh[lane] >> 2) & 3u) << 4)) - 32;
            const int q3 = (int) ((ql[lane] >> 4) | (((qh[lane] >> 4) & 3u) << 4)) - 32;
            const int q4 = (int) ((ql[lane + 32] >> 4) | (((qh[lane] >> 6) & 3u) << 4)) - 32;
            amax = fmaxf(amax, fabsf(d * (float) sc[is + 0] * (float) q1));
            amax = fmaxf(amax, fabsf(d * (float) sc[is + 2] * (float) q2));
            amax = fmaxf(amax, fabsf(d * (float) sc[is + 4] * (float) q3));
            amax = fmaxf(amax, fabsf(d * (float) sc[is + 6] * (float) q4));
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float sc_out = isfinite(amax) ? (amax / 127.0f) : 0.0f;
    const float inv = (amax > 0.0f && isfinite(amax)) ? (127.0f / amax) : 0.0f;
    if (lane == 0) w_sc[row] = sc_out;
    int8_t* dst = w_i8 + (size_t) row * (size_t) n_in;
    for (int sb = 0; sb < nsb; ++sb) {
        const uint8_t* blk = rptr + (size_t) sb * 210u;
        const float d = ld_fp16_b2(blk + 208);
        const int8_t* sc_p = reinterpret_cast<const int8_t*>(blk + 192);
        const uint8_t* ql_p = blk;
        const uint8_t* qh_p = blk + 128;
        for (int n = 0; n < 2; ++n) {
            const uint8_t* ql = ql_p + n * 64;
            const uint8_t* qh = qh_p + n * 32;
            const int8_t* sc = sc_p + n * 8;
            const int is = lane >> 4;
            const int q1 = (int) ((ql[lane] & 0xFu) | (((qh[lane] >> 0) & 3u) << 4)) - 32;
            const int q2 = (int) ((ql[lane + 32] & 0xFu) | (((qh[lane] >> 2) & 3u) << 4)) - 32;
            const int q3 = (int) ((ql[lane] >> 4) | (((qh[lane] >> 4) & 3u) << 4)) - 32;
            const int q4 = (int) ((ql[lane + 32] >> 4) | (((qh[lane] >> 6) & 3u) << 4)) - 32;
            int8_t* o = dst + sb * 256 + n * 128;
            o[lane + 0]  = (int8_t) ((inv > 0.0f) ? max(-127, min(127, __float2int_rn(d * (float) sc[is + 0] * (float) q1 * inv))) : 0);
            o[lane + 32] = (int8_t) ((inv > 0.0f) ? max(-127, min(127, __float2int_rn(d * (float) sc[is + 2] * (float) q2 * inv))) : 0);
            o[lane + 64] = (int8_t) ((inv > 0.0f) ? max(-127, min(127, __float2int_rn(d * (float) sc[is + 4] * (float) q3 * inv))) : 0);
            o[lane + 96] = (int8_t) ((inv > 0.0f) ? max(-127, min(127, __float2int_rn(d * (float) sc[is + 6] * (float) q4 * inv))) : 0);
        }
    }
}

template <int NTILES>
__global__ void __launch_bounds__(128) dense_w8a8_row_tc_kernel(
    const int8_t* __restrict__ w_i8, const float* __restrict__ w_sc,
    const Q81Block* xq_, float* y_, int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BM = 64;
    constexpr int BN = NTILES * 8;
    constexpr int BK = 64;
    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int r_base = (int) blockIdx.x * BM;

    __shared__ alignas(16) int8_t s_w[2][BM][BK];
    __shared__ alignas(16) int8_t s_x[BN][BK];
    __shared__ float s_wsc[BM];
    __shared__ float s_xsc[BN];
    __shared__ float s_xinv[BN];

    if (tid < BM) {
        const int r = r_base + tid;
        s_wsc[tid] = (r < n_out) ? __ldg(w_sc + r) : 0.0f;
    }
    auto stage_w = [&](int st, int k0) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 128;
            const int r_loc = idx >> 2;
            const int c16 = (idx & 3) << 4;
            const int r_glb = r_base + r_loc;
            if (r_glb < n_out) {
                w8a8_cp_async16(&s_w[st][r_loc][c16], w_i8 + (size_t) r_glb * (size_t) n_in + k0 + c16);
            } else {
                *reinterpret_cast<uint4*>(&s_w[st][r_loc][c16]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        w8a8_cp_async_commit();
    };
    stage_w(0, 0);

    pdl_wait();
    const Q81Block* STRATA_PDL_RESTRICT xq = xq_;
    float* STRATA_PDL_RESTRICT y = y_;

    const int nb = n_in >> 5;
    for (int t = warp; t < BN; t += 4) {
        float dmax = 0.0f;
        if (t < T) {
            const Q81Block* xb = xq + (size_t) t * (size_t) nb;
            for (int b = lane; b < nb; b += 32) {
                const float d = fabsf(__low2float(__ldg(&xb[b].ds)));
                dmax = fmaxf(dmax, isfinite(d) ? d : 0.0f);
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) dmax = fmaxf(dmax, __shfl_xor_sync(0xffffffffu, dmax, o));
        }
        if (lane == 0) {
            s_xsc[t] = dmax;
            s_xinv[t] = (dmax > 0.0f) ? (1.0f / dmax) : 0.0f;
        }
    }
    __syncthreads();

    int32_t acc[NTILES][4];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        acc[nt][0] = 0; acc[nt][1] = 0; acc[nt][2] = 0; acc[nt][3] = 0;
    }

    const int wr0 = warp * 16 + g;
    const int wr1 = wr0 + 8;
    int cur = 0;
    for (int k0 = 0; k0 < n_in; k0 += BK) {
        const int nxt = cur ^ 1;
        const bool has_next = (k0 + BK < n_in);
        if (has_next) stage_w(nxt, k0 + BK);

        const int kb0 = k0 >> 5;
        for (int idx = tid; idx < BN * 16; idx += 128) {
            const int t = idx >> 4;
            const int c4 = (idx & 15) << 2;
            if (t < T) {
                const int b = kb0 + (c4 >> 5);
                const int off = c4 & 31;
                const Q81Block& blk = xq[(size_t) t * (size_t) nb + b];
                const float ratio = __low2float(__ldg(&blk.ds)) * s_xinv[t];
                const uint32_t raw = __ldg(reinterpret_cast<const uint32_t*>(blk.qs + off));
                char4 c;
                c.x = (signed char) max(-127, min(127, __float2int_rn((float) (int8_t) (raw & 0xFFu) * ratio)));
                c.y = (signed char) max(-127, min(127, __float2int_rn((float) (int8_t) ((raw >> 8) & 0xFFu) * ratio)));
                c.z = (signed char) max(-127, min(127, __float2int_rn((float) (int8_t) ((raw >> 16) & 0xFFu) * ratio)));
                c.w = (signed char) max(-127, min(127, __float2int_rn((float) (int8_t) (raw >> 24) * ratio)));
                *reinterpret_cast<char4*>(&s_x[t][c4]) = c;
            } else {
                *reinterpret_cast<uint32_t*>(&s_x[t][c4]) = 0u;
            }
        }
        if (has_next) w8a8_cp_async_wait<1>();
        else w8a8_cp_async_wait<0>();
        __syncthreads();

#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int koff = ks * 32;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_w[cur][wr0][koff + tig * 4]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_w[cur][wr0][koff + 16 + tig * 4]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_w[cur][wr1][koff + tig * 4]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_w[cur][wr1][koff + 16 + tig * 4]);
#pragma unroll
            for (int nt = 0; nt < NTILES; ++nt) {
                const int tg = nt * 8 + g;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_x[tg][koff + tig * 4]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_x[tg][koff + 16 + tig * 4]);
                mma_s8_m16n8k32(acc[nt], a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
        cur = nxt;
    }

    pdl_trigger();
    const int row0 = r_base + wr0;
    const int row1 = r_base + wr1;
    const float sc0 = s_wsc[wr0];
    const float sc1 = s_wsc[wr1];
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = nt * 8 + 2 * tig;
        const int t1 = t0 + 1;
        if (row0 < n_out) {
            if (t0 < T) y[(size_t) t0 * (size_t) n_out + row0] = (float) acc[nt][0] * (sc0 * s_xsc[t0]);
            if (t1 < T) y[(size_t) t1 * (size_t) n_out + row0] = (float) acc[nt][1] * (sc0 * s_xsc[t1]);
        }
        if (row1 < n_out) {
            if (t0 < T) y[(size_t) t0 * (size_t) n_out + row1] = (float) acc[nt][2] * (sc1 * s_xsc[t0]);
            if (t1 < T) y[(size_t) t1 * (size_t) n_out + row1] = (float) acc[nt][3] * (sc1 * s_xsc[t1]);
        }
    }
#else
    (void) w_i8; (void) w_sc; (void) xq_; (void) y_; (void) n_in; (void) n_out; (void) T;
#endif
}

struct VerifyW8A8Entry {
    int8_t* wi8 = nullptr;
    float* wsc = nullptr;
    int n_in = 0;
    int n_out = 0;
    int dev = -1;
};

struct VerifyW8A8Cache {
    std::mutex mu;
    std::unordered_map<const void*, VerifyW8A8Entry> map;
    size_t used_bytes = 0;
    ~VerifyW8A8Cache() {
        for (auto& kv : map) {
            if (kv.second.wi8) {
                (void) cudaSetDevice(kv.second.dev);
                (void) cudaFree(kv.second.wi8);
            }
        }
    }
};

VerifyW8A8Cache& verify_w8a8_cache() {
    static VerifyW8A8Cache c;
    return c;
}

bool verify_w8a8_enabled() {
    static const int mode = [] {
        const char* v = std::getenv("STRATA_VERIFY_W8A8");
        if (v != nullptr && v[0] != '\0') return std::atoi(v);
        return 0;   // Enabled explicitly via STRATA_VERIFY_W8A8=1 (after Golden-36 KLD verification <= 0.0035)
    }();
    return mode > 0;
}
}  // namespace
#endif

bool dense_i8_tc_w8a8_prepare(int ggml_type, const void* weights, int n_in, int n_out, void* stream) {
#if !defined(__HIPCC__)
    if (!verify_w8a8_enabled() || weights == nullptr || n_in < 512 || n_out < 512 || (n_in % 256) != 0) return false;
    if (ggml_type != kTypeQ8_0 && ggml_type != kTypeQ6_K) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    int maj = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || maj < 8) {
        (void) cudaGetLastError();
        return false;
    }
    cudaStream_t s = static_cast<cudaStream_t>(stream);
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) return false;

    auto& cache = verify_w8a8_cache();
    {
        std::lock_guard<std::mutex> lk(cache.mu);
        auto it = cache.map.find(weights);
        if (it != cache.map.end()) return it->second.wi8 != nullptr && it->second.n_in == n_in && it->second.n_out == n_out && it->second.dev == dev;
    }
    const size_t wi8_bytes = (((size_t) n_out * (size_t) n_in) + 255u) & ~size_t(255u);
    const size_t wsc_bytes = (((size_t) n_out * sizeof(float)) + 255u) & ~size_t(255u);
    const size_t total = wi8_bytes + wsc_bytes;
    size_t fb = 0, tb = 0;
    if (cudaMemGetInfo(&fb, &tb) != cudaSuccess || fb < total + (3ull << 30)) {
        (void) cudaGetLastError();
        return false;
    }
    int8_t* buf = nullptr;
    if (cudaMalloc((void**) &buf, total) != cudaSuccess) { (void) cudaGetLastError(); return false; }
    float* sc = reinterpret_cast<float*>(buf + wi8_bytes);
    const unsigned grid = (unsigned) ((n_out + 7) / 8);
    if (ggml_type == kTypeQ8_0) {
        repack_q8_0_to_row_w8a8_kernel<<<grid, 256, 0, s>>>(reinterpret_cast<const uint8_t*>(weights), buf, sc, n_in, n_out);
    } else {
        repack_q6_k_to_row_w8a8_kernel<<<grid, 256, 0, s>>>(reinterpret_cast<const uint8_t*>(weights), buf, sc, n_in, n_out);
    }
    if (cudaGetLastError() != cudaSuccess) {
        (void) cudaFree(buf);
        return false;
    }
    std::lock_guard<std::mutex> lk(cache.mu);
    cache.map[weights] = {buf, sc, n_in, n_out, dev};
    cache.used_bytes += total;
    return true;
#else
    (void) ggml_type; (void) weights; (void) n_in; (void) n_out; (void) stream;
    return false;
#endif
}

