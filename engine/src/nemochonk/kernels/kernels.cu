// kernels: kernels.cu
#include "kernels_common.cuh"
#include "kernels_norm.cuh"
#include "kernels_linear.cuh"
#include "kernels_gemv_dual_bf16.cuh"
#include "kernels_fp8.cuh"
#include "kernels_gdp_conv.cuh"
#include "kernels_gdp_wy.cuh"
#include "kernels_gdp_fused_kv.cuh"
#include "kernels_dsa_mqa.cuh"
#include "kernels_mqa_router.cuh"
#include "kernels_mxfp4.cuh"
#include "kernels_mxfp4_grouped.cuh"
// ============================================================================
__global__ void k_argmax_f32_p1(const float* __restrict__ logits, int V,
                                float* __restrict__ blk_val, int32_t* __restrict__ blk_idx) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    int tid = threadIdx.x;
    int gid = blockIdx.x * blockDim.x + tid;
    int stride = gridDim.x * blockDim.x;

    float bv = -FLT_MAX;
    int32_t bi = 0;
    for (int i = gid; i < V; i += stride) {
        float v = logits[i];
        if (v > bv) { bv = v; bi = i; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) { s_val[wid] = bv; s_idx[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        float wv = (lane < 8) ? s_val[lane] : -FLT_MAX;
        int32_t wi = (lane < 8) ? s_idx[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) { blk_val[blockIdx.x] = wv; blk_idx[blockIdx.x] = wi; }
    }
}

__global__ void k_argmax_f32_p2(const float* __restrict__ blk_val, const int32_t* __restrict__ blk_idx,
                                int n, int32_t* __restrict__ out_id, float* __restrict__ out_val) {
    int tid = threadIdx.x;
    float bv = (tid < n) ? blk_val[tid] : -FLT_MAX;
    int32_t bi = (tid < n) ? blk_idx[tid] : 0;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (tid == 0) { *out_id = bi; *out_val = bv; }
}

void nc_argmax_f32(const float* logits, int V, int32_t* d_out_id, float* d_out_val, cudaStream_t stream) {
    int blocks = 32;
    k_argmax_f32_p1<<<blocks, 256, 0, stream>>>(logits, V, d_out_val + 1, d_out_id + 1);
    k_argmax_f32_p2<<<1, 32, 0, stream>>>(d_out_val + 1, d_out_id + 1, blocks, d_out_id, d_out_val);
}

__device__ __forceinline__ float nc_splitmix_u01(uint64_t seed, uint32_t idx) {
    uint64_t z = seed ^ ((uint64_t)idx * 0x9E3779B97F4A7C15ULL + 0xBF58476D1CE4E5B9ULL);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
    z = z ^ (z >> 31);
    // Open interval (0, 1) so logf(-logf(u)) is always finite
    // 0xFFFFFF + 0.5 rounds to 2^24 in float, so the top draw would be exactly 1.0 and -logf(-logf(1)) = +inf: clamp below 1
    return fminf(((float)((z >> 40) & 0xFFFFFFu) + 0.5f) * (1.0f / 16777216.0f), 0.99999994f);
}

__global__ void k_sample_gumbel_f32_p1(const float* __restrict__ logits, int V,
                                       const float* __restrict__ d_max_val,
                                       float inv_temp, float min_log_cut_off, uint64_t seed,
                                       float* __restrict__ blk_val, int32_t* __restrict__ blk_idx) {
    __shared__ float s_val[8];
    __shared__ int32_t s_idx[8];
    const int tid = threadIdx.x;
    const int gid = blockIdx.x * blockDim.x + tid;
    const int stride = gridDim.x * blockDim.x;
    const float max_l = d_max_val[0];
    const float cut = max_l + min_log_cut_off;

    float bv = -FLT_MAX;
    int32_t bi = 0;
    for (int i = gid; i < V; i += stride) {
        const float l = logits[i];
        if (l >= cut) {
            const float u = nc_splitmix_u01(seed, (uint32_t)i);
            const float g = -logf(-logf(u));
            const float sc = (l - max_l) * inv_temp + g;
            if (sc > bv) { bv = sc; bi = i; }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    const int lane = tid & 31, wid = tid >> 5;
    if (lane == 0) { s_val[wid] = bv; s_idx[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        float wv = (lane < 8) ? s_val[lane] : -FLT_MAX;
        int32_t wi = (lane < 8) ? s_idx[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        if (lane == 0) { blk_val[blockIdx.x] = wv; blk_idx[blockIdx.x] = wi; }
    }
}

void nc_sample_gumbel_f32(const float* logits, int V, float temp, float min_p, uint64_t seed,
                          int32_t* d_out_id, float* d_out_val, cudaStream_t stream) {
    nc_argmax_f32(logits, V, d_out_id, d_out_val, stream);
    const float inv_t = 1.0f / fmaxf(temp, 1e-6f);
    const float min_off = (min_p > 0.0f && min_p < 1.0f) ? (temp * logf(min_p)) : -1e30f;
    constexpr int blocks = 32;
    k_sample_gumbel_f32_p1<<<blocks, 256, 0, stream>>>(
        logits, V, d_out_val, inv_t, min_off, seed, d_out_val + 1, d_out_id + 1);
    k_argmax_f32_p2<<<1, 32, 0, stream>>>(d_out_val + 1, d_out_id + 1, blocks, d_out_id, d_out_val);
}

__global__ void k_filter_logits_f32(const float* __restrict__ logits, int V,
                                    const float* __restrict__ d_max_val, float min_log_cut_off,
                                    int32_t* __restrict__ d_cand_cnt,
                                    float* __restrict__ d_cand_val, int32_t* __restrict__ d_cand_id,
                                    int max_cands) {
    const int gid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const float cut = d_max_val[0] + min_log_cut_off;
    for (int i = gid; i < V; i += stride) {
        const float l = logits[i];
        if (l >= cut) {
            const int slot = atomicAdd(d_cand_cnt, 1);
            if (slot < max_cands) {
                d_cand_val[slot] = l;
                d_cand_id[slot] = i;
            }
        }
    }
}

void nc_filter_logits_f32(const float* logits, int V, float temp, float min_p,
                          float* d_max_val, int32_t* d_cand_cnt,
                          float* d_cand_val, int32_t* d_cand_id, int max_cands,
                          cudaStream_t stream) {
    nc_argmax_f32(logits, V, d_cand_id + max_cands, d_max_val, stream);
    cudaMemsetAsync(d_cand_cnt, 0, sizeof(int32_t), stream);
    const float eff_min_p = (min_p > 0.0f && min_p < 1.0f) ? min_p : 1e-6f;
    const float min_off = temp * logf(eff_min_p);
    k_filter_logits_f32<<<32, 256, 0, stream>>>(
        logits, V, d_max_val, min_off, d_cand_cnt, d_cand_val, d_cand_id, max_cands);
}

// ---- Asymmetric Peer Experts Direct Hardware Signaling (PTX system-scope release/acquire + bounded timeout) ----
__device__ __forceinline__ void nc_st_release_sys_u32(uint32_t* ptr, uint32_t val) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(ptr), "r"(val) : "memory");
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
    // Pascal: Windows drivers refuse to load a sm_6x module that contains system-scope atomics (CUDA_ERROR_NOT_SUPPORTED)
    __threadfence_system();
    *reinterpret_cast<volatile uint32_t*>(ptr) = val;
    __threadfence_system();
#else
    __threadfence_system();
    atomicExch_system(ptr, val);
#endif
}

__device__ __forceinline__ uint32_t nc_ld_acquire_sys_u32(const volatile uint32_t* ptr) {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint32_t v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr) : "memory");
    return v;
#else
    uint32_t v = *ptr;
    __threadfence_system();
    return v;
#endif
}

__device__ __forceinline__ uint64_t nc_globaltimer_ns() {
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__)
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#else
    return 0ULL;
#endif
}

__global__ void __launch_bounds__(256, 4) k_peer_copy_and_signal(
    const float* __restrict__ src,
    float* __restrict__ dst_mapped,
    int n_floats,
    int* __restrict__ d_blocks_finished,
    uint32_t* __restrict__ d_flag_dev,
    uint32_t val) {

    const int n4 = n_floats >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(src);
    float4* dst4 = reinterpret_cast<float4*>(dst_mapped);
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    for (int i = tid; i < n4; i += stride) {
        dst4[i] = src4[i];
    }
    const int tail_start = n4 << 2;
    for (int i = tail_start + tid; i < n_floats; i += stride) {
        dst_mapped[i] = src[i];
    }

    __syncthreads();
    __shared__ bool is_last_block;
    if (threadIdx.x == 0) {
        __threadfence_system();
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
        int ticket = atomicAdd(d_blocks_finished, 1);  // device memory, one GPU: device scope is enough
#else
        int ticket = atomicAdd_system(d_blocks_finished, 1);
#endif
        is_last_block = (ticket == (int)gridDim.x - 1);
    }
    __syncthreads();
    if (is_last_block && threadIdx.x == 0) {
        nc_st_release_sys_u32(reinterpret_cast<uint32_t*>(d_blocks_finished), 0u);
        __threadfence_system();
        nc_st_release_sys_u32(d_flag_dev, val);
    }
}

__global__ void __launch_bounds__(1, 1) k_wait_flag_ge(
    const volatile uint32_t* __restrict__ d_flag_dev,
    uint32_t want_val,
    const volatile uint32_t* __restrict__ d_abort_dev,
    uint64_t timeout_ns,
    uint32_t* __restrict__ d_timed_out) {
    const uint64_t t0 = nc_globaltimer_ns();
    uint64_t iters = 0;
    constexpr uint64_t kMaxSpinIters = 100000000ULL;
    while (nc_ld_acquire_sys_u32(d_flag_dev) < want_val) {
        if (d_abort_dev && nc_ld_acquire_sys_u32(d_abort_dev) != 0u) {
            if (d_timed_out) nc_st_release_sys_u32(d_timed_out, 2u);
            return;
        }
        if (timeout_ns > 0ULL) {
            const uint64_t now = nc_globaltimer_ns();
            if ((now >= t0 && (now - t0) >= timeout_ns) || (++iters >= kMaxSpinIters)) {
                if (d_timed_out) nc_st_release_sys_u32(d_timed_out, 1u);
                return;
            }
        }
#if !defined(__HIP_PLATFORM_AMD__) && defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
        __nanosleep(64);
#endif
    }
    __threadfence_system();
}

void nc_peer_copy_and_signal(const float* src, float* dst_mapped, int n_floats,
                             int* d_blocks_finished, uint32_t* d_flag_dev, uint32_t val,
                             cudaStream_t stream) {
    const int n4 = n_floats >> 2;
    const int work = (n4 > 0) ? n4 : n_floats;
    int blocks = (work + 255) / 256;
    if (blocks < 1) blocks = 1;
    if (blocks > 32) blocks = 32;
    k_peer_copy_and_signal<<<blocks, 256, 0, stream>>>(
        src, dst_mapped, n_floats, d_blocks_finished, d_flag_dev, val);
}

void nc_wait_flag_ge(const volatile uint32_t* d_flag_dev, uint32_t want_val, cudaStream_t stream,
                     const volatile uint32_t* d_abort_dev, uint64_t timeout_ns, uint32_t* d_timed_out) {
    k_wait_flag_ge<<<1, 1, 0, stream>>>(d_flag_dev, want_val, d_abort_dev, timeout_ns, d_timed_out);
}

__global__ void k_rollback_copy(const NcRollbackDesc* __restrict__ desc, int accepted) {
    const NcRollbackDesc r = desc[blockIdx.y];
    const uint8_t* src = static_cast<const uint8_t*>(r.hist) + (size_t)accepted * r.bytes;
    uint8_t* dst = static_cast<uint8_t*>(r.dst);
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if ((((uintptr_t)src | (uintptr_t)dst | (uintptr_t)r.bytes) & 15u) == 0) {
        const uint4* s4 = reinterpret_cast<const uint4*>(src);
        uint4* d4 = reinterpret_cast<uint4*>(dst);
        for (size_t i = tid; i < r.bytes / 16; i += stride) d4[i] = s4[i];
    } else {
        for (size_t i = tid; i < r.bytes; i += stride) dst[i] = src[i];
    }
}

void nc_rollback_copy(const NcRollbackDesc* d_desc, int n_desc, int accepted, size_t max_bytes, cudaStream_t stream) {
    if (n_desc <= 0) return;
    const size_t n16 = (max_bytes + 15) / 16;
    const unsigned gx = (unsigned)std::max<size_t>(1, std::min<size_t>(64, (n16 + 255) / 256));
    k_rollback_copy<<<dim3(gx, (unsigned)n_desc), 256, 0, stream>>>(d_desc, accepted);
}

#include "trunk_fused.inc"

}  // namespace strata::nemochonk
