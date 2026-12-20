// dflash2: verify_kernels_head_ops
// dflash2 verify: logits_nonfinite_rows, or_u32_rows and the multi-block head-op capability caches (multi_block_head_ops, argmax_rows_wanted).

#pragma once

namespace {
// grid (kNonfiniteBlocks, rows): block b of row t scans [b * per_block, +per_block) and writes its own word.  The
// test is on the bits (exponent all ones), so --use_fast_math cannot fold it away.
__global__ void logits_nonfinite_kernel(const float* __restrict__ logits, int n, int per_block, uint32_t* flags) {
    const int row = (int) blockIdx.y, b = (int) blockIdx.x;
    const float* l = logits + (size_t) row * n;
    const int lo = b * per_block, hi = min(n, lo + per_block);
    int bad = 0;
    for (int v = lo + (int) threadIdx.x; v < hi; v += (int) blockDim.x)
        bad |= (__float_as_uint(l[v]) & 0x7f800000u) == 0x7f800000u;
    bad = __syncthreads_or(bad);
    if (threadIdx.x == 0) flags[row * kNonfiniteBlocks + b] = bad ? 1u : 0u;
}
}  // namespace

void logits_nonfinite_rows(const float* logits, int n_rows, int n, uint32_t* flags, void* stream) {
    if (n_rows <= 0 || n <= 0) return;
    const int per_block = (n + kNonfiniteBlocks - 1) / kNonfiniteBlocks;
    logits_nonfinite_kernel<<<dim3((unsigned) kNonfiniteBlocks, (unsigned) n_rows), 256, 0, (cudaStream_t) stream>>>(
        logits, n, per_block, flags);
    check("logits_nonfinite_rows");
}

namespace {
__global__ void or_u32_rows_kernel(uint32_t* __restrict__ dst, const uint32_t* __restrict__ src, int n) {
    const int i = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) dst[i] |= src[i];
}
}  // namespace

void or_u32_rows(uint32_t* dst, const uint32_t* src, int n, void* stream) {
    if (n <= 0) return;
    const int blocks = (n + 255) / 256;
    or_u32_rows_kernel<<<dim3((unsigned) blocks), 256, 0, (cudaStream_t) stream>>>(dst, src, n);
    check("or_u32_rows");
}

bool multi_block_head_ops() {
#if defined(STRATA_HIP_GFX906)
    return false;
#else
    static const int env = [] {
        const char* v = std::getenv("STRATA_MULTI_BLOCK_ARGMAX");
        return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env == 0) return false;
#if defined(__HIPCC__)
    static int arch[64] = {};   // 0 unknown, 1 gfx12 (RDNA4: the only HIP target #3264 was run on), 2 other
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (arch[dev] == 0) {
        cudaDeviceProp p{};
        arch[dev] = (cudaGetDeviceProperties(&p, dev) == cudaSuccess && strata::kernels::gfx_arch_is_gfx12(p.gcnArchName)) ? 1 : 2;
    }
    return arch[dev] == 1;
#else
    return true;
#endif
#endif
}

bool argmax_rows_wanted() {
#if defined(STRATA_HIP_GFX906)
    return false;
#else
    static const int env = [] {
        const char* v = std::getenv("STRATA_ARGMAX_ROWS");
        return v != nullptr ? (std::atoi(v) != 0 ? 1 : 0) : -1;
    }();
    if (env >= 0) return env != 0 && multi_block_head_ops();
#if defined(__HIPCC__)
    static int arch[64] = {};   // 0 unknown, 1 gfx12 (RDNA4), 2 other
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (arch[dev] == 0) {
        cudaDeviceProp p{};
        arch[dev] = (cudaGetDeviceProperties(&p, dev) == cudaSuccess && strata::kernels::gfx_arch_is_gfx12(p.gcnArchName)) ? 1 : 2;
    }
    return arch[dev] == 1 && multi_block_head_ops();
#else
    // sm_80 to sm_89, and sm_7x with STRATA_ARGMAX_ROWS_SM70=1: sample_tokens' greedy pick there is the one-block kernel (sm_90+ has the cluster kernel)
    static const bool want = [] {
        int dev = 0, major = 0;
        if (cudaGetDevice(&dev) != cudaSuccess || cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess)
            return false;
        if (major == 7) {   // STRATA_ARGMAX_ROWS_SM70=1: opt-in on Volta (measured on sm_70 only)
            const char* e = std::getenv("STRATA_ARGMAX_ROWS_SM70");
            return e != nullptr && std::atoi(e) != 0;
        }
        return major == 8;
    }();
    return want && multi_block_head_ops();
#endif
#endif
}
