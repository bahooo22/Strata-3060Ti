// dflash2: verify_kernels_wait_l2
// dflash2 verify: wait_copy_i32_from_mapped, wait_flag_ge, l2_prefetch_ranges and wait_flag_ge_stamped.

#pragma once

namespace {
__global__ void wait_copy_i32_kernel(const volatile uint32_t* flag, uint32_t value, int32_t* __restrict__ dst,
                                     const volatile int32_t* src, int n) {
    if (threadIdx.x == 0) {
        while (*flag < value) strata_spin_pause();
        __threadfence_system();
    }
    __syncthreads();
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}
}  // namespace
void wait_copy_i32_from_mapped(const uint32_t* flag, uint32_t value, int32_t* dst, const int32_t* src, int64_t n,
                               void* stream) {
    wait_copy_i32_kernel<<<1, 128, 0, (cudaStream_t) stream>>>(flag, value, dst, src, (int) n);
    check("wait_copy_i32_from_mapped");
}

void wait_flag_ge(const uint32_t* flag, uint32_t value, void* stream) {
    wait_flag_ge_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(flag, value);
    check("wait_flag_ge");
}

namespace {
constexpr unsigned kL2PfChunk = 16384;   // bytes one bulk prefetch covers
// BW-5: one thread per 16 KiB chunk (strided); the hint is asynchronous, so the kernel itself ends in a few microseconds
// while the L2 fills.  Nothing is read into registers and nothing is written.
__global__ void l2_prefetch_kernel(const L2PrefetchSet s, unsigned total_chunks) {
#if !defined(__HIPCC__)
    for (unsigned c = blockIdx.x * blockDim.x + threadIdx.x; c < total_chunks; c += gridDim.x * blockDim.x) {
        int r = 0;
        while (r + 1 < s.n && s.first_chunk[r + 1] <= c) ++r;
        const unsigned long long off = (unsigned long long) (c - s.first_chunk[r]) * kL2PfChunk;
        const unsigned long long len = (s.bytes[r] - off) < kL2PfChunk ? (s.bytes[r] - off) : kL2PfChunk;
        const unsigned long long a = s.ptr[r] + off;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(a), "r"((unsigned) len) : "memory");
#else
        for (unsigned long long o = 0; o < len; o += 128) asm volatile("prefetch.global.L2 [%0];" ::"l"(a + o));
#endif
    }
#else
    (void) s; (void) total_chunks;
#endif
}
}  // namespace

void l2_prefetch_ranges(const L2PrefetchSet& set, void* stream) {
    if (set.n <= 0) return;
    L2PrefetchSet s = set;
    unsigned total = 0;
    for (int i = 0; i < s.n; ++i) {
        s.first_chunk[i] = total;
        total += (unsigned) ((s.bytes[i] + kL2PfChunk - 1) / kL2PfChunk);
    }
    s.first_chunk[s.n] = total;
    if (total == 0) return;
    static const int blocks_env = [] { const char* e = std::getenv("STRATA_L2_PF_BLOCKS"); return e != nullptr ? std::atoi(e) : 8; }();
    const unsigned blocks = (unsigned) std::max(1, std::min(blocks_env, 64));
    l2_prefetch_kernel<<<blocks, 128, 0, (cudaStream_t) stream>>>(s, total);
    check("l2_prefetch_ranges");
}

#if defined(STRATA_Q4_LITE) && defined(STRATA_Q4_SM120_FILL)
namespace {
__global__ void l2_loader_kernel(const unsigned long long* list, const int32_t* start, int phases, const int* counter_) {
#if !defined(__HIPCC__)
    const volatile int* counter = counter_;
    __shared__ int go;
    const int me = (int) blockIdx.x + (int) gridDim.x * threadIdx.x, all = (int) (gridDim.x * blockDim.x);
    const int base = threadIdx.x == 0 ? *counter : 0;
    for (int p = 0; p < phases; ++p) {
        if (threadIdx.x == 0) {
            const long long t0 = clock64();
            go = 1;
            while (*counter - base < p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
                __nanosleep(250);
#endif
                if (clock64() - t0 > 12000000ll) { go = 0; break; }   // about 4 ms
            }
        }
        __syncthreads();
        if (go == 0) return;
        for (int c = start[p] + me; c < start[p + 1]; c += all) {
            const unsigned long long a = list[c] & 0xffffffffffffull;
            const unsigned len = (unsigned) (list[c] >> 48) << 4;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
            asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(a), "r"(len) : "memory");
#else
            for (unsigned o = 0; o < len; o += 128) asm volatile("prefetch.global.L2 [%0];" ::"l"(a + o));
#endif
        }
        __syncthreads();
    }
#else
    (void) list; (void) start; (void) phases; (void) counter_;
#endif
}
}  // namespace
void l2_loader(const unsigned long long* list, const int32_t* start, int phases, const int* counter, int blocks, void* stream) {
    l2_loader_kernel<<<(unsigned) std::max(1, blocks), 128, 0, (cudaStream_t) stream>>>(list, start, phases, counter);
    check("l2_loader");
}
#endif

void wait_flag_ge_stamped(const uint32_t* flag, uint32_t value, unsigned long long* t_in, unsigned long long* t_out,
                          void* stream) {
    wait_flag_ge_stamped_kernel<<<1, 1, 0, (cudaStream_t) stream>>>(flag, value, t_in, t_out);
    check("wait_flag_ge_stamped");
}
