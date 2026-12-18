// dense_tc: L2-act wide decode kernel (T=33..64) and mode helpers

#pragma once

#if !defined(__HIPCC__) && (STRATA_VERIFY_MAX_T > 32)
// Q8_0 wide decode (T=33..64): each 16-row weight tile is staged once per K=256 step via cp.async.cg.
// Activation blocks stay in global memory (L2-cached on >=32 MiB L2 GPUs); all 8 warps preserve the
// exact K-split FMA order. Reduction SMEM is reused one 8-token tile at a time (12,800 B total SMEM).
template <int NTILES>
__global__ void __launch_bounds__(256) dense_i8_tc_l2act_kernel(
        const uint8_t* __restrict__ weights, const Q81Block* __restrict__ xq, float* __restrict__ y,
        int n_in, int n_out, int T) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    constexpr int WB = 272, WSEG = 17;
    __shared__ alignas(16) uint8_t sw[2][16][WB];
    __shared__ float red[8][8][16];
    const int tid = (int) threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tig = lane & 3, rbase = (int) blockIdx.x * 16;
    const bool v0 = rbase + g < n_out, v1 = rbase + 8 + g < n_out;
    const int nb32 = n_in / 32, chunks = n_in / 256;
    const size_t rbytes = (size_t) nb32 * 34u;
    float acc[NTILES][4] = {};
    auto stage = [&](int chunk, int slot) {
        for (int i = tid; i < 16 * WSEG; i += 256) {
            const int row = i / WSEG, seg = i % WSEG;
            const bool valid = rbase + row < n_out;
            const uint8_t* src = weights + (size_t) (valid ? rbase + row : 0) * rbytes + (size_t) chunk * WB + seg * 16;
            const unsigned dst = (unsigned) __cvta_generic_to_shared(&sw[slot][row][seg * 16]);
            const int bytes = valid ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(bytes));
        }
        asm volatile("cp.async.commit_group;" ::: "memory");
    };
    stage(0, 0);
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int cur = chunk & 1;
        if (chunk + 1 < chunks) { stage(chunk + 1, cur ^ 1); asm volatile("cp.async.wait_group 1;" ::: "memory"); }
        else asm volatile("cp.async.wait_group 0;" ::: "memory");
        __syncthreads();
        const uint8_t* p0 = sw[cur][g] + warp * 34;
        const uint8_t* p1 = sw[cur][8 + g] + warp * 34;
        const float dw0 = v0 ? smem_ld_fp16_b2(p0) : 0.0f;
        const float dw1 = v1 ? smem_ld_fp16_b2(p1) : 0.0f;
        const uint32_t a0 = v0 ? smem_ld32_b2(p0 + 2 + tig * 4) : 0u;
        const uint32_t a2 = v0 ? smem_ld32_b2(p0 + 18 + tig * 4) : 0u;
        const uint32_t a1 = v1 ? smem_ld32_b2(p1 + 2 + tig * 4) : 0u;
        const uint32_t a3 = v1 ? smem_ld32_b2(p1 + 18 + tig * 4) : 0u;
#pragma unroll
        for (int nt = 0; nt < NTILES; ++nt) {
            const int tg = nt * 8 + g, t0 = nt * 8 + 2 * tig, t1 = t0 + 1;
            const int kb = chunk * 8 + warp;
            uint32_t b0 = 0u, b1 = 0u;
            if (tg < T) {
                const uint32_t* src = reinterpret_cast<const uint32_t*>(xq[(size_t) tg * nb32 + kb].qs);
                b0 = __ldg(src + tig); b1 = __ldg(src + 4 + tig);
            }
            int32_t d[4] = {0, 0, 0, 0};
            mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
            const uint16_t dx0bits = t0 < T ? __ldg(reinterpret_cast<const uint16_t*>(&xq[(size_t) t0 * nb32 + kb].ds)) : 0u;
            const uint16_t dx1bits = t1 < T ? __ldg(reinterpret_cast<const uint16_t*>(&xq[(size_t) t1 * nb32 + kb].ds)) : 0u;
            const float dx0 = __half2float(__ushort_as_half(dx0bits)), dx1 = __half2float(__ushort_as_half(dx1bits));
            acc[nt][0] = fmaf(dw0 * dx0, (float) d[0], acc[nt][0]);
            acc[nt][1] = fmaf(dw0 * dx1, (float) d[1], acc[nt][1]);
            acc[nt][2] = fmaf(dw1 * dx0, (float) d[2], acc[nt][2]);
            acc[nt][3] = fmaf(dw1 * dx1, (float) d[3], acc[nt][3]);
        }
        __syncthreads();
    }
#pragma unroll
    for (int nt = 0; nt < NTILES; ++nt) {
        const int t0 = 2 * tig, t1 = t0 + 1;
        red[warp][t0][g] = acc[nt][0]; red[warp][t1][g] = acc[nt][1];
        red[warp][t0][8 + g] = acc[nt][2]; red[warp][t1][8 + g] = acc[nt][3];
        __syncthreads();
        if (tid < 128) {
            const int t = nt * 8 + tid / 16, row = rbase + tid % 16;
            if (t < T && row < n_out) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < 8; ++w) sum += red[w][tid / 16][tid % 16];
                y[(size_t) t * n_out + row] = sum;
            }
        }
        __syncthreads();
    }
#else
    (void) weights; (void) xq; (void) y; (void) n_in; (void) n_out; (void) T;
#endif
}

static int current_l2_bytes_cached(int dev) {
    static std::atomic<int> l2_cache[64]{};
    int v = l2_cache[dev].load(std::memory_order_acquire);
    if (v == 0) {
        int l2 = 0;
        if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) != cudaSuccess || l2 <= 0) {
            (void) cudaGetLastError();
            v = -1;
        } else {
            v = l2;
        }
        l2_cache[dev].store(v, std::memory_order_release);
    }
    return v > 0 ? v : 0;
}

// Read dynamically so tests/A-B harnesses can toggle 0 / 1 / auto in one process.
static bool dense_i8_tc_l2act_ok(int type, const void* w, const void* xq, int n_in, int T) {
    const char* e = std::getenv("STRATA_DENSE_I8_TC_L2ACT");
    if (!e || !e[0]) return false;
    const bool is_force = (e[0] == '1' && !e[1]);
    const bool is_auto = (!is_force && std::strcmp(e, "auto") == 0);
    if (!is_force && !is_auto) return false;
    if (type != kTypeQ8_0 || T <= 32 || T > 64 || (n_in % 256) != 0 ||
        ((uintptr_t) w & 15u) != 0 || ((uintptr_t) xq & 3u) != 0 || current_cc() < 80)
        return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) { (void) cudaGetLastError(); return false; }
    if (is_auto && current_l2_bytes_cached(dev) < (32 << 20)) return false;
    static std::atomic<int> ready[64]{};
    int v = ready[dev].load(std::memory_order_acquire);
    if (v == 0) {
        cudaFuncAttributes attr{};
        const bool ok = cudaFuncGetAttributes(&attr, dense_i8_tc_l2act_kernel<8>) == cudaSuccess &&
                        attr.ptxVersion >= 80 && attr.binaryVersion >= 80;
        if (!ok) (void) cudaGetLastError();
        v = ok ? 1 : -1;
        ready[dev].store(v, std::memory_order_release);
    }
    return v > 0;
}
#endif
