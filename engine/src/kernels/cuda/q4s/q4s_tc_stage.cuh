// q4s: part of the Q4S expert monolith: the sm_70+ exact-integer FP16 TC helpers and TcStage (monolith lines 682-817)
// q4s_tc_stage.cuh - part of the Q4S expert monolith: the sm_70+ exact-integer FP16 TC helpers and TcStage (monolith lines 682-817)

#pragma once


__device__ __forceinline__ void cp_async4(void* smem_dst, const void* gsrc) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
    *static_cast<uint32_t*>(smem_dst) = *static_cast<const uint32_t*>(gsrc);
#else
    const unsigned d = static_cast<unsigned>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(d), "l"(gsrc));
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}

__device__ __forceinline__ void ldsm_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 750
    const unsigned a = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
#else
    r0 = r1 = r2 = r3 = 0;
#endif
}

__device__ __forceinline__ void mma16816(float& c0, float& c1, float& c2, float& c3,
                                         uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#elif __CUDA_ARCH__ >= 750
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a0), "r"(a1), "r"(b0));
    asm volatile("mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5}, {%6}, {%0,%1,%2,%3};\n"
                 : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
                 : "r"(a2), "r"(a3), "r"(b1));
#endif
}

// 8 weights (w0, w1) -> 8 exact integers as fp16 in one 16-byte uint4 (no local arrays).
template <int C>
__device__ __forceinline__ uint4 decode8_int_h(uint32_t w0, uint32_t w1) {
    constexpr uint32_t k1024 = 0x64006400u;
    constexpr uint32_t k1152 = 0x64806480u;
    if constexpr (code_signed(C)) {
        const uint32_t x0 = w0 ^ 0x80808080u;
        const uint32_t x1 = w1 ^ 0x80808080u;
        const uint32_t lo0 = __byte_perm(x0, 0x64646464u, 0x5140);
        const uint32_t hi0 = __byte_perm(x0, 0x64646464u, 0x5342);
        const uint32_t lo1 = __byte_perm(x1, 0x64646464u, 0x5140);
        const uint32_t hi1 = __byte_perm(x1, 0x64646464u, 0x5342);
        const __half2 r0 = __hsub2(*reinterpret_cast<const __half2*>(&lo0), *reinterpret_cast<const __half2*>(&k1152));
        const __half2 r1 = __hsub2(*reinterpret_cast<const __half2*>(&hi0), *reinterpret_cast<const __half2*>(&k1152));
        const __half2 r2 = __hsub2(*reinterpret_cast<const __half2*>(&lo1), *reinterpret_cast<const __half2*>(&k1152));
        const __half2 r3 = __hsub2(*reinterpret_cast<const __half2*>(&hi1), *reinterpret_cast<const __half2*>(&k1152));
        return make_uint4(*reinterpret_cast<const uint32_t*>(&r0), *reinterpret_cast<const uint32_t*>(&r1),
                          *reinterpret_cast<const uint32_t*>(&r2), *reinterpret_cast<const uint32_t*>(&r3));
    } else {
        constexpr float kNegC = (C == 2) ? -3.0f : (C == 3) ? -7.0f : (C == 4) ? -15.0f : (C == 5) ? -31.0f : -63.0f;
        const __half2 two = __floats2half2_rn(2.0f, 2.0f);
        const __half2 negc = __floats2half2_rn(kNegC, kNegC);
        const uint32_t lo0 = __byte_perm(w0, 0x64646464u, 0x5140);
        const uint32_t hi0 = __byte_perm(w0, 0x64646464u, 0x5342);
        const uint32_t lo1 = __byte_perm(w1, 0x64646464u, 0x5140);
        const uint32_t hi1 = __byte_perm(w1, 0x64646464u, 0x5342);
        const __half2 u0 = __hsub2(*reinterpret_cast<const __half2*>(&lo0), *reinterpret_cast<const __half2*>(&k1024));
        const __half2 u1 = __hsub2(*reinterpret_cast<const __half2*>(&hi0), *reinterpret_cast<const __half2*>(&k1024));
        const __half2 u2 = __hsub2(*reinterpret_cast<const __half2*>(&lo1), *reinterpret_cast<const __half2*>(&k1024));
        const __half2 u3 = __hsub2(*reinterpret_cast<const __half2*>(&hi1), *reinterpret_cast<const __half2*>(&k1024));
        const __half2 r0 = __hfma2(u0, two, negc);
        const __half2 r1 = __hfma2(u1, two, negc);
        const __half2 r2 = __hfma2(u2, two, negc);
        const __half2 r3 = __hfma2(u3, two, negc);
        return make_uint4(*reinterpret_cast<const uint32_t*>(&r0), *reinterpret_cast<const uint32_t*>(&r1),
                          *reinterpret_cast<const uint32_t*>(&r2), *reinterpret_cast<const uint32_t*>(&r3));
    }
}

template <int C>
struct TcStage {
    static constexpr int kB = sb_bytes(C);
    static constexpr int kNw = (kB + 6) / 4;
    static constexpr int kBytes = ((kTcM * kNw * 4) + 127) / 128 * 128;
};

constexpr int kVoltaCwLd = 20;
constexpr size_t kVoltaCwBytes = 4 * 16 * kVoltaCwLd * sizeof(float);

template <int C>
constexpr size_t tc_smem_bytes(size_t volta_extra) {
    return 2 * static_cast<size_t>(TcStage<C>::kBytes) +
           static_cast<size_t>(kTcM) * kTcLd * 2 +
           2 * static_cast<size_t>(kTcN) * kTcLd * 2 +
           ((C == 1 || C == 7) ? 2048 : 0) +
           static_cast<size_t>(kTcN) * 4 +
           volta_extra;
}

template <int C>
__device__ __forceinline__ void tc_stage_issue(uint8_t* stage, const uint8_t* wbase, int row0, int rows,
                                               int nsb, int sb, int tid) {
    constexpr int NW = TcStage<C>::kNw;
    constexpr int B = TcStage<C>::kB;
    for (int i = tid; i < kTcM * NW; i += 128) {
        const int r = i / NW;
        const int w = i - r * NW;
        const int gr = (row0 + r < rows) ? (row0 + r) : row0;
        const uint64_t ua = reinterpret_cast<uint64_t>(
            wbase + static_cast<size_t>(gr) * static_cast<size_t>(nsb) * B + static_cast<size_t>(sb) * B);
        if (w * 4 < static_cast<int>(ua & 3u) + B) {
            cp_async4(stage + (r * NW + w) * 4, reinterpret_cast<const void*>((ua & ~3ull) + 4u * static_cast<uint64_t>(w)));
        }
    }
}

template <int C>
__device__ __forceinline__ const uint8_t* tc_stage_row(const uint8_t* stage, const uint8_t* wbase,
                                                       int row, int r, int nsb, int sb) {
    const uint64_t ua = reinterpret_cast<uint64_t>(
        wbase + static_cast<size_t>(row) * static_cast<size_t>(nsb) * TcStage<C>::kB +
        static_cast<size_t>(sb) * TcStage<C>::kB);
    return stage + r * TcStage<C>::kNw * 4 + (ua & 3u);
}

