// mla: part of the mla_latent_attn monolith: the anonymous namespace opening, the DevArgs struct, the Rs warp reduction, the f32/f16/Q8_0 cache-format loaders and the fp32 mla_fast_kernel (monolith lines 30-568)
// mla_latent_attn_base.cuh - part of the mla_latent_attn monolith: the anonymous namespace opening, the DevArgs struct, the Rs warp reduction, the f32/f16/Q8_0 cache-format loaders and the fp32 mla_fast_kernel (monolith lines 30-568)

#pragma once

namespace {

constexpr int kThreads = 256;
constexpr int kBN = 16;           // slots per key tile
constexpr int kUnit = 64;         // slots per round-robin unit of the split-K assignment
constexpr int kPreCap = 1024;     // rows of one block resolved up front (shared-memory table)
constexpr int kR = 512, kP = 64, kW = kR + kP;
constexpr int kMaxSplit = 256;       // chunks of one call (the merge kernel loops over them)
constexpr int kDefaultSplitCap = 64;   // the automatic rule keeps this cap for reserved lengths below kLongCtx (default arithmetic unchanged)
constexpr int kLongCtx = 65536;        // from this reserved length the automatic rule may use up to kMaxSplit chunks (big cards at 64K+: more blocks than SMs)
__device__ __forceinline__ float neg_inf() { return __int_as_float(static_cast<int>(0xff800000u)); }

struct DevArgs {
    const float* q_abs; const float* q_rope;
    int64_t qa_tok, qa_head, qr_tok, qr_head;
    const void* lat; const void* scales; const void* pe;   // pe == nullptr: k_pe interleaved after c_lat in the lat row
    const void* lat_old; int recent;                       // study switch: slots below n_kv - recent come from lat_old (fp32 caches)
    int64_t lat_stride, scale_stride, pe_stride;
    const int* page_table; int page_size; int64_t pt_tok;
    int kv_base, n_kv; const int* kv_base_dev; const int* n_kv_dev; int n_kv_dev_stride;
    const int* kv_pos; const int* q_pos; int window; int nkv_cap; const uint32_t* sel_mask; int mask_words;
    const int* sel; int n_sel; int64_t sel_tok;
    float* out; int64_t out_tok, out_head; const float* sinks;
    float* part; float* pmd;
    int H, T, R, P, nsplit, max_idx, direct, zero_empty, type;
    float scale;
};

// ---------------------------------------------------------------------------------------------------------------- shared device helpers
__device__ __forceinline__ void pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ int n_kv_of(const DevArgs& a, int t) {
    int n;
    if (a.n_kv_dev) n = __ldg(a.n_kv_dev + static_cast<int64_t>(t) * a.n_kv_dev_stride);
    else if (a.n_kv > 0) n = a.n_kv;
    else n = (a.kv_base_dev ? __ldg(a.kv_base_dev) : a.kv_base) + t + 1;
    if (a.nkv_cap) n = min(n, __ldg(a.q_pos + t) + 1);
    return n;
}

// physical cache row of dense slot / list entry `idx` for token t, or -1 when it is not visible
__device__ __forceinline__ int resolve_row(const DevArgs& a, int t, int nkv, int qpos, int idx, int end_idx) {
    if (idx >= end_idx) return -1;
    int slot = idx;
    if (a.sel) {
        slot = __ldg(a.sel + static_cast<int64_t>(t) * a.sel_tok + idx);
        if (slot < 0) return -1;
    }
    if (slot >= nkv) return -1;
    if (a.sel_mask && !((__ldg(a.sel_mask + static_cast<int64_t>(t) * a.mask_words + (slot >> 5)) >> (slot & 31)) & 1u)) return -1;
    if (a.kv_pos) {
        const int p = __ldg(a.kv_pos + slot);
        if (p > qpos) return -1;
        if (a.window > 0 && qpos - p >= a.window) return -1;
    }
    if (a.page_table) {
        const int pg = slot / a.page_size;
        return __ldg(a.page_table + static_cast<int64_t>(t) * a.pt_tok + pg) * a.page_size + (slot - pg * a.page_size);
    }
    return slot;
}

// does any of the 64 slots of the unit starting at index u0 stay visible to the row's token?  Warp-wide: 2 slots a lane, one ballot.
__device__ __forceinline__ bool unit_any(const DevArgs& a, int t, int nkv, int qpos, int u0, int end_idx, int lane) {
    if (a.sel || !(a.kv_pos || a.sel_mask)) return true;   // causal-only: every slot below the end is visible; a gathered list has no order to exploit (dead entries are skipped tile by tile)
    const int p0 = resolve_row(a, t, nkv, qpos, u0 + lane, end_idx), p1 = resolve_row(a, t, nkv, qpos, u0 + 32 + lane, end_idx);
    return __ballot_sync(0xffffffffu, (p0 >= 0) | (p1 >= 0)) != 0u;
}

// same, over any row resolver (the pre-resolved shared-memory table or the global-memory path)
template <class F>
__device__ __forceinline__ bool unit_any_f(const DevArgs& a, F&& rowfn, int u0, int lane) {
    if (a.sel || !(a.kv_pos || a.sel_mask)) return true;
    const int p0 = rowfn(u0 + lane), p1 = rowfn(u0 + 32 + lane);
    return __ballot_sync(0xffffffffu, (p0 >= 0) | (p1 >= 0)) != 0u;
}

// multiplier that turns the unnormalised accumulator (relative to chunk max m, denominator l) into the final value, with an optional sink
__device__ __forceinline__ float final_mult(float m, float l, const float* sinks, int h) {
    if (sinks) {
        const float sk = __ldg(sinks + h);
        const float m2 = fmaxf(m, sk);
        const float f = (m == neg_inf()) ? 0.0f : expf(m - m2);
        return f / (l * f + expf(sk - m2));
    }
    return l > 0.0f ? 1.0f / l : 0.0f;
}

// butterfly reduce-scatter: N values per lane -> after the steps lane `l` holds the full sum of output index (see callers)
template <int N, int MASK> struct Rs {
    static __device__ __forceinline__ void run(float* v, int lane) {
        constexpr int H2 = N / 2;
        const bool hi = (lane & MASK) != 0;
#pragma unroll
        for (int i = 0; i < H2; ++i) {
            const float send = hi ? v[i] : v[i + H2];
            const float keep = hi ? v[i + H2] : v[i];
            v[i] = keep + __shfl_xor_sync(0xffffffffu, send, MASK);
        }
        Rs<H2, MASK / 2>::run(v, lane);
    }
};
template <int MASK> struct Rs<1, MASK> {
    static __device__ __forceinline__ void run(float* v, int lane) {
        v[0] += __shfl_xor_sync(0xffffffffu, v[0], MASK);
        Rs<1, MASK / 2>::run(v, lane);
    }
};
template <> struct Rs<1, 0> {
    static __device__ __forceinline__ void run(float*, int) {}
};

// ---------------------------------------------------------------------------------------------------------------- tile loaders (global -> regs -> fp32 smem)
// A tile is 16 slots x 576 values.  `prow` holds the 16 physical rows (-1 = invalid: zero filled so 0 * p never meets garbage).
template <int CT, int CS = kW> struct Loader;

template <int CS> struct Loader<0, CS> {  // f32
    static constexpr int NU = 9;  // 16 * 144 float4 / 256 threads
    float4 r[NU];
    int old_below = 0;            // study switch (a.lat_old): rows below this come from the second cache
    __device__ __forceinline__ void issue(const DevArgs& a, const int* prow, int tid) {
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + kThreads * u, key = idx / 144, c = idx - key * 144, pr = prow[key];
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (pr >= 0) {
                const float* src;
                const void* lb = pr < old_below ? a.lat_old : a.lat;
                if (c < 128) src = static_cast<const float*>(lb) + static_cast<int64_t>(pr) * a.lat_stride + c * 4;
                else if (a.pe) src = static_cast<const float*>(a.pe) + static_cast<int64_t>(pr) * a.pe_stride + (c - 128) * 4;
                else src = static_cast<const float*>(lb) + static_cast<int64_t>(pr) * a.lat_stride + kR + (c - 128) * 4;
                v = __ldg(reinterpret_cast<const float4*>(src));
            }
            r[u] = v;
        }
    }
    __device__ __forceinline__ void commit(float* Cs, int tid) {
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + kThreads * u, key = idx / 144, c = idx - key * 144;
            *reinterpret_cast<float4*>(Cs + key * CS + c * 4) = r[u];
        }
    }
};

template <int CS> struct Loader<1, CS> {  // f16
    static constexpr int NU = 5;  // 16 * 72 uint4 / 256 threads (4.5)
    uint4 r[NU];
    __device__ __forceinline__ void issue(const DevArgs& a, const int* prow, int tid) {
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + kThreads * u;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (idx < kBN * 72) {
                const int key = idx / 72, c = idx - key * 72, pr = prow[key];
                if (pr >= 0) {
                    const __half* src;
                    if (c < 64) src = static_cast<const __half*>(a.lat) + static_cast<int64_t>(pr) * a.lat_stride + c * 8;
                    else if (a.pe) src = static_cast<const __half*>(a.pe) + static_cast<int64_t>(pr) * a.pe_stride + (c - 64) * 8;
                    else src = static_cast<const __half*>(a.lat) + static_cast<int64_t>(pr) * a.lat_stride + kR + (c - 64) * 8;
                    v = __ldg(reinterpret_cast<const uint4*>(src));
                }
            }
            r[u] = v;
        }
    }
    __device__ __forceinline__ void commit_raw(__half* Cs, int tid) {  // tensor-core path: keep the fp16 rows as they are
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + kThreads * u;
            if (idx < kBN * 72) {
                const int key = idx / 72, c = idx - key * 72;
                *reinterpret_cast<uint4*>(Cs + key * CS + c * 8) = r[u];
            }
        }
    }
    __device__ __forceinline__ void commit(float* Cs, int tid) {
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + kThreads * u;
            if (idx < kBN * 72) {
                const int key = idx / 72, c = idx - key * 72;
                const uint4 v = r[u];
                const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x)), f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y)),
                             f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z)), f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
                float4* dst = reinterpret_cast<float4*>(Cs + key * CS + c * 8);
                dst[0] = make_float4(f0.x, f0.y, f1.x, f1.y);
                dst[1] = make_float4(f2.x, f2.y, f3.x, f3.y);
            }
        }
    }
};

__device__ __forceinline__ float q8_at(uint32_t w, int i, float sc) { return static_cast<float>(static_cast<int8_t>((w >> (8 * i)) & 0xffu)) * sc; }

template <int CS> struct Loader<2, CS> {  // Q8_0 latent (int8 + f16 scale per 32) with f16 k_pe
    static constexpr int NU = 2;  // 16 keys * 24 units (16 q8 blocks + 8 pe uint4) / 256 threads (1.5)
    uint4 q0[NU], q1[NU];
    float sc[NU];
    __device__ __forceinline__ void issue(const DevArgs& a, const int* prow, int tid) {
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + kThreads * u;
            uint4 v0 = make_uint4(0, 0, 0, 0), v1 = v0;
            float s = 0.0f;
            if (idx < kBN * 24) {
                const int key = idx / 24, c = idx - key * 24, pr = prow[key];
                if (pr >= 0) {
                    if (c < 16) {
                        const int8_t* src = static_cast<const int8_t*>(a.lat) + static_cast<int64_t>(pr) * a.lat_stride + c * 32;
                        v0 = __ldg(reinterpret_cast<const uint4*>(src));
                        v1 = __ldg(reinterpret_cast<const uint4*>(src) + 1);
                        s = __half2float(__ldg(static_cast<const __half*>(a.scales) + static_cast<int64_t>(pr) * a.scale_stride + c));
                    } else {
                        v0 = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(a.pe) + static_cast<int64_t>(pr) * a.pe_stride + (c - 16) * 8));
                    }
                }
            }
            q0[u] = v0; q1[u] = v1; sc[u] = s;
        }
    }
    __device__ __forceinline__ void commit_half(__half* Cs, int tid) {  // one fp16 plane: value = fp16(int8 * scale)
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + kThreads * u;
            if (idx < kBN * 24) {
                const int key = idx / 24, c = idx - key * 24;
                if (c < 16) {
                    uint4* dst = reinterpret_cast<uint4*>(Cs + key * CS + c * 32);
                    const float s = sc[u];
                    const uint32_t w[8] = {q0[u].x, q0[u].y, q0[u].z, q0[u].w, q1[u].x, q1[u].y, q1[u].z, q1[u].w};
                    const __half2 s2 = __half2half2(__float2half_rn(s)), bias = __float2half2_rn(1152.0f);
                    auto dq2 = [&](uint32_t u, uint32_t sel) {   // two bytes of u (already + 128) -> half2 (x0 * s, x1 * s)
                        const uint32_t hb = __byte_perm(u, 0x64646464u, sel);   // 0x64 b1 0x64 b0: halves 1024 + b0, 1024 + b1
                        const __half2 v = __hsub2(*reinterpret_cast<const __half2*>(&hb), bias);
                        const __half2 r = __hmul2(v, s2);
                        return *reinterpret_cast<const uint32_t*>(&r);
                    };
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t x = w[2 * j] ^ 0x80808080u, y = w[2 * j + 1] ^ 0x80808080u;
                        uint4 o;
                        o.x = dq2(x, 0x5140u); o.y = dq2(x, 0x5342u);
                        o.z = dq2(y, 0x5140u); o.w = dq2(y, 0x5342u);
                        dst[j] = o;
                    }
                } else {
                    *reinterpret_cast<uint4*>(Cs + key * CS + kR + (c - 16) * 8) = q0[u];   // the rope key is fp16 already
                }
            }
        }
    }
    __device__ __forceinline__ void commit(float* Cs, int tid) {
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + kThreads * u;
            if (idx < kBN * 24) {
                const int key = idx / 24, c = idx - key * 24;
                if (c < 16) {
                    float4* dst = reinterpret_cast<float4*>(Cs + key * CS + c * 32);
                    const float s = sc[u];
                    const uint32_t w[8] = {q0[u].x, q0[u].y, q0[u].z, q0[u].w, q1[u].x, q1[u].y, q1[u].z, q1[u].w};
#pragma unroll
                    for (int i = 0; i < 8; ++i) dst[i] = make_float4(q8_at(w[i], 0, s), q8_at(w[i], 1, s), q8_at(w[i], 2, s), q8_at(w[i], 3, s));
                } else {
                    const uint4 v = q0[u];
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x)), f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y)),
                                 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z)), f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
                    float4* dst = reinterpret_cast<float4*>(Cs + key * CS + kR + (c - 16) * 8);
                    dst[0] = make_float4(f0.x, f0.y, f1.x, f1.y);
                    dst[1] = make_float4(f2.x, f2.y, f3.x, f3.y);
                }
            }
        }
    }
};

__device__ __forceinline__ float mla_fp4_e2m1(unsigned nib) {
    static constexpr float kLut[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
       -0.0f,-0.5f,-1.0f,-1.5f,-2.0f,-3.0f,-4.0f,-6.0f
    };
    return kLut[nib & 15u];
}

__device__ __forceinline__ float mla_ue4m3_decode(uint8_t raw) {
    const int e = (raw >> 3) & 0x0Fu, m = raw & 7;
    if (e == 0) return ldexpf(static_cast<float>(m), -9);
    if (e == 15 && m == 7) return 0.0f;
    return ldexpf(1.0f + static_cast<float>(m) / 8.0f, e - 7);
}

template <int CS> struct Loader<4, CS> {  // Q5_0 latent (ql[256] + qh[64] + f16 scales[16] = 352 B/row) with f16 k_pe
    static constexpr int NU = 2;
    uint4 ql[NU];
    uint32_t qh[NU];
    float sc[NU];
    __device__ __forceinline__ void issue(const DevArgs& a, const int* prow, int tid) {
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + kThreads * u;
            uint4 v = make_uint4(0, 0, 0, 0);
            uint32_t h = 0;
            float s = 0.0f;
            if (idx < kBN * 24) {
                const int key = idx / 24, c = idx - key * 24, pr = prow[key];
                if (pr >= 0) {
                    if (c < 16) {
                        const uint8_t* row = static_cast<const uint8_t*>(a.lat) + static_cast<int64_t>(pr) * a.lat_stride;
                        v = __ldg(reinterpret_cast<const uint4*>(row + c * 16));
                        h = __ldg(reinterpret_cast<const uint32_t*>(row + 256 + c * 4));
                        s = __half2float(__ldg(static_cast<const __half*>(a.scales) + static_cast<int64_t>(pr) * a.scale_stride + c));
                    } else {
                        v = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(a.pe) + static_cast<int64_t>(pr) * a.pe_stride + (c - 16) * 8));
                    }
                }
            }
            ql[u] = v; qh[u] = h; sc[u] = s;
        }
    }
    __device__ __forceinline__ void commit_half(__half* Cs, int tid) {
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + kThreads * u;
            if (idx < kBN * 24) {
                const int key = idx / 24, c = idx - key * 24;
                if (c < 16) {
                    __half2* dst = reinterpret_cast<__half2*>(Cs + key * CS + c * 32);
                    const float s = sc[u];
                    const uint32_t w[4] = {ql[u].x, ql[u].y, ql[u].z, ql[u].w};
                    const uint32_t hb = qh[u];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t word = w[j];
#pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const uint32_t byte = (word >> (8 * b)) & 0xFFu;
                            const int i0 = 8 * j + 2 * b;
                            const int q0 = static_cast<int>((byte & 0x0Fu) | (((hb >> i0) & 1u) << 4)) - 16;
                            const int q1 = static_cast<int>((byte >> 4) | (((hb >> (i0 + 1)) & 1u) << 4)) - 16;
                            dst[4 * j + b] = __floats2half2_rn(static_cast<float>(q0) * s, static_cast<float>(q1) * s);
                        }
                    }
                } else {
                    *reinterpret_cast<uint4*>(Cs + key * CS + kR + (c - 16) * 8) = ql[u];
                }
            }
        }
    }
    __device__ __forceinline__ void commit(float* Cs, int tid) {
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + kThreads * u;
            if (idx < kBN * 24) {
                const int key = idx / 24, c = idx - key * 24;
                if (c < 16) {
                    float* dst = Cs + key * CS + c * 32;
                    const float s = sc[u];
                    const uint32_t w[4] = {ql[u].x, ql[u].y, ql[u].z, ql[u].w};
                    const uint32_t hb = qh[u];
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t word = w[j];
#pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const uint32_t byte = (word >> (8 * b)) & 0xFFu;
                            const int i0 = 8 * j + 2 * b;
                            const int q0 = static_cast<int>((byte & 0x0Fu) | (((hb >> i0) & 1u) << 4)) - 16;
                            const int q1 = static_cast<int>((byte >> 4) | (((hb >> (i0 + 1)) & 1u) << 4)) - 16;
                            dst[i0] = static_cast<float>(q0) * s;
                            dst[i0 + 1] = static_cast<float>(q1) * s;
                        }
                    }
                } else {
                    const uint4 v = ql[u];
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x)), f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y)),
                                 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z)), f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
                    float4* dst = reinterpret_cast<float4*>(Cs + key * CS + kR + (c - 16) * 8);
                    dst[0] = make_float4(f0.x, f0.y, f1.x, f1.y);
                    dst[1] = make_float4(f2.x, f2.y, f3.x, f3.y);
                }
            }
        }
    }
};

template <int CS> struct Loader<5, CS> {  // Q4_0 latent (qs[256] + f16 scales[16] = 288 B/row) with f16 k_pe
    static constexpr int NU = 2;
    uint4 qs[NU];
    float sc[NU];
    __device__ __forceinline__ void issue(const DevArgs& a, const int* prow, int tid) {
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + kThreads * u;
            uint4 v = make_uint4(0, 0, 0, 0);
            float s = 0.0f;
            if (idx < kBN * 24) {
                const int key = idx / 24, c = idx - key * 24, pr = prow[key];
                if (pr >= 0) {
                    if (c < 16) {
                        const uint8_t* row = static_cast<const uint8_t*>(a.lat) + static_cast<int64_t>(pr) * a.lat_stride;
                        v = __ldg(reinterpret_cast<const uint4*>(row + c * 16));
                        s = __half2float(__ldg(static_cast<const __half*>(a.scales) + static_cast<int64_t>(pr) * a.scale_stride + c));
                    } else {
                        v = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(a.pe) + static_cast<int64_t>(pr) * a.pe_stride + (c - 16) * 8));
                    }
                }
            }
            qs[u] = v; sc[u] = s;
        }
    }
    __device__ __forceinline__ void commit_half(__half* Cs, int tid) {
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + kThreads * u;
            if (idx < kBN * 24) {
                const int key = idx / 24, c = idx - key * 24;
                if (c < 16) {
                    __half2* dst = reinterpret_cast<__half2*>(Cs + key * CS + c * 32);
                    const float s = sc[u];
                    const uint32_t w[4] = {qs[u].x, qs[u].y, qs[u].z, qs[u].w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t word = w[j];
#pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const uint32_t byte = (word >> (8 * b)) & 0xFFu;
                            const int q0 = static_cast<int>(byte & 0x0Fu) - 8;
                            const int q1 = static_cast<int>(byte >> 4) - 8;
                            dst[4 * j + b] = __floats2half2_rn(static_cast<float>(q0) * s, static_cast<float>(q1) * s);
                        }
                    }
                } else {
                    *reinterpret_cast<uint4*>(Cs + key * CS + kR + (c - 16) * 8) = qs[u];
                }
            }
        }
    }
    __device__ __forceinline__ void commit(float* Cs, int tid) {
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + kThreads * u;
            if (idx < kBN * 24) {
                const int key = idx / 24, c = idx - key * 24;
                if (c < 16) {
                    float* dst = Cs + key * CS + c * 32;
                    const float s = sc[u];
                    const uint32_t w[4] = {qs[u].x, qs[u].y, qs[u].z, qs[u].w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t word = w[j];
#pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const uint32_t byte = (word >> (8 * b)) & 0xFFu;
                            const int i0 = 8 * j + 2 * b;
                            dst[i0] = static_cast<float>(static_cast<int>(byte & 0x0Fu) - 8) * s;
                            dst[i0 + 1] = static_cast<float>(static_cast<int>(byte >> 4) - 8) * s;
                        }
                    }
                } else {
                    const uint4 v = qs[u];
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x)), f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y)),
                                 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z)), f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
                    float4* dst = reinterpret_cast<float4*>(Cs + key * CS + kR + (c - 16) * 8);
                    dst[0] = make_float4(f0.x, f0.y, f1.x, f1.y);
                    dst[1] = make_float4(f2.x, f2.y, f3.x, f3.y);
                }
            }
        }
    }
};

template <int CS> struct Loader<6, CS> {  // NVFP4 latent (qs[256] + ue4m3 scales[32] = 288 B/row) with f16 k_pe
    static constexpr int NU = 2;
    uint4 qs[NU];
    float sc0[NU], sc1[NU];
    __device__ __forceinline__ void issue(const DevArgs& a, const int* prow, int tid) {
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + kThreads * u;
            uint4 v = make_uint4(0, 0, 0, 0);
            float s0 = 0.0f, s1 = 0.0f;
            if (idx < kBN * 24) {
                const int key = idx / 24, c = idx - key * 24, pr = prow[key];
                if (pr >= 0) {
                    if (c < 16) {
                        const uint8_t* row = static_cast<const uint8_t*>(a.lat) + static_cast<int64_t>(pr) * a.lat_stride;
                        v = __ldg(reinterpret_cast<const uint4*>(row + c * 16));
                        const uint16_t sp = __ldg(static_cast<const uint16_t*>(a.scales) + static_cast<int64_t>(pr) * a.scale_stride + c);
                        s0 = mla_ue4m3_decode(static_cast<uint8_t>(sp & 0xFFu));
                        s1 = mla_ue4m3_decode(static_cast<uint8_t>(sp >> 8));
                    } else {
                        v = __ldg(reinterpret_cast<const uint4*>(static_cast<const __half*>(a.pe) + static_cast<int64_t>(pr) * a.pe_stride + (c - 16) * 8));
                    }
                }
            }
            qs[u] = v; sc0[u] = s0; sc1[u] = s1;
        }
    }
    __device__ __forceinline__ void commit_half(__half* Cs, int tid) {
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + kThreads * u;
            if (idx < kBN * 24) {
                const int key = idx / 24, c = idx - key * 24;
                if (c < 16) {
                    __half2* dst = reinterpret_cast<__half2*>(Cs + key * CS + c * 32);
                    const uint32_t w[4] = {qs[u].x, qs[u].y, qs[u].z, qs[u].w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float s = (j < 2) ? sc0[u] : sc1[u];
                        const uint32_t word = w[j];
#pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const uint32_t byte = (word >> (8 * b)) & 0xFFu;
                            dst[4 * j + b] = __floats2half2_rn(mla_fp4_e2m1(byte & 0x0Fu) * s, mla_fp4_e2m1(byte >> 4) * s);
                        }
                    }
                } else {
                    *reinterpret_cast<uint4*>(Cs + key * CS + kR + (c - 16) * 8) = qs[u];
                }
            }
        }
    }
    __device__ __forceinline__ void commit(float* Cs, int tid) {
#pragma unroll
        for (int u = 0; u < NU; ++u) {
            const int idx = tid + kThreads * u;
            if (idx < kBN * 24) {
                const int key = idx / 24, c = idx - key * 24;
                if (c < 16) {
                    float* dst = Cs + key * CS + c * 32;
                    const uint32_t w[4] = {qs[u].x, qs[u].y, qs[u].z, qs[u].w};
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float s = (j < 2) ? sc0[u] : sc1[u];
                        const uint32_t word = w[j];
#pragma unroll
                        for (int b = 0; b < 4; ++b) {
                            const uint32_t byte = (word >> (8 * b)) & 0xFFu;
                            const int i0 = 8 * j + 2 * b;
                            dst[i0] = mla_fp4_e2m1(byte & 0x0Fu) * s;
                            dst[i0 + 1] = mla_fp4_e2m1(byte >> 4) * s;
                        }
                    }
                } else {
                    const uint4 v = qs[u];
                    const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&v.x)), f1 = __half22float2(*reinterpret_cast<const __half2*>(&v.y)),
                                 f2 = __half22float2(*reinterpret_cast<const __half2*>(&v.z)), f3 = __half22float2(*reinterpret_cast<const __half2*>(&v.w));
                    float4* dst = reinterpret_cast<float4*>(Cs + key * CS + kR + (c - 16) * 8);
                    dst[0] = make_float4(f0.x, f0.y, f1.x, f1.y);
                    dst[1] = make_float4(f2.x, f2.y, f3.x, f3.y);
                }
            }
        }
    }
};

// ---------------------------------------------------------------------------------------------------------------- the fast fp32 kernel
constexpr size_t fast_smem_bytes(int rm) {
    return (static_cast<size_t>(rm) * kW + static_cast<size_t>(kBN) * kW + static_cast<size_t>(rm) * kBN * 2 + rm) * 4 + 2 * kBN * 4 + 20 + kPreCap * 4;
}

template <int RM, int SR, int CT>
__global__ void __launch_bounds__(kThreads) mla_fast_kernel(const DevArgs a) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    float* Qs = reinterpret_cast<float*>(smem_raw);   // [RM][kW]
    float* Cs = Qs + RM * kW;                         // [16][kW]
    float* Ss = Cs + kBN * kW;                        // [RM][16] scores; reused at the end for (l, m)
    float* Ps = Ss + RM * kBN;                        // [16][RM] probabilities
    float* Corr = Ps + kBN * RM;                      // [RM]
    int* Prow = reinterpret_cast<int*>(Corr + RM);    // [2][16]
    int* Pany = Prow + 2 * kBN;                       // [2] does the tile have a visible row
    int* Pnext = Pany + 2;                            // [3] next tile index of the two buffers, [2] the first tile
    int* PreRow = Pnext + 3;                          // [kPreCap] pre-resolved rows of the whole block
    constexpr int RP = RM / 4;                        // rows per thread in the PV phase
    constexpr int NV = SR * 4;                        // values per lane in the score phase

    pdl_wait();
    const int t = blockIdx.x, hb = blockIdx.y, s = blockIdx.z;   // token fastest: the blocks of a verify batch that read the same chunk of the cache are neighbours in the launch order and share it through L2
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int h0 = hb * RM;
    const int nkv = n_kv_of(a, t);
    const int qpos = a.q_pos ? __ldg(a.q_pos + t) : 0;
    // chunk s owns the key units s, s + n_split, s + 2 n_split, ... of kUnit slots each (round-robin: every chunk has work whatever the real length)
    const int end = a.sel ? min(a.n_sel, a.max_idx) : min(nkv, a.max_idx);
    const int stride_units = a.nsplit;
    auto tile_start = [&](int tau) { return (s + (tau / (kUnit / kBN)) * stride_units) * kUnit + (tau % (kUnit / kBN)) * kBN; };
    const bool nonempty = tile_start(0) < end;
    // rows of every tile of this block, resolved once up front when that needs global loads and the table fits
    const int units_total = (end + kUnit - 1) / kUnit;
    const int n_blk_units = units_total > s ? (units_total - s + a.nsplit - 1) / a.nsplit : 0;
    const bool pre_ok = (a.kv_pos || a.sel || a.sel_mask || a.page_table) && n_blk_units * kUnit <= kPreCap;
    auto rowv = [&](int idx) -> int {
        if (idx >= end) return -1;
        if (!pre_ok) return resolve_row(a, t, nkv, qpos, idx, end);
        return PreRow[(((idx >> 6) - s) / a.nsplit) * kUnit + (idx & (kUnit - 1))];
    };

    float acc[RP][8];
#pragma unroll
    for (int r = 0; r < RP; ++r)
#pragma unroll
        for (int e = 0; e < 8; ++e) acc[r][e] = 0.0f;
    float m_run = neg_inf(), l_run = 0.0f;

    if (nonempty) {
        // queries -> smem
        for (int idx = tid; idx < RM * (kW / 4); idx += kThreads) {
            const int r = idx / (kW / 4), c = idx - r * (kW / 4), h = h0 + r;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (h < a.H) {
                const float* src = c < 128 ? a.q_abs + t * a.qa_tok + static_cast<int64_t>(h) * a.qa_head + c * 4
                                            : a.q_rope + t * a.qr_tok + static_cast<int64_t>(h) * a.qr_head + (c - 128) * 4;
                v = *reinterpret_cast<const float4*>(src);
            }
            *reinterpret_cast<float4*>(Qs + r * kW + c * 4) = v;
        }
        if (pre_ok) {
            for (int e = tid; e < n_blk_units * kUnit; e += kThreads)
                PreRow[e] = resolve_row(a, t, nkv, qpos, (s + (e >> 6) * a.nsplit) * kUnit + (e & (kUnit - 1)), end);
            __syncthreads();
        }
        if (tid < 32) {
            int tau0 = 0;
            while ((tau0 & 3) == 0 && tile_start(tau0) < end && !unit_any_f(a, rowv, tile_start(tau0), tid)) tau0 += 4;
            const int pr = tid < kBN ? rowv(tile_start(tau0) + tid) : -1;
            if (tid < kBN) Prow[tid] = pr;
            const unsigned any = __ballot_sync(0xffffffffu, pr >= 0);
            if (tid == 0) { Pany[0] = any != 0u ? 1 : 0; Pnext[2] = tau0; }
        }
        __syncthreads();
    }
    Loader<CT> ld;
    if constexpr (CT == 0) ld.old_below = a.lat_old ? max(0, nkv - a.recent) : 0;
    if (nonempty) {
        ld.issue(a, Prow, tid);
        ld.commit(Cs, tid);
    }

    const int tau_first = nonempty ? Pnext[2] : 0;
    int buf = 0;
    for (int tau = tau_first; tile_start(tau) < end; buf ^= 1) {
        if (tid < 32) {   // warp 0 finds the next tile that has a visible slot (jumping over invisible units) and resolves its rows
            int tn = tau + 1;
            while ((tn & 3) == 0 && tile_start(tn) < end && !unit_any_f(a, rowv, tile_start(tn), tid)) tn += 4;
            const int jn = tile_start(tn);
            if (jn < end) {
                const int pr = tid < kBN ? rowv(jn + tid) : -1;
                if (tid < kBN) Prow[(buf ^ 1) * kBN + tid] = pr;
                const unsigned any = __ballot_sync(0xffffffffu, pr >= 0);
                if (tid == 0) Pany[buf ^ 1] = any != 0u ? 1 : 0;
            }
            if (tid == 0) Pnext[buf ^ 1] = tn;
        }
        __syncthreads();  // A: Cs holds this tile, Prow of the next tile is visible
        const int tau_nx = Pnext[buf ^ 1];
        const bool has_next = tile_start(tau_nx) < end;
        const bool cur_valid = Pany[buf] != 0, nxt_valid = has_next && Pany[buf ^ 1] != 0;
        if (nxt_valid) ld.issue(a, Prow + (buf ^ 1) * kBN, tid);

        if (cur_valid) {
        // ---- scores: warp w -> rows [rgi*SR, +SR) x keys [kgi*4, +4); lanes split the 576-wide dot
        {
            const int rgi = w >> 2, kgi = w & 3;
            float v[NV];
#pragma unroll
            for (int i = 0; i < NV; ++i) v[i] = 0.0f;
            const float* qp = Qs + rgi * SR * kW;
            const float* cp = Cs + kgi * 4 * kW;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int k = 4 * lane + 128 * i;
                float4 qv[SR], cv[4];
#pragma unroll
                for (int r = 0; r < SR; ++r) qv[r] = *reinterpret_cast<const float4*>(qp + r * kW + k);
#pragma unroll
                for (int c = 0; c < 4; ++c) cv[c] = *reinterpret_cast<const float4*>(cp + c * kW + k);
#pragma unroll
                for (int r = 0; r < SR; ++r)
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        float x = v[r * 4 + c];
                        x = fmaf(qv[r].x, cv[c].x, x);
                        x = fmaf(qv[r].y, cv[c].y, x);
                        x = fmaf(qv[r].z, cv[c].z, x);
                        x = fmaf(qv[r].w, cv[c].w, x);
                        v[r * 4 + c] = x;
                    }
            }
            {
                float2 qv[SR], cv[4];
#pragma unroll
                for (int r = 0; r < SR; ++r) qv[r] = *reinterpret_cast<const float2*>(qp + r * kW + kR + 2 * lane);
#pragma unroll
                for (int c = 0; c < 4; ++c) cv[c] = *reinterpret_cast<const float2*>(cp + c * kW + kR + 2 * lane);
#pragma unroll
                for (int r = 0; r < SR; ++r)
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        float x = v[r * 4 + c];
                        x = fmaf(qv[r].x, cv[c].x, x);
                        x = fmaf(qv[r].y, cv[c].y, x);
                        v[r * 4 + c] = x;
                    }
            }
            Rs<NV, 16>::run(v, lane);
            int row_l, key_l;
            bool writer;
            if (NV == 32) { row_l = lane >> 2; key_l = lane & 3; writer = true; }
            else { row_l = lane >> 3; key_l = (lane >> 1) & 3; writer = (lane & 1) == 0; }
            if (writer) {
                const int key = kgi * 4 + key_l;
                Ss[(rgi * SR + row_l) * kBN + key] = Prow[buf * kBN + key] >= 0 ? v[0] * a.scale : neg_inf();
            }
        }
        __syncthreads();  // B

        // ---- online softmax: thread -> (row, key)
        if (tid < RM * kBN) {
            const int row = tid >> 4, key = tid & 15;
            const float sv = Ss[row * kBN + key];
            float cm = sv;
#pragma unroll
            for (int mk = 8; mk >= 1; mk >>= 1) cm = fmaxf(cm, __shfl_xor_sync(0xffffffffu, cm, mk));
            const float mn = fmaxf(m_run, cm);
            float p, corr;
            if (mn == neg_inf()) { p = 0.0f; corr = 1.0f; }
            else {
                p = (sv == neg_inf()) ? 0.0f : expf(sv - mn);
                corr = (m_run == neg_inf()) ? 0.0f : expf(m_run - mn);
            }
            float ps = p;
#pragma unroll
            for (int mk = 8; mk >= 1; mk >>= 1) ps += __shfl_xor_sync(0xffffffffu, ps, mk);
            l_run = l_run * corr + ps;
            m_run = mn;
            Ps[key * RM + row] = p;
            if (key == 0) Corr[row] = corr;
        }
        __syncthreads();  // C

        // ---- O += P C : thread -> RP rows x 8 columns
        {
            const int rg = tid >> 6;
            const int c0 = lane * 4 + (w & 1) * 128, c1 = c0 + 256;
#pragma unroll
            for (int r = 0; r < RP; ++r) {
                const float cr = Corr[rg * RP + r];
#pragma unroll
                for (int e = 0; e < 8; ++e) acc[r][e] *= cr;
            }
#pragma unroll
            for (int key = 0; key < kBN; ++key) {
                float p[RP];
                if (RP == 4) {
                    const float4 pv = *reinterpret_cast<const float4*>(Ps + key * RM + rg * RP);
                    p[0] = pv.x; p[1] = pv.y; p[2] = pv.z; p[3] = pv.w;
                } else {
                    const float2 pv = *reinterpret_cast<const float2*>(Ps + key * RM + rg * RP);
                    p[0] = pv.x; p[1] = pv.y;
                }
                const float4 x = *reinterpret_cast<const float4*>(Cs + key * kW + c0);
                const float4 y = *reinterpret_cast<const float4*>(Cs + key * kW + c1);
#pragma unroll
                for (int r = 0; r < RP; ++r) {
                    acc[r][0] = fmaf(p[r], x.x, acc[r][0]);
                    acc[r][1] = fmaf(p[r], x.y, acc[r][1]);
                    acc[r][2] = fmaf(p[r], x.z, acc[r][2]);
                    acc[r][3] = fmaf(p[r], x.w, acc[r][3]);
                    acc[r][4] = fmaf(p[r], y.x, acc[r][4]);
                    acc[r][5] = fmaf(p[r], y.y, acc[r][5]);
                    acc[r][6] = fmaf(p[r], y.z, acc[r][6]);
                    acc[r][7] = fmaf(p[r], y.w, acc[r][7]);
                }
            }
        }
        }
        __syncthreads();  // D
        if (nxt_valid) ld.commit(Cs, tid);
        tau = tau_nx;
    }

    // ---- epilogue
    __syncthreads();
    if (tid < RM * kBN && (tid & 15) == 0) {
        Ss[tid >> 4] = l_run;
        Ss[RM + (tid >> 4)] = m_run;
    }
    __syncthreads();
    {
        const int rg = tid >> 6;
        const int c0 = lane * 4 + (w & 1) * 128, c1 = c0 + 256;
#pragma unroll
        for (int r = 0; r < RP; ++r) {
            const int row = rg * RP + r, h = h0 + row;
            if (h >= a.H) continue;
            const float l = Ss[row], m = Ss[RM + row];
            if (a.direct) {
                const float mult = final_mult(m, l, a.sinks, h);
                float* o = a.out + t * a.out_tok + static_cast<int64_t>(h) * a.out_head;
                *reinterpret_cast<float4*>(o + c0) = make_float4(acc[r][0] * mult, acc[r][1] * mult, acc[r][2] * mult, acc[r][3] * mult);
                *reinterpret_cast<float4*>(o + c1) = make_float4(acc[r][4] * mult, acc[r][5] * mult, acc[r][6] * mult, acc[r][7] * mult);
            } else {
                const int64_t base = (static_cast<int64_t>(h) * a.T + t) * a.nsplit + s;
                float* o = a.part + base * kR;
                if (nonempty || a.zero_empty) {
                    *reinterpret_cast<float4*>(o + c0) = make_float4(acc[r][0], acc[r][1], acc[r][2], acc[r][3]);
                    *reinterpret_cast<float4*>(o + c1) = make_float4(acc[r][4], acc[r][5], acc[r][6], acc[r][7]);
                }
                if (c0 == 0) { a.pmd[base * 2] = m; a.pmd[base * 2 + 1] = l; }
            }
        }
    }
}

