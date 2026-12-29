// mla: part of the mla_latent_attn monolith: the latent and pe load helpers, the generic and merge kernels, the DevInfo env cache, the Variant/Resolved/Chosen types with the choose and prepare env logic and the launch templates with the anonymous namespace close (monolith lines 571-971)
// mla_latent_attn_kernels.cuh - part of the mla_latent_attn monolith: the latent and pe load helpers, the generic and merge kernels, the DevInfo env cache, the Variant/Resolved/Chosen types with the choose and prepare env logic and the launch templates with the anonymous namespace close (monolith lines 571-971)

#pragma once


// ---------------------------------------------------------------------------------------------------------------- generic kernel
__device__ __forceinline__ float ld_lat(const DevArgs& a, int64_t pr, int i) {
    if (a.type == 0) return __ldg(static_cast<const float*>(a.lat) + pr * a.lat_stride + i);
    if (a.type == 1) return __half2float(__ldg(static_cast<const __half*>(a.lat) + pr * a.lat_stride + i));
    return static_cast<float>(__ldg(static_cast<const int8_t*>(a.lat) + pr * a.lat_stride + i)) *
           __half2float(__ldg(static_cast<const __half*>(a.scales) + pr * a.scale_stride + (i >> 5)));
}
__device__ __forceinline__ float ld_pe(const DevArgs& a, int64_t pr, int i) {
    if (a.pe) {
        if (a.type == 0) return __ldg(static_cast<const float*>(a.pe) + pr * a.pe_stride + i);
        return __half2float(__ldg(static_cast<const __half*>(a.pe) + pr * a.pe_stride + i));
    }
    if (a.type == 0) return __ldg(static_cast<const float*>(a.lat) + pr * a.lat_stride + a.R + i);
    return __half2float(__ldg(static_cast<const __half*>(a.lat) + pr * a.lat_stride + a.R + i));
}

template <int NC>
__global__ void __launch_bounds__(kThreads) mla_generic_kernel(const DevArgs a) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    const int R = a.R, P = a.P;
    float* qs = reinterpret_cast<float*>(smem_raw);       // [R + P]
    float* wacc = qs + R + P;                              // [8][R]
    float* wml = wacc + 8 * R;                             // [8][2]
    pdl_wait();
    const int h = blockIdx.x, s = blockIdx.y, t = blockIdx.z;
    const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
    const int nkv = n_kv_of(a, t);
    const int qpos = a.q_pos ? __ldg(a.q_pos + t) : 0;
    const int end_idx = a.sel ? min(a.n_sel, a.max_idx) : min(nkv, a.max_idx);
    for (int i = tid; i < R; i += kThreads) qs[i] = a.q_abs[t * a.qa_tok + static_cast<int64_t>(h) * a.qa_head + i];
    for (int i = tid; i < P; i += kThreads) qs[R + i] = a.q_rope[t * a.qr_tok + static_cast<int64_t>(h) * a.qr_head + i];
    __syncthreads();
    float m = neg_inf(), l = 0.0f, acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;
    for (int u = s; u * kUnit < end_idx; u += a.nsplit)
    for (int idx = u * kUnit + w; idx < min(u * kUnit + kUnit, end_idx); idx += 8) {
        const int pr = resolve_row(a, t, nkv, qpos, idx, end_idx);
        if (pr < 0) continue;
        float cv[NC];
        float sc = 0.0f;
#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const int i = lane + 32 * c;
            cv[c] = i < R ? ld_lat(a, pr, i) : 0.0f;
            sc = fmaf(qs[i < R ? i : 0], cv[c], sc);  // padded lanes have cv == 0
        }
        for (int i = lane; i < P; i += 32) sc = fmaf(qs[R + i], ld_pe(a, pr, i), sc);
#pragma unroll
        for (int mk = 16; mk >= 1; mk >>= 1) sc += __shfl_xor_sync(0xffffffffu, sc, mk);
        sc *= a.scale;
        const float mn = fmaxf(m, sc);
        const float corr = (m == neg_inf()) ? 0.0f : expf(m - mn);
        const float p = expf(sc - mn);
        l = l * corr + p;
        m = mn;
#pragma unroll
        for (int c = 0; c < NC; ++c) acc[c] = fmaf(p, cv[c], acc[c] * corr);
    }
#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const int i = lane + 32 * c;
        if (i < R) wacc[w * R + i] = acc[c];
    }
    if (lane == 0) { wml[2 * w] = m; wml[2 * w + 1] = l; }
    __syncthreads();
    float M = neg_inf();
    for (int k = 0; k < 8; ++k) M = fmaxf(M, wml[2 * k]);
    float f[8], L = 0.0f;
    for (int k = 0; k < 8; ++k) { f[k] = (wml[2 * k] == neg_inf()) ? 0.0f : expf(wml[2 * k] - M); L += f[k] * wml[2 * k + 1]; }
    const float mult = a.direct ? final_mult(M, L, a.sinks, h) : 1.0f;
    const int64_t base = (static_cast<int64_t>(h) * a.T + t) * a.nsplit + s;
    for (int i = tid; i < R; i += kThreads) {
        float o = 0.0f;
        for (int k = 0; k < 8; ++k) o = fmaf(f[k], wacc[k * R + i], o);
        if (a.direct) a.out[t * a.out_tok + static_cast<int64_t>(h) * a.out_head + i] = o * mult;
        else a.part[base * R + i] = o;
    }
    if (!a.direct && tid == 0) { a.pmd[base * 2] = M; a.pmd[base * 2 + 1] = L; }
}

// ---------------------------------------------------------------------------------------------------------------- merge
__global__ void __launch_bounds__(128) mla_merge_kernel(const DevArgs a) {
    __shared__ float wsh[kMaxSplit], lsh[kMaxSplit];
    pdl_wait();
    const int row = blockIdx.x, h = row / a.T, t = row - h * a.T, tid = threadIdx.x;
    const int ns = a.nsplit;
    const int64_t base = static_cast<int64_t>(row) * ns;
    float M = neg_inf();
    for (int k = 0; k < ns; ++k) M = fmaxf(M, __ldg(a.pmd + (base + k) * 2));
    float sk = neg_inf();
    if (a.sinks) { sk = __ldg(a.sinks + h); M = fmaxf(M, sk); }
    for (int k = tid; k < ns; k += 128) {
        const float mk = __ldg(a.pmd + (base + k) * 2);
        wsh[k] = (mk == neg_inf()) ? 0.0f : expf(mk - M);
        lsh[k] = __ldg(a.pmd + (base + k) * 2 + 1);
    }
    __syncthreads();
    float L = (a.sinks && sk != neg_inf()) ? expf(sk - M) : 0.0f;
    for (int k = 0; k < ns; ++k) L += wsh[k] * lsh[k];
    const float inv = L > 0.0f ? 1.0f / L : 0.0f;
    for (int i = tid * 4; i < a.R; i += 128 * 4) {
        float4 o = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll 4
        for (int k = 0; k < ns; ++k) {
            const float wk = wsh[k];
            if (wk == 0.0f) continue;  // an empty chunk contributes nothing (its partial may not even have been written)
            const float4 v = __ldg(reinterpret_cast<const float4*>(a.part + (base + k) * a.R + i));
            o.x = fmaf(wk, v.x, o.x); o.y = fmaf(wk, v.y, o.y); o.z = fmaf(wk, v.z, o.z); o.w = fmaf(wk, v.w, o.w);
        }
        float* dst = a.out + t * a.out_tok + static_cast<int64_t>(h) * a.out_head + i;
        dst[0] = o.x * inv; dst[1] = o.y * inv; dst[2] = o.z * inv; dst[3] = o.w * inv;
    }
}

// ---------------------------------------------------------------------------------------------------------------- host side
struct DevInfo { bool init = false; int sm = 0, cc = 0, smem_optin = 0; };
DevInfo& dev_info() {
    static DevInfo infos[32];
    static std::mutex mu;
    int dev = 0;
    cudaGetDevice(&dev);
    if (dev < 0 || dev >= 32) dev = 0;
    std::lock_guard<std::mutex> lk(mu);
    DevInfo& d = infos[dev];
    if (!d.init) {
        int sm = 0, maj = 0, mnr = 0, so = 0;
        cudaDeviceGetAttribute(&sm, cudaDevAttrMultiProcessorCount, dev);
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev);
        cudaDeviceGetAttribute(&so, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev);
        d.sm = sm; d.cc = maj * 10 + mnr; d.smem_optin = so; d.init = true;
    }
    return d;
}

#if defined(STRATA_USE_HIP)
constexpr bool kTcCompiled = false;   // the mma.sync kernels are PTX: not built for AMD, the scalar fp32 kernels serve every precision
#else
constexpr bool kTcCompiled = true;
#endif
enum Variant { kVarFast16 = 1, kVarFast8 = 2, kVarGeneric = 3, kVarTcFast = 4, kVarTcSplit = 5, kVarWmma = 6 };

bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

bool fast_ok(const MlaLatentArgs& a, int64_t lat_stride, int64_t pe_stride) {
    if (a.R != kR || a.P != kP) return false;
    if (!aligned16(a.q_abs) || !aligned16(a.q_rope) || !aligned16(a.out) || (a.qa_tok | a.qa_head | a.qr_tok | a.qr_head | a.out_tok | a.out_head) & 3) return false;
    if (a.part && (!aligned16(a.part))) return false;
    const size_t es = a.type == MlaCacheType::kF32 ? 4 : a.type == MlaCacheType::kF16 ? 2 : 1;
    if (!aligned16(a.lat) || (static_cast<size_t>(lat_stride) * es) & 15) return false;
    if (a.pe && (!aligned16(a.pe) || (static_cast<size_t>(pe_stride) * (a.type == MlaCacheType::kF32 ? 4 : 2)) & 15)) return false;
    const bool is_quant = a.type == MlaCacheType::kQ8_0 || a.type == MlaCacheType::kQ5_0 ||
                          a.type == MlaCacheType::kQ4_0 || a.type == MlaCacheType::kNvfp4;
    if (is_quant && (!a.pe || !a.lat_scales)) return false;
    // the fused row of an interleaved cache has P values right after R: 16 B alignment of that row start is covered by lat_stride % 16 B
    return true;
}

struct Resolved { int64_t lat_stride, scale_stride, pe_stride; };

Resolved resolve_strides(const MlaLatentArgs& a) {
    Resolved r;
    r.lat_stride = a.lat_stride ? a.lat_stride : (a.pe ? a.R : a.R + a.P);
    r.scale_stride = a.scale_stride ? a.scale_stride : a.R / 32;
    r.pe_stride = a.pe_stride ? a.pe_stride : a.P;
    return r;
}

cudaError_t validate(const MlaLatentArgs& a) {
    if (a.n_head <= 0 || a.n_tok <= 0 || a.R <= 0 || a.P < 0 || a.R % 4 || a.R > 1024) return cudaErrorInvalidValue;
    if (!a.q_abs || !a.q_rope || !a.lat) return cudaErrorInvalidValue;
    const bool is_quant = a.type == MlaCacheType::kQ8_0 || a.type == MlaCacheType::kQ5_0 ||
                          a.type == MlaCacheType::kQ4_0 || a.type == MlaCacheType::kNvfp4;
    if (is_quant && (!a.pe || !a.lat_scales || a.R % 32)) return cudaErrorInvalidValue;
    if (a.type == MlaCacheType::kF16x2) {   // the WMMA kernel: AMD only, R = 512, P = 64, interleaved k_pe, dense visibility, 16 B aligned rows
#if !defined(STRATA_USE_HIP)
        return cudaErrorInvalidValue;
#endif
        if (a.R != 512 || a.P != 64 || a.pe || a.kv_pos || a.sel || a.sel_mask || a.page_table || a.lat_stride != 1152 || (reinterpret_cast<uintptr_t>(a.lat) & 15u)) return cudaErrorInvalidValue;
    }
    if (a.page_table && a.page_size <= 0) return cudaErrorInvalidValue;
    if ((a.kv_pos || a.n_kv_cap_by_qpos) && !a.q_pos) return cudaErrorInvalidValue;
    if (a.sel_mask && a.mask_words <= 0) return cudaErrorInvalidValue;
    if (a.sel ? a.n_sel <= 0 : a.max_kv <= 0) return cudaErrorInvalidValue;
    if (a.n_tok > 65535) return cudaErrorInvalidValue;
    return cudaSuccess;
}

int ceil_div(int a, int b) { return (a + b - 1) / b; }

struct Chosen { int variant, rm, n_split, split_len; };

bool mma_allowed(const MlaLatentArgs& a) {
    static const bool env_off = [] { const char* e = std::getenv("STRATA_MLA_MMA"); return e && e[0] == '0'; }();
    return a.allow_mma && !env_off;
}

// what kAuto does on this device / cache type (filled in from the measurements, see MLA-KERNEL.md)
// fp32 caches stay on the scalar fp32 path (the accuracy reference; the split tensor-core path is only ~1.3x faster on the cards measured).  fp16 / Q8_0
// caches carry their own rounding, so the split tensor-core path (about fp32 accuracy of the products) is the default there.
bool tc_by_default(const MlaLatentArgs& a, const DevInfo& d) { return d.cc >= 80 && a.type != MlaCacheType::kF32; }

// Single-plane tensor-core kernel: `resident` blocks run at once (2 per SM for the 16-head tile, 1 for the 32-head tile).  A block with n chunks does ceil(units / n) units of 64 slots
// plus a fixed cost (loading its queries, the prologue: about 0.8 of a unit); a call takes waves(n) block times, and every extra chunk adds merge traffic (0.05 of a unit).
int pick_splits_tc(long tiles, long resident, int units, int cap) {
    const int hi = units < cap ? units : cap;
    int best = 1;
    double best_cost = 1e30;
    for (int n = 1; n <= hi; ++n) {
        const long waves = (tiles * n + resident - 1) / resident;
        const double per_block = 0.8 + static_cast<double>((units + n - 1) / n);
        const double cost = static_cast<double>(waves) * per_block + 0.05 * n;
        if (cost < best_cost) { best_cost = cost; best = n; }
    }
    return best;
}

Chosen choose(const MlaLatentArgs& a) {
    const DevInfo& d = dev_info();
    const Resolved rs = resolve_strides(a);
    Chosen c{kVarGeneric, 1, 1, 16};
    if (a.type == MlaCacheType::kF16x2) { c.variant = kVarWmma; c.rm = 16; }
    else if (fast_ok(a, rs.lat_stride, rs.pe_stride) && d.cc >= 61) {
        if (d.smem_optin >= static_cast<int>(fast_smem_bytes(16))) { c.variant = kVarFast16; c.rm = 16; }
        else if (d.smem_optin >= static_cast<int>(fast_smem_bytes(8))) { c.variant = kVarFast8; c.rm = 8; }
        // STRATA_MLA_FORCE=rm8|generic: test hooks that run the small-shared-memory (sm_75) variant or the generic kernel on any device
        static const int force = [] { const char* e = std::getenv("STRATA_MLA_FORCE"); return !e ? 0 : !std::strcmp(e, "rm8") ? 1 : !std::strcmp(e, "generic") ? 2 : 0; }();
        if (force == 1 && d.smem_optin >= static_cast<int>(fast_smem_bytes(8))) { c.variant = kVarFast8; c.rm = 8; }
        if (force == 2) { c.variant = kVarGeneric; c.rm = 1; }
        const bool want_tc = a.precision == MlaPrecision::kTcFast || a.precision == MlaPrecision::kTcSplit || (a.precision == MlaPrecision::kAuto && tc_by_default(a, d));
        if (force == 0 && want_tc && mma_allowed(a) && kTcCompiled && d.cc >= 75 && d.smem_optin >= static_cast<int>(tc_smem_bytes(false, 2, false))) {
            c.variant = (a.precision == MlaPrecision::kTcFast) ? kVarTcFast : kVarTcSplit;
            static const int split_mt2 = [] { const char* e = std::getenv("STRATA_MLA_SPLIT_MT"); return e ? std::atoi(e) : 2; }();   // 32-head tiles in the split mode (bit-identical to 16 heads; STRATA_MLA_SPLIT_MT=0 turns them off)
            c.rm = (c.variant == kVarTcSplit && split_mt2 == 2 && d.smem_optin >= static_cast<int>(tc_smem_bytes(false, 2, true)) && a.n_head % 32 == 0 && a.n_tok >= 16 && !a.bit_exact_per_query) ? 32 : (c.variant == kVarTcFast && a.n_head % 32 == 0 && (static_cast<long>(a.n_tok) * (a.n_head / 32) >= 16 || (a.type == MlaCacheType::kQ8_0 && a.n_head >= 128 && d.sm >= 96)) && !a.bit_exact_per_query) ? 32 : 16;   // Q8_0 decode at 128 heads: the dequantisation repeats for every 16-head tile; measured: +13 % on the 110-SM sm_120 card, -12 % on the 48-SM sm_86 card   // 32 heads a block pays off with 16+ tiles of 32 heads (verify windows of 8+, prompts); decode and the per-query mode keep 16 (2 blocks per SM, more parallelism)
        }
    }
    const int max_idx = a.sel ? a.n_sel : a.max_kv;
    const int heads_per_blk = c.variant == kVarGeneric ? 1 : c.rm;
    const long tiles = static_cast<long>(a.bit_exact_per_query ? 1 : a.n_tok) * ceil_div(a.n_head, heads_per_blk);
    // Chunks are round-robin units of kUnit slots, so the chunk count never needs to follow the real length: it follows the reserved length
    // (graph replay) and the number of row tiles (bit_exact_per_query: as for one token), aiming at two waves of blocks.
    const int units = ceil_div(max_idx, kUnit);
    const int cap = max_idx >= kLongCtx ? kMaxSplit : kDefaultSplitCap;   // long reserved contexts (128K / 256K): up to 256 chunks, so a card with more SMs than 2 x 64 blocks is not left idle
    int ns;
    if (a.n_split > 0) ns = a.n_split < kMaxSplit ? a.n_split : kMaxSplit;   // an explicit count is honoured exactly (a caller's merge expects that many chunks; extra ones are empty)
    else if (c.variant == kVarTcFast) {
        ns = pick_splits_tc(tiles, static_cast<long>(d.sm) * (c.rm == 32 ? 1 : 2), units, cap);
    } else {
        const long target = 2L * d.sm;   // two waves at one block per SM (the scalar and the split kernels; Ling's choice, unchanged)
        ns = static_cast<int>((target + tiles - 1) / tiles);
        if (ns > cap) ns = cap;
        if (ns > units) ns = units;
    }
    if (ns < 1) ns = 1;
    c.n_split = ns;
    c.split_len = kUnit;
    return c;
}

template <typename Kern, typename... Args>
cudaError_t launch_k(Kern k, dim3 g, dim3 b, size_t smem, cudaStream_t st, bool pdl, Args... args) {
#if defined(STRATA_USE_HIP)
    (void)pdl;   // no programmatic dependent launch on AMD
    hipLaunchKernelGGL(k, g, b, smem, st, args...);
    return hipGetLastError();
#else
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = g; cfg.blockDim = b; cfg.dynamicSmemBytes = smem; cfg.stream = st;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    at[0].val.programmaticStreamSerializationAllowed = 1;
    if (pdl && dev_info().cc >= 90) { cfg.attrs = at; cfg.numAttrs = 1; }
    return cudaLaunchKernelEx(&cfg, k, args...);
#endif
}

// The attribute is set once per (kernel, device) so that a launch inside a captured graph does no host-side configuration after the first call.
template <typename K>
void set_smem(K kernel, size_t bytes) {
    if (bytes <= 48 * 1024) return;
    static std::mutex mu;
    static std::vector<std::pair<const void*, int>> done;
    int dev = 0;
    cudaGetDevice(&dev);
    const void* key = reinterpret_cast<const void*>(kernel);
    std::lock_guard<std::mutex> lk(mu);
    for (auto& p : done) if (p.first == key && p.second == dev) return;
    cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes));
#if defined(STRATA_USE_HIP)
    (void)hipGetLastError();   // a refused attribute must not become the error of the next launch
#endif
    done.emplace_back(key, dev);
}

template <int RM, int SR>
cudaError_t launch_fast(const DevArgs& d, MlaCacheType type, dim3 grid, cudaStream_t st, bool pdl) {
    const size_t sm = fast_smem_bytes(RM);
    switch (type) {
        case MlaCacheType::kF32:   set_smem(mla_fast_kernel<RM, SR, 0>, sm); return launch_k(mla_fast_kernel<RM, SR, 0>, grid, dim3(kThreads), sm, st, pdl, d);
        case MlaCacheType::kF16:   set_smem(mla_fast_kernel<RM, SR, 1>, sm); return launch_k(mla_fast_kernel<RM, SR, 1>, grid, dim3(kThreads), sm, st, pdl, d);
        case MlaCacheType::kQ5_0:  set_smem(mla_fast_kernel<RM, SR, 4>, sm); return launch_k(mla_fast_kernel<RM, SR, 4>, grid, dim3(kThreads), sm, st, pdl, d);
        case MlaCacheType::kQ4_0:  set_smem(mla_fast_kernel<RM, SR, 5>, sm); return launch_k(mla_fast_kernel<RM, SR, 5>, grid, dim3(kThreads), sm, st, pdl, d);
        case MlaCacheType::kNvfp4: set_smem(mla_fast_kernel<RM, SR, 6>, sm); return launch_k(mla_fast_kernel<RM, SR, 6>, grid, dim3(kThreads), sm, st, pdl, d);
        default:                   set_smem(mla_fast_kernel<RM, SR, 2>, sm); return launch_k(mla_fast_kernel<RM, SR, 2>, grid, dim3(kThreads), sm, st, pdl, d);
    }
}

template <int CT, bool SPLIT, int MT>
cudaError_t launch_tc_t(const DevArgs& d, dim3 grid, cudaStream_t st, bool pdl) {
    const size_t sm = tc_smem_bytes(CT == 1 || ((CT == 2 || CT == 4 || CT == 5 || CT == 6) && !SPLIT), MT, SPLIT);
    set_smem(mla_tc_kernel<CT, SPLIT, MT>, sm);
    return launch_k(mla_tc_kernel<CT, SPLIT, MT>, grid, dim3(kThreads), sm, st, pdl, d);
}

// mt32: 32 heads a block (single-plane mode only)
cudaError_t launch_tc(const DevArgs& d, MlaCacheType type, bool split, bool mt32, dim3 grid, cudaStream_t st, bool pdl) {
    switch (type) {
        case MlaCacheType::kF32:   return split ? (mt32 ? launch_tc_t<0, true, 2>(d, grid, st, pdl) : launch_tc_t<0, true, 1>(d, grid, st, pdl)) : mt32 ? launch_tc_t<0, false, 2>(d, grid, st, pdl) : launch_tc_t<0, false, 1>(d, grid, st, pdl);
        case MlaCacheType::kF16:   return split ? (mt32 ? launch_tc_t<1, true, 2>(d, grid, st, pdl) : launch_tc_t<1, true, 1>(d, grid, st, pdl)) : mt32 ? launch_tc_t<1, false, 2>(d, grid, st, pdl) : launch_tc_t<1, false, 1>(d, grid, st, pdl);
        case MlaCacheType::kQ5_0:  return split ? (mt32 ? launch_tc_t<4, true, 2>(d, grid, st, pdl) : launch_tc_t<4, true, 1>(d, grid, st, pdl)) : mt32 ? launch_tc_t<4, false, 2>(d, grid, st, pdl) : launch_tc_t<4, false, 1>(d, grid, st, pdl);
        case MlaCacheType::kQ4_0:  return split ? (mt32 ? launch_tc_t<5, true, 2>(d, grid, st, pdl) : launch_tc_t<5, true, 1>(d, grid, st, pdl)) : mt32 ? launch_tc_t<5, false, 2>(d, grid, st, pdl) : launch_tc_t<5, false, 1>(d, grid, st, pdl);
        case MlaCacheType::kNvfp4: return split ? (mt32 ? launch_tc_t<6, true, 2>(d, grid, st, pdl) : launch_tc_t<6, true, 1>(d, grid, st, pdl)) : mt32 ? launch_tc_t<6, false, 2>(d, grid, st, pdl) : launch_tc_t<6, false, 1>(d, grid, st, pdl);
        default:                   return split ? (mt32 ? launch_tc_t<2, true, 2>(d, grid, st, pdl) : launch_tc_t<2, true, 1>(d, grid, st, pdl)) : mt32 ? launch_tc_t<2, false, 2>(d, grid, st, pdl) : launch_tc_t<2, false, 1>(d, grid, st, pdl);
    }
}

template <int NC>
cudaError_t launch_generic(const DevArgs& d, dim3 grid, cudaStream_t st, bool pdl) {
    const size_t sm = (static_cast<size_t>(d.R) * 9 + d.P + 16) * 4;
    set_smem(mla_generic_kernel<NC>, sm);
    return launch_k(mla_generic_kernel<NC>, grid, dim3(kThreads), sm, st, pdl, d);
}

void fill_dev(const MlaLatentArgs& a, const Chosen& c, bool direct, bool zero_empty, float* part, float* pmd, DevArgs* d) {
    const Resolved rs = resolve_strides(a);
    d->q_abs = a.q_abs; d->q_rope = a.q_rope;
    d->qa_tok = a.qa_tok; d->qa_head = a.qa_head; d->qr_tok = a.qr_tok; d->qr_head = a.qr_head;
    d->lat = a.lat; d->scales = a.lat_scales; d->pe = a.pe; d->lat_old = a.lat_old; d->recent = a.recent;
    d->lat_stride = rs.lat_stride; d->scale_stride = rs.scale_stride; d->pe_stride = rs.pe_stride;
    d->page_table = a.page_table; d->page_size = a.page_size; d->pt_tok = a.pt_tok;
    d->kv_base = a.kv_base; d->kv_base_dev = a.kv_base_dev; d->n_kv = a.n_kv; d->n_kv_dev = a.n_kv_dev; d->n_kv_dev_stride = a.n_kv_dev_stride;
    d->kv_pos = a.kv_pos; d->q_pos = a.q_pos; d->window = a.window; d->nkv_cap = a.n_kv_cap_by_qpos ? 1 : 0; d->sel_mask = a.sel_mask; d->mask_words = a.mask_words;
    d->sel = a.sel; d->n_sel = a.n_sel; d->sel_tok = a.sel_tok;
    d->out = a.out; d->out_tok = a.out_tok; d->out_head = a.out_head; d->sinks = a.sinks;
    d->part = part; d->pmd = pmd;
    d->H = a.n_head; d->T = a.n_tok; d->R = a.R; d->P = a.P;
    d->nsplit = c.n_split; d->max_idx = a.sel ? a.n_sel : a.max_kv; d->zero_empty = zero_empty ? 1 : 0; d->direct = direct ? 1 : 0; d->type = static_cast<int>(a.type);
    d->scale = a.scale;
}

cudaError_t launch_main(const MlaLatentArgs& a, const Chosen& c, bool direct, bool zero_empty, float* part, float* pmd, cudaStream_t st) {
    DevArgs d;
    fill_dev(a, c, direct, zero_empty, part, pmd, &d);
    if (c.variant == kVarTcFast || c.variant == kVarTcSplit) return launch_tc(d, a.type, c.variant == kVarTcSplit, c.rm == 32, dim3(a.n_tok, ceil_div(a.n_head, c.rm), c.n_split), st, a.use_pdl);
    if (c.variant == kVarWmma) {
        set_smem(mla_wmma_kernel, mw_smem_bytes());
        return launch_k(mla_wmma_kernel, dim3(a.n_tok, ceil_div(a.n_head, 16), c.n_split), dim3(kThreads), mw_smem_bytes(), st, a.use_pdl, d);
    }
    if (c.variant == kVarFast16) return launch_fast<16, 8>(d, a.type, dim3(a.n_tok, ceil_div(a.n_head, 16), c.n_split), st, a.use_pdl);
    if (c.variant == kVarFast8) return launch_fast<8, 4>(d, a.type, dim3(a.n_tok, ceil_div(a.n_head, 8), c.n_split), st, a.use_pdl);
    const dim3 grid(a.n_head, c.n_split, a.n_tok);
    if (a.R <= 128) return launch_generic<4>(d, grid, st, a.use_pdl);
    if (a.R <= 256) return launch_generic<8>(d, grid, st, a.use_pdl);
    if (a.R <= 512) return launch_generic<16>(d, grid, st, a.use_pdl);
    return launch_generic<32>(d, grid, st, a.use_pdl);
}

size_t part_floats_of(const MlaLatentArgs& a, int ns) { return static_cast<size_t>(a.n_head) * a.n_tok * ns * a.R; }
size_t pmd_floats_of(const MlaLatentArgs& a, int ns) { return static_cast<size_t>(a.n_head) * a.n_tok * ns * 2; }

cudaError_t get_buffers(const MlaLatentArgs& a, int ns, float** part, float** pmd) {
    *part = a.part; *pmd = a.pmd;
    if (*part && *pmd) return cudaSuccess;
    const size_t pf = (part_floats_of(a, ns) + 63) & ~size_t(63), mf = pmd_floats_of(a, ns);
    if (!a.workspace || a.workspace_bytes < (pf + mf) * 4) return cudaErrorInvalidValue;
    float* base = static_cast<float*>(a.workspace);
    if (!*part) *part = base;
    if (!*pmd) *pmd = base + pf;
    return cudaSuccess;
}

cudaError_t launch_merge(const MlaLatentArgs& a, const Chosen& c, float* part, float* pmd, cudaStream_t st) {
    DevArgs d;
    fill_dev(a, c, false, false, part, pmd, &d);
    return launch_k(mla_merge_kernel, dim3(a.n_head * a.n_tok), dim3(128), 0, st, a.use_pdl, d);
}

// Sets the dynamic shared-memory attributes of the kernels a call will use, so that a launch inside a captured graph configures nothing.
template <int CT, bool SPLIT, int MT>
void prep_tc() { set_smem(mla_tc_kernel<CT, SPLIT, MT>, tc_smem_bytes(CT == 1 || ((CT == 2 || CT == 4 || CT == 5 || CT == 6) && !SPLIT), MT, SPLIT)); }

void prepare_kernels(const Chosen& c, const MlaLatentArgs& a) {
    const int ct = static_cast<int>(a.type);
    if (c.variant == kVarTcSplit) {
        if (c.rm == 32) {
            if (ct == 0) prep_tc<0, true, 2>(); else if (ct == 1) prep_tc<1, true, 2>();
            else if (ct == 4) prep_tc<4, true, 2>(); else if (ct == 5) prep_tc<5, true, 2>(); else if (ct == 6) prep_tc<6, true, 2>();
            else prep_tc<2, true, 2>();
        } else {
            if (ct == 0) prep_tc<0, true, 1>(); else if (ct == 1) prep_tc<1, true, 1>();
            else if (ct == 4) prep_tc<4, true, 1>(); else if (ct == 5) prep_tc<5, true, 1>(); else if (ct == 6) prep_tc<6, true, 1>();
            else prep_tc<2, true, 1>();
        }
    }
    if (c.variant == kVarTcFast) {
        if (c.rm == 32) {
            if (ct == 0) prep_tc<0, false, 2>(); else if (ct == 1) prep_tc<1, false, 2>();
            else if (ct == 4) prep_tc<4, false, 2>(); else if (ct == 5) prep_tc<5, false, 2>(); else if (ct == 6) prep_tc<6, false, 2>();
            else prep_tc<2, false, 2>();
        } else {
            if (ct == 0) prep_tc<0, false, 1>(); else if (ct == 1) prep_tc<1, false, 1>();
            else if (ct == 4) prep_tc<4, false, 1>(); else if (ct == 5) prep_tc<5, false, 1>(); else if (ct == 6) prep_tc<6, false, 1>();
            else prep_tc<2, false, 1>();
        }
    }
    if (c.variant == kVarFast16) {
        if (ct == 0) set_smem(mla_fast_kernel<16, 8, 0>, fast_smem_bytes(16)); else if (ct == 1) set_smem(mla_fast_kernel<16, 8, 1>, fast_smem_bytes(16));
        else if (ct == 4) set_smem(mla_fast_kernel<16, 8, 4>, fast_smem_bytes(16)); else if (ct == 5) set_smem(mla_fast_kernel<16, 8, 5>, fast_smem_bytes(16)); else if (ct == 6) set_smem(mla_fast_kernel<16, 8, 6>, fast_smem_bytes(16));
        else set_smem(mla_fast_kernel<16, 8, 2>, fast_smem_bytes(16));
    } else if (c.variant == kVarFast8) {
        if (ct == 0) set_smem(mla_fast_kernel<8, 4, 0>, fast_smem_bytes(8)); else if (ct == 1) set_smem(mla_fast_kernel<8, 4, 1>, fast_smem_bytes(8));
        else if (ct == 4) set_smem(mla_fast_kernel<8, 4, 4>, fast_smem_bytes(8)); else if (ct == 5) set_smem(mla_fast_kernel<8, 4, 5>, fast_smem_bytes(8)); else if (ct == 6) set_smem(mla_fast_kernel<8, 4, 6>, fast_smem_bytes(8));
        else set_smem(mla_fast_kernel<8, 4, 2>, fast_smem_bytes(8));
    }
}

}  // namespace
