// dflash2: the per-device GEMM variant pickers - df2_q4_auto, the DF2_Q4_AUTO define and df2_q8_auto.

#pragma once

// The Q4_0 variant by matrix size (rows = all the launch's output rows).  Default 17 (two warps a block, two rows a warp, unroll 2) on non-sm_120 CUDA.
// On sm_120 (RTX 50 / RTX PRO Blackwell, gated on STRATA_SM120_PERF and not STRATA_DEFAULTS=026, strictly excluding sm_121 GB10): 31 (1w x 1r, unroll 1)
// <=3072: v31 (1w x 1r), <=6144: v40, >6144: v45 (1w x 8r) (measured bitwise winners across all 16 Qwen4 & Flash-Next shapes on sm_120).  gfx12 (R9700, gfx1201, p620, 8 columns, cold weights, two bench runs): the same shape with unroll 1
// (26) is 25-45% faster on every matrix of 1000 rows and more (gate+up 56 -> 44.5 us, down 39 -> 23.4, qkv 26.8 -> 21.4, o 23.6 -> 14.9, fc 61.5 -> 35.2, kv 15.2 -> 10.0), and one
// warp a row with unroll 1 (31) is 2x faster on the 256 and 640 row matrices (akp / mkp 12.1 -> 6.3 us, selector 11.1 -> 5.2); all bitwise the same results.
static int df2_q4_auto(int rows, int n_in) {
#if defined(STRATA_USE_HIP)
    static strata::core::PerDeviceFlag<> rdna34_dev;   // per card (#4431): RDNA3 (gfx1100..gfx1151) + RDNA4 (gfx12) Wave32 tuning
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) (void) cudaGetLastError();
    const bool rdna34 = rdna34_dev.get(dev, [](int d) {
        cudaDeviceProp p;
        return cudaGetDeviceProperties(&p, d) == cudaSuccess &&
               (strata::kernels::gfx_arch_is_gfx12(p.gcnArchName) || strata::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName));
    });
    // gfx1200 (RX 9060 XT, 8 columns, cold weights, bench medians): one warp a row (31) up to 3072 rows, 2 warps x 4 rows (42) above; bitwise the same results.
    // Qwen4 (20 runs): down 36.0 -> 28.4 us, fc 58.1 -> 49.1, qkv 15.8 -> 12.6, o 11.4 -> 10.1, gate+up 58.4 -> 51.0.  Flash-Next (10 runs): down 60.4 -> 44.0,
    // fc 103.5 -> 81.6, o 30.1 -> 23.9, kv 13.6 -> 12.2, qkv (6144 rows) 36.7 -> 35.9, gate+up 83.5 -> 80.2.  gfx1201 keeps the table below.
    static strata::core::PerDeviceFlag<> gfx1200_dev;
    if (gfx1200_dev.get(dev, [](int d) {
            cudaDeviceProp p;
            return cudaGetDeviceProperties(&p, d) == cudaSuccess && strata::kernels::gfx_arch_is(p.gcnArchName, "gfx1200");
        }))
        return rows <= 3072 ? 31 : 42;
    if (rdna34) return rows <= 640 ? 31 : 26;
    static strata::core::PerDeviceFlag<> rdna2_dev;   // discrete RDNA2: gfx1030 / gfx1031 / gfx1032
    const bool rdna2 = rdna2_dev.get(dev, [](int d) {
        cudaDeviceProp p;
        return cudaGetDeviceProperties(&p, d) == cudaSuccess &&
               (strata::kernels::gfx_arch_is(p.gcnArchName, "gfx1030") || strata::kernels::gfx_arch_is(p.gcnArchName, "gfx1031") ||
                strata::kernels::gfx_arch_is(p.gcnArchName, "gfx1032"));
    });
    // RX 6700 XT (gfx1031; Qwen4-35B-A3B DFlash2 drafter shapes, 8 columns, weights read from DRAM; every variant bitwise
    // equal): gate+up 12288 x 2048 v50 (v17 90.3 -> 65.0 us), down 2048 x 6144 v51 (67.2 -> 35.9), fc 2048 x 10240 v26
    // (106.5 -> 74.7), matrices of 640 rows or fewer v20 (8.6 -> 6.2), the rest v21 (qkv 29.2 -> 19.6, o 27.9 -> 15.7).
    if (rdna2) return n_in == 2048 && rows >= 8192 ? 50 : n_in == 6144 ? 51 : n_in > 4096 ? 26 : rows <= 640 ? 20 : 21;
#elif !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    int dev = 0;
    if (df2_current_dev(dev)) {
        if (df2_sm120_gemm_opt_on() && df2_dev_is_sm120_hw(dev)) {
            // Opt-in STRATA_DF2_SM120_GEMM=1 (0-ULP bitwise identical to v17, STACK:0 LOCAL:0 on sm_120):
            // <=3072: v31 (down 2048: 10.2 vs 12.3 us), <=6144: v40, >6144: v41 (gate+up 12288: 12.2 vs 14.2/14.3 us).
            return rows <= 3072 ? 31 : rows <= 6144 ? 40 : 41;
        }
#ifdef STRATA_Q4_LITE
        if (df2_sm89_gemm_opt_on() && df2_dev_is_sm89_hw(dev)) {
            static std::atomic<uint64_t> g_df2_sm89_q4_hits{0};
            static const bool reg = [] {
                std::atexit([] {
                    const uint64_t h = g_df2_sm89_q4_hits.load(std::memory_order_relaxed);
                    if (h > 0) std::fprintf(stderr, "strata q4-dispatch: df2_sm89_gemm_q4=%llu\n", (unsigned long long) h);
                });
                return true;
            }();
            (void) reg;
            g_df2_sm89_q4_hits.fetch_add(1, std::memory_order_relaxed);
            // STRATA_DF2_SM89_GEMM=1 (default-ON on sm_89 Ada under STRATA_Q4_LITE; 0-ULP bitwise identical to v17):
            // <=640: v21 (kv/akp/sel -25%..-28%), n_in>=6144: v31 (down/fc -19%..-22%), else: v40 (qkv/o/gate+up -6%..-10%).
            return rows <= 640 ? 21 : n_in >= 6144 ? 31 : 40;
        }
#endif
        if (df2_dev_is_sm120(dev)) {
            // Measured RTX 5090 (sm_120) bitwise winners across all 16 Qwen4 & Flash-Next shapes:
            // <=3072: v31 (1w x 1r), <=6144: v40, >6144: v45 (1w x 8r).
            return rows <= 3072 ? 31 : rows <= 6144 ? 40 : 45;
        }
    }
#endif
    (void) rows;
    (void) n_in;
    return 17;
}
#ifndef DF2_Q4_AUTO
#define DF2_Q4_AUTO(rows) df2_q4_auto(rows, n_in)   // n_in: the calling df2_gemm's input width
#endif

// The Q8_0 variant by matrix size (rows = all the launch's output rows).  On sm_120 (RTX 50 / RTX PRO Blackwell,
// gated on STRATA_SM120_PERF and not STRATA_DEFAULTS=026, strictly excluding sm_121 GB10): eliminate the rows >= 15000
// cliff that dropped Qwen4 gate+up (12288 rows) into legacy gemm8_kernel<4>, and use 1w x 1r (v24/v26) across all
// shapes (0 spill on sm_120, bitwise identical).
static int df2_q8_auto(int rows) {
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    int dev = 0;
    if (df2_current_dev(dev)) {
        if (df2_sm120_gemm_opt_on() && df2_dev_is_sm120_hw(dev)) {
            // Opt-in STRATA_DF2_SM120_GEMM=1 (0-ULP bitwise identical to v1, STACK:0 LOCAL:0 on sm_120):
            // <=3072: v24 (down/qkv/o/akp/sel), >3072: v15 (gate+up 12288: 18.8 vs 21.6/20.4 us).
            return rows <= 3072 ? 24 : 15;
        }
#ifdef STRATA_Q4_LITE
        if (df2_sm89_gemm_opt_on() && df2_dev_is_sm89_hw(dev)) {
            static std::atomic<uint64_t> g_df2_sm89_q8_hits{0};
            static const bool reg = [] {
                std::atexit([] {
                    const uint64_t h = g_df2_sm89_q8_hits.load(std::memory_order_relaxed);
                    if (h > 0) std::fprintf(stderr, "strata q4-dispatch: df2_sm89_gemm_q8=%llu\n", (unsigned long long) h);
                });
                return true;
            }();
            (void) reg;
            g_df2_sm89_q8_hits.fetch_add(1, std::memory_order_relaxed);
            // STRATA_DF2_SM89_GEMM=1 (default-ON on sm_89 Ada under STRATA_Q4_LITE; 0-ULP bitwise identical to default):
            // <=3072: v11 (kv/akp/down/qkv/o/fc -3%..-15%), >3072: v20 (gate+up 12288: 29.2 vs 31.1 us, 916 GB/s).
            return rows <= 3072 ? 11 : 20;
        }
#endif
        if (df2_dev_is_sm120(dev)) {
            // Measured RTX 5090 (sm_120) bitwise winners across all 16 Qwen4 & Flash-Next shapes:
            // <=3072: v24 (1w x 1r u2, 0 spill), >3072: v26 (1w x 1r u8, 0 spill; eliminates 12288-row cliff).
            return rows <= 3072 ? 24 : 26;
        }
    }
#endif
    return rows <= 1024  ? 20
         : rows <= 3072  ? 13
         : rows >= 15000 ? 10
                         : (rows % 32 == 0 ? 1 : 2);
}
template<int Columns>
__global__ void __launch_bounds__(128) gemm_rows_kernel_slots(Df2Segs weights, Df2Slots slots, int width, int columns) {
    const int warp = blockIdx.x * 4 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int group = warp / 4 * 8;
    const int sub = warp % 4 * 2;
    const auto segment = df2_pick(weights, group);
    const int matrix = int(weights.n > 1 && group >= weights.s[1].row0) + int(weights.n > 2 && group >= weights.s[2].row0);
    const int base = group - segment.row0;
    const int blocks = width / 32;
    const int4* codes = reinterpret_cast<const int4*>(segment.q + base * width) + lane + sub * 32;
    const __half* scales = segment.d + base * blocks + lane / 2 + sub * 16;
    float accum[3][2][Columns] = {};
#pragma unroll 2
    for (int step = 0; step < width / 512; ++step) {
        int4 weight[2];
        float scale[2];
#pragma unroll
        for (int row = 0; row < 2; ++row) {
            weight[row] = codes[step * 256 + row * 32];
            scale[row] = __half2float(scales[step * 128 + row * 16]);
        }
#pragma unroll
        for (int slot = 0; slot < 3; ++slot) {
#pragma unroll
            for (int col = 0; col < Columns; ++col) {
                const int4 activation = reinterpret_cast<const int4*>(slots.codes[slot])[col * (width / 16) + step * 32 + lane];
                const float factor = slots.scales[slot][col * blocks + step * 16 + lane / 2];
#pragma unroll
                for (int row = 0; row < 2; ++row) {
                    int dot = STRATA_DP4A(weight[row].x, activation.x, 0);
                    dot = STRATA_DP4A(weight[row].y, activation.y, dot);
                    dot = STRATA_DP4A(weight[row].z, activation.z, dot);
                    dot = STRATA_DP4A(weight[row].w, activation.w, dot);
                    accum[slot][row][col] = fmaf(scale[row] * factor, float(dot), accum[slot][row][col]);
                }
            }
        }
    }
#pragma unroll
    for (int slot = 0; slot < 3; ++slot) {
        float* target = matrix == 0 ? slots.output[slot][0] : matrix == 1 ? slots.output[slot][1] : slots.output[slot][2];
#pragma unroll
        for (int col = 0; col < Columns; ++col) {
            float pair[2] = {accum[slot][0][col], accum[slot][1][col]};
            const float sum = s26ts::tsum<2>(pair, lane);
            const int row = s26ts::tsum_token<2>(lane);
            if (col < columns && lane == s26ts::tsum_lane<2>(row))
                target[col * segment.n_out + base + sub + row] = sum;
        }
    }
}

void df2_slot_gemm(const Df2Mat* mats, int count, Df2Slots slots, int width, int columns, void* stream) {
    Df2Segs weights{};
    weights.n = count;
    int rows = 0;
    for (int index = 0; index < count; ++index) {
        const auto* codes = static_cast<const int8_t*>(mats[index].w);
        weights.s[index] = {codes, reinterpret_cast<const __half*>(codes + mats[index].n_out * width), nullptr, mats[index].n_out, rows};
        rows += mats[index].n_out;
    }
    if (columns == 3)
        gemm_rows_kernel_slots<3><<<rows / 8, 128, 0, (cudaStream_t)stream>>>(weights, slots, width, columns);
    else if (columns == 2)
        gemm_rows_kernel_slots<2><<<rows / 8, 128, 0, (cudaStream_t)stream>>>(weights, slots, width, columns);
    else throw std::invalid_argument("df2_slot_gemm shape");
    check("df2_slot_gemm");
}

