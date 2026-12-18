// dflash2: the per-device GEMM variant pickers - df2_q4_auto, the DF2_Q4_AUTO define and df2_q8_auto.

#pragma once

// The Q4_0 variant by matrix size (rows = all the launch's output rows).  Default 17 (two warps a block, two rows a warp, unroll 2) on non-sm_120 CUDA.
// On sm_120 (RTX 50 / RTX PRO Blackwell, gated on STRATA_SM120_PERF and not STRATA_DEFAULTS=026, strictly excluding sm_121 GB10): 31 (1w x 1r, unroll 1)
// <=3072: v31 (1w x 1r), <=6144: v40, >6144: v45 (1w x 8r) (measured bitwise winners across all 16 Qwen4 & Flash-Next shapes on sm_120).  gfx12 (R9700, gfx1201, p620, 8 columns, cold weights, two bench runs): the same shape with unroll 1
// (26) is 25-45% faster on every matrix of 1000 rows and more (gate+up 56 -> 44.5 us, down 39 -> 23.4, qkv 26.8 -> 21.4, o 23.6 -> 14.9, fc 61.5 -> 35.2, kv 15.2 -> 10.0), and one
// warp a row with unroll 1 (31) is 2x faster on the 256 and 640 row matrices (akp / mkp 12.1 -> 6.3 us, selector 11.1 -> 5.2); all bitwise the same results.
static int df2_q4_auto(int rows) {
#if defined(STRATA_USE_HIP)
    static strata::core::PerDeviceFlag<> rdna34_dev;   // per card (#4431): RDNA3 (gfx1100..gfx1151) + RDNA4 (gfx12) Wave32 tuning
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) (void) cudaGetLastError();
    const bool rdna34 = rdna34_dev.get(dev, [](int d) {
        cudaDeviceProp p;
        return cudaGetDeviceProperties(&p, d) == cudaSuccess &&
               (strata::kernels::gfx_arch_is_gfx12(p.gcnArchName) || strata::kernels::gfx_arch_is_gfx11_wmma(p.gcnArchName));
    });
    if (rdna34) return rows <= 640 ? 31 : 26;
#elif !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    int dev = 0;
    if (df2_current_dev(dev)) {
        if (df2_sm120_gemm_opt_on() && df2_dev_is_sm120_hw(dev)) {
            // Opt-in STRATA_DF2_SM120_GEMM=1 (0-ULP bitwise identical to v17, STACK:0 LOCAL:0 on sm_120):
            // <=3072: v31 (down 2048: 10.2 vs 12.3 us), <=6144: v40, >6144: v41 (gate+up 12288: 12.2 vs 14.2/14.3 us).
            return rows <= 3072 ? 31 : rows <= 6144 ? 40 : 41;
        }
        if (df2_dev_is_sm120(dev)) {
            // Measured RTX 5090 (sm_120) bitwise winners across all 16 Qwen4 & Flash-Next shapes:
            // <=3072: v31 (1w x 1r), <=6144: v40, >6144: v45 (1w x 8r).
            return rows <= 3072 ? 31 : rows <= 6144 ? 40 : 45;
        }
    }
#endif
    (void) rows;
    return 17;
}
#ifndef DF2_Q4_AUTO
#define DF2_Q4_AUTO(rows) df2_q4_auto(rows)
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
