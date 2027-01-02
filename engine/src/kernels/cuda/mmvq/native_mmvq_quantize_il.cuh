// mmvq: native_mmvq_quantize_il.cuh - native_quantize_q8_1_il and native_q8_1_interleave

#pragma once

void native_quantize_q8_1_il(const float* x, void* x_q8_1, void* x_il, int n_in, int ncols, void* stream) {
    validate_shape(n_in, ncols);
    if (ncols < 2 || ncols > 4) throw std::invalid_argument("native_quantize_q8_1_il requires 2 <= ncols <= 4");
    validate_pointer(x);
    validate_pointer(x_q8_1);
    validate_pointer(x_il);
    validate_stream(stream);
    const int cp = native_q8_1_il_cp(ncols);
    const Q81IlParts parts = q8_1_il_parts(x_il, n_in, ncols);
    const int n_total = n_in * ncols;
    native_quantize_q8_1_il_kernel<<<unsigned((n_total + QUANT_THREADS - 1) / QUANT_THREADS), QUANT_THREADS, 0,
                                     static_cast<cudaStream_t>(stream)>>>(
        x, static_cast<Q81Block*>(x_q8_1), const_cast<int*>(parts.bm), const_cast<int*>(parts.pm),
        const_cast<float*>(parts.d), n_in, n_total, cp);
    launch_check();
}

void native_q8_1_interleave(const void* x_q8_1, void* x_il, int n_in, int ncols, void* stream) {
    validate_shape(n_in, ncols);
    if (ncols < 2 || ncols > 8) throw std::invalid_argument("native_q8_1_interleave requires 2 <= ncols <= 8");
    validate_pointer(x_q8_1);
    validate_pointer(x_il);
    validate_stream(stream);
    const int nb = n_in / Q8K, cp = native_q8_1_il_cp(ncols);
    const Q81IlParts parts = q8_1_il_parts(x_il, n_in, ncols);
    const int n_total = nb * 8 * ncols;
    native_q8_1_interleave_kernel<<<unsigned((n_total + 255) / 256), 256, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const Q81Block*>(x_q8_1), const_cast<int*>(parts.bm), const_cast<int*>(parts.pm),
        const_cast<float*>(parts.d), nb, n_total, cp);
    launch_check();
}

namespace {
// Rows a warp at 2-4 columns ([ncols - 2]) by the matrix's row count, in classes: below 2048 (the keys' 512), 4096 (the
// output projections' 2560), 8192 (the gate projection's 6144), 12288 (qkv's 10240), and more (the queries' 12288, the
// head's 248K); 0: native_mmvq's kernels. The fork tuned its table on an RTX 3090. This one is read off
// mmvq_il_parity --bench on an RTX 3060 (sm_86) and an RTX 5070 (sm_120) together: per cell the rows count (1/2/4) whose
// worse card still takes at least 3% off native_mmvq's time, else 0; classes without a measured shape take their
// neighbour's value. Every choice is bitwise the same output, so the table is only speed.
struct IlRows { int type; uint8_t r[3][5]; };
constexpr IlRows kIlRowsShared[] = {   // sm_86 + sm_120, and the fallback for every other sm_80+ card
    {23, {{0, 0, 0, 0, 0}, {0, 0, 2, 4, 4}, {0, 1, 1, 1, 1}}},   // IQ4_XS
    {12, {{0, 0, 1, 1, 1}, {0, 1, 1, 1, 1}, {0, 1, 1, 1, 1}}},   // Q4_K
    {13, {{0, 0, 1, 1, 1}, {0, 4, 1, 1, 1}, {0, 1, 1, 1, 2}}},   // Q5_K
    {14, {{0, 0, 1, 1, 0}, {0, 0, 1, 1, 2}, {0, 0, 1, 1, 1}}},   // Q6_K
};
// Per-architecture tables (P10).  A card whose compute capability (major * 10 + minor) is listed here uses its own table;
// every other sm_80+ card uses kIlRowsShared.  sm_89 (Ada) has an opt-in table (kIlRows_89, below; STRATA_MMVQ_IL_89=1).  To add one, run
// `mmvq_il_parity --bench --emit-table` on the card (docs/MMVQ_IL_TABLE.md), paste the printed block as a
// `constexpr IlRows kIlRows_<cc>[]` and add {<cc>, kIlRows_<cc>, sizeof(kIlRows_<cc>) / sizeof(IlRows)} below.  Each choice
// is bitwise the same output, so a table is only speed.  Without a rebuild: STRATA_MMVQ_IL_ROWS (see il_env_rows).
// Volta (sm_70): read off mmvq_il_parity --bench on a V100-SXM2-32GB (two runs, mean) and re-verified on a
// V100-SXM2-16GB (200W/1020MHz, two runs agree; Q3_K added), the same 3% rule. Bitwise equal to native_mmvq.
constexpr IlRows kIlRows_70[] = {
    {23, {{0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}, {0, 4, 2, 2, 2}}},   // IQ4_XS
    {12, {{0, 2, 4, 4, 4}, {0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}}},   // Q4_K
    {13, {{0, 2, 2, 4, 2}, {0, 2, 2, 2, 2}, {0, 1, 1, 2, 2}}},   // Q5_K
    {14, {{0, 1, 1, 1, 2}, {0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}}},   // Q6_K
    {11, {{0, 1, 2, 2, 2}, {0, 1, 2, 2, 2}, {0, 1, 1, 2, 2}}},   // Q3_K
};
// Pascal (sm_60), read off mmvq_il_parity --bench --emit-table on a Tesla P100-PCIE-16GB (three runs, identical
// tables), the same 3% rule.  Pascal has no dp4a (strata_dp4a: four vmad), so the kernels are compute-bound and more rows a
// warp (weights and activations reused across rows) win 15-35% on the large shapes.  Bitwise equal to native_mmvq.
constexpr IlRows kIlRows_60[] = {
    {23, {{0, 4, 4, 4, 4}, {2, 4, 2, 4, 4}, {1, 1, 1, 1, 1}}},   // IQ4_XS
    {12, {{0, 4, 4, 4, 4}, {0, 2, 2, 2, 2}, {0, 0, 0, 4, 4}}},   // Q4_K
    {13, {{0, 2, 2, 2, 2}, {0, 4, 2, 2, 4}, {0, 2, 2, 2, 2}}},   // Q5_K
    {14, {{0, 2, 2, 2, 4}, {0, 0, 0, 4, 4}, {0, 0, 0, 4, 4}}},   // Q6_K
};
// Pascal with dp4a (sm_61), read off mmvq_il_parity --bench --emit-table on a Tesla P40 (three runs: a cell is non-zero
// only where every run picked a rows count that takes at least 3% off native_mmvq's time; where the runs disagreed on
// the count, the one that won twice).  E.g. IQ4_XS 2560x10240 at 2 columns 112 -> 65 us, Q6_K 12288x2560 at 4
// columns 189 -> 127 us, the Q5_K head at 3 columns 2545 -> 1766 us.  Bitwise equal to native_mmvq.
constexpr IlRows kIlRows_61[] = {
    {23, {{2, 4, 4, 4, 4}, {4, 4, 4, 4, 4}, {2, 2, 2, 2, 2}}},   // IQ4_XS
    {12, {{2, 0, 4, 4, 4}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}}},   // Q4_K
    {13, {{2, 0, 4, 4, 4}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}}},   // Q5_K
    {14, {{0, 0, 2, 2, 2}, {0, 4, 4, 4, 4}, {2, 4, 2, 2, 2}}},   // Q6_K
    {11, {{2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {1, 1, 1, 1, 1}}},   // Q3_K
};
// RTX 30-series (sm_86), 143-dense: read off mmvq_il_parity --bench --emit-table on an RTX A4000 with the engine's real
// shapes (the output projections have 6144 inputs, not 4096), per cell the rows count whose worst measured shape is under
// 0.97 of native_mmvq's time. The four older rows are the shared table's; Q3_K (the Q2_0 pack's main dense type) is new.
constexpr IlRows kIlRows_86[] = {
    {23, {{0, 0, 0, 0, 0}, {0, 0, 2, 4, 4}, {0, 1, 1, 1, 1}}},   // IQ4_XS
    {12, {{0, 0, 1, 1, 1}, {0, 1, 1, 1, 1}, {0, 1, 1, 1, 1}}},   // Q4_K
    {13, {{0, 0, 1, 1, 1}, {0, 4, 1, 1, 1}, {0, 1, 1, 1, 2}}},   // Q5_K
    {14, {{0, 0, 1, 1, 0}, {0, 0, 1, 1, 2}, {0, 0, 1, 1, 1}}},   // Q6_K
    {11, {{1, 2, 2, 2, 2}, {1, 1, 1, 2, 2}, {1, 1, 1, 1, 1}}},   // Q3_K (two runs; 2560x10240 at 4 columns 120 -> 70 us)
};
#ifdef STRATA_RTX30_CUDA
// STRATA_RTX30_Q4=1 on sm_86 (cc key 861): measured on RTX 3090 Ti (GA102, 84 SMs) by
// mmvq_il_parity --bench --emit-table --pf 0,3,4 (0-ULP bitwise equal to native_mmvq, every T 1..8).
// Cuts Q5_K head T=2..3 by 20-23%, and eliminates the T=5..8 cliff (-30% to -45% on Q4_K/Q5_K/Q6_K/IQ4_XS/Q3_K).
constexpr IlRows kIlRows_86_rtx30[] = {
    {23, {{0, 4, 2, 4, 2}, {0, 4, 2, 4, 2}, {0, 4, 1, 2, 1}}},   // IQ4_XS
    {12, {{0, 2, 2, 4, 4}, {0, 2, 2, 1, 1}, {0, 2, 1, 2, 2}}},   // Q4_K
    {13, {{0, 0, 1, 4, 4}, {0, 2, 1, 2, 2}, {0, 2, 2, 2, 2}}},   // Q5_K
    {14, {{0, 0, 0, 1, 1}, {0, 0, 1, 1, 1}, {0, 0, 2, 1, 2}}},   // Q6_K
    {11, {{0, 2, 2, 2, 2}, {0, 4, 1, 2, 1}, {0, 4, 2, 2, 2}}},   // Q3_K
};
#endif  // STRATA_RTX30_CUDA
// RTX PRO 5000 Blackwell (sm_120), 147-verify: read off mmvq_il_parity --bench --emit-table with the engine's shapes, the
// same 3% rule; it takes the interleaved kernels in more cells than the shared table (e.g. the Q5_K head at 2 columns
// 507 -> 367 us, IQ4_XS 2560x10240 at 3 columns 20.7 -> 14.9 us).  Bitwise equal to native_mmvq.
constexpr IlRows kIlRows_120[] = {
    {23, {{0, 1, 2, 2, 2}, {0, 4, 4, 4, 4}, {0, 2, 2, 4, 2}}},   // IQ4_XS
    {12, {{0, 0, 2, 1, 1}, {0, 2, 4, 2, 2}, {0, 2, 2, 2, 2}}},   // Q4_K
    {13, {{0, 1, 2, 1, 1}, {0, 1, 4, 2, 4}, {0, 1, 2, 1, 2}}},   // Q5_K
    {14, {{0, 0, 2, 1, 1}, {0, 0, 4, 2, 4}, {0, 2, 2, 2, 2}}},   // Q6_K
    {11, {{0, 1, 2, 2, 2}, {0, 2, 4, 2, 2}, {0, 2, 2, 2, 2}}},   // Q3_K
};
// Ada (sm_89): the cells where two cards agree.  mmvq_il_parity --bench --emit-table was run on an RTX 4070 (46 SMs,
// #3453) and on an RTX 4080 (48 SMs, same issue); a cell is kept only where both runs give the same rows count, else 0
// (the plain kernel), so a card that disagrees never gets a split it did not measure.  The 5-8 column table of that
// issue is not taken: the 4080 reproduced the 2-4 column table byte for byte in four runs, and the 5-8 column table
// changed in 10-14 of 20 entries between runs.  Bitwise equal to native_mmvq, so the table is only speed.
// mmvq_il_parity's check_tables rebuilds the table from the two source runs and compares.
constexpr IlRows kIlRows_89[] = {
    {23, {{0, 0, 0, 0, 0}, {0, 0, 1, 1, 1}, {0, 0, 1, 1, 1}}},   // IQ4_XS
    {12, {{0, 0, 1, 1, 1}, {0, 0, 1, 1, 1}, {0, 0, 1, 1, 1}}},   // Q4_K
    {13, {{0, 0, 1, 1, 0}, {0, 0, 1, 1, 0}, {0, 0, 1, 0, 0}}},   // Q5_K
    {14, {{0, 0, 0, 0, 0}, {0, 0, 1, 0, 0}, {0, 0, 0, 1, 1}}},   // Q6_K
    {11, {{0, 0, 1, 0, 1}, {0, 1, 1, 1, 1}, {0, 1, 1, 1, 1}}},   // Q3_K
};
// sm_80: read off mmvq_il_parity --bench --emit-table on a CMP 170HX (GA100, 70 SMs, HBM2e 1.5 TB/s), the same 3% rule;
// bitwise equal to native_mmvq (the tool checks every case).
constexpr IlRows kIlRows_80[] = {
    {23, {{0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}, {0, 2, 1, 1, 1}}},   // IQ4_XS
    {12, {{0, 0, 4, 4, 4}, {0, 0, 2, 2, 2}, {0, 0, 2, 2, 2}}},   // Q4_K
    {13, {{0, 0, 2, 2, 4}, {0, 0, 2, 2, 2}, {0, 0, 2, 2, 2}}},   // Q5_K
    {14, {{0, 0, 2, 2, 2}, {0, 2, 2, 2, 2}, {0, 2, 4, 2, 2}}},   // Q6_K
    {11, {{1, 2, 2, 2, 2}, {1, 1, 2, 2, 2}, {1, 2, 2, 2, 2}}},   // Q3_K
};
// sm_80 P1/P2: the hoisted-load / exact-integer kernel variant and its rows a warp per cell, pf << 4 | rows
// (0x32 = variant 3 at 2 rows a warp; 0 = today's kernel with kIlRows_80), read off mmvq_il_parity --bench --emit-table
// --pf 0,3,4 on the CMP 170HX with the same 3% rule against native_mmvq; STRATA_MMVQ_IL_PF=1 takes it.  Every variant is
// bitwise native_mmvq (the tool checks every case, T 1-8, rows 1/2/4, each variant).
struct IlPf { int type; uint8_t v[3][5]; };
struct IlPf58 { int type; uint8_t v[4][5]; };
// Only Q6_K: the same variants are bitwise and measured for Q4_K / Q5_K / IQ4_XS too, but there they tie today's kernel
// within the run-to-run noise (their emitted cells flip between 0 and a variant), so those types keep kIlRows_80.
constexpr IlPf kIlPf_80[] = {
    {14, {{0x31, 0x42, 0x32, 0x42, 0x42}, {0x31, 0x41, 0x32, 0x32, 0x41}, {0x31, 0x41, 0x32, 0x32, 0x32}}},   // Q6_K
};
constexpr IlPf58 kIlPf58_80[] = {   // (rows 4 runs as 2 at 5+ columns, so the emitted 0x34 cells are written 0x32)
    {14, {{0x31, 0x42, 0x32, 0x32, 0x32}, {0x31, 0x31, 0x32, 0x32, 0x32}, {0x31, 0x31, 0x02, 0x32, 0x02}, {0x31, 0x31, 0x31, 0x31, 0x31}}},   // Q6_K
};
// Volta (sm_70): V100-SXM2-16GB (200W/1020MHz), mmvq_il_parity --bench --emit-table --pf 0,3,4; cells take pf3/pf4 where
// it beats both native_mmvq and pf0, else pf0 (0x02). Opt-in via STRATA_MMVQ_IL_PF=1 (+ STRATA_SM70_TABLE=1).
constexpr IlPf kIlPf_70[] = {
    {14, {{0x31, 0x32, 0x32, 0x32, 0x32}, {0x31, 0x31, 0x02, 0x02, 0x02}, {0x31, 0x32, 0x41, 0x41, 0x41}}},   // Q6_K
};
constexpr IlPf58 kIlPf58_70[] = {
    {14, {{0x31, 0x32, 0x02, 0x02, 0x02}, {0x31, 0x32, 0x02, 0x02, 0x02}, {0x00, 0x02, 0x02, 0x02, 0x02}, {0x31, 0x31, 0x31, 0x02, 0x02}}},   // Q6_K
};
// sm_120 (80+ SMs, il_cc == 1201): Q6_K cls=1 (n_out 2048..3999) at T=4..8 only.
// T=4..6 take PF=3 at 1 row/warp (0x31, zero stack spill and 512 CTAs for n_out=2048), T=7 keeps R=2 PF=0 (0x00),
// and T=8 takes R=1 PF=0 (0x01, zero stack spill). T=1..3, other n_out classes, and other types keep kIlRows_120.
constexpr IlPf kIlPf_120[] = {
    {14, {{0x00, 0x00, 0x00, 0x00, 0x00}, {0x00, 0x00, 0x00, 0x00, 0x00}, {0x00, 0x31, 0x00, 0x00, 0x00}}},   // Q6_K
};
constexpr IlPf58 kIlPf58_120[] = {
    {14, {{0x00, 0x31, 0x00, 0x00, 0x00}, {0x00, 0x31, 0x00, 0x00, 0x00}, {0x00, 0x00, 0x00, 0x00, 0x00}, {0x00, 0x01, 0x00, 0x00, 0x00}}},   // Q6_K
};
#ifdef STRATA_RTX30_CUDA
// sm_86 under STRATA_RTX30_Q4=1 (il_cc == 861): Q6_K pf3 (hoisted-load exact integer) measured on RTX 3090 Ti
// (mmvq_il_parity --bench --emit-table --pf 0,3,4; 0-ULP bitwise equal to native_mmvq).
// Cuts Q6_K 2560x12288 T=2 40.1->32.0 us (-20%), T=3 45.1->38.0 us (-16%), T=4 57.3->39.2 us (-32%), T=6 81.5->45.8 us (-44%).
constexpr IlPf kIlPf_86[] = {
    {14, {{0x31, 0x31, 0x31, 0x31, 0x31}, {0x00, 0x32, 0x01, 0x32, 0x32}, {0x31, 0x32, 0x31, 0x31, 0x31}}},   // Q6_K
};
constexpr IlPf58 kIlPf58_86[] = {   // rows 4 runs as 2 at 5+ columns
    {14, {{0x00, 0x32, 0x02, 0x02, 0x02}, {0x00, 0x32, 0x32, 0x32, 0x32}, {0x31, 0x02, 0x02, 0x02, 0x02}, {0x00, 0x32, 0x02, 0x02, 0x02}}},   // Q6_K
};
#endif  // STRATA_RTX30_CUDA
// GB10 (DGX Spark, sm_121): read off mmvq_il_parity --bench --emit-table --pf 0,3,6 --rounds 3 on this part (bitwise
// identical to native_mmvq across T=1..8).  Every cell where kIlPf_121 / kIlPf58_121 won carries its winning row count
// in kIlRows_121 / kIlRows58_121 so native_mmvq_il_supported() dispatches the prefetched interleaved kernel; STRATA_MMVQ_IL_121=0,
// STRATA_SM121_PERF=0, or STRATA_DEFAULTS=026 falls back to the shared table and disables 5-8 / pf.
constexpr IlRows kIlRows_121[] = {
    {23, {{0, 0, 1, 1, 0}, {1, 0, 1, 1, 2}, {1, 1, 1, 2, 2}}},   // IQ4_XS
    {12, {{0, 0, 0, 0, 0}, {0, 0, 0, 1, 1}, {0, 0, 4, 0, 0}}},   // Q4_K
    {13, {{0, 0, 0, 1, 1}, {0, 0, 0, 0, 0}, {1, 0, 0, 1, 0}}},   // Q5_K
    {14, {{1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}, {1, 1, 1, 1, 1}}},   // Q6_K
    {11, {{0, 0, 2, 2, 2}, {0, 0, 1, 1, 1}, {1, 0, 4, 1, 1}}},   // Q3_K
};
constexpr IlPf kIlPf_121[] = {
    {23, {{0x00, 0x00, 0x31, 0x31, 0x00}, {0x31, 0x00, 0x31, 0x61, 0x31}, {0x61, 0x61, 0x61, 0x31, 0x61}}},   // IQ4_XS
    {12, {{0x00, 0x00, 0x00, 0x00, 0x00}, {0x00, 0x00, 0x00, 0x61, 0x61}, {0x00, 0x00, 0x04, 0x00, 0x00}}},   // Q4_K
    {13, {{0x00, 0x00, 0x00, 0x31, 0x31}, {0x00, 0x00, 0x00, 0x00, 0x00}, {0x31, 0x00, 0x00, 0x61, 0x00}}},   // Q5_K
    {14, {{0x61, 0x61, 0x61, 0x61, 0x61}, {0x61, 0x31, 0x31, 0x61, 0x31}, {0x31, 0x31, 0x31, 0x31, 0x31}}},   // Q6_K
    {11, {{0x00, 0x00, 0x62, 0x02, 0x62}, {0x00, 0x00, 0x31, 0x61, 0x01}, {0x61, 0x00, 0x31, 0x61, 0x61}}},   // Q3_K
};
constexpr IlPf58 kIlPf58_121[] = {
    {23, {{0x34, 0x02, 0x02, 0x62, 0x64}, {0x02, 0x31, 0x04, 0x04, 0x02}, {0x00, 0x04, 0x04, 0x02, 0x02}, {0x61, 0x31, 0x02, 0x04, 0x04}}},   // IQ4_XS
    {12, {{0x04, 0x01, 0x01, 0x01, 0x01}, {0x04, 0x00, 0x04, 0x01, 0x01}, {0x01, 0x00, 0x01, 0x04, 0x04}, {0x04, 0x01, 0x01, 0x01, 0x01}}},   // Q4_K
    {13, {{0x61, 0x00, 0x61, 0x61, 0x00}, {0x61, 0x00, 0x61, 0x31, 0x61}, {0x01, 0x00, 0x01, 0x01, 0x61}, {0x61, 0x61, 0x61, 0x01, 0x01}}},   // Q5_K
    {14, {{0x31, 0x31, 0x61, 0x31, 0x31}, {0x31, 0x31, 0x61, 0x61, 0x61}, {0x61, 0x61, 0x61, 0x01, 0x01}, {0x31, 0x31, 0x31, 0x31, 0x31}}},   // Q6_K
    {11, {{0x34, 0x32, 0x34, 0x34, 0x02}, {0x32, 0x64, 0x34, 0x02, 0x61}, {0x32, 0x62, 0x62, 0x34, 0x32}, {0x31, 0x61, 0x32, 0x62, 0x62}}},   // Q3_K
};
// Turing (sm_75): read off mmvq_il_parity --bench --emit-table on an RTX 2080 Ti 22 GB (SM 1650 MHz), the same 3% rule.
// The plain multi-column kernels are bound by dp4a throughput on Turing from 2 columns on (IQ4_XS 2560x10240 at 4
// columns 81.1 -> 37.4 us, the Q5_K head 1671 -> 1045 us); bitwise equal to native_mmvq.  No one-column table here:
// the engine's dedicated single-column kernels (native_q3_k_mmvq) sum in another order, and the gain was 0.5%.
constexpr IlRows kIlRows_75[] = {
    {23, {{2, 2, 2, 2, 2}, {2, 2, 4, 2, 4}, {2, 2, 2, 2, 2}}},   // IQ4_XS
    {12, {{0, 4, 2, 4, 4}, {1, 2, 2, 2, 2}, {1, 2, 2, 2, 2}}},   // Q4_K
    {13, {{0, 4, 2, 2, 4}, {1, 4, 2, 2, 2}, {1, 1, 2, 2, 2}}},   // Q5_K
    {14, {{0, 0, 1, 2, 1}, {0, 2, 2, 4, 4}, {0, 4, 4, 4, 4}}},   // Q6_K
    {11, {{1, 2, 4, 4, 4}, {1, 2, 4, 4, 4}, {1, 2, 2, 2, 2}}},   // Q3_K
};
// 147-verify: 5-8 columns (a verify window of 5+ rows) by n_out class, per architecture; 0 = native_mmvq's kernels.  Every
// choice is bitwise native_mmvq's output (mmvq_il_parity, T 1-8), so a table is only speed.  Measured on an RTX PRO 5000
// Blackwell (sm_120) with mmvq_il_parity --bench --emit-table; other cards have no table yet and keep native_mmvq's
// kernels at 5+ columns.  STRATA_MMVQ_IL_WIDE=0 turns the 5-8 column path off.
struct IlRows58 { int type; uint8_t r[4][5]; };
#ifdef STRATA_Q4_LITE
// Turing (sm_75) 5-8 columns: measured on RTX 2080 Ti 22 GB by mmvq_il_parity --bench --emit-table --pf 0,3,4,6 --rounds 3
// (rows 4 runs as 2 at 5+ cols; plain multi -> il cuts dense/head T=5..8 by 20-60%, bitwise equal to native_mmvq).
constexpr IlRows58 kIlRows58_75[] = {
    {23, {{2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}}},   // IQ4_XS
    {12, {{2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {1, 2, 2, 2, 2}}},   // Q4_K
    {13, {{2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {1, 2, 2, 2, 2}, {1, 2, 2, 2, 2}}},   // Q5_K
    {14, {{0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}, {1, 2, 2, 2, 2}, {1, 2, 2, 2, 2}}},   // Q6_K
    {11, {{1, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {1, 2, 2, 2, 2}}},   // Q3_K
};
// Turing (sm_75) hoisted-load exact-integer prefetch table (opt-in STRATA_MMVQ_IL_75_PF=1), 0-ULP bitwise equal.
constexpr IlPf kIlPf_75[] = {
    {23, {{0x41, 0x02, 0x41, 0x32, 0x32}, {0x41, 0x02, 0x32, 0x32, 0x32}, {0x31, 0x02, 0x02, 0x02, 0x02}}},   // IQ4_XS
    {12, {{0x00, 0x42, 0x04, 0x04, 0x04}, {0x61, 0x02, 0x02, 0x02, 0x02}, {0x41, 0x02, 0x02, 0x02, 0x02}}},   // Q4_K
    {13, {{0x00, 0x04, 0x02, 0x04, 0x04}, {0x00, 0x04, 0x04, 0x02, 0x02}, {0x41, 0x04, 0x02, 0x02, 0x02}}},   // Q5_K
    {14, {{0x41, 0x31, 0x32, 0x32, 0x32}, {0x31, 0x04, 0x04, 0x04, 0x04}, {0x31, 0x04, 0x04, 0x04, 0x04}}},   // Q6_K
    {11, {{0x01, 0x42, 0x44, 0x34, 0x44}, {0x31, 0x62, 0x34, 0x44, 0x04}, {0x61, 0x02, 0x42, 0x02, 0x64}}},   // Q3_K
};
constexpr IlPf58 kIlPf58_75[] = {
    {23, {{0x64, 0x64, 0x32, 0x64, 0x64}, {0x04, 0x04, 0x02, 0x04, 0x04}, {0x04, 0x04, 0x04, 0x04, 0x04}, {0x61, 0x04, 0x04, 0x04, 0x04}}},   // IQ4_XS
    {12, {{0x02, 0x04, 0x04, 0x04, 0x04}, {0x61, 0x04, 0x04, 0x04, 0x04}, {0x04, 0x02, 0x04, 0x02, 0x02}, {0x01, 0x02, 0x02, 0x04, 0x04}}},   // Q4_K
    {13, {{0x04, 0x04, 0x02, 0x02, 0x04}, {0x02, 0x02, 0x02, 0x04, 0x02}, {0x01, 0x02, 0x04, 0x04, 0x02}, {0x01, 0x04, 0x04, 0x02, 0x02}}},   // Q5_K
    {14, {{0x00, 0x32, 0x02, 0x02, 0x02}, {0x41, 0x04, 0x04, 0x04, 0x02}, {0x31, 0x02, 0x04, 0x02, 0x02}, {0x31, 0x02, 0x02, 0x02, 0x04}}},   // Q6_K
    {11, {{0x01, 0x42, 0x64, 0x32, 0x02}, {0x02, 0x32, 0x42, 0x64, 0x34}, {0x62, 0x44, 0x04, 0x02, 0x04}, {0x41, 0x34, 0x02, 0x34, 0x32}}},   // Q3_K
};
#endif
constexpr IlRows58 kIlRows58_120[] = {   // 4 = 2 rows a warp here (launch_il_rows)
    {23, {{0, 4, 4, 4, 4}, {0, 4, 2, 4, 2}, {0, 4, 2, 4, 2}, {0, 4, 2, 2, 2}}},   // IQ4_XS
    {12, {{0, 2, 4, 4, 4}, {0, 4, 4, 4, 4}, {0, 2, 2, 2, 2}, {0, 4, 2, 4, 4}}},   // Q4_K
    {13, {{0, 2, 2, 2, 4}, {0, 4, 2, 4, 2}, {0, 2, 4, 2, 2}, {0, 2, 4, 2, 2}}},   // Q5_K
    {14, {{0, 2, 4, 4, 4}, {0, 4, 2, 4, 2}, {0, 2, 4, 2, 2}, {0, 4, 4, 4, 2}}},   // Q6_K
    {11, {{0, 2, 4, 2, 4}, {0, 2, 2, 4, 4}, {0, 2, 2, 2, 4}, {0, 4, 2, 2, 2}}},   // Q3_K
};
constexpr IlRows58 kIlRows58_80[] = {   // CMP 170HX, as kIlRows_80
    {23, {{0, 4, 4, 2, 2}, {0, 2, 4, 4, 4}, {0, 2, 4, 1, 1}, {1, 4, 1, 1, 1}}},   // IQ4_XS
    {12, {{0, 0, 4, 2, 2}, {0, 2, 4, 2, 2}, {0, 2, 4, 4, 4}, {0, 2, 2, 4, 4}}},   // Q4_K
    {13, {{0, 0, 4, 2, 2}, {0, 4, 2, 2, 2}, {0, 4, 4, 2, 4}, {0, 2, 4, 4, 2}}},   // Q5_K
    {14, {{0, 0, 4, 2, 4}, {0, 0, 2, 2, 2}, {0, 2, 2, 2, 2}, {0, 0, 4, 2, 4}}},   // Q6_K
    {11, {{0, 0, 4, 2, 4}, {0, 0, 4, 1, 4}, {0, 0, 1, 1, 1}, {1, 1, 1, 1, 1}}},   // Q3_K
};
constexpr IlRows58 kIlRows58_70[] = {   // V100-SXM2-16GB (200W/1020MHz, two runs agree; rows 4 runs as 2 at 5+ cols)
    {23, {{0, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {2, 2, 2, 2, 2}, {1, 2, 2, 2, 2}}},   // IQ4_XS
    {12, {{0, 1, 2, 2, 2}, {0, 2, 2, 2, 2}, {1, 2, 2, 2, 2}, {1, 2, 2, 2, 2}}},   // Q4_K
    {13, {{0, 1, 2, 2, 2}, {0, 2, 2, 2, 2}, {1, 2, 2, 2, 2}, {0, 2, 2, 2, 2}}},   // Q5_K
    {14, {{0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}, {0, 2, 2, 2, 2}}},   // Q6_K
    {11, {{0, 1, 2, 1, 1}, {1, 2, 2, 2, 2}, {1, 2, 2, 2, 2}, {1, 2, 1, 1, 1}}},   // Q3_K
};
#ifdef STRATA_RTX30_CUDA
constexpr IlRows58 kIlRows58_86[] = {   // RTX 3090 Ti (sm_86, STRATA_RTX30_Q4=1; rows 4 runs as 2 at 5+ cols)
    {23, {{0, 0, 2, 2, 2}, {0, 2, 4, 2, 2}, {0, 4, 2, 2, 2}, {1, 2, 1, 1, 1}}},   // IQ4_XS
    {12, {{0, 4, 2, 2, 2}, {0, 0, 4, 4, 4}, {0, 2, 2, 2, 2}, {0, 1, 4, 4, 4}}},   // Q4_K
    {13, {{0, 2, 2, 2, 2}, {0, 1, 4, 4, 4}, {0, 4, 2, 2, 4}, {0, 1, 1, 4, 2}}},   // Q5_K
    {14, {{0, 2, 2, 2, 2}, {0, 4, 4, 2, 2}, {0, 4, 4, 2, 2}, {0, 4, 1, 4, 4}}},   // Q6_K
    {11, {{0, 0, 2, 2, 4}, {0, 4, 1, 1, 1}, {0, 4, 4, 4, 4}, {0, 4, 4, 4, 4}}},   // Q3_K
};
#endif  // STRATA_RTX30_CUDA
constexpr IlRows58 kIlRows58_121[] = {   // GB10 (DGX Spark, sm_121), mmvq_il_parity --bench --emit-table --pf 0,3,6
    {23, {{4, 2, 2, 4, 4}, {2, 4, 4, 4, 2}, {0, 4, 4, 2, 2}, {1, 1, 2, 4, 4}}},   // IQ4_XS
    {12, {{4, 1, 1, 1, 1}, {4, 0, 4, 1, 1}, {1, 0, 1, 4, 4}, {4, 1, 1, 1, 1}}},   // Q4_K
    {13, {{2, 0, 2, 4, 0}, {1, 0, 1, 1, 1}, {1, 0, 1, 1, 1}, {2, 1, 2, 1, 1}}},   // Q5_K
    {14, {{1, 1, 1, 2, 1}, {1, 1, 1, 1, 1}, {1, 4, 2, 1, 1}, {1, 1, 1, 1, 2}}},   // Q6_K
    {11, {{4, 2, 4, 4, 2}, {2, 4, 4, 2, 1}, {2, 4, 2, 4, 4}, {1, 1, 2, 4, 2}}},   // Q3_K
};
struct Il58Arch { int cc; const IlRows58* t; size_t n; };
constexpr IlRows58 kIlRows58_89[] = {   // Ada RTX 4070 (sm_89): mmvq_il_parity --bench --emit-table (bitwise)
    {23, {{0, 4, 4, 2, 2}, {0, 4, 2, 2, 2}, {0, 2, 2, 2, 2}, {0, 1, 1, 1, 1}}},   // IQ4_XS
    {12, {{0, 2, 2, 2, 2}, {0, 4, 2, 4, 4}, {0, 2, 2, 4, 4}, {0, 4, 2, 2, 2}}},   // Q4_K
    {13, {{0, 2, 2, 2, 2}, {1, 4, 4, 4, 4}, {0, 4, 4, 2, 2}, {0, 1, 2, 2, 2}}},   // Q5_K
    {14, {{0, 2, 1, 4, 4}, {0, 2, 4, 2, 2}, {2, 2, 4, 2, 2}, {0, 1, 1, 4, 4}}},   // Q6_K
    {11, {{2, 4, 2, 2, 4}, {0, 1, 1, 1, 1}, {0, 1, 1, 1, 1}, {0, 4, 2, 4, 2}}},   // Q3_K
};
constexpr Il58Arch kIl58Arch[] = {
    {70, kIlRows58_70, sizeof(kIlRows58_70) / sizeof(IlRows58)},
#ifdef STRATA_Q4_LITE
    {75, kIlRows58_75, sizeof(kIlRows58_75) / sizeof(IlRows58)},
#endif
    {80, kIlRows58_80, sizeof(kIlRows58_80) / sizeof(IlRows58)},
    {89, kIlRows58_89, sizeof(kIlRows58_89) / sizeof(IlRows58)},
#ifdef STRATA_RTX30_CUDA
    {861, kIlRows58_86, sizeof(kIlRows58_86) / sizeof(IlRows58)},   // sm_86 under STRATA_RTX30_Q4=1
#endif  // STRATA_RTX30_CUDA
    {120, kIlRows58_120, sizeof(kIlRows58_120) / sizeof(IlRows58)},
    {1201, kIlRows58_120, sizeof(kIlRows58_120) / sizeof(IlRows58)},   // a 12.0 card with 80+ SMs (il_cc)
    {121, kIlRows58_121, sizeof(kIlRows58_121) / sizeof(IlRows58)},   // GB10 (DGX Spark, sm_121)
};
// One column: rows a warp by n_out class, 0 = native_mmvq's single-column kernels (STRATA_MMVQ_IL_T1=0 turns this off).
struct Il1Rows { int type; uint8_t r[5]; };
constexpr Il1Rows kIl1Rows_86[] = {
    {11, {0, 1, 1, 1, 1}},   // Q3_K: 2560x10240 60 -> 43 us, 6144x2560 30 -> 26 us on the A4000
};
// Ada (sm_89): the RTX 4070 and the RTX 4080 runs gave the same one-column row (only Q3_K takes the interleaved kernel)
constexpr Il1Rows kIl1Rows_89[] = {
    {11, {0, 0, 1, 1, 1}},   // Q3_K
};
// Tesla P40 (sm_61), the same three runs: IQ4_XS 2560x10240 102 -> 58 us, the Q5_K head 1754 -> 1507 us
constexpr Il1Rows kIl1Rows_61[] = {
    {23, {2, 2, 4, 4, 4}},   // IQ4_XS
    {13, {0, 0, 0, 2, 2}},   // Q5_K
    {11, {0, 0, 2, 2, 2}},   // Q3_K
};
constexpr Il1Rows kIl1Rows_80[] = {   // CMP 170HX, as kIlRows_80
    {23, {0, 0, 1, 4, 1}},   // IQ4_XS
    {12, {0, 0, 2, 2, 2}},   // Q4_K
    {13, {0, 0, 0, 4, 1}},   // Q5_K
    {11, {0, 0, 2, 2, 2}},   // Q3_K
};
constexpr Il1Rows kIl1Rows_70[] = {   // V100-SXM2-16GB (200W/1020MHz, two runs agree)
    {23, {1, 0, 4, 1, 1}},   // IQ4_XS
    {12, {0, 0, 4, 2, 2}},   // Q4_K
    {13, {0, 0, 4, 4, 4}},   // Q5_K
    {11, {0, 2, 2, 2, 2}},   // Q3_K
};
struct Il1Arch { int cc; const Il1Rows* t; size_t n; };
constexpr Il1Arch kIl1Arch[] = {
    {70, kIl1Rows_70, sizeof(kIl1Rows_70) / sizeof(Il1Rows)},
    {80, kIl1Rows_80, sizeof(kIl1Rows_80) / sizeof(Il1Rows)},
    {61, kIl1Rows_61, sizeof(kIl1Rows_61) / sizeof(Il1Rows)},
    {86, kIl1Rows_86, sizeof(kIl1Rows_86) / sizeof(Il1Rows)},
#ifdef STRATA_RTX30_CUDA
    {861, kIl1Rows_86, sizeof(kIl1Rows_86) / sizeof(Il1Rows)},   // sm_86 under STRATA_RTX30_Q4=1
#endif  // STRATA_RTX30_CUDA
    {89, kIl1Rows_89, sizeof(kIl1Rows_89) / sizeof(Il1Rows)},   // Ada: the RTX 4070 and 4080 agree
};
bool il_env_on(const char* name) {
    const char* v = std::getenv(name);
    return v == nullptr || v[0] != '0';
}
bool il_t1_on() { static const bool on = il_env_on("STRATA_MMVQ_IL_T1"); return on; }
bool il_q3k_on() { static const bool on = il_env_on("STRATA_MMVQ_IL_Q3K"); return on; }
// #3453: sm_89's own tables (kIlRows_89 / kIl1Rows_89) are ON by default on compute capability 8.9 only (owner decision, 0.2.7; no sm_89 card
// has run mmvq_il_parity or an end-to-end A/B for us, the reporter tests and reports back).  STRATA_MMVQ_IL_89=0 gives an Ada card what it
// answered before (the shared table, no one-column row) and so does STRATA_DEFAULTS=026; STRATA_MMVQ_IL_89=1 wins over that master switch
// (sm120_series.hpp mmvq_il_89_resolve).  Cached once; the lookup runs on the host once a launch.
bool il_89_opt_in() {
    static const bool on = strata::mmvq_il_89_resolve(std::getenv("STRATA_MMVQ_IL_89"), false, 89, strata::qwen_defaults_026());
    return on;
}
struct IlArch { int cc; const IlRows* t; size_t n; };
constexpr IlArch kIlArch[] = {
    {60, kIlRows_60, sizeof(kIlRows_60) / sizeof(IlRows)},   // Pascal GP100: measured on a Tesla P100
    {61, kIlRows_61, sizeof(kIlRows_61) / sizeof(IlRows)},   // Pascal with dp4a: measured on a Tesla P40
    {75, kIlRows_75, sizeof(kIlRows_75) / sizeof(IlRows)},   // Turing: measured on an RTX 2080 Ti
    {70, kIlRows_70, sizeof(kIlRows_70) / sizeof(IlRows)},   // Volta: PR 1401, measured on a V100-SXM2
    {80, kIlRows_80, sizeof(kIlRows_80) / sizeof(IlRows)},   // sm_80: measured on a CMP 170HX
    {86, kIlRows_86, sizeof(kIlRows_86) / sizeof(IlRows)},   // 143-dense: RTX A4000 with the real shapes (Q3_K added)
#ifdef STRATA_RTX30_CUDA
    {861, kIlRows_86_rtx30, sizeof(kIlRows_86_rtx30) / sizeof(IlRows)},   // STRATA_RTX30_Q4=1 on sm_86 (RTX 3090 Ti measured)
#endif  // STRATA_RTX30_CUDA
    {89, kIlRows_89, sizeof(kIlRows_89) / sizeof(IlRows)},   // Ada: the cells where an RTX 4070 and an RTX 4080 agree
    // 147-verify: RTX PRO 5000 Blackwell (110 SMs).  Only 12.0 cards with 80+ SMs (il_cc's 1201) take it: the shared table
    // was measured on an RTX 5070 (48 SMs) and stays that card's
    {1201, kIlRows_120, sizeof(kIlRows_120) / sizeof(IlRows)},
    {121, kIlRows_121, sizeof(kIlRows_121) / sizeof(IlRows)},         // GB10 (DGX Spark, sm_121)
};
// STRATA_MMVQ_IL_ROWS="type:ncols:r0,r1,r2,r3,r4;..." overrides single rows of the table for every card (type = ggml
// type 23/12/13/14, ncols 2-4, r* = rows a warp 0/1/2/4 for the five n_out classes).  Parsed once.
struct IlEnvRow { int type, ncols; uint8_t r[5]; };
const std::vector<IlEnvRow>& il_env_rows() {
    static const std::vector<IlEnvRow> v = [] {
        std::vector<IlEnvRow> out;
        const char* e = std::getenv("STRATA_MMVQ_IL_ROWS");
        if (!e) return out;
        std::string str(e);
        size_t pos = 0;
        while (pos < str.size()) {
            size_t end = str.find(';', pos);
            if (end == std::string::npos) end = str.size();
            int t = 0, n = 0, r[5] = {0, 0, 0, 0, 0}, used = 0;
            if (std::sscanf(str.substr(pos, end - pos).c_str(), "%d:%d:%d,%d,%d,%d,%d%n", &t, &n, &r[0], &r[1], &r[2], &r[3],
                            &r[4], &used) >= 7 && n >= 1 && n <= 4) {
                IlEnvRow x{t, n, {}};
                bool ok = true;
                for (int i = 0; i < 5; ++i) { ok = ok && (r[i] == 0 || r[i] == 1 || r[i] == 2 || r[i] == 4); x.r[i] = (uint8_t) r[i]; }
                if (ok) out.push_back(x);
                else std::fprintf(stderr, "strata: STRATA_MMVQ_IL_ROWS: rows must be 0/1/2/4 - entry ignored\n");
            } else {
                std::fprintf(stderr, "strata: STRATA_MMVQ_IL_ROWS: cannot read '%s' (type:ncols:r0,r1,r2,r3,r4) - ignored\n",
                             str.substr(pos, end - pos).c_str());
            }
            pos = end + 1;
        }
        return out;
    }();
    return v;
}
}  // namespace
// The rows a warp for a card of compute capability `cc` (major * 10 + minor); 0: native_mmvq's kernels.  Pure, so a test
// can check every architecture's table without that card.
int native_mmvq_il_rows_for(int cc, int type, int ncols, int n_out) {
    if (ncols < 1 || ncols > 8) return 0;
    const int cls = n_out < 2048 ? 0 : n_out < 4096 ? 1 : n_out < 8192 ? 2 : n_out < 12288 ? 3 : 4;
    if (ncols > 4) {   // 147-verify: 5..8 columns, only where a card measured its table (sm_89 remains opt-in via STRATA_MMVQ_IL_89)
        static const bool wide = il_env_on("STRATA_MMVQ_IL_WIDE");
        if (!wide) return 0;
        if (type == 11 && !il_q3k_on()) return 0;
        for (const Il58Arch& a : kIl58Arch)
            if (a.cc == cc && (cc != 89 || il_89_opt_in()))
                for (size_t i = 0; i < a.n; ++i)
                    if (a.t[i].type == type) return a.t[i].r[ncols - 5][cls];
        return 0;
    }
    for (const IlEnvRow& e : il_env_rows())
        if (e.type == type && e.ncols == ncols) return e.r[cls];
    if (ncols == 1) {   // 143-dense: one column (the plain q8_1 blocks, no interleaved copy); STRATA_MMVQ_IL_T1=0 turns it off
        if (!il_t1_on()) return 0;
        for (const Il1Arch& a : kIl1Arch)
            if (a.cc == cc && (cc != 89 || il_89_opt_in()))
                for (size_t i = 0; i < a.n; ++i)
                    if (a.t[i].type == type) return a.t[i].r[cls];
        return 0;
    }
    if (type == 11 && !il_q3k_on()) return 0;   // STRATA_MMVQ_IL_Q3K=0: Q3_K keeps native_mmvq's kernels
    const IlRows* t = kIlRowsShared;
    size_t n = sizeof(kIlRowsShared) / sizeof(IlRows);
    static const bool own120 = il_env_on("STRATA_MMVQ_IL_120");   // 147-verify: =0 gives a big 12.0 card the shared table again
    for (const IlArch& a : kIlArch)
        if (a.cc == cc && a.t != nullptr && (cc != 1201 || own120) && (cc != 89 || il_89_opt_in())) { t = a.t; n = a.n; }
    for (size_t i = 0; i < n; ++i)
        if (t[i].type == type) return t[i].r[ncols - 2][cls];
    return 0;
}
namespace {
int il_cc() {
#if defined(__HIPCC__)
    static const int hip_cc = [] {
        const char* v = std::getenv("STRATA_HIP_MMVQ_IL");
        return (v != nullptr && std::atoi(v) != 0) ? 80 : 0;
    }();
    return hip_cc;
#else
    static int cc[16] = {};   // by device ordinal, 0 unknown
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 0;
    if (cc[dev] == 0) {
        int maj = 0, mnr = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
            cudaDeviceGetAttribute(&mnr, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) { cudaGetLastError(); return 0; }
        cc[dev] = maj * 10 + mnr;
        // 147-verify: a 12.0 card with 80+ SMs (RTX PRO 5000 / 6000, RTX 5080 / 5090) answers 1201, its own table's key;
        // a smaller one (RTX 5070: 48 SMs) keeps 120 and the shared table it was measured into
        int sms = 0;
        if (cc[dev] == 120 && cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && sms >= 80)
            cc[dev] = 1201;
#ifdef STRATA_RTX30_CUDA
        if (cc[dev] == 86 && strata::core::rtx30_q4_active(dev) &&
            strata::core::rtx30_q4_env_sub("STRATA_RTX30_Q4_MMVQ_IL58", true))
            cc[dev] = 861;
#endif  // STRATA_RTX30_CUDA
        // STRATA_MMVQ_IL_SM80=0: an sm_80 card takes the shared table as before kIlRows_80 (A/B)
        if (cc[dev] == 80 && !strata::sm80_default_on(std::getenv("STRATA_MMVQ_IL_SM80"), strata::qwen_defaults_026())) cc[dev] = 81;   // =0 or STRATA_DEFAULTS=026
        // STRATA_MMVQ_IL_121=0 / STRATA_SM121_PERF=0 / STRATA_DEFAULTS=026: GB10 falls back to the shared table
        if (cc[dev] == 121 && (!strata::sm121_series() || strata::qwen_defaults_026() || !il_env_on("STRATA_MMVQ_IL_121"))) cc[dev] = 1210;
        if (cc[dev] == 72) cc[dev] = 70;   // Jetson Xavier (sm_72) uses the Volta (sm_70) interleaved tables
        cudaGetLastError();
    }
    return cc[dev];
#endif
}
int il_rows(int type, int ncols, int n_out) {
    // the sm_86 Qwen4 cells carry their own rows (a cell may take the interleaved kernel where the rows table has 0,
    // e.g. the Q6_K head at 2 columns); STRATA_MMVQ_IL_PF set (=0 included) keeps the rows table
    if (const int t = il_pf_86_q4(type, ncols, n_out); t != 0) return t & 15;
    return native_mmvq_il_rows_for(il_cc(), type, ncols, n_out);
}
#ifdef STRATA_Q4_LITE
bool sm75_il_pf_on() {
    static const bool on = [] { const char* v = std::getenv("STRATA_MMVQ_IL_75_PF"); return v != nullptr && std::atoi(v) != 0; }();
    return on;
}
#endif
int il_pf_table(int type, int ncols, int n_out) {
    const int cc = il_cc();
#ifdef STRATA_Q4_LITE
#ifdef STRATA_RTX30_CUDA
    if ((cc != 80 && cc != 70 && cc != 75 && cc != 861 && cc != 1201 && cc != 121) || ncols < 2 || ncols > 8) return 0;
#else
    if ((cc != 80 && cc != 70 && cc != 75 && cc != 1201 && cc != 121) || ncols < 2 || ncols > 8) return 0;
#endif
    const int cls = n_out < 2048 ? 0 : n_out < 4096 ? 1 : n_out < 8192 ? 2 : n_out < 12288 ? 3 : 4;
    if (ncols <= 4) {
#ifdef STRATA_RTX30_CUDA
        const IlPf* tbl = cc == 70 ? kIlPf_70 : cc == 75 ? kIlPf_75 : cc == 861 ? kIlPf_86 : cc == 1201 ? kIlPf_120 : cc == 121 ? kIlPf_121 : kIlPf_80;
        const size_t n = cc == 70 ? sizeof(kIlPf_70) / sizeof(IlPf) : cc == 75 ? sizeof(kIlPf_75) / sizeof(IlPf)
                       : cc == 861 ? sizeof(kIlPf_86) / sizeof(IlPf) : cc == 1201 ? sizeof(kIlPf_120) / sizeof(IlPf)
                       : cc == 121 ? sizeof(kIlPf_121) / sizeof(IlPf) : sizeof(kIlPf_80) / sizeof(IlPf);
#else
        const IlPf* tbl = cc == 70 ? kIlPf_70 : cc == 75 ? kIlPf_75 : cc == 1201 ? kIlPf_120 : cc == 121 ? kIlPf_121 : kIlPf_80;
        const size_t n = cc == 70 ? sizeof(kIlPf_70) / sizeof(IlPf) : cc == 75 ? sizeof(kIlPf_75) / sizeof(IlPf)
                       : cc == 1201 ? sizeof(kIlPf_120) / sizeof(IlPf) : cc == 121 ? sizeof(kIlPf_121) / sizeof(IlPf) : sizeof(kIlPf_80) / sizeof(IlPf);
#endif
        for (size_t i = 0; i < n; ++i)
            if (tbl[i].type == type) return tbl[i].v[ncols - 2][cls];
    } else {
#ifdef STRATA_RTX30_CUDA
        const IlPf58* tbl = cc == 70 ? kIlPf58_70 : cc == 75 ? kIlPf58_75 : cc == 861 ? kIlPf58_86 : cc == 1201 ? kIlPf58_120 : cc == 121 ? kIlPf58_121 : kIlPf58_80;
        const size_t n = cc == 70 ? sizeof(kIlPf58_70) / sizeof(IlPf58) : cc == 75 ? sizeof(kIlPf58_75) / sizeof(IlPf58)
                       : cc == 861 ? sizeof(kIlPf58_86) / sizeof(IlPf58) : cc == 1201 ? sizeof(kIlPf58_120) / sizeof(IlPf58)
                       : cc == 121 ? sizeof(kIlPf58_121) / sizeof(IlPf58) : sizeof(kIlPf58_80) / sizeof(IlPf58);
#else
        const IlPf58* tbl = cc == 70 ? kIlPf58_70 : cc == 75 ? kIlPf58_75 : cc == 1201 ? kIlPf58_120 : cc == 121 ? kIlPf58_121 : kIlPf58_80;
        const size_t n = cc == 70 ? sizeof(kIlPf58_70) / sizeof(IlPf58) : cc == 75 ? sizeof(kIlPf58_75) / sizeof(IlPf58)
                       : cc == 1201 ? sizeof(kIlPf58_120) / sizeof(IlPf58) : cc == 121 ? sizeof(kIlPf58_121) / sizeof(IlPf58) : sizeof(kIlPf58_80) / sizeof(IlPf58);
#endif
        for (size_t i = 0; i < n; ++i)
            if (tbl[i].type == type) return tbl[i].v[ncols - 5][cls];
    }
#else
#ifdef STRATA_RTX30_CUDA
    if ((cc != 80 && cc != 70 && cc != 861 && cc != 1201 && cc != 121) || ncols < 2 || ncols > 8) return 0;
#else  // not STRATA_RTX30_CUDA: the base text
    if ((cc != 80 && cc != 70 && cc != 1201 && cc != 121) || ncols < 2 || ncols > 8) return 0;
#endif  // STRATA_RTX30_CUDA
    const int cls = n_out < 2048 ? 0 : n_out < 4096 ? 1 : n_out < 8192 ? 2 : n_out < 12288 ? 3 : 4;
    if (ncols <= 4) {
#ifdef STRATA_RTX30_CUDA
        const IlPf* tbl = cc == 70 ? kIlPf_70 : cc == 861 ? kIlPf_86 : cc == 1201 ? kIlPf_120 : cc == 121 ? kIlPf_121 : kIlPf_80;
        const size_t n = cc == 70 ? sizeof(kIlPf_70) / sizeof(IlPf) : cc == 861 ? sizeof(kIlPf_86) / sizeof(IlPf)
                       : cc == 1201 ? sizeof(kIlPf_120) / sizeof(IlPf) : cc == 121 ? sizeof(kIlPf_121) / sizeof(IlPf) : sizeof(kIlPf_80) / sizeof(IlPf);
#else  // not STRATA_RTX30_CUDA: the base text
        const IlPf* tbl = cc == 70 ? kIlPf_70 : cc == 1201 ? kIlPf_120 : cc == 121 ? kIlPf_121 : kIlPf_80;
        const size_t n = cc == 70 ? sizeof(kIlPf_70) / sizeof(IlPf) : cc == 1201 ? sizeof(kIlPf_120) / sizeof(IlPf)
                       : cc == 121 ? sizeof(kIlPf_121) / sizeof(IlPf) : sizeof(kIlPf_80) / sizeof(IlPf);
#endif  // STRATA_RTX30_CUDA
        for (size_t i = 0; i < n; ++i)
            if (tbl[i].type == type) return tbl[i].v[ncols - 2][cls];
    } else {
#ifdef STRATA_RTX30_CUDA
        const IlPf58* tbl = cc == 70 ? kIlPf58_70 : cc == 861 ? kIlPf58_86 : cc == 1201 ? kIlPf58_120 : cc == 121 ? kIlPf58_121 : kIlPf58_80;
        const size_t n = cc == 70 ? sizeof(kIlPf58_70) / sizeof(IlPf58) : cc == 861 ? sizeof(kIlPf58_86) / sizeof(IlPf58)
                       : cc == 1201 ? sizeof(kIlPf58_120) / sizeof(IlPf58) : cc == 121 ? sizeof(kIlPf58_121) / sizeof(IlPf58) : sizeof(kIlPf58_80) / sizeof(IlPf58);
#else  // not STRATA_RTX30_CUDA: the base text
        const IlPf58* tbl = cc == 70 ? kIlPf58_70 : cc == 1201 ? kIlPf58_120 : cc == 121 ? kIlPf58_121 : kIlPf58_80;
        const size_t n = cc == 70 ? sizeof(kIlPf58_70) / sizeof(IlPf58) : cc == 1201 ? sizeof(kIlPf58_120) / sizeof(IlPf58)
                       : cc == 121 ? sizeof(kIlPf58_121) / sizeof(IlPf58) : sizeof(kIlPf58_80) / sizeof(IlPf58);
#endif  // STRATA_RTX30_CUDA
        for (size_t i = 0; i < n; ++i)
            if (tbl[i].type == type) return tbl[i].v[ncols - 5][cls];
    }
#endif
    return 0;
}
// sm_86 (RTX 3090), the Qwen4-35B-A3B UD-IQ4_XS shapes, STRATA_MMVQ_IL_86Q=1 (opt-in; a STRATA_MMVQ_IL_PF or
// STRATA_MMVQ_IL_ROWS that is set and STRATA_MMVQ_IL_WIDE=0 win): the dense Q5_K ones (attn_gate 2048 -> 4096, class 2; attn_qkv
// 2048 -> 8192, class 3), back-to-back calls, median of 3 passes, every variant x rows 1/2/4 checked bitwise against today's:
//   2 columns: variant 4 (pf 0, 5 loads, exact) qkv 19.5 -> 17.0 us, gate 10.6 -> 9.8
//   3 columns: today's kernel (no variant or rows count beat it)
//   4 columns: variant 6 (pf 0, 4 loads)          qkv 22.2 -> 20.4 us, gate 13.6 -> 12.3
// and the verify LM head (Q6_K 2048 -> 248320, class 4), one call each, median of 3: variant 3 at 2 rows a warp,
//   2 columns 555 -> 483 us (today: b6_mmvq_rows, STRATA_B6_MMVQ_ROWS=1), 3 columns 534 -> 490, 4 columns 561 -> 511
// (b6 is bitwise the default exact layout, the interleaved kernels bitwise native_mmvq: the same bits throughout)
constexpr IlPf kIlPf_86_q4[] = {
    {13, {{0, 0, 0x41, 0x41, 0}, {0, 0, 0, 0, 0}, {0, 0, 0x61, 0x61, 0}}},   // Q5_K
    {14, {{0, 0, 0, 0, 0x32}, {0, 0, 0, 0, 0x32}, {0, 0, 0, 0, 0x32}}},      // Q6_K (the head)
};
// 5..8 columns (MTP windows of 5+, lookup windows, and the batch server's windows of 5..8 slots; without these cells
// native_mmvq_il declines past 4 columns unless STRATA_MMVQ_IL_WIDE, and the call runs b6_mmvq_rows): today's kernel
// (variant 0) at 2 rows a warp (launch_il_rows maps 4 to 2 past 4 columns; the bench rows 2 / 4 / 8 tie).  RTX 3090 at 350 W, lowt_bench (cold weights), median of 3, b6 rows -> il:
//   Q5_K 2048 -> 4096  T5 14.9 -> 13.6 us, T6 18.2 -> 16.3, T7 19.8 -> 17.1, T8 24.0 -> 18.8
//   Q5_K 2048 -> 8192  T5 27.1 -> 23.3,    T6 32.9 -> 28.1, T7 35.9 -> 29.5, T8 44.6 -> 31.8
//   Q6_K head 248320   T5 987 -> 789,      T6 1145 -> 842,  T7 1240 -> 913,  T8 1475 -> 1021
// (every hash equal: the interleaved kernels are bitwise native_mmvq, b6 bitwise its default layout)
constexpr IlPf58 kIlPf58_86_q4[] = {
    {13, {{0, 0, 0x02, 0x02, 0}, {0, 0, 0x02, 0x02, 0}, {0, 0, 0x02, 0x02, 0}, {0, 0, 0x02, 0x02, 0}}},   // Q5_K
    {14, {{0, 0, 0, 0, 0x02}, {0, 0, 0, 0, 0x02}, {0, 0, 0, 0, 0x02}, {0, 0, 0, 0, 0x02}}},              // Q6_K (the head)
};
int g_tune_rows = 0;   // native_mmvq_il_tune (tests, benchmarks): rows a warp for every shape (0: the table)
