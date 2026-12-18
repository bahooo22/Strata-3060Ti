# src/kernels/cuda layout

One subdirectory = one feature. Every part of that feature lives in its directory.
The public contracts stay in `engine/include/strata/kernels/`; this directory is implementation only.

| directory | feature | files | what is inside |
|---|---|---|---|
| `common/` | shared device helpers | `s26_tsum.cuh` | the s26 tree-sum template; the five includers are listed under Rules |
| `dense_tc/` | dense tensor-core GEMM | `dense_i8_tc.cu`, `dense_i8_tc_quant.cuh`, `dense_i8_tc_core.cuh`, `dense_i8_tc_decode.cuh`, `dense_i8_tc_prefill.cuh`, `dense_i8_tc_l2act.cuh`, `dense_i8_tc_r97.cuh`, `dense_q6k_cpasync.cuh` | the INT8 dense tensor-core kernels: entry/dispatch (`.cu`) plus the quantizer, core evaluator, decode/verify, prefill, L2-act and R97 (`__HIPCC__`-only) parts; and the Q6_K cp.async staging kernel (`dense_q6k_cpasync.cuh`) |
| `mmvq/` | quantised matvec | `native_mmvq.cu`, `native_mmvq_blocks.cuh`, `native_mmvq_kernels_k.cuh`, `native_mmvq_traits.cuh`, `native_mmvq_multi.cuh`, `native_mmvq_variants.cuh`, `rdna_mmvq.cu`, `q8_1_il.cuh`, `q8_sm60.cuh` | the CUDA MMVQ kernels: entry/dispatch (`.cu`) plus the quant constants and block structs, the ncols=1 oracle kernels, the multi-column traits, the multi kernel and B6 layout, and the format variants (V70, R97, IL, wave64, packed); the RDNA variant, the interleaved Q8_1 layout, the sm_60 Q8_0 decode kernels |
| `iq/` | i-quant experts | `iq_kernels.cu`, `tq_lut_i8.cuh`, `nib_gu_proto.cuh`, `i8_expert.cuh`, `i8h_volta.cuh`, `moe_sh9_q4.cuh`, `moe_tc_kq_w64.cuh` | the IQ2/IQ3/IQ4 expert kernels, the trellis int8 codebook, the staged-once 4-bit gate/up kernel, the OWN-I8 int8 expert tiles with the Volta tensor-core form, the shared-9th-route Q4 MoE kernels |

Rules:

- a feature's public face is its contract header in `include/strata/kernels/`; a catalogue holds implementation only;
- dependencies point down this table only, no cycles;
- `common/s26_tsum.cuh` is the shared file; its includers are `dflash2.cu`, `fused_gr.cu`,
  `native_bf16.cu` (root: `common/s26_tsum.cuh`) and `iq/iq_kernels.cu`, `mmvq/native_mmvq.cu`
  (`../common/s26_tsum.cuh`);
- the `.cu` files still at this directory's root are not yet catalogued; they move into their feature
  directories in the following layout commits, and the splitting commits bring each part to or below
  600 lines. Until then a root file without a row here is not a violation.