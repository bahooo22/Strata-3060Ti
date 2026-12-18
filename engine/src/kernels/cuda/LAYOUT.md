# src/kernels/cuda layout

One subdirectory = one feature. Every part of that feature lives in its directory.
The public contracts stay in `engine/include/strata/kernels/`; this directory is implementation only.

| directory | feature | files | what is inside |
|---|---|---|---|
| `common/` | shared device helpers | `s26_tsum.cuh` | the s26 tree-sum template; the five includers are listed under Rules |
| `dense_tc/` | dense tensor-core GEMM | `dense_i8_tc.cu`, `dense_i8_tc_quant.cuh`, `dense_i8_tc_core.cuh`, `dense_i8_tc_decode.cuh`, `dense_i8_tc_prefill.cuh`, `dense_i8_tc_l2act.cuh`, `dense_i8_tc_r97.cuh`, `dense_q6k_cpasync.cuh` | the INT8 dense tensor-core kernels: entry/dispatch (`.cu`) plus the quantizer, core evaluator, decode/verify, prefill, L2-act and R97 (`__HIPCC__`-only) parts; and the Q6_K cp.async staging kernel (`dense_q6k_cpasync.cuh`) |
| `mmvq/` | quantised matvec | `native_mmvq.cu`, `native_mmvq_blocks.cuh`, `native_mmvq_kernels_k.cuh`, `native_mmvq_traits.cuh`, `native_mmvq_multi.cuh`, `native_mmvq_variants.cuh`, `rdna_mmvq.cu`, `q8_1_il.cuh`, `q8_sm60.cuh` | the CUDA MMVQ kernels: entry/dispatch (`.cu`) plus the quant constants and block structs, the ncols=1 oracle kernels, the multi-column traits, the multi kernel and B6 layout, and the format variants (V70, R97, IL, wave64, packed); the RDNA variant, the interleaved Q8_1 layout, the sm_60 Q8_0 decode kernels |
| `iq/` | i-quant experts | `iq_kernels.cu`, `iq_vecdot.cuh`, `iq_ud.cuh`, `iq_tq.cuh`, `iq_fmt.cuh`, `iq_mmvq.cuh`, `iq_experts.cuh`, `iq_expdec.cuh`, `iq_q8_1.cuh`, `iq_dequant.cuh`, `iq_s26.cuh`, `iq_stream_b.cuh`, `iq_expdec_launch.cuh`, `iq_down_ws.cuh`, `iq_nibble.cuh`, `iq_amd.cuh`, `iq_i8_sh9.cuh`, `iq_r97_wmma.cuh`, `iq_grouped.cuh`, `tq_lut_i8.cuh`, `nib_gu_proto.cuh`, `i8_expert.cuh`, `i8h_volta.cuh`, `moe_sh9_q4.cuh`, `moe_tc_kq_w64.cuh` | the IQ2/IQ3/IQ4 expert kernels: entry/dispatch (`.cu`) plus the vector-dot anchors, UD dequant, trellis helpers, format dispatch, MMVQ expert kernels, expert matvec, decode experts, Q8_1, dequant, S2/S6, stream-B, decode launches, down-projection, nibble, AMD (`STRATA_EXP_LAYOUTS`), shared-9th-route I8, R97 WMMA and grouped i8 parts; the trellis int8 codebook, the staged-once 4-bit gate/up kernel, the OWN-I8 int8 expert tiles with the Volta tensor-core form, the shared-9th-route Q4 MoE kernels |
| `gr/` | gated recurrence kernels | `fused_gr.cu`, `gr_single.cuh`, `gr_multi.cuh`, `gr_v3_read.cuh`, `gr_split_staged.cuh`, `gr_env.cuh`, `gr_v70.cuh`, `gr_launch_multi.cuh`, `gr_fast_kernels.cuh`, `gr_q8.cuh`, `gr_q8_fast.cuh`, `gr_q8_sm70_v2.cuh`, `gr_q8_tc.cuh`, `gr_q8_q4.cuh`, `gr_soa128.cuh`, `gr_q8_launch.cuh`, `gr_wide.cuh`, `gr_r97.cuh`, `gr_r97_wmma.cuh`, `gr_selftest.cuh`, `gr_rdna_check.cuh`, `gr_persist.cuh`, `gr.cu`, `rdna_gr.cu`, `native_gr_norm.cu`, `native_gr_postops.cu` | the GR feature: the fused GR/hyper-connection kernels - entry/dispatch (`.cu`) plus the twenty-one `.cuh` parts of the fused read (single/multi/v3/split-staged reads, env knobs, the V70 Volta read, launch dispatch, the latency-hidden fast kernels, the Q8 path with its base/fast/sm70-v2/tensor-core/q4-sm120 kernels, the SoA128 repack, the single-pass Wide and R97 exact/WMMA reads, the selftest, the RDNA check and the persistent kernel), the GR entry/dispatch, the RDNA variant, and the native norm and postops kernels |
| `qsa/` | QSA cache, indexer, attention and selection | `qsa.cu`, `qsa_decode_attn.cu`, `qsa_pattn.cu`, `qsa_prompt_attn.cu`, `qsa_scores_gfx1100_test.cu`, `qsa_select.cu`, `native_qsa.cu`, `native_qsa_indexer.cu`, `native_qsa_score.cu` | the QSA feature: the entry/dispatch `.cu` files, the cache/indexer/attention kernels, the selection and decode/prompt scorers, and the native variants; the monoliths (`qsa_select.cu`, `qsa_prompt_attn.cu`, `qsa_decode_attn.cu`) are split into `.cuh` parts in the following layout commits |

Rules:

- a feature's public face is its contract header in `include/strata/kernels/`; a catalogue holds implementation only;
- dependencies point down this table only, no cycles;
- `common/s26_tsum.cuh` is the shared file; its includers are `dflash2.cu`,
  `native_bf16.cu` (root: `common/s26_tsum.cuh`) and `gr/fused_gr.cu`, `iq/iq_kernels.cu`,
  `mmvq/native_mmvq.cu` (`../common/s26_tsum.cuh`);
- the `.cu` files still at this directory's root are not yet catalogued; they move into their feature
  directories in the following layout commits, and the splitting commits bring each part to or below
  600 lines. Until then a root file without a row here is not a violation.