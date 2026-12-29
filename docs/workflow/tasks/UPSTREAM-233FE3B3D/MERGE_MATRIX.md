# MERGE_MATRIX UPSTREAM-233FE3B3D (upstream/main 233fe3b3d, 453 коммита, 2995 файлов, +605230/-135771 от 464a7bde8)

| # | путь/группа | тип | upstream | наша сторона | решение | доказательство |
|---|---|---|---|---|---|---|
| 1 | kernels/cuda DU 14: iq_kernels.cu | DU | +2017/-174 | расколот (iq/) | перенос в части | 82 хунка: 73 авто + 9 вручную (entry, iq_experts, iq_s26/iq_stream_b, iq_amd NVFP4 GUD 1247, launch_routed) |
| 2 | fused_gr.cu | DU | +3433/-109 | расколот (gr/) | перенос | 36: 33 авто + 3 (gr_launch_multi gfx906, gr_q8/gr_q8_fast ssp4) |
| 3 | qsa_select.cu | DU | +2175/-473 | расколот (qsa/) | перенос | 66: 58 + 8 (TieFast, rescore Fast, turing br) |
| 4 | qsa_prompt_attn.cu | DU | +481/-90 | расколот (qsa/) | перенос | 26: 21 + 5 (v2 PA_SM80, RDNA2, gate-ref, api tail) |
| 5 | qsa_decode_attn.cu | DU | +88/-26 | расколот (qsa/) | перенос | 29: 28 + 1 (qsa.cu include gfx906_qsa_pa) |
| 6 | dflash2.cu | DU | +223/-18 | расколот (dflash2/) | перенос | 10: 8 + 2 (gemm_kv_all nc, select_walk_fork_kernel) |
| 7 | native_mmvq.cu | DU | +271/-7 | расколот (mmvq/) | перенос | 20: 18 + 2 (q8_0_soa_sm120, qwen4_sm120 ветки) |
| 8 | mla_latent_attn.cu, vhead_bitplane.cu, i8_expert.cuh, shared_expert.cu, dense_i8_tc.cu, verify_kernels.cu | DU | +325/+26/+29/+13/+1/+1 | части | перенос + rm | 6/6, 6/6, 4/4, 2/2, 1/1, 1/1 |
| 9 | gfx906_hc_dec.cuh, gfx906_qsa_pa.cuh | A | новые | — | в gr/, qsa/ | include работает |
| 10 | qwen4_sm120_ops.cu, qwen4_sm120_ops_absent.cpp | A | новые | — | корень cuda (пути CMake) | cuda.cmake, strata_gpu_engine.cmake |
| 11 | iq/i8h_volta.cuh, iq/moe_tc_kq_w64.cuh, iq/nib_gu_proto.cuh, iq/moe_sh9_q4.cuh, qsa/qsa_pattn.cu | rename-merge без конфликта | дельта потеряна | части = base + шапка | upstream + шапка (5f9f7f3bc) | — |
| 12 | q4lite retire (UD 10) | UD | retire 153 файла | 10 наших + 2 новых | upstream; наши q4lite-патчи drop | стенд Qwen4 = qwen4exp (core); q4_arch_switches.hpp восстановлен из 464a7bde8 (нужен q4s/q4s_swapab.cuh) |
| 13 | nemochonk ncx/ncsy UU (7) | UU | +1737… | части (обёртки) | перенос | ncx_main 77 (74+1), ncx_kernels 6/6, ncsy_engine 29/29, ncsy_main 7/7, ncsy_moe 4/4; ncx_kvarena/ncx_pack = upstream + шапка |
| 14 | nemochonk DU: nc_engine.cu, nc_kernels.cu, nc_unit_test.cpp | DU | +54/+199/+131 | части | перенос + rm | 2/2, 2 (1 + 1 в kernels_gdp_conv.cuh), 3/3 |
| 15 | generate.cpp | UU | +3029/-494 | +94/-15 | upstream + наш патч | union: kv_resident 16384 + kv_resident_given; хуки q4fm/kv_mix/nemotron/headroom сохранены |
| 16 | prefill.cpp | UU | +1061/-220 | +30/-20 | union | S5 already_staged + st.kv_fp8 |
| 17 | native_grouped_parity.cpp | UU | +1075/-62 | +15/-6 | upstream + наш Q2_K/Q3_K | — |
| 18 | engine/CMakeLists.txt | UU | перепис | +42/-2 | upstream + наш патч | nemotron option/тесты, q36 divergence, Q2_K/Q3_K parity |
| 19 | app/host/src/locales (20) | UU | +251/+186 | +2/-1 | upstream + наши ключи | kv01; guic124/125 |
| 20 | app/host/src/components/NativeSettings.tsx | UU | +415/-37 | +16/-3 | upstream + W10 S1-KV | isQ36, kvChoicesOf, NativeFieldInput kv_policy |
| 21 | app/host/server/native-control.mjs | UU | +1163/-224 | +6/-2 | upstream + наш слой | kvPolicyDtype, settings.kv_policy, save-ветка |
| 22 | terminal/serve/server.py | UU | +1505/-274 | +63/-1 | union | prefill_yield_limit + configure_block_stats_env |
| 23 | terminal/strata_control/models.py | UU | +166/-21 | +10/-1 | union | наш pruned-слой + hy40_engram_rejected |
| 24 | terminal/data/settings-register.json | UU | +22938 | +31680 | перегенерация на merged дереве | 2829 настроек, launch_settings 74, 20/20 тестов, --check ok |
| 25 | tools/test_hc_soa128_contract.py | UU | +3/-2 | +22/-5 | upstream A6 + fused_gr_text() | — |
| 26 | .github/workflows (3): backends, check, snapshot | DU | +188/10/4 | удалены нами (dde1e40f6) | ours (оставлены удалёнными) | — |

Матрица: 66 конфликтов (37 UU, 19 DU, 10 UD) + 5 moved-частей без конфликта (rename-merge) + 1 восстановленный файл.
