# IMPL_PLAN Q4-MONOMOE-2026-12-22

## 1. Область и цель
Перенос MoE-ядра `monomoe_swapab` (A, `engine/src/q4lite/q4_monomoe_swapab.cuh`, 1047 строк) в живой движок B
(qwen4exp / Q4S) новыми файлами B; env-гейт (дефолт OFF = существующий `q4s_expert_grouped` байт-в-байт);
парити-гейт и полные окна. Рычаг decode/verify-tg qwen4 на sm_86 (M=1..8).

## 2. As-is (аудит кода, 22.12)
### A (read-only, заморожен)
- `q4_monomoe_swapab.cuh`: namespace `strata::q4lite::gpu`; `kMonoMaxM=8, kMonoMaxTopK=8, kMonoMaxExp=256,
  kMonoSharedId=256, kMonoMaxD=2048, kMonoMaxI=512, kMonoLast32=32`.
- `monomoe_swapab_run(sec4, desc, il, n_exp, slab_ptrs, sh_mat, ridx, rw, sg, xr_f32, M, top_k, D, I, y_out, e8p,
  exact, dev, s)`: false = fallback. Внутри: `k_monomoe_plan` (W2_TABLE small-first + folded shared id=256 +
  LAST-32), `k_monomoe_quant_x2` (2-slice INT8 X, 16 KB/slice), `k_monomoe_w13_swapab<false|true>` (4/8 CTAs),
  `k_monomoe_act_fwht<true|false>` (SwiGLU/S_xd + FWHT-128 + 2-slice INT8), `k_monomoe_w2_swapab<false|true>`,
  `k_monomoe_combine_exact`, `k_monomoe_prefetch_last32`.
- Веса в A: `slab = slab_ptrs[il*n_exp+eid]` (иначе `sec4 + desc.off`); `w_gate = slab + 2*I` (после S_xd fp16
  n_ff); `code_g=code_u=d.gu_code`; `gate_bytes = I*(D>>8)*sb_bytes(gu_code)`; `w_up = w_gate + gate_bytes`;
  `w_dn = slab + d.dn_off`; `sb_bytes(C)`/`code_signed(C)` — `q4_codec.hpp`; `dk::fwht128_warp` — `ling32_dev.cuh`;
  `arch::cuda_cc_major(dev)` — `q4_arch_switches.hpp`. Зависимости есть в B (q4lite/q4_codec.hpp уже включается
  q4s_expert.cu; ling32_dev.cuh — engine/src/ling32/).
- Вызов в A: `q4_engine.cu:1379-1397` — условие: `monomoe_on(dev) && N=1..8 && top_k 1..8 && n_exp≤256 && D≤2048 &&
  I≤512 && (D&255)==0 && (I&255)==0`; `exact = arch::monomoe_exact()`; prefetch `monomoe_prefetch_last32` (хвост слоя).
### B (qwen4exp / Q4S)
- `engine/src/kernels/cuda/q4s/` (q4s_api.cuh, q4s_core.cuh, q4s_kernels.cuh, q4s_tc_*.cuh, q4s_prefill.cuh,
  q4s_expert.cu) — `q4s_expert_grouped(grp_ptr, grp_start, n_groups_dev, ent_dst, ent_tok, cap_groups, cap_entries,
  xr_f32, gu_scratch, act_scratch, out_f32, n_embd, n_ff, stream, grid_groups)`, `q4s_prefill_grouped(_host)`,
  `q4s_init(device)` (E8P 256x8 codebook + S1.5 243x5 trit — аналог e8p A), `q4s_fwht128`.
- `q4s_expert_grouped` вызывается из `engine/src/core/verify.cpp:4341` (лямбда `grouped`, q4s-ветка:
  `lay.native && f.gu_type==kNativeTypeQ4s && f.d_type==kNativeTypeQ4s`) и `engine/src/core/mtp.cpp:2005`.
  Prefill qwen4exp — `q4s_prefill_grouped_host` (`prefill.cpp:8648,8760`) — не трогаем (prefill-путь вне SwapAB).
- `Q4sBlobHeader` (include/strata/core/q4s_header.hpp, 256 B): magic, gu_code, dn_code, flags(kQ4sFlagHasSxd),
  dn_off, body_bytes, sxd_off (0 trunk, -1 MTP), gu_off (2*n_ff при sxd_off>=0, 0 при -1), layer, expert;
  тело — blob+256 (Section 4 slab). В `grouped`: `grp_ptr[g]` = Q4sBlobHeader* (grp_ptr — массив указателей).
- Стенд парити: `engine/src/kernels/q4s_parity.cpp` (все 8 кодов, mixed (gu,dn), graph capture, 0 ULP).
- Shared expert в B — отдельный путь (`strata/kernels/shared_expert.hpp`, `shared_` буфер, «shared expert runs
  on its own stream» verify.cpp:515) — в `q4s_expert_grouped` не входит.

## 3. To-be (дизайн)
1. **Новый файл B** `engine/src/kernels/cuda/q4s/q4s_swapab.cuh` (+ точка включения в `q4s_expert.cu` или
   отдельный `q4s_swapab.cu`, + `include/strata/kernels/q4s_swapab.hpp`): порт ядра monomoe_swapab с адаптацией
   входа — вместо `ExpertDesc/sec4/slab_ptrs` работать по `Q4sBlobHeader` (gу_code/dn_code/dn_off/gu_off/sxd_off)
   и указателям blob (header+256 = body). Смещение W_gu: `h->gu_off` (не `2*I` жёстко — S_xd может отсутствовать,
   sxd_off=-1 → gu_off=0). Folded shared expert: в B shared — отдельный путь; в волне SwapAB-путь покрывает
   routed-эксперты (shared остаётся как есть) — либо (если verify.cpp-путь умеет sg) сверить.
2. **API-обёртка** (новый заголовок): `bool q4s_swapab_grouped(...)` — вход: массив blob-указателей по экспертам
   слоя (или gp/gs/counts), ent_tok/ent_dst, xr, M, top_k, роутинг-веса (rw — если есть в verify-пути: w_),
   n_embd, n_ff, e8p (таблица q4s_init), exact, stream; false → caller падает в q4s_expert_grouped.
3. **Адаптер** в `verify.cpp:4341` (q4s-ветка): при `STRATA_Q4S_SWAPAB=1` и условиях (M≤8, top_k≤8, n_exp≤256,
   D≤2048, I≤512, D%256==0, I%256==0) — вызов `q4s_swapab_grouped`; OFF → прежний `q4s_expert_grouped`.
   `STRATA_Q4S_SWAPAB_EXACT=1` — EXACT-ярус (FP32-эталон, <1e-5). Дефолт OFF байт-идентичен.
4. **Парити-гейт** (q4s_parity.cpp): новый тест — q4s_expert_grouped vs q4s_swapab_grouped на всех 8 S_K-кодах,
   mixed (gu,dn), M=1..8, top_k q4_lite, 0 ULP EXACT / <1e-4 fast; умножение по M.
5. **Гейты волны:** cuda-compile (strata.exe, как W9/W10), cmake-cpu, hip-configure (configure-only; PTX mma
   только под `__CUDACC__ && !__HIPCC__ && __CUDA_ARCH__ >= 800`, HIP-фолбэк EXACT), ctest/q4s_parity,
   check_cuda_spills.py; fast32k ≥3 OFF bit-exact + ON; полные окна 160k/200k ON vs OFF (qwen4-abiray,
   регламент UPSTREAM_PR_CHECK: progress на обоих → merge-путь, иначе no_change/архив).

## 4. Открытые вопросы (сверить в коде до реализации)
- decode-путь qwen4exp (не только verify/mtp): кто вызывает MoE для batch-1 (verify.cpp — единый grouped-путь?).
- rw (роутинг-веса) и sg (shared gate) в verify-пути: где лежат (w_ + tb*K — веса?), формат.
- top_k qwen4exp (q4_lite): из f/geometry (K в verify.cpp) — должно быть ≤8.
- shared expert: folded (A) vs отдельный (B) — как в A обрабатывается sg; в B — не дублировать.
- n_exp (256) и D/I (2048/512) — подтвердить по q4s_parity / geometry q4_lite.
- e8p-таблица B: доступ к «device codebook» q4s_init (аналог moe_e8p_table_dev).

## 5. Критерии приёмки
- парити: EXACT <1e-4 vs q4s_expert_grouped (цель <1e-5); fast <1e-4; graph capture.
- fast32k OFF 3/3 bit-exact; ON (STRATA_Q4S_SWAPAB=1) — замер tg/pp, ожидание прогресса по tg.
- полные окна 160k/200k: progress×2 → MERGED→CLEANUP; иначе — честный no_change/архив (прецеденты W5/W8).
