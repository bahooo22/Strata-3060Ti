# Отчёт об апстрим-мерже: upstream/main 464a7bde8 (UPSTREAM-464A7BDE8)

- База: main `262dff8b9` (W18/W25/W26 + SPR-волна). Апстрим: `464a7bde8` — 138 коммитов,
  462 файла, +53434/−6482 от синк-якоря `b931c3063`.
- Merge: `303215294` (488 файлов, +53368/−6573); фиксы `145223ab6` (ncx include/d_lm_zacc),
  `286a41ea8` (pp_begin hunk 31); артефакты workflow `b531cbff2`; манифест/MERGE_MATRIX — этот коммит.
- 15 конфликтов разрешены 15/15 (матрица: `docs/workflow/tasks/UPSTREAM-464A7BDE8/MERGE_MATRIX.md`):
  6 modify/delete (расщеплённые у нас i8_expert/iq_kernels/nc_*.cu/cpp — дельты перенесены в части
  и удалены), 9 content (union/upstream+наш слой/ncx/sycl по частям).
- Перенос: `glm/scripts/apply_split_hunks.py` (ncx_main 67/67, ncx_kernels 17/17, ncsy_engine
  25/25, ncsy_kernels 4/5, ncsy_main 4/4, i8_expert 12/12) + ручные хунки (ncx_main 1/31,
  ncx_kernels 3/16/17, ncsy_kernels 5).
- Новые апстрим-фичи: serve hold=N:ID / READY hold; random default seed; max_drafts
  (step_mtp_*); Q2_K/Q3_K i8-эксперты; IQ1_S parity; обновления ncx/ncsy.
- Сборка sm_86 (`F:/tmp/build-up4-1226`): BUILD_RC=0 (201/201); `feature_ledger_test: PASS`;
  `fdec_decode_golden: 16384/0`; ncx.exe/nc_unit_test.exe/ncx_cpu_expert_test.exe — MORE_RC=0,
  `ALL UNIT TESTS: PASS` (85 строк, 0 FAIL, вкл. 4 новых теста upstream).
- Прогоны (exe `F:/tmp/build-up4-1226/strata-q36.exe`): 32k ×3 `5bdc04e8…`
  (1458.5/1456.0/1456.5, tg 21.6/22.8/22.2); 160k `680bed1b…` 821.3/17.5; 200k
  `680bed1b…` 595.9/9.6 (--kv-stream on, VRAM 9 + RAM 2) — бит-в-бит и паритет с pre-merge
  (build-w26-1226: 160k 821.7/17.3, 200k 596.3/10.0).
- Манифест: verify_drift 247 ok / 0 drift (6 частей iq re-anchored).
- Workflow: UPSTREAM-464A7BDE8 G0..G5 → UPSTREAM_PR_CHECK → MERGED → CLEANUP.
- Остаток: hip-compile/cmake-cpu/sycl не запускались (тулчейнов нет); пост-мерж сверка layout
  (правило хозяина) — вынос FDEC-маршрута/pin-headroom из q36_engine.cu остаётся кандидатом.

## EN (short)
- Merged upstream/main 464a7bde8 (138 commits, 462 files) into sync/upstream-464a7bde8 on top
  of main 262dff8b9: merge 303215294, fixes 145223ab6, 286a41ea8. 15/15 conflicts resolved via
  MERGE_MATRIX (union / upstream+our layer / split-part ports). sm_86 build BUILD_RC=0; unit
  tests PASS (incl. 4 new upstream tests); 32k x3 5bdc04e8..., 160k 680bed1b... 821.3/17.5,
  200k 680bed1b... 595.9/9.6 — bit-exact parity with pre-merge. verify_drift 247 ok / 0 drift.
  Not run: hip-compile, cmake-cpu, sycl (no toolchains). Workflow G0..CLEANUP.
