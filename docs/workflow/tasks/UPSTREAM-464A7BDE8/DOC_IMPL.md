# DOC_IMPL UPSTREAM-464A7BDE8

## Что сделано
- Мерж `upstream/main` 464a7bde8 (138 коммитов, 462 файла) в ветку `sync/upstream-464a7bde8`
  поверх main `262dff8b9`: merge-коммит `303215294` (488 файлов, +53368/−6573) + фиксы
  `145223ab6` (include/d_lm_zacc) + `286a41ea8` (pp_begin).
- 15 конфликтов разрешены (детали — IMPL_PLAN.md и матрица в отчёте): union-изменения в общих
  файлах; DU перенесены в части и удалены; ncx/sycl/iq — по частям через apply_split_hunks.py
  (ncx_main 67/67, ncx_kernels 17/17, ncsy_engine 25/25, ncsy_kernels 4/5, ncsy_main 4/4,
  i8_expert 12/12) + ручные хунки (ncx_main hunk 1/31, ncx_kernels 3/16/17, ncsy_kernels hunk 5).
- Новые апстрим-фичи перенесены: serve hold=N:ID / READY hold; random default seed; max_drafts у
  step_mtp_*; Q2_K/Q3_K i8-эксперты; IQ1_S parity; ncx/ncsy обновления; очистка includes.

## Как проверялось
- Сборка sm_86 (`F:/tmp/build-up4-1226`): цели strata-q36.exe, strata-nemotron.exe,
  feature_ledger_test, fdec_decode_golden — BUILD_RC=0 (201/201); ncx.exe,
  nc_unit_test.exe, ncx_cpu_expert_test.exe — MORE_RC=0; `feature_ledger_test: PASS`,
  `fdec_decode_golden: 16384 checks, 0 failed`, `ALL UNIT TESTS: PASS` (85 строк, 0 FAIL,
  включая test_serve_hold_bounds, test_random_default_seed, test_ncx_tmax_clamp_11238,
  test_iq1s_codec_parity).
- Прогоны (exe `F:/tmp/build-up4-1226/strata-q36.exe`): 32k ×3 (`5bdc04e8…`, pp
  1458.5/1456.0/1456.5, tg 21.6/22.8/22.2); 160k (`680bed1b…`, pp 821.3, tg 17.5); 200k
  (`680bed1b…`, pp 595.9, tg 9.6, --kv-stream on, VRAM 9 + RAM 2) — паритет с pre-merge
  (build-w26-1226: 160k 821.7/17.3, 200k 596.3/10.0).

## Остаток
hip-compile/cmake-cpu — не запускались (hip тулчейн not-run); sycl не компилировался (DPC++ нет);
verify_drift/манифест перегенерировать; merge-plan (merge-with-evidence) и отчёт; main ff-only;
push по слову.
