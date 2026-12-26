# REVIEW_REPORT UPSTREAM-464A7BDE8 — мерж upstream/main 464a7bde8

- Дата: 2026-12-26. Reviewer: self (owner-approved: A+H+N в одном сеансе, независимый N не используется).
- Ветка `sync/upstream-464a7bde8`: G1 `77e679900`, merge `303215294` (488 файлов, +53368/−6573),
  фиксы `145223ab6` (include/d_lm_zacc), `286a41ea8` (pp_begin).
- C1..C10: PASS; verdict: `CODE_APPROVED`.
- Scope: 15 конфликтов мержа и переносы по частям (ncx/ncsy/iq/nemochonk/cli/tests).

## Проверено мерками
1. Все 15 конфликтов разрешены; unmerged=0; merge-коммит создан; EOL частей — как в HEAD (CRLF).
2. Перенос хунков: ncx_main 67/67 (hunk 1 — includes+пути, hunk 31 — pp_begin через
   kv_pool+prefill), ncx_kernels 17/17 (3/16/17 вручную), ncsy_engine 25/25, ncsy_kernels 4/5
   (hunk 5 — ручной), ncsy_main 4/4, i8_expert 12/12, iq_i8_sh9 + iq_kernels supported; DU
   файлы (i8_expert.cuh, iq_kernels.cu, nc_engine.cu, nc_kernels.cu, nc_main.cpp,
   nc_unit_test.cpp) удалены после переноса.
3. Сборка sm_86: BUILD_RC=0 (201/201, q36+nemotron+ledger+golden); ncx.exe/nc_unit_test.exe/
   ncx_cpu_expert_test.exe — MORE_RC=0; `ALL UNIT TESTS: PASS` (85 строк, 0 FAIL; 4 новых
   upstream-теста PASS); `feature_ledger_test: PASS`, `fdec_decode_golden: 16384/0`.
4. Прогоны на build-up4-1226/strata-q36.exe: 32k ×3 `5bdc04e8…` (1458.5/1456.0/1456.5,
   tg 21.6/22.8/22.2); 160k `680bed1b…` 821.3/17.5; 200k `680bed1b…` 595.9/9.6 — бит-в-бит и
   паритет с pre-merge (build-w26-1226).
5. Границы: hip-compile/cmake-cpu не запускались; sycl (ncsy) не компилировался — тулчейна
   DPC++ нет (перенос выполнен по тексту, как W16); verify_drift/манифест — после волны.

## Вердикт
CODE_APPROVED. Полные окна — G5/UPSTREAM_PR_CHECK; merge-with-evidence план и отчёт — отдельным
контуром (MERGE_MATRIX/merge-gate) до main ff-only.
