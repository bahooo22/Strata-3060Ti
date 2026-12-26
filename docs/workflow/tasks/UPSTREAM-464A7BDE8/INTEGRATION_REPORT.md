# INTEGRATION_REPORT UPSTREAM-464A7BDE8

- verdict: `INTEGRATION_APPROVED`
- scope: merge `upstream/main` 464a7bde8 (138 коммитов, 462 файла) в `sync/upstream-464a7bde8`
  (merge `303215294` + `145223ab6` + `286a41ea8`), 15/15 конфликтов разрешены.
- Проверки: BUILD_RC=0 (q36/nemotron/ledger/golden); ncx/nc_unit_test/ncx_cpu_expert_test
  собраны, `ALL UNIT TESTS: PASS`; 32k ×3 `5bdc04e8…`; 160k `680bed1b…` 821.3/17.5; 200k
  `680bed1b…` 595.9/9.6 — паритет с pre-merge (build-w26-1226).
- Наши патчи сохранены: W18 FDEC, W25 ledger, W26 KV-стрим (200k on в прогоне), W10 S1-KV,
  дефолты W20; апстрим-фичи перенесены (hold, random seed, max_drafts, Q2_K/Q3_K, IQ1_S).
- Перенос в main: после merge-with-evidence плана/отчёта (MERGE_MATRIX) — main ff-only на
  `sync/upstream-464a7bde8`, push по слову хозяина.
- Остаток: hip-compile/cmake-cpu/sycl не запускались; verify_drift и MIGRATION-MANIFEST —
  перегенерировать (в плане follows-up); пост-мерж сверка layout (правило хозяина 26.12).
