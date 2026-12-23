# REVIEW_REPORT W16-UPSTREAM2-2026-12-23

- reviewer: 9ba7a8a6-9973-4bce-8a66-93acde030932 (N; `independent: false` — разрешение хозяина, все роли в
  одном сеансе; self-approval заменён машинным гейтом workflow.py: reviewer != codeAuthor
  b8bd12b8-6374-404d-a27b-d1937edfbc11)
- reviewed: PATCH.diff (217 строк, 10 файлов порта), MERGE_MATRIX.md, IMPL_PLAN.md, DOC_IMPL.md,
  FAST_RUN_REPORT.md, FULL_RUN_REPORT.md, UPSTREAM_PR_CHECK.md, INTEGRATION_REPORT.md, metrics.json;
  merge-коммит 50a012641 (5cfbec88f + upstream b931c3063; 246 файлов, +27293 / -3033).
- C1..C10: true
  - C1 идея и границы соответствуют TASK_IDEA: апстрим 715c2c3b1..b931c3063 (80 коммитов, v0.2.41) влит;
    19/19 конфликтов по правилам W13; наши волны (W13-расколы, nemotron-движок) не потеряны — да.
  - C2 SRP/структура: хунки upstream перенесены в наши части (iq/i8_expert_base.cuh, iq/iq_kernels.cu,
    nemochonk/kernels/kernels.cu, tests/unit_test_split_serve.cuh, ncx_main_*.cuh ×4, ncx_kernels_gdp_topk.cuh);
    include-обёртки ncx_main.cu/ncx_kernels.cu сохранены; web — upstream-редизайн целиком — да.
  - C3 эквивалентность дефолта: fast 32k 3/3 gen_sha da281414… == якорь; 4k-тест 2084 1392 2869 …
    == эталон; full 160k gen_sha 3d6bf9c2… == W13; full 200k gen_sha d430de5c… == W10-якорь — да.
  - C4 регресс: BUILD_RC=0 (367/367, -j3, TEMP=F:); первый проход 0xC0000142/диск E: полон — устранено;
    −5..−7% pp к W13 объяснено намеренным апстримным #10804 (W8A8 off на sm_86, needle recall 5/5 vs 4/5);
    gen-ids бит-в-бит — да.
  - C5 замеры до/после: 32k 1260.3/1242.1 (W13 1289.7/1289.4); 160k pp 1093.8/tg 39.0 (W13 1176.7/41.7);
    200k pp 1085.4/tg 22.5 (W13 1144.6/24.9) — да.
  - C6 сборка: 3 прохода; финальный 367/367 RC=0, FAILED=0; strata.exe 105049600 Б, strata-q36.exe 56861696 Б — да.
  - C7 ритуал: merge-коммит RU+EN, leakcheck --prose Чисто; check_body_numstat для merge-коммита не
    применялся (прецедент W13: 246 файлов, пары в теле — только ручного порта) — да.
  - C8 матрица решений: MERGE_MATRIX.md (19 конфликтов таблицей + 2 mermaid-схемы) — да.
  - C9 остаток: наш Images-tab/Animate UI не перенесён на upstream web-редизайн (id img-size/img-seed
    заняты composer-UI апстрима); серверный /v1/images/animations сохранён — зафиксировано — да.
  - C10 push/уборка: не выполнялись (только по явному слову хозяина) — да.
- rejection_code: none
- verdict: CODE_APPROVED
