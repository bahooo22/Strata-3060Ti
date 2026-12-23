# REVIEW_REPORT W13-UPSTREAM-2026-12-23

- reviewer: N (independent: false — разрешение хозяина, все роли в одном сеансе; self-approval заменён
  машинным гейтом workflow.py: reviewer != codeAuthor)
- reviewed: 6acdff174 (merge 51 конфликт, 1397 файлов), 93e6eb194 (session.cpp +1/-1), 942ef1dda
  (kv_auto_spill.hpp +3/-2), MERGE_MATRIX.md, FULL_RUN_REPORT.md, FAST_RUN_REPORT.md, UPSTREAM_PR_CHECK.md,
  metrics.json (fast 32k 3 прогона, 160k/200k по 1 прогону, needle 3 позиции)
- C1..C10: true
  - C1 идея и границы соответствуют TASK_IDEA/IMPL_PLAN (мерж upstream 0.2.40; 51/51 конфликт; расколы и
    LAYOUT сохранены; наши волны не потеряны; мёртвый q4lite не тронут) — да.
  - C2 SRP/структура: гибриды — в существующих файлах, фиксы минимальны (1 строка with_indexer; 3 строки
    auto_resident_enabled opt-in); новая часть dense_tc/dense_i8_tc_k256_cpasync.cuh — перенос upstream-хунка — да.
  - C3 эквивалентность дефолта: fast 32k 3/3 bit-exact (da281414…); full 160k gen_sha == W10 бит-в-бит;
    дефолт qwen4 изменён апстримом 0.2.37 (switch'и, на ответ не влияют — T4 hit=1) — да.
  - C4 регресс 200k: fp8-микс падал (verify illegal memory access — compute-sanitizer: reset_kernel out-of-bounds;
    корень: fmt -> with_indexer в вызове qsa_state_init) — исправлено (93e6eb194); auto KV-spill портил
    ответ (hit=0/0.25) — выключен дефолтом форка (942ef1dda); needle @200k 3/3 hit=1.0 — да.
  - C5 замеры до/после: full 160k pp 996.0 -> 1176.7, tg 25.1 -> 41.7; 200k pp 687.6 -> 1144.6, tg 20.1 -> 24.9;
    needle pp 1088 -> 1122-1131, tg 33.6-34.1 -> 35.3-39.3 — да.
  - C6 сборка: BUILD_RC=0 (3 прохода: 15 -> 3 -> 0 FAILED; затем build4/5/6 после фиксов) — да.
  - C7 ритуал: тела коммитов RU+EN, numstat-сверка (check_body_numstat 0 замечаний), leakcheck --prose чисто — да.
  - C8 матрица решений: MERGE_MATRIX.md (31 content + 20 modify/delete + 2 workflows; пост-фактум — честно) — да.
  - C9 остаток: +35% pp auto KV-spill не используются (дефект streaming апстрима); MIGRATION-MANIFEST устарел;
    LAYOUT новых файлов >600 — зафиксировано — да.
  - C10 push/уборка: не выполнялись (только по явному слову хозяина); ветка и worktree сохранены — да.
