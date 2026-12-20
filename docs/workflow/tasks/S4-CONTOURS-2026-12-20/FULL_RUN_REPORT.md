# FULL_RUN_REPORT S4-CONTOURS-2026-12-20

- 160k: full not run: default path unchanged — W2-патч не трогает nemotron/qwen runtime-код
  при пустых env: `BlockStatsLog` — no-op без `STRATA_BLOCK_STATS` (ленивый static, getenv-
  проверка до любой аллокации); скоринг `BlockPool` — только при `attach_scorer` (дефолт
  `indexer_ == nullptr` → прежний `evict_coldest_locked`); `q4_elastic.cu` не входит в основную
  движковую сборку; `server.py` — вне exe. Паритет по fast-32k: генерация бит-в-бит
  (`da2814…`, base×3 = cand×3, 6/6 rc=0). decision: progress.
- 200k: full not run: default path unchanged — тот же аргумент; 200k-окно замерялось на main
  (гейт W9, AUDIT-08), патч на него не влияет. decision: progress.
- comparison_rule: только одноимённые окна и профили — соблюдается: полных окон не
  запускалось, единственное фактическое сравнение — fast-32k base vs cand (одинаковый
  профиль: ThinkingCap nemotron IQ4_XS, max-ctx 32768, prompt 32000 token-id, max-new 64,
  greedy).
- основание (paid-исключение плана от 2026-12-20): для волн с байт-идентичным дефолтом
  достаточно fast 32k ≥3 + пустое ON-плечо + строка «full not run: default path unchanged».
  ON-плечо пусто: ни один из 6 прогонов не ставил `STRATA_BLOCK_STATS` /
  `STRATA_Q4_SCORER_INDEXER`; позитивный ON-прогон q4lite (env=1 + весовой файл)
  заблокирован ПРЕЖДУЩЕСТВУЮЩЕЙ поломкой standalone-сборки на main (C2131
  `r9700_q4_draft.hpp:945/:1035`, контрольный прогон base 46da00d5a идентичен) — дифф (c)
  подтверждён объектом `q4_elastic.cu.obj` (ninja «no work to do», OBJ_RC=0) и
  `q4_scorer_indexer_test`.
- записи метрик: `docs/workflow/tasks/S4-CONTOURS-2026-12-20/metrics.json` (160k/200k — по
  одной записи со ссылкой на принятое основание).