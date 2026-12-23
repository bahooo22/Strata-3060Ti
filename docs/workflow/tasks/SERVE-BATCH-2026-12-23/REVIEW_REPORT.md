# REVIEW_REPORT SERVE-BATCH-2026-12-23

- reviewer: N (independent: false — разрешение хозяина, все роли в одном сеансе; self-approval заменён
  машинным гейтом workflow.py: reviewer != codeAuthor)
- reviewed: PATCH.diff (25 строк; engine/src/nemotron/serve/serve.cpp +3/-2), DOC_IMPL.md,
  FAST_RUN_REPORT.md, metrics.json (fast32k 3 прогона, serve-проба 8000 ids)
- C1..C10: true
  - C1 идея и границы соответствуют TASK_IDEA/IMPL_PLAN (W15: bn 8 -> kServePromptBatch=1024,
    только serve-перечит; resume W14 и не-serve пути не тронуты) — да.
  - C2 SRP/структура: правка — 2 места в существующем serve.cpp (constexpr kServePromptBatch рядом с
    GpuForward fw; bn = min(kServePromptBatch, prompt.size()-i)); нового кода нет — да.
  - C3 эквивалентность дефолта: fast32k 3/3 gen_sha da281414… == якорь W11/W14 (internal_bitexact=true);
    дефолтный CLI-путь не меняется (bn только в serve-перечите) — да.
  - C4 граничные случаи: prompt.size()-i < cap -> bn = остаток; prompt > cap -> несколько вызовов
    step_many (n<=batch_cap -> batched; n>cap -> prefill в decode.cu:223 — не достижимо при cap=1024);
    i=reused (resume) — цикл стартует с reused — да.
  - C5 память: новых аллокаций нет; step_many буферы уже сайзятся по batch_cap (1024) — да.
  - C6 замеры: serve-проба 8000 ids OFF 339.1 s -> ON 23.41 s (14.5x), gen-ids OFF==ON
    [1319,1115,1041,1319,1115,1041,1319,1115]; ON 32000 ids prompt_ms 97763.5 (97.8 s) — да.
  - C7 честность отчёта: замеры приложены (логи, summary); экстраполяция 160k не выдаётся за замер — да.
  - C8 отсутствие регрессий: fast32k 3/3 bit-exact; gen-ids serve-пробы идентичны OFF==ON — да.
  - C9 контракт/код: bn остаётся size_t, i += bn без зацикливания (bn >= 1, т.к. prompt.size() > i) — да.
  - C10 документирование: DOC_IMPL.md описывает что/почему/что не тронуто/замеры — да.
- rejection_code:
- verdict: CODE_APPROVED
