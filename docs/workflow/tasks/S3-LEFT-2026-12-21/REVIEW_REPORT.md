# REVIEW_REPORT S3-LEFT-2026-12-21

- reviewer: 9ba7a8a6-9973-4bce-8a66-93acde030932 (N; `independent: false` — разрешение
  хозяина, все роли в одном сеансе; self-approval заменён машинным гейтом workflow.py:
  reviewer != codeAuthor b8bd12b8-6374-404d-a27b-d1937edfbc11)
- reviewed: PATCH.diff (382 строки, `git diff 2079053ff..HEAD -- engine`; sha256 c3d4bed9…) +
  DOC_IMPL.md (5ecb6fb1…) + IMPL_PLAN.md + TASK_IDEA.md + algorithm.json/algorithm-flow.mmd
  (80e08f2f…) + FAST_RUN_REPORT.md (fa16130d…) + metrics 32k (decision pass, 6 прогонов,
  gen_sha256 идентичны якорю W12)
- предмет ревизии: код-коммит `bfe30fd5b` (+151/-9, 6 файлов) и гейт G4 (коммит `2fce6763b`,
  +201/-10: metrics.json, FAST_RUN_REPORT, state, events).

## Проверка требований TASK_IDEA

1. qwen35: file-static `g_score_hy` регистрируется в init под строгим env
   `STRATA_Q36_SCORER_INDEXER=="1"`; зеркало `scorer_scores` синхронизируется на входе
   eviction/rebalance; `Qwen35StatsProvider` + `ScorerIndexer::attach`; экспорт
   `fill_score_snapshot` после anon-ns (engine.hpp +6) — да (q36_engine.cu +45).
2. inkling2: per-key `d_stat_keys` [n_layers*kInkExperts*2] аллоцируется рядом с d_stat ДО
   graph capture; записи в k_ink_doorbell_ring (tid==0, без атомика), k_ink_stage_plan
   (atomicAdd), batch host-путь через `h_stat_keys`; `stats_per_key` D2H+слияние; сброс в
   ink_runner.cuh; free в fr()-списке — да (ink_hybrid.cuh +45/-4, ink_runner.cuh +2).
3. Ink2StatsProvider per-key режим: добавочные поля + конструктор, агрегатный режим и
   существующий тест не тронуты — да (адаптер +28/-5). Отклонение от плана: конструктор
   пер-key получил тег-структуру `Ink2PerKeyTag` — литералы `(0, 0, 32, 8)` в тесте
   двусмысленны между `(uint64_t,…)` и `(const vector*,…)` (нулевой указатель); разбор
   compile-гейтом без правки теста (SRP), единственное место вызова в
   ink_cuda_backend.cu обновлено.
4. Прочие бэкенды (hy4flash/ling32/nemochonk) — без изменений, принятый остаток — да.

## Эмпирика гейтов

- Build: configure RC=0 (28.8 s); ninja RC=0 для strata_qwen35, strata_inkling_cuda,
  strata-q36.exe, обоих адаптер-тестов (build2.log BUILD_RC=0).
- ctest: q36_block_stats_adapter_test и ink2_block_stats_adapter_test — Passed без правок
  тестов; nc/l32/hy4/q4 Not Run (цели не собирались в этой конфигурации — не регресс).
- Fast-32k identity (G4): 6/6 прогонов (OFF 3 + ON 3, KAT-Coder IQ4_XS, 32000 ids,
  GEN 64 deterministic=1) — gen_sha256 `435b2f52…` == якорь W12 off-run01..03; якорь
  валиден как база для 2079053ff (qwen35-путь не менялся с 066520ac4 — git log по
  engine/src/qwen35; STAGE-V2/NEMO-REUSE/NEMO-RESUME трогали только engine/src/nemotron).
- ON-плечо пустое по поведению: во всех 3 ON-stderr строка «[q36] scorer indexer attached
  (STRATA_Q36_SCORER_INDEXER=1; without weights every score is 0.5 -> FIFO)»; OFF — 0.
  Без весов скорера rank_next вырождается в FIFO — идентичность ожидаема (прецедент q4lite W2c).
- Перф-гейт волны (0% прирост, план :166): pp 800.5–801.5, tg 22.5–23.2 — OFF и ON
  перекрываются в пределах межпрогонной дисперсии.

## C1..C10: true

- C1 true — реализация соответствует TASK_IDEA (1)-(4): оба движка подключены как
  StatsProvider per-key под env-гейтами; публичное лицо fill_score_snapshot добавлено;
  канон ключа layer*n_expert+expert соблюдён (inkling2 уже использует layer*kInkExperts+e).
- C2 true — правка confined к 6 файлам (+151/-9); ядра q36/inkling2 только подключены
  (SRP: новое — в адаптерах); новых абстракций и зависимостей нет (scorer_indexer.hpp и
  адаптеры уже лежали в дереве).
- C3 true — OFF-путь байт-идентичен: env строгий strcmp "1", при OFF ядрам передаётся
  stat_keys==nullptr (ни записей, ни оверхеда), g_score_hy не регистрируется; G4 6/6
  идентичны якорю W12.
- C4 true — KV/graph-страж: d_stat_keys аллоцируется до graph capture (стабильность
  указателя в графе); записи в тех же нодах, что и существующая статистика; сброс рядом с
  memset d_stat; free в fr()-списке; atomicAdd только в k_ink_stage_plan (конкуренция как
  у use_cnt), doorbell-путь однопоточный tid==0.
- C5 true — G4: identity ≥3 прогонов выполнено с запасом (6/6), decision pass; метрики
  machine-recorded (validate_fast_metrics прошёл); юнит-тесты адаптеров зелёные без правок.
- C6 true — регрессии нет: бит-идентичность везде, где мерено; перф-разница OFF/ON в
  пределах шума; ON-оверхед (D2H stats_per_key, VRAM ~64-96 КиБ) только под гейтом.
- C7 true — все артефакты перезажаты после финальных правок (DOC_IMPL исправлен по двум
  собственным опечаткам до record); sha в events.jsonl; PATCH.diff == git diff
  2079053ff..HEAD -- engine (382 строки); файлы после record не менялись.
- C8 true — новых внешних входов нет (два env-гейта как в прецедентах q4_elastic/W2);
  секретов и внешних путей в диффе нет.
- C9 true — риски IMPL_PLAN закрыты эмпирически: compile-двусмысленность решена тегом;
  graph-capture-стабильность аллокацией до capture; зеркало q36 приемлемо устаревает для
  plumbing (без весов скорер даёт 0.5 независимо от heat — зафиксировано в рисках плана);
  остаток — прочие бэкенды и 0.5→FIFO (документировано в DOC_IMPL «Принятый остаток»).
- C10 true — fork-специфика (qwen35/inkling2 — наши движки); правка самодостаточна,
  дефолт байт-идентичен; риск для апстрим-сборки нулевой (hip не затронут, cuda-only).

- rejection_code: none
- verdict: CODE_APPROVED