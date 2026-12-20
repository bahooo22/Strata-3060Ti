# UPSTREAM_PR_CHECK S4-CONTOURS-2026-12-20

Проверка пригодности патча для апстрима (PR пока не открыт: push/PR — по решению
хозяина, разрешение серии).

- Область: `engine/include/strata/core/block_pool.hpp` (+64/-22: скоринговая эвикция через
  уже существующий в форке `ScorerIndexer`), `engine/src/nemotron/gpu/stats_log.hpp` (новый,
  +52), `engine/src/nemotron/gpu/stage.cu` (+3: хуки slot_reserve),
  `engine/src/q4lite/q4_elastic.cu` (+32: ранжирование промоута за env-гейтом),
  `terminal/serve/server.py` (+14), `terminal/tests/terminal/test_terminal.py` (+16/-1),
  два новых теста (+121, +90), cmake-обвязка (+19). LLM-ядро и раскладки не изменены.
- Нейтральность: весь контур за env-гейтами (`STRATA_BLOCK_STATS`, `STRATA_Q4_SCORER_INDEXER`)
  и `attach_scorer`; дефолт бит-в-бит (fast-32k `da2814…`, base×3 = cand×3); без весов
  скорера поведение = identity/coldest-дефолт.
- Доказательства: fast-32k бит-в-бит (pp-медианы 1284.6 vs 1283.7, -0.07 %); ctest 17/17
  PASS; py-тесты 56/56 PASS; cuda-сборка BUILD_RC=0; cmake-cpu configure OK; компиляция
  диффа (c) подтверждена `q4_elastic.cu.obj` (ninja «no work to do»).
- Совместимость с апстрим-сборкой: контур опирается на форковые компоненты (`ScorerIndexer`,
  `LogisticScorer`, `StatsCollector`, nemotron-gpu, q4lite) — применим только в форке;
  правка `block_pool.hpp` использует существующий в форке `strata/core/scorer_indexer.hpp`,
  апстрим-совместима как отдельная фича только вместе с ним.
- Риски для апстрима: нет новых зависимостей и внешних интерфейсов; ловушка `mu_` (не-recusive
  mutex) обойдена и описана в DOC_IMPL; thread-safety коллектора зафиксирована в шапке
  `stats_log.hpp`.
- Находка вне волны (для хозяина): standalone-сборка `strata-q4-lite.exe` сломана на main до
  этой волны — `error C2131` `r9700_q4_draft.hpp:945/:1035` (dflash2.cu), идентично на чистом
  base 46da00d5a; нужна отдельная мини-правка.

status: pass (проверка пройдена; PR — по решению хозяина)