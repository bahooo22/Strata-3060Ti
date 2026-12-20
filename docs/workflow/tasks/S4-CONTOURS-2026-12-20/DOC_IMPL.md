# DOC_IMPL — W2 S4-CONTOURS (S4-CONTOURS-2026-12-20)

Замыкание S4-контура обучения скоринга эвикции/промоута: четыре узла
(скоринговая жертва в BlockPool, лог событий резервов в nemotron, ранжирование
промоута в q4lite, env-проброс из сервера) соединены в один путь:
сервер проставляет env → движки создают ScorerIndexer с Q4StatsProvider →
события (hit/miss, heat) пишутся в CSV → офлайн-обучение LogisticScorer
(w1-lcm, S4 шаг 1) → скорер возвращён в рантайм через весовой файл.

## math

### (a) Скоринговая эвикция BlockPool

При заполнении пула (`resident_.size() >= max_blocks_`) и присутствии
подключённого индексера жертва выбирается не по `last_used` (coldest), а по
`ScorerIndexer::evict_order(keys, request_type, context_pos)`:

- ключи и флаг pinned копируются под `mu_` (векторы `keys`, `pin_of`);
- `lk.unlock()` — скоринг `evict_order` выполняется БЕЗ лока (ловушка W2:
  `get_resident_keys` берёт тот же не-recusive `mu_`, вызов под локом →
  deadlock);
- из возвращённого порядка первым unpinned-ключом выбирается жертва;
- `lk.lock()` — эвикция выбранного ключа под заново взятым локом
  (`evict_key_locked`).

Без индексера (`indexer_ == nullptr`) — прежний `evict_coldest_locked()`
(минимум `last_used`), бит-в-бит поведение по умолчанию.

`LogisticScorer` (формат «strata-scorer-v1», 5 весов + bias): при отсутствии
весов все score = 0.5, `stable_sort` сохраняет входной порядок ключей (FIFO
fallback) — детерминированно и без файла весов.

### (b) Лог резервов BlockStatsLog

`BlockStatsLog::log_reserve(block_key, hit)` в `slot_reserve` (nemotron):
hit-ветка → `log_reserve(key, true)`; miss-ветка → `log_reserve(key, false)`
перед возвратом слота. Путь — `getenv("STRATA_BLOCK_STATS")`; при пустом
env лог выключен (проверка в `path()`/`enabled()`, ленивый static
`StatsCollector`, `open()` при первом событии). Колонки CSV (блок
`block_stats_log.hpp`): `request_id, block_key, hit, timestamp_us,
context_pos, request_type, heat`. Thread-safety: один коллектор на один
request-поток (host dispatcher path `slot_reserve`); контракт зафиксирован
в шапке `stats_log.hpp`.

### (c) Ранжирование промоута q4lite

В `ElasticExperts::tick` (async-регион SpecMoEOff) после сортировок card
(asc по score) и host (desc по score) — при `STRATA_Q4_SCORER_INDEXER=1`
и `n > 0`:

- ленивый latch `scorer_tried` (один раз на Impl): создаются
  `Q4StatsProvider(&I.score, &I.longterm, 1, n)` (плоское пространство
  ключей: heat = score × 16, cap 65535 при score ≥ 4095) и
  `ScorerIndexer::attach(prov, 1, n, 1)`;
- кандидаты промоута `host` (uint32 id) конвертируются в `int64_t` и
  ранжируются `rank_next(cand, max_batch, 0, 0)`; порядок `ranked`
  замещает `host`.

Без весов `rank_next` = stable identity (все score 0.5) → ON-поведение без
файла весов идентичен OFF: env-гейт — plumbing для обученного скорера, а не
изменение дефолтного пути.

### (d) Env-проброс server.py

`configure_block_stats_env(env, cfg)`: `cfg["block_stats_log"]` (непустая
строка) → `env["STRATA_BLOCK_STATS"]`; `cfg["scorer_indexer"] is True` →
`env["STRATA_Q4_SCORER_INDEXER"] = "1"`. Вызывается в обоих путях запуска
(split-fallback `env2/cfg2` и main `env/cfg`). Falsy/неверный тип → env не
трогается.

## code_map

- `engine/include/strata/core/block_pool.hpp` (+64/-22): `attach_scorer`,
  `set_request_context`, `mark_resident` (скоринговая ветка с обходом
  ловушки `mu_`), `mark_evicted`; приватные `evict_key_locked` (общий хвост:
  erase из `key_to_slot_` + compact move-back) и `evict_coldest_locked`
  (старый код, переписан на вызов `evict_key_locked`); protected-поля
  `indexer_`, `request_type_`, `context_pos_`; include
  `strata/core/scorer_indexer.hpp`.
- `engine/src/nemotron/gpu/stats_log.hpp` (новый, 52): `struct
  BlockStatsLog` в `strata::nemotron` — `path()`, `enabled()`,
  `log_reserve(int64_t, bool)`; ленивый static `StatsCollector`.
- `engine/src/nemotron/gpu/stage.cu` (+3): include `stats_log.hpp`; хуки
  `log_reserve` в hit/miss ветках `slot_reserve`.
- `engine/cmake/nemotron_gguf.cmake` (+1): `src/core/block_stats_log.cpp` в
  sources `strata_nemotron`.
- `engine/src/q4lite/q4_elastic.cu` (+32): includes
  (`q4_block_stats_adapter.hpp`, `strata/core/scorer_indexer.hpp`,
  `<memory>`); поля Impl `scorer_tried/scorer_prov/scorer_idx`; latch в
  `tick`; ранжирование `rank_next` после сортировок.
- `terminal/serve/server.py` (+14): `configure_block_stats_env` + два вызова.
- `terminal/tests/terminal/test_terminal.py` (+16/-1): импорт +
  `test_block_stats_env_passthrough`.
- `engine/tests/core/block_pool_scorer_test.cpp` (новый, 121): FakeProvider
  (чётные heat 60000 / нечётные 1000), веса LogisticScorer
  `w={0,0,10,0,0}, b=-5`; 4 теста: `test_default_coldest`,
  `test_scorer_victim`, `test_pinned_survives`, `test_no_weights_stable_order`
  (дискриминирующий: без весов жертва 10 по stable-order, а не 20 как
  coldest).
- `engine/tests/q4lite/q4_scorer_indexer_test.cpp` (новый, 90):
  `test_flat_key_space` (heat cap), `test_rank_and_evict` (горячий 3 /
  холодный 11), `test_no_weights_stable`.
- `engine/cmake/strata_gpu_engine.cmake` (+18): цели `block_pool_scorer_test`
  (после `block_pool_test`) и `q4_scorer_indexer_test` (после
  `q4_block_stats_adapter_test`, гейт EXISTS `src/q4lite/q4_elastic.hpp`,
  LANGUAGE CUDA, TIMEOUT 60).

## algorithm_argumentation

- Почему скоринг под unlock: `ScorerIndexer::evict_order` внутри берёт
  `get_resident_keys`-совместимые данные через тот же не-recusive `mu_`;
  альтернативы (recusive_mutex, второй мьютекс) меняют синхронную модель
  всего пула — шире плана волны. Копирование ключей под локом (≤ max_blocks
  элементов) — дёшево и не нарушает инвариант «эвикция под локом».
- Почему `mark_evicted` отдельный публичный метод: движкам нужен явный
  выход ключа из resident-таблицы без эвикции; хвост общий с
  `evict_key_locked`, дублирования нет.
- Почему лог только в `slot_reserve`: это единственный host dispatcher
  path резерва слота; `slot_publish/slot_finish` — DMA-слой без знания о
  ключах. Пустой env → нулевые аллокации (ленивый static).
- Почему latch в `tick`, а не в конструкторе Impl: env может измениться
  между конфигурацией и первым промоутом; latch гарантирует однократность
  создания без гонки (tick — единственный поток промоута).
- Почему identity-деградация без весов: гейт (c) обязан быть bit-exact в
  OFF и нейтрален в ON без весов — иначе G4 fast-32k парити ломается на
  дефолтном пути.
- SRP: новое — новыми файлами (`stats_log.hpp`, два теста); в ядре только
  подключения (`block_pool.hpp` — план волны, stage.cu/cmake — хуки и
  строки сборок).

## гейты (факт, 2026-12-20)

- py-тесты: 56/56 pass (включая `test_block_stats_env_passthrough`).
- ctest-срез (build-s4c-1220): 17/17 pass — `block_pool_scorer_test`,
  `q4_scorer_indexer_test`, `block_pool_test`, `scorer_indexer_test`,
  `block_stats_log_test`, `block_scorer_test`,
  `q4_block_stats_adapter_test`, регрессии W1 (`live_cache`, `live_policy`,
  `epoch_coordinator_test`) и пр.
- cuda-compile: configure + 8 целей + `strata.exe` — BUILD_RC=0.
- cmake-cpu: configure STRATA_ENABLE_CUDA=OFF — RC=0.
- standalone q4lite: configure RC=0; BUILD FAIL — `error C2131`
  `r9700_q4_draft.hpp:945/:1035` при компиляции `dflash2.cu`. ПРЕЖДУЩЕСТВУЮЩАЯ:
  контрольная сборка того же таргета из чистого main (46da00d5a, файлы не
  тронуты диффом W2) дала идентичные 2 ошибки (q4_base.bat: CFG_RC=0,
  BUILD_RC=2). Дифф (c) подтверждён отдельно: `q4_elastic.cu.obj` собран
  (20:45) и актуален — `ninja CMakeFiles/q4lite_gpu.dir/q4_elastic.cu.obj` →
  «no work to do», OBJ_RC=0.

Принятый остаток: standalone-сборка `strata-q4-lite.exe` сломана на main
(C2131 в `r9700_q4_draft.hpp`,введён коммитом 5fa42fb71) — вне зоны W2,
фиксируется как находка для хозяина (отдельная мини-правка). Позитивный
ON-прогон q4lite (fast-32k с весами) заблокирован этой поломкой.