# IMPL_PLAN S4-CONTOURS-2026-12-20 (волна W2 «S4-CONTOURS», роль H)

## Файлы правки (SRP: новое — новыми файлами; в существующем ядре только подключения)

1. **(a) `engine/include/strata/core/block_pool.hpp`** (~+45 строк, подключение скоринга к существующему пулу):
   - `#include "strata/core/scorer_indexer.hpp"` (цикла нет: scorer_indexer.hpp тянет только block_scorer.hpp + block_stats.hpp);
   - поле `const ScorerIndexer* indexer_ = nullptr;` + публичный `attach_scorer(const ScorerIndexer*)`
     (вызывается один раз при инициализации, до многопоточной работы — гонки нет);
   - форма запроса для скоринга: `set_request_context(int request_type, int context_pos)` — два поля-члена;
     сигнатура `mark_resident` НЕ меняется (обратная совместимость с block_pool_test.cpp);
   - в `mark_resident` (:63-79) при заполненности: если `indexer_` — копия ключей `resident_` снимается
     под уже взятым `mu_`, лок ОТСЫПАЕТ, `indexer_->evict_order(keys, req_type_, ctx_)` считается вне лока,
     жертва = первый ключ из порядка, НЕ являющийся pinned (если все pinned — не эвиктим, вставка сверх
     ёмкости, как в сегодняшнем `evict_coldest` при all-pinned), затем лок заново и эвикция по ключу
     через новый приватный `evict_key_locked(int64_t)` (вынесение общего хвоста compact из `evict_coldest`
     (:138-159) и `mark_evicted` (:82-94) — один хелпер, дубль compact-кода уходит);
   - если `indexer_ == nullptr` — прежний `evict_coldest_locked()` (дефолт бит-в-бит);
   - ЛОВУШКА (план:88): `get_resident_keys()` (:120) берёт тот же `mu_` — внутри `mark_resident` ключи
     копируются напрямую из `resident_`, публичный геттер НЕ вызывается (иначе deadlock: mutex не recursive).
2. **(a) новый `engine/tests/core/block_pool_scorer_test.cpp`** (~90 строк) + cmake-цель по образцу
   `block_pool_test` (strata_gpu_engine.cmake:403-410, гейт STRATA_BUILD_TESTS AND STRATA_ENABLE_CUDA
   AND NOT STRATA_HIP_GFX906): (1) без индексера — эвикция самого холодного (прежний контракт);
   (2) с индексером и фейковыми весами (LogisticScorer::save-формат «strata-scorer-v1», временный файл) —
   жертва = ключ с минимальным P(hit) из evict_order; (3) tie — стабильность по входному порядку;
   (4) pinned-блок не выбирается даже с нулевым P(hit).
3. **(b) новый `engine/src/nemotron/gpu/stats_log.hpp`** (~70 строк, header-only):
   - `struct BlockStatsLog`: ленивый single-shot `strata::core::StatsCollector` (magic static),
     `enabled()` — `getenv("STRATA_BLOCK_STATS")` ненулевая и непустая; значение env = путь лог-файла;
     `log_reserve(int64_t block_key, bool hit)` — fill `BlockAccessEvent{block_key, hit, timestamp_us=now,
     request_id/context_pos/request_type/heat = 0}` (nemotron-stage per-key heat не ведёт — accepted remainder);
   - thread-safety: StatsCollector не thread-safe (block_stats_log.hpp:27) → хук вызывается ТОЛЬКО из
     host-пути slot_reserve (stage.cu:6-20, диспетчерский поток); в шапке — комментарий-контракт;
   - хук в `stage.cu` slot_reserve (:6-20): после подсчёта hits/misses — `if (BlockStatsLog::enabled())
     BlockStatsLog::log_reserve(key, !fresh)` (семантика fresh уточняется по коду при имплементации:
     fresh=true → miss, event.hit=false);
   - cmake: `src/core/block_stats_log.cpp` добавляется в sources `strata_nemotron` (nemotron_gguf.cmake:7-22,
     одна строка) — сейчас .cpp компилируется только в block_stats_log_test (:472).
4. **(c) `engine/src/q4lite/q4_elastic.cu`** (~+60 строк, регион tick :725-795):
   - под `getenv("STRATA_Q4_SCORER_INDEXER")=="1"`: в ElasticExperts появляется ленивый
     `ScorerIndexer`, привязанный к `Q4StatsProvider` (q4_block_stats_adapter.hpp:23-30; поля score/longterm
     и геометрия n_layers/n_expert берутся из состояния ElasticExperts — имена полей сверяются при имплементации);
   - в выборе промоут-кандидатов (регион swaps/promo после state-машины :732+): список кандидатов
     ранжируется `rank_next(candidates, top_n, request_type=0, context_pos=текущий счётчик токенов)`;
     top_n = прежний лимит промоута (не меняется);
   - без env — прежний путь бит-в-бит (изменение только в порядке кандидатов при включённом гейте);
   - тест: новый `engine/tests/q4lite/q4_scorer_indexer_test.cpp` (~80 строк) — фейковые score/longterm
     векторы: rank_next выдаёт ключи по убыванию heat (P(hit)), evict_order — по возрастанию; tie — стабильно;
     cmake-цель по образцу q4_block_stats_adapter_test (:438-445, include src/q4lite);
   - позитивный прогон q4lite: standalone-сборка + запуск на имеющейся модели с env=1 (smoke: старт,
     промоут-циклы идут, падений нет).
5. **(d) `terminal/serve/server.py`** (~+20 строк):
   - новая функция рядом с `configure_batch_telemetry_env` (:863-869):
     `configure_block_stats_env(env: dict, cfg: dict) -> None` — `cfg["block_stats_log"]` (строка-путь)
     → `env["STRATA_BLOCK_STATS"]=<путь>`; `cfg["scorer_indexer"] is True` → `env["STRATA_Q4_SCORER_INDEXER"]="1"`;
     отсутствие/False — env не трогаем (дефолт OFF);
   - вызовы рядом с обоими существующими местами: :9725 (split-fallback путь, env2/cfg2) и :10381 (main путь, env/cfg);
   - py-тест: расширение `terminal/tests/terminal/test_terminal.py` (импорт :20, кейсы :205-211 по образцу):
     set-строка → env выставлен; True → STRATA_Q4_SCORER_INDEXER=1; отсутствие ключей → env пуст.

## Не делаем

- не трогаем `s4_scorer_train.cpp` / ночной д job (обучение — операторская линия, вне волны);
- не подключаем BlockPool к slot-таблицам движков (интеграция пула в рантайм — отдельная линия; W2 только
  контур статистики + ранжирование промоута q4lite + серверный проброс);
- не правим qwen35/inkling2 адаптеры (W6 «S3-LEFT»);
- не снимаем `evict_coldest` и не меняем дефолтную эвикцию;
- nemotron-сторона heat per-key (BlockAccessEvent.heat=0) — сознательный остаток (stage не ведёт heat).

## Гейты (порядок)

1. **cuda-compile**: configure F:/tmp/build-s4c-1220 (пресет cuda-compile: STRATA_ENABLE_CUDA=ON,
   STRATA_NATIVE_EXPERTS=ON, STRATA_PORTABLE=ON, STRATA_Q6K_EXPERTS=ON, STRATA_BUILD_HY4_FLASH=ON,
   STRATA_BUILD_NEMOTRON=ON, STRATA_BUILD_TESTS=ON, arch 86, nvcc 13.3) + ninja
   `block_pool_scorer_test q4_scorer_indexer_test block_pool_test scorer_indexer_test block_stats_log_test
   block_scorer_test q4_block_stats_adapter_test strata-nemotron strata` — foreground-срезами ≤540 с.
2. **ctest-срез**: `ctest -R "block_pool|scorer|block_stats|q4_block"` — все Passed.
3. **cmake-cpu**: configure STRATA_ENABLE_CUDA=OFF — CONFIGURE_OK (header-only правки core не ломают CPU-путь).
4. **hip-compile**: configure-only гейт (ROCm/HIP SDK нет — «not run», Accepted remainder по правилу волн на core).
5. **standalone q4lite**: `cmake -S engine/src/q4lite -B F:/tmp/build-q4lite-s4c -DSTRATA_GEOMETRY=q4_lite
   -DQ4LITE_CUDA_ARCH=86` — build OK; позитивный прогон модели с STRATA_Q4_SCORER_INDEXER=1 (smoke).
6. **fast 32k ≥3 OFF bit-exact**: nemotron exe из этой сборки vs base (build-nemo-fa-1220, main 46da00d5a),
   prompt32k ≥3 прогона, логиты бит-в-бит (дефолтный путь не изменился — env OFF) → FAST_RUN_REPORT
   (paid-исключение: «full not run: default path unchanged»).
7. **py-тест**: `python -m pytest terminal/tests/terminal/test_terminal.py` (или проектный_runner) — Passed.

## Риски

- (a) deadlock mu_: скоринг строго вне лока (ловушка плана:88) — тест на выключение индексера при
  заполненном пуле + pin-сценарий;
- (b) StatsCollector не thread-safe: хук только в host-slot_reserve; при обнаружении worker-вызова —
  мьютекс в обёртке BlockStatsLog (решение по факту кода stage.cu);
- (c) регион tick — сложная state-машина (SpecMoEOff): правка аддитивная, только порядок кандидатов,
  за env-гейтом; OFF-бит-в-бит проверяется прогоном q4lite;
- (d) server.py: аддитивная функция + две строки вызова; регрессия batch_telemetry исключена (не переиспользуем её env-ключи).

## Делегирование

Один сеанс, роли по workflow v3: A (идея/прогоны/коммит/push/merge/очистка), H (IMPL_PLAN/PATCH/DOC_IMPL/
ALGORITHM/диаграммы), N (REVIEW_REPORT). `independent=false` — разрешение хозяина (план:136), self-approval
заменён машинным гейтом validate.