# DOC_IMPL S3-LEFT-2026-12-21

- автор: H
- коммит кода: `bfe30fd5b` (+151/-9, 6 файлов); base `2079053ff` (W14 NEMO-RESUME CLEANUP, main)
- PATCH: `docs/workflow/tasks/S3-LEFT-2026-12-21/PATCH.diff` (base..HEAD, engine/)

## Что сделано

Адаптеры StatsProvider из S3 шагов 8/9 (owner plan 2026-12-20, bold-meadow-rudd.md) подключены
к per-key статистике обоих движков и к ScorerIndexer под строгими env-гейтами; дефолтный путь
байт-идентичен (прирост перфа 0%, план W6 :166).

1. **qwen35 (S3 шаг 8).** `Qwen35StatsProvider` (адаптер, уже существовал) теперь получает живое
   зеркало routing-оценок: `Engine` обзавёлся членами `scorer_scores/scorer_prov/scorer_idx/scorer_gate`;
   под `STRATA_Q36_SCORER_INDEXER=1` (строгий `strcmp "1"`) в `place_experts` после `hy.resize`
   выполняется attach провайдера и индексера; зеркало `scorer_scores[li] = hy[li].score` синхронизируется
   на входе `rebalance` — единственной точки, где eviction-сортировка потребляет те же оценки.
   `Hy::score` заперт в анонимном namespace, поэтому публичное лицо — экспортируемый
   `strata::qwen35::fill_score_snapshot(out)` (file-static `g_score_hy` регистрируется в
   `place_experts`; false, если движок не инициализирован или гейт выключен).
2. **inkling2 (S3 шаг 9).** Per-key sel/miss счётчики: device-массив `d_stat_keys`
   (`[n_layers*kInkExperts*2]`, пары sel/miss на ключ) аллоцируется в `start_workers` **до**
   graph capture (указатель стабилен для графовых нод) под `STRATA_INK_SCORER_INDEXER=1`;
   `k_ink_doorbell_ring` пишет однопоточно (tid==0), `k_ink_stage_plan` — через `atomicAdd`
   (exact mode, многопоточно); host-зеркало `h_stat_keys` для batch-пути M 2..16.
   `stats_per_key(sel, miss)` сливает device-счётчики (cudaMemcpy после sync) и host-зеркало;
   сброс рядом с существующим сбросом `d_use_cnt/d_stat` в `ink_runner.cuh`; `fr(d_stat_keys)`
   в free-списке.
3. **Адаптер.** `Ink2StatsProvider` получил per-key режим: поля `per_key_sel/per_key_miss`,
   ветка `get_stats` с bounds-check (`key < n_layers*n_expert`), конструктор с тегом
   `Ink2PerKeyTag`. Тег необходим: без него вызов теста `Ink2StatsProvider(0, 0, 32, 8)`
   двусмысленен — литерал 0 конвертируется и в `uint64_t`, и в null-pointer (в первом прогоне сборки:
   «more than one instance of constructor ... matches the argument list»). Агрегатный конструктор и поведение сохранены (SRP: тесты не правились).
4. **Backend.** `InkCudaBackend::stats()` — lazy attach (latch `stat_idx_tried_`, mutable члены):
   `Ink2StatsProvider(per-key)` + `ScorerIndexer::attach(prov, n_layers, n_experts, 0)` и refresh
   зеркала через `stats_per_key` на каждом вызове stats при включённом гейте.
5. **HIP-порт** ядер inkling2 (`src/inkling2/hip/`) per-key счётчиков не содержит и не затронут.

## Ключ и канон

Ключ блока — `layer*n_expert + expert`, тот же формат, что у `strata::core::StreamExpertReq`
(ssd_stream_scheduler.hpp) и у `get_all_keys` адаптера.

## OFF-путь (байт-идентичность)

Все добавления за гардами: `stat_keys == nullptr` (ядра пропускают записи), `stat_idx_ == nullptr`
(backend не аллоцирует, stats-путь не меняется), `scorer_idx == nullptr` (q36 не attach'ит).
Env — строгое сравнение с `"1"`; любое другое значение (включая unset) = OFF. При OFF:
`h_stat_keys` пуст, `stats_per_key` отдаёт нули, `fill_score_snapshot` возвращает false.

## Проверка

- Сборка (2026-12-21, UTC): F:/tmp/build-s3left-1221, Ninja, Release,
  `CMAKE_CUDA_ARCHITECTURES=86`, nvcc 13.3.33, `STRATA_ENABLE_CUDA=ON`,
  `STRATA_BUILD_INKLING=ON`, `STRATA_BUILD_INKLING2=ON`, `STRATA_BUILD_TESTS=ON` —
  CONFIGURE_RC=0; `ninja strata_qwen35 strata_inkling_cuda q36_block_stats_adapter_test
  ink2_block_stats_adapter_test strata-q36 -j 10` — BUILD_RC=0 (второй прогон, после тега).
- `ctest -R block_stats_adapter`: `q36_block_stats_adapter_test` Passed (0.01 s),
  `ink2_block_stats_adapter_test` Passed (0.01 s). `nc/l32/hy4/q4` — Not Run
  (цели не собирались в этой конфигурации; W6 их файлов не касался).
- G4 (впереди): fast 32k identity ≥3 прогонов KAT-Coder (strata-q36.exe) + ON-плечо
  `STRATA_Q36_SCORER_INDEXER=1` со строкой `[q36] scorer indexer attached` в stderr.

## Принятый остаток

- Per-key режим не подключён у прочих бэкендов (nc/l32/hy4/q4) — последующие шаги S3 плана.
- ON-плечо без весов скорера: все оценки 0.5, `rank_next` вырождается в FIFO (input order) —
  гейт есть проводка для обученного скорера, а не изменение поведения (прецедент q4lite W2c).
- `heat`/`last_used` в Ink2StatsProvider остаются 0 (inkling2 ведёт LRU tick по слотам, не по ключам).