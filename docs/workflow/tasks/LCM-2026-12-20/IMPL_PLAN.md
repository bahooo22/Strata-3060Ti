# IMPL_PLAN LCM-2026-12-20 (волна W1 «LCM», роль H)

## Файлы правки (SRP: новое — новыми файлами, в ядре nemochonk только шим)

1. **Шим** `engine/src/nemochonk/engine/live_cache.hpp` (120 строк → ~8): содержимое заменяется на
   шапку `// engine: live_cache.hpp`, `#pragma once`, `#include "strata/core/live_cache.hpp"`
   (путь от `include/` — target_include_directories nemochonk уже содержит `${CMAKE_CURRENT_SOURCE_DIR}/include`),
   и `namespace strata::nemochonk { namespace live = strata::core::live; }`.
   Обоснование дифа: Personal-сверка отличий nemochonk-копии от core (20.12, worktree): шапка-комментарий,
   namespace `strata::nemochonk::live` vs `strata::core::live`, литерал `512` vs `kLiveMaxExperts` (value-совпадение),
   отсутствие финального перевода строки у core. Логики нет — переносить нечего: core-копия уже содержит
   ту же Policy/check/victim-логику (подъём в A.1, main 1cba18f74).
   Includers НЕ трогаем: `engine/block_stats_adapter.hpp:12`, `engine/engine_part01.cuh:7`
   (`#include "live_cache.hpp"` — same-dir), `tests/unit_test_part01.cuh:5` (`engine/live_cache.hpp`);
   EXISTS-гейт `cmake/strata_gpu_engine.cmake:401` (nc_block_stats_adapter_test) остаётся истинным — файл на месте.
2. **Новый** `engine/include/strata/core/epoch_coordinator.hpp` (~55 строк, header-only, namespace `strata::sync`):
   обобщение паттерна `ncx/ncx_cpu_expert.cpp:193-202` (wake_gen/sleepers/done):
   - `publish(int items)`: bump `gen_` (release), сброс `done_=0`, `total_=items`;
   - `generation() const` (acquire) — воркер читает epoch и работает до конца generation;
   - `arrive_and_check()`: `++done_` (acq_rel), возвращает `done_ == total_`;
   - `wait_done(pred, spin_us, timeout_us)`: spin-ожидание с futex-free sleep-backoff (паттерн spin_us=200 из ncx);
   - без аллокаций, без CUDA-типов (чистый хост-примитив; `alignas(64)` на атомиках).
   Потребителей в этой волне нет (примитив; подключится в W3/S2-V2) — поведение рантайма не меняется.
3. **Новый** `engine/tests/core/epoch_coordinator_test.cpp` (~70 строк): (a) publish(4) → 4 потока arrive → wait_done true, done==4; (b) два generation подряд без гонки счётчиков; (c) publish(0): wait_done мгновенно true; (d) arrive после wait_done следующего generation не ломает счётчик нового generation. Потоки std::thread, join до проверок.
4. **cmake** `engine/cmake/strata_gpu_engine.cmake` (+9): цель `epoch_coordinator_test` по образцу `live_cache_test` (:364-371): LANGUAGE CUDA на .cpp (nvcc-компиляция, как в образце), include `include`, линковка `CUDA::cudart Threads::Threads`, TIMEOUT 60.

## Не делаем

- Не трогаем `include/strata/core/live_cache.hpp` (содержимое уже канон); не параметризуем kLiveMaxExperts;
- не трогаем nemotron GlobalPolicy (отдельная линия S3, 6656 keys);
- не подключаем EpochCoordinator к slot_finish (это W3/S2-V2, отдельная волна).

## Гейты (порядок)

1. **cuda-compile**: configure F:/tmp/build-lcm-1220 (пресет cuda-compile: STRATA_ENABLE_CUDA=ON, STRATA_NATIVE_EXPERTS=ON, STRATA_PORTABLE=ON, STRATA_Q6K_EXPERTS=ON, STRATA_BUILD_HY4_FLASH=ON, STRATA_BUILD_TESTS=ON, arch 86, nvcc 13.3) + `ninja live_cache_test epoch_coordinator_test nc_block_stats_adapter_test block_stats_test strata-nemochonk` — foreground-срезами ≤540 с.
2. **ctest-срез**: `ctest -R "live_cache|live_policy|block_|epoch_|nc_block"` — все Passed.
3. **nemochonk unit**: `strata-nemochonk.exe`-сборка + unit 76/76 (если цель доступна в этой конфигурации; иначе — Accepted remainder).
4. **cmake-cpu**: configure с STRATA_ENABLE_CUDA=OFF (CPU-путь) — CONFIGURE_OK (шим и header не ломают CPU-сборку).
5. **hip-compile**: configure-only гейт (ROCm/HIP SDK на машине нет — «not run», Accepted remainder по правилу волн на core).
6. **fast 32k ≥3 OFF**: прогоны nemotron-движка (exe из этой сборки, prompt32k) ≥3, бит-в-бит сравнение логитов против base-exe (build-nemo-fa-1220, main 8a80f1111) — шим не меняет арифметику; FAST_RUN_REPORT.
7. Ритуал коммита: `.git/MSG_lcm-1220` RU+EN, numstat-пересъёмка, `check_body_numstat.py`, самопроверка CJK/склеек, `leakcheck --prose` последним, `git commit -F`, ff-only в main.

## Риски

- (a) include-путь шима: `strata/core/live_cache.hpp` резолвится через include-dir `include/` — проверено по cmake-регистрациям nemochonk-целей (target_include_directories … include);
- (b) namespace-alias не виден из `strata::nemochonk::live::…` QUALIFIED-имён в engine_part*.cuh — alias объявляет `live` внутри `strata::nemochonk`, так что `strata::nemochonk::live::Policy` резолвится; гейт — компиляция strata-nemochonk;
- (c) fast-32k-плечо: шим байт-идентичен по поведению (та же Policy) — ожидаем bit-exact; расхождение = стоп-сигнал волне.