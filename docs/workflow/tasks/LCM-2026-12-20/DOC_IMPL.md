# DOC_IMPL

- math:
  EpochCoordinator — генерационный барьер «publish → arrive → wait»:
  - `publish(items)`: `total_ = items` (relaxed), `done_ = 0` (relaxed), `gen = gen_.fetch_add(1, acq_rel)`;
    возвращает номер генерации. Контракт: publish вызывается ПОСЛЕ завершения всех воркеров
    предыдущей генерации (тот же контракт, что `CLOSED` в `ncx_cpu_expert.cpp` Impl:193-202).
  - `arrive_and_check()`: `done_.fetch_add(1, acq_rel)`; возвращает `done >= total_` (последний
    воркер видит true).
  - `wait_done(spin_us=200, timeout_us=0)`: deadline = steady_clock + timeout_us (0 = бесконечно);
    цикл: `done_ >= total_` (acquire) → true; иначе sleep spin_us; при timeout → false.
    Единственный источник false — истёкший timeout.
  - Поля `alignas(64) std::atomic<int64_t> gen_, total_, done_` — по кэш-линии на счётчик,
    ложный лошинг исключён (паттерн ncx Impl).
- code_map:
  - `engine/src/nemochonk/engine/live_cache.hpp` (13 строк): шим — `#include "strata/core/live_cache.hpp"`
    + `namespace strata::nemochonk { namespace live = strata::core::live; }`. Тело политики lifted
    в core в S2 шаг 1 (A.1); includers (`block_stats_adapter.hpp:12`, `engine_part01.cuh:7`,
    `unit_test_part01.cuh:5`) не тронуты.
  - `engine/include/strata/core/epoch_coordinator.hpp` (новый, ~60 строк): `strata::sync::EpochCoordinator`,
    header-only, без зависимостей кроме `<atomic>`, `<chrono>`, `<cstdint>`, `<thread>`.
  - `engine/tests/core/epoch_coordinator_test.cpp` (новый): 4 детерминированных кейса
    (publish/arrive/wait, вторая генерация, publish(0) мгновенно, timeout→false→поздний arrive→true).
  - `engine/cmake/strata_gpu_engine.cmake` (+9): цель `epoch_coordinator_test` после блока
    `live_policy_test` (:379-381), по образцу (LANGUAGE CUDA на .cpp, include `include`,
    линковка `CUDA::cudart Threads::Threads`, TIMEOUT 60).
- algorithm_argumentation:
  Почему отдельный класс, а не переиспользование ncx Impl: Impl привязан к wake_gen/sleepers/stop
  и файлу `ncx_cpu_expert.cpp` (nemochonk-приватный); core-классу нужен только барьер генераций
  для future-волн (S2-остатки, slot_finish). Почему header-only: единая точка для тестов и
  движков, нет статической библиотеки ради 60 строк. Почему бит-в-бит шим: политика live-cache
  не менялась с S2 A.1 — меняется только место определения namespace-алиаса; поведение
  подтверждено ctest-срезом (live_cache_test, live_policy_test, nc_block_stats_adapter_test)
  и fast-32k bit-exact плечом.
- algorithm_diagram: algorithm-flow.mmd