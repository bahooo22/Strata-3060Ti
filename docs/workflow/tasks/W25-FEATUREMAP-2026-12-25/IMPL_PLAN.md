# IMPL_PLAN

- implementation_algorithm: один реестр в общем `strata_core`, вызываемый там, где движок уже знает своё
  состояние; печать — один проход по вектору в `stderr` непосредственно перед протокольной строкой
  готовности. Шаги:

  1. `engine/include/strata/core/feature_ledger.hpp` — публичный API:
     `enum class FeatureStatus { On, Off, Degraded }`, `void feature(const char* name, FeatureStatus,
     const char* detail)`, перегрузка `feature(name, bool on, detail)`, `const char* feature_status_text
     (FeatureStatus)`, `void print_feature_banner()`, `size_t feature_count()`. Реестр — function-local
     `static std::vector<Entry>` (Meyers), поэтому статического порядка инициализации между TU нет.
     `feature()` заменяет запись по тому же `name` (вектор мал — линейный поиск, O(n) при n ≈ десятки),
     новая запись становится в конец: порядок строк = порядок инициализации движка.
  2. `engine/src/core/feature_ledger.cpp` — формат строки `[feature] <имя>: on|off|degraded - <деталь>`,
     `degraded` и `off` без детали печатаются как `no detail recorded` (пустая причина в логе бесполезна,
     а требовать её сигнатурой нельзя — вызовов больше, чем мест с готовой причиной). Текст ASCII:
     `stderr` на Windows — cp866, не-ASCII в разделителе ломает и читаемость, и `grep` по логу.
     `print_feature_banner()` идемпотентен: печатает один раз за процесс (флаг в том же статике), чтобы
     повторный вызов из общего кода не удваивал блок.
  3. `engine/cmake/strata_gpu_engine.cmake:9` — `src/core/feature_ledger.cpp` в список `strata_core`
     (там же, где `src/core/layout.cpp`), чтобы вызов жил в общем слое, а не копировался в `main.cpp`
     каждого движка. Отдельных списков для SYCL/Metal не трогаем: файл — чистый C++ без CUDA, а
     `engine/sycl/CMakeLists.txt:350,393` и `engine/metal/CMakeLists.txt:182` собирают те же core-исходники.
  4. q36 (`engine/src/qwen35/q36_engine.cu`): регистрация в том же блоке, где читаются рычаги
     (`:2257-2267`, сразу после печати `knobs` и `fdec armed`), потому что именно там значения `knob()`
     уже окончательные (после клампинга), а `kv_type` уже известен. Печать — перед
     `std::printf("READY %d stop\n", E.ctx)` (`:5695`).
  5. qwen4 (`engine/src/program/generate.cpp`): регистрация непосредственно перед
     `strata generate: session is up` (`:14366`) — там уже решены `o.no_capture`, `native_pack`,
     `o.no_pool`, `multi_gpu`, успех `session_capture` и путь L3-prefetch. Печать — сразу после этой строки.
  6. nemotron: регистрация там, где читается env (инициализация пула/маршрута), печать перед
     `std::printf("READY %lld\n", ...)` в `engine/src/nemotron/serve/serve.cpp:56` и перед
     `READY %lld port %d` в `engine/src/nemotron/http/server.cpp:170`.
  7. Тест `engine/tests/core/feature_ledger_test.cpp` + цель по образцу `block_stats_log_test`
     (`engine/cmake/strata_gpu_engine.cmake:499-503`): проверка трёх статусов, замены дубля по имени,
     порядка вставки, ASCII-формата строки и идемпотентности печати. Тест — CPU, GPU не трогает.

- algorithm_spec: algorithm.json
- algorithm_diagram: algorithm-flow.mmd
- code_parts:
  - новые: `engine/include/strata/core/feature_ledger.hpp`, `engine/src/core/feature_ledger.cpp`,
    `engine/tests/core/feature_ledger_test.cpp`, `docs/FEATURE-MAP.md` (вычитанная карта),
    `docs/FEATURE-MAP.auto.md` (снятая генератором, чтобы повторный прогон не тёр ручную вычитку).
  - правки: `engine/cmake/strata_gpu_engine.cmake` (+1 исходник в `strata_core`, +1 цель теста),
    `engine/src/qwen35/q36_engine.cu`, `engine/src/program/generate.cpp`,
    `engine/src/nemotron/serve/serve.cpp`, `engine/src/nemotron/http/server.cpp` и точки регистрации
    nemotron; каждая правка — вызов `feature(...)`/`print_feature_banner()`, без изменения маршрутов.
  - набор записей определяется колонкой «где включается» карты: волна с переключателем (флаг/env/гейт)
    или с запасным путём даёт запись; волна без переключателя (внутренняя оптимизация ядра) в ledger не
    входит и помечается в карте как «постоянно включена». Никаких новых флагов: реестр только сообщает.
- delegation: все три роли (A идея/карта-генератор, H код и план, N ревью) — этот сеанс по разрешению
  хозяина; в артефактах `reviewer=self`, `independent=false`. Прогоны на GPU не запускаются — карта
  занята сеткой W23; допускается сборка и CPU-тесты (проверка «на ум», не на скорость).
- risks:
  - `stdout` — протокол: `terminal/serve/server.py:1156` парсит его на `READY`/`ERR`, поэтому блок
    печатается строго в `stderr`; любая ошибка в этом месте ломает приёмку волн, а не только лог.
  - Дублирование: баннер `knobs` q36 уже печатает значения рычагов. Лечится тем, что ledger отвечает на
    другой вопрос — «маршрут вооружён или ушёл на запасной путь», — и деталь строки ссылается на
    маршрут, а не повторяет число; рядом с уже существующей строкой движка ledger не вводит второй
    формулировки того же факта.
  - Статический порядок: если бы реестр жил в глобальной переменной, порядок строк зависел бы от
    порядка инициализации TU — отсюда function-local static.
  - `degraded` без замера: статус ставится только там, где код явно видит отказ от предпочтительного
    маршрута (условие выбора пути), а не по догадке; иначе лог врёт приёмкам, которые на него обернутся.
  - Металл/SYCL: запись вызывается из CUDA-only файлов движков, поэтому в эти сборки попадают только
    хедер и `.cpp` общего слоя — проверяется чтением списков источников, компиляция этих бэкендов в
    данной волне не запускается (общее правило форка).
  - Параллельная регистрация: batch-сессии nemotron и serve-цикл достают до того же вектора, что и
    инициализация. Закрыто мьютексом `ledger_mtx()` в `feature_ledger.cpp`: лок держится на всю печать
    таблицы, а не на строку, чтобы поздняя запись не вклинилась в уже печатаемый список; публичные
    `feature_count()`/`feature_line_at()` — обёртки над unlocked-хелперами. Проверка — тест
    `test_concurrent_registration` (8 потоков × 32 имени, точная кардинальность и побайтовое чтение
    каждой строки).
  - Якоря парсеров логов: существующие читалки старт-лога якорятся на строки вида `strata serve: layer
    split: ...` (`docs/TERMINAL.md:291`), поэтому префикс `[feature]` зафиксирован в docs как
    отдельная поверхность (`docs/TERMINAL.md`, пункт «Feature ledger», и `docs/FEATURE-MAP.md`), а не
    остаётся неявной договорённостью одного файла.
