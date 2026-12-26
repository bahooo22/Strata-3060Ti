# W25 · DOC_IMPL — реализация FEATURE-MAP + FEATURE-BOOT-LOG

## Что сделано

**Реестр фич** (`engine/include/strata/core/feature_ledger.hpp`, `engine/src/core/feature_ledger.cpp`):

- `enum class FeatureStatus { On, Off, Degraded }` и `feature_status_text()` — единственные слова
  статуса, которые видит терминал.
- `void feature(const char* name, FeatureStatus status, const char* detail)` — запись состояния.
  Пустое имя отбрасывается; существующая запись с тем же именем **заменяется** на месте, новая
  добавляется в конец. Значит фича, которую уточняют несколько веток инициализации, даёт ровно
  одну строку, а порядок строк = порядок первых регистраций.
- перегрузка `feature(name, bool, detail)` — `on/off` без третьей ветки;
- `feature_count()` / `feature_line_at(i, buf, cap)` — побайтно безопасный доступ к строкам
  (`snprintf` в буфер вызывающего, переполнение даёт укороченную строку, а не запись за границу);
- `print_feature_banner()` — печать всех строк в **stderr** ровно один раз (`static bool printed`).

Формат строки: `[feature] <имя>: on|off|degraded - <деталь>`; пустая деталь заменяется на
`no detail recorded`. Разделитель — ASCII `-` и текст только ASCII: stderr на Windows живёт в
кодовой странице консоли (cp866), и кириллица в детали превратилась бы в неверный набор байт.

**Хранилище** — `std::vector<Entry>& ledger()` внутри функции (Meyers singleton): статического
порядка инициализации нет, поэтому регистрация из конструктора глобального объекта движка не
упирается в то, создан ли уже вектор. Вектор закрыт `std::mutex ledger_mtx()`: `feature()` держит
лок на всю замену/вставку, `feature_count()` и `feature_line_at()` — обёртки над unlocked-хелперами,
а `print_feature_banner()` берёт лок один раз на всю таблицу, чтобы поздняя регистрация не вклинилась
в уже печатаемый список. Текст записи копируется внутрь, наружу ссылка не отдаётся.

## Волна карты → запись ledger → место в коде

| запись | файл и строка регистрации | что сообщает |
| --- | --- | --- |
| `q36.fdec-decode` | `engine/src/qwen35/q36_engine.cu:2271`, `:2273`, `:2276` | распаковка KV прямо в decode-ядре вооружена (`--fdec` + KV_Q8/Q4) или флаг молчит на неподходящем типе KV (`degraded`) |
| `q36.kv-fp8` | `q36_engine.cu:2279` | E4M3-ячейки KV (порт W17) работают или тип другой |
| `q36.fa-variant` | `q36_engine.cu:2283` | какая плитка FA реально запускается (`--fa-tile`: 0 = 4x32 baseline) |
| `q36.f16lo-residual-softmax` | `q36_engine.cu:2287` | lo-зеркало softmax включено `STRATA_Q36_F16LO` или нет |
| `q36.pinned-expert-host-memory` | `q36_engine.cu:2292` | сколько слоёв экспертов запинено в host-памяти (`--pinned-layers`: 0 = все разрешённые, -1 = отказ) |
| `q36.read-windows` | `q36_engine.cu:2296` | окна соседних слотов читаются между чанками промпта (`--read-windows > 1`) или один проход на чанк |
| `q36.super-chunk` | `q36_engine.cu:2307` | супер-чанкование включено; `degraded` — запрошено больше 8, бюджет буферов ограничил |
| `q36.gdn-checkpoints` | `q36_engine.cu:2558`, `:2564` | GDN-ring снимает чекпойнты (`STRATA_Q36_CKPT_N/EVERY`) или resume перечитывает промпт |
| `q36.batch-sessions` | `q36_engine.cu:5743` | сколько сессий держат одно decode-окно (`--batch`) |
| `q36.scorer-indexer` | `q36_engine.cu:5746` | эвикция читает скорер (`STRATA_Q36_SCORER_INDEXER=1`) или LFU-штамп |
| `q36.request-profile` | `q36_engine.cu:5749` | разбор по фазам после каждого `DONE` (`STRATA_Q36_PROFILE=1`) |
| `q36.fa-check` | `q36_engine.cu:5752` | FA сравнивается с GEMM-путём (`STRATA_Q36_FA_CHECK=1`) |
| `q4.l3-prefetch` | `engine/src/program/generate.cpp:14300`, `:14306` | L3-предвыборка не резидентных экспертов идёт или выключена |
| `q4.layer-graphs` | `generate.cpp:14371` | графы захвачены (`on`), `--no-capture` (`off`) или захват не состоялся (`degraded`) |
| `q4.cpu-expert-pool` | `generate.cpp:14377` | хост-пул экспертов работает (`--no-pool` = GPU-only пол) |
| `q4.native-expert-pack` | `generate.cpp:14380` | native-упаковка экспертов задействована |
| `q4.gpu-stage-split` | `generate.cpp:14383` | staging разнесён по GPU (`--gpu-stages` / мультитайлинг) |
| `nemo.staging-v2` | `engine/src/nemotron/gpu/init.cu:175` | non-blocking arm/commit + packed H2D включены (`STRATA_NEMO_STAGE_V2=1`) |
| `nemo.pinned-expert-cache` | `init.cu:467` | сколько MiB запинено из запрошенного; halving запроса даёт `degraded` |
| `nemo.kv-mix` | `init.cu:640` | сколько attention-слоёв получили fp8 KV (`STRATA_NEMO_KV_MIX`) |
| `nemo.async-routing` | `init.cu:646` | чтение роутинга остаётся асинхронным или возвращен блокирующий путь |
| `nemo.expert-prefetch` | `init.cu:649` | глубина предвыборки pinned-экспертов (`STRATA_NEMOTRON_PREFETCH`) |
| `nemo.band-prefill` | `init.cu:654` | сколько чанков держится в VRAM на полосу (`STRATA_NEMOTRON_BAND`) |
| `nemo.sparse-prefill` | `init.cu:661` | разреженный FA-префилл включён (`STRATA_NEMO_SPARSE=k`) |
| `nemo.chat-reuse-v2` | `init.cu:742` | ring-снапшоты живут в device-памяти (`STRATA_NEMO_REUSE_V2=1`) |

Печать баннера: `q36_engine.cu:5755` (перед `READY`), `generate.cpp:14388` (после строки
«session is up»), `serve/serve.cpp:57` и `http/server.cpp:171` (перед `READY`). В `serve.cpp` и
`server.cpp` собственный `#include "strata/core/feature_ledger.hpp"`: каталог `src/nemotron` не
видит `gpu/internal.hpp` из этих TU.

Подключение к сборке: `engine/cmake/strata_gpu_engine.cmake` — `src/core/feature_ledger.cpp` входит
в `strata_core`, цель `feature_ledger_test` добавлена рядом с `block_stats_log_test` под тем же
условием `STRATA_BUILD_TESTS`. Никаких новых флагов CMake и окружения не вводилось.

## Как это проверялось

- **Юнит-гейт (CPU):** `engine/tests/core/feature_ledger_test.cpp` — шесть проверок: порядок
  вставки, замена по имени, `no detail recorded` плюс отбрасывание пустого имени, короткий буфер
  `feature_line_at`, конкурентная регистрация (8 потоков × 32 имени: точная кардинальность и
  побайтовое чтение каждой строки) и однократность баннера. Тест печатает баннер в stderr, поэтому
  проверка «печать не трогает stdout» делается на нём же.
- **Стартовый лог на трёх конфигурациях** — гейт волны: запуск `strata-q36.exe`, `strata.exe`,
  nemotron `--serve` и сверка строк `[feature] …` с картой. Откладывается, пока карта GPU занята
  сеткой W23 (по указанию хозяина прогоны не запускать).
- **Сборки:** цели `feature_ledger_test`, `strata_nemotron`, `strata_qwen35`, `strata` в дереве
  `F:/tmp/build-w25` (Ninja, CUDA 13.3, sm_86, `STRATA_BUILD_TESTS=ON`). Снятие 2026-12-25T03:15Z:
  `RC_LEDGER_TEST_BUILD=0`, `RC_LEDGER_TEST=0`, `RC_NEMOTRON=0`, `RC_Q36=0`
  (`F:/tmp/b-w25-all.log`), `RC_STRATA=0` (`F:/tmp/b-w25-strata.log`). Первая попытка
  (`F:/tmp/b-w25-all-2.log`) дала `RC_Q36=2` и `RC_STRATA=2` на `.c_str()` от тернарника
  строковых литералов — тип `const char*` не имеет методов; правка сняла обёртки в
  `q36_engine.cu:2287` и `generate.cpp:14380`, `:14383`.

## Чего сознательно нет

1. `q4.kv-fp8`, `q4.mono-moe`, `q4.w8a8` — рычаги читаются внутри `engine/src/prefill/*`, куда
   реестр ещё не проведён; точка регистрации должна быть там, где состояние уже разрешено.
2. `nemo.f16lo` — env читается на каждый launch внутри `fa.cuh`; одна строка на старте требует
   вынести чтение в `env.hpp`, а это уже изменение движка, не отчёт.
3. Волны без переключателя (`W15 SERVE-BATCH`, `W1 LCM`, `S3`, `START-HERE`) и служебные
   (`CLEANUP`, `W13-NORM`, `README`, `CI`, `GH`) — у них нет состояния «не подключилась»: код либо
   собран, либо нет, и это проверяется сборкой, а не логом старта.
4. Metal/SYCL-пути — списки источников прочитаны, регистаций не добавлено: движки на этих бэкендах
   собираются из других целей, и проверка старта на них недоступна на этом стенде.

## Риски, названные хозяином, и чем закрыт каждый

| риск | закрыто | чем проверено |
| --- | --- | --- |
| `READY` у q36/nemotron живёт в stdout — лишняя строка ломает протокол | весь блок пишется в `stderr`: `std::fputs(buf, stderr)` в `engine/src/core/feature_ledger.cpp`, stdout не трогается ни в одной функции реестра | чтение `terminal/serve/server.py:1127` (`stdout=subprocess.PIPE, stderr=self.log`) и цикла читалки, который ждёт `line.startswith("READY")`; юнит-тест печатает баннер и `PASS`-строки раздельно по потокам |
| дублирование: баннер `knobs:` q36 и таблица ledger напечатают одно дважды | детали четырёх записей (`q36.fdec-decode`, `q36.kv-fp8`, `q36.fa-variant`, `q36.pinned-expert-host-memory`) переписаны так, чтобы называть **маршрут**, а не значение: число остаётся за баннером `knobs:` (`8a9688ad8`) | сравнение текста строк в `q36_engine.cu:2271-2300` с форматом баннера; ни одна деталь не содержит значения рычага |
| параллельная регистрация batch-сессий | реестр под `std::mutex`, печать — один лок на всю таблицу | `test_concurrent_registration`: 8 потоков × 32 имени, ожидается ровно +256 записей и побайтовое совпадение каждой строки |
| Metal/SYCL-сборки не собирают q36/nemotron | новые вызовы живут только в CUDA-файлах движков; в общий слой попали хедер и `feature_ledger.cpp` (чистый C++), `generate.cpp` в SYCL-портах нет | чтение списков источников: `engine/cmake/strata_gpu_engine.cmake:9` (`strata_core`), `:777` (единственная цель `strata`), `engine/sycl/CMakeLists.txt`, `engine/metal/CMakeLists.txt` — `#if`-заглушка не понадобилась |
| парсеры логов якорятся на `^strata (generate|serve):` | префикс `[feature]` зафиксирован в документации как отдельная поверхность лога: `docs/TERMINAL.md` (пункт «Feature ledger») и `docs/FEATURE-MAP.md` («Как читать») | grep по репозиторию: якоря `^strata (generate|serve):` в читалках логов не найдены, значит риск относится к будущим парсерам — и они получают письменный контракт вместо неявного |

## Риск, который держит эта реализация

Расплывание логирования по движкам: если бы каждая волна печатала своё состояние сама, формат
строк разошёлся бы в трёх файлах. Общий `strata_core` даёт один формат и одну точку печати,
а карта `docs/FEATURE-MAP.md` остаётся единственным местом, где связка «волна → запись»
фиксируется человеком: тест её не проверяет.
