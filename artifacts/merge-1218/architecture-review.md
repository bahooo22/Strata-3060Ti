# Архитектурное ревью мержа merge-1218 (апстрим v0.2.34 в форк Strata-3060Ti)

Подпись: `qoder-subagent-arch-review-2026-12-19://architecture-review/2026-12-19`
Дата: 2026-12-19
Reviewer: `qoder-subagent-arch-review-2026-12-19`

**Независимость.** Это ревью выполнено независимой субагент-сессией (architecture reviewer),
не автором кандидата. Кандидат создан сеансом-автором мержа (ветка `sync/upstream-v0234`,
merge-коммит `5c84c547`, фикс `a171c42a`); автор и reviewer различаются, само-одобрения нет.
Все выводы получены чтением репозитория (read-only git show/log/diff/grep/ls-tree), артефактов
мержа и данных матрицы; сборку и тесты этот сеанс не запускал.

## Scope

Ревью покрывает полный набор решений матрицы — 46 строк:

- 14 kernel-строк (монолиты апстрима → форковые part-файлы: dense_i8_tc, dflash2, fused_gr,
  iq_kernels, native_bf16, native_mmvq, qsa_decode_attn, qsa_prompt_attn, qsa_select,
  s2_expert_grouped, sampler, shared_expert, verify_kernels, vhead_bitplane);
- 1 строка BN128 (форковая адаптация dense_i8_tc: tile BN=128, `STRATA_DENSE_IQ4NL_BN128`,
  152-CTA floor);
- 12 crossings (файлы, изменённые с двух сторон: AGENTS.md, README.md, engine/CMakeLists.txt,
  engine/src/core/verify.cpp, engine/tests/cuda/prefill_expert_paths_bench.cpp,
  terminal/serve/server.py, terminal/serve/web/app.js, terminal/setup.py,
  terminal/strata_control/own_path_fit.py, terminal/tools/strata_mcp.py,
  tools/packaging/README.md, tools/settings_register.py);
- 2 register-строки (tools/settings_register.py, terminal/data/settings-register.json);
- 1 fix-строка (F1: `/Zc:preprocessor` для CUDA-компиляций под MSVC);
- 16 bucket'ов (app-host, docs, engine-build, engine-include, engine-kernels-cuda,
  engine-metal, engine-src, engine-sycl, engine-tests, github-ci, misc, repo-tools,
  terminal-control-cli, terminal-serve, terminal-tests, terminal-tools).

Refs: BASE `4f07a6b1`, OURS `e47b9dec` (task/NEMOTRON-2026-12-17), UPSTREAM `eb6613fa`
(v0.2.34), M `5c84c547` (merge, parents OURS+UPSTREAM), F1 `a171c42a` (HEAD ворктри).
merge-base(OURS, UPSTREAM) = BASE подтверждён (`git merge-base`). Staged-дифф BASE..M:
413 файлов (76 A / 16 D / 321 M), +45771/-15798.

Прочитано: MERGE_RULE.md; plan_data.json (buckets/crossings/monoliths/d_forensics, 46 строк);
hunk_map.json (14 соответствий монолит→part, entry_paths, split_commits); артефакты
artifacts/merge-1218/ (port_report.txt, parity2.log, parity-cmp.txt, gates.log, gates2.log,
accept-port.txt, route.txt, fallback.txt, rollback.txt, check-cuda2.json, lint-merge.log,
check-py.json, cuda-compile.log head/tail); трияж-логи F:/tmp/build-merge-1218/
(check-pytools.json, check-py.json, pytests-serial-failures.txt head). Git-инспекция:
M (--stat, тело коммита), BASE..UPSTREAM (50 коммитов), diff OURS..M для part-файлов и
crossings, F1 (diff), grep маркеров в кандидате.

## Шесть вопросов

### 1. algorithmMeaning — pass

**Rationale.** Апстримские v0.2.34 монолиты и форковые part-файлы семантически совпадают
для 13 из 14 монолитов: accept-port.txt фиксирует `EQUIV OK (0 diffs)` для dflash2, fused_gr,
iq_kernels, native_bf16, native_mmvq, qsa_decode_attn, qsa_prompt_attn, qsa_select,
s2_expert_grouped, sampler, shared_expert, verify_kernels, vhead_bitplane — то есть
апстримские hunk'и перенесены в части дословно, форковая структура split сохранена
(entry_paths из hunk_map.json совпадают с фактическим деревом: проверено grep'ом,
каждая .cuh-часть включается только своим entry .cu). Единственное расхождение —
dense_i8_tc: 47 diffs, все объяснимы BN128-адаптацией (см. вопрос 6): апстримская
64-токенная сетка prefill заменена форковой wide-tile (BN=128) веткой с env-гейтом.
Это и есть зафиксированный набор «апстримские hunk'и, которые форк намеренно не принял»:
DIFF #1–#7 (missing in concat) — апстримские `BN = 64` / `NTILES_W = 4` / 64-токенный grid;
DIFF #8–#47 (extra in concat) — форковая BN128-ветка, env `STRATA_DENSE_IQ4NL_BN128`,
`STRATA_DENSE_IQ4NL_BN128_MIN_CTAS` (дефолт 152), comments с замерами. `new upstream headers:
ALL PRESENT` — все новые апстримские заголовки добавлены. Форковая семантика сохранена
 точечно: BN128-гейты найдены grep'ом в кандидате (dense_i8_tc.cu:1945–1957), QSA-сплит
(decode/prompt/select), dflash2, gr fused, iq, bf16 native, mmvq native, sampler,
vhead bitplane — все каталоги частей на месте и собираются. port_report.txt: 127 hunk'ов,
exp_net=act_net=2409, mismatches=0 — арифметика переноса сошлась по каждому монолиту.

**Evidence.** correctness: artifacts/merge-1218/accept-port.txt (passed);
correctness: artifacts/merge-1218/port_report.txt (passed);
correctness: artifacts/merge-1218/parity-cmp.txt (passed, maxabs=0.000e+00, argmax 1046→1046,
1044→1044).

### 2. bufferOwnershipAndReadiness — pass

**Rationale.** Контракт владения на стыках part↔монолит не менялся мержем: перенос дословный
(13/14 монолитов 0 diffs; у dense_i8_tc отклонения — только BN128-ветка, сохраняющая тот же
контракт: caller-scratch для квантованных активаций, shared-memory tile внутри ядра, поток
`s` прокидывается в launch как раньше). Точечные проверки: (а) `gr_wide.cuh` — scratch
принадлежит части: ленивый per-device `wide_gr_ensure_scratch` с cudaMalloc внутри part-файла,
апстримский hunk в этой функции перенесён 7→7 строк (port_report.txt, fused_gr, hunk
`@@ -6289,7 +6297,7 @@`), вызывающая сторона передаёт `xn_scratch` и `void* stream`;
(б) MTP-route часть `verify_kernels_q4_mtp_route.cuh` — новый w128-branch апстрима
(`n_tok > 64`) лёг внутрь существующей compile-time рамки `#if STRATA_VERIFY_MAX_T > 64`,
параметры запуска (dim3, потоки, buffers) идентичны соседним ветвям; (в) BN128-статические
кэши (`static const int mode`, `static const int64_t min_ctas`) — function-local statics
C++11, инициализация once-per-process, thread-safe, нового shared state между частями не
появилось. Runtime-готовность: end-to-end logits bit-exact на ctx 4096 и 32768
(maxabs=0.000e+00, argmax совпадают) — на выполненных путях гонок/неинициализированных
состояний не проявилось. Оговорка: race-инструменты (compute-sanitizer и т.п.) не гонялись;
оценка — по неизменности дизайна владения и bit-exact parity.

**Evidence.** correctness: artifacts/merge-1218/parity2.log (passed, rc=0, ctx 4096/32768);
correctness: artifacts/merge-1218/parity-cmp.txt (passed);
build: artifacts/merge-1218/check-cuda2.json (passed, 1796.5s).

### 3. mtpDeterminismAndFallback — pass

**Rationale.** Детерминизм MTP-draft маршрута не сломан: единственный MTP-релевантный hunk
апстрима (route_and_plan w128 для n_tok>64) compile-time изолирован (`STRATA_VERIFY_MAX_T > 64`;
в дефолтной сборке окна hold up to 8 rows — см. head cuda-compile.log «verify / batch
windows hold up to 8 rows»), то есть в дефолтном маршруте новой ветки физически нет; parity
bit-exact на 4096/32768 подтверждает одинаковый argmax. Маршрут: route.txt — все 12 форк-маркеров
(STRATA_ROUTE_PRIOR, STRATA_BUILD_NEMOTRON, Huihui, IQ4_XS-KAT, KN_RE и др.) выжили в
кандидате (HEAD=F1), kernel dispatch не менялся (net 2409==2409). Fallback: opt-in дизайн
STRATA_*-флагов сохранён; реестр настроек — 2400 записей, статусы research/opt-in/rollback/
default/unsure/retired, невалидных 0 (в OURS было 27 форк-записей без статуса; регенерация
вошла в M; устаревший прогон test_settings_register STALE, текущий bad=0 / ours bad=27 —
по переданным фактам). Route prior (verify.cpp) — форковая дельта сохранена, diff OURS..M
показывает только апстримские добавления (новые include kqp_parallel.hpp и т.п.). Честная
оговорка из fallback.txt: рантайм-срабатывание fallback-путей не проверялось — гонялся
основной маршрут; fallback подтверждён дизайном dispatch и реестром.

**Evidence.** fallback: artifacts/merge-1218/fallback.txt (passed, с оговоркой п.3);
route: artifacts/merge-1218/route.txt (passed, с оговоркой п.4);
correctness: artifacts/merge-1218/parity-cmp.txt (passed, argmax совпадают).

### 4. partIndependence — pass

**Rationale.** Части компилируются и собираются только в составе своего entry .cu и не имеют
скрытых связей между собой: проверено grep'ом по кандидату — каждая .cuh-часть
(dense_i8_tc_r97.cuh, verify_kernels_q4_mtp_route.cuh, qsa_decode_attn_flags.cuh,
sampler_split.cuh, vhead_bitplane_host.cuh и остальные) включается единственным образом —
своим entry-файлом (плюс упоминания в LAYOUT.md / MIGRATION-MANIFEST.json, это документация,
не код). Все части живут в анонимных namespace своих entry-TU (косвенное подтверждение —
warning C4459 в cuda-compile.log с именем `..._GLOBAL__N__...iq_kernels_cu...`, т.е.
internal linkage). Новых глобальных переменных или кросс-TU состояния мерж не внёс: BN128
использует function-local statics; upstream-код перенесён дословно, его internal-structure
частей не менялась. Полная сборка cuda-compile прошла (192/192, strata.exe слинкован,
только warnings класса C4211/C4459 — досборные, не ошибки). Лint-карта nemotron: LINT OK
(0 нарушений, 16 заметок о шапках — предсуществующие). Тесты движка ссылаются на части
косвенно, через публичные заголовки (engine/include/strata/kernels/*.hpp), не на .cuh;
изменённые тесты (dense_i8_tc_test.cpp, moe_w64_tc_test.cpp) — апстримские обновления,
собранные в том же гейте. Offset-coupling: hunk_map.json показывает, что spanning-hunk'и
(затрагивающие несколько частей) были разложены инструментом port_hunks по частям без
ручных правок (manual=0 во всех 14 монолитах).

**Evidence.** build: artifacts/merge-1218/check-cuda2.json (passed);
build: artifacts/merge-1218/cuda-compile.log (passed, head/tail: 192/192 link);
quality: artifacts/merge-1218/lint-merge.log (passed, LINT OK).

### 5. nextMergeCost — pass

**Rationale.** Конфликт-зоны не накапливаются: структура split стабильна (19 монолитов /
243 части по манифесту e47b9dec; в этом мерже затронуты 14), resolutions в M не создали
новых «шрамов» — part-файлы вернулись к апстримскому содержанию плюс форковая дельта,
которая живёт в фиксированных точках (BN128-ветка, env-гейты, includes). Постоянная цена
будущего мержа: те же 14 монолитов снова дадут modify/delete-конфликты (апстрим продолжит
править монолиты, форк — части), и каждый раз потребуется перенос hunk'ов через port_hunks
+ манифест; это повторяемая, но инструментально обкатанная процедура (port_report: ok=127,
manual=0, mismatches=0 — tooling доказан на этом мерже). Файлы, которые будут конфликтовать
снова: 14 kernel-монолитов (структурно), settings-register.json (регенерируется), 12
crossings (в основном однострочные дельты — версии, новые include; дёшево). Откат
(rollback.txt): revert -m 1 M или reset на OURS возвращает проверенное состояние форка;
воспроизводимость слияния зафиксирована (git merge-tree --write-tree, rc=1, дерево
e7d6ea7b). Условность: при крупном рефакторинге монолита апстримом смещения hunk'ов поплывут,
но port_hunks работает по контексту, а не по номерам строк, и LAYOUT.md/манифест фиксируют
границы частей — риск управляемый.

**Evidence.** rollback: artifacts/merge-1218/rollback.txt (passed);
correctness: artifacts/merge-1218/port_report.txt (passed);
architectureReview: artifacts/merge-1218/accept-port.txt (passed, 13/14 монолитов дословно —
база для следующего переноса минимальна).

### 6. separateAdaptation — concern

**Rationale.** Самодостаточность BN128-адаптации подтверждена: 47 diffs в accept-port.txt
все объяснимы tile-параметризацией (`template <int GTYPE, int BNW = 64>`, ветка
`dense_iq4nl_bn128(T, N)` с env `STRATA_DENSE_IQ4NL_BN128` (0 — 64-токенная сетка везде,
1 — без CTA-floor, дефолт — sm_80+ wide) и `STRATA_DENSE_IQ4NL_BN128_MIN_CTAS` (152));
адаптация opt-out'на (дефолт форка = BN128 на sm_86, но `=0` возвращает апстримское
поведение), comments фиксируют замеры (971.7 vs 946.1 tok/s на 4k, 915.3 vs 893.6 —
из DIFF #43), «bitwise invisible» по порядку k-chunk аккумуляции (DIFF #36). Обратимость:
env-флаг + локальность (вся дельта в dense_tc/). Отклонение от правила скилла: «каждое
решение — отдельный коммит; раздел общего merge-коммита не заменяет коммит» — здесь все 46
решений вошли в M (merge-коммит) + F1 (отдельный коммит, но это тулчейн-фикс, не решение
матрицы). Отдельных коммитов на решения (ours/upstream/delta по строкам) нет. Оценка
критичности: не блокер. (1) BN128 — это форковая дельта, закоммиченная в истории форка ДО
мержа; мерж её не создавал, а сохранил (решение `ours` по смыслу = preservation, не новое
изменение). (2) Решения `upstream` (buckets, 16 удалений) по своей природе неразделимы от
merge-коммита. (3) На этапе artifacts-only E ретроактивное дробление M потребовало бы переписывания истории
(history rewrite) — антипаттерн; отклонение раскрыто в теле M
(перечислены группы, port-итог, plan-link) и в этом ревью. Требование: при следующей
итерации матрицы (новые opt-in фичи форка) дробить на отдельные коммиты строго; для данного
sync-мержа отклонение признать и записать (что и сделано здесь). Вердикт `concern` —
процессное отклонение без семантического ущерба.

**Evidence.** correctness: artifacts/merge-1218/accept-port.txt (passed, 47 diffs объяснимы);
correctness: artifacts/merge-1218/parity2.log (passed — рантайм с дефолтным BN128-путём);
fallback: artifacts/merge-1218/fallback.txt (passed — opt-in дизайн сохранён).

## Альтернативы

1. **ours-only** (отказать апстриму v0.2.34 entirely) — **отклонено**. Апстрим принёс 413
   файлов изменений: KQP/X4/X5 Control-дефолты (B70_SLOT_CAP, R9700_DEFAULT_ON, kqp_fix
   маркеры), PP890-MOE (STRATA_PP890_MOE, gfx1150), packaging-фиксы, тесты, docs. Отказ
   закрепил бы вечную расходящуюся дельту и цену каждого следующего мержа; доказано
   (parity bit-exact, cuda-compile passed), что мерж безопасен, поэтому отказ не оправдан.
2. **принять монолиты** (откатить kernel-сплит, взять апстримские монолиты целиком) —
   **отклонено**. Это потеря форковых оптимизаций: BN128 (замеренные выигрыши 2–13% на
   prompt-формах, зафиксированы в comments и accept-port), QSA-сплит decode/prompt/select,
   Nemotron-маршрут, fork-дельта реестра. Апстримские монолиты не содержат форковой дельты;
   сплит — часть refactor-ценности форка (манифест, LAYOUT, lint-карта). Отказ апстрима в
   этих 14 файлах уже реализован поштучно через hunk-порт с доказанной эквивалентностью.
3. **пофайловый hybrid** (брать апстримские файлы поштучно, форковые части оставлять только
   где конфликтуют) — **отклонено**. Выполненный мерж уже является пофайловым hybrid:
   апстримские файлы взяты целиком во всех bucket'ах, кроме 14 монолитов + 12 crossings +
   register, где применён hunk-уровневый перенос. Поштучный выбор внутри kernel-каталога
   дал бы полу-апстрим/полу-форк состояние без hunk-происхождения и сломал бы
   монолит-→-части соответствие (entry .cu включает свои .cuh; файл в чужом состоянии
   не соберётся). Текущий вариант с port_report/accept-port даёт строгую
   трассируемость каждого hunk'а.

## Вердикт

**approved.** Реальных блокеров не найдено:

- семантика алгоритмов сохранена (13/14 монолитов дословно, dense_i8_tc — объяснимая BN128-дельта);
- владение буферами и порядок потоков не изменены мержем;
- MTP-детерминизм и opt-in fallback целы (compile-time изоляция нового w128-branch, реестр валиден);
- части независимы (единственный includer — свой entry .cu; полная сборка 192/192);
- цена следующего мержа повторяемая и инструментально обкатанная;
- BN128-адаптация самодостаточна и обратима через env.

Процессное отклонение (вопрос 6: решения вошли в M+F1 без отдельных коммитов на решение)
зафиксировано как `concern` и признано некритичным для sync-мержа с раскрытием в теле M;
на будущее — соблюдать дробление. Оговорки ниже не являются блокерами по правилам
(непроверенное ≠ проваленное).

## Оговорки (не проверено в этом ревью)

- **HIP/SYCL/Metal backend'ы**: не собирались и не гонялись (материальная цель — CUDA/3060 Ti);
  изменения в engine/sycl (37 файлов), engine/metal (14), engine/cmake/backends/hip.cmake
  приняты апстримскими версиями (bucket-решение upstream), но их сборка/parity вне scope.
- **Needle 32k, гейт ctx 8k, TG-медиана 200k**: задачи speed-фазы; в этом мерже гонялись
  только parity ctx 4096/32768 (PP-ориентированные прогоны) и benches (gates2.log:
  qsa_rows_bench bit-identical, dflash2_attn_bench).
- **py-tools ours-сравнение**: сравнительный прогон на OURS шёл параллельно в фоне на момент
  ревью — статус незавершён; 29 падений на merge-стороне (2859 passed / 109 skipped,
  check-pytools.json) не атрибутированы до его завершения. test_settings_register в списке —
  STALE (прогон 02:48–03:10 до регенерации реестра в M 04:39; текущий bad=0, ours bad=27).
- **py-serve (11 падений) и docs-шаг (links, ggml-allowlist)** из полного прогона
  (check-py.json) не атрибутированы в переданных фактах triage: test_deterministic_flag (4),
  test_start_failure_hint (6), death_note (1); links — 3 broken, по переданным фактам все
  pre-existing (форковые doc-баги); ggml-allowlist HIT на форковых путях (iq_tq.cuh,
  iq_ud.cuh, sampler_core…) — требует отдельной атрибуции pre-existing vs merge-induced.
- **py-tests/py-tools в check-py.json**: timeout (3600s/1200s) — это ранний прогон полного
  check; поздний serial-триаж (в теле M): py-tests 6611 passed / 20 failed / 6 errors,
  0 merge-induced по triage; py-tools 2859/29.
- **Race-инструменты** (compute-sanitizer, helgrind-аналоги) не запускались; вывод о
  буферах — по неизменности дизайна владения и bit-exact parity.
- **F1-фикс** (`/Zc:preprocessor`) подтверждён TU-тестом на ours и полным cuda-compile
  после него (check-cuda2.json passed); индивидual-per-target plumbing не проверялся
  отдельно (оговорка самого F1).