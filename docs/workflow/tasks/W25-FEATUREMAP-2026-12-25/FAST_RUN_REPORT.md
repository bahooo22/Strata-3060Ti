# FAST_RUN_REPORT

G4-мера W25 — не скорость токенов, а согласие реестра с живым баннером: правка задачи добавляет
строки ledger и документы, горячий путь она не трогает. Скоростные прогоны не запускались по запрету
хозяйки («пока заполняется сетка w23 — прогоны запускать нельзя»).

- window: 32k
- runs: 5 (3 повтора `strata-q36.exe` + 2 повтора `strata.exe`), режим `--serve`, генерация не вызывалась;
  позднее добавлены 2 q4_lite-стена (см. раздел «q4_lite-стенд») и 2 повтора `strata-nemotron.exe`
- hardware: RTX 3060 Ti 8 GiB, CUDA 13.3; сборки `F:/tmp/build-w25/strata-q36.exe`
  (sha256 `a50afe162f3b0660…`, 51.8 MiB) и `F:/tmp/build-w25/strata.exe` (sha256 `0eca3074c8124232…`,
  92.2 MiB), снято 25.12 в 11:32–11:37
- build_flags: `cmake --build F:/tmp/build-w25 --target strata-q36 -j 3` и тот же `--target strata`,
  vcvars64 + `PATH=F:\CUDA\cuda-13.3\bin`, `TMP/TEMP=F:\tmp\nvcc-tmp`
- median: старт -> первая `[feature]`-строка: qwen35moe 74 672 мс (74 609 / 76 187 / 74 672),
  nemotron 4 047 мс (4 015 / 4 047)
- spread: qwen35moe 2,12 %, nemotron 0,80 %
- sanity_threshold: три условия — (1) число баннер-строк равно числу записей реестра в движке
  (q36 = 12, nemotron = 8, q4_lite = 5); (2) `w25_g4_ledger.py` даёт `DIFF 0 EXTRA 0 DEGRADED 0 COND 0`
  по снятому семейству; (3) в nemotron-баннере присутствует `nemo.staging-v2` — до правки
  `engine/src/nemotron/gpu/init.cu` этой строки не было (MISSING)
- delta_vs_32k_baseline: скорость не измерялась; регресс по построению невозможен — правка добавляет
  один вызов `strata::core::feature()` в секцию инициализации до `print_feature_banner()`, вне цикла
  генерации и вне аллокаций. Базис по содержанию баннера: nemotron до правки печатал 7 строк, после — 8.

## Строки «на прогоне» (окно 32k, рычагов не задано)

| ledger | в логе | деталь |
| --- | --- | --- |
| `q36.fdec-decode` | off | `--fdec unset: every decode step runs split-K` |
| `q36.kv-fp8` | off | KV cells are not E4M3 (`--kv-type`) |
| `q36.fa-variant` | off | the 4x32 baseline tile runs (`--fa-tile` unset) |
| `q36.f16lo-residual-softmax` | off | unset: the tile chosen by `--fa-tile` runs |
| `q36.pinned-expert-host-memory` | on | pinned expert host memory active |
| `q36.read-windows` | off | unset |
| `q36.super-chunk` | off | unset |
| `q36.gdn-checkpoints` | off | unset |
| `q36.batch-sessions` | off | unset |
| `q36.scorer-indexer` | off | unset |
| `q36.request-profile` | off | unset |
| `q36.fa-check` | off | unset |
| `nemo.pinned-expert-cache` | on | 6144 of the requested 6144 MiB pinned in 1147 slots |
| `nemo.kv-mix` | on | 6 fp8 + 0 fp16 attention layers |
| `nemo.async-routing` | on | default: routing read-back stays async, chain per band |
| `nemo.expert-prefetch` | on | depth 8 pinned experts staged ahead of compute |
| `nemo.band-prefill` | off | `STRATA_NEMOTRON_BAND` unset: chunk-sequential prefill |
| `nemo.sparse-prefill` | off | unset: prefill attention stays dense |
| `nemo.staging-v2` | off | unset: the blocking staging path, byte-identical to the default |
| `nemo.chat-reuse-v2` | off | unset: chat reuse keeps host snapshots and memcmp |
| `q4.native-expert-pack` | on | the native expert pack: verify windows only, no session graphs |
| `q4.cpu-expert-pool` | on | the routed experts run on the CPU pool between the captured graphs |
| `q4.layer-graphs` | degraded | capture was asked for and did not happen: the engine runs without graphs |
| `q4.gpu-stage-split` | off | one stage owns the whole model |
| `q4.l3-prefetch` | on (при `STRATA_L3_PF=1`) | the next layer's top 4 non-resident experts, routers mirrored in RAM; без рычага строки нет |

## Что дал прогон (два дефекта реестра, исправлены в этом же коммите)

1. Колонка «по умолчанию» была завышена у шести записей: генератор `w25_feature_registry.py`
   читал тернарник в аргументе `feature()` как `On`. Живой баннер без рычагов даёт `off` у
   `q36.fa-variant`, `q36.super-chunk`, `q36.gdn-checkpoints` и `on` у `nemo.kv-mix`,
   `nemo.async-routing`, `nemo.expert-prefetch`. Значения зафиксированы в словаре `DEFAULTS`
   с обоснованием, диф реестра — ровно 6 пар `default` + `default_basis`.
2. `nemo.staging-v2` не печатался вообще: единственная регистрация стояла в
   `GpuForward::Impl::batch_set` (`engine/src/nemotron/gpu/init.cu:175`), а `batch_set` к моменту
   `print_feature_banner()` ещё не исполнялся. Добавлена регистрация в секции инициализации
   (`engine/src/nemotron/gpu/init.cu:668`), `batch_set` продолжает обновлять ту же строку при
   реальном пересоздании пула; `sites` в реестре показывает оба места.

## Выделенный стенд nemotron (снят после перехода G4)

До этого хода семейство nemotron собиралось только как статическая библиотека:
`add_library(strata_nemotron STATIC …)` (`engine/cmake/nemotron_gguf.cmake:4`) и
`target_link_libraries(strata PRIVATE strata_nemotron)` (`:32`), а имя `strata-nemotron` существовало
лишь в первой строке комментария к этому файлу - откуда оно и попало в колонку `exe`. Добавлена
исполняемая цель: `add_executable(strata-nemotron src/nemotron/cli/exe_main.cpp)`
(`engine/cmake/nemotron_gguf.cmake:39`) и тонкая точка входа
(`engine/src/nemotron/cli/exe_main.cpp`), потому что `src/nemotron/cli/main.cpp` определяет
`strata::nemotron::run`, а не `main`.

- `F:/tmp/build-w25/strata-nemotron.exe` (sha256 `160d6fa48ffc2c18…`, 43,9 MiB), сборка цели отдельно:
  4 шага ninja, `strata.exe` не пересобран.
- Стенд 32k, режим `--serve`, 3 повтора: старт -> первая `[feature]`-строка 3 531 / 3 250 / 3 264 мс,
  медиана 3 264 мс, разброс 8,61 % (первый прогон холодный). Все 8 строк `nemo.*` совпадают со снятыми
  на `strata.exe` (4 047 мс) - семейный баннер не зависит от носителя.
- `w25_g4_ledger.py` на пяти логах (3 `strata-q36.exe` + 2 `strata-nemotron.exe`) ->
  `RECORDS 25 LOGS 5 MISSING 5 EXTRA 0 DIFF 0 DEGRADED 0 COND 0`; MISSING - те же пять `q4.*`, которые
  в этом семейственном срезе не регистрируются.
- Колонка `exe` у восьми nemotron-записей переведена на `strata-nemotron.exe`; `w25_board_audit.py` ->
  `BOARD OK (записей=25, строк MD=25, находок=0)`, `w25_registry_code_check.py` ->
  `REGISTRY-CODE OK (записей=25, файлов_src=3349, проверок=617, FAIL=0, WARN=0)` - новый TU виден обходу.
- Переключение семейства осталось сборочным: `-DSTRATA_BUILD_NEMOTRON=ON/OFF` (по умолчанию OFF,
  `engine/CMakeLists.txt:1069`), при OFF диспатч `engine/src/program/generate.cpp:4451` печатает
  «Build with -DSTRATA_BUILD_NEMOTRON=ON (CUDA)». Цель `strata-nemotron` появляется только в сборке
  с ON, поэтому пресеты без Nemotron её не видят.

## q4_lite-стенд: пять `q4.*` подтверждены, остаток по G4 снят

Прежний вывод «покрытия нет» был ошибкой стенда, а не пака: мера снималась на flash_next-бинаре
(`F:/tmp/build-w25/strata.exe`, геометрия `2560x640`) и без `--pack`, поэтому native-пак не
подключался вовсе. Та же ветка W25, собранная с `-DSTRATA_GEOMETRY=q4_lite`, читает
`D:/Strata/packs/qwen4-abiray-iq4` без отказа guard'а.

- сборка: `cmake -S engine -B F:/tmp/build-q4lite2 -G Ninja -DCMAKE_BUILD_TYPE=Release
  -DCMAKE_CUDA_ARCHITECTURES=86 -DCMAKE_CUDA_COMPILER=F:/CUDA/cuda-13.3/bin/nvcc.exe
  -DSTRATA_ENABLE_CUDA=ON -DSTRATA_GEOMETRY=q4_lite -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_Q4S=ON
  -DSTRATA_Q6K_EXPERTS=ON -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_BUILD_TESTS=OFF`, затем
  `cmake --build F:/tmp/build-q4lite2 --target strata -j 3` - 175 шагов, `BUILD_RC=0`;
  `F:/tmp/build-q4lite2/strata.exe` = 102 997 504 B, снято 25.12 в 13:32
- команда G4-меры: `--serve --pack D:/Strata/packs/qwen4-abiray-iq4 --native
  D:/Strata/models/Abiray/trunk-abiray-iq4.gguf --native-dense-gguf <тот же trunk> --ple-gguf
  D:/Strata/models/Abiray/Qwen4-35B-A3B-Uncensored-i1-IQ4_XS.gguf --expert-profile
  C:/Projects/Strata-3060Ti/tmp/qwen4-profile.bin --expert-cache auto --mmap-experts
  --resident-cpu-experts --spec 2 --prefill 2048 --ple-io direct --max-context 32768 --kv fp16`;
  генерация не вызывалась, процесс снят после баннера
- строки: `q4.l3-prefetch` - `on` при `STRATA_L3_PF=1` («the next layer's top 4 non-resident experts,
  routers mirrored in RAM»); без рычага строки нет, потому что `l3_pf_auto_default`
  (`engine/include/strata/core/low_vram_rules.hpp:139-141`) требует `pool_workers >= 8`, а на стенде
  «3 expert-pool workers + the host thread» - в реестре это `cond` с этим обоснованием;
  `q4.layer-graphs` - `degraded` по построению: захват пропускается при native-паке
  (`engine/src/program/generate.cpp:14328`), поэтому колонка «по умолчанию» переведена с `on` на
  `degraded`, а в рычаги добавлен `--pack`; `q4.cpu-expert-pool` - `on`; `q4.native-expert-pack` - `on`;
  `q4.gpu-stage-split` - `off`
- время старта: старт -> первая `[feature]`-строка 300 218 мс (без рычага) и 300 171 мс (с ним);
  скорость токенов здесь не измерялась - до баннера читаются 17.1 GiB экспертов и PLE-индексация
- сводная мера по семи stderr-логам (2 `strata-q36.exe` + `strata.exe` + `strata-nemotron.exe` +
  `strata-nemotron.exe --batch 2` + 2 q4_lite) -> `RECORDS 25 LOGS 7 MISSING 0 EXTRA 0 DIFF 0
  DEGRADED 0 COND 3 AUX 4` (`glm/2026-12-25_session/w25-g4/ledger-check4.md`); COND - те же три
  записи с `default: cond`, их статус сверен глазами по детали лога
- отметка по тулчейну: `call vcvars64.bat >nul` внутри bat-обёртки не выставляет `INCLUDE`, и `cl`
  падает на `fatal error C1083: cstddef: No such file or directory`; среда подхватывается вызовом
  `vcvarsall.bat x64` без перенаправления вывода - на том же кэше после правки все шаги собрались

## Принятый остаток по этому гейту

- Пять записей `q4.*` подтверждены живым баннером на q4_lite-сборке (раздел выше). Две независимые
  причины отказа, снятые 25.12 на flash_next-бинаре W25 (`strata.exe`, sha256 `0eca3074c8124232…`,
  `glm/2026-12-25_session/w25-g4/Q4-COVERAGE.md`), оказались следствием формы бинаря, а не пака:
  - `D:/Strata/packs/qwen36-iq4xs` содержит только `tokenizer`, поэтому pack читается как канонический
    Q2_0, а его CPU-ядру нужен AVX-512: «this CPU cannot run the expert kernel: missing AVX512F
    AVX512BW AVX512VL AVX512-VNNI AVX512-VBMI» (`expert_layout.cpp:471`, печать из `generate.cpp:6809`);
    независимо - `%PROCESSOR_IDENTIFIER%` = `Intel64 Family 6 Model 60 Stepping 3` (Haswell, AVX2 без AVX-512);
  - единственный native-пак на диске - `D:/Strata/packs/qwen4-abiray-iq4` (перенесён в `packs` 25.12 из
    папки модели; `native_experts.txt` v3, `n_expert 256`, типы `23 23`, блок 256; trunk
    `Abiray/trunk-abiray-iq4.gguf` рядом с исходником, то есть дело не в отсутствующих файлах), и его
    отсекает guard: «native experts: expert geometry
    (2560x640) is not whole blocks for types 23/23» (`native_expert.cpp:440-447`: `640 % 256 = 128`).
    Причина - форма бинаря, а не квант: `2560x640` есть значения компилированной геометрии
    (`engine/include/strata/core/geometry.hpp:24` - `n_embd = 2560`, `:53-58` - `n_expert = 512`,
    `n_ff = 640` - «the defaults keep
    Flash-Next's values»), и в лоадер они приходят уже как константы компиляции: `cpu::H` / `cpu::FF`
    (`engine/include/strata/kernels/cpu/expert.hpp:36-37` - «2560 in Flash-Next»), которые
    `engine/src/kernels/cpu/expert_layout.cpp:636` передаёт в `native_fmt`; размеры пакета guard не читает,
    тогда как сам носитель заявляет `qwen4exp.embedding_length = 2048`,
    `qwen4exp.expert_feed_forward_length = 512`, `qwen4exp.expert_count = 256`, `block_count = 40`
    (снято `glm/scripts/gguf_meta.py` 25.12 с обоих файлов). Для этих размеров та же формула даёт
    `512 % 256 = 0` и `2048 % 256 = 0`, то есть guard проходит - и сборка `q4_lite` это подтвердила
    живым прогоном (раздел выше); рецепт сборки дан в `docs/QWEN4_35B.md:28-31`.
- Обход в границах flash_next-бинаря не найден: `--no-pool` не снимает ни один из двух отказов (проверено
  по обоим пакам, rc=1); подкоманды `generate` у этой цели нет - парсер читает аргументы с `argv[1]`
  (`engine/src/program/generate.cpp:4489`), а `--native/--model` уводят `Qwen35Moe` в
  `strata::qwen35::run` (`:4433-4445`), где `q4.*` не регистрируются. Серверный стенд q36/nemotron эти
  пять строк покрыть не может; сам запуск требует обоих каталогов CUDA в `PATH` (`bin` и `bin/x64`),
  иначе процесс умирает на 0xC0000135 до вывода. Покрытийем оказался бинарь другой формы -
  `q4_lite` (`-DSTRATA_GEOMETRY=q4_lite`), собранный 25.12 с уже лежавшим на диске паком;
  скачивать носитель для этого не нужно было.
- Сборка ветки W13-update, которая pack грузит, ledger-патча не содержит:
  `grep -c "core::feature(" engine/src/program/generate.cpp` = 0 и `feature_ledger.cpp` в том дереве нет.
  Живое подтверждение этих пяти записей снято на q4_lite-ветке W25; статическая мера
  `REGISTRY-CODE OK (записей=25, файлов_src=3349, проверок=630, FAIL=0, WARN=0)` остаётся
  дополнительным контролем, а строки регистрации - `engine/src/program/generate.cpp:14300-14383`.
- `STRATA_NEMO_*`/`--fa`-матрицы рычагов на этом гейте не снимались: мера проверяет состояние
  движения по умолчанию, а не каждую ветку.
