# FAST_RUN_REPORT

G4-мера W25 — не скорость токенов, а согласие реестра с живым баннером: правка задачи добавляет
строки ledger и документы, горячий путь она не трогает. Скоростные прогоны не запускались по запрету
хозяйки («пока заполняется сетка w23 — прогоны запускать нельзя»).

- window: 32k
- runs: 5 (3 повтора `strata-q36.exe` + 2 повтора `strata.exe`), режим `--serve`, генерация не вызывалась
- hardware: RTX 3060 Ti 8 GiB, CUDA 13.3; сборки `F:/tmp/build-w25/strata-q36.exe`
  (sha256 `a50afe162f3b0660…`, 51.8 MiB) и `F:/tmp/build-w25/strata.exe` (sha256 `0eca3074c8124232…`,
  92.2 MiB), снято 25.12 в 11:32–11:37
- build_flags: `cmake --build F:/tmp/build-w25 --target strata-q36 -j 3` и тот же `--target strata`,
  vcvars64 + `PATH=F:\CUDA\cuda-13.3\bin`, `TMP/TEMP=F:\tmp\nvcc-tmp`
- median: старт -> первая `[feature]`-строка: qwen35moe 74 672 мс (74 609 / 76 187 / 74 672),
  nemotron 4 047 мс (4 015 / 4 047)
- spread: qwen35moe 2,12 %, nemotron 0,80 %
- sanity_threshold: три условия — (1) число баннер-строк равно числу записей реестра в движке
  (q36 = 12, nemotron = 8); (2) `w25_g4_ledger.py` даёт `DIFF 0 EXTRA 0 DEGRADED 0 COND 0`;
  (3) в nemotron-баннере присутствует `nemo.staging-v2` — до правки `engine/src/nemotron/gpu/init.cu`
  этой строки не было (MISSING)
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

## Принятый остаток по этому гейту

- Пять записей `q4.*` живым баннером не подтверждены: сборка W25 (`strata.exe`, sha256
  `0eca3074c8124232…`) отказывается грузить pack Abiray — «native experts: expert geometry
  (2560x640) is not whole blocks for types 23/23 (block sizes 256/256; check that the engine
  binary matches this model family)» (`engine/src/kernels/cpu/native_expert.cpp:445`), а сборка
  ветки W13-update, которая pack грузит, ledger-патча не содержит: `grep -c "core::feature(" engine/src/program/generate.cpp`
  = 0 и `feature_ledger.cpp` в том дереве нет. Подтверждение этих пяти записей остаётся за
  статической мерой `REGISTRY-CODE OK (записей=25, файлов_src=3348, проверок=617, FAIL=0, WARN=0)`
  и за строками регистрации `engine/src/program/generate.cpp:14300-14383`.
- `STRATA_NEMO_*`/`--fa`-матрицы рычагов на этом гейте не снимались: мера проверяет состояние
  движения по умолчанию, а не каждую ветку.
