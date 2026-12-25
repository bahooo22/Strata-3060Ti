# FEATURE-REGISTRY - единый реестр фич форка

<!-- СГЕНЕРИРОВАНО glm/scripts/w25_feature_registry.py; источник: вызовы
     strata::core::feature() в движках + таблицы docs/FEATURE-MAP.md. Не править руками. -->

Записей: 25 (qwen35moe: 12, qwen4exp: 5, nemotron: 8). `статус` - что печатает баннер `[feature] <имя>: on|off|degraded` при запуске без флагов и env; `degraded` возможен только когда рычаг задан, но маршрут не вооружён. Прогон-снимок добавляется в колонку `на прогоне` вручную после G4.


## qwen35moe

| ledger | волна | рычаг | по умолчанию | что включается | где зарегистрировано | на прогоне |
| --- | --- | --- | --- | --- | --- | --- |
| `q36.fdec-decode` | Q36 (A14-серия) | --fdec | off | FDEC на тензорных ядрах для KV_Q8/Q4 (распаковка прямо в decode-ядре), scale-first раскладка KV, `STAGING_ONE`, вердикт-строки FA/FDEC, паритет-тесты Q2_K | engine/src/qwen35/q36_engine.cu:2271, engine/src/qwen35/q36_engine.cu:2273, engine/src/qwen35/q36_engine.cu:2276 |  |
| `q36.kv-fp8` | W17 (Q35-PORT) | --kv-type | off | порт fp8-KV (E4M3) из qwen4 и nemotron в q36 | engine/src/qwen35/q36_engine.cu:2279 |  |
| `q36.fa-variant` | W12 | --fa-tile | off | residual-softmax hi+lo в q36 FA (перенос W4-решения nemotron) + выбор плитки FA | engine/src/qwen35/q36_engine.cu:2283 |  |
| `q36.f16lo-residual-softmax` | W12 | --fa-tile; STRATA_Q36_F16LO | off | residual-softmax hi+lo в q36 FA (перенос W4-решения nemotron) + выбор плитки FA | engine/src/qwen35/q36_engine.cu:2287 |  |
| `q36.pinned-expert-host-memory` | Q36 (стейджинг/слоты) | --pinned-layers | on | pinned-хост-память экспертов, окна чтения соседних слотов, супер-чанкование, батч сессий | engine/src/qwen35/q36_engine.cu:2292 |  |
| `q36.read-windows` | Q36 (стейджинг/слоты) | --read-windows | off | pinned-хост-память экспертов, окна чтения соседних слотов, супер-чанкование, батч сессий | engine/src/qwen35/q36_engine.cu:2296 |  |
| `q36.super-chunk` | Q36 (стейджинг/слоты) | --super-chunk | off | pinned-хост-память экспертов, окна чтения соседних слотов, супер-чанкование, батч сессий | engine/src/qwen35/q36_engine.cu:2307 |  |
| `q36.gdn-checkpoints` | R2 | STRATA_Q36_CKPT_N | off | GDN-чекпойнт-ring из upstream q36: снимки SSM-состояния на границах prefill-дельт и на границе промпта, `match_len` по общему префиксу | engine/src/qwen35/q36_engine.cu:2558, engine/src/qwen35/q36_engine.cu:2564 |  |
| `q36.batch-sessions` | Q36 (стейджинг/слоты) | --batch | off | pinned-хост-память экспертов, окна чтения соседних слотов, супер-чанкование, батч сессий | engine/src/qwen35/q36_engine.cu:5743 |  |
| `q36.scorer-indexer` | W6 (S3-LEFT) | STRATA_Q36_SCORER_INDEXER | off | per-key `StatsProvider` для qwen35 и inkling2 под env-гейтом | engine/src/qwen35/q36_engine.cu:5746 |  |
| `q36.request-profile` | Q36 (A14-серия) | STRATA_Q36_PROFILE | off | FDEC на тензорных ядрах для KV_Q8/Q4 (распаковка прямо в decode-ядре), scale-first раскладка KV, `STAGING_ONE`, вердикт-строки FA/FDEC, паритет-тесты Q2_K | engine/src/qwen35/q36_engine.cu:5749 |  |
| `q36.fa-check` | Q36 (A14-серия) | STRATA_Q36_FA_CHECK | off | FDEC на тензорных ядрах для KV_Q8/Q4 (распаковка прямо в decode-ядре), scale-first раскладка KV, `STAGING_ONE`, вердикт-строки FA/FDEC, паритет-тесты Q2_K | engine/src/qwen35/q36_engine.cu:5752 |  |

## qwen4exp

| ledger | волна | рычаг | по умолчанию | что включается | где зарегистрировано | на прогоне |
| --- | --- | --- | --- | --- | --- | --- |
| `q4.l3-prefetch` | NEMO-аналоги в q4 | STRATA_L3_PF_TOP | cond | L3-prefetch не резидентных экспертов, пул экспертов в RAM, native-упаковка экспертов, разнесение staging по GPU | engine/src/program/generate.cpp:14300, engine/src/program/generate.cpp:14306 |  |
| `q4.layer-graphs` | graphs | --no-capture; --pack | degraded | захват CUDA-graph по слоям | engine/src/program/generate.cpp:14371 |  |
| `q4.cpu-expert-pool` | NEMO-аналоги в q4 | --no-pool | on | L3-prefetch не резидентных экспертов, пул экспертов в RAM, native-упаковка экспертов, разнесение staging по GPU | engine/src/program/generate.cpp:14377 |  |
| `q4.native-expert-pack` | NEMO-аналоги в q4 | --gpu-stages; --no-pool; STRATA_L3_PF_TOP; STRATA_NATIVE_EXPERTS | cond | L3-prefetch не резидентных экспертов, пул экспертов в RAM, native-упаковка экспертов, разнесение staging по GPU | engine/src/program/generate.cpp:14380 |  |
| `q4.gpu-stage-split` | NEMO-аналоги в q4 | --gpu-stages; --no-pool; STRATA_L3_PF_TOP; STRATA_NATIVE_EXPERTS | cond | L3-prefetch не резидентных экспертов, пул экспертов в RAM, native-упаковка экспертов, разнесение staging по GPU | engine/src/program/generate.cpp:14383 |  |

## nemotron

| ledger | волна | рычаг | по умолчанию | что включается | где зарегистрировано | на прогоне |
| --- | --- | --- | --- | --- | --- | --- |
| `nemo.staging-v2` | W3 (STAGE-V2) | STRATA_NEMO_STAGE_V2 | off | non-blocking arm/commit стейджинг + packed H2D группировки | engine/src/nemotron/gpu/init.cu:175, engine/src/nemotron/gpu/init.cu:668 |  |
| `nemo.pinned-expert-cache` | NEMO-DECODE | STRATA_NEMOTRON_*; STRATA_NEMO_HCACHE_MB; STRATA_NEMO_KV_MIX | on | nextn (MTP) блок и draft-путь, pinned-RAM кэш экспертов (второй эшелон), KV-микс fp8, LFU-ранг слотов, профиль фаз MoE, `h_cache` по умолчанию 6 ГиБ | engine/src/nemotron/gpu/init.cu:467 |  |
| `nemo.kv-mix` | NEMO-DECODE, W20 (DEFAULT-SPEED) | STRATA_NEMO_KV_MIX | on | nextn (MTP) блок и draft-путь, pinned-RAM кэш экспертов (второй эшелон), KV-микс fp8, LFU-ранг слотов, профиль фаз MoE, `h_cache` по умолчанию 6 ГиБ / лучшие бе | engine/src/nemotron/gpu/init.cu:640 |  |
| `nemo.async-routing` | NEMO-DECODE | STRATA_NEMOTRON_NOSYNC_ROUTING | on | nextn (MTP) блок и draft-путь, pinned-RAM кэш экспертов (второй эшелон), KV-микс fp8, LFU-ранг слотов, профиль фаз MoE, `h_cache` по умолчанию 6 ГиБ | engine/src/nemotron/gpu/init.cu:646 |  |
| `nemo.expert-prefetch` | NEMO-DECODE | STRATA_NEMOTRON_PREFETCH | on | nextn (MTP) блок и draft-путь, pinned-RAM кэш экспертов (второй эшелон), KV-микс fp8, LFU-ранг слотов, профиль фаз MoE, `h_cache` по умолчанию 6 ГиБ | engine/src/nemotron/gpu/init.cu:649 |  |
| `nemo.band-prefill` | NEMO-DECODE | STRATA_NEMOTRON_BAND | off | nextn (MTP) блок и draft-путь, pinned-RAM кэш экспертов (второй эшелон), KV-микс fp8, LFU-ранг слотов, профиль фаз MoE, `h_cache` по умолчанию 6 ГиБ | engine/src/nemotron/gpu/init.cu:654 |  |
| `nemo.sparse-prefill` | W9 (SPARSE-NEMO) | STRATA_NEMO_SPARSE | off | блочно-разреженный FA-префилл (pool → select → sparse FA) + тайл `k1x64` в диспетче | engine/src/nemotron/gpu/init.cu:661 |  |
| `nemo.chat-reuse-v2` | W11 (NEMO-REUSE), W14 (NEMO-RESUME) | STRATA_NEMO_REUSE_V2 | off | device-кольцо conv/ssm-снапшотов чата вместо host-снимков / V2-ветка resume в `--serve`-протоколе, инвалидация слотов при перезаписи KV, step последнего токена  | engine/src/nemotron/gpu/init.cu:749 |  |

## Сверка кода и карты

- в коде, но не названы в карте: нет
- названы в карте, но нет вызова: нет
