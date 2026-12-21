# FULL_RUN_REPORT F16LO-2026-12-21

Полные окна 160k/200k ON vs OFF same-day сборки обеих рук, 2026-12-21, RTX 3060Ti 8 ГиБ.
Патч W4 F16LO (residual-softmax hi+lo Ozaki, `engine/src/nemotron/gpu/fa.cuh` +
`prefill_layers.cu`) — платный гейт: ON-плечо непустое, paid-исключение «default path
unchanged» не применяется (план :162; live-статус W4, ревизия 7).

## Методика

- runner: `glm/2026-12-21_session/w4-f16lo/run_full.py` (python subprocess, PATH +=
  `F:\CUDA\cuda-13.3\bin\x64`, cwd = каталог скрипта; first-attempt 0xC0000135 — DLL
  рантайма лежат в `bin/x64`, не в `bin`; фикс в скрипте, повтор RC=0).
- модели: ThinkingCap-Nemotron-3.5-Lightning-30B-A3B-abliterated.i1-IQ4_XS.gguf
  (D:\Strata\models\mradermacher\).
- промпты: token-id файлы `glm/2026-12-17_session/nemotron/prompt163840.txt` (163840
  токенов) и `prompt204800.txt` (204800 токенов).
- аргументы: `--cuda --model GGUF --prompt-ids-file PROMPT --max-ctx CTX --max-new 16
  --vram-frac 0.96 --timing`; 160k: CTX=165000 (kv 966.8 MiB); 200k: CTX=206000
  (kv 1207.0 MiB). Профиль задокументирован по образцу bench200k.log (max_ctx 206000,
  kv 1207 MiB) — 206000 влезает в 8 ГиБ, 245760 (kv 1440 MiB) тоже прогонялся исторически,
  но для сопоставимости с W1 200k-бенчем взят 206000.
- OFF-рука: `F:/tmp/build-w4-off-1221/strata.exe` — чистый detached-worktree
  `wt-f16lo-off-1221` от a75795084 (F16LO = 0 вхождений в fa.cuh), сборка
  F:/tmp/build-w4-off-1221 (Release, CUDA arch 86, TESTS=ON, NEMOTRON=ON, Ninja),
  exe Dec 21 08:57, NINJA_RC=0. env без STRATA_NEMO_F16LO — дефолтный k4x32.
- ON-рука: `F:/tmp/build-w4-f16lo-1221/strata.exe` — ветка task/F16LO-2026-12-21,
  exe Dec 21 07:18 > исходников 06:47 (актуальна), STRATA_NEMO_F16LO=1 →
  `prefill_layers.cu:142` (getenv строгое сравнение "1") → `nemofa::k4x32lo`.
  Перекрывает STRATA_NEMOTRON_FA_TILE (комментарий :140-141).
- same-day: обе сборки 21.12, прогоны 08:59–09:15, GPU свободен, vram-frac одинаков.

## Результаты (метрики: metrics.json, окна 160k/200k, decision progress)

| окно  | side     | pp tok/s | prompt_total_s | wall_s | tg_step_median_s | gen_count | gen_sha256 |
|-------|----------|----------|----------------|--------|------------------|-----------|------------|
| 160k  | off      | 973.4    | 168.32         | 173.8  | 0.035            | 16        | c6d8c266…  |
| 160k  | on-f16lo | 849.7    | 192.83         | 198.2  | 0.035            | 16        | c6d8c266…  |
| 200k  | off      | 915.3    | 223.76         | 229.2  | 0.02             | 16        | 5f4c60d7…  |
| 200k  | on-f16lo | 775.9    | 263.96         | 269.0  | 0.02             | 16        | 5f4c60d7…  |

- 160k: pp −12.7% (973.4 → 849.7), wall +14.1%; decode медиана идентична (0.035 с).
- 200k: pp −15.2% (915.3 → 775.9), wall +17.4%; decode медиана идентична (0.02 с).
- полная сверка gen-ids: sha256 последовательности всех 16 id совпадает в каждой руке
  в обоих окнах (160k c6d8c266…, 200k 5f4c60d7…) — генерация бит-в-бит идентична.
- тренд дельты монотонен по длине: fast32k −4.1% → 160k −12.7% → 200k −15.2% — цена
  occupancy 3→2 блока/SM и удвоенного PV-mma на тайл растёт с длиной prefill;
  decode (memory-bound) не затронут — ветка F16LO в decode-пути не активна.

## Валидность

- comparison_rule: одноимённые окна и профили — соблюдается (run_full.py один и тот же
  для обеих рук, отличия только exe и env).
- rc=0 во всех 4 прогонах; логи: `full-{off,on}-{160k,200k}.log` в
  `glm/2026-12-21_session/w4-f16lo/`.
- baseline-блоки в metrics.json содержат OFF-run (exe, gen_sha256, числа) — окно/профиль
  совпадают с ON-рукой (гейт validate_full_metrics: ровно один run каждого окна).

## Вывод

F16LO на полных окнах: численный результат идентичен OFF (gen-ids sha256 совпадают в
обоих окнах), стоимость — падение prefill-скорости 12.7%/15.2% за occupancy 3→2 и
второй аддитивный PV-mma; принятый остаток (occupancy-цена на длинном prefill) зафиксирован
в REVIEW_REPORT C8. decision: progress в обоих окнах.