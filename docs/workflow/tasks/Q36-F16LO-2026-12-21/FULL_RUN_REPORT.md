# FULL_RUN_REPORT Q36-F16LO-2026-12-21

Полные окна 160k/200k ON vs OFF same-day сборки обеих рук, 2026-12-21, RTX 3060Ti 8 ГиБ.
Патч W12 Q36-F16LO (residual-softmax hi+lo Ozaki, `engine/src/qwen35/q36_fa.cuh` +61/-18
и env-хук `engine/src/qwen35/q36_engine.cu` +7/-1) — платный гейт: ON-плечо непустое,
paid-исключение «default path unchanged» не применяется (план, ревизия 7; live-статус W12).

## Методика

- runner: `glm/scripts/run_q36_fast32k_side.py` (python subprocess; launch — detached
  процесс с предзаписанным GEN-запросом в stdin-файл, collect — foreground-поллинг;
  PATH += `F:\CUDA\cuda-13.3\bin\x64`; STRATA_Q36_FA_LOG=1 — верификация FA-ветки по
  `tile=` в stderr; ON-сторона STRATA_Q36_F16LO=1). Протокол serve: READY /
  «GEN 16 deterministic=1 <ids>» / T / DONE; deterministic=1 restores expert placement
  (q36_engine.cu:5486) — бит-воспроизводимость под expert-offload.
- модель: KAT-Coder-V2.5-Dev-35B-A3B-MTP-ABLITERATED.i1-IQ4_XS.gguf
  (19 179 522 752 B, D:\Strata\models\katcoder\) — 17.9 ГиБ на 8 ГиБ VRAM, expert-offload.
- промпты: token-id файлы `glm/2026-12-17_session/nemotron/prompt163840.txt` (163840
  id, диапазон 0–131071 < vocab 248320 KAT) и `prompt204800.txt` (204800 id).
- аргументы: `--serve --model GGUF --max-context CTX --fa all --mtp 0 --kv-type q4_0
  --chunk 128 --batch 1 --prefill 2048 --super-chunk 8 --att-mb 256 --vram-reserve-mib
  512`; 160k: CTX=165000; 200k: CTX=206000 (образец q36_speed3_2026-12-05.py).
- OFF-рука: `F:/tmp/build-w12-off-1221/strata-q36.exe` — чистый detached-worktree
  `wt-q36off-1221` от f50df236b (main после W4 CLEANUP), сборка Release, CUDA arch 86,
  TESTS=ON, NEMOTRON=ON, Ninja; exe Dec 21 10:49, sha256 94e949661361594d…, NINJA_RC=0.
  env без STRATA_Q36_F16LO — дефолтный tile 0 (k4x32).
- ON-рука: `F:/tmp/build-w12-q36lo-1221/strata-q36.exe` — worktree `wt-q36f16lo-1221`
  (дифф q36_fa.cuh + q36_engine.cu), exe Dec 21 10:24, sha256
  385446eadab34aec…; STRATA_Q36_F16LO=1 → `q36_engine.cu:2219-2223` (getenv строгое
  сравнение "1") → `q36fa::k4x32lo` (tile 7); перекрывает STRATA_Q36_FA_TILE (knob
  0..6, комментарий :1763).
- same-day: обе сборки 21.12, прогоны 08:35–09:05, GPU свободен, аргументы идентичны.

## Результаты (метрики: metrics.json, окна 160k/200k, decision progress)

| окно  | side     | pp tok/s | prompt_total_s | wall_s | tg_step_avg_s | gen_count | gen_sha256 | fa_tiles |
|-------|----------|----------|----------------|--------|---------------|-----------|------------|----------|
| 160k  | off      | 556.4    | 294.46         | 369.5  | 0.0671        | 16        | 26a0fa94…  | [0]      |
| 160k  | on-f16lo | 529.1    | 309.68         | 389.4  | 0.0665        | 16        | 26a0fa94…  | [7]      |
| 200k  | off      | 505.8    | 404.93         | 487.5  | 0.0739        | 16        | 5bdc04e8…  | [0]      |
| 200k  | on-f16lo | 479.0    | 427.59         | 506.0  | 0.0743        | 16        | 5bdc04e8…  | [7]      |

- 160k: pp −4.9% (556.4 → 529.1), wall +5.4%; decode идентичен (14.9/15.0 tok/s).
- 200k: pp −5.3% (505.8 → 479.0), wall +3.8%; decode идентичен (13.5/13.5 tok/s).
- полная сверка gen-ids: sha256 последовательности всех 16 id совпадает в каждой руке
  в обоих окнах (160k 26a0fa94af577f3c…, 200k 5bdc04e8c19cd013…) — генерация бит-в-бит
  идентична; FA-ветка верифицирована FA_LOG во всех 4 full-прогонах (tiles=[7]/[0]).
- тренд дельты монотонен по длине: fast32k −0.85% → 160k −4.9% → 200k −5.3% — цена
  второго аддитивного PV-mma и lo-сторов растёт с длиной prefill; в отличие от W4
  nemofa (−4.1% → −12.7% → −15.2%) здесь НЕТ occupancy-штрафа: REG 127=127, STACK 0,
  LOCAL 0 у обеих инстанциаций, shared 36864 → 39424 B — 2 блока/SM для обоих вариантов
  при лимите 102400 (occupancy.txt); decode (memory-bound) не затронут — lo-ветка в
  decode-пути не активна.

## Валидность

- comparison_rule: одноимённые окна и профили — соблюдается (один и тот же runner и
  аргументы для обеих рук, отличия только exe и env).
- rc=0 во всех 4 прогонах; логи: `off/on-run{f160,f200}-{stdin,response,stderr}.log`,
  `*-meta.json`, `*-result.json`, `full-summary.json` в
  `glm/2026-12-21_session/w12-q36f16lo/`.
- baseline-блоки в metrics.json содержат OFF-run (exe, gen_sha256, числа) — окно/профиль
  совпадают с ON-рукой (гейт validate_full_metrics: ровно один run каждого окна).

## Вывод

Q36-F16LO на полных окнах: численный результат идентичен OFF (gen-ids sha256 совпадают
в обоих окнах), стоимость — падение prefill-скорости 4.9%/5.3% за второй аддитивный
PV-mma (occupancy сохранён, в отличие от W4); quality-проверка needle 196k/200k не
выполнялась — принятый остаток (KAT-needle-промптов нет, пересборка ~30 мин по образцу
W4 build_needle_prompts.py — открытый вопрос хозяину); fast-качество закрыто
delta-логитами (top-1/top-5 4/4) и fa-check (worst cos 1.000000) — см. FAST_RUN_REPORT
и REVIEW_REPORT C6/C7. decision: progress в обоих окнах.