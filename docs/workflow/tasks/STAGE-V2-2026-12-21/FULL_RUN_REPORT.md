# FULL_RUN_REPORT STAGE-V2-2026-12-21

Полные окна 160k/200k ON vs OFF, 2026-12-21, RTX 3060Ti 8 ГиБ. Патч W3 «STAGE-V2»
(non-blocking arm/commit expert-staging + packed single H2D блока группировки за env
`STRATA_NEMO_STAGE_V2=1`) — платный гейт: ON-плечо непустое, paid-исключение «default path
unchanged» не применяется (план, ревизия 7).

## Методика

- runner: `glm/2026-12-21_session/stage-v2-1221/run_full.py` (python subprocess, PATH +=
  `F:\CUDA\cuda-13.3\bin\x64`; прямой запуск exe из Git Bash падает — только subprocess).
- модели: ThinkingCap-Nemotron-3.5-Lightning-30B-A3B-abliterated.i1-IQ4_XS.gguf
  (D:\Strata\models\mradermacher\).
- промпты: token-id файлы `glm/2026-12-17_session/nemotron/prompt163840.txt` (163840
  токенов) и `prompt204800.txt` (204800 токенов).
- аргументы: `--cuda --model GGUF --prompt-ids-file PROMPT --max-ctx CTX --max-new 16
  --vram-frac 0.96 --timing`; 160k: CTX=165000 (kv 966.8 MiB); 200k: CTX=206000
  (kv 1207.0 MiB) — профили идентичны у обеих рук (строки `gpu:` в логах).
- ОДИН exe на обе руки: `F:/tmp/build-stagev2-1221/strata.exe` (ветка
  `task/STAGE-V2-2026-12-21`, сборка 21.12, BUILD_RC=0); рука ON —
  `STRATA_NEMO_STAGE_V2=1`, OFF — env отсутствует (дефолтный slot_finish-путь).
  Same-day 21.12; различие рук — только env, сборка и промпты одинаковы.

## Результаты (метрики: metrics.json, окна 160k/200k, decision progress)

| окно  | side      | pp tok/s | prompt_total_s | tg_step_median_s | gen_count | gen_sha256 | gpu stats (hits/misses/slots) |
|-------|-----------|----------|----------------|------------------|-----------|------------|-------------------------------|
| 160k  | off       | 977.3    | 167.65         | 0.09             | 16        | b1f6230d…  | 1163/57449/834                |
| 160k  | on-stagev2| 980.9    | 167.02         | 0.08             | 16        | b1f6230d…  | 1163/57449/834                |
| 200k  | off       | 912.6    | 224.41         | 0.04             | 16        | 1d2f3f32…  | 1416/71301/790                |
| 200k  | on-stagev2| 910.8    | 224.87         | 0.04             | 16        | 1d2f3f32…  | 1416/71301/790                |

- 160k: pp +0.4% (977.3 → 980.9), prompt_total 167.65 → 167.02 с — нейтрально в шуме.
- 200k: pp −0.2% (912.6 → 910.8), prompt_total 224.41 → 224.87 с — нейтрально в шуме.
- полная сверка gen-ids: sha256 последовательности всех 16 id совпадает между руками в
  обоих окнах (160k `b1f6230d…`, 200k `1d2f3f32…`) — генерация бит-в-бит идентична.
- gpu stats (hits/misses/slots) идентичны между руками в обоих окнах — траектория
  slot-кэша не изменилась.
- wall_s в логах не регистрировался (run_full.py пишет промпт-итог и gen-строки);
  сопоставление по prompt_total_s и pp.

## Валидность

- comparison_rule: одноимённые окна и профили — соблюдается (один runner, один exe,
  одна сборка; отличие только env).
- rc=0 во всех 4 прогонах; логи: `full-{off,on}-{160k,200k}.log` в
  `glm/2026-12-21_session/stage-v2-1221/`.
- baseline-блоки в metrics.json содержат OFF-run (exe, gen_sha256, числа) — окно/профиль
  совпадают с ON-рукой (гейт validate_full_metrics: ровно один run каждого окна).

## Вывод

STAGE-V2 на полных окнах: численный результат идентичен OFF (gen-ids sha256 совпадают
между руками в обоих окнах), gpu stats идентичны; скорость нейтральна (+0.4% / −0.2% —
в шуме). Ожидаемый планом speedup PP@200k +5–20% НЕ реализовался: host loop 116.6 мс/батч <
GPU span 141.5–145.1 мс/батч — хост-ожидание staging уже перекрывалось GPU-работой;
связывающее ограничение — пропускная способность host-copy (663 МиБ/батч). Гипотеза плана
«хост-блокировка — узкое место» опровергнута замерами (FAST_RUN_REPORT §2, §5).
Decision: progress в обоих окнах — обоснование: (a) bit-exact корректность на всех гейтах;
(b) измеренное снижение host-side задержки staging (slot_host −2.5…−6.4%, copy_wait
−5…−10 мс в устойчивых окнах профиля); (c) три H2D-операции на батч сведены к одному
packed-блоку; (d) по плану W3 — предпосылка W11 «NEMO-REUSE». Прецедент: W4/W12 записали
progress при просадке скорости (решение покрывает ось качества/инфраструктуры).
Принятый остаток: ожидаемый speedup не реализован — зафиксирован здесь и в REVIEW_REPORT C6.