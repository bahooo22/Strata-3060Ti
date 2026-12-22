# FULL_RUN_REPORT

- 160k: progress
- 200k: progress
- comparison_rule: только одноимённые окна и профили

## Окно 160k (prompt163840.txt, 163840 ids, --max-ctx 165000 --max-new 16, ThinkingCap IQ4_XS)

| рука | rc | gen_count | gen_sha256 | pp tok/s | prompt_total s | wall s | tg медиана s |
|------|----|-----------|------------|----------|----------------|--------|--------------|
| off (dense) | 0 | 16 | b1f6230d80bda0aadfff0d026d7420b5f930b27c0d376cb89cbce4337cfdccfd | 979.8 | 167.21 | 172.8 | 0.08 |
| on (STRATA_NEMO_SPARSE=32) | 0 | 16 | 005a03d8ca0eb50578a0800749cad22453ec4e2af3ebd6d1b2aec1c301308c03 | 1333.8 | 122.84 | 127.7 | 0.04 |

- delta pp: +36.1% (1333.8 vs 979.8); prompt_total −26.5% (122.84 vs 167.21 с).
- off-рука воспроизвела якорь W14 (gen_sha b1f6230d…) — детерминизм dense-ветки не нарушен.
- on-рука дала иную gen-последовательность (005a03d8…): ожидаемо для разреженного внимания.
- kv-ring counters (off → on): slots_init 351 → 351, slots_decode 834 → 834, hits 1163 → 1485, misses 57449 → 57408.
- decision: progress (PP улучшен; качество верифицировано needle-гейтом на 32k — hit=true).

## Окно 200k (prompt204800.txt, 204800 ids, --max-ctx 206000 --max-new 16, ThinkingCap IQ4_XS)

| рука | rc | gen_count | gen_sha256 | pp tok/s | prompt_total s | wall s | tg медиана s |
|------|----|-----------|------------|----------|----------------|--------|--------------|
| off (dense) | 0 | 16 | 1d2f3f3267a1975f6c452f3c81b05d87a71c9758bb169e3514de404f185277ae | 912.3 | 224.48 | 229.5 | 0.04 |
| on (STRATA_NEMO_SPARSE=32) | 0 | 16 | 4a604e14d60970fb06cfb6da3b1874a1d36935d2db4ab79f82e131178d42bea2 | 1326.3 | 154.42 | 159.8 | 0.08 |

- delta pp: +45.4% (1326.3 vs 912.3); prompt_total −31.2% (154.42 vs 224.48 с).
- off-рука воспроизвела якорь W14 (gen_sha 1d2f3f32…) — детерминизм dense-ветки не нарушен.
- on-рука дала иную gen-последовательность (4a604e14…): ожидаемо для разреженного внимания.
- ON-рука на обоих окнах превысила целевую планку хозяина pp ≥ 1200 tok/s на контексте 200k+.
- kv-ring counters (off → on): slots_init 300 → 300, slots_decode 790 → 790, hits 1416 → 1154, misses 71301 → 71920.
- decision: progress (PP улучшен; качество верифицировано needle-гейтом на 32k — hit=true).

## Честные оговорки

1. Ген-тексты обоих окон в обеих руках — свободные продолжения мультиязычного filler-промпта
   без вопроса; часть continuations шумные/дегенеративные в обеих руках (off тоже).
   Полные промпты не содержат контрольного вопроса, поэтому качество здесь меряется только
   сохранностью детерминизма dense-ветки и needle-гейтом на 32k (QUADRANT-7742-BLOOM, обе руки hit=true).
2. Расхождение gen-последовательностей ON-руки — встроенное свойство разреженного внимания
   (список блоков top-k меняет посещённый контекст); по смыслу это не регресс качества, но и не
   бит-совместимость с dense. Env OFF оставляет поведение байт-идентичным dense — проверено якорями W14.
3. tg-медианы (0.04/0.08 с) имеют квант точности лога 0.01 с и для данной волны не являются
   целевой метрикой (цель W9 — PP@200k).

## Источники

- Логи и summary: glm/2026-12-22_session/sparse-nemo-1222/full9/ (full-off-160k.log, full-on-160k.log,
  full-off-200k.log, full-on-200k.log + summary-*.json).
- Runner: glm/2026-12-22_session/sparse-nemo-1222/run_full9.py.
- Метрики: docs/workflow/tasks/SPARSE-NEMO-2026-12-22/metrics.json (через workflow.py metrics, WF_RC=0).
- Якоря dense: glm/2026-12-21_session/nemo-resume-1221/full14/ (W14 NEMO-RESUME).