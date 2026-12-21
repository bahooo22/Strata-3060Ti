# FULL_RUN_REPORT S3-LEFT-2026-12-21

- comparison_rule: только одноимённые окна и профили

## 160k

- result: full not run: default path unchanged — W6-патч (env-гейты
  STRATA_Q36_SCORER_INDEXER / STRATA_INK_SCORER_INDEXER) не трогает default-путь:
  при OFF ядрам inkling2 передаётся stat_keys==nullptr (ни записей, ни оверхеда),
  g_score_hy q36 не регистрируется, ScorerIndexer не attach-ится.
- baseline: W12 Q36-F16LO fast32k-якорь (gen_sha256 435b2f52…) — identity-гейт
  fast-32k 6/6 бит-идентичен якорю и между собой (OFF 3 + ON 3).
- decision: progress
- основание (paid-исключение плана от 2026-12-20, :178; прецеденты W1 LCM и
  W2 S4-CONTOURS): для волн с байт-идентичным дефолтом достаточно fast 32k ≥3 +
  пустое ON-плечо + строка «full not run: default path unchanged». ON-плечо пусто:
  без весов обученного скорера (шаг 4 S4 ещё не обучен) все скоры 0.5 → rank_next
  вырождается в FIFO — поведение идентично OFF (подтверждено attach-строкой в
  stderr ON-прогонов 3/3 и нулём в OFF 3/3).

## 200k

- result: full not run: default path unchanged — тот же аргумент, что и для 160k.
- baseline: тот же identity-гейт (6/6 == якорь W12).
- decision: progress
- примечание: 200k-окно замерялось на main в предыдущих волнах (W3 STAGE-V2:
  915.3/775.9; W4 F16LO: 915.3/775.9; W12 Q36-F16LO: 505.8/479.0 qwen35-руки) —
  патч W6 при env-OFF на эти замеры не влияет (qwen35/inkling2-путь под гейтом).

## Связь с целью скорости хозяина

Перф-мишени (pp 1000–1200, tg 30–60 на 200k+, оба движка) закрывают W8/W9/W10;
W6 — infrastructure-предпосылка (per-key статистика для обученного скорера, шаг
S3), перф-гейт волны нулевой (план :166) и эмпирически подтверждён: pp
800.5–801.5 / tg 22.5–23.2 tok/s, OFF и ON перекрываются (см. FAST_RUN_REPORT).