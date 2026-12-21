# INTEGRATION_REPORT S3-LEFT-2026-12-21

- fast_32k_dynamics: 6/6 прогонов (OFF 3 + ON 3, KAT-Coder-V2.5 IQ4_XS, 32000 ids,
  GEN 64 deterministic=1, strata-q36.exe из сборки ветки, exe_sha256 46de3a68…) —
  gen_sha256 `435b2f52…` идентичен якорю W12 и между собой; pp 800.5–801.5 tok/s,
  tg 22.5–23.2 tok/s — OFF и ON перекрываются в пределах межпрогонной дисперсии
  (перф-гейт волны нулевой, план :166, подтверждён); finish=length 6/6; tiles=[0] 6/6.
  ON-плечо: attach-строка «[q36] scorer indexer attached (STRATA_Q36_SCORER_INDEXER=1;
  without weights every score is 0.5 -> FIFO)» в stderr 3/3; OFF — 0/3. Без весов
  скорера rank_next вырождается в FIFO — поведение идентично (прецедент q4lite W2c).
- full_160k_dynamics: full not run: default path unchanged — paid-исключение плана
  (:178, прецеденты W1 LCM / W2 S4-CONTOURS): fast 32k ≥3 + пустое ON-плечо +
  байт-идентичный дефолт по construction (env строгие, при OFF stat_keys==nullptr,
  g_score_hy не регистрируется). decision: progress (см. FULL_RUN_REPORT и metrics).
- full_200k_dynamics: full not run: default path unchanged — тот же аргумент;
  200k-окно замерялось на main в W3/W4/W12, патч при env-OFF на него не влияет.
  decision: progress (см. FULL_RUN_REPORT и metrics).
- verdict: INTEGRATION_APPROVED

Основание вердикта: гейты сборки и тестов зелёные (configure RC=0; ninja RC=0 для
strata_qwen35/strata_inkling_cuda/strata-q36/обоих адаптер-тестов; ctest
q36_block_stats_adapter_test и ink2_block_stats_adapter_test Passed без правок тестов);
дефолтный путь байт-идентичен эмпирически (6/6 identity) и конструктивно (OFF-ветки);
регрессий нет; волна — infrastructure-предпосылка обученного скорера (шаги 8/9 S3),
интеграция в main безопасна при всегда-OFF дефолте (прецедент W11/W14: env-OFF
ветки остаются в main).