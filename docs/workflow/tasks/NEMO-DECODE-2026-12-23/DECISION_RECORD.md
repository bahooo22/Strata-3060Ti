# DECISION_RECORD

- decision: progress — волна W-NEMO-DECODE (f6eb52c5c..11fe14fe1 + артефакты) в main; закрытие пункта — с
  зафиксированным остатком (tg 30-60 не достигнут).
- reason: nextn (MTP) реализован (draft 4/7), спекуляция отложена по слову хозяина; pinned h_cache, перенос
  слотов при resize, LFU+эпоха — цена промаха 1.05 -> 0.76-1.06 мс, slots hit до 103/138, hc hit 10-22/шаг;
  fast 32k bit-exact; pp без регресса; сборка зелёная.
- evidence: FULL_RUN_REPORT.md, FAST_RUN_REPORT.md, UPSTREAM_PR_CHECK.md, metrics.json, REVIEW_REPORT.md,
  STATE.md (glm/2026-12-23_session/w13-upstream-1223/).
- feedback: tg 30+ на 8 ГБ без спекуляции/сжатия экспертов не выходит — misses 60-75% шага (PCIe 10.9 ГБ/с,
  787 слотов из 2944 пар x 5.35 МиБ); дальнейшие идеи: fp8 KV (+105 слотов), async routing, оптимизация
  mmvq/mamba, или спекуляция при росте accept.
- 24.12 (оптимизации после приёмки): h_cache 6144 (f1d02def7, без свопа) и KV-микс fp8 (f42929d5a,
  STRATA_NEMO_KV_MIX): 1176 -> 588 МиБ, +104 слота (891), 32k/4k бит-в-бит с fp16; 200k шаг медиана
  69.85 мс (mean 76.11) против 79.91; «прочие 1.2 ГиБ» — контекст CUDA/WDDM (не освобождается).
