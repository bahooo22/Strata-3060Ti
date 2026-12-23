# UPSTREAM_PR_CHECK W13-UPSTREAM-2026-12-23

- status: pass — гейты пройдены после фиксов 93e6eb194 (with_indexer) и 942ef1dda (auto KV-spill opt-in).
- состав ветки task/W13-UPSTREAM-2026-12-23 (база main 29e3d914e): 6acdff174 (мерж upstream 715c2c3b1, 51/51
  конфликт, 1397 файлов, +381221/-22875; MERGE_MATRIX.md); de2e0bf6d (BLOCKED-артефакты, история); 93e6eb194
  (фикс вызова qsa_state_init — with_indexer перед fmt; +1/-1); 942ef1dda (auto KV-spill opt-in; +3/-2);
  артефакты W13 (этот коммит).
- замеры: build F:/tmp/build-w13-up BUILD_RC=0; fast 32k ThinkingCap 3/3 gen_sha da281414… == якорь (pp 1289.7/1289.4 тёплые);
  needle @200k qwen4 3/3 hit=1.0 (pp 1122.4/1125.5/1130.6, tg 35.3/39.3/37.3); full 160k rc=0 (gen_sha == W10,
  pp 1176.7, tg 41.7); full 200k rc=0 (pp 1144.6, tg 24.9).
- дефолт апстрима 0.2.37 изменён намеренно (31 sm_86 switch vs 19: W8A8 prefill GEMM, K256_CPASYNC, DQ_FAST,
  KQP_CUDA_FAST, ...): на ответ не влияют (T4 hit=1); парити «до/после» bit-exact не применимо, на 160k результат
  совпал с W10 бит-в-бит.
- регресс 200k: (1) fp8-микс падал — наш гибрид (вызов qsa_state_init, fmt -> with_indexer), исправлено;
  (2) auto KV-spill (KV streaming 16384/206000) — апстрим-дефект (upstream-clean fp16 тоже hit=0/0.5), выключен
  дефолтом форка (opt-in STRATA_KV_AUTO_RESIDENT=1 вернёт +35% pp, но с ним hit=0).
- итог: обновление принято; регресс убран; полоса цели: pp 1125-1177 (1000-1200), tg 35-42 (30-60), точный KV (fp8-микс).
