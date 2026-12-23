# UPSTREAM_PR_CHECK W13-UPSTREAM-2026-12-23

- status: FAIL (BLOCKED) — в main НЕ влито (ff-merge не выполнен), push не делался.
- что готово: merge-коммит 6acdff174 (29e3d914e + 715c2c3b1), 51/51 конфликт разрешён (MERGE_MATRIX.md);
  сборка F:/tmp/build-w13-up BUILD_RC=0 (3 прохода: 15 -> 3 -> 0 FAILED); fast 32k ThinkingCap 3/3 bit-exact
  (da281414… == якорь); qwen4 4096/32000 без fp8 — работает (дефолт изменён апстримом 0.2.37 overhaul:
  31 sm_86 switch vs 19, auto KV-spill, CpuMoeMissPool, lookup-max-t 12); upstream-clean 200k работает.
- причина BLOCKED (гейт full 200k, qwen4-abiray, fp8-микс + reserve 256):
  1) REGRESS: merged-билд с STRATA_Q4_KV_MIX=fp8 падает: «verify: layer 39 never rang (an illegal memory access
     was encountered)» (4096 и 200k; с/без lookup, auto-KV, SM86_PERF); частичный план fp8@0-0,fp16@1-9 ->
     «verify layer 7: native QSA indexer buffers overlap» (глубинная проверка native_qsa_indexer.cu:853).
     На main (W15-exe) тот же прогон: rc=0, hit=1, pp=1089.3, tg=33.1. upstream-clean: rc=0 (fp16-путь).
     Вывод: наша W10-фича (послойный fp8-план) несовместима с новым upstream-кодом 0.2.37..0.2.40.
  2) Качество: needle@200k на новом дефолте апстрима: hit=0 partial=0.5 (и на upstream-clean, и на merged без
     fp8-микса) против 3/3 hit на main (W12).
- решение: пометить волну как заблокированную (critical_risk), оставить ветку task/W13-UPSTREAM-2026-12-23
  (6acdff174) без слияния в main; хозяину — решить: (а) чинить стык fp8-плана с upstream 0.2.40, (б) гейтить
  новые дефолты апстрима, (в) отложить мерж до фикса апстрима.
