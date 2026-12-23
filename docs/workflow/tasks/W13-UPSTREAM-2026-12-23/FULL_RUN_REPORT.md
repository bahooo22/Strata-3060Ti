# FULL_RUN_REPORT W13-UPSTREAM-2026-12-23

- 160k: result — full not run: гейт остановлен на 200k (регрессия qwen4, см. ниже); decision — critical_risk.
- 200k: result — attempt на qwen4-abiray (204866 ids, ctx 206000, fp8-микс STRATA_Q4_KV_MIX=fp8 + --vram-reserve-mib 256):
  * base (главная ветка, main 29e3d914e; W15-exe F:/tmp/build-w15-sb/strata.exe): rc=0, hit=1 (partial=1.0),
    pp=1089.3 tok/s, tg=33.1 tok/s (норма W12);
  * merged (ветка W13, 6acdff174; F:/tmp/build-w13-up/strata.exe) + fp8-микс: FAIL — verify: layer 39 never rang
    (an illegal memory access was encountered) на warm-up окна (1-токен окно ок; 2-токен падает); повторяется на
    4096 (ctx 32768) и на 200k; без зависимости от STRATA_LOOKUP_MAX_T=0 / STRATA_KV_AUTO_RESIDENT=0 / STRATA_SM86_PERF=0;
    при частичном плане (fp8@0-0,fp16@1-9) — исключение «verify layer 7: native QSA indexer buffers overlap»;
  * merged без fp8-микса: rc=0 (DONE 32, pp 1090.6, tg 32.9) — как upstream-clean, но hit=0 partial=0.5
    (ответ «Answer: 9478. Wait — ...»: модель не выдала код целиком в 32 токенах);
  * upstream-clean (715c2c3b1, F:/tmp/build-up-clean/strata.exe): rc=0, pp 1094.8, tg 32.8, hit=0 partial=0.5
    (тот же ответ; STRATA_Q4_KV_MIX upstream не знает -> прогон = fp16-путь).
- decision: critical_risk (regress): 1) fp8-микс (W10) на merged-билде падает (verify illegal memory access);
  2) качество needle@200k на новом дефолте апстрима 0.2.37 (hit=0/0.5 против 3/3 на main).
- comparison_rule: только одноимённые окна и профили.
