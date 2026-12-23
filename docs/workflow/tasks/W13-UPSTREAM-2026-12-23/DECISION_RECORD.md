# DECISION_RECORD

- decision: hold — ветка task/W13-UPSTREAM-2026-12-23 (6acdff174) НЕ вливается в main; UPSTREAM_PR_CHECK = FAIL.
- reason: гейт 200k qwen4: (1) fp8-микс (W10, STRATA_Q4_KV_MIX=fp8) на merged-билде падает (verify illegal
  memory access / native QSA indexer buffers overlap), на main работает (hit=1, pp 1089.3, tg 33.1);
  (2) качество needle@200k на новом дефолте апстрима упало (hit=0/0.5 против 3/3).
- evidence: FULL_RUN_REPORT.md, FAST_RUN_REPORT.md (32k bit-exact), логи parity/*.log, needle*.log,
  STATE.md (glm/2026-12-23_session/w13-upstream-1223/), сборка build1..3 (BUILD_RC=0), upstream-clean билд
  (F:/tmp/build-up-clean).
- feedback: нужно решение хозяина (чинить стык fp8-плана; гейтить дефолты апстрима; ждать фикс апстрима).
