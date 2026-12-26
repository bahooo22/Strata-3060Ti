# Отчётные факты W18/W25 (для merge-plan)

- W18: 32k fdec +7.4..12.3 % tg; 160k fp8 fdec +22.1 % tg (16.0 vs 13.1) при неизменном prefill; 200k на
  q4_0 (fp8 не влезал на 8 GiB — диагностическая пара) fdec +48.7 % tg (17.7 vs 11.9); генерация бит-в-бит
  680bed1b736f3ebb4d80b13f9ec2b48817be0b4479a4a3319511e113b310ef14.
- W25: 160k pp -0.24 %, tg -1.9 %; 200k pp +0.65 %, tg +0.82 %; генерация идентична во всех 6 прогонах;
  32k pass; решение progress по прецеденту DIT-STREAM.
- Сборка F:/tmp/build-main-1225 на sm_86: BUILD_RC=0; feature_ledger_test PASS; fdec_decode_golden 0 failed.
- Подробности: docs/workflow/tasks/W18-Q35ALLPORTS-2026-12-25/FULL_RUN_REPORT.md,
  docs/workflow/tasks/W25-FEATUREMAP-2026-12-25/FULL_RUN_REPORT.md.
