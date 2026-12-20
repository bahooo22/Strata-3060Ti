# INTEGRATION_REPORT S4-CONTOURS-2026-12-20

- fast_32k_dynamics: base pp-медиана 1284.6 ток/с (1284.6 / 1283.1 / 1285.3; prompt_total
  24.91 / 24.94 / 24.90 с) против cand 1283.7 (1283.7 / 1280.6 / 1286.8; prompt_total
  24.93 / 24.99 / 24.87 с) — дельта -0.07 %; tg-шаг медиана 0.02 с у обеих сторон; все 6
  прогонов rc=0, gen_count=64; генерация бит-в-бит:
  `da2814149402d02a0fc4a998ed145998ac929a591a34e993fc291bad90042e02` (совпадает с W1-якорем).
  Сборки: base `F:/tmp/build-lcm-1220` (дерево 46da00d5a после ff-only merge W1), cand
  `F:/tmp/build-s4c-1220` (ветка task/S4-CONTOURS-2026-12-20, та же конфигурация Release /
  arch 86 / STRATA_BUILD_TESTS=ON / STRATA_BUILD_NEMOTRON=ON).
- full_160k_dynamics: не запускались — default path не изменён (всё за env-гейтами и
  `attach_scorer`); паритет по fast-32k бит-в-бит; decision progress (см. FULL_RUN_REPORT и
  metrics.json).
- full_200k_dynamics: не запускались — то же основание; 200k-окно замерялось на main (W9,
  AUDIT-08); decision progress.
- гейты сборки/тестов: cuda-сборка BUILD_RC=0 (configure + 8 целей + strata.exe,
  build-s4c-1220); cmake-cpu CONFIGURE_RC=0 (build-s4c-cpu-1220, STRATA_ENABLE_CUDA=OFF);
  ctest-срез 17/17 PASS (block_pool_scorer_test, q4_scorer_indexer_test + регрессии W1);
  py-тесты 56/56 PASS; hip-compile — configure-only (oneAPI/HIP на машине нет, «not run» по
  IMPL_PLAN); standalone q4lite — configure RC=0, BUILD FAIL на ПРЕЖДУЩЕСТВУЮЩЕЙ C2131
  (dflash2.cu / r9700_q4_draft.hpp:945,:1035; идентично на чистом base 46da00d5a —
  q4_base.bat), дифф (c) подтверждён `q4_elastic.cu.obj` (ninja «no work to do», OBJ_RC=0).
- verdict: INTEGRATION_APPROVED