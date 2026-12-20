# INTEGRATION_REPORT LCM-2026-12-20

- fast_32k_dynamics: base pp-медиана 1284.9 ток/с (1284.9 / 1284.3 / 1287.6; prompt_total 24.91 / 24.92 / 24.85 с) против cand 1284.6 (1283.9 / 1286.7 / 1284.6; prompt_total 24.92 / 24.87 / 24.91 с) — дельта -0.02 %; tg-шаг медиана 0.02 с у обеих сторон; все 6 прогонов rc=0, gen_count=64; генерация бит-в-бит: `da2814149402d02a0fc4a998ed145998ac929a591a34e993fc291bad90042e02`. Сборки: base `F:/tmp/build-nemo-fa-1220`, cand `F:/tmp/build-lcm-1220` (оба от `8a80f1111` + патч).
- full_160k_dynamics: не запускались — default path не изменён (шим + header-примитив без потребителей; LLM-runtime не тронут); паритет по fast-32k бит-в-бит; decision progress (см. FULL_RUN_REPORT и metrics.json).
- full_200k_dynamics: не запускались — то же основание; 200k-окно замерялось на main `8a80f1111` (W9, AUDIT-08); decision progress.
- гейты сборки/тестов: cuda-сборка BUILD_RC=0 ([21/21] с nemotron), cmake-cpu CONFIGURE_RC=0, ctest 5/5 PASS, nc_unit_test RC=0 / 78 PASS; hip-compile — configure-only (oneAPI/HIP на машине нет).
- verdict: INTEGRATION_APPROVED