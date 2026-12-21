# INTEGRATION_REPORT F16LO-2026-12-21

- fast_32k_dynamics: base pp-медиана 1261.1 (1146.5 / 1274.0 / 1261.1; prompt_total 27.91 / 25.12 / 25.37 с)
  против cand 1209.9 (1209.9 / 1199.3 / 1211.6; prompt_total 26.45 / 26.68 / 26.41 с) — дельта −4.1%;
  tg-шаг медиана 0.02 с у обеих сторон; все 6 прогонов rc=0, gen_count=64; генерация бит-в-бит:
  `da2814149402d02a0fc4a998ed145998ac929a591a34e993fc291bad90042e02`. Сборки: base — та же
  `F:/tmp/build-w4-f16lo-1221` (env без STRATA_NEMO_F16LO, дефолтный k4x32), cand — та же сборка
  с STRATA_NEMO_F16LO=1 (k4x32lo).
- full_160k_dynamics: OFF pp 973.4 (prompt_total 168.32 с, wall 173.8 с) против ON 849.7
  (192.83 с, 198.2 с) — дельта −12.7%; tg-медиана 0.035 с у обеих сторон; gen-ids sha256
  `c6d8c266…` идентичны; exe: OFF `F:/tmp/build-w4-off-1221` (a75795084, Dec 21 08:57),
  ON `F:/tmp/build-w4-f16lo-1221` (ветка, STRATA_NEMO_F16LO=1); same-day 21.12. decision: progress.
- full_200k_dynamics: OFF pp 915.3 (223.76 с, 229.2 с) против ON 775.9 (263.96 с, 269.0 с) —
  дельта −15.2%; tg-медиана 0.02 с у обеих сторон; gen-ids sha256 `5f4c60d7…` идентичны;
  exe те же; max_ctx 206000 (kv 1207 MiB). decision: progress.
- гейты сборки/тестов: cuda-сборка BUILD_RC=0 (обе руки, same-day 21.12); cmake-cpu
  CONFIGURE_RC=0 (F:/tmp/build-w4-cpu-1221, STRATA_ENABLE_CUDA=OFF); hip-configure —
  configure-only, RC=1 «Failed to find HIP root directory» (oneAPI/HIP на машине нет,
  «not run» по прецеденту W1/W2); standalone q4lite (-DSTRATA_GEOMETRY=q4_lite) —
  CONFIGURE_RC=0 + BUILD_RC=0 (F:/tmp/build-w4-q4lite-1221, strata.exe 88 МБ; C2131
  починен на main a75795084 — подтверждено, в отличие от W2-прецедента); позитивный прогон
  qwen4-abiray (run_qwen4_positive.py, serve 32k, 3 запроса): «17*23» → 391, «столица
  Австралии» → Канберра, «функция square(x)» → код — POSITIVE_RUN_RC=0 (патч W4 в q4lite-ветку
  не входит: fa.cuh/prefill_layers.cu — nemotron-путь; прогон подтверждает живость standalone-сборки).
- needle 6/6: обе руки × start/mid/end, код «lantern xenon copper 8317» воспроизведён точно,
  ответы идентичны (FAST_RUN_REPORT).
- метрики: `docs/workflow/tasks/F16LO-2026-12-21/metrics.json` (32k decision=pass;
  160k/200k decision=progress; baseline-блоки содержат OFF-run).
- verdict: INTEGRATION_APPROVED