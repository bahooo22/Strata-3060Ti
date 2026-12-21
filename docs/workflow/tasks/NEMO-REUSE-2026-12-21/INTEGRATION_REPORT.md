# INTEGRATION_REPORT NEMO-REUSE-2026-12-21

- fast_32k_dynamics: base pp-медиана 1282.1 (1280.2 / 1282.1 / 1283.3; prompt_total
  25.00 / 24.96 / 24.94 с) против cand 1279.3 (1279.1 / 1285.5 / 1279.3; prompt_total
  25.02 / 24.89 / 25.01 с) — дельта в шуме (<0.5% по медиане устойчивых прогонов);
  tg-шаг медиана 0.02 с у обеих сторон; все 6 прогонов rc=0, gen_count=64; генерация
  бит-в-бит: `da2814149402d02a0fc4a998ed145998ac929a591a34e993fc291bad90042e02` — совпадает
  с якорем W1 «LCM» и W3 «STAGE-V2» и держится на финальном бинарнике после
  boundary-переработки. Сборка: ОДИН exe `F:/tmp/build-nemoruse-1221/strata.exe` (ветка
  task/NEMO-REUSE-2026-12-21, 90 710 016 B, финальная инкрементальная пересборка ~44 с,
  RC=0); base — env без STRATA_NEMO_REUSE_V2 (дефолтный host-снапшот V1), cand — тот же exe
  с STRATA_NEMO_REUSE_V2=1 (device-кольцо K=2).
- full_160k_dynamics: OFF pp 989.3 (prompt_total 165.61 с) против ON 987.1 (165.99 с) —
  дельта −0.2% (шум); tg-медиана 0.08 / 0.08 с; gen-ids sha256 `b1f6230d…` идентичны и ==
  якорь W3; gpu stats идентичны (hits 1163 misses 57449); slots_init 351→333, slots_decode
  834→817 (цена кольца K=2 ~96 МиБ из budget); exe тот же; max_ctx 165000; same-day 21.12.
  decision: progress.
- full_200k_dynamics: OFF pp 910.8 (224.85 с) против ON 908.6 (225.39 с) — дельта −0.2%
  (шум); tg-медиана 0.04 / 0.04 с; gen-ids sha256 `1d2f3f32…` идентичны и == якорь W3;
  gpu stats идентичны (hits 1416 misses 71301); slots_init 300→282, slots_decode 790→773;
  exe тот же; max_ctx 206000. decision: progress.
- multi-turn HTTP-харнесс (G5-позитив, run_chat_reuse.py, stream=true): seq-режим ON == OFF —
  reused {A2:28, B2:26} (parity с V1), interleave 0/0 в обеих руках (физика общих позиционных
  KV-строк: чередующиеся диалоги thrash-ят слоты в любой snapshot-схеме — ограничение
  задокументировано честно); все тексты генерации идентичны по sha256 между руками и режимами;
  ready_s ~2-2.5 с, total_s ~36-41 с на руку; rc=0 во всех запросах.
- host-RAM: структурно V2 не делает host D2H/H2D снапшота (snap_conv/snap_ssm ≈ 93-97 МиБ на
  границу у V1) — состояние живёт в device-кольце, save/restore D2D; замер WorkingSetSize:
  дельта WS после первого запроса OFF 13580.6 против ON 13532.8 МиБ (~47 МиБ) — нижняя оценка,
  в WS-шуме не разделяется надёжно (PrivateUsage не снимался — остаток, не блокер).
- гейты сборки/тестов: cuda-сборка RC=0 (configure + iq_kernels отдельным прогоном build_iq.bat
  ~522 с + инкрементальная пересборка после переработки ~44 с; один exe на обе руки, same-day
  21.12, Release, CUDA arch 86, Ninja); cmake-cpu — «not run»: патч затрагивает только TU
  `nemotron/gpu` и `nemotron/http` (в CPU-срезе не компилируются); hip-configure — «not run»
  (HIP root отсутствует, прецедент W1/W2/W3/W4); ctest — вне области волны.
- метрики: `docs/workflow/tasks/NEMO-REUSE-2026-12-21/metrics.json` (32k decision=pass, 6
  прогонов; 160k/200k decision=progress, ровно по 1 прогону окна, baseline-блоки содержат
  OFF-run; validate_full_metrics OK).
- сводная оценка: корректность полная (bit-exact на всех гейтах: 32k-якорь, 160k/200k gen-ids
  == якоря W3, harness-тексты идентичны); скорость на CLI-пути нейтральна (ожидавшийся
  TG@200k +0–3% не подтвердился — resume-логика живёт в HTTP-пути, который CLI не активирует);
  позитив волны измерен на своей оси: device-resident кольцо K=2 границ (вместо одного
  host-снапшота), resume на смежных ходах с parity 28/26, host-RAM-граница V2 ≈ 0; interleave-
  ограничение честное. Decision progress — по обоснованию FULL_RUN_REPORT §«Вывод» (a-d) и
  прецеденту W3/W4/W12.
- verdict: INTEGRATION_APPROVED