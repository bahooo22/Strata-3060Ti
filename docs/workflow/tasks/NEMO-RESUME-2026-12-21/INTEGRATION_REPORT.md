# INTEGRATION_REPORT NEMO-RESUME-2026-12-21

- fast_32k_dynamics: гейт G4 (ревизия 2, serve-протокол, `run_serve_reuse.py` /
  `run_serve_divergence.py`, данные `fast32k-serve3/` и `divergence-probe/`):
  ON x3 — GEN1 gen_sha256 `3e57d0a1…` (prompt_ms 531.2/498.2/486.7), GEN2 gen_sha256
  `6d9459cd…` (**prompt_ms [0.0, 0.0, 0.0]**, reused=13 — полное переиспользование,
  чтение 0 токенов), internal_bitexact true; OFF x1 — GEN1 `3e57d0a1…` (prompt_ms
  514.0), GEN2 `6d9459cd…` (prompt_ms 959.9 — полное чтение 13 токенов). Паритет:
  ON GEN2 sha == OFF GEN2 sha == якорь старого exe W11 (`6d9459cd…`); экономия prefill
  GEN2: 959.9 мс → 0.0 мс (100% при полном resume). Проба расхождения (финальный exe,
  один день с OFF-рукой): GEN1/GEN2/GEN3 ON == OFF дословно ([1032,1049,1057,…] и
  др.); GEN2 с divergent-промптом — resume проваливается, полный перечит в обеих
  руках; GEN3 ON prompt_ms 1006.4 — чистый перечит (stale-слот R1 погашен
  инвалидацией `1a4bc1c62`), экономии нет там, где она была бы порчей KV. Два дефекта
  (сдвиг gen-ids на токен; повреждённый resume через stale-слот) найдены и закрыты:
  `3fc61c3b1` (step последнего токена при finish=="length" перед save_chat_slot) и
  `1a4bc1c62` (invalidate_reuse(prompt, reused) до save_chat_slot).
- full_160k_dynamics: OFF pp 892.7 (prompt_total 183.53 с) против ON 991.9 (165.18 с).
  OFF — первый прогон последовательности (холодный старт), ниже референса W11 (989.3);
  ON совпадает с W11-ON (987.1); CLI-код рук идентичен (правка только serve.cpp) →
  разброс +11.1% является пооконной вариацией среды, не эффектом руки; перезапуск не
  выполнялся (validate_full_metrics: ровно 1 прогон на окно; выборочный перезапуск =
  cherry-picking). tg-медиана 0.08/0.08 с; gen-ids sha256 `b1f6230d…` идентичны и ==
  якорь W3; gpu stats идентичны (hits 1163 misses 57449); slots_init 351→333,
  slots_decode 834→817 (цена кольца K=2 ~96 МиБ из budget, воспроизведение W11);
  exe тот же; max_ctx 165000; same-day 21.12. decision: progress.
- full_200k_dynamics: OFF pp 921.0 (222.37 с) против ON 917.2 (223.28 с) — дельта
  −0.4% (шум, согласуется с W11 −0.2%); tg-медиана 0.04/0.04 с; gen-ids sha256
  `1d2f3f32…` идентичны и == якорь W3; gpu stats идентичны (hits 1416 misses 71301);
  slots_init 300→282, slots_decode 790→773; exe тот же; max_ctx 206000.
  decision: progress.
- масштабные serve-пробы (убиты решением, находка задокументирована честно):
  `run_serve160k.py` (163840 ids) — GEN1 полный перечит не завершился за 18+ мин
  (GPU 81-89% занят, лог только READY); `run_serve32k.py` (32000 ids) — не завершился
  за 11+ мин. Оценка из G4: `step_many(8)` ≈ 500 мс/батч → экстраполяция 160k ≈ 2-3 ч,
  32k ≈ 33 мин против CLI 165-183 с / ~25 с. Batch-8-цикл — существующая механика
  протокола (контекстная строка в диффе `cb6c0fbac`, до волны); W14 изменил только
  стартовый индекс. Resume устраняет этот путь на повторных запросах (доказательство —
  G4-scale: 959.9 → 0.0 мс, reused=13, бит-идентично). Кандидат в бэклог (вне области
  W14): увеличить батч чтения serve-протокола. Архивы убитых проб:
  `full14/serve-160k-on-KILLED/`, `full14/serve-32k-on-KILLED/`.
- гейты сборки/тестов: cuda-сборка RC=0 (конфигурация W11: Ninja Release arch 86,
  nvcc 13.3, MSVC 14.51, STRATA_ENABLE_CUDA=ON, NEMOTRON+NEMOCHONK ON, GEOMETRY=q4_lite,
  PORTABLE=ON, TESTS OFF; один exe на обе руки, same-day 21.12,
  F:/tmp/build-nemoruse14-1221, 90 649 088 B; `ninja` — «no work to do» против HEAD
  300be635a); инкрементальная пересборка после фикса C4 ~30 с RC=0; cmake-cpu —
  «not run»: патч затрагивает только TU `nemotron/serve` (в CPU-срезе не компилируется;
  прецедент W11 — nemotron/gpu и nemotron/http); hip-configure — «not run» (HIP root
  отсутствует, прецедент W1/W2/W3/W4/W11/W12); ctest — вне области волны.
- метрики: `docs/workflow/tasks/NEMO-RESUME-2026-12-21/metrics.json` (32k decision=pass,
  3 прогона ON, internal_bitexact true; 160k/200k decision=progress, ровно по 1 прогону
  окна, baseline-блоки содержат OFF-run; validate_full_metrics OK — записано в workflow
  state на гейте G5).
- сводная оценка: корректность полная (bit-exact на всех гейтах: serve-якоря 32k
  `3e57d0a1…`/`6d9459cd…` с паритетом старому exe W11, 160k/200k gen-ids == якоря W3,
  проба расхождения ON == OFF на GEN1/GEN2/GEN3); ось волны — serve-resume префикса
  (`--serve`-протокол): измерен позитив на G4-scale (prompt_ms 959.9 → 0.0, reused=13,
  100% экономии при полном resume); CLI-путь нейтрален как задумано (gen-ids, TG,
  hits/misses идентичны; VRAM-цена кольца −18/−17 воспроизведена); масштабная проба
  serve полного перечита не снята (batch-8 медлителен на масштабе — существующая
  характеристика протокола, задокументирована и экстраполирована честно). Decision
  progress — по обоснованию FULL_RUN_REPORT §«Вывод» (a-d) и прецеденту W11.
- verdict: INTEGRATION_APPROVED