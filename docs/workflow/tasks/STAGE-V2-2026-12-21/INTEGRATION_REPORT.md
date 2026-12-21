# INTEGRATION_REPORT STAGE-V2-2026-12-21

- fast_32k_dynamics: base pp-медиана 1283.2 (351.0 cold / 1284.8 / 1281.5; prompt_total
  91.16 / 24.91 / 24.97 с) против cand 1283.7 (1280.6 / 1283.7 / 1286.6; prompt_total
  24.99 / 24.93 / 24.87 с) — дельта в шуме (<0.1% по медиане устойчивых прогонов);
  tg-шаг медиана 0.02 с у обеих сторон; все 6 прогонов rc=0, gen_count=64; генерация
  бит-в-бит: `da2814149402d02a0fc4a998ed145998ac929a591a34e993fc291bad90042e02` — совпадает
  с якорем W1 «LCM» (кросс-волновая паритетность nemotron-кода с 20.12). Сборка: ОДИН exe
  `F:/tmp/build-stagev2-1221/strata.exe` (ветка task/STAGE-V2-2026-12-21, 21.12, BUILD_RC=0);
  base — env без STRATA_NEMO_STAGE_V2 (дефолтный slot_finish-путь), cand — тот же exe с
  STRATA_NEMO_STAGE_V2=1 (arm/commit + packed H2D).
- full_160k_dynamics: OFF pp 977.3 (prompt_total 167.65 с) против ON 980.9 (167.02 с) —
  дельта +0.4%; tg-медиана 0.09 / 0.08 с; gen-ids sha256 `b1f6230d…` идентичны; gpu stats
  идентичны (hits 1163 misses 57449 slots 834); exe тот же; max_ctx 165000 (kv 966.8 MiB);
  same-day 21.12. decision: progress.
- full_200k_dynamics: OFF pp 912.6 (224.41 с) против ON 910.8 (224.87 с) — дельта −0.2%;
  tg-медиана 0.04 / 0.04 с; gen-ids sha256 `1d2f3f32…` идентичны; gpu stats идентичны
  (hits 1416 misses 71301 slots 790); exe тот же; max_ctx 206000 (kv 1207.0 MiB).
  decision: progress.
- профиль staging (STRATA_NEMOTRON_PROF_MOE=1, 32k, 4 окна × 23 батча): slot_host
  110.0/74.8/72.9/72.8 (OFF) против 107.2/70.0/69.6/69.7 (ON) мс/батч — −2.5%/−6.4%/−4.5%/−4.3%;
  copy_wait в устойчивых окнах 56.4→46.2, 51.3→45.5, 49.2→47.1; stage_wait растёт у ON
  (ожидание job_cur при arm переместилось из copy в stage_wait, net в slot_host отрицательный);
  h2d 0.64–0.65 GB/батч обеих рук; gpu span идентичен (144.7/142.4 против 145.1/142.5 мс).
- гейты сборки/тестов: cuda-сборка BUILD_RC=0 (один exe на обе руки, same-day 21.12,
  F:/tmp/build-stagev2-1221, Release, CUDA arch 86, Ninja); cmake-cpu — «not run»: патч
  затрагивает только TU `nemotron/gpu` (.cu + их заголовки env.hpp/internal.hpp), которые
  в CPU-срезе не компилируются (единственный файл вне gpu/, включающий «internal.hpp», —
  `src/quant/act_ref.cpp`, но это его собственный локальный `src/quant/internal.hpp`,
  не патченный файл); hip-configure — «not run» (HIP root на машине отсутствует,
  прецедент W1/W2/W4); ctest — вне области волны (патч не затрагивает CPU-цели,
  STRATA_BUILD_TESTS=OFF в сборке волны).
- needle 6/6: обе руки × start/mid/end (harness W4 build_needle_prompts), код
  «lantern xenon copper 8317» воспроизведён точно, gen ids идентичны W4-off-бейзлайну
  и между руками (FAST_RUN_REPORT §3).
- метрики: `docs/workflow/tasks/STAGE-V2-2026-12-21/metrics.json` (32k decision=pass;
  160k/200k decision=progress; baseline-блоки содержат OFF-run).
- сводная оценка: корректность полная (bit-exact на всех гейтах), скорость нейтральна
  (ожидаемый +5–20% не реализовался — гипотеза «хост-блокировка узкое место» опровергнута:
  host loop 116.6 мс/батч < GPU span 141.5–145.1 мс/батч), инфраструктурный эффект
  измерим (host-side staging −3…−7 мс/батч, H2D 3→1 на батч); decision progress — по
  обоснованию FULL_RUN_REPORT §«Вывод» (a-d) и прецеденту W4/W12.
- verdict: INTEGRATION_APPROVED