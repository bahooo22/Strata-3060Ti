# TASK_IDEA SERVE-BATCH-2026-12-23

- goal: волна W15 «SERVE-BATCH» — ускорить полный перечит промпта в `--serve`-протоколе nemotron: цикл
  batch-8 (`engine/src/nemotron/serve/serve.cpp:112` `const size_t bn = std::min<size_t>(8, prompt.size() - i);
  fw.step_many(...)`, контекстная строка `cb6c0fbac`) поднять до cap `step_many` (serve.cpp:46
  `fw.set_batch_cap(1024)`; step_many при n>cap уходит в prefill — band-major). Остаток W14: ~500 мс/батч
  независимо от размера ≤8 → 160k ≈ 2-3 ч, 32k ≈ 33 мин (масштабные serve-пробы убиты по Budget).
- idea_algorithm:
  - as-is: `serve.cpp:112` — bn = min(8, остаток); `decode.cu:223 step_many` — при n≤batch_cap: batched-шаг,
    при n>batch_cap: `prefill(tokens, n, false)` (band-major). `serve.cpp:46 fw.set_batch_cap(1024)` — cap 1024;
    `internal.hpp:90 Impl::kMaxBatch = 32768`, `batch_cap` дефолт kMaxBatch. CLI-путь: `cli/main.cpp` —
    `fw.prefill(...)` (полный промпт), а фолбэк — bn 8192 (строка 108); http: `server.cpp:231-233` — step_many
    на весь остаток.
  - to-be: в serve.cpp заменить 8 на cap: bn = min<size_t>((size_t) batch_cap_step_many, prompt.size() - i), где
    cap = 1024 (тот же, что set_batch_cap(1024) в serve.cpp:46; вынести в локальную константу/переменную).
    Путь resume W14 (try_resume_chat / save_chat_slot) не трогать: цикл начинается с i = reused.
  - проба/гейт: serve-пробы полного перечита (prompt -> GEN1) на 32k/160k: время до GEN1-complete и gen-ids
    OFF (8) vs ON (cap) — идентичны; fast32k ≥3 bit-exact (дефолтный путь не меняется — bn только в serve-перечите).
- idea_diagram: idea-flow.mmd
- constraints:
  - дефолтный (не-serve) путь не меняется; bn только в serve-перечите;
  - путь resume W14 не трогать;
  - gen-ids OFF vs ON идентичны (детерминизм декода сохраняется);
  - ~50-150 строк; гейты: fast32k ≥3 bit-exact, serve-пробы 32k/160k (если не влезают в бюджет — честная
    экстраполяция артефактом, прецедент W14).
- expected_effect: serve-пробы полного перечита: 32k ~33 мин → минуты; 160k ~2-3 ч → минуты (≈CLI 165-183 с);
  агентная работа через serve без убийства по времени.
- base_sha: `66d240b46d1a57017d78f651e91ff1eed192f621`
- branch: `task/SERVE-BATCH-2026-12-23`
