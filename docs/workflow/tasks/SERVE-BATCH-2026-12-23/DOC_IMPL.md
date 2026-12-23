# DOC_IMPL SERVE-BATCH-2026-12-23

## Что сделано
`engine/src/nemotron/serve/serve.cpp` (2 места):
- `constexpr int kServePromptBatch = 1024;` рядом с `GpuForward fw;` (перед `fw.set_batch_cap`);
  `fw.set_batch_cap(kServePromptBatch);` (было literал 1024).
- Цикл полного перечита: `const size_t bn = std::min<size_t>((size_t) kServePromptBatch, prompt.size() - i);`
  (было `std::min<size_t>(8, ...)`); `fw.step_many(prompt.data() + i, (int)bn); i += bn;`.

## Почему это работает
`decode.cu:223 step_many`: n==1 -> step; n>batch_cap -> prefill band-major; иначе batched шаг до n.
batch_cap = 1024 (set_batch_cap). Раньше serve резал промпт по 8 → ~500 мс/батч независимо от размера
(4000 батчей на 32k); теперь 32000/1024 = 32 вызова step_many.

## Что не тронуто
- Путь resume W14 (`try_resume_chat` / `save_chat_slot` / `invalidate_reuse`); цикл по-прежнему стартует с
  i = reused.
- Не-serve путь: CLI (`fw.prefill(...)`, фолбэк bn=8192), HTTP (`server.cpp:231-233` — step_many на остаток).

## Замеры
- Сборка F:/tmp/build-w15-sb (STRATA_GEOMETRY=q4_lite, STRATA_BUILD_NEMOTRON=ON, CUDA sm_86): W15_CFG_RC=0,
  W15_STRATA_RC=0.
- serve-проба 8000 ids (run_w15_serve_probe.py, prompt = первые 8000 ids prompt204800.txt, max_new 8):
  OFF (W9-exe, bn=8) gen1 339.1 s / prompt_ms 339092.7; ON (bn=1024) gen1 23.41 s / prompt_ms 23409.5
  — 14.5x; gen-ids OFF==ON [1319,1115,1041,1319,1115,1041,1319,1115]; `DONE 8 8000 ... length` оба.
- ON 32000 ids: prompt_ms 97763.5 (97.8 s), gen 0 stop (первый токен — eos/im_end на этом промпте).
