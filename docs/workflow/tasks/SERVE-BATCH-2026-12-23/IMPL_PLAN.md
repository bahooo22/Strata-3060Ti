# IMPL_PLAN SERVE-BATCH-2026-12-23

## 1. Область
W15 SERVE-BATCH: убрать batch-8-цикл полного перечита в nemotron `--serve` (serve.cpp:112); поднять bn до
cap step_many (1024 — тот же, что set_batch_cap(1024), serve.cpp:46). Дефолтный (не-serve) путь не меняется.

## 2. As-is (аудит)
- `engine/src/nemotron/serve/serve.cpp:46` — `fw.set_batch_cap(1024)`; `:112` — `const size_t bn =
  std::min<size_t>(8, prompt.size() - i); fw.step_many(...)` (цикл после try_resume_chat, i = reused).
- `engine/src/nemotron/gpu/decode.cu:223` `step_many`: n==1 -> step; n>batch_cap -> `prefill(tokens, n, false)`
  (band-major); иначе batched-шаг (n<=cap).
- `engine/src/nemotron/gpu/internal.hpp:90` `Impl::kMaxBatch = 32768`, `batch_cap` дефолт kMaxBatch;
  `init.cu:224` `impl_->batch_cap = min(kMaxBatch, max(1, batch_cap_))`.
- CLI: `cli/main.cpp:105` — `fw.prefill(...)` (полный промпт), фолбэк-цикл bn=8192 (`:108`).
- HTTP: `http/server.cpp:231-233` — step_many на остаток целиком.

## 3. To-be (дифф)
- `serve.cpp`: `constexpr int kServePromptBatch = 1024;` (рядом с `GpuForward fw;`); `fw.set_batch_cap(kServePromptBatch);`;
  `bn = std::min<size_t>((size_t) kServePromptBatch, prompt.size() - i);`. Путь resume W14 (try_resume_chat /
  save_chat_slot) не трогать — цикл по-прежнему стартует с i = reused.

## 4. Гейты
- fast32k ≥3 bit-exact (дефолтный путь — не-serve — не меняется; bn только в serve-перечите).
- serve-пробы полного перечита 32k/160k: время до GEN1-complete и gen-ids OFF (8) vs ON (1024) — gen-ids
  идентичны; время ON существенно меньше. Если пробы не укладываются в бюджет — экстраполяция артефактом (W14).

## 5. Ожидание
- 32k ≈ 33 мин -> минуты; 160k ≈ 2-3 ч -> минуты (≈CLI 165-183 с). Агентная работа через serve без убийства по Budget.
