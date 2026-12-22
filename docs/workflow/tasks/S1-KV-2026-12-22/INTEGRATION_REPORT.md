# INTEGRATION_REPORT

- fast_32k_dynamics: tg ON-fp8 26.9/27.3/28.3 tok/s vs OFF-fp16 25.5/25.0/25.5 (+5–11%); pp ON 887.8–951.1 vs OFF 951.7–971.2 tok/s (−4–8%, file tier при uncovered lend 44–85%); качество: batch OFF бит-в-бит с baseline-exe f249f581c (логиты a477bc56…, batch-8 b3a8f2ce…), ON-логиты argmax 19=19, top10 overlap 10/10 (abs_diff_mean 0.195, max 1.261), needle hit_full 3/3, decode64 gen бит-в-бит (7844122c…); decision: pass
- full_160k_dynamics: tg ON 25.1 vs OFF 22.1 tok/s (+13.6%); pp ON 996.0 vs OFF 166.8 tok/s (×5.97 — fp8 KV освобождает VRAM: expert cache 342→1144 slots, chunk 256→4096 fused); gen-ids идентичны OFF (3d6bf9c2…); decision: progress
- full_200k_dynamics: tg ON 20.1 vs OFF 6.4 tok/s (+214% — OFF-рука в VRAM-overflow: expert cache 0 slots, output head в pinned host memory, logits по PCIe на токен); pp ON 687.6 vs OFF 192.0 tok/s (×3.58); gen-ids идентичны OFF (d430de5c…); decision: progress
- verdict: INTEGRATION_APPROVED

## Основания

- Ставка хозяина волны (TG@200k fp8 KV +5–25%) перевыполнена на 200k и выполнена на 160k (+13.6%);
  регресса по качеству нет: gen-ids ON==OFF в обоих полных окнах, 32k-гейты (паритет логитов, needle,
  batch бит-в-бит с baseline) пройдены на G4 (REVIEW_REPORT CODE_APPROVED, C1–C10 true).
- Код волны (62c01cc22 + fp8-фикс 2b33f470a) на ветке task/S1-KV-2026-12-22, HEAD ea4437f19, push на
  origin выполнен; мерж в main — по явному слову хозяина (правило 22.12).
- Остаточный риск зафиксирован честно: абсолютный tg ON@200k 20.1 tok/s ниже целевой полосы хозяина
  30–60; закрытие разрыва — последующие волны (W15 SERVE-BATCH, GRID-RERUN), не интеграция этой волны.
- Операционная пометка окружения: два RAM-провала старта на G4-стенде (environment-note в FAST_RUN_REPORT),
  полные окна прошли с первого запуска при AvailPhys ≥ 21 GiB; бюджет 12 GiB выбран детерминированно
  (auto-complement детерминированно падает RAM-гейт на ctx 165000/206000 — sizing до KV allocation).