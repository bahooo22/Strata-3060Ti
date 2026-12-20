# FAST_RUN_REPORT — W2 S4-CONTOURS

- window: 32k (--max-ctx 32768; prompt = первые 32000 token-id prompt32k.txt, ThinkingCap)
- runs: 3 на плечо (base + cand), всего 6; каждый rc=0, gen_count=64
- hardware: RTX 3060Ti 8 ГиБ VRAM
- build_flags: Release, CUDA arch 86, nvcc 13.3, MSVC 14.51; cand = ветка
  task/S4-CONTOURS-2026-12-20 (база 46da00d5a + W2-патч), STRATA_BUILD_TESTS=ON,
  STRATA_BUILD_NEMOTRON=ON, сборка F:/tmp/build-s4c-1220; base =
  F:/tmp/build-lcm-1220/strata.exe (дерево 46da00d5a после ff-only merge W1,
  та же конфигурация). Прогон: run_fast32k_side.py (сеансовый каталог
  glm/2026-12-20_session/w1-lcm/), логи и summary — glm/2026-12-20_session/w2-s4-contours/
- median: base pp 1284.6 tok/s (prompt total 24.91 s), cand pp 1283.7 tok/s
  (24.93 s); tg step median 0.02 s обе стороны
- spread: base pp 1283.1–1285.3 tok/s; cand pp 1280.6–1286.8 tok/s
- sanity_threshold: побитовое совпадение последовательности gen-id (sha256 по 64 id):
  base = cand = da2814149402d02a0fc4a998ed145998ac929a591a34e993fc291bad90042e02
  (внутренняя воспроизводимость 3/3 на каждой стороне тоже bit-exact; sha совпадает
  с W1-гейтом — детерминированный якорь) — PASS
- delta_vs_32k_baseline: pp -0.07% (шум); gen-последовательности идентичны →
  default path unchanged: W2-патч не влияет на рантайм strata.exe при пустых
  env (BlockStatsLog — no-op без STRATA_BLOCK_STATS; скоринг BlockPool —
  только при attach_scorer; q4_elastic.cu не входит в основную сборку;
  server.py — вне exe)
- позитивный ON-прогон q4lite (STRATA_Q4_SCORER_INDEXER=1 + весовой файл):
  не выполнялся — standalone-сборка strata-q4-lite.exe сломана на main
  (C2131 r9700_q4_draft.hpp:945/:1035, проверено идентично на чистом base
  46da00d5a). Дифф (c) подтверждён компиляцией q4_elastic.cu.obj и
  юнит-тестом q4_scorer_indexer_test. Принятый остаток, находка для хозяина.