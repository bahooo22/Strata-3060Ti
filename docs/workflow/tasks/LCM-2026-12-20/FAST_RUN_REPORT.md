# FAST_RUN_REPORT

- window: 32k (--max-ctx 32768; prompt = первые 32000 token-id prompt204800.txt, ThinkingCap)
- runs: 3 на плечо (base + cand), всего 6; каждый rc=0, gen_count=64
- hardware: RTX 3060Ti 8 ГиБ VRAM (free at init 2954 MiB of 8191 MiB)
- build_flags: Release, CUDA arch 86, nvcc 13.3, MSVC 14.51; cand = ветка task/LCM-2026-12-20
  (база 8a80f1111 + W1-патч), STRATA_BUILD_TESTS=ON, STRATA_BUILD_NEMOTRON=ON, сборка
  F:/tmp/build-lcm-1220; base = F:/tmp/build-nemo-fa-1220/strata.exe (main 8a80f1111, та же
  конфигурация). Прогон: run_fast32k_side.py (сеансовый каталог glm/2026-12-20_session/w1-lcm/)
- median: base pp 1284.9 tok/s (prompt total 24.91 s), cand pp 1284.6 tok/s (24.91 s);
  tg step median 0.02 s обе стороны
- spread: base pp 1284.3–1287.6 tok/s; cand pp 1283.9–1286.7 tok/s
- sanity_threshold: побитовое совпадение последовательности gen-id (sha256 по 64 id):
  base = cand = da2814149402d02a0fc4a998ed145998ac929a591a34e993fc291bad90042e02
  (внутренняя воспроизводимость 3/3 на каждой стороне тоже bit-exact) — PASS
- delta_vs_32k_baseline: pp -0.02% (шум); gen-последовательности идентичны → default path
  unchanged, W1-патч не влияет на рантайм strata.exe (nemotron/qwen-путь кода не тронут)