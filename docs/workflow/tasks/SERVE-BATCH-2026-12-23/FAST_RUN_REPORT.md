# FAST_RUN_REPORT SERVE-BATCH-2026-12-23

- window: 32k
- runs: 3
- hardware: RTX 3060 Ti 8 GiB (sm_86), Windows x64
- build_flags: -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DSTRATA_ENABLE_CUDA=ON
  -DSTRATA_GEOMETRY=q4_lite -DSTRATA_BUILD_NEMOTRON=ON; build F:/tmp/build-w15-sb (ветка task/SERVE-BATCH-2026-12-23);
  exe F:/tmp/build-w15-sb/strata.exe
- median: pp 1291.1 tok/s (runs 1292.5 / 1291.1 / 1290.9); tg_step_median 0.02 s
- spread: 1290.9 .. 1292.5 (0.12%)
- sanity_threshold: gen-ids bit-exact vs якорь: gen_sha256 da2814149402d02a0fc4a998ed145998ac929a591a34e993fc291bad90042e02
  (3/3, internal_bitexact=true) == W11/W14 fast32k
- delta_vs_32k_baseline: 0 (бит-в-бит; дефолтный путь не меняется — W15 трогает только serve-перечит)

Дополнительно (serve-проба, run_w15_serve_probe.py, prompt = первые 8000 ids prompt204800.txt, max_new 8):
OFF (W9-exe, bn=8) gen1 339.1 s / prompt_ms 339092.7; ON (bn=1024) gen1 23.41 s / prompt_ms 23409.5 — 14.5x;
gen-ids OFF==ON [1319,1115,1041,1319,1115,1041,1319,1115]; DONE 8 8000 ... length оба.
ON 32000 ids: prompt_ms 97763.5 (97.8 s).
