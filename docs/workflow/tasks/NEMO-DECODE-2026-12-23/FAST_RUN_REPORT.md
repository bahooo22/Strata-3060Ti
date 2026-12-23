# FAST_RUN_REPORT NEMO-DECODE-2026-12-23

- window: 32k
- runs: 3 (exe после волны W-NEMO-DECODE, HEAD 11fe14fe1; build24 = build23 без откаченной ветки hc-free)
- hardware: RTX 3060 Ti 8 GiB (sm_86), 32 GiB RAM, Windows x64
- build_flags: Ninja Release, CUDA 13.3, sm_86, -DSTRATA_GEOMETRY=q4_lite -DSTRATA_Q4S=ON -DSTRATA_BUILD_NEMOCHONK=ON
  -DSTRATA_BUILD_NEMOTRON=ON -DSTRATA_BUILD_TESTS=ON -DSTRATA_KV_FP8=1; build F:/tmp/build-w13-up;
  exe F:/tmp/build-w13-up/strata.exe; профиль: ThinkingCap nemotron IQ4_XS, max-ctx 32768, prompt 32000
  token-id (w1-lcm/prompt32k.txt), max-new 64, greedy, vram-frac 0.96
- median: pp 1277.1 tok/s (runs 1148.7 [первый, холодный], 1277.1, 1277.4); tg_step_median 0.02 s
- spread: 1277.1 .. 1277.4 (тёплые, 0.02%)
- sanity_threshold: gen-ids bit-exact vs якорь: gen_sha256 da2814149402d02a0fc4a998ed145998ac929a591a34e993fc291bad90042e02
  (3/3) == W1/W11/W14/W15 fast32k; decode slots 968
- delta_vs_32k_baseline: 0 по gen-ids (бит-в-бит якорь); pp к W13-якорю (1289.7/1289.4) -0.9%
  (замер в том же каталоге, без SPARSE)
