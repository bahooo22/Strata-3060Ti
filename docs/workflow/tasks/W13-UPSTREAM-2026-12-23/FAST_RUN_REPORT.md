# FAST_RUN_REPORT W13-UPSTREAM-2026-12-23

- window: 32k
- runs: 3
- hardware: RTX 3060 Ti 8 GiB (sm_86), Windows x64
- build_flags: -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86 -DSTRATA_ENABLE_CUDA=ON -DSTRATA_GEOMETRY=q4_lite
  -DSTRATA_Q4S=ON -DSTRATA_BUILD_NEMOCHONK=ON -DSTRATA_BUILD_NEMOTRON=ON -DSTRATA_BUILD_TESTS=ON;
  build F:/tmp/build-w13-up (ветка task/W13-UPSTREAM-2026-12-23, merge 6acdff174); exe F:/tmp/build-w13-up/strata.exe
- median: pp 1271.4 tok/s (runs 408.9 [первый прогон холодный, прогрев], 1271.4, 1257.9); tg_step_median 0.02 s
- spread: 1257.9 .. 1271.4 (тёплые; 1.1%)
- sanity_threshold: gen-ids bit-exact vs якорь: gen_sha256 da2814149402d02a0fc4a998ed145998ac929a591a34e993fc291bad90042e02
  (3/3, internal_bitexact=true) == W1/W11/W14/W15 fast32k
- delta_vs_32k_baseline: 0 по gen-ids (бит-в-бит якорь); pp −1.3..−2.6% к якорю W15 (1291.1) — в пределах
  варианса прогонов/нового дефолта апстрима (0.2.37 overhaul: 31 sm_86 switch, lookup-max-t 12, auto KV-spill,
  CpuMoeMissPool)
