# FAST_RUN_REPORT W16-UPSTREAM2-2026-12-23

- window: 32k
- runs: 3 (exe после W16-мержа: коммит 50a012641, F:/tmp/build-w13-up/strata.exe 105049600 Б, 24.12 00:25)
- hardware: RTX 3060 Ti 8 GiB (sm_86), 32 GiB RAM, Windows x64
- build_flags: Ninja Release, CUDA 13.3, sm_86, q4_lite, -DSTRATA_Q4S=ON -DSTRATA_BUILD_NEMOCHONK=ON
  -DSTRATA_BUILD_NEMOTRON=ON -DSTRATA_BUILD_TESTS=ON -DSTRATA_KV_FP8=1; сборка: ninja -j3, TEMP/TMP=F:\tmp\temp
  (диск E: полон — 53 МиБ; плюс 1-й проход дал 0xC0000142 на тестовых TU)
- median: pp 1260.3 tok/s (runs 350.6 [первый, холодный], 1260.3, 1242.1); tg_step_median 0.02 s
- spread: 1242.1 .. 1260.3 (тёплые, 1.4%)
- sanity_threshold: gen-ids bit-exact vs якорь: gen_sha256 da2814149402d02a0fc4a998ed145998ac929a591a34e993fc291bad90042e02
  (3/3) == W1/W11/W14/W15 fast32k
- delta_vs_32k_baseline: 0 по gen-ids; pp к W13-якорю (1289.7/1289.4): -2.3% (1260.3/1242.1)
- 4k-тест (ctx 8192, prompt 4000 ids, max-new 12): 2084 1392 2869 1575 2084 1392 1710 11995 104363 2084 1392 1504
  == эталон (build20/W-NEMO-DECODE)
