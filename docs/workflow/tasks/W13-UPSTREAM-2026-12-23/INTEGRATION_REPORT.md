# INTEGRATION_REPORT W13-UPSTREAM-2026-12-23

- fast_32k_dynamics: 3/3 bit-exact — gen_sha da2814149402d02a0fc4a998ed145998ac929a591a34e993fc291bad90042e02
  (== якорь W1/W11/W14/W15); pp 1289.7 / 1289.4 (тёплые; первый прогон холодный 363.0).
- full_160k_dynamics: rc=0, 16 gen, gen_sha 3d6bf9c2… == W10 s1kv-full-160k-on-1; pp 1176.7 (W10 996.0), tg 41.7 (25.1).
- full_200k_dynamics: rc=0, 16 gen, gen_sha 3d6807bd…; pp 1144.6 (W10 687.6), tg 24.9 (20.1).
- needle_200k: 3/3 hit=1.0 (pp 1122.4/1125.5/1130.6, tg 35.3/39.3/37.3).
- verdict: INTEGRATION_APPROVED
