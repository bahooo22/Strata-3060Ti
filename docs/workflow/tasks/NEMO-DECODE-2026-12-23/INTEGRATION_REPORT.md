# INTEGRATION_REPORT NEMO-DECODE-2026-12-23

- fast_32k_dynamics: 3/3 bit-exact — gen_sha da2814149402d02a0fc4a998ed145998ac929a591a34e993fc291bad90042e02
  (== якорь W1/W11/W14/W15); pp 1148.7 [холодный] / 1277.1 / 1277.4; tg_step_median 0.02 с.
- full_160k_dynamics: rc=0, 16 gen, gen_sha d80398c8…, pp 1426.3, slots 825, шаги 0.12 → 0.03 с.
- full_200k_dynamics: rc=0, 20 gen, gen_sha ecbba183…, pp 1416.9, slots 787, шаг медиана 79.91 мс
  (52.0-138.7); до волны: 85-90 мс (tg 11-13.5); miss 1.05 → 0.76-1.06 мс/промах; h_cache hit 10-22/шаг.
- verdict: INTEGRATION_APPROVED
