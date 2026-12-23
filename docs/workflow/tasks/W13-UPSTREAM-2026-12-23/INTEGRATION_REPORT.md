# INTEGRATION_REPORT W13-UPSTREAM-2026-12-23

- fast_32k_dynamics: 3/3 bit-exact — gen_sha da2814149402d02a0fc4a998ed145998ac929a591a34e993fc291bad90042e02
  (== якорь W1/W11/W14/W15); pp 1271.4 / 1257.9 (тёплые), первый прогон холодный 408.9.
- full_160k_dynamics: not run (гейт остановлен на 200k).
- full_200k_dynamics: critical_risk — merged+fp8-микс падает (verify illegal memory access); merged без
  fp8-микса и upstream-clean работают, но hit=0/0.5 на needle (против 3/3 на main).
- verdict: BLOCKED (не INTEGRATION_APPROVED); в main не влито.
