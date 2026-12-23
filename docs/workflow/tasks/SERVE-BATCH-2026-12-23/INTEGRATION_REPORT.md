# INTEGRATION_REPORT SERVE-BATCH-2026-12-23

- fast_32k_dynamics: 3/3 bit-exact — gen_sha da2814149402d02a0fc4a998ed145998ac929a591a34e993fc291bad90042e02
  (== якорь W11/W14, internal_bitexact=true); pp 1292.5 / 1291.1 / 1290.9 tok/s (median 1291.1), tg_step_median 0.02.
- full_160k_dynamics: full not run: default path unchanged (W15 — только serve.cpp; CLI-путь не меняется);
  decision progress.
- full_200k_dynamics: full not run: default path unchanged; decision progress.
- verdict: INTEGRATION_APPROVED
