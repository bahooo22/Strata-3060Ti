# FULL_RUN_REPORT SERVE-BATCH-2026-12-23

- 160k: result — full not run: default path unchanged (paid-исключение); baseline — W11/W14 fast32k-якорь
  gen_sha da281414…; decision — progress. Обоснование: W15 меняет только `engine/src/nemotron/serve/serve.cpp`
  (bn 8 -> kServePromptBatch=1024 в --serve-полном перечите); дефолтный CLI-путь не затронут, fast32k 3/3
  bit-exact (gen_sha da281414… == якорь W11/W14).
- 200k: result — full not run: default path unchanged (тот же аргумент); baseline — da281414… / W11/W14;
  decision — progress.
- comparison_rule: только одноимённые окна и профили.

## serve-проба (дополнительно; не full-окно)
8000 ids из prompt204800.txt, --serve: OFF (W9-exe, bn=8) gen1 339.1 s / prompt_ms 339092.7; ON
(kServePromptBatch=1024) gen1 23.41 s / prompt_ms 23409.5 — 14.5x; gen-ids OFF==ON
[1319,1115,1041,1319,1115,1041,1319,1115]; DONE 8 8000 ... length оба. ON 32000 ids: prompt_ms 97763.5 (97.8 s).
