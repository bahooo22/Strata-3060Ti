# FULL_RUN_REPORT W16-UPSTREAM2-2026-12-23

- 160k: result — rc=0, 16 gen, gen_sha 3d6bf9c2… == W13-якорь бит-в-бит, pp 1093.8 tok/s (149.78 с),
  tg 39.0 tok/s (15 шагов, 384.5 мс), finish length; baseline — W13 (23.12): pp 1176.7, tg 41.7, тот же
  gen_sha; decision: progress (gen бит-в-бит; −7% pp — намеренный апстримный дефолт sm_86: W8A8 off #10804).
- 200k: result — rc=0, 16 gen, gen_sha d430de5c… == W10-якорь бит-в-бит, pp 1085.4 tok/s (188.69 с),
  tg 22.5 tok/s (15 шагов, 667.2 мс), finish length; baseline — W13 (23.12): pp 1144.6, tg 24.9, тот же
  gen_sha; decision: progress (gen бит-в-бит; −5% pp — тот же дефолт #10804).
- comparison_rule: только одноимённые окна и профили (профили 160k и 200k в metrics.json).
