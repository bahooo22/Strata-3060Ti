# FULL_RUN_REPORT NEMO-DECODE-2026-12-23

- 160k: result — rc=0, 16 gen, gen_sha d80398c8…, 163840 токенов, pp 1426.3 tok/s (114.87 с), decode
  slots 825, шаги 0.12/0.10/0.07/0.05/0.04…0.03 с (повторяющийся текст «2869 1575 …»); baseline — отдельного
  160k-прогона nemotron до W-NEMO-DECODE нет (ближайшее: 200k needle до, pp 1407-1421, tg 11-13);
  decision: progress.
- 200k: result — rc=0, 20 gen, gen_sha ecbba183…, 196158 токенов, pp 1416.9 tok/s (138.44 с), decode slots
  787, шаг медиана 79.91 мс (mean 81.23, min 52.02, max 138.66), miss 1.03/0.97/…/0.76 мс/промах, h_cache
  hit 10-22/шаг; baseline — до W-NEMO-DECODE (main 151856434): 85-90 мс/шаг (tg 11-13.5), misses 68-122 мс
  (40-108 промахов x ~1.05-1.1 мс, LRU, resize_batch терял слоты), pp 1407-1421; decision: progress.
- comparison_rule: только одноимённые окна и профили (профили 160k и 200k в metrics.json).
