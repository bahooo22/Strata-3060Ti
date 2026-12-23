# FULL_RUN_REPORT NEMO-DECODE-2026-12-23

- 160k: result — rc=0, 16 gen, gen_sha d80398c8…, 163840 токенов, pp 1426.3 tok/s (114.87 с), decode
  slots 825, шаги 0.12/0.10/0.07/0.05/0.04…0.03 с (повторяющийся текст «2869 1575 …»); baseline — отдельного
  160k-прогона nemotron до W-NEMO-DECODE нет (ближайшее: 200k needle до, pp 1407-1421, tg 11-13);
  decision: progress.
- 200k: result — rc=0, 20 gen, gen_sha 541205c5…, 196158 токенов, pp 1419.6 tok/s (138.18 с), KV mix 6 fp8
  (588 МиБ), decode slots 891, шаг медиана 69.85 мс (mean 76.11, min 54.18, max 129.58), slots hit 26..110
  из 138; baseline — до W-NEMO-DECODE (main 58cb374ea): 85-90 мс/шаг (tg 11-13.5), misses 68-122 мс (40-108
  промахов x ~1.05-1.1 мс, LRU, resize_batch терял слоты), pp 1407-1421; decision: progress.
  (промежуточный прогон build23 без fp8: gen_sha ecbba183…, шаг медиана 79.91 мс, slots 787, 4k/32k bit-exact)
- comparison_rule: только одноимённые окна и профили (профили 160k и 200k в metrics.json).
