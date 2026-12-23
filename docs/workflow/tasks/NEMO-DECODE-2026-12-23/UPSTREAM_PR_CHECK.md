# UPSTREAM_PR_CHECK NEMO-DECODE-2026-12-23

- status: pass — все гейты пройдены (fast 32k 3/3 bit-exact; 160k/200k rc=0, decision progress).
- состав базы (58cb374ea..b9d54de85): d55069672 (MOE_PROF), f703399a4 (nextn/MTP блок + draft),
  6ed8a6f6d (pinned h_cache), b2d534017 (перенос слотов при resize, hc_pending, счётчики профиля),
  b9d54de85 (LFU-ранг heat + эпоха слоя + ROUTE_LOG); +578/-68 по engine/src/nemotron (PATCH.diff).
- проверено: BUILD_RC=0 (build18..24); fast32k 3/3 da281414; 4k-тест совпал с build20; 16k SPARSE==dense;
  needle-start 200k SPARSE=32: pp 1416.9, шаг медиана 79.91 мс; 160k: pp 1426.3; dense 200k 981.4 tok/s.
- остаток: tg 30-60 не достигнут (PCIe-предел misses; спекуляция отложена; fp8 KV / async routing — нет).
- итог: волна W-NEMO-DECODE принята в main (ff-merge b9d54de85); push — по слову хозяина.
