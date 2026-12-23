# UPSTREAM_PR_CHECK NEMO-DECODE-2026-12-23

- status: pass — все гейты пройдены (fast 32k 3/3 bit-exact; 160k/200k rc=0, decision progress).
- состав базы (151856434..f42929d5a, 12 файлов, +818/-90; PATCH.diff): f6eb52c5c (MOE_PROF), aaf7545df (nextn/MTP
  блок + draft), 4396108ed (pinned h_cache), 96f833fe0 (перенос слотов при resize, hc_pending, счётчики), 11fe14fe1
  (LFU heat + эпоха слоя + ROUTE_LOG), 86ce1c335 (артефакты), 8cbba224e (ссылки после amend), f1d02def7 (h_cache
  6144 + MEM_PROF), f42929d5a (KV-микс fp8 STRATA_NEMO_KV_MIX).
- проверено: BUILD_RC=0 (build18..26); fast32k 3/3 da281414; fp8-KV: 4k и 32k bit-exact с fp16 (da281414); 16k
  SPARSE==dense; 200k SPARSE=32 + KV fp8: kv 588 МиБ, slots 891 (+104), pp 1419.6, шаг медиана 69.85 мс; 160k:
  pp 1426.3; dense 200k 981.4 tok/s.
- остаток: tg 30-60 не достигнут (PCIe-предел misses; спекуляция отложена; async routing — нет; fp8 KV сделано — f42929d5a).
- итог: волна W-NEMO-DECODE принята в main (ff-merge f42929d5a + артефакты); push — по слову хозяина.
