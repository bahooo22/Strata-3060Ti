# FULL_RUN_REPORT W13-UPSTREAM-2026-12-23

- 160k: result — rc=0, 16 gen, gen_sha 3d6bf9c25e3c159928c1dbd5a0b549bc539c473d9fe154975442d6634c5af5f4
  (== W10 s1kv-full-160k-on-1, бит-в-бит); pp 1176.7 tok/s (W10 996.0), tg 41.7 (W10 25.1); decision progress.
  Профиль: qwen4-abiray IQ4_XS; prompt 163840 ids (s1kv-full/prompt160k-id.txt); ctx 165000; max-new 16; greedy;
  fp8-микс (STRATA_Q4_KV_MIX=fp8, --kv fp16) + --vram-reserve-mib 256; expert-cache auto; spec 2; prefill 4096;
  serve-протокол; exe F:/tmp/build-w13-up/strata.exe (ветка task/W13-UPSTREAM-2026-12-23, 942ef1dda).
- 200k: result — rc=0, 16 gen, gen_sha 3d6807bd1a26b6d3882d5d86d4e5a691cf2cce8505b0c3f762be4c3c4e5ad365;
  pp 1144.6 (W10 687.6), tg 24.9 (W10 20.1); decision progress.
  (W10-эталон шёл с resident-флагами --mmap-experts --resident-cpu-experts --resident-budget-gib 12 — не bit-exact к нему.)
  Профиль: qwen4-abiray IQ4_XS; prompt 204800 ids (s1kv-full/prompt200k-id.txt); ctx 206000; max-new 16; greedy;
  fp8-микс + reserve 256; expert-cache auto; spec 2; prefill 4096; serve-протокол; exe F:/tmp/build-w13-up/strata.exe.
- comparison_rule: только одноимённые окна и профили.

## needle @200k (контроль качества, после фиксов)
- 3/3 hit=1.0 (start/mid/end; 204866 ids, ctx 206000, max-new 32, fp8-микс + reserve 256):
  pp 1122.4 / 1125.5 / 1130.6, tg 35.3 / 39.3 / 37.3 (W12: pp 1088-1091, tg 33.6-34.1).
- история: fp8-микс падал (verify illegal memory access; фикс 93e6eb194 — with_indexer); затем auto KV-spill
  (KV streaming, новый дефолт 0.2.37) давал hit=0/0.25 («Answer: 9478» вместо полного кода) — выключен
  дефолтом форка (opt-in, 942ef1dda); без него hit=1, pp 1125.8, tg 35.2 (T4).
