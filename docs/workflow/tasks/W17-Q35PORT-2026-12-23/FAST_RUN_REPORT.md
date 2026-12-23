# FAST_RUN_REPORT W17-Q35PORT-2026-12-23

- window: 32k (KAT-Coder-V2.5-Dev-35B-A3B-MTP-ABLITERATED.i1-IQ4_XS, strata-q36.exe, --serve: --fa all --mtp 0
  --chunk 128 --prefill 2048 --super-chunk 8 --att-mb 256 --vram-reserve-mib 512, max-new 16)
- runs: 3 — --kv q4_0 (дефолт): gen_sha 5bdc04e8… (3/3); pp 1460.4 / 1460.3 / 1460.6; tg 20.1 / 20.5 / 21.0
- fp8-рука: --kv fp8 gen_sha 5bdc04e8… (== q4_0, 16 токенов бит-в-бит), pp 1460.2, tg 19.0; VRAM-free 2.95 -> 2.78 GiB
- build: build28 RC=0 (4/4: strata-q36.exe + strata.exe, -j3, TEMP=F:\tmp\temp)
- median: pp 1460.4; delta_vs_baseline: 0 по gen-ids (5bdc04e8… == q4_0-рука)
