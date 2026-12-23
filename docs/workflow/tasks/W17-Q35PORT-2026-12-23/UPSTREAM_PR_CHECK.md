# UPSTREAM_PR_CHECK W17-Q35PORT-2026-12-23

- status: pass — гейты пройдены (build RC=0; fast 32k 3/3 bit-exact q4_0; fp8 == q4_0; paid-исключение full:
  дефолтный путь не изменён).
- состав ветки task/W17-Q35PORT-2026-12-23 (база main e7862a0ff): 77e9af01a (q36_engine.cu +27/-2) + артефакты.
- проверено: KAT 32k: q4_0 3/3 gen_sha 5bdc04e8…, pp 1460.4-1460.6; fp8: gen_sha 5bdc04e8…, pp 1460.2, tg 19.0.
- итог: --kv fp8 (E4M3) в strata-q36.exe; дефолт не тронут.
