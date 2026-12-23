# UPSTREAM_PR_CHECK W16-UPSTREAM2-2026-12-23

- status: pass — гейты пройдены (fast 32k 3/3 bit-exact; 160k/200k rc=0, gen_sha == якоря; decision progress).
- состав ветки task/W16-UPSTREAM2-2026-12-23 (база main 5cfbec88f): 50a012641 (merge upstream/main b931c3063,
  80 коммитов v0.2.41, 19 конфликтов; 246 файлов, +27293 / -3033) + артефакты W16 (отдельным коммитом).
- проверено: ninja BUILD_RC=0 (367/367, -j3, TEMP=F:); fast32k 3/3 da281414; 4k-тест совпал;
  qwen4 full 160k pp 1093.8/tg 39.0 (gen_sha 3d6bf9c2…), 200k pp 1085.4/tg 22.5 (gen_sha d430de5c…).
- дефолт sm_86: апстрим #10804 снял STRATA_PF_GEMM_W8A8 с дефолта (needle recall 5/5 vs 4/5) — принято
  (opt-in остаётся); этим объясняется −5..−7% pp к W13.
- остаток: наш Images-tab/Animate UI не перенесён на upstream web-редизайн; push и CLEANUP — по слову хозяина.
- итог: форк на upstream v0.2.41; MERGED (мягкий ff в main — по слову хозяина).
