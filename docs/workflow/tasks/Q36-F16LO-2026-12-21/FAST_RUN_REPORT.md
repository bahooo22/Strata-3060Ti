# FAST_RUN_REPORT — W12 Q36-F16LO

- window: fast 32k (--max-context 32768; prompt = 32000 token-id (W1 prompt32k.txt,
  filler), serve-протокол GEN deterministic=1, greedy, max-new 64, --fa all, KV q4_0,
  expert-offload: модель 17.9 GiB на 8 GiB VRAM)
- runs: fast 32k — 3 на плечо (off-branch + on-f16lo), всего 6; каждый rc=0,
  gen_count=64, finish=length, reuse=0; needle — не выполнялся (см. «принятый остаток»)
- hardware: RTX 3060Ti 8 ГиБ VRAM
- build_flags: Release, CUDA arch 86, nvcc 13.3, MSVC 14.51; две сборки: OFF —
  F:/tmp/build-w12-off-1221 (worktree wt-q36off-1221, база f50df236b, exe sha256
  94e949661361594d390c20dca84306483d8747ba603bc8cbf6ad3175c0574a5b, 48 624 128 B);
  ON — F:/tmp/build-w12-q36lo-1221 (worktree wt-q36f16lo-1221, дифф q36_fa.cuh +61/-18,
  q36_engine.cu +7/-1, exe sha256 385446eadab34aec08ba78815911a536618b28f65e8304ecd158eb17c4d3faf0,
  48 654 848 B); ON = STRATA_Q36_F16LO=1 (ядро k4x32lo, tile 7), OFF = env отсутствует
  (дефолтный tile 0). Прогон: run_q36_fast32k_side.py (glm/scripts; launch — detached
  процесс с предзаписанным GEN в stdin-файл, collect — foreground-поллинг, живёт дольше
  среза шелла). Логи и сводки — glm/2026-12-21_session/w12-q36f16lo/
  (off/on-run01..03-{stdin,response,stderr}.log, *-meta.json, *-result.json,
  fast32k-summary.json, facheck-compare.json, delta-logits.json)
- верификация FA-ветки: STRATA_Q36_FA_LOG=1 — все три ON-прогона tiles=[7] (k4x32lo),
  все три OFF tiles=[0] (k4x32); fa-check строки только у 10 полновнимательных слоёв
  (GDN-слои через FA не идут), 60 строк = 10 слоёв × 6 чанков префилла
- median: fast 32k OFF pp 795.7 tok/s (prompt total 40.2 с), ON pp 788.9 tok/s
  (40.6 с); tg OFF 19.7 tok/s, ON 21.2 tok/s
- spread: OFF pp 793.6–799.6 tok/s; ON pp 776.0–789.0 (run 1 — холодный); tg OFF
  19.1–19.8, ON 19.3–21.5; wall 119–124 с на прогон (включая загрузку модели)
- sanity_threshold: побитовое совпадение gen-id (sha256 по 64 id): все 6 прогонов =
  435b2f5207c66a1dc2a4b22ad435755f9db593938719fd8a05094664cafa4fce; внутренняя
  воспроизводимость 3/3 bit-exact на каждой стороне; междуплечевая дельта 0 токенов — PASS
- fa-check (точность против эталонной cuBLAS-ветки, CLI 2000 id / ctx 4096,
  run_q36_facheck.py): по слоям (последний чанок) OFF median max_abs 2.54e-3 /
  worst 4.24e-3, ON median 2.55e-3 / worst 4.23e-3; по всем 60 строкам worst
  OFF 4.61e-3 / ON 4.28e-3; worst cos 1.000000 обеих рук — деградации точности
  tile 7 против эталонной ветки нет
- delta-логиты (ON vs OFF, CLI, 2000 id, n=4, run_q36_delta_logits.py, vocab 248320):
  gen идентичны (220 16 24 24); mean_abs 0.080, max_abs 0.911 (строка 3); top-1 4/4,
  top-5 4/4 — представленческая дельта (lo-зеркало меняет сумму fp16-вероятностей
  внутри слайса) существует, но argmax-траектория не сдвинулась
- delta_vs_32k_baseline: fast 32k pp −0.85% по медиане (795.7 → 788.9 tok/s);
  occupancy СОХРАНЯЕТСЯ: REG 127=127, STACK 0, LOCAL 0 у k_fa_prefill<4,32> обеих рук,
  shared 36864 → 39424 B (2 блока/SM для обоих вариантов при лимите 102400,
  occupancy.txt) — в отличие от W4 nemofa (3→2 блока/SM, −4.1%); spills чистые: те же
  2 предсуществующих k_fdec_part STACK 16 violation'ов, ноль новых от lo-варианта
  (spill-base.txt / spill-branch.txt); tg-медиана на ON чуть выше (19.7 → 21.2, в пределах
  шума). Definitive-дельта длинного окна — за гейтом UPSTREAM_PR_CHECK (full 160k+200k
  ON vs OFF same-day worktree-сборки). Дефолт OFF — рантайм main не затронут
  (решение хозяина 2026-12-21: «оставляй, в main, просто с default OFF»)
- принятый остаток: needle 196k/200k — KAT-needle-промптов нет; пересборка по образцу
  W4 (build_needle_prompts.py, ~30 мин) — открытый вопрос хозяину, без слова не
  исполняется; fast-гейт закрыт побитовым якорем + fa-check + delta-логитами; quality-
  проверка на длинном окне перенесена в UPSTREAM_PR_CHECK (full-прогоны 160k/200k
  same-day ON vs OFF)
- verdict: fast 32k PASS (6/6 bit-exact, sha идентичен между плечами, tile 7 верифицирован,
  pp −0.85%, occupancy сохранён, spills чистые); speed-дельта ON зафиксирована
  (−0.85% @32k), accepted — opt-in ветка (env STRATA_Q36_F16LO=1)