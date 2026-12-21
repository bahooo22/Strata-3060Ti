# INTEGRATION_REPORT Q36-F16LO-2026-12-21

- fast_32k_dynamics: base pp-медиана 795.7 (793.6 / 795.7 / 799.6; prompt_total 40.32 / 40.22 / 40.02 с)
  против cand 788.9 (776.0 / 788.9 / 789.0; prompt_total 41.24 / 40.56 / 40.56 с) — дельта −0.85%;
  tg-медиана 19.7 против 21.2 tok/s (в пределах шума); все 6 прогонов rc=0, gen_count=64,
  finish=length, reuse=0; генерация бит-в-бит:
  `435b2f5207c66a1dc2a4b22ad435755f9db593938719fd8a05094664cafa4fce`. Сборки: base —
  `F:/tmp/build-w12-off-1221` (база f50df236b, env без STRATA_Q36_F16LO, дефолтный tile 0),
  cand — `F:/tmp/build-w12-q36lo-1221` с STRATA_Q36_F16LO=1 (tile 7, k4x32lo).
  same-day 21.12. FA-ветка верифицирована (STRATA_Q36_FA_LOG): ON tiles=[7] 3/3, OFF tiles=[0] 3/3.
- full_160k_dynamics: OFF pp 556.4 (prompt_total 294.46 с, wall 369.5 с) против ON 529.1
  (309.68 с, 389.4 с) — дельта −4.9%; tg 14.9/15.0 tok/s; gen-ids sha256
  `26a0fa94af577f3c8bfd838a40ed73f572f76d9aa28042fbef15afb7e59e57fe` идентичны; exe те же
  обе руки; ctx 165000; same-day 21.12 (08:35–08:48). decision: progress.
- full_200k_dynamics: OFF pp 505.8 (404.93 с, 487.5 с) против ON 479.0 (427.59 с, 506.0 с) —
  дельта −5.3%; tg 13.5/13.5 tok/s; gen-ids sha256
  `5bdc04e8c19cd013d29770efc25ad06ae9ad354af7e0c7458f22ea5b4a48362d` идентичны; exe те же;
  ctx 206000; same-day 21.12 (08:48–09:05). decision: progress.
- гейты сборки/тестов: cuda-сборка NINJA_RC=0 (обе руки, same-day 21.12: OFF 10:49, ON 10:24);
  cmake-cpu CONFIGURE_RC=0 (F:/tmp/build-w12-cpu-1221, STRATA_ENABLE_CUDA=OFF,
  source wt-q36f16lo-1221/engine); hip-configure — configure-only, CONFIGURE_RC=1
  «Failed to find HIP root directory» (oneAPI/HIP на машине нет, «not run» по прецеденту
  W1/W2/W4); spills: те же 2 предсуществующих k_fdec_part STACK 16 violation'ов, ноль новых
  от lo-варианта (spill-base.txt == spill-branch.txt по составу); occupancy сохранён
  (REG 127=127, STACK 0, LOCAL 0; shared 36864 → 39424 B — 2 блока/SM обе руки, limit 102400).
- точность: fa-check (run_q36_facheck.py, CLI 2000 id, ctx 4096, 10 полновнимательных слоёв
  × 6 чанков): против эталонной cuBLAS-ветки OFF median max_abs 2.54e-3 / ON 2.55e-3,
  worst cos 1.000000 обеих рук — деградации tile 7 нет; delta-логиты (run_q36_delta_logits.py,
  vocab 248320): gen идентичны (220 16 24 24), mean_abs 0.080, max_abs 0.911, top-1 4/4,
  top-5 4/4 — представленческая дельта lo-зеркала есть, argmax-траектория не сдвинулась.
- needle: не выполнялся — KAT-needle-промптов нет (принятый остаток; пересборка по образцу
  W4 build_needle_prompts.py ~30 мин — открытый вопрос хозяину, без слова не исполняется);
  fast-качество закрыто delta-логитами + fa-check + бит-якорем 6/6 (FAST_RUN_REPORT).
- метрики: `docs/workflow/tasks/Q36-F16LO-2026-12-21/metrics.json` (32k decision=pass;
  160k/200k decision=progress; baseline-блоки содержат OFF-run).
- решение хозяина 2026-12-21: «оставляй, в main, просто с default OFF» — ветка opt-in
  (env STRATA_Q36_F16LO=1), рантайм main по умолчанию не затронут.
- verdict: INTEGRATION_APPROVED