# REVIEW_REPORT Q36-F16LO-2026-12-21

- reviewer: 9ba7a8a6-9973-4bce-8a66-93acde030932 (N; `independent: false` — разрешение
  хозяина, все роли в одном сеансе; self-approval заменён машинным гейтом workflow.py:
  reviewer != codeAuthor b8bd12b8-6374-404d-a27b-d1937edfbc11)
- reviewed: PATCH.diff (205 строк, 2 файла: `engine/src/qwen35/q36_fa.cuh` +61/-18,
  `engine/src/qwen35/q36_engine.cu` +7/-1; суммарно +68/-19) + DOC_IMPL.md (math,
  code_map, algorithm_argumentation, гейты, принятый остаток) + ALGORITHM/ALGORITHM_DIAGRAM
- C1..C10: true
  - C1 идея и границы соответствуют TASK_IDEA/IMPL_PLAN (W12 «Q36-F16LO»: механический
    перенос W4-паттерна residual-softmax hi+lo в q36fa `k_fa_prefill` — fp32-вероятность pv
    хранится как half `hi` в `S.p` плюс остаток `lo = pv − float(hi)` в зеркальной плитке
    `SmemLoT`, второй PV-mma аддитивно доливает lo-вклад в тот же `acc`; вариант `k4x32lo = 7`
    за env `STRATA_Q36_F16LO=1`, дефолт OFF — решение хозяина 2026-12-21 «оставляй, в main,
    просто с default OFF»; decode-ветки и q4lite-сторона не тронуты; scope = qwen35/q36 — да.
  - C2 SRP/структура: все правки параметризованы template-bool `F16LO` с дефолтом `false`
    (`Cfg<Qs,Slice,F16LO>` (:68-71), `k_fa_prefill` (:177-179), `launch_one` (:470-484),
    `shared_bytes_of` (:413-415)) — существующие инстанцирования поведения не меняют;
    новый тип `SmemLoT` изолирован (:138-143); в `Variant` добавлен один case `k4x32lo = 7`
    (:411) + по одной строке в shared/shape/launch-switch (:429/:458/:526); env-хук в
    q36_engine.cu ПОСЛЕ knob-валидации (fa_tile 0..6, :2219-2223), перекрывает
    `STRATA_Q36_FA_TILE` (единственный lo-вариант существует для 4x32; комментарий :1763) — да.
  - C3 эквивалентность дефолта: OFF-путь бит-в-бит — fast-32k OFF×3 = ON×3 =
    `435b2f5207c66a1dc2a4b22ad435755f9db593938719fd8a05094664cafa4fce` (6/6 rc=0,
    finish=length, reuse=0); FA-ветка верифицирована STRATA_Q36_FA_LOG: ON tiles=[7],
    OFF tiles=[0] (все прогоны); при `F16LO=false` ветки `if constexpr` не порождают
    инструкций и нулевых массивов (`Sl = nullptr`, не используется); `shared_bytes_of`
    прибавляет 0 при false; строгая проверка `sh.shared == kShared` в `launch_one`
    (:482/:484 cudaFuncSetAttribute) сохраняет прежний контракт — да.
  - C4 раскладки: `p_lo[Rows][Slice+8]` (:142, kPad=8) — точное зеркало `p` (та же
    row/col-разкладка, поэтому ldmatrix-адрессинг второго PV-цикла (:362-375) идентичен
    первому (:346-361): те же `k0/(lane&15)/((lane>>4)<<3)` индексы); сторы lo (:321-330)
    берут `__low2half/__high2half(h)` из тех же `__floats2half2_rn(pv…)` (:317-320);
    раскладки KV/Q/O не меняются; `sizeof` считается компиляцией (sizeof-on.txt:
    SmemT<4,32,false>=36864 B, SmemLoT<4,32,true>=2560 B,
    shared_bytes_of<4,32,true>=39424 B, q36_fa_shared(k4x32lo)=39424) — да.
  - C5 память: новых GPU-аллокаций нет — прибавка только shared (2560 B), 39424 B при
    лимите 102400: 2 блока/SM (78848 B) для обоих вариантов — occupancy СОХРАНЯЕТСЯ
    (occupancy.txt: REG 127=127, STACK 0, LOCAL 0 у k_fa_prefill<4,32,false> и
    <4,32,true>; в отличие от W4 nemofa 3→2 блока/SM); spills чистые: те же 2
    предсуществующих k_fdec_part<2,8,4>/<2,8,8> STACK 16 violation'ов, ноль новых от
    lo-варианта (spill-base.txt == spill-branch.txt по составу); 8 warning #177-D
    «Sl declared but never referenced» в F16LO=false-инстанциациях — не ошибки
    (NVCC_RC=0), тот же идиом что в W4, зафиксирован в принятых остатках DOC_IMPL — да.
  - C6 тесты: юнит-тестов нет (изменение уровня CUDA-ядра покрывается рантайм-гейтами);
    fast-32k harness (run_q36_fast32k_side.py, serve-протокол, detached-launch +
    foreground-collect) 6/6 rc=0 bit-exact; fa-check (run_q36_facheck.py, 2000 id,
    10 полновнимательных слоёв × 6 чанков): OFF/ON против эталонной cuBLAS-ветки одной
    величины (median max_abs 2.54e-3/2.55e-3, worst cos 1.000000 обе руки) — деградации
    точности tile 7 нет; delta-логиты (run_q36_delta_logits.py): gen идентичны,
    top-1/top-5 4/4, mean_abs 0.080; cuda-сборка обеих рук зелёная (NINJA_RC=0);
    ctest/CPU-срез — по порядку работ плана §6 на гейте UPSTREAM_PR_CHECK — да.
  - C7 регрессия LLM: fast-32k ON×3 pp-медиана 788.9 vs OFF 795.7 ток/с (−0.85%;
    цена второго PV-mma без occupancy-штрафа — на порядок дешевле W4 nemofa −4.1%);
    tg-медиана 21.2 vs 19.7 (в пределах шума); greedy-декод идентичен между плечами
    (gen sha + delta top-1) — качественной регрессии нет; needle 196k/200k не выполнялся
    (принятый остаток: KAT-needle-промптов нет, пересборка ~30 мин — открытый вопрос
    хозяину, без слова не исполняется); definitive-дельта длинного окна отнесена на
    full 160k+200k same-day (UPSTREAM_PR_CHECK, worktree-сборки обеих рук) — да.
  - C8 артефакты/отчёты: TASK_IDEA, IDEA, IDEA_DIAGRAM, IMPL_PLAN, PATCH, DOC_IMPL,
    ALGORITHM, ALGORITHM_DIAGRAM, FAST_RUN_REPORT, metrics.json — записаны на гейтах
    G1–G4 (record/diagram/metrics, sha256 в events.jsonl; FAST_RUN_REPORT sha
    cd1878b7…, metrics 32k decision=pass, 6 runs) — да.
  - C9 безопасность: единственный новый вход — `std::getenv("STRATA_Q36_F16LO")` со
    строгим сравнением с "1" (образец env-хуков W4); новых файловых/сетевого/argv-входов
    нет; секретов и внешних путей в диффе нет; тесты локальные — да.
  - C10 риски описаны (DOC_IMPL + IMPL_PLAN): граница метода — при pv < ~1e-4 остаток lo
    уходит в half-субнормалы (вклад ничтожен, предел тот же что у сегодняшнего half-пути);
    провал `q36_fa_launch` при fa_want тихо оставляет cuBLAS-ветку — закрыт верификацией
    tiles=[7] во всех ON-прогонах (FA_LOG); occupancy-цена отсутствует (замерена, не
    гипотеза); 2 унаследованных spill-нарушения — не диффа; дефолт OFF защищает рантайм
    main (env-хук срабатывает только на STRATA_Q36_F16LO=1) — да.
- rejection_code: none
- verdict: CODE_APPROVED