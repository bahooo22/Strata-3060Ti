# REVIEW_REPORT F16LO-2026-12-21

- reviewer: 9ba7a8a6-9973-4bce-8a66-93acde030932 (N; `independent: false` — разрешение
  хозяина, все роли в одном сеансе; self-approval заменён машинным гейтом workflow.py:
  reviewer != codeAuthor b8bd12b8-6374-404d-a27b-d1937edfbc11)
- reviewed: PATCH.diff (194 строки, 2 файла: `engine/src/nemotron/gpu/fa.cuh` +60/-18,
  `engine/src/nemotron/gpu/prefill_layers.cu` +5/-0; суммарно +65/-18) + DOC_IMPL.md
  (math, code_map, algorithm_argumentation, гейты, принятый остаток)
- C1..C10: true
  - C1 идея и границы соответствуют TASK_IDEA/IMPL_PLAN (W4 «F16LO»: residual-softmax
    hi+lo в nemofa `k_fa_prefill` — fp32-вероятность pv хранится как half `hi` в `S.p`
    плюс остаток `lo = pv − float(hi)` в зеркальной плитке `SmemLoT`, второй PV-mma
    аддитивно доливает lo-вклад в тот же `acc`; env `STRATA_NEMO_F16LO=1`, дефолт OFF;
    decode `k1x64` не тронут (scope guard); q4lite-сторона — решение по факту структуры:
    sm_80-путь уже несёт hi+lo Ozaki за `STRATA_QSA_PA_V3=1`, второго рубильника нет,
    зафиксировано как принятый остаток DOC_IMPL:1) — да.
  - C2 SRP/структура: все правки параметризованы template-bool `F16LO` с дефолтом
    `false` — существующие инстанцирования (`Cfg<Qs,Slice>`, `k_fa_prefill<Qs,Slice>`,
    `launch_one<Qs,Slice>`, `shared_bytes_of<Qs,Slice>`) не меняют своё поведение;
    новый тип `SmemLoT` изолирован; в `Variant` добавлен один case `k4x32lo = 11`
    (shared/shape/launch-switch — по одной строке); `prefill_layers.cu` +5 — только
    env-хук первым условием fa_tile-lambda (перекрывает `STRATA_NEMOTRON_FA_TILE`,
    единственный lo-вариант существует для 4x32) — да.
  - C3 эквивалентность дефолта: OFF-путь бит-в-бит — fast-32k OFF×3 = ON×3 = якорь
    `da2814149402d02a0fc4a998ed145998ac929a591a34e993fc291bad90042e02` (6/6 rc=0,
    sha совпадает с гейтами W1/W2); при `F16LO=false` ветки `if constexpr` не порождают
    инструкций и нулевых массивов (`Sl = nullptr`, не используется); `shared_bytes_of`
    прибавляет 0 при false; строгая проверка `sh.shared == kShared` в `launch_one`
    (:519) сохраняет прежний контракт — да.
  - C4 раскладки: `p_lo[Rows][Slice+PPad]` — точное зеркало `p` (та же row/col-разкладка,
    поэтому ldmatrix-адрессинг второго PV-цикла идентичен первому: те же `k0/lane/ldm_x4/
    ldm_x2t` индексы, fa.cuh:378-392); раскладки KV/Q/O не меняются; `sizeof` считается
    компиляцией (sizeof_test.cu: SmemT<4,32,false>=32256 B, SmemLoT<4,32>=5120 B,
    shared_bytes_of<4,32,true>=37376 B) — да.
  - C5 память: новых GPU-аллокаций нет — прибавка только shared (5120 B),
    `static_assert(n ≤ 101376)` цел; occupancy-цена задокументирована (3→2 блока/SM:
    3×37376 = 112128 > 101376, DOC_IMPL algorithm_argumentation:5); spills: новый
    инстанция `k_fa_prefill<4,32,256,true>` REG=80 STACK=0 LOCAL=0, те же 6
    унаследованных нарушений что и на base a75795084 (spill-base.txt == spill-branch.txt
    по составу; `k_mamba_scan_b` и пять false-инстанций — состояние базы, не диффа) — да.
  - C6 тесты: юнит-тестов нет (изменение уровня CUDA-ядра покрывается рантайм-гейтами);
    fast-32k harness (run_fast32k_side.py) 6/6 rc=0 bit-exact якорь; needle-harness:
    реплика токенизатора движка верифицирована против `strata.exe --tokenize`
    (39/39 id MATCH, roundtrip decode exact), промпты 196158 токенов с иглой на
    позициях 0.020/0.500/0.970 (roundtrip-контроль иглы в декоде), скор по методике
    `glm/scripts/needle_128k.py` — 6/6 hit обе руки; cuda-compile OBJ_RC=0 (все объекты
    strata_nemotron); ctest/CPU-срез — по порядку работ плана §6 на гейте
    UPSTREAM_PR_CHECK — да.
  - C7 регрессия LLM: fast-32k ON×3 pp-медиана 1209.9 vs OFF 1261.1 ток/с (−4.1%;
    плановая гипотеза −0..2% превышена — цена occupancy 3→2, зафиксирована в
    FAST_RUN_REPORT как известная цена opt-in ветки); needle 196k: ON pp 825.5 vs
    OFF warm 978.4 tok/s (−15.6%; OFF-mid 835.0 — первый/холодный прогон очереди) —
    definitive дельта длинного окна отнесена на full 160k+200k same-day
    (UPSTREAM_PR_CHECK); greedy-декод идентичен (gen sha + needle-ответы совпадают) —
    качественной регрессии нет — да.
  - C8 артефакты/отчёты: TASK_IDEA, IDEA, IDEA_DIAGRAM, IMPL_PLAN, PATCH, DOC_IMPL,
    ALGORITHM, ALGORITHM_DIAGRAM, FAST_RUN_REPORT, metrics.json — записаны на гейтах
    G1–G4 (record/diagram/metrics, sha256 в events.jsonl; FAST_RUN_REPORT sha
    12e2ec39…, metrics 32k decision=pass) — да.
  - C9 безопасность: единственный вход — `std::getenv("STRATA_NEMO_F16LO")` со строгим
    сравнением с "1" (образец init.cu:408); новых файловых/сетевого/argv-входов нет;
    секретов и внешних путей в диффе нет; тесты локальные — да.
  - C10 риски описаны (DOC_IMPL + IMPL_PLAN): граница метода — при pv < ~1e-4 остаток lo
    уходит в half-субнормалы (вклад множителя ничтожен, предел тот же что у сегодняшнего
    half-пути); occupancy-цена принята; 6 унаследованных spill-нарушений — не диффа;
    гипотеза качества на 200k проверяется full-окнами ON vs OFF same-day
    (worktree-сборки обеих рук: OFF = main a75795084, ON = ветка + env); standalone
    q4lite build (C2131 на main) и hip-configure (configure-only, accepted remainder
    всех волн) — за гейтом UPSTREAM_PR_CHECK — да.
- rejection_code: none
- verdict: CODE_APPROVED