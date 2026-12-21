# REVIEW_REPORT SYCL-TIERS-2026-12-22

- reviewer: 9ba7a8a6-9973-4bce-8a66-93acde030932 (N; `independent: false` — разрешение
  хозяина, все роли в одном сеансе; self-approval заменён машинным гейтом workflow.py:
  reviewer != codeAuthor b8bd12b8-6374-404d-a27b-d1937edfbc11)
- reviewed: PATCH.diff (sha256 b40f6416…, побайтово == git diff кодовой части
  3940690d4) + DOC_IMPL.md (6d4c8362…) + IMPL_PLAN.md + TASK_IDEA.md +
  algorithm.json (cb6a69fd…) + algorithm-flow.mmd (ALGORITHM_DIAGRAM 0aaa036a…) +
  FAST_RUN_REPORT.md (dbd5dd86…) + metrics 32k (decision pass, 3 off-run,
  gen_sha256 идентичны якорю W12/W6 435b2f52…)
- предмет ревизии: код-коммит `3940690d4` (+37/-4, 1 файл —
  engine/src/q4lite/sycl/port/CMakeLists.txt) и гейт G4 (коммит `ab119a775`,
  +257/-10: metrics.json, FAST_RUN_REPORT, state, events).

## Проверка требований TASK_IDEA

1. Тир-набор x86 в q4lite_core порта: на x86_64 `_q4_sk_srcs` = sk_dispatch.cpp +
   sk_codecs_base.cpp + x86/sk_codecs_avx2.cpp + x86/sk_codecs_avx512.cpp +
   isa.cpp (зеркало src/q4lite/CMakeLists.txt:67-76), иначе единый sk_codecs.cpp —
   да (порт/CMakeLists.txt :50-64).
2. Per-file флаги: MSVC (cl/clang-cl/icx) — /arch:AVX2, /arch:AVX512 (+/clang:-mavx512vnni,
   /clang:-ffp-contract=off при Clang|IntelLLVM); не-MSVC — base: -mno-avx -mno-avx2
   -mno-fma -mno-f16c -ffp-contract=off; avx2: -mavx2 -mfma -mf16c -ffp-contract=off;
   avx512: полный F/BW/VL/DQ/VNNI + avx2 — да (:79-97), PRIVATE STRATA_SK_X86_TIERS=1.
3. Глобальный -mavx2 -mfma -mf16c убран из опций q4lite_core в ветке SYCL не-WIN32
   (остались -ffp-model=precise -ffp-contract=off); старый блок set_source_files_properties
   для sk_codecs.cpp и ling32_vision.cpp (:72-74) снят — да (:98-108).
4. Файлы src/quant/* не менялись — контракт, тир-исходники и isa.cpp уже в дереве —
   да (numstat код-коммита: 1 файл).

## Эмпирика гейтов

- SYCL configure порта (2026-12-22): oneAPI на хосте отсутствует — q4lite_core
  RC=0, q4lite_gpu RC=2; гейт «not run» открыт честно (plan :120).
- CUDA-compile ядра порта: q4lite_core собрал sk_dispatch, isa, sk_codecs_avx512,
  sk_codecs_avx2, sk_codecs_base (port-build.log, объекты [8]-[21]); линковка exe —
  LNK1120, 26 unresolved: предсуществующая неполнота CUDA-ветки порта (q4_attn.cu/
  q4_gdn.cu не в списке источников; q4_gdn_tc.cu/q4_qsa_bw.cu/q4_qsa_r9700.cu/
  q4_sealkv_bw.cu/q4_dflash2.cu в порте отсутствуют); blob q4_glue.cu порта
  идентичен HEAD — к диффу отношения не имеет.
- standalone q4lite (F:/tmp/build-sycltiers-q4lite, /MAP): Q4LITE_BUILD_RC=0;
  ctest 8/8 Passed (CTEST_RC=0), включая q4_specmoeoff_cpu_test — тир-паритет пула
  SpecMoEOff++ бит-в-бит против scalar по 8 S_K кодам.
- sk_tier_test (сборка main из worktree, F:/tmp/build-sycltiers-main): BUILD_RC=0,
  «avx2 yes, avx512+vnni no; dispatcher says 'avx2'», PASS, RUN_RC=0 — хост
  подтверждает run-time выбор avx2-тира диспетчером.
- check_isa_guard.py (exe + map, Windows-режим): 6334 functions, 43 hold wide-ISA
  instructions, 0 not allowed — GUARD_RC=0.
- Fast-32k (G4): 3/3 прогонов OFF (KAT-Coder IQ4_XS, 32000 ids, GEN 64
  deterministic=1, exe f911dbf0… из worktree) — gen_sha256 435b2f52… == якорь
  W12/W6; якорь валиден (qwen35-путь не менялся с 066520ac4; W6 трогала q36 только
  под env-гейтом STRATA_Q36_SCORER_INDEXER, default байт-идентичен).
- Перф: pp 801.7–801.9, tg 22.2–22.8 — в пределах межпрогонной дисперсии W6
  (OFF pp 800.5–801.5, tg 22.5–23.2); W7-дифф не в горячем пути main-движка.
- hip-compile: N/A для W7 — в CMakeLists порта нет HIP-ветки (grep hip/rocm/amd:
  только AMD64 в processor-match и ling32_mla_exp_hip.cu в GPU-списке); дифф не
  трогает HIP-путь основного движка.

## C1..C10: true

- C1 true — реализация соответствует TASK_IDEA (1)-(4): порт получает тот же
  run-time ISA-диспетч, что основной движок и standalone src/q4lite; API
  strata::quant::sk::* не меняется; выбор тира из caps() в sk_dispatch.cpp.
- C2 true — правка confined к одному файлу (+37/-4, CMakeLists.txt порта);
  src/quant/* не тронуты; новых абстракций и зависимостей нет — все пять тир-файлов
  уже лежат в дереве и используются основным движком.
- C3 true — дефолтный путь main-движка не затронут: дифф — только CMakeLists
  SYCL-порта; G4 fast-32k 3/3 идентичны якорю W12/W6 (байт-идентичность
  подтверждена на общих исходниках квантования).
- C4 true — инварианты контракта держатся: per-file флаги (не глобальный -mavx2) —
  базовый тир не получает AVX2-код на любом CPU; -ffp-contract=off на всех
  тир-файлах; float-шаги в порядке базового тира; check_isa_guard 0 not allowed.
- C5 true — гейты волны закрыты: SYCL configure (честно «not run» — oneAPI нет),
  CPU-ctest 8/8, guard RC=0; G4 machine-recorded (validate_fast_metrics прошёл:
  runs=3, window «32k», decision pass); sk_tier_test PASS напрямую.
- C6 true — регрессии нет: бит-идентичность везде, где мерено; LNK1120 и
  siluf/sigmoidf в q4_glue.cu порта — предсуществующие дефекты base (blob идентичен
  HEAD), не регрессия W7; перф в пределах шума.
- C7 true — все артефакты перезажаты после финальных правок (DOC_IMPL исправлен по
  устаревшей цифре +41/-4 → +37/-4 до record); sha256 в events.jsonl; PATCH.diff
  побайтово == git diff кодовой части; файлы после record не менялись.
- C8 true — новых внешних входов нет (определение STRATA_SK_X86_TIERS=1 — PRIVATE,
  internal); секретов и внешних путей в диффе нет.
- C9 true — риски IMPL_PLAN закрыты эмпирически: перф-риск ling32_vision.cpp
  (базовая ISA в не-SYCL x86-сборке порта) принят — код вне S_K-путей, как в
  standalone src/q4lite; остаток (SYCL «not run», неполнота CUDA-ветки порта,
  hip N/A) задокументирован в DOC_IMPL и метриках.
- C10 true — fork-специфика (SYCL-порт — наша ветка); правка самодостаточна,
  дефолт main-движка байт-идентичен; риск для апстрим-сборки нулевой (порт —
  отдельный проект, HIP-путь не затронут).

- rejection_code: none
- verdict: CODE_APPROVED