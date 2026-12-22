# REVIEW_REPORT S1-KV-2026-12-22

- reviewer: 9ba7a8a6-9973-4bce-8a66-93acde030932 (N; `independent: false` — разрешение
  хозяина, все роли в одном сеансе; self-approval заменён машинным гейтом workflow.py:
  reviewer != codeAuthor b8bd12b8-6374-404d-a27b-d1937edfbc11)
- reviewed: PATCH.diff (2008 строк, 45 файлов, +785/-190; база f249f581c, HEAD 8a482aeeb;
  ядро волны 62c01cc22 42 файла + fp8-фикс 2b33f470a 3 файла) + DOC_IMPL.md
  (math, code_map, algorithm_argumentation, секция «Фикс fp8-проводки prefill», гейты,
  принятый остаток) + FAST_RUN_REPORT.md / metrics.json (данные G4-кампании)
- C1..C10: true
  - C1 идея и границы соответствуют TASK_IDEA/IMPL_PLAN (волна W10 «S1-KV»: послойный план
    формата KV через env-ручку STRATA_Q4_KV_MIX на обоих движках — ядро/QSA (core) и q4lite
    attention; fp8 E4M3 поверх int8-раскладки пулов; scope guard: пустой/"0"/"off" env и
    ошибка парсинга → план неактивен, движок держит process-wide формат; fp8-проводка
    prefill исправлена внутри волны 2b33f470a, план :205-206 IMPL_PLAN §8.1 выполнен — да.
  - C2 SRP/структура: два симметричных заголовка плана — `core/kv_mix_plan.hpp` (127 строк,
    QSA-ординалы layer/qsa_interval) и `q4lite/q4_kv_plan.hpp` (134 строки, индексы attention-
    слоёв) с одной грамматикой spec «item для item»; перегрузочный паттерн: `fmt` последним
    аргументом, старые сигнатуры — обёртки с g_kv_fmt/процессным дефолтом (q4_attn.cu:
    attn_state_bytes/assign/bytes_ext/bytes_ext_ix/kv_pool_specs); `attn_parse_kv_format`
    перенесён в q4_attn.hpp inline, чтобы парсер плана и юнит-тест линковались без объекта
    q4_attn.cu; юнит-тест отдельным файлом + attn_tests/CMakeLists.txt (+5); UI-сторона
    (native-control.mjs +5/-2, native-settings.mjs +2, NativeSettings.tsx +16/-4, 20 locale
    файлов +2/+3 по 1 строке) — только ручка и тексты — да.
  - C3 эквивалентность дефолта: OFF-путь бит-в-бит на exe с фиксом — batch-логиты
    a477bc56… (baseline-exe f249f581c == task pre-fix == post-fix, max_abs_diff 0.0,
    0/248320 float), decode64 gen 7844122c… (pre-fix == post-fix), batch-8 gen b3a8f2ce…
    во ВСЕХ руках включая ON-руку; serve-идентичность закрыта на batch-основе (текст serve
    недетерминирован движком ADAPT_FETCH — environment-note в FAST_RUN_REPORT); при F-плане
    неактивном ветки не порождают расхождений: `qsa_kv_mix_apply`/`q4_kv_plan_apply`
    возвращают inactive без правки состояний — да.
  - C4 раскладки и грамматика spec: диапазон lo-hi, покрытие без пересечений и без гэпов;
    отказы: неизвестный fmt, seal4/seal2 (aux-состояние не послойное, q4_kv_plan.hpp:55),
    fp8 без kKvFp8Built (:56), диапазон вне 0..n-1, отрицательный старт, инверсия, нечисловой
    хвост, дубль покрытия (тест :48-59 — 12 отказных кейсов); `q4_kv_bytes_per_token`
    арифметически совпадает с kv_pool_bytes на AttnShape-дефолтах (nkv 2, hd 256: fp16 2048 B,
    int8/fp8 1024+32 B, q4_0 < int8, k8v4 = int8 K + scales + q4_0 V; тест :68-81);
    `qsa_kv_mix_fmt_bools` повторляет арифметику qsa_state_init из глобалов (int8||fp8 →
    kv_int8, fp8 → kv_fp8) — да.
  - C5 память: план — CPU-only логика; пулы сайзятся по послойному fmt (fmt-перегрузки
    attn_state_bytes/assign/kv_pool_specs), новых GPU-аллокаций сверх существующих пулевых
    путей нет; fp8 стоит ровно как int8 (тест :76) — экономии памяти план не обещает, ставка
    волны в tg; K8V4-рука: K остаётся int8 явно (`false` в kv_append_q8_step/steps,
    q4_attn.cu:250/254 — комментарий «mixed per-layer plan cannot leak fp8 here») — да.
  - C6 тесты: юнит `q4_kv_plan_test.cu` (86 строк, CPU-only, рядом с q4_attn_test) — парсер
    (включая env-кэш первого вызова, :26-29) + байты на 5 форматах; рантайм-гейты G4
    (run_cli_g4.py + rerun_fx.py, 18 rc=0-прогонов): OFF бит-в-бит (порог sha256), ON-рука
    связна и детерминирована (gen 7d7fbb50… ×3), needle-on hit_full 3/3 (~31k ids, игла на
    0.50/0.75/0.93), логит-дельта fp8 vs fp16: argmax 19=19, top10 overlap 10/10,
    abs_diff_mean 0.195, max 1.261; fp8-фикс проверен числами до/после (мусор 062bd836…
    с токена 0 → связный текст) — да.
  - C7 регрессия LLM: fast-32k serve OFF tg медиана 25.5 / pp 965.9 против ON 27.3 / 909.4 —
    ON tg +7% в пределах межпрогонного разброса serve (OFF-после-фикса fx-ident-new-1 дал
    tg 27.5/pp 892.1); качественной регрессии нет (batch-8 gen-ids идентичны во всех руках,
    needle-off все true); окончательная атрибуция ставки TG@200k fp8-KV (+5–25%) отнесена на
    полные окна 160k/200k qwen4-abiray (гейт UPSTREAM_PR_CHECK) — да.
  - C8 артефакты/отчёты: TASK_IDEA, IDEA, IDEA_DIAGRAM, IMPL_PLAN, ALGORITHM,
    ALGORITHM_DIAGRAM (G1–G3), PATCH.diff регенерирован из f249f581c..8a482aeeb (45 файлов
    +785/-190), DOC_IMPL.md с секцией fp8-фикса, FAST_RUN_REPORT.md, metrics.json (окно 32k,
    12 записей, decision pass) — записаны на гейтах record/metrics/transition G4 (sha256 в
    events.jsonl: FAST_RUN_REPORT f2689123…, DOC_IMPL 4e58425d…, PATCH a3bd3cb3…) — да.
  - C9 безопасность: единственный новый вход — `std::getenv("STRATA_Q4_KV_MIX")` со строгой
    грамматикой и границами (lo<0, hi>=n_qsa, дубль-покрытие, нечисловой хвост — отказы с
    err-строкой); новых файловых/сетевого/argv-входов нет; секретов и внешних путей в диффе
    нет (пути D:/Strata/models — только враннер-скриптах хранилища, не в репозитории);
    тесты локальные — да.
  - C10 риски описаны (DOC_IMPL + IMPL_PLAN): (а) fp8-проводка prefill kv_append — баг волны
    найден на G4-кампании и исправлен в этой же волне (2b33f470a, 3 файла: параметр `fp8`
    последним аргументом с дефолтом kv_fp8_enabled(), `(void) fp8` для !STRATA_KV_FP8, пять
    call-сайтов → st.kv_fp8); root cause и числа до/после — в секции «Фикс fp8-проводки
    prefill»; (б) q4lite-половина волны (q4_kv_plan.hpp, q4_attn.cu, q4_mixers_fn.cu,
    q4_kv_plan_test.cu) в форке не компилируется — engine/src/q4lite не входит в сборку
    strata.exe форка: unverifiable-код до standalone-сборки (принятый остаток, гейт
    UPSTREAM_PR_CHECK); (в) RAM-провалы двух стартов кампании — стенд (граничная проверка
    resident complement против available−8 GiB), методика — последовательные прогоны;
    (г) standalone q4lite build и hip-configure — за гейтом UPSTREAM_PR_CHECK — да.
- rejection_code: none
- verdict: CODE_APPROVED