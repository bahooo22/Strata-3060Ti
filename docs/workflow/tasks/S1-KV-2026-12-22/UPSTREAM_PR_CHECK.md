# UPSTREAM_PR_CHECK S1-KV-2026-12-22

Проверка пригодности патча для апстрима (PR пока не открыт: push/PR — по решению
хозяина, разрешение серии плана).

- requirements_checked:
  - Область: послойный KV-dtype (kv_policy) — обе руки движков + UI-флаг (§3.5).
    Ветка `task/S1-KV-2026-12-22`, база `f249f581c` (main после W9 CLEANUP), HEAD
    `7091511ac`; 7 коммитов, полный диф +4297/−190 (64 файла). Код: `62c01cc22`
    (+771/−182, 42 файла: app/host 23 +73/−26 — native-settings.mjs и сервер;
    engine/include 5 +158/−10; engine/src 12 +448/−143 — core/program/prefill/q4lite;
    engine/sycl 1 +6/−3 — kernels/cuda/kv_q8.dp.cpp; engine/tests 1 +86/−0 — новый
    q4_kv_plan_test.cu) + фикс `2b33f470a` (+14/−8, 3 файла: kernels.hpp/kernels.cu/
    prefill.cpp — fp8-проводка prefill kv_append по состоянию слоя, не по глобальному
    флагу); остальные коммиты — workflow-артефакты и метрики гейтов.
  - Нейтральность дефолта: kv_policy «рекомендует, никогда не навязывает» — CLI
    `--kv-dtype` пишет `cfg.kv_policy.dtype`, движок читает его на старте; UI-поле
    дополнительное, Default убирает dtype и возвращает прежнее поведение. Эмпирически:
    batch OFF бит-в-бит с baseline-exe `f249f581c` (логиты a477bc56…, max_abs_diff=0.0,
    0/248320; decode64 gen 7844122c…; batch-8 b3a8f2ce…); полные окна 160k/200k
    gen-ids ON==OFF (3d6bf9c2… 16/16, d430de5c… 16/16); host-тесты: npm test 2938 —
    2776 pass, 7 fail, те же семь что и у базлайна; целевые 32/32 pass.
  - Доказательства сборок: main engine B2_MAIN_CFG_RC=0 / B2_MAIN_BUILD_RC=0 /
    S1KV_MAIN3_BUILD_RC=0; q4lite attn_tests PASS 27/27 (A3_PLAN_TEST_RC=0,
    B2_ATTN_CFG_RC=0, B2_ATTN_BUILD_RC=0, B2_Q4_BUILD_RC=0); app/host vite-сборка
    10.61 с; cuda-сборки q4_lite BASE/NEW_BUILD_RC=0 (F:/tmp/build-s1kv-baseq4,
    F:/tmp/build-s1kv-mq4; RTX 3060 Ti sm_86, CUDA 13.3, MSVC + Ninja, Release);
    пересборка после fp8-фикса FP8FIX_BUILD_OK, OFF-путь эмпирически бит-в-бит
    (fx-logitsb-new-1 sha a477bc56… == logitsb-new-1); все оконные замеры сняты на
    post-fix exe sha256 c628726e….
  - Гейты: G4 decision pass (FAST_RUN_REPORT, 12 batch-записей, 32k); G5 REVIEW_REPORT
    CODE_APPROVED, C1–C10 true (ревизия ≠ автор; independent=false по разрешению
    хозяина); FULL_RUN_REPORT pass + metrics 160k/200k decision progress×2 (160k:
    ON-fp8 pp 996.0/tg 25.1 против OFF-fp16 pp 166.8/tg 22.1; 200k: pp 687.6/tg 20.1
    против 192.0/6.4 — OFF-рука в VRAM-overflow); INTEGRATION_REPORT
    INTEGRATION_APPROVED.
  - Совместимость с апстрим-сборкой: main-engine рука (engine/src/core, program,
    include/strata, sycl kv_q8.dp.cpp) — живой путь форка; q4lite-рука — мёртвый
    движок (апстрим 0.2.34 не собирает и не запускает strata-q4-lite, исходник
    сохранён) — правки там для паритета, на рантайм апстрима не влияют; app/host —
    форковый UI (дополнительное поле); патч самодостаточен, новых внешних зависимостей не
    добавляет; дефолт OFF (рекомендация, не принуждение) — апстрим может взять патч
    как opt-in либо не брать вовсе.
  - Риски для апстрима: (1) числа ON-fp8 не бит-в-бит с fp16-OFF (argmax 19=19,
    top10 10/10, abs_diff_mean 0.195/max 1.261, needle hit_full 3/3) — 8-битный класс
    KV допустим политикой точности хозяина, качество верифицировано needle-гейтом;
    (2) fp8-проводка фикс `2b33f470a` меняет ON-руку относительно pre-fix ветки —
    до фикса префилл писал INT8-коды при MIX=fp8, а attention читал E4M3 (дефект);
    OFF-путь бит-в-бит эмпирически; (3) при слиянии с апстримом (W13):
    engine/src/prefill/* и kv_q8.dp.cpp — форк-специфичные файлы, правило W13
    (сверка с версией апстрима при мерже) применяется; (4) UI-поле kv_policy живёт в
    форковом native-settings.mjs — в пакете апстрима отсутствует, поле не мигрирует.
- result: pass (проверка пройдена; PR — по решению хозяина)