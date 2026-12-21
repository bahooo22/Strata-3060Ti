# UPSTREAM_PR_CHECK NEMO-REUSE-2026-12-21

Проверка пригодности патча для апстрима (PR пока не открыт: push/PR — по решению хозяина,
разрешение серии).

- requirements_checked:
  - Область: `engine/src/nemotron/gpu/env.hpp` (+13/-2: `reuse_v2_on()` — getenv строгое "1",
    `(std::max)`-скобки от windows-макроса C2589), `gpu/gpu.hpp` (+10: объявления трёх методов),
    `gpu/internal.hpp` (+17: `kReuseSlots`, `struct ReuseSlot`, поля кольца/seq),
    `gpu/init.cu` (+26/-5: hoisted conv/ssm-формы, вычитание кольца из VRAM-budget, аллокация
    d_conv/d_ssm слотов, cudaFree в деструкторе), `gpu/state.cu` (+72: `row_lcp`,
    `try_resume_chat`, `save_chat_slot`, `invalidate_reuse`), `gpu/decode.cu` (+3) и
    `gpu/prefill.cu` (+1: `++seq` в reset/step/step_many/prefill_band), `http/server.cpp`
    (+31/-1: V2-ветка запроса + invalidate после emit_stats). Суммарно +173/-8, 8 файлов.
  - Нейтральность дефолта: `reuse_v2_on()` — static-local getenv со строгим `strcmp(s,"1")`
    (образец W3 `stage_v2_on`); OFF-путь — прежний host-снапшот V1 в else-ветках всех точек
    переключения. Доказано бит-в-бит: fast-32k gen_sha256 `da2814…` (6/6 == якорь W1/W3),
    full-окна gen-ids идентичны (160k `b1f6230d…`, 200k `1d2f3f32…` == якоря W3), harness-
    тексты идентичны, gpu stats (hits/misses) идентичны между руками.
  - Доказательства: cuda-сборка RC=0 (один exe на обе руки, same-day 21.12,
    F:/tmp/build-nemoruse-1221, 90 710 016 B); инкрементальная пересборка после
    boundary-переработки ~44 с RC=0; cmake-cpu — «not run» (патч только в TU nemotron/gpu и
    nemotron/http, CPU-срез их не компилирует); hip-configure — «not run» (HIP root отсутствует,
    прецедент W1/W2/W3/W4).
  - Совместимость с апстрим-сборкой: nemotron GPU/HTTP-путь — специфика форка (движок
    nemotron_h_moe в strata.exe); правки самодостаточны (env + структура слотов + три метода +
    ветка сервера), новых зависимостей и внешних интерфейсов не добавляют; env OFF по умолчанию
    — апстрим может взять патч как opt-in либо не брать вовсе.
  - Риски для апстрима: ожидавшийся TG@200k +0–3% не реализовался (CLI-путь resume не
    активирует) — принятый остаток волны, задокументирован в FULL_RUN_REPORT/REVIEW_REPORT
    C6; interleave-thrash — ограничение общих позиционных KV-строк (физика, не дефект),
    задокументировано в DOC_IMPL «Инварианты»; VRAM-цена кольца ~96 МиБ вычтена из budget
    (slots −18/−17 замерено); V2-ветка server.cpp опирается на существующий `render_chat`
    (нового не добавляет) — при слиянии с апстрим-шаблоном чата сверить
    `truncate_history_thinking` (именно он сделал full-row junction мёртвым; boundary-формула
    к нему устойчива).
- result: pass (проверка пройдена; PR — по решению хозяина)