# REVIEW_REPORT NEMO-REUSE-2026-12-21 (ревизия 2: boundary-переработка)

- reviewer: 9ba7a8a6-9973-4bce-8a66-93acde030932 (N; `independent: false` — разрешение
  хозяина, все роли в одном сеансе; self-approval заменён машинным гейтом workflow.py:
  reviewer != codeAuthor b8bd12b8-6374-404d-a27b-d1937edfbc11)
- reviewed: PATCH.diff (343 строки, 8 файлов: `gpu/decode.cu` +3, `gpu/env.hpp` +13/-2,
  `gpu/gpu.hpp` +10, `gpu/init.cu` +26/-5, `gpu/internal.hpp` +17, `gpu/prefill.cu` +1,
  `gpu/state.cu` +72, `http/server.cpp` +31/-1; суммарно +173/-8; sha256 c9bef9d6…) +
  DOC_IMPL.md (1703602a…) + IMPL_PLAN.md с revision-заметкой (8aaca41f…) +
  FAST_RUN_REPORT.md (93e62367…) + metrics.json (32k pass, 160k/200k progress)
- предмет ревизии: первая запись этого отчёта была по full-row-дизайну (sha 2ab9ccdc…,
  +193/-8). Эмпирика G5 убила его: чат-шаблон форка `truncate_history_thinking`
  (`http/chat.cpp:9-35`) переписывает assistant-контент истории, поэтому промпт следующего
  запроса структурно никогда не расширяет токены прошлого за его последней user-границей —
  полная строка слота не может быть префиксом нового промпта, zero-read мёртв (рендер всегда
  добавляет генссуффикс). Подтверждение: ON-seq reused=0/0/0/0/0 при OFF-seq (V1) 28/26 на
  тех же прогонах, тексты генерации идентичны. Реализация переработана на boundary-junction;
  ниже ревизия именно финального диффа.
- C1..C10: true
  - C1 идея и границы соответствуют TASK_IDEA с задокументированным отклонением: кольцо K=2
    device-слотов conv/ssm (D2D, без host-снапшота) — ядро идеи сохранено; точка сохранения
    «конец всего запроса» заменена на границу пользовательского хода (bound = LCP(prompt_pre,
    prompt), prompt_pre = encode(render_chat(msgs, false))) — отклонение с обоснованием и
    эмпирическими данными в IMPL_PLAN (Revision 2026-12-21) и DOC_IMPL; env
    `STRATA_NEMO_REUSE_V2=1` строгое, дефолт OFF; off-тумблер `STRATA_NEMOTRON_NO_REUSE`
    перекрывает V2 (`server.cpp:211-212`); legacy V1-ветка и NO_REUSE-ветка не тронуты — да.
  - C2 SRP/структура: три метода (`state.cu:41-111`) изолированы рядом с прежним
    prefix-снапшотом; helper `row_lcp` в anonymous namespace; `ReuseSlot` (d_conv/d_ssm, row,
    pos, seq, valid — `internal.hpp:214-221`) без логитов/reuse_pick (удалены вместе с
    zero-read); аллокация слотов (`init.cu:467-475`) и cudaFree в деструкторе парны;
    hoisted `conv_state_per`/`ssm_state_per` до блока слотов устранил дублирующий расчёт — да.
  - C3 эквивалентность дефолта: OFF-путь бит-в-бит — все новые ветки под `reuse_v2_on()` /
    `reuse_slots.empty()`; fast-32k OFF×3 = ON×3 = якорь
    `da2814149402d02a0fc4a998ed145998ac929a591a34e993fc291bad90042e02` (6/6 rc=0 на финальном
    бинарнике, sha совпадает с гейтами W1/W3); full-окна gen-ids == якоря W3 (160k b1f6230d…,
    200k 1d2f3f32…); `(std::max)`-скобки в `env.hpp` — чистая защита от windows-макроса — да.
  - C4 память/гонки: D2D-копии (save и restore) на общем stream `I.st` — порядок с чтениями
    промпта гарантирован очередностью стрима; `save_chat_slot` перед копированием делает
    `I.sync()`; freshness через глобальный `seq` (инкременты в reset/step/step_many/prefill_band;
    D2D-рестор обновляет `S.seq`); save точки границы зовётся ДО читки генссуффикса — состояние
    стоит ровно на bound (раньше — после генерации, когда состояние уже ушло вперёд: дефект
    первой записи); `invalidate_reuse(prompt, start)` гасит слот iff `S.pos > start && LCP <
    S.pos` — его KV-префикс ниже start перезаписан расходящимися токенами; resumed-слот имеет
    pos == start и выживает автоматически (поле reuse_pick и его исключение удалены — формула
    самодостаточна); interleave-thrash (полный перечит start=0 убивает чужие слоты ниже n) —
    физика общих позиционных KV-строк, задокументирована как ограничение, не дефект — да.
  - C5 тесты: юнит-тестов нет (уровень CUDA-runtime/http-сервера, покрытие рантайм-гейтами);
    fast-32k 6/6 rc=0 bit-exact; ON-рука подтвердила V2-аллокацию на CLI-пути (slots 499 vs
    517, dense/kv идентичны, oversubscription нет); позитив resume/KV-инвалидации — G5-харнесс
    `run_chat_reuse.py` поверх `strata.exe --http`: ON-seq {A1:0, A2:28, B1:0, B2:26, A3:0} ==
    OFF-seq (parity), ON-interleave == OFF-interleave (0/0), все тексты генерации идентичны по
    sha в обеих руках — да.
  - C6 регрессия LLM: качественной регрессии нет (bit-exact везде, где мерено: 32k-якорь,
    160k/200k gen-ids, harness-тексты); производительность на CLI-пути нейтральна (pp 1279-1286
    обеих рук, в шуме; full: pp −0.2% шум, TG 0.08/0.04 нейтральна); выигрыш волны — ось
    host-RAM/device-снапшоты и wall-clock resume на смежных ходах мульти-диалога (28/26 против
    0 при полном перечите); ожидавшийся TG@200k +0–3% НЕ подтвердился (CLI-путь resume не
    активирует; гипотеза опровергнута замерами — принятый остаток по прецеденту W3/W4/W12) — да.
  - C7 артефакты/отчёты: TASK_IDEA, IDEA, IDEA_DIAGRAM, ALGORITHM+ALGORITHM_DIAGRAM (гейты
    G1–G2, не менялись), IMPL_PLAN (revision-заметка, re-record 8aaca41f…), PATCH (re-record
    c9bef9d6…), DOC_IMPL (переписан под boundary-семантику, re-record 1703602a…),
    FAST_RUN_REPORT (новые числа финального бинарника, re-record 93e62367…), metrics.json
    (32k pass 6 прогонов; 160k/200k ровно по 1 прогону, baseline OFF, decision progress в
    обоих; validate_full_metrics OK) — записаны, sha в events.jsonl; файлы, изменённые после
    record, перезажены — да.
  - C8 безопасность: входы — `std::getenv("STRATA_NEMO_REUSE_V2")` со строгим strcmp и
    существующие HTTP-эндпоинты; новых файловых/сетевого/argv-входов нет; host-строки слотов
    ограничены размерами запроса (≤ bound × 4 B × K, теперь без логитов ≈0.5 МиБ/слот);
    секретов и внешних путей в диффе нет — да.
  - C9 риски описаны (IMPL_PLAN.risks + revision + DOC_IMPL «Инварианты»): KV-порча между
    слотами закрыта invalidate_reuse; устаревшее состояние — seq-механизм; VRAM-цена K×≈96 МиБ
    вычтена из budget до расчёта слотов (−18 slots_init, −17 slots_decode замерено на 160k/200k);
    порядок D2D на I.st; OFF-путь байт-идентичен; interleave-thrash задокументирован как
    честное ограничение схемы (кольцо K=2 помогает только при резюме/частичной записи);
    хвостовое ограничение — пул expert-слотов у ON-руки уже, но hits/misses в полных прогонах
    идентичны (1163/57449, 1416/71301) — да.
  - C10 совместимость с апстримом: nemotron GPU/HTTP-путь — специфика форка; правки
    самодостаточны (env + структура слотов + три метода + ветка сервера), новых зависимостей и
    внешних интерфейсов не добавляют; дефолт байт-идентичен — риск для апстрим-сборки нулевой — да.
- rejection_code: none
- verdict: CODE_APPROVED