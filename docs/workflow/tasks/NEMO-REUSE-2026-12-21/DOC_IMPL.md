# DOC_IMPL — W11 NEMO-REUSE (device-снапшоты conv/ssm для мульти-диалога)

## Что сделано

HTTP-сервер nemotron (`strata.exe --http`) получает V2-резюме чата: кольцо из K=2 device-слотов,
каждый держит D2D-копию conv/ssm-состояния mamba-слоёв на границе пользовательского хода запроса
плюс id-строку этой границы (рендер до последнего user-turn). Новый запрос ищется по LCP: если
строка слота — точный префикс нового промпта (максимальный `pos` побеждает), состояние
восстанавливается D2D и перечитывается только хвост до границы и суффикс после неё; −1 = ни один
слот не подошёл — reset и полный перечит. Тумблер: `STRATA_NEMO_REUSE_V2=1` (строгое «1», по
умолчанию OFF — путь байт-идентичен прежнему); off-тумблер `STRATA_NEMOTRON_NO_REUSE` перекрывает V2.

## Отклонение от исходного дизайна (full-row → boundary)

TASK_IDEA описывал «строка слота = КОНЕЦ ВСЕГО прошлого запроса» (промпт + генерация) и zero-read
при полном совпадении. Первая реализация по этому плану дала reused=0 во всех HTTP-прогонах,
включая смежные ходы одного диалога (seq-режим), тогда как V1-путь (host-снапшот) на тех же
прогонах резюмит 28/26. Причина видна в коде форка: чат-шаблон `truncate_history_thinking`
(`http/chat.cpp`) переписывает assistant-контент истории, поэтому промпт следующего запроса НИКОГДА
не расширяет токены прошлого запроса за его последней user-границей — полная строка не может быть
префиксом нового промпта структурно, а zero-read мёртв (рендер всегда добавляет генссуффикс).
Решение: слот хранит состояние и строку на границе пользовательского хода (bound = LCP(prompt_pre,
prompt), где prompt_pre = encode(render_chat(msgs, false)) — тот же ориентир, что у V1-ветки).
Удалены: копия логитов, zero-read, `reuse_pick`, `gen_ids`, post-generation `save_chat_slot`.
Сохранение границы перенесено ДО читки генссуффикса (состояние должно стоять на bound).

## Файлы (8, +173/−8)

- `gpu/env.hpp` (+13/−2): `reuse_v2_on()` — cached static lambda, строгое сравнение со «1»
  (образец `stage_v2_on`); скобочная защита `(std::max)(0, …)` в `prefetch_depth`/`band_chunks`
  от windows-макроса `max` в TU `server.cpp` (C2589).
- `gpu/gpu.hpp` (+10): объявления `try_resume_chat` / `save_chat_slot` / `invalidate_reuse`
  с boundary-семантикой возврата (−1 = ни один слот не подошёл).
- `gpu/internal.hpp` (+17): `Impl::kReuseSlots = 2`, `struct ReuseSlot` (d_conv/d_ssm, row —
  строка границы, pos, seq, valid), поле `reuse_slots`, глобальный счётчик `seq`, `reuse_next`.
- `gpu/init.cu` (+26/−5): hoisted-расчёт `conv_state_per`/`ssm_state_per` до блока слотов;
  при V2 из VRAM-budget вычитается K·mamba_slot·(conv_per+ssm_per)·4 B (защита от
  oversubscription expert-слотов); аллокация d_conv/d_ssm слотов в mamba-блоке; cudaFree в
  деструкторе.
- `gpu/decode.cu` (+3): `++I.seq` в `reset()`, `step()`, `step_many()` — любое изменение
  состояния старит все слоты.
- `gpu/prefill.cu` (+1): `++I.seq` в конце `prefill_band()` (чанковый `prefill()` делегирует
  `step_many` — отдельный инкремент не нужен).
- `gpu/state.cu` (+72): helper `row_lcp`; `try_resume_chat` (выбор максимального `pos` при
  `row_lcp(prompt, S.row) == S.pos`, D2D-рестор при ушедшем seq с обновлением `S.seq`);
  `save_chat_slot` (слот по курсору `reuse_next`, sync, D2D live→slot, row/pos/seq);
  `invalidate_reuse(prompt, start)` (слот гаснет iff `S.pos > start && row_lcp(prompt, S.row) <
  S.pos` — его KV-префикс ниже start перезаписан чужими токенами).
- `http/server.cpp` (+31/−1): include `gpu/env.hpp`; V2-ветка запроса (bound → resume →
  хвост до границы → save_chat_slot → суффикс); `invalidate_reuse(prompt, reused)` после
  `emit_stats` в обеих ветках (stream и non-stream). Legacy V1-ветка и NO_REUSE-ветка не тронуты.

## Инварианты

- OFF-путь (`STRATA_NEMO_REUSE_V2` не задан) — байт-идентичен прежнему коду: все новые ветки
  под `reuse_v2_on()` / `reuse_slots.empty()`.
- Бит-идентичность генерации при resume: хвост читается тем же `step_many`, что и полный промпт
  (подтверждено: gen-ids ON==OFF на fast32k, 160k и 200k — sha-якоря W3 держатся).
- Freshness: любой `step`/`step_many`/`reset`/`prefill_band` двигает `seq`; D2D-рестор
  обновляет `S.seq = I.seq` (состояние слота снова живое).
- `reset()` KV не трогает — `invalidate_reuse` после генерации единственная защита общего
  KV-кэша от порчи между слотами; resumed-слот имеет `pos == start` и выживает автоматически.
- Физика KV-кэша: строки attention-KV позиционные и общие — полный перечит (start=0) перезаписывает
  строки [0..n) чужими токенами и физически убивает все чужие слоты ниже n. Чередующиеся диалоги
  (interleave) thrash-ятся в ЛЮБОЙ snapshot-схеме; кольцо K=2 помогает только когда запросы
  резюмят (частичная запись [reused..pos)). Это ограничение задокументировано честно.

## Сборка

`build_nemoruse.bat` (configure/build/nemo; vcvars64 VS18, nvcc cuda-13.3, арх. 86, флаги как у W3):
configure RC=0; `iq_kernels.cu` — отдельный прогон `build_iq.bat` (-j 1, ~522 с, впритык к окну
540 с); `strata.exe` слинкован, RC=0, 90 710 016 B (F:/tmp/build-nemoruse-1221); инкрементальная
пересборка после boundary-переработки — ~44 с (13 задач, без iq_kernels), RC=0.