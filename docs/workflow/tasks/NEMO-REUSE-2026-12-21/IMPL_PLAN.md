# IMPL_PLAN NEMO-REUSE-2026-12-21

- implementation_algorithm: шесть шагов, все новые пути под env `STRATA_NEMO_REUSE_V2` (строгое
  «1», дефолт OFF — путь байт-идентичен; ветка env до любой новой аллокации/enqueue):
  (a) `env.hpp`: `reuse_v2_on()` — `getenv("STRATA_NEMO_REUSE_V2")` строгое «1», cached static,
  образец `stage_v2_on()` (W3, env.hpp:46-53).
  (b) `internal.hpp`: `struct ReuseSlot { float* d_conv = nullptr; float* d_ssm = nullptr;
  std::vector<int32_t> row; int64_t pos = 0; std::vector<float> logits; int64_t seq = -1;
  bool valid = false; };` — кольцо `std::vector<ReuseSlot> reuse_slots` на `Impl::kReuseSlots = 2`
  (константа; double-buffer по плану), курсор `reuse_next` (куда писать следующий save),
  `reuse_pick` (слот, от которого резюме этот запрос; invalidate его пропускает); `int64_t seq = 0` —
  глобальный счётчик шагов движка (инкремент в `step`/`step_many`/`prefill_band`/`reset` и после
  D2D-рестора — слот свеж, только если `slot.seq == seq`); объявления новых методов рядом
  `save_prefix_snapshot`/`try_resume_prefix` (gpu.hpp:34,36 — не трогаются, OFF-путь и
  SPLIT_AT-диагностика main.cpp:96 идут как сегодня).
  (c) `init.cu`: при V2=1 — аллокация K device-буферов conv/ssm
  (`mamba_slot × (conv_state_per + ssm_state_per) × 4 B` каждый ≈ 93 МиБ; ThinkingCap:
  45 mamba-слоёв × (18432 + 524288) float), в том же месте где `d_conv_st`/`d_ssm_st`
  (:437-453); free — в деструкторе/переинициализации рядом с `d_conv_st` (:55-56). Host
  `snap_conv`/`snap_ssm` НЕ удаляются: остаются для OFF-пути.
  (d) `state.cu` — два новых метода (V2-ветка внутри, OFF не трогает существующие):
  - `int64_t try_resume_chat(const std::vector<int32_t>& prompt)`: LCP(prompt, slot.row) по
    валидным слотам (host, int32-строки); лучший слот с `slot.pos == LCP` (строка слота —
    полный префикс нового промпта): (i) `prompt.size() == slot.pos && slot.seq == I.seq` —
    BCOK-читка-ноль: `logits_ = slot.logits` (host copy), `pos_ = I.pos = slot.pos`, вернуть
    `prompt.size()`; (ii) иначе — D2D restore conv+ssm из слот-буферов в live `d_conv_st`/
    `d_ssm_st`, `pos_ = I.pos = slot.pos`, вернуть `slot.pos`; ни один слот не подошёл —
    вернуть −1 (полный перечит). LCP-сравнение заменяет `memcmp` всего префикса (план :130).
  - `void save_chat_slot(const int32_t* ids, int64_t n)`: слот кольца по курсору `reuse_next` —
    D2D live→слот (conv+ssm), `row = ids[0..n)`, `pos = n`, `logits = logits_` (копия,
    n_vocab × 4 B ≈ 0.5 МиБ), `seq = I.seq`, `valid = true`. Точка сохранения = конец всего
    запроса (промпт + генерация) — чат-семантика q4lite (план :127).
  - `void invalidate_reuse(prompt, start, end)` — сервер зовёт ПОСЛЕ генерации: запрос записал
    KV-строки [start, end), где start = reused, end = fw.pos(). Валидный слот k ≠ `reuse_pick`
    гаснет, iff `slot.pos > start && LCP(prompt, row_k) < end` — его строка пересекает интервал
    записи и расходится с промптом до его конца (перезапись положила чужие токены туда, где живёт
    его KV-префикс). Слоты с `LCP ≥ end` (общий префикс — те же токены — тот же KV) и выбранный
    слот (его строка заканчивается на start) выживают. `reset()` KV не трогает (decode.cu:155-173) —
    это единственная защита общего KV-кэша от порчи между слотами.
  (e) `http/server.cpp` :210-252 — ветка V2 (при `reuse_on && reuse_v2_on()`):
  `resize_batch(http_batch)` → `reused = try_resume_chat(prompt)`; −1 → `reset()` + чтение всего
  промпта (`reused = 0`); ≥0 и `< prompt.size()` → `step_many(prompt + reused, n − reused)`;
  `== prompt.size()` → ноль-чтение, ничего не читается (логиты уже в `logits_`). Генерация как
  сегодня; stream-ветка дополнительно собирает `gen_ids` (новый вектор, `best` после `++n_gen`).
  После `emit_stats` (статистика не включает сохранение) — `invalidate_reuse(prompt, reused,
  fw.pos())` и `save_chat_slot`: строка = prompt + gen; stream — полная строка (каждый
  сгенерированный токен простепан, pos = n_prompt + n_gen); не-stream: «stop» — полная строка
  (последний запушенный токен простепан), «length» — строка−1 (последний токен не простепан,
  guard `i + 1 < max_tokens`). Engine-строка `prompt N tokens = X reused + Y read …` (:251) и
  RESUME-отчёт server.py:639/1870 — формат не меняется, X становится больше (точка resume = конец
  прошлого запроса; при zero-read X = n_prompt, Y = 0).
  (f) OFF-путь: `save_prefix_snapshot`/`try_resume_prefix`, граница «промпт без генссуффикса»,
  host-снапшоты, `memcmp` — без изменений; `STRATA_NEMOTRON_NO_REUSE` (:210) перекрывает V2
  как и сегодня.
  Гейты (план :131): fast 32k ≥3 OFF bit-exact (якорь da2814…); reuse-позитив ≥2 диалога
  (RESUME-отчёт); TG@200k ON vs OFF; host-RAM до/после; full 160k/200k ON vs OFF same-day.

- algorithm_spec: algorithm.json
- algorithm_diagram: algorithm-flow.mmd

- code_parts: `engine/src/nemotron/gpu/env.hpp` (reuse_v2_on), `internal.hpp` (ReuseSlot,
  reuse_slots, seq, объявления), `init.cu` (аллокация/free K device-снапшотов при V2),
  `state.cu` (try_resume_chat, save_chat_slot, invalidate_reuse; seq-инкременты),
  `decode.cu`/`prefill.cu` (seq++ в step/step_many/prefill/reset — по одному месту на метод),
  `http/server.cpp` (V2-ветка запроса + коллекция gen-ids + save_chat_slot). Не трогаются:
  OFF-путь state.cu/server.cpp, SPLIT_AT-диагностика, q4lite, q36, MoE-стейджинг (W3).
- delegation: без делегирования — в сеансе A играет H (independent=false разрешено хозяином);
  review — N по ролям workflow.py (REVIEW_REPORT, C1-C10).
- risks: (1) KV-порча при мульти слотах — закрыта правилом инвалидации (d): любой запрос,
  перечитавший строку дальше точки расхождения чужого слота, гасит этот слот; over-invalidation
  только теряет возможность resume, не ломает вывод; (2) freshness логитов/состояния — seq-
  счётчик: ноль-чтение только при `slot.seq == I.seq`, иначе D2D restore; (3) VRAM: K×≈93 МиБ
  device-буферов только при V2=1; на 200k free at init ≈1.7–2 ГиБ — помещается (гейт TG@200k
  ON vs OFF + vram_report); (4) строки слотов на host: ≤ max_ctx × 4 B ≈ 0.8 МиБ на слот +
  логиты ≈0.5 МиБ — приток host-RAM минимален против −93 МиБ снапшота; (5) порядок D2D restore
  и последующих чтений: restore на том же `I.st`, что и чтения промпта — порядок гарантирован
  очередностью стрима; (6) OFF-путь и SPLIT_AT не меняются — бит-идентичность дефолта.

## Revision 2026-12-21 (после эмпирики G5, full-row → boundary)

Первая реализация шагов (b)/(d)/(e) по этому плану дала reused=0 во всех HTTP-прогонах,
включая смежные ходы одного диалога (seq-режим: ON 0/0/0/0/0, тогда как OFF-путь V1 на тех же
прогонах резюмит 28/26). Причина — в коде форка: чат-шаблон `truncate_history_thinking`
(`http/chat.cpp:9-35`) переписывает assistant-контент истории, поэтому промпт следующего запроса
структурно никогда не расширяет токены прошлого запроса за его последней user-границей: полная
строка слота (промпт + генерация) не может быть точным префиксом нового промпта, и zero-read
(логиты) мёртв — рендер всегда добавляет генссуффикс. Плановая точка сохранения «конец всего
запроса» заменена на границу пользовательского хода (bound = LCP(prompt_pre, prompt), prompt_pre =
encode(render_chat(msgs, false)) — тот же ориентир, что у V1-ветки server.cpp):

- `ReuseSlot`: удалены поля `logits` и `reuse_pick`; `row` = строка границы (ids[0..bound)).
- `save_chat_slot(ids, bound)` зовётся ДО читки генссуффикса (состояние должно стоять на bound);
  post-generation сохранение и коллекция `gen_ids` удалены.
- `try_resume_chat`: выбор максимального `pos` при `row_lcp(prompt, S.row) == S.pos`; zero-read
  удалён; −1 = reset + полный перечит.
- `invalidate_reuse(prompt, start)`: слот гаснет iff `S.pos > start && row_lcp(prompt, S.row) <
  S.pos` (end не нужен); resumed-слот имеет pos == start и выживает автоматически.
- Финальный diff (8 файлов, +173/−8) — в PATCH.diff; описание — в DOC_IMPL.md.

Эмпирический итог на финальном бинарнике (G5-харнесс run_chat_reuse.py): ON-seq
{A1:0, A2:28, B1:0, B2:26, A3:0} — паритет с OFF-seq; interleave 0/0 в обеих руках (физика
общих позиционных KV-строк: чередующиеся диалоги thrash-ят слоты в любой snapshot-схеме —
ограничение честно задокументировано в DOC_IMPL.md). Бит-идентичность генерации держится:
fast32k якорь da2814…, 160k b1f6230d…, 200k 1d2f3f32… (FULL_RUN_REPORT.md).