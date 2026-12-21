# IMPL_PLAN NEMO-RESUME-2026-12-21

- автор: H
- base: `72660181b5cab123a39c1a27464fa34cdf105f17`
- ветка: `task/NEMO-RESUME-2026-12-21`

## Цель

Активировать V2-ветку resume (W11 NEMO-REUSE) в `--serve` режиме `engine/src/nemotron/serve/serve.cpp`.
Сейчас каждый GEN делает `fw.reset()` и полныйчтение промпта; при последовательных запросах с растущим
промптом (дописывается история чата) префикс промпта уже лежит в KV-состоянии, но не переиспользуется.

## Файл правки

- `engine/src/nemotron/serve/serve.cpp` (+25/-6, единственная правка задачи)

## Изменения

1. Include `gpu/env.hpp` — для `reuse_v2_on()`.
2. Перед циклом `getline`: состояние `std::vector<int32_t> prev_row` (последняя полная строка
   prompt + gen_ids) и флаг `reuse_v2 = (getenv("STRATA_NEMOTRON_NO_REUSE") == nullptr) && reuse_v2_on()`.
3. В блоке GEN вместо безусловного `fw.reset()`:
   - `reuse_v2 && !prev_row.empty()` → `fw.try_resume_chat(prompt)`;
     - `reused >= 0` →чтение хвоста `prompt[reused..]` через `step_many` (батчи по 8);
     - `reused < 0` → `fw.reset()`, полныйчтение промпта;
   - иначе (OFF или пустой prev_row) → `fw.reset()`, полныйчтение — байт-идентично старому поведению.
4. После генерации при `reuse_v2`: `full_row = prompt + gen_ids`, `fw.save_chat_slot(full_row, size)`,
   `prev_row = move(full_row)`.

## Отличия от server.cpp V2-ветки

- serve-протокол: raw token ids, нет chat template → граница user-хода не вычисляется через render_chat;
  решение: граница = конец всей строки (prompt + generated).
- `save_chat_slot` вызывается ПОСЛЕ генерации (в server.cpp — до читки генссуффикса), потому что в serve
  весь ответ генерится в этом же запросе.
- `invalidate_reuse` не вызывается: слот всегда перезаписывается на следующий GEN (кольцо K=2),
  KV-правок между слотами нет.
  **(Revision 2026-12-21: утверждение опровергнуто G5-ревью, C4 — stale-слот живёт один
  запрос, его KV портит полный перечит после провала resume; фикс `1a4bc1c62` добавил
  `fw.invalidate_reuse(prompt, reused)` перед `save_chat_slot`. См. DOC_IMPL
  «Фикс инвалидации».)**

## Ограничения

- `STRATA_NEMO_REUSE_V2=1` строгий, дефолт OFF.
- Off-тумблер `STRATA_NEMOTRON_NO_REUSE` перекрывает V2.
- OFF-путь (`reuse_v2 == false`) байт-идентичен прежнему поведению.
- Кольцо K=2 device-слотов (~93 МиБ/слот, из W11).

## Риски

- Риск регрессии OFF-пути: снят — ветка `else { fw.reset(); }` повторяет старый код дословно.
- Риск stale-slot при независимых промптах: `try_resume_chat` вернёт -1 (LCP=0 → reset), fallback.
  **(Revision 2026-12-21: неполон — не была названа порча KV у stale-слота; закрыт фиксом
  `1a4bc1c62`, проба расхождения `run_serve_divergence.py` ON==OFF.)**
- Риск утечки device-памяти: слоты перезаписываются `save_chat_slot`, кольцо K=2 из W11 не изменилось.

## Проверка

- Сборка (ninja, конфигурация W11: arch 86, nvcc 13.3, Release, PORTABLE=ON).
- Тест: мульти-ходовой чат через `--serve` с `STRATA_NEMO_REUSE_V2=1` — второй и третий GEN с растущим
  промптом должны дать `reused > 0` (экономия prompt_ms) и бит-идентичный вывод с OFF-прогоном.
- Прямой замер: prompt_ms ON vs OFF на промпте 200k с общим префиксом.