# DOC_IMPL NEMO-RESUME-2026-12-21

- автор: H
- коммиты кода: `cb6c0fbac` (база V2-ветки, +24/-2), `3fc61c3b1` (фикс паритета, +3/-0)
  и `1a4bc1c62` (фикс инвалидации KV, +3/-0); base `72660181b`
- PATCH: `docs/workflow/tasks/NEMO-RESUME-2026-12-21/PATCH.diff` (base..HEAD)

## Что сделано

`--serve` режим nemotron (`engine/src/nemotron/serve/serve.cpp`) активировал V2-ветку
resume из W11 NEMO-REUSE. До правки каждый GEN выполнял `fw.reset()` и полныйчтение
промпта; теперь при `STRATA_NEMO_REUSE_V2=1` каждый GEN сначала пытается
переиспользовать KV-состояние предыдущей полной строки.

## Механика (serve-адаптация V2)

1. **Граница.** server.cpp вычисляет границу user-хода через chat template
   (render_chat). serve-протокол работает с raw token ids — границы нет, поэтому
   границей выбрана конец всей строки: `full_row = prompt + gen_ids`.
2. **Состояние.** `prev_row` хранит последнюю полную строку; `reuse_v2` —
   `(getenv("STRATA_NEMOTRON_NO_REUSE") == nullptr) && reuse_v2_on()`.
3. **Resume.** При непустом `prev_row`: `try_resume_chat(prompt)` возвращает
   максимальный pos, при котором `row_lcp(prompt, slot_row) == pos`. Успех —
   читается только хвост `prompt[reused..]` батчами по 8. Провал (-1) —
   `fw.reset()` и полныйчтение.
4. **Save.** После генерации `save_chat_slot(full_row)` — device-слот кольца K=2
   (~93 МиБ/слот, механика W11) получает состояние на границе = конец строки.
   Перед save зовётся `invalidate_reuse(prompt, reused)` (порядок важен: после
   save новый слот сам подпадает под условие инвалидации и был бы убит).
5. **OFF-путь.** `reuse_v2 == false` — ветка `else { fw.reset(); }` повторяет
   старый код дословно; `save_chat_slot` не вызывается. Байт-идентичность.

## Отличия от server.cpp V2-ветки

| Аспект | server.cpp | serve.cpp (W14) |
|---|---|---|
| Граница | конец user-хода (chat template) | конец всей строки (raw ids) |
| save_chat_slot | до читки генссуффикса | после генерации |
| invalidate_reuse | да | да (после фикс-шага, до save; `1a4bc1c62`) |

## Проверка

- Сборка: конфигурация W11 (ninja, Release, arch 86, nvcc 13.3, MSVC 14.51,
  STRATA_ENABLE_CUDA=ON, NEMOTRON+NEMOCHONK ON, PORTABLE=ON).
- Функциональный тест: мульти-ходовой чат через `--serve`, GEN1 → GEN2 с
  промптом-расширением → ожидаем `reused > 0` (экономия prompt_ms) и
  бит-идентичный вывод с OFF-прогоном.
- Регресс OFF: прогон с `STRATA_NEMOTRON_NO_REUSE=1` — вывод идентичен
  прежнему.

## Фикс паритета (3fc61c3b1)

Прогон G4 выявил сдвиг gen-ids на один токен: ON GEN2 отличался от OFF GEN2
(ON[0] = последний токен GEN1, ON[1:] == OFF[:7]). Причина: при `finish ==
"length"` цикл генерации пропускает `fw.step` на последней итерации
(`k + 1 < max_new`), поэтому device-состояние отставало от сохраняемой строки
на один токен; `save_chat_slot` снимает живой снапшот (state.cu:83-98),
инвариант `state == row` нарушался. Фикс: `fw.step(gen_ids.back())` перед
`save_chat_slot` при `reuse_v2` и непустом `gen_ids`. При `finish == "stop"`
последний токен уже скормлен на предыдущей итерации — повторный step не
выполняется. После фикса ON GEN2 gen_sha256 == OFF GEN2 == sha старого exe W11.

## Фикс инвалидации (1a4bc1c62)

G5-ревью отклонило первый PATCH (C4): serve.cpp пишет KV-строки `[reused, pos)`
каждого запроса, но `invalidate_reuse` не звался ни в одной ветке. `fw.reset()`
KV не трогает (decode.cu:155-174), а стальной слот кольца K=2 (save на каждый
запрос) живёт ещё один запрос: после провала resume и полного перечита с нуля его
KV-строки перезаписаны расходящимися токенами при `valid=true`; точное расширение
этой строки позже резюмит поверх повреждённого KV. Эмпирика (проба
`run_serve_divergence.py`, до фикса): GEN3 ON != OFF (ON резюмит испорченный слот,
prompt_ms 169.1; OFF чистый перечит, 1003.5). Фикс: `fw.invalidate_reuse(prompt,
reused)` в блок `reuse_v2` — после фикс-шага последнего токена и до
`save_chat_slot` (формула W11: слот умирает при `S.pos > start && LCP < S.pos`;
resumed-слот с `pos == start` выживает). После фикса проба: GEN3 ON == OFF,
prompt_ms 1006.4 (чистый перечит — слот погашен на GEN2).

## Риски и остаток

- Независимые промпты (LCP < pos stale-слота): `try_resume_chat` вернёт -1 →
  reset → fallback, скорость как раньше; слот гасится инвалидацией, порча KV
  исключена (фикс `1a4bc1c62`).
- Память: +186 МиБ VRAM при K=2 (из W11), serve-режим не меняет бюджет.