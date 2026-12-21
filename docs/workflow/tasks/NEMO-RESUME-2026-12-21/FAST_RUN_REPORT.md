# FAST_RUN_REPORT NEMO-RESUME-2026-12-21 (ревизия 2)

- автор: A
- гейт: G4 (fast 32k) — пересъёмка после фикса C4 `1a4bc1c62`
- exe: `F:/tmp/build-nemoruse14-1221/strata.exe` (финальный, сборка RC=0; конфигурация
  W11: Ninja Release arch 86, nvcc 13.3, MSVC 14.51, STRATA_ENABLE_CUDA=ON,
  NEMOTRON+NEMOCHONK ON, GEOMETRY=q4_lite, PORTABLE=ON, TESTS OFF)
- модель: ThinkingCap-Nemotron-3.5-Lightning-30B-A3B-abliterated.i1-IQ4_XS.gguf
- харнессы: `run_serve_reuse.py` (счастливый путь: GEN1 → GEN2 = GEN1-строка + gen_ids)
  и `run_serve_divergence.py` (проба расхождения: GEN2 с divergent-промптом, GEN3 =
  точное расширение сохранённой строки)
- данные: `_work_with_llm/glm/2026-12-21_session/nemo-resume-1221/fast32k-serve3/`
  и `.../divergence-probe/`

## Хронология дефектов (обе найдены и закрыты)

1. Сдвиг gen-ids на токен (ON GEN2 != OFF GEN2) — найден прогоном 1, закрыт коммитом
   `3fc61c3b1` (step последнего токена перед save_chat_slot при finish=="length").
2. Повреждённый resume через stale-слот (ON GEN3 != OFF GEN3 в пробе расхождения) —
   найден G5-ревью (C4), закрыт коммитом `1a4bc1c62` (invalidate_reuse перед save).
   Проба до фикса: ON резюмит слот с перезаписанными KV-строками (prompt_ms 169.1),
   GEN3 [1032,1010,1045,…] != OFF [1032,1049,1057,…].

## Прогон финальный (после обоих фиксов) — fast32k-serve3

ON x3 (`STRATA_NEMO_REUSE_V2=1`):
- GEN1: gen_sha256 `3e57d0a1…` во всех 3 прогонах, prompt_ms 531.2/498.2/486.7
- GEN2: gen_sha256 `6d9459cd…` во всех 3 прогонах, **prompt_ms [0.0, 0.0, 0.0]** —
  полное переиспользование (reused = 13, чтение 0 токенов)
- internal_bitexact: true

OFF x1 (без env):
- GEN1: gen_sha256 `3e57d0a1…`, prompt_ms 514.0
- GEN2: gen_sha256 `6d9459cd…`, prompt_ms 959.9 (полное чтение 13 токенов)

Паритет: ON GEN2 sha == OFF GEN2 sha == sha старого exe W11 (`6d9459cd…`).
Экономия prefill GEN2: 959.9 мс → 0.0 мс (100% при полном resume).

Проба расхождения (финальный exe, один день с OFF-рукой):
- GEN1 ON == OFF == [1010,1049,1057,1046,1032,1049,1032,1050]
- GEN2 ON == OFF == [1010,1045,1032,1049,1048,1046,1049,1046] ( divergent-промпт:
  resume проваливается, полный перечит в обеих руках)
- GEN3 ON == OFF == [1032,1049,1057,1046,1032,1049,1032,1050]; ON prompt_ms 1006.4 —
  чистый перечит (stale-слот R1 погашен инвалидацией на GEN2), экономии нет там, где
  она была бы порчей KV.

## Metrics

`fast32k-serve3/metrics-32k-rev2.json`: окно 32k, 3 прогона ON, decision **pass**,
internal_bitexact true, gen2_prompt_ms [0.0, 0.0, 0.0]. Перезажато в workflow state.

## Вердикт

G4 pass (ревизия 2): V2-ветка serve-протокола даёт reused > 0 при растущем промпте,
бит-идентичный OFF-вывод на обоих харнессах (счастливый путь и проба расхождения),
OFF-путь не тронут, stale-slot KV-порча исключена.