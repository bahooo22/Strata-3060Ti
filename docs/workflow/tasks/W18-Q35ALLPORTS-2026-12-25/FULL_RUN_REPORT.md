# FULL_RUN_REPORT

Тот же exe, что и в `FAST_RUN_REPORT.md` (`F:/tmp/build-w18/strata-q36.exe`, sha256
`091c45883f938491dac0237aebbe21a3e1b9950ff532885c0013ee254a5efd81`), та же модель и те же флаги
стенда; промпты склеены детерминированно из `prompt32k.txt` (`g4/prompt160k.txt` = 160000 id,
`g4/prompt200k.txt` = 192000 id), `--max-new 64`.

- 160k: result - decode 16.0 tok/s при `--kv-type fp8 --fdec 1`, генерация побитово совпала с
  базисом (`680bed1b736f3ebb4d80b13f9ec2b48817be0b4479a4a3319511e113b310ef14`);
  baseline - `--kv-type q4_0`, decode 13.1 tok/s, prefill 820.7 tok/s (у кандидата 821.0);
  decision - **progress** (+22.1 % decode при неизменном prefill и неизменной генерации).
  Профиль: `--ctx 163840 --super-chunk 8 --att-mb 256 --vram-reserve-mib 512`.
- 200k: result - **progress**, но окно пришлось перенести на `q4_0` KV. Причина: `fdec` вооружается
  и без fp8 - 32k-зонд `--kv-type q4_0 --fdec 1` на exe задачи дал `fdec_route=true` и
  decode 22.2 tok/s против 20.2-20.9 у `--fdec` не задан. Пара в профиле окна
  (`--ctx 200000 --vram-reserve-mib 16 --super-chunk 2 --att-mb 256`, промпт 192000 id, greedy,
  64 шага, съёмка 25.12 15:43-16:05 в тишине, `glm/2026-12-25_session/w18-200k/`):
  baseline `F:/tmp/build-base-fn/strata-q36.exe` (main `1ad0a16b6`) - decode 11.9 tok/s,
  prefill 601.0 tok/s, decode 5280.2 мс, wall 402.1 с; кандидат `F:/tmp/build-w18/strata-q36.exe`
  с `--fdec 1` - decode 17.7 tok/s, prefill 600.0 tok/s, decode 3559.1 мс, wall 403.1 с;
  генерация обеих сторон бит-в-бит `680bed1b736f3ebb4d80b13f9ec2b48817be0b4479a4a3319511e113b310ef14`
  (тот же якорь, что на 160k). Итог: `+48.7 %` decode при `-0.17 %` prefill и неизменной генерации.
- 200k на fp8 остаётся неизмеримым, и это ограничение карты, а не правки: `q4_0` при том же окне
  оставляет 1.56 GiB свободной VRAM и работает, `fp8` оставляет 0.71 GiB против 0.80 GiB, которые
  нужны паре staging-буферов, и дальше два исхода - предзаполнение падает до 54 tok/s
  (`--super-chunk 8`, прогон не укладывается ни в 500, ни в 800 с) либо движок умирает сразу после
  READY (`--super-chunk 2`, `--att-mb 128`): `cudaEventRecord(ev_used[b], st) failed: invalid
  resource handle` (`engine/src/qwen35/q36_engine.cu:4039`), потому что `stream_done()` не повторяет
  проверку `cst == nullptr`, которую `stream_take()` ставит на `:4026`, а события `ev_used` создаются
  только внутри `if (staging)` (`:5037`, `:5046`) - апстримский дефект (`54eb42a3f3` от 13.10),
  падение происходит и при `--fdec 0`, до первого decode-шага.
  Разбор и цифры: `glm/2026-12-25_session/w18-q35-ports/g4/200k-fp8-crash.md`.
- comparison_rule: только одноимённые окна и профили. Окно 160k сравнивается в профиле
  `q36-3060Ti-3060-fa-all` (резерв 512, super-chunk 8) - базис и кандидат в нём идентичны, кроме
  `--kv-type`/`--fdec`. Окно 200k описано профилем `q36-3060Ti-3060-fa-all-r16-sc2` (резерв 16,
  super-chunk 2): базис и кандидат сняты в одном профиле, отличия только в `--kv-type`/`--fdec`;
  попытки подобрать профиль, в котором fp8-сторона доживает до DONE, зафиксированы отдельными
  записями в `g4/full200k.jsonl` и `g4/full200k-r16.jsonl` и в сравнение не входят.
