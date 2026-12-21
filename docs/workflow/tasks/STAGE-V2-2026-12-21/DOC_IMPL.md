# DOC_IMPL — W3 «STAGE-V2» (non-blocking expert staging + packed grouping H2D)

- task: STAGE-V2-2026-12-21
- ветка: task/STAGE-V2-2026-12-21, база bc1483e972f81d89e213511c29f2da50e0bbdc5d (== main)
- файлы правки: `engine/src/nemotron/gpu/env.hpp` (+11/-0), `engine/src/nemotron/gpu/internal.hpp` (+11/-1),
  `engine/src/nemotron/gpu/stage.cu` (+38/-0), `engine/src/nemotron/gpu/prefill_moe.cu` (+34/-12),
  `engine/src/nemotron/gpu/init.cu` (+35/-10)
- дефолт: OFF (env `STRATA_NEMO_STAGE_V2` не задан или не строгое «1» — прежний блокирующий путь байт-в-байт база)
- сборка: `F:/tmp/build-stagev2-1221`, target `strata`, arch 86, nvcc 13.3, vcvars64, RC=0 (build.log сеанса)

## проблема

Два блокирующих места на GPU-пути nemotron MoE в prefill (`moe_batch`):

1. `slot_finish` (stage.cu) ждёт хостом всех четырёх staging-memcpy воркеров
   (`copy_cv.wait` по `job_cur[w] > job`), затем сам ставит H2D и stream-wait. При 5.35 МиБ на
   эксперта и depth-окне префилла хост-простой измерялся ~104–107 мс на батч против ~6 мс GPU-работы
   (профиль `STRATA_NEMOTRON_PROF_MOE=1`, счётчики `slot_host_ms`/`copy_wait_ms`).
2. Блок группировки (list_tok, old_pos, inv_pair) уезжает тремя отдельными H2D на слой
   (prefill_moe.cu:258-260) — три мелких enqueue вместо одного.

## решение (env `STRATA_NEMO_STAGE_V2=1`, cached static `stage_v2_on()`)

### (a) arm/commit вместо блокирующего finish

`slot_arm(s, job) -> bool` (stage.cu): не блокирует. Под `copy_mu` проверяет, что все
`kCopyWorkers` воркеров прошли этот job (`job_cur[w] > job`); воркеры отстают — возвращает false
без всякого wait. Готов — ставит ту же enqueue-последовательность, что и `slot_finish`:
`cudaStreamWaitEvent(st_copy, slots_free_ev)` → H2D `h_stage[k] → d_slots + s*slot_bytes` на
`st_copy` → `cudaEventRecord(stage_ev[k])` → `cudaEventRecord(slot_ev[s])`; флаг
`job_armed[job % kStageJobs] = 1` защищает от двойного enqueue при повторном commit.

`slot_commit(s, job)`: arm удался — только `cudaStreamWaitEvent(st, slot_ev[s], 0)` (ожидание на
GPU-стороне, хост свободен и продолжает enqueue следующего слоя); иначе — фолбэк `slot_finish(s, job)`,
прежний блокирующий путь без изменений. `slot_finish` не переписывается: `expert_slot`
(decode-путь) и `moe_batch_old` продолжают его использовать как есть.

`job_armed` сбрасывается в `slot_publish` под тем же `copy_mu` (ring-slot reuse: новый job на тот
же слог кольца стартует не-armed).

### Отклонение от IMPL_PLAN (задокументировано)

IMPL_PLAN п. (d) ставил попытку `slot_arm` сразу после `slot_publish` в prefetch-окне. Реализация
перенесла arm на потребление (`slot_commit`): сразу после publish воркеры только что получили job,
и `job_cur[w] > job` почти никогда не выполнено — arm всегда проваливался бы, добавляя лишь
лишний mutex-захват. На потреблении воркеры имели глубину группы GPU-времени на копирование, так
что arm там осмыслен; промах arm на потреблении покрывается фолбэком `slot_finish` (корректность и
производительность не хуже OFF-пути).

### (b) Round гейтит publish, serial-fallback через `g_pend`

При `v2 && depth > 0` на каждый вызов `moe_batch`: `round.begin(min(depth, ngroups))`
(live_cache.hpp:110-121 — spread-гейт: ранние визиты вероятностно отсеиваются через offset,
поздние проходят всегда; `left` не декрементируется). В prefetch-окне перед каждым
`slot_publish`: `round.eligible()` — не eligible и fresh → `g_pend[pf] = 1` (publish
пропущен). На потреблении: `g_pend[gi]` → serial `slot_publish` + `slot_finish` (блокирующий,
как в OFF-пути); иначе `g_job[gi] >= 0` → `slot_commit` (при ON) или `slot_finish` (при OFF).

Корректность: unpublished fresh-группа не может считаться hit (её нет в VRAM), поэтому serial
publish+finish на потреблении эквивалентен prefetch+commit по содержимому слота; Round лишь
сдвигает момент publish, чтобы H2D не накрывался на GPU-окно предыдущих групп.

### (c) Packed single H2D блока группировки

При ON сортировочный цикл пишет `lt/op/ip` в смещения одного pinned-буфера `route_pack_pin`
(`+0`, `+pairs`, `+2*pairs`; аллоцируется в `route_pins` под `stage_v2_on()`, размер
`want*3*sizeof(int)`), затем один `cudaMemcpyAsync(d_route3, route_pack_pin,
pairs*3*sizeof(int), H2D, st)`. Device-сторона: один `cudaMalloc(3*pairs*sizeof(int))` →
`d_route3` в `batch_set` (init.cu); члены `d_list_tok`/`d_old_pos`/`d_inv_pair` — views
(`base`, `base+pairs`, `base+2*pairs`). Ядра в ON получают `d_route3` (`k_gather_cols`) и
`d_route3 + 2*pairs` (`k_moe_group_accum`) с ТЕКУЩИМ `pairs`, а не views при `pairs_alloc`
(надёжнее при n < pairs_alloc). При OFF — три H2D из трёх пинов, без изменений.

`d_old_pos` — мёртвый upload (никем не читается: `k_group_rows_to_pairs` не вызывается);
сохраняется как есть в обоих путях.

Безопасность переиспользования `route_pack_pin` наследует аргумент существующих pin'ов
(prefill_moe.cu:246-247): `route_d2h` следующего слоя записывается на `st_route` после `route_ev`
(записанного на `st` после всех H2D предыдущего слоя), поэтому host-sync на `route_d2h`
гарантирует завершение in-flight H2D до перезаписи pack-буфера.

### (d) Free-guards (init.cu)

Деструктор и `batch_set` frees: при ON освобождается ТОЛЬКО база `d_route3`, views обнуляются
(`cudaFree` на view — ошибка); OFF-ветки с тремя прежними frees сохранены. `route_pack_pin`
освобождается в деструкторе.

## Границы и допущения

1. Порядок DMA: ранний H2D не может перезаписать слот, который читают queued-ядра, — guard
   `slots_free_ev` (запись на слой: decode.cu:287, prefill.cu:108) и существующий ограничитель
   depth (prefill_moe.cu:294-303, depth=0 при `n_slots < n_exp`).
2. Wrap `job_armed`: окно publish→commit < `kStageJobs`=128 — то же допущение, на котором стоит
   текущее индексирование `stage_jobs`; depth-окно префилла ≤ 62 jobs + serial pend — внутри.
3. Decode-путь (`Impl::moe`, decode.cu:94-153 со своим `slot_finish` :136), `moe_batch_old` и
   `expert_slot` V2 не трогает.
4. Профиль-счётчики (`slot_host_ms` и др.) на ON-пути копят фолбэки — честно показывают остаток
   блокировок; вывод «moe staging ms/batch» gated `STRATA_NEMOTRON_PROF_MOE=1` (prefill_moe.cu:438).
5. Env-гейт стоит до любой новой аллокации/enqueue: при OFF ни `d_route3`, ни `route_pack_pin`,
   ни `job_armed` не участвуют в пути (ветки `v2`/`stage_v2_on()` не выполняются).

## Итог

OFF-путь байт-идентичен базе (гейт fast 32k bit-exact); ON-путь убирает хост-блокировку staging
(arm/commit с фолбэком) и склеивает три H2D блока группировки в один. Ожидаемый эффект (план W3):
PP@200k +5–20%, TG +5–15%; проверяется гейтами прогонов после G3.