# IMPL_PLAN

- implementation_algorithm: пять шагов, все под env `STRATA_NEMO_STAGE_V2` (строгое «1», дефолт OFF — путь
  байт-идентичен, ветка env до любой новой аллокации/enqueue):
  (a) `env.hpp`: `stage_v2_on()` — `getenv("STRATA_NEMO_STAGE_V2")` строгое «1», cached static, образец
  `prefetch_depth()` (env.hpp:27-33).
  (b) `stage.cu`: `slot_arm(s, job) -> bool` — non-blocking: под `copy_mu` проверка `job_cur[w] > job` у всех
  `kCopyWorkers`; не готов — false (без wait); готов — та же enqueue-последовательность, что в `slot_finish`
  (:98-102): `cudaStreamWaitEvent(st_copy, slots_free_ev)` → H2D `h_stage[k]→d_slots+s*slot_bytes` на `st_copy`
  → `cudaEventRecord(stage_ev[k])` → `cudaEventRecord(slot_ev[s])`; флаг `job_armed[job % kStageJobs] = 1`
  (защита от двойного enqueue). `slot_commit(s, job)` — если arm удался, только
  `cudaStreamWaitEvent(st, slot_ev[s], 0)` (ожидание на GPU-стороне, хост свободен); иначе фолбэк
  `slot_finish(s, job)` — прежний блокирующий путь без изменений. `slot_finish` НЕ переписывается:
  `expert_slot`/`moe_batch_old` (:30, :112) продолжают его использовать как есть.
  (c) `internal.hpp`: новые члены — `uint8_t job_armed[kStageJobs] = {}` (индекс job % kStageJobs, тот же
  window-допущение то же, что у `stage_jobs`), `int* d_route3 = nullptr` (один смежный device-буфер
  `3*pairs*sizeof(int)` при ON), `int* route_pack_pin = nullptr` (pinned `3*pairs*sizeof(int)` при ON,
  cudaMallocHost в batch_set), объявления `slot_arm`/`slot_commit` рядом с `slot_finish` (:324).
  (d) `prefill_moe.cu` `moe_batch`:
  - prefetch-цикл (:307-313): при ON — `round.begin(std::min(depth, ngroups))` один раз на вызов слоя;
    перед каждым `slot_publish` — `round.eligible()` (не eligible → publish пропускается, группа
    посериайно коммитится на потреблении); сразу после publish — попытка `slot_arm` (ранний H2D,
    DMA накладывается на compute предыдущих групп).
  - потребление (:330): при ON — `slot_commit(sl, g_job[gi])`; при OFF — `slot_finish` (без изменений).
  - H2-батч (:248-260): при ON — цикл сортировки (:251-257) пишет `lt/op/ip` в смещения
    `route_pack_pin` (`+0`, `+pairs`, `+2*pairs`) вместо трёх отдельных пинов; один
    `cudaMemcpyAsync(d_route3, route_pack_pin, 3*pairs*sizeof(int))`; указатели ядер локально из `pairs`:
    `k_gather_cols` (:265) получает `d_route3`, `k_moe_group_accum` (:367) — `d_route3 + 2*pairs`.
    При OFF — три H2D из трёх пинов, без изменений. `d_old_pos` не читается ни одним ядром
    (`k_group_rows_to_pairs` не вызывается — kernels_moe.cuh:73), upload сохраняется в обоих путях.
  (e) `init.cu` `batch_set`: при ON — один `cudaMalloc(3*pairs*sizeof(int)) → d_route3` вместо трёх
  аллокаций (:154-156 и :342-344), члены `d_list_tok`/`d_old_pos`/`d_inv_pair` — views
  (`base`, `base+pairs`, `base+2*pairs`) для диагностики; `route_pack_pin` — `cudaMallocHost`. Free-путь:
  `d_route3` отдельно, views не освобождаются (:72-74 остаются для OFF).
- algorithm_spec: algorithm.json
- algorithm_diagram: algorithm-flow.mmd
- code_parts: `engine/src/nemotron/gpu/env.hpp` (stage_v2_on), `engine/src/nemotron/gpu/internal.hpp`
  (job_armed, d_route3, route_pack_pin, объявления), `engine/src/nemotron/gpu/stage.cu` (slot_arm,
  slot_commit), `engine/src/nemotron/gpu/prefill_moe.cu` (Round в prefetch, slot_commit на потреблении,
  H2-батч), `engine/src/nemotron/gpu/init.cu` (batch_set: смежная аллокация + pinned pack, free).
  Не трогаются: `stage.cu` slot_reserve/slot_finish/expert_slot, `moe_batch_old`, LRU/slot_map, copy-workers
  (init.cu:379-398), q36_fa.cuh, q4lite.
- delegation: без делегирования — в сеансе A играет H (independent=false разрешено хозяином); review — N
  по ролям workflow.py (REVIEW_REPORT, C1-C10).
- risks: (1) порядок DMA: ранний H2D может перезаписать слот, который читают queued-ядра — guarded
  `slots_free_ev` (перезапись на слой: decode.cu:287, prefill.cu:108) и сохранённым ограничителем
  (:294-303, depth=0 при n_slots<n_exp); (2) wrap `job_armed`: окно publish→commit < kStageJobs=128 —
  то же допущение, на котором стоит текущее индексирование `stage_jobs`; (3) `Round.eligible()` режет
  coverage prefetch → больше фолбэков; регрессии против OFF нет (фолбэк = текущий путь); (4) H2-pack меняет
  device-раскладку (views) — ядра получают те же указатели и содержимое, gen-ids обязаны быть бит-идентичны;
  (5) `cudaEventQuery(slot_ev)` только после arm (event всегда записан до query); (6) profiling-счётчики
  (slot_host_ms и др.) копят фолбэки — на ON-пути они честно показывают остаток блокировок.