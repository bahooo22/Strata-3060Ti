# TASK_IDEA STAGE-V2-2026-12-21

- goal: убрать блокирующий хост-стейджинг nemotron MoE. Сейчас `slot_finish` (engine/src/nemotron/gpu/stage.cu:84-106)
  блокирует хост на `copy_cv.wait` по всем четырём memcpy-воркерам прежде, чем ставить H2D: профиль даёт
  `slot_host_ms` ~104–107 мс/батч против ~6 мс GPU — хост-копия (5.35 МиБ на эксперт через pinned-кольцо) —
  бутылочное горлышко, GPU простаивает, пока хост копирует. Второе: три мелких H2D на слой
  (prefill_moe.cu:258-260 — `list_tok`/`old_pos`/`inv_pair`, по `pairs*4` байт каждый) идут отдельными
  передачами. Волна W3 «STAGE-V2» плана serene-delta-moorhen (ревизия 7, строка 111).
- idea_algorithm: arm/commit по образцу promo-ring q4lite (engine/src/q4lite/q4_elastic.cu:732-919: состояния
  через `cudaEventQuery`, при NotReady — возврат со старой картой, ноль блокировок): `slot_finish` делится на
  `slot_arm` (если `job_cur[w] > job` у всех 4 воркеров — non-blocking проверка под `copy_mu` — H2D
  enqueue'ится на `st_copy` с `cudaStreamWaitEvent(st_copy, slots_free_ev)` и записью `stage_ev[k]`/`slot_ev[s]`)
  и `slot_commit` (poll `slot_ev[s]` через `cudaEventQuery`: готов — `cudaStreamWaitEvent(st, slot_ev[s])`,
  ожидание уходит на GPU-сторону и хост свободен; не готов — фолбэк на прежний блокирующий путь, семантика
  и вывод сохраняются). Кольцо `Round` (internal.hpp:139, core live_cache.hpp:110-121) заселяется в цикле
  prefetch (`begin(budget)`/`eligible()`) — раздаёт copy-возможности по слоям. H2: упаковка трёх int-массивов
  в один packed pinned буфер → один H2D в смежный device-буфер (члены `d_list_tok`/`d_old_pos`/`d_inv_pair`
  становятся views внутри одной аллокации). Ограничитель prefill_moe.cu:294-303 (prefetch_depth, kStage-2,
  n_slots<n_exp → depth=0) НЕ снимается. Env `STRATA_NEMO_STAGE_V2` (строгое сравнение «1»), дефолт OFF —
  путь OFF байт-в-байт прежний (ветка до любой новой аллокации/enqueue).
- idea_diagram: idea-flow.mmd
- constraints: дефолт байт-идентичен (OFF == текущее поведение, gen-ids sha256 совпадают); ограничитель
  :294-303 сохраняется; copy-workers, кольцо kStage=64 / kStageJobs=128 и LRU slot_reserve не меняются;
  новых зависимостей нет; правки только в nemotron gpu (stage.cu, internal.hpp, env.hpp, prefill_moe.cu,
  init.cu); близнец q36_fa.cuh и q4lite не трогаются; `d_old_pos` не читается ни одним ядром
  (k_group_rows_to_pairs не вызывается) — upload сохраняется как есть, чтобы OFF-путь не менялся.
- expected_effect: PP@200k +5–20%, TG +5–15% (главный рычаг плана, строка 159); снижение `slot_host_ms`
  в профиле STRATA_NEMOTRON_PROF_MOE; delta-логиты и gen-ids ON vs OFF идентичны; H2-батч <1% отдельно.
- base_sha: `bc1483e972f81d89e213511c29f2da50e0bbdc5d`
- branch: `task/STAGE-V2-2026-12-21`