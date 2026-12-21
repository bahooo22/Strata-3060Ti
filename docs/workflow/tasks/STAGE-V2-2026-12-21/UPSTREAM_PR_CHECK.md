# UPSTREAM_PR_CHECK STAGE-V2-2026-12-21

Проверка пригодности патча для апстрима (PR пока не открыт: push/PR — по решению хозяина,
разрешение серии).

- Область: `engine/src/nemotron/gpu/env.hpp` (+11/-0: `stage_v2_on()` — getenv строгое "1"),
  `init.cu` (+35/-10: packed `d_route3` с view'ами `d_list_tok`/`d_old_pos`/`d_inv_pair`,
  free-guard'ы в деструкторе и batch_set, `route_pack_pin` в pin-realloc),
  `internal.hpp` (+11/-1: поля `d_route3`, `route_pack_pin`, `job_armed[kStageJobs]`,
  объявления `slot_arm`/`slot_commit`), `prefill_moe.cu` (+34/-12: packed single H2D
  блока группировки, `Round`/`g_pend`-гейт publish, arm/commit на точке потребления,
  `k_gather_cols`/`k_moe_group_accum` читают `d_route3+офсет` под v2), `stage.cu`
  (+38/-0: `slot_arm`/`slot_commit` с фолбэком на прежний `slot_finish`, обнуление
  `job_armed` в `slot_publish`). Суммарно +129/-23, 5 файлов.
- Нейтральность дефолта: `stage_v2_on()` — static-local getenv со строгим `strcmp(s,"1")`
  (образец W4 `prefill_layers.cu`); OFF-путь — прежний код в else-ветках всех трёх точек
  переключения. Доказано бит-в-бит: fast-32k gen_sha256 `da2814…` (6/6, == якорь W1),
  full-окна gen-ids идентичны (160k `b1f6230d…`, 200k `1d2f3f32…`), needle 6/6 == W4-off,
  gpu stats идентичны между руками.
- Доказательства: cuda-сборка BUILD_RC=0 (один exe на обе руки, same-day 21.12,
  F:/tmp/build-stagev2-1221); профиль PROF_MOE: slot_host −2.5…−6.4% мс/батч, copy_wait
  −5…−10 мс в устойчивых окнах, h2d 0.64–0.65 GB/батч обеих рук; full 160k (+0.4%) и
  200k (−0.2%) same-day — нейтрально; cmake-cpu — «not run» (патч только в TU nemotron/gpu,
  CPU-срез их не компилирует: единственный файл вне gpu/, включающий «internal.hpp», —
  `src/quant/act_ref.cpp` со своим локальным `src/quant/internal.hpp`); hip-configure —
  «not run» (HIP root отсутствует, прецедент W1/W2/W4).
- Совместимость с апстрим-сборкой: nemotron GPU-путь — специфика форка (движок nemotron_h_moe
  в strata.exe); правки самодостаточны (env + два новых метода Impl + packed-буфер), новых
  зависимостей и внешних интерфейсов не добавляют; env OFF по умолчанию — апстрим может взять
  патч как opt-in либо не брать вовсе.
- Риски для апстрима: ожидаемый speedup не реализовался (нейтрально в шуме) — принятый
  остаток волны, задокументирован в FULL_RUN_REPORT/REVIEW_REPORT C6/C9; arm срабатывает
  редко (воркеры отстают на момент потребления) — fallback `slot_finish` сохраняет прежнюю
  семантику; память: `d_route3` — тот же объём (3×pairs×sizeof(int)), освобождается базой
  одна; W11 «NEMO-REUSE» по плану строится поверх этого стейджинга.

status: pass (проверка пройдена; PR — по решению хозяина)