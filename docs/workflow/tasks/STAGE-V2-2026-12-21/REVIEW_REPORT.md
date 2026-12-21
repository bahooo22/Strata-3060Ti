# REVIEW_REPORT STAGE-V2-2026-12-21

- reviewer: 9ba7a8a6-9973-4bce-8a66-93acde030932 (N; `independent: false` — разрешение
  хозяина, все роли в одном сеансе; self-approval заменён машинным гейтом workflow.py:
  reviewer != codeAuthor b8bd12b8-6374-404d-a27b-d1937edfbc11)
- reviewed: PATCH.diff (328 строк, 5 файлов: `engine/src/nemotron/gpu/env.hpp` +11/-0,
  `init.cu` +35/-10, `internal.hpp` +11/-1, `prefill_moe.cu` +34/-12, `stage.cu` +38/-0;
  суммарно +129/-23) + DOC_IMPL.md (проблема, решение a-d, отклонение от IMPL_PLAN,
  границы и допущения, итог) + FAST_RUN_REPORT.md (гейты 1-5) + metrics.json
- C1..C10: true
  - C1 идея и границы соответствуют TASK_IDEA/IMPL_PLAN (W3 «STAGE-V2»: non-blocking
    arm/commit expert-staging вместо блокирующего `slot_finish` + один packed H2D блока
    группировки вместо трёх; env `STRATA_NEMO_STAGE_V2=1` строгое, дефолт OFF;
    ограничитель `prefill_moe.cu:294-303` (prefetch depth) не снят — `depth` считается
    прежним); отклонение от IMPL_PLAN задокументировано в DOC_IMPL: arm перенесён с точки
    publish на точку потребления (сразу после publish воркеры только что получили job и
    `job_cur[w] <= job` — arm провалился бы всегда; на потреблении воркеры успели) — да.
  - C2 SRP/структура: новые методы `slot_arm`/`slot_commit` (`stage.cu:109-144`) изолированы
    рядом с прежним `slot_finish`; поле `job_armed[kStageJobs]` (`internal.hpp:158`) обнуляется
    в `slot_publish` при выдаче job (защита от переиспользования ring-слота); packed-буфер
    `d_route3` (`internal.hpp:101`) и его view'ы `d_list_tok`/`d_old_pos`/`d_inv_pair` —
    единственная точка аллокации (`init.cu` batch_set + init) с free-guard'ами в деструкторе
    и batch_set (база освобождается одна, view'ы гасятся в nullptr); `route_pack_pin`
    (`internal.hpp:113`) выделен в том же pin-realloc и освобождён до переприсваивания — да.
  - C3 эквивалентность дефолта: OFF-путь бит-в-бит — все три ветки `v2`/`stage_v2_on()` имеют
    прежний код в else-ветках; fast-32k OFF×3 = ON×3 = якорь
    `da2814149402d02a0fc4a998ed145998ac929a591a34e993fc291bad90042e02` (6/6 rc=0, sha совпадает
    с гейтами W1/W2/W4); full-окна 160k/200k gen-ids идентичны между руками
    (`b1f6230d…`/`1d2f3f32…`); needle 6/6 == W4-off-бейзлайну; `stage_v2_on()` — static-local
    getenv со строгим `strcmp(s,"1")` (образец `init.cu:408` W4) — да.
  - C4 память/гонки: `slot_arm` ставит H2D в очередь только когда все воркеры прошли job
    (`job_cur[w] > job` под `copy_mu`) — слот `stage_jobs[j]` в этот момент не переписывается
    воркером; последовательность enqueue идентична `slot_finish` (`slots_free_ev` wait →
    `cudaMemcpyAsync` → `stage_ev`/`slot_ev` record); при провале arm — фолбэк на прежний
    блокирующий `slot_finish` (семантика не меняется); переиспользование `route_pack_pin`
    между слоями закрыто ordering'ом `route_d2h` (сортировка следующего слоя пишется после
    ожидания route-ev предыдущей — прежний инвариант comments `prefill_moe.cu:247-249`);
    `g_pend`-серилизация: отложенные группы публикуются и дорабатываются блокирующе в точке
    потребления, `Round::eligible()` гейтит publish — данные не переписываются in-flight — да.
  - C5 тесты: юнит-тестов нет (изменение уровня CUDA-runtime/staging-очереди покрывается
    рантайм-гейтами); fast-32k 6/6 rc=0 bit-exact якорь; needle-harness W4 (3 позиции × 2 руки,
    скор против «lantern xenon copper 8317», ids == W4-off) 6/6; профиль
    `STRATA_NEMOTRON_PROF_MOE=1` (4 окна × 23 батча) — slot_host/copy_wait/stage_wait/dma_enq;
    full 160k/200k same-day один exe — да.
  - C6 регрессия LLM: качественной регрессии нет (bit-exact везде); производительность
    НЕЙТРАЛЬНА — ожидаемые планом PP +5–20% не реализованы: pp 160k +0.4% (977.3→980.9),
    200k −0.2% (912.6→910.8), fast32k в шуме; причина по замерам: host loop 116.6 мс/батч <
    GPU span 141.5–145.1 мс/батч — хост-ожидание staging уже перекрывалось GPU-работой,
    связывающее ограничение — host-copy 663 МиБ/батч; гипотеза плана опровергнута, зафиксировано
    в FAST_RUN_REPORT §5 и metrics notes — да (принятый остаток волны).
  - C7 артефакты/отчёты: TASK_IDEA, IDEA, IDEA_DIAGRAM, IMPL_PLAN, PATCH, DOC_IMPL,
    ALGORITHM, ALGORITHM_DIAGRAM, FAST_RUN_REPORT, metrics.json — записаны на гейтах G1–G4
    (record/diagram/metrics, sha256 в events.jsonl; FAST_RUN_REPORT sha 1986a0ba…, metrics
    32k decision=pass, 160k/200k decision=progress с notes о нейтральности) — да.
  - C8 безопасность: единственный вход — `std::getenv("STRATA_NEMO_STAGE_V2")` со строгим
    сравнением с "1"; новых файловых/сетевого/argv-входов нет; секретов и внешних путей в
    диффе нет; тесты локальные — да.
  - C9 риски описаны (DOC_IMPL + FAST_RUN_REPORT): граница метода — arm срабатывает только при
    опережении воркеров над потреблением (в замерах — редко, net-эффект −3…−7 мс/батч slot_host);
    speedup-ожидание не реализовано (принятый остаток); fallback-путь сохраняет прежнюю семантику
    при любом лаге воркеров; packed H2D не меняет объём (h2d 0.64–0.65 GB/батч обеих рук) — да.
  - C10 совместимость с апстримом: nemotron GPU-путь — специфика форка; правки самодостаточны
    (env + новые методы + packed-буфер), новых зависимостей и внешних интерфейсов не добавляют;
    дефолт байт-идентичен — риск для апстрим-сборки нулевой; W11 «NEMO-REUSE» по плану строится
    поверх исправленного стейджинга — да.
- rejection_code: none
- verdict: CODE_APPROVED