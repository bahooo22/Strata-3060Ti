# DOC_IMPL S1-KV-2026-12-22

- автор: H
- коммит кода: `62c01cc22` (+771/-182, 42 файла); фикс fp8-проводки: `2b33f470a` (+14/-8, 3 файла);
  base `f249f581c` (W9 UPSTREAM-MERGE, main)
- PATCH: `docs/workflow/tasks/S1-KV-2026-12-22/PATCH.diff` (base..HEAD, engine/ + app/host)

## Что сделано

Волна W10 «S1-KV»: формат KV-кэша стал послойным (был один на прогон, `g_kv_fmt`), хотя
послойный скелет уже жил в `QsaState` и launchers чтения. Найденное 22.12 расхождение
целевого движка (finding.md в хранилище glm, IMPL_PLAN §8): прогон хозяина qwen4-abiray
исполняет main strata engine, а не q4lite — у волны вторая рука, без неё цель хозяина
(TG@200k) недостижима. Плюс UI-флаг §3.5, делающий политику kv_policy.py видимой по-модельно.

1. **q4lite-рука** (`engine/src/q4lite`). `q4_kv_plan.hpp` (новый) — парсер и валидатор
   послойного плана из env `STRATA_Q4_KV_MIX` (грамматика fmt `fp16|int8|fp8|q4_0|k8v4`,
   полное покрытие QSA-слоёв, пусто/0/off — неактивен); `q4_attn.hpp`/`q4_attn.cu` — fmt по
   состоянию: `attn_state_bytes` и `assign`, `pools_of` принимают fmt, `p.fp8` в
   спецификациях пулов; `q4_mixers_fn.cu` — миксеры append и decode по fmt плана;
   `attn_tests/CMakeLists.txt` и `q4_kv_plan_test.cu` — тесты парсера, 27 кейсов.
2. **Main-engine рука** (`engine/`). `kv_mix_plan.hpp` (новый core-заголовок) — та же
   грамматика, валидация покрытия QSA-слоёв сессии; `layer.hpp` — `QsaState.kv_fp8`;
   `layer.cpp` — `qsa_state_init` принимает override fmt (-1 — прежние глобальные значения),
   `kv_pool_bytes` принимает параметр fmt; `kv_q8.hpp`/`kv_q8.cu` — булев параметр fp8 с
   дефолтом `kv_fp8_enabled()`, gather по состоянию; `kv_q8.dp.cpp` — SYCL-определения тех же
   параметров; `kv_fp8.hpp` и `qsa_decode_attn.hpp` — параметр fp8 и комментарии;
   `conversation_snapshot.cpp` — fp8-ветка `st.kv_int8 && st.kv_fp8`; `mtp.cpp` и `verify.cpp`
   — коллеры append-launchers по состоянию; `session.cpp` — послойная арена `qsa_offs`
   (префикс-суммы); `generate.cpp` — разбор env-переменной на старте, валидация покрытия
   (return 2), chunk_bytes по порядковым номерам, отказ shared_kv_want с отметкой.
3. **UI-флаг §3.5** (`app/host`). `native-settings.mjs` — поле `kv_policy` (enum auto, fp16,
   fp8, int8, q4, k8v4; группа GPU & memory); `native-control.mjs` — `KV_DTYPE_ALIASES` и
   `kvPolicyDtype()`: `settings()` показывает dtype из объекта `cfg.kv_policy` (алиасы
   нормализованы), `save()` вливает dtype обратно в объект (above и refuse сохраняются;
   «Default» убирает только dtype); `NativeSettings.tsx` — Select по семейству (у Qwen4 шесть
   значений, у q36 четыре: её fp16/int8/q4 — это fp32/q8_0/q4_0 движка; NemoChonk — отключён
   и подпись, что движок не принимает флаг формата KV), рукописные значения вне выборок
   показываются как есть; локали — `gtui-*` × 10 языков (подпись `kv01` для отключённой
   строки NemoChonk), `guic-*` × 10 языков (метка `guic124` и подсказка `guic125`), в
   `guic-fr.json` — неразрывный пробел перед «:» (тест французской типографики).

## Ключ и канон

- Канон формата — грамматика `fp16|int8|fp8|q4_0|k8v4` из env `STRATA_Q4_KV_MIX`; план
  покрывает все QSA-слои сессии, каждый слой — один fmt; оба движка парсят одну грамматику
  (`q4_kv_plan.hpp` и `kv_mix_plan.hpp`).
- Канон UI-пути — `cfg.kv_policy.dtype`: ровно то, что пишет CLI `--kv-dtype`; объект
  `{dtype, above, refuse}` целиком сохраняется сервером, `save()` трогает только dtype.
- Алиасы UI: `bf16`/`f16`→`fp16`, `e4m3`→`fp8`, `q8`/`q8_0`→`int8`, `q4_0`→`q4`
  (`KV_DTYPE_ALIASES`); значения вне выборок проходят насквозь как рукописные.

## OFF-путь (байт-идентичность)

Без `STRATA_Q4_KV_MIX` или с пустым/0/off: `qsa_state_init` с override -1 даёт прежние
глобальные значения, послойная арена вырождается в ровную, миксеры и gather работают по
прежнему fmt. G4 подтверждает бит-в-бит против baseline-сборки из f249f581c: первые логиты
batch 32k (a477bc56…) и decode64 (7844122c…) — воспроизведены на exe с fp8-фиксом
(fx-logitsb-new-1, fx-decode64-new-1); serve-текст недетерминирован самим движком (см. Проверка).

## Фикс fp8-проводки prefill (22.12, коммит `2b33f470a`, +14/-8)

G4-диагностика нашла баг проводки волны: единственный global-based fp8-флаг жил в prefill
kv_append (`kernels.cu:4918`, `STRATA_KVF8_ARG = kv_fp8_enabled()`), хотя attention-ридеры
перешли на состояние слоя. При `STRATA_Q4_KV_MIX=fp8` (глобальный `--kv fp16` → global=false,
`st.kv_int8=true`, `st.kv_fp8=true`) префилл писал INT8-коды (amax/127), attention читал их
как E4M3 — детерминированный мусор с токена 0 (needle-on 0/3). Пункт IMPL_PLAN §8.1 (:205-206)
планировал явный fp8-параметр здесь, но в `62c01cc22` не реализован (kernels.cu не входил
в 42 файла). Фикс:

1. `kernels.hpp` (+5/-1): параметр `fp8` у `kv_append` последним аргументом, дефолт
   `::strata::kernels::kv_fp8_enabled()` — вызывающие без аргумента сохраняют поведение
   (прецедент `kv_q8.hpp:44`); include kv_fp8.hpp.
2. `kernels.cu` (+3/-2): `bool fp8` без дефолта в определении, `(void) fp8;` для !STRATA_KV_FP8
   (прецедент `kv_q8.cu:313`), launch `STRATA_KVF8_ARG` → `STRATA_KVF8_ARGV(fp8)`.
3. `prefill.cpp` (+6/-5): пять call-сайтов передают `st.kv_fp8` — draft :3625 (fmt=-1 →
   global, тождественно), hybrid :6423/:11546 (K8V4 → false по fmt_bools, тождественно),
   main :6437/:11560 (исправление). `kv_host_dma_parity.cpp:142` не тронут (fmt ∈ {fp16,
   int8, q4} — fp8 не тестируется).

Тождественность OFF-пути по коду: `qsa_state_init` при fmt<0 даёт `st.kv_fp8 = kv_fp8_enabled()`
— прежний глобальный флаг; эмпирически подтверждено batch-бит-в-бит на пересобранном exe
(логиты a477bc56…, decode64 7844122c…).

## Проверка

- q4lite (22.12): `attn_tests` PASS 27/27 (A3_PLAN_TEST_RC=0); B2_ATTN_CFG_RC=0,
  B2_ATTN_BUILD_RC=0, B2_Q4_BUILD_RC=0.
- Main engine: B2_MAIN_CFG_RC=0, B2_MAIN_BUILD_RC=0, S1KV_MAIN3_BUILD_RC=0
  (F:/tmp/s1kv-main3.log, [40/40] strata.exe, nvcc 13.3).
- Host (22.12, worktree wt-s1-kv-1222): `npm run typecheck` — OK; `npm run build` — RC=0
  (vite, 10.61 с); `npm test` — 2938 тестов: 2776 pass, 7 fail — те же семь, что и базлайн
  HEAD 26e90ea55 (сверено в чистом дереве из HEAD); целевые тесты локалей и run-config —
  32/32 pass.
- G4-кампания (22.12, main engine q4_lite, RTX 3060 Ti, qwen4-abiray pack):
  - OFF-путь бит-в-бит: первые логиты batch 32k sha a477bc56… (max_abs_diff=0.0, 0/248320
    float) — baseline-exe (f249f581c) vs exe задачи; decode64 gen_sha 7844122c…; обе мерки
    воспроизведены на exe с fp8-фиксом (fx-logitsb-new-1, fx-decode64-new-1, rc=0).
  - Serve-идентичность закрыта на batch-основе: недетерминированность движка документирована
    (ADAPT_FETCH «does not give bit-for-bit the same text» + ещё 18 switches; af0-рука:
    STRATA_ADAPT_FETCH=0 → af0-base-1 == af0-new-1 == af0-new-2 = 4a8c7e1a…, при этом base
    сам флипается 9eebf942… даже с выключенным ADAPT_FETCH).
  - ON-рука (ровный fp8, STRATA_Q4_KV_MIX=fp8): до фикса — 062bd836… мусор с токена 0 (3/3),
    needle-on 0/3, логиты argmax_on 99790 / top10 overlap 0/10 / mean 1.91; после фикса —
    fx-on-new-1/2/3 gen_sha 7d7fbb50… ×3 (детерминированный связный текст), TG 26.9/27.3/28.3
    против OFF 25.5/25.0/25.5 (+~7-11%), fx-needle-on-50/75/93 hit_full 3/3,
    fx-logitsb-on-1 дельта: argmax совпал (19=19), top10 overlap 10/10, abs_diff_mean 0.195.
  - Environment-note: два старта-провала (rc=1, wall 18s) — давление RAM хоста на граничной
    проверке resident-complement (запрос 12.97 GiB против available−8 GiB headroom, зазор
    0.09-0.29 GiB); после освобождения памяти повтор проходит (fx-decode64-new-1,
    fx-fp8short-new-off-2 rc=0) — к коду отношения не имеет.
  - Диагностика и данные: glm/2026-12-22_session/s1kv-g4/ (DIAGNOSIS-identity-fp8.md,
    summary.jsonl, logs/, fx-analysis.json, compare-result.json).

## Принятый остаток

- Отклонения от §3.5: компонентом стал `NativeSettings.tsx` (единственный по-модельный
  редактор cfg, а не EngineExperience и не GuidedSetup); имена политики вместо написаний
  движка (§3.5 перечислял для q36 fp32 и q5_0, но `kv_policy.normalize` их не знает —
  мёртвые выборы); nemotron вне каталога приложения — отключённая подпись живёт серверной
  строкой (отметка `kv_policy.KEEPS` каждого старта) и в CLI.
- G5 review (N≠H) и полные окна 160k/200k qwen4-abiray — впереди; ThinkingCap-рука справочно
  через числа F16LO (живой прогон отложен: нет сборки с NEMOTRON — решение плана 22.12).
- Послойный план для q36/nemotron/SYCL — fp8 там отсутствует вовсе.
- Бюджет строк: план ~400-700, факт +771/-182 — следствие второй руки (§8).