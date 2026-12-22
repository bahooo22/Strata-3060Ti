# DOC_IMPL S1-KV-2026-12-22

- автор: H
- коммит кода: `62c01cc22` (+771/-182, 42 файла); base `f249f581c` (W9 UPSTREAM-MERGE, main)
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
- Алимасы UI: `bf16`/`f16`→`fp16`, `e4m3`→`fp8`, `q8`/`q8_0`→`int8`, `q4_0`→`q4`
  (`KV_DTYPE_ALIASES`); значения вне выборок проходят насквозь как рукописные.

## OFF-путь (байт-идентичность)

Без `STRATA_Q4_KV_MIX` или с пустым/0/off: `qsa_state_init` с override -1 даёт прежние
глобальные значения, послойная арена вырождается в ровную, миксеры и gather работают по
прежнему fmt. G4 подтверждает 3/3 бит-в-бит против baseline-сборки из f249f581c.

## Проверка

- q4lite (22.12): `attn_tests` PASS 27/27 (A3_PLAN_TEST_RC=0); B2_ATTN_CFG_RC=0,
  B2_ATTN_BUILD_RC=0, B2_Q4_BUILD_RC=0.
- Main engine: B2_MAIN_CFG_RC=0, B2_MAIN_BUILD_RC=0, S1KV_MAIN3_BUILD_RC=0
  (F:/tmp/s1kv-main3.log, [40/40] strata.exe, nvcc 13.3).
- Host (22.12, worktree wt-s1-kv-1222): `npm run typecheck` — OK; `npm run build` — RC=0
  (vite, 10.61 с); `npm test` — 2938 тестов: 2776 pass, 7 fail — те же семь, что и базлайн
  HEAD 26e90ea55 (сверено в чистом дереве из HEAD); целевые тесты локалей и run-config —
  32/32 pass.
- G4 (впереди): fast32k-стиль 32k OFF 3/3 бит-в-бит против baseline-сборки из f249f581c +
  ON 3/3 + дельта-логиты + needle на main engine.

## Принятый остаток

- Отклонения от §3.5: компонентом стал `NativeSettings.tsx` (единственный по-модельный
  редактор cfg, а не EngineExperience и не GuidedSetup); имена политики вместо написаний
  движка (§3.5 перечислял для q36 fp32 и q5_0, но `kv_policy.normalize` их не знает —
  мёртвые выборы); nemotron вне каталога приложения — отключённая подпись живёт серверной
  строкой (отметка `kv_policy.KEEPS` каждого старта) и в CLI.
- G4-замеры (fast32k OFF/ON 3/3 бит-в-бит, дельта-логиты, needle на main engine) и G5
  review — впереди.
- Послойный план для q36/nemotron/SYCL — fp8 там отсутствует вовсе.
- Бюджет строк: план ~400-700, факт +771/-182 — следствие второй руки (§8).