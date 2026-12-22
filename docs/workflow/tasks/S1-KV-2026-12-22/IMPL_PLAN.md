# IMPL_PLAN — W10 «S1-KV»: послойное KV-квантование q4lite (часть attention-слоёв fp8) + UI-флаг политики + замеры @200k

Задача: S1-KV-2026-12-22. Ветка: task/S1-KV-2026-12-22 (база f249f581c).
Автор: H. Гейт: G2 (этот документ).

## 1. Основание и цель

Цель хозяина: tg 30–60 tok/s на 200k+ на обоих движках. Ставка W10: TG@200k +5–25% и
KV-память до −50% (fp8 против fp16: 1089 против 2112 Б/токен по оценке vram_fit —
RECON.md 2026-12-20, glm/2026-12-20_session/kv-dtype-1220/). Честная оговорка: tg-коридор
при верхних границах ≈31 — у нижней кромки; выигрыш TG от KV-dtype косвенный (память и
пропускание), прямой выигрыш — контекст/батчи.

Механизм: E4M3-формат (`--kv fp8`) в CUDA-движке УЖЕ есть (kv_fp8.hpp, q4_attn.cu) —
нового ядра квантования не нужно. Нужно снять process-wide ограничение: сегодня dtype
KV один на весь прогон (g_kv_fmt, q4_attn.cu:207), хотя поле AttnState.kv_fmt уже
послойное (q4_attn.hpp:55) и launchers чтения уже смотрят на st.kv_fmt.

## 2. P0-аудит as-is (фактические строки, worktree wt-s1-kv-1222)

1. Process-wide переключатели:
   - `g_kv_fmt` (q4_attn.cu:207); `attn_set_kv_format` (:351-356) ставит g_kv_fmt и
     K::kv_set_fp8(fmt == kKvFp8);
   - `QsaAttnPools::fp8` по умолчанию = kv_fp8_enabled() (qsa_decode_attn.hpp:37-39) —
     gather-ядра получают fp8-бит по значению через `qsa_pools_fp8(p)` (:42-49);
   - append-launchers `kv_append_q8_step/_steps/_groups` (kv_q8.cu:41-202) принимают
     STRATA_KVF8_PARAM(fp8), но launch-аргументы подставляют STRATA_KVF8_ARG =
     kv_fp8_enabled() process-wide (kv_q8.cu:316/328/340/364; prefill/kernels.cu:4918).
2. Послойный скелет УЖЕ есть (не трогать, использовать):
   - `AttnState.kv_fmt` (q4_attn.hpp:55), enum AttnKvFormat (:72);
   - `pools_of(st)` заполняет квантованные пулы при st.kv_fmt != kKvFp16 (q4_attn.cu:191-205)
     — но p.fp8 НЕ ставит (берёт process-wide дефолт);
   - `kv_append_fmt` диспетчит по st.kv_fmt (:228-255); `kv_pool_bytes(s, pages, fmt)`
     уже параметризован по fmt (:213-224).
3. Что читает g_kv_fmt и мешает послойности (все — size/carve):
   - `attn_state_bytes` (:374-379), `attn_state_assign` (:381-436, o.kv_fmt = g_kv_fmt :386);
   - `attn_state_bytes_ext/_ext_ix` (:439-449), `attn_kv_pool_specs/_ext` (:451-480);
   - арена q4_mixers_fn.cu: uniform `per_attn` (:102-113), elastic-пулы uniform
     (n_attn + x_a) × np с индексом `n_attn_seen * np + j` (:170-183, :214-222),
     carve-цикл (:193-281); q4_mtp.cu:1124-1136.
4. Эластичный путь q4lite — дефолт на дискретных GPU: `el_mode = auto: vmm_available() ? 1 : 0`
   (q4_main.cpp:577), пулы KvElastic плоским списком, per_cell из attn_kv_pool_specs_ext.
   ПРАВКА 22.12 (см. §8): утверждение «прогон хозяина qwen4-abiray @200k идёт ЭТИМ путём»
   НЕВЕРНО — q4_main.cpp это standalone-движок strata-q4-lite.exe, а прогон хозяина (и APP-флоу
   0.2.34) идёт через main strata engine (generate.cpp, путь qwen4exp). Послойный план обязан
   покрывать целевой прогон — см. §8 (main-engine рука).
5. Radix paged-арена (use_radix_: halo && S >= 2 && !elastic, q4_mixers_fn.cu:66/:116-117):
   `pick_kv_format_for_budget` уже выбирает ОДИН формат под бюджет (q4_radix_arena.hpp:49),
   n_pools_per_layer uniform (:88).
6. Прочие движки (вне объёма пункта (a)): q36 — fp8 в --kv-type нет (q36_engine.cu:5761-5772);
   nemotron — KV-флагов нет вовсе; SYCL-порт q4lite — fp8 нет (grep 0 файлов); inkling2 —
   KvDtype process-wide (ink_backend.h:45).
7. Серверная политика kv_policy.py уже подключена (server.py:393/:4137-4140, CLI --kv-dtype
   :10157) — пункт (b) сводится к UI-флагу в app/host TS.

## 3. Дизайн to-be

### 3.1 Новый файл `engine/src/q4lite/q4_kv_plan.hpp` (+ .cu при необходимости)

AGENTS.md #67: новая логика форка — в новых файлах.

- `struct Q4KvPlan { bool active = false; std::vector<int> fmt; };` — fmt по ИНДЕКСУ
  attention-слоя (0..n_a-1; GDN-слои KV не имеют).
- Парсер спецификации из env `STRATA_Q4_KV_MIX` (прецедент env-гейтов STRATA_NEMO_SPARSE /
  STRATA_QSA_VERIFY_SHARE): граматика `fmt[@a-b,c-e]` через запятую, индексы attention-слоёв;
  одиночный `fmt` без @ = ровно; примеры: `fp8` (все слои fp8), `fp8@0-15,int8@16-25`.
  Пустой env или STRATA_Q4_KV_MIX=0 = active=false → байт-идентичный прежний путь.
- Валидация: fmt ∈ {fp16, int8, fp8, k8v4, q4_0}; seal в микс-плане отвергается
  (sealkv_aux не пер-слоевой); fp8 требует K::kKvFp8Built; покрытие всех n_a слоёв
  обязательно (иначе — ошибка парсинга, прогон не стартует с планом).
- `int q4_kv_plan_parse(const char* spec, int n_attn, Q4KvPlan& out, std::string& err);`
  и ленивый хелпер `const Q4KvPlan& q4_kv_plan()` (статик, getenv один раз).

### 3.2 Послойные перегрузки size/carve (q4_attn.hpp/.cu)

- `attn_state_bytes(s, max_ctx, fmt)`, `attn_state_assign(..., fmt, out)`,
  `attn_state_bytes_ext/_ext_ix(s, max_ctx, fmt)`, `attn_kv_pool_specs(s, max_ctx, fmt, out)`,
  `attn_state_assign_ext/_ext_ix(..., fmt, ...)`:fmt-параметр; старое поведение — fmt =
  g_kv_fmt (перегрузки с дефолтом или явный вызов со старым аргументом в старом пути).
  Внутренняя арифметика уже есть: kv_pool_bytes(fmt) (:213-224), ветки assign (:387-413).
  `o.kv_fmt = fmt` в assign (:386) — единственный источник правды на слой далее.

### 3.3 Арена и elastic (q4_mixers_fn.cu)

- План активен → на слой il Attention: fmt_a = plan.fmt[i_attn(il)]; размер стейта
  per-layer → total арены = Σ per_attn(fmt_a) + прочее (per_gdn без изменений);
- elastic: пулы = конкатенация per-layer specs (np зависит от fmt: fp16=2, int8/fp8=4,
  q4_0=2, k8v4=3); индекс пула слоя — префикс-сумма np вместо `n_attn_seen * np`
  (:216); Ke_->init получает pools с per-cell каждого слоя;
- carve-цикл (:207-281) передаёт fmt_a в assign-перегрузку; extra-слоты Loop
  (x_a) копируют fmt слоя-оригинала;
- `attn_set_kv_format` по-прежнему вызывается (:73) с opt.kv_format — process-wide
  остаётся дефолтом process-wide для путей вне плана (MTP, radix, snapshot); при активном плане
  в stderr печатается строка плана (формат → слои, память Б/токен до/после).

### 3.4 Ядра: per-state fp8-бит

- `pools_of(st)` (q4_attn.cu:191-205): добавить `p.fp8 = (st.kv_fmt == kKvFp8)`
  (под STRATA_KV_FP8) — gather-путь сразу per-layer, ядра не трогаем (p.fp8 по значению);
- append-launchers (kv_q8.hpp:39-58 / kv_q8.cu:316-364): явный bool-параметр
  `bool fp8 = K::kv_fp8_enabled()` (дефолт = process-wide, generic-путь не меняется);
  q4lite-вызовы в `kv_append_fmt` (:236-238/:250) передают `st.kv_fmt == kKvFp8`;
- prefill/kernels.cu:4918 (generic QSA-путь) — НЕ трогаем (вне q4lite-объёма);
- conversation_snapshot.cpp:67 (формат +32, fp8-бит): при активном плане писать
  per-layer формат в снапшот — минимальная правка; если формат снапшота не резинов,
  план+снапшот несовместимы → ошибка при старте (зафиксировать в тесте).

### 3.5 Пункт (b): UI-флаг политики (app/host TS)

- Источник истины — terminal/strata_control/kv_policy.py (TABLES/FLAGS/QUALITY);
  серверная часть уже есть (engine_args :4137-4140, CLI --kv-dtype :10157);
- UI: выбрать существующий компонент настроек (EngineExperience.tsx / GuidedSetup.tsx,
  паттерны lib/native.ts, lib/qwen4.ts) и добавить выбор KV-dtype (fp16/int8/fp8/q4_0/k8v4
  для strata; fp32/q8_0/q5_0/q4_0 для q36; nemotron — disabled-подпись «нет KV-флагов»);
  значение уходит в cfg["kv_policy"] тем же путём, что CLI --kv-dtype;
- гейт: python tools/check (host typecheck) + существующие тесты app/host.

### 3.6 Пункт (c): замеры

- Стенд: RTX 3060 Ti (sm_86, 8 GB), последовательные прогоны; сборка strata.exe q4_lite
  (прецедент W9: bat, vcvars64, Ninja из terminal/.venv/Scripts, CUDA 13.3,
  STRATA_GEOMETRY=q4_lite);
- Прогон хозяина qwen4-abiray @200k (prompt 204800 ids, --max-ctx 206000): руки
  fp16 (бейзлайн), fp8-ровно, микс-план (fp8@0-15,int8@16-25 или по факту n_a слоёв),
  --timing; метрики pp/tg/gen-ids; ThinkingCap — TG-бейзлайн nemotron (без --kv,
  волна его не меняет);
- fast 32k: OFF 3/3 bit-exact (якорь fast32k), ON 3/3 + delta-логиты + needle.

## 4. Файлы и оценка объёма

1. НОВЫЙ `engine/src/q4lite/q4_kv_plan.hpp` (+ .cu): план и парсер — ~120-160 строк;
2. `engine/src/q4lite/q4_attn.hpp` / `q4_attn.cu`: fmt-перегрузки size/carve, pools_of.fp8,
   kv_append_fmt-вызовы — ~80-120 строк;
3. `engine/src/q4lite/q4_mixers_fn.cu`: per-layer размеры арены, elastic префикс-сумма,
   carve с fmt — ~80-120 строк;
4. `engine/include/strata/kernels/kv_q8.hpp` + `engine/src/kernels/cuda/kv_q8.cu`:
   явный fp8-параметр append-launchers — ~20-30 строк;
5. `engine/src/core/conversation_snapshot.cpp` — per-layer формат снапшота или несовместимость — ~10-20 строк;
6. app/host TS — UI-флаг — ~60-120 строк;
7. тесты: engine/src/q4lite/attn_tests (парсер плана, size per fmt) + существующие гейты — ~60-100 строк.
Итого ядро+политика: ~430-670 строк — в бюджете плана (400-700).

## 5. Границы волны и принятые остатки

- послойный план покрывает q4lite CUDA-путь (non-radix, включая elastic — дефолт 3060 Ti);
- MTP-стейт (q4_mtp.cu:1124-1136) и radix paged-арена остаются process-wide (при активном
  плане — warning, не ошибка; фикс — остаток следующей волны);
- seal-форматы в микс-план запрещены парсером;
- q36/nemotron/inkling2/SYCL: без послойного плана (fp8 там отсутствует — остаток;
  существующие process-wide форматы не меняются);
- серверная kv_policy.py: run-level dtype остаётся как есть; послойный микс — env-гейт
  движка, в UI-флаг пункта (b) не входит (иначе UI обещает больше, чем движок q36 даёт).

## 6. Риски

1. Elastic per-cell разный по слоям → KvElastic::init плоский список пулов может требовать
   uniform per_cell внутри одного пула — проверить q4_kv_elastic.cu до правки арены
   (если uniform — группировать пулы по fmt или заводить пул на (слой, слот));
2. graph capture: decode-ядра каптируются с by-value p.fp8 — per-layer бит проходит в
   граф корректно (значение на запуск), но capture на все слои при РАЗНЫХ fmt — проверить
   warm-up порядок (attn_decode_dev once eagerly, прецедент q4_attn.hpp:152-155);
3. регресс качества fp8 на всех слоях против микса — needle/delta-гейты ON-рук;
4. CRLF/LF-ловушка PATCH.diff (прецеденты W6/W11): артефакт писать LF-байтами, перед
   validate проверять рабочую копию main-дерева;
5. VRAM-бюджет 8 GB: fp8-план снижает KV-память, но пер-слойные пулы elastic Fragment
   2 MiB-границы — extra-резервы (+64 блоков ix) остаются, экономия не должна упереться.

## 7. Гейты и порядок работ

G2 (этот план) → реализация 3.1-3.4 → алгоритм-диаграмма → PATCH/DOC_IMPL (G3) →
fast32k OFF/ON + delta + needle (G4) → review N≠H (G5) → full-окна 160k/200k
qwen4-abiray по dtype (UPSTREAM_PR_CHECK) → MERGED/CLEANUP по прецеденту W9.
Пункт (b) UI-флаг и пункт (c) замеры — в том же прогоне волны, до G4-метрик.

## 8. Правка 22.12: целевой движок — main strata engine, не q4lite (автор H)

Находка (доказательства: glm/2026-12-22_session/s1-kv-main-engine-finding.md): прогон хозяина
qwen4-abiray (и APP-флоу Control 0.2.34) исполняет main strata engine (terminal/engine/strata.exe,
путь qwen4exp в generate.cpp), а НЕ standalone strata-q4-lite.exe:
решение хозяина 14-16.12.2026 (qwen4_family.py:52-59: «remove the lite engine, transition all
from lite engine to the main one», Q4LITE_BACKENDS = ()); эталон хозяина ref_qwen4_16k_1217.py:19;
fork_setup.py:38; позитивный прогон W4 (build-w4-q4lite-1221/strata.exe, в build.ninja 0
q4lite-источников); бенчмарк 200k U4 (build-q4lite-merge028/strata.exe — main). Правки q4lite-руки
W10 (engine/src/q4lite/*) компилируются только в strata-q4-lite.exe и attn_tests — в флоу хозяина
не попадают. §2.4 в исходной редакции неверен (исправлен).

Следствие — волна получает вторую руку (main-engine), иначе цель хозяина (TG@200k на его прогоне)
не достигается:

### 8.1 Дизайн main-engine руки (наблюдения 22.12, якоря в finding.md)

- Новый core-заголовок `engine/src/core/kv_mix_plan.hpp` (новая логика форка — в новом файле):
  env `STRATA_Q4_KV_MIX`, та же граматика что §3.1, fmt fp16|int8|fp8|q4_0|k8v4 (seal в main
  engine отсутствует), fp8 под `STRATA_KV_FP8`; валидация полного покрытия QSA-слоёв сессии
  (n_qsa_layers = n_layers / qsa_interval, geometry.hpp:66); пустой env / "0" / "off" / ошибка
  парсинга → inactive (байт-идентичный прежний путь) либо ошибка старта при непокрытии.
- `QsaState` (layer.hpp:211): + `bool kv_fp8 = false` (fp8 = int8-пулы, E4M3-байты; размер как
  int8 — арифметика байтов не меняется).
- `qsa_state_init` (layer.cpp:1190): + параметр override-fmt (-1 = globals как сегодня);
  мапплинг fmt→bools (int8/fp8→kv_int8, fp8→+kv_fp8, q4_0→kv_q4, k8v4→kv_hybrid, fp16→все false);
  MTP-драфтер (mtp.cpp:815/832/841) передаёт -1 — драфтер остаётся uniform (прецедент
  layer.cpp:1202-1203).
- Коллеры: подстановка st.kv_fp8 у append-launchers (layer.cpp:1799/1810, mtp.cpp:1812/1823/3570,
  verify.cpp:3524-3568) — shared-plumbing W10 уже дал fp8-параметр с дефолтом (kv_q8.hpp:55-63);
  conversation_snapshot.cpp:67 → `st.kv_int8 && st.kv_fp8`; prefill/kernels.cu kv_append (:4910)
  + явный fp8-параметр с дефолтом; kv_q8.cu:352 gather-ветка — по стейту.
- `kv_pool_bytes` (layer.cpp:994): g_kv_q4-хвост → параметр (иначе план с q4_0-слоями при
  process-wide fp16 считает размер неверно).
- Арена/elastic: session.cpp:258-278 uniform first/rest — при активном плане с разными размерами
  нужна по-послойная раскладка (накопительные офсеты); slot_vmm-путь (layer.cpp:1227-1260) уже
  per-state. Допустим явный отказ «план несовместим с не-эластичной ареной» при проверке на старте
  (образец §3.4 conversation_snapshot), если по-послойная арена окажется риской — решить по факту.
- generate.cpp: парсер env на старте (:5806-5829 рядом с --kv), валидация покрытия, подача
  override в qsa_state_init через session; chunk_bytes fake-state (:8392-8402) + kv_fp8.
- bytes_needed (prefill) читает per-state kv_int8/kv_q4/kv_hybrid — fp8 того же размера, правок
  не требует (проверить при реализации).

### 8.2 Порядок и гейты (обновление §7)

G2 (этот план, с правкой) → q4lite-рука (реализована, гейты зелёные: attn_tests PASS 27/27,
q4lite BUILD_RC=0, main engine CUDA BUILD_RC=0) → main-engine рука 8.1 → UI-флаг §3.5 →
алгоритм-диаграмма → PATCH/DOC_IMPL (G3) → G4-замеры НА MAIN ENGINE (флоу хозяина):
fast32k-стиль 32k OFF 3/3 bit-exact против baseline-сборки из f249f581c + ON 3/3 + delta-логиты +
needle, полные окна 160k/200k fp16 vs fp8-ровно vs микс, ThinkingCap TG-бейзлайн справочно →
review N≠H (G5) → UPSTREAM_PR_CHECK → MERGED/CLEANUP. q4lite-рука G4-прогонов не требует
(движок выведен из флоу решением хозяина; парсер-тест и сборочные гейты её покрывают).
Объём волны выходит за бюджет «~400-700 строк» — зафиксировать в отчёте хозяину как следствие
найденного расхождения целевого движка.