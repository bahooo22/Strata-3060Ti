# IMPL_PLAN F16LO-2026-12-21 (волна W4 «F16LO», роль H)

## Цель

Residual-softmax в nemofa: fp32-вероятность `pv` хранится двумя частями — `hi` (как сейчас, `__half`
в `S.p`) и точный остаток `lo = pv − float(hi)` (зеркальная плитка `S.p_lo`, тоже `__half`); второй
PV mma добавляет lo-вклад в тот же `acc` до деления на `lsum`. Дефолт — всегда OFF (env
`STRATA_NEMO_F16LO`); OFF-путь бит-в-бит прежний.

## Файлы правки

1. **`engine/src/nemotron/gpu/fa.cuh`** (~200–300 строк, ядро волны):
   - `Cfg` (:72-73): третий параметр `bool F16LO_ = false`, поле `static constexpr bool F16LO`;
     все существующие инстанцирования живут за счёт дефолта;
   - после `SmemT` (:139-147) — `template <typename C> struct SmemLoT { __half p_lo[C::Rows][C::Slice + C::PPad]; };`
     (прибавка бюджета = ровно `sizeof(p)`-плитки, как требует план:90);
   - `k_fa_prefill` (:181-182): четвёртый параметр `bool F16LO = false`; в shared-разкладке
     `SmemLoT` следует сразу за `SmemT` (указатель через `reinterpret_cast` от `&S + sizeof(SmemT)`,
     под `if constexpr (C::F16LO)` — нулевых массивов нет);
   - score-цикл (:313-327): `hi2 = __floats2half2_rn(pv[0], pv[1])` пишется в `S.p` как сейчас;
     затем `lo[e] = pv[e] − __half2float(hi_e)` (hi берётся ИЗ записанного half — так `hi + lo`
     воспроизводит `pv` с точностью half-остатка) и пишется в `p_lo` тем же half2-паттерном;
     `ps0/ps8` (lsum) остаются от fp32 `pv` — без изменений;
   - PV-цикл (:342-355): после первого прохода по `S.p` — второй проход по `p_lo` с теми же
     `k0/lane/ldm_x4/ldm_x2t` индексами, накопление в тот же `acc[nn]` (mma16816 аддитивен,
     отдельный аккумулятор и второй `lsum` не нужны); rescale `acc *= r` (:340-341) уже выполнен —
     оба прохода идут после него;
   - вывод `O = acc/lsum` (:362-397) и decode-split ветка (`part_acc/part_m/part_l`) — без изменений;
   - `Variant` (:410): `k4x32lo = 11`, `kVariantCount = 12`; `shared_bytes_of` (:412-417) получает
     параметр `F16LO` и прибавляет `sizeof(SmemLoT)` (static_assert ≤ 101376 сохраняется);
     `nemofa_shared` (:419-433), `nemofa_shape` (:450-467), launch-switch (:529-541) — case `k4x32lo`
     → `launch_one<4, 32, true>`;
   - `launch_one` (:474-496): параметр `bool F16LO = false`; проверка `sh.shared == sizeof(SmemT)+sizeof(SmemLoT)`;
     `cudaFuncSetAttribute` и запуск по `k_fa_prefill<Qs, Slice, Threads, F16LO>`;
   - таблица :400-409 устарела (план:90) — НЕ пересчитывать вручную, объёмы берём `sizeof`-ом;
     комментарий у :34 (41 216 B) сверить компиляцией.
2. **`engine/src/nemotron/gpu/prefill_layers.cu`** (~+6 строк): в lambda выбора `fa_tile` (:139-156) —
   первым условием `if (std::getenv("STRATA_NEMO_F16LO") != nullptr && strcmp(...,"1")==0) return nemofa::k4x32lo;`
   (env перекрывает `STRATA_NEMOTRON_FA_TILE` — единственный lo-вариант существует для 4x32;
   без env — прежний дефолт `k4x32`). Образец чтения env — `init.cu:408` (`STRATA_NEMO_LIVE`).
3. **`engine/src/nemotron/gpu/decode.cu`** — НЕ трогаем: decode идёт `k1x64` (:78), гипотеза плана
   «TG ~0» (:122), lo-вариант для 1x64 бюджет не имеет смысла на этой волне (scope guard).
4. **q4lite-сторона (решение по факту структуры)**: `engine/src/kernels/cuda/qsa/qsa_prompt_attn.cu`
   (86 строк, скелет; ядра — `qsa_prompt_attn_wmma*.cuh`). На имплементации: (i) сверить выбор ветки
   по `q4_attn.cu:840-850` (`opt.prompt_tc && N >= 8` → `qsa_prompt_attn_batch`), чтобы позитивный
   прогон qwen4-abiray реально шёл через sm_80-путь; (ii) если WMMA-ядро повторяет структуру
   score→half p→pv mma — зеркалировать hi/lo за env `STRATA_Q4_F16LO` (дефолт OFF, конвенция
   `STRATA_Q4_*`); (iii) если структура не зеркалит (fp32-аккумуляторы и пр.) — зафиксировать как
   accepted remainder (scope guard ~250–450 строк, план:90), q4lite остаётся позитивный-прогон-сторона.
   Близнец `engine/src/qwen35/q36_fa.cuh` НЕ трогаем (план:90).

## Меры и замеры

- Бюджет smem: `sizeof(SmemT<Cfg<4,32,true>>) + sizeof(SmemLoT)` компиляцией (static-печать или
  compile-time вывод в лог сборки); сверка с 41 216 B из комментария :34; прибавка = `Rows×(Slice+PPad)×2` B.
- Occupancy: блоки/SM до/после для 4x32 (`cudaFuncSetAttribute` carveout 100 уже просится, :481-487);
  ожидание: прибавка мала (setки B), 2 блока/SM сохраняются.
- Спиллы: `tools/check_cuda_spills.py` по `k_fa_prefill<4,32,true>` — `acc` уже 64 рег/поток (план:90),
  второй PV mma может выдавить spills; при провале — accepted remainder с замером или перенос lo-накопления.
- fast 32k (run_fast32k_side.py, промпт 32000 token-id, max-new 64, greedy): OFF ≥3 прогонов —
  бит-в-бит с якорем `da2814149402d02a0fc4a998ed145998ac929a591a34e993fc291bad90042e02`;
  ON ≥3 — gen-id delta к якорю (сколько токенов разошлось) + pp/tg.
- ON-качество: delta-логитов (ON vs OFF на одном промпте), needle-прогон (гарнесс уточнить в tools/),
  full 160k+200k ON vs OFF — сборки обеих рук same-day через git worktree (план:90): OFF-рука = main
  a75795084 (кода F16LO нет), ON-рука = ветка задачи с env.
- Позитивный прогон q4lite: qwen4-abiray (модель есть, W2-находка), ветка sm_80 qsa — по п.4 выше.
- hip-compile: configure-only (oneAPI/HIP на машине нет — accepted remainder всех волн).
- standalone q4lite build: F:/tmp-каталог, Release/Ninja/arch 86 (гейт после мини-фикса a75795084 рабочий).

## Порядок работ

1. fa.cuh: Cfg/SmemLoT/ядро/score/PV/Variant/launch_one (OFF-ветка компилируется бит-в-бит прежней).
2. prefill_layers.cu: env-хук. cuda-compile + spills-check + occupancy.
3. q4lite: сверка ветки, решение по п.4, env-хук (если зеркалит).
4. G3-артефакты (PATCH.diff, DOC_IMPL, algorithm.json + flow).
5. G4: OFF fast 32k ≥3; ON fast 32k ≥3 + delta/needle; full 160k/200k both arms.
6. G5 review → UPSTREAM_PR_CHECK → ритуальный коммит → ff-only merge → push → CLEANUP.

## Гейты (приёмка)

OFF: fast 32k ≥3 bit-exact (якорь), cuda-compile, cmake-cpu, hip-configure, standalone q4lite build.
ON: delta-логитов, needle, fast 32k ≥3, full 160k+200k ON vs OFF (same-day worktree-сборки),
позитивный прогон q4lite. Дефолт всегда OFF; переключение дефолта — отдельная мини-волна (план:90).

## Риски и ловушки

- `lo` как half: при `pv` ниже ~1e-4 lo-остаток уходит в zero/subnormal half — хвост не точнее
  сегодняшнего; выгода concentrится на больших веслах (где half-округление и бьёт sum) — зафиксировать
  в DOC_IMPL как границу метода.
- Второй PV mma: +kSlice/16 mma-шагов на слайс — риск −0..2% PP (гипотеза плана); occupancy-замер обязателен.
- `sh.shared` в `launch_one` (:479) — строгое равенство: не забыть прибавку для lo-варианта, иначе launch отклонится.
- `nemofa_launch` (:501-527) проверяет `optin ≥ need` — для 4x32lo прибавка мала, но проверить.
- static_assert :414 — не должен сломаться; при сломе — только accepted remainder, бюджет не расширять.