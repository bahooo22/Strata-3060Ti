# IMPL_PLAN Q36-F16LO-2026-12-21 (волна W12 «Q36-F16LO», роль H)

## Цель

Механический перенос W4-механизма (residual-softmax, hi+lo Ozaki) на qwen35moe-движок: fp32-вероятность `pv`
хранится двумя частями — `hi` (как сейчас, `__half` в `S.p`) и точный остаток `lo = pv − float(hi)`
(зеркальная плитка `Sl.p_lo`, тоже `__half`); второй PV mma добавляет lo-вклад в тот же `acc` до деления
на `lsum`. Ядро — `engine/src/qwen35/q36_fa.cuh` (namespace `q36fa`), цель сборки `strata-q36.exe`
(`engine/cmake/strata_gpu_engine.cmake:801`), модель KAT-Coder-V2.5-Dev-35B-A3B (arch qwen35moe).
Дефолт — всегда OFF (env `STRATA_Q36_F16LO=1`); OFF-путь бит-в-бит прежний. q4lite-сторона НЕ участвует
(закрыта в W4; здесь `STRATA_QSA_PA_V3=1` уже в коде q36 и вне scope).

## Файлы правки

1. **`engine/src/qwen35/q36_fa.cuh`** (~150–250 строк, ядро волны; образец — `PATCH.diff` задачи
   `F16LO-2026-12-21` в этом же дереве):
   - `Cfg` (:68-89): третий параметр `bool F16LO_ = false`, поле `static constexpr bool F16LO`;
     все существующие инстанцирования живут за счёт дефолта (static_assert'ы не затрагиваются);
   - после `SmemT` (:126-135) — `template <typename C> struct SmemLoT { __half p_lo[C::Rows][C::Slice + kPad]; };`
     (q36 использует `kPad = 8`, не `C::PPad`; прибавка бюджета для 4x32 = `Rows×(Slice+kPad)×2` =
     32×40×2 = 2560 B — вдвое меньше nemofa-овских 5120 B, потому что `kG = 8` против 16);
   - `k_fa_prefill` (:167-168): четвёртый параметр `bool F16LO = false` (после `Threads`); в shared-разкладке
     (:175-176) — `SmemLoT<C>& Sl = *reinterpret_cast<SmemLoT<C>*>(raw + sizeof(SmemT<C>));`
     (ссылка безусловная, массивы под `if constexpr (C::F16LO)` — нулевых массивов нет;
     выравнивание 16 B сохраняется: `sizeof(SmemT<Cfg<4,32,…>>) = 36864`, кратно 16);
   - score-цикл (:298-311): сторы :305-308 заменить на `h01/h23 = __floats2half2_rn(pv…)` (стор в `S.p`
     как сейчас), затем под `if constexpr (C::F16LO)` — lo-стор в `Sl.p_lo` тем же half2-паттерном:
     `lo[e] = pv[e] − __half2float(__low2half(h01))` / `__high2half` (hi берётся ИЗ записанного half —
     так `hi + lo` воспроизводит `pv` с точностью half-остатка); `ps0/ps8` (lsum) остаются от fp32 `pv` —
     без изменений;
   - PV-цикл (:324-341): после первого прохода по `S.p` (:329-339) — второй проход по `p_lo` с теми же
     `k0/lane/ldm_x4/ldm_x2t` индексами, накопление в тот же `acc[nn]` (mma16816 аддитивен, отдельный
     аккумулятор и второй `lsum` не нужны); V всё ещё в `S.kv` (перезапиется следующим слайсом);
     rescale `acc *= r` (:325-327) уже выполнен — оба прохода идут после него;
   - таблица бюджета (:366-372): добавить строку `4 x 32 lo: 36864 + 2560 = 39 424 B (38.5 KiB)
     -> 2 blocks / SM on GA104 (128 threads)`; остальные строки таблицы устарели так же, как в nemofa —
     НЕ пересчитывать вручную;
   - `Variant` (:373): `k4x32lo = 7`, `kVariantCount = 8`;
   - `shared_bytes_of` (:375-380): параметр `bool F16LO = false`, прибавка `sizeof(SmemLoT<Cfg<Qs,Slice,F16LO>>)`;
     static_assert ≤ 101376 сохраняется (39424);
   - `q36_fa_shared` (:382-392): case `k4x32lo` → `shared_bytes_of<4, 32, true>()`;
   - `q36_fa_shape` (:409-422): case `k4x32lo` → та же геометрия, что 4x32 (grid `ceil(T/4)`, block
     `Cfg<4,32>::Threads`); `out->shared` приходит из `q36_fa_shared`;
   - `launch_one` (:429-453): параметр `bool F16LO = false`; `kShared = sizeof(SmemT<C>) +
     (F16LO ? sizeof(SmemLoT<C>) : 0)`; строгая проверка `sh.shared == kShared` (:438);
     `cudaFuncSetAttribute` (:440-444) и запуск (:451) по `k_fa_prefill<Qs, Slice, C::Threads, F16LO>`;
   - launch-switch `q36_fa_launch` (:477-485): case `k4x32lo` → `launch_one<4, 32, true>`.
2. **`engine/src/qwen35/q36_engine.cu`** (~+6 строк): после knob-парсинга `fa_tile` (:2217, диапазон 0..6) —
   перекрыватель тем же паттерном, что W4 (`prefill_layers.cu:140-144`):
   `if (const char* fl = std::getenv("STRATA_Q36_F16LO")) { if (std::strcmp(fl, "1") == 0) fa_tile = (int) q36fa::k4x32lo; }`
   (env перекрывает `STRATA_Q36_FA_TILE` — единственный lo-вариант существует для 4x32; перекрыватель стоит
   ПОСЛЕ knob-валидации, поэтому диапазон 0..6 knob не затрагивает; `<cstdlib>`/`<cstring>` уже включены
   (:62-63), `q36_fa.cuh` включён (:41)). Комментарий `fa_tile` (:1762) дополнить: `7 = 4x32 lo (STRATA_Q36_F16LO)`.
   Выбор варианта (:3012, `(q36fa::Variant) fa_tile`) — без изменений: range-check `v < kVariantCount`
   внутри `q36_fa_shape`/`q36_fa_launch` уже принимает 7.
3. **НЕ трогаем**: decode-вниматель q36 (`fdec`, KV_Q8 — отдельное ядро, lo-гипотеза на decode не проверяется),
   прочие варианты тайлов, cuBLAS-ветку, q4lite-сторону. Scope guard: ~150–300 строк кода.

## Меры и замеры

- Бюджет smem: компиляцией (`sizeof(SmemT<Cfg<4,32,true>>) + sizeof(SmemLoT)` = 36864 + 2560 = 39424 B);
  static_assert :377 не должен сломаться; сверка с новой строкой таблицы :366-372.
- Occupancy: блоки/SM для 4x32lo — замер, не допущение: 2×39424 = 78848 B ≤ 100 KB/SM GA104 — 2 блока/SM
  ДОЛЖНЫ сохраниться (базовый 4x32 = 36864 B тоже даёт 2; в nemofa была просадка 3→2, здесь её нет по арифметике,
  но мерить empirically). Carveout 100 уже просится (:440-441).
- Спиллы: `tools/check_cuda_spills.py` по `k_fa_prefill<4,32,128,true>` — `acc` = 64 рег/поток, второй PV mma
  может выдавить spills; при провале — accepted remainder с замером.
- Сборка: `strata-q36` через ninja в worktree (cmake `strata_gpu_engine.cmake`, bat-обёртки vcvars64,
  срезы ≤ 540 с, возобновляемо).
- OFF fast 32k ≥ 3 прогонов (run_full.py, PATH += `F:\CUDA\cuda-13.3\bin\x64`, модель KAT-Coder из
  `D:/Strata/models/katcoder/`, промпт 32000 token-id, greedy) — бит-в-бит с собой и с выводом main-сборки
  (base f50df236b): OFF-путь не должен измениться НИ В ЧЁМ.
- ON-качество: delta-логитов (ON vs OFF на одном промпте), needle-прогон 196k+, fast 32k ≥ 3,
  full 160k+200k ON vs OFF — сборки обеих рук same-day через git worktree (OFF-рука = base f50df236b без кода,
  ON-рука = ветка задачи с env): промпты prompt163840/prompt204800, --max-ctx 165000/206000, --max-new 16,
  --vram-frac 0.96, --timing (окна W4).
- hip-compile: configure-only (oneAPI/HIP на машине нет — accepted remainder всех волн); cmake-cpu — по образцу W4.

## Порядок работ

1. `q36_fa.cuh`: Cfg/SmemLoT/ядро/score/PV/Variant/shared_bytes_of/shape/launch_one/launch-switch
   (OFF-ветка компилируется бит-в-бит прежней). cuda-compile + spills-check + occupancy.
2. `q36_engine.cu`: env-хук + комментарий :1762. Пересборка.
3. G3-артефакты: PATCH.diff (`git diff` baseSha..HEAD по engine/src), DOC_IMPL.md,
   ALGORITHM (algorithm.json) + diagram --kind algorithm (algorithm-flow.mmd). SRP-проверка core diff
   (новое — новыми структурами/параметрами с дефолтом, в существующих путях только подключения — AGENTS.md).
4. G4: OFF fast 32k ≥ 3 (bit-exact); ON fast 32k ≥ 3 + delta/needle; FAST_RUN_REPORT (A) + metrics
   (validate_fast_metrics: decision progress на ok-окнах).
5. G5: REVIEW_REPORT (N, C1-C10, independent=false разрешена хозяином) → UPSTREAM_PR_CHECK:
   FULL_RUN_REPORT + INTEGRATION_REPORT (160k/200k ON vs OFF same-day, decision progress на обоих) →
   ритуальный коммит волны (russian-commit-body-ritual) → ff-only merge в main + push (разрешение серии) →
   MERGED → CLEANUP_REPORT.json + record + transition + ритуальный CLEANUP-коммит → worktree remove, ветки сохранить.

## Гейты (приёмка)

OFF: fast 32k ≥ 3 bit-exact (с собой и с main-сборкой), cuda-compile, cmake-cpu, hip-configure (configure-only),
spills-check.
ON: delta-логитов, needle 196k+, fast 32k ≥ 3, full 160k+200k ON vs OFF (same-day worktree-сборки обеих рук),
occupancy-замер. Дефолт всегда OFF; переключение дефолта — отдельная волна по решению хозяина (судьба F16LO
в nemotron — открытый вопрос, здесь не решается).

## Риски и ловушки

- `lo` как half: при `pv` ниже ~1e-4 lo-остаток уходит в zero/subnormal half — хвост не точнее сегодняшнего;
  выгода concentrится на больших веслах — зафиксировать в DOC_IMPL как границу метода.
- Второй PV mma: +kSlice/16 mma-шагов на слайс — риск просадки PP; в nemofa W4 замерено −12.7% (160k) /
  −15.2% (200k) при occupancy 3→2; здесь lo-плитка вдвое меньше (2560 B), occupancy-просадка арифметически
  не ожидается — но это замер, не допущение.
- `sh.shared` в `launch_one` (:438) — строгое равенство: не забыть прибавку для lo-варианта, иначе launch
  отклонится и вызов молча останется на cuBLAS-ветке.
- `q36_fa_launch` (:466-468): `optin ≥ need`, где `need = q36_fa_shared(v)` — case `k4x32lo` обязан вернуть
  39424, иначе ветка отсевет вариант.
- `ldmatrix`-выравнивание: stride строки `p_lo` = (Slice+kPad)×2 = 80 B (кратно 16), смещения кратны 8 halves
  (16 B), база `raw + 36864` кратна 16 — ldm_x4/x2t легальны.
- knob-диапазон 0..6 (:2217) не расширять: перекрыватель пишет в `fa_tile` ПОСЛЕ knob-валидации;
  CLI-help строку knob не трогаем (комментарий :1762 — да), чтобы не расходилось с W4-паттерном.