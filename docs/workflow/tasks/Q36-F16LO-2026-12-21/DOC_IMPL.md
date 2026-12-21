# DOC_IMPL — W12 «Q36-F16LO» (residual-softmax в q36fa)

- task: Q36-F16LO-2026-12-21
- ветка: task/Q36-F16LO-2026-12-21, база f50df236be034a7683672f596367a3b60fdf06ff (== main)
- файлы правки: `engine/src/qwen35/q36_fa.cuh` (+61/-18), `engine/src/qwen35/q36_engine.cu` (+7/-1)
- дефолт: OFF (env `STRATA_Q36_F16LO` не задан — прежний тайл `k4x32`, код-путь `F16LO=false` байт-в-байт база)
- решение хозяина (2026-12-21): оставить в main с default OFF — волна реализует ровно это

## math

q36fa считает online-softmax в exp2: `pv = exp2f(s − m)` (q36_fa.cuh:315, масштаб `scl2` в :195), затем p
кладётся в shared как `__half` (:317-320) и умножается на V через m16n8k16 f16→f32 `mma16816` (:346-361).
Округление p до half стоит произведению до 2^-11 относительной погрешности на слайс — тот же источник
деградации качества на длинных префиксах, против которого волна W4 «F16LO» боролась в nemofa; здесь метод
переносится на q36-движок (KAT-Coder-V2.5-Dev-35B-A3B-MTP, ctx 262144).

Residual-softmax (та же схема hi+lo, что W4 и Ozaki в q4lite `STRATA_QSA_PA_V3=1`):

- `hi = __floats2half2_rn(pv…)` — как сегодня, в `S.p` (:317-320);
- `lo = half(pv − float(hi))` — остаток округления, вычтенный из ЗАПИСАННОГО half, поэтому `hi + lo`
  воспроизводит `pv` с точностью до ulp самого `lo` (:321-330);
- второй PV-проход по `Sl->p_lo` аддитивно доливает `lo·V` в тот же fp32-аккумулятор `acc` (:362-375):
  `mma16816` аддитивен, второй аккумулятор и второй lsum не нужны;
- `lsum` остаётся от fp32 `pv` (:331-340 без изменений), вывод `O = acc / lsum` (:383-385) не меняется.
  Точность произведения p·V поднимается с ~2^-11 до ~2^-22 относительной.

Граница метода: при `pv` ниже ~1e-4 остаток `lo` сам уходит в half-субнормалы и теряется — там, где вклад
множителя уже ничтожен (тот же предел, что у сегодняшнего half-пути; см. DOC_IMPL W4). Это сознательная
граница точности, а не дефект: логирование под-нулей в lo не добавляется.

## code_map

| якорь | строка | что делает |
|---|---|---|
| `Cfg<Qs_, Slice_, bool F16LO_ = false>` | q36_fa.cuh:68-71 | третий параметр тайла, `F16LO` в `Cfg` |
| `SmemLoT<C>` | q36_fa.cuh:138-143 | зеркало p-плитки `p_lo[Rows][Slice+kPad]` (kPad=8), сразу за `SmemT` в shared |
| шаблон ядра `k_fa_prefill<Qs, Slice, Threads, F16LO>` | q36_fa.cuh:177-179 | четвёртый параметр; `using C = Cfg<Qs, Slice, F16LO>` |
| `Sl`-указатель | q36_fa.cuh:186-188 | `if constexpr` — при F16LO=false не создаётся вовсе |
| hi-сторы в `S.p` | q36_fa.cuh:317-320 | два half2-store, как на базе |
| lo-блок в score-цикле | q36_fa.cuh:321-330 | `lo` из записанного half, два half2-store в `Sl->p_lo` |
| `lsum` (fp32) | q36_fa.cuh:331-340 | ps0/ps8 и fmaf в `S.lsum` — без изменений |
| первый PV-цикл | q36_fa.cuh:346-361 | rescale `acc *= r`, затем ldmatrix по `S.p` и mma в `acc` |
| второй PV-цикл | q36_fa.cuh:362-375 | тот же ldmatrix-адрессинг по `p_lo`, аддитивный mma в тот же `acc` |
| вывод `O = acc / lsum` | q36_fa.cuh:383-385 | без изменений |
| таблица бюджета | q36_fa.cuh:410 | 36864 + 2560 = 39 424 B → 2 блока/SM на GA104 |
| `Variant k4x32lo = 7`, `kVariantCount = 8` | q36_fa.cuh:411 | единственный lo-вариант; decode-ядра не тронуты |
| `shared_bytes_of<Qs, Slice, F16LO>` | q36_fa.cuh:413-415 | `sizeof(SmemT) + (F16LO ? sizeof(SmemLoT) : 0)` |
| `q36_fa_shared` / `q36_fa_shape` cases | q36_fa.cuh:429, :458 | бюджет и форма для `k4x32lo` |
| `launch_one<Qs, Slice, F16LO>` | q36_fa.cuh:470-484 | `kShared`, строгая проверка `sh.shared == kShared`, атрибуты и запуск по `k_fa_prefill<Qs, Slice, C::Threads, F16LO>` |
| launch-switch case | q36_fa.cuh:526 | `k4x32lo → launch_one<4, 32, true>` |
| env-хук `STRATA_Q36_F16LO` | q36_engine.cu:2219-2223 | ПОСЛЕ knob-валидации перекрывает `STRATA_Q36_FA_TILE`; `=1` → `k4x32lo`; knob-диапазон 0..6 не тронут |
| комментарий CLI-help | q36_engine.cu:1763 | `7 = 4x32 lo` достижим только через env, никогда через knob |

## algorithm_argumentation

1. **Почему lo из записанного half, а не из fp32 pv.** `hi + lo` должно воспроизводить ровно то значение,
   которое ушло в mma; вычитание из исходного `pv` дало бы остаток, не связанный с фактическим округлением
   хранилища. Цена — два `__half2float` на пару, пренебрежимо. (Тот же аргумент, что в W4.)
2. **Почему аддитивный второй mma, а не отдельный аккумулятор.** `mma16816` накапливает в C; отдельный
   `acc_lo` удвоил бы регистровый бюджет — здесь REG и так 127 (замер ниже), второй acc был бы риском
   спиллов. Аддитивность держит REG=127, STACK=0, LOCAL=0 (гейты).
3. **Почему только `k4x32lo`.** Дефолтный prefill-тайл q36 — 4x32 (default knob 0); остальные тайлы
   остаются без lo-ветки, чтобы не плодить инстанциаций и не менять decode-путь (q36-декодовые `k_fdec_*`
   не тронуты — scope guard).
4. **Почему env, а не дефолт.** Гейт качества (delta-логиты, needle 196k+, full 160k/200k) ещё не пройден;
   дефолт всегда OFF, поведение без env байт-в-байт база (`if constexpr` на F16LO=false не порождает
   инструкций). Решение хозяина (2026-12-21): оставить в main с default OFF.
5. **Occupancy-цена (замер: нулевая).** OFF-тайл 4x32: 36 864 B → 2 блока/SM (shared-bound);
   ON: 39 424 B → 2 блока/SM (2×39 424 = 78 848 ≤ 102 400). Lo-плитка (2 560 B) укладывается в уже занятый
   2-блочный shared-окон — в отличие от W4 nemofa (3→2). Регистры не выросли: REG 127 → 127, STACK 0.
   Скорость-гейт (второй PV-проход = дополнительный mma по слайсу) замеряется на fast 32k.

## гейты (снято 2026-12-21, worktree wt-q36f16lo-1221, сборки F:/tmp/build-w12-q36lo-1221 (ON) и F:/tmp/build-w12-off-1221 (OFF, база f50df236b))

- cuda-compile: CONFIGURE_RC=0 обеих рук; NINJA_RC=0 (strata-q36.exe: ON 48 654 848 B, OFF 48 624 128 B), ноль ошибок.
- spills (tools/check_cuda_spills.py, cuobjdump 13.3, sm_86):
  - OFF (база): 76 ядер на sm_86, 2 нарушения — `k_fdec_part<2,8,4>` и `<2,8,8>` (STACK 16, q36_engine.cu.obj) — состояние базы;
  - ветка: 77 ядер (+1 — `k_fa_prefill<4,32,128,true>`), те же 2 нарушения с теми же STACK — ноль новых нарушений от диффа;
  - новая инстанция `k_fa_prefill<4,32,128,true>`: REG=127, STACK=0, LOCAL=0 — дифф не вносит ни одного нового спилла.
- sizeof (компиляцией, sizeof_test.cu): `SmemT<4,32,false>` = `SmemT<4,32,true>` = 36 864 B (не зависит от F16LO);
  `SmemLoT<4,32,true>` = 2 560 B; `shared_bytes_of<4,32,true>` = 39 424 B; `q36_fa_shared(k4x32lo)` = 39 424;
  2×39 424 = 78 848 ≤ 102 400.
- occupancy (cuobjdump --dump-resource-usage + арифметика): OFF 4x32 → 2 блока/SM; ON 4x32lo → 2 блока/SM —
  occupancy сохраняется, цена нулевая (детали: хранилище наработок glm/2026-12-21_session/w12-q36f16lo/occupancy.txt).
- runtime (OFF fast 32k ≥3 bit-exact, delta-логиты, needle 196k+, fast/full 32k+160k+200k) — гейты G4 и
  UPSTREAM_PR_CHECK, см. FAST_RUN_REPORT / FULL_RUN_REPORT / INTEGRATION_REPORT.

## принятый остаток

1. **Ветка F16LO=false байт-в-байт база** — поведение OFF сохранено; дефолт всегда OFF (env opt-in).
   Это ровно решение хозяина (2026-12-21): оставить в main с default OFF.
2. **2 унаследованных spill-нарушения** `k_fdec_part<2,8,4>` / `<2,8,8>` (STACK 16 B, q36_engine.cu.obj) —
   состояние базы, они не в ALLOWED-таблице и не в baseline; чинить их — отдельная волна, в этот дифф не входят.
3. **Decode-путь не тронут** (scope guard; q36-декодовые `k_fdec_*` — единственные носители STACK 16, и он унаследован).
4. **Граница lo-subnormal (~1e-4)** — сознательный предел точности метода, тот же, что в W4; не расширяется.
5. **Warning #177-D** «variable Sl was declared but never referenced» в F16LO=false-инстанциациях
   (standalone-компиляция sizeof-теста) — не ошибка (NVCC_RC=0), тот же идиом, что в W4 (nemofa — то же
   предупреждение), оставлено для консистентности с патчем W4.
6. Гипотеза плана о качестве (меньше деградация на 200k) проверяется full-окнами ON vs OFF same-day
   на гейте UPSTREAM_PR_CHECK.

- algorithm_diagram: algorithm-flow.mmd