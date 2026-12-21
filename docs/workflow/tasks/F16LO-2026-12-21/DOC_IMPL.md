# DOC_IMPL — W4 «F16LO» (residual-softmax в nemofa)

- task: F16LO-2026-12-21
- ветка: task/F16LO-2026-12-21, база a757950840db7a72303f6a3b441cff5f2a0e9d21
- файлы правки: `engine/src/nemotron/gpu/fa.cuh` (+60/-18), `engine/src/nemotron/gpu/prefill_layers.cu` (+5/-0)
- дефолт: OFF (env `STRATA_NEMO_F16LO` не задан — прежний тайл `k4x32`, код-путь `F16LO=false` байт-в-байт прежний)

## math

nemofa считает online-softmax в exp2: `pv = exp2(s·scale·log2e − m)` (fa.cuh:331), затем p кладётся в shared как
`__half` (fa.cuh:333-336) и умножается на V через m16n8k16 f16→f32 mma (fa.cuh:367-377). Округление p до half
стоит произведению до 2^-11 относительной погрешности на слайс — это и есть источник деградации качества на
длинных префиксах (200k), против которого работает волна.

Residual-softmax (та же схема hi+lo, что Ozaki в q4lite `STRATA_QSA_PA_V3=1`):

- `hi = __floats2half2_rn(pv…)` — как сегодня, в `S.p`;
- `lo = half(pv − float(hi))` — остаток округления, вычтенный из ЗАПИСАННОГО half, поэтому `hi + lo`
  воспроизводит `pv` с точностью до ulp самого `lo` (fa.cuh:337-346);
- второй PV-проход по `Sl->p_lo` аддитивно доливает `lo·V` в тот же fp32-аккумулятор `acc`
  (fa.cuh:378-392): `mma16816` — additive, второй аккумулятор и второй lsum не нужны;
- `lsum` остаётся от fp32 `pv` (fa.cuh:347-357 без изменений), деление `acc/lsum` в выводе (fa.cuh:401-415)
  не меняется. Точность произведения p·V поднимается с ~2^-11 до ~2^-22 относительной.

Граница метода: при `pv` ниже ~1e-4 остаток `lo` сам уходит в half-субнормалы и теряется — там, где вклад
множителя уже ничтожен (тот же предел, что у сегодняшнего half-пути). Это сознательная граница точности,
а не дефект: логирование под-нулей в lo не добавляется.

## code_map

| якорь | строка | что делает |
|---|---|---|
| `Cfg<Qs_, Slice_, F16LO_ = false>` | fa.cuh:72-75 | третий параметр тайла, `F16LO` в `Cfg` |
| `SmemLoT<C>` | fa.cuh:150-156 | зеркало p-плитки `p_lo[Rows][Slice+PPad]`, лежит сразу за `SmemT` в shared |
| шаблон ядра `k_fa_prefill<Qs, Slice, Threads, F16LO>` | fa.cuh:190-192 | четвёртый параметр; `using C = Cfg<Qs, Slice, F16LO>` |
| `Sl`-указатель | fa.cuh:199-201 | `if constexpr` — при F16LO=false не создаётся вовсе |
| lo-stores в score-цикле | fa.cuh:337-346 | `lo` из записанного half, два half2-store в `Sl->p_lo` |
| второй PV-цикл | fa.cuh:378-392 | тот же ldmatrix-адрессинг по `p_lo`, аддитивный mma в `acc` |
| `Variant k4x32lo = 11`, `kVariantCount = 12` | fa.cuh:447 | единственный lo-вариант; decode `k1x64` не тронут |
| `shared_bytes_of<Qs, Slice, F16LO>` | fa.cuh:449-455 | `sizeof(SmemT) + (F16LO ? sizeof(SmemLoT) : 0)`, static_assert ≤ 101 376 |
| `nemofa_shared` / `nemofa_shape` cases | fa.cuh:469, :502 | бюджет и форма для `k4x32lo` |
| `launch_one<Qs, Slice, F16LO>` | fa.cuh:514-539 | `kShared`, строгая проверка `sh.shared == kShared`, атрибуты и запуск по `k_fa_prefill<Qs, Slice, C::Threads, F16LO>` |
| launch-switch case | fa.cuh:581 | `k4x32lo → launch_one<4, 32, true>` |
| env-хук `STRATA_NEMO_F16LO` | prefill_layers.cu:139-145 | первым условием в fa_tile lambda; перекрывает `STRATA_NEMOTRON_FA_TILE`; `=1` → `k4x32lo` |

## algorithm_argumentation

1. **Почему lo из записанного half, а не из fp32 pv.** `hi + lo` должно воспроизводить ровно то значение,
   которое ушло в mma; вычитание из исходного `pv` дало бы остаток, не связанный с фактическим округлением
   хранилища. Цена — два `__half2float` на пару, пренебрежимо.
2. **Почему аддитивный второй mma, а не отдельный аккумулятор.** `mma16816` накапливает в C; отдельный
   `acc_lo` удвоил бы регистровый бюджет (acc уже 64 рег/поток — риск спиллов) и потребовал бы второго
   деления/сложения в epilogue. Аддитивность держит REG=80 (см. гейты).
3. **Почему только `k4x32lo`.** Дефолтный prefill-тайл — 4x32; остальные тайлы остаются без lo-ветки,
   чтобы не плодить инстанциаций и не менять decode-путь (`k1x64`, TG-частота — цена каждого лишнего
   mma-шага там выше).
4. **Почему env, а не дефолт.** Качество-гейт (delta-логиты, needle, full 160k/200k) ещё не пройден;
   дефолт всегда OFF, поведение без env байт-в-байт прежнее (F16LO=false ветки — тот же код, `if constexpr`
   не порождает инструкций).
5. **Occupancy-цена (замер).** OFF-тайл 4x32: 32 256 B → 3 блока/SM (3×32 256 = 96 768 ≤ 101 376,
   REG 80×256×3 = 61 440 ≤ 65 536). ON: 37 376 B → 2 блока/SM (3×37 376 = 112 128 > лимита). Это известная
   цена метода; скорость-гейт (−0..2% PP) замеряется на fast 32k.

## гейты (снято 2026-12-21, worktree wt-f16lo-1221, сборка F:/tmp/build-w4-f16lo-1221)

- cuda-compile: CONFIGURE_RC=0; объекты strata_nemotron (prefill_layers/decode/init/prefill/stage) OBJ_RC=0, ноль ошибок.
- spills (tools/check_cuda_spills.py, cuobjdump 13.3, sm_86):
  - ветка: 41 ядро, 6 нарушений — все F16LO=false-инстанции и `k_mamba_scan_b`;
  - база (main a75795084, тот же объект): 40 ядер, те же 6 нарушений с теми же STACK;
  - новый инстанция `k_fa_prefill<4,32,256,true>`: REG=80, STACK=0, LOCAL=0 — дифф не вносит ни одного нового спилла.
- sizeof (компиляцией, sizeof_test.cu): `SmemT<4,32,false>` = 32 256 B; `SmemLoT<4,32>` = 5 120 B;
  `shared_bytes_of<4,32,true>` = 37 376 B; `shared_bytes_of<8,64,true>` = 91 136 B ≤ 101 376.
- q4lite: standalone-сборка и позитивный прогон — на гейтах UPSTREAM_PR_CHECK (см. принятый остаток).

## принятый остаток

1. **q4lite-сторона — без нового кода.** Решение по факту структуры: sm_80-путь q4lite
   (`qsa_prompt_attn_v3_fp16.cuh`) уже реализует hi+lo Ozaki для p (масштаб 2^14, `lo = half(sp − float(hi))`,
   два PV mma `tmph`+`tmpl`, :289-312 и :336-344) за env `STRATA_QSA_PA_V3=1` (opt-in, REVIEW-NV B2c).
   Новый env `STRATA_Q4_F16LO` был бы вторым рубильником на тот же механизм — не добавляется. В W4 метод
   переносится в nemofa (геометрия G=16/HD=128, shared-плиточный kernel) как `k4x32lo`.
2. **decode-путь `k1x64` не тронут** (scope guard, TG ~0 по гипотезе плана).
3. **6 унаследованных spill-нарушений** объекта prefill_layers.cu.obj (Stack 16-32 B у пяти
   `k_fa_prefill<…,false>`-инстанций и 256 B у `k_mamba_scan_b`) — состояние базы, они не в ALLOWED-таблице
   и не в baseline; чинить их — отдельная волна, в этот дифф не входят.
4. **Occupancy 3→2 блока/SM** для ON-тайла — принята как цена метода; скорость-гейт подтвердит или
   опровергает приемлемость (−0..2% PP по гипотезе).
5. Гипотеза плана о качестве (меньше деградация на 200k) проверяется full-окнами ON vs OFF same-day
   (worktree-сборки обеих рук) на гейте UPSTREAM_PR_CHECK.

- algorithm_diagram: algorithm-flow.mmd