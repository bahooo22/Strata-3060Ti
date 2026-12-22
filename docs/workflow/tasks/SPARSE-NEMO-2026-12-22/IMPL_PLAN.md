# IMPL_PLAN — W9 «SPARSE-NEMO»: блочно-разреженный FA в 7 attention-слоях префилла nemotron

Задача: SPARSE-NEMO-2026-12-22. Ветка: task/SPARSE-NEMO-2026-12-22 (база 6a79926ce).
Автор: H. Гейт: G2 (этот документ).

## 1. Основание и цель

AUDIT-08 (замер 2026-12-20, артефакты audit-1220/GATE_W9_fa_share.txt, LOG_fa_prof.txt):
FA-доля PP@200k = 31.1%; квадратичная часть (QK+PV = 44.9% FA) = 14.0% общего PP в среднем
и 24.0% в хвостовых батчах (P → 200k); attn-доля батча в хвосте = 53.4%. Ставка плана:
PP@200k +2–15% (оптимистичный верх ≈1046 tok/s, честная оговорка хозяина о границе 1200).

Механизм: в префилле nemotron видимость каждого запроса по-прежнему полная каузальная,
но вклад далеко видимых блоков K/V мал. Блочно-разреженный FA оставляет для каждого
row-блока запросов top-k блоков по pooled-скорам плюс локальное окно и sink-блок 0.
Декод-путь и dense-путь при выключенном гейте не меняются ни на байт.

## 2. Файлы

1. НОВЫЙ файл `engine/src/nemotron/gpu/sparse_fa.cuh` — namespace `nemosparse`
   (AGENTS.md #67: новая логика форка в новых файлах, существующие ядра держат только wiring):
   - `sparse_topk()` — ленивый getenv-хелпер (паттерн env.hpp: `static const int v = []{...}()`):
     `STRATA_NEMO_SPARSE` = k, отсутствие или 0 = выключено;
   - константы `kSparseBlock = 256` (позиций на блок), `kSparseWin = 2` (окно, блоков),
     `kSparseMinP = 4096` (порог активации по P), `kSparseMaxNb = 1024` (max_ctx/256 + 1);
   - `k_pool_kv` — pooled-K: `d_kpack[kvh][P][HD]` (f16, уже собран k_pack_kv) →
     `d_kpool[nb][kvh][HD]` (f16): среднее по 256 позициям блока, накопление в f32;
     хвостовой блок усредняется по фактическому числу позиций;
   - `k_block_select` — grid `(ceil(n/Qs), kvh)`, 256 потоков на row-блок:
     pooled-q для (row-блок, kvh): среднее `d_qh[i][kvh*kG+h]` по i∈[0,Qs), h∈[0,kG=16);
     score(b) = dot(pooled_q, pooled_k[b]);
     каузальные кандидаты: b ≤ (p0 + i0 + Qs - 1) / 256 (маска ядра и так режет по строкам,
     выбор по последней строке row-блока);
     состав списка: sink (блок 0, если 0 < nb) + окно (последние kSparseWin блоков,
     содержащих последнюю строку) + top-k по score;
     отбор: k проходов argmax с блочной редукцией, shared-копия скоростей (nb ≤ 1024, f32);
     дедупликация и сортировка списка по возрастанию номера блока (цикл слайсов ядра идёт
     по возрастанию); длина ≤ k + kSparseWin;
   - `k_fa_prefill_sparse` — копия тела `k_fa_prefill` (fa.cuh:191-435) с заменой цикла
     слайсов: для каждого блока e из списка row-блока и каждого слайса s: c0 = e*256 + s*kSlice;
     тело (K → S.kv → QK MMA → V → softmax exp2 двухслотовый m/l → PV MMA → acc) без изменений;
     каузальная маска `col < ncol && c0 + col <= qpos` сохраняется байт-в-байт;
     ncol = min(c0 + kSlice, P) - c0;
   - `nemofa_launch_sparse(...)` — обвязка по образцу `nemofa_launch` (fa.cuh:514-584):
     проверка геометрии `nemofa_geometry(H, HKV, HD)` (H=32, HKV=2, HD=128 — fa.cuh:510-512),
     dispatch по Variant (тот же env-приоритет STRATA_NEMO_F16LO > STRATA_NEMOTRON_FA_TILE,
     дефолт k4x32), возврат false при несовпадении — caller уходит на dense-путь.
2. `engine/src/nemotron/gpu/internal.hpp` — в Impl рядом с d_kpack/d_vpack (:183-184):
   `__half* d_kpool = nullptr;` (kSparseMaxNb * kv_heads_max * HD) и
   `int* d_blist = nullptr;` ((batch_cap/Qs + 1) * kvh * (k + kSparseWin));
   освобождение — по образцу d_kpack в batch_set.
3. `engine/src/nemotron/gpu/prefill_layers.cu` — wiring в attn_batch (:113-212):
   после k_pack_kv и k_f32_to_f16 (d_qh готов), если гейт активен и P > kSparseMinP:
   k_pool_kv → k_block_select → nemofa_launch_sparse; при false — существующий dense-путь
   (nemofa_launch или per-token fallback) без изменений. FA-проф-счётчики (fa_counters)
   передаются в sparse-ядро тем же массивом.
4. `engine/src/nemotron/gpu/env.hpp` — только если хелпер удобнее там; по умолчанию
   sparse_topk() живёт в sparse_fa.cuh (новая логика — в новом файле).

## 3. Буферы и память

- d_kpool: nb_max * kvh_max * 128 * 2 B ≈ 1024 * 2 * 128 * 2 = 0.5 МиБ (при 200k: nb=782 → 0.4 МиБ);
- d_blist: (32768/4) * 2 * (32 + 2) * 4 B ≈ 8.9 МиБ при batch_cap=32768; при фактическом
  batch_cap меньше — меньше; выделяется по требованию в attn_batch (образец d_kpack :126-133);
- обе выделяются лениво при первом sparse-вызове, освобождаются в batch_set вместе с d_kpack.

## 4. Инварианты и корректность

1. STRATA_NEMO_SPARSE не задан или 0 → гейт false до любых изменений: путь байт-идентичен main;
2. ON меняет вывод по замыслу (приближённое внимание): детерминизм сохраняется
   (те же env → тот же вывод);
3. decode-путь (attn() в decode.cu) не меняется вовсе;
4. band-путь (STRATA_NEMO_BAND ≥ 2) покрыт автоматически — вызывает тот же attn_batch;
5. каузальность: маска ядра не меняется; список блоков каузально отфильтрован по последней
   строке row-блока, поэтому видимые позиции не теряются: строки с меньшим qpos получают тот
   же список блоков, а их хвост обрезает каузальная маска ядра;
6. геометрия H=32/HKV=2/HD=128 и поддерживаемые тайлы — как у dense nemofa; иначе fallback;
7. хвостовой блок (P не кратен 256) усредняется по фактической длине; слайс за P не читается.

## 5. Сборка

bat-прецедент glm/2026-12-21_session/nemo-reuse-1221/build_nemoruse.bat:
vcvars64 (F:\Program Files\Microsoft Visual Studio\18\Professional), cmake -S
wt-sparse-nemo-1222/engine -B F:/tmp/build-sparse-nemo-1222 -G Ninja, набор флагов тот же
(STRATA_BUILD_NEMOTRON=ON, STRATA_GEOMETRY=q4_lite, CUDA 13.3, sm_86, остальные OFF),
build `cmake --build ... --target strata -- -j 8`. Сборка в фоне (# bg-ok), ожидание
wait-slice.sh кусками ≤500 c.

## 6. Тесты и гейты

1. G4 fast32k (≥3 прогона, окно 32k): копия run_fast32k.py (W14) в сеансовый каталог
   sparse-nemo-1222; ThinkingCap GGUF, prompt32k.txt, --max-ctx 32768 --max-new 64
   --vram-frac 0.96 --timing; руки: off (без env) и on (STRATA_NEMO_SPARSE=32);
   метрики pp_tok_s, gen_sha256, tg_step_median_s. Ожидание: gen-хэши расходятся
   (приближение by design) → decision=flag при работающем механизме.
2. Needle-гейт качества (ThinkingCap): needle-текст с иглой в середине →
   strata.exe --tokenize → ids-файл → прогоны off/on --prompt-ids-file --max-ctx 32768
   --max-new 64; критерий: факт иглы присутствует в ответе ON-руки (32k достаточно:
   sparse активен при P > 4096). При провале — k больше (64) или окно шире; при стойком
   провале — ARCHIVED с DECISION_RECORD.
3. Полные окна 160k/200k: копия run_full14.py (W14): prompt163840.txt (--max-ctx 165000),
   prompt204800.txt (--max-ctx 206000), --max-new 16 --vram-frac 0.96 --timing;
   руки off/on;timeout 480 на прогон. Первичная метрика — PP@160k и PP@200k (ставка
   +2–15%); TG должен оставаться в пределах шума (decode не меняется).
4. Семантика решения: progress — PP улучшен на обоих окнах и needle survived;
   no_change — выигрыш < 1%; regress — PP хуже или needle провален; critical_risk —
   падение/зависание/расхождение детерминизма при одинаковых env.

## 7. Риски

- качество (needle): главная мера — п. 6.2; при провале эскалация k/окна, затем ARCHIVED;
- overhead выбора при малых P: порог kSparseMinP = 4096;
- точность pooled-K в f16: накопление в f32, хранение f16 (score-доты в f32);
- VRAM: +≈1 МиБ — в бюджет 0.96 vram-frac укладывается (d_kpack уже держит ≈25 МиБ на 200k);
- batch_cap в рантайме меньше kMaxBatch: d_blist считается по фактическому batch_cap.

## 8. Ожидаемый эффект

Хвостовые батчи (P→200k): работа внимания ≈ (k + окно) * 256 ≈ 8700 позиций против 200k —
квадратичная часть FA-хвоста (24.0% PP) сжимается на порядок; общий PP@200k: реалистично
+2–8%, верх ≈1046 tok/s (честная оговорка: граница 1200 требует жертвы качеством, вне ставки).
TG@200k не меняется (decode-путь цел).