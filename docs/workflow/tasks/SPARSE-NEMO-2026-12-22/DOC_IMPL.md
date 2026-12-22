# DOC_IMPL — W9 «SPARSE-NEMO»: блочно-разреженный FA в 7 attention-слоях префилла nemotron

Задача: SPARSE-NEMO-2026-12-22. Ветка: task/SPARSE-NEMO-2026-12-22. Автор: H.

## Что добавлено

1. **Новый файл `engine/src/nemotron/gpu/sparse_fa.cuh`** (namespace `nemosparse`,
   импортирует `fa.cuh` и использует `nemofa::Cfg/SmemT/SmemLoT/mma16816/ldm_*` как есть):
   - `sparse_topk()` — ленивый getenv `STRATA_NEMO_SPARSE` (k, 0/нет = выкл), кламп
     `[1, kSparseMaxList - kSparseWin] = [1, 126]`;
   - константы: `kSparseBlock = 256`, `kSparseWin = 2`, `kSparseMinP = 4096`,
     `kSparseMaxNb = 1024`, `kSparseMaxList = 128`;
   - `tile_qs(Variant)` — число запросов row-блока тайла (4/8/16/12/2/1), чтобы выбор
     работал ровно с теми же row-блоками, что и FA-ядро;
   - `k_pool_kv` — grid `(nb, HKV)`, блок из HD=128 потоков: среднее K-блока по позициям
     (f32-накопление, f16-хранение), хвостовой блок — по фактической длине; чтение
     коалесцировано (128 потоков одной позиции = непрерывные 256 байт);
   - `k_block_select` — grid `(ceil(n/Qs), HKV)`, 256 потоков: pooled-q row-блока
     (среднее по Qs строкам × kG=16 голов), каузальный предел `b_max = min(nb-1,
     (p0+i0+Qs-1)/256)`, скорости `dot(pooled_q, pooled_k[b])`, принудительные записи
     (sink 0, окно b_max и b_max-1), top-k проходами параллельного argmax
     (warp-редукция max + min-индекса среди равных, затем редукция по 8 варпам;
     выбранный блок уходит из пула через `sc = -INF`), сортировка списка по возрастанию,
     запись в `d_blist` с -1-паддингом до `blist_stride = topk + 2`;
   - `k_fa_prefill_sparse<Qs, Slice, F16LO>` — тело `k_fa_prefill` (fa.cuh:191-435)
     байт-в-байт, кроме цикла слайсов: внешний цикл по спискам блоков row-блока,
     внутренний `c0 = blk*256 .. min(blk*256+256, P)` шагом kSlice; каузальная маска
     `col < ncol && c0 + col <= qpos`, онлайн-softmax (двухслотовые m/l, регистровые
     m0/m8), F16LO-зеркало и FA_PHASE-счётчики сохранены; decode-режим (c_per/part_acc)
     в sparse-ядро не переносился — только префилл;
   - `launch_one_sparse<>` — по образцу `nemofa::launch_one` (cudaFuncSetAttribute
     carveout + max dynamic shared, проверка shape, sticky-error);
   - `nemosparse_launch(...)` — обвязка: проверка topk/stride/геометрии
     (`nemofa_geometry`: H=32, HKV=2, HD=128)/тайла/P/ctx/доступности/optin-shared/shape,
     `nb = ceil(P/256) ≤ kSparseMaxNb`, затем на одном потоке: `k_pool_kv` →
     `k_block_select` → dispatch sparse-ядра по тайлу. Возврат false = вызывающий
     оставляет dense-запуск.
2. **`internal.hpp`** — поля Impl `d_kpool` (`__half*`, `[kSparseMaxNb][2][key_len]`)
   и `d_blist` (`int*`, `[ceil(batch_cap/Qs)][2][topk+2]`) рядом с `d_kpack/d_vpack`.
3. **`init.cu`** — освобождение `d_kpool/d_blist` в деструкторе и в `batch_set` при
   `nb_new < 256` (вместе с `d_kpack/d_vpack`: decode-размерный cap освобождает их
   под expert-слоты).
4. **`prefill_layers.cu`** — include `sparse_fa.cuh` и wiring в `attn_batch`: при
   `fa_on && fsh_ok && sparse_topk() > 0 && P > kSparseMinP` — ленивое выделение
   `d_kpool/d_blist` (по `batch_cap`), вызов `nemosparse_launch` с теми же
   `grid/block/fa_tile/fa_counters`; при любом отказе — прежний `nemofa_launch`, а за
   ним per-token fallback. Band-путь (`STRATA_NEMO_BAND`) покрыт тем же `attn_batch`.

## Инварианты

- `STRATA_NEMO_SPARSE` не задан или 0 → sparse-ветка не выполняется вовсе: путь
  байт-идентичен main (единственное изменение в `attn_batch` — структура условия,
  результат запуска тот же);
- decode-путь (`decode.cu`, `nemofa_launch` c k1x64) не тронут;
- каузальность: маска ядра не меняется, выбор каузально отфильтрован по последней
  строке row-блока;
- ON меняет вывод по замыслу (приближение dense-внимания); детерминизм при одинаковых
  env сохраняется;
- геометрия H=32/HKV=2/HD=128 обязательна (иначе отказ → dense).

## Память

- `d_kpool`: 1024 × 2 × 128 × 2 B = 0.5 МиБ (при P=200k реально ~0.4 МиБ);
- `d_blist`: (32768/4) × 2 × 34 × 4 B ≈ 2.2 МиБ при batch_cap=32768 и topk=32.