# manual-ncsy.md — разбор ~47 «ручных» ханков зоны `engine/src/nemochonk/sycl/ncsy`

Мерж: `sync/upstream-03bfd7fa6` ← `upstream/main` (`03bfd7fa6`), merge-base `233fe3b3d`.
Диффы: `diffs/ncsy_{engine,moe,main,serve}.cpp.diff`. Зона расщеплена: entry-скелеты
`ncsy_*.cpp` + части `*.cuh`; ханки апстрима приземляются в части, а не в entry.

Итог проверки: **все 47 ханков уже перенесены в рабочем дереве** (частично скриптом
`apply_split_hunks.py`, преимущественно вручную другими исполнителями). Задача свелась к
поханковой верификации по уникальным маркерам `+`-блоков + статическим проверкам. Ни одна
правка файлов не потребовалась; конфликтов (`^<<<<<<<`) в зоне нет. Решения: `upstream` —
перенос дословный в логически то же место; `delta` — содержание дословное, но место изменилось
из-за нашего сплита; `hybrid` — перенос с адаптацией к нашему контексту; `drop` — не требуется.

## ncsy_engine.cpp (30 ханков)

| файл:номер | что делает апстрим | где у нас (путь:строки) | решение | что сделано | evidence |
|---|---|---|---|---|---|
| ncsy_engine.cpp:1 | `Engine::enumerate_l0_gpus()` (L0-первенство, dev-list) + ctor `Engine(const sycl::device&,int,int,int)` | ncsy_engine_gguf.cuh:36, :56; объявление ncsy_engine.hpp:219, :569-570 | upstream | уже в дереве (скрипт+вручную) | `grep -n 'enumerate_l0_gpus\|Engine::Engine(const sycl::device' ncsy_engine_gguf.cuh` → 36, 56 |
| ncsy_engine.cpp:2 | load(): запись `dev_idx`, применение `op.layer_begin/layer_end` (Issue #12329) | ncsy_engine_gguf.cuh:164; поля Opts hpp:144-147, Engine hpp:221-226 | upstream | уже в дереве | `grep -n 'dev_idx = op.dev_idx' ncsy_engine_gguf.cuh` → 164 |
| ncsy_engine.cpp:3 | `owned_dsa`/`eff_par`: DSA-кольца только для owned-слоёв (owns_layer_idx) | ncsy_engine_gguf.cuh:471 | upstream | уже в дереве | `grep -n 'int owned_dsa' ncsy_engine_gguf.cuh` → 471 |
| ncsy_engine.cpp:4 | pin[i]/tiles_ring_h/rows_ring_h/pos_ring_h через `halloc<T>` (pinned-host с фолбэком) | ncsy_engine_gguf.cuh:505+; halloc hpp:582-588 | upstream | уже в дереве | `grep -n 'pin\[i\] = halloc' ncsy_engine_gguf.cuh` → 505 |
| ncsy_engine.cpp:5 | items_h/bitems_h/idx_h/zin_h через halloc | ncsy_engine_gguf.cuh:568-570 | upstream | уже в дереве | `grep -n 'items_h = halloc' ncsy_engine_gguf.cuh` → 568 |
| ncsy_engine.cpp:6 | env-переключатели adaptive (NCSY_ADAPTIVE_CACHE/HEAT_HALF/PROMO_STEP/PROMO_BULK), `if (o.parallel > 1) alloc_extra_slots();` | ncsy_engine_gguf.cuh:623; поля hpp:404-431 | upstream | уже в дереве | `grep -n 'if (o.parallel > 1) alloc_extra_slots' ncsy_engine_gguf.cuh` → 623 |
| ncsy_engine.cpp:7 | бюджет VRAM-чанков по фактическим allocated bytes + ownership-фильтр слоя | ncsy_engine_gguf.cuh:749, :774-786 | upstream | уже в дереве | `grep -n 'chunk_alloc_bytes' ncsy_engine_gguf.cuh` → 749 |
| ncsy_engine.cpp:8 | cgroup v1/v2 лимиты RAM-бюджета экспертов (read_u64, memory.max) | ncsy_engine_state.cuh:69-90 | delta | уже в дереве (сплит: load-хвост у нас в state.cuh) | `grep -n 'read_u64' ncsy_engine_state.cuh` → 70 |
| ncsy_engine.cpp:9 | ownership-фильтр RAM-тира (layer_end ≥ 0 → owned-проверка по слоту) | ncsy_engine_state.cuh (RAM-tier блок) | delta | уже в дереве | маркер `if (layer_end >= 0)` + `bool owned` в state.cuh |
| ncsy_engine.cpp:10 | `shadow_all` для GGUF-адаптивного кэша; ветка pp_arena | ncsy_engine_state.cuh:225-233 | upstream | уже в дереве | `grep -n 'shadow_all' ncsy_engine_state.cuh` → 225 |
| ncsy_engine.cpp:11 | pg_bud-цикл по `n_tail`; печать «resident experts»; `heat_init()` | ncsy_engine_state.cuh:309-314 | upstream | уже в дереве | `grep -n 'heat_init();' ncsy_engine_state.cuh` → 314 |
| ncsy_engine.cpp:12 | `madvise(MADV_DONTNEED)` (не-Windows) после populate VRAM+RAM тиров | ncsy_engine_state.cuh:315-322 | upstream | уже в дереве; `<sys/mman.h>` есть в ncsy_engine.hpp:45 | `grep -n 'MADV_DONTNEED' ncsy_engine_state.cuh` → 319 |
| ncsy_engine.cpp:13 | alloc_state(): owns_layer_idx-фильтр + `slots.clear()` | ncsy_engine_state.cuh (~421, `slots.clear()` :490) | upstream | уже в дереве | `grep -n 'owns_layer_idx' ncsy_engine_state.cuh` |
| ncsy_engine.cpp:14 | инициализация s0/`num_slots=1`/`bound_slot=0` (multi-slot base) | ncsy_engine_state.cuh:492-501 | upstream | уже в дереве | `grep -n 'SlotState s0' ncsy_engine_state.cuh` → 492 |
| ncsy_engine.cpp:15 | reset(): `emb_raw_h` halloc; `slots[bound_slot].past=0`; `qc.wait()`; начало `alloc_extra_slots` | ncsy_engine_state.cuh:517, :560, :578 | upstream | уже в дереве | `grep -n 'emb_raw_h = halloc' ncsy_engine_state.cuh` → 517 |
| ncsy_engine.cpp:16 | определения `alloc_extra_slots`/`bind_slot`/`reset_slot` (~93 строк, kMaxParallel-кольца) | ncsy_engine_state.cuh:578, :644, :659; объявления hpp:638-641 | upstream | уже в дереве | `grep -n 'void Engine::alloc_extra_slots\|bind_slot\|reset_slot' ncsy_engine_state.cuh` → 578/644/659 |
| ncsy_engine.cpp:17 | trim_state: staged-вектор evicted-ExpDev вместо точечных memcpy | ncsy_engine_state.cuh:726 | upstream | уже в дереве | `grep -n 'staged.push_back(d)' ncsy_engine_state.cuh` → 726 |
| ncsy_engine.cpp:18 | restore: `restored_ed_ids/staged` накопление | ncsy_engine_state.cuh:748, :806-807 | upstream | уже в дереве | `grep -n 'restored_ed_ids' ncsy_engine_state.cuh` → 748 |
| ncsy_engine.cpp:19 | restore: батч-memcpy ed_d по restored-массивам | ncsy_engine_state.cuh:816-817 | upstream | уже в дереве | `grep -n 'restored_ed_staged\[i\]' ncsy_engine_state.cuh` → 817 |
| ncsy_engine.cpp:20 | kv_grow_ensure: синхронизация kc/vc/ikc/iv в `slots[bound_slot]` | ncsy_engine_state.cuh:957 | upstream | уже в дереве | `grep -n 'slots\[static_cast<size_t>(bound_slot)\].kc = kc' ncsy_engine_state.cuh` → 957 |
| ncsy_engine.cpp:21 | kv_grow_shrink_reset: то же для shrink | ncsy_engine_state.cuh (~990) | upstream | уже в дереве | второй match того же grep |
| ncsy_engine.cpp:22 | gdp_layer: `multi_slots`-ветка (per-slot conv по Tn) | ncsy_engine_layers.cuh:86+ | upstream | уже в дереве | `grep -n 'multi_slots != nullptr' ncsy_engine_layers.cuh` → 86 |
| ncsy_engine.cpp:23 | dsa_layer: `multi_slots`-ветка (any_sparse, per-slot KV) | ncsy_engine_layers.cuh:206+ | upstream | уже в дереве | `grep -n 'multi_slots != nullptr' ncsy_engine_layers.cuh` → 206 |
| ncsy_engine.cpp:24 | touch/record_miss: `heat_add(i,1.0)`, adaptive-пропуск hits-политики | ncsy_engine_layers.cuh:438, :443 | upstream | уже в дереве | `grep -n 'heat_add(i, 1.0)' ncsy_engine_layers.cuh` → 438 |
| ncsy_engine.cpp:25 | адаптивный кэш целиком: heat_init/heat_advance/pick_swaps/start_swap/verify_cache/bulk_exchange (~190 строк) | ncsy_engine_layers.cuh:463-620; объявления hpp:404-431 | upstream | уже в дереве | `grep -n 'void Engine::heat_init' ncsy_engine_layers.cuh` → 463 |
| ncsy_engine.cpp:26 | launch_pending_promos: adaptive-ветка (pick_swaps/start_swap) | ncsy_engine_layers.cuh (~640-700) | upstream | уже в дереве | вызов `pick_swaps(` в layers.cuh |
| ncsy_engine.cpp:27 | complete_active_promos: `ed_upd_n/ed_upd_cap`-батч, staged memcpy, освобождение swapped_out | ncsy_engine_layers.cuh:707-746 | upstream | уже в дереве | `grep -n 'ed_upd_n + 2 > ed_upd_cap' ncsy_engine_layers.cuh` → 735 |
| ncsy_engine.cpp:28 | prefill_chunk: `bulk_due`/`bulk_exchange()`, `heat_advance(n)` | ncsy_engine_layers.cuh:986-987 | upstream | уже в дереве | `grep -n 'bulk_due = true' ncsy_engine_layers.cuh` → 986 |
| ncsy_engine.cpp:29 | prefill: `slots[bound_slot].past = past` | ncsy_engine_layers.cuh:1012 | upstream | уже в дереве | `grep -n 'bound_slot)\].past = past' ncsy_engine_layers.cuh` → 1012 |
| ncsy_engine.cpp:30 | forward_stage0/forward_stage1/forward_multi/forward_stage0_multi/forward_stage1_multi (~131 строк) | ncsy_engine.cpp:39, :54, :77, :104, :131; объявления hpp:644-648 | upstream | уже в дереве (живут в entry — не в части) | `grep -n 'void Engine::forward_stage0' ncsy_engine.cpp` → 39 |

## ncsy_moe.cpp (11 ханков)

| файл:номер | что делает апстрим | где у нас (путь:строки) | решение | что сделано | evidence |
|---|---|---|---|---|---|
| ncsy_moe.cpp:1 | early-route: копировать idx_h при `Tn==1 || (Tn>=7 && n_resident<ents.size())`; хранить ev_idx | ncsy_moe_layer.cuh:67-73 | upstream | уже в дереве | `grep -n 'Tn >= 7 && n_resident' ncsy_moe_layer.cuh` → 67 |
| ncsy_moe.cpp:2 | moe_early_finish: `if (em.has_ev_idx) em.ev_idx.wait();` | ncsy_moe_layer.cuh:100; поля EarlyMoeState hpp:478-487 | upstream | уже в дереве | `grep -n 'has_ev_idx' ncsy_moe_layer.cuh` → 100 |
| ncsy_moe.cpp:3 | валидация `eid`: throw при вне [0,512) | ncsy_moe_layer.cuh:121-123 | upstream | уже в дереве | `grep -n 'invalid routed expert id' ncsy_moe_layer.cuh` |
| ncsy_moe.cpp:4 | `n_cpu_jobs += nm_cpu`; null-slab throw в solo-dispatch | ncsy_moe_layer.cuh:202, :218 | upstream | уже в дереве | `grep -n 'null expert slab on GPU dispatch' ncsy_moe_layer.cuh` |
| ncsy_moe.cpp:5 | ev_it1/ev_it2 + `ext_oneapi_submit_barrier` перед kernel | ncsy_moe_layer.cuh:230-244 | upstream | уже в дереве | `grep -n 'ext_oneapi_submit_barrier({ev_it1' ncsy_moe_layer.cuh` |
| ncsy_moe.cpp:6 | batch-dispatch: null-slab throw; `slab = exp_dev[ei] ? exp_dev[ei] : exp_host[ei]` | ncsy_moe_layer.cuh:305 | upstream | уже в дереве | `grep -n 'null expert slab on batch GPU dispatch' ncsy_moe_layer.cuh` |
| ncsy_moe.cpp:7 | `n_staged += n_unique_ovf` | ncsy_moe_layer.cuh:326 | upstream | уже в дереве | `grep -n 'n_staged += n_unique_ovf' ncsy_moe_layer.cuh` |
| ncsy_moe.cpp:8 | ev_bt1/ev_bt2 barrier для batch | ncsy_moe_layer.cuh:350-352 | upstream | уже в дереве | `grep -n 'ext_oneapi_submit_barrier({ev_bt1' ncsy_moe_layer.cuh` |
| ncsy_moe.cpp:9 | moe_layer: null-slab throw (тот же паттерн) | ncsy_moe_layer.cuh:596 | upstream | уже в дереве | `grep -n 'null expert slab on batch GPU dispatch' ncsy_moe_layer.cuh` → 596 |
| ncsy_moe.cpp:10 | CSR counting-sort `exp_cnt[512]/exp_off[513]/byexp_flat` вместо vector<vector> | ncsy_moe.cpp:110-126 | upstream | уже в дереве (ханк 10 перенесён ранее) | `grep -n 'exp_off\[e + 1\] = exp_off\[e\]' ncsy_moe.cpp` → 115 |
| ncsy_moe.cpp:11 | цикл по `eb..ee` через byexp_flat; `heat_add`-вес `exp_cnt[e]-1`; `R = exp_cnt[e]` | ncsy_moe.cpp:130-131, :178, :181-183 | upstream | уже в дереве (ханк 11 перенесён ранее) | `grep -n 'const int eb = exp_off\[e\]' ncsy_moe.cpp` → 181 |

## ncsy_main.cpp (3 ханка)

| файл:номер | что делает апстрим | где у нас (путь:строки) | решение | что сделано | evidence |
|---|---|---|---|---|---|
| ncsy_main.cpp:1 | парсинг `--parallel N` (кламп 1..kMaxParallel) | ncsy_main_entry.cuh:118 | upstream | уже в дереве | `grep -n '"--parallel"' ncsy_main_entry.cuh` → 118 |
| ncsy_main.cpp:2 | dual-GPU вход: enumerate_l0_gpus, NCSY_SINGLE_GPU/NCSY_SPLIT, E0/E1, run_serve_multi/dual | ncsy_main_entry.cuh:140-161 | upstream | уже в дереве | `grep -n 'NCSY_SPLIT' ncsy_main_entry.cuh` → 143 |
| ncsy_main.cpp:3 | `NCSY_CACHE_VERIFY` → E.verify_cache() | ncsy_main_entry.cuh:~421 | upstream | уже в дереве | `grep -n 'NCSY_CACHE_VERIFY' ncsy_main_entry.cuh` |

## ncsy_serve.cpp (10 ханков)

| файл:номер | что делает апстрим | где у нас (путь:строки) | решение | что сделано | evidence |
|---|---|---|---|---|---|
| ncsy_serve.cpp:1 | includes `<exception>`, `<unordered_set>` | ncsy_serve.cpp:12, :16 | delta | уже в дереве (в нашем списке не было — добавлены при переносе) | `grep -n '#include <exception>' ncsy_serve.cpp` → 12 |
| ncsy_serve.cpp:2 | ckpt_save: `complete_active_promos(); qc.wait();` перед снапшотом | ncsy_serve.cpp:83-84 | upstream | уже в дереве | `grep -n 'complete_active_promos' ncsy_serve.cpp` → 83 |
| ncsy_serve.cpp:3 | большой блок: slots-версии ckpt_save_slot/ckpt_restore_slot, pipe_pp_enabled/pipe_slice_ms/choose_pipe_chunk, PinnedStageBuf, prefill_dual_pipelined (+209) | ncsy_serve.cpp:107-470 (внутри анонимного namespace :20-507) | upstream | уже в дереве | `grep -n 'ckpt_save_slot\|prefill_dual_pipelined' ncsy_serve.cpp` → 107/202 |
| ncsy_serve.cpp:4 | GpuSampler: `sample_one_at(row, ...)` (readout по строке, d_part_max/filter_offset) | ncsy_serve.cpp:475; поля GpuSampler :393-424 | hybrid | уже в дереве (ханк 4 — ранее перенесён другим исполнителем) | `grep -n 'sample_one_at' ncsy_serve.cpp` → 475 |
| ncsy_serve.cpp:5 | INFO-строка: поля kv_resident/kv_grow убраны апстримом; baseline-счётчики `c_h/c_m/...` | ncsy_serve.cpp:534, :725 | hybrid | уже в дереве: формат INFO приведён к апстримному, наши лишние поля убраны | `grep -n 'const long c_h = e.n_hit' ncsy_serve.cpp` → 725 |
| ncsy_serve.cpp:6 | удаление `kv_ensure_capacity(...)` из serve-пути (−8) | — (удалено) | upstream | уже в дереве — греп `kv_ensure_capacity` в ncsy_serve.cpp пуст | `grep -c 'kv_ensure_capacity' ncsy_serve.cpp` → 0 |
| ncsy_serve.cpp:7 | baseline счётчиков кэша до генерации | ncsy_serve.cpp:725 | upstream | уже в дереве | тот же grep, что h5 |
| ncsy_serve.cpp:8 | финальная статистика: `NCSY_CACHE_STATS` блок (dh/dm/delta, np-нормировка) | ncsy_serve.cpp:787+ | upstream | уже в дереве | `grep -n 'NCSY_CACHE_STATS' ncsy_serve.cpp` → 787 |
| ncsy_serve.cpp:9 | удаление старого `print_dispatch_stats`-блока (−) | — | upstream | уже в дереве | `grep -c 'print_dispatch_stats' ncsy_serve.cpp` → 0 |
| ncsy_serve.cpp:10 | новые `run_serve_dual` (176 строк) и `run_serve_multi` (575 строк) | ncsy_serve_dual.cuh:4, ncsy_serve_multi.cuh:4 (untracked, СОЗДАНЫ, не переписывать); декларации ncsy_serve.hpp | delta | определения на месте, вызовы из main — на месте, mtp-сигнатура согласована; НЕ подключены include'ом (решение пользователя) | `grep -n 'int run_serve_dual' ncsy_serve_dual.cuh` → 4 |

## (а) Новые части и точные `#include`-строки (вносит пользователь)

Файлы уже созданы (untracked): `ncsy_serve_dual.cuh`, `ncsy_serve_multi.cuh`. Определения должны
попасть в TU **внутри `namespace ncsy`**, после закрытия анонимного namespace, т.к. они используют
его хелперы (`ckpt_save/restore(_slot)`, `lcp`, `pipe_pp_enabled`, `pipe_slice_ms`, `PinnedStageBuf`,
`prefill_dual_pipelined`, `GpuSampler`, `sample_one_at`, `ncsy_random_seed`):

В `engine/src/nemochonk/sycl/ncsy/ncsy_serve.cpp` между строкой 507 (`}  // namespace`) и строкой
814 (`}  // namespace ncsy`) — рекомендуемая точка: непосредственно перед `}  // namespace ncsy`,
т.е. вставить две строки:

```cpp
#include "ncsy_serve_dual.cuh"
#include "ncsy_serve_multi.cuh"
```

Обе части самодостаточны (баланс скобок 0/0 каждая); проверка TU
`ncsy_serve.cpp + dual + multi` = braces 0, parens 0, #if/#endif 0. Зависимостей на сущности из
тела `run_serve` (509–813) нет. Часть multi использует `mtp_spec_cycle(..., &e0, h_stage.data())` —
сигнатура с `Engine* peer0 = nullptr, float* h_stage = nullptr` уже в ncsy_mtp.hpp:175-178,
реализация peer0 — ncsy_mtp.cpp:865-868, :1045-1093. `<mutex>/<thread>/<condition_variable>` идут
через ncsy_engine.hpp. В CMake .cuh-файлы перечислять не нужно.

## (б) Правки conflicted-файлов зоны

Нет. `grep -c '^<<<<<<<' *.cpp *.hpp *.cuh` в зоне = 0 (мердж без конфликтов в ncsy; ханки
применялись поверх staged-версии).

## (в) Нерешённое и почему

1. **Include-строки для dual/multi** — намеренно не внесены: подключение решает пользователь
   (границы задачи). Без них линковка `ncsy_main_entry.cuh:154-155` не сойдётся.
2. **LAYOUT.md** устарел (перечисляет несуществующие `ncsy_engine_common/impl/loaders.cuh`, не
   упоминает `ncsy_engine_gguf/state/layers.cuh` и новые serve-части) — файл вне разрешённой зоны,
   правка на усмотрение пользователя.
3. **Ручная сверка семантики 47 ханков** сделана верификацией по маркерам; дословное diff-vs-file
   сравнение всех +-строк не выполнялось (dry-run `apply_split_hunks.py` даёт applied 0/47 — old-блоки
   больше не матчатся, т.к. код уже изменён переносами; это ожидаемо и подтверждает «остатка нет»).
4. `ncsy_engine.hpp` правился скриптом ранее (7/7 ханков объявлений) — перепроверено: все объявления
   новых методов/полей присутствуют.

## (г) Риски сборки ncsy

- **Высокий**: `run_serve_dual/run_serve_multi` вызваны из `ncsy_main_entry.cuh:154-155`, но
  определений пока ни в одном TU → undefined symbol при линковке до добавления include (см. (а)).
- Средний: порядок include частей в serve критичен только к видимости анонимного namespace —
  вставка ДО строки 507 (внутрь анонимного) тоже компилируема, но даст внутреннее связывание и
  несовпадение с декларациями в ncsy_serve.hpp; вставка после 814 — вне namespace ncsy → ошибка.
- Низкий: `madvise`-блок закрыт `#if !defined(_WIN32)`; `sys/mman.h` условно подключён в hpp.
- Статические проверки пройдены: TU-цепочка engine (entry+gguf+state+layers) braces 0 / parens 0;
  moe TU (entry −4 + layer +4) = 0; main TU = 0; все изменённые файлы ifdepth 0, ifmin 0
  (ни одного «висячего» #endif); базовые несоответствия naive-парсера на HEAD не воспроизводятся
  корректным state-machine парсером.
- NCSY_DG2 в CMakeLists (staged +5) — fork-side, к ханкам апстрима отношения не имеет.
