# Ручные ханки зоны `engine/src/nemochonk/**` — merge `upstream/main` = `03bfd7fa6`

Worktree: `C:/Projects/Strata-3060Ti/tmp/wt-merge-03bfd`, ветка `sync/upstream-03bfd7fa6`, merge-base `233fe3b3d`.
Всего разобрано 22 ханка. Классы решений: `upstream` (перенесено как у апстрима), `hybrid` (перенесено с адаптацией под нашу структуру),
`ours` (оставлена наша семантика, региона для переноса нет), `defer` (правка требуется в файле с conflict-маркерами — её вносите вы).

Все правки внесены точечно, только внутри `engine/src/nemochonk/`; файлы с маркерами (`ncx_main.cu`, `ncx_kernels.cu`,
`ncx_pack.hpp`, `ncx_cpu_expert_avx2q.cpp`) не редактировались. Endings сохранены: все затронутые файлы в этом worktree — CRLF
(`grep -c '\r$'` = число строк), новых частей это тоже касается.

## Зона A — `ncx/`, `kernels/`, `tests/`

| файл:номер | что делает апстрим (алгоритм) | где живёт у нас | решение | что сделано | evidence |
|---|---|---|---|---|---|
| `ncx_main.cu:66` | При стриминг-KV (`kv_stream_on && d.kv_stream.h_kc`) перед дописыванием окна сбрасывать VRAM-hot-кэш строк `[p0, p0+T)`: `launch_kv_hot_forget(d_tok_to_slot, d_slot_tok, p0, T, st)`, иначе переписанные draft'ы остаются в resident-кэше | `ncx/ncx_main_layers.cuh:701-706` — наш `run_dsa` пишет KV прямо в `d.kc/d.vc`, ветки `kv_stream_on && h_kc` нет | `ours` (+ `upstream` для определений) | Тело `run_dsa` не трогали; само ядро/launch-ер вынесены в новую часть `ncx/ncx_kernels_kv_hot.cuh`, чтобы объявления из `ncx_kernels.hpp` имели определения | `grep -n "local_mir_kc\|eff_kc\|hot_cache_engaged" ncx/ncx_main_layers.cuh` → пусто; `grep -n "kv_stream_on" ncx/ncx_main_layers.cuh` → только 506-519 (`reset_hot_cache`/`reset_host_tail`) |
| `ncx_main.cu:67` | В `copy_host_to_dev(0, p0, mk, mv, mik, st)` добавлять 7-й аргумент `kv_ssd_spill_on ? &kv_ssd_stage : nullptr` — зеркалируемые на GPU строки холодного tier тоже уходят на SSD | `ncx/ncx_main_prefill.cuh:331-333` — наш pp-путь (`begin_dsa_mirror`) | `ours` (апстрим-семантика уже есть) | Правка не требовалась: аргумент уже передаётся | `sed -n '331,333p' ncx/ncx_main_prefill.cuh` → `kv_ssd_spill_on ? &kv_ssd_stage : nullptr` |
| `ncx_main.cu:68` | То же для `copy_dev_to_host(...)` + расширение условия ветки `kv_host_dma` на `(kv_host_dma \|\| ssd_spill)` с доп. условием `p0+T > ram_cells` + новая ветка «prefix-mode bulk-DMA append» (писать в `d_res_kc/d_res_vc`, потом один DMA) | `ncx/ncx_main_prefill.cuh:346-347` (тот же вызов), ветки `kv_stage`/prefix-mode в нашем `run_dsa` нет | `ours` (частично уже учтено) | Ссюдовый аргумент уже есть у нас; новые ветки не переносились — у `run_dsa` нет стриминг-каркаса | `grep -n "copy_dev_to_host" ncx/ncx_main_*.cuh` → только `ncx_main_prefill.cuh:346`; `grep -c "kv_stage" ncx/ncx_main_layers.cuh` → 0 |
| `ncx_main.cu:69` | Замена ручной формулы `!hot_cache_engaged && p0 < res_cells → rT = min(T, res_cells-p0)` на хелпер `idx_rows_to_vram(p0, T)` (учитывает hot-кэш и SSD-tier) в 4 местах + новая prefix-mode indexer-ветка `idx_rows_to_vram(p0,T) == T` | `ncx/ncx_main_prefill.cuh:355` — вызов `idx_rows_to_vram` уже используется у нас | `ours` (уже применено в нашем аналоге) | Хелпер объявлен в `ncx/ncx_kv_stream.hpp:574`; в `run_dsa` переносить нечего | `grep -n "idx_rows_to_vram" ncx/ncx_kv_stream.hpp ncx/ncx_main_prefill.cuh` → 574 / 355 |
| `ncx_main.cu:70` | E9-детерминизм: широкие verify-окна (`record_hist && T > 8`) клампят `dyn_tile` в ≤ 8 строк, чтобы индексирование/topk шли теми же 8-рядными slices, что и T=1 (0-ULP) | `ncx/ncx_main_layers.cuh:723-724` (внутри блока `dyn_tile`, `run_dsa` с 701) | `upstream` | Добавлены 2 строки после блока `dyn_tile` (comment + `if (record_hist && T > 8) dyn_tile = std::min(dyn_tile, 8);`) | `sed -n '716,726p' ncx/ncx_main_layers.cuh` |
| `ncx_main.cu:71` | topk-детерминизм: (1) быстрый параллельный путь разрешён и для окон T>8, если `record_hist`; (2) при `topk_fast` и `tc ≤ 4` и `p0+t0 ≥ DSA_TOPK` пробовать много-блочный `launch_topk_det_fast_mb` (env `NCX_TOPK_MB`), иначе `launch_topk_det_fast`; (3) `pmark("dsa_topk")` после блока | `ncx/ncx_main_layers.cuh:735-749` (блок `if (det_topk)` в `run_dsa`) | `upstream` | Блок переписан целиком, отступ 16 пробелов как в соседнем коде; continuation-строка `launch_topk_par` выровнена | `grep -n "NCX_TOPK_MB" ncx/ncx_main_layers.cuh` → 741; API: `ncx/ncx_kernels.hpp:157 launch_topk_det_fast_mb` (+ определение `ncx/ncx_kernels_gdp_topk.cuh`, есть в HEAD) |
| `ncx_main.cu:72` | E9 для MQA: при `record_hist && T > 8`Attention tile'ится чанками ≤ 8 токенов (split-K слоты `tb*32`), иначе прежний whole-row-путь `launch_mqa_prefill_whole_row` | `ncx/ncx_main_forward.cuh:2-30` (хвост `run_dsa`, `pmark("dsa_mqa")` на 31) | `hybrid` | Вставлена E9-ветка; адаптация под наши имена: KV-указатели `d.kc/d.vc` (у апстрима `eff_kc/eff_vc`, которых у нас нет), `use_tc_mqa = nc_device_sm_version(0) >= 80` вместо `!eff_kv_is_host` | `sed -n '1,31p' ncx/ncx_main_forward.cuh`; ёмкость: `ncx_main_experts_setup.cuh:298 split_slots = std::max<size_t>(T, 256)` ⇒ `8*32 ≤ cap`, FATAL-ветка не срабатывает |
| `ncx_kernels.cu:7` | `launch_gemv_iq_bf16` (CUDA-ветка, `#else` от `STRATA_USE_HIP`): потолок `M` для IQ-trunk GEMV поднят с 8 до 16 строк — окон verify T≤16 идут быстрым путём | `ncx/ncx_kernels.cu:2624` — в апстрим-блоке файла; в HEAD это `ncx_kernels.cu:189` (entry-остаток) | `defer` | Файл с маркерами, не трогала. Требуется: в `launch_gemv_iq_bf16` заменить `M >= 1 && M <= 8 && K <= 12288` на `M >= 1 && M <= 16 && K <= 12288` | `git show HEAD:…/ncx_kernels.cu \| sed -n '179,195p'` |
| `ncx_kernels.cu:8` | То же для `launch_gemv_iq_f32` | `ncx/ncx_kernels.cu` (HEAD-строка 204) | `defer` | Требуется та же замена `M <= 8` → `M <= 16` во `launch_gemv_iq_f32` | `git grep -n "M >= 1 && M <= 8 && K <= 12288" HEAD -- ncx/ncx_kernels.cu` → 189, 204 |
| `ncx_kernels.cu:9` | Новое ядро `k_kv_hot_forget(tok_to_slot, slot_tok, p0, n)`: для строк `[p0,p0+n)` обнуляет двустороннюю карту (`slot_tok[s] = -1; tok_to_slot[p0+i] = -1`) | `ncx/ncx_kernels.cu` HEAD-регион 267-296 (`KvHotCacheMeta`, `k_kv_hot_init_prefix`) — entry-файл в конфликте | `upstream` (через новую часть) | Вынесено в `ncx/ncx_kernels_kv_hot.cuh` | `git show HEAD:…/ncx_kernels.cu \| grep -n "k_kv_hot"` → 267/276/284/376; объявление `ncx/ncx_kernels.hpp:288` |
| `ncx_kernels.cu:10` | Launch-ер `launch_kv_hot_forget` (`n ≤ 0` → no-op, grid `(n+255)/256 × 256`) | то же | `upstream` (новая часть) | В `ncx/ncx_kernels_kv_hot.cuh` | `grep -n "launch_kv_hot_forget" ncx/ncx_kernels.hpp` → 288 |
| `ncx_kernels.cu:11` | E12-довешка: ядро `k_kv_hot_scatter_staged` (uint4-копирование K/V-строк из staged-буфера в resident-слоты, 128×128, `tid<row_u4` — K, `tid≥64` — V) + `launch_kv_hot_plan_only` (только `k_kv_hot_plan`, без copy) + `launch_kv_hot_scatter_staged` (grid = min(rows,128)) | `ncx/ncx_kernels.cu` HEAD-регион 376-422 (`k_kv_hot_copy`, `launch_kv_hot_fetch`) | `upstream` (новая часть) | В `ncx/ncx_kernels_kv_hot.cuh` (61 строка, скобки 8/8, единственная «лишняя» `)` — в комментарии) | `grep -n "launch_kv_hot_plan_only\|launch_kv_hot_scatter_staged" ncx/ncx_kernels.hpp` → 296, 300; сигнатуры сверены 1:1 |
| `nc_unit_test.cpp:1` | Новый тест `test_gdp_recurrence_block_11642()`: побайтовый parity 8-токенного Gram-рекуррентного блока `k_gdp_recurrence_block` против fp32-референса (bf16-in/out, `nc_gdp_recurrence`), плюс вызов из `main()`; у нас вызов уже был, а определения нет → `nc_unit_test` не линковался | `engine/src/nemochonk/tests/unit_test_split_serve.cuh:758` (вызов), определения не было ни в одной части | `upstream` (новая часть) | Тест перенесён verbatim в `tests/unit_test_kv_ssd.cuh:5-123`; сигнатуры сверены: `kernels/kernels.hpp:241-247`, `f32_to_bf16`/`bf16_to_f32` — `tests/unit_test_core.cuh` | `grep -rn "test_gdp_recurrence_block_11642" tests/` → только вызов + новая часть |
| `nc_unit_test.cpp:2` | Новый тест `test_kv_ssd_spill_e12()`: parity планировщика E12 (`kv_stream_plan` c SSD-tier: `ram_cells < max_ctx`, `ssd_spill`) и gather-пути — строки индексов, попавшие в cold tier, сравниваются с host-референсом, проверяются `idx_rows_to_vram`, `ssd_spill`, `gather_misses_into_stage` | `engine/src/nemochonk/ncx/ncx_kv_stream.hpp:394/574/844/898` | `upstream` (новая часть) | Тест в `tests/unit_test_kv_ssd.cuh:129-212`; для него в `tests/unit_test_core.cuh:17-18` добавлены `#include "ncx/ncx_kv_stream.hpp"` и `"ncx/ncx_gdp_halo_plan.hpp"` | `grep -n "ncx_kv_stream.hpp" tests/unit_test_core.cuh` → 17 |
| `nc_kernels.cu:1` | `k_gdp_recurrence_warp128x8`: суммы `k_sq/kv/q_sq/o` переписаны на вложенные `fmaf(...)` вместо плоских `+` — фиксируют порядок FMA, чтобы тайлинг 128×8 давал бит-в-бит те же числа, что и блочная версия (детерминизм verify-окон) | `engine/src/nemochonk/kernels/kernels_gdp_conv.cuh:282-287` (внутри `k_gdp_recurrence_warp128x8`, старт 241) | `upstream` | Заменены 6 строк инициализации `ksq/kv0/kv1/qsq/o0/o1` | `grep -n "warp_reduce_sum(fmaf" kernels/kernels_gdp_conv.cuh` → 282, 286, 287 |
| `ncx_cpu_expert_avx2q.cpp:1` | Переписана шапка-комментарий TU: описаны два прогона (`AVX2` и `AVX-VNNI` через `#pragma target("avxvnni")`), двойная компиляция из `*_rows.inc`, пропуск all-zero-блоков | файл в конфликте (UU), HEAD-версия 2-13 = наши `namespace plain`/`namespace vnni` + `#include "ncx_cpu_expert_avx2q_rows.inc"` | `defer` | Не трогала. После `--ours` рекомендуется заменить нашу 1-2-строчную шапку на апстримную (смысл тот же, что у нашего `rows.inc`) | `grep -c '^<<<<<<<' ncx_cpu_expert_avx2q.cpp` → 1; `git show HEAD:… \| grep -n "namespace plain\|namespace vnni\|rows.inc"` |
| `ncx_cpu_expert_avx2q.cpp:2` | Рефакторинг тела: тело строк вынесено в общий `*_rows.inc`, специализация VNNI через макросы, `rows_dot_q_avxvnni` | `ncx/ncx_cpu_expert_avx2q_rows.inc` (наш, шаблоны `rows_e8p_q_r<R>`) | `ours` | Правка не нужна: у нас тот же рефакторинг уже сделан и сильнее (шаблон вместо дублей). Требуется только не потерять наложение апстримных констант при решении UU | `git grep -n "NCX_Q_VNNI\|NCX_Q_FN" HEAD -- ncx/ncx_cpu_expert_avx2q_rows.inc`; `git log --oneline -1 -- ncx/ncx_cpu_expert_avx2q_rows.inc` |

## Зона B — `sycl/ncsy/`

| файл:номер | что делает апстрим (алгоритм) | где живёт у нас | решение | что сделано | evidence |
|---|---|---|---|---|---|
| `ncsy_moe.cpp:10` | Pre/post-fill-путь `moe_layer`: 512 `std::vector` заменяются плоским CSR counting-sort — `exp_cnt[512]`, префиксные `exp_off[513]`, временный cursor `exp_cur[512]`, `byexp_flat[ntot_pf]` (порядок `(t,j)` сохраняется); `res/mis` получают `reserve(512)`; heat-учёт: `Tn > 8` вместо `record_miss_expert` даёт `heat_add(ei, 1.0)`, и всем экспертам добавляется `heat_add(ei, exp_cnt[e] - 1.0)` | `sycl/ncsy/ncsy_moe.cpp:109-131` (хвост монолита в entry-файле, `Engine::moe_layer`, prefill-ветка) | `upstream` | Блок заменён целиком (23 строки вместо 8), CRLF сохранён | `grep -n "Flat CSR counting-sort\|heat_add" ncsy_moe.cpp` → 109, 130, 131 |
| `ncsy_moe.cpp:11` | Потребитель CSR: `R = exp_cnt[e]` вместо `byexp[e].size()`; обход строк эксперта как `for (bi = exp_off[e]; bi < exp_off[e+1]; ++bi) p = byexp_flat[bi]` | `sycl/ncsy/ncsy_moe.cpp:178-183` | `upstream` | Обе точки перенесены | `grep -n "exp_cnt\[e\]\|byexp_flat\[" ncsy_moe.cpp` → 178, 181, 182; `grep -c "byexp\[e\]"` → 0 |
| `ncsy_serve.cpp:4` | `GpuSampler::sample_one_at(e, row, …)`: GPU-фильтр одного произвольного ряда логитов (`filter_logits_rows` на `e.logits + row*V`), один D2H `offsetof(SamplePack, head) + 64*sizeof(LogitCand)`, overflow-путь дозагружает хвост из `d_ovf`; иначе CPU-фолбэк. Нужен multi-slot serve, где logits нескольких слотов лежат в разных рядах | `sycl/ncsy/ncsy_serve.cpp:265-286` (после `sample_one`, тот же `struct GpuSampler`) | `upstream` | Метод вставлен verbatim; зависимости (`filter_offset`, `sample_cands`, `h_ovf`, `kSampleHeadCand/MaxCand`) проверены — есть у нас (`ncsy_serve.cpp:214-247`) | `grep -n "sample_one_at" ncsy_serve.cpp` → 265 |
| `ncsy_serve.cpp:5` | INFO-строка `run_serve` теряет поля `kv_resident=%d kv_grow=%d` (протокол serve больше не репортит KV-residency) | `sycl/ncsy/ncsy_serve.cpp:324-325` | `upstream` | Форматка и список аргументов сокращены; `e.kv_stream_on/e.kv_resident_cells/e.kv_grow_on` из этой строки убраны (поля в `Engine` остались) | `git show 233fe3b3d:…ncsy_serve.cpp \| grep -c "kv_resident=%d"` → 1 (значит у нас наследие апстрима, а не наш delta) |
| `ncsy_serve.cpp:10` | +746 строк: `run_serve_dual(e0, e1, so)` (двух-GPU serve-loop: GPU0 producer / GPU1 consumer, 2-слотовый pinned ring, dual checkpoints) и `run_serve_multi(e0, e1*, so, num_slots)` (мульти-разговорные слоты, batched decode, `ERR engine_failed` + `std::_Exit`); плюс удаление `e.xe2.print_dispatch_stats()` из конца `run_serve` (статистику печатают dual/multi-циклы) | `sycl/ncsy/ncsy_serve.cpp` (entry, 604 строки); новых частей для этого региона не было | `hybrid` | (1) удаление `e.xe2.print_dispatch_stats()` выполнено; (2) тела функций вынесены в две новые части `ncsy_serve_dual.cuh` (176 строк) и `ncsy_serve_multi.cuh` (575 строк) — verbatim из апстрима. В `ncsy_serve.cpp` они ещё НЕ включены: см. «Нерешённое» | `grep -c "print_dispatch_stats" ncsy_serve.cpp` → 0; `grep -rn "print_dispatch_stats" ncsy_xe2.hpp` → 162 (объявление осталось) |

## Созданные части (добавить `#include` сами)

1. `engine/src/nemochonk/ncx/ncx_kernels_kv_hot.cuh` — part 05 сплита `ncx_kernels.cu` (61 строка, CRLF, без `#pragma once` — как остальные `ncx_kernels_*.cuh`).
   Содержит `k_kv_hot_forget`, `launch_kv_hot_forget`, `k_kv_hot_scatter_staged`, `launch_kv_hot_plan_only`, `launch_kv_hot_scatter_staged`.
   Строка (в `engine/src/nemochonk/ncx/ncx_kernels.cu`, ПОСЛЕ кода entry — часть использует `KvHotCacheMeta` и `k_kv_hot_plan`,
   объявленные в entry; `namespace ncx` открыт в `ncx_kernels_decode.cuh:22`):

   ```cpp
   #include "ncx_kernels_kv_hot.cuh"
   ```

   Ставить непосредственно перед `}  // namespace ncx` (в HEAD-версии это строка 423).

2. `engine/src/nemochonk/tests/unit_test_kv_ssd.cuh` — part 07 сплита `nc_unit_test.cpp` (212 строк, CRLF, с `#pragma once`).
   Строка (в `engine/src/nemochonk/tests/unit_test.cpp`, до `#include "unit_test_split_serve.cuh"`, где живёт `main()`):

   ```cpp
   #include "unit_test_kv_ssd.cuh"
   ```

3. `engine/src/nemochonk/sycl/ncsy/ncsy_serve_dual.cuh` — part 02 сплита `ncsy_serve.cpp` (176 строк, CRLF, без `#pragma once`).
4. `engine/src/nemochonk/sycl/ncsy/ncsy_serve_multi.cuh` — part 03 сплита `ncsy_serve.cpp` (575 строк, CRLF, без `#pragma once`).
   Обе требуются в `engine/src/nemochonk/sycl/ncsy/ncsy_serve.cpp` перед `}  // namespace ncsy` (строка 604), в этом порядке:

   ```cpp
   #include "ncsy_serve_dual.cuh"
   #include "ncsy_serve_multi.cuh"
   ```

   ⚠️ Пока не включайте: они компилируются только после восстановления зависимостей (см. «Нерешённое»).

## Нерешённое и что требует вашего решения

1. **Потерянные применения по зоне B (сборка `ncsy` сейчас не проходит).** `apply-ncsy.log` рапортует
   `ncsy_engine.hpp: applied 7/7` и `ncsy_serve.cpp: applied 7/10`, но в рабочем дереве эти файлы идентичны HEAD:
   `git status --porcelain -- engine/src/nemochonk/sycl/ncsy/ncsy_engine.hpp engine/src/nemochonk/sycl/ncsy/ncsy_serve.cpp` → пусто.
   Из-за этого в `ncsy_engine.hpp` нет секции, на которую уже опирается привезённый код:
   - `struct SlotState`, `std::vector<SlotState> slots`, `bound_slot`, `reset_slot/bind_slot` — используются из
     `ncsy_engine_state.cuh:501/560/646/956/1009`, `ncsy_engine_layers.cuh:1012`, `ncsy_moe_layer.cuh:21`;
   - `heat_init/heat_advance/heat_add/exp_heat/heat_gain/miss_list` (апстрим `ncsy_engine.hpp:407-423`) — используются из
     `ncsy_engine_layers.cuh:438/443/465/487/504/518` и теперь из моего переноса `ncsy_moe.cpp:130-131` (`heat_add`);
   - `forward_stage0/forward_stage1/forward_stage0_multi/forward_stage1_multi/forward_multi`
     (апстрим `ncsy_engine.hpp:643-647`) — вызываются из `ncsy_mtp.cpp:1047/1050` и из новых `ncsy_serve_dual/multi.cuh`;
   - `ncsy_serve.hpp` не получил объявлений `run_serve_dual/run_serve_multi`, хотя `ncsy_main_entry.cuh:154-155` уже их вызывает.
   Нужно либо заново прогнать `ncsy_engine.hpp.diff` + `ncsy_serve.hpp.diff` + ханки 1-3 `ncsy_serve.cpp.diff`
   (209 строк: `ckpt_save_slot/ckpt_restore_slot`, `PinnedStageBuf`, `pipe_pp_enabled/pipe_slice_ms/choose_pipe_chunk`,
   `prefill_dual_pipelined` — их тоже в дереве нет: `grep -rn "PinnedStageBuf\|prefill_dual_pipelined" *.cuh *.cpp` даёт только мои части),
   либо откатить heat/slots-правки в `ncsy_engine_layers.cuh`/`ncsy_engine_state.cuh`.

2. **`ncx_kernels.cu`: не делать `git checkout --ours`.** Маркеры стоят на 1/7/2440 при 2916 строках: ours = 5 строк
   entry-скелета, theirs = апстримный монолит, а строки 2441-2916 — автосмерженный хвост, в котором уже лежат ВСЕ
   правки ханков 7-11 (`M <= 16` на 2624/2639, `launch_kv_hot_forget` на 2854, `k_kv_hot_scatter_staged` на ~2900).
   `--ours` вернёт HEAD-хвост (418 строк) и обнулит эти 5 ханков. Убирать надо только блок 1-2440, после чего:
   - сделать две замены `M <= 8` → `M <= 16` в `launch_gemv_iq_bf16`/`launch_gemv_iq_f32` (ханки 7, 8);
   - добавить `#include "ncx_kernels_kv_hot.cuh"` (тогда определения из хвоста 2441+ будут лишними — либо оставить хвост,
     не включая часть, либо включить часть и вырезать дубли из хвоста; дубли — решать вам).

3. **`ncx_cpu_expert_avx2q.cpp` (UU).** При выборе ours апстрим теряет только шапку-комментарий (ханк 1) — рекомендую
   перенести её вручную; ханк 2 у нас уже закрыт нашим `ncx_cpu_expert_avx2q_rows.inc`.

4. **`ncx_main.cu` (UU).** Правки ханков 70-72 лежат в наших частях (`ncx_main_layers.cuh`, `ncx_main_forward.cuh`), поэтому
   взятие ours для entry безопасно; Ханки 66-69 не переносятся осознанно: наш `run_dsa` не знает ни 1-слойного VRAM-зеркала,
   ни `kv_stage`-DMA, ни hot-cache (см. таблицу), а их семантика E12 уже закрыта в `ncx_main_prefill.cuh:331/346/355`.
