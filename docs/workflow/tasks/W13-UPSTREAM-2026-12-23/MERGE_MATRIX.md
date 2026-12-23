# W13 UPSTREAM-MERGE — матрица решений (merge-with-evidence)

База: main `29e3d914e`; upstream/main `715c2c3b1`; merge-base `1503ce9f3b2b` (v0.2.35, влит `2194cdfbf` 20.12).
Инструмент: `git merge --no-ff --no-commit upstream/main` → 51 конфликт (20 modify/delete + 31 content).
Политика: «upstream-база + дельты форка в её точках» (delta-in-upstream); ours/theirs молча — запрещены.
Честная оговорка: матрица восстановлена пост-фактум (решения принимались в ходе разрешения конфликтов;
сравнение алгоритмов оформлено этим документом после мерж-коммита `6acdff174`).

## A. content (31)

| # | файл | наша сторона (main) | сторона upstream | решение | почему |
|---|---|---|---|---|---|
| 1 | app/host/server/native-control.mjs | W10 kv_policy: KV_DTYPE_ALIASES, kvPolicyDtype, values.kv_policy, save-ветка 'kv_policy' | glimmer/dsv41-каталоги | hybrid: upstream + вставки W10 | наша дельта — UI-флаг kv_policy (W10 S1-KV), апстрим её не знает |
| 2 | app/host/src/components/NativeSettings.tsx | W10 kvChoicesOf + hint + ORNITH_FAMILY | glimmer/dsv41 (GLIMMER/DSV41_FAMILY, kvChoicesOf upstream-версии) | hybrid: imports обоих, kvChoicesOf+isQ36, hint наш | обе дельты независимы |
| 3 | engine/cmake/strata_gpu_engine.cmake | наш add_test(native_grouped_parity_down_sub8_off) | if(STRATA_BUILD_TESTS)…endif() | hybrid | тест форка внутри нового блока апстрима |
| 4 | engine/include/strata/core/layer.hpp | qsa_state_bytes(...external_kv_pool, with_page_table, external_idx_pool, with_indexer, fmt); qsa_state_init(...shared_layer_idx, with_indexer, fmt) | upstream-сигнатуры (indexer/pool) | hybrid | наша KV-mix-форма (W10) + ext-pools upstream |
| 5 | engine/src/core/layer.cpp | QsaKvMixPlan, kv_append(..., st.storage), kv_pool_bytes(..., e_q4, e_int8\|\|e_hybrid) 5 арг. | qsa_kv_mix_fmt_bools, idx_pooled_shared, kv_pool_bytes upstream | hybrid | обе стороны меняли одну функцию |
| 6 | engine/src/core/session.cpp | per-ordinal QsaKvMixPlan/qsa_offs | ext_idx (idx_pooled_enabled) | hybrid | совместная раскладка KV: mix + ext idx pool |
| 7 | engine/src/core/mtp.cpp | all_q8_res (kv_fp8) | pools_d/indirect, kv_append_q8_groups(per-slot) | hybrid: pools_d приоритет, иначе all_q8_res; fp8 в оба пути | upstream переписал groups-путь |
| 8 | engine/src/core/verify.cpp | route_prior блок (наша дельта) | layer_ar_env_on_ (STRATA_VERIFY_LAYER_AR) | hybrid: оба | независимые env-гейты |
| 9 | engine/include/strata/prefill/kernels.hpp | kv_append(..., bool fp8) | kv_append(..., memory::KvFormat storage) | hybrid: storage + fp8 | upstream ввёл формат-параметр, наш fp8 — рядом |
| 10 | engine/src/prefill/kernels.cu | kv_append(fp8) + stats note | kv_append(ld_kv, storage) + STRATA_KVF8_PARAM | hybrid: оба параметра, launch STRATA_KVF8_ARGV(fp8) | ядро уже совмещено (storage + fp8) |
| 11 | engine/src/prefill/prefill.cpp | 2 auto-merged + 3 конфликтных вызова kv_append | upstream-вызовы | все 5 вызовов: kv_append(..., st.storage, st.kv_fp8) | единая сигнатура |
| 12 | engine/src/program/generate.cpp | W10-гейт shared_kv (skv_mix, skv_base_want, note, shared_kv_want) | metal_window_slim, eval_batch_direct_slot/batch_direct_slot | hybrid: оба; W10-гейт перенесён в лямбду alloc_main_sessions | upstream переписал точку вызова |
| 13 | engine/include/strata/artifact/gguf_reader.hpp | check_architecture_nemotron_h_moe (наш nemotron) | upstream (glimmer) | hybrid: +вызов после MuseGlimmer | наш nemotron-файл-гард |
| 14 | engine/include/strata/artifact/model_family.hpp | NemotronHmoe | MuseGlimmer (enum/from_arch/arch-string/display) | hybrid: оба семейства | независимые enum-значения |
| 15 | engine/src/kernels/cuda/qsa/qsa.cu | наш переезд qsa.cu | upstream-версия 910 стр. (memory::KvFormat storage) | upstream-текст + наша шапка `// qsa: qsa.cu` | файл — чистый upstream (наших дельт нет, только переезд/шапка) |
| 16 | engine/tests/core/flag_order_test.cu | без guard | _MSC_VER && !__clang__ guard | upstream | чистое улучшение, наших дельт нет |
| 17 | tools/settings_register.py | наш CALL_RE (RuntimeConfig::value) + KN_RE | upstream matches (CALL_RE/SECOND_RE + RUNTIME_CFG_RE) | hybrid: оба цикла (наш for m in KN_RE → matches) | разные источники настроек |
| 18 | terminal/data/settings-register.json | наш реестр | upstream-реестр | регенерация tools/settings_register.py --no-git: 2696 настроек, --check rc=0 | производный артефакт |

## B. kernels/cuda 15 modify/delete — manifest-map через реконструкцию

Доказательство базы: реконструкция entry+части (in-place #include exchange) == blob `1503ce9` на 100%
(equal-блоки difflib; остатки — шапки entry, пустые строки, путь q4lite). Собственных правок после 20.12 нет
(только kv_q8.cu S1-KV — не DU-файл; шапки 8a80f1111 — косметика).
Решение: хунки `git diff -U0 1503ce9 upstream/main` → в части (base-строка → (часть, строка) через
реконструкцию), монолиты `git rm`. Альтернатива «взять upstream-монолит» отвергнута: ломает LAYOUT/C-волну
(CMake собирает entry в каталогах фич).

| файл | хунков | метод | verify после |
|---|---|---|---|
| dense_i8_tc.cu | 8 | точечно: include batch_window_planner/<mutex>/<unordered_map>; decode_enabled gate; новая часть dense_tc/dense_i8_tc_k256_cpasync.cuh (622 стр. hunk 4); verify_w8a8; kqp_cuda_active(); k256 dispatch | реконструкция == upstream/main (косметика) |
| dflash2.cu | 13 | реконструкция, авто | 99.98% equal |
| fused_gr.cu | 56 | реконструкция, авто | 99.99% |
| i8_expert.cuh | 3 | реконструкция, авто | 100% |
| iq_kernels.cu | 102 | реконструкция, авто | 99.99% |
| loop_adapter.cu | 12 | реконструкция, авто | 100% |
| native_bf16.cu | 7 | реконструкция, авто | 99.96% |
| native_mmvq.cu | 126 | реконструкция, авто (+ вставка 3 строк в начало entry) | 99.99% |
| q4s_expert.cu | 51 | реконструкция, авто | 99.96% |
| qsa_decode_attn.cu | 115 | реконструкция; 1 cross-files (new в 1-й файл, слоты прочих удалены) | 100% |
| qsa_prompt_attn.cu | 72 | реконструкция; 1 cross-files | 100% |
| qsa_select.cu | 374 | реконструкция; 2 cross-files | 100% |
| sampler.cu | 6 | реконструкция, авто | 100% |
| shared_expert.cu | 11 | реконструкция, авто | 100% |
| verify_kernels.cu | 73 | реконструкция, авто | 100% |

Доводка после переноса (ошибки сборки, найдены компилятором): 20 include-путей в 8 файлах (../../backends →
../../../, голые имена → ../); #if/#endif баланс 4 границ qsa-частей (C1070 MSVC: #endif в хвост, #if в
начало следующей части — следствие cross-files хунков); битый строковый литерал generate.cpp (heredoc-правка
W10-гибрида); __builtin_popcountll → parity-loop (MSVC) в r9700_suffix_sam_test.cpp; путь tq_lut_i8.cuh → iq/
в prefill_fused_iq_test.cpp.

## C. nemochonk 3 modify/delete + ncx/ncsy 13 content

| группа | решение | почему |
|---|---|---|
| nc_engine.cu (DU) | хунки в engine/engine_part01/02/08.cuh: d_cublas_ws 32 МиБ + cublasSetWorkspace; reserve_bytes в map_dsa_to_tokens + вызовы; max_split_slots 256 | раскол LAYOUT; наших дельт в этих строках нет |
| nc_kernels.cu (DU) | хунки в kernels/kernels_part03/04.cuh: nc_check_cublas(…, «место») 6 мест (bf16 linear bf16/f16, f32 bf16/f16, linear fp8 f16, linear_f32 fp8 f16) | то же |
| nc_unit_test.cpp (DU) | хунки в tests/unit_test_part03/04.cuh + unit_test.cpp: dev_count-скип в начале peer-теста, part1_ok, reserve-floor borrow тест, вызов перенесён в конец main | то же |
| ncx 9 content (ncx_expert_bw.inc … ncx_vision_cpu.cpp) | upstream-монолиты целиком → nemo_split_layout.py apply: ncx_kernels.cu → 4 части, ncx_main.cu → 10, ncx_vision_cpu.cpp → 1; verify byte-identical; include → kernels/kernels.hpp, kernels/pdl.cuh | upstream переработал монолиты (+21565 строк), наших дельт нет (git log: только раскол/шапки) |
| ncsy 4 content (ncsy_engine.cpp, ncsy_kernels.hpp, ncsy_main.cpp, ncsy_moe.cpp) | upstream-монолиты → nemo_split_layout: engine → 3 части, kernels → 4, main → 1, moe → 1; verify byte-identical | то же (+9586 строк upstream) |
| 6 обычных ncx-файлов (expert_bw/…/hip_gemm/…/pp_trunk/…/pptest) | upstream-версия + наша шапка `// ncx: <файл> - <описание>` | наш LAYOUT-правило шапок (8d78ad706) |

## D. workflows 2 modify/delete

check.yml, intake.yml — решение: оставить удалёнными (наш коммит dde1e40f6 «Из форка удалены унаследованные
от апстрима workflow» 02.12). Правки upstream в них несущественны для форка (CI апстрима форк не гоняет).

## E. Доказательства

- Сборка: cmake configure F:/tmp/build-w13-up (CUDA 13.3.33, arch 86, q4_lite, Q4S=ON, CUDA=ON,
  BUILD_NEMOCHONK=ON, BUILD_NEMOTRON=ON, tests ON) + `ninja -k 0` (1255 целей, 3 прохода: 15 → 3 → 0 FAILED),
  BUILD_RC=0; strata.exe 105043456 B.
- Гейты: fast 32k nemotron 3/3 gen_sha da281414… == якорь; qwen4 4096/32000 — upstream 0.2.37 overhaul
  изменил дефолт (31 switch vs 19, auto KV-spill, CpuMoeMissPool) — парити «до/после» не бит-в-бит
  (намерение апстрима, не регрессия); needle @200k qwen4 и full 160k/200k — см. FAST/FULL_RUN_REPORT.
- Независимое ревью: N-роль в этом же сеансе (independent=false, reviewer=self, owner-approved); self-approval
  заменён машинным гейтом workflow.py (reviewer != codeAuthor).
- Остаток: MIGRATION-MANIFEST.json устарел (переякорить); LAYOUT новых файлов >600 строк — нормализация;
  парити qwen4 «до/после» — задокументировано как решение апстрима.
