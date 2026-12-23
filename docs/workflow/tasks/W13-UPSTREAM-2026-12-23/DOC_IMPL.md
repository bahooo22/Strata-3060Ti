# DOC_IMPL W13-UPSTREAM-2026-12-23

## Что сделано
Merge-коммит `6acdff174` (родители `29e3d914e` main + `715c2c3b1` upstream/main), 1397 файлов (+381221/-22875).
Все 51 конфликт разрешены; дерево собрано (BUILD_RC=0).

### 31 content-конфликт (гибрид: upstream-база + наши дельты)
- `app/host/server/native-control.mjs` — upstream + W10 kv_policy: `KV_DTYPE_ALIASES`, `kvPolicyDtype`,
  `values.kv_policy = kvPolicyDtype(config)`, ветка `else if (key === 'kv_policy')` в save.
- `app/host/src/components/NativeSettings.tsx` — upstream (glimmer/dsv41) + `kvChoicesOf` (W10), наш hint
  «This engine keeps its KV cache as it is and takes no KV dtype flag.»; импорты ORNITH/GLIMMER/DSV41_FAMILY.
- `engine/cmake/strata_gpu_engine.cmake` — upstream `if(STRATA_BUILD_TESTS) ... endif()` + наш
  `add_test(native_grouped_parity_down_sub8_off ...)`.
- `engine/include/strata/core/layer.hpp` + `engine/src/core/layer.cpp` — upstream-сигнатуры (fmt/with_indexer/
  ext pools) + наш QsaKvMixPlan-блок и `kv_pool_bytes(..., e_q4, e_int8 || e_hybrid)` (5 арг.).
- `engine/src/core/session.cpp` — наш per-ordinal QsaKvMixPlan-цикл + upstream ext_idx (idx_pooled_enabled).
- `engine/src/core/mtp.cpp` — наш `all_q8_res` + upstream `pools_d/indirect`, kv_append_q8_step(..., st.kv_fp8).
- `engine/src/core/verify.cpp` — head-блок route_prior + upstream layer_ar_env_on_ (STRATA_VERIFY_LAYER_AR).
- `engine/include/strata/prefill/kernels.hpp`, `engine/src/prefill/kernels.cu`, `engine/src/prefill/prefill.cpp` —
  kv_append(..., memory::KvFormat storage, bool fp8) + STRATA_KVF8_ARGV/PARAM (наш fp8-путь в upstream-форме).
- `engine/src/program/generate.cpp` — upstream metal_window_slim + наш W10-гейт shared_kv (skv_mix, skv_base_want,
  fprintf-note, shared_kv_want = skv_base_want && !skv_mix.active) в `alloc_main_sessions`.
- `engine/include/strata/artifact/gguf_reader.hpp`, `model_family.hpp`, `engine/src/core/verify.cpp` (см. выше) —
  NemotronHmoe + MuseGlimmer (enum, from_arch, arch-string, display name, check_architecture_nemotron_h_moe).
- `engine/src/kernels/cuda/qsa/qsa.cu` — upstream-версия (910 строк, memory::KvFormat storage) + наша шапка.
- `engine/tests/core/flag_order_test.cu` — upstream (`_MSC_VER && !__clang__` guard).
- `tools/settings_register.py` — CALL_RE с `RuntimeConfig::value` + KN_RE; upstream `matches` (CALL_RE/SECOND_RE/
  RUNTIME_CFG_RE); `terminal/data/settings-register.json` пересобран (2696 настроек, --check rc=0).

### 20 modify/delete
- kernels/cuda 15 DU (dense_i8_tc, dflash2, fused_gr, i8_expert, iq_kernels, loop_adapter, native_bf16, native_mmvq,
  q4s_expert, qsa_decode_attn, qsa_prompt_attn, qsa_select, sampler, shared_expert, verify_kernels):
  upstream-хунки `git diff -U0 1503ce9 upstream/main` перенесены в части (1021 хунк через реконструкцию
  entry+части == blob 1503ce9, 100% equal; dense_i8_tc — 8 хунков точечно: новая часть
  `dense_tc/dense_i8_tc_k256_cpasync.cuh` 622 стр., `kqp_cuda_active()`, verify_w8a8, batch_window_planner,
  includes <mutex>/<unordered_map>); монолиты удалены. Сопутно: 20 include-путей (../../backends -> ../../../,
  голые имена -> ../) в 8 файлах; #if/#endif баланс 4 qsa-границ (flags/launch, v3/v3_k8v4, two_pass/lsa,
  ward/ward_api); битый строковый литерал generate.cpp; `__builtin_popcountll` -> parity-loop в
  r9700_suffix_sam_test.cpp; путь tq_lut_i8.cuh -> iq/ в prefill_fused_iq_test.cpp.
- nemochonk 3 DU: nc_engine.cu -> engine/engine_part01/02/08.cuh (d_cublas_ws 32 МиБ, reserve_bytes в
  map_dsa_to_tokens, max_split_slots 256); nc_kernels.cu -> kernels/kernels_part03/04.cuh (nc_check_cublas, 6 мест);
  nc_unit_test.cpp -> tests/unit_test_part03/04.cuh + unit_test.cpp (dev_count-скип peer-теста, part1_ok,
  reserve-floor borrow тест, перенос вызова в конец main); монолиты удалены.
- .github/workflows/{check,intake}.yml — оставлены удалёнными.

### ncx/ncsy 13 content
- upstream-монолиты взяты целиком, старые части удалены, переразбито `nemo_split_layout.py apply`:
  ncsy_engine.cpp -> 3 части, ncsy_kernels.hpp -> 4, ncsy_main.cpp -> 1, ncsy_moe.cpp -> 1 (новый раскол);
  ncx_kernels.cu -> 4, ncx_main.cu -> 10, ncx_vision_cpu.cpp -> 1; verify реконструкции byte-identical; шапки
  LAYOUT добавлены; include поправлены (kernels/kernels.hpp, kernels/pdl.cuh); 6 обычных ncx-файлов —
  upstream-версия + наша шапка `// ncx: ...`.

## Почему это работает
- Реконструкция entry+части (in-place #include exchange) == blob 1503ce9 на 100% (equal-блоки difflib) —
  перенос хунков по base-строкам точен; verify после переноса: реконструкция == upstream/main (остатки —
  шапки entry, пустые строки, путь q4lite).
- upstream-монолиты ncx/ncsy совместимы с нашим LAYOUT (pack-части) — nemo_split_layout режет на depth 0
  и declaration level; verify byte-identical.
- Сборка: cmake configure F:/tmp/build-w13-up (CUDA 13.3.33, arch 86, q4_lite, Q4S=ON, CUDA=ON,
  NEMOCHONK=ON, NEMOTRON=ON, tests ON); ninja -k 0: build1 15 FAILED -> build2 3 FAILED -> build3 136/136, 0 FAILED,
  BUILD_RC=0; strata.exe 105043456 байт.
