# TASK_IDEA W13-UPSTREAM-2026-12-23

- goal: волна W13 «UPSTREAM-MERGE» — влить апстрим Niko1221/Strata (197 коммитов v0.2.36..v0.2.40 после
  merge-base 1503ce9f3b2b / v0.2.35) в форк main 29e3d914e без потери волн W1–W15: 51 конфликт
  (31 content + 20 modify/delete) разрешён гибридом (upstream-база + наши дельты), расколы
  kernels/cuda (C-волна, 13 фич, 245 частей) и nemochonk сохранены, LAYOUT соблюдён.
- idea_algorithm:
  - as-is: main 29e3d914e: kernels/cuda — 13 фич-каталогов, 245 частей (in-place includes, MIGRATION-MANIFEST.json),
    монолиты-файлы (upstream-пути) удалены — upstream их правил; nemochonk разбит на части (engine/, kernels/,
    tests/, ncx/, ncsy/) после LAYOUT-волны.
  - to-be: `git merge --no-ff --no-commit upstream/main` (715c2c3b1) -> 51 конфликт:
    * 31 content — гибрид вручную (upstream-часть + наши W9/W10/W15/nemotron-дельты: cmake, native-control.mjs,
      NativeSettings.tsx, verify.cpp, qsa.cu, prefill kernels.hpp/kernels.cu/prefill.cpp, layer.hpp, layer.cpp,
      session.cpp, mtp.cpp, generate.cpp, gguf_reader.hpp, model_family.hpp, settings_register.py,
      settings-register.json, flag_order_test.cu);
    * 20 modify/delete — хунки upstream (1503ce9..upstream/main) переносятся в части: реконструкция
      entry+части == blob 1503ce9 на 100% (для 14 монолитов 1021 хунк по MIGRATION-MANIFEST-раскладке,
      dense_i8_tc 8 хунков точечно: новая часть dense_i8_tc_k256_cpasync.cuh, kqp_cuda_active, verify_w8a8,
      batch_window_planner); nemochonk nc_engine/nc_kernels/nc_unit_test — хунки в части; монолиты удалены;
      ncx/ncsy 13 content-конфликтов — upstream-монолиты взяты целиком и переразбиты nemo_split_layout.py
      (verify byte-identical), шапки LAYOUT; 6 обычных ncx-файлов = upstream + наша шапка.
  - проба/гейт: сборка (cmake configure + ninja -k 0) BUILD_RC=0; fast 32k >=3 (ThinkingCap nemotron:
    gen_sha da281414... == якорь W1/W11/W14/W15); qwen4 4096/32000 (дефолт изменён апстримом — 0.2.37 overhaul:
    12 новых sm_86 switch'ей, auto KV-spill, CpuMoeMissPool); needle @200k qwen4 3/3; full-окна по регламенту
    UPSTREAM_PR_CHECK.
- idea_diagram: idea-flow.mmd
- constraints:
  - наши волны W1–W15 не теряются (гибрид: upstream-база + наши дельты в её точках);
  - мёртвый q4lite не трогать (read-only, без сборок);
  - раскол C-волны сохраняется: части <=600 строк, шапки `// <feature>: <part>`, LAYOUT.md;
  - push и удаления — только по явному слову хозяина.
- expected_effect: форк догоняет upstream/main (v0.2.40); 0 потерянных дельт; сборка зелёная; nemotron fast32k
  bit-exact; qwen4-дефолт — новый апстримный (зафиксирован), качество needle подтверждено.
- base_sha: `29e3d914ee2ededeb4bac91ec55c44aebb6b5b23`
- branch: `task/W13-UPSTREAM-2026-12-23`
