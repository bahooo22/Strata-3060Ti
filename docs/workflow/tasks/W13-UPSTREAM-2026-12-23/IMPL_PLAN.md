# IMPL_PLAN W13-UPSTREAM-2026-12-23

## 1. Область
W13 UPSTREAM-MERGE: влить upstream/main (Niko1221/Strata, 715c2c3b1, 197 коммитов v0.2.36..v0.2.40 после
merge-base 1503ce9f3b2b / v0.2.35) в main 29e3d914e. Ветка task/W13-UPSTREAM-2026-12-23, worktree wt-w13-up-1223.

## 2. As-is (аудит, RECON.md)
- merge-tree --write-tree: 51 конфликт = 20 modify/delete + 31 content.
  * modify/delete: 15 монолитов kernels/cuda (расколоты C-волной: 13 фич, 245 частей, in-place includes),
    3 nemochonk (nc_engine.cu, nc_kernels.cu, nc_unit_test.cpp — расколоты LAYOUT-волной),
    2 .github/workflows/check.yml, intake.yml (форк удалил 02.12, коммит dde1e40f6).
  * content (31): app/host/server/native-control.mjs, app/host/src/components/NativeSettings.tsx;
    engine/cmake/strata_gpu_engine.cmake; engine/include/strata/{artifact/gguf_reader.hpp, artifact/model_family.hpp,
    core/layer.hpp, prefill/kernels.hpp}; engine/src/core/{layer.cpp, mtp.cpp, session.cpp, verify.cpp};
    engine/src/kernels/cuda/qsa/qsa.cu; engine/src/nemochonk/ncx (9: ncx_expert_bw.inc, ncx_expert_bw_big.inc,
    ncx_expert_grouped_hip.inc, ncx_hip_gemm.cuh, ncx_kernels.cu, ncx_main.cu, ncx_pp_trunk.cuh, ncx_pptest.inc,
    ncx_vision_cpu.cpp); engine/src/nemochonk/sycl/ncsy (4: ncsy_engine.cpp, ncsy_kernels.hpp, ncsy_main.cpp,
    ncsy_moe.cpp); engine/src/prefill/{kernels.cu, prefill.cpp}; engine/src/program/generate.cpp;
    engine/tests/core/flag_order_test.cu; tools/settings_register.py; terminal/data/settings-register.json.
- База: 1503ce9 == v0.2.35 (влит 2194cdfbf 20.12). Наши части kernels/cuda == blob 1503ce9 (реконструкция
  entry+части, 100% equal; drift у 64 частей = +1 строка шапки от 8a80f1111). Собственных правок после 20.12
  в kernels/cuda нет, кроме kv_q8.cu (S1-KV) и шапок.

## 3. Алгоритм разрешения
1) 31 content — гибрид по матрице merge-with-evidence (upstream-текст — база, наши дельты в его точках):
   W10 kv_policy (native-control.mjs: kvPolicyDtype + values.kv_policy + save-ветка; NativeSettings.tsx:
   kvChoicesOf + hint), W9/W10 core-дельты (layer/session/mtp/verify/prefill), nemotron-дельта
   (gguf_reader.hpp/model_family.hpp/verify.cpp), generate.cpp (W10-гейт shared_kv в alloc_main_sessions),
   settings_register.py (CALL_RE + KN_RE + runtime_config.hpp), settings-register.json пересобран
   (2696 настроек, --check rc=0), qsa.cu = upstream 910-стр + наша шапка, flag_order_test.cu = upstream.
2) 20 modify/delete:
   - kernels/cuda 15: `git diff -U0 1503ce9 upstream/main` (1021 хунк в 14 монолитах + 8 dense_i8_tc) —
     маппинг через реконструкцию entry+части (base-line -> (часть, строка)); вставки/замены применяются к
     части; cross-files хунк: new целиком в первый файл группы, слоты остальных файлов удаляются;
     dense_i8_tc — вручную: новая часть dense_tc/dense_i8_tc_k256_cpasync.cuh (622 стр.),
     kqp_cuda_exact() -> kqp_cuda_active(), verify_w8a8, batch_window_planner gate, includes <mutex>/<unordered_map>;
     после переноса: include-пути переезда (20 в 8 файлах: ../../backends -> ../../../, голые имена -> ../),
     #if/#endif баланс 4 границ qsa-частей (C1070: #endif в хвост, #if в начало следующей),
     битый литерал generate.cpp, __builtin_popcountll -> parity-loop, tq_lut_i8.cuh -> iq/;
     монолиты git rm.
   - nemochonk 3: хунки upstream -> engine_part01/02/08 (d_cublas_ws, reserve_bytes map_dsa_to_tokens,
     max_split_slots 256), kernels_part03/04 (nc_check_cublas 6 мест), unit_test_part03/04 + unit_test.cpp
     (dev_count-скип, part1_ok, reserve-floor borrow); монолиты git rm.
   - workflows 2: оставлены удалёнными (git rm).
3) ncx/ncsy 13: upstream-монолиты взяты целиком -> nemo_split_layout.py apply (ncsy engine 3 части, kernels 4,
   main 1, moe 1; ncx kernels 4, main 10, vision_cpu 1; verify byte-identical), старые части удалены,
   шапки `// <feature>: ...`; ncx include -> kernels/kernels.hpp, kernels/pdl.cuh; 6 обычных ncx-файлов =
   upstream + наша шапка.
4) Сборка: cmake -G Ninja -S wt/engine -B F:/tmp/build-w13-up (Release, arch 86, q4_lite, Q4S=ON,
   STRATA_ENABLE_CUDA=ON, BUILD_NEMOCHONK=ON, BUILD_NEMOTRON=ON, tests ON) + ninja -k 0 (1255 целей, 3 прохода).

## 4. Гейты
- fast 32k (ThinkingCap nemotron, prompt32k из w1-lcm, max-new 64): 3 прогона -> gen_sha == da281414... (якорь W1/W11/W14/W15).
- qwen4 4096/32000: serve-протокол (GEN 64): base (W15-exe, main 29e3d914e) vs new (build-w13-up):
  upstream 0.2.37 overhaul изменил дефолт (31 sm_86 switch vs 19, auto KV-spill, CpuMoeMissPool) — зафиксировать.
- needle @200k qwen4: 3 позиции (fp8-микс + reserve 256, max-new 32) — 3/3 hit.
- full 160k/200k qwen4: по 1 прогону своего окна (163840/204800 ids; ctx 165000/206000; max-new 16).
- Ритуал: MSG_w13 → check_body_numstat → leakcheck --prose → git commit -F → ff-merge main → CLEANUP; push — по слову.

## 5. Риски и остаток
- MIGRATION-MANIFEST.json устарел (части изменены хунками) — переякорить (W13 manifest-шаг).
- LAYOUT: новые upstream-файлы >600 строк (ncx/ncsy, kernels/cuda) — нормализация отдельным шагом.
- парити «до/после» для qwen4 не бит-в-бит по воле апстрима (0.2.37 overhaul) — не регрессия.
