# IMPL_PLAN UPSTREAM-464A7BDE8

## Цель
Мерж `upstream/main` = `464a7bde8` (138 коммитов, 462 файла от b931c3063) в форк по правилам
W13/W16 + merge-with-evidence: 15 конфликтов по матрице, наши патчи и дефолты сохранены.

## Шаги и состояние
1. sync-ветка `sync/upstream-464a7bde8` от main `262dff8b9` (worktree `tmp/wt-up4-1226`); G1.
2. `git merge --no-commit --no-ff upstream/main` — 15 конфликтов (6 modify/delete, 9 content).
3. Разрешение:
   - `check_isa_guard.py`: union (наши SK/SF4/MX8 + upstream Hy4 VNNI).
   - `NativeSettings.tsx`: upstream-версия + W10 S1-KV (kv_policy).
   - nemochonk: engine.hpp, engine_mtp_vision.cuh (max_drafts), http_protocol/http_server
     (has_default_seed/seed), sampling.hpp (чисто), cli/main_*.cuh (serve hold=N:ID, READY hold,
     random seed, --seed explicit, hold lifecycle), tests/* (+4 upstream теста);
     DU nc_*.cu/cpp перенесены и удалены (git rm).
   - ncx: ncx_main.cu 67/67 (+ ручной хунк 31: pp_begin с allow_super/lm_env обёрткой) и
     ncx_kernels.cu 17/17 — по частям через `glm/scripts/apply_split_hunks.py`; обёртки из HEAD.
   - sycl ncsy: ncsy_engine.cpp 25/25, ncsy_kernels.hpp 4/5, ncsy_main.cpp 4/4 → части.
   - kernels/cuda/iq: i8_expert 12/12 (Q2_K/Q3_K) → i8_expert_*.cuh; iq_i8_sh9.cuh;
     iq_kernels.cu (supported(), include i8_q2k/q3k).
4. Merge-коммит `303215294`; фиксы сборки `145223ab6` (include/d_lm_zacc) + pp_begin.
5. Гейты: сборка sm_86 (BUILD_RC=0), ncx.exe/nc_unit_test.exe/ncx_cpu_expert_test.exe
   (ALL UNIT TESTS: PASS), 32k x3 `5bdc04e8…`, 160k `680bed1b…` 821.3/17.5, 200k `680bed1b…`
   595.9/9.6 (паритет с pre-merge).

## Остаток
cuda/cpu/hip сборки (hip — not-run без тулчейна), verify_drift/манифест, merge-plan/отчёт,
workflow G2..MERGED/CLEANUP, main ff-only, push по слову.
