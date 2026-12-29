# Отчёт об апстрим-мерже: upstream/main 233fe3b3d (UPSTREAM-233FE3B3D)

- База: main `ff369df58` (раунд 1: D1/W7/W8/q4-волна ARCHIVED + WIP). Апстрим: `233fe3b3d` (v0.2.45) —
  453 коммита, 2995 файлов, +605230/−135771 от 464a7bde8. Ветка `sync/upstream-233fe3b3d`,
  worktree `tmp/wt-up233-1229`.
- Merge: `1a4255f5c`; фикс сборки `5f9f7f3bc` (moved-части, iq null-guard'ы, q4_arch_switches);
  LAYOUT-обновление — этим коммитом.
- 66 конфликтов + 5 moved-частей: матрица `docs/workflow/tasks/UPSTREAM-233FE3B3D/MERGE_MATRIX.md`.
  Перенос: `glm/scripts/apply_split_hunks.py` (iq_kernels 73/82, fused_gr 33/36, qsa_select 58/66,
  qsa_prompt 21/26, qsa_decode 28/29, dflash2 8/10, native_mmvq 18/20, mla 6/6, vhead 6/6,
  i8_expert 4/4, shared_expert 2/2, dense_i8_tc 1/1, verify_kernels 1/1; ncx_main 74/77,
  ncx_kernels 6/6, ncsy_engine 29/29, ncsy_main 7/7, ncsy_moe 4/4, nc_engine 2/2, nc_unit_test 3/3)
  + 30 ручных хунков (cuda) + 1 (colw2bench ncx) + 1 (nc_kernels).
- q4lite: апстрим вывел 153 legacy-файла (N9); принято (наши 10 UD + 2 новых — drop; стенд Qwen4 —
  qwen4exp/core); `q4lite/q4_arch_switches.hpp` восстановлен из 464a7bde8 — нужен нашему
  `q4s/q4s_swapab.cuh`.
- Сборка sm_86 (`F:/tmp/build-up233-1229`, конфиг build-main-1226): BUILD_EXIT 0 — `strata.exe`
  112.6 MB, `strata-nemotron.exe` 52.0 MB (лог `F:/tmp/build-up233.log`).
- Эталон Qwen4 на candidate (живой HTTP 8197, бинарь build-up233-1229): t7 ×2 = `14261b4431c497bf`
  identical (не сдвинулся после 453 коммитов); tg gen-256 mean 39.0 tok/s (decode-лог 43.5–45.2).
- verify_drift: 184 ok / 63 drift (дрейф — следствие переноса upstream-дельты в части; re-anchor
  манифеста не делался — в пост-мерж волну).
- layout-audit (merge-gate.py, candidate 5f9f7f3bc, engines: kernels/cuda, nemotron, nemochonk):
  3893 файла, 600 сканировано (truncated), warnings 361 — преимущественно существовавшие
  file-over-limit (части >600 строк); новые upstream-файлы внесены в LAYOUT (nemochonk: ncx/ncsy
  + строка sycl/ncsy/xe2/; cuda: gr/, qsa/).
- Не проверено (принятый остаток): парити логитов 4096/32768 (qwen35-движок) и nemotron t7 (стенд
  8198) в сеансе не прогонялись; полный merge-gate протокол (merge-plan.json, --run-checks) не
  запускался; манифест не re-anchored; пост-мерж рефакторинг (вынос >600 string-регионов) — в
  пост-мерж волну по правилу хозяина.

## EN (short)
- Merged upstream/main 233fe3b3d (v0.2.45: 453 commits, 2995 files, +605230/-135771) into
  sync/upstream-233fe3b3d on top of main ff369df58: merge 1a4255f5c, build fix 5f9f7f3bc.
  66 conflicts + 5 renamed moved parts resolved via MERGE_MATRIX (split-part ports with
  apply_split_hunks.py + 30 manual cuda hunks; q4lite retire accepted; q4_arch_switches restored).
  sm_86 build BUILD_EXIT 0 (strata.exe, strata-nemotron.exe). Qwen4 t7 x2 = 14261b4431c497bf
  identical on the candidate. Not run: 4096/32768 logit parity (qwen35), nemotron t7, full
  merge-gate protocol, manifest re-anchor; post-merge refactor wave pending.
