# REVIEW_REPORT W26-Q35KVSTREAM-2026-12-26 — трёхступенчатый KV-стор q36

- Дата: 2026-12-26.
- Reviewer: self (independent=false, owner-approved: A+H+N в одном сеансе).
- Worktree: `tmp/wt-w26-1226`, ветка `task/W26-Q35KVSTREAM-2026-12-26`, база `6b1b6c71a`.
- Workflow gate на входе: `G4`.
- C1..C10: PASS.
- rejection_code: отсутствует.
- verdict: `CODE_APPROVED` (в рамках owner-approved сеанса).
- Scope: `engine/src/qwen35/q36_kv_stream.cuh` (новый), хуки в `q36_engine.cu`,
  `q36_feature_map.cuh` (`report_kv_stream`, fp8-ветка `report_fdec`), `PATCH.diff` (+520).

## Проверено мерками
1. **SPR**: код стора целиком в новом файле `q36_kv_stream.cuh`; в апстримном `q36_engine.cu`
   — include/alias, поля+парсер флагов, `configure`-вызов, 2×`alloc_layer`, 1×`touch`.
2. **Дефолт off**: `32k-off-final` — якорь `5bdc04e8…`, pp 1458.6 / tg 21.9 (как W18/W25).
3. **32k on (R=11)**: 3 прогона r1..r3 — `5bdc04e8…`, pp 1458.0/1459.9/1458.9, tg 21.9/21.9/21.6.
4. **RAM-ступень** (`--resident-layers 0`): 11 слоёв pinned UVA, `5bdc04e8…`, pp 1431.2, tg 8.4.
5. **SSD-ступень** (`--resident-layers 0 --ram-mib 34 --ssd-dir C:…`): 1 RAM + 10 SSD, staging
   swap O_DIRECT, автоопределение `sata3` (проба 40 МБ/с C:-SSD / 36 МБ/с F:-HDD), графы off,
   `5bdc04e8…`, pp 624.9, tg 0.1 (слоевой swap на 32k).
6. **200k fp8 on (авто R=9, RAM 2)**: rc 0, pp 596.3, tg 10.0, gen `680bed1b…` — бит-в-бит с
   якорем W18/W25; fp8 без стрима на 200k давал rc 1 (апстримный `ev_used`) или R=11-падение.
7. **Сборка sm_86**: `BUILD_RC=0`; `feature_ledger_test: PASS`, `fdec_decode_golden: 16384/0`.
8. **Границы**: `--batch` и `kv fp32` — явные отказы; `n_ssd>0` → графы выключены; при
   `--resident-layers 6` (1.04 GiB pinned) place_experts упирается в pinned-голову — задокументировано.
9. **Честность цифр**: tg 200k 10.0 против q4_0 17.7 (W18) — плата за точный fp8 при 2 RAM-слоях;
   prefill 596.3 ≈ 601.0 (доп. PCIe-трафик ~4 с). `q4_0` не трогался.
10. **Остаток**: HIP/SYCL/Metal не собирались; POSIX-ветка SSD не компилировалась; `copy_session`
    при стриме не поддержан и не вызывался (n_sess=1).

## Вердикт
CODE_APPROVED. Полные окна и слияние — за G5/UPSTREAM_PR_CHECK.
