# FULL_RUN_REPORT UPSTREAM-464A7BDE8

Exe: `F:/tmp/build-up4-1226/strata-q36.exe` (та же сборка, что в FAST_RUN_REPORT).
Логи/JSONL: `glm/2026-12-26_session/up4/`. Референс pre-merge: `F:/tmp/build-w26-1226/strata-q36.exe`
(дерево main 262dff8b9, W26-прогоны `glm/2026-12-26_session/w26/`).

## 160k (prompt160k.txt 160000 id, ctx 163840, reserve 512, super-chunk 8, att-mb 256, max-new 64)
- up4: rc 0, pp **821.3**, tg **17.5**, gen `680bed1b736f3ebb4d80b13f9ec2b48817be0b4479a4a3319511e113b310ef14`.
- pre-merge (W26): pp 821.7, tg 17.3, тот же gen. Дельта: pp −0.05 %, tg +1.2 % (шум) — паритет.
- decision 160k: **progress** (обновление базы: 138 коммитов апстрима при бит-в-бит паритете;
  прецедент W25/DIT-STREAM).

## 200k (prompt200k.txt 192000 id, ctx 200000, reserve 16, super-chunk 2, att-mb 256, max-new 64,
--kv-stream on — VRAM 9 + RAM 2)
- up4: rc 0, pp **595.9**, tg **9.6**, gen `680bed1b736f3ebb4d80b13f9ec2b48817be0b4479a4a3319511e113b310ef14`.
- pre-merge (W26): pp 596.3, tg 10.0, тот же gen. Дельта: pp −0.07 %, tg −4 % (шум) — паритет.
- decision 200k: **progress** (та же причина).

## Сборка и юнит-тесты
- `F:/tmp/build-up4-1226`: BUILD_RC=0; `feature_ledger_test: PASS`; `fdec_decode_golden: 16384/0`;
  `nc_unit_test.exe`: `ALL UNIT TESTS: PASS` (вкл. 4 новых теста upstream).
- Не запускались: hip-compile, cmake-cpu, sycl (ncsy, DPC++ нет), verify_drift — см. остаток.
