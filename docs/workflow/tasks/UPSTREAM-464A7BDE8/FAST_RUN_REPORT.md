# FAST_RUN_REPORT UPSTREAM-464A7BDE8

Exe: `F:/tmp/build-up4-1226/strata-q36.exe` (sm_86; сборка после merge-коммита 303215294 + фиксов
145223ab6 / 286a41ea8; лог `F:/tmp/build-up4-1226.log`, BUILD_RC=0, 201/201).
Модель KAT-Coder-V2.5-Dev IQ4_XS, --serve, greedy, --fa all --mtp 0 --chunk 128 --batch 1
--prefill 2048 --reserve 512 --super-chunk 8 --att-mb 256, --kv fp8 --fdec 1 (32k);
логи `glm/2026-12-26_session/up4/`.

## 32k (fast, 3 прогона, stream off)

| тег | rc | pp | tg | gen_sha256 | якорь `5bdc04e8…` |
|---|---|---|---|---|---|
| up4-32k-a | 0 | 1458.5 | 21.6 | `5bdc04e8c19c…` | да |
| up4-32k-b | 0 | 1456.0 | 22.8 | `5bdc04e8c19c…` | да |
| up4-32k-c | 0 | 1456.5 | 22.2 | `5bdc04e8c19c…` | да |

Референс pre-merge (build-w26-1226, 32k): `5bdc04e8…` 1458.6/21.9.

## Сборка/тесты
- `F:/tmp/build-up4-1226`: strata-q36.exe, strata-nemotron.exe, feature_ledger_test (PASS),
  fdec_decode_golden (16384/0) — BUILD_RC=0.
- nemochonk: ncx.exe, nc_unit_test.exe, ncx_cpu_expert_test.exe — MORE_RC=0;
  `nc_unit_test.exe`: `ALL UNIT TESTS: PASS` (85 строк, 0 FAIL; в т.ч. новые
  test_serve_hold_bounds, test_random_default_seed, test_ncx_tmax_clamp_11238, test_iq1s_codec_parity).

## Полные окна (см. FULL_RUN_REPORT.md)
- 160k (prompt160k.txt, ctx 163840, max-new 64): `680bed1b…`, pp 821.3, tg 17.5 (pre-merge: 821.7/17.3).
- 200k (prompt200k.txt, ctx 200000 --reserve 16 --super-chunk 2, --kv-stream on): `680bed1b…`,
  pp 595.9, tg 9.6 (pre-merge: 596.3/10.0).
- decision 32k: pass (3/3 якорь); 160k/200k: progress (обновление апстрима 138 коммитов при
  паритете q36-окон бит-в-бит — по прецеденту новой возможности).
