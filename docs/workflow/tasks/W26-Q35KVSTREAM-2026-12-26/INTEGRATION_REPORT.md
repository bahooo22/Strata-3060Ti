# INTEGRATION_REPORT W26-Q35KVSTREAM-2026-12-26

- verdict: `INTEGRATION_APPROVED`
- scope: `engine/src/qwen35/q36_kv_stream.cuh` (новый), хуки `q36_engine.cu`,
  `q36_feature_map.cuh`; ветка `task/W26-Q35KVSTREAM-2026-12-26` (база `6b1b6c71a`).
- Проверки: сборка sm_86 `BUILD_RC=0` (`F:/tmp/build-w26-1226`); `feature_ledger_test: PASS`;
  `fdec_decode_golden: 16384 checks, 0 failed`; 32k off/on (r1–r3) — якорь `5bdc04e8…`
  (pp ~1458, tg ~21.9); RAM-ступень (32k) и SSD-ступень (32k, `sata3`) — бит-в-бит;
  160k on-auto — pp 821.7 / tg 17.3, `680bed1b…`; 200k on-auto — VRAM 9 + RAM 2, pp 596.3 /
  tg 10.0, `680bed1b…`.
- Интеграция с main: ветка W26 стоит поверх sync-кандидата (`6b1b6c71a` = W2 переписанного
  переноса W18/W25); перенос в main — после подписи независимого ревьюера и перевода main на
  sync-кандидат (ff-only, force-push по слову хозяйки).
- Замечание преемственности: на 160k стрим не активен (всё в VRAM) — паритет; выигрыш
  (новая возможность) на 200k fp8: стартует там, где без стрима rc=1/отказ.
- Остаток: HIP/SYCL/Metal не собирались; POSIX-ветка SSD не компилировалась; `copy_session`
  при стриме не поддержан (n_sess=1).
