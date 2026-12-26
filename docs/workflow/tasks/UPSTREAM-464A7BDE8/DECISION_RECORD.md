# DECISION_RECORD UPSTREAM-464A7BDE8

- decision: мерж `upstream/main` 464a7bde8 в sync-ветку по матрице конфликтов W13/W16:
  content-конфликты — union/upstream+наш слой (check_isa_guard, NativeSettings, engine.hpp,
  http seed, mtp max_drafts, cli hold); DU-файлы (расщеплены у нас) — апстрим-дельта перенесена
  в части (apply_split_hunks.py + ручные хунки) и DU удалены; sycl — по частям без компиляции
  (DPC++ нет, как W16).
- reason: апстрим ушёл на 138 коммитов; наши патчи W18/W25/W26/SPR и дефолты W20 должны
  остаться, новые апстрим-фичи (hold, random seed, max_drafts, Q2_K/Q3_K, IQ1_S) — прийти.
  Перенос через части сохраняет LAYOUT/SPR (обёртки из HEAD не раздуты).
- evidence: merge `303215294`, фиксы `145223ab6`, `286a41ea8`; BUILD_RC=0; ncx/nc_unit_test
  PASS; 32k×3 `5bdc04e8…`; 160k `680bed1b…` 821.3/17.5; 200k `680bed1b…` 595.9/9.6.
