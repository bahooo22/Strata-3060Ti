# TASK_IDEA UPSTREAM-464A7BDE8

- goal: мерж обновлений апстрима `upstream/main` = `464a7bde8` (138 коммитов, 462 файла,
  +53434/-6482 от синк-якоря b931c3063) в форк по правилам merge-with-evidence и W13/W16:
  матрица решений, якоря, evidence, пост-мерж волна layout, отчёт; без потери наших патчей
  (W18/W25/W26, линия q4/Q36/nemotron).
- idea: ветка `sync/upstream-464a7bde8` от main `262dff8b9`; пробный `merge-tree` даёт 15
  конфликтов: 6 modify/delete (i8_expert.cuh, iq_kernels.cu, nemochonk nc_engine.cu,
  nc_kernels.cu, nc_main.cpp, nc_unit_test.cpp — удалены/расколоты у нас, изменены в
  апстриме), 9 content (NativeSettings.tsx, nemochonk/engine.hpp, http/http_server.cuh,
  ncx_kernels.cu, ncx_main.cu, sycl ncsy_engine.cpp/ncsy_kernels.hpp/ncsy_main.cpp,
  tools/check_isa_guard.py). generate.cpp, layer.cpp, verify.cpp, prefill.cpp и cmake
  пересекаются, но мержатся автоматически — проверить семантику.
- strategy: каждое решение — строкой матрицы (ours|upstream|delta|hybrid|defer|drop):
  DU-nemochonk — перенести upstream-правки в наши части/обёртки (LAYOUT.md, MIGRATION-MANIFEST);
  content-конфликты — ручной merge по матрице; web/NativeSettings — upstream-редизайн (как W16).
- constraints: SPR (наши улучшения — в своих файлах, в апстримных тонкие хуки); дефолт
  форка (fp8-микс, kv-resident 16384 + LM-резерв) и наши патчи сохраняются; прогоны — после
  программирования (W23 на паузе); сборка: cuda-compile + cmake-cpu (+hip-compile если тулчейн).
- expected_effect: форк на актуальном апстриме 464a7bde8; парити логитов 4096/32768 bit-exact
  и fast 32k 3/3; полная приёмка по merge-plan; MIGRATION-MANIFEST/LAYOUT перегенерированы.
- base_sha: `262dff8b9656fb08defa65b9333b140e8fd50faa`
- branch: `sync/upstream-464a7bde8`
