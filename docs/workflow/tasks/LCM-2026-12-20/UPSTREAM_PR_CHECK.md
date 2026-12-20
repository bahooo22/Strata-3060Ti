# UPSTREAM_PR_CHECK LCM-2026-12-20

Проверка пригодности патча для апстрима (PR пока не открыт: push/PR — по решению хозяина, разрешение серии).

- Область: `engine/src/nemochonk/engine/live_cache.hpp` (шим над `include/strata/core/live_cache.hpp`, +8/-117),
  `engine/include/strata/core/epoch_coordinator.hpp` (новый, host-only `strata::sync::EpochCoordinator`, +57),
  `engine/tests/core/epoch_coordinator_test.cpp` (новый, +56), `engine/cmake/strata_gpu_engine.cmake` (+9: тест-блок).
  LLM-ядро и nemotron/qwen runtime не изменены.
- Нейтральность: шим сохраняет алиас `strata::nemochonk::live` — includers (block_stats_adapter.hpp,
  engine_part01/04/05.cuh, unit_test_part01.cuh) не правятся; EpochCoordinator пока без потребителей (W3/S2-V2),
  поведенческой связки с default-путём нет.
- Доказательства: fast-32k бит-в-бит (`da2814…`, base×3 = cand×3; pp-медианы 1284.9 vs 1284.6, -0.02 %);
  ctest 5/5 PASS; nc_unit_test RC=0 / 78 PASS; cmake-cpu configure-only OK; cuda-сборка BUILD_RC=0 ([21/21]).
- Совместимость с апстрим-сборкой: дерево nemochonk — специфика форка, шим `live_cache.hpp` применим только в форке;
  `epoch_coordinator.hpp` — генерический host-only header в `strata/core`, апстрим-совместим как есть.
- Риски для апстрима: нет — патч не добавляет зависимостей и внешних интерфейсов; контракт `publish()`
  (только после arrivals всех воркеров предыдущего generation) описан в шапке и DOC_IMPL.

status: pass (проверка пройдена; PR — по решению хозяина)