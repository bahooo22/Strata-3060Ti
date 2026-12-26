# UPSTREAM_PR_CHECK W26-Q35KVSTREAM-2026-12-26

- result: `pass`
- Апстрим-рефы: `upstream/main` = `64056e7d7` (v0.2.41+), `alesha/main` = `a325d8652`.
- Проверка: в `upstream/main` нет KV-стрима/трёхуровневого KV-стора для q36
  (`git grep -n 'kv_stream\|kv-stream' upstream/main -- engine/src/qwen35` пусто; движок q36
  там держит KV в VRAM). Патч — наша уникальная возможность; PR в апстрим не открывался
  (решение хозяина: внешние PR — только по слову).
- SPR-форма пригодна для апстрима: новый файл `q36_kv_stream.cuh` + тонкие хуки (include,
  парсер 5 флагов, configure, 2 alloc_layer, 1 touch); дефолт off — поведение апстрима
  байт-в-байт.
- Замечание: хуки в `q36_engine.cu` — точки касания будущего upstream-мержа (этап 4 плана);
  матрица решений будет вестись по правилам merge-with-evidence в той задаче.
