# FULL_RUN_REPORT LCM-2026-12-20

- 160k: full not run: default path unchanged — W1-патч не трогает nemotron/qwen runtime-код (шим `live_cache.hpp` + новый header `strata/core/epoch_coordinator.hpp`; ни один includer default-пути их не использует). Паритет по fast-32k: генерация бит-в-бит (`da2814…`, base×3 = cand×3). decision: progress.
- 200k: full not run: default path unchanged — тот же аргумент; 200k-окно замерялось на main `8a80f1111` (гейт W9, AUDIT-08), патч на него не влияет. decision: progress.
- comparison_rule: только одноимённые окна и профили — соблюдается: полных окон не запускалось, единственное фактическое сравнение — fast-32k base vs cand (одинаковый профиль: ThinkingCap nemotron IQ4_XS, max-ctx 32768, prompt 32000 token-id, max-new 64, greedy).
- основание (paid-исключение плана от 2026-12-20): для волн с байт-идентичным дефолтом достаточно fast 32k ≥3 + пустое ON-плечо + строка «full not run: default path unchanged». ON-плечо пусто: диффа кода нет (4 файла: шим, header, тест, cmake-блок), LLM-движок не изменён.
- записи метрик: `docs/workflow/tasks/LCM-2026-12-20/metrics.json` (160k/200k — по одной записи со ссылкой на принятое основание).