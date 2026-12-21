# UPSTREAM_PR_CHECK S3-LEFT-2026-12-21

Проверка пригодности патча для апстрима (PR пока не открыт: push/PR — по решению
хозяина, разрешение серии).

- Область: `engine/include/strata/qwen35/engine.hpp` (+8: публичное лицо
  `fill_score_snapshot`), `engine/src/qwen35/q36_engine.cu` (+45: env-гейт
  STRATA_Q36_SCORER_INDEXER, зеркало scorer_scores, Qwen35StatsProvider +
  ScorerIndexer::attach, синхронизация на входе eviction, экспорт после anon-ns),
  `engine/src/inkling2/cuda/ink_hybrid.cuh` (+45/-4: per-key d_stat_keys до graph
  capture, записи в k_ink_doorbell_ring/k_ink_stage_plan, batch host-путь,
  stats_per_key), `engine/src/inkling2/cuda/ink_runner.cuh` (+2: сброс d_stat_keys/
  h_stat_keys), `engine/src/inkling2/cuda/ink_cuda_backend.cu` (+23: lazy attach
  Ink2StatsProvider per-key под STRATA_INK_SCORER_INDEXER),
  `engine/src/inkling2/ink2_block_stats_adapter.hpp` (+28/-5: per-key режим +
  тег Ink2PerKeyTag). LLM-ядро и раскладки не изменены; HIP не затронут (cuda-only).
- Нейтральность: весь контур за строгими env-гейтами (strcmp "1"); при OFF ядрам
  inkling2 передаётся stat_keys==nullptr, g_score_hy q36 не регистрируется;
  дефолт бит-в-бит (fast-32k `435b2f52…` идентичен якорю W12, 6/6: OFF 3 + ON 3);
  ON-плечо пустое по поведению (без весов обученного скорера все 0.5 → FIFO,
  attach-строка в stderr 3/3 только на ON).
- Доказательства: fast-32k identity 6/6 (pp 800.5–801.5, tg 22.5–23.2 — OFF/ON
  перекрываются); configure RC=0, ninja RC=0 (strata_qwen35, strata_inkling_cuda,
  strata-q36, оба адаптер-теста); ctest q36_block_stats_adapter_test и
  ink2_block_stats_adapter_test Passed без правок тестов; validate_fast_metrics и
  validate_review прошли машинно (гейты G4/G5).
- Совместимость с апстрим-сборкой: qwen35 и inkling2 — форковые движки; контур
  опирается на форковые компоненты (`ScorerIndexer`, адаптеры block-stats, Hy::score,
  ink-ядра) — применим только в форке; апстриму волна не предложения.
- Риски для апстрима: нулевые (волна live не в апстрим-дереве); для форка — нет новых
  зависимостей и внешних интерфейсов; двусмысленность конструкторов (литерал 0 →
  uint64_t vs указатель) разрешена тегом без правки тестов (SRP); d_stat_keys
  аллоцируется до graph capture (стабильность указателя); VRAM при ON ~64–96 КиБ.
- Связь с планом: шаги 8/9 S3 — plumbing per-key статистики для обученного скорера
  (шаг 4 S4); перф-гейт волны нулевой (план :166) и эмпирически подтверждён.

status: pass (проверка пройдена; PR — по решению хозяина, волна fork-only)