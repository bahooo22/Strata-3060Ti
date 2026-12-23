# DECISION_RECORD

- decision: progress — ветка W17 (77e9af01a + артефакты) готова к ff-merge в main.
- reason: перенесён недостающий из qwen4/nemotron класс KV — fp8 (E4M3) как --kv fp8; дефолт q4_0
  бит-в-бит (3/3), fp8 == q4_0 на 16 токенах; инвентарь показал, что остальные улучшения у q36 уже есть
  (аналоги MTP, reuse, expert cache, pinned host memory, профиль, F16LO).
- evidence: PATCH.diff, FAST_RUN_REPORT.md, metrics.json.
