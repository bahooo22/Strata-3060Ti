# DECISION_RECORD

- decision: progress — ветка W13 (6acdff174 + фиксы 93e6eb194, 942ef1dda + артефакты) готова к ff-merge в main.
- reason: 51/51 конфликт разрешён; сборка BUILD_RC=0; fast 32k 3/3 бит-в-бит якорь; needle @200k 3/3 hit=1.0;
  full 160k/200k rc=0; регрессии fp8-микса (with_indexer) и точности 200k (auto KV-spill) найдены и устранены.
- evidence: FULL_RUN_REPORT.md, FAST_RUN_REPORT.md, UPSTREAM_PR_CHECK.md, MERGE_MATRIX.md, metrics.json,
  glm/2026-12-23_session/w13-upstream-1223/STATE.md (T1-T4, compute-sanitizer лог).
- feedback: push — по явному слову хозяина; +35% pp от auto KV-spill доступны только после починки streaming (апстрим).
