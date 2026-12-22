# DECISION_RECORD

- decision: путь MERGED — ff-мерж ветки task/SPARSE-NEMO-2026-12-22 в main (6a79926ce -> 19dde0d50); ветка ARCHIVED не использовалась
- reason: progress на обоих полных окнах (160k +36.1%, 200k +45.4% pp; ON-рука 1326.3 tok/s на 200k — выше целевой планки 1200) и needle survived на 32k; детерминизм dense-ветки байт-сохранён (off-руки == якоря W14)
- evidence: metrics.json (decisions 160k/200k = progress, registered WF_RC=0); FULL_RUN_REPORT.md; INTEGRATION_REPORT.md (verdict INTEGRATION_APPROVED); UPSTREAM_PR_CHECK.md (result pass); REVIEW_REPORT.md (CODE_APPROVED, ревизия 1)
- feedback: принятый остаток — PR в апстрим не открывался (по решению хозяина); needle-промпт на 200k не пересобран (бэклог W12); расхождение gen-последовательностей ON-руки на полных окнах задокументировано как встроенное свойство разреженного внимания (FULL_RUN_REPORT, оговорка 2)