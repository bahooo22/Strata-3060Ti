# Запрос независимого architecture review (merge-plan W18/W25)

Кандидат: тег `merge-w18w25-candidate` (sync/w18-w25-merge). План: `merge-plan.json` в этом каталоге.
Ревьюер должен быть не автором коммитов (не eXample / не self) и подписать:

1. Контракт: 12 строк matrix, все `ours`; в апстриме (b931c3063) фич нет — контракт единственный наш.
2. Маршрут: подтверждён зондом (`--fdec` -> fdec_route=true) и живыми баннерами.
3. Инварианты: дефолт без флагов не изменён; биты 32k/160k/200k совпадают (sha 680bed1b…).
4. Ресурсы: W18 +7..+48 % tg; W25 паритет 160k/200k.
5. Альтернативы: squash оставлен (отклонено); апстрим-мерж отложен на этап 4; вынос списков в SPR-волну.
6. Откат: revert коммитов; все фичи opt-in.

Подпись (заполнить): reviewer=<имя/UUID>, date=YYYY-MM-DD, verdict=approved,
signature=<sha256 файла docs/workflow/tasks/W18-Q35ALLPORTS-2026-12-25/REVIEW_REPORT.md>,
artifact=docs/workflow/tasks/MERGE-W18W25-2026-12-26/architecture-review-request.md
