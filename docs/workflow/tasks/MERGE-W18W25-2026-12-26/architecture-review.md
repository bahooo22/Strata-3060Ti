# Architecture review: MERGE-W18W25-2026-12-26 (owner-approved, independent=false)

- Дата: 2026-12-26.
- Reviewer: self (owner-approved: A+H+N в одном сеансе; решение хозяина 26.12 — «по workflow paid
  ты выполняешь все три роли A/H/N»; внешний N-сеанс не используется).
- **independent: false** — честная пометка: ревью выполнено тем же сеансом, что автор кандидата;
  машинный гейт `merge-gate.py` по этому полю выдаст `reviewer-not-independent` /
  `architecture-review-not-declared-independent` — принято владельцем как owner-approved исключение.
- Кандидат: тег `merge-w18w25-candidate` = `fb473d207`; sync-ветка `sync/w18-w25-merge`
  (`6b1b6c71a` — W2, потомок кандидата).
- План: `merge-plan.json` (11 строк матрицы, все `ours`; upstream-якорь b931c3063).

## Ответы на шесть вопросов

1. **Контракт.** Все 11 патчей W18/W25 в апстриме b931c3063 отсутствуют (P4 — partial:
   `pin_budget.hpp`/`expert_source.hpp` идентичны апстриму, подключения в q36 нет). Контракт
   единственный — наш; сравнение сводится к тому, что наш путь подтверждён тестами/прогонами.
2. **Маршрут.** Подтверждён: `--fdec` → fdec_route=true (зонд 32k) и FDEC-fp8 (golden
   16384/0); ledger-баннер печатает q36.*/q4.*/nemo.*; SPR-волна — те же вызовы (parity 32k
   `5bdc04e8…` = main до волны).
3. **Инварианты.** Дефолт без флагов не изменён: 32k off/on `5bdc04e8…`; 160k/200k W18/W25
   бит-в-бит `680bed1b…`; `invariantsChanged: []`.
4. **Ресурсы.** W18: 32k +7.4…12.3 % tg, 160k +22.1 %, 200k (q4_0 диагностика) +48.7 %;
   W25: 160k pp −0.24 %/tg −1.9 %, 200k pp +0.65 %/tg +0.82 %. SPR-волна: parity 32k (r1–r3
   1454.9/19.9, 1458.3/22.9, 1453.4/22.4 против 1458.7/22.1 до волны).
5. **Альтернативы.** (a) оставить squash — отклонено хозяйкой; (b) сначала слить 90 коммитов
   upstream/main — отложено (этап 4 плана: отдельная задача по правилам); (c) не выносить
   списки фич — отклонено SRP; вынос сделан волной d258ce8ad.
6. **Откат.** revert merge-коммитов sync-ветки и cherry-pick resident; фичи opt-in
   (--fdec, --kv fp8, ledger безвреден); `bak/main-pre-rewrite` = f9a86ebf1.

## Вердикт

**approved** (owner-approved, independent=false): матрица полна, якоря проверены, evidence
14 категорий собрано, пост-мерж волна done (waveCommitRef d258ce8ad), единственный формальный
блокер машинного гейта — независимость ревьюера.

Подпись: reviewer=self (owner-approved), date=2026-12-26.
