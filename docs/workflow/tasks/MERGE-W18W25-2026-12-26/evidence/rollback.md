# План отката

1. `git revert` merge-коммитов sync/w18-w25-merge (W18, W25) и cherry-pick resident — три коммита истории;
   либо сброс main на bak/main-pre-rewrite (f9a86ebf1) при откате переписывания.
2. Все фичи opt-in: --fdec, --kv fp8, ledger-баннер безвреден; SPR-волна — чистый перенос без изменения
   поведения (reconstruct + сборка + тесты).
3. Откат W26 (KV-стрим) — отдельный revert его коммитов; дефолт --kv-stream off.
