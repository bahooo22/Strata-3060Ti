# REVIEW_REPORT W17-Q35PORT-2026-12-23

- reviewer: 9ba7a8a6-9973-4bce-8a66-93acde030932 (N; independent: false — разрешение хозяина, все роли в одном
  сеансе; self-approval заменён машинным гейтом workflow.py: reviewer != codeAuthor)
- reviewed: PATCH.diff (124 строки), IMPL_PLAN.md, DOC_IMPL.md, FAST_RUN_REPORT.md, metrics.json; коммит 77e9af01a.
- C1..C10: true
  - C1 границы TASK_IDEA: KV_FP8 (E4M3) в qwen35moe, opt-in --kv fp8; дефолт q4_0 не тронут — да.
  - C2 структура: правка в q36_engine.cu (switch/case по образцу KV_Q8; kv_fp8.hpp общие хелперы) — да.
  - C3 эквивалентность: KAT 32k --kv q4_0 3/3 gen_sha 5bdc04e8…; fp8 == q4_0 бит-в-бит — да.
  - C4 регресс: ветки KV_Q4/KV_Q8/F32 не изменены; FDEC только Q8/Q4 (fp8 идёт split-K, предупреждение) — да.
  - C5 замеры: pp 1460.4-1460.6 (q4_0), 1460.2 (fp8); tg 19-21; VRAM-free 2.95 -> 2.78 GiB — да.
  - C6 сборка: build28 RC=0 (4/4: strata-q36.exe + strata.exe) — да.
  - C7 ритуал: check_body_numstat 0 замечаний; leakcheck --prose Чисто — да.
  - C8 схемы: idea/algorithm json + mmd сгенерированы workflow.py diagram — да.
  - C9 остаток: FDEC для fp8 не добавлен; full 160k/200k не гонялся (paid-исключение: дефолт не изменён) — да.
  - C10 push/CLEANUP: не выполнялись — да.
- rejection_code: none
- verdict: CODE_APPROVED
