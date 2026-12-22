# FAST_RUN_REPORT S1-KV-2026-12-22

- window: 32k
- runs: 6 serve (OFF 3 + ON 3) + 6 batch-identity (логиты/decode64) + 6 needle (~31k ids) —
  всего 18rc=0-прогонов на двух exe; модель qwen4-abiray-iq4 (pack D:/Strata/models/Abiray/qwen4-abiray-iq4,
  trunk trunk-abiray-iq4.gguf, PLE Qwen4-35B-A3B-Uncensored-i1-IQ4_XS.gguf)
- hardware: RTX 3060 Ti (sm_86), CUDA 13.3, MSVC + Ninja, Release; хост 31.87 GiB RAM
- build_flags: -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86; STRATA_GEOMETRY=q4_lite;
  exe_sha256: baseline (f249f581c) 4cb222f0dabfc3adf75452d25fc74cce576a556b9861579c27e96f4038bfa67f,
  pre-fix (62c01cc22) 3e2a41069fc9f78bb94aeec7d8333c3634ce768f27cbd52a0a483791e3669d6d,
  post-fix (2b33f470a) c628726e871e59055175bb94856ab2da92e555e797dab13cd00411cd0401a0e8
- runner: glm/2026-12-22_session/s1kv-g4/run_cli_g4.py + rerun_fx.py (resume-guard); промпты
  prompt32k-id.txt (32000 ids) и prompt-needle-{50,75,93}.txt (~31k ids, игла на 0.50/0.75/0.93);
  serve: --spec 2 --prefill 4096 --ple-io direct --max-context 32768 --kv fp16 --serve, GEN/DONE/T,
  greedy --max-new 64; batch: --tokens-file + STRATA_DUMP_FIRST_LOGITS; ON-рука: STRATA_Q4_KV_MIX=fp8
- median: OFF tg 25.5 tok/s, pp 965.9 tok/s; ON tg 27.3 tok/s (+7%), pp 909.4 tok/s (−5.9% —
  в пределах межпрогонного разброса serve; OFF-после-фикса fx-ident-new-1 дал tg 27.5/pp 892.1)
- spread: OFF tg 25.0–25.5, pp 951.7–971.2; ON tg 26.9–28.3, pp 887.8–951.1 (serve ±5% —
  недетерминированность текста движка ADAPT_FETCH; identity-гейт на batch-основе)
- sanity_threshold:
  - OFF бит-в-бит: batch-логиты a477bc56… (baseline-exe == task-exe pre-fix == post-fix,
    max_abs_diff 0.0, 0/248320 float); batch-8 gen b3a8f2ce… во ВСЕХ руках включая ON;
    decode64 7844122c… (pre-fix == post-fix); порог — совпадение sha256, не допуск.
  - ON связный детерминированный: fx-on-new-1/2/3 gen 7d7fbb50… ×3 (до фикса fp8 — 062bd836…
    мусор с токена 0, корень — fp8-проводка prefill, исправлена 2b33f470a).
  - ON качество: needle-on hit_full 3/3 (до фикса 0/3); логит-дельта vs fp16: argmax 19=19,
    top10 overlap 10/10, abs_diff_mean 0.195, max 1.261 (до фикса: argmax_on 99790, overlap 0/10,
    mean 1.91, max 21.4).
- delta_vs_32k_baseline:
  - OFF-путь волны: бит-в-бит с f249f581c на всех batch-мерках (логиты/decode64/batch-8) — гейт
    эквивалентности дефолта выполнен; ON-рука (fp8/микс) — новая функциональность, не регрессия.
  - перф: ON tg медиана +7% (26.9/27.3/28.3 vs 25.5/25.0/25.5), но OFF-serve после фикса дал
    tg 27.5 — в пределах межпрогонного разброса; окончательная атрибуция ставки +5–25% (цель
    TG@200k fp8-KV) — полные окна 160k/200k qwen4-abiray на гейте UPSTREAM_PR_CHECK.
  - найден и исправлен баг fp8-проводки prefill kv_append (62c01cc22 → 2b33f470a, +14/-8):
    при MIX=fp8 префилл писал INT8-коды, attention читал E4M3 → мусор с токена 0; числа до/после
    — в секции sanity_threshold выше.

## Прогон-таблица (serve 32k)

| side | run | prompt_ms | decode_ms | pp tok/s | tg tok/s | gen_sha256 (16) |
|---|---|---|---|---|---|---|
| off | 1 | 32949 | 2511 | 971.2 | 25.5 | 4a8c7e1ac2e5d6da |
| off | 2 | 33622 | 2559 | 951.7 | 25.0 | 4a8c7e1ac2e5d6da |
| off | 3 | 33130 | 2513 | 965.9 | 25.5 | 4a8c7e1ac2e5d6da |
| on-fp8 | 1 | 36044 | 2377 | 887.8 | 26.9 | 7d7fbb5046bc98cd |
| on-fp8 | 2 | 35188 | 2341 | 909.4 | 27.3 | 7d7fbb5046bc98cd |
| on-fp8 | 3 | 33647 | 2259 | 951.1 | 28.3 | 7d7fbb5046bc98cd |
| off (после фикса) | fx-ident-1 | 35869 | 2329 | 892.1 | 27.5 | 9eebf942a925a13b |

## Прогон-таблица (batch identity, 32k)

| run | exe | mix | n_gen | gen_sha256 (16) | logits_sha256 (16) |
|---|---|---|---|---|---|
| logitsb-base-1 | baseline f249f581c | — | 8 | b3a8f2ce6cd3dd17 | a477bc567cda26b0 |
| logitsb-new-1 | task pre-fix | — | 8 | b3a8f2ce6cd3dd17 | a477bc567cda26b0 |
| fx-logitsb-new-1 | task post-fix | — | 8 | b3a8f2ce6cd3dd17 | a477bc567cda26b0 |
| fx-logitsb-on-1 | task post-fix | fp8 | 8 | b3a8f2ce6cd3dd17 | 44d76b238ebd1899 |
| decode64-new-1 | task pre-fix | — | 64 | 7844122c0f47f22b | a477bc567cda26b0 |
| fx-decode64-new-1 | task post-fix | — | 64 | 7844122c0f47f22b | a477bc567cda26b0 |

## Прогон-таблица (needle ~31k, hit по методике analyze_fx.py)

| run | mix | ids | tg tok/s | hit_full |
|---|---|---|---|---|
| needle-off-50/75/93 | — | 31092/31095/31091 | 33.3/36.0/34.5 | true/true/true |
| needle-on-50/75/93 (pre-fix) | fp8 | те же | 34.8/36.4/37.1 | false (мусорный текст) |
| fx-needle-on-50/75/93 (post-fix) | fp8 | те же | 34.6/35.2/34.3 | true/true/true |

## Environment-note (стенд, не регрессия)

Два старта (fx-decode64-new-1 10:09:32, fx-fp8short-new-off-2 10:25:52) упали rc=1 на граничной
RAM-проверке движка: resident-complement 12.97 GiB > available (20.68/20.88) − 8 GiB headroom.
Причина — страницы ~13 GiB предыдущего strata-процесса не успели высвободиться; повторный прогон
после освобождения памяти прошёл rc=0 (decode64 wall 84 s бит-в-бит; fp8short wall 47.5 s).
Методика кампании — последовательные прогоны без наложения.

## Решение

decision: pass — гейт G4 (fast 32k): OFF бит-в-бит с baseline на всех batch-мерках (порог sha256),
ON-рука связна и детерминирована (gen sha ×3), needle-on 3/3, логит-распределение fp8 сохранено
(argmax/top10); fp8-проводка prefill исправлена 2b33f470a и подтверждена до/после числами.
Перф-атрибуция ставки (+5–25% TG@200k) отнесена на полные окна UPSTREAM_PR_CHECK.