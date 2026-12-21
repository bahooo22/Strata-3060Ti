# FAST_RUN_REPORT — W4 F16LO

- window: fast 32k (--max-ctx 32768; prompt = 32000 token-id, ThinkingCap, greedy, max-new 64)
  + needle 196k (--max-ctx 200704; prompt 196158 token-id, max-new 16, greedy)
- runs: fast 32k — 3 на плечо (off-branch + on-f16lo), всего 6; needle — 3 на плечо
  (start/mid/end), всего 6; каждый rc=0, gen_count=64 (fast) / 16 (needle)
- hardware: RTX 3060Ti 8 ГиБ VRAM
- build_flags: Release, CUDA arch 86, nvcc 13.3, MSVC 14.51; обе руки — одна сборка
  F:/tmp/build-w4-f16lo-1221 (ветка task/F16LO-2026-12-21, база a75795084); ON =
  STRATA_NEMO_F16LO=1 (ядро k4x32lo), OFF = env отсутствует/=0 (дефолтный k4x32).
  Прогон: run_fast32k_side.py (glm/scripts), needle-bat'ы F:/tmp/build-w4-f16lo-1221.
  Логи и summary — glm/2026-12-21_session/w4-f16lo/ (32k-{off,on}-*.log,
  summary-off-branch.json, summary-on-f16lo.json, needle-{off,on}-{start,mid,end}.log,
  parse_needle_logs.py)
- median: fast 32k OFF pp 1261.1 tok/s (prompt total 25.37 s), ON pp 1209.9 tok/s
  (26.45 s); tg step median 0.02 s обе стороны; needle 196k OFF pp 978.4 tok/s
  (200.5 s), ON pp 825.5 tok/s (237.6 s)
- spread: fast 32k OFF pp 1146.5–1274.0 tok/s (run 1 — холодный, 34.3 s wall;
  тёплые 1261.1/1274.0); ON pp 1199.3–1211.6 tok/s; needle OFF 835.0–978.5
  (835.0 — первый прогон очереди, холодный; 978.4/978.5 — последующие);
  ON 825.3–825.5 (стабильно)
- sanity_threshold: побитовое совпадение gen-id (sha256 по 64 id): OFF = ON =
  da2814149402d02a0fc4a998ed145998ac929a591a34e993fc291bad90042e02 = якорь W1/W2 —
  ON-плечо fast 32k дельта к якорю 0 токенов; внутренняя воспроизводимость 3/3
  bit-exact на каждой стороне — PASS
- needle (качество ON): код «lantern xenon copper 8317», игла на позициях
  0.020/0.500/0.970 промпта (196158 токенов, roundtrip-декод контроллирует наличие
  иглы); score по методике glm/scripts/needle_128k.py (точное вхождение кода):
  OFF 3/3 hit, ON 3/3 hit; ответы обеих рук идентичны на всех трёх позициях
  («lantern xenon copper 8317<|im_end|>…») — recall F16LO не деградировал
- delta-логиты: отдельного логит-дампа нет; численная дельта ON vs OFF не
  проявляется в greedy-декоде — gen-последовательности бит-идентичны (fast 32k
  sha256) и needle-ответы идентичны на всех позициях; residual-softmax меняет
  fp32- вероятности внутри слайса, но argmax-траектория на этих прогонах не сдвинулась
- delta_vs_32k_baseline: fast 32k pp −4.1% по медиане (1261.1 → 1209.9; плановая
  гипотеза −0..2%, факт чуть выше — цена второго PV mma + occupancy 3→2 блока/SM
  (прибавка smem = sizeof(SmemLoT), static_assert ≤ 101376 цел)); регистры 80/80,
  stack 0, local 0 у k_fa_prefill<4,32> обе руки (resource-list-branch.csv);
  spills: те же 6 предсуществующих violation'ов что и на base (spill-base.txt ==
  spill-branch.txt по составу; новых от lo-варианта нет). Needle 196k: OFF-медиана
  978.4 vs ON 825.5 tok/s (−15.6%) — на длинном окне цена occupancy выше, чем на 32k;
  definitive дельта длинного окна — за гейтом UPSTREAM_PR_CHECK (full 160k+200k
  ON vs OFF same-day worktree-сборки). Дефолт OFF — рантайм main не затронут
- verdict: fast 32k PASS (bit-exact якорь + ON-quality: needle 6/6, дельта 0 токенов);
  speed-дельта ON зафиксирована (−4.1% @32k), accepted — opt-in ветка