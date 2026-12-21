# FAST_RUN_REPORT S3-LEFT-2026-12-21

- window: 32k
- runs: 6 (OFF 3 + ON 3; KAT-Coder-V2.5-Dev-35B-A3B-MTP-ABLITERATED.i1-IQ4_XS.gguf,
  strata-q36.exe из сборки ветки task/S3-LEFT-2026-12-21 @ bfe30fd5b)
- hardware: RTX 3060 Ti (sm_86), CUDA 13.3.33, MSVC + Ninja, Release
- build_flags: -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86;
  exe_sha256 46de3a68ecd52705f838c1c91eb3cdafee48c8c9cc2283717c5e128f27b3823b
- runner: glm/2026-12-21_session/s3left-1221/run_q36_fast32k_side.py (копия W12-раннера;
  ON-плечо ставит STRATA_Q36_SCORER_INDEXER=1); промпт prompt32k.txt (32000 ids),
  GEN 64 deterministic=1, --max-context 32768 --fa all --mtp 0 --kv-type q4_0
  --chunk 128 --batch 1 --prefill 2048 --super-chunk 8 --att-mb 256 --vram-reserve-mib 512
- median: gen_sha256 всех 6 прогонов = 435b2f5207c66a1dc2a4b22ad435755f9db593938719fd8a05094664cafa4fce;
  pp median ~801 tok/s, tg median ~22.9 tok/s
- spread: pp 800.5–801.5 tok/s, tg 22.5–23.2 tok/s, prompt_ms 39924–39973, decode_ms 2756–2848
  (разброс OFF и ON перекрывается — в пределах межпрогонной дисперсии W12)
- sanity_threshold: gen_sha256 == baseline-якорь (см. ниже) на всех прогонах; finish=length
  на всех; tiles=[0] на всех
- delta_vs_32k_baseline:
  - ген-идентичность: 6/6 sha256 совпадают с якорем W12 Q36-F16LO (off-run01..03,
    gen_sha256 435b2f52…); якорь валиден как база для 2079053ff — qwen35-путь не менялся
    с 066520ac4 (W12): STAGE-V2/NEMO-REUSE/NEMO-RESUME трогали только engine/src/nemotron.
  - перф: OFF pp 800.5/801.2/800.5… vs ON pp 800.8/801.5/801.3 — разницы нет (гейт не
    в горячем пути; прирост 0%, план W6 :166).
  - ON-плечо: во всех 3 stderr — строка «[q36] scorer indexer attached (STRATA_Q36_SCORER_INDEXER=1;
    without weights every score is 0.5 -> FIFO)»; в OFF-stderr строки нет (0 совпадений).
    Без весов скорера rank_next вырождается в FIFO — поведение идентично (прецедент q4lite W2c).

## Прогон-таблица

| side | run | prompt_ms | decode_ms | pp tok/s | tg tok/s | gen_sha256 (16) |
|---|---|---|---|---|---|---|
| off | 01 | 39950 | 2848 | 801.0 | 22.5 | 435b2f5207c66a1d |
| off | 02 | 39942 | 2780 | 801.2 | 23.0 | 435b2f5207c66a1d |
| off | 03 | 39973 | 2756 | 800.5 | 23.2 | 435b2f5207c66a1d |
| on | 01 | 39959 | 2772 | 800.8 | 23.1 | 435b2f5207c66a1d |
| on | 02 | 39924 | 2814 | 801.5 | 22.7 | 435b2f5207c66a1d |
| on | 03 | 39935 | 2806 | 801.3 | 22.8 | 435b2f5207c66a1d |

## Решение

decision: pass — гейт W6 (0% прирост перфа, fast 32k identity ≥3) выполнен: OFF 3/3 идентичны
якорю, ON 3/3 идентичны OFF, attach-проводка подтверждена только на ON-плече.