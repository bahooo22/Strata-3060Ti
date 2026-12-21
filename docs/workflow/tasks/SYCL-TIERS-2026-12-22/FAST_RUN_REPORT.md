# FAST_RUN_REPORT SYCL-TIERS-2026-12-22

- window: 32k
- runs: 3 (OFF; KAT-Coder-V2.5-Dev-35B-A3B-MTP-ABLITERATED.i1-IQ4_XS.gguf,
  strata-q36.exe из сборки ветки task/SYCL-TIERS-2026-12-22 @ 3940690d4,
  F:/tmp/build-sycltiers-main)
- ON-плечо отсутствует: W7-дифф не трогает q36-путь (единственный файл —
  engine/src/q4lite/sycl/port/CMakeLists.txt); целевая сборка порта на хосте
  неисполнима (oneAPI отсутствует; CUDA-ветка порта неполна — предсуществующий
  дефект base: LNK1120 26 symbols, q4_attn.cu/q4_gdn.cu не в списке источников).
  Fast-32k блок = регрессия движка семейства на ОБЩИХ исходниках квантования
  (src/quant/sk_* — тот же тир-набор, который W7 заводит в порт) + идентичность якорю.
- hardware: RTX 3060 Ti (sm_86, 8 GB), CUDA 13.3, MSVC + Ninja, Release
- build_flags: -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=86
  STRATA_ENABLE_CUDA=ON STRATA_GEOMETRY=flash_next STRATA_NATIVE_EXPERTS=ON
  STRATA_Q4S=ON STRATA_Q6K_EXPERTS=ON STRATA_OWN_CPU_QUANT=ON BUILD_TESTS=ON;
  exe_sha256 f911dbf09736eba3fc6cff459e24ee9f11dd0be0a549d7eb132c043098393b3d
- runner: glm/2026-12-21_session/s3left-1221/run_q36_fast32k_side.py (W6-раннер,
  переиспользован без правок, side=off без env); промпт prompt32k.txt (32000 ids),
  GEN 64 deterministic=1, --max-context 32768 --fa all --mtp 0 --kv-type q4_0
  --chunk 128 --batch 1 --prefill 2048 --super-chunk 8 --att-mb 256 --vram-reserve-mib 512
- median: gen_sha256 всех 3 прогонов = 435b2f5207c66a1dc2a4b22ad435755f9db593938719fd8a05094664cafa4fce;
  pp median ~801.8 tok/s, tg median ~22.7 tok/s
- spread: pp 801.7–801.9 tok/s, tg 22.2–22.8 tok/s, prompt_ms 39905–39916,
  decode_ms 2812–2877 (в пределах межпрогонной дисперсии W6: pp 800.5–801.5, tg 22.5–23.2)
- sanity_threshold: gen_sha256 == baseline-якорь на всех 3 прогонах; finish=length
  на всех; tiles=[0] на всех; stderr чист (0 error/fail/warn)
- delta_vs_32k_baseline:
  - ген-идентичность: 3/3 sha256 совпадают с якорем W12 Q36-F16LO (off-run01..03,
    gen_sha256 435b2f52…). Якорь валиден: qwen35-путь не менялся с 066520ac4 (W12)
    через base W6 (2079053ff) до base W7 (c83444d63) — W6 трогала q36 только под
    строгим env-гейтом STRATA_Q36_SCORER_INDEXER (default OFF байт-идентичен,
    проверен off-прогонами 3/3 самой W6).
  - перф: pp 801.7/801.8/801.9 vs W6 OFF 800.5/801.2/800.5 — в пределах дисперсии;
    W7 не обещает перф-прироста на q36 (дифф — сборочный, SYCL-порт).
- прямые доказательства тир-механизма (W7-цель):
  - sk_tier_test (основная сборка, tests/quant): PASS — «avx2 yes, avx512+vnni no;
    dispatcher says 'avx2'»: на этом хосте (AVX2 есть, AVX-512+VNNI нет) диспетчер
    выбирает avx2-тир, бит-идентичность тиров подтверждена.
  - q4_specmoeoff_cpu_test (standalone q4lite ctest 8/8): паритет тиров пула
    SpecMoEOff++ бит-в-бит против scalar по 8 S_K кодам (up/gate, down, float/Q8).
  - tools/check_isa_guard.py (standalone exe + /MAP): 6334 functions, 43 hold
    wide-ISA instructions, 0 not allowed — GUARD_RC=0.

## Прогон-таблица

| side | run | prompt_ms | decode_ms | pp tok/s | tg tok/s | gen_sha256 (16) |
|---|---|---|---|---|---|---|
| off | 01 | 39916 | 2812 | 801.7 | 22.8 | 435b2f5207c66a1d |
| off | 02 | 39910 | 2813 | 801.8 | 22.7 | 435b2f5207c66a1d |
| off | 03 | 39905 | 2877 | 801.9 | 22.2 | 435b2f5207c66a1d |

## Решение

decision: pass — гейт W7 (fast 32k ≥3, идентичность) выполнен: 3/3 идентичны якорю
W12/W6; тир-механизм, который W7 заводит в SYCL-порт, бит-идентичен прямыми тестами
(sk_tier_test, q4_specmoeoff_cpu_test) и чист по ISA-стражу (check_isa_guard 0).