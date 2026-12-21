# INTEGRATION_REPORT SYCL-TIERS-2026-12-22

- fast_32k_dynamics: 3/3 прогонов (OFF, KAT-Coder-V2.5 IQ4_XS, 32000 ids,
  GEN 64 deterministic=1, strata-q36.exe из сборки ветки, exe_sha256 f911dbf0…) —
  gen_sha256 `435b2f52…` идентичен якорю W12/W6; pp 801.7–801.9 tok/s,
  tg 22.2–22.8 tok/s — в пределах межпрогонной дисперсии W6 (перф-гейт волны
  нулевой, подтверждён); finish=length 3/3; tiles=[0] 3/3. ON-плечо отсутствует:
  W7 не добавляет env-гейтов и не меняет поведение q36; fast-32k оформлен как
  регрессия на общих исходниках квантования (src/quant/sk_*).
- full_160k_dynamics: full not run: default path unchanged — paid-исключение плана
  (:178, прецеденты W1 LCM / W2 S4-CONTOURS): fast 32k ≥3 + пустое ON-плечо +
  байт-идентичный дефолт по construction (дифф confined к CMake-конфигурации
  SYCL-порта, отдельный проект; src/quant/* не менялись). decision: progress
  (см. FULL_RUN_REPORT и metrics).
- full_200k_dynamics: full not run: default path unchanged — тот же аргумент;
  200k-окно замерялось на main в W3/W4/W12, W7-дифф на него не влияет.
  decision: progress (см. FULL_RUN_REPORT и metrics).
- verdict: INTEGRATION_APPROVED

Основание вердикта: гейты волны зелёные — SYCL configure q4lite_core RC=0
(q4lite_gpu RC=2 честно «not run»: oneAPI на хосте отсутствует); cuda-compile
ядра порта собрал все пять тир-файлов (sk_dispatch, isa, sk_codecs_avx512,
sk_codecs_avx2, sk_codecs_base — port-build.log объекты [8]-[21]); standalone
q4lite build RC=0 + ctest 8/8 Passed (включая q4_specmoeoff_cpu_test —
тир-паритет SpecMoEOff++ бит-в-бит против scalar); sk_tier_test PASS (диспетчер
выбирает avx2 на хосте без AVX-512); check_isa_guard 0 not allowed; дефолтный
путь main-движка не затронут и байт-идентичен эмпирически (3/3 identity к якорю);
регрессий нет. LNK1120 (26 unresolved) при линковке exe порта — предсуществующая
неполнота CUDA-ветки порта на base (blob q4_glue.cu идентичен HEAD), к диффу
W7 отношения не имеет и интеграция в main не блокирует (порт — отдельный проект).