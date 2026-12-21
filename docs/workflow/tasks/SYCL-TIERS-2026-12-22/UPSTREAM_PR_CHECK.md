# UPSTREAM_PR_CHECK SYCL-TIERS-2026-12-22

Проверка пригодности патча для апстрима (PR пока не открыт: push/PR — по решению
хозяина, разрешение серии).

- Область: `engine/src/q4lite/sycl/port/CMakeLists.txt` (+37/-4): блок выбора
  источников `_q4_sk_srcs` (:50-64) — на x86_64 sk_dispatch.cpp +
  sk_codecs_base.cpp + x86/sk_codecs_avx2.cpp + x86/sk_codecs_avx512.cpp +
  isa.cpp (зеркало src/q4lite/CMakeLists.txt:67-76), иначе единый sk_codecs.cpp;
  замена sk_codecs.cpp на `${_q4_sk_srcs}` в списке q4lite_core (:68); PRIVATE
  STRATA_SK_X86_TIERS=1 и per-file флаги (:79-97) — MSVC: /arch:AVX2,
  /arch:AVX512 (+/clang:-mavx512vnni, /clang:-ffp-contract=off при
  Clang|IntelLLVM); не-MSVC: base -mno-avx -mno-avx2 -mno-fma -mno-f16c
  -ffp-contract=off, avx2 -mavx2 -mfma -mf16c -ffp-contract=off, avx512 полный
  F/BW/VL/DQ/VNNI + avx2; снятие глобальных -mavx2 -mfma -mf16c из опций
  q4lite_core в ветке SYCL не-WIN32 (:98-108) и старый блок
  set_source_files_properties (:72-74). Файлы src/quant/* не менялись. LLM-ядро
  и раскладки не изменены; HIP не затронут (в CMakeLists порта нет HIP-ветки).
- Нейтральность: дифф confined к CMake-конфигурации SYCL-порта (отдельный проект
  strata_q4lite); дефолтный путь основного движка не тронут — ни исходников, ни
  флагов его сборки; бит-идентичность дефолта эмпирически (fast-32k `435b2f52…`
  идентичен якорю W12/W6, 3/3); порт получает тот же run-time ISA-диспетч, что
  основной движок и standalone src/q4lite (API strata::quant::sk::* не меняется).
- Доказательства: SYCL configure q4lite_core RC=0 (q4lite_gpu RC=2 — честно
  «not run», oneAPI на хосте отсутствует); cuda-compile ядра порта собрал все
  пять тир-файлов (port-build.log, объекты [8]-[21]); standalone q4lite
  Q4LITE_BUILD_RC=0 + ctest 8/8 Passed (включая q4_specmoeoff_cpu_test —
  тир-паритет бит-в-бит против scalar); sk_tier_test PASS (диспетчер выбирает
  avx2 на хосте без AVX-512); check_isa_guard.py 0 not allowed;
  validate_fast_metrics и validate_review прошли машинно (гейты G4/G5).
- Совместимость с апстрим-сборкой: SYCL-порт (engine/src/q4lite/sycl/port) —
  форковый компонент; волна не предложение апстриму, применима только в форке.
- Риски для апстрима: нулевые (волна live не в апстрим-дереве); для форка — нет
  новых зависимостей и внешних интерфейсов; LNK1120 (26 unresolved) при линковке
  exe порта — предсуществующая неполнота CUDA-ветки порта на base (blob
  q4_glue.cu идентичен HEAD), к данному диффу отношения не имеет; перф-штраф
  ling32_vision.cpp (базовая ISA в не-SYCL x86-сборке порта) принят — код вне
  S_K-путей, как в standalone src/q4lite.
- Связь с планом: W7 — infrastructure-предпосылка (run-time ISA-тиры в SYCL-порту
  вместо единого TU с глобальным -mavx2, контракт cmake/backends/quant.cmake);
  перф-гейт волны нулевой и эмпирически подтверждён.

status: pass (проверка пройдена; PR — по решению хозяина, волна fork-only)