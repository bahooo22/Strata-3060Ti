# UPSTREAM_PR_CHECK F16LO-2026-12-21

Проверка пригодности патча для апстрима (PR пока не открыт: push/PR — по решению хозяина, разрешение серии).

- Область: `engine/src/nemotron/gpu/fa.cuh` (+60/-18: `Cfg` с template-bool `F16LO_`, `SmemLoT`
  lo-зеркало за `SmemT`, `lo = pv − float(hi)` из записанного half, второй аддитивный PV-mma
  в тот же acc, `Variant k4x32lo`/`kVariantCount=12`, `shared_bytes_of` с lo-плечом),
  `engine/src/nemotron/gpu/prefill_layers.cu` (+5/-0: env `STRATA_NEMO_F16LO` перекрывает
  `STRATA_NEMOTRON_FA_TILE`, строгое сравнение «1»). Близнец `qwen35/q36_fa.cuh` не тронут (W12).
- Нейтральность дефолта: `F16LO_ = false` по умолчанию; false-путь через `if constexpr` — без
  инструкций и без lo-аллокаций; env отсутствует → прежний k4x32 (getenv-ветка до любой аллокации).
  Доказано бит-в-бит: fast-32k gen_sha256 `da2814…` (6/6), full-окна gen-ids идентичны
  (160k `c6d8c266…`, 200k `5f4c60d7…`), needle 6/6.
- Доказательства: fast-32k OFF×3 = ON×3 (pp 1261.1 vs 1209.9, −4.1% — цена occupancy 3→2);
  full 160k (973.4 vs 849.7, −12.7%) и 200k (915.3 vs 775.9, −15.2%) same-day worktree-сборки
  обеих рук; cmake-cpu CONFIGURE_RC=0; hip-configure — «not run» (HIP root отсутствует, прецедент
  W1/W2); standalone q4lite BUILD_RC=0 + позитивный прогон qwen4-abiray (3/3 ответа верны);
  cuda-сборка BUILD_RC=0 (обе руки); REG=80/80, stack/local 0, shared 37376 B ≤ 101376.
- Совместимость с апстрим-сборкой: nemotron FA-путь — специфика форка (движок nemotron_h_moe в
  strata.exe); правки самодостаточны (template-bool + env), новых зависимостей и внешних
  интерфейсов не добавляют; `if constexpr`-структура позволяет апстриму взять патч как opt-in.
- Риски для апстрима: occupancy-цена на длинном prefill (−4.1% @32k … −15.2% @200k) — принята
  как opt-in-рычаг (env OFF по умолчанию); lo-субнормалы <1e-4 — принятый остаток q4lite/decode/
  spills задокументирован в REVIEW_REPORT C8; дефолт байт-идентичен — риск для апстрим-сборки нулевой.

status: pass (проверка пройдена; PR — по решению хозяина)