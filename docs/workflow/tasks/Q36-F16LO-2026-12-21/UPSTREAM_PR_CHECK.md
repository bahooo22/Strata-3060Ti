# UPSTREAM_PR_CHECK Q36-F16LO-2026-12-21

Проверка пригодности патча для апстрима (PR пока не открыт: push/PR — по решению хозяина, разрешение серии).

- Область: `engine/src/qwen35/q36_fa.cuh` (+61/-18: `Cfg` с template-bool `F16LO_`, `SmemLoT`
  lo-зеркало за `SmemT`, `lo = pv − float(hi)` из записанного half, второй аддитивный PV-mma
  в тот же acc, `Variant k4x32lo` (tile 7), `shared_bytes_of` с lo-плечом),
  `engine/src/qwen35/q36_engine.cu` (+7/-1: env `STRATA_Q36_F16LO` перекрывает выбор тайла,
  строгое сравнение «1»). Близнец `nemotron/gpu/fa.cuh` не тронут (W4).
- Нейтральность дефолта: `F16LO_ = false` по умолчанию; false-путь через `if constexpr` — без
  инструкций и без lo-аллокаций; env отсутствует → прежний тайл (getenv-ветка до любой
  аллокации). Доказано бит-в-бит: fast-32k gen_sha256 `435b2f52…` (6/6), full-окна gen-ids
  идентичны (160k `26a0fa94…`, 200k `5bdc04e8…`).
- Доказательства: fast-32k OFF×3 = ON×3 (pp 795.7 vs 788.9, −0.85% — occupancy сохранён:
  shared 36864→39424 B, 2 блока/SM, spills чистые); full 160k (556.4 vs 529.1, −4.9%) и 200k
  (505.8 vs 479.0, −5.3%) same-day worktree-сборки обеих рук; fa-check worst max_abs
  4.276e-3 (ON) vs 4.608e-3 (OFF), worst cos 1.000000 обе руки; delta-логиты gen идентичны,
  top-1/top-5 4/4; cuda NINJA_RC=0 (обе руки); cmake-cpu CONFIGURE_RC=0; hip-configure —
  «not run» (HIP root отсутствует, прецедент W1/W2/W4); REG 127=127, stack/local 0.
- Совместимость с апстрим-сборкой: q36 FA-путь — специфика форка (движок strata-q36.exe, модель
  KAT-Coder-V2.5-Dev-35B-A3B-MTP-ABLITERATED, expert-offload 17.9 ГиБ / 8 ГиБ VRAM); правки
  самодостаточны (template-bool + env), новых зависимостей и внешних интерфейсов не добавляют;
  `if constexpr`-структура позволяет апстриму взять патч как opt-in.
- Риски для апстрима: цена на длинном prefill (−0.85% @32k … −5.3% @200k, монотонный тренд без
  occupancy-штрафа) — принята как opt-in-рычаг (env OFF по умолчанию); needle-промпты на 200k
  не пересобраны — принятый остаток (нет KAT-промптов, открытый вопрос хозяину); 8 warning
  #177-D «Sl declared but never referenced» в false-инстанциациях — не ошибки; дефолт
  байт-идентичен — риск для апстрим-сборки нулевой.

status: pass (проверка пройдена; PR — по решению хозяина)