# Полный аудит видео-пути sd.cpp (V2c, 2026-12-12)

Дерево: `C:/Projects/Strata-3060Ti/sd.cpp/src` @571e42f. Всё ниже — по коду этого коммита и замерам на
RTX 3060 Ti 8 ГиБ / 32 ГиБ RAM (Windows 11, CUDA 13.3). Числа — только из реальных прогонов (см. таблицу);
утверждения о коде — из чтения файлов, помечены «(код)».

## 1. Две дороги к видео

sd.cpp умеет запускать видео двумя путями:

- **native**: `sd-cli --mode vid_gen …` — параметры в `SDGenerationParams`, рендер в `generate_sd_video`
  (`src/api/generation_video.cpp`), сборка программы в `src/api/generation_program.cpp`.
- **DGL**: `sd-cli -M dgl --script X.dgl` — язык сценариев; исполнитель `src/dgl/*`, биндинги
  (`src/dgl/bindings/video.cpp`, `ops/ffmpeg.cpp`) вызывают те же модели через `ModelRuntime`.

Оба пути сходятся на раннере диффузии и ggml.

```mermaid
flowchart LR
  A["CLI: args"] --> B["SDCliParams / SDContextParams / SDGenerationParams<br/>(examples/common/common.cpp)<br/>--mode vid_gen, -W/-H, --video-frames, --fps, --steps, --cfg-scale, --seed, -i/--init-img, --end-img, --vae-tiling, --auto-fit, --batched-cfg"]
  B --> C{"mode?"}
  C -->|vid_gen| D["generate_sd_video<br/>src/api/generation_video.cpp"]
  C -->|dgl| E["DGL executor<br/>src/dgl /*<br/>load_dit / load_text_encoder / load_vae / encode_prompt / sample / cfg / vae_decode / video::save"]
  D --> F["GenerationProgram<br/>src/api/generation_program.cpp<br/>(fps: MiniMax-H3 = 24)"]
  F --> G["DiffusionModelRunner<br/>src/model/diffusion/model.hpp"]
  E --> G
  G --> H["MiniMaxH3Runner<br/>src/model/diffusion/minimax_h3.hpp<br/>(Attention: chunk budget)"]
  G --> I["LTXV runner<br/>src/model/diffusion/ltxv.hpp<br/>+ src/model/integrations/ltxav.cpp"]
  H --> J["ggml graph -> ggml-cuda<br/>flash attention, MMQ, conv_direct"]
  I --> J
  J --> K["VAE decode (video)<br/>conv-VAE обязателен для LTX-2.5"]
  J --> L["audio VAE decode<br/>src/model/vae/audio_geometry.hpp"]
  K --> M["media save<br/>libwebm / AVI / FFmpeg (SD_FFMPEG_PATH)"]
  L --> M
```

## 2. Классы и владение весами (код)

```mermaid
classDiagram
  class SDCliParams { +mode; +dgl; +resolve_and_validate() }
  class SDContextParams { +model_path; +vae_path; +audio_vae_path; +llm_path; +backend; +threads }
  class SDGenerationParams { +prompt; +width; +height; +video_frames; +fps; +steps; +cfg_scale; +seed; +init_image_path; +vae_tiling_params; +batched_cfg; +auto_fit }
  class GenerationProgram { +build(); +run() }
  class DiffusionModelRunner { +forward(latent, sigma) }
  class MiniMaxH3Runner { +Attention heads; head_chunk_budget_gib }
  class LTXV { +predictor(); +cfg(); +sample() }
  class ModelManager { +residency(); +prefetch(); +segments }
  class MmapWrapper { +mmap weights; +madvise(DONTNEED) }
  SDCliParams --> SDContextParams
  SDCliParams --> SDGenerationParams
  SDGenerationParams --> GenerationProgram
  GenerationProgram --> DiffusionModelRunner
  DiffusionModelRunner <|-- MiniMaxH3Runner
  DiffusionModelRunner <|-- LTXV
  DiffusionModelRunner --> ModelManager
  ModelManager --> MmapWrapper
```

- `ModelManager` (`src/model_manager.h`) и `segment_weight_pipeline.cpp` — сегментная загрузка весов:
  mmap файла (`core/util.cpp`), префетч следующего сегмента (`execution_engine.cpp:611,766`), выгрузка
  страниц (`madvise(DONTNEED)` — Linux; на Windows страницы отпускает ОС).
- Флаги памяти: `--disable-prefetch`, `--disable-segmented-compute`, `--eager-load`, `--auto-fit`,
  `-D/--enable-mmap` (имена — `examples/common/common.cpp:570–787`).
- DGL-загрузка текстового энкодера умеет `params_backend="cpu"` — так наш LTX/ MiniMax держат TE в RAM
  (в 8 ГиБ VRAM иначе не влезает).

## 3. Один шаг сэмплинга (sequence)

```mermaid
sequenceDiagram
  participant S as sample (DGL/программа)
  participant R as DiffusionModelRunner
  participant A as Attention (chunk budget)
  participant G as ggml graph
  participant CU as ggml-cuda
  S->>R: predict(latents, sigma, cond)
  R->>R: block loop (DiT blocks)
  R->>A: qkv, RoPE
  A->>A: чанки голов по бюджету (2 ГиБ по умолчанию)
  A->>G: flash-attention узел
  G->>CU: kernels (flash attn / MMQ / conv)
  CU-->>G: результаты
  G-->>R: выход блока
  R-->>S: предсказание шума
  S->>S: euler-шаг, переход к следующему sigma
```

## 4. Память и узкие места (факты замеров)

- Загрузка весов: LTX Q8 (22.3 ГБ) + TE Q4 (7.5 ГБ) при 32 ГиБ RAM — без свопа ~1.5 мин с SSD;
  Q8-TE (15.3 ГБ) вместе с Q8-моделью (22.3) = 37.6 ГиБ > 32 ГиБ — своп, загрузка падала до 34–200 МБ/с
  (прогон 1, остановлен); с SSD (Q4-TE на D:) — 460–680 МБ/с.
- MiniMax: VRAM пик 6148 МиБ; LTX 640x352x49 — 6214 МиБ; запас до 8191 МиБ есть, но < 2 ГиБ.
- VAE-декод: baseline 19.68 с; с `--vae-tiling` — 1.83 с (проба), общий итог в пределах шума
  (138.17 против 136.27 с): тайлинг ускоряет декод, но сэмплинг доминирует.
- CPU-поток TE управляется ggml (`--threads`), синтез промпта — секунды, не узкое место.

## 5. Рычаги: замерено и решено

| Рычаг | Команда | Результат | Решение |
| --- | --- | --- | --- |
| baseline MiniMax 640x384x25, 4 шага | — | 136.27 с, VRAM 6148 МиБ, декод 19.68 с | принят |
| chunk budget 3 ГиБ | `--model-args minimax_h3_attn_chunk_budget=3.0` | 145.60 с (+6.8 %) | отклонён |
| budget 3 + flash | `--attn-type diffusion=flash` | 145.68 с (+6.9 %) | отклонён |
| chunk budget 1 ГиБ | `=1.0` | 134.56 с (−1.3 %) | нейтрален, оставлен дефолт 2 |
| VAE tiling | `--vae-tiling` | декод 19.68 → 1.83 с; итог 138.17 с | включать безопасно; общий выигрыш <5 % |
| flash auto | (авто) | «flash attention auto: CUDA0 -> on» (код/лог) | уже включён |
| conv2d/3d direct | (авто) | «conv2d direct auto: CUDA0 -> on» | уже включён |
| префетч сегментов | (авто, f02e5886) | — | уже включён; `--disable-prefetch` не трогаем |

## 6. Кандидаты, не проверенные пробами (и почему)

- `--batched-cfg`: у MiniMax cfg_scale = 1.0 — негативная ветка не считается, ускорять нечего; в DGL
  `cfg()` вызывается из скрипта, CLI-флаг туда не доходит. Для будущих профилей с CFG > 1 — вернуться.
- `--eager-load`, `--auto-fit`, `--disable-segmented-compute`: управляют той же сегментной загрузкой,
  которая на 8 ГиБ уже работает; пробовать после смены RAM (при 64 ГиБ eager-load станет осмысленным).
- `cache.*` (TaylorSeer/SCM) — пропуск шагов: на 4 шагах MiniMax нет места, на LTX 20+ шагов может дать
  выигрыш с потерей качества; отдельная проба, когда появится 20-шаговый профиль.
- 4-шаговые дистилляты: для LTX есть distill-LoRA (lvladikov/LTX-2.5-Stage1-Distill-2step-LoRA),
  для MiniMax — pi-H3 адаптер (Lakonik/pi-H3); наш файл MiniMax уже 4-шаговый.
- hires-апскейлер LTX (`latent upsale x2`, --hires): поднимает качество, не скорость; отдельный трек.
- INT8/FP8 веса VAE: sd.cpp грузит safetensors как есть; конверсия VAE в fp8 даст VRAM, но потребует
  конвертера и проверки качества.
- Долгоживущий процесс: РЕАЛИЗОВАНО (подготовка) — собран sd-server (target из дерева), демон
  terminal/tools/video/sd_server_daemon.py (--start/--status), в videos.py режим runner "server"
  (POST /sdcpp/v1/vid_gen → poll jobs → result.b64_json; тест с мок-HTTP). На старте sd-server проходит
  probe семейства и слушает; компоненты грузятся по требованию и держатся (--weight-residency-ttl -1).
  Осторожно: sd-server требует cublas64_13.dll (F:/CUDA/cuda-13.3/bin) в PATH — иначе тихо умирает.

## 7. Внешние практики (что подтверждает аудит)

- Официальные оптимизации sd.cpp: memory-mapped weights, VAE tiling, селективный CPU-offload компонентов —
  всё три уже используются нашим профилем (mmap — по умолчанию, tiling — рычаг, te=cpu — offload).
- Исследование «Open-Source Acceleration of Stable-Diffusion.cpp» (2024) добавляет Winograd-конволюции:
  в нашем дереве conv2d/conv3d уже идут через direct/implicit GEMM на CUDA; Winograd — кандидат для VAE,
  требует изменений ggml и проверки на видео-конволюциях 3D (риск качества).

## 8. Итог

- Ни один рычаг не дал ≥5 % без потерь; дефолты видео-профилей не менялись (кроме рабочей пары
  «Q8-модель + Q4-TE», позволившей LTX работать на 32 ГиБ RAM).
- Узкое место генерации — сэмплинг (шаги/чанки), а загрузки — RAM/своп; лечится раскладкой весов
  (SSD, Q4-TE) и, при апгрейде RAM, возвратом TE Q8.
- Карта кода выше — основа для будущих узких патчей (SPR: новыми файлами/адаптерами).
