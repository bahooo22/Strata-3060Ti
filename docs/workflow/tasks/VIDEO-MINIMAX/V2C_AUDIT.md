# V2c — аудит и ускорение видео-пути (черновик, замеры дополняются)

Путь: `sd-cli --mode vid_gen` → `src/api/generation_video.cpp` → `DiffusionModelRunner` (MiniMax-H3 / LTX-2.x) →
ggml-cuda → VAE/audio-VAE декод → мукс (libwebm + FFmpeg для аудио).

## Что уже работает в нашем билде (факты кода/логов)

- `MiniMaxH3Runner` (`src/model/diffusion/minimax_h3.hpp`): attention с настраиваемым бюджетом чанков
  `--model-args minimax_h3_attn_chunk_budget=<GiB>` (по умолчанию 2 ГиБ; 0 отключает группировку) —
  меньше бюджета = меньше VRAM, больше пересчётов; больше бюджета = наоборот.
- `--attn-type OFF|flash|sage|int8|sol|spark` с адресацией по модулям (`diffusion=flash` и т.п.);
  старый `--diffusion-fa` помечен deprecated (alias).
- CUDA-графы в ggml-cuda присутствуют (`ggml_cuda_graph_*`), включаются при подходящей форме графа.
- Загрузка весов по сегментам с prefetch (upstream f02e5886: «limit GPU weight prefetch to the next segment»).
- conv2d/conv3d «direct» авто-включаются на CUDA0 (implicit GEMM).
- Текстовый энкодер 14.4 ГиБ держится на CPU (`--backend te=cpu`), в RAM; это узкое место загрузки
  (67 с с SSD) и главный потребитель RAM (14.4 ГиБ), из-за чего на 32 ГиБ возможен своп.
- Аудио в WebM кодируется только через FFmpeg (`media_io.cpp`: «WebM audio encoding requires FFmpeg»);
  профиль передаёт `SD_FFMPEG_PATH=C:/ffmpeg/bin/ffmpeg.exe`.

## Базовый замер (V1, для сравнения)

- MiniMax-H3 Q4_K_M, 640x384x25, 4 шага, seed 42, `--backend te=cpu --diffusion-fa`:
  DGL execution 136.27 с, пик VRAM 6148 МиБ, файл 147 333 B (VP9+Opus).

## Пробы V2c (идут)

| # | Рычаг | Ожидание | Статус/результат |
| --- | --- | --- | --- |
| 1 | `minimax_h3_attn_chunk_budget=3.0` (было 2.0) | пик VRAM 6148→~7.1 ГиБ, меньше чанков — шаг быстрее | идёт (`v2c-budget3.log`) |
| 2 | `--attn-type diffusion=flash` + budget 3.0 | flash-attn на видео-тензорах, выше утилизация GPU | идёт (`v2c-attnflash.log`) |
| 3 | `--vae-tiling`/temporal tiling для декода | ниже пик VRAM на VAE, возможен больший budget | план |
| 4 | Конверсия VAE fp16→bf16/q8 (если поддержано) | меньше VRAM под декодер | план |
| 5 | Больше шагов TE потоками CPU (`--threads`) | короче загрузка промпта | план |
| 6 | CUDA graph: `--log-level debug`, проверить «graph» в логе | меньше оверхед на шаг | план |
| 7 | LTX-2.5 (V2): те же рычаги (flash, tiling, hires) | качество выше при сопоставимом времени | после загрузки весов |

Порог: ≥5 % при сохранении качества (как в image-работах); иначе рычаг не включаем в дефолт.

## Замеры (факт)

| Проба | DGL execution | Δ к baseline |
| --- | --- | --- |
| baseline (budget 2.0, --diffusion-fa) | 136.27 с | — |
| budget 3.0 ГиБ | 145.60 с | +6.8 % (хуже) |
| budget 3.0 + --attn-type diffusion=flash | 145.68 с | +6.9 % (хуже) |

Вывод: на 8 ГиБ оба рычага отклонены (порог ≥5 % не пройден, оба замедляют: больше VRAM-давления,
меньше места под свопы). Дефолт остаётся: budget 2 ГиБ, attention авто (`--diffusion-fa`/`--attn-type auto`).
Полезное наблюдение: VAE-декод 25 кадров 640x384 — 19.68 с; сэмплинг — основное время (6 чанков, 1.68 it/s).
Следующие пробы (после LTX): VAE tiling, hires-апскейлер, CUDA graph в логе debug.

## Круг 2: после прогонов LTX-2.5 (2026-12-12)

- Flash attention уже включён автоматически: в логах «flash attention auto: CUDA0 -> on (CUDA MMA)» —
  отдельный --attn-type не даёт выигрыша (проба на MiniMax подтвердила вред +6.9 %).
- У LTX нет аналога minimax_h3_attn_chunk_budget: 22B Q8 в 8 ГиБ идёт чанками планировщика sd.cpp;
  VRAM пик 6214 МиБ на 640x352x49 — запас ~2 ГиБ, но резерва под больший батч недостаточно.
- VAE tiling не нужен: conv VAE LTX декодирует 49 кадров 640x352 в пределах пика.
- Реальное узкое место — RAM (32 ГиБ): Q8-модель 22.3 + TE Q8 15.3 = своп; лечится TE Q4 (7.5, сделано)
  и быстрыми дисками (C:/D: SSD). При 64 ГиБ RAM TE Q8 вернётся без потерь.
- Шаг сэмплинга LTX ~10-12 с (512x288): профиль «max quality» ~3.5 мин на 1-2 с клипа — приемлемо для
  opt-in; порог ускорений 5 % без патчей sd.cpp не найден, дефолты не менялись.
