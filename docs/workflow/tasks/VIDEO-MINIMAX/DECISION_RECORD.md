# VIDEO-MINIMAX — запись решения

Дата: 2026-12-12. Статус: **принято** (V1 POC зелёный).

## Решение

1. Видео в форке — через **stable-diffusion.cpp master @571e42f**, собранный **отдельным exe**
   `C:/Projects/Strata-3060Ti/sd.cpp/build/bin/sd-cli.exe` (SD_CUDA, sm_86, SD_WEBM/WEBP, SD_BUILD_EXAMPLES).
   Пин Qwen-Image (`terminal/tools/image/qimage.py`, SD_CPP_COMMIT 2988060a) не тронут; image-путь
   работает на прежнем exe (`engine-image/strata-image.exe`), регресс 512/768 — см. FAST_RUN_REPORT.
2. Модель V1: **MiniMax-H3-Uncensored-Q4_K_M** (MobiusDevelopment + Sakura TE): uncensored, 4 шага,
   видео+стерео-аудио одной моделью; карточка даёт готовую sd-cli команду (640x384x25, 4 steps, cfg 1.0,
   `--backend te=cpu`, `--diffusion-fa`). Подтверждено прогоном: генерация 136 с, VRAM 6.1 ГиБ.
3. Раскладка весов: модель + VAE — **D:/Strata/video/minimax** (SSD), TE — **C:/Strata/video/minimax**
   (SSD). Причина: с G: HDD чтение TE падало до 34-200 МБ/с (своп при 32 ГиБ RAM), со SSD — 460-680 МБ/с;
   время загрузки модели сократилось с десятков минут до ~2,5 мин. D: не чистится.
4. webm со звуком требует FFmpeg (media_io.cpp): профиль передаёт `SD_FFMPEG_PATH=C:/ffmpeg/bin/ffmpeg.exe`
   (локальный ffmpeg, не скачивался). Выход: VP9 640x384 + Opus 48 кГц stereo.
5. Интеграция (SPR): новый `terminal/serve/videos.py` + тонкие подключения в `server.py`
   (`POST /v1/videos`, `GET /v1/videos/files/`, `svc.videos`, `health.video_generation`), профиль
   `videos` из `fork_setup --video auto|on|off`, UI-вкладка Video (10 локалей).

## Измерено (POC, RTX 3060 Ti 8 ГиБ, 32 ГиБ RAM)

- Загрузка: TE 67 с; диффузия+VAE ~1 мин; генерация 136.27 с; муксинг 2.19 с; файл 147-691 КБ.
- Пик VRAM: 6148 МиБ (GPU-политика «keep» в тестовом serve; чат-движок не поднят).
- HTTP-путь: `POST /v1/videos` → 200, `GET /v1/videos/files/<32hex>.webm` → 200 `video/webm`, VP9+Opus.
- Ограничения честно: длительность клипа ~1.6 с (25 кадров модели при 16 fps → 39 кадров при 24 fps);
  первый запуск читает ~30 ГиБ весов с диска; TE в RAM 14.4 ГиБ — при 32 ГиБ RAM параллельный чат
  потребует unload (gpu_policy auto выгрузит текстовый движок при необходимости).

## Что дальше (вне V1)

- V2 (LTX-2.5/2.3 uncensored) — тем же sd.cpp-путём, веса на C:/G:, замер против V1.
- V2c (аудит/ускорение видео-пути sd.cpp), V2b (Wan2.2 LightX2V резерв), V3 (TTS + /v1/audio/speech).
- UI-приёмка вживую (страница с вкладкой Video при поднятом сервере).

## Обновление: V2 (LTX-2.5-uncensored) проверен — 2026-12-12

- Рабочий набор на 8 ГиБ / 32 ГиБ RAM: модель LTX-2.5 Q8_0 (C:), TE gemma4 Q4_K_M (D:), conv video VAE
  (unsloth) + audio VAE; DGL-скрипт ltx-2-5-dev-txt2video.dgl без патчей sd.cpp.
- Замеры: 512x288x25/8 шагов — 185-190 с; 640x352x49/8 шагов — 206 с, VRAM пик 6214 МиБ, 49 кадров,
  PCM 48 кГц stereo. Кадры кинематографичного качества (кабриолет на прибрежном шоссе).
- Решение: MiniMax-H3 остаётся дефолтным видео-профилем (быстрее на кадр, webm/Opus); LTX-2.5 —
  opt-in запуск DGL-командой (V2_LTX_REPORT.md), в UI не выносится. V2b (Wan2.2 LightX2V) не требуется.

## Обновление: Q8-TE и i2av — 2026-12-12

- image-to-video со звуком: MiniMax (native --init-img, 209.5 с, VP9+Opus, первый кадр из картинки) и
  LTX (DGL img2video, strength 0.75, MJPEG+PCM); API image_b64/end_image_b64/strength, UI First/Last/Strength.
- Q8-TE (gemma4 14 ГБ) на 32 ГиБ RAM работает: 214 с против 185–190 с у Q4-TE; дефолт — Q4-TE,
  Q8-TE — opt-in качества; при 64 ГиБ RAM штраф исчезнет. Главный будущий рычаг — долгоживущий sd.cpp-процесс.

## Обновление: замер sd-server — 2026-12-12

- Повторные видео-запросы через демон: 25.3 с и 24.3 с против 138.8/136.6 с у sd-cli — **−82 %**;
  первый запрос паритет (132.6 с). Включение: runner "server" + `sd_server_daemon.py --start`.
- Плата: демон держит ~27 ГиБ RAM (модель+TE) — чат-движку нужно освобождать (остановка демона или
  отдельный режим в будущем).
- Шаги/CFG в запросе передаются в `sample_params` (плоские поля игнорируются).
