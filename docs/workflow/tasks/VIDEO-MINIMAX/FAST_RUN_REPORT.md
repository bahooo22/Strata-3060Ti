# VIDEO-MINIMAX — FAST-прогон (отчёт, дополняется)

Дата: 2026-12-12. Окружение: Windows 11 22631, RTX 3060 Ti 8 ГиБ, 32 ГиБ RAM,
CUDA 13.3 (F:\CUDA\cuda-13.3), VS18 Professional (vcvars64), cmake 4.4.3 + ninja (pip).

## Сборка sd-cli (отдельный exe, пин Qwen-Image не тронут)

- Источник: upstream `leejet/stable-diffusion.cpp` @571e42f (clone --depth 1 --recurse-submodules);
  подмодули ggml @417a024, libwebm @5bf12267, libwebp @0c9546f7.
- Команда: `glm/scripts/sdcpp-video-build.bat` — `cmake -G Ninja -DCMAKE_BUILD_TYPE=Release -DSD_CUDA=ON
  -DCMAKE_CUDA_ARCHITECTURES=86 -DSD_BUILD_EXAMPLES=ON -DSD_BUILD_SHARED_LIBS=OFF -DGGML_NATIVE=ON
  -DSD_WEBM=ON -DSD_WEBP=ON`, target sd-cli, -j 6.
- Результат: BUILD-OK, `C:/Projects/Strata-3060Ti/sd.cpp/build/bin/sd-cli.exe` 115 570 688 B (13:19).
  Smoke: `--version` → «stable-diffusion.cpp version unknown, commit 571e42f»; в `-h` есть vid_gen/audio-vae.

## Загрузки (HF, curl -C -)

| Файл | Байт | Куда |
| --- | --- | --- |
| minimax_h3_fl2va_pruned-Q4_K_M.gguf | 11 420 663 904 | D:/Strata/video/minimax/ |
| vae/minimax_h3_video_vae_fp16.safetensors | 5 207 808 496 | D:/Strata/video/minimax/vae/ |
| vae/minimax_h3_audio_vae_fp32.safetensors | 605 254 808 | D:/Strata/video/minimax/vae/ |
| Sakura-MiniMax-H3-TextEncoder-Uncensored-Q4_K_M-14.05GiB.gguf | 15 084 123 104 | G:/Strata/video/minimax/ |

Все размеры совпали с планом; загрузка ~1.5 часа на ~12 МБ/с.

## Тесты

- `python -m serve.test_videos` — 15 тестов OK (разбор запроса, точная команда sd-cli, хранилище и
  прунинг, run через stand-in sd-cli, HTTP 200/400/404, Content-Type video/webm, /health).
- `terminal/tools/web_i18n.py` — rc=0 (14 ключей × 10 локалей, существующие байты не тронуты).
- `pytest terminal/serve/test_images.py terminal/serve/test_web_i18n.py` — 49 passed, 1 skipped.
- Полный `pytest terminal/serve` — 2693 passed, 139 skipped, 37 failed: все падения вне видео
  (deterministic_flag, inkling, ling32, lifeline/winjob, start_failure_hint, hy4 e2e) — список в
  glm/2026-12-12_session/video/py-serve-failed.txt; к этим правкам отношения не имеют (пример:
  test_deterministic_flag ждёт ` deterministic=1` от StrataEngine.sampling_keys — код не трогался).

## POC-прогон (факт)

- Прогон 1: TE на G: HDD — загрузка 34-200 МБ/с (своп: TE 14.4 ГБ + диффузия 10.9 ГБ + VAE 5.0 ГБ в 32 ГБ RAM),
  остановлен на 503/551; TE перенесён на C: SSD (G: освобождён на 15 ГБ).
- Прогон 2 (TE C: SSD, модель+VAE D: SSD): загрузка TE 67 с (460-680 МБ/с), диффузия 441 тензор;
  **генерация 101.54 с**, пик VRAM **6148 МиБ** (< 8 ГиБ). Сохранение webm упало:
  «WebM audio encoding requires FFmpeg» (`media_io.cpp`).
- Прогон 3 (SD_FFMPEG_PATH=C:/ffmpeg/bin/ffmpeg.exe): DGL execution **136.27 с** (+2.19 с муксинг),
  файл `poc-640x384-25.webm` 147 333 B: VP9 640x384 + Opus 48 кГц stereo, 39 кадров (25 запрошенных
  при 16 fps модели, ресемпл на 24 fps), первый кадр `poc-frame0.png` — осмысленный кадр (паровоз
  в закатном поле). Время от старта до файла ~3.5 мин.

## Итоги гейтов

- Сборка sd-cli: OK (отдельный exe; image-пин не тронут).
- Модели: загружены, размеры совпали; раскладка: модель+VAE — D: (SSD), TE — C: (SSD).
- Генерация: 640x384x25, 4 шага, te=cpu, webm со звуком — 2.3 мин, VRAM 6.1 ГиБ.
- Код: 15 тестов видео + HTTP; i18n 10 локалей; fork_setup --check → «video: ready».
- POC через `POST /v1/videos` (MockEngine + настоящий VideoGen) — см. serve-video-response.json.
- Регресс Qwen-Image (после сборки видео-exe): `strata-image` viggle4 4 шага, dynamic sigmas —
  **512×512 PASS** (1 049 421 B PNG) и **768×768 PASS** (2 360 497 B PNG); image-пин и exe не тронуты.

