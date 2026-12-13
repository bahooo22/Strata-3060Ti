# Руководство по настройке форка Strata-3060Ti

Этот форк — рабочая копия [Strata](https://github.com/Niko1221/Strata) для машины с 8 ГиБ VRAM
(RTX 3060 Ti): свои движки qwen4/q36, свой image-раннер Qwen-Image-2.1 и профили моделей. Ставится и
запускается на Windows 10/11 x64; ниже — всё, что нужно человеку, который только что склонировал
репозиторий. English version: [FORK-GUIDE.en.md](FORK-GUIDE.en.md).

## 1. Что такое этот форк

Форк добавляет к upstream:

- `terminal/fork_setup.py` — «передняя дверь»: проверяет файлы моделей, пишет конфиг serve и запускает
  локальные движки (Abiray Qwen4 q4_lite и KAT/Qwen3.6 q36).
- `engine-image/strata-image.exe` — собственный image-раннер Qwen-Image-2.1 на CUDA (без ggml и
  stable-diffusion.cpp): DiT Q8_0/BF16 со стримингом блоков через слоты, TE Qwen3VL 8-bit по слоям,
  VAE Wan-layout, FlowMatch dynamic sigmas, CFG, аниматор кадров.
- Профили image (`quality`, `viggle4`/`viggle4_q8`, `chatr_bf16`, opt-in `viggle4_q5`) и серверный
  мост `terminal/serve/images.py`.
- Видео-раннер: отдельный `sd-cli.exe` из upstream stable-diffusion.cpp (дерево `sd.cpp/`, в git не входит;
  сборка — `glm/scripts/sdcpp-video-build.bat`). MiniMax-H3 — видео+стерео-звук за 4 шага; LTX-2.5 —
  opt-in максимум качества. Мост `terminal/serve/videos.py`, `POST /v1/videos`, вкладка Video.
- Озвучка: Kokoro-82M на CPU (`terminal/serve/tts.py`) — `POST /v1/audio/speech` (wav/mp3) и склейка
  речи с клипом `POST /v1/videos/mux` через FFmpeg.
- Ускорения q36/q4_lite и служебные скрипты (KV-типы, prefill, SSD-тиры) — см. `LOCAL.ru.md`.

## 2. Требования

- Windows 10/11 x64.
- NVIDIA: драйвер с CUDA 13.x; сборка под sm_86. Для сборки — MSVC 2022 и CUDA Toolkit 13.3
  (пути в bat-файлах форка: `F:/CUDA/cuda-13.3`, `F:/Program Files/Microsoft Visual Studio/18/...`).
- Python 3.12 — рекомендуемая и проверенная версия (3.12.9 с python.org). Python 3.15 не подходит для
  озвучки: у torch/kokoro нет колёс. `START-HERE.bat` сам поставит 3.12 в профиль пользователя, если его нет.
- Память: 32 ГиБ RAM и 8 ГиБ VRAM — профили рассчитаны на эту конфигурацию (стриминг DiT/TE).
  Диск: ~17 ГБ на image-модели Q8+, ~50 ГБ на чат-модели, ~24 ГБ на MiniMax-H3 и ~38 ГБ на LTX-2.5.
- FFmpeg (`C:/ffmpeg/bin/ffmpeg.exe`): нужен для звука в webm, mp3-озвучки и склейки клипа.
- AMD/HIP: upstream поддерживает, этот форк на AMD не проверялся.

## 3. Быстрый старт

1. Склонируйте форк и откройте корень репозитория.
2. Запустите `START-HERE.bat`. Первый запуск создаёт `terminal/.venv`, ставит `requirements.txt`,
   находит локальные движки/модели, пишет конфиг serve во временный каталог и стартует сервер.
3. Проверка без запуска: `START-HERE.bat --check` (модель и image-профиль), `--list` — что установлено.
4. Выбор чат-модели: `--model abiray` (Qwen4 q4_lite, по умолчанию) или `--model kat` (KAT q36).
   Окно: `--context 204800` (авто по машине), порт `--port 8080`, SSD-тир экспертов `--ssd`.
5. Image-генерация: `--images auto|on|off` (auto включает, когда exe и файлы на месте) и профиль
   `--images-profile quality|viggle4|viggle4_q8|chatr_bf16`.
6. Видео и озвучка: `--video auto|on|off` и `--tts auto|on|off` (auto — когда sd-cli/веса и пакеты
   kokoro на месте); вкладка Video в веб-морде.
7. Откройте `http://127.0.0.1:8080` (веб-морда) — API OpenAI-совместимый: `http://127.0.0.1:8080/v1`.

## 4. Где лежат модели

Пути жёстко прописаны в `terminal/fork_setup.py` (константы `MODELS`, `QWEN4_TOKENIZER`,
`Q36_TOKENIZER`) и в `terminal/tools/image/sakura.py` (`MODELS_DIR = D:/Strata/models/webmp3`);
исполняемые файлы движков — через `STRATA_FORK_STRATA_EXE`, `STRATA_FORK_Q36_EXE`,
`engine-image/strata-image.exe`.

```
D:/Strata/
  models/
    Abiray/Qwen4-35B-A3B-Uncensored-i1-IQ4_XS.gguf        # qwen4exp, q4_lite (31 ГБ)
    katcoder/KAT-Coder-V2.5-Dev-35B-A3B-MTP-ABLITERATED.i1-IQ4_XS.gguf   # qwen35moe/q36 (~18 ГБ)
    webmp3/
      Sakura-Image-2.1-Turbo-Q8_0-7.07GiB.gguf            # DiT Q8_0
      Sakura-TextEncoder-Qwen3VL-8B-Uncensored-8bit-8.11GiB.gguf  # TE 8-bit
      viggle4/qwen_image_2.1_turbo_Q8_0.gguf              # Viggle 4-step DMD Q8_0
      chatr/qwen-image-2.1-step90000-BF16.gguf            # ChatR base BF16
      unsloth_vae/qwen_image_2.1_vae_bf16.safetensors     # VAE Wan-layout (Unsloth)
  packs/qwen4-abiray-iq4/tokenizer, packs/qwen36-iq4xs/tokenizer

C:/Strata/video/minimax/  Sakura-MiniMax-H3-TextEncoder-Uncensored-Q4_K_M-14.05GiB.gguf   # TE (15.1 ГБ)
D:/Strata/video/minimax/  minimax_h3_fl2va_pruned-Q4_K_M.gguf (11.4 ГБ) + vae/*.safetensors
C:/Strata/video/ltx/      ltx25_uncensored_v1.1-Q8_0.gguf (22.3 ГБ) + conv/audio VAE
D:/Strata/video/ltx/      gemma4_12b_ltx25_uncensored-Q4_K_M.gguf (7.5 ГБ)   # TE для LTX
```

Пути видео задаются в `fork_setup.py` (`VIDEO_EXE`, `VIDEO_DIR`, `VIDEO_TE_DIR`) и переопределяются
env `STRATA_VIDEO_EXE`, `STRATA_VIDEO_DIR`, `STRATA_VIDEO_TE_DIR`.

Чтобы перенести модели — поправьте `MODELS_DIR`/пути в этих двух файлах; имя и размер файлов должны
совпадать с записями `FILES` в `sakura.py` (там же SHA-256), иначе `--check`/`images_ready` скажут, чего
не хватает.

## 5. Поддерживаемые типы и кванты

- Чат: GGUF архитектур `qwen4exp` (движок q4_lite) и `qwen35moe`/q36 (движок q36). Кванты — любые,
  которые принимает движок (в работе: IQ4_XS; файлы KAT/Huihui/Abiray). Токенизаторы — в `packs/`.
- Image DiT: GGUF Qwen-Image-2.1 — Q4_K_M, Q5_K_M, Q8_0, BF16. Поддержка широкая, но на этом стенде
  **поставляются и рекомендуются только Q8_0/BF16**: низшие кванты заметно теряют качество
  (Q5/Q8 против Q4-пробы — PSNR 20.2/19.0 дБ, SSIM 0.85/0.83 при визуально той же композиции;
  ниже — хуже). Профиль `viggle4_q5` оставлен opt-in для тех, у кого файлы есть.
- Text encoder: Qwen3VL GGUF, 4-bit и 8-bit. Рекомендуется 8-bit (8.11 ГБ, стримится по слоям,
  0.635 ГБ VRAM) — он же uncensored.
- VAE: safetensors **Wan-layout** (`qwen_image_2.1_vae_bf16`, копия Unsloth). Файл Comfy-Org с
  diffusers-именами не подходит.
- Видео: MiniMax-H3 — GGUF Q4_K_M (4 шага, uncensored-карточка MobiusDevelopment) + audio VAE; LTX-2.5 —
  GGUF Q8_0 (Q4_K_M как экономный вариант), TE gemma4 Q4/Q8, видео-VAE **только conv** (diffusion-декодер
  sd.cpp не принимает; conv берётся из `unsloth/LTX-2.5-GGUF`).

## 6. Модели, на которых мы работаем

| Файл | Размер | SHA-256 (первые 8) | Где взять | Uncensored |
| --- | --- | --- | --- | --- |
| `Sakura-Image-2.1-Turbo-Q8_0-7.07GiB.gguf` | 7 591 580 704 | `58983d62` | [webmp3/Sakura-Qwen-Image-2.1-Turbo-GGUF](https://huggingface.co/webmp3/Sakura-Qwen-Image-2.1-Turbo-GGUF) и [Uncensored-репо](https://huggingface.co/webmp3/Sakura-Qwen-Image-2.1-Turbo-Uncensored-GGUF) — один и тот же файл | DiT нейтрален; uncensored даёт TE |
| `Sakura-TextEncoder-…-Uncensored-8bit-8.11GiB.gguf` | 8 709 519 552 | `1522b6e7` | [webmp3/Sakura-Qwen-Image-2.1-Turbo-Uncensored-GGUF](https://huggingface.co/webmp3/Sakura-Qwen-Image-2.1-Turbo-Uncensored-GGUF) | **да** |
| `viggle4/qwen_image_2.1_turbo_Q8_0.gguf` | 7 591 582 496 | `1261d1bf` | [Abiray/Qwen-Image-2.1-viggle-4-steps-turbo-GGUF](https://huggingface.co/Abiray/Qwen-Image-2.1-viggle-4-steps-turbo-GGUF) | не заявлен |
| `chatr/qwen-image-2.1-step90000-BF16.gguf` | 14 230 297 376 | `027501fd` | [botp/Qwen-Image-2.1-Uncensored-Omni-Quantized](https://huggingface.co/botp/Qwen-Image-2.1-Uncensored-Omni-Quantized) | **да** (uncensored-файнтюн) |
| `unsloth_vae/qwen_image_2.1_vae_bf16.safetensors` | 675 508 656 | `71879ffd` | Unsloth, Qwen-Image-2.1 (VAE) | к цензуре не относится |
| `Abiray/Qwen4-35B-A3B-Uncensored-i1-IQ4_XS.gguf` | ~31 ГБ | — | HF Abiray (Qwen4-35B-A3B Uncensored, i1) | да (в имени) |
| `KAT-Coder-V2.5-Dev-35B-A3B-MTP-ABLITERATED.i1-IQ4_XS.gguf` | ~18 ГБ | — | HF провайдера KAT-Coder (i1) | нет пометки |
| `minimax_h3_fl2va_pruned-Q4_K_M.gguf` | 11 420 663 904 | — | [MobiusDevelopment/MiniMax-H3-Uncensored-Q4_K_M](https://huggingface.co/MobiusDevelopment/MiniMax-H3-Uncensored-Q4_K_M) | **да** |
| `Sakura-MiniMax-H3-TextEncoder-…-14.05GiB.gguf` | 15 084 123 104 | — | там же (text encoder) | **да** |
| `minimax_h3_video_vae_fp16` / `minimax_h3_audio_vae_fp32` | 5 207 808 496 / 605 254 808 | — | там же (vae/) | к цензуре не относится |
| `ltx25_uncensored_v1.1-Q8_0.gguf` | 22 334 842 304 | — | [ChrisColeTech/LTX-2.5-uncensored-v1.1-FP8](https://huggingface.co/ChrisColeTech/LTX-2.5-uncensored-v1.1-FP8) (split/) | **да** |
| `gemma4_12b_ltx25_uncensored-Q4_K_M.gguf` | 7 509 634 752 | — | там же (split/text_encoders/gguf/) | **да** |
| `ltx-2.5-video-vae-conv-bf16.safetensors` | 1 452 269 922 | — | [unsloth/LTX-2.5-GGUF](https://huggingface.co/unsloth/LTX-2.5-GGUF) (vae/) + audio VAE | к цензуре не относится |

Лицензии смотрите в карточках репозиториев (Qwen Research License у Qwen-Image-2.1-производных; у
каждого файла — свой LICENSE/NOTICE). SHA-256 целиком — в `terminal/tools/image/sakura.py` (`FILES`).

## 7. Image: профили, цифры, API

Профили (по умолчанию — Q8+/BF16):

| Профиль | DiT | TE | Шаги | 512² | 768×1152 | VRAM (driver) |
| --- | --- | --- | --- | --- | --- | --- |
| `quality` | Sakura Q8 (streamed) | 8-bit | 8 | 8.65 с (hit) / ~11 с (miss) | 23.1 с | 2.3–4.8 ГБ |
| `viggle4` = `viggle4_q8` | Viggle Q8 (streamed, 4 шага DMD) | 8-bit | 4, dynamic | 8.65 с (hit) / ~11 с (miss) | 12.3–12.4 с | 2.3–2.8 ГБ |
| `chatr_bf16` | ChatR BF16 (streamed) | 8-bit | 35, dynamic, CFG 5 | ~4 мин (237 с) | — | 3.2–3.9 ГБ |
| `viggle4_q5` (opt-in) | Viggle Q5_K_M (resident) | 4-bit | 4 | ~6.7 с | 12.5 с | 6.2–6.9 ГБ |

API: `POST /v1/images/generations` с телом `{"prompt": "...", "size": "768x1152"}` (одна картинка на
запрос, `size` до 2048). Текстовый движок на 8 ГиБ выгружается на время генерации (`gpu_policy: auto`)
и возвращается на следующем чат-запросе.

Анимации: `python terminal/tools/image/animate.py --prompt "..." --frames 8 --fps 4 --motion vary
--profile viggle4 --cond-cache D:/Strata/cache/cond -o out.apng` (`--gif` — вместо APNG собрать GIF).
`--cond-cache` кэширует текстовые эмбеддинги промпта: повторные кадры не кодируют TE (−20 % на серии).

В веб-морде на вкладке Images есть блок **Animate** (Frames, FPS, Motion, APNG/GIF): это тот же
`animate.py` через `POST /v1/images/animations`, одна GPU-задача за раз.

## 8. Видео: MiniMax-H3 и LTX-2.5

Движок — upstream stable-diffusion.cpp @571e42f, собранный **отдельным** `sd-cli.exe` (дерево `sd.cpp/`,
в git не входит): пин Qwen-Image (`terminal/tools/image/qimage.py`) и `engine-image/strata-image.exe`
не затрагиваются. Сборка (CUDA 13.3, sm_86, webm/webp):

```
cmake -G Ninja -S sd.cpp/src -B sd.cpp/build -DCMAKE_BUILD_TYPE=Release -DSD_CUDA=ON \
  -DCMAKE_CUDA_ARCHITECTURES=86 -DSD_BUILD_EXAMPLES=ON -DSD_BUILD_SHARED_LIBS=OFF \
  -DGGML_NATIVE=ON -DSD_WEBM=ON -DSD_WEBP=ON
cmake --build sd.cpp/build --target sd-cli -j 6
```

Профиль `video_minimax` (fork_setup `--video auto|on|off`): MiniMax-H3 `640x384`, 25 кадров, 24 fps,
4 шага, CFG 1.0, `--backend te=cpu` (TE 15 ГиБ на CPU — в 8 ГиБ не влезает), `--diffusion-fa`,
`SD_FFMPEG_PATH=C:/ffmpeg/bin/ffmpeg.exe` (webm-аудио кодирует только FFmpeg).

| Что | Замер (RTX 3060 Ti, 8 ГиБ) |
| --- | --- |
| загрузка весов (SSD) | ~2 мин (TE 67 с + диффузия/VAE) |
| генерация 640x384x25, 4 шага | 136 с |
| пик VRAM | 6148 МиБ |
| файл | VP9 + Opus 48 кГц stereo, ~150 КБ–0.7 МБ |

API: `POST /v1/videos` `{"prompt": "...", "size": "640x384", "frames": 25, "fps": 24, "seed": 7}`
→ `{"data": [{"url": ".../v1/videos/files/<32hex>.webm", ...}]}`; `GET /health` отдаёт
`video_generation: true`. В веб-морде — вкладка **Video** (Size/Frames/FPS/Seed, справка «что быстрее»).

LTX-2.5 (opt-in, максимум качества): модель Q8 (C:) + TE Q4 (D:) + **conv** VAE + audio VAE; DGL-скрипт
`sd.cpp/src/dgl-templates/ltx2/ltx-2-5-dev-txt2video.dgl` с путями через `--dgl-arg` (пример полной
команды — `docs/workflow/tasks/VIDEO-MINIMAX/V2_LTX_REPORT.md`). Замеры: 512x288x25/8 шагов — 185–190 с;
640x352x49/8 шагов — 206 с, пик VRAM 6214 МиБ, 49 кадров, PCM 48 кГц. В UI не выведен: запуск DGL-командой.

Ограничения: на 32 ГиБ RAM модель Q8 (22.3 ГБ) и TE Q8 (15.3 ГБ) вместе не живут — своп; рабочая пара —
Q8-модель + TE Q4 (7.5 ГБ). Первый прогон читает веса с диска и потому медленный.

Долгоживущий режим: собран `sd-server.exe` (то же дерево), демон поднимается скриптом
`terminal/tools/video/sd_server_daemon.py --start` (порт 8767, `--status` — проверка). В конфиге serve:
`"videos": {"runner": "server", "server_url": "http://127.0.0.1:8767"}` — модель грузится один раз,
повторные запросы не платят за загрузку. Демон работает с выбранным профилем (MiniMax или LTX): Start
daemon поднимает/перезапускает его под этот профиль, статус показывает активный профиль. Другой профиль
при запущенном демоне требует перезапуска (UI скажет). LTX-2.5 идёт native-путём (и cli, и демон); hires —
DGL-скрипт `ltx-2-5-spatial-upscale.dgl` (latent-апскейлер ×2, 996 МБ, `D:/Strata/video/ltx/upscaler/`).

Image-to-video (i2av): `POST /v1/videos` принимает `image_b64` (первый кадр), `end_image_b64` (последний)
и `strength` (0..1) — клип со звуком начинается с картинки; в UI это поля First frame / Last frame /
Strength. Полный аудит кода и схема видео-пути (Mermaid) — `docs/workflow/tasks/VIDEO-MINIMAX/SDCPP_AUDIT.md`.

## 9. Озвучка и склейка (Kokoro)

Kokoro-82M крутится на CPU (`torch 2.15.0+cpu`), модель догружается при первом запросе.

```
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install kokoro soundfile loguru "misaki[en]" phonemizer espeakng-loader spacy addict attrs
```

API: `POST /v1/audio/speech` `{"input": "Hello", "voice": "af_heart", "speed": 1.0, "response_format": "wav"}`
→ `audio/wav` 24 кГц моно (`mp3` — через FFmpeg; `SD_FFMPEG_PATH` или ffmpeg в PATH). Голоса:
`af_heart/af_bella/am_michael/bf_emma/ff_siwis/jf_alpha/zf_xiaoxiao` и др. (список — `VOICES` в
`terminal/serve/tts.py`). Языки: en/es/fr/hi/it/ja/pt/zh; **русского в Kokoro v1.0 нет** (в UI это сказано).

Склейка: `POST /v1/videos/mux` `{"video": "<имя клипа>", "audio_b64": "<wav в base64>"}` → mp4
(FFmpeg `-c:v copy -c:a aac -shortest`). В веб-морде вкладки Video — блок Speech: Speak (плеер) и
Mux into the last video.

`fork_setup.py --tts auto|on|off` включает секцию `tts` в конфиге; `GET /health` — `tts: true`.

Русский: голос `ru_xtts` идёт через XTTS-v2 в отдельном окружении (`C:/Strata/tts-xtts`, coqui-tts +
torch CPU; создаётся один раз):

```
python -m venv C:/Strata/tts-xtts
C:/Strata/tts-xtts/Scripts/pip install C:/Strata/pip/torch-2.15.0+cpu-cp312-cp312-win_amd64.whl
C:/Strata/tts-xtts/Scripts/pip install coqui-tts
```

Веса XTTS-v2 (~1.8 ГБ) скачиваются при первом запросе; лицензия CPML (non-commercial). Синтез на CPU
медленнее Kokoro (модель грузится на каждый запрос); клон голоса — `--speaker-wav` в
`terminal/tools/audio/xtts_say.py`.

## 10. Чат q36/q4

- `--model abiray` — Qwen4 q4_lite: prefill 4096, KV fp16 до 32k и q4_0 выше, reserve 512 МиБ,
  MTP/спекуляция `--spec 2`.
- `--model kat` — q36: chunk 128, prefill 2048, KV q4_0, `--mtp 0`, `--att-mb 256`, reserve 512 МиБ,
  без CUDA Graph на больших окнах.
- Окна: на 32 ГиБ RAM и 8 ГиБ VRAM практический предел q36 — 200k (проверено); 160k/200k идут с
  `--no-graph` и SSD-тиром при нехватке RAM (`--ssd`).
- API: OpenAI-совместимый (`/v1/chat/completions`), веб-морда на том же порту.

## 11. Настройки

Реестр переключателей — `terminal/data/settings-register.json`, описание — `docs/SETTINGS.md`.
Часто нужные env/флаги форка:

- `STRATA_DIT_SLOTS` (2..8) и `STRATA_DIT_AHEAD` (1..4) — слоты/глубина префетча streamed DiT
  (по умолчанию 6/2; 6 слотов: +5.5 % на 768×1152).
- `STRATA_IMAGE_COND_CACHE` — каталог кэша cond-строк TE (то же, что `--cond-cache`).
- `STRATA_Q36_SUPER_CHUNK`, `STRATA_Q36_NO_MMQ`, `--fa`, `--kv-type`, `--att-mb`, `--vram-reserve-mib` —
  ускорения q36 (см. `LOCAL.ru.md` и `docs/research/`).
- `STRATA_VIDEO_EXE`, `STRATA_VIDEO_DIR`, `STRATA_VIDEO_TE_DIR` — exe и каталоги видео-весов;
  `SD_FFMPEG_PATH` — FFmpeg для webm-аудио, mp3 и склейки.

## 12. Диагностика

- Память: `nvidia-smi --query-gpu=memory.used,memory.total --format=csv` под нагрузкой (в простое
  PCIe/частоты занижены — это не дефект).
- «Не влезает» на 8 ГиБ: проверьте `--check`, включён ли стриминг (profile сам выбирает streamed для Q8),
  закройте лишние процессы; для чата — `--mtp 0`, `STRATA_MMQ_KQ=0`, `--vram-reserve-mib 512`.
- Первый image-прогон медленный: чтение 17 ГБ весов с SSD; `strata-image --warm` (или старт сервера с
  `--images on`) прогревает page cache (~27 с один раз).
- Медленный повтор того же промпта: включите `--cond-cache` (кэш 0.3 МБ на промпт).
- Видео: «WebM audio encoding requires FFmpeg» — задайте `SD_FFMPEG_PATH`; медленная загрузка видео-весов —
  TE на HDD/своп (держите TE на SSD и берите Q4 для LTX на 32 ГиБ RAM); «cannot load component» для LTX
  VAE — взят diffusion-декодер вместо **conv**-варианта.
- Сборка image-раннера: `glm/scripts/build_strata_image_2026-12-11.bat` (nvcc, CUDA 13.3, sm_86);
  основного движка — `terminal/build-strata.bat`.

## 13. Приложение: смоук-проверки

```
START-HERE.bat --check            # модель и image-профиль готовы
START-HERE.bat --list             # что установлено и где
strata-image --warm --te ... --dit ... --vae ...        # прогрев (rc=0, WARM OK)
strata-image ... --cond-cache DIR -o a.png              # первый прогон пишет кэш, повтор читает
sd.cpp/build/bin/sd-cli.exe --version                    # видео-exe: commit 571e42f
curl -s localhost:8080/health                            # video_generation/tts: true
curl -s -X POST localhost:8080/v1/audio/speech -H "Content-Type: application/json" \
  -d '{"input":"Hello from Strata"}' -o hello.wav
```

Ожидаемые цифры Q8+TE8 на этой машине: 512² 8.65 с (hit) / ~11 с (miss), 768×1152 12.3–12.4 с
(Viggle) и 23.1 с (Sakura, 8 шагов), 1024² 27.9 с; ChatR 512² ~4 мин. Проверялось на RTX 3060 Ti
8 ГиБ, 32 ГиБ RAM, Windows 11 22631, CUDA 13.3.
