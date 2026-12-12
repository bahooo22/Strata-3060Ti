# VIDEO-MINIMAX — план реализации (V1 POC)

## Окружение

- Исходники: `C:\Projects\Strata-3060Ti\sd.cpp\src` — git-клон upstream `leejet/stable-diffusion.cpp`
  (`--recurse-submodules --shallow-submodules`: ggml, thirdparty/libwebm, thirdparty/libwebp).
- Сборка: `C:\Projects\Strata-3060Ti\sd.cpp\build`, скрипт `glm/scripts/sdcpp-video-build.bat`
  (vcvars64 VS18 → cmake 4.4.3/ninja из pip, CUDA 13.3 F:\CUDA\cuda-13.3, arch 86,
  `SD_CUDA=ON SD_BUILD_EXAMPLES=ON SD_WEBM=ON SD_WEBP=ON`). Отдельный exe: image-пин
  `terminal/tools/image/qimage.py` не трогается.
- Модели: D:/Strata/video/minimax (модель+2 VAE), G:/Strata/video/minimax (TE 32B Q4_K_M).

## Шаги

1. Сборка sd-cli → `build/bin/sd-cli.exe` (stdlib, CUDA sm_86). Прогресс: конфигурация OK, компиляция идёт.
2. Загрузка MiniMax-H3 (curl -C -, HF): 11.42+5.21+0.61 ГБ на D:, 15.08 ГБ на G: (~12 МБ/с).
3. POC-прогон:
   `sd-cli --mode vid_gen --diffusion-model minimax_h3_fl2va_pruned-Q4_K_M.gguf --llm <TE> --vae vae/...video...safetensors
   --audio-vae vae/...audio...safetensors --prompt "..." -W 640 -H 384 --video-frames 25 --steps 4 --cfg-scale 1.0
   --backend te=cpu --diffusion-fa -o out.webm`
   Замер: время, VRAM (nvidia-smi dmon), файл играет (ffprobe: длительность, звук).
4. Интеграция (SPR, после зелёного POC):
   - новый `terminal/serve/videos.py` (parse_video_request, run_video по образцу images.py: write_prompt,
     subprocess, cancel, store) — профиль video_minimax в конфиге serve;
   - `server.py`: `POST /v1/videos` → videos.run_video + `/v1/videos/files/<hash>.webm` (Content-Type);
   - UI: карточка Video (prompt, 640x384/512x288, frames 25..121, seed, Generate) + переводы 10 локалей;
   - fork_setup: секция `videos` (exe, модели, args `--backend te=cpu --diffusion-fa`), `videos_ready`.
5. Регресс Qwen-Image 512/768 (image-пин и image-exe не тронуты; прогон для доказательства).
6. Артефакты: FAST/FULL отчёты, metrics.json, DECISION, PATCH.diff, коммит по эталону.

## Риски

- Скорость первого прогона (TE на CPU, 25 кадров): замер и цель ≤15–20 мин; если дольше — профиль помечается
  opt-in и POC фиксирует фактическое время.
- Память: 8 ГиБ VRAM; диффузия Q4_K_M ~11.4 ГБ — sd.cpp грузит слоями (offsload/streaming); смотреть пик VRAM.
- webm-муксер: собран SD_WEBM=ON из submodule; если контейнер не заведётся — AVI (нативный muxer sd.cpp).
