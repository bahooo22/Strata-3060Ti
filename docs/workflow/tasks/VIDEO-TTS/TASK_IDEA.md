# VIDEO-TTS — озвучка и склейка со звуком (V3 плана видео)

## Проблема

Видео-клипы MiniMax-H3 несут свою дорожку, но произвольный текст озвучить нечем; запрос хозяина —
«работа с tts моделями для звука» и кнопка «видео + озвучка».

## Выбор

Kokoro-82M на CPU (torch, ~300 МБ весов, быстрый): OpenAI-совместимый POST /v1/audio/speech
(voice, speed, wav; mp3 через локальный FFmpeg). Языки Kokoro: en/es/fr/hi/it/ja/pt/zh; русского нет —
честно сказано в справке UI. Склейка: POST /v1/videos/mux (FFmpeg накладывает дорожку на сохранённый клип).

## Гейты

- Синтез английской фразы → wav 24 кГц; mp3 через SD_FFMPEG_PATH.
- Mux реального клипа и wav → mp4, который проигрывается (ffprobe: h264+aac).
- Тесты serve.test_tts; health.tts; fork_setup --tts auto|on|off; ключи tts.* в 10 локалях.
