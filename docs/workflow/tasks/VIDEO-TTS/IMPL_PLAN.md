# VIDEO-TTS — план

1. terminal/serve/tts.py: parse_speech_request, класс TTS (ленивая загрузка Kokoro, lock, synth→wav,
   to_format mp3 через FFmpeg), список голосов VOICES.
2. server.py: импорт tts_api, svc.tts, POST /v1/audio/speech (бинарный ответ), POST /v1/videos/mux
   (video-имя из svc.videos.dir + audio_b64 → FFmpeg → mp4 в хранилище видео), health.tts, init секции.
3. fork_setup.py: --tts auto|on|off, tts_ready() (import kokoro/soundfile/torch), tts_section(),
   строки --list/--check.
4. UI: блок Speech на вкладке Video (textarea, voice, speed, Speak, Mux), JS-обработчики, tts.* в 10 локалях.
5. Тесты: test_tts.py (parse, wav/mp3, HTTP, mux с настоящим FFmpeg), i18n, py-serve.
6. Зависимости: torch 2.15.0+cpu (колесо cp315 win, 128 632 218 B), kokoro, soundfile.

## Риски

- torch под Python 3.15: CPU-колесо существует (download.pytorch.org/whl/cpu) — ставим локально.
- Первый синтез грузит веса Kokoro с HF (~300 МБ) — кэш в C:/Users/.../.cache/huggingface.
- Русского в Kokoro v1.0 нет: XTTS-v2 — возможный следующий шаг (torch уже будет).
