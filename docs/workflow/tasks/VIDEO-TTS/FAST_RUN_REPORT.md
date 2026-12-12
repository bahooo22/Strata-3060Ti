# VIDEO-TTS — FAST-прогон

- Python: 3.12.9 установлен из python-3.12.9-amd64.exe (26 923 696 B), PrependPath; 3.15.2 удалён
  через PyManager (uninstall --by-id pythoncore-3.15-64); пользовательский PATH: Python312 + Scripts.
- Пакеты в 3.12: requirements сервера (numpy 2.5.3 и др.), torch 2.15.0+cpu (скачан колесом
  curl -C, установлен --no-deps затем штатно), kokoro 0.7.16 (--no-deps, т.к. пинит numpy==1.26.4;
  с numpy 2.5.3 живой синтез работает), misaki[en] (spacy en_core_web_sm подтянулся), phonemizer,
  espeakng-loader, soundfile, loguru, addict, attrs, pytest.
- Живой синтез: «Hello from Strata…» → WAV 222 044 B, 4.625 с, pcm_s16le 24 кГц моно (ffprobe).
- Тесты: serve.test_tts — 10 passed (+7 subtests), включая mp3 через SD_FFMPEG_PATH и mux реального
  mp4+wav → mp4 (video/mp4 > 1000 B); test_videos+test_images+test_web_i18n — 72 passed, 3 skipped.
- Вывод: TTS и склейка готовы на системном Python 3.12; UI-блок Speech.
