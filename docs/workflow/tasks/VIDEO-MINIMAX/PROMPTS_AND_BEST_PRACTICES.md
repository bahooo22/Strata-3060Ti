# Лучшие промпты и параметры: что собрано из карточек моделей (2026-12-12)

Источники: карточки Hugging Face (MiniMaxAI/MiniMax-H3 + официальные гайды промптов; MobiusDevelopment —
наш MiniMax-бандл; ChrisColeTech LTX-2.5-uncensored v1.1 — README и ComfyUI-воркфлоу; unsloth/LTX-2.5-GGUF;
webmp3/Sakura Qwen-Image; Abiray viggle4; botp ChatR; Lakonik/pi-H3; hexgrad/Kokoro-82M) и upstream sd.cpp.
Скачанные карточки лежат в `glm/2026-12-12_session/video/cards/`.

## 1. MiniMax-H3 (наш профиль video_minimax, 4 шага, CFG 1.0, 640x384, 24 fps)

Официальный гайд (Hugging Face MiniMaxAI/MiniMax-H3, docs/VIDEO_PROMPT_WRITING_GUIDE_base_en.md) задаёт
строгий формат — три поля, каждое с новой строки:

```
integrated_multimodal_description: [Shot 1] <стиль и композиция> ...

overall_soundscape: <1–4 предложения: эмбиент, шумы действий, невербальные звуки>

non_diegetic_music: <1–3 предложения: инструменты, темп, динамика; «N/A» — если музыки нет>
```

Правила, которые дают лучший результат (сокращённо из гайда):

- Начните `[Shot 1]` со стиля и композиции: `Cinematic`, `live-action`, `2D-animated`, `3D CG`,
  `claymation`, `watercolour`, `vintage film`.
- Шоты: первый без таймкода; дальше `[Shot 2] At 00:03.500, the camera cuts to ...`; время строго растёт.
- Камера = тип + амплитуда + скорость, естественной фразой: `The camera pushes in with small amplitude at
  slow speed toward the folded letter.` Типы: Zoom In/Out, Push In/Pull Out, Pan, Truck, Tilt, Pedestal,
  Arc Shot, Tracking Shot, Static Shot, Shake, POV, Roll.
- Говорящие: стабильные ID `(S1)`, `(S2)` (вместе — `(S1,S2)`); реплика — только внутри `<d>[English] ...</d>`
  дословно, без перевода; голос описывается снаружи (тембр, темп, акцент). Голос за кадром —
  `says in an off-screen voiceover` + «губы остаются сомкнутыми».
- Текст на экране — в двойных кавычках дословно: `A red neon sign reading "营业中" ...`.
- Тишина: `N/A` в музыке; `overall_soundscape` не повторяет диалоги.
- I2VA (первый кадр) — первой строкой инструкция:
  `For the target video, at 0.00 seconds into the target video, <Picture 1> (from [Shot 1]) is fully referenced.`
  затем пустая строка и три поля; структура описания: якорь первого кадра → начало действия → развитие → итог.
- FL2VA (первый+последний): `How the reference pictures align with the target video — Picture 1 (from Shot 1)
  aligns with the 0.00-second mark of the target video; Picture 2 (from Shot N) aligns with the S.SS-second mark ...`
  (наш API: `image_b64` + `end_image_b64`).
- pi-H3 (адаптеры 2/4 шага для MiniMax) подтверждает: детальные промпты в официальном формате дают
  лучший результат, короткие — хуже.

Пример (короткий, под 4 шага):

```
integrated_multimodal_description: Cinematic, live-action, a medium-wide shot frames a red vintage
convertible on a coastal cliff road at sunset. The camera tracks the car with small amplitude at slow
speed as waves crash below.

overall_soundscape: Wind over the cliff, steady surf, the engine's low hum.

non_diegetic_music: Sparse piano notes at a slow tempo joined by sustained strings.
```

## 2. LTX-2.5 Uncensored Turbo (профили ltx_*, 8 шагов, CFG 3.0)

Из карточки ChrisColeTech (наш файл — «Turbo v1.1», внутри вшиты DMD-дистилляция, Img2Vid-адаптер и LoRA):

- T2V: минимум 4 шага, **8 шагов — лучше**; I2V: **8–12 шагов**.
- «Higher CFG = more action, more audio, more talking» — для речи/экшена поднимайте CFG (у нас 3.0;
  ComfyUI-воркфлоу: T2V turbo cfg 1.0, i2v cfg 3.0, euler + simple, denoise 1.0; 960x544x97 / 768x512x273).
- Шаблон IC-LoRA (можно использовать и без него — просто формат):

```
[VISUAL] <что видно, движение камеры; поддержка multi-shot: «start front view close-up, then cut to rear wide»>
[SPEECH] <что говорят; звуковые пометки в [скобках]: [laughs] [sighs] [screams]>
[SOUNDS] <что слышно; вместо «no music» писать «unscored»>
```

- Реплики в кавычках, по одной на строку; описание голоса отдельной фразой («her voice is playful…»).
- Для i2v: «supply the image and the script» — первая строка задаёт, что происходит с картинкой.

Пример (T2V, из карточки):

```
Cartoon-style 3D drawing of a girl with orange hair standing on a grassy hill under a bright blue sky.
She's wearing a red dress, small black bat wings and a little black tail.
"Look at me! I'm a little devil girl."
"And check out these cool wings!"
Her voice is playful and excited, high energy. Unscored.
```

## 3. Изображения Qwen-Image (профили quality / viggle4 / chatr_bf16)

| Профиль | Шаги | CFG | Сэмплер | Хитрости из карточки |
| --- | --- | --- | --- | --- |
| quality (Sakura Q8) | 8 | 1.0 | euler, официальные Turbo sigmas | Промпт обычный, детальный; CFG не поднимать |
| viggle4 (Q8) | 4 (или 8) | 1.0 | euler, simple/FlowMatch | Негатив ПУСТОЙ (CFG 1 его игнорирует); не увеличивать шаги до 25–40; правки: «Change the background to …, keeping the face and pose unchanged» |
| chatr_bf16 (BF16) | 35 | 5.0 (true CFG) | er_sde + simple | Негатив — **один пробел** `" "` (пустой отключает true CFG); 768x1152 или 1024x1024 |

Qwen-Image-2.1 (официальная карточка): 7B DiT, нативная RGBA-прозрачность, редактирование до 10
референсов — наши «background: transparent» и i2i-советы укладываются в эту модель.

## 4. Озвучка Kokoro-82M

- 8 языков и 54 голоса (VOICES.md), 24 кГц; английские голоса `af_heart`, `af_bella`, `am_michael`,
  `bf_emma` — самые «чистые» для фраз; скорость 0.8–1.2 звучит естественно.
- Русского в v1.0 нет — для русской озвучки нужен другой движок (XTTS), см. план V3.

## 5. Общие выводы для UI и профилей

- MiniMax: свой формат из трёх полей — наш API принимает промпт как есть; шаблон в UI заполняет заготовку.
- LTX: 8 шагов и CFG 3.0 — разумный дефолт; больше CFG — больше действия/звука.
- Qwen-Image: у каждого профиля свои «жёсткие» правила (CFG 1 vs 5, пустой негатив vs пробел) — UI
  подсказывает в help.
- Лицензии: MiniMax H3 Community License не покрывает EU/UK/South Korea/US; продукты обязаны показывать
  «MiniMax H3» в интерфейсе. LTX-карточка — license unknown (сборка fine-tune'ов); лицензия базовой модели
  Lightricks — отдельно.
