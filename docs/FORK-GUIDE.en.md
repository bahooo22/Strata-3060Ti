# Strata-3060Ti fork setup guide

This fork is a working copy of [Strata](https://github.com/Niko1221/Strata) for an 8 GiB VRAM machine
(RTX 3060 Ti): its own qwen4/q36 engines, its own Qwen-Image-2.1 runner and model profiles. It installs
and runs on Windows 10/11 x64; below is everything a person needs right after cloning the repository.
Русская версия: [FORK-GUIDE.ru.md](FORK-GUIDE.ru.md).

## 1. What this fork is

On top of upstream it adds:

- `terminal/fork_setup.py` — the front door: checks the model files, writes the serve config and starts
  the local engines (Abiray Qwen4 q4_lite and KAT/Qwen3.6 q36).
- `engine-image/strata-image.exe` — our own Qwen-Image-2.1 runner on CUDA (no ggml, no
  stable-diffusion.cpp): DiT Q8_0/BF16 with block streaming through slots, TE Qwen3VL 8-bit layer by
  layer, Wan-layout VAE, FlowMatch dynamic sigmas, CFG, a frame animator.
- Image profiles (`quality`, `viggle4`/`viggle4_q8`, `chatr_bf16`, opt-in `viggle4_q5`) and the server
  bridge `terminal/serve/images.py`.
- A video runner: a separate `sd-cli.exe` from upstream stable-diffusion.cpp (the `sd.cpp/` tree is not in
  git; build with `glm/scripts/sdcpp-video-build.bat`). MiniMax-H3 — video plus stereo sound in 4 steps;
  LTX-2.5 — opt-in maximum quality. Bridge `terminal/serve/videos.py`, `POST /v1/videos`, a Video tab.
- Speech: Kokoro-82M on the CPU (`terminal/serve/tts.py`) — `POST /v1/audio/speech` (wav/mp3) and muxing
  the speech onto a clip with `POST /v1/videos/mux` through FFmpeg.
- q36/q4_lite speed-ups and helper scripts (KV types, prefill, SSD tiers) — see `LOCAL.en.md`.

## 2. Requirements

- Windows 10/11 x64.
- NVIDIA: a CUDA 13.x driver; builds target sm_86. Building needs MSVC 2022 and CUDA Toolkit 13.3
  (the fork's bat files use `F:/CUDA/cuda-13.3`, `F:/Program Files/Microsoft Visual Studio/18/...`).
- Python 3.12 — the recommended, tested version (3.12.9 from python.org). Python 3.15 does not work for
  speech: torch/kokoro have no wheels. `START-HERE.bat` installs 3.12 into the user profile when missing.
- Memory: 32 GiB RAM and 8 GiB VRAM — the profiles are built for this configuration (DiT/TE streaming).
  Disk: ~17 GB for the Q8+ image models, ~50 GB for the chat models, ~24 GB for MiniMax-H3 and ~38 GB
  for LTX-2.5.
- FFmpeg (`C:/ffmpeg/bin/ffmpeg.exe`) for sound in webm, mp3 speech and muxing.
- AMD/HIP: supported upstream, not tested by this fork.

## 3. Quick start

1. Clone the fork and open the repository root.
2. Run `START-HERE.bat`. The first run creates `terminal/.venv`, installs `requirements.txt`, finds the
   local engines/models, writes the serve config into the temp directory and starts the server.
3. Check without starting: `START-HERE.bat --check` (model and image profile), `--list` — what is installed.
4. Chat model: `--model abiray` (Qwen4 q4_lite, default) or `--model kat` (KAT q36). Window:
   `--context 204800` (auto for the machine), port `--port 8080`, expert SSD tier `--ssd`.
5. Image generation: `--images auto|on|off` (auto enables when the exe and the files are there) and the
   `--images-profile quality|viggle4|viggle4_q8|chatr_bf16` profile.
6. Video and speech: `--video auto|on|off` and `--tts auto|on|off` (auto when sd-cli/weights and the
   kokoro packages are there); the Video tab in the web UI.
7. Open `http://127.0.0.1:8080` (web UI) — the API is OpenAI-compatible: `http://127.0.0.1:8080/v1`.

## 4. Where the models live

The paths are hard-coded in `terminal/fork_setup.py` (`MODELS`, `QWEN4_TOKENIZER`, `Q36_TOKENIZER`) and in
`terminal/tools/image/sakura.py` (`MODELS_DIR = D:/Strata/models/webmp3`); the engine executables go
through `STRATA_FORK_STRATA_EXE`, `STRATA_FORK_Q36_EXE`, `engine-image/strata-image.exe`.

```
D:/Strata/
  models/
    Abiray/Qwen4-35B-A3B-Uncensored-i1-IQ4_XS.gguf        # qwen4exp, q4_lite (31 GB)
    katcoder/KAT-Coder-V2.5-Dev-35B-A3B-MTP-ABLITERATED.i1-IQ4_XS.gguf   # qwen35moe/q36 (~18 GB)
    webmp3/
      Sakura-Image-2.1-Turbo-Q8_0-7.07GiB.gguf            # DiT Q8_0
      Sakura-TextEncoder-Qwen3VL-8B-Uncensored-8bit-8.11GiB.gguf  # TE 8-bit
      viggle4/qwen_image_2.1_turbo_Q8_0.gguf              # Viggle 4-step DMD Q8_0
      chatr/qwen-image-2.1-step90000-BF16.gguf            # ChatR base BF16
      unsloth_vae/qwen_image_2.1_vae_bf16.safetensors     # Wan-layout VAE (Unsloth)
  packs/qwen4-abiray-iq4/tokenizer, packs/qwen36-iq4xs/tokenizer

C:/Strata/video/minimax/  Sakura-MiniMax-H3-TextEncoder-Uncensored-Q4_K_M-14.05GiB.gguf   # TE (15.1 GB)
D:/Strata/video/minimax/  minimax_h3_fl2va_pruned-Q4_K_M.gguf (11.4 GB) + vae/*.safetensors
C:/Strata/video/ltx/      ltx25_uncensored_v1.1-Q8_0.gguf (22.3 GB) + conv/audio VAE
D:/Strata/video/ltx/      gemma4_12b_ltx25_uncensored-Q4_K_M.gguf (7.5 GB)   # the LTX TE
```

Video paths live in `fork_setup.py` (`VIDEO_EXE`, `VIDEO_DIR`, `VIDEO_TE_DIR`) and can be overridden with
`STRATA_VIDEO_EXE`, `STRATA_VIDEO_DIR`, `STRATA_VIDEO_TE_DIR`.

To move the models, edit `MODELS_DIR`/the paths in those two files; the file names and sizes must match
the `FILES` entries in `sakura.py` (which also carry SHA-256), otherwise `--check`/`images_ready` will
report what is missing.

## 5. Supported types and quants

- Chat: GGUF of the `qwen4exp` architecture (q4_lite engine) and `qwen35moe`/q36 (q36 engine). Quants —
  whatever the engine accepts (in use: IQ4_XS; KAT/Huihui/Abiray files). Tokenizers live in `packs/`.
- Image DiT: Qwen-Image-2.1 GGUF — Q4_K_M, Q5_K_M, Q8_0, BF16. Support is broad, but this bench ships
  and recommends **only Q8_0/BF16**: the lower quants lose quality (Q5/Q8 against a Q4 probe gave
  PSNR 20.2/19.0 dB, SSIM 0.85/0.83 at the same composition; lower is worse). The `viggle4_q5` profile
  stays opt-in for users who have the files.
- Text encoder: Qwen3VL GGUF, 4-bit and 8-bit. The 8-bit one is recommended (8.11 GB, streams layer by
  layer, 0.635 GB VRAM) and it is the uncensored one.
- VAE: **Wan-layout** safetensors (`qwen_image_2.1_vae_bf16`, the Unsloth copy). The Comfy-Org file with
  diffusers names does not fit.
- Video: MiniMax-H3 — GGUF Q4_K_M (4 steps, the uncensored MobiusDevelopment card) plus an audio VAE;
  LTX-2.5 — GGUF Q8_0 (Q4_K_M as the economy option), gemma4 Q4/Q8 TE, and the video VAE must be the
  **conv** variant (sd.cpp rejects the diffusion decoder; the conv one is in `unsloth/LTX-2.5-GGUF`).

## 6. The models we run

| File | Size | SHA-256 (first 8) | Where from | Uncensored |
| --- | --- | --- | --- | --- |
| `Sakura-Image-2.1-Turbo-Q8_0-7.07GiB.gguf` | 7 591 580 704 | `58983d62` | [webmp3/Sakura-Qwen-Image-2.1-Turbo-GGUF](https://huggingface.co/webmp3/Sakura-Qwen-Image-2.1-Turbo-GGUF) and the [Uncensored repo](https://huggingface.co/webmp3/Sakura-Qwen-Image-2.1-Turbo-Uncensored-GGUF) — the same file | the DiT is neutral; the TE makes it uncensored |
| `Sakura-TextEncoder-…-Uncensored-8bit-8.11GiB.gguf` | 8 709 519 552 | `1522b6e7` | [webmp3/Sakura-Qwen-Image-2.1-Turbo-Uncensored-GGUF](https://huggingface.co/webmp3/Sakura-Qwen-Image-2.1-Turbo-Uncensored-GGUF) | **yes** |
| `viggle4/qwen_image_2.1_turbo_Q8_0.gguf` | 7 591 582 496 | `1261d1bf` | [Abiray/Qwen-Image-2.1-viggle-4-steps-turbo-GGUF](https://huggingface.co/Abiray/Qwen-Image-2.1-viggle-4-steps-turbo-GGUF) | not stated |
| `chatr/qwen-image-2.1-step90000-BF16.gguf` | 14 230 297 376 | `027501fd` | [botp/Qwen-Image-2.1-Uncensored-Omni-Quantized](https://huggingface.co/botp/Qwen-Image-2.1-Uncensored-Omni-Quantized) | **yes** (uncensored fine-tune) |
| `unsloth_vae/qwen_image_2.1_vae_bf16.safetensors` | 675 508 656 | `71879ffd` | Unsloth, Qwen-Image-2.1 (VAE) | not about censorship |
| `Abiray/Qwen4-35B-A3B-Uncensored-i1-IQ4_XS.gguf` | ~31 GB | — | HF Abiray (Qwen4-35B-A3B Uncensored, i1) | yes (in the name) |
| `KAT-Coder-V2.5-Dev-35B-A3B-MTP-ABLITERATED.i1-IQ4_XS.gguf` | ~18 GB | — | HF, the KAT-Coder provider (i1) | not stated |
| `minimax_h3_fl2va_pruned-Q4_K_M.gguf` | 11 420 663 904 | — | [MobiusDevelopment/MiniMax-H3-Uncensored-Q4_K_M](https://huggingface.co/MobiusDevelopment/MiniMax-H3-Uncensored-Q4_K_M) | **yes** |
| `Sakura-MiniMax-H3-TextEncoder-…-14.05GiB.gguf` | 15 084 123 104 | — | same repo (text encoder) | **yes** |
| `minimax_h3_video_vae_fp16` / `minimax_h3_audio_vae_fp32` | 5 207 808 496 / 605 254 808 | — | same repo (vae/) | not about censorship |
| `ltx25_uncensored_v1.1-Q8_0.gguf` | 22 334 842 304 | — | [ChrisColeTech/LTX-2.5-uncensored-v1.1-FP8](https://huggingface.co/ChrisColeTech/LTX-2.5-uncensored-v1.1-FP8) (split/) | **yes** |
| `gemma4_12b_ltx25_uncensored-Q4_K_M.gguf` | 7 509 634 752 | — | same repo (split/text_encoders/gguf/) | **yes** |
| `ltx-2.5-video-vae-conv-bf16.safetensors` | 1 452 269 922 | — | [unsloth/LTX-2.5-GGUF](https://huggingface.co/unsloth/LTX-2.5-GGUF) (vae/) + audio VAE | not about censorship |

See each repository card for the license (Qwen Research License for Qwen-Image-2.1 derivatives; every
file has its own LICENSE/NOTICE). Full SHA-256 values live in `terminal/tools/image/sakura.py` (`FILES`).

## 7. Image: profiles, numbers, API

Profiles (Q8+/BF16 by default):

| Profile | DiT | TE | Steps | 512² | 768×1152 | VRAM (driver) |
| --- | --- | --- | --- | --- | --- | --- |
| `quality` | Sakura Q8 (streamed) | 8-bit | 8 | 8.65 s (hit) / ~11 s (miss) | 23.1 s | 2.3–4.8 GB |
| `viggle4` = `viggle4_q8` | Viggle Q8 (streamed, 4-step DMD) | 8-bit | 4, dynamic | 8.65 s (hit) / ~11 s (miss) | 12.3–12.4 s | 2.3–2.8 GB |
| `chatr_bf16` | ChatR BF16 (streamed) | 8-bit | 35, dynamic, CFG 5 | ~4 min (237 s) | — | 3.2–3.9 GB |
| `viggle4_q5` (opt-in) | Viggle Q5_K_M (resident) | 4-bit | 4 | ~6.7 s | 12.5 s | 6.2–6.9 GB |

API: `POST /v1/images/generations` with `{"prompt": "...", "size": "768x1152"}` (one picture per request,
`size` up to 2048). On 8 GiB the text engine unloads during generation (`gpu_policy: auto`) and comes
back on the next chat request.

Animations: `python terminal/tools/image/animate.py --prompt "..." --frames 8 --fps 4 --motion vary
--profile viggle4 --cond-cache D:/Strata/cache/cond -o out.apng` (`--gif` builds a GIF instead of APNG).
`--cond-cache` caches the prompt's text embeddings: repeated frames skip the TE (-20% on a series).

The web UI's Images tab has an **Animate** block (Frames, FPS, Motion, APNG/GIF): the same
`animate.py` through `POST /v1/images/animations`, one GPU job at a time.

## 8. Video: MiniMax-H3 and LTX-2.5

The engine is upstream stable-diffusion.cpp @571e42f built as a **separate** `sd-cli.exe` (the `sd.cpp/`
tree is not in git): the Qwen-Image pin (`terminal/tools/image/qimage.py`) and `engine-image/strata-image.exe`
are untouched. Build (CUDA 13.3, sm_86, webm/webp): the same cmake command as in the Russian guide
(`-DSD_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=86 ... -DSD_WEBM=ON -DSD_WEBP=ON`, target `sd-cli`).

The `video_minimax` profile (fork_setup `--video auto|on|off`): MiniMax-H3 `640x384`, 25 frames, 24 fps,
4 steps, CFG 1.0, `--backend te=cpu` (the 15 GiB TE does not fit 8 GiB), `--diffusion-fa`,
`SD_FFMPEG_PATH=C:/ffmpeg/bin/ffmpeg.exe` (webm audio is encoded only through FFmpeg).

| Item | Measured (RTX 3060 Ti, 8 GiB) |
| --- | --- |
| weight loading (SSD) | ~2 min (TE 67 s + diffusion/VAE) |
| 640x384x25, 4 steps | 136 s |
| VRAM peak | 6148 MiB |
| file | VP9 + Opus 48 kHz stereo, ~150 KB-0.7 MB |

API: `POST /v1/videos` `{"prompt": "...", "size": "640x384", "frames": 25, "fps": 24, "seed": 7}`
-> `{"data": [{"url": ".../v1/videos/files/<32hex>.webm", ...}]}`; `GET /health` reports
`video_generation: true`. The web UI has a **Video** tab (Size/Frames/FPS/Seed and a faster-or-better help).

LTX-2.5 (opt-in, maximum quality): Q8 model (C:) + Q4 TE (D:) + the **conv** VAE + audio VAE; the DGL
script `sd.cpp/src/dgl-templates/ltx2/ltx-2-5-dev-txt2video.dgl` with `--dgl-arg` paths (the full command
is in `docs/workflow/tasks/VIDEO-MINIMAX/V2_LTX_REPORT.md`). Numbers: 512x288x25/8 steps — 185-190 s;
640x352x49/8 steps — 206 s, VRAM peak 6214 MiB, 49 frames, PCM 48 kHz. Not wired into the UI.

Limits: on 32 GiB RAM the Q8 model (22.3 GB) and the Q8 TE (15.3 GB) do not coexist — swap; the working
pair is the Q8 model plus the Q4 TE (7.5 GB). The first run reads the weights from disk and is slow.

Long-lived mode: `sd-server.exe` is built from the same tree; the daemon starts with
`terminal/tools/video/sd_server_daemon.py --start` (port 8767, `--status` checks it). In the serve config:
`"videos": {"runner": "server", "server_url": "http://127.0.0.1:8767"}` — the model loads once and repeat
requests skip the loading bill. The daemon serves the chosen profile (MiniMax or LTX): Start daemon brings it
up (or restarts it) for that profile and the status shows the active one; another profile needs a restart
(the UI says so). LTX-2.5 runs the native path (both cli and daemon); hires stays a DGL script
(`ltx-2-5-spatial-upscale.dgl`, the x2 latent upscaler, 996 MB in `D:/Strata/video/ltx/upscaler/`).

Image-to-video (i2av): `POST /v1/videos` accepts `image_b64` (first frame), `end_image_b64` (last frame) and
`strength` (0..1) — the clip with sound starts from the picture; the UI exposes First frame / Last frame /
Strength. The full code audit and the video-path diagram (Mermaid): `docs/workflow/tasks/VIDEO-MINIMAX/SDCPP_AUDIT.md`.

## 9. Speech and muxing (Kokoro)

Kokoro-82M runs on the CPU (`torch 2.15.0+cpu`); the model loads on the first request.

```
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install kokoro soundfile loguru "misaki[en]" phonemizer espeakng-loader spacy addict attrs
```

API: `POST /v1/audio/speech` `{"input": "Hello", "voice": "af_heart", "speed": 1.0, "response_format": "wav"}`
-> `audio/wav` 24 kHz mono (`mp3` through FFmpeg; `SD_FFMPEG_PATH` or ffmpeg on PATH). Voices:
`af_heart/af_bella/am_michael/bf_emma/ff_siwis/jf_alpha/zf_xiaoxiao` and more (`VOICES` in
`terminal/serve/tts.py`). Languages: en/es/fr/hi/it/ja/pt/zh; **Kokoro v1.0 has no Russian** (the UI says so).

Mux: `POST /v1/videos/mux` `{"video": "<clip name>", "audio_b64": "<base64 wav>"}` -> mp4 (FFmpeg
`-c:v copy -c:a aac -shortest`). The Video tab has a Speech block: Speak (a player) and Mux into the last video.

`fork_setup.py --tts auto|on|off` adds the `tts` config section; `GET /health` — `tts: true`.

Russian: the `ru_xtts` voice goes through XTTS-v2 in a separate environment (`C:/Strata/tts-xtts`,
coqui-tts + torch CPU; created once):

```
python -m venv C:/Strata/tts-xtts
C:/Strata/tts-xtts/Scripts/pip install C:/Strata/pip/torch-2.15.0+cpu-cp312-cp312-win_amd64.whl
C:/Strata/tts-xtts/Scripts/pip install coqui-tts
```

The XTTS-v2 weights (~1.8 GB) download on the first request; the CPML licence is non-commercial. CPU
synthesis is slower than Kokoro (the model loads per request); voice cloning — `--speaker-wav` in
`terminal/tools/audio/xtts_say.py`.

## 10. q36/q4 chat

- `--model abiray` — Qwen4 q4_lite: prefill 4096, KV fp16 up to 32k and q4_0 above, reserve 512 MiB,
  speculation `--spec 2`.
- `--model kat` — q36: chunk 128, prefill 2048, KV q4_0, `--mtp 0`, `--att-mb 256`, reserve 512 MiB,
  no CUDA Graph on the wide windows.
- Windows: with 32 GiB RAM and 8 GiB VRAM the practical q36 limit is 200k (verified); 160k/200k run with
  `--no-graph` and the SSD tier when RAM is short (`--ssd`).
- API: OpenAI-compatible (`/v1/chat/completions`), the web UI on the same port.

## 11. Settings

The switch registry is `terminal/data/settings-register.json`, the description is `docs/SETTINGS.md`.
The fork flags/env used most:

- `STRATA_DIT_SLOTS` (2..8) and `STRATA_DIT_AHEAD` (1..4) — streamed DiT slots/prefetch depth (default
  6/2; 6 slots: +5.5% at 768×1152).
- `STRATA_IMAGE_COND_CACHE` — the TE cond cache directory (same as `--cond-cache`).
- `STRATA_Q36_SUPER_CHUNK`, `STRATA_Q36_NO_MMQ`, `--fa`, `--kv-type`, `--att-mb`, `--vram-reserve-mib` —
  q36 speed-ups (see `LOCAL.en.md` and `docs/research/`).
- `STRATA_VIDEO_EXE`, `STRATA_VIDEO_DIR`, `STRATA_VIDEO_TE_DIR` — the video exe and weight directories;
  `SD_FFMPEG_PATH` — FFmpeg for webm audio, mp3 and muxing.

## 12. Diagnostics

- Memory: `nvidia-smi --query-gpu=memory.used,memory.total --format=csv` under load (idle PCIe/clocks are
  low — not a defect).
- "Does not fit" on 8 GiB: run `--check`, confirm streaming (the profile picks streamed for Q8), close
  other processes; for chat — `--mtp 0`, `STRATA_MMQ_KQ=0`, `--vram-reserve-mib 512`.
- The first image run is slow: it reads 17 GB of weights from the SSD; `strata-image --warm` (or a server
  start with `--images on`) warms the page cache (~27 s once).
- A repeated prompt is slow: enable `--cond-cache` (0.3 MB per prompt).
- Video: "WebM audio encoding requires FFmpeg" — set `SD_FFMPEG_PATH`; slow weight loading — the TE on a HDD
  or swapping (keep the TE on an SSD and use the Q4 TE for LTX on 32 GiB RAM); "cannot load component" for
  the LTX VAE — a diffusion decoder was used instead of the **conv** variant.
- Building the image runner: `glm/scripts/build_strata_image_2026-12-11.bat` (nvcc, CUDA 13.3, sm_86);
  the main engine: `terminal/build-strata.bat`.

## 13. Appendix: smoke checks

```
START-HERE.bat --check            # the model and the image profile are ready
START-HERE.bat --list             # what is installed and where
strata-image --warm --te ... --dit ... --vae ...        # warm-up (rc=0, WARM OK)
strata-image ... --cond-cache DIR -o a.png              # the first run writes the cache, a repeat reads it
sd.cpp/build/bin/sd-cli.exe --version                    # the video exe: commit 571e42f
curl -s localhost:8080/health                            # video_generation/tts: true
curl -s -X POST localhost:8080/v1/audio/speech -H "Content-Type: application/json" \
  -d '{"input":"Hello from Strata"}' -o hello.wav
```

Expected Q8+TE8 numbers on this machine: 512² 8.65 s (hit) / ~11 s (miss), 768×1152 12.3–12.4 s
(Viggle) and 23.1 s (Sakura, 8 steps), 1024² 27.9 s; ChatR 512² ~4 min. Measured on an RTX 3060 Ti
8 GiB, 32 GiB RAM, Windows 11 22631, CUDA 13.3.
