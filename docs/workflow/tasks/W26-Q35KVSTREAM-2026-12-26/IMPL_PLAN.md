# IMPL_PLAN W26-Q35KVSTREAM-2026-12-26

## Цель и критерий
- q36 (`strata-q36.exe`) с `--kv-stream on` стартует на окне 200k с `--kv-type fp8` (8.7–10.6 GB KV),
  где сейчас отказ по VRAM; без флага (`off`, дефолт) — путь и генерация бит-в-байт прежние.
- Трёхуровневый стор: VRAM (резидентные слои) → pinned RAM (авторитетная UVA-копия) → SSD (файл
  O_DIRECT, профиль sata3/nvme автоопределяется). SPR: только новые файлы + тонкие хуки.

## Факты кода (q36_engine.cu)
- `Sess.kq/vq` (uint8_t*) или `kc/vc` (float*) — по указателю на слой, head-major `[kh][ctx][step]`,
  `step=(HD/32)*kv_block_bytes(kv_type)`; `alloc_session` :2095-2140, MTP — слой `m->layers.size()`.
- Читатели/писатели (не меняются): `k_attn_prep` :476, `k_attn_part` :857, `k_fdec_part` :585,
  `k_kv_f16(_kv)` :1010/:1020, `q36_fa` — все по указателю слоя; графы `g1/gv[T]` запекают указатели.
- Точка отказа по VRAM: `one_session_fit` :2540-2555 (до `alloc_session`).
- `layer(...)` :2962 — единая точка всех путей (forward/forward_super/forward_mtp/verify).

## Шаги
1. Новый файл `engine/src/qwen35/q36_kv_stream.cuh`:
   - `KvStreamConfig` из env/CLI: `on/off` (`--kv-stream`/`STRATA_Q36_KV_STREAM`), `--kv-resident-layers N`
     (−1 auto), `--kv-ram-mib` (0 auto), `--kv-ssd-profile auto|sata3|nvme`,
     `--kv-ssd-dir` (`STRATA_Q36_KV_SSD_DIR`).
   - Планирование при `on` до `alloc_session`: свободная VRAM (`cudaMemGetInfo`) − резерв (64 MiB·14? —
     берём `--vram-reserve-mib`, дефолт 256) делим на размер слоя (2·kv_b) → R; R=min(n_attn, R),
     переопределение флагом; печать плана в stderr.
   - `alloc_layer(li, bytes)`: li<R → `cudaMalloc` (как раньше); иначе — pinned mapped UVA-буфер
     (`cudaHostAlloc(Mapped|Portable)` + `cudaHostGetDevicePointer`; фоллбэк VirtualAlloc +
     `cudaHostRegister`). Указатели постоянны на всё время сессии → графы не переснимаются.
   - RAM-бюджет (`ram_mib`): если host-часть > бюджета — n_ram слотов слоёв + общий staging-слот;
     слои сверх n_ram — «SSD-слои»: `touch(li)` (вызов из `layer()`) читает слой с SSD в staging
     (O_DIRECT, страницы 4 KiB), `commit(li)` после слоя пишет изменённые pos-страницы обратно;
     LRU-вытеснение слотов RAM→SSD.
   - Tier-2 файл: Windows `CreateFileW(FILE_FLAG_NO_BUFFERING|FILE_FLAG_WRITE_THROUGH)` (+POSIX
     O_DIRECT/pread/pwrite), смещение слоя li выровнено на 4 KiB; автоопределение профиля —
     пробное чтение 32 MiB: <1500 МБ/с → sata3 (блок 2 MiB, очередь 1), иначе nvme (512 KiB, 8).
   - `stats()`/`report()`: строки в stderr + ledger `q36.kv-stream`.
   - Несовместимости (отказ с текстом): `--batch` (n_sess>1), `--kv-type fp32` (в host-пути только
     квантованные `kq/vq`), `--session` save/load (`copy_session`).
2. Хуки в `engine/src/qwen35/q36_engine.cu` (тонкие, ≤ ~20 строк):
   - include `q36_kv_stream.cuh` + alias;
   - в `init`: при `--kv-stream on` — `kv_stream_config/env`, `plan(...)` до `alloc_session`;
   - в `alloc_session`: `dalloc_t<uint8_t>(kv_b)` → `kv_stream_alloc_layer(li, kv_b)` (2 места: слои и MTP);
   - в `layer(...)` начало: `kv_stream_touch(li)`; перед возвратом: `kv_stream_commit(li)` (no-op при off);
   - после `alloc_session` (init): `kv_stream_attach(sess)`;
   - парсер `--kv-stream/--kv-resident-layers/--kv-ram-mib/--kv-ssd-profile/--kv-ssd-dir` (рядом с `--fdec`).
3. `engine/src/qwen35/q36_feature_map.cuh`: `report_kv_stream(...)` (запись `q36.kv-stream`: on/off,
   R/S, профиль SSD и скорость) + вызов из init.
4. Сборка sm_86 (`F:/tmp/build-w26-1226`) + `feature_ledger_test`/`fdec_decode_golden`; затем прогоны
   этапа 3: 32k off (якорь), 32k on (== off бит-в-бит при R=n_attn), 160k/200k fp8 on/off.

## Риски и границы
- Dense-attention читает весь KV на токен: на 200k fp8 при R≈10–15 стрим ~25–30 слоёв ≈ 5–6.5 GB
  трафика PCIe на токен → ожидание 1–3 tok/s (честно в отчёт); prefill доп. трафик PCIe ~5–10 с.
- 32 GB RAM: host-часть ≈ 5–7 GB pinned — влезает; отказ `host_alloc_guarded` → текст с числом.
- Графы decode: указатели не меняются между итерациями (слоты постоянны) → пересъёмка не нужна.
- q4_0 и дефолт не трогаются; `--kv-stream off` — байт-в-байт как сейчас.
