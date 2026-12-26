# DOC_IMPL W26-Q35KVSTREAM-2026-12-26

## Что добавлено (новые файлы, SPR)
- `engine/src/qwen35/q36_kv_stream.cuh` — трёхступенчатый KV-стор: `Store::configure`,
  `alloc_layer(li, kv_b)`, `touch(li)`, `summary()`, автоопределение профиля SSD (порог 500 МБ/с; профиль — метка в логе/ledger) и протокол пробы: 32 MiB O_DIRECT write + два чтения; на этой машине проба в движке дала 38-40 МБ/с на C: (SATA SSD) и 36 МБ/с на F: (HDD), тогда как сырой тест того же O_DIRECT чтения на C: даёт 249 МБ/с — метод в движке занижает скорость; профиль всё равно sata3, порог 500 — справочный, на I/O-ветку профиль не влияет (обмен слой-цельный)
  (`ssd_probe`), O_DIRECT I/O (Windows `CreateFileW(FILE_FLAG_NO_BUFFERING|
  FILE_FLAG_WRITE_THROUGH)`; POSIX `O_DIRECT`+`pread/pwrite`), pinned mapped аллокации
  (`VirtualAlloc`+`cudaHostRegister(Mapped|Portable)` на Windows, `cudaHostAlloc(Mapped|
  Portable)` иначе), деструктор освобождает слоты и закрывает файл.

## Тонкие хуки в апстримных файлах
- `engine/src/qwen35/q36_engine.cu`:
  - `#include "q36_kv_stream.cuh"` + `namespace qkv = strata::qwen35::kvstream;`
  - поля `Engine`/парсера: `cli_kv_stream`, `cli_kv_resident`, `cli_kv_ram_mib`,
    `cli_kv_ssd_profile`, `cli_kv_ssd_dir`; флаги `--kv-stream on|off`,
    `--kv-resident-layers N`, `--kv-ram-mib N`, `--kv-ssd-profile auto|sata3|nvme`,
    `--kv-ssd-dir DIR`; env `STRATA_Q36_KV_STREAM`, `STRATA_Q36_KV_RESIDENT_LAYERS`,
    `STRATA_Q36_KV_RAM_MIB`, `STRATA_Q36_KV_SSD_PROFILE`, `STRATA_Q36_KV_SSD_DIR`;
  - `init`: `knob("--kv-stream", ...)` и прочие; в блоке n_sess==1: `f.refuse && !kv_stream_on`,
    вызов `configure(...)` по свободной VRAM `fr0`, `if (no_graph) use_graph=false`,
    `report_kv_stream(...)`;
  - `alloc_session`: `dalloc_t<uint8_t>(kv_b)` → `(uint8_t*) qkv::store().alloc_layer(li, kv_b)`
    для attention-слоёв (цикл по `li`) и MTP-блока (`li = m->layers.size()`);
  - `layer(...)`: `qkv::store().touch((int) li);` первой строкой.
- `engine/src/qwen35/q36_feature_map.cuh`: `report_kv_stream(bool on, const char* detail)`
  (ledger-запись `q36.kv-stream`).

## Как включается
```
strata-q36.exe ... --kv-type fp8 --max-context 200000 --kv-stream on \
   [--kv-resident-layers N] [--kv-ram-mib M] [--kv-ssd-profile auto] [--kv-ssd-dir D]
```
- `off` (дефолт) — поведение и биты прежние;
- при `on` и достатке VRAM R=n_attn (все слои в VRAM — работает как без стрима);
- отказы с текстом: `--batch` (n_sess>1), `--kv-type fp32`, нехватка RAM при n_ssd>0 без
  `--kv-ssd-dir`, невыделение pinned-слота.

## Планирование R и правки по ходу прогонов
- Авторезерв планирования — 1 GiB (staging-пара 0.80 GiB + запас): при 200k fp8 свободно ~2.95 GiB →
  R=9 (VRAM 9, RAM 2 слоя), без ручного `--kv-resident-layers`; ручной `--kv-resident-layers 6`
  (5 RAM-слоёв = 1.04 GiB pinned) увёл place_experts в отказ pinned-головы (host memory 448 MiB
  available) — задокументировано как граница RAM-бюджета 32 GiB.
- Исправлены по ходу: `layer_k` resize в `alloc_layer` (AV на первом on-прогоне), `on_disk` в `touch`
  (первое чтение SSD-слоя до записи), `q36.fdec-decode` для fp8 — On (в записи ledger fp8 был вне
  On-ветки), порог профиля SSD 500 МБ/с.

## Ограничения (принятый остаток)
- `copy_session` (сохранение/перенос сессии) при стриме не поддерживается: n_sess=1 и
  штатный путь его не вызывает; при явном использовании — не проверено, отмечено в отчёте.
- При `n_ssd>0` CUDA-графы выключаются (хостовый `touch` на каждом шаге).
- HIP/SYCL/Metal не собирались; POSIX-ветка SSD написана, но не компилировалась на Linux.
- Параллельные/батчевые режимы с `--kv-stream on` отвергаются.
