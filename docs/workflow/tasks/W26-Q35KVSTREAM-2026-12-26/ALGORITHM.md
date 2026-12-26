# ALGORITHM W26-Q35KVSTREAM-2026-12-26

## Суть
KV всех attention-слоёв q36 раскладывается по трём ступеням; апстримные ядра не меняются,
меняется только то, куда указывают `kq[li]/vq[li]` (и `kc/vc` при fp32, который стрим не
поддерживает):

- **Tier 0 (VRAM, `VRAM`)**: `R` слоёв получают свои `cudaMalloc`-буферы `[kh][ctx][step]`
  (K и V смежно в одному аллокате `2·kv_b`). Это обычные указатели, как без стрима.
- **Tier 1 (RAM, `RAM_SLOT`)**: следующие `n_ram_slots` слоёв получают pinned mapped
  хост-буферы (VirtualAlloc+`cudaHostRegister(Mapped|Portable)` на Windows /
  `cudaHostAlloc(Mapped|Portable)` иначе), device-указатель = `cudaHostGetDevicePointer`;
  ядра читают/пишут по PCIe (UVA zero-copy) без копирований в VRAM.
- **Tier 2 (SSD, `SSD`)**: слои сверх RAM-бюджета получают общий staging-слот (pinned
  mapped) и swap-файл `strata-q36-kvswap.bin` (O_DIRECT: `FILE_FLAG_NO_BUFFERING |
  FILE_FLAG_WRITE_THROUGH` на Windows, `O_DIRECT/pread/pwrite` на POSIX); слой = один
  диапазон `li·align4k(layer_bytes)`.

## Планирование (configure)
```
kb      = n_head_kv·ctx·head_dim/32 · kv_block_bytes(kv_type)     // K-буфер слоя
layer   = 2·kb                                                     // K + V
R       = cli_resident ≥ 0 ? cli_resident : floor((free − 256 MiB)/layer)
R       = min(max(R,0), n_attn); S = n_attn − R
ram     = ram_mib>0 ? ram_mib MiB : S·layer
slots   = min(S, floor(ram/layer)); n_ssd = S − slots
free    = cudaMemGetInfo() перед alloc_session
```
При `n_attn=40`, ctx=200000, fp8 (`kv_block_bytes=34`, step=272 Б): `kb=108.8 MB`,
`layer=217.6 MB`; free≈4.5 GiB → R≈19, S≈21 → host-часть ≈ 4.6 GB (в RAM целиком,
n_ssd=0).

## Жизненный цикл
1. `init`, блок n_sess==1: при `--kv-stream on` (или env) `configure(...)`; отказ `f.refuse`
   в `one_session_fit` подавляется (`&& !kv_stream_on`); при `n_ssd>0` → `use_graph=false`
   (SSD-ступень требует хостовых хуков на каждом шаге, граф их не повторяет).
2. `alloc_session`: для attention-слоёв (и MTP-блока с li=n_layers) `alloc_layer(li, kv_b)`:
   - 1-й вызов на слой — выбирает ступень по порядку attn-слоёв (VRAM→RAM слоты→SSD
     staging) и возвращает K-указатель; 2-й вызов — V-указатель (`K+kv_b`);
   - при `off` — просто `cudaMalloc(2·kv_b)`-совместимым (как `dalloc_t`).
3. `layer(li)`: `touch(li)` — no-op для VRAM/RAM; для SSD-слоя: если staging занят другим
   слоем — `WriteFile`/`pwrite` его `layer_bytes` на диск, затем `ReadFile`/`pread` нужного
   слоя в staging (`cudaDeviceSynchronize` перед этим). Сложность O(layer) на переключение
   SSD-слоёв, O(1) иначе.
4. Графы decode: указатели постоянны (RAM-слоты и staging — фиксированные адреса) →
   при `n_ssd==0` графы снимаются и работают как без стрима. При `n_ssd>0` графы выключены.

## Профиль SSD (автоопределение)
`--kv-ssd-profile auto` → пробная запись 32 MiB + два чтения 32 MiB O_DIRECT; скорость
`норма ≥ 500 МБ/с` → `nvme`, иначе `sata3` (замер 25.12 на этой машине: 40 МБ/с на C:-SSD, 36 МБ/с на F:-HDD — профиль `sata3`; профиль сейчас — метка в логе и ledger, обмен обеих веток слой-цельный O_DIRECT); печать `ssd probe <N> MiB/s -> <profile>`
и строка ledger `q36.kv-stream`. Ручное: `--kv-ssd-profile sata3|nvme`
(`STRATA_Q36_KV_SSD_PROFILE`).

## Сложности и стоимость
- Планирование/выделение: O(n_attn) аллокаций один раз.
- `touch`: O(1) VRAM/RAM; O(layer_bytes) I/O на смену SSD-слоя (SATA3 ~550 МБ/с → 0.4 с
  на слой, NVMe ~ кратно быстрее).
- Decode (200k fp8, R≈19, S≈21): внимание читает KV стримящихся слоёв через PCIe —
  ~4.5 GB/токен → ~0.4–0.7 с/токен, ожидание 1–3 tok/s (честно в отчёте).
- Prefill: `k_kv_f16_kv` читает fp8 стримящихся слоёв по PCIe — суммарно ~50–80 GB по
  тракту 200k → ~5–10 с дополнительно; FA/prefill-ядро работают по k16/v16 в VRAM.
- Память: RAM-слоты + staging = pinned; отказ аллокации — текст с числом МиБ и `exit(1)`.

## Границы
- `--kv-stream` несовместим с `--batch` (n_sess>1) и KV_F32 — явный отказ.
- Значения `state`/`save`-сессии (`copy_session`) при стриме не задействованы (n_sess=1);
  при попытке — ограничение отмечено в DOC_IMPL.
- Без флага (`off`, дефолт): ни один вызов не меняет поведение (alloc_layer → cudaMalloc,
  touch → return, ledger `q36.kv-stream: off`).
