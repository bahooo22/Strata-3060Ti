# FULL_RUN_REPORT W26-Q35KVSTREAM-2026-12-26

Exe: `F:/tmp/build-w26-1226/strata-q36.exe`, sha256 `45399fd804c2836d10de3bd91e831771d88de9c166106175d1a5763b518d5b36`
(та же сборка, что в FAST_RUN_REPORT). Модель KAT-Coder-V2.5-Dev IQ4_XS; proтокол --serve,
greedy, `--fa all --mtp 0 --chunk 128 --batch 1 --prefill 2048`, `--max-new 64`.
Логи: `glm/2026-12-26_session/w26/{full160-on,full200-on-r6,full200-on-r9,final-200k-on}*.log`;
jsonl: `full160.jsonl`, `full200.jsonl`, `final.jsonl`.

## 160k (ctx 163840, prompt160k.txt = 160000 id, --reserve 512 --super-chunk 8 --att-mb 256)

- `--kv-stream on` (авто): VRAM 11 + RAM 0 (170 MiB/layer, всё влезло) → rc 0, pp **821.7**,
  tg **17.3**, wall 275.6 с, gen_sha256 `680bed1b736f3ebb4d80b13f9ec2b48817be0b4479a4a3319511e113b310ef14`.
- Сравнение: fp8 160k без стрима — та же путь (R = все слои); паритет по построению; gen
  совпадает с якорем W18/W25.
- decision 160k: **progress** по прецеденту W25/DIT-STREAM (новая возможность — 200k fp8 — при
  паритете на 160k).

## 200k (ctx 200000, --reserve 16 --super-chunk 2 --att-mb 256, prompt200k.txt = 192000 id)

| попытка | параметры | rc | R (VRAM/RAM/SSD) | pp | tg | gen_sha256 |
|---|---|---|---|---|---|---|
| 200k-on-auto | on, авто-формула без резерва staging | 1 | 11/0/0 | — | — | — (`ev_used[b]` — апстримный дефект) |
| 200k-on-r6 | `--resident-layers 6` | 1 | 6/5/0 | — | — | — (отказ pinned-головы: 1.04 GiB RAM-слотов + arena) |
| 200k-on-r9 | `--resident-layers 9` | 0 | 9/2/0 | 596.1 | 10.0 | `680bed1b…` |
| **200k-on-auto-final** | on, авто (резерв 1 GiB) | **0** | **9/2/0** | **596.3** | **10.0** | `680bed1b…` |

- 200k fp8 **без** стрима не стартует на 8 GiB (отказ one_session_fit либо rc=1
  `cudaEventRecord(ev_used[b]) failed: invalid resource handle` — апстримный дефект
  `54eb42a3f3` при 0.71 GiB против 0.80 GiB staging-пары).
- С `--kv-stream on` (авто: VRAM 9 + pinned RAM 2 слоя × 208 MiB) окно **стартует и отвечает**:
  pp 596.3 (q4_0 W18: 601.0, −0.8 %), tg 10.0 (q4_0 W18: 17.7 — плата за точный fp8 и 2
  стримящихся слоя по PCIe), генерация бит-в-бит с якорем `680bed1b…`.
- decision 200k: **progress** (новая возможность: 200k на точном fp8; дефолт off не меняется).

## Прочее
- Ступени RAM/SSD: 32k `--resident-layers 0` (RAM 11) и `--ram-mib 34` (RAM 1 + SSD 10,
  автоопределение `sata3`) — бит-в-бит `5bdc04e8…` (см. FAST_RUN_REPORT).
- Политика точности: q4_0 не трогался; цель — fp8 как точный 8-битный KV.
