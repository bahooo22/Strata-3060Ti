# FAST_RUN_REPORT W26-Q35KVSTREAM-2026-12-26

Exe: `F:/tmp/build-w26-1226/strata-q36.exe`, sha256 `45399fd804c2836d10de3bd91e831771d88de9c166106175d1a5763b518d5b36`
(сборка sm_86 из `tmp/wt-w26-1226`, `-DSTRATA_BUILD_NEMOTRON=OFF -DSTRATA_BUILD_TESTS=ON`,
логи `F:/tmp/build-w26-1226{e}.log`). Модель KAT-Coder-V2.5-Dev IQ4_XS, `--serve`-протокол,
greedy, `--fa all --mtp 0 --chunk 128 --batch 1 --prefill 2048 --super-chunk 8 --att-mb 256
--vram-reserve-mib 512` (профиль `q36-3060Ti-3060-fa-all`), 32k-промпт `prompt32k.txt`
(дефолт W18-кита), `--max-new 16`. Логи: `glm/2026-12-26_session/w26/final*.log`.

## 32k, fast (3 прогона on + off)

| тег | rc | R (VRAM/RAM/SSD) | pp | tg | gen_sha256 | якорь W17 `5bdc04e8…` |
|---|---|---|---|---|---|---|
| 32k-off-final | 0 | off | 1458.6 | 21.9 | `5bdc04e8c19c…` | да |
| 32k-on-final (r1) | 0 | 11/0/0 | 1458.0 | 21.9 | `5bdc04e8c19c…` | да |
| 32k-on-final-r2 | 0 | 11/0/0 | 1459.9 | 21.9 | `5bdc04e8c19c…` | да |
| 32k-on-final-r3 | 0 | 11/0/0 | 1458.9 | 21.6 | `5bdc04e8c19c…` | да |

На 32k с новой автоформулой (резерв 1 GiB) все 11 attention-слоёв остаются в VRAM (R=11) —
нагрузка идентична off, бит-в-бит.

## Ранее снятые ступени (промежуточные сборки, тот же код хуков)

| тег | rc | R | pp | tg | gen_sha | вывод |
|---|---|---|---|---|---|---|
| 32k-on-ram (`--resident-layers 0`) | 0 | 0/11/0 | 1431.2 | 8.4 | `5bdc04e8…` | RAM-ступень (pinned UVA): бит-в-бит, tg 8.4 (PCIe-чтение) |
| 32k-on-ssd (`--resident-layers 0 --ram-mib 34 --ssd-dir C:…`) | 0 | 0/1/10 | 624.9 | 0.1 | `5bdc04e8…` | SSD-ступень (staging swap, O_DIRECT, графы off): бит-в-бит, автоопределение `sata3` (проба 40 МБ/с на C:-SSD, 36 на F:-HDD) |

## Полные окна (см. FULL_RUN_REPORT.md)
- 160k: `--ctx 163840`, `prompt160k.txt` (160000 id), `--max-new 64`: on-auto → R=11 (всё VRAM,
  паритет с off), pp 821.7, tg 17.3, gen `680bed1b…`.
- 200k: `--ctx 200000 --vram-reserve-mib 16 --super-chunk 2` (`r16-sc2`), `prompt200k.txt`
  (192000 id), `--max-new 64`, `--kv-stream on` (авто R): VRAM 9 + RAM 2 → rc 0, pp 596.3,
  tg 10.0, gen `680bed1b…` (бит-в-бит с якорем W18/W25).

## Гейт 32k
`decision: pass` — 3 прогона on (R=11) воспроизводят якорь и совпадают с off (бит-в-бит).
Промежуточные браки: AV на первом on-прогоне (`layer_k` resize — исправлено, `b`-сборка),
`SSD read of layer 7 failed` (первое чтение до записи — `on_disk`, исправлено, `c`-сборка),
отказ pinned-головы при `--resident-layers 6` (1.04 GiB RAM-слоты против place_experts —
граница RAM-бюджета, задокументировано в DOC_IMPL).
