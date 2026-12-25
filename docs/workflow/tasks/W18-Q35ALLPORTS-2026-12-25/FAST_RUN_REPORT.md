# FAST_RUN_REPORT

- window: 32k
- runs: 6 (3 baseline + 3 candidate), каждый повтор - отдельный запуск процесса
- hardware: NVIDIA GeForce RTX 3060 Ti 8 GiB, Windows 11 22631, CUDA 13.3 (`F:/CUDA/cuda-13.3`),
  CPU-пул экспертов 4 потока, RAM узкая (host memory 115..290 MiB available на момент пининга)
- model: `D:/Strata/models/katcoder/KAT-Coder-V2.5-Dev-35B-A3B-MTP-ABLITERATED.i1-IQ4_XS.gguf`
  (35B-A3B, 41 слой), промпт - 32000 id (`glm/2026-12-20_session/w1-lcm/prompt32k.txt`)
- build: `F:/tmp/build-w18/strata-q36.exe`, sha256
  `091c45883f938491dac0237aebbe21a3e1b9950ff532885c0013ee254a5efd81` (сборка 25.12 08:21,
  ветка `task/W18-Q35ALLPORTS-2026-12-25` @ 9109df6d6)
- build_flags: `--serve --max-context 32768 --fa all --mtp 0 --kv-type <q4_0|fp8> [--fdec 1]
  --chunk 128 --batch 1 --prefill 2048 --super-chunk 8 --att-mb 256 --vram-reserve-mib 512`,
  stdin `GEN 64 deterministic=1 <ids>`; команда целиком - `glm/scripts/w18_q36_fdec_run.py`
- median: decode 20.3 -> 21.9 tok/s; prefill 1455.1 -> 1456.3 tok/s
- spread: decode базиса 20.2..20.9 (3.5 %), кандидата 21.8..22.8 (4.6 %); prefill у обеих сторон
  в полосе 1450.7..1457.3 (0.5 %)
- sanity_threshold: три условия, все выполнены - (а) генерация кандидата побитово равна генерации
  базиса (`gen_sha256` = `435b2f5207c66a1dc2a4b22ad435755f9db593938719fd8a05094664cafa4fce` во всех
  шести записях), (б) stderr содержит `fdec armed: decode (T <= 4) on KV_FP8` в каждом кандидатном
  прогоне, иначе равенство id было бы тривиальным, (в) decode не ниже базиса
- delta_vs_32k_baseline: decode +7.9 %, prefill +0.08 % (в пределах разброса, то есть не изменён)

## Дополнительно к гейту

- Якорь W17 (`5bdc04e8c19cd013d29770efc25ad06ae9ad354af7e0c7458f22ea5b4a48362d`, 16 токенов)
  подтверждён отдельными прогонами той же сборки: `accept.jsonl` и `full.jsonl`, 11 записей,
  `fp8 --fdec 1` == `fp8 --fdec 0` == `q4_0` == якорь; `STRATA_Q36_REBALANCE_PARTIAL=1` бит не меняет.
- `STRATA_Q36_FDEC_CHECK=1`: 320 строк проверки - по 160 на прогон (10 attention-слоёв 3..39 x 16
  шагов генерации, `T=1`); худший `max_abs` 0.003943 на слое 39, худший `cos` 1.000000 при формате
  `%.6f`, то есть направление совпадает лучше 5e-7. Маршрут FP8 сходится с эталонным split-K путём
  (`g4/measure-summary.json`; пересъёмка численности из сохранённых stderr-логов -
  `glm/scripts/w18_check_resweep.py`, результат `g4/check-resweep.json`).
- Перенос pinned-headroom наблюдаемо работает на этом же стенде: 417796 KiB буфер отвергается ОС,
  headroom возвращается, аллокация повторяется и загрузка доходит до READY
  (`g4/headroom-findings.md`).

Записи: `glm/2026-12-25_session/w18-q35-ports/g4/fast32k.jsonl` + пары
`fast32k.<tag>.{stdout,stderr}.log`; сводка `g4/metrics.json` (окно 32k, decision `pass`).
