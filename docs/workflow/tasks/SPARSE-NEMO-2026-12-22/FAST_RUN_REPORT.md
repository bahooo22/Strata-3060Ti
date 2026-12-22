# FAST_RUN_REPORT — W9 SPARSE-NEMO

- window: 32k
- runs: 6 (off: 3, on: 3; prompt32k.txt 32000 ids, --max-ctx 32768, --max-new 64,
  --vram-frac 0.96, --timing; раннер run_fast32k9.py)
- hardware: RTX 3060 Ti 8 GB (sm_86), CUDA 13.3, Windows 10
- build_flags: F:/tmp/build-sparse-nemo-1222, Release, STRATA_BUILD_NEMOTRON=ON,
  STRATA_GEOMETRY=q4_lite, CUDA_ARCHITECTURES=86, BUILD_RC=0 (build.log хранилища
  сеанса 2026-12-22)
- ON-рука: STRATA_NEMO_SPARSE=32 (topk=32, blist_stride=34)
- median: pp off (тёплые прогоны 2-3) 1290.9 tok/s; pp on 1354.0 tok/s;
  tg обеих рук 50 tok/s (шаг 0.02s, печать движка с точностью 0.01s)
- spread: off тёплые 1290.0–1291.8; on 1353.9–1356.2; off-1 холодный старт
  350.4 tok/s (wall 99.8s против ~30s) — исключён из медианы как артефакт
  прогрева, оставлен в логах
- sanity_threshold: gen_sha256 da2814149402d02a0fc4a998ed145998ac929a591a34e993fc291bad90042e02
  — идентичен во ВСЕХ 6 прогонах и обеих руках; all_rc0=true;
  internal_bitexact=true (каждая рука)
- delta_vs_32k_baseline: +4.9% pp (1290.9 → 1354.0 tok/s тёплые медианы);
  ген-последовательности не изменились
- decision: pass

## Needle-гейт (run_needle9.py, needle9/needle-summary.json)

- промпт 30058 ids: base[:15000] + игла QUADRANT-7742-BLOOM на ~15000 +
  base[15000:30000] + вопрос; --max-ctx 32768, --max-new 64
- off: rc=0, needle_hit=true; on: rc=0, needle_hit=true
- критерий: кодовое слово в детокенизованном гене после нормализации пробелов
  (детокенизатор печатает «QUADRANT-7742- BLOOM» с пробелом внутри)
- ген обеих рук совпадает пословно

## Итог гейта

Скорость: +4.9% pp на 32k при включённом sparse. Качество: ген-последовательности
бит-идентичны на 32k, needle-игла найдена обеими руками. Решение: pass.
Полные окна 160k/200k — следующий шаг (run_full9.py).

## После фикса диспетча k1x64 (коммит 7fc3c564a)

Пробный прогон на дефолтном тайле k4x32 (fast32k-fix/): off x1 rc=0 pp 1272.2,
on x1 rc=0 pp 1343.9; gen_sha256 обеих рук da28141494... — идентичен якорю
сетки выше. Поведение дефолтного пути фиксом не затронуто.