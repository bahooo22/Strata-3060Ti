# MIGRATION-MANIFEST: пост-мерж волна SPR

Манифест `engine/src/kernels/cuda/MIGRATION-MANIFEST.json` покрывает 9 монолитов каталога
`engine/src/kernels/cuda` (170 частей). SPR-волна трогает только `engine/src/qwen35`,
`engine/src/program` и `engine/src/nemotron` — в покрытие манифеста они не входят, поэтому
новых частей/спанов нет и манифест не перегенерируется.

Проверка `verify_drift.py` на дереве волны: `VERIFY DRIFT: 246 ok, 1 drift/missing, 247 parts total`.
Единственный дрейф — `engine/src/kernels/cuda/iq/i8_expert_base.cuh` (split e6d91f51c) —
предсуществующий, волной не затронут (`git diff d258ce8ad^ d258ce8ad -- <файл>` пуст).

`engine/src/nemotron/LAYOUT.md` обновлён: `feature_map.cuh` внесён в строку `gpu/`.
