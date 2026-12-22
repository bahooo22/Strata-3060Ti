# TASK_IDEA SPARSE-NEMO-2026-12-22

- goal: ускорить PP@200k движка nemotron (цель хозяина pp 1000–1200 tok/s, текущее ~910): блочно-разреженный flash-attention в 7 dense-attention слоях префилла — top-k KV-блоков по эвристике + локальное окно + sink-блок; env-гейт STRATA_NEMO_SPARSE, дефолт OFF (байт-идентичный путь).
- idea_algorithm:
  - основа — замер AUDIT-08 (2026-12-20, `audit-1220/GATE_W9_fa_share.txt`): FA-доля PP@200k 31.1%, квадратичная доля (QK+PV) 14.0% в среднем и 24.0% в хвостовых батчах P→200k — гейт «прототип делать».
  - новый файл `engine/src/nemotron/gpu/sparse_fa.cuh` (namespace nemosparse; AGENTS.md #67 — новая логика форка в новых файлах, ядро держит только wiring и вызовы):
    1. `k_pool_kv` — pooled-K по 256-позиционным блокам из уже упакованного `d_kpack` ([kvh][P][HD]): pool[b][kvh][128] = среднее K блока;
    2. `k_block_select` — на row-блок запросов FA-тайла (Qs строк) и KV-голову: score(b) = pooled_q · pooled_k[b] по каузально видимым блокам; top-k (по умолчанию 32) + локальное окно (последние 2 блока) + sink (блок 0); запись отсортированного списка блоков;
    3. `k_fa_prefill_sparse` — тело `k_fa_prefill` (fa.cuh) с циклом слайсов, идущим по списку блоков (блок 256 = 8 слайсов по 32), каузальная маска строк сохраняется.
  - wiring в `attn_batch` (prefill_layers.cu:81-212): STRATA_NEMO_SPARSE (=topk, 0/OFF = плотный путь); активация при P > порога (иначе dense); буферы d_kpool и d_blist в Impl выделяются по требованию; band-путь (STRATA_NEMO_BAND) идёт через тот же attn_batch — гейт покрывает оба.
  - OFF: ноль лончей, ноль изменений пути — байт-идентичность.
- idea_diagram: idea-flow.mmd
- constraints:
  - геометрия nemotron: H=32, HKV=2, HD=128 (nemofa_geometry fa.cuh:510-512); 7 attention-слоёв гибрида (geometry.hpp n_attn_layers), mamba-2 слои не трогаются;
  - качество: ON меняет вывод (приближение by design, greedy-эквивалентности нет) — гейт needle на ThinkingCap; при провале needle — регресс/архив;
  - VRAM: d_kpool ≈ (max_ctx/256)·kvh·128·4 B ≈ 0.8 МиБ на 200k; d_blist ≈ (n/Qs)·kvh·(k+3)·4 B — пренебрежимо; d_kpack/d_vpack уже существуют;
  - сборка — standalone nemotron (strata.exe), прецеденты W11/W14; q4lite и qwen35 не затронуты;
  - decode-путь не меняется — волна только про prefill (TG-ось вне ставки W9).
- expected_effect:
  - PP@200k: сокращение квадратичного хвоста FA (24% хвостовых батчей) до top-k 32 блока ≈ 8192+окно позиций ≈ 4.6% префикса на 200k — ставка плана +2–15% PP; честная оговорка плана: оптимистичный верх ≈ 1046 tok/s, граница 1200 вероятно недостижима без жертвы качеством;
  - TG: без изменений (decode-путь не тронут);
  - риск качества: needle-гейт ThinkingCap — если needle проваливается при выигрыше PP, вердикт по правилу плана (quality-жертва → регресс/архив с записью).
- base_sha: `6a79926cee3658ce8a204b534a1ca0ad1bd4e9cd`
- branch: `task/SPARSE-NEMO-2026-12-22`