# IMPL_PLAN

- implementation_algorithm:
  (1) qwen35 (engine/src/qwen35/q36_engine.cu):
    a. includes: `"q36_block_stats_adapter.hpp"` + `"strata/core/scorer_indexer.hpp"` рядом с локальными q36-includes (:40-41).
    b. поля Engine рядом с `std::vector<Hy> hy;` (:1965): `std::vector<std::vector<double>> scorer_scores;` (зеркало per-layer routing-счётов), `std::unique_ptr<strata::core::ScorerIndexer> scorer_idx;`, `bool scorer_gate = false;` (env latch один раз, прецедент q4_elastic.cu:745-757).
    c. file-static `const std::vector<Hy>* g_score_hy = nullptr;` (file scope, виден и из экспорта после anon-ns).
    d. init: после `E.hy.resize(all.size())` (:4804) в той же функции — latch: `if (!scorer_gate && getenv("STRATA_Q36_SCORER_INDEXER") && strcmp(getenv(...), "1") == 0)` → `g_score_hy = &hy;` зеркало resized (hy.size() × ne, ne = m->g.n_expert); `Qwen35StatsProvider(&scorer_scores, hy.size(), ne)`; `ScorerIndexer` + `attach(prov, hy.size(), ne, ctx)` (ctx из конфигурации --max-context, 0 если недоступен); fprintf(stderr) один раз «[q36] scorer indexer attached (env gate; without weights -> 0.5/FIFO)».
    e. синхронизация зеркала: на входе eviction/rebalance-цикла (:4070, перед `std::sort(order..., H.score[a] > H.score[b])`) — `if (scorer_idx)` скопировать hy[li].score → scorer_scores[li]; O(layers×ne) на раунд, только при ON.
    f. экспорт после закрытия anon-ns (:5688, перед `int strata::qwen35::run(...)` :5690): `namespace strata::qwen35 { bool fill_score_snapshot(std::vector<std::vector<double>>& out); }` — реализация копирует из g_score_hy, false если не зарегистрировано; объявление в include/strata/qwen35/engine.hpp (публичное лицо для server-level потребителя, NOTE адаптера :7-8 закрыта).
  (2) inkling2:
    a. ink_hybrid.cuh, поля рядом с `d_stat` (:1592): `unsigned long long* d_stat_keys = nullptr; // [n_layers*kInkExperts*2] per-key sel/miss pairs`; `std::vector<uint64_t> h_stat_keys;` (host-зеркало batched-пути M 2..16); `bool stat_keys_on = false;`.
    b. init (:2207-2208, РЯДОМ с d_stat, ДО graph capture): env `STRATA_INK_SCORER_INDEXER` строгое =="1" → `stat_keys_on = true;` `d_stat_keys = dalloc<unsigned long long>(n_layers * kInkExperts * 2);` + memset 0; `h_stat_keys.assign(n_layers * kInkExperts * 2, 0);`.
    c. k_ink_doorbell_ring (:1282): новый параметр `unsigned long long* __restrict__ stat_keys`; в loop topk_idx (tid==0, :1317-1327) после `if (use_cnt) use_cnt[key] += 1.0f;` → `if (stat_keys) ++stat_keys[(size_t)key * 2];`, в ветке `experts[e].tier == 2` → `if (stat_keys) ++stat_keys[(size_t)key * 2 + 1];` (однопоточная запись tid==0, atomicAdd не нужен).
    d. k_ink_stage_plan (:1391): новый параметр тот же тип; после `if (use_cnt) atomicAdd(&use_cnt[key], 1.0f);` и вычисления miss (:1410-1412) → `if (stat_keys) { atomicAdd(&stat_keys[(size_t)key * 2], 1ULL); if (miss) atomicAdd(&stat_keys[(size_t)key * 2 + 1], 1ULL); }`.
    e. места запуска: :2988-2989 (k_ink_stage_plan) и :2995-2999 (k_ink_doorbell_ring) — добавить `hyb.d_stat_keys` аргументом после `hyb.d_stat` (при OFF = nullptr).
    f. batch host-путь (:3038-3050): после `++hyb.stat_selections;` → `if (hyb.stat_keys_on) ++hyb.h_stat_keys[(size_t)key * 2];`, после `++hyb.stat_misses;` → `if (hyb.stat_keys_on) ++hyb.h_stat_keys[(size_t)key * 2 + 1];`.
    g. stats_per_key: новый метод рядом с stats_total (:1644-1652): `void stats_per_key(std::vector<uint64_t>& out)` — D2H-копия d_stat_keys во временный буфер + почленное сложение с h_stat_keys; при nullptr d_stat_keys → out = h_stat_keys.
    h. сброс ink_runner.cuh:7514 (рядом с memset d_stat): `if (h.d_stat_keys) cudaMemsetAsync(h.d_stat_keys, 0, n_layers*n_experts*2*sizeof(ull), st);` + `std::fill(h.h_stat_keys.begin(), h.h_stat_keys.end(), 0);` (рядом с fill h_use_batch :7516).
    i. free :2892 (список fr()): добавить `fr(d_stat_keys);`.
    j. ink_cuda_backend.cu: поля Backend `std::vector<uint64_t> stat_sel_keys_, stat_miss_keys_;` + latch-флаг; в stats() (:411-428, рядом с `model_.hybrid.stats_total(...)` :426) при ON — `model_.hybrid.stats_per_key(...)` с разделением на два вектора (latch-флаг: attach один раз; поля mutable либо attach в конце init()).
  (3) ink2_block_stats_adapter.hpp: per-key режим — добавочные поля `const std::vector<uint64_t>* per_key_sel = nullptr; const std::vector<uint64_t>* per_key_miss = nullptr;` + конструктор (sel, miss, layers, experts); get_stats: при per_key_sel != nullptr → hits = (*per_key_sel)[key], misses = (*per_key_miss)[key], heat = 0, last_used = 0; агрегатный режим и существующий конструктор НЕ меняются (тест ink2_block_stats_adapter_test остаётся зелёным без правок).
  (4) прочие бэкенды (hy4flash/ling32/nemochonk): без изменений — равномерное распределение (принятый остаток S3).
  (5) Тесты адаптеров не трогаем (SRP): существующие q36/ink2-тесты компилируются и проходят как есть; новых тестов в этой волне нет (per-key режим закрыт smoke-прогоном и build-гейтами).
- algorithm_spec: algorithm.json
- algorithm_diagram: algorithm-flow.mmd
- code_parts:
  - engine/src/qwen35/q36_engine.cu — includes, поля Engine, env-latch init, зеркало + attach, sync на входе eviction, экспорт fill_score_snapshot после :5688 (~60 строк)
  - engine/include/strata/qwen35/engine.hpp — объявление fill_score_snapshot (~6 строк)
  - engine/src/inkling2/cuda/ink_hybrid.cuh — поля, аллокация до graph capture, два ядра (параметр + записи), два места запуска, batch-путь, stats_per_key, free (~50 строк)
  - engine/src/inkling2/cuda/ink_runner.cuh — сброс d_stat_keys + h_stat_keys (~3 строки)
  - engine/src/inkling2/cuda/ink_cuda_backend.cu — per-key векторы, attach provider+indexer под env, вызов stats_per_key (~30 строк)
  - engine/src/inkling2/ink2_block_stats_adapter.hpp — per-key режим адаптера (~20 строк)
  - итого ~150-200 строк (план :118 «~150-250 строк»)
- delegation: нет — paid-режим, один сеанс (A+H+N), субагенты запрещены (independent=false по разрешению хозяина, прецедент W11/W14).
- risks:
  - изменение сигнатур kernel-ядер при graph capture: ошибка → compile-time (build-гейт); при OFF передаётся nullptr, ядра защищены `if (stat_keys)` — дефолтный путь не тронут.
  - atomicAdd в k_ink_stage_plan: 32 потока на ядро, конкуренция за атомарные слоты низкая; при OFF записей нет вовсе — нулевой оверхед.
  - устаревание зеркала q36 при изменениях score вне eviction-входа: приемлемо для plumbing (без весов скорер даёт 0.5 независимо от heat).
  - stats_per_key D2H на каждый stats()-снимок: только при ON (гейт), вне дефолта.
  - VRAM d_stat_keys при ON: n_layers×128×2×8 ≈ 64-96 КиБ — пренебрежимо.
  - stats() в Backend const: mutable-latch или attach в init() — выбрать по коду при реализации.
  - байт-идентичность дефолта: гейт fast 32k ≥3 прогонов + пустое ON-плечо (без весов все 0.5).
- build/test gates: ninja strata-q36 (cuda-compile q36_engine.cu), ninja strata (cuda-compile inkling2), ctest q36_block_stats_adapter_test + ink2_block_stats_adapter_test, cmake-cpu; fast 32k KAT-Coder identity ≥3; smoke-прогон KAT-Coder (strata-q36.exe); hip-гейт не требуется (обе области — cuda-only).