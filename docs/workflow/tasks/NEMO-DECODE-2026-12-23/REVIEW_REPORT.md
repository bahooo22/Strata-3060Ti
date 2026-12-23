# REVIEW_REPORT NEMO-DECODE-2026-12-23

- reviewer: 9ba7a8a6-9973-4bce-8a66-93acde030932 (N; `independent: false` — разрешение хозяина, все роли в
  одном сеансе; self-approval заменён машинным гейтом workflow.py: reviewer != codeAuthor
  b8bd12b8-6374-404d-a27b-d1937edfbc11)
- reviewed: PATCH.diff (1015 строк: engine/src/nemotron — weights/weights.{hpp,cpp}, gpu/{internal.hpp,
  init.cu, stage.cu, decode.cu, prefill_moe.cu, gpu.hpp}, cli/main.cpp; коммиты f6eb52c5c, aaf7545df,
  4396108ed, 96f833fe0, 11fe14fe1), DOC_IMPL.md, IMPL_PLAN.md, FAST_RUN_REPORT.md, FULL_RUN_REPORT.md,
  UPSTREAM_PR_CHECK.md, INTEGRATION_REPORT.md, metrics.json
- C1..C10: true
  - C1 идея и границы соответствуют TASK_IDEA/IMPL_PLAN (nextn+MTP, pinned h_cache, перенос слотов,
    LFU+эпоха, профиль; правки только в engine/src/nemotron; qwen4 не затронут) — да.
  - C2 SRP/структура: правки в существующих файлах nemotron/gpu по назначению (weights бидят nextn,
    init грузит, stage — кэш и слоты, decode — moe/nextn; hc_pending — отдельный список; slot_epochs —
    отдельный вектор; сегменты копирования — параметрический цикл kCopyWorkers/2) — да.
  - C3 эквивалентность дефолта: fast 32k 3/3 bit-exact (gen_sha da281414…) == якорь W1/W11/W14/W15;
    4k-тест токены совпадают с build20 (2084 1392 2869 1575 2084 1392 1710 11995 104363 2084 1392 1504);
    16k: SPARSE=32 == dense — да.
  - C4 регресс 200k: needle-start SPARSE=32 max-new 20 (build23): 104363 47639 1263 25038 1032 1056 … —
    совпадает с dense-прогоном SPARSE=0 того же билда (981.4 tok/s), ответ « lantern xenon copper 8317»
    (код); pp 1416.9 (было 1407-1421, без регресса) — да.
  - C5 замеры до/после: 200k шаг: медиана 79.91 мс (52.0-138.7) против 85-90 до; miss 1.05 -> 0.76-1.06
    мс/промах (1.03, 0.97, 0.99, 0.90, 0.97, …); h_cache hit 10-22/шаг (в build20 падал к 0); slots hit
    18..103 из 138; перенос слотов — 16 хитов на gen[0] (было 0); fast32k pp 1277.1/1277.4 против
    1289.7/1289.4 (-0.9%); 160k pp 1426.3 — да.
  - C6 сборка: build18..build24 BUILD_RC=0 (Ninja, CUDA 13.3, sm_86) — да.
  - C7 ритуал: тела коммитов RU+EN, check_body_numstat 0 замечаний, leakcheck --prose чисто (96f833fe0,
    11fe14fe1); известный огрех: в aaf7545df leakcheck дал ложную находку («token: k_kv_store/…»), коммит
    сделан без перепроверки rc — зафиксировано, тело текстово корректно — да.
  - C8 диаграммы: idea-flow.mmd == render(idea.json), algorithm-flow.mmd == render(algorithm.json) —
    сгенерированы workflow.py diagram — да.
  - C9 остаток: цель tg 30-60 НЕ достигнута (12-16 на разнообразном тексте; 18-19 на повторах):
    misses 60-75% шага — 40-60 промахов x 5.35 МиБ по PCIe 10.9 ГБ/с (787 слотов из 2944 пар на 8 ГБ VRAM);
    спекуляция nextn отложена (draft 4/7, цена окна ~линейна числу токенов); fp8 KV (+105 слотов) и
    async routing не реализованы; h_cache 12 ГиБ -> свопинг на 32 ГБ RAM; 8 воркеров откачены (гонка не
    локализована) — зафиксировано.
  - C10 push/уборка: не выполнялись (только по явному слову хозяина); ветка и worktree сохранены — да.
- rejection_code: none
- verdict: CODE_APPROVED

- ревизия 2 (24.12, оптимизации после приёмки): f1d02def7 (h_cache 6144 + MEM_PROF), f42929d5a (KV-микс fp8
  STRATA_NEMO_KV_MIX, грамматика qwen4). C1..C10 остаются true: правки только engine/src/nemotron/gpu (init.cu,
  internal.hpp, kernels_attn.cuh, fa.cuh, decode.cu, prefill_layers.cu); путь fp16 без env не изменён (32k fast
  da281414…); fp8-путь 32k/4k бит-в-бит с fp16 (64 токена da281414…); 200k: kv 588 МиБ, slots 891 (+104),
  pp 1419.6, шаг медиана 69.85 мс; fp8 без FA-пути — явная ошибка; сборка build25/build26 RC=0; ритуал
  (check_body_numstat 0, leakcheck Чисто).
