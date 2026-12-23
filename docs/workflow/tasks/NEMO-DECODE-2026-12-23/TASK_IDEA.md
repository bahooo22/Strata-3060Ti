# TASK_IDEA NEMO-DECODE-2026-12-23

- goal: волна W-NEMO-DECODE — поднять декод nemotron (ThinkingCap-Nemotron-3.5-Lightning-30B-A3B, IQ4_XS,
  окно 200k) до tg 30-60 при pp 1000-1200 на 8 ГБ VRAM (3060 Ti): реализовать nextn (MTP) блок и draft-путь
  по GGUF, второй эшелон экспертов в pinned RAM, не терять слоты при resize_batch, LFU-политику слотов и
  h_cache, профиль фаз MoE-слоя и лог маршрутов.
- idea_algorithm:
  - as-is: декод nemotron 85-90 мс/токен на 200k (SPARSE=32, 787-794 слота): moe 70-75 (gate+route+sync ~2.0;
    hit mmvq 3-8; misses 68-122; shared 2.5), mamba 6.8, attn 4.0, head+embed ~4; слоты VRAM — LRU без
    pinned-эшелона; каждый промах ~1.05-1.1 мс (memcpy mmap->pinned 4 потока ~0.6 + H2D 0.49 при PCIe
    10.9 ГБ/с); resize_batch(64) после префила сбрасывал slot_map — горячие эксперты префила терялись.
  - to-be:
    (1) nextn (MTP): биндинг блока n_trunk (attn + MoE + post_attention_norm + nextn.eh_proj/enorm/hnorm/
        shared_head_norm; gate блока 52 в GGUF BF16 -> upload_f32_any), nextn_draft (concat[enorm(emb),
        hnorm(h)] -> eh_proj -> attn-половина по 1-токенному fp16 KV пути -> post_norm -> moe() ->
        shared_head_norm -> head -> argmax), хук STRATA_NEMO_MTP_TEST; спекулятивный verify/rollback отложен
        по слову хозяина (согласие draft 4/7; цена окна ~линейна числу токенов при PCIe-боттлнеке).
    (2) h_cache — pinned-RAM кэш целых экспертных блобов (STRATA_NEMO_HCACHE_MB, дефолт 4096 МиБ = 765
        слотов): промах VRAM с копией в h_cache; direct-job без воркеров; hc_pending — проверка событий
        только по списку в полёте; счётчики hc hit/miss.
    (3) resize_batch переносит загруженные слоты в новый пул (D2D, если оба влезают, иначе pinned staging),
        slot_map/slot_key/slot_stamp/n_loaded/tick сохраняются.
    (4) LFU: heat — глобальный счётчик обращений (layer, expert); вытеснение VRAM-слота и h_cache по min heat
        (тай-брейк — LRU-штамп); эпоха слоя (slot_epoch) защищает слоты, занятые ядрами текущего слоя.
    (5) STRATA_NEMOTRON_MOE_PROF (фазы MoE-слоя + счётчики слотов/hc), STRATA_NEMOTRON_ROUTE_LOG (маршруты
        декода), STRATA_NEMOTRON_MEM_PROF (слоты/dense/kv/free после resize).
  - проба/гейт: сборка (ninja) BUILD_RC=0; fast 32k x3 gen_sha da281414... == якорь W1/W11/W14/W15; 4k-тест
    токены совпадают с предыдущим билдом; 160k (163840 ids, max-new 16) и 200k (196158 ids, max-new 20)
    прогоны rc=0 (needle, SPARSE=32, vram-frac 0.96); 16k: SPARSE=32 == dense.
- idea_diagram: idea-flow.mmd
- constraints:
  - qwen4-путь не затронут (правки только в engine/src/nemotron); мёртвый q4lite не трогать;
  - push и удаления — только по явному слову хозяина;
  - якорь fast32k (gen_sha da281414...) не ломать; точность needle не хуже (hit=1).
- expected_effect: tg 30-60 на 200k — достигнуто частично: tg 11-13 -> 12-16 на разнообразном тексте
  (медиана шага 79.91 мс на прогоне build23, 52.0-138.7 мс; на повторах до 18-19 tok/s), pp 1407-1421 без
  регресса (1416.9 на 200k, 1426.3 на 160k). Цена промаха 1.05 -> 0.76-0.97 мс, h_cache hit держится
  10-22/шаг, перенос слотов дал 16 попаданий на первом шаге декода (было 0). Остаток: misses 60-75% шага
  (40-60 промахов x 5.35 МиБ по PCIe) — слоты 787 из 2944 пар (8 ГБ VRAM), без VRAM на 15.7 ГиБ всех
  экспертов или спекуляции tg 30+ не снимается; зафиксировано как остаток.
- base_sha: `151856434fc9617e7ec1b5a1cb7d765a5ed29a79`
- branch: `task/W13-UPSTREAM-2026-12-23`

- оптимизации после приёмки (24.12, build25/build26):
  (i) h_cache по умолчанию 6144 МиБ (1147 слотов; f1d02def7), STRATA_NEMOTRON_MEM_PROF: «прочие 1.2 ГиБ» —
      контекст CUDA/WDDM до аллокаций (1171 МиБ), не освобождается;
  (ii) KV-микс fp8 (STRATA_NEMO_KV_MIX, грамматика qwen4 STRATA_Q4_KV_MIX: fp8 | fp8@0-4,fp16@5; f42929d5a):
      E4M3 + fp16 scale на (позицию, kv-голову); 1176 -> 588 МиБ на 200k, +104 слота (891); 32k/4k bit-exact
      с fp16; 200k: шаг медиана 69.85 мс (mean 76.11).
