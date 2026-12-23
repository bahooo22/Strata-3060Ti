# UPSTREAM_PR_CHECK SERVE-BATCH-2026-12-23

- requirements_checked:
  - Область: W15 SERVE-BATCH — `engine/src/nemotron/serve/serve.cpp` (+3/-2): constexpr kServePromptBatch = 1024
    рядом с GpuForward fw; fw.set_batch_cap(kServePromptBatch); цикл полного перечита
    bn = std::min<size_t>((size_t) kServePromptBatch, prompt.size() - i). Ветка task/SERVE-BATCH-2026-12-23,
    база 66d240b46 (main после W10 CLEANUP).
  - Нейтральность дефолта: дефолтный (не-serve) путь не меняется — bn только в --serve полном перечите;
    путь resume W14 (try_resume_chat/save_chat_slot/invalidate_reuse) не тронут (цикл стартует с i = reused).
    Эмпирически: fast32k 3/3 bit-exact (gen_sha da281414… == якорь W11/W14); serve-проба 8000 ids
    gen-ids OFF==ON [1319,1115,1041,1319,1115,1041,1319,1115]; DONE 8 8000 ... length оба.
  - Замеры: OFF (W9-exe, bn=8) gen1 339.1 s / prompt_ms 339092.7; ON (bn=1024) gen1 23.41 s / prompt_ms
    23409.5 — 14.5x; ON 32000 ids prompt_ms 97763.5 (97.8 s).
  - Сборка: F:/tmp/build-w15-sb (STRATA_GEOMETRY=q4_lite, STRATA_BUILD_NEMOTRON=ON, CUDA sm_86):
    W15_CFG_RC=0, W15_STRATA_RC=0.
  - Full-окна: paid-исключение — «full not run: default path unchanged» (W15 не трогает дефолтный путь);
    decision progress на 160k/200k.
- result: pass
