# IMPL_PLAN

- implementation_algorithm: декод nemotron (engine/src/nemotron/gpu) получает четыре слоя изменений, все в
  рамках существующих файлов каталога:
  (1) nextn (MTP) блок: weights/weights.cpp|hpp биндят блок n_trunk (attn, MoE, post_attention_norm,
      nextn.eh_proj [2e,e], nextn.enorm/hnorm/shared_head_norm) при g.nextn == 1; init.cu загружает слой
      layers[n_trunk] (gate блока 52 в GGUF BF16 -> upload_f32_any) и scratch d_n_*; decode.cu
      Impl::nextn_draft: dequant embed -> enorm/hnorm -> join [e,h] -> q8_1 -> mmvq eh_proj -> attn-половина
      (rmsnorm -> q/k/v mmvq -> k_kv_store -> k_attn_scores/softmax/out на 1 позицию -> ao -> add) ->
      post_norm -> moe(n_trunk) -> shared_head_norm -> head -> argmax; cli/main.cpp: STRATA_NEMO_MTP_TEST
      считает согласие draft с фактическим следующим токеном; d_hidden_last (последний residual trunk)
      ставится в step()/step_many() и восстанавливается в batch_set из x_.
  (2) pinned-RAM кэш экспертов (stage.cu): h_cache (STRATA_NEMO_HCACHE_MB, дефолт 4096 МиБ; при отказе
      cudaHostAlloc размер после деления пополам), hc_map/hc_key/hc_stamp/hc_used/hc_ev/hc_pending;
      hc_acquire: hit -> ++stamp; miss -> свободный буфер или жертва по min heat (тай-брейк штамп) среди не
      in-flight (only hc_pending probed with cudaEventQuery); slot_publish: hit -> direct job (воркеры
      пропускают), miss -> сегменты up/down по kCopyWorkers/2; slot_finish/slot_arm: H2D из h_cache,
      hc_ev+slot_ev, st wait.
  (3) resize_batch (init.cu batch_set): старый пул слотов не бросается: keep_n = min(n_slots, old_loaded);
      при free_b >= new_bytes + reserve — новый cudaMalloc рядом + D2D; иначе pinned staging host
      (D2H -> free -> malloc -> H2D); slot_map/slot_key/slot_stamp/slot_epochs/n_loaded/tick переносятся.
  (4) LFU (stage.cu + internal.hpp): heat[il*n_expert+ex] (++ в slot_reserve на каждый запрос); вытеснение
      VRAM-слота: min heat среди слотов с slot_epochs != slot_epoch (эпоха инкрементится в moe()/moe_batch/
      moe_batch_old), fallback на всех при n_slots <= ширины слоя; tie -> min slot_stamp (LRU). Профиль:
      STRATA_NEMOTRON_MOE_PROF (фазы + slots hit/miss + pinned hit/miss), STRATA_NEMOTRON_ROUTE_LOG,
      STRATA_NEMOTRON_MEM_PROF.
- algorithm_spec: algorithm.json
- algorithm_diagram: algorithm-flow.mmd
- code_parts:
  - engine/src/nemotron/weights/weights.hpp|.cpp (+43/-?): биндинг nextn-тензоров;
  - engine/src/nemotron/gpu/internal.hpp: поля Layer/Impl (nextn scratch, h_cache, hc_pending, heat, эпоха);
  - engine/src/nemotron/gpu/init.cu: загрузка nextn, h_cache alloc, heat/slot_epochs, batch_set carry, MEM_PROF;
  - engine/src/nemotron/gpu/stage.cu: hc_acquire/segment cycle/LFU/эпоха;
  - engine/src/nemotron/gpu/decode.cu: nextn_draft, ++slot_epoch, MOE_PROF счётчики, ROUTE_LOG;
  - engine/src/nemotron/gpu/prefill_moe.cu: ++slot_epoch;
  - engine/src/nemotron/gpu/gpu.hpp: has_nextn()/nextn_draft();
  - engine/src/nemotron/cli/main.cpp: STRATA_NEMO_MTP_TEST.
- delegation: все роли (A/H/N) в одном сеансе по разрешению хозяина; independent=false, reviewer=self
  (workflow.py: reviewer = participants[N] != codeAuthor = participants[H]).
- risks:
  - h_cache > 6 ГиБ на 32 ГБ RAM при 17-ГиБ модели вызывает свопинг (замер 12288 МиБ: gen[0] mamba 71 мс,
    miss 1.5-3.7 мс) — дефолт 4096 МиБ оставлен; 6144 проверено (без свопа).
  - 8 воркеров копирования: на 200k один прогон дал другой первый токен (104363 вместо 11); гонка не
    локализована, выигрыш ~5% — откат на 4 (kCopyWorkers = 4).
  - 200k SPARSE=32: первый токен «на волоске» (<|im_end|> vs ' lantern'); dense-прогон (SPARSE=0) даёт
    104363 ...; обе последовательности содержат код (needle hit=1); сравнение токенов на 200k SPARSE
    ненадёжно, детерминизм проверяется 4k-тестом и fast32k.
  - LFU без эпохи мог вытеснить слот, только что занятый в этом же слое (hit с малым heat) — эпоха введена.

- оптимизации (24.12): h_cache 6144 (init.cu) и MEM_PROF-точки init; STRATA_NEMO_KV_MIX (init.cu разбор и
  пулы; kernels_attn.cuh kv8_quant/k_kv_store8/k_kv_store8_b/k_pack_kv8; fa.cuh Args.K8/V8/KSc/VSc и fp8-загрузка
  K/V; decode.cu attn() выбор пула; prefill_layers.cu attn_batch).
