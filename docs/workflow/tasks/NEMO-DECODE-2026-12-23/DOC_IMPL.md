# DOC_IMPL

- math: вытеснение слота VRAM и буфера h_cache ранжируется глобальным счётчиком обращений
  heat[il*n_expert+ex] (++ на каждом slot_reserve): жертва = argmin heat среди резидентных (tie-break:
  argmin slot_stamp/hc_stamp — LRU). Эпоха слоя: слот с slot_epochs[s] == slot_epoch (зарезервирован или
  hit в текущем слое) не жертва, пока существует слот с epoch != slot_epoch; иначе (n_slots <= ширины слоя)
  fallback на всех. Цена промаха: direct (h_cache hit) = H2D 5.35 МиБ ~0.49 мс (PCIe 10.9 ГБ/с); miss =
  memcpy mmap->pinned 4 потока ~0.6 мс + H2D. nextn: s = W_eh [enorm(e_t), hnorm(h_t)], attn-половина на
  1 позицию (softmax из одного score = v), затем moe(n_trunk) и shared_head_norm -> head.
- code_map:
  - weights/weights.cpp bind_weights: блок n_trunk (g.nextn == 1) — want(...) для attn_q/k/v/output,
    ffn_gate_inp, exp_probs_b, ffn_up/down_exps, ffn_up/down_shexp, post_attention_norm, nextn.eh_proj
    {2e, e}, nextn.enorm/hnorm/shared_head_norm;
  - gpu/init.cu: init — слои n_trunk + has_nextn, scratch d_n_*, h_cache cudaHostAlloc (halving), heat,
    slot_epochs; batch_set — carry слотов, MEM_PROF;
  - gpu/stage.cu: slot_reserve (heat/эпоха/жертва), hc_acquire (hc_pending, min heat жертва),
    slot_publish (сегменты kCopyWorkers/2), slot_finish/slot_arm (H2D, hc_ev+slot_ev, hc_pending);
  - gpu/decode.cu: moe() — ++slot_epoch, MOE_PROF (счётчики slots hit/miss, pinned hit/miss), ROUTE_LOG;
    nextn_draft(); d_hidden_last в step()/step_many(); reset();
  - gpu/prefill_moe.cu: ++slot_epoch (moe_batch, moe_batch_old);
  - gpu/gpu.hpp: has_nextn(), nextn_draft(); cli/main.cpp: STRATA_NEMO_MTP_TEST.
- algorithm_argumentation: LRU-787 на 200k даёт 58.9% попаданий (симуляция по route200k.log), LFU-787 —
  63.7%, статический топ-787 по частоте всего прогона — 84.6%; активный набор 1429 пар из 2944 — шире
  787 слотов, поэтому heat-политика и second-tier h_cache с тем же рангом согласуют уровни. Эпоха нужна,
  т.к. hit этого же слоя может иметь меньший heat, чем средний резидент, и LFU без защиты вытеснил бы
  слот, данные которого ещё читают поставленные в очередь ядра mmvq. Перенос слотов при resize(64) даёт
  старт декода с прогретыми экспертами префила (16 попаданий на первом шаге против 0).
- algorithm_diagram: algorithm-flow.mmd

- KV-микс fp8 (STRATA_NEMO_KV_MIX): план по attention-слоям (0..5), грамматика qwen4; E4M3: scale = fp16(amax/448)
  на (позицию, kv-голову), код = kv_fp8_from_f32(x/scale); fp8-слоты в d_kc8/d_vc8/d_ksc/d_vsc (kv8_ord), fp16 —
  в d_kc/d_vc (kv16_ord); декод-внимание (fa.cuh) читает E4M3 + scale и деквантует в half на лету; префил
  упаковывает fp8->fp16 в d_kpack (k_pack_kv8) и идёт прежним fa-путём.
