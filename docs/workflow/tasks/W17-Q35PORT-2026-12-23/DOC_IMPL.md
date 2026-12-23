# DOC_IMPL

- math: блок 32 значения: d = fp16(amax/448), код = E4M3(v/d); x' = kv_fp8_to_f32(код) * d (как kv_fp8.hpp).
- code_map: q36_engine.cu — KvType::KV_FP8=58; kv_block_bytes/kv_head_bytes/kv_code_step (34/16/32);
  kv_store<KV_FP8>, kv_load<KV_FP8>; k_attn_prep switch; kv_dot/kv_vec switch; k_kv_f16_kv switch;
  kv_of (CLI --kv fp8).
- algorithm_argumentation: E4M3 даёт 8-битный класс KV (34 Б/блок = q8_0) — тот же выбор, что fp8-микс
  qwen4 (STRATA_Q4_KV_MIX) и KV-микс nemotron (STRATA_NEMO_KV_MIX); opt-in, чтобы не менять дефолт q4_0.
- algorithm_diagram: algorithm-flow.mmd
