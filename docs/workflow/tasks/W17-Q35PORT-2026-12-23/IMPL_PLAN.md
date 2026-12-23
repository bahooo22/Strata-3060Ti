# IMPL_PLAN

- implementation_algorithm: в q36_engine.cu добавлен KV-формат KV_FP8=58 (E4M3): блок 34 Б как у q8_0
  (8 x fp16 scale, 32 кода); kv_store<KV_FP8>/kv_load<KV_FP8> через strata::kernels::kv_fp8_from_f32/
  kv_fp8_to_f32 (strata/kernels/kv_fp8.hpp); case KV_FP8 в k_attn_prep, kv_dot/kv_vec switch, k_kv_f16_kv;
  kv_of: «fp8»/«fp8_e4m3»/«e4m3» -> KV_FP8; дефолты не тронуты (q4_0/F32).
- algorithm_spec: algorithm.json
- algorithm_diagram: algorithm-flow.mmd
- code_parts: engine/src/qwen35/q36_engine.cu (+27/-2).
- delegation: A+H+N в одном сеансе (independent=false, reviewer=self, owner-approved).
- risks: FDEC-путь только для KV_Q8/KV_Q4 (fp8 идёт split-K; fdec-арм при fp8 пишет предупреждение);
  FA/GEMM-путь через k_kv_f16_kv<KV_FP8>.
