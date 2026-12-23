# TASK_IDEA W17-Q35PORT-2026-12-23

- goal: волна W17 «Q35-PORT» (решение хозяина 23.12): перенести в движок qwen35moe (strata-q36.exe, KAT-Coder)
  все улучшения из qwen4 и nemotron; KAT в сетке GRID-RERUN не прогоняется.
- idea_algorithm:
  - as-is: у qwen35moe (q36_engine.cu, 6091 строк) уже есть собственные аналоги: MTP (--mtp), reuse/sessions
    (--batch), expert cache и pinned host memory (STRATA_Q36_EXPERT_CACHE_MB, «37 of 41 layers pinned»),
    профиль (STRATA_Q36_PROFILE), F16LO (W12 — q36_fa.cuh), FDEC (TC decode для KV_Q8/Q4), форматы KV:
    KV_F32/Q8/Q4/Q5/Q51 (--kv-type).
  - gap: из qwen4 (STRATA_Q4_KV_MIX, fp8-микс) и nemotron (STRATA_NEMO_KV_MIX, KV-микс fp8) в q36 не хватало
    fp8-KV.
  - to-be: KV_FP8 (E4M3, блок 34 Б как q8_0: 8 x fp16 scale + коды) — kv_store/kv_load/kv_dot/kv_vec,
    case KV_FP8 в k_attn_prep, switch kv_dot/kv_vec, k_kv_f16_kv (декавант в k16/v16 для GEMM/FA-пути);
    CLI --kv-type/--kv fp8 (opt-in, дефолты не тронуты).
  - проба/гейт: build RC=0; KAT-Coder 32k (max-new 16): --kv q4_0 3/3 gen_sha 5bdc04e8…; --kv fp8 == q4_0
    (16 токенов бит-в-бит).
- idea_diagram: idea-flow.mmd
- constraints: дефолтный путь (q4_0) не изменён (KV_FP8 только по --kv fp8); push и CLEANUP — по слову хозяина.
- expected_effect: strata-q36.exe получил --kv fp8 — тот же класс точного 8-битного KV, что у qwen4 и nemotron.
- base_sha: `e7862a0ff2077bde54a42f3d27eecf8ac9573073`
- branch: `task/W17-Q35PORT-2026-12-23`
