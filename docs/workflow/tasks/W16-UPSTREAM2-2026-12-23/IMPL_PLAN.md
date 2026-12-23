# IMPL_PLAN

- implementation_algorithm: git merge --no-ff --no-commit upstream/main (b931c3063) в ветку
  task/W16-UPSTREAM2-2026-12-23 от 5cfbec88f; конфликты:
  (1) modify/delete (4) — upstream-хунк переносится в нашу часть по тексту (i8_expert.cuh -> iq/i8_expert_base.cuh;
      iq_kernels.cu -> iq/iq_kernels.cu; nemochonk/nc_kernels.cu -> nemochonk/kernels/kernels.cu;
      nemochonk/nc_unit_test.cpp -> nemochonk/tests/unit_test_split_serve.cuh + include в unit_test_core.cuh);
  (2) content ncx (2) — ncx_main.cu / ncx_kernels.cu оставлены нашими include-обёртками (`git checkout --ours`),
      хунки upstream (ev_emb_done/emb_inflight, embed_rows sync/record, cudaEventCreate, reserve_gdp_halo x2,
      cpu_calib) внесены в части: ncx_main_engine_decl.cuh, ncx_main_load.cuh, ncx_main_experts_setup.cuh,
      ncx_main_expert_tier.cuh, ncx_kernels_gdp_topk.cuh (скрипт glm/scripts/w16_ncx_port.py, каждая замена —
      assert count==1, CRLF-aware);
  (3) content web (13) — `git checkout --theirs terminal/serve/web` (upstream-редизайн); наш Images-tab/Animate —
      остаток.
- algorithm_spec: algorithm.json
- algorithm_diagram: algorithm-flow.mmd
- code_parts:
  - engine/src/kernels/cuda/iq/i8_expert_base.cuh (+1/-1), iq/iq_kernels.cu (+4/-3);
  - engine/src/nemochonk/kernels/kernels.cu (+9);
  - engine/src/nemochonk/ncx/ncx_main_engine_decl.cuh (+2), ncx_main_load.cuh (+4/-1), ncx_main_experts_setup.cuh (+4),
    ncx_main_expert_tier.cuh (+9/-3), ncx_kernels_gdp_topk.cuh (+2);
  - engine/src/nemochonk/tests/unit_test_core.cuh (+1), unit_test_split_serve.cuh (+38);
  - terminal/serve/web/* — upstream (13 файлов, theirs);
  - остальной дифф апстрима (246 файлов, +27293 / -3033) принят как есть.
- delegation: все роли (A/H/N) в одном сеансе по разрешению хозяина; independent=false, reviewer=self
  (workflow.py: reviewer = participants[N] != codeAuthor = participants[H]).
- risks:
  - сборка: диск E: заполнен (53 МиБ) -> ptxas «Internal error: writing file»; фикс — TEMP/TMP=F:\tmp\temp и
    -j3 (параллельность по умолчанию давала 0xC0000142 STATUS_DLL_INIT_FAILED на тестовых TU);
  - наш Images-tab/Animate UI не перенесён на upstream-редизайн web (остаток; серверный эндпоинт сохранён);
  - 80 коммитов затронули qwen4-стек (core, prefill) — проверяются full 160k/200k (fp8-микс + reserve 256).
