# TASK_IDEA W16-UPSTREAM2-2026-12-23

- goal: волна W16 «UPSTREAM-MERGE-2» — влить обновившийся апстрим Niko1221/Strata (80 коммитов
  715c2c3b1..b931c3063, тег v0.2.41) в форк main (5cfbec88f) перед финальной сеткой GRID-RERUN по
  правилам W13: гибрид (upstream-база + наши дельты), аналитика (MERGE_MATRIX), схемы, workflow, гейты.
- idea_algorithm:
  - as-is: форк на v0.2.40 (W13-мерж 6acdff174), расколы kernels/cuda и nemochonk (ncx/ncsy), движок
    nemotron W-NEMO-DECODE (KV-микс fp8, h_cache 6 ГиБ, LFU+эпоха), qwen4-путь q4_lite.
  - to-be: git fetch upstream (715c2c3b1 -> b931c3063, 80 коммитов); git merge --no-ff --no-commit
    upstream/main -> 19 конфликтов:
    * 4 modify/delete (монолиты, расколотые C-волной): i8_expert.cuh (1 строка, комментарий) -> iq/i8_expert_base.cuh;
      iq_kernels.cu (3 строки, HIP-ветка native_expert_i8_supported) -> iq/iq_kernels.cu;
      nemochonk/nc_kernels.cu (+9, Pascal sm_6x fallback) -> nemochonk/kernels/kernels.cu;
      nemochonk/nc_unit_test.cpp (+40, тесты #11017/#11047) -> tests/unit_test_split_serve.cuh + include.
    * 2 content (ncx): ncx_main.cu, ncx_kernels.cu — наши include-обёртки + 5 хунков в части
      (engine_decl/load/experts_setup/expert_tier + ncx_kernels_gdp_topk); новый ncx_gdp_halo_plan.hpp прилит.
    * 13 content (terminal/serve/web/*): принят upstream-редизайн (8adbe5398 + 8dc4fa600); Images-tab/Animate
      UI форка не перенесён (остаток); серверный /v1/images/animations сохранён.
  - проба/гейт: сборка ninja (-j3, TEMP=F:) BUILD_RC=0; fast 32k nemotron 3/3 gen_sha da281414…; 4k-тест
    совпал; full 160k/200k qwen4 (fp8-микс + reserve 256).
- idea_diagram: idea-flow.mmd
- constraints:
  - наши волны W1-W15/W-NEMO-DECODE не теряются; расколы и LAYOUT сохраняются;
  - push и удаления — по явному слову хозяина.
- expected_effect: форк на upstream v0.2.41 (80 коммитов); 19/19 конфликтов; сборка зелёная; fast 32k и 4k
  бит-в-бит; qwen4 full-окна без регресса.
- base_sha: `5cfbec88fa374c2b624f0d8ff7830da807563a63`
- branch: `task/W16-UPSTREAM2-2026-12-23`
