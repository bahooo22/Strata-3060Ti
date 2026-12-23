# DOC_IMPL

- math: —
- code_map:
  - kernels/cuda: i8_expert.cuh -> iq/i8_expert_base.cuh (комментарий q4_opt_lossy/gfx103x); iq_kernels.cu ->
    iq/iq_kernels.cu (HIP: q4_d12_ok для gfx1030/1031/1032, #9647);
  - nemochonk/kernels/kernels.cu: Pascal sm_6x fallback (__threadfence_system+volatile store вместо
    st.release.sys; atomicAdd вместо atomicAdd_system);
  - ncx части: engine_decl (ev_emb_done/emb_inflight), load (embed_rows: ожидание прошлого DMA перед
    memcpy хоста + record события; cudaEventCreate), experts_setup (reserve_gdp_halo до idx_scores),
    expert_tier (cpu_calib на быстром линке >=20 GB/s, #10876), gdp_topk (reserve_gdp_halo);
  - tests: unit_test_split_serve.cuh — test_http_image_route_11017 (image request не переиспользует
    текстовый префикс и не идёт в split-ветку), test_gdp_halo_plan_11047 (small halo T<=256, 16 tiles floor);
  - web: terminal/serve/web/* = upstream (редизайн 8adbe5398 + 8dc4fa600).
- algorithm_argumentation: все хунки upstream перенесены текстово-идентично (сверка строка-в-строку диффа);
  наши части-обёртки ncx_main.cu/ncx_kernels.cu сохранены, чтобы раскол C-волны (11 частей main, 4 части
  kernels) остался нетронутым; web принят upstream целиком — наш UI Images-tab конфликтует по id (img-size/
  img-seed) с новым composer-UI апстрима, перенос отложен в остаток.
- algorithm_diagram: algorithm-flow.mmd
