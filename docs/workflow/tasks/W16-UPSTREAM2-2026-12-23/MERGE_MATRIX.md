# MERGE_MATRIX W16-UPSTREAM2-2026-12-23

Мерж `upstream/main` 715c2c3b1 -> b931c3063 (80 коммитов, тег v0.2.41) в форк main `5cfbec88f`
(merge-коммит `50a012641`, родители 5cfbec88f + b931c3063).
Дифф апстрима: 242 файла (+27179 / -2635); итог merge: 246 файлов (+27293 / -3033: 27 A + 219 M).

## Схема 1 — поток мержа

```mermaid
flowchart TD
  A["upstream/main 715c2c3b1 -> b931c3063 (80 коммитов, v0.2.41)"] --> B["git fetch upstream; git merge --no-ff --no-commit"]
  B --> C{"19 конфликтов"}
  C -->|"4 modify/delete"| D["монолиты C-волны: хунки upstream -> наши части"]
  C -->|"2 content (ncx)"| E["include-обёртки + хунки -> ncx_main_*.cuh, ncx_kernels_gdp_topk.cuh"]
  C -->|"13 content (web)"| F["terminal/serve/web: принят upstream-редизайн"]
  D --> G["sweep: внесеные в части хунки + новые файлы апстрима"]
  E --> G
  F --> G
  G --> H["ninja: 1-й проход 10 FAILED 0xC0000142 + ptxas writing file (E: полон)"]
  H --> I["-j3, TEMP/TMP=F:\\tmp\\temp -> 367/367 RC=0"]
  I --> J["fast 32k 3/3 da281414; 4k-тест; full 160k/200k qwen4"]
  J --> K["commit 50a012641 -> артефакты -> MERGED"]
```

## Схема 2 — карта «монолит апстрима -> наши части»

```mermaid
flowchart LR
  subgraph DU["4 modify/delete (upstream-хунк -> часть)"]
    i8["kernels/cuda/i8_expert.cuh (комментарий, 1 стр.)"] --> i8b["kernels/cuda/iq/i8_expert_base.cuh"]
    iq["kernels/cuda/iq_kernels.cu (HIP-ветка, 3 стр.)"] --> iqb["kernels/cuda/iq/iq_kernels.cu"]
    nk["nemochonk/nc_kernels.cu (+9: Pascal sm_6x)"] --> nkb["nemochonk/kernels/kernels.cu"]
    nt["nemochonk/nc_unit_test.cpp (+40: #11017/#11047)"] --> ntb["nemochonk/tests/unit_test_split_serve.cuh"]
  end
  subgraph NCX["2 content (ncx): include-обёртки + части"]
    m1["ncx_main.cu (5 хунков)"] --> p1["ncx_main_engine_decl.cuh: ev_emb_done/emb_inflight"]
    m1 --> p2["ncx_main_load.cuh: embed_rows sync/record + cudaEventCreate"]
    m1 --> p3["ncx_main_experts_setup.cuh: reserve_gdp_halo"]
    m1 --> p4["ncx_main_expert_tier.cuh: cpu_calib (#10876)"]
    k1["ncx_kernels.cu (+2)"] --> p5["ncx_kernels_gdp_topk.cuh: reserve_gdp_halo"]
  end
```

## Решения по конфликтам (19/19)

| # | Файл | Тип | Апстрим (что принёс) | Наша сторона | Решение | Доказательство |
|---|---|---|---|---|---|---|
| 1 | engine/src/kernels/cuda/i8_expert.cuh | DU | комментарий про gfx1030/1031/1032 | расколото (iq/i8_expert_base.cuh) | хунк в iq/i8_expert_base.cuh (+1/-1) | diff равен upstream |
| 2 | engine/src/kernels/cuda/iq_kernels.cu | DU | HIP-ветка `native_expert_i8_supported` (q4_d12_ok, #9647) | расколото (iq/iq_kernels.cu) | хунк в iq/iq_kernels.cu (+4/-3) | текст совпал с upstream |
| 3 | engine/src/nemochonk/nc_kernels.cu | DU | +9: Pascal sm_6x fallback (`nc_st_release_sys_u32`, `k_peer_copy_and_signal`) | расколото (kernels/kernels.cu) | хунк в nemochonk/kernels/kernels.cu (+9) | текст совпал |
| 4 | engine/src/nemochonk/nc_unit_test.cpp | DU | +40: `test_http_image_route_11017`, `test_gdp_halo_plan_11047`, include `ncx/ncx_gdp_halo_plan.hpp` | расколото (tests/unit_test_split_serve.cuh) | тесты туда (+38) + include в unit_test_core.cuh (+1) | тексты 1:1 |
| 5 | engine/src/nemochonk/ncx/ncx_main.cu | UU | +20/-?: ev_emb_done, reserve_gdp_halo, cpu_calib | include-обёртка (11 частей) + части | ours (обёртка) + 5 хунков в части (engine_decl, load ×2, experts_setup, expert_tier) | части сверены с хунками |
| 6 | engine/src/nemochonk/ncx/ncx_kernels.cu | UU | +2: `reserve_gdp_halo` | include-обёртка (4 части) | ours + хунк в ncx_kernels_gdp_topk.cuh | текст совпал |
| 7-19 | terminal/serve/web/{app.css, app.js, index.html, locales/*.json (10)} | UU | редизайн Strata Web UI (8adbe5398), i18n/RTL (8dc4fa600) | наш Images-tab/Animate/справка + переводы | theirs (upstream-редизайн); наш Images-tab/Animate не перенесён — остаток; серверный /v1/images/animations в server.py сохранён | их app.js/app.css/index.html приняты целиком |

## Принятые новые файлы апстрима (без конфликтов)

- engine/src/nemochonk/ncx/ncx_gdp_halo_plan.hpp (из #11047: gdp_halo_use_small / gdp_halo_target_cap /
  gdp_halo_small_elems) — прилит автоматически, используется частями ncx (reserve_gdp_halo) и тестом.
- прочие 27 A + 219 M: engine/{sycl,metal,include,CMakeLists,cmake}, terminal/**, app/**, docs/**,
  tools/** — из upstream/main как есть.

## Сборка (BUILD_RC)

- Проход 1 (после merge, ninja по умолчанию): ~1256 целей; 10 FAILED `[code=3221225794]` (0xC0000142
  STATUS_DLL_INIT_FAILED на тестовых TU) и `ptxas fatal : Internal error: writing file` — диск E: заполнен
  (53 МиБ свободно; nvcc пишет временные в E:\\Temp).
- Проходы 2-5: `-j3`, `TEMP=TMP=F:\\tmp\\temp` — 367/367, **RC=0, FAILED=0**;
  F:/tmp/build-w13-up/strata.exe 105049600 Б, strata-q36.exe 56861696 Б (24.12 00:25).
