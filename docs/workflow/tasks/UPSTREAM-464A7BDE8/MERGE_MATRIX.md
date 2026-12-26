# MERGE_MATRIX UPSTREAM-464A7BDE8 (upstream/main 464a7bde8, 138 коммитов, 462 файла)

| # | путь | тип | upstream | наша сторона | решение | доказательство |
|---|---|---|---|---|---|---|
| 1 | tools/check_isa_guard.py | content | +6/−2 (Hy4 VNNI) | SK/SF4/MX8 | union | оба списка + WIDE_OBJECTS |
| 2 | app/host/src/components/NativeSettings.tsx | content | +5/−4 (Hy4Gguf, dfly2.1) | W10 S1-KV (kv_policy) | upstream + наш слой | патч W10 наложен |
| 3 | nemochonk/engine/engine.hpp (nc_engine.hpp) | content | +38/−3 (hold, max_drafts) | set_mtp_floor/score_mtp, наши includes | union | 2 зоны объединены |
| 4 | nemochonk/http/http_protocol.cuh (nc_http_server.hpp) | content | has_default_seed | — | upstream | поле в NcHttpServerConfig |
| 5 | nemochonk/http/http_server.cuh (nc_http_server.hpp) | content | seed logic | — | upstream | jseed/has_default_seed |
| 6 | nemochonk/sampling/sampling.hpp (nc_sampling.hpp) | content | +27/0 | — | upstream | применено чисто |
| 7 | nemochonk/ncx/ncx_main.cu | content | +780/−198 | обёртка из частей (W16) | по частям | 67/67 хунков (hunk 1, 31 вручную) |
| 8 | nemochonk/ncx/ncx_kernels.cu | content | +240/−43 | обёртка из частей | по частям | 17/17 (3/16/17 вручную) |
| 9 | nemochonk/sycl/ncsy/ncsy_engine.cpp | content | +123/−40 | обёртка из частей | по частям | 25/25 |
| 10 | nemochonk/sycl/ncsy/ncsy_kernels.hpp | content | +866/−109 | обёртка из частей | по частям | 4/5 (hunk 5 ручной) |
| 11 | nemochonk/sycl/ncsy/ncsy_main.cpp | content | +48/−4 | обёртка из частей | по частям | 4/4 |
| 12 | engine/src/kernels/cuda/i8_expert.cuh | DU | +109/−21 (Q2_K/Q3_K) | расщеплён (iq/) | перенос в части + rm | 12/12 хунков |
| 13 | engine/src/kernels/cuda/iq_kernels.cu | DU | +28/−6 | расщеплён (iq/) | перенос в части + rm | iq_i8_sh9.cuh, iq_kernels.cu |
| 14 | nemochonk/nc_engine.cu | DU | +12/−9 (max_drafts) | расщеплён (engine/) | перенос + rm | engine_mtp_vision.cuh |
| 15 | nemochonk/nc_kernels.cu | DU | +1 (include) | расщеплён (kernels/) | перенос + rm | kernels_common.cuh |
| 16 | nemochonk/nc_main.cpp | DU | +33/−10 (hold) | расщеплён (cli/) | перенос + rm | main_parse/main_entry/main.cpp |
| 17 | nemochonk/nc_unit_test.cpp | DU | +143 (4 теста) | расщеплён (tests/) | перенос + rm | tests/*, ALL UNIT TESTS PASS |

## Схема мержа
```mermaid
flowchart LR
  A[main 262dff8b9: W18/W25/W26 + SPR] --> M((merge --no-ff 303215294))
  B[upstream/main 464a7bde8: 138 коммитов] --> M
  M --> F1[fix 145223ab6: include + d_lm_zacc]
  F1 --> F2[fix 286a41ea8: pp_begin hunk 31]
  F2 --> G[гейты: BUILD_RC=0; unit PASS; 32k x3; 160k/200k бит-в-бит]
  G --> D[доки/манифест b531cbff2 + MERGE_MATRIX]
```

## Манифест
verify_drift: 247 ok / 0 drift (6 частей iq re-anchored 286a41ea8: Q2_K/Q3_K).
