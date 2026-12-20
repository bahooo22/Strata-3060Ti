# engine/src/nemochonk layout

Monolith sources are split into include parts of at most 600 lines each. A part is a verbatim
run of the original file cut at a declaration boundary (or at a statement boundary inside a
function body, after a closing brace); the entry keeps one `#include "part"` line at the cut,
so the entry preprocesses to exactly the original text (byte-identical reconstruction gate,
`glm/scripts/nemo_split_layout.py`). Pure move: no code was changed in the split.

| entry | entry lines | parts |
|---|---|---|
| `nc_cpu_mxfp4.cpp` | 581 | `nc_cpu_mxfp4_part01.cuh` (593) |
| `nc_engine.cu` | 510 | `nc_engine_part01.cuh` (600), `nc_engine_part02.cuh` (590), `nc_engine_part03.cuh` (593), `nc_engine_part04.cuh` (595), `nc_engine_part05.cuh` (591), `nc_engine_part06.cuh` (585), `nc_engine_part07.cuh` (595), `nc_engine_part08.cuh` (599), `nc_engine_part09.cuh` (598), `nc_engine_part10.cuh` (600) |
| `nc_gguf.hpp` | 369 | `nc_gguf_part01.cuh` (597) |
| `nc_http_server.hpp` | 116 | `nc_http_server_part01.cuh` (579), `nc_http_server_part02.cuh` (599) |
| `nc_kernels.cu` | 304 | `nc_kernels_part01.cuh` (530), `nc_kernels_part02.cuh` (349), `nc_kernels_part03.cuh` (330), `nc_kernels_part04.cuh` (556), `nc_kernels_part05.cuh` (365), `nc_kernels_part06.cuh` (567), `nc_kernels_part07.cuh` (599), `nc_kernels_part08.cuh` (535), `nc_kernels_part09.cuh` (442), `nc_kernels_part10.cuh` (599), `nc_kernels_part11.cuh` (391) |
| `nc_kquant_kernels.cu` | 428 | `nc_kquant_kernels_part01.cuh` (595), `nc_kquant_kernels_part02.cuh` (439), `nc_kquant_kernels_part03.cuh` (382) |
| `nc_main.cpp` | 94 | `nc_main_part01.cuh` (600), `nc_main_part02.cuh` (592) |
| `nc_mmproj.hpp` | 38 | `nc_mmproj_part01.cuh` (598) |
| `nc_tekken.hpp` | 183 | `nc_tekken_part01.cuh` (596) |
| `nc_tp4.cuh` | 112 | `nc_tp4_part01.cuh` (594) |
| `nc_unit_test.cpp` | 584 | `nc_unit_test_part01.cuh` (594), `nc_unit_test_part02.cuh` (593), `nc_unit_test_part03.cuh` (598), `nc_unit_test_part04.cuh` (582), `nc_unit_test_part05.cuh` (581) |
| `ncx/ncx_kernels.cu` | 31 | `ncx_kernels_part01.cuh` (514), `ncx_kernels_part02.cuh` (600) |
| `ncx/ncx_main.cu` | 393 | `ncx_main_part01.cuh` (594), `ncx_main_part02.cuh` (567), `ncx_main_part03.cuh` (599), `ncx_main_part04.cuh` (590), `ncx_main_part05.cuh` (596) |
| `ncx/ncx_vision_cpu.cpp` | 226 | `ncx_vision_cpu_part01.cuh` (560) |
| `pack/nemochonk_bitplane_head.cu` | 544 | `nemochonk_bitplane_head_part01.cuh` (575) |
| `pack/nemochonk_cpu_kernels.cpp` | 232 | `nemochonk_cpu_kernels_part01.cuh` (344), `nemochonk_cpu_kernels_part02.cuh` (595), `nemochonk_cpu_kernels_part03.cuh` (463) |
| `pack/nemochonk_dsa_mqa.cu` | 268 | `nemochonk_dsa_mqa_part01.cuh` (514) |
| `pack/nemochonk_engine.cu` | 389 | `nemochonk_engine_part01.cuh` (474), `nemochonk_engine_part02.cuh` (569), `nemochonk_engine_part03.cuh` (591) |
| `pack/nemochonk_ep_multigpu.cu` | 180 | `nemochonk_ep_multigpu_part01.cuh` (334), `nemochonk_ep_multigpu_part02.cuh` (452), `nemochonk_ep_multigpu_part03.cuh` (498), `nemochonk_ep_multigpu_part04.cuh` (523), `nemochonk_ep_multigpu_part05.cuh` (587) |
| `pack/nemochonk_file.cpp` | 452 | `nemochonk_file_part01.cuh` (588), `nemochonk_file_part02.cuh` (586), `nemochonk_file_part03.cuh` (600) |
| `pack/nemochonk_gdp.cu` | 199 | `nemochonk_gdp_part01.cuh` (387), `nemochonk_gdp_part02.cuh` (469) |
| `pack/nemochonk_grammar_mask.cpp` | 308 | `nemochonk_grammar_mask_part01.cuh` (330), `nemochonk_grammar_mask_part02.cuh` (589), `nemochonk_grammar_mask_part03.cuh` (401) |
| `pack/nemochonk_hw_policy.cpp` | 195 | `nemochonk_hw_policy_part01.cuh` (600) |
| `pack/nemochonk_main.cpp` | 283 | `nemochonk_main_part01.cuh` (407), `nemochonk_main_part02.cuh` (586), `nemochonk_main_part03.cuh` (585) |
| `pack/nemochonk_moe_tc.cu` | 242 | `nemochonk_moe_tc_part01.cuh` (414) |
| `pack/nemochonk_pack_verifier.cpp` | 343 | `nemochonk_pack_verifier_part01.cuh` (404), `nemochonk_pack_verifier_part02.cuh` (547), `nemochonk_pack_verifier_part03.cuh` (599) |
| `pack/nemochonk_prefix_cache.cpp` | 204 | `nemochonk_prefix_cache_part01.cuh` (436), `nemochonk_prefix_cache_part02.cuh` (600) |
| `pack/nemochonk_spec_graph.cu` | 132 | `nemochonk_spec_graph_part01.cuh` (427), `nemochonk_spec_graph_part02.cuh` (508), `nemochonk_spec_graph_part03.cuh` (588) |
| `pack/nemochonk_suffix_drafter.cpp` | 147 | `nemochonk_suffix_drafter_part01.cuh` (596) |
| `pack/nemochonk_tekken.cpp` | 443 | `nemochonk_tekken_part01.cuh` (600), `nemochonk_tekken_part02.cuh` (574), `nemochonk_tekken_part03.cuh` (589) |
| `pack/nemochonk_tier1_accel.cu` | 257 | `nemochonk_tier1_accel_part01.cuh` (396), `nemochonk_tier1_accel_part02.cuh` (600), `nemochonk_tier1_accel_part03.cuh` (558), `nemochonk_tier1_accel_part04.cuh` (453) |
| `pack/nemochonk_tier_store.cu` | 346 | `nemochonk_tier_store_part01.cuh` (590), `nemochonk_tier_store_part02.cuh` (582), `nemochonk_tier_store_part03.cuh` (587) |
| `sycl/ncsy/ncsy_engine.cpp` | 49 | `ncsy_engine_part01.cuh` (596) |
| `sycl/ncsy/ncsy_kernels.hpp` | 278 | `ncsy_kernels_part01.cuh` (527), `ncsy_kernels_part02.cuh` (447), `ncsy_kernels_part03.cuh` (579) |
| `sycl/ncsy/ncsy_main.cpp` | 95 | `ncsy_main_part01.cuh` (593) |

Total: 35 split entries, 96 parts.
