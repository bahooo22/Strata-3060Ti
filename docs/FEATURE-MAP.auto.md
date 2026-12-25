# FEATURE-MAP

<!-- СГЕНЕРИРОВАНО glm/scripts/w25_feature_map.py; колонки «зачем» и «почему» правятся руками. -->
<!-- Источник: git log --no-merges main (только коммиты с префиксом `RU: `),
     диапазон `fafb928f6^..1ad0a16b6` (666 коммитов), реестр `docs/workflow/tasks/` (77 задач). -->

## Волны с тегом в subject

| волна | задача реестра | коммиты | что (первый заголовок) | зачем (кандидат из TASK_IDEA) | где включается |
| --- | --- | --- | --- | --- | --- |
| **W20** | — | 1 (`1ad0a16b6`..`1ad0a16b6`) | W20 DEFAULT-SPEED: лучшие без потери качества настройки — дефолтом (fp8 KV-микс, kv-resident 16384 + LM-резерв) |  | STRATA_NEMO_KV_MIX, STRATA_PF_LM_RESERVE_MIB, STRATA_Q4_KV_MIX |
| | файлы | | `engine/src/nemotron/gpu/init.cu`, `engine/src/program/generate.cpp` | | |
| **W8A8** | — | 1 (`24df5abe3`..`24df5abe3`) | W8A8 v2: онлайн-сглаживание столбцов (STRATA_PF_GEMM_W8A8=2) — частичная починка #10804 |  | STRATA_PF_GEMM_W8A8, STRATA_PF_W8A8_ALPHA |
| | файлы | | `engine/src/prefill/gemm.cu` | | |
| **CLEANUP** | — | 1 (`e071cc602`..`e071cc602`) | CLEANUP после W13/NEMO-DECODE/W16/W17: уборка worktree и веток выполнена |  | — |
| | файлы | |  | | |
| **Q4-MONOMOE** | Q4-MONOMOE-2026-12-22 | 2 (`661dfa909`..`ff49145b2`) | Q4-MONOMOE: workflow-артефакты ветки 22.12 перенесены в main | - goal: интеграционная волна Q4-CONSOLIDATE (порт-бэклог, приоритет 2): перенести в живой движок B (main strata.exe, qwen4exp / Q4S-путь) MoE-ядро `monomoe_swapab` из замороженного q4lite (A) — Weight-Major SwapAB с INT8 | STRATA_HAVE_Q4S, STRATA_Q4S_SWAPAB, STRATA_Q4S_SWAPAB_EXACT, STRATA_Q4_MONOMOE, STRATA_Q4_MONOMOE_EXACT, STRATA_USE_HIP |
| | файлы | | `engine/cmake/strata_gpu_engine.cmake`, `engine/include/strata/kernels/q4s_swapab.hpp`, `engine/src/core/verify.cpp`, `engine/src/kernels/cuda/q4s/q4s_swapab.cu`, `engine/src/kernels/cuda/q4s/q4s_swapab.cuh`, `engine/src/kernels/q4s_parity.cpp` | | |
| **W17** | W17-Q35PORT-2026-12-23 | 2 (`77e9af01a`..`f295ad9ac`) | W17 Q35-PORT: артефакты workflow (G0..MERGED, CODE_APPROVED) | - goal: волна W17 «Q35-PORT» (решение хозяина 23.12): перенести в движок qwen35moe (strata-q36.exe, KAT-Coder)   все улучшения из qwen4 и nemotron; KAT в сетке GRID-RERUN не прогоняется. | — |
| | файлы | | `engine/src/qwen35/q36_engine.cu` | | |
| **W16** | W16-UPSTREAM2-2026-12-23 | 1 (`e7862a0ff`..`e7862a0ff`) | W16 UPSTREAM-MERGE-2: артефакты workflow (G0..MERGED, CODE_APPROVED) | - goal: волна W16 «UPSTREAM-MERGE-2» — влить обновившийся апстрим Niko1221/Strata (80 коммитов   715c2c3b1..b931c3063, тег v0.2.41) в форк main (5cfbec88f) перед финальной сеткой GRID-RERUN по   правилам W13: гибрид (ups | — |
| | файлы | |  | | |
| **W-NEMO-DECODE** | — | 3 (`86ce1c335`..`5cfbec88f`) | W-NEMO-DECODE: артефакты обновлены под оптимизации (h_cache 6144, KV fp8) |  | — |
| | файлы | |  | | |
| **NEMO-DECODE** | NEMO-DECODE-2026-12-23 | 7 (`f6eb52c5c`..`f42929d5a`) | NEMO-DECODE: KV-микс fp8 (STRATA_NEMO_KV_MIX, грамматика qwen4) | - goal: волна W-NEMO-DECODE — поднять декод nemotron (ThinkingCap-Nemotron-3.5-Lightning-30B-A3B, IQ4_XS,   окно 200k) до tg 30-60 при pp 1000-1200 на 8 ГБ VRAM (3060 Ti): реализовать nextn (MTP) блок и draft-путь   по G | STRATA_NEMOTRON_MEM_PROF, STRATA_NEMOTRON_MOE_PROF, STRATA_NEMOTRON_OLD_DEC, STRATA_NEMOTRON_ROUTE_LOG, STRATA_NEMO_HCACHE_MB, STRATA_NEMO_KV_MIX, STRATA_NEMO_LIVE, STRATA_NEMO_MTP_TEST |
| | файлы | | `engine/src/nemotron/cli/main.cpp`, `engine/src/nemotron/gpu/decode.cu`, `engine/src/nemotron/gpu/fa.cuh`, `engine/src/nemotron/gpu/gpu.hpp`, `engine/src/nemotron/gpu/init.cu`, `engine/src/nemotron/gpu/internal.hpp` | | |
| **W13-NORM** | — | 6 (`e865a16fe`..`151856434`) | W13-norm: шапки частей nemochonk с описанием содержимого |  | STRATA_PDL_RESTRICT, STRATA_PF_GEMM_W8A8, STRATA_USE_HIP, STRATA_VERIFY_W8A8, STRATA_WDDM_BUDGET, --bench-decode, --bench-gemv, --bench-i8, --bench-launch, --bench-prefill, --bench-s4, --bench-xmx, -- |
| | файлы | | `engine/src/kernels/cuda/LAYOUT.md`, `engine/src/kernels/cuda/MIGRATION-MANIFEST.json`, `engine/src/kernels/cuda/dense_tc/dense_i8_tc.cu`, `engine/src/kernels/cuda/dense_tc/dense_i8_tc_k256_cpasync.cuh`, `engine/src/kernels/cuda/dense_tc/dense_i8_tc_w8a8_row.cuh`, `engine/src/nemochonk/LAYOUT.md` | | |
| **W13-FIX** | — | 1 (`654e63a65`..`654e63a65`) | W13-fix: fp8-микс при KV streaming — p.fp8 в pools_of |  | STRATA_KV_FP8 |
| | файлы | | `engine/src/prefill/prefill.cpp` | | |
| **W13** | W13-UPSTREAM-2026-12-23 | 5 (`de2e0bf6d`..`b6c590a63`) | W13 UPSTREAM-MERGE: MERGED — ветка влита в main (ff-only 26f56d15d) | - goal: волна W13 «UPSTREAM-MERGE» — влить апстрим Niko1221/Strata (197 коммитов v0.2.36..v0.2.40 после   merge-base 1503ce9f3b2b / v0.2.35) в форк main 29e3d914e без потери волн W1–W15: 51 конфликт   (31 content + 20 mo | — |
| | файлы | | `engine/include/strata/program/kv_auto_spill.hpp`, `engine/src/core/session.cpp` | | |
| **W15** | — | 7 (`ebc66f146`..`29e3d914e`) | W15 SERVE-BATCH: CLEANUP — bundle verified, worktree удалён, ветки сохранены |  | — |
| | файлы | | `engine/src/nemotron/serve/serve.cpp` | | |
| **W10** | — | 1 (`66d240b46`..`66d240b46`) | W10 S1-KV: CLEANUP — bundle verified, worktree удалены, ветки сохранены |  | — |
| | файлы | |  | | |
| **S1-KV** | S1-KV-2026-12-22 | 3 (`26e90ea55`..`7fd44c365`) | S1-KV: артефакты гейта G3 — PATCH, DOC_IMPL, алгоритм-диаграмма, transition на G3 | - goal: послойное KV-квантование (S1-KV, волна W10 многоволнового плана): путь q4lite (strata engine) переходит от process-wide dtype (`--kv`) к послойному плану (часть слоёв с fp8 KV, часть — fp16/int8); UI-флаг политик | STRATA_KVF8_ARGV, STRATA_KVF8_ARGV3, STRATA_KV_FP8, STRATA_Q4_KV_MIX |
| | файлы | | `app/host/server/native-control.mjs`, `app/host/server/native-settings.mjs`, `app/host/src/components/NativeSettings.tsx`, `app/host/src/locales/gtui-de.json`, `app/host/src/locales/gtui-en.json`, `app/host/src/locales/gtui-es.json` | | |
| **W9** | — | 5 (`12e236220`..`f249f581c`) | W9 SPARSE-NEMO: CLEANUP — bundle verified, worktree удалён, ветки сохранены |  | STRATA_NEMO_SPARSE |
| | файлы | | `engine/src/nemotron/gpu/init.cu`, `engine/src/nemotron/gpu/internal.hpp`, `engine/src/nemotron/gpu/prefill_layers.cu`, `engine/src/nemotron/gpu/sparse_fa.cuh` | | |
| **W7** | — | 6 (`3940690d4`..`6a79926ce`) | W7 SYCL-TIERS: CLEANUP — bundle verified, worktree удалён, ветки сохранены |  | STRATA_SK_X86_TIERS |
| | файлы | | `engine/src/q4lite/sycl/port/CMakeLists.txt` | | |
| **W6** | — | 6 (`bfe30fd5b`..`c83444d63`) | W6 S3-LEFT: CLEANUP — bundle verified, worktree удалён, ветки сохранены |  | STRATA_INK_SCORER_INDEXER, STRATA_Q36_SCORER_INDEXER |
| | файлы | | `engine/include/strata/qwen35/engine.hpp`, `engine/src/inkling2/cuda/ink_cuda_backend.cu`, `engine/src/inkling2/cuda/ink_hybrid.cuh`, `engine/src/inkling2/cuda/ink_runner.cuh`, `engine/src/inkling2/ink2_block_stats_adapter.hpp`, `engine/src/qwen35/q36_engine.cu` | | |
| **W14** | — | 6 (`cb6c0fbac`..`2079053ff`) | W14 NEMO-RESUME: CLEANUP — worktree удалён, ветки сохранены |  | STRATA_NEMOTRON_NO_REUSE |
| | файлы | | `engine/src/nemotron/serve/serve.cpp` | | |
| **W11** | — | 2 (`ef646bc8e`..`72660181b`) | W11 NEMO-REUSE: CLEANUP — worktree удалён, ветки сохранены |  | STRATA_NEMOTRON_BAND, STRATA_NEMOTRON_NO_REUSE, STRATA_NEMOTRON_PREFETCH, STRATA_NEMO_REUSE_V2 |
| | файлы | | `engine/src/nemotron/gpu/decode.cu`, `engine/src/nemotron/gpu/env.hpp`, `engine/src/nemotron/gpu/gpu.hpp`, `engine/src/nemotron/gpu/init.cu`, `engine/src/nemotron/gpu/internal.hpp`, `engine/src/nemotron/gpu/prefill.cu` | | |
| **W3** | — | 2 (`091a9363b`..`d2d5950be`) | W3 STAGE-V2: CLEANUP — worktree удалён, гейт закрыт, ветки сохранены |  | STRATA_BUILD_TESTS, STRATA_NEMOTRON_LAYERDUMP, STRATA_NEMOTRON_PROFILE, STRATA_NEMOTRON_PROF_MOE, STRATA_NEMO_STAGE_V2 |
| | файлы | | `engine/src/nemotron/gpu/env.hpp`, `engine/src/nemotron/gpu/init.cu`, `engine/src/nemotron/gpu/internal.hpp`, `engine/src/nemotron/gpu/prefill_moe.cu`, `engine/src/nemotron/gpu/stage.cu` | | |
| **W12** | — | 2 (`066520ac4`..`bc1483e97`) | W12 Q36-F16LO: CLEANUP — worktree удалены, гейт закрыт, ветки сохранены |  | STRATA_ENABLE_CUDA, STRATA_Q36_F16LO, STRATA_Q36_FA_CHECK, STRATA_Q36_FA_LAYER, STRATA_Q36_FA_LOG, STRATA_Q36_FA_TILE, STRATA_Q36_FDEC, STRATA_Q36_PINNED_LAYERS, --fa-tile, --fdec, --pinned-layers, -- |
| | файлы | | `engine/src/qwen35/q36_engine.cu`, `engine/src/qwen35/q36_fa.cuh` | | |
| **W4** | — | 2 (`472b43659`..`f50df236b`) | W4 F16LO: CLEANUP — worktree удалены, гейт закрыт, ветки сохранены |  | STRATA_ENABLE_CUDA, STRATA_NEMOTRON_FA_TILE, STRATA_NEMO_F16LO, STRATA_NEMO_LIVE, STRATA_Q4_, STRATA_Q4_F16LO, STRATA_QSA_PA_V3 |
| | файлы | | `engine/src/nemotron/gpu/fa.cuh`, `engine/src/nemotron/gpu/prefill_layers.cu` | | |
| **R9700** | — | 1 (`a75795084`..`a75795084`) | r9700_q4_draft.hpp: обход MSVC C2131 в границах lambda-массивов |  | — |
| | файлы | | `engine/include/strata/core/r9700_q4_draft.hpp` | | |
| **W2** | W25-FEATUREMAP-2026-12-25 | 1 (`125dc6a9e`..`125dc6a9e`) | W2 S4-CONTOURS: скоринговая эвикция BlockPool + контур S4-логов | - goal: - idea_algorithm: - idea_diagram: idea-flow.mmd - constraints: - expected_effect: - base_sha: `1ad0a16b6fd1a83d89b9f10e0d4bda4b3b82996e` - branch: `task/W25-FEATUREMAP-2026-12-25` | STRATA_BATCH_TELEMETRY, STRATA_BLOCK_STATS, STRATA_BUILD_HY4_FLASH, STRATA_BUILD_NEMOTRON, STRATA_BUILD_TESTS, STRATA_ENABLE_CUDA, STRATA_ENABLE_HIP, STRATA_HIP_GFX906 |
| | файлы | | `engine/cmake/nemotron_gguf.cmake`, `engine/cmake/strata_gpu_engine.cmake`, `engine/include/strata/core/block_pool.hpp`, `engine/src/nemotron/gpu/stage.cu`, `engine/src/nemotron/gpu/stats_log.hpp`, `engine/src/q4lite/q4_elastic.cu` | | |
| **W1** | W13-UPSTREAM-2026-12-23 | 1 (`46da00d5a`..`46da00d5a`) | W1 LCM: live_cache-шим над strata/core + примитив EpochCoordinator | - goal: волна W13 «UPSTREAM-MERGE» — влить апстрим Niko1221/Strata (197 коммитов v0.2.36..v0.2.40 после   merge-base 1503ce9f3b2b / v0.2.35) в форк main 29e3d914e без потери волн W1–W15: 51 конфликт   (31 content + 20 mo | STRATA_BUILD_HY4_FLASH, STRATA_BUILD_NEMOTRON, STRATA_BUILD_TESTS, STRATA_ENABLE_CUDA, STRATA_ENABLE_HIP, STRATA_HIP_GFX906, STRATA_NATIVE_EXPERTS, STRATA_PORTABLE |
| | файлы | | `engine/cmake/strata_gpu_engine.cmake`, `engine/include/strata/core/epoch_coordinator.hpp`, `engine/src/nemochonk/engine/live_cache.hpp`, `engine/tests/core/epoch_coordinator_test.cpp` | | |
| **S4** | S4-CONTOURS-2026-12-20 | 4 (`2589d2fb7`..`e0ff59f35`) | S4 шаг 4: ScorerIndexer — скорер как индексер sparse-чтения SSD («следующие N блоков») | - goal: W2 «S4-CONTOURS» — замкнуть S4-контур «сбор статистики → обучение (ночной д job, вне этой волны) → применение»: (a) `include/strata/core/block_pool.hpp` получает опциональный скоринговый выбор жертвы эвикции чере | STRATA_BUILD_TESTS, --ctx-len, --epochs, --experts, --layers, --log, --model |
| | файлы | | `engine/cmake/strata_gpu_engine.cmake`, `engine/include/strata/core/block_scorer.hpp`, `engine/include/strata/core/block_stats_log.hpp`, `engine/include/strata/core/scorer_indexer.hpp`, `engine/include/strata/core/scorer_train.hpp`, `engine/src/core/block_stats_log.cpp` | | |
| **S3** | S3-LEFT-2026-12-21 | 9 (`3b0b43fd6`..`a40e68149`) | S3 шаг 9: адаптер inkling2 StatsProvider к core::BlockStats с юнит-тестом | - goal: адаптеры StatsProvider для qwen35 и inkling2 (шаги 8/9 плана S3) уже лежат в дереве (src/qwen35/q36_block_stats_adapter.hpp, src/inkling2/ink2_block_stats_adapter.hpp), но к движкам не подключены: Qwen35StatsProv | STRATA_BUILD_TESTS, STRATA_ENABLE_CUDA, STRATA_HIP_GFX906 |
| | файлы | | `engine/cmake/strata_gpu_engine.cmake`, `engine/include/strata/core/block_pool.hpp`, `engine/include/strata/core/block_stats.hpp`, `engine/include/strata/core/live_policy.hpp`, `engine/src/hy4flash_gguf/hy4_block_stats_adapter.hpp`, `engine/src/inkling2/ink2_block_stats_adapter.hpp` | | |
| **START-HERE** | — | 3 (`5a049bfe5`..`0f2cf1ed1`) | start-here: конфиг-дверь форка с подтверждением полей |  | STRATA_EXE, STRATA_FORK_CONFIG, STRATA_FORK_CUDA_DIR, STRATA_FORK_ENGINE_DIR, STRATA_FORK_INTERACTIVE, STRATA_FORK_Q36_EXE, STRATA_FORK_STRATA_EXE, STRATA_FORK_VISION, --att-mb, --batch, --check, --ch |
| | файлы | | `terminal/fork_config.py`, `terminal/fork_setup.py`, `terminal/tools/test_fork_config.py` | | |
| **Q4LITE** | — | 1 (`365b9fe20`..`365b9fe20`) | q4lite: исправлены устаревшие пути qsa в q4_mixer_sources.cmake |  | — |
| | файлы | | `engine/src/q4lite/q4_mixer_sources.cmake`, `engine/src/q4lite/sycl/port/q4_mixer_sources.cmake` | | |
| **R2** | R2-q36-upstream-sync | 8 (`f7205739f`..`1769c25a9`) | R2: финал — чекпойнты по дельтам/границе промпта, match_len по общему префиксу, без диагностик | Наш форк-main несёт СТАРУЮ версию `engine/src/qwen35/q36_engine.cu`: diff к апстриму v0.2.28 — 2005 вставок / 1770 удалений (это не только наши adapter/trace: при мерже 209be8e61 файл остался форковым, и новые возможност | STRATA_Q36_CKPT_EVERY, STRATA_Q36_CKPT_N |
| | файлы | | `engine/src/qwen35/q36_engine.cu` | | |
| **README** | — | 22 (`e636f67c5`..`0680dab95`) | README комплекта: приёмка прогона 19 и ассет 867 303 928 Б |  | — |
| | файлы | |  | | |
| **CI** | — | 16 (`86b39c8a5`..`f2dccad48`) | CI релиза: каталоги сборки сохраняются в кэш и при красном прогоне |  | — |
| | файлы | |  | | |
| **GH** | — | 2 (`45e04c760`..`cafc73aad`) | GH_TOKEN в шаге публикации ассета релиза комплекта |  | — |
| | файлы | |  | | |
| **Q36** | Q36-F16LO-2026-12-21 | 34 (`82424112d`..`60b3aca9f`) | q36: паритет-тесты Q2_K на геометрии UD-IQ3_S (2048/512), а не Flash-Next | - goal: W12 «Q36-F16LO» — перенос residual-softmax W4 на qwen35: `engine/src/qwen35/q36_fa.cuh` (namespace `q36fa`, движок `strata-q36.exe`, цель CMake `strata-q36` в `engine/cmake/strata_gpu_engine.cmake:801`): хвост ра | STRATA_DENSE_MMQ, STRATA_GGML_DIR, STRATA_GU_FMTS, STRATA_MMQ_KQ, STRATA_MMQ_KQUANTS, STRATA_MMVQ_FMTS, STRATA_Q36_ATT_MB, STRATA_Q36_NO_EXT, --att-mb, --kv-type |
| | файлы | | `include/strata/qwen35/sampling.hpp`, `serve/server.py`, `src/kernels/cuda/iq_kernels.cu`, `src/prefill/mmq_kq_lib.cu`, `src/prefill/moe_mmq.cu`, `src/qwen35/q36_engine.cu` | | |
| **Q4** | Q4-MONOMOE-2026-12-22 | 1 (`bdf4f5a84`..`bdf4f5a84`) | Q4_K как down-эксперт — добавить fmt 12 в STRATA_D_FMTS и в parity-гейт | - goal: интеграционная волна Q4-CONSOLIDATE (порт-бэклог, приоритет 2): перенести в живой движок B (main strata.exe, qwen4exp / Q4S-путь) MoE-ядро `monomoe_swapab` из замороженного q4lite (A) — Weight-Major SwapAB с INT8 | STRATA_DOWN, STRATA_D_FMTS |
| | файлы | | `src/kernels/cuda/iq_kernels.cu`, `src/kernels/native_grouped_parity.cpp` | | |

## Правки без волнового тега (кластеры по первым значимым словам)

| кластер | коммитов | пример коммита | трогает файлы |
| --- | ---: | --- | --- |
| kernels cuda layout | 15 | `e94890b67` kernels cuda: LAYOUT - строка mla/ после резки | `engine/src/kernels/cuda/LAYOUT.md`; STRATA_EXP_LAYOUTS, STRATA_Q4_OPT, STRATA_WITH_LOOP_BUILD |
| kernels cuda манифест | 7 | `e47b9dec2` kernels cuda: манифест - фича mla (19 монолитов, 243 части) | `engine/src/kernels/cuda/MIGRATION-MANIFEST.json` |
| docs закрыть merge | 6 | `5bf71e8e6` docs(workflow): закрыть merge и cleanup #68 |  |
| kernels cuda переезд | 4 | `7f9ef176d` kernels cuda: переезд mla_latent_attn в каталог mla/ | `engine/cmake/hy4_flash_gguf.cmake`, `engine/cmake/strata_gpu_engine.cmake`, `engine/src/kernels/cuda/LAYOUT.md`; STRATA_WITH_LOOP_BUILD |
| kernels cuda фича | 4 | `8efebc67e` kernels cuda: фича bf16 переехала в каталог bf16/ | `engine/bench/test_gfx906_qsa_query_swizzle_guard.py`, `engine/cmake/strata_gpu_engine.cmake`, `engine/src/kernels/cuda/LAYOUT.md` |
| docs зафиксировать upstream | 4 | `135ddea4e` docs(qwen35): зафиксировать upstream candidate runtime acceptance |  |
| kernels cuda manifest | 3 | `35b7f79eb` kernels cuda: MANIFEST - vhead_bitplane.cu: 4 частей, 18 монолитов | `engine/src/kernels/cuda/MIGRATION-MANIFEST.json` |
| kernels cuda резка | 2 | `f44c1e370` kernels cuda: резка mla_latent_attn на три .cuh части | `engine/src/kernels/cuda/mla/mla_latent_attn.cu`, `engine/src/kernels/cuda/mla/mla_latent_attn_base.cuh`, `engine/src/kernels/cuda/mla/mla_latent_attn_host.cuh`; STRATA_BW_Q4, STRATA_BW_Q4_BITPLANE, STRATA_DP4A, STRATA_HIP_GFX906 |
| kernels cuda layout-строка | 2 | `b25c32b66` kernels cuda: LAYOUT-строка s2/ под 6 частей резки C11 | `engine/src/kernels/cuda/LAYOUT.md`; STRATA_RTX30 |
| kernels cuda q4s_expert | 2 | `732a2c3f7` kernels cuda: q4s_expert.cu расколот на 7 .cuh частей | `engine/cmake/strata_gpu_engine.cmake`, `engine/src/kernels/cuda/LAYOUT.md`, `engine/src/kernels/cuda/q4s/q4s_api.cuh`; STRATA_Q4S_EXACT, STRATA_Q4S_I8_TC, STRATA_Q4S_WMMA, STRATA_RTX30 |
| kernels cuda sampler | 2 | `334fd7391` kernels cuda: sampler.cu разрезан на 8 .cuh частей | `engine/cmake/strata_gpu_engine.cmake`, `engine/src/kernels/cuda/LAYOUT.md`, `engine/src/kernels/cuda/sampler/r9700_suffix_sam.cu`; STRATA_AM_CLUSTER, STRATA_ARGMAX_MULTI, STRATA_EMULATE_CC, STRATA_MTP_COND_PICK_CLUSTER |
| nemotron_h_moe батч prefill | 2 | `4bf7e3363` nemotron_h_moe: батч prefill до 1024 токенов (kMaxBatch); окно 1024: 106.6 tok/s | `engine/src/nemotron/nemotron_gpu.cu`, `engine/src/nemotron/nemotron_main.cpp` |
| workflow состояние события | 2 | `1cc8e5309` workflow: состояние и события перед sync 7db |  |
| tools general_bench mc-парсер | 2 | `13d379849` tools: general_bench — MC-парсер (answer/Ответ, скобки, bold-head, эхо-гард, цифра↔буква) |  |
| workflow upstream-7db50583b план | 2 | `e0dc4ef8d` workflow: UPSTREAM-7DB50583B — план гейта: якоря-пути, checks argv, arch review N, warning |  |
| workflow upstream-7db50583b candidate | 2 | `43134b677` workflow: UPSTREAM-7DB50583B — candidate evidence и отчёты |  |
| sync gemm_w16_parity условие | 2 | `0afb6598f` sync 7db: gemm_w16_parity — условие upstream _WIN32 (как в 3c/7db) вместо форк-_MSC_VER: _ | `engine/src/prefill/gemm_w16_parity.cu` |
| sync hybrid-сканер дубля | 2 | `0c49d0f4f` sync 7db: hybrid-сканер без дубля CALL_RE (upstream q4_arch/sub_on + наш KN_RE knob); реес | `terminal/data/settings-register.json` |
| tools меры needle | 2 | `cf0445722` tools: меры — needle gen 256/позиции/инкрементально, reasoning-fallback, адаптивный кэп пр |  |
| workflow upstream-3c18849d1 merged | 2 | `4b1911dde` workflow: UPSTREAM-3C18849D1 MERGED — upstream 3c18849d1 (+62) в main: parity 4/4, speed п |  |
| workflow review_report-n трек | 2 | `949d82231` workflow: R2 — REVIEW_REPORT-N (CODE_APPROVED, N=self) в трек |  |
| workflow upstream-7f7dda380 merged | 2 | `0129ded24` workflow: UPSTREAM-7F7DDA380 MERGED — мерж 7f7dda380 в main (7ad4360fb): parity 4/4, pp q4 |  |
| sync7f parity-тесты собираются | 2 | `7ad4360fb` sync7f: parity-тесты собираются — убраны дубли case 10/11 в iq_multi name_of, закрыт блок  | `engine/src/kernels/iq_multi_parity.cpp`, `engine/src/kernels/native_grouped_parity.cpp` |
| workflow финал merge | 2 | `8dd9e4f1f` workflow: R2 — финал 106,0 с (−44 %), merge 15b8ea874, FULL 200k reuse 180 224 |  |
| workflow gdn-ring форке | 2 | `22951ea22` workflow: R2 — GDN-ring в форке: агент 189,4→117,4 с (−38 %), паритет sha, память 62,8 МиБ |  |
| workflow сравнение сборок | 2 | `cdfb3d233` workflow: R2 — сравнение сборок (форк быстрее 1,6x, upstream с reuse); порт GDN-ring в фор |  |
| workflow superseded upstream | 2 | `a12ba4baa` workflow: U6 — superseded by upstream (GDN ring уже в v0.2.28); заведена R2 (вернуть upstr |  |
| workflow huihui паритет | 2 | `5c5b2ec0b` workflow: U6 — KAT 183,1→131,0 с, Huihui 189,4→123,7 с; паритет ответов побайтово; план до |  |
| workflow fast агент | 2 | `6217c0a69` workflow: U6 — FAST v1: агент q36 189,4→123,7 с (−34,7 %), reuse 16384; цель ≤100 не взята |  |
| workflow fixed механика | 2 | `dd973a8fb` workflow: R1 FIXED (i8_expert), U6 — механика чекпойнтов готова, нужна граница ckpt=N от с |  |
| workflow корень найден | 2 | `29b76c885` workflow: R1 — корень найден (гибрид i8_expert 20/23), фикс 8069da9b2, q36/q4lite зелёные |  |
| i8_expert вернуть upstream-списки | 2 | `8069da9b2` i8_expert: вернуть upstream-списки типов (наш merge добавил 20 в gu и 23 в d — Huihui IQ4_ | `engine/src/kernels/cuda/i8_expert.cuh`; STRATA_Q4_OPT |
| workflow регресс базе | 2 | `5dc32de00` workflow: R1 — регресс q36 на базе v0.2.28 (illegal access в ecpu H2D; v0.2.27 работает),  |  |
| workflow уточнение сессии | 2 | `31d56e3ce` workflow: U6 — уточнение: сессии/reuse в q36 есть, но match_len отказывает при L>=ids и на |  |
| workflow archived no_change | 2 | `38b017b34` workflow: U5 (PLE VRAM cache) — ARCHIVED/no_change, CLEANUP; код в archive-ветке и bundle |  |
| workflow impl_plan | 2 | `499f9e31e` workflow: U5 — шаг 0 (host row cache есть, VRAM нет) и IMPL_PLAN, G2; U6 G2 |  |
| workflow идея impl_plan | 2 | `e435c981a` workflow: U6 — идея и IMPL_PLAN (снимок KV/hist/ssm q36 в RAM), G2 |  |
| workflow принят настройкой | 2 | `6e01ec91e` workflow: U4 принят настройкой (chunk 8192), U6 заведён (кэш q36 отсутствует в движке), U1 |  |
| workflow артефакты cleanup | 2 | `b5cfd51e1` workflow: K2b — артефакты CLEANUP зарегистрированы, заведена U1 (K1b тур-restore, G0) |  |
| workflow задачи заведены | 2 | `6abbbc9d4` workflow: задачи K2b и K1b заведены (G2) |  |

Остальное без кластеризации: 382 коммитов (40 крупных кластеров показаны).
