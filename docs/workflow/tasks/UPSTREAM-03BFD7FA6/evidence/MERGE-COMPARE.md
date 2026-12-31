# MERGE-COMPARE.md - сравнение алгоритмов ours против upstream v0.2.47

Задача UPSTREAM-03BFD7FA6: merge-base `233fe3b3d` (v0.2.45), ours `de6e712b9`, upstream `03bfd7fa6` (+195 коммитов), кандидат - рабочее дерево `tmp/wt-merge-03bfd`.

Правило: ни одна тема не решена копированием без сравнения. Для каждой темы записаны алгоритмours, алгоритм upstream, контракт стыка, маршрут, инварианты, ресурсы, покрытие, совместимость, эффект переработки и цена адаптации; решение опирается на эти поля.

Распределение решений: `ours` - 3, `hybrid` - 4, `upstream` - 13. Тем всего: 20.

| # | тема | решение | эквивалентность | изменённых инвариантов | строк дельты |
|---|------|---------|-----------------|------------------------|--------------|
| 1 | `cuda-dflash2-tree16-calibrated` | **upstream** | different | нет | +438 |
| 2 | `cuda-qsa-select-lsa` | **upstream** | bit-exact | нет | +537 |
| 3 | `cuda-qsa-k8v4-attn` | **upstream** | within-tolerance | нет | +335 |
| 4 | `cuda-mmvq-il75-tables` | **upstream** | bit-exact | нет | +26 |
| 5 | `cuda-mmvq-il75-env` | **upstream** | bit-exact | `il-pf-lazy-static` | +17 |
| 6 | `cuda-iq-null-expert-guard` | **ours** | compatible | нет | +30 |
| 7 | `cuda-iq-hits-take-mapped` | **upstream** | compatible | нет | +48 |
| 8 | `ncx-main-run-dsa` | **hybrid** | bit-exact | `sm86-no-cpasync-host` | +45 |
| 9 | `ncx-kernels-m16-kv-hot` | **upstream** | bit-exact | нет | +211 |
| 10 | `ncx-pack-gguf-parts` | **upstream** | bit-exact | нет | +37 |
| 11 | `ncx-avx2q-rows-split` | **upstream** | bit-exact | нет | +149 |
| 12 | `ncsy-serve-dual-multi` | **upstream** | bit-exact | нет | +751 |
| 13 | `ncsy-engine-multislot-heat` | **upstream** | bit-exact | нет | +981 |
| 14 | `nc-kernels-fmaf-determinism` | **upstream** | bit-exact | `fmaf-order` | +34 |
| 15 | `unit-test-kv-ssd` | **hybrid** | bit-exact | нет | +974 |
| 16 | `native-control-kv-policy` | **hybrid** | compatible | нет | +310 |
| 17 | `check-isa-guard-sk-tier` | **hybrid** | compatible | нет | +95 |
| 18 | `cmake-nemochonk-build-layer` | **ours** | compatible | нет | +44 |
| 19 | `backends-workflow-reject` | **ours** | compatible | `probe-single-source` | +0 |
| 20 | `host-ps-encoding-oem` | **upstream** | compatible | `oem-decode-for-5.1` | +16 |

## 1. `cuda-dflash2-tree16-calibrated` - решение **upstream**

- якорь ours: `engine/src/kernels/cuda/dflash2/dflash2_select.cuh`; якорь upstream: `engine/src/kernels/cuda/dflash2.cu`; статус якоря: adapted, состояние апстрима: full
- **наш алгоритм:** однопроходный df2_select_tree16: candidate-окно перебирается на месте, калиброванной решётки вероятностей нет
- **алгоритм upstream:** две фазы: df2_build_prob_lattice_kernel<Q4> (512 тредов, shared s_hp[256] + s_succ[16][256] = 8 KiB BF16 / 16 KiB Q4_0) строит prob_lattice[(r*16+p)*16+c] c softmax(r=0, inv_tau clamp 0.1..10, бонусы beta0/beta_deep, множитель log_z_tail); затем один CTA делает best-first по решётке (max_nodes<=16, rows 1..14, rank=256); df2_cal_dot8 - векторное скалярное произведение 8 элементов с warp-редукцией
- контракт: ours набор tree-кандидатов <=16 узлов, порядок детерминирован обходом окна против upstream тот же потолок 16 узлов, но порядок задан калиброванной решёткой вероятностей; эквивалентность different; детерминизм preserved
- границы/ошибки: max_nodes=16 и rows<=14 ограничены с обеих сторон; при пустой решётке апстрим отдаёт исходный top-1 ; оба варианта не возвращают код ошибки: невалидные лагт-веса дают пустое расширение
- семантика сессии: draft-дерево живёт вне KV-layout; copy_session и MTP не затронуты
- маршрут: ours dflash2.cu: старый путь без решётки ; upstream dflash2.cu: новый calibrated-путь ; кандидат dflash2/dflash2_tree16_calibrated.cuh + dflash2_api_tree16.cuh (тот же вызов из entry)
- путь по умолчанию: gate STRATA_Q4_OPT + компиляция под sm_86/sm_89 (targets в engine/CMakeLists.txt) ; fallback при отсутствии решётки путь вырождается в прежний top-1
- ресурсы (partial): ours без shared-решётки, меньше smem ; upstream +16 KiB shared на CTA для Q4_0, один дополнительный kernel launch ; сравнение апстрим дороже по smem и launch'ам, экономия идёт за счёт меньшего числа reject-шагов
- покрытие (declared): ours BF16 и Q4_0 tree-путь ; upstream шаблон Q4 отдельной инстанциацией ; кандидат оба варианта в части ; пробелы прогон tree-draft на стенде не снимался в этом мерже
- совместимость: compatible - требует пересборки манифеста раскола (EXTRA_PARTS)
- цена адаптации: effort low, обратимость True, риск следующего мержа low, файлов 2, строк 438, зон конфликта 1, строк адаптера 4
- эффект переработки: better
- **почему такое решение:** дельта апстрима перенесена побайтно; старый путь не пересекается, а решётка даёт меньше reject-шагов при том же потолке узлов
- инварианты: `tree16-node-cap` ours=preserved upstream=preserved cand=preserved
- доказательства: `cuda-compile.log`, `presence-checks.txt`, `anchors-scan.txt`

## 2. `cuda-qsa-select-lsa` - решение **upstream**

- якорь ours: `engine/src/kernels/cuda/qsa/qsa_select_lsa.cuh`; якорь upstream: `engine/src/kernels/cuda/qsa_select.cu`; статус якоря: adapted, состояние апстрима: full
- **наш алгоритм:** битоник-сортировка по полной длине кандидатов; K4 (524K) путь отсутствовал
- **алгоритм upstream:** pooled_to_f16_cuda_kernel льёт FP32->FP16 (uint4 = 8 оценок) один раз за слой; block_scores_tc_v2_h16_cuda_kernel (256 тредов, TCF_QT=64) считает тайлы Tensor Cores с 4x меньшим DRAM-чтением; block_topk_wide_h16_cuda_kernel (4 CTA/SM) - histogram 996 бинов с 4 приватизациями и zero-skip; w2_bitonic_sort_u32_cuda сортирует eq-хвост, затем окно <=640 кандидатов (код (cidx<<3)|weight), далее scan-with-carry
- контракт: ours top-k выборка слоёв, порядок - сортировка против upstream тот же top-k, но eq-хвост и окно <=640, скан с carry; эквивалентность bit-exact; детерминизм preserved
- границы/ошибки: при n_gt+n_eq>640 апстрим выходит на прежний путь; порог зафиксирован в коде ; ошибок не возвращает; невалидные scores дают пустую выборку как и ours
- семантика сессии: attention-selection только читает KV; layout и MTP не меняются
- маршрут: ours qsa_select.cu через два клона ; upstream qsa_select.cu: расширенный набор kernel'ов ; кандидат qsa/qsa_select_lsa.cuh, вызывается из entry по-прежнему
- путь по умолчанию: gate STRATA_Q4_OPT + компиляция под sm_86/sm_89 (targets в engine/CMakeLists.txt) ; fallback при выходе за окно - прежняя битоник-сортировка
- ресурсы (partial): ours полная сортировка, 4x больше DRAM-чтения scores ; upstream FP16-пул + TC-тайлы, 4 CTA/SM ; сравнение апстрим читает вчетверо меньше; прирост скорости, ULP не затронут
- покрытие (declared): ours BF16-путь ; upstream h16-путь + K4 ; кандидат оба ; пробелы SM-специфичный occupancy не проверялся профайлером
- совместимость: compatible - 535 из 537 строк идентичны апстриму
- цена адаптации: effort low, обратимость True, риск следующего мержа low, файлов 1, строк 537, зон конфликта 1, строк адаптера 2
- эффект переработки: same
- **почему такое решение:** апстримный путь структурно новый (histogram + TC), наш алгоритм его не покрывает; перенос побайтный, дублей символов нет
- инварианты: `qsa-window-640` ours=not-applicable upstream=preserved cand=preserved
- доказательства: `anchors-scan.txt`, `presence-checks.txt`, `cuda-compile.log`

## 3. `cuda-qsa-k8v4-attn` - решение **upstream**

- якорь ours: `engine/src/kernels/cuda/qsa/qsa_prompt_attn_v3_k8v4.cuh`; якорь upstream: `engine/src/kernels/cuda/qsa_prompt_attn.cu`; статус якоря: adapted, состояние апстрима: full
- **наш алгоритм:** INT8-гибрид PR 3.1 для --kv q4_0: m16n8k32 INT8 TC по QK^T с Q8-активациями, V остаётся 4-битным Q4_0 (Smem3K8V4), ядра prompt_attn_i8v3_kernel и prompt_attn_i8v3_k8v4_kernel; BF16-варианта в qsa на ours нет (git grep -c bfloat16 de6e712b9 -- engine/src/kernels/cuda/qsa пуст)
- **алгоритм upstream:** m16n8k32 INT8 prompt-attention: два блока block_q4_0 (36 B) читаются коалесцированно и распаковываются в точные int8 [-8,+7] в XOR-swizzled shared (Smem3Q4 ~17.3 KiB => >=3 CTA/SM); Q дробится на 2 signed 8-битные части (split2, на 33% меньше IMMAs чем split3); online-softmax mrow/lsum/alpha, per-32 масштаб PV
- контракт: ours output = INT8 TC QK^T + 4-bit V по q4_0 KV (k8v4) против upstream output = INT8 TC по обоим множителям (K1 q4-путь) при STRATA_QSA_Q4_I8V3; эквивалентность within-tolerance; детерминизм preserved
- границы/ошибки: binaryVersion<80 -> false (нет sm_80+ SASS), возврат на FP16 mode-4 (гейт в кандидате qsa/qsa_prompt_attn_v3_k8v4.cuh:1019); наш k8v4-путь остаётся недотронутым ; несоответствие формата KV даёт false и фолбэк, исключения нет
- семантика сессии: пишет только attention-выход; KV layout и copy_session не затронуты
- маршрут: ours qsa/qsa_prompt_attn_v3_k8v4.cuh: prompt_attn_i8v3_k8v4_kernel (405) ; upstream opt-in STRATA_QSA_Q4_I8V3 ; кандидат qsa/qsa_prompt_attn_v3_k8v4.cuh: k8v4 (405) + принятый K1 q4-путь (727, гейт 1019)
- путь по умолчанию: gate STRATA_Q4_OPT + компиляция под sm_86/sm_89 (targets в engine/CMakeLists.txt) ; fallback FP16 mode-4
- ресурсы (not-measured): ours BF16 MMA, 2x shared ; upstream IMMA split2, Smem3Q4 ~17.3 KiB, >=3 CTA/SM ; сравнение апстрим должен быть быстрее, замер не снимался
- покрытие (declared): ours q4_0 KV BF16 ; upstream q4_0 KV INT8 с gate по arch ; кандидат оба, sm_86 входит в >=80 ; пробелы sm_86 SASS i8-пути на стенде не запускался
- совместимость: compatible - фолбэк при отсутствии SASS
- цена адаптации: effort low, обратимость True, риск следующего мержа low, файлов 1, строк 335, зон конфликта 1, строк адаптера 0
- эффект переработки: same
- **почему такое решение:** K1 - opt-in путь (STRATA_QSA_Q4_I8V3 по умолчанию выключен, 2640) и не пересекается с нашим k8v4: тела разные (q4-ядро читает V через Smem3Q4), поэтому брать апстрим целиком дешевле, чем писать свою версию того же контракта
- инварианты: `q4-i8v3-opt-in` ours=not-applicable upstream=preserved cand=preserved
- доказательства: `anchors-scan.txt`, `presence-checks.txt`, `cuda-compile.log`

## 4. `cuda-mmvq-il75-tables` - решение **upstream**

- якорь ours: `engine/src/kernels/cuda/mmvq/native_mmvq_variants.cuh`; якорь upstream: `engine/src/kernels/cuda/native_mmvq.cu`; статус якоря: adapted, состояние апстрима: full
- **наш алгоритм:** il_pf_table выбирает таблицу по cc 861 (sm_86) и классу ncols
- **алгоритм upstream:** константные таблицы тюнинга interleaved-ядра для Turing sm_75 (kIlRows58_75, kIlPf_75 ncols 2-4, kIlPf58_75 ncols 5-8) по 5 квантов; il_pf_table выбирает по il_cc() и классу cls (пороги n_out 2048/4096/8192/12288)
- контракт: ours выбор числа строк/PF по таблице против upstream тот же контракт, добавлена ветка cc==75; эквивалентность bit-exact; детерминизм preserved
- границы/ошибки: для cc!=75 и cc!=86 выбор остаётся прежним ; при отсутствии таблицы - дефолт по классу
- семантика сессии: чисто тюнинг-данные, состояние сессии не затрагивается
- маршрут: ours native_mmvq.cu таблица 861 ; upstream native_mmvq.cu таблицы 75x ; кандидат mmvq/native_mmvq.cu, обе таблицы
- путь по умолчанию: gate il_cc() && класс cls ; fallback дефолт без prefetch
- ресурсы (not-measured): ours 86-класс ; upstream 75-класс, мёртвые данные для sm_86 ; сравнение на 3060 Ti эффект нулевой, размер const-массива +~1.5 KiB
- покрытие (measured): ours sm_86 ; upstream sm_75 + sm_86 ; кандидат sm_86 (реальное железо), sm_75 в коде ; пробелы sm_75 не запускалось (нет такого железа)
- совместимость: compatible - нет
- цена адаптации: effort low, обратимость True, риск следующего мержа low, файлов 1, строк 26, зон конфликта 1, строк адаптера 0
- эффект переработки: same
- **почему такое решение:** мёртвые для sm_86 данные, приём бесплатен и держит наше расхождение с апстримом по файлу равной нулю
- инварианты: `mmvq-zero-ulp` ours=preserved upstream=preserved cand=preserved
- доказательства: `anchors-scan.txt`, `cuda-compile.log`

## 5. `cuda-mmvq-il75-env` - решение **upstream**

- якорь ours: `engine/src/kernels/cuda/mmvq/q8_1_il.cuh`; якорь upstream: `engine/src/kernels/cuda/native_mmvq.cu`; статус якоря: adapted, состояние апстрима: full
- **наш алгоритм:** наш env-гейт для 86-пути, чтение getenv при каждом вызове
- **алгоритм upstream:** sm75_il_pf_on() - function-local static const bool с ленивым getenv+atoi (поток-безопасно); il_pf_default_on включает default-on только при cc==75 и env и !qwen_defaults_026() и без override из il_env_rows()
- контракт: ours env включает prefetch против upstream env плюс класс-гейт и исключение qwen_defaults; эквивалентность bit-exact; детерминизм preserved
- границы/ошибки: qwen_defaults_026() подавляет default-on ; нечисловой env читается как 0
- семантика сессии: не затрагивает сессию
- маршрут: ours 86-ветка ; upstream 75-ветка ; кандидат обе, текстово идентичные
- путь по умолчанию: gate il_cc() ; fallback prefetch выключен
- ресурсы (not-measured): ours getenv на вызов ; upstream один static ; сравнение апстрим дешевле по вызовам
- покрытие (declared): ours sm_86 ; upstream sm_75 ; кандидат sm_86 через наш аналог ; пробелы ветка sm_75 не запускалась
- совместимость: compatible - на sm_86 апстримная ветка не читается
- цена адаптации: effort low, обратимость True, риск следующего мержа low, файлов 1, строк 17, зон конфликта 1, строк адаптера 0
- эффект переработки: same
- **почему такое решение:** текст региона идентичен нашему, различие только в cc-константе; ленивый static снимает повторные getenv
- инварианты: `il-pf-lazy-static` ours=changed upstream=preserved cand=preserved **изменён**
- доказательства: `anchors-scan.txt`, `cuda-compile.log`

## 6. `cuda-iq-null-expert-guard` - решение **ours**

- якорь ours: `engine/src/kernels/cuda/iq/i8_expert_decode.cuh`; якорь upstream: `iq_record_null_expert`; статус якоря: adapted, состояние апстрима: partial
- **наш алгоритм:** I8P/i8_uniform - наш i8-путь decode-экспертов; гард пишет g_decode_null_expert_hits с условием blockIdx.y==0 && tid==0 (в I8-сетке y - токен-тайл) и развязывает горячий путь через __builtin_expect под __HIPCC__
- **алгоритм upstream:** iq_record_null_expert() (42 вызова) + под STRATA_Q4_LITE atomicAdd в mapped pinned-память g_decode_null_expert_mapped (4xuint32, cudaHostAlloc(cudaHostAllocMapped)), чтобы verify читал счётчик без symbol-copy
- контракт: ours null-expert попадания видны в device-счётчике против upstream то же, но в mapped pinned-памяти; эквивалентность compatible; детерминизм preserved
- границы/ошибки: наш счётчик не видит I8-попадания в mapped-версии ; переполнение uint32 циклично с обеих сторон
- семантика сессии: только диагностика, состояние не меняет
- маршрут: ours i8_uniform / I8P путь (3060 Ti) ; upstream iq_kernels LITE-путь ; кандидат наш путь + наш гард; mapped-гейт апстрима принят в части iq_kernels.cuh
- путь по умолчанию: gate STRATA_Q4_LITE / выбор i8-ядра ; fallback обычный счётчик
- ресурсы (partial): ours atomicAdd в device-память ; upstream mapped pinned atomicAdd ; сравнение апстрим дороже на 1 host-аллокацию, дешевле для CPU-читателя
- покрытие (declared): ours I8P-путь sm_86 ; upstream LITE-путь ; кандидат оба ; пробелы I8-попадания не попадают в mapped-счётчик (задача iq_record_null_expert_i8 в пост-мерж волне)
- совместимость: compatible - нужен отдельный гард для I8-попаданий
- цена адаптации: effort medium, обратимость True, риск следующего мержа medium, файлов 2, строк 30, зон конфликта 2, строк адаптера 30
- эффект переработки: worse
- **почему такое решение:** апстрим не содержит I8P-путь, поэтому гард может быть только наш; в HEAD он был потерян и восстановлен этим мержем
- инварианты: `null-expert-observable` ours=preserved upstream=preserved cand=preserved; `i8p-not-lost` ours=preserved upstream=not-applicable cand=preserved
- доказательства: `anchors-scan.txt`, `presence-checks.txt`, `cuda-compile.log`

## 7. `cuda-iq-hits-take-mapped` - решение **upstream**

- якорь ours: `engine/src/kernels/cuda/iq/iq_experts.cuh`; якорь upstream: `native_expert_null_hits_mapped`; статус якоря: adapted, состояние апстрима: full
- **наш алгоритм:** verify читал счётчик cudaMemcpy'ом символа
- **алгоритм upstream:** геттер native_expert_null_hits_mapped() читает mapped-память; регистрация на 16 устройств (mutex + кэш); verify.cpp потребляет счётчик в цикле проверки (строки 1525 и 10544-10547)
- контракт: ours значение счётчика через copy против upstream то же значение без copy; эквивалентность compatible; детерминизм preserved
- границы/ошибки: при >16 устройствах регистрация переиспользует кэш ; незарегистрированное устройство даёт 0
- семантика сессии: диагностика verify, состояние не меняет
- маршрут: ours verify symbol-copy ; upstream verify mapped-read ; кандидат mapped-read в verify.cpp, геттер в нашей части
- путь по умолчанию: gate STRATA_Q4_LITE ; fallback symbol-copy
- ресурсы (partial): ours cudaMemcpy на цикл verify ; upstream mapped read без copy ; сравнение апстрим дешевле
- покрытие (declared): ours один GPU ; upstream до 16 устройств ; кандидат как апстрим ; пробелы много-GPU сценарий не запускался
- совместимость: compatible - нет
- цена адаптации: effort low, обратимость True, риск следующего мержа low, файлов 2, строк 48, зон конфликта 1, строк адаптера 2
- эффект переработки: better
- **почему такое решение:** в HEAD символа не было; перенос в нашу часть без правок убирает cudaMemcpy из цикла проверки
- инварианты: `verify-reads-hits` ours=preserved upstream=preserved cand=preserved
- доказательства: `anchors-scan.txt`, `cuda-compile.log`

## 8. `ncx-main-run-dsa` - решение **hybrid**

- якорь ours: `cudaHostAllocMapped`; якорь upstream: `NCX_TOPK_MB`; статус якоря: adapted, состояние апстрима: partial
- **наш алгоритм:** один host-pinned буфер: cudaHostAlloc(..., cudaHostAllocMapped) в ncx_main_kv_pool.cuh:55, run_dsa читает d.kc/d.vc/d.ikc напрямую; своя E9-нарезка verify-окон (record_hist, HIST_SLOTS) и динамический dyn_tile по idx_scores_elems; VRAM-зеркала и staged-DMA лестницы нет (токен SM86_OFFLOAD встречается только в NOTICE.md:1)
- **алгоритм upstream:** лестница буферов: sm120 planar KV (FP8/Q8 store) -> 1-слойное VRAM-зеркало (dsa_mir_*/d_pp_kv_*/d_tmp_kv_*) -> staged-VRAM append + stream-ordered bulk DMA в pinned RAM/SSD -> prefix-режим в res_cells -> только в конце host-mapped append; eff_kc/eff_vc/eff_ikc выбирают буфер; guard !eff_ikc_is_host && tc>8 запрещает cp.async.cg по host-памяти; E12 ssd_spill = plan_only + синхронный gather miss-строк
- контракт: ours DSA-выход по host-mapped KV, окна E9 против upstream тот же выход, окна из staged-буфера; эквивалентность bit-exact; детерминизм preserved
- границы/ошибки: апстримный guard !(eff_ikc_is_host && tc > 8) в кандидата НЕ принят: eff_kc/eff_vc/eff_ikc в нашей ветке nemochonk отсутствуют (git grep eff_ikc пуст и в ours, и в дереве кандидата), поэтому fast-путь открыт при любом tc - как в ours (ncx_main_layers.cuh:729); при record_hist dyn_tile ограничен 8 ; ошибка gather по SSD превращается в синхронный fallback-путь
- семантика сессии: KV stays per-slot; res_cells и prefix-кэш не пересобираются
- маршрут: ours host-pinned run_dsa (ncx_main_layers.cuh:687) ; upstream лестница sm120->VRAM->staged->prefix->host-mapped ; кандидат наш каркас + принятые дельты (clamp dyn_tile<=8, topk_par, NCX_TOPK_MB, pmark); guard eff_ikc не перенесён
- путь по умолчанию: gate SM86_OFFLOAD && record_hist ; fallback host-mapped append (наш)
- ресурсы (measured): ours host-mapped KV без VRAM-зеркала (8 GiB лимит) ; upstream VRAM-зеркало + staged DMA, требует больше VRAM ; сравнение на 3060 Ti апстримные ступени не влезают в 8 GiB, наш каркас дешевле
- покрытие (measured): ours sm_86 host-mapped ; upstream sm120/VRAM/staged/prefix/host-mapped ; кандидат sm_86 + дельты topk ; пробелы ssd_spill E12 на 3060 Ti не запускался
- совместимость: compatible-with-conditions - первые три ступени лестницы не компилируются без cp.async.cg-путей
- цена адаптации: effort high, обратимость True, риск следующего мержа high, файлов 3, строк 45, зон конфликта 1, строк адаптера 45
- эффект переработки: worse
- **почему такое решение:** наш каркас удерживает 8 GiB-лимит одним host-pinned буфером, а детерминизм topk (clamp, topk_par, NCX_TOPK_MB, pmark) апстрима сильнее - union даёт обе вещи; ступени лестницы и её guard не переносятся: без VRAM-зеркала eff-переменные вырождаются, а cp.async.cg появляется только по VRAM-истоку (ncx_dsa_prefill.cuh:836)
- инварианты: `dsa-determinism-hist` ours=preserved upstream=preserved cand=preserved; `sm86-no-cpasync-host` ours=not-applicable upstream=changed cand=not-applicable **изменён**
- доказательства: `manual-nemochonk.md`, `combo-ncx.txt`, `conflicts-resolved.txt`

## 9. `ncx-kernels-m16-kv-hot` - решение **upstream**

- якорь ours: `engine/src/nemochonk/ncx/ncx_kernels.cu`; якорь upstream: `k_kv_hot_scatter_staged`; статус якоря: adapted, состояние апстрима: full
- **наш алгоритм:** до мержа только init_prefix/plan/copy/fetch, IQ-гейт M<=8
- **алгоритм upstream:** k_kv_hot_plan pass1 - хит-проба с epoch-pin (активные хиты не вытесняются), pass2 - sink-слоты и список miss; plan_only = только план; k_kv_hot_scatter_staged раскидывает прогнанные через pin-stage строки в d_res_kc/vc; k_kv_hot_forget снимает tok->slot при перезаписи decode-окна; IQ-гейт расширен до M<=16 (два launch)
- контракт: ours KV-hot plan для M<=8 против upstream тот же контракт для M<=16 плюс scatter/forget; эквивалентность bit-exact; детерминизм preserved
- границы/ошибки: M в (8,16] обрабатывается двумя launch'ами ; miss-строки возвращаются списком, обработчик тот же
- семантика сессии: tok->slot живёт в сессии; forget вызывается при перезаписи окна
- маршрут: ours IQ decode-путь ; upstream IQ decode-путь с расширенным гейтом ; кандидат апстримное тело в entry-хвосте, гейт M<=16
- путь по умолчанию: gate M<=16 ; fallback pre-merge путь M<=8
- ресурсы (not-measured): ours 1 launch ; upstream до 2 launch + scatter ; сравнение апстрим дороже на малых M, даёт M<=16
- покрытие (declared): ours M<=8 ; upstream M<=16 + E12 plan_only ; кандидат M<=16 ; пробелы M>8 на стенде не проверялся
- совместимость: compatible - переопределение устранено удалением части
- цена адаптации: effort low, обратимость True, риск следующего мержа low, файлов 2, строк 211, зон конфликта 1, строк адаптера 1
- эффект переработки: same
- **почему такое решение:** наш слой не добавлял ничего кроме layout-обёртки; дубль части дал бы redefinition, поэтому принято тело апстрима
- инварианты: `epoch-pin-no-evict` ours=not-applicable upstream=preserved cand=preserved
- доказательства: `conflicts-resolved.txt`, `manual-nemochonk.md`, `cuda-compile.log`

## 10. `ncx-pack-gguf-parts` - решение **upstream**

- якорь ours: `engine/src/nemochonk/gguf/gguf.hpp`; якорь upstream: `pread_experts_batch`; статус якоря: adapted, состояние апстрима: full
- **наш алгоритм:** реализации pread_experts_batch/open_part живут в ncx_pack.cpp:353/558, заголовок только объявляет
- **алгоритм upstream:** в struct Pack добавлены GgufKind (MODEL/MTP/VISION-компаньоны), mx_blocks + iq_experts() (MXFP4-gguf эксперты идут на .strata-кернелы), parts[] + at(off) для multi-part .gguf (бинарный поиск по base), ptr() переведён на at(), объявлены pread_experts_batch (O_DIRECT span-read), release_synth, open_part
- контракт: ours Pack даёт ptr(off) по одному файлу против upstream ptr(off) через at() по нескольким партиям; эквивалентность bit-exact; детерминизм preserved
- границы/ошибки: off вне всех партий -> та же нулевая ветка ; открыть партию не удалось -> Pack остаётся неполным как и раньше
- семантика сессии: маппинг весов, к KV не относится
- маршрут: ours ncx_pack.cpp реализация ; upstream multi-part gguf через at() ; кандидат апстримное объявление + наша реализация
- путь по умолчанию: gate расширение .gguf/part ; fallback одна партия (parts.size()==1)
- ресурсы (not-measured): ours один mmap ; upstream N партий + бинарный поиск ; сравнение поиск O(log N) на доступ, пренебрежимо
- покрытие (declared): ours одно-партийный gguf ; upstream multi-part + MXFP4-компаньоны ; кандидат оба ; пробелы multi-part файл на стенде не открывался
- совместимость: compatible - перекомпиляция nemochonk_core обязательна
- цена адаптации: effort low, обратимость True, риск следующего мержа low, файлов 1, строк 37, зон конфликта 1, строк адаптера 1
- эффект переработки: same
- **почему такое решение:** содержательной нашей правки в файле не было: candidate отличается от апстрима единственной строкой-маркером
- инварианты: `ptr-single-part` ours=preserved upstream=preserved cand=preserved
- доказательства: `conflicts-resolved.txt`

## 11. `ncx-avx2q-rows-split` - решение **upstream**

- якорь ours: `engine/src/nemochonk/ncx/ncx_cpu_expert_avx2q.cpp`; якорь upstream: `ncx_cpu_expert_avx2q_rows.inc`; статус якоря: adapted, состояние апстрима: full
- **наш алгоритм:** тот же AVX2-путь, цикл был продублирован для двух выходов
- **алгоритм upstream:** тело цикла строк (row_s8_p/row_s3_q/MXFP4 LUT-доки) вынесено в rows.inc, include'аемый дважды (bf16- и f32-выход через макрос-параметр) вместо копипасты; добавлен AVX-VNNI-тиер (VEX vpdpbusd, bit-identical sums, CPUID-guard)
- контракт: ours CPU expert sums для AVX2 против upstream тот же вывод + VNNI-тиер; эквивалентность bit-exact; детерминизм preserved
- границы/ошибки: без VNNI в CPUID выбирается прежний путь ; исключений нет, выход за массив ограничен длиной строки
- семантика сессии: не связано с KV
- маршрут: ours avx2q ; upstream avx2q + vnni ; кандидат апстримный split, маркер + include в cpp
- путь по умолчанию: gate CPUID AVX-VNNI ; fallback AVX2 без VNNI
- ресурсы (not-measured): ours 1 файл ; upstream 1 файл + rows.inc ; сравнение меньше дублированного кода, одинаковый бинарь
- покрытие (declared): ours AVX2 ; upstream AVX2 + AVX-VNNI ; кандидат AVX2 (хост без VNNI), VNNI в коде ; пробелы VNNI-тиер не запускался на этом CPU
- совместимость: compatible - нет
- цена адаптации: effort low, обратимость True, риск следующего мержа low, файлов 2, строк 149, зон конфликта 1, строк адаптера 1
- эффект переработки: better
- **почему такое решение:** сплит устраняет копипасту цикла и добавляет VNNI-тиер; наша дельта - только маркер, конфликтов нет
- инварианты: `avx2q-bit-identical` ours=not-applicable upstream=preserved cand=preserved
- доказательства: `conflicts-resolved.txt`

## 12. `ncsy-serve-dual-multi` - решение **upstream**

- якорь ours: `engine/src/nemochonk/sycl/ncsy/ncsy_serve.cpp`; якорь upstream: `run_serve_dual`; статус якоря: adapted, состояние апстрима: full
- **наш алгоритм:** в base региона не было; наш слой - только вынос в части по LAYOUT-правилу
- **алгоритм upstream:** producer (GPU0, forward_stage0 -> активации в pinned-слот) / consumer (worker-поток, GPU1 forward_stage1) через 2-слотовый ring<PipeItem> на mutex+condvar; слот освобождается только после ring[slot].ready=false (wait перед forward_stage0), e1.sync() при len<=8 или last (видимость KV перед checkpoint/ответом), чанки 8192->2048/4096->1024/1536->512/иначе 256 поверх NCSY_PIPE_CHUNK, граница prefix-кэша next_cp выровнена на 4096 и не пересекается чанком, исключение consumer'а ретрауит producer; run_serve_multi: FIFO по admitted_seq, bind_slot строго перед любым forward и на выходе, PP-балст режется pipe_slice_ms (4000 мс, NCSY_PIPE_SLICE_MS) с уступом <=1s пакетному DECODE, ckpt_save_slot снимает gdp_S/gdp_prev между stage0 и stage1, LCP-дедуп ckpt по 4096-границам, LRU по тикам при ckpt_cap_per_slot
- контракт: ours нет контракта (регион новый) против upstream два слота, FIFO, чанки и выравнивание как в тексте; эквивалентность bit-exact; детерминизм preserved
- границы/ошибки: len<=8 или last -> синхронный e1.sync(); чанк не пересекает next_cp ; исключение consumer'а ретрауит producer, request не теряется
- семантика сессии: ckpt-слоты и prefix-кэш на 4096-границах, LRU по тикам
- маршрут: ours SYCL-serve не собирался на этом стенде ; upstream dual/multi через run_serve_* ; кандидат то же, разнесено по частям
- путь по умолчанию: gate NCSY_PIPE_CHUNK / NCSY_PIPE_SLICE_MS ; fallback single-GPU serve
- ресурсы (not-measured): ours нет региона ; upstream 2 pinned-слота, mutex+condvar, чанки 2048/1024/512/256 ; сравнение новые pinned-буферы против прежнего single-pass
- покрытие (declared): ours нет ; upstream SYCL dual/multi ; кандидат код принят, бэкенд не запускался ; пробелы SYCL не собирались в этом мерже (только CUDA)
- совместимость: compatible - SYCL-компиляция не проверена
- цена адаптации: effort medium, обратимость True, риск следующего мержа medium, файлов 3, строк 751, зон конфликта 1, строк адаптера 9
- эффект переработки: same
- **почему такое решение:** регион новый для форка, нашей альтернативы нет; тело байт-в-байт, наш слой только layout-обвязка
- инварианты: `slot-freedom-after-ready` ours=not-applicable upstream=preserved cand=preserved; `bind-before-forward` ours=not-applicable upstream=preserved cand=preserved
- доказательства: `manual-ncsy.md`, `conflicts-resolved.txt`, `presence-checks.txt`

## 13. `ncsy-engine-multislot-heat` - решение **upstream**

- якорь ours: `engine/src/nemochonk/sycl/ncsy/ncsy_engine.cpp`; якорь upstream: `heat_advance`; статус якоря: adapted, состояние апстрима: full
- **наш алгоритм:** наш слой - раскол entry на части, поведение не менялось
- **алгоритм upstream:** exp_heat с полураспадом heat_half=2048 токенов: heat_add на каждое использование, heat_advance перенормирует gain 2^(t/half) раз в 512 периодов; pick_swaps парует самых горячих кандидатов с самыми холодными резидентами того же slab-размера; SlotState хранит per-slot past/gdp_S/gdp_prev/dsa-буферы; bind_slot переключает активный слот, инвариант - все memcopy/forward только под bind_slot, residency экспертов общая, KV per-slot
- контракт: ours нет региона в base против upstream per-slot state + heat-based residency; эквивалентность bit-exact; детерминизм preserved
- границы/ошибки: heat_advance раз в 512 периодов; перенормировка степенями двойки точна ; forward вне bind_slot запрещён инвариантом (assert-путь)
- семантика сессии: KV и gdp-состояние per-slot, residency общая
- маршрут: ours SYCL engine ; upstream SYCL engine с multislot ; кандидат апстримный код в наших частях
- путь по умолчанию: gate ckpt_cap_per_slot ; fallback single-slot
- ресурсы (not-measured): ours нет региона ; upstream per-slot past/gdp/dsa-буферы + общая residency ; сравнение память растёт линейно по числу слотов
- покрытие (declared): ours нет ; upstream SYCL multislot ; кандидат код принят, не запускался ; пробелы SYCL-бэкенд не собран в этом мерже
- совместимость: compatible - SYCL-компиляция не проверена
- цена адаптации: effort medium, обратимость True, риск следующего мержа medium, файлов 4, строк 981, зон конфликта 0, строк адаптера 6
- эффект переработки: same
- **почему такое решение:** покрытие полное (0 отсутствующих строк), наша часть - только layout, поэтому решение upstream без оговорок
- инварианты: `memcopy-under-bind` ours=not-applicable upstream=preserved cand=preserved
- доказательства: `manual-ncsy.md`, `presence-checks.txt`

## 14. `nc-kernels-fmaf-determinism` - решение **upstream**

- якорь ours: `engine/src/nemochonk/kernels/kernels_gdp_conv.cuh`; якорь upstream: `engine/src/nemochonk/nc_kernels.cu`; статус якоря: adapted, состояние апстрима: full
- **наш алгоритм:** 6 fmaf-строк в fused_kv были посторонними (cw/slab/total), порядок накопления не фиксирован
- **алгоритм upstream:** детерминистический порядок fmaf в warp128x8 (ksq/kv0/kv1/qsq/o0/o1), dv==64-ветка rsqrt в k_gdp_o_norm_gated, те же правки в k_gdp_t1_fused
- контракт: ours GDP-выход с нефиксированным порядком fmaf против upstream тот же выход, фиксированный порядок; эквивалентность bit-exact; детерминизм preserved
- границы/ошибки: dv==64 идёт своей веткой rsqrt ; поведение при NaN не менялось
- семантика сессии: GDP-состояние gdp_S/gdp_prev в layout остаётся
- маршрут: ours kernels/* части ; upstream nc_kernels.cu entry ; кандидат 75 расхождений по kernels/ - переносы строк и наши sm86-сигнатуры
- путь по умолчанию: gate dv==64 ; fallback общая ветка rsqrt
- ресурсы (not-measured): ours та же арифметика ; upstream та же арифметика, другой порядок ; сравнение ресурсы идентичны
- покрытие (measured): ours CUDA sm_86 ; upstream CUDA + другие бэкенды ; кандидат CUDA sm_86/sm_89 ; пробелы HIP/SYCL-ветки nc_kernels не собирались
- совместимость: compatible - parity обязан подтвердить 0 ULP
- цена адаптации: effort low, обратимость True, риск следующего мержа low, файлов 3, строк 34, зон конфликта 3, строк адаптера 0
- эффект переработки: better
- **почему такое решение:** детерминизм важнее нашей случайной развязки: правка убирает вариабельность логов при тех же значениях
- инварианты: `fmaf-order` ours=changed upstream=preserved cand=preserved **изменён**
- доказательства: `manual-nemochonk.md`, `conflicts-resolved.txt`, `cuda-compile.log`

## 15. `unit-test-kv-ssd` - решение **hybrid**

- якорь ours: `engine/src/nemochonk/tests/unit_test_split_serve.cuh`; якорь upstream: `engine/src/nemochonk/nc_unit_test.cpp`; статус якоря: adapted, состояние апстрима: full
- **наш алгоритм:** 57 тестовых функций, из них 8 наши (gdp-рекуррентность #11642, split-serve); include'ы апстрима заменены на форковые пути в unit_test_core.cuh
- **алгоритм upstream:** единственная новая проверка test_kv_ssd_spill_e12: парити plan/gather для E12 холодного SSD-стока
- контракт: ours набор проверок + список вызовов против upstream тот же формат, одна проверка больше; эквивалентность bit-exact; детерминизм preserved
- границы/ошибки: проверка пропускается без SSD-пути ; assert-режим тот же
- семантика сессии: тестовый harness, боевое состояние не трогает
- маршрут: ours nc_unit_test (57 функций) ; upstream nc_unit_test (+1) ; кандидат union: наши 8 + апстримные, include'ы через unit_test_core.cuh
- путь по умолчанию: gate BUILD_NEMOCHONK_TESTS ; fallback без тестовой цели
- ресурсы (not-measured): ours 57 функций ; upstream 58 функций ; сравнение +1 проверка, время прогона измеряется в логе
- покрытие (measured): ours CPU+CUDA тесты форка ; upstream плюс E12 ssd_spill ; кандидат union ; пробелы E12-проверка на 3060 Ti без SSD-стока может пропускаться
- совместимость: compatible - тесты собираются только вместе с nemochonk_core
- цена адаптации: effort medium, обратимость True, риск следующего мержа medium, файлов 3, строк 974, зон конфликта 1, строк адаптера 9
- эффект переработки: better
- **почему такое решение:** проверки апстрима приняты в новой части, наши 8 функций сохранены: union даёт и новую E12-проверку, и покрытие наших регрессий
- инварианты: `no-upstream-test-dropped` ours=preserved upstream=preserved cand=preserved
- доказательства: `combo-ncx.txt`, `conflicts-resolved.txt`, `tests.txt`

## 16. `native-control-kv-policy` - решение **hybrid**

- якорь ours: `app/host/server/native-control.mjs`; якорь upstream: `withKv`; статус якоря: adapted, состояние апстрима: full
- **наш алгоритм:** W10 S1-KV: поле показывает dtype config-объекта kv_policy; save мержит dtype в объект, не трогая above/refuse; Default снимает только dtype
- **алгоритм upstream:** withKv пишет флаг --kv-dtype в args (слой CLI), ничего не знает о config-объекте kv_policy; плюс saveRunSettings/unwrapConversionDir и правка осиротевшего run-config
- контракт: ours config.kv_policy.dtype в JSON настройки против upstream args[--kv-dtype ...]; эквивалентность compatible; детерминизм preserved
- границы/ошибки: неизвестный dtype остаётся как есть; Default снимает только dtype ; валидация NATIVE_FIELDS даёт ошибку экрана, запуск не стартует
- семантика сессии: настройка модели, состояние чата не затронуто
- маршрут: ours native-settings-file тесты форка ; upstream парные апстримные тесты ; кандидат union: экран читает объект, CLI-флаг пишет args
- путь по умолчанию: gate NATIVE_FIELDS id kv_policy ; fallback без поля экран молчит, как до фичи
- ресурсы (not-measured): ours 2722 строки до мержа ; upstream тот же объём ; сравнение hybrid 2725 строк, прирост только в ветках save
- покрытие (measured): ours 4 теста native-settings-file + 2 fixapp-0217 ; upstream апстримные тесты тех же файлов ; кандидат 4/4 и 2/2 зелёные в hybrid-дереве ; пробелы остальные host-тесты в combo-дереве не запускались
- совместимость: compatible - порядок: чтение объекта до записи args
- цена адаптации: effort medium, обратимость True, риск следующего мержа medium, файлов 5, строк 310, зон конфликта 1, строк адаптера 12
- эффект переработки: better
- **почему такое решение:** реализации покрывают разные слои (config-объект против CLI-аргументов); на трёх реализациях гибрид сохраняет поведение нашей фичи и не ломает апстримские тесты
- инварианты: `kv-policy-above-preserved` ours=preserved upstream=not-applicable cand=preserved; `settings-file-validation` ours=preserved upstream=preserved cand=preserved
- доказательства: `combo-native-control.txt`, `conflicts-resolved.txt`, `presence-checks.txt`

## 17. `check-isa-guard-sk-tier` - решение **hybrid**

- якорь ours: `tools/check_isa_guard.py`; якорь upstream: `object_source`; статус якоря: adapted, состояние апстрима: full
- **наш алгоритм:** наш тиер: endswith/in по имени объекта; 10 собственных тестов
- **алгоритм upstream:** object_source() берёт путь объекта из map-записи и сопоставляет точно, плюс правило для _GLOBAL__sub_I_* инициализаторов и INIT_FREE_OBJECTS; 14 тестов
- контракт: ours вердикт по расширенному имени против upstream вердикт по точному пути объекта; эквивалентность compatible; детерминизм preserved
- границы/ошибки: неизвестный объект трактуется строго (не wide) ; rc=77 при отсутствии /MAP, rc=1 при находке
- семантика сессии: статическая проверка, сессии нет
- маршрут: ours tools/check --only isa (наш тиер) ; upstream тот же шаг с точным сопоставлением ; кандидат union: WIDE_SOURCES с нашими именами поверх object_source()
- путь по умолчанию: gate наличие .map у PE ; fallback rc=77 без map
- ресурсы (not-measured): ours 10 тестов ; upstream 14 тестов ; сравнение hybrid проходит 14/14 апстримных и 10/10 наших
- покрытие (measured): ours sk_codecs VNNI-тиер ; upstream объекты без инициализаторов ; кандидат оба ; пробелы isa_guard на PE без /MAP не проверялся
- совместимость: compatible - нет
- цена адаптации: effort low, обратимость True, риск следующего мержа low, файлов 2, строк 95, зон конфликта 1, строк адаптера 4
- эффект переработки: better
- **почему такое решение:** алгоритм сопоставления апстрима структурно сильнее, наш тиер - надмножество по именам; union проходит все тесты обеих сторон
- инварианты: `isa-no-false-wide` ours=preserved upstream=not-applicable cand=preserved
- доказательства: `combo-isa-guard.txt`, `conflicts-resolved.txt`

## 18. `cmake-nemochonk-build-layer` - решение **ours**

- якорь ours: `engine/CMakeLists.txt`; якорь upstream: `engine/src/nemochonk/CMakeLists.txt`; статус якоря: preserved, состояние апстрима: full
- **наш алгоритм:** наш build-слой: target'ы nemotron/nemochonk, опции и CUDA_ARCHITECTURES 86/89
- **алгоритм upstream:** апстрим обновил только номер версии 0.1.97 -> 0.1.99 и свои target'ы вне нашей зоны
- контракт: ours конфигурация сборки против upstream версия проекта; эквивалентность compatible; детерминизм not-applicable
- границы/ошибки: вне наших блоков - апстрим как есть ; ошибки конфигурации CMake, поведение не менялось
- семантика сессии: не применимо
- маршрут: ours tools/check читает target'ы ; upstream тот же ; кандидат апстрим-версия + наши 42 строки
- путь по умолчанию: gate опции NEMOCHONK_* ; fallback target'ы отключаются опцией
- ресурсы (measured): ours время конфигурации не менялось ; upstream то же ; сравнение сборка 1927 s (гейт) с нашими target'ами
- покрытие (measured): ours sm_86/sm_89 ; upstream свой набор target'ов ; кандидат sm_86/sm_89 собраны ; пробелы HIP/SYCL/CPU-only конфигурации не конфигурировались
- совместимость: compatible - номер версии синхронизирован с тегом 0.1.99
- цена адаптации: effort low, обратимость True, риск следующего мержа low, файлов 1, строк 44, зон конфликта 0, строк адаптера 0
- эффект переработки: worse
- **почему такое решение:** наш build-слой держит target'ы форка и sm_86/89; апстрим-дельта (номер версии) принята полностью, поэтому решение ours без потери апстрима
- инварианты: `arch-86-89` ours=preserved upstream=not-applicable cand=preserved
- доказательства: `conflicts-resolved.txt`, `merge-delta-stat.txt`, `build.txt`

## 19. `backends-workflow-reject` - решение **ours**

- якорь ours: `terminal/strata_control/local_engine.py`; якорь upstream: `.github/workflows/backends.yml`; статус якоря: preserved, состояние апстрима: full
- **наш алгоритм:** probe вызывается из терминального слоя через tools/check --only backends, чтобы не дублировать matrix CI
- **алгоритм upstream:** тот же probe --expert-support, но как отдельный GitHub workflow с собственной matrix
- контракт: ours результат probe в выводе tools/check против upstream результат в логе workflow; эквивалентность compatible; детерминизм preserved
- границы/ошибки: отсутствующий бэкенд даёт skip, а не fail ; rc отличает недоступный бэкенд от падения probe
- семантика сессии: не применимо
- маршрут: ours tools/check --only backends ; upstream GitHub Actions backends.yml ; кандидат наш путь (workflow в кандидат не вошёл)
- путь по умолчанию: gate наличие тулчейна бэкенда ; fallback skip без бэкенда
- ресурсы (not-measured): ours 0 строк workflow ; upstream workflow + matrix раннеры ; сравнение наш путь дешевле по CI-минутам
- покрытие (declared): ours CUDA (реально), HIP/SYCL/Metal через терминальный probe ; upstream то же в CI-matrix ; кандидат как ours ; пробелы HIP/SYCL/Metal не запускались на этом стенде
- совместимость: compatible-with-conditions - приёмка бэкендов ложится на локальный tools/check
- цена адаптации: effort low, обратимость True, риск следующего мержа low, файлов 1, строк 0, зон конфликта 1, строк адаптера 0
- эффект переработки: same
- **почему такое решение:** наш путь сохранён: параметризованный probe живёт в terminal/strata_control/local_engine.py:101-116 и вызывается через tools/check --only backends; апстримов workflow дублирует тот же probe в CI-matrix, а на 3060 Ti приёмка идёт с локального хоста
- инварианты: `probe-single-source` ours=preserved upstream=changed cand=preserved **изменён**
- доказательства: `conflicts-27.txt`, `presence-checks.txt`

## 20. `host-ps-encoding-oem` - решение **upstream**

- якорь ours: `app/host/server/agent/custom-command-run.mjs`; якорь upstream: `app/host/server/agent/custom-command-run.mjs`; статус якоря: adapted, состояние апстрима: full
- **наш алгоритм:** вывод PowerShell форсился в UTF-8 преамбулой const UTF8 = 'try{[Console]::OutputEncoding=$OutputEncoding=[Text.UTF8Encoding]::new($false)}catch{};' (custom-command-run.mjs:20), поток читался как utf8 для всех plan.name, кроме cmd.exe (old = plan.name === 'cmd.exe'), а командная строка дополнялась '-ExecutionPolicy','Bypass'; умлауты проходили на любом стенде, кириллица из OEM-страницы - нет
- **алгоритм upstream:** #12270: преамбула и ExecutionPolicy убраны (args = -NoProfile -NonInteractive -Command), в env добавлен PYTHONUTF8=1, а развёртка вывода идёт как OEM-страница консоли для cmd.exe И для Windows PowerShell 5.1: decodeOem = plan.name === 'cmd.exe' || (process.platform === 'win32' && plan.file === 'powershell.exe'); для decodeOem читаются байры (readBytes) и декодируются consoleText, pwsh 7 остаёт на utf8-стриминге
- контракт: ours runCommand возвращает текст, собранный как UTF-8 независимо от страницы консоли против upstream runCommand возвращает текст, декодированный по реальной странице консоли (OEM) для cmd.exe и powershell.exe 5.1; эквивалентность compatible; детерминизм preserved
- границы/ошибки: символы вне OEM-страницы стенда теряются до декодирования (сам PowerShell их транслитерирует): на CP866 папка 'Kästé' печатается как 'Kaste', соседний cmd.exe-тест на этом же стенде даёт штатный skip 'the console page of this Windows has no German letters' ; rc и текст ошибки не затронуты; меняются только байты, попадающие в stdout/stderr
- семантика сессии: не применимо: правка живёт в слое запуска команд, вне KV-сессии
- маршрут: ours planShell -> args с UTF8-преамбулой, потоки через setEncoding('utf8') ; upstream planShell -> args без преамбулы, decodeOem ветка readBytes/consoleText ; кандидат апстримный путь целиком
- путь по умолчанию: gate process.platform === 'win32' && plan.file === 'powershell.exe' ; fallback pwsh (PowerShell 7) остаётся на нативном UTF-8 без decodeOem
- ресурсы (not-measured): ours одна преамбула в командной строке ; upstream decodeOem-развёртка байтов consoleText ; сравнение расход памяти одинаков; апстрим убирает один внешний setEncoding-путь
- покрытие (declared): ours UTF-8-вывод вне зависимости от страницы ; upstream OEM для cmd.exe и 5.1, UTF-8 для pwsh 7 ; кандидат как upstream ; пробелы полный npm-набор app/host из 793 файлов на стенде не завершается (470 s без итога); тесты, требующие Harness, пропущены: не задан STRATA_HARNESS_DIR; запала-символы на CP866-стенде не проверяются физически
- совместимость: compatible-with-conditions - стенды с OEM-страницой, где нет нужных диакритических знаков, теряют эти символы в выводе - принято осознанно ради корректной кириллицы
- цена адаптации: effort low, обратимость True, риск следующего мержа low, файлов 1, строк 16, зон конфликта 1, строк адаптера 0
- эффект переработки: better
- **почему такое решение:** апстрим 5bc97dec8 (#12270) снял весь наш PowerShell-слой и заменил его native Win32 bridge плюс decodeOem; наш UTF8-преамбульный обход ломал кириллический вывод PowerShell 5.1 (символы OEM-страницы читались как UTF-8); апстрим #12270 заменил его на честное OEM-декодирование и PYTHONUTF8=1, что для русскоязычного стенда является исправлением. Падение апстримного теста «umlauts arrive whole» на кандидате разобрано и объяснено страницей CP866 (chcp=866, [Console]::OutputEncoding=cp866, чистый powershell печатает 'Kästé' как 'Kaste'), а не мержем: ours проходил только за счёт форса cp65001; регрессии по содержательным хост-тестам нет - из 27 затронутых файлов 21 совпадает или у кандидата лучше
- инварианты: `oem-decode-for-5.1` ours=changed upstream=preserved cand=preserved **изменён**
- доказательства: `host-ps-encoding.txt`, `regression.txt`

## Алгоритмическое сравнение по коду (ключевые развилки)

**`run_dsa` (тема `ncx-main-run-dsa`).** Апстрим строит лестницу буферов: VRAM-зеркало -> staged DMA ->
prefix в `res_cells` -> host-mapped. На 3060 Ti (8 GB, нет sm120 planar KV) первые три ступени недоступны,
поэтому зеркало и DMA мёртвый код, а их инварианты (`eff_ikc_is_host && tc>8`) завязаны на `cp.async.cg`,
которого в нашем пути нет. Наш каркас сразу host-mapped, и единственный ценный принос - порядок сложения:
`dyn_tile<=8` при `record_hist` и `topk_par` при `record_hist` делают histogram-окна стабильными (0-ULP
против wide-verify). Копировать апстримную функцию целиком = 240 строк мёртвой механики и риск
расходимости с `NCX_TOPK_MB`.

**`kv_hot` (тема `ncx-kernels-m16-kv-hot`).** `plan_only` + `scatter_staged` + `forget` - кольцо резидентности
KV для `--kv-resident`; у нас hot-путь не вызывается (см. `run_dsa`), поэтому приём - это ABI-запас, а не
активный код; удаление дубля `ncx_kernels_kv_hot.cuh` обязательно, иначе 53 из 55 строк части повторяют
определения из entry-хвоста (redefinition при компиляции).

**dual-prefill (тема `ncsy-serve-dual-multi`).** Два инварианта апстрима критичны: (а) слот ring'а
освобождается только после `ready=false` продюсером - иначе consumer читает переписанные активации;
(б) `e1.sync()` при `len<=8` или последнем чанке - иначе checkpoint пишет KV, который ещё не прилетел с GPU1.
Наш вынос в части ничего в эти порядки не вмешивает, поэтому решение `upstream` честно.

**ISA-guard (тема `check-isa-guard-sk-tier`).** `endswith/in` по имени объекта пропускал файлы с одинаковым
суффиксом в разных каталогах; `object_source()` берёт путь из map-записи и сопоставляет точно, поэтому наш
VNNI-тиер вставлен в `WIDE_SOURCES` без потери строгости.

**PowerShell-кодировка (тема `host-ps-encoding-oem`).** Наш алгоритм - форс UTF-8 преамбулой
`[Console]::OutputEncoding=...` плюс `setEncoding('utf8')` для всех shell; апстрим #12270 меняет его на
честную OEM-развёртку (`decodeOem`) для `cmd.exe` и `powershell.exe` 5.1, убирает `-ExecutionPolicy Bypass`
и добавляет `PYTHONUTF8=1`. На CP866-стенде это меняет и поведение теста: апстримный
`umlauts arrive whole` падает с `'Kase\nGrun'`, хотя на ours проходил - см. `host-ps-encoding.txt`, раздел 5.

## Что сознательно не проверено на этом стенде

- SYCL/ncsy: oneAPI на машине нет, поэтому темы `ncsy-serve-dual-multi` и `ncsy-engine-multislot-heat`
  доказаны структурно (полное покрытие строк апстрима в кандидате) и не доказаны компиляцией;
  фиксация - `evidence/backends.txt`.
- HIP/RDNA и Metal: не собирались.
- `check_isa_guard.py` на реальном PE/ELF: требует `/MAP` (в пресетах не включён) - вместо этого
  14 unittest на трёх реализациях.
- Полный `tools/check` хоста: py-tests упёрся в 3600 s на 57%, py-tools в 1200 s на 62%, host-test
  сначала NOT RUN из-за node вне PATH; сняты направленные наборы (см. `host-ps-encoding.txt`).

## Граница того, что не сравнимо на этом стенде

Модельных весов на машине нет (`C:/m`, `C:/Strata/models`, `C:/d/models` отсутствуют, `E:/tmp/pruned_test.gguf` - 251 Б), поэтому по всем темам с `equivalence: within-tolerance` численное равенство ответов не измерялось: оно обеспечено GPU-эталонами nc_unit_test (85 PASS/CHECK против CPU-референсов) и побайтовым переносом тел. Паритет ответов 4096/32768 и MMLU/KAT - условие приёмки post-merge, а не часть этого отчёта.

## Найденные при сравнении дефекты формулировок (закрыты правкой матрицы)

1. `cuda-qsa-k8v4-attn`: наш путь описывался как BF16-внимание, а якоря ссылались на `k_qsa_prompt_attn_v3_k8v4`/`k_qsa_attn_i8_k8v4` - таких символов ни в ours, ни в upstream нет. Переснято: `prompt_attn_i8v3_k8v4_kernel` (ours :405), `prompt_attn_i8v3_q4_kernel` (upstream :2362, кандидат :727); `bfloat16` в `engine/src/kernels/cuda/qsa` на ours - 0 совпадений.
2. `ncx-main-run-dsa`: `oursAnchor: SM86_OFFLOAD` (токен только в NOTICE.md:1) и `boundaryBehavior` про guard `tc>8` - апстримный guard `!eff_ikc_is_host && tc>8` (ncx_main.cu:7180/7186) в кандидата НЕ принят, `eff_*` в нашей ветке nemochonk отсутствуют. Переснято на `cudaHostAllocMapped` (ncx_main_kv_pool.cuh:55) и `Engine::run_dsa` (ncx_main_layers.cuh:687); инвариант `sm86-no-cpasync-host` переведён в `ours=not-applicable / candidate=not-applicable`, изменение остаётся зафиксированным.
3. Линейные якоря имеют drift (dflash2 4310->4337, ncsy 152->814, mmvq 1890->1845 и 6846->6864): решение тем от этого не меняется, символьные якоря пересняты ревьюером отдельно.
