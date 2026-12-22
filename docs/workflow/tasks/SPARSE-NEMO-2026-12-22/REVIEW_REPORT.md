# REVIEW_REPORT W9 SPARSE-NEMO-2026-12-22 (ревизия 1: одобрение)

- reviewer: 9ba7a8a6-9973-4bce-8a66-93acde030932 (N; `independent: false` —
  разрешение хозяина, все роли в одном сеансе; self-approval заменён машинным
  гейтом workflow.py: reviewer != codeAuthor b8bd12b8-6374-404d-a27b-d1937edfbc11)
- reviewed: PATCH.diff (586 строк, 4 файла: sparse_fa.cuh +495/-0,
  prefill_layers.cu +26/-3, internal.hpp +4/-0, init.cu +4/-0; sha256
  6bb0a639…) + DOC_IMPL.md (15b68c76…) + IMPL_PLAN.md (fe380a9b…) +
  ALGORITHM/диаграмма (7411f7a1…) + FAST_RUN_REPORT.md ревизии с пометкой
  фикса (691e3802…) + metrics 32k (6 прогонов, decision pass) + коммиты
  12e236220 (код), c18c185f8 (workflow-артефакты), 7fc3c564a (фикс диспетча).

## Находка ревизии и её фикс

При чтении диспетча `nemosparse_launch` обнаружено: случай `nemofa::k1x64`
(v=8) в нём отсутствовал, и дефолтная ветка диспетчила этот тайл в
`launch_one_sparse<4,32>` — при `STRATA_NEMOTRON_FA_TILE=k1x64` selection
(Qs=1 через `tile_qs`) и ядро FA (Rows 16 против 64) расходились бы по тайлу.
Плотный диспетч k1x64 покрывает (fa.cuh:576). Фикс: +1 строка case
`k1x64 -> launch_one_sparse<1, 64>` (коммит 7fc3c564a, sparse_fa.cuh +1/-0).
Пересборка BUILD_RC=0 (build2.log); инстанциация <1,64> скомпилирована;
пробный прогон на дефолтном тайле off/on x1: gen_sha256 обеих рук
da28141494… == якорь сетки G4 — дефолтный путь фиксом не затронут.

## C1..C10: true

- C1 true — реализация соответствует TASK_IDEA/IMPL_PLAN: pooled-K по
  256-блокам, выбор на row-блок FA-тайла (sink 0 + окно {b_max, b_max-1} +
  top-k argmax-проходы), sparse-ядро как копия плотного тела с циклом по
  списку блоков, только префилл, env STRATA_NEMO_SPARSE с клампом [1,126].
- C2 true — правка confined к engine/src/nemotron/gpu (4 файла); новых
  зависимостей нет; sparse_fa.cuh переиспользует nemofa Cfg/геометрию через
  include fa.cuh; публичный контракт вызова (grid/block/stream) не менялся.
- C3 true — OFF-путь байт-идентичен: `sparse_topk()` возвращает 0 при отсутствии
  env/0/k<1, ветка sparse не входит, плотный вызов дословно прежний;
  эмпирически: off-рука 3+1 прогонов internal_bitexact, gen_sha256 == якорь
  da28141494….
- C4 true — каузальность: `b_max = min(nb-1, (p0+i0+Qs-1)/256)` и маска ядра
  `col < ncol && c0+col <= qpos` сохранены из плотного тела; память: d_kpool
  константный (kSparseMaxNb x 2 x key_len x 2B = 0.5 МиБ), d_blist по
  batch_cap с ленивой реаллокацией после освобождения batch_set (nb<256);
  `blist_sh[kSparseMaxList]`, topk клампнут, stride = topk+2 <= 128;
  `nb > kSparseMaxNb` — отказ; один stream: pool -> select -> fa упорядочены;
  любой отказ -> dense fallback; диспетч покрывает все 12 тайлов (после фикса).
- C5 true — покрытие рантайм-гейтами: fast32k 6 прогонов (3 off + 3 on) rc=0,
  bitexact в руках, gen идентичен между руками; needle off/on hit=true;
  юнит-тестов нет — уровень CUDA-runtime, как в W11/W14 (прецедент).
- C6 true — регрессии нет: ген 32k не изменился; выигрыш +4.9% pp (тёплые
  медианы 1290.9 -> 1354.0 tok/s); decode-путь не тронут (правки только в
  prefill-ветке и освобождении буферов); off-1 холодный старт — артефакт
  прогрева, задокументирован в FAST_RUN_REPORT.
- C7 true — артефакты актуальны: PATCH.diff == `git diff 6a79926ce..HEAD --
  engine/src` (586 строк), перезаписан после фикса и перерегистрирован
  (6bb0a639…); FAST_RUN_REPORT перезаписан с пометкой фикса (691e3802…);
  все sha в events.jsonl.
- C8 true — новых входов нет, кроме env STRATA_NEMO_SPARSE (целое, кламп);
  секретов и внешних абсолютных путей в диффе нет.
- C9 true — риски описаны в IMPL_PLAN (качество на 200k — полные окна впереди;
  стоимость выбора при малом P — гейт P > kSparseMinP=4096); баг харнесса
  needle (захват первой строки детокенизации) исправлен в run_needle9.py
  (нормализация пробелов при сравнении), сводку пересняли — обе руки hit=true.
- C10 true — fork-специфика nemotron; новый файл и локальный include; дефолт
  (env выкл) байт-идентичен плотному пути — риск для апстрим-сборки нулевой.

- rejection_code: none
- verdict: CODE_APPROVED