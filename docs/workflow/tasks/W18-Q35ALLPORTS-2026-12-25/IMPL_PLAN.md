# IMPL_PLAN

- implementation_algorithm: FDEC-маршрут для KV_FP8 и частичный отбор жертв в rebalance.
  1. `engine/src/q36_fdec_decode.cuh`: `kFdecFp8Type = 58`, `fdec_e4m3_half(b)` (E4M3 → биты half:
     нормальные `sgn | ((mag << 7) + 0x2000)`, субнормальные `mag * 2^-9` через `__float2half_rn`),
     `fdec_fp8_pair(x, sel)` (`__byte_perm(x, 0, sel)` кладёт байт i в биты 0..7, байт j в 16..23) и
     третья ветка `fdec_code_pair(x, td, sel)`. селекторы `0x4140`/`0x4342` общие с Q8/Q4.
  2. `engine/src/q36_engine.cu`: `static_assert(KV_FP8 == kFdecFp8Type)`; в `k_fdec_part` —
     `constexpr bool kQ8Like = (TD == KV_Q8 || TD == KV_FP8)` (блок 34 Б, 32 кода, два слова на срез
     лэйна), `neutral` для FP8 = `0x00000000` (код 0 есть +0.0; у Q8 нейтраль `0x80808080` после съёма
     смещения, у Q4 — `0x88888888`), отступы кодов K (`32*b + 8*t`) и V (`64*w + 8*g8`) по `kQ8Like`,
     распаковка `pc`: Q4 → нибблы, Q8 → `^ 0x80808080`, FP8 → байт как есть; то же для `x0..x3`;
     арминг (`:2273`) печатает `KV_FP8`, гейт (`:3163`) и dispatch (`:3175`) ведут `k_fdec_part<2, 8, KV_FP8>`.
  3. `rebalance` (`:4114`): при `STRATA_Q36_REBALANCE_PARTIAL=1` — `std::nth_element` + сортировка
     префикса S вместо полной сортировки (O(E + S log S) против O(E log E)); по умолчанию прежний путь.
  4. Отвергнутые порты плана W18 (см. `TASK_IDEA.md`, инвентарь): KV-resident/`pools_of`/ADAPT_FETCH/
     KV-spill — привязаны к QSA и ExpertDispatch qwen4, в q36 нет этих объектов; serve-батч, MTP,
     pinned-арена, перенос слотов при resize, LFU-ранг, expert cache, CUDA graph, профиль — в q36 уже
     свои реализации (`q36_engine.cu`: MTP `:1644`, слоты экспертов `:1452`, serve-батч `:1966` и `:6036`,
     pinned-арена `:2267`, CUDA graph `:4226`; LFU-ранг — `src/qwen35/q36_block_stats_adapter.hpp:42`).
- algorithm_spec: algorithm.json
- algorithm_diagram: algorithm-flow.mmd
- code_parts: `engine/src/qwen35/q36_engine.cu` (+42/-17), `engine/src/qwen35/q36_fdec_decode.cuh` (+23/-3),
  `engine/tests/cuda/fdec_decode_golden.cu` (+36/-7).
- tests: `nvcc -arch=sm_86 tests/cuda/fdec_decode_golden.cu` → `fdec_decode_golden: 16384 checks, 0 failed`
  (было 12288; +4096 — по одной fp8-проверке на каждое из 4096 семенных слов, в ней сравниваются обе
  half-пары, то есть все 4 байта слова); сборка `strata_qwen35` (ninja -j 4) → `Q36_RC=0`.
  Прогон KAT 32k (якорь `5bdc04e8…` q4_0, `--kv fp8 == q4_0`, `--fdec 1` против `--fdec 0`) и fast/full —
  ОТЛОЖЕНЫ: идёт сетка W23, GPU занят сервером 8197; до этих прогонов слияние в main не делается.
- delegation: A+H+N в одном сеансе по разрешению хозяина (independent=false, reviewer=self).
- risks:
  - FDEC ведёт себя как отдельный численный путь: при FP8 он обязан сойтись с непотоковым FP8 split-K,
    иначе якорь greedy разойдётся — это и есть главный гейт после окончания сетки;
  - `fdec_e4m3_half` читает коды 0x7F/0xFF как +-448..480 (как и `kv_fp8_to_f32`), а движок NaN не пишет;
  - `nth_element` при равных score может пустить экспертов в ином порядке → выбор слотов отличается от
    полной сортировки; флаг выключен по умолчанию, включение требует замера качества и скорости;
  - ветка FP8 компилируется всегда (q36 не гейтится `STRATA_KV_FP8`), поэтому q4_lite-сборка тоже должна
    собраться без изменения сигнатур существующих ядер.
