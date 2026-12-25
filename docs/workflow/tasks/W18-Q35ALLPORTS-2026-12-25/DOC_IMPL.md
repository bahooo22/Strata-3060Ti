# DOC_IMPL

- math: E4M3 (1 знак, 4 экспоненты, 3 мантиссы, смещение 7): код `mag = b & 0x7F`;
  `mag >= 8` → значение `(1 + (mag&7)/8) * 2^((mag>>3) - 7)`, что в битах half есть
  `((mag << 7) + 0x2000)` (экспонента `(mag>>3) + 8`, мантисса `(mag&7) << 7`);
  `mag < 8` → `mag * 2^-9` (субнормальные E4M3 — нормальные half, представимы точно);
  знак half — `(b & 0x80) << 8`. Значение ячейки: `x' = half(E4M3) * d`, `d = fp16(amax/448)` —
  та же формула, что `kv_load<KV_FP8>` и `strata::kernels::kv_fp8_to_f32` (kv_fp8.hpp).
- code_map: `q36_fdec_decode.cuh` — `kFdecFp8Type = 58`, `fdec_e4m3_half`, `fdec_fp8_pair`,
  третья ветка `fdec_code_pair`; `q36_engine.cu` — `static_assert(KV_FP8 == kFdecFp8Type)`,
  `k_fdec_part::kQ8Like`, `neutral`, отступы K/V (`32*b + 8*t`, `64*w + 8*g8`), распаковка `pc` и
  `x0..x3`, арминг `:2273`, гейт `:3163`, dispatch `k_fdec_part<2, 8, KV_FP8>` `:3175`;
  `rebalance` `:4114` — `STRATA_Q36_REBALANCE_PARTIAL`; тест `tests/cuda/fdec_decode_golden.cu` —
  `e4m3_to_float` (хост-оракул) и fp8-сверка битов half на 4096 семенных слов.
- algorithm_argumentation: FDEC существует, чтобы decode-attention читала квантованный KV тензорными
  ядрами вместо построчного split-K. FP8 лежит в той же строке 34 Б, что q8_0 (16 Б масштабов + 32
  кода), поэтому весь путь (загрузка `uint32`, селекторы байт-пар, scales, mma) переиспользуется;
  отличается только снятие кода: у q8 это съём смещения 128 через mantissa-trick, у fp8 — чтение
  полей формата. Маршрут opt-in (`--fdec 1 --kv fp8`), дефолт q4_0 и пути Q8/Q4 не тронуты.
  Partial-сортировка в `rebalance` нужна потому, что слой выбирает только S лучших из E (S ≪ E), а
  полная сортировка платит log E за хвост; оставляется за env, пока не меряна на качестве.
- algorithm_diagram: algorithm-flow.mmd
- docs: пользовательский текст (`--kv fp8` уже описан в docs/AI_REFERENCE.md после W17) меняется только
  в одном месте — разрешение `--fdec` для fp8; переносится в docs вместе со speed-прогоном после W23.
