# DECISION_RECORD W26-Q35KVSTREAM-2026-12-26

- decision: реализовать трёхуровневый KV-стор для q36 как **оптимизацию указателей**
  (`alloc_layer` возвращает постоянные device-указатели: VRAM `cudaMalloc` | pinned mapped RAM
  `cudaHostRegister(Mapped)` | SSD staging + swap-файл O_DIRECT) вместо модификации ядер
  внимания или перестройки prefill-цикла; приёмка — «новая возможность» (progress по
  прецеденту W25/DIT-STREAM), дефолт `off` байт-в-байт.
- reason: dense-attention q36 читает весь KV на каждый decode-токен, а prefill-путь
  `k_kv_f16_kv` перестраивает fp16-копию слоя по видимому префиксу на каждом чанке — при
  индексации через page table это потребовало бы правки апстримных ядер/цикла (против SRP) и
  пересъёмки CUDA-графов. Постоянные указатели позволяют: 0 изменений ядер, графы живут (n_ssd=0),
  апстримные файлы — только хуки. 200k fp8 на 8 GiB без стрима падает (отказ one_session_fit или
  апстримный `ev_used[b]`), со стримом (VRAM 9 + RAM 2) — rc 0, бит-в-бит `680bed1b…`.
- evidence: PATCH.diff (`q36_kv_stream.cuh` 340 строк + хуки); FAST_RUN_REPORT (32k off/on
  r1–r3 — `5bdc04e8…`; RAM 11 и SSD 1+10 — бит-в-бит); FULL_RUN_REPORT (160k pp 821.7/tg 17.3;
  200k on-auto VRAM 9+RAM 2: pp 596.3/tg 10.0, gen `680bed1b…`); REVIEW_REPORT (CODE_APPROVED).
