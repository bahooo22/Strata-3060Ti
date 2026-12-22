# FULL_RUN_REPORT

- 160k: result: ON-fp8-KV pp 996.0 tok/s, tg 25.1 tok/s, wall 207.9 s; gen-ids идентичны OFF (3d6bf9c2…, 16/16 токенов) / baseline: OFF-fp16-KV pp 166.8 tok/s, tg 22.1 tok/s, wall 1026.9 s / decision: progress
- 200k: result: ON-fp8-KV pp 687.6 tok/s, tg 20.1 tok/s, wall 341.0 s; gen-ids идентичны OFF (d430de5c…, 16/16 токенов) / baseline: OFF-fp16-KV pp 192.0 tok/s, tg 6.4 tok/s, wall 1087.1 s / decision: progress
- comparison_rule: только одноимённые окна и профили

## Контекст замеров

- Рука B (правило хозяина 22.12): живой main strata.exe post-fix (F:/tmp/build-s1kv-mq4/strata.exe,
  sha256 c628726e…, коммиты 2b33f470a==ea4437f19); q4lite-рука ветки не замерялась — движок заморожен.
- Протокол: serve stdin («GEN 16 <ids>»), промпты prompt160k-id.txt (163840 ids, sha 49c8e8a7…) и
  prompt200k-id.txt (204800 ids, sha 0194f7d1…), токенизатор Tokenizer.from_gguf(trunk-abiray-iq4.gguf),
  корпус ctx_bench seed 7; раннер и логи — glm/2026-12-22_session/s1kv-full/ (summary.jsonl, logs/, campaign.out).
- Одинаковые аргументы обеих рук: --max-new 16 --prefill 4096 --spec 2 --expert-cache auto
  --resident-cpu-experts --resident-budget-gib 12 --kv fp16 --serve; отличие рук — env STRATA_Q4_KV_MIX
  Absent (OFF) / fp8 (ON). --resident-budget-gib 12 введён вместо auto-complement: RAM-гейт движка на
  ctx 165000/206000 детерминированно падает при auto (sizing видит available до allocation KV, check — после).

## Почему OFF-рука медленная на полных окнах (честная пометка)

- 160k OFF: ctx 165000 + KV fp16 выедают VRAM → expert cache 342 slots, chunk 4096→256 (staged fused
  entry), lend-регион 214 холодных slots покрыт из RAM 0/214, experts_streamed=3765000.
- 200k OFF: VRAM исчерпана полностью (0.29 GiB free) → expert cache 0 slots, output head (397 MiB)
  вынесен в pinned host memory, logits читаются по PCIe на каждый токен — отсюда tg 6.4 tok/s;
  chunk 512, experts_streamed=2900466.
- Зонд (probe-conclusion.md): budgets 13 (+headroom 7) гейт проходит, но lend-регион chunk 256 —
  холодный хвост cache, не ranked при любом бюджете; покрытие недостижимо без освобождения VRAM.
- Это структурное свойство fp16-baseline на большом ctx, а не дефект замера: ON-рука тем же конфигом
  освобождает VRAM за счёт fp8 KV (160k: 1144 slots, chunk 4096 fused; 200k: 847 slots, chunk 2048) —
  и это именно treatment effect волны S1-KV.
- tg_step_median_s в метриках — средний шаг из decode_ms/gen_count (постековые T-таймстампы раннер
  не суммировал), помечено в note записей.

## Соотнесение с целью хозяина (speed goal)

- Ставка волны: TG@200k fp8 KV +5–25% — фактически +214% (6.4 → 20.1 tok/s), т.к. OFF-рука на 200k
  падает в VRAM-overflow (output head в host memory); на 160k ставка в диапазоне: +13.6% (22.1 → 25.1).
- Целевая полоса хозяина tg 30–60 tok/s @200k: ON-рука 20.1 tok/s — не достигнута; разрыв закрывается
  последующими волнами (W15 SERVE-BATCH, GRID-RERUN), не этой волной.
- Паритет качества: gen-ids ON == OFF в обоих окнах (полное совпадение 16 токенов); 32k-гейт G4
  (логиты, needle 3/3, batch бит-в-бит с baseline f249f581c) — в FAST_RUN_REPORT и metrics 32k.