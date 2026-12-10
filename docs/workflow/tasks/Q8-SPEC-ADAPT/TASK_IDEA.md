# TASK_IDEA Q8-SPEC-ADAPT — адаптивная ширина host lookup-окна

- goal: tg +2–3 % на длинном декоде q4lite, не теряя качество: окно суффиксного драфтера подстраивается под фактическую долю принятия.
- idea: `STRATA_Q4_SPEC_ADAPT=1` (default off). В `serve` после завершения запроса: rate = ext_accepted/ext_drafted; rate < 45 % → max_t−1; rate > 70 % → max_t+1; clamp 2..`--lookup-max-t` (все ширины прогреты `SpecDecoder::warm()`).
- API: `SpecDecoder::set_lookup_max_t(int)`, `HostDrafter::set_max_t(int)`; значение читается в том же запросе? нет — со следующего, чтобы не ломать текущее окно.
- invariants: default-off; битовый вывод не меняется (графы/ядра те же, меняется только длина окна).
- acceptance: FAST 32k ×3 пары on/off; FULL 160k/200k AB/BA; exact parity; tg ≥ +4 % на 160k/200k (иначе ARCHIVED).
