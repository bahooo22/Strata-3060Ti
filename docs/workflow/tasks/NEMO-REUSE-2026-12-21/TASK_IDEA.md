# TASK_IDEA NEMO-REUSE-2026-12-21

- goal: перевести reuse nemotron на device-resident модель (волна W11 плана serene-delta-moorhen,
  ревизия 7, строки 125–131). Сегодня `save_prefix_snapshot`/`try_resume_prefix`
  (engine/src/nemotron/gpu/state.cu:12-39) держат conv/ssm-снапшот в HOST RAM: 45 mamba-слоёв ×
  (conv_state_per 18432 + ssm_state_per 524288) float ≈ 93 МиБ, D2H+H2D на каждой границе
  диалога (миллисекунды на поворот); снапшот ОДИН — только последний диалог (state.cu:30
  не-совпадение → 0 → полный перечит); сверка — `memcmp` всего префикса (state.cu:31); точка
  resume — «промпт без генссуффикса» (engine/src/nemotron/http/server.cpp:210-252).
- idea_algorithm: (1) D2D-снапшоты на device: кольцо K слотов (дефолт K=2 — double-buffer),
  у каждого слота свой device conv/ssm-буфер (≈93 МиБ); save = `cudaMemcpyAsync`
  DeviceToDevice из live-состояния, restore = D2D обратно; host-RAM снапшота → ≈0 (остаются
  только int32-строка токенов и сохранённые логиты последнего шага). (2) Семантика q4lite
  (образец engine/src/q4lite/q4_serve_batch.hpp:8,168,219): строка слота = КОНЕЦ ВСЕГО прошлого
  запроса (промпт + генерация); `memcmp` → LCP-сравнение: LCP == |R| и live-состояние/логиты не
  сдвинуты — BCOK-читка-ноль (RESUME |R|−1, первый токен из сохранённых логитов); LCP == |R| и
  состояние ушло вперёд другим диалогом — restore D2D и дочитка хвоста; LCP < |R| (расхождение) —
  полный перечит (reset + весь промпт, как сегодня при не-совпадении). (3) Мульти слот/диалог:
  кольцо K слотов, выбор по максимальному LCP; rollback-сценарий сохранён — device-снапшот
  отматывает так же, как сегодняшние host-снапшоты (сегодняшний плюс: resume даже если
  device-состояние ушло вперёд, server.cpp:230 — снимок после дочитки границы). Env
  `STRATA_NEMO_REUSE_V2` (строгое сравнение «1»), дефолт OFF — OFF-путь байт-в-байт прежний
  (ветка до любой новой аллокации/enqueue); off-тумблер `STRATA_NEMOTRON_NO_REUSE` сохраняется
  (server.cpp:210). Цена VRAM: K × ≈93 МиБ, аллоцируется только при V2=1; на 200k-окне free
  at init ≈1.7–2 ГиБ — помещается (гейт TG@200k ON vs OFF). SPLIT_AT-диагностика
  (engine/src/nemotron/cli/main.cpp:96) сохраняет семантику: публичный API снапшота не меняется.
- idea_diagram: idea-flow.mmd
- constraints: дефолт байт-идентичен (OFF == сегодняшнее поведение; fast 32k ≥3 OFF bit-exact,
  якорь gen_sha da2814…); K слотов ≤ 4; host-снапшот-путь не удаляется (V2 только добавляет
  свой путь в state.cu/server.cpp); новых зависимостей нет; правки только в nemotron
  (gpu/state.cu, gpu/internal.hpp, gpu/init.cu, gpu/env.hpp, http/server.cpp); q4lite и q36
  не трогаются; семантика engine-строки `prompt N tokens = X reused + Y read …`
  (server.cpp:251) и RESUME-отчёта (terminal/serve/server.py:639) сохраняется — X меняется
  только на больший (точка resume = конец прошлого запроса).
- expected_effect: host-RAM границы ≈0 (сегодня ≈93 МиБ на снапшот плюс D2H/H2D —
  миллисекунды на поворот); reuse-позитив: ≥2 параллельных диалога (RESUME-отчёт server.py:639); TG@200k ON vs
  OFF +0–3% (гипотеза плана, строка 168); delta gen-ids ON vs OFF на одном диалоге идентичны;
  fast 32k ≥3 OFF bit-exact.
- base_sha: `d2d5950be9819912868c3bc9b63e8809f9f2309f`
- branch: `task/NEMO-REUSE-2026-12-21`