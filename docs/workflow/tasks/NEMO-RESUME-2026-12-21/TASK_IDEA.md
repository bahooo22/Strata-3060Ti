# TASK_IDEA NEMO-RESUME-2026-12-21

- goal: serve.cpp (--serve режим) не активирует V2-ветку resume из W11 NEMO-REUSE. Каждый GEN делает fw.reset() + полныйчтение промпта. Нужна адаптация V2 для serve-протокола: кросс-запросный resume через try_resume_chat/save_chat_slot, граница — конец полной строки (prompt + generated), без chat template.
- idea_algorithm: (1) Трекинг prev_row — последняя полная строка (prompt + gen_ids). (2) При начале GEN: если reuse_v2 ON и prev_row не пуст — try_resume_chat(prompt); успех (reused >= 0) → step_many хвоста prompt[reused..]; провал (-1) → reset + полныйчтение. (3) После генерации: full_row = prompt + gen_ids; save_chat_slot(full_row, full_row.size()); prev_row = full_row. (4) OFF-путь (reuse_v2 == false): байт-идентичен старому поведению.
- idea_diagram: idea-flow.mmd
- constraints: env STRATA_NEMO_REUSE_V2=1 строгий, дефолт OFF; off-тумблер STRATA_NEMOTRON_NO_REUSE перекрывает V2; OFF-путь байт-идентичен; кольцо K=2 device-слотов (~93 МиБ/слот); serve-протокол: raw token ids, нет chat template — граница = конец всей строки.
- expected_effect: при последовательных GEN с растущим промптом reused > 0 (экономия prefill); при независимых промптах reused == 0 (fallback); PP@200k экономия при resume; TG@200k нейтральна; VRAM +186 МиБ (K=2, из W11).
- base_sha: `72660181b5cab123a39c1a27464fa34cdf105f17`
- branch: `task/NEMO-RESUME-2026-12-21`