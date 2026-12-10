# DECISION_RECORD Q8-SPEC-ADAPT

Дата: 2026-12-10. Ветка `task/q4-imp-batch` (коммит `fcc36d35a` + merge main `da598de3f`).
Сборка: `G:/tmp/build-q4imp` (rc=7 только гигиена ggml-pin, оба exe).
A/B (один сервер, пары в тишине, ctx_bench full, gen 256):

| окно | off pp/tg | on pp/tg | Δpp | Δtg |
|---|---|---|---|---|
| 32k | 1214.7 / 70.4 | 1214.8 / 70.2 | +0.01 % | −0.28 % |
| 160k | 1359.7 / 59.0 | 1355.1 / 56.1 | −0.34 % | −4.92 % |
| 200k | 1296.4 / 51.4 | 1301.9 / 53.4 | +0.42 % | +3.89 % |

Speed gate (+4 % на обоих full-окнах) **не пройден**: 160k отрицательный, 200k +3.89 % < 4 %.
Вердикт: **ARCHIVED / no_change**. В main не сливается. Патч и bundle — в `glm/2026-12-10_session/`.
Код оставлен default-off (`STRATA_Q4_SPEC_ADAPT`), без влияния на дефолт.
