# DECISION_RECORD — S4-CONTOURS-2026-12-20

- decision: волна W2 «S4-CONTOURS» принята и смержена ff-only в main (коммит на ветке
  task/S4-CONTOURS-2026-12-20); push origin — по разрешению серии утверждённого плана.
- reason: S4-контур замкнут: (a) скоринговая эвикция BlockPool, (b) лог резервов
  STRATA_BLOCK_STATS, (c) ранжирование промоута q4_elastic за env-гейтом, (d) env-проброс
  server.py; дефолт бит-в-бит (fast-32k `da2814…`, base×3 = cand×3).
- evidence: ctest 17/17, py 56/56, cuda-сборка BUILD_RC=0, cmake-cpu OK,
  `q4_elastic.cu.obj` актуален (ninja «no work to do»); гейты G0→…→MERGED пройдены
  (workflow.py, sha256 артефактов в events.jsonl).
- feedback: находка вне волны — standalone q4lite сломан на main (C2131
  r9700_q4_draft.hpp:945/:1035, идентично на чистом base 46da00d5a); позитивный ON-прогон
  q4lite отложен до отдельной мини-правки.