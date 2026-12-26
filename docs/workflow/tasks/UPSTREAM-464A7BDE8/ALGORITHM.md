# ALGORITHM UPSTREAM-464A7BDE8

## Суть
Двусторонний merge: наша база (`main` 262dff8b9 = форк после W18/W25/W26 и SPR) и `upstream/main`
464a7bde8 (138 коммитов от b931c3063). Решение по каждому из 15 конфликтов — строкой матрицы.

## Механика разрешения
- content-конфликты в общих файлах: union/upstream-версия+наш слой (check_isa_guard, NativeSettings,
  http_protocol/http_server, engine.hpp, engine_mtp_vision, cli/*, tests).
- modify/delete: файл удалён у нас (расщеплён в части), изменён в апстриме → дельта апстрима
  переносится в наши части; DU-файл удаляется (git rm).
- Перенос дельт по частям: `glm/scripts/apply_split_hunks.py` — для каждого хунка ищет old-блок в
  файлах каталога частей; применяет при единственном вхождении; MANUAL-хунки разбираются руками
  (ncx_main hunk 1 includes+paths, hunk 31 pp_begin across kv_pool/prefill; ncx_kernels 3/16/17;
  ncsy_kernels hunk 5).
- EOL: HEAD-блобы трогаемых частей — CRLF; после скриптов файлы нормализованы обратно (иначе diff
  раздувается).

## Инварианты
- наши W18/W25/W26-патчи и дефолты W20 сохраняются; q36-путь бит-в-бит (`5bdc04e8…` 32k,
  `680bed1b…` 160k/200k); новые апстрим-фичи (hold, Q2_K/Q3_K i8, max_drafts, IQ1_S, hash-изменения
  ncx/sycl) перенесены.
- дубли имён не создаются: nc_sampling.hpp у нас sampling/sampling.hpp (include в ncx_main_common
  указывает на наш путь).

## Гейты
сборка sm_86 BUILD_RC=0; ncx.exe/nc_unit_test.exe/ncx_cpu_expert_test.exe — MORE_RC=0, ALL UNIT
TESTS: PASS; 32k×3 `5bdc04e8…`; 160k `680bed1b…` (821.3/17.5); 200k `680bed1b…` (595.9/9.6, stream on).
