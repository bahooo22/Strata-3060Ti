# TASK_IDEA U6-q36-conv-cache

## Факт (замер 07.12)
q36-движок (`strata-q36`, src/qwen35/q36_main.cpp) **не имеет** опций conversation/prompt cache:
строки старта — «ignoring --conversation-cache-mib 4096 (not an option of this engine)», то же для
--prompt-cache-every/--prompt-cache-tail. Поэтому в агентном бенче `cached=0` на всех турах — это не конфиг,
а отсутствующая функция (греп: 0 вхождений conv_cache/prompt-cache в q36_main.cpp на main v0.2.28).

## Идея
Перенести механику conversation cache (общая в generate.cpp: чекпойнты префикса в RAM, park/pool, tail-чекпойнт)
в q36-движок: либо как общий модуль (SRP: отдельный файл, q36 подключает), либо минимальной адаптацией
существующих структур q36-контекста. Цель: агентный сценарий KAT/Huihui — `reused ≈ prompt − 1`, сценарий
183/189 с → ≤100 с (ожидание −40..−45 %), без изменения ответов.

## Критерий
FAST: q36 Huihui агентный сценарий ≤100 с и reused>0 на турах 2–5; FULL 200k (Huihui-конфиг) без регресса.
