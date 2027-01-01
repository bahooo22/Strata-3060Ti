#!/usr/bin/env python3
"""make_evidence_0ad1.py: gpu-parity.txt из runs.jsonl (цифры не переписываются руками).

Usage: python -X utf8 make_evidence_0ad1.py [--out ФАЙЛ] [--stdout]
"""
import argparse, hashlib, json, pathlib, re, sys

HERE = pathlib.Path(__file__).resolve().parent
RUNS = HERE / "runs" / "runs.jsonl"
# клетка: (имя, A-теги по приоритету, B-теги по приоритету, ids-файл, флаги маршрута)
FIXED_ROUTE = ("--expert-cache 1900 --lookup-max-t 12, "
               "env STRATA_PREFILL_CPU_SHARE=0 STRATA_ARENA_PIN_GIB=6")
CELLS = [
    ("kat-4k", ["A-kat-4k-nat"], ["B-kat-4k-nat"], "ids-kat-4k.txt", "q36-рутина меры"),
    ("kat-32k", ["A-kat-32k-nat"], ["B-kat-32k-nat"], "ids-kat-32k.txt", "q36-рутина меры"),
    ("q4-4k", ["A5-q4-4k-pin6", "A6-q4-4k-pin6b"], ["B5-q4-4k-pin6", "B6-q4-4k-pin6b"], "ids-q4-4k.txt", FIXED_ROUTE),
    ("q4-32k", ["A-q4-32k-pin6", "A7-q4-32k-pin6"], ["B-q4-32k-pin6"], "ids-q4-32k.txt", FIXED_ROUTE),
]
REPEATS = [
    ("мера, KAT/32k рука B", "B-kat-32k-nat", "R2-kat-32k-nat", "ids-kat-32k.txt"),
    ("мера, q4/4k рука A", "A5-q4-4k-pin6", "A6-q4-4k-pin6b", "ids-q4-4k.txt"),
    ("мера, q4/4k рука B", "B5-q4-4k-pin6", "B6-q4-4k-pin6b", "ids-q4-4k.txt"),
    ("мера, q4/32k рука A", "A-q4-32k-pin6", "A7-q4-32k-pin6", "ids-q4-32k.txt"),
]
AUTO_ROUTE = [
    ("q4-4k без фиксации кэша", "A-q4-4k", "B-q4-4k"),
    ("q4-4k кэш+довесок, pin свободный", "A-q4-4k-sh0", "B-q4-4k-sh0"),
    ("q4-4k то же + ADAPT_FETCH=0", "A3-q4-4k-af0", "B3-q4-4k-af0"),
    ("q4-4k одна рука дважды, pin свободный", "A3-q4-4k-af0", "A4-q4-4k-af0"),
    ("q4-32k без фиксации кэша", "A-q4-32k", "B-q4-32k"),
]
EXE_FULL = {
    "6f35b7e3d4747ae7": r"F:/tmp/build-main-1226/strata-q36.exe",
    "aa77f9374afa209a": r"F:/tmp/build-0ad1-1231/strata-q36.exe",
    "1f626125d2ea6c10": r"F:/tmp/build-main-1226/strata.exe",
    "353f3eb90e8dcad7": r"F:/tmp/build-0ad1-1231/strata.exe",
}
HEAD = r"C:/Projects/Strata-3060Ti/tmp/wt-merge-0ad1f3d24/docs/**/*.md"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def pin_state(tag):
    """Строка про закрепление host-арены из лога прогона (явный лимит или auto-кап по commit)."""
    lg = HERE / "runs" / (tag + ".log")
    if not lg.exists():
        return f"{tag:16s} (лог не найден)"
    for raw in lg.read_bytes().splitlines():
        s = raw.decode("utf-8", "replace")
        m = re.search(r"STRATA_ARENA_PIN_GIB=([\d.]+): the expert arena's pinning is capped", s)
        if m:
            return f"{tag:16s} pin = явный лимит {m.group(1)} GiB"
        m = re.search(r"slices capped at ([\d.]+ GiB) \(Windows commit limit ([\d.]+ GiB).*?; (\d+) slices pinned", s)
        if m:
            return f"{tag:16s} pin = auto: cap {m.group(1)}, commit {m.group(2)}, {m.group(3)} slice"
    return f"{tag:16s} pin = auto без капа (весь arena закрепился)"


def load():
    rows = {}
    for line in RUNS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            rows[d["tag"]] = d
    return rows


def row(tag, rec, ids_file, engine_args):
    ids_path = HERE / ids_file
    done = list(rec.get("done") or []) + ["-"] * 5
    exe = EXE_FULL.get(rec["exe_sha256_16"], rec["exe"])
    mp = pathlib.Path(rec["model"])
    try:
        pp_t = "%.1f" % (int(rec["prompt_ids"]) / float(done[2]) * 1000)
    except (ValueError, ZeroDivisionError):
        pp_t = "-"
    try:
        tg_t = "%.2f" % (rec["n_gen"] / float(done[3]) * 1000)
    except (ValueError, ZeroDivisionError):
        tg_t = "-"
    return (
        f"  {tag:<15} rc={rec['rc']} n_gen={rec['n_gen']} wall={rec['wall_s']}s\n"
        f"      exe          {exe}\n"
        f"      exe_sha256   {sha256(exe)}\n"
        f"      model        {rec['model']} ({mp.stat().st_size} B)\n"
        f"      ids          {ids_path.name} sha256={sha256(ids_path)} prompt={rec['prompt_ids']} ctx={rec['ctx']}\n"
        f"      argv         {' '.join(engine_args)}\n"
        f"      gen_sha256   {rec['gen_sha256']}\n"
        f"      gen_head     {rec['gen_head'][:8]}\n"
        f"      DONE         {done[:5]} pp_tok_s={pp_t} tg_tok_s={tg_t}\n"
        f"      ignored      {rec['ignored_flags']} err={rec['err'] or '-'}"
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(HERE / "gpu-parity.txt"))
    ap.add_argument("--stdout", action="store_true")
    a = ap.parse_args()
    rows = load()
    o, fails = [], []
    o.append("# gpu-parity.txt - паритет ответов: baseline (main до мержа) против candidate (sync/upstream-0ad1f3d24)")
    o.append("# Снято 2027-01-01. Стенд: RTX 3060 Ti 8 GiB, RAM 32 GB, Windows 11 22631, CUDA 13.3 (sm_86).")
    o.append("#")
    o.append("# Мера: детерминированный stdin-протокол движка 'GEN <max_new> <id,id,...>' -> поток 'T <id>' -> 'DONE ...';")
    o.append("#       gen_sha256 = sha256(\"\\n\".join(gen_ids)); паритет = буквальное совпадение последовательности token ids.")
    o.append("# Протокол подтверждён в коде кандидата: engine/src/qwen35/q36_engine.cu:5546 ('GEN ' фильтр),")
    o.append("#       :5733/:5768 ('T %d'), :5709/:5739/:5806 ('DONE ...').")
    o.append("# Оболочка меры: " + str(HERE / "parity_q36_0ad1.py") + " (переиспользует w13_full_parity.py),")
    o.append("#       запись клеток: " + str(RUNS) + ", логи: " + str(RUNS.parent) + ".")
    o.append("# Корпус ids: склейка docs/**/*.md кандидата (первые 400 000 символов), закодированная")
    o.append("#       engine/terminal/tools/strata_tokenizer.py против словаря каждой модели; путь корпуса: " + HEAD)
    o.append("# Руки: A = F:/tmp/build-main-1226 (main до мержа, ours 4a7547946),")
    o.append("#        B = F:/tmp/build-0ad1-1231 (merge, candidateRef sync/upstream-0ad1f3d24 = 48c36cbec, upstream 0ad1f3d24).")
    o.append("")
    for name, a_tags, b_tags, ids_file, route in CELLS:
        o.append(f"[клетка {name}] маршрут: {route}")
        for kind, tags in (("A", a_tags), ("B", b_tags)):
            tag = next((t for t in tags if t in rows), None)
            rec = rows.get(tag) if tag else None
            o.append(row(tag, rec, ids_file, rec.get("engine_args", [])) if rec
                     else f"  {kind}-рука клетки {name} НЕ СНЯТА")
        ra = next((rows[t] for t in a_tags if t in rows), None)
        rb = next((rows[t] for t in b_tags if t in rows), None)
        if ra and rb and ra["rc"] == rb["rc"] == 0 and ra["n_gen"] == rb["n_gen"] == 64 and ra["gen_sha256"] == rb["gen_sha256"]:
            o.append(f"  -> PARITY PASS: gen_sha256 {ra['gen_sha256'][:16]}… совпадает (A {'/'.join(a_tags)} vs B {'/'.join(b_tags)})")
        else:
            ha = (ra or {}).get("gen_sha256", "?")[:16]
            hb = (rb or {}).get("gen_sha256", "?")[:16]
            o.append(f"  -> PARITY FAIL: A {ha} vs B {hb}")
            fails.append(name)
        o.append("")
    o.append("[воспроизводимость меры: одна рука, один exe, один ids, повторный прогон]")
    for label, first, again, ids_file in REPEATS:
        r1, r2 = rows.get(first), rows.get(again)
        o.append(f"  {label}: {first} -> {again}")
        for tag in (first, again):
            rec = rows.get(tag)
            o.append(row(tag, rec, ids_file, rec.get("engine_args", [])) if rec else f"    {tag}: НЕ СНЯТА")
        if r1 and r2 and r1["gen_sha256"] == r2["gen_sha256"]:
            o.append(f"    -> REPEAT PASS: {r1['gen_sha256'][:16]}… тот же хэш")
        else:
            o.append("    -> REPEAT FAIL: рука не воспроизводит саму себя")
            fails.append("repeat:" + label)
        o.append("")
    o.append("[почему q4-клетки сняты с зафиксированным маршрутом, а не на дефолтных флагах]")
    o.append("  На дефолтных флагах руки разошлись, и причина оказалась не в сборке, а в трёх переменных")
    o.append("  состояния стенда в момент старта прогона:")
    o.append("  1) --expert-cache auto считает слоты из свободного VRAM (слот = 1.64 MiB): на 32k руки")
    o.append("     получили 1775 и 1774 слота, то есть разное множество экспертов на карте;")
    o.append("  2) STRATA_ARENA_PIN_GIB=auto закрепляет slice'ы host-арены по свободному Windows commit:")
    o.append("     у руки A это 9.4 GiB / 23 slice, у руки B 8.2 GiB / 20 (строка 'slices capped at' в логах,")
    o.append("     см. таблицу состояний ниже), то есть руки жили в разном состоянии памяти;")
    o.append("  3) STRATA_ADAPT_FETCH=2 включён на карте до 16 GiB, и движок сам о нём говорит:")
    o.append("     src/core/nv_defaults.cpp:681 'ADAPT_FETCH is on because this card has 16 GiB of memory or")
    o.append("     less, it does not give bit-for-bit the same text, STRATA_ADAPT_FETCH=0 turns it off'.")
    o.append("  Фиксация (1) и (3) меры не спасла: A3 и B3 совпали (773ca5bd80b9af20), но второй прогон тех же")
    o.append("  рук дал A4 229d056812c71da6 и B4 4ed5f024ea737cae - пока не зафиксировано (2), рука не")
    o.append("  воспроизводит саму себя, и сравнивать сборки не на чём. Фиксация (2) значением 6 GiB даёт")
    o.append("  устойчивый маршрут, и тогда единственная разница между руками остаётся сборка.")
    o.append("  Набор клеток: --expert-cache 1900 --lookup-max-t 12, env STRATA_PREFILL_CPU_SHARE=0 и")
    o.append("  STRATA_ARENA_PIN_GIB=6; обработка обоих env в обеих ревизиях идентична, так что фиксация")
    o.append("  честна по отношению к рукам. KV streaming на 32k не мешает: --kv-resident по умолчанию 16384.")
    o.append("  Уточнение к прежней редакции этого файла: счётчик cpu_experts= в строке DONE - это")
    o.append("  dec_pcie_cpu_experts decode-фазы (src/hy4flash/run/hy4_serve.hip.h:499), а не prefill-довесок;")
    o.append("  по нему вооружённость довеска судить нельзя.")
    o.append("  Состояние памяти на старте (из логов, строка 'expert arena'):")
    for tg in ("A-q4-4k", "B-q4-4k", "A-q4-4k-sh0", "B-q4-4k-sh0", "A3-q4-4k-af0", "A4-q4-4k-af0",
               "A5-q4-4k-pin6", "B5-q4-4k-pin6", "A-q4-32k-pin6", "B-q4-32k-pin6"):
        o.append("    " + pin_state(tg))
    o.append("  Ниже - незакреплённые варианты как доказательство того, что на них паритет не измеряется:")
    for cell, ta, tb in AUTO_ROUTE:
        ra, rb = rows.get(ta), rows.get(tb)
        if ra and rb:
            o.append(f"    {cell}: {ta} {ra['gen_sha256'][:16]}… vs {tb} {rb['gen_sha256'][:16]}…")
    o.append("")
    o.append("[брак предыдущей обоймы, оставлен для истории]")
    for tag, note in (("A-kat-4k", "случайные ids, ответ вырожден (64 x id 12050) - в зачёт не идёт"),
                      ("A-q4-4k-nat", "rc=1: strata-q36 грузит только qwen35moe, qwen4exp меряется strata.exe")):
        rec = rows.get(tag)
        if rec:
            o.append(f"  {tag}: rc={rec['rc']} n_gen={rec['n_gen']} gen_sha256={rec['gen_sha256'][:16]} - {note}")
    o.append("  Окно промпта в q4-клетках = ctx-128, а не ctx-64: при --spec 2 движок отвечает")
    o.append("  'ERR prompt (4032 tokens) + max_new (64) exceeds the context (4096)', потому что окна MTP резервируют место.")
    o.append("")
    o.append("[чем это НЕ является]")
    o.append("  Паритет меряется на strata-q36.exe (KAT) и strata.exe (Qwen4). Движок nemochonk (ncx.exe)")
    o.append("  не замерен: nemochonk 95B-A7B не размещается на 8 GiB, поэтому ncx-зона по-прежнему покрыта")
    o.append("  только стендовыми числовыми чеками nc_unit_test / ncx_batch_test (correctness.txt п.1-2).")
    o.append("")
    verdict = "GPU-PARITY PASS (4 клетки)" if not fails else "GPU-PARITY FAIL: " + ", ".join(fails)
    o.append("ВЕРДИКТ: " + verdict)
    text = "\n".join(o) + "\n"
    if a.stdout:
        sys.stdout.write(text)
    else:
        pathlib.Path(a.out).write_text(text, encoding="utf-8")
        print(f"WRITE {a.out} ({len(text.encode('utf-8'))} B) verdict={verdict}")
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(main())
