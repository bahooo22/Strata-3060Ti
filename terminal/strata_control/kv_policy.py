"""The server's KV dtype policy (S1, owner plan 2026-12-20): which dtype the KV cache of one start is, chosen
per model (the run config) and per context, at every engine start in serve/server.py's engine_args.

Recommends, never forces (the owner's setup rule): the engine's own --kv / --kv-type in the args (or in
user_args, which engine_args merges first) wins and one line says the policy kept it; a dtype the engine does
not take says one line and changes nothing; a start whose KV alone is bigger than the card warns, or stops
when the config says "refuse": true.  Pure functions, no I/O: serve/server.py (engine_args, every start) and
the CLI's --kv-dtype import it.

What each engine takes (recon 2026-12-20, glm/2026-12-20_session/kv-dtype-1220/RECON.md):
  strata (Qwen4's path)   --kv fp16|int8|fp8|q4_0|k8v4        (generate.cpp:5802; fp8 = E4M3 K/V, one fp16 scale per 64 values)
  strata-q36              --kv-type fp32|q8_0|q5_1|q5_0|q4_0  (q36_engine.cu:5761-5772; no fp8 in the source)
  Nemotron's path         no --kv: its engine keeps fp16 KV (setup.py:891); a start given --kv exits rc=2 (smoke 2026-12-20)
  strata-nemochonk        no KV dtype flag (nc_main.cpp)
  anything else           "unknown": the policy says one line and changes nothing - an engine program rejects a flag its
                          own parser does not know, and the policy never breaks a start.

Backends (qwen4_family.py): the Metal path stores the KV cache as int8 and is given no --kv / --kv-type at all
  (kv_flag_wanted), the SYCL Strata port takes no --kv, and fp8 KV is CUDA-only (KV_BACKENDS) - on those backends
  the policy says one line and the start keeps its args.

Sizes, bytes per token (the engine's own figures win at the start; the ones marked estimate are derived):
  strata family: vram_fit.KV_BYTES (measured over its 13 attention layers); fp8 is the int8 layout plus one
    fp16 scale per 64 values: 1056 * (1 + 2/64) = 1089 (estimate).
  q36: own_path_fit.BYTES_PER_TOKEN 47,104 is fp32 (11 x 2 x 256 x 2 x 4 B + the 2,048 B fp16 prompt copy);
    the code widths scale the 45,056 B part (q36_engine.cu:530-574: a q8 row is 272 B per 256 values, a q4 row
    144 B) and the fp16 prompt copy stays: q8_0 14,016, q4_0 8,384 (estimates from the engine's row layout).

The config key (also written by the server's --kv-dtype):
    "kv_policy": {"dtype": "fp16|fp8|int8|q4|k8v4|auto", "above": N, "refuse": true|false}
  dtype   the policy's dtype; "auto" picks the best quality that fits the card's memory (KV alone < card);
  above   apply only when the start's --max-context is above N tokens (the per-context half of the policy);
  refuse  true: a start whose KV alone is bigger than the card stops with the reason; false (default): warn.
"""
from __future__ import annotations

from strata_control import vram_fit

FP8_BYTES_PER_TOKEN = 1089                       # int8 layout + one fp16 scale per 64 values (estimate)
Q36_VALUES_PER_TOKEN = 11 * 2 * 256 * 2          # K and V of the 11 attention layers (own_path_fit's part)
Q36_PROMPT_COPY = 2 * 256 * 2 * 2                # the engine's fp16 K/V copy for the prompt attention (own_path_fit: 2 x 256 x 2 x 2 B = 2,048), every dtype
Q36_BYTES = {"fp16": Q36_VALUES_PER_TOKEN * 4 + Q36_PROMPT_COPY,                    # 47,104 = own_path_fit.BYTES_PER_TOKEN
             "int8": int(Q36_VALUES_PER_TOKEN * 272 / 256) + Q36_PROMPT_COPY,       # 14,016 (estimate)
             "q4": int(Q36_VALUES_PER_TOKEN * 144 / 256) + Q36_PROMPT_COPY}         # 8,384 (estimate)
STRATA_BYTES = {"fp16": vram_fit.KV_BYTES["fp16"], "int8": vram_fit.KV_BYTES["int8"], "fp8": FP8_BYTES_PER_TOKEN,
                "q4": vram_fit.KV_BYTES["q4_0"], "k8v4": vram_fit.KV_BYTES["k8v4"]}
ALIASES = {"bf16": "fp16", "f16": "fp16", "fp16": "fp16",
           "fp8": "fp8", "e4m3": "fp8",
           "int8": "int8", "q8": "int8", "q8_0": "int8",
           "q4": "q4", "q4_0": "q4",
           "k8v4": "k8v4", "auto": "auto"}
# policy name -> the engine's spelling, per family; a dtype missing here the engine does not take
TABLES = {"strata": {"fp16": "fp16", "fp8": "fp8", "int8": "int8", "q4": "q4_0", "k8v4": "k8v4"},
          "q36": {"fp16": "fp32", "int8": "q8_0", "q4": "q4_0"},
          "nemochonk": {}}
FLAGS = {"strata": "--kv", "q36": "--kv-type", "nemochonk": None}
QUALITY = {"strata": ("fp16", "fp8", "int8", "k8v4", "q4"), "q36": ("fp16", "int8", "q4"), "nemochonk": ()}
FACTORS = {"strata": vram_fit.KV_MEASURED_FACTOR, "q36": 1.0, "nemochonk": 1.0}
ENGINES = {"strata": "this engine", "q36": "strata-q36", "nemochonk": "strata-nemochonk"}
# engine paths with no KV dtype flag: the policy says one line and the start keeps its args
KEEPS = {"nemotron": "kv policy: the Nemotron engine path keeps its fp16 KV cache and takes no --kv flag; the start keeps its args",
         "nemochonk": "kv policy: strata-nemochonk takes no KV dtype flag; the start keeps its args",
         "unknown": "kv policy: this model's engine path is not one the policy knows (Qwen4's --kv, Qwen3.6's --kv-type); "
                    "the start keeps its args"}
DEFAULT_CONTEXT = 131072                         # the same default vram_fit uses for a start with no --max-context
# engine paths that take no KV dtype flag on this backend: one line, the start keeps its args (qwen4_family.py:
# the Metal engine stores the KV cache as int8 and kv_flag_wanted keeps the flag out of the argv; the SYCL Strata port takes no --kv)
NO_KV_BACKENDS = {"metal": "kv policy: the Metal engine path stores the KV cache as int8 and takes no KV dtype flag; the start keeps its args",
                  "sycl": "kv policy: the SYCL Strata port takes no KV dtype flag; the start keeps its args"}


def normalize(dtype) -> str | None:
    """A policy dtype in the names of this module, None when it is not one of ours."""
    return ALIASES.get(str(dtype or "").strip().lower())


def family_of(cfg: dict, exe: str | None = None) -> str:
    """Which engine program a start runs: from the config's arch and the program's name.  Only the two families
    whose engine takes a KV dtype flag ("strata": Qwen4's --kv, "q36": --kv-type) are actionable; the paths known
    to keep their KV as it is ("nemotron", "nemochonk") and anything else ("unknown") get one line and no change."""
    arch = str((cfg or {}).get("arch") or "").lower()
    name = str(exe or (cfg or {}).get("exe") or "").lower().replace("\\", "/").rsplit("/", 1)[-1]
    if "nemochonk" in arch or "nemochonk" in name:
        return "nemochonk"
    if arch == "nemotron_h_moe" or "nemotron" in name:
        return "nemotron"
    if arch == "qwen35moe" or "q36" in name:
        return "q36"
    if arch == "qwen4exp_q4_lite" or name.startswith("strata-q4-lite"):
        return "strata"
    return "unknown"


def bytes_per_token(family: str, dtype: str) -> int | None:
    if family == "strata":
        return STRATA_BYTES.get(dtype)
    if family == "q36":
        return Q36_BYTES.get(dtype)
    return None


def kv_mib(family: str, dtype: str, ctx: int) -> float | None:
    """The KV cache of one session at this context, MiB (the estimate's factor vram_fit measured included)."""
    b = bytes_per_token(family, dtype)
    return None if b is None else int(ctx) * b * FACTORS[family] / 2 ** 20


def flag_value(args, flag: str) -> str | None:
    a = [str(x) for x in args]
    return a[a.index(flag) + 1] if flag in a[:-1] else None


def max_context(args) -> int:
    try:
        return int(flag_value(args, "--max-context"))
    except (TypeError, ValueError):
        return DEFAULT_CONTEXT


def set_flag(args, flag: str, value: str) -> list:
    out = list(args)
    if flag in out:
        out[out.index(flag) + 1] = value
    else:
        out += [flag, value]
    return out


def backend_gate(dtype: str, backend) -> str | None:
    """A note when this backend's engine path takes no KV dtype flag (or no fp8), None when the policy may set the flag.
    Metal stores the KV cache as int8 and is given no flag (qwen4_family.kv_flag_wanted), the SYCL Strata port takes no
    --kv, and fp8 KV is CUDA-only (qwen4_family.KV_BACKENDS).  An unknown backend (None) sets no gate."""
    be = str(backend or "").strip().lower()
    if not be:
        return None
    if be in NO_KV_BACKENDS:
        return NO_KV_BACKENDS[be]
    if dtype == "fp8" and be != "cuda":
        return f"kv policy: fp8 KV is a CUDA-only format; on {be} the start keeps its args"
    return None


def apply(cfg: dict, args: list, exe: str | None = None, vram_mib: float | None = None, backend: str | None = None) -> tuple[list, str]:
    """(args, note): the policy's dtype in the engine's args, or what stays and why ("" when nothing to say).
    The person's own --kv / --kv-type always wins; a start the card cannot hold stops only on "refuse": true."""
    policy = (cfg or {}).get("kv_policy")
    if not isinstance(policy, dict):
        return args, ""
    dtype = normalize(policy.get("dtype"))
    if dtype is None:
        return args, f'kv policy: unknown dtype {policy.get("dtype")!r} (fp16, fp8, int8, q4, k8v4 or auto); nothing changed'
    fam = family_of(cfg, exe)
    args = list(args)
    ctx = max_context(args)
    above = policy.get("above")
    if isinstance(above, int) and not isinstance(above, bool) and above > 0 and ctx <= above:
        return args, ""                                        # the policy is for bigger contexts only
    if fam in KEEPS:
        return args, KEEPS[fam]
    flag = FLAGS[fam]
    if dtype == "auto":
        if not vram_mib or float(vram_mib) <= 0:
            return args, 'kv policy: "auto" needs the card\'s memory to pick a dtype; nothing changed'
        order = QUALITY[fam]
        dtype = next((d for d in order if (kv_mib(fam, d, ctx) or float("inf")) < float(vram_mib)), order[-1] if order else None)
        if dtype is None:
            return args, ""
    if dtype not in TABLES[fam]:
        return args, f"kv policy: {ENGINES[fam]} does not take a KV dtype of {dtype}; the start keeps its args"
    gate = backend_gate(dtype, backend)
    if gate:
        return args, gate
    if flag is None:
        return args, f"kv policy: {ENGINES[fam]} does not take a KV dtype flag; the start keeps its args"
    value = TABLES[fam][dtype]
    cur = flag_value(args, flag)
    if cur == value:
        return args, ""
    if cur is not None:
        return args, (f"kv policy wants {flag} {value} but the args carry {flag} {cur}; keeping the args "
                      "(the person's value wins)")
    mib = kv_mib(fam, dtype, ctx)
    note = f"kv policy: {flag} {value} at {ctx} tokens (KV about {mib:.0f} MiB" + \
             (f" on this {float(vram_mib):.0f} MiB card)" if vram_mib else ")")
    if vram_mib and mib >= float(vram_mib):
        if policy.get("refuse") is True:
            raise SystemExit(f"[strata] kv policy: the KV cache alone needs about {mib:.0f} MiB at {ctx} tokens, "
                             f"more than this card's {float(vram_mib):.0f} MiB; the start is refused "
                             '("kv_policy": {"refuse": false} warns instead)')
        note += "; this does not fit the card - expect a slow start or the engine's own refusal"
    return set_flag(args, flag, value), note