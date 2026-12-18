# src/nemotron layout

One subdirectory = one feature. Every part of that feature lives in its directory, one file per part.
The engine entry stays at the root: `nemotron_engine.hpp` — `src/program/generate.cpp` includes it and
dispatches `strata::nemotron::run(argc, argv)`.

| directory | feature | files | what is inside |
|---|---|---|---|
| `geometry/` | model geometry | `geometry.hpp`, `geometry.cpp` | the Nemotron 3.5 Lightning geometry read from GGUF metadata: Mamba-2 hybrid layers, MoE, the nextn (MTP) block |
| `tensor/` | GGUF matrix view | `tensor.hpp`, `tensor.cpp` | a GGUF matrix as the CPU reference reads it: dim 0 is the row, the rest flatten into n_out rows, dequantized on the fly |
| `weights/` | weight binding | `weights.hpp`, `weights.cpp` | trunk tensors bound by name; every layer is exactly one of Mamba-2 mixer, attention (NoPE GQA), MoE |
| `forward/` | CPU reference | `forward.hpp`, `forward.cpp` | one token at a time: Mamba-2 conv/ssm state per mamba layer, K/V pool per attention layer |
| `tokenizer/` | tokenizer | `tokenizer.hpp`, `tokenizer.cpp` | GPT-2 byte-level BPE of the GGUF (pixtral pre-split, ignore_merges) |
| `serve/` | line protocol | `serve.hpp`, `serve.cpp` | the engine stdin/stdout protocol: READY, GEN, T, DONE, QUIT |
| `http/` | HTTP server | `http.hpp`, `http.cpp` | minimal OpenAI-compatible server: GET /health, GET /v1/models, POST /v1/chat/completions |
| `cli/` | entry dispatch | `main.cpp` | argument parsing and the CPU reference / CUDA (`--gpu`) dispatch |
| `gpu/` | CUDA path | `gpu.hpp`, `gpu.cu`, `fa.cuh`, `internal.hpp`, `env.hpp`, `prof.hpp`, `kernels_attn.cuh`, `kernels_moe.cuh`, `kernels_mamba.cuh` | the CUDA decode and prefill path: `gpu.cu` is the compilation unit (Impl methods, prefill, micro-benchmark), `fa.cuh` is the TC flash-attention kernel, `kernels_attn.cuh`/`kernels_moe.cuh`/`kernels_mamba.cuh` are the device kernels, `internal.hpp`/`env.hpp`/`prof.hpp` are catalog-private (Impl, lazy flags, profiler) |

Rules:

- a feature has one public face, `<feature>/<feature>.hpp`; internals (`internal.hpp`, `*.cuh`, `*.inc`)
  never leave their directory;
- dependencies point down this table only, no cycles;
- a file header is one line: `// <feature>: <part>` (rolled out by the normalization commits);
- parts stay at or below 600 lines; a file without a row here is a violation.