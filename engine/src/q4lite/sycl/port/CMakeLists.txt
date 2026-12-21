# strata-q4-lite: the Qwen4-35B-A3B (.strata v1.1/v1.2, Compact / Balanced / Ultra + MTP + Loop + Vision) CUDA / SYCL engine.
cmake_minimum_required(VERSION 3.24)
project(strata_q4lite LANGUAGES C CXX)

get_filename_component(engine_root "${CMAKE_CURRENT_SOURCE_DIR}/../../../.." ABSOLUTE)   # this copy lives in engine/src/q4lite/sycl/port (see README.md)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_LINK_DEPENDS_USE_LINKER OFF)

set(STRATA_GEOMETRY "q4_lite" CACHE STRING "")
include(${engine_root}/cmake/strata_geometry.cmake)
include(${engine_root}/cmake/strata_symbols.cmake)

set(Q4LITE_VERSION "" CACHE STRING "override of the engine version (empty: read engine/CMakeLists.txt)")
if(NOT Q4LITE_VERSION)
  file(READ "${engine_root}/CMakeLists.txt" _shared_cmake)
  string(REGEX MATCH "project\\(strata VERSION ([0-9]+(\\.[0-9]+)*)" _ "${_shared_cmake}")
  set(Q4LITE_VERSION "${CMAKE_MATCH_1}")
endif()
message(STATUS "strata-q4-lite version ${Q4LITE_VERSION}")

option(Q4LITE_SYCL "Build strata-q4-lite for Intel GPUs (SYCL / Level Zero, oneAPI icx / icpx)" OFF)
set(Q4LITE_SYCL_TARGETS "intel_gpu_bmg_g31" CACHE STRING "SYCL device targets (e.g. spir64 or intel_gpu_bmg_g31)")
set(Q4LITE_SYCL_EXTRA_FLAGS "" CACHE STRING "Extra SYCL compile/link flags")
set(Q4LITE_CUDA_ARCH "86" CACHE STRING "CUDA architectures (semicolon list)")
option(Q4LITE_VENDORED_ZSTD "Link the bundled zstd decoder even when the system has libzstd (release packages)" OFF)
find_package(Threads REQUIRED)

# --- zstd (the reader only decompresses) ---
find_library(ZSTD_LIBRARY NAMES zstd libzstd zstd_static)
find_path(ZSTD_INCLUDE_DIR zstd.h)
if(NOT Q4LITE_VENDORED_ZSTD AND ZSTD_LIBRARY AND ZSTD_INCLUDE_DIR)
  set(_zstd_link "${ZSTD_LIBRARY}")
  set(_zstd_inc "${ZSTD_INCLUDE_DIR}")
else()
  set(_zd "${engine_root}/third_party/zstd-dec")
  add_library(strata_zstd_dec STATIC
    ${_zd}/common/debug.c ${_zd}/common/entropy_common.c ${_zd}/common/error_private.c ${_zd}/common/fse_decompress.c
    ${_zd}/common/xxhash.c ${_zd}/common/zstd_common.c ${_zd}/decompress/huf_decompress.c ${_zd}/decompress/zstd_ddict.c
    ${_zd}/decompress/zstd_decompress.c ${_zd}/decompress/zstd_decompress_block.c)
  target_include_directories(strata_zstd_dec PUBLIC ${_zd} ${_zd}/common ${_zd}/decompress)
  target_compile_definitions(strata_zstd_dec PRIVATE ZSTD_DISABLE_ASM=1)
  set(_zstd_link strata_zstd_dec)
  set(_zstd_inc "")
endif()

set(_ling ${engine_root}/src/ling32)

# --- the CPU core: container reader, S_K codecs, manifest, PLE hash and table reader, Vision preprocessing & CPU encoder ---
# The S_K / SF4 / MX8 codecs on x86 are the run-time ISA tiers of cmake/backends/quant.cmake (sk_dispatch.cpp + sk_codecs_base.cpp +
# x86/sk_codecs_avx2.cpp + x86/sk_codecs_avx512.cpp, picked from caps() in isa.cpp): a CPU without AVX2 never executes an AVX2
# instruction and a -march=native host cannot leak wider code into the base tier.  Everywhere else sk_codecs.cpp stays the one
# compile-time-selected TU (its NEON dotprod is checked at run time inside it).  The same set as src/q4lite/CMakeLists.txt.
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  set(_q4_sk_srcs
    ${engine_root}/src/quant/sk_dispatch.cpp
    ${engine_root}/src/quant/sk_codecs_base.cpp
    ${engine_root}/src/quant/x86/sk_codecs_avx2.cpp
    ${engine_root}/src/quant/x86/sk_codecs_avx512.cpp
    ${engine_root}/src/quant/isa.cpp)
else()
  set(_q4_sk_srcs ${engine_root}/src/quant/sk_codecs.cpp)
endif()
add_library(q4lite_core STATIC
  ${engine_root}/src/artifact/strata_reader.cpp
  ${engine_root}/src/artifact/gguf_reader.cpp
  ${engine_root}/src/artifact/dequant.cpp
  ${_q4_sk_srcs}
  ${engine_root}/src/platform/direct_file.cpp
  ${engine_root}/src/platform/memory.cpp
  ${engine_root}/src/kernels/ngram.cpp
  ${engine_root}/src/ngram/ple_reader.cpp
  ${_ling}/ling32_vision.cpp
  q4_file.cpp
  q4_ple.cpp
  q4_moe_cpu.cpp)
target_include_directories(q4lite_core PUBLIC ${engine_root}/include ${_zstd_inc})
target_link_libraries(q4lite_core PUBLIC ${_zstd_link} Threads::Threads)
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64|amd64)$")
  target_compile_definitions(q4lite_core PRIVATE STRATA_SK_X86_TIERS=1)
  if(MSVC)
    # cl.exe does not contract the intrinsics (the quant.cmake contract); clang-cl / icx: the AVX-512 tier needs VNNI and contraction off
    set_source_files_properties(${engine_root}/src/quant/x86/sk_codecs_avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    if(CMAKE_CXX_COMPILER_ID MATCHES "^(Clang|IntelLLVM)$")
      set_source_files_properties(${engine_root}/src/quant/x86/sk_codecs_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512;/clang:-mavx512vnni;/clang:-ffp-contract=off")
    else()
      set_source_files_properties(${engine_root}/src/quant/x86/sk_codecs_avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
    endif()
  else()
    # the tier files are -ffp-contract=off: the float steps are the base tier's in the base tier's order and the integer sums are
    # exact, so the S_K dots are bit-identical per tier (the contract of cmake/backends/quant.cmake)
    set_source_files_properties(${engine_root}/src/quant/sk_codecs_base.cpp PROPERTIES COMPILE_OPTIONS "-ffp-contract=off;-mno-avx;-mno-avx2;-mno-fma;-mno-f16c")
    set_source_files_properties(${engine_root}/src/quant/x86/sk_codecs_avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-ffp-contract=off")
    set_source_files_properties(${engine_root}/src/quant/x86/sk_codecs_avx512.cpp PROPERTIES COMPILE_OPTIONS
                                "-mavx512f;-mavx512bw;-mavx512vl;-mavx512dq;-mavx512vnni;-mavx2;-mfma;-mf16c;-ffp-contract=off")
  endif()
endif()
if(Q4LITE_SYCL)
  if(WIN32)
    target_compile_definitions(q4lite_core PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
    target_compile_options(q4lite_core PRIVATE /fp:precise)
  else()
    # no global -mavx2 -mfma -mf16c here: the codecs' ISA is the tier files' own now — a CPU without AVX2 must not execute
    # AVX2 code of the base tier, and a -march=native host must not leak wider code into it
    target_compile_options(q4lite_core PRIVATE -ffp-model=precise -ffp-contract=off)
  endif()
endif()

# --- the GPU part ---
if(Q4LITE_SYCL)
  set(_sy_root ${engine_root}/sycl)
  set(_sy_kc ${_sy_root}/src/kernels/cuda)
  set(_q4_host_srcs q4_model.cu q4_engine.cu q4_mixers_fn.cu q4_loop.cu q4_mtp.cu q4_vision.cu q4_dflash2_sy.cu ${engine_root}/src/kernels/cuda/qsa/qsa_pattn.cu)
  set_source_files_properties(${_q4_host_srcs} PROPERTIES LANGUAGE CXX)

  set(_q4_sy_srcs
    ${_ling}/sycl/ling32_sy_core.cpp
    ${_ling}/sycl/ling32_sy_todo.cpp
    ${_ling}/sycl/ling32_sy_k_trunk.cpp
    ${_ling}/sycl/ling32_sy_k_moe.cpp
    ${_ling}/sycl/ling32_sy_k_moe_xmx.cpp
    ${_ling}/sycl/ling32_sy_k_router.cpp
    ${_ling}/sycl/ling32_sy_k_misc.cpp
    ${_ling}/sycl/ling32_sy_k_vision.cpp
    sycl/q4_sy_glue.cpp
    sycl/q4_sy_moe.cpp
    sycl/q4_sy_gdn.cpp
    sycl/q4_sy_attn.cpp
    ${_sy_kc}/dflash2.dp.cpp
    ${_sy_kc}/rope.dp.cpp
    ${_sy_kc}/native_rope.dp.cpp
    ${_sy_kc}/native_qsa.dp.cpp
    ${_sy_kc}/native_qsa_indexer.dp.cpp
    ${_sy_kc}/native_qsa_score.dp.cpp
    ${_sy_kc}/qsa.dp.cpp
    ${_sy_kc}/qsa_select.dp.cpp
    ${_sy_kc}/qsa_decode_attn.dp.cpp
    ${_sy_kc}/qsa_prompt_attn.dp.cpp
    ${_sy_kc}/qsa_prompt_attn_esimd.dp.cpp
    ${_sy_kc}/qsa_prompt_attn_xmx.dp.cpp
    ${_sy_kc}/qsa_prompt_attn_union.dp.cpp
    ${_sy_kc}/kv_q8.dp.cpp
    ${_sy_kc}/kv_q4.dp.cpp
    ${_sy_kc}/kv_stream.dp.cpp)

  add_library(q4lite_gpu STATIC ${_q4_host_srcs} ${_q4_sy_srcs})
  target_include_directories(q4lite_gpu BEFORE PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/sycl/sycl_compat"
    "${_sy_root}/include")
  target_include_directories(q4lite_gpu PUBLIC
    ${engine_root}/include
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${_ling})
  target_compile_definitions(q4lite_gpu PUBLIC
    STRATA_USE_SYCL=1
    STRATA_GDN_PAIR_GROUPED=1
    STRATA_Q2_WORD_FAST=1
    STRATA_IQ4NL_LUT_SWAR=1
    STRATA_IQ4XS_LUT_SWAR=1
    STRATA_IQ4_LUT_SWAR=1
    STRATA_IQ3S_SIGN_FAST=1
    STRATA_IQ3S_SIGN_APPLY_FAST=1)
  if(Q4LITE_SYCL_TARGETS MATCHES "bmg|lnl")
    target_compile_definitions(q4lite_gpu PUBLIC STRATA_XMX_SG16=1)
  endif()
  if(WIN32)
    target_compile_definitions(q4lite_gpu PUBLIC NOMINMAX _CRT_SECURE_NO_WARNINGS)
    target_compile_options(q4lite_gpu PUBLIC
      -fsycl -O2 -fp-model=precise
      -fsycl-default-sub-group-size=32
      -fsycl-device-code-split=per_kernel
      -foffload-fp32-prec-div -foffload-fp32-prec-sqrt
      "-fsycl-targets=${Q4LITE_SYCL_TARGETS}"
      -Wno-unused-parameter -Wno-unused-variable -Wno-unused-function -Wno-deprecated-declarations)
    target_link_options(q4lite_gpu PUBLIC
      -fsycl
      -fsycl-default-sub-group-size=32
      -fsycl-device-code-split=per_kernel
      -foffload-fp32-prec-div -foffload-fp32-prec-sqrt
      "-fsycl-targets=${Q4LITE_SYCL_TARGETS}")
  else()
    target_compile_options(q4lite_gpu PUBLIC
      -fsycl -O3 -ffp-model=precise
      -fsycl-default-sub-group-size=32
      -fsycl-device-code-split=per_kernel
      -foffload-fp32-prec-div -foffload-fp32-prec-sqrt
      "-fsycl-targets=${Q4LITE_SYCL_TARGETS}"
      -Wno-unused-parameter -Wno-unused-variable -Wno-unused-function -Wno-deprecated-declarations)
    target_link_options(q4lite_gpu PUBLIC
      -fsycl -ffp-model=precise
      -fsycl-default-sub-group-size=32
      -fsycl-device-code-split=per_kernel
      -foffload-fp32-prec-div -foffload-fp32-prec-sqrt
      "-fsycl-targets=${Q4LITE_SYCL_TARGETS}")
  endif()
  if(Q4LITE_SYCL_TARGETS MATCHES "spir64")
    target_link_options(q4lite_gpu PUBLIC "-Xsycl-target-backend=spir64" "-cl-fp32-correctly-rounded-divide-sqrt -ze-opt-greater-than-4GB-buffer-required")
  endif()
  if(Q4LITE_SYCL_EXTRA_FLAGS)
    separate_arguments(_sy_extra NATIVE_COMMAND "${Q4LITE_SYCL_EXTRA_FLAGS}")
    target_compile_options(q4lite_gpu PUBLIC ${_sy_extra})
    target_link_options(q4lite_gpu PUBLIC ${_sy_extra})
  endif()
  target_link_libraries(q4lite_gpu PUBLIC q4lite_core)

  add_executable(strata-q4-lite q4_main.cpp)
  target_compile_definitions(strata-q4-lite PRIVATE Q4LITE_VERSION="${Q4LITE_VERSION}")
  target_link_libraries(strata-q4-lite PRIVATE q4lite_gpu)
else()
  set(CMAKE_CUDA_ARCHITECTURES ${Q4LITE_CUDA_ARCH})
  set(CMAKE_CUDA_STANDARD 17)
  enable_language(CUDA)
  find_package(CUDAToolkit REQUIRED)
  add_library(q4lite_gpu STATIC
    ${_ling}/ling32_kernels.cu ${_ling}/ling32_layers.cu ${_ling}/ling32_moe_tc.cu ${_ling}/ling32_mla_exp.cu ${_ling}/ling32_mla_exp_hip.cu
    ${engine_root}/src/kernels/cuda/mla/mla_latent_attn.cu
    q4_model.cu q4_glue.cu q4_moe.cu q4_engine.cu q4_loop.cu q4_mtp.cu q4_vision.cu)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/q4_mixers_fn.cu")
    include(${CMAKE_CURRENT_SOURCE_DIR}/q4_mixer_sources.cmake)
    target_sources(q4lite_gpu PRIVATE q4_mixers_fn.cu ${Q4_MIXER_KERNELS})
    target_compile_definitions(q4lite_gpu PUBLIC ${Q4_MIXER_DEFS})
    set_source_files_properties(${Q4_MIXER_FASTMATH} PROPERTIES COMPILE_OPTIONS "--use_fast_math")
    target_include_directories(q4lite_gpu PRIVATE ${engine_root}/third_party/ggml)
  else()
    target_sources(q4lite_gpu PRIVATE q4_mixers_stub.cpp)
  endif()
  target_include_directories(q4lite_gpu PUBLIC ${engine_root}/include ${CMAKE_CURRENT_SOURCE_DIR} ${_ling})
  target_compile_options(q4lite_gpu PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:--expt-relaxed-constexpr;-lineinfo>)
  target_link_libraries(q4lite_gpu PUBLIC q4lite_core CUDA::cudart)
  set_target_properties(q4lite_gpu PROPERTIES CUDA_RUNTIME_LIBRARY Shared)

  add_executable(strata-q4-lite q4_main.cpp)
  target_compile_definitions(strata-q4-lite PRIVATE Q4LITE_VERSION="${Q4LITE_VERSION}")
  target_link_libraries(strata-q4-lite PRIVATE q4lite_gpu)
  set_target_properties(strata-q4-lite PROPERTIES CUDA_RUNTIME_LIBRARY Shared)
endif()
