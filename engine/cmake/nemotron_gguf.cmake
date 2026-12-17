# strata-nemotron: NVIDIA Nemotron 3.5 Lightning (nemotron_h_moe) GGUF engine.  SPR: all of it lives in src/nemotron;
# the engine core (generate.cpp) only includes the entry and dispatches: strata::nemotron::run(argc, argv).
# Opt-in: STRATA_BUILD_NEMOTRON=ON (the default build has no Nemotron; `strata --families` lists it only in this build).
add_library(strata_nemotron STATIC
    src/nemotron/nemotron_geometry.cpp
    src/nemotron/nemotron_tensor.cpp
    src/nemotron/nemotron_weights.cpp
    src/nemotron/nemotron_forward.cpp
    src/nemotron/nemotron_tokenizer.cpp
    src/nemotron/nemotron_http.cpp
    src/nemotron/nemotron_serve.cpp
    src/nemotron/nemotron_gpu.cu
    src/nemotron/nemotron_main.cpp)
target_include_directories(strata_nemotron PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${CMAKE_CURRENT_SOURCE_DIR}/src/nemotron)
target_include_directories(strata_nemotron PRIVATE ${_strata_gpu_include_directories})
target_link_libraries(strata_nemotron PUBLIC strata_engine PRIVATE strata_kernels ${_strata_gpu_runtime_target})
if(WIN32)
  target_link_libraries(strata_nemotron PRIVATE ws2_32)
endif()
target_link_libraries(strata PRIVATE strata_nemotron)
target_include_directories(strata PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/nemotron)
target_compile_definitions(strata PRIVATE STRATA_HAVE_NEMOTRON=1)
