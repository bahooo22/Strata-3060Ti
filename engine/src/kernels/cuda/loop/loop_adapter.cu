// loop: Looped Qwen3.8-Flash-Next (qwen4_exp) safetensors loader & CUDA kernels.
// src/kernels/cuda/loop_adapter.cu - Looped Qwen3.8-Flash-Next (qwen4_exp) safetensors loader & CUDA kernels.
#include "strata/kernels/loop_adapter.hpp"
#include "strata/core/geometry.hpp"
#include "strata/kernels/bf16_bits.hpp"
#include "strata/kernels/f16_bits.hpp"

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::kernels {
namespace {
#include "loop_adapter_store.cuh"
#include "loop_adapter_kernels.cuh"
#include "loop_adapter_upload.cuh"
}  // namespace

#include "loop_adapter_api.cuh"
#include "loop_adapter_ops.cuh"
}  // namespace strata::kernels
