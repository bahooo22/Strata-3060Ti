// gpu: cpu lane - miss experts computed by the CPU pool (STRATA_NEMO_CPU_LANE)
#pragma once

#include <cstdint>

namespace strata::nemotron {
struct Weights;
struct Geometry;

namespace cpu_lane {

/// Binds the model and starts the pool when STRATA_NEMO_CPU_LANE=1 (IQ4_NL experts only).  Off by default:
/// the CPU rows round the activation and the sums differently from the GPU mmvq, so the bits change.
void init(const Weights* w, const Geometry* g);
/// True when the lane is armed (env on, IQ4_NL experts, frac > 0).
bool enabled();
/// True when this (layer, expert) miss is routed to the CPU: hash of the key, STRATA_NEMO_CPU_FRAC percent.
/// Key-hashed, not a counter, so the same expert takes the same lane on every run (determinism).
bool take_miss(int il, int ex);
/// Host buffer for the layer activation (n_embd floats).
float* host_x();
/// Starts the CPU batch on host_x(); ex_list[k] is the expert of the k-th result.
void submit(uint64_t il, const int* ex_list, int n);
/// Waits for the submitted batch.
void wait();
/// k-th result of the batch (n_embd floats).
const float* out(int k);

}  // namespace cpu_lane
}  // namespace strata::nemotron
