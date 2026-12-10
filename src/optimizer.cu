#include "circuit.h"
#include "optimizer.h"
#include <chrono>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include <boost/multiprecision/cpp_int.hpp>

#include <cuda/std/utility>
#include <cuda_runtime.h>
#include <iomanip>
#include <iostream>
#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/fill.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/sort.h>
#include <thrust/copy.h>

static void check(cudaError_t status) {
  if (status != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(status));
}

constexpr int fused_local_stage = 5;

CudaOptimizer::CudaOptimizer(int num_threads) : _num_threads(num_threads) {
  if (num_threads <= 0)
    throw std::invalid_argument("Thread count must be positive");
}

CudaOptimizer::~CudaOptimizer() {
  if (next_idx)
    cudaFree(next_idx);
  if (device_num_gates_)
    cudaFree(device_num_gates_);
  if (device_changed_)
    cudaFree(device_changed_);
  if (device_gates_)
    cudaFree(device_gates_);
  if (device_owning_pattern_)
    cudaFree(device_owning_pattern_);
  if (device_is_selected_)
    cudaFree(device_is_selected_);
  if (device_link_owner_)
    cudaFree(device_link_owner_);
  if (device_match_counts_)
    cudaFree(device_match_counts_);
  if (device_storage_)
    cudaFree(device_storage_);
}

void CudaOptimizer::copy_from_host(const Circuit &host) {
  if (host.gate_capacity)
    check(cudaMemcpy(device_storage_, host.storage.get(), host.bytes(),
                     cudaMemcpyHostToDevice));
  num_gates_ = host.num_gates;
  check(cudaMemcpy(device_num_gates_, &num_gates_, sizeof(int),
                   cudaMemcpyHostToDevice));
}

void CudaOptimizer::setup(const Circuit &host) {
  if (ready_)
    throw std::logic_error("Optimizer already set up");
  if (host.gate_capacity) {
    check(cudaMalloc(&device_storage_, host.bytes()));
    check(cudaMemcpy(device_storage_, host.storage.get(), host.bytes(),
                     cudaMemcpyHostToDevice));
  }
  if (host.gate_capacity) {
    /* need to initialize owning pattern to MAX value*/
    check(
        cudaMalloc(&device_owning_pattern_, host.gate_capacity * sizeof(int)));

    auto begin = thrust::device_pointer_cast(device_owning_pattern_);
    thrust::fill(begin, begin + host.gate_capacity, INT_MAX);

    check(cudaMalloc(&device_is_selected_, host.gate_capacity * sizeof(int)));
    begin = thrust::device_pointer_cast(device_is_selected_);
    thrust::fill(begin, begin + host.gate_capacity, Pattern::NONE);
    check(cudaMalloc(&next_idx, host.gate_capacity * sizeof(int)));
    check(cudaMemset(next_idx, 0xff, host.gate_capacity * sizeof(int)));
  }
  if (link_mode_ == LinkMode::InlineStages123) {
    const int link_resource_count = host.gate_capacity + 2 * host.num_qubits;
    if (link_resource_count > 0)
      check(cudaMalloc(&device_link_owner_,
                       link_resource_count * sizeof(int)));
    check(cudaMalloc(&device_match_counts_, 6 * sizeof(int)));
  }
  num_gates_ = host.num_gates;
  gate_capacity_ = host.gate_capacity;
  num_qubits_ = host.num_qubits;
  check(cudaMalloc(&device_num_gates_, sizeof(int)));
  check(cudaMalloc(&device_changed_, sizeof(int)));
  check(cudaMemcpy(device_num_gates_, &num_gates_, sizeof(int),
                   cudaMemcpyHostToDevice));
  const CircuitView view =
      circuit_view(device_storage_, gate_capacity_, num_qubits_);
  check(cudaMalloc(&device_gates_, sizeof(CircuitView)));
  check(cudaMemcpy(device_gates_, &view, sizeof(CircuitView),
                   cudaMemcpyHostToDevice));
  ready_ = true;
}

float CudaOptimizer::ensure_capacity(Circuit &host, int min_capacity) {
  if (min_capacity <= gate_capacity_)
    return 0.0f;
  const auto started = std::chrono::steady_clock::now();
  check(cudaDeviceSynchronize());
  copy_to_host(host);
  int new_capacity = std::max(gate_capacity_, 1);
  while (new_capacity < min_capacity) {
    if (new_capacity > INT_MAX / 2) {
      new_capacity = min_capacity;
      break;
    }
    new_capacity *= 2;
  }
  host.reserve_gate_capacity(new_capacity);

  if (device_storage_)
    check(cudaFree(device_storage_));
  check(cudaMalloc(&device_storage_, host.bytes()));
  check(cudaMemcpy(device_storage_, host.storage.get(), host.bytes(),
                   cudaMemcpyHostToDevice));
  gate_capacity_ = new_capacity;

  if (device_owning_pattern_)
    check(cudaFree(device_owning_pattern_));
  if (device_is_selected_)
    check(cudaFree(device_is_selected_));
  if (next_idx)
    check(cudaFree(next_idx));
  if (device_link_owner_)
    check(cudaFree(device_link_owner_));
  check(cudaMalloc(&device_owning_pattern_, gate_capacity_ * sizeof(int)));
  check(cudaMalloc(&device_is_selected_, gate_capacity_ * sizeof(int)));
  check(cudaMalloc(&next_idx, gate_capacity_ * sizeof(int)));
  if (link_mode_ == LinkMode::InlineStages123) {
    const int link_resource_count = gate_capacity_ + 2 * num_qubits_;
    if (link_resource_count > 0)
      check(cudaMalloc(&device_link_owner_,
                       link_resource_count * sizeof(int)));
  }
  auto owners = thrust::device_pointer_cast(device_owning_pattern_);
  thrust::fill(owners, owners + gate_capacity_, INT_MAX);
  auto selected = thrust::device_pointer_cast(device_is_selected_);
  thrust::fill(selected, selected + gate_capacity_, Pattern::NONE);
  check(cudaMemset(next_idx, 0xff, gate_capacity_ * sizeof(int)));

  const CircuitView view =
      circuit_view(device_storage_, gate_capacity_, num_qubits_);
  check(cudaMemcpy(device_gates_, &view, sizeof(CircuitView),
                   cudaMemcpyHostToDevice));
  return std::chrono::duration<float, std::milli>(
             std::chrono::steady_clock::now() - started)
      .count();
}

/** @brief Asserts rz gate angle is pi/2 || -pi/2 */
static __device__ inline bool is_phase_gate(const float *angle) {
  return (angle[0] == 0.5f || angle[0] == -0.5f) && angle[1] == 0.0f;
}

//
/** Reserve the write set for a discovered pattern. Inline mode reserves the
 * changed gates, their immediate link neighbors, and affected wire boundaries.
 * Full-relink mode retains the existing pattern-gate arbitration. */
static __device__ inline void claim_pattern(int idx, Pattern pattern,
                                            const int *gate_indices,
                                            int gate_count, int *owning_pattern,
                                            int *is_selected,
                                            const CircuitView &circuit,
                                            int *link_owner,
                                            int gate_capacity,
                                            bool inline_unlink) {
  if (inline_unlink) {
    is_selected[idx] = pattern;
    int write_gates[5] = {-1, -1, -1, -1, -1};
    int write_count = 0;
    if (pattern == Pattern::HP_TOGGLE || pattern == Pattern::HPC_TOGGLE ||
        pattern == Pattern::HCNOT_CANCEL) {
      write_count = gate_count;
      for (int i = 0; i < write_count; ++i)
        write_gates[i] = gate_indices[i];
    } else if (pattern == Pattern::RZ_MERGE) {
      write_gates[write_count++] = gate_indices[0];
      write_gates[write_count++] = gate_indices[gate_count - 1];
    } else {
      write_gates[write_count++] = gate_indices[0];
      write_gates[write_count++] = gate_indices[gate_count - 1];
    }

    for (int i = 0; i < write_count; ++i)
      atomicMin(&link_owner[write_gates[i]], idx);

    int link_gates[5] = {-1, -1, -1, -1, -1};
    int link_count = 0;
    if (pattern == Pattern::HPC_TOGGLE) {
      link_gates[link_count++] = gate_indices[0];
      link_gates[link_count++] = gate_indices[4];
    } else if (pattern == Pattern::HCNOT_CANCEL) {
      for (int i = 0; i < gate_count; ++i)
        link_gates[link_count++] = gate_indices[i];
    } else if (pattern != Pattern::HP_TOGGLE) {
      link_gates[link_count++] = write_gates[0];
      link_gates[link_count++] = write_gates[write_count - 1];
    }

    for (int i = 0; i < link_count; ++i) {
      const int gate = link_gates[i];
      atomicMin(&link_owner[gate], idx);
      const int operand_count = circuit.qubit_1[gate] >= 0 ? 2 : 1;
      for (int operand = 0; operand < operand_count; ++operand) {
        const int qubit = operand == 0 ? circuit.qubit_0[gate]
                                       : circuit.qubit_1[gate];
        const int prev = circuit.prev_idx[operand][gate];
        const int next = circuit.next_idx[operand][gate];
        if (prev >= 0)
          atomicMin(&link_owner[prev], idx);
        else
          atomicMin(&link_owner[gate_capacity + 2 * qubit], idx);
        if (next >= 0)
          atomicMin(&link_owner[next], idx);
        else
          atomicMin(&link_owner[gate_capacity + 2 * qubit + 1], idx);
      }
    }
    return;
  }
  atomicExch(&is_selected[idx], pattern);
  __threadfence(); // recall MFENCE from lec; ensures selection precedes loop

  for (int gate = 0; gate < gate_count; ++gate) {
    int previous_owner = atomicMin(&owning_pattern[gate_indices[gate]], idx);
    if (previous_owner < idx) {
      atomicExch(&is_selected[idx], Pattern::NONE);
    } else if (previous_owner > idx && previous_owner != INT_MAX) {
      atomicExch(&is_selected[previous_owner], Pattern::NONE);
    }
  }
}

// Each helper checks one pattern, given the starting H and its next two gates.
static __device__ inline bool match_hp(int idx, int next_1_idx, int next_2_idx,
                                       const CircuitView &circuit,
                                       int *owning_pattern, int *is_selected,
                                       int *link_owner, int gate_capacity,
                                       bool inline_unlink) {
  if (circuit.gate_type[next_1_idx] != GATE::RZ ||
      circuit.gate_type[next_2_idx] != GATE::HADAMARD)
    return false;

  float angle[] = {circuit.angle_pi[0][next_1_idx],
                   circuit.angle_pi[1][next_1_idx]};
  if (!is_phase_gate(angle))
    return false;

  int gate_indices[] = {idx, next_1_idx, next_2_idx};
  claim_pattern(idx, Pattern::HP_TOGGLE, gate_indices, 3, owning_pattern,
                is_selected, circuit, link_owner, gate_capacity,
                inline_unlink);
  return true;
}

static __device__ inline bool match_hpc(int idx, int next_1_idx, int next_2_idx,
                                        const CircuitView &circuit,
                                        int *owning_pattern, int *is_selected,
                                        int *link_owner, int gate_capacity,
                                        bool inline_unlink) {
  if (circuit.gate_type[next_1_idx] != GATE::RZ ||
      circuit.gate_type[next_2_idx] != GATE::CNOT)
    return false;

  float next_1_angle[] = {circuit.angle_pi[0][next_1_idx],
                          circuit.angle_pi[1][next_1_idx]};
  if (!is_phase_gate(next_1_angle))
    return false;

  // The starting H must be on the CNOT target.
  if (circuit.qubit_0[idx] != circuit.qubit_1[next_2_idx])
    return false;

  int next_3_idx = circuit.next_idx[1][next_2_idx];
  if (next_3_idx == -1 || circuit.gate_type[next_3_idx] != GATE::RZ)
    return false;

  // The second phase gate must have the opposite angle.
  if (circuit.angle_pi[0][next_3_idx] != -1 * next_1_angle[0] ||
      circuit.angle_pi[1][next_3_idx] != 0)
    return false;

  int next_4_idx = circuit.next_idx[0][next_3_idx];
  if (next_4_idx == -1 || circuit.gate_type[next_4_idx] != GATE::HADAMARD)
    return false;

  int gate_indices[] = {idx, next_1_idx, next_2_idx, next_3_idx, next_4_idx};
  claim_pattern(idx, Pattern::HPC_TOGGLE, gate_indices, 5, owning_pattern,
                is_selected, circuit, link_owner, gate_capacity,
                inline_unlink);
  return true;
}

static __device__ inline bool
match_hcnot(int idx, int next_1_idx, int next_2_idx, const CircuitView &circuit,
            int *owning_pattern, int *is_selected, int *link_owner,
            int gate_capacity, bool inline_unlink) {
  if (circuit.gate_type[next_1_idx] != GATE::CNOT ||
      circuit.gate_type[next_2_idx] != GATE::HADAMARD)
    return false;

  // The starting H must be on the CNOT control.
  if (circuit.qubit_0[idx] != circuit.qubit_0[next_1_idx])
    return false;

  int target_prev_1_idx = circuit.prev_idx[1][next_1_idx];
  if (target_prev_1_idx == -1 ||
      circuit.gate_type[target_prev_1_idx] != GATE::HADAMARD)
    return false;

  int target_next_2_idx = circuit.next_idx[1][next_1_idx];
  if (target_next_2_idx == -1 ||
      circuit.gate_type[target_next_2_idx] != GATE::HADAMARD)
    return false;

  int gate_indices[] = {idx, next_1_idx, next_2_idx, target_prev_1_idx,
                        target_next_2_idx};
  claim_pattern(idx, Pattern::HCNOT_CANCEL, gate_indices, 5, owning_pattern,
                is_selected, circuit, link_owner, gate_capacity,
                inline_unlink);
  return true;
}

// A bounded per-thread buffer avoids host-only std::vector operations in device
// code. Reaching the limit conservatively stops the search.
constexpr int pair_gate_capacity = 64;

static __device__ inline bool append_gate_indices(int *gate_indices,
                                                  int &gate_count, int capacity,
                                                  const int *block,
                                                  int block_count) {
  // Check the entire block first: failure must not append a partial block.
  if (block_count > capacity - gate_count)
    return false;
  for (int i = 0; i < block_count; ++i)
    gate_indices[gate_count++] = block[i];
  return true;
}

/** @brief returns the index of either the next element to look
 * or the unchanged candidate index (if the search fails)
 */
static __device__ inline int advance_rz(const CircuitView &circuit,
                                        const int idx, int next_1_idx,
                                        int *gate_indices, int &gate_count,
                                        int capacity) {

  auto next_idx = circuit.next_idx;
  // int next_1_idx = next_idx[0][idx];
  int next_2_idx;
  int next_3_idx;
  if (next_1_idx != -1) {
    // c (control) pattern check
    if (circuit.gate_type[next_1_idx] == GATE::CNOT) {
      // check if cnot is control or target along the same wire
      if (circuit.qubit_0[next_1_idx] == circuit.qubit_0[idx]) {
        const int block[] = {next_1_idx};
        if (!append_gate_indices(gate_indices, gate_count, capacity, block, 1))
          return next_1_idx;
        return next_idx[0][next_1_idx];
      } else if (circuit.qubit_1[next_1_idx] ==
                 circuit.qubit_0[idx]) { // target bit on the same wire
        // make sure middle gate is RZ
        next_2_idx = next_idx[1][next_1_idx];
        if (next_2_idx == -1 || circuit.gate_type[next_2_idx] != GATE::RZ)
          return next_1_idx;

        // make sure last gate is also cnot target
        next_3_idx = next_idx[0][next_2_idx];
        if (next_3_idx == -1 || circuit.gate_type[next_3_idx] != GATE::CNOT ||
            circuit.prev_idx[1][next_3_idx] != next_2_idx)
          return next_1_idx;

        if (circuit.qubit_0[next_1_idx] != circuit.qubit_0[next_3_idx] ||
            circuit.qubit_1[next_1_idx] != circuit.qubit_1[next_3_idx] ||
            circuit.next_idx[0][next_1_idx] != next_3_idx)
          return next_1_idx;

        // entire gate sequence established -> true case
        const int block[] = {next_1_idx, next_2_idx, next_3_idx};
        if (!append_gate_indices(gate_indices, gate_count, capacity, block, 3))
          return next_1_idx;
        return next_idx[1][next_3_idx];
      }
    }
    // h c h (target) pattern check
    else if (circuit.gate_type[next_1_idx] == GATE::HADAMARD) {
      // check middle gate is cnot target
      next_2_idx = next_idx[0][next_1_idx];
      if (next_2_idx == -1 || circuit.gate_type[next_2_idx] != GATE::CNOT ||
          circuit.prev_idx[1][next_2_idx] != next_1_idx)
        return next_1_idx;

      // check 3rd gate is H
      next_3_idx = next_idx[1][next_2_idx];
      if (next_3_idx == -1 || circuit.gate_type[next_3_idx] != GATE::HADAMARD)
        return next_1_idx;

      // entire gate sequence complete -> return true
      const int block[] = {next_1_idx, next_2_idx, next_3_idx};
      if (!append_gate_indices(gate_indices, gate_count, capacity, block, 3))
        return next_1_idx;
      return next_idx[0][next_3_idx];
    }
  }
  return next_1_idx;
}

/**
 * @brief returns true if the cnot commutes with the next set of gates
 */
static __device__ inline bool
advance_cnot(const CircuitView &circuit, const int idx,
             cuda::std::pair<int, int> &next_qubits, int *gate_indices,
             int &gate_count, int capacity) {
  int next_ctrl_idx = next_qubits.first;
  int next_tgt_idx = next_qubits.second;
  // check if control qubit matches
  if (next_ctrl_idx != -1 && next_ctrl_idx != next_tgt_idx &&
      (next_tgt_idx == -1 || next_ctrl_idx < next_tgt_idx) &&
      circuit.gate_type[next_ctrl_idx] == GATE::CNOT &&
      circuit.qubit_0[next_ctrl_idx] == circuit.qubit_0[idx]) {

    const int block[] = {next_ctrl_idx};
    if (!append_gate_indices(gate_indices, gate_count, capacity, block, 1)) {
      return false;
    }
    // update the next qubits to look at
    next_qubits.first = circuit.next_idx[0][next_ctrl_idx];
    return true;
  }
  // check if target qubit matches
  else if (next_tgt_idx != -1 &&
           (next_ctrl_idx == -1 || next_tgt_idx < next_ctrl_idx)) {
    if (circuit.gate_type[next_tgt_idx] == GATE::CNOT &&
        next_ctrl_idx != next_tgt_idx &&
        circuit.qubit_1[next_tgt_idx] == circuit.qubit_1[idx]) {
      const int block[] = {next_tgt_idx};
      if (!append_gate_indices(gate_indices, gate_count, capacity, block, 1))
        return false;
      // update the next qubit gate to look at (for the target gate)
      next_qubits.second = circuit.next_idx[1][next_tgt_idx];
      return true;
    } else if (circuit.gate_type[next_tgt_idx] == GATE::HADAMARD) {
      int next_2_idx = circuit.next_idx[0][next_tgt_idx];
      // check middle is control cnot
      if (next_2_idx == -1 || circuit.gate_type[next_2_idx] != GATE::CNOT ||
          circuit.prev_idx[0][next_2_idx] != next_tgt_idx) {
        return false;
      }
      // check last qubit is H
      int next_3_idx = circuit.next_idx[0][next_2_idx];
      if (next_3_idx == -1 || circuit.gate_type[next_3_idx] != GATE::HADAMARD) {
        return false;
      }
      // Do not move past a dependency on the original control wire.
      // Gate indices retain the input's topological order.
      if (next_ctrl_idx != -1 && next_ctrl_idx <= next_3_idx)
        return false;

      // commute sequence complete -> return true
      const int block[] = {next_tgt_idx, next_2_idx, next_3_idx};
      if (!append_gate_indices(gate_indices, gate_count, capacity, block, 3))
        return false;

      // modify update the next gate to look (for target gate)
      next_qubits.second = circuit.next_idx[0][next_3_idx];
      return true;
    }
  }
  return false;
}

static __device__ inline bool match_pair(int idx, int next_1_idx,
                                         const CircuitView &circuit,
                                         int *owning_pattern, int *is_selected,
                                         int *next_index, int threadidx,
                                         int stage, int *link_owner,
                                         int gate_capacity,
                                         bool inline_unlink) {
  int gate_indices[pair_gate_capacity] = {idx};
  int gate_count = 1;

  next_index[threadidx] = idx;
  if (next_1_idx < 0)
    return false;
  // Handle adjacent self-inverse single-qubit gates first.
  if ((stage == 2 || stage == fused_local_stage) &&
      circuit.gate_type[idx] == circuit.gate_type[next_1_idx]) {
    switch (circuit.gate_type[idx]) {
    case GATE::HADAMARD: {
      gate_indices[gate_count++] = next_1_idx;
      next_index[threadidx] = next_1_idx;
      claim_pattern(idx, Pattern::HH_CANCEL, gate_indices, gate_count,
                    owning_pattern, is_selected, circuit, link_owner,
                    gate_capacity, inline_unlink);
      return true;
    }
    case GATE::NOT: {
      gate_indices[gate_count++] = next_1_idx;
      next_index[threadidx] = next_1_idx;
      claim_pattern(idx, Pattern::XX_CANCEL, gate_indices, gate_count,
                    owning_pattern, is_selected, circuit, link_owner,
                    gate_capacity, inline_unlink);
      return true;
    }
    default:
      break;
    }
  }
  if ((stage == 2 || stage == fused_local_stage) && circuit.gate_type[idx] == GATE::RZ) {
    int candidate = next_1_idx;
    while (candidate >= 0) {
      if (circuit.gate_type[candidate] == GATE::RZ &&
          circuit.qubit_0[candidate] == circuit.qubit_0[idx]) {
        if (!append_gate_indices(gate_indices, gate_count, pair_gate_capacity,
                                 &candidate, 1))
          return false;
        next_index[threadidx] = candidate;
        claim_pattern(idx, Pattern::RZ_MERGE, gate_indices, gate_count,
                      owning_pattern, is_selected, circuit, link_owner,
                      gate_capacity, inline_unlink);
        return true;
      }
      const int next = advance_rz(circuit, idx, candidate, gate_indices,
                                  gate_count, pair_gate_capacity);
      if (next == candidate)
        return false;
      candidate = next;
    }
  } else if ((stage == 3 || stage == fused_local_stage) && circuit.gate_type[idx] == GATE::CNOT) {
    cuda::std::pair<int, int> next_qubits = {circuit.next_idx[0][idx],
                                             circuit.next_idx[1][idx]};
    for (;;) {
      const int candidate = next_qubits.first;
      if (candidate >= 0 && candidate == next_qubits.second &&
          circuit.gate_type[candidate] == GATE::CNOT &&
          circuit.qubit_0[candidate] == circuit.qubit_0[idx] &&
          circuit.qubit_1[candidate] == circuit.qubit_1[idx]) {
        if (!append_gate_indices(gate_indices, gate_count, pair_gate_capacity,
                                 &candidate, 1))
          return false;
        next_index[threadidx] = candidate;
        claim_pattern(idx, Pattern::CNOT_CANCEL, gate_indices, gate_count,
                      owning_pattern, is_selected, circuit, link_owner,
                      gate_capacity, inline_unlink);
        return true;
      }
      if (!advance_cnot(circuit, idx, next_qubits, gate_indices, gate_count,
                        pair_gate_capacity))
        return false;
    }
  }

  return false;
}

/** @brief Find the start of Hadamard patterns to optimize
  1. H - P - H => P^ - H - P^
  2. H - P - CNOT target - P^ - H => P^ - CNOT target - P
  3. H - CNOT control - H => CNOT target
     H - CNOT target  - H => CNOT control
 */
__global__ void match(int N, const CircuitView &circuit, int *owning_pattern,
                      int *is_selected, int *next_index, int stage,
                      int *link_owner, int gate_capacity,
                      bool inline_unlink) {
  int idx = blockDim.x * blockIdx.x + threadIdx.x;
  if (idx >= N || circuit.gate_type[idx] == GATE::TOMBSTONE)
    return;
  const int next_1_idx = circuit.next_idx[0][idx];
  if (next_1_idx < 0)
    return;

  // In fused mode, give Hadamard reduction identities priority over HH.
  if ((stage == 1 || stage == fused_local_stage) && circuit.gate_type[idx] == GATE::HADAMARD) {
    const int next_2_idx = circuit.next_idx[0][next_1_idx];
    if (next_2_idx >= 0) {
      if (match_hp(idx, next_1_idx, next_2_idx, circuit, owning_pattern,
                   is_selected, link_owner, gate_capacity, inline_unlink))
        return;
      if (match_hpc(idx, next_1_idx, next_2_idx, circuit, owning_pattern,
                    is_selected, link_owner, gate_capacity, inline_unlink))
        return;
      if (match_hcnot(idx, next_1_idx, next_2_idx, circuit, owning_pattern,
                      is_selected, link_owner, gate_capacity, inline_unlink))
        return;
    }
  }
  if (stage == 2 || stage == 3 || stage == fused_local_stage)
    match_pair(idx, next_1_idx, circuit, owning_pattern, is_selected,
               next_index, idx, stage, link_owner, gate_capacity,
               inline_unlink);
}

static __device__ inline bool owns_link_resource(
    int idx, int gate, const CircuitView &circuit,
    const int *link_owner, int gate_capacity) {
  if (gate < 0 || link_owner[gate] != idx)
    return false;
  const int operand_count = circuit.qubit_1[gate] >= 0 ? 2 : 1;
  for (int operand = 0; operand < operand_count; ++operand) {
    const int qubit = operand == 0 ? circuit.qubit_0[gate]
                                   : circuit.qubit_1[gate];
    const int prev = circuit.prev_idx[operand][gate];
    const int next = circuit.next_idx[operand][gate];
    if (prev >= 0) {
      if (link_owner[prev] != idx)
        return false;
    } else if (link_owner[gate_capacity + 2 * qubit] != idx) {
      return false;
    }
    if (next >= 0) {
      if (link_owner[next] != idx)
        return false;
    } else if (link_owner[gate_capacity + 2 * qubit + 1] != idx) {
      return false;
    }
  }
  return true;
}

/** Check ownership of each changed gate and its local wire-link neighbors. */
static __device__ inline bool candidate_owns_links(
    int idx, Pattern pattern, const CircuitView &circuit,
    const int *next_index, const int *link_owner, int gate_capacity) {
  int data_gates[5] = {-1, -1, -1, -1, -1};
  int data_count = 0;
  int link_gates[5] = {-1, -1, -1, -1, -1};
  int link_count = 0;
  switch (pattern) {
  case Pattern::HP_TOGGLE: {
    const int p = circuit.next_idx[0][idx];
    data_gates[data_count++] = idx;
    data_gates[data_count++] = p;
    data_gates[data_count++] = circuit.next_idx[0][p];
    break;
  }
  case Pattern::HPC_TOGGLE: {
    const int p = circuit.next_idx[0][idx];
    const int cnot = circuit.next_idx[0][p];
    const int pconj = circuit.next_idx[1][cnot];
    const int h2 = circuit.next_idx[0][pconj];
    data_gates[data_count++] = idx;
    data_gates[data_count++] = p;
    data_gates[data_count++] = cnot;
    data_gates[data_count++] = pconj;
    data_gates[data_count++] = h2;
    link_gates[link_count++] = idx;
    link_gates[link_count++] = h2;
    break;
  }
  case Pattern::HCNOT_CANCEL: {
    const int cnot = circuit.next_idx[0][idx];
    data_gates[data_count++] = idx;
    data_gates[data_count++] = cnot;
    data_gates[data_count++] = circuit.next_idx[0][cnot];
    data_gates[data_count++] = circuit.prev_idx[1][cnot];
    data_gates[data_count++] = circuit.next_idx[1][cnot];
    for (int i = 0; i < data_count; ++i)
      link_gates[link_count++] = data_gates[i];
    break;
  }
  case Pattern::HH_CANCEL:
  case Pattern::XX_CANCEL:
  case Pattern::CNOT_CANCEL:
  case Pattern::RZ_MERGE:
    data_gates[data_count++] = idx;
    data_gates[data_count++] = next_index[idx];
    link_gates[link_count++] = idx;
    link_gates[link_count++] = next_index[idx];
    break;
  default:
    return false;
  }

  for (int i = 0; i < data_count; ++i) {
    if (data_gates[i] < 0 || link_owner[data_gates[i]] != idx)
      return false;
  }
  for (int i = 0; i < link_count; ++i) {
    if (!owns_link_resource(idx, link_gates[i], circuit, link_owner,
                            gate_capacity))
      return false;
  }
  return true;
}

__global__ void resolve_inline_matches(int N, const CircuitView &circuit,
                                      const int *next_index,
                                      int *is_selected,
                                      const int *link_owner,
                                      int gate_capacity,
                                      int stage, bool count_conflicts,
                                      int *match_counts) {
  const int idx = blockDim.x * blockIdx.x + threadIdx.x;
  if (idx >= N || is_selected[idx] == Pattern::NONE)
    return;
  const Pattern pattern = static_cast<Pattern>(is_selected[idx]);
  // Fused matches still report conflicts by their original routine class.
  const int routine = stage == fused_local_stage
      ? (pattern == HP_TOGGLE || pattern == HPC_TOGGLE || pattern == HCNOT_CANCEL
             ? 1 : pattern == CNOT_CANCEL ? 3 : 2)
      : stage;
  const int count_offset = 2 * (routine - 1);
  if (count_conflicts)
    atomicAdd(&match_counts[count_offset], 1);
  if (!candidate_owns_links(idx, pattern, circuit, next_index, link_owner,
                            gate_capacity)) {
    is_selected[idx] = Pattern::NONE;
    if (count_conflicts)
      atomicAdd(&match_counts[count_offset + 1], 1);
  }
}

/** Remove one gate from its wire chains while preserving the live neighbors. */
static __device__ inline void unlink_gate(int gate, CircuitView &circuit) {
  const int qubits[2] = {circuit.qubit_0[gate], circuit.qubit_1[gate]};
  const int operands = qubits[1] >= 0 ? 2 : 1;
  for (int operand = 0; operand < operands; ++operand) {
    const int qubit = qubits[operand];
    const int prev = circuit.prev_idx[operand][gate];
    const int next = circuit.next_idx[operand][gate];
    if (prev >= 0) {
      const int prev_operand = circuit.qubit_0[prev] == qubit ? 0 : 1;
      circuit.next_idx[prev_operand][prev] = next;
    } else {
      circuit.qstart_indices[qubit] = next;
    }
    if (next >= 0) {
      const int next_operand = circuit.qubit_0[next] == qubit ? 0 : 1;
      circuit.prev_idx[next_operand][next] = prev;
    } else {
      circuit.qtail_indices[qubit] = prev;
    }
    circuit.prev_idx[operand][gate] = -1;
    circuit.next_idx[operand][gate] = -1;
  }
}

/**
 * @brief For the chosen disjoint optimizations, update the circuit
 * next_index stores the partner recorded by match_pair for every pair rule.
 */
__global__ void apply(int N, CircuitView &circuit, int *device_is_selected,
                      int *next_index, int *device_changed,
                      bool inline_unlink) {
  // index of the first (h) block
  int idx = blockDim.x * blockIdx.x + threadIdx.x;

  if (idx < N) {
    if (device_is_selected[idx] != Pattern::NONE)
      atomicExch(device_changed, 1);
    // check if the device is selected
    switch (device_is_selected[idx]) {
    case Pattern::NONE: {
      break;
    }
    case Pattern::HP_TOGGLE: {
      // switch the H to P and vice versa
      int h1 = idx;
      int p = circuit.next_idx[0][h1];
      int h2 = circuit.next_idx[0][p];

      float p_angle = circuit.angle_pi[0][p];

      // change h1 and h2 to p_conj types
      circuit.gate_type[h1] = GATE::RZ;
      circuit.angle_pi[0][h1] = -1 * p_angle;
      circuit.angle_pi[1][h1] = 0;

      circuit.gate_type[h2] = GATE::RZ;
      circuit.angle_pi[0][h2] = -1 * p_angle;
      circuit.angle_pi[1][h2] = 0;

      // change p to h
      circuit.gate_type[p] = GATE::HADAMARD;

      break;
    }
    case Pattern::HPC_TOGGLE: {
      int h1 = idx;
      int p = circuit.next_idx[0][h1];
      int cnot = circuit.next_idx[0][p];
      int pconj = circuit.next_idx[1][cnot];
      int h2 = circuit.next_idx[0][pconj];

      // Tombstone and unlink the H gates when this mode owns their wires.
      if (inline_unlink) {
        unlink_gate(h1, circuit);
        unlink_gate(h2, circuit);
      }
      circuit.gate_type[h1] = GATE::TOMBSTONE;
      circuit.gate_type[h2] = GATE::TOMBSTONE;

      // flip both p and pconj
      float p_angle = circuit.angle_pi[0][p];
      circuit.angle_pi[0][p] = -1 * p_angle;
      circuit.angle_pi[0][pconj] = p_angle;
      break;
    }
    case Pattern::HCNOT_CANCEL: {
      int h1a = idx;
      int cnot = circuit.next_idx[0][h1a];
      int h1b = circuit.prev_idx[1][cnot];
      int h2a = circuit.next_idx[0][cnot];
      int h2b = circuit.next_idx[1][cnot];

      // Remove the H gates from their wire chains before flipping CNOT slots.
      if (inline_unlink) {
        unlink_gate(h1a, circuit);
        unlink_gate(h1b, circuit);
        unlink_gate(h2a, circuit);
        unlink_gate(h2b, circuit);
      }
      circuit.gate_type[h1a] = GATE::TOMBSTONE;
      circuit.gate_type[h1b] = GATE::TOMBSTONE;
      circuit.gate_type[h2a] = GATE::TOMBSTONE;
      circuit.gate_type[h2b] = GATE::TOMBSTONE;

      // flip the control and target of cnot gate
      int control = circuit.qubit_0[cnot];
      circuit.qubit_0[cnot] = circuit.qubit_1[cnot];
      circuit.qubit_1[cnot] = control;
      // Link slots must continue to refer to the corresponding operand wire.
      int next = circuit.next_idx[0][cnot];
      circuit.next_idx[0][cnot] = circuit.next_idx[1][cnot];
      circuit.next_idx[1][cnot] = next;
      int prev = circuit.prev_idx[0][cnot];
      circuit.prev_idx[0][cnot] = circuit.prev_idx[1][cnot];
      circuit.prev_idx[1][cnot] = prev;
      break;
    }
    case Pattern::HH_CANCEL: {
      int h1 = idx;
      int h2 = next_index[idx];

      // write tombstones to the H gates
      if (inline_unlink) {
        unlink_gate(h1, circuit);
        unlink_gate(h2, circuit);
      }
      circuit.gate_type[h1] = GATE::TOMBSTONE;
      circuit.gate_type[h2] = GATE::TOMBSTONE;
      break;
    }
    case Pattern::XX_CANCEL: {
      int x1 = idx;
      int x2 = next_index[idx];

      // write tombstones to the X gates
      if (inline_unlink) {
        unlink_gate(x1, circuit);
        unlink_gate(x2, circuit);
      }
      circuit.gate_type[x1] = GATE::TOMBSTONE;
      circuit.gate_type[x2] = GATE::TOMBSTONE;
      break;
    }
    case Pattern::CNOT_CANCEL: {
      int cx1 = idx;
      int cx2 = next_index[idx];

      if (inline_unlink) {
        unlink_gate(cx1, circuit);
        unlink_gate(cx2, circuit);
      }
      circuit.gate_type[cx1] = GATE::TOMBSTONE;
      circuit.gate_type[cx2] = GATE::TOMBSTONE;
      break;
    }
    case Pattern::RZ_MERGE: {
      int rz1 = idx;
      int rz2 = next_index[idx];

      // write the combined angle into the first index
      circuit.angle_pi[0][rz1] += circuit.angle_pi[0][rz2];
      circuit.angle_pi[1][rz1] += circuit.angle_pi[1][rz2];

      if (inline_unlink)
        unlink_gate(rz2, circuit);
      circuit.gate_type[rz2] = GATE::TOMBSTONE;
      if (circuit.angle_pi[0][rz1] == 0 && circuit.angle_pi[1][rz1] == 0) {
        if (inline_unlink)
          unlink_gate(rz1, circuit);
        circuit.gate_type[rz1] = GATE::TOMBSTONE;
      }
      break;
    }
    default: {
    }
    }
  }
}

/**
 * @brief Unlink tombstones and rebuild wire starts and live-gate links.
 * Gate data stays in place; physical storage packing is a separate operation.
 * @pre One thread per qubit, after apply has completed. Tombstones retain
 * their qubit fields and links so deleted two-qubit gates remain traversable.
 */
__global__ void relink(int N, int num_qubits, CircuitView &circuit) {
  int qubit = blockDim.x * blockIdx.x + threadIdx.x;

  if (qubit < num_qubits) {
    int next = circuit.qstart_indices[qubit];
    int prev = -1;
    int prev_operand = 0;
    circuit.qstart_indices[qubit] = -1;
    circuit.qtail_indices[qubit] = -1;

    while (next != -1) {
      // Use operands rather than gate type: a tombstone may have been a CNOT.
      int operand = circuit.qubit_0[next] == qubit ? 0 : 1;
      int successor = circuit.next_idx[operand][next];
      if (circuit.gate_type[next] != GATE::TOMBSTONE) {
        circuit.prev_idx[operand][next] = prev;
        if (prev != -1) {
          circuit.next_idx[prev_operand][prev] = next;
        } else {
          circuit.qstart_indices[qubit] = next;
        }
        prev = next;
        prev_operand = operand;
      }
      next = successor;
    }
    if (prev != -1) {
      circuit.next_idx[prev_operand][prev] = -1;
      circuit.qtail_indices[qubit] = prev;
    }
  }
}

static float relink_on_gpu(int num_gates, int num_qubits,
                           CircuitView *device_gates, int threads) {
  if (num_qubits == 0)
    return 0.0f;
  const int blocks = (num_qubits + threads - 1) / threads;
  cudaEvent_t start, stop;
  check(cudaEventCreate(&start));
  check(cudaEventCreate(&stop));
  check(cudaEventRecord(start));
  relink<<<blocks, threads>>>(num_gates, num_qubits, *device_gates);
  check(cudaGetLastError());
  check(cudaEventRecord(stop));
  check(cudaEventSynchronize(stop));
  float elapsed_ms = 0.0f;
  check(cudaEventElapsedTime(&elapsed_ms, start, stop));
  check(cudaEventDestroy(start));
  check(cudaEventDestroy(stop));
  return elapsed_ms;
}

/** Find the nearest live gate through the immutable links left on tombstones. */
static __device__ inline int find_live_link(int gate, int qubit, bool backward,
                                            const CircuitView &circuit) {
  while (gate >= 0 && circuit.gate_type[gate] == GATE::TOMBSTONE) {
    const int operand = circuit.qubit_0[gate] == qubit ? 0 : 1;
    gate = backward ? circuit.prev_idx[operand][gate]
                    : circuit.next_idx[operand][gate];
  }
  return gate;
}

/**
 * Repair only live gates whose immediate wire neighbors were tombstoned.
 * Each worker writes only its gate's own prev/next slots. Tombstone links are
 * read-only during this kernel and remain available as traversal breadcrumbs.
 */
__global__ void relink_per_gate(int num_gates, CircuitView &circuit) {
  const int gate = blockDim.x * blockIdx.x + threadIdx.x;
  if (gate >= num_gates || circuit.gate_type[gate] == GATE::TOMBSTONE)
    return;

  const int operands = circuit.qubit_1[gate] >= 0 ? 2 : 1;
  for (int operand = 0; operand < operands; ++operand) {
    const int qubit = operand == 0 ? circuit.qubit_0[gate]
                                   : circuit.qubit_1[gate];
    int prev = circuit.prev_idx[operand][gate];
    int next = circuit.next_idx[operand][gate];
    const bool prev_tombstone =
        prev >= 0 && circuit.gate_type[prev] == GATE::TOMBSTONE;
    const bool next_tombstone =
        next >= 0 && circuit.gate_type[next] == GATE::TOMBSTONE;

    if (prev_tombstone) {
      prev = find_live_link(prev, qubit, true, circuit);
      circuit.prev_idx[operand][gate] = prev;
    }
    if (next_tombstone) {
      next = find_live_link(next, qubit, false, circuit);
      circuit.next_idx[operand][gate] = next;
    }

    // Rebuild boundary metadata, including wires that are now empty (handled
    // by the preceding memset and therefore have no live worker to update).
    if (prev < 0)
      circuit.qstart_indices[qubit] = gate;
    if (next < 0)
      circuit.qtail_indices[qubit] = gate;
  }
}

static float relink_per_gate_on_gpu(int num_gates, int num_qubits,
                                    int gate_capacity,
                                    unsigned char *device_storage,
                                    CircuitView *device_gates, int threads) {
  if (num_qubits == 0)
    return 0.0f;
  const CircuitView storage_view =
      circuit_view(device_storage, gate_capacity, num_qubits);
  cudaEvent_t start, stop;
  check(cudaEventCreate(&start));
  check(cudaEventCreate(&stop));
  check(cudaEventRecord(start));
  check(cudaMemsetAsync(storage_view.qstart_indices, 0xff,
                        num_qubits * sizeof(int)));
  check(cudaMemsetAsync(storage_view.qtail_indices, 0xff,
                        num_qubits * sizeof(int)));
  if (num_gates > 0) {
    const int blocks = (num_gates + threads - 1) / threads;
    relink_per_gate<<<blocks, threads>>>(num_gates, *device_gates);
    check(cudaGetLastError());
  }
  check(cudaEventRecord(stop));
  check(cudaEventSynchronize(stop));
  float elapsed_ms = 0.0f;
  check(cudaEventElapsedTime(&elapsed_ms, start, stop));
  check(cudaEventDestroy(start));
  check(cudaEventDestroy(stop));
  return elapsed_ms;
}

// Pauli propagation and final compaction run on the host. Gate rewrites and
// per-wire relinking remain on the GPU.
static bool host_carry_has_x(CARRY carry) { return carry == X || carry == XZ; }
static bool host_carry_has_z(CARRY carry) { return carry == Z || carry == XZ; }
static CARRY host_make_carry(bool has_x, bool has_z) {
  if (has_x && has_z)
    return XZ;
  if (has_x)
    return X;
  if (has_z)
    return Z;
  return NO;
}

static void host_append_wire_gate(int qubit, GATE gate, int &next_gate,
                                  int capacity, CircuitView &circuit) {
  if (next_gate >= capacity)
    return;
  const int idx = next_gate++;
  circuit.gate_type[idx] = gate;
  circuit.angle_pi[0][idx] = gate == GATE::RZ ? 1.0f : 0.0f;
  circuit.angle_pi[1][idx] = 0.0f;
  circuit.qubit_0[idx] = qubit;
  circuit.qubit_1[idx] = -1;
  const int tail = circuit.qtail_indices[qubit];
  circuit.prev_idx[0][idx] = tail;
  circuit.next_idx[0][idx] = -1;
  circuit.prev_idx[1][idx] = -1;
  circuit.next_idx[1][idx] = -1;
  if (tail == -1)
    circuit.qstart_indices[qubit] = idx;
  else {
    const int operand = circuit.qubit_0[tail] == qubit ? 0 : 1;
    circuit.next_idx[operand][tail] = idx;
  }
  circuit.qtail_indices[qubit] = idx;
}

static bool host_not_propagation(int N, int capacity, int num_qubits,
                                 CircuitView &circuit, int *num_gates_out) {
  bool changed = false;
  for (int idx = 0; idx < N; ++idx) {
    const GATE gate = circuit.gate_type[idx];
    if (gate == GATE::TOMBSTONE)
      continue;
    const int q0 = circuit.qubit_0[idx];
    const int q1 = circuit.qubit_1[idx];
    if (gate == GATE::NOT) {
      if (circuit.qtail_indices[q0] == idx && circuit.xz_carry[q0] == NO)
        continue;
      CARRY carry = circuit.xz_carry[q0];
      circuit.xz_carry[q0] =
          host_make_carry(!host_carry_has_x(carry), host_carry_has_z(carry));
      circuit.gate_type[idx] = GATE::TOMBSTONE;
      changed = true;
    } else if (gate == GATE::HADAMARD) {
      if (circuit.xz_carry[q0] == X)
        circuit.xz_carry[q0] = Z;
      else if (circuit.xz_carry[q0] == Z)
        circuit.xz_carry[q0] = X;
    } else if (gate == GATE::RZ) {
      CARRY carry = circuit.xz_carry[q0];
      float angle_pi = circuit.angle_pi[0][idx];
      float remainder = circuit.angle_pi[1][idx];
      const bool has_x = host_carry_has_x(carry);
      const bool has_z = host_carry_has_z(carry);
      if (has_x) {
        angle_pi = -angle_pi;
        remainder = -remainder;
      }
      if (has_z) {
        angle_pi += 1.0f;
        circuit.xz_carry[q0] = host_make_carry(has_x, false);
      }
      if (angle_pi == 0.0f && remainder == 0.0f)
        circuit.gate_type[idx] = GATE::TOMBSTONE;
      else {
        circuit.angle_pi[0][idx] = angle_pi;
        circuit.angle_pi[1][idx] = remainder;
      }
    } else if (gate == GATE::CNOT) {
      const CARRY control = circuit.xz_carry[q0];
      const CARRY target = circuit.xz_carry[q1];
      const bool cx = host_carry_has_x(control), cz = host_carry_has_z(control);
      const bool tx = host_carry_has_x(target), tz = host_carry_has_z(target);
      circuit.xz_carry[q0] = host_make_carry(cx, cz ^ tz);
      circuit.xz_carry[q1] = host_make_carry(tx ^ cx, tz);
    }
  }
  int next_gate = N;
  for (int q = 0; q < num_qubits; ++q) {
    const CARRY carry = circuit.xz_carry[q];
    if (host_carry_has_x(carry))
      host_append_wire_gate(q, GATE::NOT, next_gate, capacity, circuit);
    if (host_carry_has_z(carry))
      host_append_wire_gate(q, GATE::RZ, next_gate, capacity, circuit);
    changed = changed || carry != NO;
    circuit.xz_carry[q] = NO;
  }
  *num_gates_out = next_gate;
  return changed;
}

static int host_compact(int N, int num_qubits, CircuitView &circuit) {
  std::vector<int> old_to_new(N, -1);
  int live = 0;
  for (int i = 0; i < N; ++i)
    if (circuit.gate_type[i] != GATE::TOMBSTONE)
      old_to_new[i] = live++;
  if (live == N)
    return live;
  auto remap = [&](int idx) {
    return idx < 0 || idx >= N ? -1 : old_to_new[idx];
  };
  for (int q = 0; q < num_qubits; ++q) {
    circuit.qstart_indices[q] = remap(circuit.qstart_indices[q]);
    circuit.qtail_indices[q] = remap(circuit.qtail_indices[q]);
  }
  for (int idx = 0; idx < N; ++idx) {
    if (circuit.gate_type[idx] == GATE::TOMBSTONE)
      continue;
    for (int op = 0; op < 2; ++op) {
      circuit.prev_idx[op][idx] = remap(circuit.prev_idx[op][idx]);
      circuit.next_idx[op][idx] = remap(circuit.next_idx[op][idx]);
    }
  }
  int dst = 0;
  for (int src = 0; src < N; ++src) {
    if (circuit.gate_type[src] == GATE::TOMBSTONE)
      continue;
    if (dst != src) {
      circuit.gate_type[dst] = circuit.gate_type[src];
      circuit.angle_pi[0][dst] = circuit.angle_pi[0][src];
      circuit.angle_pi[1][dst] = circuit.angle_pi[1][src];
      circuit.qubit_0[dst] = circuit.qubit_0[src];
      circuit.qubit_1[dst] = circuit.qubit_1[src];
      for (int op = 0; op < 2; ++op) {
        circuit.prev_idx[op][dst] = circuit.prev_idx[op][src];
        circuit.next_idx[op][dst] = circuit.next_idx[op][src];
      }
    }
    ++dst;
  }
  for (int idx = live; idx < N; ++idx)
    circuit.gate_type[idx] = GATE::TOMBSTONE;
  return live;
}

/** @brief Merge Rz gates grouped by their affine parity label. */
__global__ void rz_merge(int num_groups, CircuitView *device_gates,
                         const int *gate_indices, const int *group_offsets) {
  const int group = blockDim.x * blockIdx.x + threadIdx.x;
  if (group >= num_groups)
    return;

  const int begin = group_offsets[group];
  const int end = group_offsets[group + 1];
  if (end - begin < 2)
    return;

  const int first_gate = gate_indices[begin];
  float angle_pi = device_gates->angle_pi[0][first_gate];
  float angle_remainder = device_gates->angle_pi[1][first_gate];
  for (int pos = begin + 1; pos < end; ++pos) {
    const int gate = gate_indices[pos];
    angle_pi += device_gates->angle_pi[0][gate];
    angle_remainder += device_gates->angle_pi[1][gate];
    device_gates->gate_type[gate] = GATE::TOMBSTONE;
  }
  device_gates->angle_pi[0][first_gate] = angle_pi;
  device_gates->angle_pi[1][first_gate] = angle_remainder;
}

// Routine 4 compares affine parity labels. Fixed fingerprints make the CPU
// baseline and GPU ablations deterministic and directly comparable.
struct RzLabel128 {
  unsigned long long lo;
  unsigned long long hi;
};

__host__ __device__ static inline unsigned long long mix_label_bits(
    unsigned long long value) {
  value += 0x9e3779b97f4a7c15ULL;
  value = (value ^ (value >> 30)) * 0xbf58476d1ce4e5b9ULL;
  value = (value ^ (value >> 27)) * 0x94d049bb133111ebULL;
  return value ^ (value >> 31);
}

__host__ __device__ static inline RzLabel128 initial_wire_label(int qubit) {
  const auto id = static_cast<unsigned long long>(qubit);
  return {mix_label_bits(id ^ 0x243f6a8885a308d3ULL),
          mix_label_bits(id ^ 0x13198a2e03707344ULL)};
}

__host__ __device__ static inline RzLabel128 hadamard_reset_label(int gate) {
  const auto id = static_cast<unsigned long long>(gate);
  return {mix_label_bits(id ^ 0xa4093822299f31d0ULL),
          mix_label_bits(id ^ 0x082efa98ec4e6c89ULL)};
}

__host__ __device__ static inline RzLabel128 operator^(RzLabel128 a,
                                                        RzLabel128 b) {
  return {a.lo ^ b.lo, a.hi ^ b.hi};
}

__host__ __device__ static inline RzLabel128 &operator^=(RzLabel128 &a,
                                                          RzLabel128 b) {
  a.lo ^= b.lo;
  a.hi ^= b.hi;
  return a;
}

__host__ __device__ static inline bool operator==(RzLabel128 a,
                                                   RzLabel128 b) {
  return a.lo == b.lo && a.hi == b.hi;
}

struct RzLabelLess {
  __host__ __device__ bool operator()(const RzLabel128 &a,
                                      const RzLabel128 &b) const {
    return a.hi < b.hi || (a.hi == b.hi && a.lo < b.lo);
  }
};

struct IsRzIndex {
  const GATE *gate_type;
  __host__ __device__ bool operator()(int gate) const {
    return gate_type[gate] == GATE::RZ;
  }
};

struct IsLabelGroupStart {
  const RzLabel128 *labels;
  __host__ __device__ bool operator()(int index) const {
    return index == 0 || !(labels[index] == labels[index - 1]);
  }
};

struct HasEqualNextLabel {
  const RzLabel128 *labels;
  int count;
  __host__ __device__ bool operator()(int index) const {
    return index + 1 < count && labels[index] == labels[index + 1];
  }
};

// Each worker owns one RZ gate and walks only its causal predecessors by
// merging per-wire predecessor cursors. The active mask represents qubit
// variables still contributing to its parity; crossing a target CNOT toggles
// the control variable. H gates cut a dependency and add their fingerprint.
__global__ void label_rz_one_worker_per_gate(
    CircuitView circuit, int num_rz, const int *rz_gate_indices,
    RzLabel128 *rz_labels, int num_qubits, int *worker_cursors) {
  const int worker = blockDim.x * blockIdx.x + threadIdx.x;
  if (worker >= num_rz)
    return;
  if (num_qubits > 64)
    return;

  const int rz_gate = rz_gate_indices[worker];
  const int rz_qubit = circuit.qubit_0[rz_gate];
  unsigned long long active = 1ULL << rz_qubit;
  int *cursor = worker_cursors + static_cast<std::size_t>(worker) * num_qubits;
  for (int qubit = 0; qubit < num_qubits; ++qubit)
    cursor[qubit] = -1;
  cursor[rz_qubit] = circuit.prev_idx[0][rz_gate];
  RzLabel128 label{0, 0};

  while (active) {
    int gate = -1;
    int wire = -1;
    for (int qubit = 0; qubit < num_qubits; ++qubit) {
      if ((active & (1ULL << qubit)) && cursor[qubit] > gate) {
        gate = cursor[qubit];
        wire = qubit;
      }
    }
    if (gate < 0) {
      for (int qubit = 0; qubit < num_qubits; ++qubit)
        if (active & (1ULL << qubit))
          label = label ^ initial_wire_label(qubit);
      break;
    }

    const GATE type = circuit.gate_type[gate];
    if (type == GATE::HADAMARD) {
      label = label ^ hadamard_reset_label(gate);
      active &= ~(1ULL << wire);
      cursor[wire] = -1;
    } else if (type == GATE::CNOT) {
      const int control = circuit.qubit_0[gate];
      const int target = circuit.qubit_1[gate];
      if (wire == target) {
        active ^= 1ULL << control;
        cursor[target] = circuit.prev_idx[1][gate];
        cursor[control] = (active & (1ULL << control))
                              ? circuit.prev_idx[0][gate]
                              : -1;
      } else {
        cursor[control] = circuit.prev_idx[0][gate];
      }
    } else {
      const int operand = circuit.qubit_0[gate] == wire ? 0 : 1;
      cursor[wire] = circuit.prev_idx[operand][gate];
    }
  }
  rz_labels[worker] = label;
}

// Recompute one RZ's parity label by walking its causal predecessors.
// Each qubit worker reuses its private cursor array for every RZ on its wire.
__device__ RzLabel128 recompute_rz_label(CircuitView circuit, int rz_gate,
                                         int num_qubits, int *cursor) {
  const int rz_qubit = circuit.qubit_0[rz_gate];
  unsigned long long active = 1ULL << rz_qubit;
  for (int qubit = 0; qubit < num_qubits; ++qubit)
    cursor[qubit] = -1;
  cursor[rz_qubit] = circuit.prev_idx[0][rz_gate];
  RzLabel128 label{0, 0};

  while (active) {
    int gate = -1;
    int wire = -1;
    for (int qubit = 0; qubit < num_qubits; ++qubit) {
      if ((active & (1ULL << qubit)) && cursor[qubit] > gate) {
        gate = cursor[qubit];
        wire = qubit;
      }
    }
    if (gate < 0) {
      for (int qubit = 0; qubit < num_qubits; ++qubit)
        if (active & (1ULL << qubit))
          label = label ^ initial_wire_label(qubit);
      break;
    }

    const GATE type = circuit.gate_type[gate];
    if (type == GATE::HADAMARD) {
      label = label ^ hadamard_reset_label(gate);
      active &= ~(1ULL << wire);
      cursor[wire] = -1;
    } else if (type == GATE::CNOT) {
      const int control = circuit.qubit_0[gate];
      const int target = circuit.qubit_1[gate];
      if (wire == target) {
        active ^= 1ULL << control;
        cursor[target] = circuit.prev_idx[1][gate];
        cursor[control] = (active & (1ULL << control))
                              ? circuit.prev_idx[0][gate]
                              : -1;
      } else {
        cursor[control] = circuit.prev_idx[0][gate];
      }
    } else {
      const int operand = circuit.qubit_0[gate] == wire ? 0 : 1;
      cursor[wire] = circuit.prev_idx[operand][gate];
    }
  }
  return label;
}

// One independent worker owns each qubit wire, walks its RZ gates in order,
// and recomputes each gate's full causal parity history. CNOT dependencies
// are followed locally through predecessor cursors, so there are no barriers
// or cross-worker data dependencies.
__global__ void label_rz_one_worker_per_qubit(
    CircuitView circuit, int num_qubits, int *worker_cursors,
    RzLabel128 *labels_by_gate) {
  const int qubit = blockDim.x * blockIdx.x + threadIdx.x;
  if (qubit >= num_qubits || num_qubits > 64)
    return;

  int *cursor = worker_cursors + static_cast<std::size_t>(qubit) * num_qubits;
  int gate = circuit.qstart_indices[qubit];
  while (gate >= 0) {
    const GATE type = circuit.gate_type[gate];
    if (type == GATE::RZ)
      labels_by_gate[gate] =
          recompute_rz_label(circuit, gate, num_qubits, cursor);
    const int operand = circuit.qubit_0[gate] == qubit ? 0 : 1;
    gate = circuit.next_idx[operand][gate];
  }
}

__global__ void gather_rz_labels(int num_rz, const int *rz_gate_indices,
                                 const RzLabel128 *labels_by_gate,
                                 RzLabel128 *rz_labels) {
  const int i = blockDim.x * blockIdx.x + threadIdx.x;
  if (i < num_rz)
    rz_labels[i] = labels_by_gate[rz_gate_indices[i]];
}

std::pair<std::vector<int>, std::vector<int>>
CudaOptimizer::label_rz(const Circuit &circuit) {
  // Deterministic 128-bit fingerprints track affine parity through CNOTs.
  std::unordered_map<boost::multiprecision::uint128_t, std::vector<int>> groups;
  std::vector<RzLabel128> wire_labels(circuit.num_qubits);
  for (int qubit = 0; qubit < circuit.num_qubits; ++qubit)
    wire_labels[qubit] = initial_wire_label(qubit);

  for (int gate = 0; gate < circuit.num_gates; ++gate) {
    const GATE type = circuit.gates.gate_type[gate];
    if (type == GATE::CNOT) {
      const int control = circuit.gates.qubit_0[gate];
      const int target = circuit.gates.qubit_1[gate];
      wire_labels[target] ^= wire_labels[control];
    } else if (type == GATE::HADAMARD) {
      wire_labels[circuit.gates.qubit_0[gate]] = hadamard_reset_label(gate);
    } else if (type == GATE::RZ) {
      const int qubit = circuit.gates.qubit_0[gate];
      const RzLabel128 label = wire_labels[qubit];
      boost::multiprecision::uint128_t key = label.hi;
      key <<= 64;
      key |= label.lo;
      groups[key].push_back(gate);
    }
    // Tombstones and NOTs do not change the parity labels at this stage.
  }

  std::vector<int> gate_indices;
  std::vector<int> group_offsets{0};
  std::size_t merged_gate_count = 0;
  std::size_t merge_group_count = 0;
  for (const auto &entry : groups) {
    if (entry.second.size() > 1) {
      merged_gate_count += entry.second.size();
      ++merge_group_count;
    }
  }
  gate_indices.reserve(merged_gate_count);
  group_offsets.reserve(merge_group_count + 1);
  for (const auto &entry : groups) {
    if (entry.second.size() <= 1)
      continue;
    gate_indices.insert(gate_indices.end(), entry.second.begin(),
                        entry.second.end());
    group_offsets.push_back(static_cast<int>(gate_indices.size()));
  }
  return {std::move(gate_indices), std::move(group_offsets)};
}

void CudaOptimizer::run_sequence_stage(int round, int stage, Circuit &host,
                                       LightPassReport &report) {
  LightPassStageStats stats;
  stats.round = round;
  stats.stage = stage;
  stats.gates_before = num_gates_;

  // Routine 4 groups rotations by the parity function they act on, then
  // merges each repeated group. X propagation runs before each sequence, so
  // NOT gates are terminal and do not affect these linear parity labels.
  if (stage == 4) {
    const auto started = std::chrono::steady_clock::now();
    const auto record_subphase = [&](const char *name, const char *kind,
                                     int work_items,
                                     std::chrono::steady_clock::time_point begin) {
      const float elapsed_ms = std::chrono::duration<float, std::milli>(
                                   std::chrono::steady_clock::now() - begin)
                                   .count();
      stats.subphases.push_back(
          {name, kind, std::max(work_items, 1), elapsed_ms});
    };
    int num_groups = 0;
    int merge_work_items = 0;
    thrust::device_vector<int> device_gate_indices;
    thrust::device_vector<int> device_group_offsets;
    if (rz_label_mode_ == RzLabelMode::HostSequential) {
      auto phase_started = std::chrono::steady_clock::now();
      copy_to_host(host);
      record_subphase("RZ circuit D2H", "host / serial", 1, phase_started);

      phase_started = std::chrono::steady_clock::now();
      auto [gate_indices, group_offsets] = label_rz(host);
      record_subphase("RZ CPU parity labeling", "host / serial", 1,
                      phase_started);
      num_groups = static_cast<int>(group_offsets.size()) - 1;
      if (num_groups > 0) {
        phase_started = std::chrono::steady_clock::now();
        device_gate_indices.assign(gate_indices.begin(), gate_indices.end());
        device_group_offsets.assign(group_offsets.begin(),
                                    group_offsets.end());
        record_subphase("RZ group H2D", "host / serial",
                        static_cast<int>(gate_indices.size()), phase_started);
        merge_work_items = static_cast<int>(gate_indices.size());
      }
    } else {
      if (num_qubits_ > 64)
        throw std::runtime_error(
            "GPU causal-recomputation parity modes support at most 64 qubits");

      const int num_gates = num_gates_;
      const CircuitView device_view =
          circuit_view(device_storage_, gate_capacity_, num_qubits_);
      auto phase_started = std::chrono::steady_clock::now();
      thrust::device_vector<int> rz_gate_indices(num_gates);
      const auto count_begin = thrust::counting_iterator<int>(0);
      auto rz_end = thrust::copy_if(
          thrust::device, count_begin, count_begin + num_gates,
          rz_gate_indices.begin(), IsRzIndex{device_view.gate_type});
      const int num_rz = static_cast<int>(rz_end - rz_gate_indices.begin());
      rz_gate_indices.resize(num_rz);
      record_subphase("RZ candidate selection", "gate-parallel", num_gates,
                      phase_started);

      phase_started = std::chrono::steady_clock::now();
      thrust::device_vector<RzLabel128> rz_labels(num_rz);
      record_subphase("RZ label buffer allocation", "host / serial", 1,
                      phase_started);
      if (num_rz > 0) {
        if (rz_label_mode_ == RzLabelMode::GpuPerRz) {
          const int blocks = (num_rz + _num_threads - 1) / _num_threads;
          phase_started = std::chrono::steady_clock::now();
          thrust::device_vector<int> worker_cursors(
              static_cast<std::size_t>(num_rz) * num_qubits_);
          label_rz_one_worker_per_gate<<<blocks, _num_threads>>>(
              device_view, num_rz,
              thrust::raw_pointer_cast(rz_gate_indices.data()),
              thrust::raw_pointer_cast(rz_labels.data()), num_qubits_,
              thrust::raw_pointer_cast(worker_cursors.data()));
          check(cudaGetLastError());
          check(cudaDeviceSynchronize());
          record_subphase("RZ GPU causal walks", "gate-parallel", num_rz,
                          phase_started);
        } else {
          phase_started = std::chrono::steady_clock::now();
          thrust::device_vector<RzLabel128> labels_by_gate(num_gates);
          thrust::device_vector<int> worker_cursors(
              static_cast<std::size_t>(num_qubits_) * num_qubits_);
          const int qubit_blocks =
              (num_qubits_ + _num_threads - 1) / _num_threads;
          label_rz_one_worker_per_qubit<<<qubit_blocks, _num_threads>>>(
              device_view, num_qubits_,
              thrust::raw_pointer_cast(worker_cursors.data()),
              thrust::raw_pointer_cast(labels_by_gate.data()));
          check(cudaGetLastError());
          check(cudaDeviceSynchronize());
          record_subphase("RZ GPU per-qubit causal recomputation",
                          "qubit-parallel", num_qubits_, phase_started);

          const int blocks = (num_rz + _num_threads - 1) / _num_threads;
          phase_started = std::chrono::steady_clock::now();
          gather_rz_labels<<<blocks, _num_threads>>>(
              num_rz, thrust::raw_pointer_cast(rz_gate_indices.data()),
              thrust::raw_pointer_cast(labels_by_gate.data()),
              thrust::raw_pointer_cast(rz_labels.data()));
          check(cudaGetLastError());
          check(cudaDeviceSynchronize());
          record_subphase("RZ gather labels", "gate-parallel", num_rz,
                          phase_started);
        }

        // copy_if preserves gate order, so stable sorting preserves the CPU
        // summation order within each parity group.
        phase_started = std::chrono::steady_clock::now();
        thrust::stable_sort_by_key(thrust::device, rz_labels.begin(),
                                   rz_labels.end(), rz_gate_indices.begin(),
                                   RzLabelLess{});
        thrust::device_vector<int> group_starts(num_rz);
        auto group_end = thrust::copy_if(
            thrust::device, count_begin, count_begin + num_rz,
            group_starts.begin(),
            IsLabelGroupStart{
                thrust::raw_pointer_cast(rz_labels.data())});
        num_groups = static_cast<int>(group_end - group_starts.begin());
        group_starts.resize(num_groups + 1);
        group_starts[num_groups] = num_rz;
        device_group_offsets.swap(group_starts);
        device_gate_indices.swap(rz_gate_indices);
        const int repeated = static_cast<int>(thrust::count_if(
            thrust::device, count_begin, count_begin + num_rz,
            HasEqualNextLabel{
                thrust::raw_pointer_cast(rz_labels.data()), num_rz}));
        stats.changed = repeated > 0;
        merge_work_items = repeated;
        record_subphase("RZ stable sort + group boundaries", "gate-parallel",
                        num_rz, phase_started);
      }
    }

    if (num_groups > 0 &&
        (rz_label_mode_ == RzLabelMode::HostSequential || stats.changed)) {
      const auto merge_started = std::chrono::steady_clock::now();
      const int blocks = (num_groups + _num_threads - 1) / _num_threads;
      rz_merge<<<blocks, _num_threads>>>(
          num_groups, device_gates_,
          thrust::raw_pointer_cast(device_gate_indices.data()),
          thrust::raw_pointer_cast(device_group_offsets.data()));
      check(cudaGetLastError());
      check(cudaDeviceSynchronize());
      record_subphase("RZ GPU merge", "gate-parallel",
                      merge_work_items > 0 ? merge_work_items : num_groups,
                      merge_started);

      stats.relink_after_ms =
          link_mode_ == LinkMode::PerGateStages1234
              ? relink_per_gate_on_gpu(num_gates_, num_qubits_, gate_capacity_,
                                       device_storage_, device_gates_, _num_threads)
              : relink_on_gpu(num_gates_, num_qubits_, device_gates_,
                              _num_threads);
      stats.changed = true;
    }

    stats.gates_after = num_gates_;
    stats.elapsed_ms = std::chrono::duration<float, std::milli>(
                           std::chrono::steady_clock::now() - started)
                           .count();
    report.stages.push_back(stats);
    return;
  }

  const bool inline_unlink = link_mode_ == LinkMode::InlineStages123;
  check(cudaMemset(device_changed_, 0, sizeof(int)));
  if (gate_capacity_) {
    if (!inline_unlink) {
      // Reset each gate owner before resolving overlapping rewrite windows.
      auto owners = thrust::device_pointer_cast(device_owning_pattern_);
      thrust::fill(owners, owners + gate_capacity_, INT_MAX);
    }
    check(cudaMemset(device_is_selected_, 0, gate_capacity_ * sizeof(int)));
  }
  if (inline_unlink) {
    const int link_resource_count = gate_capacity_ + 2 * num_qubits_;
    if (link_resource_count > 0) {
      auto link_owners = thrust::device_pointer_cast(device_link_owner_);
      thrust::fill(link_owners, link_owners + link_resource_count, INT_MAX);
    }
  }

  const auto wall_started = std::chrono::steady_clock::now();
  cudaEvent_t start, stop;
  check(cudaEventCreate(&start));
  check(cudaEventCreate(&stop));
  check(cudaEventRecord(start));

  if (num_gates_) {
    const int num_blocks = (num_gates_ + _num_threads - 1) / _num_threads;
    match<<<num_blocks, _num_threads>>>(num_gates_, *device_gates_,
                                        device_owning_pattern_,
                                        device_is_selected_, next_idx, stage,
                                        device_link_owner_, gate_capacity_,
                                        inline_unlink);
    check(cudaGetLastError());
    if (inline_unlink) {
      resolve_inline_matches<<<num_blocks, _num_threads>>>(
          num_gates_, *device_gates_, next_idx, device_is_selected_,
          device_link_owner_, gate_capacity_, stage, round == 1,
          device_match_counts_);
      check(cudaGetLastError());
    }
    apply<<<num_blocks, _num_threads>>>(num_gates_, *device_gates_,
                                        device_is_selected_, next_idx,
                                        device_changed_, inline_unlink);
    check(cudaGetLastError());
  }

  if (!inline_unlink) {
    stats.relink_after_ms =
        link_mode_ == LinkMode::PerGateStages1234
            ? relink_per_gate_on_gpu(num_gates_, num_qubits_, gate_capacity_,
                                     device_storage_, device_gates_, _num_threads)
            : relink_on_gpu(num_gates_, num_qubits_, device_gates_,
                            _num_threads);
  }
  check(cudaEventRecord(stop));
  check(cudaEventSynchronize(stop));
  stats.elapsed_ms = std::chrono::duration<float, std::milli>(
                         std::chrono::steady_clock::now() - wall_started)
                         .count();
  check(cudaEventDestroy(start));
  check(cudaEventDestroy(stop));
  check(cudaMemcpy(&num_gates_, device_num_gates_, sizeof(int),
                   cudaMemcpyDeviceToHost));
  int changed = 0;
  check(cudaMemcpy(&changed, device_changed_, sizeof(int),
                   cudaMemcpyDeviceToHost));
  stats.gates_after = num_gates_;
  stats.changed = changed != 0;
  report.stages.push_back(stats);
}

void CudaOptimizer::run_not_propagation(int round, Circuit &host,
                                        LightPassReport &report) {
  LightPassStageStats stats;
  stats.round = round;
  stats.stage = 0; // Separate project-specific pass, not a Nam routine.
  stats.gates_before = num_gates_;
  if (num_qubits_ > (INT_MAX - num_gates_) / 2)
    throw std::overflow_error(
        "Pauli propagation capacity request overflows int");
  const float growth_ms = ensure_capacity(host, num_gates_ + 2 * num_qubits_);
  if (growth_ms > 0.0f) {
    ++report.capacity_growths;
    report.capacity_growth_ms += growth_ms;
  }
  const auto wall_started = std::chrono::steady_clock::now();
  cudaEvent_t start, stop;
  check(cudaEventCreate(&start));
  check(cudaEventCreate(&stop));
  check(cudaEventRecord(start));

  // Every rewrite mode leaves valid links at the end of its stage sequence.
  // In per-gate mode, avoid rebuilding those links before Pauli propagation;
  // repair its tombstones and appended carry gates once the host pass finishes.
  if (link_mode_ != LinkMode::PerGateStages1234)
    stats.relink_before_ms =
        relink_on_gpu(num_gates_, num_qubits_, device_gates_, _num_threads);
  copy_to_host(host);
  const bool changed = host_not_propagation(
      num_gates_, gate_capacity_, num_qubits_, host.gates, &num_gates_);
  host.num_gates = num_gates_;
  copy_from_host(host);
  stats.relink_after_ms =
      link_mode_ == LinkMode::PerGateStages1234
          ? relink_per_gate_on_gpu(num_gates_, num_qubits_, gate_capacity_,
                                   device_storage_, device_gates_, _num_threads)
          : relink_on_gpu(num_gates_, num_qubits_, device_gates_, _num_threads);
  check(cudaEventRecord(stop));
  check(cudaEventSynchronize(stop));
  stats.elapsed_ms = std::chrono::duration<float, std::milli>(
                         std::chrono::steady_clock::now() - wall_started)
                         .count();
  check(cudaEventDestroy(start));
  check(cudaEventDestroy(stop));
  stats.gates_after = num_gates_;
  stats.changed = changed;
  report.stages.push_back(stats);
}

LightPassReport CudaOptimizer::light_pass(Circuit &circuit, bool print_stats,
                                        LocalRewriteMode mode) {
  setup(circuit);
  LightPassReport report;
  const int sequence[] = {1, 3, 2, 3, 1, 2, 4, 3, 2};
  if (link_mode_ == LinkMode::InlineStages123)
    check(cudaMemset(device_match_counts_, 0, 6 * sizeof(int)));
  bool round_changed;
  do {
    ++report.rounds;
    const std::size_t first_stage = report.stages.size();
    run_not_propagation(report.rounds, circuit, report);
    if (mode == LocalRewriteMode::Fused) {
      for (int pass = 0; pass < 3; ++pass)
        run_sequence_stage(report.rounds, fused_local_stage, circuit, report);
      run_sequence_stage(report.rounds, 4, circuit, report);
    } else {
      for (int stage : sequence)
        run_sequence_stage(report.rounds, stage, circuit, report);
    }
    if (report.rounds == 1 && link_mode_ == LinkMode::InlineStages123) {
      int counts[6] = {};
      check(cudaMemcpy(counts, device_match_counts_, sizeof(counts),
                       cudaMemcpyDeviceToHost));
      for (int stage = 0; stage < 3; ++stage) {
        report.first_round_candidates_by_stage[stage] = counts[2 * stage];
        report.first_round_rejected_by_stage[stage] = counts[2 * stage + 1];
        report.first_round_candidates += counts[2 * stage];
        report.first_round_rejected += counts[2 * stage + 1];
      }
    }
    round_changed = false;
    for (std::size_t i = first_stage; i < report.stages.size(); ++i)
      round_changed = round_changed || report.stages[i].changed;
  } while (round_changed);

  // Compact once on the host after convergence.
  const auto compact_started = std::chrono::steady_clock::now();
  copy_to_host(circuit);
  num_gates_ = host_compact(gate_capacity_, num_qubits_, circuit.gates);
  circuit.num_gates = num_gates_;
  report.compact_elapsed_ms =
      std::chrono::duration<float, std::milli>(
          std::chrono::steady_clock::now() - compact_started)
          .count();
  report.compaction_calls = 1;

  if (print_stats) {
    std::cerr << (mode == LocalRewriteMode::Fused ? "Fused" : "Light")
              << " pass converged after " << report.rounds << " rounds.\n";
    for (const LightPassStageStats &stage : report.stages) {
      if (stage.stage == 0)
        std::cerr << "  round " << stage.round << " NOT propagation";
      else if (stage.stage == fused_local_stage)
        std::cerr << "  round " << stage.round << " fused local routines 1-3";
      else
        std::cerr << "  round " << stage.round << " routine " << stage.stage;
      if (stage.stage == 4)
        std::cerr << " (Rz phase merge)";
      std::cerr << ": gates " << stage.gates_before << " -> "
                << stage.gates_after << " ("
                << (stage.gates_after - stage.gates_before >= 0 ? "+" : "")
                << (stage.gates_after - stage.gates_before)
                << "), changed=" << (stage.changed ? "yes" : "no")
                << ", time=" << std::fixed << std::setprecision(3)
                << stage.elapsed_ms
                << " ms, relink_before=" << stage.relink_before_ms
                << " ms, relink_after=" << stage.relink_after_ms << " ms\n";
      for (const auto &subphase : stage.subphases) {
        std::cerr << "    RZ subphase round=" << stage.round
                  << " name=" << subphase.name << " kind=" << subphase.kind
                  << " work=" << subphase.work_items << " time="
                  << subphase.elapsed_ms << " ms\n";
      }
    }
    std::cerr << "Compaction total: " << report.compaction_calls << " calls, "
              << report.compact_elapsed_ms << " ms\n";
    if (link_mode_ == LinkMode::InlineStages123) {
      for (int stage = 0; stage < 3; ++stage) {
        std::cerr << "First-round stage " << (stage + 1)
                  << " link matches: candidates="
                  << report.first_round_candidates_by_stage[stage]
                  << ", rejected="
                  << report.first_round_rejected_by_stage[stage] << "\n";
      }
      std::cerr << "Stage 1-3 conflicts in first round: "
                << report.first_round_rejected << " rejected of "
                << report.first_round_candidates << " candidate patterns\n";
    }
    if (report.capacity_growths)
      std::cerr << "Capacity growth: " << report.capacity_growths << " calls, "
                << report.capacity_growth_ms << " ms\n";
  }
  return report;
}

void CudaOptimizer::copy_to_host(Circuit &host) const {
  if (!ready_)
    throw std::logic_error("Call setup before copying results");
  if (host.gate_capacity != gate_capacity_ || host.num_qubits != num_qubits_)
    throw std::invalid_argument("Host circuit dimensions differ from device");
  if (gate_capacity_)
    check(cudaMemcpy(host.storage.get(), device_storage_, host.bytes(),
                     cudaMemcpyDeviceToHost));
  host.num_gates = num_gates_;
}
