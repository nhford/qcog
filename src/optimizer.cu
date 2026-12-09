#include "circuit.h"
#include "optimizer.h"
#include <chrono>

#include <climits>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include <boost/multiprecision/cpp_int.hpp>

#include <cuda/std/utility>
#include <cuda_runtime.h>
#include <functional>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/fill.h>
#include <unordered_map>

static void check(cudaError_t status) {
  if (status != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(status));
}

static float compact_on_gpu(int capacity, int num_qubits, CircuitView *gates,
                            int *old_to_new, int *num_gates_out);

struct ParityLabel {
  uint64_t high;
  uint64_t low;

  bool operator==(const ParityLabel &other) const {
    return high == other.high && low == other.low;
  }
};

static ParityLabel operator^(ParityLabel left, ParityLabel right) {
  return {left.high ^ right.high, left.low ^ right.low};
}

struct ParityLabelHash {
  std::size_t operator()(const ParityLabel &label) const {
    const std::size_t h1 = std::hash<uint64_t>{}(label.high);
    const std::size_t h2 = std::hash<uint64_t>{}(label.low);
    return h1 ^
           (h2 + static_cast<std::size_t>(0x9e3779b9) + (h1 << 6) + (h1 >> 2));
  }
};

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
  check(cudaMalloc(&device_owning_pattern_, gate_capacity_ * sizeof(int)));
  check(cudaMalloc(&device_is_selected_, gate_capacity_ * sizeof(int)));
  check(cudaMalloc(&next_idx, gate_capacity_ * sizeof(int)));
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

float CudaOptimizer::compact_now() {
  const float elapsed = compact_on_gpu(gate_capacity_, num_qubits_,
                                       device_gates_, next_idx,
                                       device_num_gates_);
  check(cudaMemcpy(&num_gates_, device_num_gates_, sizeof(int),
                   cudaMemcpyDeviceToHost));
  return elapsed;
}

/** @brief Asserts rz gate angle is pi/2 || -pi/2 */
static __device__ inline bool is_phase_gate(const float *angle) {
  return (angle[0] == 0.5f || angle[0] == -0.5f) && angle[1] == 0.0f;
}

//
/** @brief Update owning_pattern & is_selected for discovered pattern match
    Overlapping patterns give priority to the smaller starting index.
    note: Cascading overlaps can happen if p0 conflicts with p1, and p1
    conflicts with p2, then even if p0 and p2 are disjoint, only p0 is selected
 */
static __device__ inline void claim_pattern(int idx, Pattern pattern,
                                            const int *gate_indices,
                                            int gate_count, int *owning_pattern,
                                            int *is_selected) {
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
                                       int *owning_pattern, int *is_selected) {
  if (circuit.gate_type[next_1_idx] != GATE::RZ ||
      circuit.gate_type[next_2_idx] != GATE::HADAMARD)
    return false;

  float angle[] = {circuit.angle_pi[0][next_1_idx],
                   circuit.angle_pi[1][next_1_idx]};
  if (!is_phase_gate(angle))
    return false;

  int gate_indices[] = {idx, next_1_idx, next_2_idx};
  claim_pattern(idx, Pattern::HP_TOGGLE, gate_indices, 3, owning_pattern,
                is_selected);
  return true;
}

static __device__ inline bool match_hpc(int idx, int next_1_idx, int next_2_idx,
                                        const CircuitView &circuit,
                                        int *owning_pattern, int *is_selected) {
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
                is_selected);
  return true;
}

static __device__ inline bool
match_hcnot(int idx, int next_1_idx, int next_2_idx, const CircuitView &circuit,
            int *owning_pattern, int *is_selected) {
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
                is_selected);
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

// /** @brief returns the index of the last element of commutation group.
//  * returns (original) idx if it cannot commute any further
//  * idx: index of the RZ/CNOT gate
//  * gate_indices: caller-owned array of the start gate and crossed gates.
//  * gate_count: populated length, updated only for a complete successful
//  block.
//  * capacity: maximum number of indices the caller's array can hold.
//  */
// static __device__ inline
// int single_commute_advance(const CircuitView& circuit, const int idx,
//                            int *gate_indices, int &gate_count, int capacity)
//                            {
//   auto next_idx = circuit.next_idx;
//   if (circuit.gate_type[idx] == GATE::RZ) {

//   }
//   else if (circuit.gate_type[idx] == GATE::CNOT) {

//   }
//   return idx;
// }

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

// static __device__ inline bool check_terminate(const CircuitView &circuit, int
// starting_idx, int ending_idx) {
//   if (ending_idx == -1) return false;
//   switch (circuit.gate_type[starting_idx]) {
//     case GATE::RZ:
//       return circuit.gate_type[ending_idx] == GATE::RZ &&
//              circuit.qubit_0[starting_idx] == circuit.qubit_0[ending_idx];
//     case GATE::CNOT:
//       return circuit.gate_type[ending_idx] == GATE::CNOT &&
//         circuit.qubit_0[starting_idx] == circuit.qubit_0[ending_idx] &&
//         circuit.qubit_1[starting_idx] == circuit.qubit_1[ending_idx];
//     default:
//       return false;
//   }
// }

static __device__ inline bool match_pair(int idx, int next_1_idx,
                                         const CircuitView &circuit,
                                         int *owning_pattern, int *is_selected,
                                         int *next_index, int threadidx,
                                         int stage) {
  int gate_indices[pair_gate_capacity] = {idx};
  int gate_count = 1;

  next_index[threadidx] = idx;
  if (next_1_idx < 0)
    return false;
  // Handle adjacent self-inverse single-qubit gates first.
  if (stage == 2 && circuit.gate_type[idx] == circuit.gate_type[next_1_idx]) {
    switch (circuit.gate_type[idx]) {
    case GATE::HADAMARD: {
      gate_indices[gate_count++] = next_1_idx;
      next_index[threadidx] = next_1_idx;
      claim_pattern(idx, Pattern::HH_CANCEL, gate_indices, gate_count,
                    owning_pattern, is_selected);
      return true;
    }
    case GATE::NOT: {
      gate_indices[gate_count++] = next_1_idx;
      next_index[threadidx] = next_1_idx;
      claim_pattern(idx, Pattern::XX_CANCEL, gate_indices, gate_count,
                    owning_pattern, is_selected);
      return true;
    }
    default:
      break;
    }
  }
  if (stage == 2 && circuit.gate_type[idx] == GATE::RZ) {
    int candidate = next_1_idx;
    while (candidate >= 0) {
      if (circuit.gate_type[candidate] == GATE::RZ &&
          circuit.qubit_0[candidate] == circuit.qubit_0[idx]) {
        if (!append_gate_indices(gate_indices, gate_count, pair_gate_capacity,
                                 &candidate, 1))
          return false;
        next_index[threadidx] = candidate;
        claim_pattern(idx, Pattern::RZ_MERGE, gate_indices, gate_count,
                      owning_pattern, is_selected);
        return true;
      }
      const int next = advance_rz(circuit, idx, candidate, gate_indices,
                                  gate_count, pair_gate_capacity);
      if (next == candidate)
        return false;
      candidate = next;
    }
  } else if (stage == 3 && circuit.gate_type[idx] == GATE::CNOT) {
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
                      owning_pattern, is_selected);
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
                      int *is_selected, int *next_index, int stage) {
  int idx = blockDim.x * blockIdx.x + threadIdx.x;
  if (idx >= N || circuit.gate_type[idx] == GATE::TOMBSTONE)
    return;
  const int next_1_idx = circuit.next_idx[0][idx];
  if (next_1_idx < 0)
    return;

  // Nam routine 1: Hadamard-reduction identities.
  if (stage == 1 && circuit.gate_type[idx] == GATE::HADAMARD) {
    const int next_2_idx = circuit.next_idx[0][next_1_idx];
    if (next_2_idx >= 0) {
      if (match_hp(idx, next_1_idx, next_2_idx, circuit, owning_pattern,
                   is_selected))
        return;
      if (match_hpc(idx, next_1_idx, next_2_idx, circuit, owning_pattern,
                    is_selected))
        return;
      if (match_hcnot(idx, next_1_idx, next_2_idx, circuit, owning_pattern,
                      is_selected))
        return;
    }
  }
  if (stage == 2 || stage == 3)
    match_pair(idx, next_1_idx, circuit, owning_pattern, is_selected,
               next_index, idx, stage);
}

/**
 * @brief For the chosen disjoint optimizations, update the circuit
 * next_index stores the partner recorded by match_pair for every pair rule.
 */
__global__ void apply(int N, CircuitView &circuit, int *device_is_selected,
                      int *next_index, int *device_changed) {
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

      // tombstone the H gates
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

      // insert tombstone in all the H gates (not sure if other variables need
      // to be changed)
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
      circuit.gate_type[h1] = GATE::TOMBSTONE;
      circuit.gate_type[h2] = GATE::TOMBSTONE;
      break;
    }
    case Pattern::XX_CANCEL: {
      int x1 = idx;
      int x2 = next_index[idx];

      // write tombstones to the X gates
      circuit.gate_type[x1] = GATE::TOMBSTONE;
      circuit.gate_type[x2] = GATE::TOMBSTONE;
      break;
    }
    case Pattern::CNOT_CANCEL: {
      int cx1 = idx;
      int cx2 = next_index[idx];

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

      circuit.gate_type[rz2] = GATE::TOMBSTONE;
      if (circuit.angle_pi[0][rz1] == 0 && circuit.angle_pi[1][rz1] == 0)
        circuit.gate_type[rz1] = GATE::TOMBSTONE;
      break;
    }
    default: {
    }
    }
  }
}

/** @brief Translate gate index using the map built before compaction. */
static __device__ inline int remap_compacted_index(int old_idx, int N,
                                                   const int *old_to_new) {
  if (old_idx < 0 || old_idx >= N)
    return -1; // sentinel value for tombstone
  return old_to_new[old_idx];
}

/** @brief Move one live gate to the next compacted slot */
static __device__ inline void compact_one_gate(int src, int &dst,
                                               CircuitView &circuit) {
  if (circuit.gate_type[src] == GATE::TOMBSTONE)
    return;

  if (dst != src) {
    circuit.gate_type[dst] = circuit.gate_type[src];
    circuit.angle_pi[0][dst] = circuit.angle_pi[0][src];
    circuit.angle_pi[1][dst] = circuit.angle_pi[1][src];
    circuit.qubit_0[dst] = circuit.qubit_0[src];
    circuit.qubit_1[dst] = circuit.qubit_1[src];
    for (int operand = 0; operand < 2; ++operand) {
      circuit.prev_idx[operand][dst] = circuit.prev_idx[operand][src];
      circuit.next_idx[operand][dst] = circuit.next_idx[operand][src];
    }
  }
  ++dst;
}

/**
 * @brief Remove tombstones by stably packing live gates at the front.
 * @pre relink has run, so live-gate links and wire starts skip tombstones.
 * The arrays retain their original capacity; the unused tail is tombstoned.
 */
__global__ void compact(int N, int num_qubits, CircuitView &circuit,
                        int *old_to_new, int *num_gates_out) {
  // This implementation is deliberately serial
  if (blockIdx.x != 0 || threadIdx.x != 0)
    return;

  // Build the old-to-new map: Tombstones <-- -1; live gates map to
  // their stable positions in the compacted prefix.
  int num_live = 0;
  for (int idx = 0; idx < N; ++idx) {
    if (circuit.gate_type[idx] == GATE::TOMBSTONE) {
      old_to_new[idx] = -1;
    } else {
      old_to_new[idx] = num_live++;
    }
  }
  *num_gates_out = num_live;

  // Avoid touching the circuit when it is already compacted.
  if (num_live == N)
    return;

  // Remap wire starts and live-gate links
  for (int qubit = 0; qubit < num_qubits; ++qubit)
    circuit.qstart_indices[qubit] =
        remap_compacted_index(circuit.qstart_indices[qubit], N, old_to_new);
  for (int qubit = 0; qubit < num_qubits; ++qubit)
    circuit.qtail_indices[qubit] =
        remap_compacted_index(circuit.qtail_indices[qubit], N, old_to_new);

  for (int idx = 0; idx < N; ++idx) {
    if (circuit.gate_type[idx] == GATE::TOMBSTONE)
      continue;
    for (int operand = 0; operand < 2; ++operand) {
      circuit.prev_idx[operand][idx] =
          remap_compacted_index(circuit.prev_idx[operand][idx], N, old_to_new);
      circuit.next_idx[operand][idx] =
          remap_compacted_index(circuit.next_idx[operand][idx], N, old_to_new);
    }
  }

  // Stable in-place compaction
  int dst = 0;
  for (int src = 0; src < N; ++src)
    compact_one_gate(src, dst, circuit);

  // unused tail is tombstoned
  for (int idx = dst; idx < N; ++idx)
    circuit.gate_type[idx] = GATE::TOMBSTONE;
}

static float compact_on_gpu(int capacity, int num_qubits, CircuitView *gates,
                            int *old_to_new, int *num_gates_out) {
  cudaEvent_t start, stop;
  check(cudaEventCreate(&start));
  check(cudaEventCreate(&stop));
  check(cudaEventRecord(start));
  compact<<<1, 1>>>(capacity, num_qubits, *gates, old_to_new, num_gates_out);
  check(cudaGetLastError());
  check(cudaEventRecord(stop));
  check(cudaEventSynchronize(stop));
  float elapsed_ms = 0.0f;
  check(cudaEventElapsedTime(&elapsed_ms, start, stop));
  check(cudaEventDestroy(start));
  check(cudaEventDestroy(stop));
  return elapsed_ms;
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
  if (num_qubits == 0) return 0.0f;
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

/** @brief Append one single-qubit gate after the current live tail of a wire.
 */
static __device__ inline void append_wire_gate(int qubit, GATE gate,
                                               int &next_gate, int capacity,
                                               CircuitView &circuit) {
  // The caller reserves two slots per qubit, which is enough for all carries.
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

  if (tail == -1) {
    circuit.qstart_indices[qubit] = idx;
  } else {
    const int tail_operand = circuit.qubit_0[tail] == qubit ? 0 : 1;
    circuit.next_idx[tail_operand][tail] = idx;
  }

  circuit.qtail_indices[qubit] = idx;
}

static __device__ inline bool carry_has_x(CARRY carry) {
  return carry == X || carry == XZ;
}

static __device__ inline bool carry_has_z(CARRY carry) {
  return carry == Z || carry == XZ;
}

static __device__ inline CARRY make_carry(bool has_x, bool has_z) {
  if (has_x && has_z)
    return XZ;
  if (has_x)
    return X;
  if (has_z)
    return Z;
  return NO;
}

static __device__ inline CARRY toggle_x(CARRY carry) {
  return make_carry(!carry_has_x(carry), carry_has_z(carry));
}

/**
 * @brief Push X/Z Pauli gates to the end of each wire.
 * @pre relink has run after apply, so the current wire chains are traversable.
 * At most one X and one Z are appended per qubit; capacity must reserve 2Q
 * slots beyond N. Global phase from Pauli reordering is ignored.
 */
__global__ void not_propagation(int N, int gate_capacity, int num_qubits,
                                CircuitView &circuit, int *device_changed,
                                int *num_gates_out) {
  if (blockIdx.x != 0 || threadIdx.x != 0)
    return;

  for (int idx = 0; idx < N; ++idx) {
    const GATE gate = circuit.gate_type[idx];
    if (gate == GATE::TOMBSTONE)
      continue;

    const int q0 = circuit.qubit_0[idx];
    const int q1 = circuit.qubit_1[idx];
    if (gate == GATE::NOT) {
      // A trailing X is already in normal form. Leaving it in place makes
      // this pass idempotent across fixed-point rounds.
      if (circuit.qtail_indices[q0] == idx && circuit.xz_carry[q0] == NO)
        continue;
      // Absorb this X into the pending Pauli and remove it from the circuit.
      circuit.xz_carry[q0] = toggle_x(circuit.xz_carry[q0]);
      circuit.gate_type[idx] = GATE::TOMBSTONE;
      *device_changed = 1;
    } else if (gate == GATE::HADAMARD) {
      // H conjugation swaps X and Z; XZ is unchanged up to global phase.
      if (circuit.xz_carry[q0] == X)
        circuit.xz_carry[q0] = Z;
      else if (circuit.xz_carry[q0] == Z)
        circuit.xz_carry[q0] = X;
    } else if (gate == GATE::RZ) {
      CARRY carry = circuit.xz_carry[q0];
      float angle_pi = circuit.angle_pi[0][idx];
      float angle_remainder = circuit.angle_pi[1][idx];

      // X Rz(theta) = Rz(-theta) X. Fold a carried Z into Rz(theta) as an
      // added pi rotation, leaving any carried X in place.
      const bool has_x = carry_has_x(carry);
      const bool has_z = carry_has_z(carry);
      if (has_x) {
        angle_pi = -angle_pi;
        angle_remainder = -angle_remainder;
      }
      if (has_z) {
        angle_pi += 1.0f;
        circuit.xz_carry[q0] = make_carry(has_x, false);
      }

      if (angle_pi == 0.0f && angle_remainder == 0.0f) {
        circuit.gate_type[idx] = GATE::TOMBSTONE;
      } else {
        circuit.angle_pi[0][idx] = angle_pi;
        circuit.angle_pi[1][idx] = angle_remainder;
      }
    } else if (gate == GATE::CNOT) {
      // CNOT conjugation: X(control) adds X(target), and Z(target) adds
      // Z(control). Read both old carries before updating either one.
      const CARRY control_carry = circuit.xz_carry[q0];
      const CARRY target_carry = circuit.xz_carry[q1];
      const bool control_x = carry_has_x(control_carry);
      const bool control_z = carry_has_z(control_carry);
      const bool target_x = carry_has_x(target_carry);
      const bool target_z = carry_has_z(target_carry);
      circuit.xz_carry[q0] = make_carry(control_x, control_z ^ target_z);
      circuit.xz_carry[q1] = make_carry(target_x ^ control_x, target_z);
    }
  }

  int next_gate = N;
  for (int qubit = 0; qubit < num_qubits; ++qubit) {
    const CARRY carry = circuit.xz_carry[qubit];
    if (carry_has_x(carry))
      append_wire_gate(qubit, GATE::NOT, next_gate, gate_capacity, circuit);
    if (carry_has_z(carry))
      append_wire_gate(qubit, GATE::RZ, next_gate, gate_capacity, circuit);
    if (carry != NO)
      *device_changed = 1;
    circuit.xz_carry[qubit] = NO;
  }
  *num_gates_out = next_gate;
}

// CPU equivalents used only by the GPU-serial-to-host ablation.  The
// surrounding parallel relink kernels remain on the GPU.
static bool host_carry_has_x(CARRY carry) { return carry == X || carry == XZ; }
static bool host_carry_has_z(CARRY carry) { return carry == Z || carry == XZ; }
static CARRY host_make_carry(bool has_x, bool has_z) {
  if (has_x && has_z) return XZ;
  if (has_x) return X;
  if (has_z) return Z;
  return NO;
}

static void host_append_wire_gate(int qubit, GATE gate, int &next_gate,
                                  int capacity, CircuitView &circuit) {
  if (next_gate >= capacity) return;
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
  if (tail == -1) circuit.qstart_indices[qubit] = idx;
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
    if (gate == GATE::TOMBSTONE) continue;
    const int q0 = circuit.qubit_0[idx];
    const int q1 = circuit.qubit_1[idx];
    if (gate == GATE::NOT) {
      if (circuit.qtail_indices[q0] == idx && circuit.xz_carry[q0] == NO)
        continue;
      CARRY carry = circuit.xz_carry[q0];
      circuit.xz_carry[q0] = host_make_carry(!host_carry_has_x(carry),
                                             host_carry_has_z(carry));
      circuit.gate_type[idx] = GATE::TOMBSTONE;
      changed = true;
    } else if (gate == GATE::HADAMARD) {
      if (circuit.xz_carry[q0] == X) circuit.xz_carry[q0] = Z;
      else if (circuit.xz_carry[q0] == Z) circuit.xz_carry[q0] = X;
    } else if (gate == GATE::RZ) {
      CARRY carry = circuit.xz_carry[q0];
      float angle_pi = circuit.angle_pi[0][idx];
      float remainder = circuit.angle_pi[1][idx];
      const bool has_x = host_carry_has_x(carry);
      const bool has_z = host_carry_has_z(carry);
      if (has_x) { angle_pi = -angle_pi; remainder = -remainder; }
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
    if (host_carry_has_x(carry)) host_append_wire_gate(q, GATE::NOT, next_gate, capacity, circuit);
    if (host_carry_has_z(carry)) host_append_wire_gate(q, GATE::RZ, next_gate, capacity, circuit);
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
    if (circuit.gate_type[i] != GATE::TOMBSTONE) old_to_new[i] = live++;
  if (live == N) return live;
  auto remap = [&](int idx) { return idx < 0 || idx >= N ? -1 : old_to_new[idx]; };
  for (int q = 0; q < num_qubits; ++q) {
    circuit.qstart_indices[q] = remap(circuit.qstart_indices[q]);
    circuit.qtail_indices[q] = remap(circuit.qtail_indices[q]);
  }
  for (int idx = 0; idx < N; ++idx) {
    if (circuit.gate_type[idx] == GATE::TOMBSTONE) continue;
    for (int op = 0; op < 2; ++op) {
      circuit.prev_idx[op][idx] = remap(circuit.prev_idx[op][idx]);
      circuit.next_idx[op][idx] = remap(circuit.next_idx[op][idx]);
    }
  }
  int dst = 0;
  for (int src = 0; src < N; ++src) {
    if (circuit.gate_type[src] == GATE::TOMBSTONE) continue;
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
  for (int idx = live; idx < N; ++idx) circuit.gate_type[idx] = GATE::TOMBSTONE;
  return live;
}

// Single-thread device implementation of routine 4's affine-parity labeling.
// A compact open-addressed table groups equal labels, then emits the same
// flattened gate-index / group-offset representation consumed by rz_merge.
__device__ static uint64_t mix64(uint64_t x) {
  x += 0x9e3779b97f4a7c15ULL;
  x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
  x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
  return x ^ (x >> 31);
}
__device__ static uint64_t label_hash(uint64_t hi, uint64_t lo) {
  return mix64(hi ^ (lo + 0x9e3779b97f4a7c15ULL));
}
__global__ void label_rz_serial(int N, int num_qubits, CircuitView &circuit,
                                int table_size, uint64_t *key_hi,
                                uint64_t *key_lo, int *group_size,
                                int *group_head, int *group_tail,
                                int *next_member, uint64_t *wire_hi,
                                uint64_t *wire_lo, int *gate_indices,
                                int *group_offsets, int *num_groups_out) {
  if (blockIdx.x != 0 || threadIdx.x != 0) return;
  for (int q = 0; q < num_qubits; ++q) {
    wire_hi[q] = mix64(0x243f6a8885a308d3ULL ^ static_cast<uint64_t>(q));
    wire_lo[q] = mix64(0x13198a2e03707344ULL ^ static_cast<uint64_t>(q));
  }
  for (int gate = 0; gate < N; ++gate) {
    switch (circuit.gate_type[gate]) {
      case GATE::TOMBSTONE:
      case GATE::NOT:
        break;
      case GATE::CNOT: {
        const int control = circuit.qubit_0[gate];
        const int target = circuit.qubit_1[gate];
        wire_hi[target] ^= wire_hi[control];
        wire_lo[target] ^= wire_lo[control];
        break;
      }
      case GATE::HADAMARD: {
        const uint64_t id = static_cast<uint64_t>(gate);
        wire_hi[circuit.qubit_0[gate]] = mix64(0xa4093822299f31d0ULL ^ id);
        wire_lo[circuit.qubit_0[gate]] = mix64(0x082efa98ec4e6c89ULL ^ id);
        break;
      }
      case GATE::RZ: {
        const int q = circuit.qubit_0[gate];
        int slot = static_cast<int>(label_hash(wire_hi[q], wire_lo[q]) & (table_size - 1));
        while (group_size[slot] != 0 &&
               (key_hi[slot] != wire_hi[q] || key_lo[slot] != wire_lo[q]))
          slot = (slot + 1) & (table_size - 1);
        if (group_size[slot] == 0) {
          key_hi[slot] = wire_hi[q];
          key_lo[slot] = wire_lo[q];
          group_head[slot] = gate;
          group_tail[slot] = gate;
          group_size[slot] = 1;
          next_member[gate] = -1;
        } else {
          next_member[group_tail[slot]] = gate;
          next_member[gate] = -1;
          group_tail[slot] = gate;
          ++group_size[slot];
        }
        break;
      }
    }
  }
  int groups = 0;
  int cursor = 0;
  group_offsets[0] = 0;
  for (int slot = 0; slot < table_size; ++slot) {
    if (group_size[slot] <= 1) continue;
    for (int gate = group_head[slot]; gate != -1; gate = next_member[gate])
      gate_indices[cursor++] = gate;
    group_offsets[++groups] = cursor;
  }
  *num_groups_out = groups;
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

std::pair<std::vector<int>, std::vector<int>>
CudaOptimizer::label_rz(const Circuit &circuit) {
  std::unordered_map<ParityLabel, std::vector<int>, ParityLabelHash> groups;
  std::vector<ParityLabel> wire_labels(circuit.num_qubits);
  std::mt19937_64 generator(std::random_device{}());
  auto random_label = [&generator]() {
    return ParityLabel{generator(), generator()};
  };
  for (ParityLabel &label : wire_labels)
    label = random_label();

  for (int gate = 0; gate < circuit.num_gates; ++gate) {
    switch (circuit.gates.gate_type[gate]) {
    case GATE::TOMBSTONE:
      break;
    case GATE::CNOT: {
      const int control = circuit.gates.qubit_0[gate];
      const int target = circuit.gates.qubit_1[gate];
      wire_labels[target] = wire_labels[target] ^ wire_labels[control];
      break;
    }
    case GATE::HADAMARD: {
      const int qubit = circuit.gates.qubit_0[gate];
      wire_labels[qubit] = random_label();
      break;
    }
    case GATE::RZ: {
      const int qubit = circuit.gates.qubit_0[gate];
      groups[wire_labels[qubit]].push_back(gate);
      break;
    }
    case GATE::NOT:
      // light_pass propagates NOT gates to the output before routine 4.
      break;
    }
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
    int num_groups = 0;
    thrust::device_vector<int> device_gate_indices;
    thrust::device_vector<int> device_group_offsets;
    if (ablation_mode_ == AblationMode::HostToGpuSerial && num_gates_ > 0) {
      if (gate_capacity_ > INT_MAX / 2)
        throw std::overflow_error("routine 4 label table is too large");
      const int min_table_size = 2 * gate_capacity_;
      int table_size = 1;
      while (table_size < min_table_size) {
        if (table_size > INT_MAX / 2)
          throw std::overflow_error("routine 4 label table is too large");
        table_size *= 2;
      }
      thrust::device_vector<uint64_t> key_hi(table_size), key_lo(table_size);
      thrust::device_vector<int> group_size(table_size), group_head(table_size);
      thrust::device_vector<int> group_tail(table_size), next_member(gate_capacity_);
      thrust::device_vector<uint64_t> wire_hi(num_qubits_), wire_lo(num_qubits_);
      device_gate_indices.resize(gate_capacity_);
      device_group_offsets.resize(gate_capacity_ + 1);
      int *device_num_groups = nullptr;
      check(cudaMalloc(&device_num_groups, sizeof(int)));
      thrust::fill(group_size.begin(), group_size.end(), 0);
      label_rz_serial<<<1, 1>>>(
          num_gates_, num_qubits_, *device_gates_, table_size,
          thrust::raw_pointer_cast(key_hi.data()),
          thrust::raw_pointer_cast(key_lo.data()),
          thrust::raw_pointer_cast(group_size.data()),
          thrust::raw_pointer_cast(group_head.data()),
          thrust::raw_pointer_cast(group_tail.data()),
          thrust::raw_pointer_cast(next_member.data()),
          thrust::raw_pointer_cast(wire_hi.data()),
          thrust::raw_pointer_cast(wire_lo.data()),
          thrust::raw_pointer_cast(device_gate_indices.data()),
          thrust::raw_pointer_cast(device_group_offsets.data()),
          device_num_groups);
      check(cudaGetLastError());
      check(cudaMemcpy(&num_groups, device_num_groups, sizeof(int),
                       cudaMemcpyDeviceToHost));
      check(cudaFree(device_num_groups));
    } else {
      copy_to_host(host);
      auto [gate_indices, group_offsets] = label_rz(host);
      num_groups = static_cast<int>(group_offsets.size()) - 1;
      if (num_groups > 0) {
        device_gate_indices.assign(gate_indices.begin(), gate_indices.end());
        device_group_offsets.assign(group_offsets.begin(), group_offsets.end());
      }
    }

    if (num_groups > 0) {
      const int blocks = (num_groups + _num_threads - 1) / _num_threads;
      rz_merge<<<blocks, _num_threads>>>(
          num_groups, device_gates_,
          thrust::raw_pointer_cast(device_gate_indices.data()),
          thrust::raw_pointer_cast(device_group_offsets.data()));
      check(cudaGetLastError());

      stats.relink_after_ms = relink_on_gpu(
          num_gates_, num_qubits_, device_gates_, _num_threads);
      if (compaction_policy_ == CompactionPolicy::EveryStage) {
        if (ablation_mode_ == AblationMode::GpuSerialToHost) {
          const auto compact_started = std::chrono::steady_clock::now();
          copy_to_host(host);
          num_gates_ = host_compact(gate_capacity_, num_qubits_, host.gates);
          host.num_gates = num_gates_;
          copy_from_host(host);
          stats.compact_elapsed_ms = std::chrono::duration<float, std::milli>(
                                         std::chrono::steady_clock::now() - compact_started)
                                         .count();
        } else {
          stats.compact_elapsed_ms = compact_on_gpu(
              gate_capacity_, num_qubits_, device_gates_, next_idx,
              device_num_gates_);
          check(cudaMemcpy(&num_gates_, device_num_gates_, sizeof(int),
                           cudaMemcpyDeviceToHost));
        }
        stats.did_compact = true;
      }
      stats.changed = true;
    }

    stats.gates_after = num_gates_;
    stats.elapsed_ms = std::chrono::duration<float, std::milli>(
                           std::chrono::steady_clock::now() - started)
                           .count();
    report.stages.push_back(stats);
    return;
  }

  check(cudaMemset(device_changed_, 0, sizeof(int)));
  if (gate_capacity_) {
    // Reset each integer owner to the unclaimed sentinel before matching.
    auto owners = thrust::device_pointer_cast(device_owning_pattern_);
    thrust::fill(owners, owners + gate_capacity_, INT_MAX);
    check(cudaMemset(device_is_selected_, 0, gate_capacity_ * sizeof(int)));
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
                                        device_is_selected_, next_idx, stage);
    check(cudaGetLastError());
    apply<<<num_blocks, _num_threads>>>(num_gates_, *device_gates_,
                                        device_is_selected_, next_idx,
                                        device_changed_);
    check(cudaGetLastError());
  }

  stats.relink_after_ms = relink_on_gpu(
      num_gates_, num_qubits_, device_gates_, _num_threads);
  if (compaction_policy_ == CompactionPolicy::EveryStage) {
    if (ablation_mode_ == AblationMode::GpuSerialToHost) {
      const auto compact_started = std::chrono::steady_clock::now();
      copy_to_host(host);
      num_gates_ = host_compact(gate_capacity_, num_qubits_, host.gates);
      host.num_gates = num_gates_;
      copy_from_host(host);
      stats.compact_elapsed_ms = std::chrono::duration<float, std::milli>(
                                     std::chrono::steady_clock::now() - compact_started)
                                     .count();
    } else {
      stats.compact_elapsed_ms = compact_on_gpu(
          gate_capacity_, num_qubits_, device_gates_, next_idx,
          device_num_gates_);
    }
    stats.did_compact = true;
  }

  check(cudaEventRecord(stop));
  check(cudaEventSynchronize(stop));
  if (ablation_mode_ == AblationMode::GpuSerialToHost)
    stats.elapsed_ms = std::chrono::duration<float, std::milli>(
                           std::chrono::steady_clock::now() - wall_started)
                           .count();
  else
    check(cudaEventElapsedTime(&stats.elapsed_ms, start, stop));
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
  if (compaction_policy_ != CompactionPolicy::EveryStage) {
    if (num_qubits_ > (INT_MAX - num_gates_) / 2)
      throw std::overflow_error("Pauli propagation capacity request overflows int");
    const float growth_ms = ensure_capacity(host, num_gates_ + 2 * num_qubits_);
    if (growth_ms > 0.0f) {
      ++report.capacity_growths;
      report.capacity_growth_ms += growth_ms;
    }
  }
  check(cudaMemset(device_changed_, 0, sizeof(int)));

  const auto wall_started = std::chrono::steady_clock::now();
  cudaEvent_t start, stop;
  check(cudaEventCreate(&start));
  check(cudaEventCreate(&stop));
  check(cudaEventRecord(start));

  stats.relink_before_ms = relink_on_gpu(
      num_gates_, num_qubits_, device_gates_, _num_threads);
  if (ablation_mode_ == AblationMode::GpuSerialToHost) {
    copy_to_host(host);
    const bool changed = host_not_propagation(num_gates_, gate_capacity_,
                                              num_qubits_, host.gates,
                                              &num_gates_);
    const int host_changed = changed ? 1 : 0;
    check(cudaMemcpy(device_changed_, &host_changed, sizeof(int),
                     cudaMemcpyHostToDevice));
    check(cudaMemcpy(device_num_gates_, &num_gates_, sizeof(int),
                     cudaMemcpyHostToDevice));
    host.num_gates = num_gates_;
    copy_from_host(host);
  } else {
    not_propagation<<<1, 1>>>(num_gates_, gate_capacity_, num_qubits_,
                              *device_gates_, device_changed_,
                              device_num_gates_);
    check(cudaGetLastError());
  }
  if (compaction_policy_ != CompactionPolicy::EveryStage &&
      ablation_mode_ != AblationMode::GpuSerialToHost) {
    check(cudaMemcpy(&num_gates_, device_num_gates_, sizeof(int),
                     cudaMemcpyDeviceToHost));
  }
  stats.relink_after_ms = relink_on_gpu(
      num_gates_, num_qubits_, device_gates_, _num_threads);
  if (compaction_policy_ == CompactionPolicy::EveryStage &&
      ablation_mode_ == AblationMode::GpuSerialToHost) {
    const auto compact_started = std::chrono::steady_clock::now();
    copy_to_host(host);
    num_gates_ = host_compact(gate_capacity_, num_qubits_, host.gates);
    host.num_gates = num_gates_;
    copy_from_host(host);
    stats.compact_elapsed_ms = std::chrono::duration<float, std::milli>(
                                   std::chrono::steady_clock::now() - compact_started)
                                   .count();
  } else if (compaction_policy_ == CompactionPolicy::EveryStage) {
    stats.compact_elapsed_ms = compact_on_gpu(
        gate_capacity_, num_qubits_, device_gates_, next_idx,
        device_num_gates_);
  } else {
    check(cudaMemcpy(&num_gates_, device_num_gates_, sizeof(int),
                     cudaMemcpyDeviceToHost));
  }
  stats.did_compact = compaction_policy_ == CompactionPolicy::EveryStage;

  check(cudaEventRecord(stop));
  check(cudaEventSynchronize(stop));
  if (ablation_mode_ == AblationMode::GpuSerialToHost)
    stats.elapsed_ms = std::chrono::duration<float, std::milli>(
                           std::chrono::steady_clock::now() - wall_started)
                           .count();
  else
    check(cudaEventElapsedTime(&stats.elapsed_ms, start, stop));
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

LightPassReport CudaOptimizer::light_pass(Circuit &circuit, bool print_stats) {
  setup(circuit);
  LightPassReport report;
  const int sequence[] = {1, 3, 2, 3, 1, 2, 4, 3, 2};
  bool round_changed;
  do {
    ++report.rounds;
    const std::size_t first_stage = report.stages.size();
    run_not_propagation(report.rounds, circuit, report);
    for (int stage : sequence)
      run_sequence_stage(report.rounds, stage, circuit, report);
    round_changed = false;
    for (std::size_t i = first_stage; i < report.stages.size(); ++i)
      round_changed = round_changed || report.stages[i].changed;
    if (compaction_policy_ == CompactionPolicy::EndOfRound) {
      report.compact_elapsed_ms += compact_now();
      ++report.compaction_calls;
    }
  } while (round_changed);

  if (compaction_policy_ == CompactionPolicy::FinalOnly) {
    if (ablation_mode_ == AblationMode::GpuSerialToHost) {
      // Keep compaction placement aligned with the all-serial-on-CPU mode.
      // This includes both transfers in the measured final-compaction cost.
      const auto compact_started = std::chrono::steady_clock::now();
      copy_to_host(circuit);
      num_gates_ = host_compact(gate_capacity_, num_qubits_, circuit.gates);
      circuit.num_gates = num_gates_;
      copy_from_host(circuit);
      report.compact_elapsed_ms += std::chrono::duration<float, std::milli>(
                                       std::chrono::steady_clock::now() - compact_started)
                                       .count();
    } else {
      report.compact_elapsed_ms += compact_now();
    }
    ++report.compaction_calls;
  } else if (compaction_policy_ == CompactionPolicy::EveryStage) {
    for (const LightPassStageStats &stage : report.stages) {
      if (stage.did_compact) {
        report.compact_elapsed_ms += stage.compact_elapsed_ms;
        ++report.compaction_calls;
      }
    }
  }

  copy_to_host(circuit);

  if (print_stats) {
    std::cerr << "Light pass converged after " << report.rounds << " rounds.\n";
    for (const LightPassStageStats &stage : report.stages) {
      if (stage.stage == 0)
        std::cerr << "  round " << stage.round << " NOT propagation";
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
                << stage.elapsed_ms << " ms, compact="
                << stage.compact_elapsed_ms << " ms, relink_before="
                << stage.relink_before_ms << " ms, relink_after="
                << stage.relink_after_ms << " ms\n";
    }
    std::cerr << "Compaction total: " << report.compaction_calls
              << " calls, " << report.compact_elapsed_ms << " ms\n";
    if (report.capacity_growths)
      std::cerr << "Capacity growth: " << report.capacity_growths
                << " calls, " << report.capacity_growth_ms << " ms\n";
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
