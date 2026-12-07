#include "circuit.h"
#include "optimizer.h"

#include <climits>
#include <cmath>
#include <random>
#include <stdexcept>
#include <unordered_map>
#include <vector>

#include <boost/multiprecision/cpp_int.hpp>

#include <cuda/std/utility>
#include <cuda_runtime.h>
#include <thrust/device_ptr.h>
#include <thrust/device_vector.h>
#include <thrust/fill.h>

static void check(cudaError_t status) {
  if (status != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(status));
}

CudaOptimizer::CudaOptimizer(int num_threads) : _num_threads(num_threads) {
  if (num_threads <= 0)
    throw std::invalid_argument("Thread count must be positive");
}

CudaOptimizer::~CudaOptimizer() {
  if (next_idx)
    cudaFree(next_idx);
  if (device_gates_)
    cudaFree(device_gates_);
  if (device_owning_pattern_)
    cudaFree(device_owning_pattern_);
  if (device_is_selected_)
    cudaFree(device_is_selected_);
  if (device_storage_)
    cudaFree(device_storage_);
}

void CudaOptimizer::setup(const Circuit &host) {
  if (ready_)
    throw std::logic_error("Optimizer already set up");
  if (host.bytes()) {
    check(cudaMalloc(&device_storage_, host.bytes()));
    check(cudaMemcpy(device_storage_, host.storage.get(), host.bytes(),
                     cudaMemcpyHostToDevice));
  }
  if (host.num_gates) {
    /* need to initialize owning pattern to MAX value*/
    check(cudaMalloc(&device_owning_pattern_, host.num_gates * sizeof(int)));

    /** TODO: re-initialize these two on successive passes */

    auto begin = thrust::device_pointer_cast(device_owning_pattern_);
    thrust::fill(begin, begin + host.num_gates, INT_MAX);

    check(cudaMalloc(&device_is_selected_, host.num_gates * sizeof(int)));
    begin = thrust::device_pointer_cast(device_is_selected_);
    thrust::fill(begin, begin + host.num_gates, Pattern::NONE);
    check(cudaMalloc(&next_idx, host.num_gates * sizeof(int)));
    check(cudaMemset(next_idx, 0xff, host.num_gates * sizeof(int)));
  }
  num_gates_ = host.num_gates;
  num_qubits_ = host.num_qubits;
  const CircuitView view =
      circuit_view(device_storage_, num_gates_, num_qubits_);
  check(cudaMalloc(&device_gates_, sizeof(CircuitView)));
  check(cudaMemcpy(device_gates_, &view, sizeof(CircuitView),
                   cudaMemcpyHostToDevice));
  ready_ = true;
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
                                         int *next_index, int threadidx) {
  int gate_indices[pair_gate_capacity] = {idx};
  int gate_count = 1;

  next_index[threadidx] = idx;
  if (next_1_idx < 0)
    return false;
  // Handle adjacent self-inverse single-qubit gates first.
  if (circuit.gate_type[idx] == circuit.gate_type[next_1_idx]) {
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
  if (circuit.gate_type[idx] == GATE::RZ) {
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
  } else if (circuit.gate_type[idx] == GATE::CNOT) {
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
                      int *is_selected, int *next_index) {
  int idx = blockDim.x * blockIdx.x + threadIdx.x;
  if (idx >= N || circuit.gate_type[idx] == GATE::TOMBSTONE)
    return;
  const int next_1_idx = circuit.next_idx[0][idx];
  if (next_1_idx < 0)
    return;

  // Three-gate Hadamard rules retain priority over pair reductions.
  if (circuit.gate_type[idx] == GATE::HADAMARD) {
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
  match_pair(idx, next_1_idx, circuit, owning_pattern, is_selected, next_index,
             idx);
}

/**
 * @brief For the chosen disjoint optimizations, update the circuit
 * next_index stores the partner recorded by match_pair for every pair rule.
 */
__global__ void apply(int N, CircuitView &circuit, int *device_is_selected,
                      int *next_index) {
  // index of the first (h) block
  int idx = blockDim.x * blockIdx.x + threadIdx.x;

  if (idx < N) {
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
                        int *old_to_new) {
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

  // Avoid touching the circuit when it is already compacted.
  if (num_live == N)
    return;

  // Remap wire starts and live-gate links
  for (int qubit = 0; qubit < num_qubits; ++qubit)
    circuit.qstart_indices[qubit] =
        remap_compacted_index(circuit.qstart_indices[qubit], N, old_to_new);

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
    if (prev != -1)
      circuit.next_idx[prev_operand][prev] = -1;
  }
}

/**
 * @brief pushes X gates to end of circuit, cancels where applicable
 */
__global__ void not_propagation(int N, int num_qubits, CircuitView &circuit) {
  /* ensure only one thread is launched */

  /* need to maintain two bits per qubit: carry of X, Z */
  for (int qubit = 0; qubit < num_qubits; ++qubit)
    circuit.xz_carry[qubit] = NO_CARRY;

  for (int idx = 0; idx < N; idx++) {
    GATE gate = circuit.gate_type[idx];
    if (gate == GATE::TOMBSTONE) {
      continue;
    }
    int q0 = circuit.qubit_0[idx];
    int q1 = circuit.qubit_1[idx];

    if (gate == GATE::NOT) {
      /* has X carry -> cancel X gate */
      if (circuit.xz_carry[q0] & X_CARRY) {
        circuit.gate_type[idx] = TOMBSTONE;
        /** TODO: extract helper to clean up links */
      }
      circuit.xz_carry[q0] &= X_CARRY;
    } else if (gate == GATE::HADAMARD) {
      int carry = circuit.xz_carry[q0];
      /* swap the X, Z carry: two lowest bits */
      circuit.xz_carry[q0] =
          ((carry & X_CARRY) << 1) | ((carry & Z_CARRY) >> 1);
    } else if (gate == GATE::RZ) {
      /* X carry negates angle */
      if (circuit.xz_carry[q0] & X_CARRY) {
        circuit.angle_pi[0][idx] *= -1;
        circuit.angle_pi[1][idx] *= -1;
      }
      /* spend Z carry on RZ gate */
      if (circuit.xz_carry[q0] & Z_CARRY) {
        circuit.angle_pi[0][idx] = fmodf(circuit.angle_pi[0][idx] + 1, 2.0f);
        circuit.xz_carry[q0] = 0;
      }
    } else { // GATE::CNOT
      /* xor control onto target */
      circuit.xz_carry[q1] ^= circuit.xz_carry[q0];
    }
  }

  /* write final X, or Z to each qubit if has active carry value */
  for (int qubit = 0; qubit < num_qubits; qubit++) {
    int carry = circuit.xz_carry[qubit];
    if (carry & X_CARRY) {
      /** TODO: add final X gate */
    }
    if (carry & Z_CARRY) {
      /** TODO: add final Z gate */
    }
  }
}

__global__ void
rz_merge(int N, CircuitView *device_gates, const int *gate_indices,
         const int *group_offsets) {
  // TODO - each thread is responsible for merging 1 group of gates
  int idx = blockDim.x * blockIdx.x + threadIdx.x;
  if (idx >= N)
    return;

  // merge all other values to the first one, and set the rest to tombstones
  int start = group_offsets[idx];
  int offset = start + 1;
  for (int offset = start+1; offset < group_offsets[idx+1]; offset++) {
    // add angles of other rz's to the starting rz
    int gate = gate_indices[offset];
    device_gates->angle_pi[0][gate_indices[start]] += device_gates->angle_pi[0][gate];
    device_gates->angle_pi[1][gate_indices[start]] += device_gates->angle_pi[1][gate];
    // set current rz's to tombstones
    device_gates->gate_type[gate] = GATE::TOMBSTONE;
  }
}

void CudaOptimizer::optimize() {
  if (!ready_)
    throw std::logic_error("Call setup before optimize");
  if (!num_gates_)
    return;
  // Bind kernel references to the device-resident view. Its arrays also
  // reside on the GPU; dereferencing here binds a reference without a host
  // read.

  // apply the match kernel
  int numBlocks = (num_gates_ + _num_threads - 1) / _num_threads;
  match<<<numBlocks, _num_threads>>>(num_gates_, *device_gates_,
                                     device_owning_pattern_,
                                     device_is_selected_, next_idx);
  check(cudaGetLastError());

  // apply the apply kernels
  apply<<<numBlocks, _num_threads>>>(num_gates_, *device_gates_,
                                     device_is_selected_, next_idx);
  check(cudaGetLastError());

  not_propagation<<<1, 1>>>(num_gates_, num_qubits_, *device_gates_);
  check(cudaGetLastError());

  int qubitBlocks = (num_qubits_ + _num_threads - 1) / _num_threads;
  relink<<<qubitBlocks, _num_threads>>>(num_gates_, num_qubits_,
                                        *device_gates_);

  // The scratch array is no longer needed and can hold compact's index map.
  compact<<<1, 1>>>(num_gates_, num_qubits_, *device_gates_, next_idx);

  check(cudaGetLastError());

  check(cudaDeviceSynchronize());

  // label the rz based on the randomized bit strings
  Circuit host(num_gates_, num_qubits_);
  copy_to_host(host);
  auto [gate_indices, group_offsets] = label_rz(host);
  int num_groups = static_cast<int>(group_offsets.size()) - 1;
  check(cudaMemcpy(device_storage_, host.storage.get(), host.bytes(),
                   cudaMemcpyHostToDevice));
  if (num_groups == 0)
    return;

  thrust::device_vector<int> device_gate_indices(gate_indices.begin(),
                                                gate_indices.end());
  thrust::device_vector<int> device_group_offsets(group_offsets.begin(),
                                                 group_offsets.end());
  int rzgroup_blocks = (num_groups + _num_threads - 1) / _num_threads;
  rz_merge<<<rzgroup_blocks, _num_threads>>>(
      num_groups, device_gates_,
      thrust::raw_pointer_cast(device_gate_indices.data()),
      thrust::raw_pointer_cast(device_group_offsets.data()));
  check(cudaGetLastError());
  relink<<<qubitBlocks, _num_threads>>>(num_gates_, num_qubits_,
                                      *device_gates_);
  check(cudaGetLastError());
  check(cudaDeviceSynchronize());
}

boost::multiprecision::uint128_t randu128() {
  static thread_local std::mt19937_64 generator(std::random_device{}());
  boost::multiprecision::uint128_t bits = generator();
  bits <<= 64;
  bits |= generator();
  return bits;
}

// Groups RZ gates by randomized parity labels after X propagation.
// host: updated host circuit matching this optimizer's dimensions, in execution order.
// Returns {flattened gate indices, group offsets}, including a final end offset;
// group g occupies indices[offsets[g] ... offsets[g + 1]) in the flattened array.
std::pair<std::vector<int>, std::vector<int>>
CudaOptimizer::label_rz(Circuit &host) {
  // maps the bitstring to the groups
  std::unordered_map<boost::multiprecision::uint128_t, std::vector<int>> groups;
  // rep bitstrings assigned to each wire
  std::vector<boost::multiprecision::uint128_t> bitstring(num_qubits_);
  for (int i = 0; i < num_qubits_; i++) {
    bitstring[i] = randu128();
  }

  for (int i = 0; i < num_gates_; i++) {
    // check gate type (single-qubit gate vs cnot)
    if (host.gates.gate_type[i] == GATE::CNOT) {
      // compute the new bitstring from that of both previous qubits
      int qubit0 = host.gates.qubit_0[i];
      int qubit1 = host.gates.qubit_1[i];
      auto xor_bitstring = bitstring[qubit0] ^ bitstring[qubit1];
      bitstring[qubit1] = xor_bitstring;
    }
    else {
      // single qubit gates: wire identified by qubit0
      int wire = host.gates.qubit_0[i];
      // check if hadamard -> reset the bitstring
      // otherwise rz or not gates would maintain the bitstrings 
      switch (host.gates.gate_type[i]) {
        case GATE::HADAMARD: {
          // reset bitstring to new random one
          bitstring[wire] = randu128();
          break;
        }
        case GATE::RZ: {
          // insert the gate into the map
          groups[bitstring[wire]].push_back(i);
          break;
        }
        default: {
          // ignore the not gate case
        }
      }
    }
  } 

  std::vector<int> gate_indices;
  std::vector<int> group_offsets;
  std::size_t gate_count = 0;
  std::size_t merge_group_count = 0;
  for (const auto &group : groups) {
    if (group.second.size() > 1) {
      gate_count += group.second.size();
      ++merge_group_count;
    }
  }
  gate_indices.reserve(gate_count);
  group_offsets.reserve(merge_group_count + 1);
  group_offsets.push_back(0);
  for (const auto &group : groups) {
    const auto &indices = group.second;
    if (indices.size() <= 1)
      continue;
    gate_indices.insert(gate_indices.end(), indices.begin(), indices.end());
    group_offsets.push_back(static_cast<int>(gate_indices.size()));
  }
  return {std::move(gate_indices), std::move(group_offsets)};
}

void CudaOptimizer::copy_to_host(Circuit &host) const {
  if (!ready_)
    throw std::logic_error("Call setup before copying results");
  if (host.num_gates != num_gates_ || host.num_qubits != num_qubits_)
    throw std::invalid_argument("Host circuit dimensions differ from device");
  if (host.bytes())
    check(cudaMemcpy(host.storage.get(), device_storage_, host.bytes(),
                     cudaMemcpyDeviceToHost));
}
