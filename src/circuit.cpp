#include "circuit.h"
#include <algorithm>
#include <climits>
#include <new>
#include <stdexcept>
#include <utility>

static int calculate_gate_capacity(int gate_count, int qubit_count) {
  if (gate_count < 0 || qubit_count < 0)
    throw std::invalid_argument("Negative circuit dimensions");
  if (qubit_count > (INT_MAX - gate_count) / 2)
    throw std::invalid_argument("Circuit gate capacity overflows int");
  return gate_count + 2 * qubit_count;
}

std::size_t Circuit::bytes() const {
  return static_cast<std::size_t>(gate_capacity) *
             (sizeof(GATE) + 2 * sizeof(double) + 6 * sizeof(int)) +
         static_cast<std::size_t>(num_qubits) *
             (2 * sizeof(int) + sizeof(CARRY));
}

Circuit::Circuit(int gate_count, int qubit_count)
    : num_qubits(qubit_count), num_gates(gate_count),
      gate_capacity(calculate_gate_capacity(gate_count, qubit_count)),
      storage(new unsigned char[bytes()]), gates{} {
  gates = circuit_view(storage.get(), gate_capacity, num_qubits);
  if (gate_capacity) {
    std::fill_n(gates.gate_type, gate_capacity, GATE::TOMBSTONE);
    std::fill_n(gates.angle_pi[0], gate_capacity, 0.0);
    std::fill_n(gates.angle_pi[1], gate_capacity, 0.0);
    std::fill_n(gates.qubit_0, gate_capacity, -1);
    std::fill_n(gates.qubit_1, gate_capacity, -1);
    for (int operand = 0; operand < 2; ++operand) {
      std::fill_n(gates.next_idx[operand], gate_capacity, -1);
      std::fill_n(gates.prev_idx[operand], gate_capacity, -1);
    }
  }
  if (num_qubits) {
    std::fill_n(gates.qstart_indices, num_qubits, -1);
    std::fill_n(gates.qtail_indices, num_qubits, -1);
    std::fill_n(gates.xz_carry, num_qubits, NO);
  }
}

void Circuit::reserve_gate_capacity(int new_capacity) {
  if (new_capacity <= gate_capacity)
    return;
  if (new_capacity < num_gates)
    throw std::invalid_argument("New gate capacity is smaller than gate count");
  std::unique_ptr<unsigned char[]> new_storage(
      new unsigned char[static_cast<std::size_t>(new_capacity) *
                            (sizeof(GATE) + 2 * sizeof(double) + 6 * sizeof(int)) +
                        static_cast<std::size_t>(num_qubits) *
                            (2 * sizeof(int) + sizeof(CARRY))]);
  CircuitView new_gates = circuit_view(new_storage.get(), new_capacity, num_qubits);
  std::fill_n(new_gates.gate_type, new_capacity, GATE::TOMBSTONE);
  std::fill_n(new_gates.angle_pi[0], new_capacity, 0.0);
  std::fill_n(new_gates.angle_pi[1], new_capacity, 0.0);
  std::fill_n(new_gates.qubit_0, new_capacity, -1);
  std::fill_n(new_gates.qubit_1, new_capacity, -1);
  for (int operand = 0; operand < 2; ++operand) {
    std::fill_n(new_gates.next_idx[operand], new_capacity, -1);
    std::fill_n(new_gates.prev_idx[operand], new_capacity, -1);
  }
  for (int q = 0; q < num_qubits; ++q) {
    new_gates.qstart_indices[q] = gates.qstart_indices[q];
    new_gates.qtail_indices[q] = gates.qtail_indices[q];
    new_gates.xz_carry[q] = gates.xz_carry[q];
  }
  for (int i = 0; i < gate_capacity; ++i) {
    new_gates.gate_type[i] = gates.gate_type[i];
    new_gates.angle_pi[0][i] = gates.angle_pi[0][i];
    new_gates.angle_pi[1][i] = gates.angle_pi[1][i];
    new_gates.qubit_0[i] = gates.qubit_0[i];
    new_gates.qubit_1[i] = gates.qubit_1[i];
    for (int operand = 0; operand < 2; ++operand) {
      new_gates.next_idx[operand][i] = gates.next_idx[operand][i];
      new_gates.prev_idx[operand][i] = gates.prev_idx[operand][i];
    }
  }
  storage = std::move(new_storage);
  gate_capacity = new_capacity;
  gates = circuit_view(storage.get(), gate_capacity, num_qubits);
}

CircuitView circuit_view(unsigned char *storage, int gate_capacity,
                         int qubit_count) {
  if (gate_capacity == 0 && qubit_count == 0)
    return {};
  // Put the double sections first so they remain eight-byte aligned even
  // when gate_capacity is odd. The remaining sections need only four bytes.
  static_assert(sizeof(GATE) == 4 && sizeof(double) == 8 && sizeof(int) == 4);
  static_assert(sizeof(CARRY) == 1);
  auto *cursor = storage;
  CircuitView gates{};
  gates.angle_pi[0] = reinterpret_cast<double *>(cursor);
  cursor += sizeof(double) * static_cast<std::size_t>(gate_capacity);
  gates.angle_pi[1] = reinterpret_cast<double *>(cursor);
  cursor += sizeof(double) * static_cast<std::size_t>(gate_capacity);
  gates.gate_type = reinterpret_cast<GATE *>(cursor);
  cursor += sizeof(GATE) * static_cast<std::size_t>(gate_capacity);

  int **sections[] = {&gates.qubit_0,     &gates.qubit_1,
                      &gates.next_idx[0], &gates.next_idx[1],
                      &gates.prev_idx[0], &gates.prev_idx[1]};
  for (auto section : sections) {
    *section = reinterpret_cast<int *>(cursor);
    cursor += sizeof(int) * static_cast<std::size_t>(gate_capacity);
  }
  gates.qstart_indices = reinterpret_cast<int *>(cursor);
  cursor += sizeof(int) * static_cast<std::size_t>(qubit_count);
  gates.qtail_indices = reinterpret_cast<int *>(cursor);
  cursor += sizeof(int) * static_cast<std::size_t>(qubit_count);
  gates.xz_carry = reinterpret_cast<CARRY *>(cursor);
  return gates;
}
