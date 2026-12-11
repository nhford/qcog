#pragma once

#include <cstddef>
#include <memory>

// Pauli carry modulo global phase. XZ is the combined X and Z carry.
enum CARRY : unsigned char { NO, X, Z, XZ };

enum GATE { HADAMARD, CNOT, NOT, RZ, TOMBSTONE };

struct CircuitView {
  GATE *gate_type;
  // angle = angle_pi[0][gate] * pi + angle_pi[1][gate] (radians)
  double *angle_pi[2];
  int *qubit_0; // CNOT control; operand 0 in next_idx/prev_idx.
  int *qubit_1; // CNOT target; operand 1 in next_idx/prev_idx.
  // obtains the next and prev gates along current qubit (qubit_0) for single-qubit gates
  // or control (qubit_0) and target (qubit_1) qubits for CNOT
  int *next_idx[2];
  int *prev_idx[2];
  // First gate on each wire, or -1 for an empty wire.
  int *qstart_indices;
  // Last gate on each wire, or -1 for an empty wire.
  int *qtail_indices;
  // Pending Pauli (I, X, Z, or XZ up to global phase) for each qubit.
  CARRY *xz_carry;
};

struct Circuit {
  int num_qubits = 0;
  int num_gates = 0; // logical gate count; may be smaller than gate_capacity
  int gate_capacity = 0;
  // storage contains all the circuit's arrays
  std::unique_ptr<unsigned char[]> storage;
  CircuitView gates;

  Circuit(int gate_count, int qubit_count);
  void reserve_gate_capacity(int new_capacity);
  std::size_t bytes() const;
};

// Construct a view into host or device storage without copying host pointers.
// gate_capacity determines the size and offsets of the gate arrays.
CircuitView circuit_view(unsigned char *storage, int gate_capacity,
                         int qubit_count);
