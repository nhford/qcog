#pragma once

#include <cstddef>
#include <memory>

#define X_CARRY 1
#define Z_CARRY 2

enum GATE { HADAMARD, CNOT, NOT, RZ, TOMBSTONE };

struct CircuitView {
  GATE *gate_type;
  // angle = angle_pi[0][gate] * pi + angle_pi[1][gate] (radians)
  float *angle_pi[2];
  int *qubit_0; // CNOT control; operand 0 in next_idx/prev_idx.
  int *qubit_1; // CNOT target; operand 1 in next_idx/prev_idx.
  int *next_idx[2];
  int *prev_idx[2]; /** TODO: need these be initialized to -1? */
  // First gate on each wire, or -1 for an empty wire.
  int *qstart_indices;
  // Last gate on each wire, or -1 for an empty wire.
  int *qtail_indices;

  // 2 bits per qubit to mark carry of x, z
  char *xz_carry;
};

struct Circuit {
  int num_qubits = 0;
  int num_gates = 0; // logical gate count; may be smaller than gate_capacity
  int gate_capacity = 0;
  std::unique_ptr<unsigned char[]> storage;
  CircuitView gates;

  Circuit(int gate_count, int qubit_count);
  std::size_t bytes() const;
};

// Construct a view into host or device storage without copying host pointers.
// gate_capacity determines the size and offsets of the gate arrays.
CircuitView circuit_view(unsigned char *storage, int gate_capacity,
                         int qubit_count);
