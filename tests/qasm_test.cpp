#include "qasm.h"
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>

int main(int argc, char **argv) {
  std::istringstream input(
      "OPENQASM 2.0;\ninclude \"qelib1.inc\";\nqreg a[2];\nqreg b[1];\n"
      "h a[1]; // comment\ncx b[0], a[1];\nrz( - (PI + pi) / 8 ) b[0];\n"
      "rz(0.5) a[0];\n");
  Circuit c = read_circuit(input);
  assert(c.num_qubits == 3 && c.num_gates == 4);
  assert(c.gates.qstart_indices[0] == 3);
  assert(c.gates.qstart_indices[1] == 0);
  assert(c.gates.qstart_indices[2] == 1);
  assert(c.gates.qtail_indices[0] == 3);
  assert(c.gates.qtail_indices[1] == 1);
  assert(c.gates.qtail_indices[2] == 2);
  assert(c.gates.qtail_indices == c.gates.qstart_indices + c.num_qubits);
  assert(reinterpret_cast<unsigned char *>(c.gates.xz_carry + c.num_qubits) ==
         c.storage.get() + c.bytes());
  for (int q = 0; q < c.num_qubits; ++q) {
    assert(c.gates.xz_carry[q] == NO);
  }
  const CARRY carries[] = {X, Z, XZ};
  for (int q = 0; q < c.num_qubits; ++q)
    c.gates.xz_carry[q] = carries[q];

  // A copied storage block must rebuild its view with rebased start pointers.
  Circuit storage_copy(c.num_gates, c.num_qubits);
  std::memcpy(storage_copy.storage.get(), c.storage.get(), c.bytes());
  for (int q = 0; q < c.num_qubits; ++q)
    assert(storage_copy.gates.qstart_indices[q] == c.gates.qstart_indices[q] &&
           storage_copy.gates.qtail_indices[q] == c.gates.qtail_indices[q] &&
           storage_copy.gates.xz_carry[q] == c.gates.xz_carry[q]);

  std::istringstream unused_wires("qreg q[3];\ncx q[1],q[0];\n");
  Circuit sparse = read_circuit(unused_wires);
  assert(sparse.gates.qstart_indices[0] == 0);
  assert(sparse.gates.qstart_indices[1] == 0);
  assert(sparse.gates.qstart_indices[2] == -1);
  assert(sparse.gates.qtail_indices[0] == 0);
  assert(sparse.gates.qtail_indices[1] == 0);
  assert(sparse.gates.qtail_indices[2] == -1);
  std::istringstream empty_input("qreg q[3];\n");
  Circuit empty = read_circuit(empty_input);
  assert(empty.num_gates == 0 && empty.gate_capacity == 2 * empty.num_qubits);
  assert(reinterpret_cast<unsigned char *>(empty.gates.xz_carry +
                                           empty.num_qubits) ==
         empty.storage.get() + empty.bytes());
  for (int q = 0; q < empty.num_qubits; ++q)
    assert(empty.gates.qstart_indices[q] == -1 &&
           empty.gates.qtail_indices[q] == -1 && empty.gates.xz_carry[q] == NO);
  assert(c.gates.qubit_0[1] == 2 && c.gates.qubit_1[1] == 1);
  assert(c.gates.next_idx[0][0] == 1);
  assert(c.gates.prev_idx[1][1] == 0);
  assert(c.gates.next_idx[0][1] == 2);
  assert(c.gates.prev_idx[0][2] == 1);
  assert(c.gates.next_idx[1][0] == -1);
  assert(std::abs(c.gates.angle_pi[0][2] + 0.25f) < 1e-6f);
  assert(c.gates.angle_pi[1][2] == 0);
  assert(c.gates.angle_pi[0][3] == 0 && c.gates.angle_pi[1][3] == 0.5f);
  for (int i = 0; i < 2; ++i)
    assert(c.gates.angle_pi[0][i] == 0 && c.gates.angle_pi[1][i] == 0);

  std::istringstream mixed("qreg q[1];\nrz(pi/2 + 0.125) q[0];\n"
                           "rz((pi - 0.5)/2) q[0];\nrz(2*(pi + 0.25)) q[0];\n"
                           "rz(π/4) q[0];\nrz(pi*pi) q[0];\nrz(1/pi) q[0];\n"
                           "rz(0) q[0];\n");
  Circuit angles = read_circuit(mixed);
  const double coefficients[] = {0.5, 0.5, 2, 0.25, 0, 0, 0};
  const double remainders[] = {
      0.125,
      -0.25,
      0.5,
      0,
      3.14159265358979323846 * 3.14159265358979323846,
      1 / 3.14159265358979323846,
      0};
  for (int i = 0; i < angles.num_gates; ++i) {
    assert(angles.gates.angle_pi[0][i] == coefficients[i]);
    assert(angles.gates.angle_pi[1][i] == remainders[i]);
  }
  std::ostringstream mixed_output;
  write_circuit(mixed_output, angles);
  std::istringstream mixed_encoded(mixed_output.str());
  Circuit mixed_copy = read_circuit(mixed_encoded);
  assert(mixed_copy.num_gates == angles.num_gates);
  for (int i = 0; i < angles.num_gates; ++i)
    for (int component = 0; component < 2; ++component)
      assert(mixed_copy.gates.angle_pi[component][i] ==
             angles.gates.angle_pi[component][i]);

  // Both parser storage and decimal output must preserve more than float's
  // precision. A tiny remainder must not disappear on upload or serialization.
  std::istringstream precise_input(
      "qreg q[1];\nrz(0.12345678901234567*pi-0.9876543210987654) q[0];\n"
      "rz(1e-100) q[0];\nrz(0.50000001*pi) q[0];\n");
  Circuit precise = read_circuit(precise_input);
  assert(precise.gates.angle_pi[0][0] == 0.12345678901234567);
  assert(precise.gates.angle_pi[1][0] == -0.9876543210987654);
  assert(precise.gates.angle_pi[1][1] == 1e-100);
  assert(precise.gates.angle_pi[0][2] == 0.50000001);
  std::ostringstream precise_output;
  precise_output << std::fixed; // The writer must select round-trippable formatting.
  write_circuit(precise_output, precise);
  std::istringstream precise_encoded(precise_output.str());
  Circuit precise_copy = read_circuit(precise_encoded);
  for (int i = 0; i < precise.num_gates; ++i)
    for (int component = 0; component < 2; ++component)
      assert(precise_copy.gates.angle_pi[component][i] ==
             precise.gates.angle_pi[component][i]);
  // An odd capacity must not misalign either double array. Also exercise
  // rebasing and copying the wider angle arrays during capacity growth.
  auto aligned_angles = [](const Circuit &circuit) {
    for (int component = 0; component < 2; ++component)
      assert(reinterpret_cast<std::uintptr_t>(circuit.gates.angle_pi[component]) %
                 alignof(double) == 0);
    assert(reinterpret_cast<unsigned char *>(circuit.gates.xz_carry +
                                             circuit.num_qubits) ==
           circuit.storage.get() + circuit.bytes());
  };
  aligned_angles(precise);
  precise.reserve_gate_capacity(precise.gate_capacity + 1);
  aligned_angles(precise);
  for (int i = 0; i < precise.num_gates; ++i)
    for (int component = 0; component < 2; ++component)
      assert(precise.gates.angle_pi[component][i] ==
             precise_copy.gates.angle_pi[component][i]);
  std::cout << "PASS: double angle precision, serialization, aligned capacity growth\n";
  for (const char *bad :
       {"qreg a[1];\nh missing[0];\n", "qreg a[1];\nh a[1];\n",
        "qreg a[1];\nrz(pi/0) a[0];\n", "qreg a[1];\ny a[0];\n",
        "qreg a[1];\nh a[0] junk;\n", "qreg a[1];\nh a[0], a[0];\n",
        "qreg a[1];\nh(pi) a[0];\n", "qreg a[2];\ncx a[0], a[1], a[0];\n",
        "qreg a[1];\nh a[0]\n"}) {
    bool rejected = false;
    try {
      std::istringstream stream(bad);
      auto unused = read_circuit(stream);
    } catch (const std::exception &) {
      rejected = true;
    }
    assert(rejected);
  }
  std::cout << "PASS: parser, angle components, mixed-angle round trip, "
               "invalid input\n";
  for (int arg = 1; arg < argc; ++arg) {
    std::ifstream file(argv[arg]);
    Circuit original = read_circuit(file);
    std::ostringstream output;
    write_circuit(output, original);
    std::istringstream encoded(output.str());
    Circuit copy = read_circuit(encoded);
    assert(copy.num_gates == original.num_gates);
    assert(copy.num_qubits == original.num_qubits);
    for (int q = 0; q < copy.num_qubits; ++q)
      assert(copy.gates.qstart_indices[q] == original.gates.qstart_indices[q] &&
             copy.gates.qtail_indices[q] == original.gates.qtail_indices[q]);
    for (int i = 0; i < copy.num_gates; ++i) {
      assert(copy.gates.gate_type[i] == original.gates.gate_type[i]);
      for (int component = 0; component < 2; ++component)
        assert(copy.gates.angle_pi[component][i] ==
               original.gates.angle_pi[component][i]);
      for (int operand = 0; operand < 2; ++operand) {
        assert(copy.gates.next_idx[operand][i] ==
               original.gates.next_idx[operand][i]);
        assert(copy.gates.prev_idx[operand][i] ==
               original.gates.prev_idx[operand][i]);
      }
    }
    std::cout << "PASS: round trip " << argv[arg] << '\n';
  }
  std::cout << "All QASM tests passed (" << argc - 1 << " benchmark files).\n";
}
