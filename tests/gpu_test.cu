#include "optimizer.h"
#include "qasm.h"
#include <cuda_runtime.h>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <initializer_list>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

static void check(cudaError_t status) {
  if (status != cudaSuccess)
    throw std::runtime_error(cudaGetErrorString(status));
}

static void require(bool condition, const std::string &message) {
  if (!condition) throw std::runtime_error(message);
}

struct TestCase {
  const char *name;
  const char *input;
  const char *expected;
};

// Expected circuits describe the surviving gates after one optimizer pass.
static const TestCase cases[] = {
    {"empty circuit", "", ""},
    {"single gate", "h q[0];\n", "h q[0];\n"},
    {"HH partner at nonzero index", "x q[1];\nh q[0];\nh q[0];\n",
     "x q[1];\n"},
    {"XX partner at nonzero index", "h q[1];\nx q[0];\nx q[0];\n",
     "h q[1];\n"},
    {"two-gate RZ merge", "rz(pi/4) q[0];\nrz(0.125) q[0];\n",
     "rz(pi/4+0.125) q[0];\n"},
    {"CNOT partner at nonzero index", "x q[1];\ncx q[0],q[1];\ncx q[0],q[1];\n",
     "x q[1];\n"},
    {"RZ merge stays on parity-block target",
     "rz(pi/4+0.125) q[1];\ncx q[0],q[1];\nrz(0.7) q[1];\ncx q[0],q[1];\nrz(pi/4) q[1];\n",
     "rz(pi/2+0.125) q[1];\ncx q[0],q[1];\nrz(0.7) q[1];\ncx q[0],q[1];\n"},
    {"positive HP", "h q[0];\nrz(pi/2) q[0];\nh q[0];\n",
     "rz(-pi/2) q[0];\nh q[0];\nrz(-pi/2) q[0];\n"},
    {"negative HP", "h q[0];\nrz(-pi/2) q[0];\nh q[0];\n",
     "rz(pi/2) q[0];\nh q[0];\nrz(pi/2) q[0];\n"},
    {"mixed angle is preserved", "h q[0];\nrz(pi/2+0.125) q[0];\nh q[0];\n",
     "h q[0];\nrz(pi/2+0.125) q[0];\nh q[0];\n"},
    {"numeric angle is preserved", "h q[0];\nrz(0.5) q[0];\nh q[0];\n",
     "h q[0];\nrz(0.5) q[0];\nh q[0];\n"},
    {"double angle survives upload and download",
     "h q[0];\nrz(0.12345678901234567*pi-0.9876543210987654) q[0];\nh q[0];\n",
     "h q[0];\nrz(0.12345678901234567*pi-0.9876543210987654) q[0];\nh q[0];\n"},
    {"near phase gate must not become exact pi/2",
     "h q[0];\nrz(0.50000001*pi) q[0];\nh q[0];\n",
     "h q[0];\nrz(0.50000001*pi) q[0];\nh q[0];\n"},
    {"double RZ accumulation",
     "rz(0.12345678901234567*pi+0.9876543210987654) q[0];\n"
     "rz(0.000000000123456789*pi+0.000000000987654321) q[0];\n",
     "rz((0.12345678901234567+0.000000000123456789)*pi+"
     "(0.9876543210987654+0.000000000987654321)) q[0];\n"},
    {"HPC", "h q[1];\nrz(pi/2) q[1];\ncx q[0], q[1];\nrz(-pi/2) q[1];\nh q[1];\n",
     "rz(-pi/2) q[1];\ncx q[0], q[1];\nrz(pi/2) q[1];\n"},
    {"HCNOT", "h q[0];\nh q[1];\ncx q[0], q[1];\nh q[0];\nh q[1];\n",
     "cx q[1], q[0];\n"},
};

static Circuit parse(const char *body) {
  std::istringstream input(std::string("qreg q[2];\n") + body);
  return read_circuit(input);
}

static Circuit read_file(const std::filesystem::path &path) {
  std::ifstream input(path);
  require(input.is_open(), "Cannot open " + path.string());
  return read_circuit(input);
}

static void equal(const Circuit &actual, const Circuit &expected) {
  require(actual.num_gates == expected.num_gates, "gate count differs");
  require(actual.num_qubits == expected.num_qubits, "qubit count differs");
  for (int q = 0; q < actual.num_qubits; ++q)
    require(actual.gates.qstart_indices[q] == expected.gates.qstart_indices[q] &&
                actual.gates.qtail_indices[q] == expected.gates.qtail_indices[q],
            "wire boundary differs");
  for (int i = 0; i < actual.num_gates; ++i) {
    require(actual.gates.gate_type[i] == expected.gates.gate_type[i], "gate type differs");
    require(actual.gates.qubit_0[i] == expected.gates.qubit_0[i] &&
            actual.gates.qubit_1[i] == expected.gates.qubit_1[i], "operands differ");
    for (int component = 0; component < 2; ++component) {
      require(actual.gates.angle_pi[component][i] == expected.gates.angle_pi[component][i],
              "angle component differs");
      require(actual.gates.next_idx[component][i] == expected.gates.next_idx[component][i] &&
              actual.gates.prev_idx[component][i] == expected.gates.prev_idx[component][i],
              "wire links differ");
    }
  }
}

// Check original array indices directly; serialization would hide broken links.
static void check_live_links(const Circuit &circuit) {
  for (int q = 0; q < circuit.num_qubits; ++q) {
    int prev = -1;
    int prev_operand = 0;
    for (int i = 0; i < circuit.num_gates; ++i) {
      if (circuit.gates.gate_type[i] == TOMBSTONE) continue;
      int operand = circuit.gates.qubit_0[i] == q ? 0 :
                    circuit.gates.qubit_1[i] == q ? 1 : -1;
      if (operand == -1) continue;
      require(circuit.gates.prev_idx[operand][i] == prev, "live previous link differs");
      if (prev == -1) {
        require(circuit.gates.qstart_indices[q] == i, "live wire start differs");
      } else {
        require(circuit.gates.next_idx[prev_operand][prev] == i, "live next link differs");
      }
      prev = i;
      prev_operand = operand;
    }
    if (prev == -1) {
      require(circuit.gates.qstart_indices[q] == -1, "empty wire start differs");
      require(circuit.gates.qtail_indices[q] == -1, "empty wire tail differs");
    } else {
      require(circuit.gates.next_idx[prev_operand][prev] == -1, "wire tail differs");
      require(circuit.gates.qtail_indices[q] == prev, "wire tail index differs");
    }
  }
}

int main(int argc, char **argv) {
  try {
    int count = 0;
    const auto status = cudaGetDeviceCount(&count);
    if (status == cudaErrorNoDevice || (status == cudaSuccess && count == 0)) {
      std::cout << "SKIP: no CUDA devices available\n";
      return 0;
    }
    check(status);
    std::cout << "CUDA devices available: " << count << std::endl;
    std::vector<std::string> baseline;
    for (int device = 0; device < count; ++device) {
      check(cudaSetDevice(device));
      cudaDeviceProp properties{};
      check(cudaGetDeviceProperties(&properties, device));
      std::cout << "GPU " << device << ": " << properties.name << std::endl;
      int index = 0;
      auto run_test = [&](const std::string &name, Circuit circuit,
                          const Circuit &original, const Circuit &expected) {
        std::cout << "  TEST: " << name << std::endl;
        // Destroy the optimizer before switching devices so all frees use
        // the device that owns its allocations.
        {
          CudaOptimizer optimizer;
          equal(circuit, original);
          optimizer.light_pass(circuit, false);
        }
        check_live_links(circuit);
        std::ostringstream output;
        write_circuit(output, circuit);
        std::istringstream encoded(output.str());
        Circuit result = read_circuit(encoded);
        equal(result, expected);
        if (device == 0) baseline.push_back(output.str());
        else require(output.str() == baseline[index], "results differ between GPUs");
        ++index;
        std::cout << "  PASS: " << name << std::endl;
      };
      for (const auto &test : cases) {
        run_test(test.name, parse(test.input), parse(test.input), parse(test.expected));
      }
      auto test_unlink = [&](const char *name, const char *body,
                             std::initializer_list<int> removed, const char *expected) {
        auto tombstoned = [&]() {
          Circuit circuit = parse(body);
          for (int i : removed) circuit.gates.gate_type[i] = TOMBSTONE;
          return circuit;
        };
        run_test(name, tombstoned(), tombstoned(), parse(expected));
      };
      test_unlink("entire wire deleted", "x q[0];\nx q[0];\n", {0, 1}, "");
      test_unlink("deleted head and tail", "x q[1];\ncx q[0],q[1];\nx q[1];\n",
                  {0, 2}, "cx q[0],q[1];\n");
      test_unlink("deleted CNOT chain", "x q[0];\ncx q[0],q[1];\ncx q[1],q[0];\nx q[1];\n",
                  // Per-gate mode propagates q[0]'s X past the stale deleted
                  // tail and appends it after q[1]'s already-terminal X.
                  {1, 2}, "x q[1];\nx q[0];\n");
      for (int arg = 1; arg < argc; ++arg) {
        const std::filesystem::path path(argv[arg]);
        const auto expected_path = path.parent_path() / "expected" / path.filename();
        run_test(path.string(), read_file(path), read_file(path), read_file(expected_path));
      }
    }
    if (count < 2)
      std::cout << "SKIP: cross-device comparison requires at least two GPUs\n";
    std::cout << "All GPU tests passed on " << count << " device(s).\n";
  } catch (const std::exception &error) {
    std::cerr << "FAIL: " << error.what() << '\n';
    return 1;
  }
}
