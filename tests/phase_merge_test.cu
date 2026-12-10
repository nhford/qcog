// Include production kernels directly, as in commutation_test.cu. Do not link
// optimizer.cu separately. The isolated tests assume X propagation is complete.
#include "../src/optimizer.cu"
#include "qasm.h"

#include <algorithm>
#include <complex>
#include <cstring>
#include <iostream>
#include <iterator>
#include <map>
#include <numeric>
#include <set>
#include <sstream>
#include <string>

using Groups = std::vector<std::vector<int>>;
using Complex = std::complex<double>;

static void require(bool condition, const std::string &message) {
  if (!condition)
    throw std::runtime_error(message);
}

static Circuit parse(int qubits, const std::string &body) {
  std::istringstream input("qreg q[" + std::to_string(qubits) + "];\n" + body);
  return read_circuit(input);
}

static Circuit clone(const Circuit &c) {
  Circuit result(c.gate_capacity - 2 * c.num_qubits, c.num_qubits);
  result.num_gates = c.num_gates;
  std::memcpy(result.storage.get(), c.storage.get(), c.bytes());
  return result;
}

// Exact symbolic parity expressions, with no random hashes or fixed bit width.
// Each H introduces an independent input. X gates must already be at outputs.
static Groups reference_groups(const Circuit &c) {
  std::vector<std::set<int>> wires(c.num_qubits);
  int fresh = c.num_qubits;
  for (int q = 0; q < c.num_qubits; ++q)
    wires[q].insert(q);
  std::map<std::set<int>, std::vector<int>> groups;
  for (int g = 0; g < c.num_gates; ++g) {
    const int q = c.gates.qubit_0[g];
    switch (c.gates.gate_type[g]) {
    case CNOT: {
      const int target = c.gates.qubit_1[g];
      std::set<int> parity;
      std::set_symmetric_difference(wires[q].begin(), wires[q].end(),
                                    wires[target].begin(), wires[target].end(),
                                    std::inserter(parity, parity.end()));
      wires[target] = std::move(parity);
      break;
    }
    case HADAMARD:
      wires[q] = {fresh++};
      break;
    case RZ:
      groups[wires[q]].push_back(g);
      break;
    default:
      break;
    }
  }
  Groups result;
  for (const auto &entry : groups)
    if (entry.second.size() > 1)
      result.push_back(entry.second);
  std::sort(result.begin(), result.end());
  return result;
}

// Decode the public representation and validate its contract independently of
// unordered_map iteration order, including the trailing sentinel and filtering.
static Groups decode(const Circuit &c, const std::vector<int> &indices,
                     const std::vector<int> &offsets) {
  require(!offsets.empty() && offsets.front() == 0, "missing initial offset");
  require(offsets.back() == static_cast<int>(indices.size()), "bad end offset");
  std::set<int> seen;
  Groups result;
  for (std::size_t g = 0; g + 1 < offsets.size(); ++g) {
    const int begin = offsets[g], end = offsets[g + 1];
    require(begin >= 0 && end <= static_cast<int>(indices.size()) &&
                end - begin > 1,
            "invalid range or unfiltered singleton");
    std::vector<int> group;
    for (int p = begin; p < end; ++p) {
      int index = indices[p];
      require(index >= 0 && index < c.num_gates, "gate index out of bounds");
      require(c.gates.gate_type[index] == RZ, "non-RZ gate included");
      require(seen.insert(index).second, "gate occurs in multiple groups");
      require(group.empty() || group.back() < index,
              "group not in execution order");
      group.push_back(index);
    }
    result.push_back(std::move(group));
  }
  std::sort(result.begin(), result.end());
  return result;
}

struct DeviceCircuit {
  unsigned char *storage = nullptr;
  CircuitView *view = nullptr;
  explicit DeviceCircuit(const Circuit &c) {
    check(cudaMalloc(&storage, c.bytes()));
    check(cudaMemcpy(storage, c.storage.get(), c.bytes(),
                     cudaMemcpyHostToDevice));
    const auto host_view = circuit_view(storage, c.gate_capacity, c.num_qubits);
    check(cudaMalloc(&view, sizeof(CircuitView)));
    check(cudaMemcpy(view, &host_view, sizeof(host_view),
                     cudaMemcpyHostToDevice));
  }
  ~DeviceCircuit() {
    cudaFree(view);
    cudaFree(storage);
  }
  DeviceCircuit(const DeviceCircuit &) = delete;
  DeviceCircuit &operator=(const DeviceCircuit &) = delete;
};

static void check_links(const Circuit &c) {
  for (int q = 0; q < c.num_qubits; ++q) {
    int previous = -1, previous_operand = 0;
    for (int g = 0; g < c.num_gates; ++g) {
      if (c.gates.gate_type[g] == TOMBSTONE)
        continue;
      const int operand = c.gates.qubit_0[g] == q   ? 0
                          : c.gates.qubit_1[g] == q ? 1
                                                    : -1;
      if (operand < 0)
        continue;
      require(c.gates.prev_idx[operand][g] == previous,
              "incorrect previous link");
      if (previous < 0)
        require(c.gates.qstart_indices[q] == g, "incorrect wire start");
      else
        require(c.gates.next_idx[previous_operand][previous] == g,
                "incorrect next link");
      previous = g;
      previous_operand = operand;
    }
    if (previous < 0)
      require(c.gates.qstart_indices[q] == -1, "empty wire has a start");
    else
      require(c.gates.next_idx[previous_operand][previous] == -1,
              "incorrect wire end");
  }
}

// Full state-vector simulation, independent of parity labels. Comparing all
// basis states with one common global phase checks the complete linear
// operator.
static std::vector<Complex> simulate(const Circuit &c, int basis) {
  std::vector<Complex> state(1 << c.num_qubits);
  state[basis] = 1;
  for (int g = 0; g < c.num_gates; ++g) {
    GATE type = c.gates.gate_type[g];
    if (type == TOMBSTONE)
      continue;
    const int bit = 1 << c.gates.qubit_0[g];
    if (type == RZ) {
      const double angle =
          c.gates.angle_pi[0][g] * std::acos(-1.0) + c.gates.angle_pi[1][g];
      for (int i = 0; i < static_cast<int>(state.size()); ++i)
        state[i] *= std::exp(Complex(0, (i & bit ? 0.5 : -0.5) * angle));
    } else if (type == CNOT) {
      const int target = 1 << c.gates.qubit_1[g];
      for (int i = 0; i < static_cast<int>(state.size()); ++i)
        if ((i & bit) && !(i & target))
          std::swap(state[i], state[i | target]);
    } else {
      for (int i = 0; i < static_cast<int>(state.size()); ++i) {
        if (i & bit)
          continue;
        Complex a = state[i], b = state[i | bit];
        state[i] = type == HADAMARD ? (a + b) / std::sqrt(2.0) : b;
        state[i | bit] = type == HADAMARD ? (a - b) / std::sqrt(2.0) : a;
      }
    }
  }
  return state;
}

static void check_equivalent(const Circuit &a, const Circuit &b) {
  Complex phase = 1;
  bool found = false;
  for (int basis = 0; basis < (1 << a.num_qubits); ++basis) {
    const auto av = simulate(a, basis), bv = simulate(b, basis);
    for (std::size_t i = 0; i < av.size(); ++i) {
      if (!found && std::abs(av[i]) > 1e-7 && std::abs(bv[i]) > 1e-7) {
        phase = av[i] / bv[i];
        found = true;
      }
      require(std::abs(av[i] - phase * bv[i]) < 2e-5,
              "merge changes the circuit operator (basis " +
                  std::to_string(basis) + ")");
    }
  }
  require(found && std::abs(std::abs(phase) - 1) < 2e-5,
          "invalid global phase");
}

static void run_phase(Circuit &input, int threads, int expected_count = -1) {
  auto original = clone(input);
  const auto expected_groups = reference_groups(input);
  if (expected_count >= 0)
    require(static_cast<int>(expected_groups.size()) == expected_count,
            "bad test fixture");
  auto [indices, offsets] = CudaOptimizer::label_rz(input);
  require(decode(input, indices, offsets) == expected_groups,
          "incorrect parity groups");
  auto expected = clone(input);
  for (const auto &group : expected_groups) {
    for (std::size_t j = 1; j < group.size(); ++j) {
      for (int component = 0; component < 2; ++component)
        expected.gates.angle_pi[component][group.front()] +=
            original.gates.angle_pi[component][group[j]];
      expected.gates.gate_type[group[j]] = TOMBSTONE;
    }
  }

  DeviceCircuit d(input);
  thrust::device_vector<int> device_indices(indices.begin(), indices.end());
  thrust::device_vector<int> device_offsets(offsets.begin(), offsets.end());
  int count = static_cast<int>(offsets.size()) - 1;
  // Deliberately launch an extra block: exercise idx >= N, even when N == 0.
  rz_merge<<<count / threads + 1, threads>>>(
      count, d.view, thrust::raw_pointer_cast(device_indices.data()),
      thrust::raw_pointer_cast(device_offsets.data()));
  check(cudaGetLastError());
  relink<<<(input.num_qubits + threads - 1) / threads, threads>>>(
      input.num_gates, input.num_qubits, *d.view);
  check(cudaGetLastError());
  check(cudaDeviceSynchronize());
  check(cudaMemcpy(input.storage.get(), d.storage, input.bytes(),
                   cudaMemcpyDeviceToHost));

  for (int g = 0; g < input.num_gates; ++g) {
    require(input.gates.gate_type[g] == expected.gates.gate_type[g],
            "incorrect tombstone at gate " + std::to_string(g));
    require(input.gates.qubit_0[g] == original.gates.qubit_0[g] &&
                input.gates.qubit_1[g] == original.gates.qubit_1[g],
            "operands changed");
    for (int component = 0; component < 2; ++component)
      require(std::abs(input.gates.angle_pi[component][g] -
                       expected.gates.angle_pi[component][g]) < 1e-12,
              "wrong angle component at gate " + std::to_string(g));
  }
  check_links(input);
  // Sparse samples keep the large-qubit launch-boundary tests inexpensive.
  if (input.num_qubits <= 4)
    check_equivalent(original, input);
  const auto again = CudaOptimizer::label_rz(input);
  require(again.first.empty() && again.second == std::vector<int>{0},
          "second labeling still finds mergeable groups");
}

struct Fixture {
  const char *name;
  int qubits;
  const char *body;
  int groups;
};
static const Fixture fixtures[] = {
    {"empty", 3, "", 0},
    {"more qubits than gates", 9, "rz(0.25) q[8];\n", 0},
    {"only singleton groups", 3,
     "rz(0.25) q[0];\nrz(0.5) q[1];\nrz(0.75) q[2];\n", 0},
    {"no rotations", 3, "h q[0];\ncx q[0],q[1];\nh q[2];\n", 0},
    {"mixed angle components", 1,
     "rz(pi/4+0.125) q[0];\nrz(-pi/8+0.25) q[0];\nrz(0.5) q[0];\n", 1},
    {"double precision accumulation", 1,
     "rz(1) q[0];\nrz(1e-9) q[0];\nrz(-1) q[0];\n", 1},
    {"exact cancellation", 1, "rz(pi/4+0.125) q[0];\nrz(-pi/4-0.125) q[0];\n",
     1},
    {"zero and full turns", 1, "rz(0) q[0];\nrz(2*pi) q[0];\nrz(-4*pi) q[0];\n",
     1},
    {"independent wires interleaved", 3,
     "rz(0.125) q[2];\nrz(0.25) q[0];\nrz(0.5) q[2];\nrz(0.75) "
     "q[1];\nrz(0.125) q[0];\n",
     2},
    {"control label unchanged", 2,
     "rz(0.125) q[0];\ncx q[0],q[1];\nrz(0.25) q[0];\n", 1},
    {"target label changes", 2,
     "rz(0.125) q[1];\ncx q[0],q[1];\nrz(0.25) q[1];\n", 0},
    {"target parity restored", 2,
     "rz(0.125) q[1];\ncx q[0],q[1];\nrz(0.25) q[1];\ncx q[0],q[1];\nrz(0.5) "
     "q[1];\n",
     1},
    {"Hadamard boundary", 1, "rz(0.125) q[0];\nh q[0];\nrz(0.25) q[0];\n", 0},
    {"conservative double H boundary", 1,
     "rz(0.125) q[0];\nh q[0];\nh q[0];\nrz(0.25) q[0];\n", 0},
    {"unrelated Hadamard", 2, "rz(0.125) q[0];\nh q[1];\nrz(0.25) q[0];\n", 1},
    {"fresh parity reused after H", 2,
     "h q[0];\ncx q[0],q[1];\nrz(0.125) q[1];\nrz(0.25) q[1];\n", 1},
    {"parity migrates to another wire", 2,
     "rz(0.125) q[0];\ncx q[0],q[1];\ncx q[1],q[0];\ncx q[0],q[1];\nrz(0.25) "
     "q[1];\n",
     1},
    {"terminal X gates", 2,
     "rz(0.125) q[0];\ncx q[0],q[1];\nrz(0.25) q[0];\nx q[0];\nx q[1];\n", 1},
};

static std::string rz(int q, const std::string &angle = "0.125") {
  return "rz(" + angle + ") q[" + std::to_string(q) + "];\n";
}
static std::string cx(int c, int t) {
  return "cx q[" + std::to_string(c) + "],q[" + std::to_string(t) + "];\n";
}
static std::string h(int q) { return "h q[" + std::to_string(q) + "];\n"; }
static std::string probes(int qubits) {
  std::string result;
  for (int q = 0; q < qubits; ++q)
    result += rz(q, q % 2 ? "-pi/8+0.125" : "pi/4-0.25");
  return result;
}

int main(int argc, char **argv) {
  int passed = 0, failed = 0;
  const std::string mode = argc > 1 ? argv[1] : "--all";
  if (mode != "--all" && mode != "--phase-only" &&
      mode != "--integration-only") {
    std::cerr
        << "usage: phase_merge_test [--all|--phase-only|--integration-only]\n";
    return 2;
  }
  auto run = [&](const std::string &name, auto fn) {
    try {
      fn();
      ++passed;
    } catch (const std::exception &e) {
      ++failed;
      std::cerr << "FAIL " << name << ": " << e.what() << '\n';
    }
  };
  auto test = [&](const std::string &name, int qubits, const std::string &body,
                  int threads = 128, int expected_count = -1) {
    run(name, [&] {
      auto c = parse(qubits, body);
      try {
        run_phase(c, threads, expected_count);
      } catch (...) {
        std::cerr << "Reproducer (" << qubits << " qubits):\n" << body;
        throw;
      }
    });
  };
  try {
    int devices = 0;
    check(cudaGetDeviceCount(&devices));
    require(devices > 0, "CUDA device required; tests were not run");
    if (mode != "--integration-only") {
      for (int threads : {1, 32, 127, 256})
        for (const auto &f : fixtures)
          test(std::string(f.name) + " / threads=" + std::to_string(threads),
               f.qubits, f.body, threads, f.groups);

      // Every two-wire word through length four over both CNOT directions,
      // H on either wire, and RZ on either wire; probes expose parity changes.
      const std::vector<std::string> alphabet = {cx(0, 1), cx(1, 0), h(0),
                                                 h(1),     rz(0),    rz(1)};
      int combinations = 1;
      for (int length = 0; length <= 4; ++length) {
        for (int word = 0; word < combinations; ++word) {
          std::string body = probes(2);
          int code = word;
          for (int p = 0; p < length; ++p) {
            body += alphabet[code % alphabet.size()];
            code /= alphabet.size();
          }
          test("exhaustive two-wire / " + std::to_string(length) + "/" +
                   std::to_string(word),
               2, body + probes(2));
        }
        combinations *= static_cast<int>(alphabet.size());
      }

      // All directed three-wire CNOT words through length three: shared
      // controls/targets, reversed operands, chains, and parity restoration.
      std::vector<std::string> cnots;
      for (int c = 0; c < 3; ++c)
        for (int t = 0; t < 3; ++t)
          if (c != t)
            cnots.push_back(cx(c, t));
      combinations = 1;
      for (int length = 0; length <= 3; ++length) {
        for (int word = 0; word < combinations; ++word) {
          std::string body = probes(3);
          int code = word;
          for (int p = 0; p < length; ++p) {
            body += cnots[code % cnots.size()] + probes(3);
            code /= cnots.size();
          }
          test("directed CNOT word / " + std::to_string(length) + "/" +
                   std::to_string(word),
               3, body);
        }
        combinations *= static_cast<int>(cnots.size());
      }

      // Every ordering of an interacting H/CNOT/RZ collection (6! cases).
      std::vector<int> permutation{0, 1, 2, 3, 4, 5};
      const std::vector<std::string> operations = {cx(0, 1), cx(1, 2), h(0),
                                                   h(2),     rz(0),    rz(2)};
      int id = 0;
      do {
        std::string body = probes(3);
        for (int op : permutation)
          body += operations[op];
        test("mixed gate permutation / " + std::to_string(id++), 3,
             body + probes(3));
      } while (std::next_permutation(permutation.begin(), permutation.end()));

      // Four-wire relabelings cover disjoint CNOTs as well as both chain
      // orders.
      std::vector<int> wires{0, 1, 2, 3};
      do {
        std::string block = cx(wires[0], wires[1]) + cx(wires[2], wires[3]) +
                            cx(wires[1], wires[2]);
        std::string inverse = cx(wires[1], wires[2]) + cx(wires[2], wires[3]) +
                              cx(wires[0], wires[1]);
        test("four-wire relabel / " + std::to_string(id++), 4,
             probes(4) + block + probes(4) + inverse + probes(4));
      } while (std::next_permutation(wires.begin(), wires.end()));

      std::mt19937 random(618);
      for (int trial = 0; trial < 200; ++trial) {
        std::string body;
        for (int g = 0; g < 20 + trial % 61; ++g) {
          int q = random() % 3;
          switch (random() % 5) {
          case 0:
            body += h(q);
            break;
          case 1:
            body += cx(q, (q + 1 + random() % 2) % 3);
            break;
          default:
            body += rz(q, random() % 2 ? "-pi/8+0.0625" : "pi/4-0.125");
            break;
          }
        }
        if (trial % 2)
          body += "x q[0];\nx q[2];\n";
        test("seeded mixed circuit / " + std::to_string(trial), 3, body);
      }

      for (int count : {0, 1, 31, 32, 33, 127, 128, 129, 255, 256, 257, 1025}) {
        std::string body;
        for (int g = 0; g < count; ++g)
          body += h(0) + rz(0) + rz(0, "-0.0625");
        test("group launch boundary / " + std::to_string(count), 1, body, 128,
             count);
      }
      std::string long_group;
      for (int g = 0; g < 4097; ++g)
        long_group += rz(0, g % 2 ? "-0.125" : "0.125");
      test("4097 rotations in one group", 1, long_group, 128, 1);
      std::string singletons;
      for (int g = 0; g < 1025; ++g)
        singletons += h(0) + rz(0);
      test("1025 filtered singleton groups", 1, singletons, 128, 0);
      run("existing tombstones retain valid links", [&] {
        auto c = parse(
            3, "rz(0.125) q[2];\ncx q[0],q[2];\nh q[2];\nrz(0.25) q[2];\n");
        c.gates.gate_type[1] = TOMBSTONE;
        c.gates.gate_type[2] = TOMBSTONE;
        run_phase(c, 128, 1);
      });
      std::cout << "Phase merge: " << passed << " passed, " << failed
                << " failed.\n"
                << std::flush;
    }
    if (mode != "--phase-only") {
      run("empty circuit GPU storage round trip", [&] {
        Circuit c(0, 3);
        CudaOptimizer optimizer;
        optimizer.light_pass(c, false);
        for (int q = 0; q < c.num_qubits; ++q) {
          require(c.gates.xz_carry[q] == NO, "empty circuit carry not copied");
          require(c.gates.qstart_indices[q] == -1,
                  "empty wire start not copied");
        }
      });
      run("zero-dimension circuit", [&] {
        Circuit c(0, 0);
        CudaOptimizer optimizer;
        optimizer.light_pass(c, false);
      });
      // Run last: an upstream illegal GPU access poisons the CUDA context.
      run("full optimizer integration", [&] {
        auto c =
            parse(3, probes(3) + cx(0, 1) + probes(3) + cx(0, 1) + probes(3));
        auto original = clone(c);
        CudaOptimizer optimizer;
        optimizer.light_pass(c, false);
        check_links(c);
        check_equivalent(original, c);
      });
    }
    std::cout << "Total: " << passed << " passed, " << failed << " failed.\n";
    return failed ? 1 : 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
}
