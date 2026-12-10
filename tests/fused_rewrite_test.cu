// Exercise the production matcher and compare full schedules on the GPU.
#include "../src/optimizer.cu"
#include "qasm.h"
#include <algorithm>
#include <cmath>
#include <complex>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>

static void require(bool condition, const std::string &message) {
  if (!condition) throw std::runtime_error(message);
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

// Independent full-state simulation: compare every basis input with one common
// global phase, so relative phases between inputs cannot be discarded.
using Complex = std::complex<double>;
static std::vector<Complex> simulate(const Circuit &c, int basis) {
  std::vector<Complex> state(1 << c.num_qubits);
  state[basis] = 1;
  for (int g = 0; g < c.num_gates; ++g) {
    GATE type = c.gates.gate_type[g];
    if (type == TOMBSTONE) continue;
    const int bit = 1 << c.gates.qubit_0[g];
    if (type == RZ) {
      const double theta = c.gates.angle_pi[0][g] * std::acos(-1.0) +
                           c.gates.angle_pi[1][g];
      for (int i = 0; i < static_cast<int>(state.size()); ++i)
        state[i] *= std::exp(Complex(0, (i & bit ? 0.5 : -0.5) * theta));
    } else if (type == CNOT) {
      const int target = 1 << c.gates.qubit_1[g];
      for (int i = 0; i < static_cast<int>(state.size()); ++i)
        if ((i & bit) && !(i & target)) std::swap(state[i], state[i | target]);
    } else {
      for (int i = 0; i < static_cast<int>(state.size()); ++i) {
        if (i & bit) continue;
        Complex a = state[i], b = state[i | bit];
        state[i] = type == HADAMARD ? (a + b) / std::sqrt(2.0) : b;
        state[i | bit] = type == HADAMARD ? (a - b) / std::sqrt(2.0) : a;
      }
    }
  }
  return state;
}

static void equivalent(const Circuit &a, const Circuit &b, double tolerance = 2e-6) {
  require(a.num_qubits == b.num_qubits, "qubit count changed");
  Complex phase = 1;
  bool found = false;
  for (int basis = 0; basis < (1 << a.num_qubits); ++basis) {
    auto av = simulate(a, basis), bv = simulate(b, basis);
    for (std::size_t i = 0; i < av.size(); ++i) {
      if (!found && std::abs(av[i]) > 1e-7 && std::abs(bv[i]) > 1e-7) {
        phase = av[i] / bv[i];
        found = true;
      }
      require(std::abs(av[i] - phase * bv[i]) < tolerance,
              "operator differs on basis " + std::to_string(basis));
    }
  }
  require(found && std::abs(std::abs(phase) - 1) < tolerance, "invalid global phase");
}

static void links(const Circuit &c) {
  for (int q = 0; q < c.num_qubits; ++q) {
    int previous = -1, previous_operand = 0;
    for (int g = 0; g < c.num_gates; ++g) {
      if (c.gates.gate_type[g] == TOMBSTONE) continue;
      int operand = c.gates.qubit_0[g] == q ? 0 : c.gates.qubit_1[g] == q ? 1 : -1;
      if (operand < 0) continue;
      require(c.gates.prev_idx[operand][g] == previous, "bad previous link");
      if (previous < 0) require(c.gates.qstart_indices[q] == g, "bad wire start");
      else require(c.gates.next_idx[previous_operand][previous] == g, "bad next link");
      previous = g;
      previous_operand = operand;
    }
    require(c.gates.qtail_indices[q] == previous, "bad wire tail");
    if (previous < 0) require(c.gates.qstart_indices[q] == -1, "nonempty unused wire");
    else require(c.gates.next_idx[previous_operand][previous] == -1, "bad terminal link");
  }
}

static const char *mixed =
    "h q[0];\nh q[0];\nx q[1];\nx q[1];\n"
    "rz(pi/4) q[2];\nrz(pi/8) q[2];\n"
    "cx q[3],q[4];\ncx q[3],q[4];\n"
    "h q[5];\nrz(pi/2) q[5];\nh q[5];\n"
    "h q[6];\nrz(pi/2) q[6];\ncx q[7],q[6];\nrz(-pi/2) q[6];\nh q[6];\n"
    "h q[8];\nh q[9];\ncx q[8],q[9];\nh q[8];\nh q[9];\n";

// This bypasses the scheduler: one actual match launch must select all seven
// rewrite patterns, including all three Nam routine classes, simultaneously.
static void single_round(int threads) {
  auto c = parse(10, mixed), before = clone(c);
  struct Allocation {
    unsigned char *storage = nullptr;
    CircuitView *view = nullptr;
    ~Allocation() { cudaFree(view); cudaFree(storage); }
  } d;
  check(cudaMalloc(&d.storage, c.bytes()));
  check(cudaMemcpy(d.storage, c.storage.get(), c.bytes(), cudaMemcpyHostToDevice));
  auto view = circuit_view(d.storage, c.gate_capacity, c.num_qubits);
  check(cudaMalloc(&d.view, sizeof(view)));
  check(cudaMemcpy(d.view, &view, sizeof(view), cudaMemcpyHostToDevice));
  thrust::device_vector<int> owners(c.gate_capacity, INT_MAX);
  thrust::device_vector<int> selected(c.gate_capacity, NONE);
  thrust::device_vector<int> partners(c.gate_capacity, -1);
  thrust::device_vector<int> changed(1, 0);
  match<<<(c.num_gates + threads - 1) / threads, threads>>>(
      c.num_gates, *d.view, thrust::raw_pointer_cast(owners.data()),
      thrust::raw_pointer_cast(selected.data()),
      thrust::raw_pointer_cast(partners.data()), fused_local_stage,
      nullptr, c.gate_capacity, false);
  check(cudaGetLastError());
  std::vector<int> chosen(c.num_gates);
  check(cudaMemcpy(chosen.data(), thrust::raw_pointer_cast(selected.data()),
                   chosen.size() * sizeof(int), cudaMemcpyDeviceToHost));
  for (int pattern = HP_TOGGLE; pattern <= RZ_MERGE; ++pattern)
    require(std::count(chosen.begin(), chosen.end(), pattern) == 1,
            "one fused launch did not select pattern " + std::to_string(pattern));
  apply<<<(c.num_gates + threads - 1) / threads, threads>>>(
      c.num_gates, *d.view, thrust::raw_pointer_cast(selected.data()),
      thrust::raw_pointer_cast(partners.data()), thrust::raw_pointer_cast(changed.data()), false);
  check(cudaGetLastError());
  relink<<<(c.num_qubits + threads - 1) / threads, threads>>>(
      c.num_gates, c.num_qubits, *d.view);
  check(cudaGetLastError());
  check(cudaDeviceSynchronize());
  check(cudaMemcpy(c.storage.get(), d.storage, c.bytes(), cudaMemcpyDeviceToHost));
  int live = 0;
  for (int g = 0; g < c.num_gates; ++g) live += c.gates.gate_type[g] != TOMBSTONE;
  require(live == 8, "one mixed round should reduce 21 gates to 8");
  links(c);
  equivalent(before, c);
}

static void compare(const std::string &name, const Circuit &input, int threads,
                    int expected = -1) {
  auto separate = clone(input), fused = clone(input);
  CudaOptimizer baseline(threads), experiment(threads);
  auto light_report = baseline.light_pass(separate, false);
  auto fused_report = experiment.light_pass(fused, false, LocalRewriteMode::Fused);
  require(light_report.compaction_calls == 1 && fused_report.compaction_calls == 1,
          "both schedules must compact exactly once after convergence");
  equivalent(input, separate);
  equivalent(input, fused);
  equivalent(separate, fused);
  links(separate);
  links(fused);
  if (expected >= 0)
    require(separate.num_gates == expected && fused.num_gates == expected,
            "unexpected gate count for " + name);
  require(fused_report.stages.size() == static_cast<std::size_t>(5 * fused_report.rounds),
          "fused schedule must have five stages per round");
  for (std::size_t i = 0; i < fused_report.stages.size(); ++i) {
    int position = i % 5;
    int expected_stage = position == 0 ? 0 : position == 4 ? 4 : fused_local_stage;
    require(fused_report.stages[i].stage == expected_stage,
            "fused schedule must run NOT, three fused passes, then routine 4");
  }
  int local_light = 0, local_fused = 0;
  for (const auto &s : light_report.stages) local_light += s.stage >= 1 && s.stage <= 3;
  for (const auto &s : fused_report.stages) local_fused += s.stage == fused_local_stage;
  std::cout << "PASS " << name << " / threads=" << threads << ": " << input.num_gates
            << " -> Light=" << separate.num_gates << ", Fused=" << fused.num_gates
            << "; same count=" << (separate.num_gates == fused.num_gates ? "yes" : "no")
            << "; local sweeps=" << local_light << "/" << local_fused << '\n';
}

struct Fixture { const char *name; const char *body; int expected; };
static const Fixture fixtures[] = {
    {"empty", "", 0},
    {"overlapping HH", "h q[0];\nh q[0];\nh q[0];\n", 1},
    {"CNOT cancellation exposes HH", "h q[0];\ncx q[0],q[1];\ncx q[0],q[1];\nh q[0];\n", 0},
    {"Hadamard rewrite exposes RZ cancellation", "h q[0];\nrz(pi/2) q[0];\nh q[0];\nrz(pi/2) q[0];\n", 2},
    {"cross-class span conflict", "rz(pi/4) q[0];\ncx q[0],q[1];\ncx q[0],q[1];\nrz(pi/8) q[0];\n", 1},
    {"inverse RZ", "rz(pi/4) q[0];\nrz(-pi/4) q[0];\n", 0},
    {"blocked RZ", "rz(pi/4) q[0];\nh q[0];\nrz(pi/8) q[0];\n", 3},
    {"reversed CNOTs", "cx q[0],q[1];\ncx q[1],q[0];\n", 2},
    {"phase parity restored", "rz(pi/4) q[1];\ncx q[0],q[1];\nrz(pi/8) q[1];\ncx q[0],q[1];\nrz(pi/4) q[1];\n", 4},
};

int main() {
  int passed = 0, failed = 0;
  auto run = [&](const std::string &name, auto body) {
    try { body(); ++passed; }
    catch (const std::exception &e) { ++failed; std::cerr << "FAIL " << name << ": " << e.what() << '\n'; }
  };
  try {
    int count = 0;
    check(cudaGetDeviceCount(&count));
    require(count > 0, "CUDA GPU required");
    for (auto mode : {LocalRewriteMode::Separate, LocalRewriteMode::Fused}) {
      const std::string name = mode == LocalRewriteMode::Fused ? "fused" : "separate";
      run("double accumulation / " + name, [&] {
        auto input = parse(1, "rz(1) q[0];\nrz(1e-9) q[0];\nrz(-1) q[0];\n");
        auto result = clone(input);
        CudaOptimizer optimizer;
        optimizer.light_pass(result, false, mode);
        require(result.num_gates == 1 && result.gates.gate_type[0] == RZ,
                "small surviving rotation was lost");
        require(std::abs(result.gates.angle_pi[1][0] - 1e-9) < 1e-15,
                "rotation accumulation lost double precision");
        equivalent(input, result, 1e-12);
        links(result);
      });
      run("near phase angle / " + name, [&] {
        auto input = parse(1, "h q[0];\nrz(0.50000001*pi) q[0];\nh q[0];\n");
        auto result = clone(input);
        CudaOptimizer optimizer;
        optimizer.light_pass(result, false, mode);
        require(result.num_gates == 3 && result.gates.gate_type[0] == HADAMARD &&
                    result.gates.gate_type[1] == RZ &&
                    result.gates.angle_pi[0][1] == 0.50000001,
                "near phase gate was rounded to exactly pi/2");
        equivalent(input, result, 1e-12);
      });
    }
    for (int threads : {1, 4, 32, 256})
      run("single fused launch / " + std::to_string(threads), [&] { single_round(threads); });
    run("all rewrite classes in a full schedule", [&] {
      auto c = parse(10, mixed);
      compare("all rewrite classes", c, 256, 8);
    });
    run("fused inline links with final host compaction", [&] {
      auto input = parse(10, mixed), result = clone(input);
      CudaOptimizer optimizer(LinkMode::InlineStages123);
      auto report = optimizer.light_pass(result, false, LocalRewriteMode::Fused);
      equivalent(input, result);
      links(result);
      require(report.compaction_calls == 1, "inline fused must compact once");
      require(report.stages.size() == static_cast<std::size_t>(5 * report.rounds),
              "inline fused must run three local passes per round");
      require(report.first_round_candidates > 0,
              "inline fused must count candidates by original routine class");
    });
    for (int threads : {1, 32, 256})
      for (const auto &f : fixtures)
        run(f.name, [&] { auto c = parse(3, f.body); compare(f.name, c, threads, f.expected); });
    run("long rotation chain reaches routine 4", [&] {
      std::string body;
      for (int i = 0; i < 128; ++i) body += "rz(pi/256) q[0];\n";
      auto c = parse(1, body);
      compare("long rotation chain reaches routine 4", c, 256, 1);
    });
    for (const auto &benchmark : {std::make_pair("benchmarks/small/tof_3.qasm", 40),
                                 std::make_pair("benchmarks/small/tof_4.qasm", 65),
                                 std::make_pair("benchmarks/small/tof_5.qasm", 90),
                                 std::make_pair("benchmarks/small/qft_5.qasm", 57)}) {
      const char *path = benchmark.first;
      run(path, [&] {
        std::ifstream stream(path);
        require(stream.good(), "missing benchmark");
        auto c = read_circuit(stream);
        compare(path, c, 256, benchmark.second);
      });
    }
    std::cout << "Fused rewrite tests: " << passed << " passed, " << failed << " failed.\n";
    return failed ? 1 : 0;
  } catch (const std::exception &e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
}
