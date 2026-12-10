#include "circuit.h"
#include "optimizer.h"
#include "qasm.h"
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char *argv[]) {
  std::string input_path;
  LinkMode link_mode = LinkMode::PerGateStages1234;
  LocalRewriteMode mode = LocalRewriteMode::Separate;
  NotPropagationMode not_propagation_mode = NotPropagationMode::EachRound;
  for (int i = 1; i < argc; ++i) {
    const std::string arg(argv[i]);
    if (arg == "-f" && i + 1 < argc) input_path = argv[++i];
    else if (arg == "--fused") mode = LocalRewriteMode::Fused;
    else if (arg == "--link-mode" && i + 1 < argc) {
      const std::string value(argv[++i]);
      if (value == "relink") link_mode = LinkMode::FullRelink;
      else if (value == "inline-123") link_mode = LinkMode::InlineStages123;
      else if (value == "per-gate-1234")
        link_mode = LinkMode::PerGateStages1234;
      else {
        std::cerr << "Unknown link mode: " << value << '\n';
        return 1;
      }
    }
    else if (arg == "--not-propagation" && i + 1 < argc) {
      const std::string value(argv[++i]);
      if (value == "each-round")
        not_propagation_mode = NotPropagationMode::EachRound;
      else if (value == "once-after-first-routine-4")
        not_propagation_mode = NotPropagationMode::OnceAfterFirstRoutine4;
      else {
        std::cerr << "Unknown NOT propagation mode: " << value << '\n';
        return 1;
      }
    }
    else {
      std::cerr << "Usage: " << argv[0]
                << " [--fused] [--link-mode relink|inline-123|per-gate-1234]"
                   " [--not-propagation each-round|once-after-first-routine-4]"
                   " (default: per-gate-1234)"
                   " -f input.qasm > output.qasm\n";
      return 1;
    }
  }
  if (input_path.empty()) {
    std::cerr << "Usage: " << argv[0]
              << " [--fused] [--link-mode relink|inline-123|per-gate-1234]"
                 " [--not-propagation each-round|once-after-first-routine-4]"
                 " (default: per-gate-1234)"
                 " -f input.qasm > output.qasm\n";
    return 1;
  }

  try {
    std::ifstream input(input_path);
    if (!input)
      throw std::runtime_error(std::string("Unable to open ") + input_path);
    Circuit circuit = read_circuit(input);
    CudaOptimizer optimizer(link_mode);
    optimizer.light_pass(circuit, true, mode, not_propagation_mode);
    write_circuit(std::cout, circuit);
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
