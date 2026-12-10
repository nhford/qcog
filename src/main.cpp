#include "circuit.h"
#include "optimizer.h"
#include "qasm.h"
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char *argv[]) {
  std::string input_path;
  LocalRewriteMode mode = LocalRewriteMode::Separate;
  for (int i = 1; i < argc; ++i) {
    const std::string arg(argv[i]);
    if (arg == "-f" && i + 1 < argc) input_path = argv[++i];
    else if (arg == "--fused") mode = LocalRewriteMode::Fused;
    else {
      std::cerr << "Usage: " << argv[0]
                << " [--fused]"
                   " -f input.qasm > output.qasm\n";
      return 1;
    }
  }
  if (input_path.empty()) {
    std::cerr << "Usage: " << argv[0]
              << " [--fused]"
                 " -f input.qasm > output.qasm\n";
    return 1;
  }

  try {
    std::ifstream input(input_path);
    if (!input)
      throw std::runtime_error(std::string("Unable to open ") + input_path);
    Circuit circuit = read_circuit(input);
    CudaOptimizer optimizer;
    optimizer.light_pass(circuit, true, mode);
    write_circuit(std::cout, circuit);
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
