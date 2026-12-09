#include "circuit.h"
#include "optimizer.h"
#include "qasm.h"
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>

int main(int argc, char *argv[]) {
  std::string input_file;
  LocalRewriteMode mode = LocalRewriteMode::Separate;
  for (int arg = 1; arg < argc; ++arg) {
    const std::string option = argv[arg];
    if (option == "--fused") {
      mode = LocalRewriteMode::Fused;
    } else if (option == "-f" && arg + 1 < argc && input_file.empty()) {
      input_file = argv[++arg];
    } else {
      std::cerr << "Usage: " << argv[0]
                << " [--fused] -f input.qasm > output.qasm\n";
      return 1;
    }
  }
  if (input_file.empty()) {
    std::cerr << "Usage: " << argv[0]
              << " [--fused] -f input.qasm > output.qasm\n";
    return 1;
  }

  try {
    std::ifstream input(input_file);
    if (!input)
      throw std::runtime_error("Unable to open " + input_file);
    Circuit circuit = read_circuit(input);
    CudaOptimizer optimizer;
    optimizer.light_pass(circuit, true, mode);
    write_circuit(std::cout, circuit);
  } catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
