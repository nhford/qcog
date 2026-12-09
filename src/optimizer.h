#pragma once
#include "circuit.h"
#include <utility>
#include <vector>

enum Pattern {
  NONE = 0,
  HP_TOGGLE,
  HPC_TOGGLE,
  HCNOT_CANCEL,
  HH_CANCEL,
  XX_CANCEL,
  CNOT_CANCEL,
  RZ_MERGE
};

enum class LocalRewriteMode { Separate, Fused };

struct LightPassStageStats {
  int round = 0;
  int stage =
      0; // Nam routine number; 0 is NOT propagation, 5 fuses routines 1-3.
  int gates_before = 0;
  int gates_after = 0;
  bool changed = false;
  float elapsed_ms = 0.0f;
};

struct LightPassReport {
  int rounds = 0;
  std::vector<LightPassStageStats> stages;
};

// Owns the GPU copy for one call to light_pass. The default repeats Nam's Light
// sequence; Fused runs three shared local passes before phase merging each round.
// Both schedules copy the result back once after reaching a fixed point.
class CudaOptimizer {
public:
  CudaOptimizer() = default;
  CudaOptimizer(const int num_threads);
  ~CudaOptimizer();
  CudaOptimizer(const CudaOptimizer &) = delete;
  CudaOptimizer &operator=(const CudaOptimizer &) = delete;
  LightPassReport light_pass(Circuit &circuit, bool print_stats = true,
                            LocalRewriteMode mode = LocalRewriteMode::Separate);
  // Returns flattened gate indices and group offsets (including the end
  // offset). Singleton RZ groups are omitted.
  static std::pair<std::vector<int>, std::vector<int>>
  label_rz(const Circuit &circuit);

private:
  void setup(const Circuit &host);
  void optimize();
  void copy_to_host(Circuit &host) const;

  void run_sequence_stage(int round, int stage, Circuit &host,
                          LightPassReport &report);
  void run_not_propagation(int round, LightPassReport &report);

  unsigned char *device_storage_ = nullptr;
  // The view itself lives on the GPU so kernels can receive it by reference.
  CircuitView *device_gates_ = nullptr;
  int num_gates_ = 0;
  int gate_capacity_ = 0;
  int num_qubits_ = 0;
  int *device_num_gates_ = nullptr;
  int *device_changed_ = nullptr;
  bool ready_ = false;

  int _num_threads = 256;

  /* which gate thread's pattern writes to this gate */
  int *device_owning_pattern_ = nullptr;

  /* which gate threads are disjoint and selected */
  int *device_is_selected_ = nullptr;

  // Partner gate for each starting index, shared by match and apply.
  int *next_idx = nullptr;
};
