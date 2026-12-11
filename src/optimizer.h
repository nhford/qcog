#pragma once
#include "circuit.h"
#include <string>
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

// allows to program to either sequentially go through routine (light sequence)
// or match multiple routines at once
enum class LocalRewriteMode { Separate, Fused };

struct LightPassStageStats {
  int round = 0; // number of routines completed
  int stage = 0; // Nam routine number; 0 means NOT propagation.
  // number of gates before and after the current stage
  int gates_before = 0;
  int gates_after = 0;
  // checks if current routine changed the circuit
  bool changed = false;
  float elapsed_ms = 0.0f;
  // tracks GPU time spent changing the next and previous pointers of gates
  float relink_after_ms = 0.0f;
  // Subphase tracked by routine 4
  // Has the following types and kinds
  // RZ candidate selection:            gate-parallel
  // RZ label buffer allocation:        host/serial
  // RZ GPU causal walks:               gate-parallel
  // RZ stable sort + group boundaries: gate-parallel
  // RZ GPU merge:                      gate-parallel
  struct Subphase {
    std::string name;
    std::string kind;
    int work_items = 1;
    float elapsed_ms = 0.0f;
  };
  std::vector<Subphase> subphases;
};

struct LightPassReport {
  int rounds = 0;
  int compaction_calls = 0;
  float compact_elapsed_ms = 0.0f;
  int capacity_growths = 0;
  float capacity_growth_ms = 0.0f;
  std::vector<LightPassStageStats> stages;
};

// Owns the GPU working copy for one light_pass call. The optimizer alternates
// GPU-parallel rewrites with host-serial propagation and final compaction.
class CudaOptimizer {
public:
  CudaOptimizer() = default;
  CudaOptimizer(const int num_threads);
  ~CudaOptimizer();
  CudaOptimizer(const CudaOptimizer &) = delete;
  CudaOptimizer &operator=(const CudaOptimizer &) = delete;
  // Fused runs three shared local passes before routine 4 each round.
  LightPassReport light_pass(Circuit &circuit, bool print_stats = true,
                            LocalRewriteMode mode = LocalRewriteMode::Separate);
private:
  void copy_from_host(const Circuit &host);
  void copy_to_host(Circuit &host) const;
  float ensure_capacity(Circuit &host, int min_capacity);
  void optimize();
  void run_sequence_stage(int round, int stage, LightPassReport &report);
  void run_not_propagation(int round, Circuit &host, LightPassReport &report);
  void setup(const Circuit &host);

  unsigned char *device_storage_ = nullptr;
  // device_gates_ lives on the GPU so kernels can receive it by reference.
  CircuitView *device_gates_ = nullptr;
  int num_gates_ = 0;
  int gate_capacity_ = 0;
  int num_qubits_ = 0;
  int *device_num_gates_ = nullptr;
  int *device_changed_ = nullptr;
  // checks whether setup is completed
  bool ready_ = false;
  // number of threads per block
  int _num_threads = 256;

  /* which gate thread's pattern writes to this gate */
  int *device_owning_pattern_ = nullptr;

  /* which gate threads are disjoint and selected */
  int *device_is_selected_ = nullptr;
  // Partner gate for each starting index, shared by match and apply.
  int *next_idx = nullptr;
};
