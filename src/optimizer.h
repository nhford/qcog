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

struct LightPassStageStats {
  int round = 0;
  int stage =
      0; // Nam routine number; 0 labels project-specific NOT propagation.
  int gates_before = 0;
  int gates_after = 0;
  bool changed = false;
  bool did_compact = false;
  float elapsed_ms = 0.0f;
  float relink_before_ms = 0.0f;
  float relink_after_ms = 0.0f;
  float compact_elapsed_ms = 0.0f;
};

struct LightPassReport {
  int rounds = 0;
  int compaction_calls = 0;
  float compact_elapsed_ms = 0.0f;
  int capacity_growths = 0;
  float capacity_growth_ms = 0.0f;
  std::vector<LightPassStageStats> stages;
};

enum class AblationMode { Baseline, HostToGpuSerial, GpuSerialToHost };
enum class CompactionPolicy { EveryStage, EndOfRound, FinalOnly };

// Owns the GPU copy for one call to light_pass, iterating the Light routine
// sequence to a fixed point and copying the result back once.
class CudaOptimizer {
public:
  CudaOptimizer() = default;
  CudaOptimizer(const int num_threads);
  explicit CudaOptimizer(
      AblationMode mode,
      CompactionPolicy compaction_policy = CompactionPolicy::EveryStage)
      : ablation_mode_(mode), compaction_policy_(compaction_policy) {}
  ~CudaOptimizer();
  CudaOptimizer(const CudaOptimizer &) = delete;
  CudaOptimizer &operator=(const CudaOptimizer &) = delete;
  LightPassReport light_pass(Circuit &circuit, bool print_stats = true);
  // Returns flattened gate indices and group offsets (including the end
  // offset). Singleton RZ groups are omitted.
  static std::pair<std::vector<int>, std::vector<int>>
  label_rz(const Circuit &circuit);

private:
  void setup(const Circuit &host);
  float ensure_capacity(Circuit &host, int min_capacity);
  float compact_now();
  void copy_from_host(const Circuit &host);
  void optimize();
  void copy_to_host(Circuit &host) const;

  void run_sequence_stage(int round, int stage, Circuit &host,
                          LightPassReport &report);
  void run_not_propagation(int round, Circuit &host, LightPassReport &report);

  unsigned char *device_storage_ = nullptr;
  // The view itself lives on the GPU so kernels can receive it by reference.
  CircuitView *device_gates_ = nullptr;
  int num_gates_ = 0;
  int gate_capacity_ = 0;
  int num_qubits_ = 0;
  int *device_num_gates_ = nullptr;
  int *device_changed_ = nullptr;
  bool ready_ = false;
  AblationMode ablation_mode_ = AblationMode::Baseline;
  CompactionPolicy compaction_policy_ = CompactionPolicy::EveryStage;

  int _num_threads = 256;

  /* which gate thread's pattern writes to this gate */
  int *device_owning_pattern_ = nullptr;

  /* which gate threads are disjoint and selected */
  int *device_is_selected_ = nullptr;

  // Partner gate for each starting index, shared by match and apply.
  int *next_idx = nullptr;
};
