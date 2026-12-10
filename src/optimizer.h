#pragma once
#include "circuit.h"
#include <string>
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

// FullRelink and InlineStages123 are retained as reproducible ablation arms.
enum class LinkMode { FullRelink, InlineStages123, PerGateStages1234 };
enum class LocalRewriteMode { Separate, Fused };
enum class RzLabelMode { HostSequential, GpuQubitRecompute, GpuPerRz };

struct LightPassStageStats {
  int round = 0;
  int stage =
      0; // Nam routine number; 0 labels project-specific NOT propagation.
  int gates_before = 0;
  int gates_after = 0;
  bool changed = false;
  float elapsed_ms = 0.0f;
  float relink_before_ms = 0.0f;
  float relink_after_ms = 0.0f;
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
  int first_round_candidates = 0;
  int first_round_rejected = 0;
  int first_round_candidates_by_stage[3] = {};
  int first_round_rejected_by_stage[3] = {};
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
  explicit CudaOptimizer(
      LinkMode link_mode,
      RzLabelMode rz_label_mode = RzLabelMode::HostSequential)
      : link_mode_(link_mode), rz_label_mode_(rz_label_mode) {}
  ~CudaOptimizer();
  CudaOptimizer(const CudaOptimizer &) = delete;
  CudaOptimizer &operator=(const CudaOptimizer &) = delete;
  // Fused runs three shared local passes before routine 4 each round.
  LightPassReport light_pass(Circuit &circuit, bool print_stats = true,
                            LocalRewriteMode mode = LocalRewriteMode::Separate);
  // Returns flattened gate indices and group offsets (including the end
  // offset). Singleton RZ groups are omitted.
  static std::pair<std::vector<int>, std::vector<int>>
  label_rz(const Circuit &circuit);

private:
  void setup(const Circuit &host);
  float ensure_capacity(Circuit &host, int min_capacity);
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
  LinkMode link_mode_ = LinkMode::PerGateStages1234;
  RzLabelMode rz_label_mode_ = RzLabelMode::HostSequential;
  int _num_threads = 256;

  /* which gate thread's pattern writes to this gate */
  int *device_owning_pattern_ = nullptr;

  /* which gate threads are disjoint and selected */
  int *device_is_selected_ = nullptr;
  // Only the inline ablation arm reserves neighbor links and wire boundaries.
  int *device_link_owner_ = nullptr;
  // First-round conflict counters are also exclusive to the inline arm.
  int *device_match_counts_ = nullptr;

  // Partner gate for each starting index, shared by match and apply.
  int *next_idx = nullptr;
};
