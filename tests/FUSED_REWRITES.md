# Fused local rewrite experiment

Branch: `experiment/fused-rewrite-rounds`.

```sh
make NVCC_HOST_COMPILER=g++-9 NVCCFLAGS='-O2 -std=c++17'
./qcog --fused -f benchmarks/small/tof_3.qasm > /tmp/tof_3.fused.qasm
make test-fused NVCC_HOST_COMPILER=g++-9 NVCCFLAGS='-O2 -std=c++17'
```

`--fused` enables one match launch that considers Nam routines 1–3:
Hadamard identities, single-qubit cancellation/local RZ merging, and CNOT
cancellation. Each starting gate proposes at most one pattern. A starting H
tries its reduction identities before HH cancellation. All pattern classes
share ownership arbitration, including the gates crossed during commutation,
so conflicting rewrites cannot apply together. The existing apply kernel
handles all selected pattern types without modification. Relinking and
compaction follow each apply launch as before.

Each fused round runs NOT propagation, exactly three fused local passes, then
phase-polynomial merging (routine 4). The outer sequence repeats until no stage
changes the circuit. Bounding the local passes avoids delaying routine 4 behind
long chains of incremental rewrites. Without `--fused`, the original Light order
`1,3,2,3,1,2,4,3,2` remains in use. Nam et al.,
[section 4.5](https://arxiv.org/pdf/1710.07345#page=16), describes that heuristic
order; simultaneous matching changes the ordering of competing rewrites.
Equivalent circuits and identical final gate counts were observed below, but
identical gate counts are not guaranteed for other circuits.

## Validation

Run on an NVIDIA GeForce RTX 2080:

- 37 fused GPU tests passed. These cover every supported pattern in a single
  match launch, conflicting/overlapping candidates, cancellations that expose
  other rewrites, blocked commutations, empty circuits, phase-polynomial
  merging, a long rotation chain, and the benchmarks below. Every schedule
  comparison checks that each round runs three fused passes before routine 4.
  Thread counts include 1, 4, 32, and 256.
- Tests compare complete operators on every computational basis input using
  one common global phase (absolute tolerance `2e-6`) and check wire links.
  They also assert the expected gate counts for the fixtures and benchmarks.
- Before the scheduling change, the existing commutation suite passed all 71
  tests and Compute Sanitizer memcheck reported zero errors on the fused suite:
  `compute-sanitizer --tool memcheck --error-exitcode 1 ./tests/fused_rewrite_test`.

| Circuit | Input gates | Light gates | Fused gates | Light local sweeps | Fused local sweeps |
| --- | ---: | ---: | ---: | ---: | ---: |
| Toffoli-3 | 45 | 40 | 40 | 16 | 9 |
| Toffoli-4 | 75 | 65 | 65 | 16 | 9 |
| Toffoli-5 | 105 | 90 | 90 | 16 | 9 |
| QFT-5 | 348 | 57 | 57 | 24 | 6 |

These sweep counts include unchanged local sweeps used to detect convergence.
They do not establish a wall-clock speedup.

For Grover-13 (72,646 input gates), the three-pass schedule finishes with the same
49,736 gates as Light. A three-run comparison after one warmup per mode measured
median total wall times of 1,162.746 ms for Light and 976.376 ms for fused
(about 16% lower). It uses three outer rounds (nine fused passes).
In earlier, separate comparisons, the six-pass schedule took 1,453.181 ms and
the local-convergence schedule took 25,915.320 ms. These measurements describe
this circuit and do not establish the best pass count for other circuits.

To measure total runtime for one benchmark in both modes:

```sh
python3 benchmarks/compare_fused.py benchmarks/small/tof_3.qasm
# Repeat measurements and save the existing per-phase logs separately:
python3 benchmarks/compare_fused.py benchmarks/small/tof_3.qasm \
  --repeat 5 --warmup 1 > /tmp/fused-comparison.csv 2> /tmp/fused-phases.log
```

Stdout contains two CSV columns, `normal_wall_ms` and `fused_wall_ms`.
Each is total process wall time, including CUDA startup, input parsing,
optimization, QASM generation (discarded), and teardown. Existing phase timing
logs from every measured run are preserved on stderr. With `--repeat`, the
reported values are medians and run order alternates between modes. Warmup
runs are excluded; each measured run still creates a fresh CUDA context.
`--binary` selects another qcog executable and `--timeout` limits each run.

To compare every benchmark and generate a runtime scatter plot:

```sh
python3 -m pip install -r benchmarks/requirements.txt
python3 benchmarks/benchmark_fused_suite.py --input-dir benchmarks \
  --repeat 5 --warmup 1 --timeout 600 --output-dir fused-benchmark-results
```

The suite runs sequentially, alternates normal/fused execution order, and
recursively selects `.qasm` inputs while excluding `expected` directories.
It uses the existing qcog executable; build the intended configuration first.
Each circuit contributes one speedup: its normal median runtime divided by
its fused median runtime. A speedup above 1 means fused is faster. Q1 and Q3
use linear interpolation at positions `(n - 1) * 0.25` and `(n - 1) * 0.75`.
The mean is the arithmetic mean of per-circuit speedups, with equal weight per
circuit. Failures and timeouts are reported and excluded from paired statistics;
after a mode fails, its remaining repetitions for that circuit are skipped.

Artifacts in the output directory:

- `results.csv`: per-circuit median times, speedups, and statuses.
- `samples.csv`: individual timings, including separately labeled warmups.
- `logs/`: existing phase timing output for both modes and each circuit.
- `settings.json`: benchmark inputs and invocation settings.
- `summary.json`: Q1, median, Q3, mean speedup, and inclusion/exclusion counts.
- `runtime_comparison.png` and `.pdf`: normal runtime on x, fused on y, equal
  log scales, and a `y=x` reference. Points below the line favor fusion; color
  represents input gate count to show how the benefit relates to circuit size.

To regenerate plots/statistics from the saved CSV without rerunning qcog:

```sh
python3 benchmarks/benchmark_fused_suite.py \
  --output-dir fused-benchmark-results --plot-only
```

Existing results are protected from overwrite. Use a new output directory for
a new benchmark run. Timings describe performance; the suite does not perform
equivalence checking.

Before the scheduling change, additional QASM-level QCEC checks used numerical tolerance `1e-12` and trace
threshold `1e-8`. Both schedules were verified against the original inputs for
Toffoli-3/4/5 and the five Hadamard fixtures `hp_positive`, `hp_negative`,
`hpc_positive`, `hpc_negative`, and `hcnot_interleaved`. All nine checked cases,
including QFT-5, produced byte-identical Light and fused QASM outputs.

Strict QCEC rejected QFT-5 against the original input in both modes. A control
that only parses and writes QFT-5, without optimization, also fails: existing
float angle storage changes numeric radians such as `5.8904862` to
`5.89048624` on export. QCEC verifies the fused output against that round-trip
control. The GPU operator check compares the parsed circuits and passes; this
does not remove the existing precision limitation against the original QASM.
QCEC reports and outputs for this run are in `/tmp/qcog-fused-qcec/`.
