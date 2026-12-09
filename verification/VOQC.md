# Checking the bundled VOQC against the 79 QCOG inputs

This experiment uses the **unchanged Linux VOQC executable** from
[`nhford/popqc-local`](https://github.com/nhford/popqc-local), not POPQC itself
and not a new reimplementation of VOQC. The pinned repository commit and binary
SHA-256 are recorded in `voqc-local-equivalence-results/run-manifest.json`.

The adapter `run_bundled_voqc.py` calls the same `voqc_exec_linux -f INPUT -o
OUTPUT` interface as the repository's Rust VOQC oracle. Native progress messages
are redirected to stderr, while the native QASM file is written to the benchmark
runner's output. Replacing the launcher process ensures optimizer timeouts kill
VOQC itself. The adapter changes no gate, angle, wire mapping, or export text.

## Reproduce

Clone the requested repository, or set `POPQC_LOCAL_ROOT` to an existing clone:

```sh
git clone --depth 1 https://github.com/nhford/popqc-local.git /tmp/qcog-popqc-local
git -C /tmp/qcog-popqc-local fetch --depth 1 origin e46c634b0e25b6fb40bde48f5cbd041ff73a7769
git -C /tmp/qcog-popqc-local checkout --detach FETCH_HEAD
export POPQC_LOCAL_ROOT=/tmp/qcog-popqc-local

.venv-qcec/bin/python benchmarks/run_optimizer_benchmarks.py \
  --binary ./verification/run_bundled_voqc.py --label voqc \
  --jobs 4 --verification-jobs 1 --order size \
  --input-dir benchmarks --verify --timeout 600 \
  --verification-timeout 60 --verification-memory-mib 8192 \
  --verification-dir voqc-local-equivalence-results \
  --output voqc-local-equivalence.csv
```

Each of the same 79 inputs is independently compared with its own VOQC output.
The runner excludes `expected/` fixtures. It continues after errors or timeouts,
flushes the CSV after each completed case, and preserves both QASM files for
non-passes. Reports use `results.voqc`, not `results.qcog`. Phase and identity
gates (`s`, `sdg`, `t`, `tdg`, `z`, `id`) emitted by VOQC count as one gate each.

QCEC uses the same default numerical settings as the GPU comparison:
`numerical_tolerance=1e-12`, `trace_threshold=1e-8`, no approximate mode,
same qubit order, and full-unitary equivalence up to one global phase. It gets
a 60-second worker limit, a 48-second cooperative backend limit, and 8 GiB
of address space. The optimizer separately gets 600 seconds, 8 GiB of address
space, and a 256-MiB native stack limit for its recursive OCaml lists.

`--jobs 4 --verification-jobs 1` processes optimizations concurrently but limits
memory-heavy verification to one worker. Use `--jobs 1` for
performance measurements; concurrent wall times are not a CPU/GPU speedup
baseline. A passing count describes the complete import/optimize/export pipeline,
not only the mathematical rewrite definitions. To continue an interrupted run,
add `--resume` with the same executable, inputs, settings, CSV, and artifact
directory. Completed rows (including non-passes) are retained, not retried.

## Native export precision

The supplied binary prints some RZ angles with only six decimal places. For
example, its Toffoli-3 output contains `rz(-0.785398)` in place of a rotation by
`-pi/4`. The unchanged native output fails the configured strict QCEC check even
though the gate count is 45 -> 40. This experiment intentionally preserves that
output. It neither snaps decimals to presumed rational multiples of pi nor
loosens verification tolerances to convert rejections into passes.

An even simpler failure is `hadamard/hp_negative`: the native output retains
`H; RZ; H` but changes `RZ(-pi/2)` to `RZ(-1.570796)`. The angle difference is
about `3.26795e-7` radians. Because the surrounding gates are identical and
invertible, this is an export-only change to the unitary, not merely a different
global phase. It explains that particular rejection without inferring anything
about the internal rewrite implementation.

Investigating mathematical rewrite correctness separately would require the
source used to build that binary and an export that retains full angle precision,
or a separately labeled approximate-equivalence experiment. The original saved
verdicts must remain distinguishable from either follow-up.

## Adapter validation

```sh
.venv-qcec/bin/python -m unittest discover -s tests -p test_bundled_voqc.py -v
.venv-qcec/bin/python -m unittest discover -s tests -p test_equivalence.py -v
```

Tests check native output preservation, separation of log/QASM channels, correct
phase-gate counts, a real-VOQC HH cancellation verified by real QCEC, labeled
parallel benchmark reports, and the checker's existing positive/negative controls.

An initial experiment with a separately installed upstream `inQWIRE/mlvoqc`
checkout was superseded when the bundled executable was requested. Its partial
results are archived under `/tmp/qcog-voqc-upstream-partial*`, outside the
repository, and do not belong to this 79-case experiment. The
requested comparison is `voqc-local-equivalence.csv`.
