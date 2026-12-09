# Independent circuit equivalence checking: plan and prototype

Date: 2026-12-09. Branch: `circuit-equivalence-qcec`, based on the current
`main` with the implementation under `src/`.

## Recommendation

Use **MQT QCEC as an external dependency**, through its Python interface.
Do not copy the optimizer's matching or parity-labeling code into the checker.
The checked property is equality of the complete unitary operators up to one
global phase, with the same ordered input/output qubits. This permits different
gate counts, decompositions, and optimization orders.

QCEC accepts OpenQASM paths directly and combines decision-diagram methods,
simulation-based falsification, and ZX reasoning. Its alternating checker is
intended for structurally related original/optimized circuits. This fits our
H/X/CNOT/RZ outputs. Simulation alone provides evidence or a counterexample,
not a universal equivalence result. Worst-case DD size remains exponential;
there is no guarantee that every million-gate POPQC circuit can be verified
within a practical budget. [QCEC methods and flow](https://mqt.readthedocs.io/projects/qcec/stable/equivalence_checking.html)

The prototype uses published **QCEC 3.12.0**, not an unreleased GitHub API.
Python wheels avoid adding C++20 dependencies to our C++17/CUDA build.
[Installation](https://mqt.readthedocs.io/projects/qcec/stable/installation.html)

## What must be compared

For each benchmark, check these two pairs independently:

| Reference | Candidate | Question |
|---|---|---|
| Original input | QCOG output, GPU or CPU | Did our optimization preserve the input? |
| The same original input | VOQC output | Did the complete VOQC import/optimization/export pipeline preserve the input? |

An optional QCOG-versus-VOQC comparison helps diagnostics, but agreement between
two optimizers is insufficient: both could make the same mistake. Gate counts,
text equality, successful execution, and fixed-point idempotence are useful
checks but do not establish semantic correctness.

The initial contract is deliberately limited to numeric unitary circuits with
fixed qubit order and no extra ancillas, garbage outputs, measurements, or
resets. Named registers are allowed and interpreted in declaration order.
Declared but unused classical registers are accepted by the importer. No gates,
measurements, or constraints are silently deleted. A different width, explicit
nonidentity layout, or ancilla convention requires a separate interface contract.
SWAPs and reversed CNOT operands must remain observable differences.

## Implementation stages

### 1. Establish the independent checker — implemented

- Install QCEC in a separate `.venv-qcec`, with pinned QCEC/Core versions.
- Add `check_circuits.py`, accepting an original file and one or more named
  candidate files. It imports circuits using MQT Core rather than QCOG's parser.
- Snapshot and hash each file before checking so both candidates use the same
  unchanged reference, even if the original files are edited later.
- Apply only parameter-token whitespace normalization in the imported copies,
  retaining original and imported hashes. QCEC 3.12 rejects compact binary
  subtraction such as `0.25*pi-0.125` from our writer; `0.25*pi - 0.125` imports
  correctly. Preserve numeric literals, exponent signs, comments, and quoted
  strings. Do not evaluate or round expressions to work around parsing.
- Preserve logical wire order. Disable permutation elision, SWAP reconstruction,
  and output-permutation backpropagation; reject nonidentity imported layouts.
- Reject unsupported nonunitary/symbolic/ancilla cases explicitly.
- Run each comparison in its own worker process with a hard deadline and a
  configurable Unix address-space limit. The deadline covers worker startup,
  imports, loading, and checking; file snapshotting occurs before the deadline.
- Save JSON containing input hashes, checker/library versions, numerical
  settings, selected method, individual checker statistics, and outcome.

### 2. Calibrate with positive and negative controls — implemented tests

Test HH cancellation, continuous-angle merging, global phase, named registers,
and standard phase-gate exports. Deliberately insert a wrong gate, wrong RZ
angle, reversed CNOT, misplaced one-qubit operation, and unwanted SWAP. Reject
measurements/resets rather than removing them. Exercise malformed input,
different widths, hard timeouts, and simulation-only results. Include a pair of
candidate outputs where one is correct and the other is wrong.

Run these tests against the real installed QCEC package; never substitute a mock
that always returns success. Then check QCOG's actual Hadamard and Toffoli
outputs. Independently audited small-circuit state-vector checks can remain a
second oracle, with a separately named numerical metric.

#### Observed feasibility results

All **25 adapter tests passed** against installed QCEC 3.12.0. A separate pilot
ran the current GPU optimizer, built from main revision `198a431`, and compared
its emitted QASM with the original inputs. The checker does not require a GPU.
The recorded results are in [feasibility-results.json](feasibility-results.json),
including commands, source/output hashes, versions, settings, and backend results.

| Actual QCOG outputs | Default numerical-equivalence result | Explicit approximate result |
|---|---|---|
| All 8 Hadamard benchmarks | 8 verified equivalent | Not requested |
| `small/tof_3`, `tof_4`, `tof_5` | 3 verified equivalent | Not requested |
| `popqc/hhl_n7_from_python` | Inconclusive (`no_information`) | Approximately equivalent at distance threshold `2e-5` |
| `small/vqe_4` | Not equivalent | Approximately equivalent at distance threshold `2e-5` |

These are **15 comparisons of 13 optimized artifacts**, not an all-benchmark
validation. HHL's default run reported conflicting ZX/simulation evidence;
the overall result correctly remains inconclusive. VQE's numerical rejection
needs precision/export diagnosis before it can be attributed to a rewrite bug.
The approximate runs were requested separately and do not override either
default verdict or establish exact equivalence. The `2e-5` distance threshold
is an illustrative explicit setting, not a proposed project-wide acceptance
criterion. No real VOQC execution has been validated in this pilot.

### 3. Connect to the benchmark/VOQC workflow — QCOG implemented, VOQC pending

`benchmarks/run_optimizer_benchmarks.py --verify` now checks each optimized
QASM before deleting it. It uses the interpreter running the benchmark script,
so invoke it with `.venv-qcec/bin/python`. The CSV records `verification_status`,
the raw backend criterion, and `verification_seconds` separately from optimizer
timings. Each circuit has JSON plus optimizer/checker logs under the selected
verification directory. Original/output QASM files are retained for all
non-passes and removed after verified equivalence to limit disk use. Reports
retain their hashes even when those QASM copies are removed. Expected-output
fixtures under `expected/` are excluded, as in the existing benchmark runner.
The runner continues through failures and flushes each CSV row immediately.
Its exit code is nonzero if any optimization or verification does not pass.

The batch integration adds two real-QCEC tests: an optimizer stub that correctly
removes HH and one that incorrectly replaces HH with X. The latter must return
a mismatch, preserve both QASM files, and make the runner exit nonzero. The
complete adapter/batch test suite now contains 27 tests.
The batch path was also exercised on the NVIDIA GeForce RTX 2080 using a fresh
GPU build: all eight Hadamard inputs were verified equivalent. This smoke run
does not establish equivalence for the remaining benchmarks.

Next, accept a manifest of independently generated VOQC outputs; do not treat
missing VOQC artifacts as passes.

Start with exact-angle Hadamard/Toffoli files, then continuous-angle small
circuits, then a representative size ladder from each POPQC family. Increase
the verification budget by circuit class only after measuring runtime/memory;
do not assume that gate count alone predicts checking difficulty. A complete
all-benchmark QCEC sweep is not part of the initial feasibility claim.

VOQC is not installed in the initial feasibility environment. The adapter accepts
its standard OpenQASM outputs, but a real VOQC run remains to be validated.
Export `rzq` through VOQC's standard-RZ conversion, e.g. after obtaining an
optimized `VOQCCircuit`, call `replace_rzq()` before `write()`. Preserve this
conversion as a recorded pipeline step. Do not round/snap angles in our checker
or invent semantics for undeclared custom gates. VOQC documents `rzq(n,d)` as
a rotation by `(n/d)*pi`, and notes floating-point assumptions in its extracted
implementation. Its Coq proofs do not remove the need to check our chosen
parser, executable, export, and numerical boundary.
[VOQC interface and extraction notes](https://github.com/inQWIRE/mlvoqc/blob/master/README.md),
[Python wrapper API](https://github.com/inQWIRE/pyvoqc/blob/master/pyvoqc/voqc.py)

## Verdicts and numerical policy

| Adapter result | Meaning | Exit |
|---|---|---:|
| `verified_equivalent` | QCEC's overall result is equivalent or equivalent up to global phase, under recorded numerical settings | 0 |
| `approximately_equivalent` | Explicit approximate mode accepted the configured process-distance bound | 0 |
| `not_equivalent` | Backend reported non-equivalence under the selected relation/settings | 1 |
| `inconclusive` | Probabilistic result, unsupported proof conclusion, or no information | 2 |
| `timeout`, `resource_limit` | Verification did not finish within the budget | 2 |
| `unsupported`, `error` | Input contract, parser, dependency, or worker failure | 3 |

The adapter uses the **overall** QCEC criterion. A simulation checker may report
equivalence on its sampled stimuli while the overall answer is only
`probably_equivalent`; this is never a pass. `equivalent_up_to_phase` is also
not accepted as a universal single-global-phase conclusion. When checking
multiple candidates, the process returns the highest exit category and retains
every individual result in JSON. An exit of zero means all comparisons met the
explicitly selected relation, not necessarily exact symbolic equality.

The numerical-equivalence default records a `1e-12` DD numerical tolerance and
`1e-8` trace threshold. These are numerical checks, **not formal exact-arithmetic
proofs**. Our float32 angles can legitimately differ slightly from source
literals or VOQC exports. A strict numerical rejection therefore needs diagnosis
before attributing it to a rewrite bug. First examine original parameters,
parsed/stored precision, and actual exports. Never silently replace the
reference with a quantized circuit or raise tolerances to turn failures green.

If approximate behavior is acceptable, request it explicitly with
`--max-distance EPS`. QCEC uses projective Hilbert–Schmidt distance
`sqrt(1 - |Tr(U V†)/2^n|^2)`, not the maximum operator-entry error used in the
small state-vector tests. Its threshold is not interchangeable with the earlier
`2e-5` entrywise test tolerance. Simulation/ZX are disabled in this mode because
they do not establish that process-distance bound. Report approximate results
separately from strict results.
[Approximate-mode definition and restrictions](https://mqt.readthedocs.io/projects/qcec/stable/approximate_equivalence_checking.html)

Normalized distance bounds can dilute an error confined to a very small input
subspace as qubit count grows. A small average process distance is not a bound
on the worst input-state error. QCEC also uses floating-point DD arithmetic.
Choose tolerances from the project's numerical requirements; do not claim an
unqualified exact proof for arbitrary large circuits on this basis. If exact
arithmetic is required for a restricted gate set, investigate an exact symbolic
method or validated rewrite certificates as described below.

## Other options and fallback plan

QCEC is usable, so building a new general-purpose equivalence engine is not the
recommended starting point. If a particular circuit class remains inconclusive:

| Option | Useful role | Limitation / work required |
|---|---|---|
| QCEC explicit alternating/construction/ZX methods | Diagnose which existing engine handles the class | Same resource limits; an inconclusive engine is not a counterexample |
| PyZX `Circuit.verify_equality` | Independent ZX reduction, especially for Clifford/T-style circuits | Successful identity reduction supports equality; failure is inconclusive, not non-equivalence |
| Feynman `feynver` | An independent path-sum approach for supported gate sets | Its documented verifier frontend uses `.qc`; an independently tested conversion from our QASM is needed |
| Full-operator simulation on small circuits | Independent oracle and bug localization | Exponential in qubits; cannot cover the large suite |
| Custom rewrite-certificate validator | A scalable project-specific fallback if engines fail | Requires logging and independently checking each transformation; it is additional implementation work |

[PyZX equality API](https://pyzx.readthedocs.io/en/stable/api.html),
[Feynman verifier and format restrictions](https://github.com/meamy/feynman#using-feynver)

For the custom fallback, log each accepted rewrite with its before/after gates,
wire identities, commuted span, and parameter update. Check each small identity
and dependency/commutation condition independently, then compose the certified
steps. For phase merging, reconstruct **exact** affine parities/phase terms for
the proposed groups, rather than trusting the optimizer's random 128-bit hashes.
Use exact rational coefficients where supported. Merely partitioning two final
circuits into arbitrary chunks and checking corresponding chunks is unsound
when gates move across chunk boundaries. Random-state agreement remains
statistical consistency evidence, never a replacement for an unresolved proof.

## Run the prototype

```sh
python3 -m venv .venv-qcec
.venv-qcec/bin/python -m pip install --only-binary=:all: -r verification/requirements.txt
make test-equivalence

# Generate one QCOG artifact, then check it against its original:
make qcog NVCC_HOST_COMPILER=g++-9 NVCCFLAGS='-O3 -std=c++17'
./qcog -f benchmarks/small/tof_3.qasm > /tmp/tof-qcog.qasm
.venv-qcec/bin/python verification/check_circuits.py \
  benchmarks/small/tof_3.qasm --candidate qcog=/tmp/tof-qcog.qasm \
  --json /tmp/tof-equivalence.json

# After separately producing a standard-QASM VOQC artifact:
.venv-qcec/bin/python verification/check_circuits.py original.qasm \
  --candidate qcog=qcog-output.qasm --candidate voqc=voqc-output.qasm \
  --timeout 60 --memory-mib 2048 --json equivalence.json

# Check every benchmark using the GPU optimizer (no VOQC invocation):
make -B qcog NVCC_HOST_COMPILER=g++-9 NVCCFLAGS='-O3 -std=c++17'
.venv-qcec/bin/python benchmarks/run_optimizer_benchmarks.py \
  --binary ./qcog --input-dir benchmarks --verify \
  --timeout 600 --verification-timeout 60 --verification-memory-mib 2048 \
  --verification-dir /tmp/qcog-gpu-verification \
  --output /tmp/qcog-gpu-equivalence.csv
```

The GPU source files on this verification branch match local `main` revision
`198a431`; building `qcog` here uses that GPU implementation. The checking tools
live on this branch, so switching to `main` would hide the added CLI options.
For a newer `main`, build its GPU executable in a separate worktree and pass
that executable's absolute path to `--binary` while staying on this branch.
The all-benchmark command uses default numerical equivalence, with no automatic
approximate fallback. `--timeout` bounds each optimizer invocation;
`--verification-timeout` bounds each QCEC worker independently. Large circuits
may be inconclusive or exceed a budget, and those outcomes are not passes.

Use `--method alternating` or `--method zx` for diagnosis. The hard process
deadline is enforced outside QCEC because its cooperative timeout can be
delayed by a long DD operation. The optional memory bound is a Unix virtual
address-space limit, not a measured resident-memory ceiling; use `0` only when
deliberately disabling it. Verification costs belong in a separate column from
optimization costs.
