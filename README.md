# QCOG

An independent QCEC checker and implementation plan are available in
[verification/PLAN.md](verification/PLAN.md). It compares each optimizer's
standard-QASM output against the original, with explicit numerical settings,
resource limits, and inconclusive outcomes. Run its integration tests with
`make test-equivalence` after installing `verification/requirements.txt` in
`.venv-qcec`.

To optimize every benchmark on the GPU and check each output against its input:

```bash
.venv-qcec/bin/python benchmarks/run_optimizer_benchmarks.py \
  --binary ./qcog --input-dir benchmarks --verify \
  --verification-timeout 60 --verification-memory-mib 2048 \
  --verification-dir /tmp/qcog-gpu-verification \
  --output /tmp/qcog-gpu-equivalence.csv
```

Build `qcog` first using the instructions below. The CSV separates optimizer
timing from verification timing. JSON/logs are saved for every circuit; QASM
files are retained for non-passes. Timeouts and inconclusive checks do not pass.

Build with `make` (CUDA/nvcc required), then run
`./qcog -f input.qasm > output.qasm`.

On the fusion experiment branch, `./qcog --fused -f input.qasm > output.qasm`
matches Hadamard reduction, single-qubit cancellation/local RZ merging, and CNOT
cancellation together in shared GPU rounds. The existing apply kernel processes
the selected patterns. Each round runs NOT propagation, three fused local passes,
then phase-polynomial merging; rounds repeat until unchanged. This is an alternative
schedule to Nam's Light order, which remains the default. Details and comparison
tests are in [tests/FUSED_REWRITES.md](tests/FUSED_REWRITES.md).

The CUDA build uses `g++-11` as its host compiler for compatibility with CUDA
11.7. Override it with `make NVCC_HOST_COMPILER=/path/to/g++` when using a
different supported compiler.

The optimizer exposes a single `CudaOptimizer::light_pass(circuit)` call. It
uploads the circuit once, runs the Light routine sequence
`1, 3, 2, 3, 1, 2, 4, 3, 2` to a fixed point while keeping circuit state on the
GPU between stages, then copies the final result back. Routine 4 copies a
snapshot to the host to compute parity labels before merging on the GPU. It
prints per-round, per-stage gate counts, whether the stage changed the circuit,
and elapsed time to stderr; pass `false` as the second argument to suppress
printing while still receiving a `LightPassReport`. Routine 4 groups Rz gates by randomized
affine-parity labels and merges repeated groups on the GPU. The project-specific
NOT propagation pass is reported separately before each sequence.

Internally, the lifecycle is:

1. `read_circuit` parses QASM into a host-owned `Circuit` with contiguous SoA
   sections and builds next/previous gate links on each wire.
2. `CudaOptimizer::setup` allocates device storage, uploads the arrays, and
   constructs a `CircuitView` using device addresses.
3. Each numbered stage matches and applies only its corresponding rules,
   relinks the per-wire lists, and compacts tombstones. Routine 4 labels
   repeated phase parities on the host, merges their rotations on the GPU,
   then relinks and compacts.
4. The optimizer repeats the sequence while any numbered stage or NOT
   propagation changes the circuit, then retrieves the arrays for
   `write_circuit`.

The host parser is adapted from POPQC's Rust QASM parser (see
`THIRD_PARTY_NOTICES`). It flattens multiple named quantum registers into
qubit indices and stores H, X, CX, and RZ directly in SoA form, without
`CircuitLayer`. RZ arithmetic accepts numbers in radians, pi/PI/π, unary signs,
parentheses, and +, -, *, /. Angles are stored as a pi coefficient plus a
floating-point remainder in radians.
Input uses one statement per line, declarations before gates, explicit indexed
operands, and optional // comments. Unused `creg` declarations are ignored;
measurements and other unsupported gates or nonunitary statements are rejected.
This is a parser for the optimizer's gate set, not full OpenQASM.

Run `make test` to exercise the host parser and round-trip the Toffoli and vqe_4 benchmarks without CUDA.
The tests print PASS messages and a final summary; assertion failures terminate
the parser test with a nonzero exit status.

Run `make test-gpu` to enumerate CUDA devices and test uploads/downloads, all
three rewrite patterns, and preservation of mixed and numeric angles on every
visible GPU. Devices are tested sequentially using `cudaSetDevice`; when two or
more are visible, results are also compared across devices. A single GPU prints
an explicit skip for the cross-device comparison. `make test-all` runs both
suites. Use `nvidia-smi -L` to list GPUs on the current host.

The GPU suite also reads every `benchmarks/hadamard/*.qasm` input and compares
its optimized output with the corresponding circuit in `benchmarks/hadamard/expected/`.
To run the built-in cases plus a single fixture, use
`./tests/gpu_test benchmarks/hadamard/hpc_positive.qasm`.

Run `make test-commutation` for direct GPU tests of `advance_rz`,
`advance_cnot`, and partner detection in `match_pair`, plus
end-to-end cancellation checks. These 71 checks are also included in
`make test-gpu` and `make test-all`. They cover Figure 5 on page 12 of
[Nam et al.](https://arxiv.org/pdf/1710.07345), including blocked commutations
and single-qubit cancellation/rotation merging. An independent small
statevector simulator checks the full operators up to global phase.
All 71 checks pass after wiring partner indices through matching and
application. See
[test details and initial results](tests/COMMUTATION.md).
## Project website

The Jekyll site source lives in `pages/`: `pages/index.md` is the milestone
report, `pages/initial-proposal.md` preserves the original proposal, and
`pages/_layouts/` contains the shared layout. Project proposal and report PDFs
are in `writeups/`. On this machine, activate the installed Ruby 3.2.2 first
(the system Ruby is older), then install the site dependencies and start the
preview:

```sh
export PATH="$HOME/.rubies/ruby-3.2.2/bin:$HOME/.gem/ruby/3.2.2/bin:$PATH"
BUNDLE_GEMFILE=pages/Gemfile bundle install
make serve-site
```

Open `http://127.0.0.1:4000/qcog/`. Jekyll rebuilds the page as you edit the
Markdown files; refresh the browser to see the update. The header navigation
links to the initial proposal.

## Running the benchmark suite

Run `make benchmark` on a GPU machine to process every input QASM under
`benchmarks/` (excluding `expected/` reference circuits) and write results to
`optimizer_results.csv`. The CSV includes per-gate counts before and after
optimization, total gate reduction, convergence rounds, optimizer-reported
stage time, wall-clock time, and a status/error for each circuit. Generated
QASM is kept in temporary files. Use `python3
benchmarks/run_optimizer_benchmarks.py --help` to change the input directory,
timeout, or CSV path.

## Repository layout

- `pages/` — Jekyll website source and page layout.
- `writeups/` — proposal instructions, proposal PDF, and project report PDF.
- `benchmarks/` — benchmark runner and QASM inputs, including Hadamard rewrite fixtures.
- `tests/` — parser, optimizer, and rewrite tests plus test notes.
- `src/` — C++/CUDA optimizer implementation and headers.
- Root `Makefile` — build, test, benchmark, and site commands.
