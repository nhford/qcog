# QCOG

Build with `make` (CUDA/nvcc required), then run
`./qcog -f input.qasm > output.qasm`.

The CUDA build uses `g++-11` as its host compiler for compatibility with CUDA
11.7. Override it with `make NVCC_HOST_COMPILER=/path/to/g++` when using a
different supported compiler.

The optimizer exposes a single `CudaOptimizer::light_pass(circuit)` call. It
runs the Light routine sequence `1, 3, 2, 3, 1, 2, 4, 3, 2` to a fixed point.
GPU-parallel rewrite stages operate on the device copy; Pauli propagation,
Rz parity labeling, and final compaction run on the host. Routine 4 groups Rz
gates by randomized affine-parity labels on the host, then merges repeated
groups on the GPU. The optimizer prints per-round, per-stage gate counts,
whether the stage changed the circuit, and elapsed time to stderr; pass `false`
as the second argument to suppress printing while still receiving a
`LightPassReport`. The project-specific Pauli-propagation pass (currently
printed as “NOT propagation” in stage output) runs before each sequence and is
reported separately.

Pauli propagation, Rz parity labeling, and the single final stable compaction
run on the CPU. Per-gate repair is now the default: after stages 1–4 and Pauli
propagation, one thread per live gate repairs links that pass through
tombstones. It skips the pre-Pauli relink because the preceding rewrite stages
leave valid links. Compaction runs once, after the optimizer converges.

Run `make relink-ablation` on a CUDA machine to compare per-gate repair with the
two retained reference modes: inline unlinking during stages 1–3 and full
per-qubit relinking (`make link-benchmark` is an alias). Those reference paths
remain only to make the ablation reproducible; ordinary optimizer runs default
to per-gate repair. The benchmark runs the same 50-circuit suite four times per
mode by default, rotating mode order. It writes per-run and per-circuit CSVs
plus a PNG with total wall time, extra convergence rounds,
realized gate reduction at convergence, and inline-mode first-round rejected
match counts by stage to `results/link-benchmark/`. The gate-reduction panel
reports input gates minus final output gates for each mode. Override the
defaults with
`CIRCUIT_LIMIT=...` and `LINK_TRIALS=...`. PNG conversion requires
`rsvg-convert` or ImageMagick.

To make a timeline for one circuit, run `make timeline CIRCUIT=...`. The
default is per-gate repair; add `TIMELINE_FLAGS="-l 1"` for a logarithmic
y-axis. Use `TIMELINE_FLAGS="-i -l 1"` for inline unlinking or
`TIMELINE_FLAGS="-r -l 1"` for full per-qubit relinking. The per-gate timeline
is written to `results/thread_timeline_per_gate_log.svg`. The flags are passed
through `TIMELINE_FLAGS` because Make reserves `-r` and `-l` for its own
options.

Internally, the lifecycle is:

1. `read_circuit` parses QASM into a host-owned `Circuit` with contiguous SoA
   sections and builds next/previous gate links on each wire.
2. `CudaOptimizer::setup` allocates device storage, uploads the arrays, and
   constructs a `CircuitView` using device addresses.
3. Each numbered stage matches and applies only its corresponding rules, then
   the default per-gate repair relinks live gates around tombstones. Routine 4
   labels repeated phase parities on the host and merges their rotations on
   the GPU.
4. The optimizer repeats the sequence while any numbered stage or Pauli
   propagation changes the circuit, then compacts once and retrieves the arrays
   for `write_circuit`.

The host parser is adapted from POPQC's Rust QASM parser (see
`THIRD_PARTY_NOTICES`). It flattens multiple named quantum registers into
qubit indices and stores H, X, CX, and RZ directly in SoA form, without
`CircuitLayer`. RZ arithmetic accepts numbers in radians, pi/PI/π, unary signs,
parentheses, and +, -, *, /. Angles are stored as a pi coefficient plus a
remainder in radians, both in double precision on the host and GPU. Angle
arithmetic also uses double precision. QASM output uses 17 significant digits
(`max_digits10`) to preserve those stored values when read back. The two angle
arrays precede the other SoA sections to retain eight-byte alignment at odd
gate capacities. Timing measurements continue to use floats.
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

The Jekyll site source lives in `docs/`: `docs/index.md` is the default landing
page, `docs/initial-proposal.md` preserves the original proposal, and
`docs/_layouts/` contains the shared layout. Set **Settings → Pages → Build and
deployment → Source** to **Deploy from a branch**, then choose the default
branch and `/docs` as the folder. GitHub builds the site from `docs/`, leaving
the root `README.md` out of the published site.
Project proposal and report PDFs are in `writeups/`. On this machine, activate
the installed Ruby 3.2.2 first
(the system Ruby is older), then install the site dependencies and start the
preview:

```sh
export PATH="$HOME/.rubies/ruby-3.2.2/bin:$HOME/.gem/ruby/3.2.2/bin:$PATH"
BUNDLE_GEMFILE=docs/Gemfile bundle install
make serve-site
```

Open `http://127.0.0.1:4000/qcog/`. Jekyll rebuilds the page as you edit the
Markdown files; refresh the browser to see the update. The header navigation
links to the initial proposal.

## Running the benchmark suite

Run `make benchmark` on a GPU machine to process the default 50 fastest
circuits under `benchmarks/` (excluding `expected/` reference circuits), ranked
by the deterministic gate-count × qubit-count-squared estimate. Use
`make benchmark CIRCUIT_LIMIT=71` to run the full suite. The results go to
`optimizer_results.csv`. The CSV includes per-gate counts before and after
optimization, total gate reduction, convergence rounds, optimizer-reported
stage time, wall-clock time, and a status/error for each circuit. Generated
QASM is kept in temporary files. Use `python3
benchmarks/run_optimizer_benchmarks.py --help` to change the input directory,
timeout, or CSV path.

To check the fused optimizer's correctness on the same default 50 benchmark
inputs, build the current binary and run:

```sh
make
# If needed: python3 -m venv .venv-qcec
# .venv-qcec/bin/python -m pip install mqt.qcec
.venv-qcec/bin/python benchmarks/verify_fused_qcec.py
```

After the double-precision change, keep the earlier results and run a fresh
verification with:

```sh
make NVCC_HOST_COMPILER=g++-9
.venv-qcec/bin/python benchmarks/verify_fused_qcec.py --output-dir results/fused-qcec-double
```

The build uses GCC 9 here to avoid the installed GCC 11 headers' incompatibility
with CUDA 11.7. `make test-all test-fused-rewrite NVCC_HOST_COMPILER=g++-9` runs
the C++/CUDA tests without invoking QCEC, including precision regressions for
angle serialization, capacity growth, rotation accumulation, and angles close
to pi/2 in both rewrite schedules.

The verifier uses the benchmark runner's selection and ranking, invokes
`qcog --fused` for each input, and compares the original and optimized QASM
with MQT QCEC. Only definite equivalence (including equivalence up to global
phase) passes; simulation checking is disabled. A timeout, inconclusive result,
error, or mismatch produces a nonzero exit status. This checks the selected
inputs, rather than proving the optimizer correct for all possible circuits.

Results are flushed after each case to `results/fused-qcec/results.csv`.
Optimized QASM, optimizer stderr, QCEC JSON results, and logs are saved under
`results/fused-qcec/circuits/`. Copies used by QCEC add whitespace around minus
signs to accommodate its QASM lexer without changing numeric values.
Both optimizer and QCEC have separate 600-second
timeouts per case; `--qcec-timeout` enforces a hard subprocess deadline.
Use `--list` to inspect the selected cases, `--circuit path/to/input.qasm` to
check one circuit, or `--output-dir` to keep a separate run. Run from the
repository root; `--help` lists the remaining options.

To compare against the published Light outputs in the sibling `../optimizer`
repository, run:

```sh
.venv-qcec/bin/python benchmarks/verify_fused_light.py --list
.venv-qcec/bin/python benchmarks/verify_fused_light.py
```

This suite has **42 explicitly labelled `*_after_light` pairs**, rather than
the 50 inputs in our local benchmark selection. Each matching `_before`,
`_before_original`, or `_before_corrected` input is converted from Quipper to
QASM, optimized with `qcog --fused`, and compared with its converted Light
reference. By default, both an ordered gate comparison and QCEC run. The
unlabelled `_after` files in PF and QFT are excluded.

For a direct gate comparison without QCEC, or to run our separate Light
sequence instead of fused kernels:

```sh
python3 benchmarks/verify_fused_light.py --check gates
python3 benchmarks/verify_fused_light.py --check gates --rewrite-mode separate --output-dir results/separate-vs-light
```

The direct check compares ordered gate types, operand indices (including CNOT
direction), qubit counts, and exact angles. It normalizes notation such as
`pi/4` and `0.25*pi` using rational arithmetic, with no floating-point tolerance.
It does not commute gates, merge rotations, remove identities, or identify
angles modulo a period. Different Toffoli decompositions or rewrite schedules
can produce a gate mismatch even when the circuits are functionally equivalent.
The converter uses a fixed Toffoli decomposition, which need not match the
decomposition used to produce the published Light result.

The CSV reports `gate_status` and `qcec_status` separately. With `--check both`
(the default), both must pass for an overall pass. `--check qcec` runs only the
functional check. Each circuit's `gate_diff.json` records the first differing
gate (1-based), positional mismatch count, gate counts, and up to 20 examples.
`actual.gates.txt` and `light.gates.txt` contain the full normalized sequences.
Positional counts compare gates at the same index; an insertion can shift the
rest of the sequence. Normalized Rz angles show their exact pi coefficient and
radian remainder.

Use `--case tof_3` for one case, `--limit 10` for the ten smallest estimated
workloads, or `--max-qubits 32` to restrict size (including work wires).
`--reference-repo` selects a different checkout. The verifier keeps default
QCEC numerical thresholds and disables simulation; only definite equivalence
passes the functional check. It does not silently relax tolerances to
accommodate rounding errors. Gate-only checks do not require MQT QCEC.

The converter supports the gate syntax used by these Light pairs, decomposes
controlled X/Z gates, and rejects unsupported instructions. Zero-initialized,
terminated work wires are retained as QCEC ancillary inputs; their output
states remain part of the comparison. These cases use the construction checker
because the alternating checker does not support shared ancillary inputs.
Wire reuse or mismatched interfaces are errors. Conversion was checked on all
42 pairs; the full equivalence suite must still be run.

Results are flushed per case to `results/fused-vs-light/results.csv`; source
pair paths and options are recorded in `manifest.json`. Converted inputs,
Light references, optimizer outputs, logs, and QCEC details are kept under that
directory. The existing timeout and exit-status rules apply: any mismatch,
timeout, inconclusive result, or error makes the script exit nonzero. Existing
result directories are overwritten when reused; choose `--output-dir` to
preserve a run. Large circuits can require substantial QCEC time and memory.

## Repository layout

- `docs/` — Jekyll website source and page layout.
- `writeups/` — proposal instructions, proposal PDF, and project report PDF.
- `benchmarks/` — benchmark runner and QASM inputs, including Hadamard rewrite fixtures.
- `tests/` — parser, optimizer, and rewrite tests plus test notes.
- `src/` — C++/CUDA optimizer implementation and headers.
- Root `Makefile` — build, test, benchmark, and site commands.
