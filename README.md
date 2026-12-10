# QCOG

Build with `make` (CUDA/nvcc required), then run
`./qcog -f input.qasm > output.qasm`.

The CUDA build uses `g++-11` as its host compiler for compatibility with CUDA
11.7. Override it with `make NVCC_HOST_COMPILER=/path/to/g++` when using a
different supported compiler.

The optimizer exposes a single `CudaOptimizer::light_pass(circuit)` call. It
runs the Light routine sequence `1, 3, 2, 3, 1, 2, 4, 3, 2` to a fixed point.
GPU-parallel rewrite stages operate on the device copy; Pauli propagation and
final compaction run on the host. Routine 4 groups Rz gates by 128-bit
affine-parity fingerprints, then merges repeated groups on the GPU. The
optimizer prints per-round, per-stage gate counts,
whether the stage changed the circuit, and elapsed time to stderr; pass `false`
as the second argument to suppress printing while still receiving a
`LightPassReport`. The project-specific Pauli-propagation pass (currently
printed as “NOT propagation” in stage output) runs before each sequence and is
reported separately.

Pauli propagation and the single final stable compaction run on the CPU. The
default routine-4 labeler is serial on the CPU; `make rz-parity-ablation`
compares it against two GPU labelers. Per-gate repair is the default: after stages 1–4 and Pauli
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

Run `make rz-parity-ablation` on a CUDA machine to compare routine 4's current
CPU sequential labeler with two GPU modes: one GPU worker per qubit that
recomputes the causal history for each Rz on that wire
(`gpu-qubit-recompute`), and one backward causal-dependency walk per Rz gate
(`gpu-per-rz`). Neither mode uses block-wide barriers. Both GPU modes sort
128-bit parity labels with Thrust before
the existing merge kernel. The command defaults to the same selected 50-circuit
suite and three trials per circuit and mode. It writes raw trials, paired
summaries, and an SVG chart (plus PNG when `rsvg-convert` is installed) to
`results/rz-parity-ablation/`. Use `RZ_TRIALS=...` and `CIRCUIT_LIMIT=...` to
adjust the run. The output includes a per-circuit A1/A2-versus-CPU wall-time
savings chart (`wall_clock_savings_by_circuit.svg`), plus the suite-wide sum of
paired per-circuit median times. Old `trials.csv` files from the synchronized
qubit-layer implementation do not contain the new A1 mode and must be rerun.
To regenerate the charts from a current `trials.csv` without
rerunning the circuits, use
`python3 benchmarks/run_rz_parity_ablation.py --from-trials results/rz-parity-ablation/trials.csv`.
Circuit output gate counts are compared across modes in the summary so a faster
but behaviorally different result is visible.

To make a timeline for one circuit, run `make timeline CIRCUIT=...`. The
default is per-gate repair with CPU Rz parity labeling; add
`TIMELINE_FLAGS="-l 1"` for a logarithmic y-axis. Use `TIMELINE_FLAGS="-a1"`
to visualize one GPU worker per qubit with causal recomputation or
`TIMELINE_FLAGS="-a2"` for one GPU
worker per Rz gate. The GPU ablation timelines get separate filenames. Routine
4 is split into measured transfer, labeling, sort/group, merge, and relink
bars; unaccounted stage time appears as Rz overhead. Add `-i` for inline
unlinking or `-r` for full per-qubit relinking. The flags are passed through
`TIMELINE_FLAGS` because Make reserves `-r` and `-l` for its own options.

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

## Repository layout

- `docs/` — Jekyll website source and page layout.
- `writeups/` — proposal instructions, proposal PDF, and project report PDF.
- `benchmarks/` — benchmark runner and QASM inputs, including Hadamard rewrite fixtures.
- `tests/` — parser, optimizer, and rewrite tests plus test notes.
- `src/` — C++/CUDA optimizer implementation and headers.
- Root `Makefile` — build, test, benchmark, and site commands.
