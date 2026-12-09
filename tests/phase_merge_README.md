# Phase-polynomial rotation merge tests

Build and run on a CUDA machine:

```sh
make test-phase-merge
```

CUDA 11.7 on the development machine cannot parse GCC 11's AMX intrinsics.
The installed GCC 9 works:

```sh
make test-phase-merge NVCC_HOST_COMPILER=g++-9
```

The executable includes the actual `src/optimizer.cu` implementation, just like
`commutation_test.cu`; no replacement merge implementation is tested.
Run the merge stage or the full-optimizer smoke test separately with:

```sh
./tests/phase_merge_test --phase-only
./tests/phase_merge_test --integration-only
compute-sanitizer --tool memcheck --error-exitcode 1 ./tests/phase_merge_test --phase-only
```

## Coverage

The isolated stage runs `label_rz`, `rz_merge`, and `relink`. It assumes X
propagation has already completed: X gates appear only at circuit outputs.
Testing arbitrary internal X gates without angle-sign handling would violate
that precondition. The integration tests check empty-circuit GPU storage,
zero-dimension circuits, and a `CudaOptimizer::optimize()` smoke test.

The 2,841 isolated cases include:

- 17 explicit edge cases, each with 1, 32, 127, and 256 threads: empty circuits,
  no rotations, singleton filtering, more qubits than gates, mixed pi/numeric
  angles, exact cancellation, zero/full turns, interleaved independent groups,
  CNOT control/target behavior, parity restoration and migration between wires,
  Hadamard boundaries and unrelated Hadamards, and terminal X gates.
- All 1,555 two-wire words of length 0 through 4 over both CNOT directions,
  H on either wire, and RZ on either wire. RZ probes before and after each word
  expose changes to the wire parities.
- All 259 directed three-wire CNOT words of length 0 through 3, with RZ probes
  between CNOTs: shared controls/targets, reversed operands, both chain orders,
  and repeated CNOTs.
- All 720 permutations of six interacting CNOT, H, and RZ gates.
- All 24 four-wire relabelings of a block containing disjoint CNOTs and a chain,
  followed by its inverse, with intermediate rotations.
- 200 reproducible mixed circuits using seed 618, 20–80 gates, signed mixed
  angles, and optional terminal X gates.
- Group counts around warp/block boundaries, through 1,025 groups; a group of
  4,097 rotations; 1,025 excluded singleton groups; and existing tombstones.

Each case checks the output offsets, singleton exclusion, unique in-range RZ
indices, execution order within groups, angle components, tombstones, unchanged
operands, rebuilt links, and absence of further mergeable groups. An independent
exact symbolic-set oracle checks grouping without random hashes. For circuits
with at most four qubits, an independent state-vector simulator checks every
basis input using one common global phase for the complete operator. These are
bounded exhaustive checks, not an exhaustive enumeration of arbitrary circuits.

## Observed results (2026-12-07)

- Isolated merge stage: **2,841 passed, 0 failed**.
- Three integration/storage cases: **3 passed, 0 failed**.
- Complete suite: **2,844 passed, 0 failed**, also under Compute Sanitizer
  with **0 memory errors**.
- The initial full-optimizer run failed on a null `xz_carry` read in
  `not_propagation`. Circuit storage now includes one initialized carry byte per
  qubit, and `circuit_view` maps that region on both host and device. Carry scratch
  is reset at the start of propagation. Empty circuits also allocate and copy
  their per-qubit storage.
- Building required replacing the existing invalid floating-point `%`
  expression in `not_propagation` with `fmodf`; this does not fix X propagation.

The default test command returns failure if an integration test fails; it
does not treat a passing isolated stage as a passing full optimizer.

# Phase-polynomial rotation merge tests

Build and run on a CUDA machine:

```sh
make test-phase-merge
```

CUDA 11.7 on the development machine cannot parse GCC 11's AMX intrinsics.
The installed GCC 9 works:

```sh
make test-phase-merge NVCC_HOST_COMPILER=g++-9
```

The executable includes the actual `src/optimizer.cu` implementation, just like
`commutation_test.cu`; no replacement merge implementation is tested.
Run the merge stage or the full-optimizer smoke test separately with:

```sh
./tests/phase_merge_test --phase-only
./tests/phase_merge_test --integration-only
compute-sanitizer --tool memcheck --error-exitcode 1 ./tests/phase_merge_test --phase-only
```

## Coverage

The isolated stage runs `label_rz`, `rz_merge`, and `relink`. It assumes X
propagation has already completed: X gates appear only at circuit outputs.
Testing arbitrary internal X gates without angle-sign handling would violate
that precondition. The integration tests check empty-circuit GPU storage,
zero-dimension circuits, and a `CudaOptimizer::light_pass()` smoke test.

The 2,841 isolated cases include:

- 17 explicit edge cases, each with 1, 32, 127, and 256 threads: empty circuits,
  no rotations, singleton filtering, more qubits than gates, mixed pi/numeric
  angles, exact cancellation, zero/full turns, interleaved independent groups,
  CNOT control/target behavior, parity restoration and migration between wires,
  Hadamard boundaries and unrelated Hadamards, and terminal X gates.
- All 1,555 two-wire words of length 0 through 4 over both CNOT directions,
  H on either wire, and RZ on either wire. RZ probes before and after each word
  expose changes to the wire parities.
- All 259 directed three-wire CNOT words of length 0 through 3, with RZ probes
  between CNOTs: shared controls/targets, reversed operands, both chain orders,
  and repeated CNOTs.
- All 720 permutations of six interacting CNOT, H, and RZ gates.
- All 24 four-wire relabelings of a block containing disjoint CNOTs and a chain,
  followed by its inverse, with intermediate rotations.
- 200 reproducible mixed circuits using seed 618, 20–80 gates, signed mixed
  angles, and optional terminal X gates.
- Group counts around warp/block boundaries, through 1,025 groups; a group of
  4,097 rotations; 1,025 excluded singleton groups; and existing tombstones.

Each case checks the output offsets, singleton exclusion, unique in-range RZ
indices, execution order within groups, angle components, tombstones, unchanged
operands, rebuilt links, and absence of further mergeable groups. An independent
exact symbolic-set oracle checks grouping without random hashes. For circuits
with at most four qubits, an independent state-vector simulator checks every
basis input using one common global phase for the complete operator. These are
bounded exhaustive checks, not an exhaustive enumeration of arbitrary circuits.

The test helper must construct its device `CircuitView` with `gate_capacity`,
not `num_gates`, because the SoA array offsets are based on allocated capacity.
Its clone helper likewise preserves the source capacity before copying the full
storage block. These checks avoid host-side test-buffer overflows and malformed
device pointers when the logical gate count is smaller than capacity.

Run the isolated suite under Compute Sanitizer on a CUDA machine with:

```sh
compute-sanitizer --tool memcheck --error-exitcode 1 \
  ./tests/phase_merge_test --phase-only
```

The integration mode should also be run separately to check the complete
light-pass path.
