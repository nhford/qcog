# Phase-polynomial rotation merge tests

Build and run on a CUDA machine:

```sh
make test-phase-merge
```

For the local CUDA 11.7 setup, use GCC 9 if GCC 11's AMX intrinsics cause
NVCC compilation errors:

```sh
make test-phase-merge NVCC_HOST_COMPILER=g++-9
```

The executable tests the actual implementation in `src/optimizer.cu`. Run the
isolated merge tests or the complete `light_pass()` integration check with:

```sh
./tests/phase_merge_test --phase-only
./tests/phase_merge_test --integration-only
```

For memory checking, run the isolated suite with:

```sh
compute-sanitizer --tool memcheck --error-exitcode 1 \
  ./tests/phase_merge_test --phase-only
```

## Coverage

The isolated tests exercise `label_rz`, `rz_merge`, and relinking. They test
terminal X gates, which is the expected state after the optimizer's Pauli
propagation pass; they do not claim to test arbitrary internal X gates in
isolation. The integration tests also cover empty-circuit storage,
zero-dimension circuits, and a full `CudaOptimizer::light_pass()` run.

The 2,841 isolated cases include:

- 17 explicit edge cases, each with 1, 32, 127, and 256 threads: empty circuits,
  no rotations, singleton filtering, more qubits than gates, mixed pi/numeric
  angles, exact cancellation, zero/full turns, interleaved independent groups,
  CNOT control/target behavior, parity restoration and migration between wires,
  Hadamard boundaries and unrelated Hadamards, and terminal X gates.
- All 1,555 two-wire words of length 0 through 4 over both CNOT directions,
  H on either wire, and RZ on either wire.
- All 259 directed three-wire CNOT words of length 0 through 3, with RZ probes
  between CNOTs.
- All 720 permutations of six interacting CNOT, H, and RZ gates.
- All 24 four-wire relabelings of a block containing disjoint CNOTs and a chain,
  followed by its inverse, with intermediate rotations.
- 200 reproducible mixed circuits using seed 618, 20–80 gates, signed mixed
  angles, and optional terminal X gates.
- Group counts around warp/block boundaries, through 1,025 groups; a group of
  4,097 rotations; 1,025 excluded singleton groups; and existing tombstones.

Each case checks output offsets, singleton exclusion, unique in-range RZ
indices, execution order within groups, angle components, tombstones, unchanged
operands, rebuilt links, and absence of further mergeable groups. An independent
exact symbolic-set oracle checks grouping without random hashes. For circuits
with at most four qubits, an independent state-vector simulator checks every
basis input using one common global phase for the complete operator. These are
bounded exhaustive checks, not an exhaustive enumeration of arbitrary circuits.

The test helper must construct its device `CircuitView` with `gate_capacity`,
not `num_gates`, because the SoA array offsets are based on allocated capacity.
Its clone helper likewise preserves the source capacity before copying the full
storage block.

## Previously recorded run

The following result was recorded on 2026-12-07 and describes that run, not a
fresh verification of the current source:

- Isolated merge stage: 2,841 passed, 0 failed.
- Integration/storage cases: 3 passed, 0 failed.
- Complete suite: 2,844 passed, 0 failed, including Compute Sanitizer with
  0 memory errors.
