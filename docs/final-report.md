---
layout: default
title: "Final Project Report"
---

# QCOG: Quantum Circuit Optimization on GPUs

**Noah Ford and Changxiang Gao**  
Carnegie Mellon University · 15-618 Final Project

<a id="sec:summary"></a>

## Summary

Our motivating question was to determine how much speed-up a rule-based quantum circuit optimizer, that proposed by Nam et al. [\[1\]](#ref-nam2018), could be achieved by translating the serial but embarrassingly parallel algorithm to GPU-code, all while maintaining the same optimizer performance in terms of circuit size reduction.

We implement Nam et al.’s optimizer in CUDA which runs on the order of <span class="math">\(\times142\)</span> times faster than a serial run on CPU (see Section <a href="#sec:results" data-reference-type="ref" data-reference="sec:results">4</a>). Compared to a state-of-the-art parallel optimizer written for high-performance CPU in Rust, POPQC [\[2\]](#ref-popqc2025), we outperform in runtime by a factor of <span class="math">\(\times12\)</span>. However, in both cases, we reduce the size of the circuit by slightly less, about 14% worse than the serial implementation and 10% worse than POPQC. These numbers refer to a twelve circuit and thirty-two circuit benchmark suite respectively, see results section for more details[^1].

Write-up can also be found at <https://nhford.github.io/qcog/>.

<a id="sec:background"></a>

## Background

<a id="problem-inputs-and-outputs"></a>

### Problem, Inputs, and Outputs

<figure id="fig:qiskit-diagram">
<img src="figures/qiskit_circuit.png" style="width:95.0%" />
<figcaption>Circuit diagram generated with Qiskit.</figcaption>
</figure>

Quantum computation uses the data type of quantum bits, or qubits, where an <span class="math">\(n\)</span>-qubit state has complex amplitudes over <span class="math">\(2^n\)</span> basis states. Algorithms apply unitary operations, or quantum gates, on these qubits to manipulate their state in order to measure at the end some outcome.

Quantum circuits are the canonical representation of these quantum algorithms in terms that can be both completely logically explain a quantum computation, and can be compiled to run on quantum hardware.

Figure <a href="#fig:qiskit-diagram" data-reference-type="ref" data-reference="fig:qiskit-diagram">1</a> depicts a toy circuit drawn with Qiskit [\[5\]](#ref-qiskit2019), a platform for writing and compiling quantum circuits. In this example, there are three qubits, <span class="math">\(q_0, q_1, q_2\)</span> which have a series of one-qubit and two-qubit gates act on them.

Quantum circuits can be expressed in *.qasm* files, which is a widely accepted open-source format for their representation [\[6\]](#ref-openqasm2017).

``` OpenQASM
OPENQASM 2.0;
include "qelib1.inc";
qreg q[5];
h q[3];
h q[4];
cx q[1], q[4];
rz(-pi/4) q[4];
cx q[0], q[4];
rz(pi/4) q[4];
cx q[1], q[4];
rz(-pi/4) q[4];
cx q[0], q[4];
cx q[0], q[1];
```

A *.qasm* file contains a line for every gate operation that acts on qubits in the circuit. The output of the quantum optimizer, and thus the output for our problem, is a circuit represented once again in *.qasm* file format.

There are several “gate sets [\[1\]](#ref-nam2018), [\[4\]](#ref-voqc2021)” to represent circuits, but we choose one of the most well-known and simplest for using the Nam et al. rule-based approach: <span class="math">\(X, CX, H, RZ(\theta)\)</span>, meaning NOT, CNOT, Hadamard, and Rotate by Z flip parameterized by <span class="math">\(\theta\)</span>. The meanings of each of these are out of scope for this project and can be seen as black boxes for our purposes.

There exist different metrics for quantifying size of the circuit, each of which are proxies for circuit complexity. Width is the number of qubits but is always fixed even after optimization. Depth is the longest path of gates in the circuit and by the product of reducing total gate count, is often reduced. Total gate count is the metric we optimize for its simplicity to reduce and its effect to lower other logical metrics as well.

The motivation of most quantum optimizers is to reduce the number of total gates, as each gate can introduce error once run on real hardware.

After we produce an optimized circuit, it must be verified to be equivalent. We opt for an off-the-shelf circuit equivalence validator [\[7\]](#ref-qcec2021) which in shorts runs circuit simulation to verify that our reduced circuit and the original circuit map all inputs to the same outputs.

<a id="data-structures-and-operations"></a>

### Data Structures and Operations

After reading in the *.qasm* file of the circuit, we then represent it as a flattened struct of arrays (see Listing <a href="#lst:circuit-view" data-reference-type="ref" data-reference="lst:circuit-view">1</a>).

The methodology behind the struct of arrays, as opposed to other common representation structures like a tree [\[2\]](#ref-popqc2025) or even an array of structs is twofold. First, the most frequently checked field is `gate_type` so we would prefer to maintain as much locality as possible when performing quick sweeps of the circuit. Second, we would like to maintain the invariant that every logical next qubit on a given wire is a fixed number of index hops away.

In this flattened representation, all qubit gates are intermixed in a compact and cache-friendly manner, but also provide doubly-linked pointers to advance along a given qubit’s wire.

<a id="algorithm-and-related-work"></a>

### Algorithm and Related Work

Based on Nam’s Optimizer [\[1\]](#ref-nam2018), there are five optimization heuristics to reduce the number of gates in a circuit. We have listed them in the table below.

| **\#** | **Optimization** | **Runtime (gates)** | **Parallelization** |
|:--:|:---|:--:|:---|
| 1 | Hadamard Reduction | <span class="math">\(O(g)\)</span> | Each hadamard operation can verify whether it can be reduced independently |
| 2 | Single-qubit gate cancellation | <span class="math">\(O(g^2)\)</span> | Each gate checks and tries to commute with future gates such that it can be canceled with its inverse |
| 3 | Two-qubit gate cancellation | <span class="math">\(O(g^2)\)</span> | Each gate that occupies 2 qubits (only CNOT in this set) attempts to commute with future gates until it cancels with its inverse |
| 4 | Rotation merging | <span class="math">\(O(g^2)\)</span> | Combine RZ gates which have the same “phase polynomial” [^2]. |
| 5 | Floating <span class="math">\(R_z\)</span> gates | <span class="math">\(O(g^3)\)</span> | This has a very large search space for moving Rotation gates between other sub-circuits within the entire circuit |

We rely on a standard set of commutation identities to safely reorder gates while preserving circuit equivalence (Figure <a href="#fig:commutation-rules" data-reference-type="ref" data-reference="fig:commutation-rules">2</a>).

<figure id="fig:commutation-rules">
<img src="figures/commutation-rules.png" style="width:95.0%" />
<figcaption>Gate commutation rules used to move gates past each other during local rewriting. (Figure recreated from our implementation notes.)</figcaption>
</figure>

Hadamard reduction exploits the fact that Hadamards can conjugate between <span class="math">\(X\)</span> and <span class="math">\(Z\)</span> (and swap control/target structure in CNOT patterns), enabling local simplifications (Figure <a href="#fig:hadamard-reductions" data-reference-type="ref" data-reference="fig:hadamard-reductions">3</a>). The motivation here is that Hadamard gates can prove tricky for other optimization rules, so even if a rewrite preserves total number of gates, reducing number of hadamard gates is still a positive outcome.

Single qubit gate cancellation is a similar discovery process where you seek to cancel a gate and its inverse, which in the case of each of the single qubit gates is itself <span class="math">\(H, X, RZ(\theta)\)</span> (not that for <span class="math">\(RZ\)</span>, it does not necessarily cancel with other <span class="math">\(RZ\)</span> gates, but they can be combined with a single <span class="math">\(RZ\)</span> with an angle that is their sum). The same commutation rules apply for searching for an inverse cancellation.

Two qubit gate cancellation is simply the previous step except for that you seek to cancel the CNOT gate with another CNOT. Refer to the commutation rules above (Figure <a href="#fig:commutation-rules" data-reference-type="ref" data-reference="fig:commutation-rules">2</a>).

Rotation merging is a more complicated rewrite which but still starts as a local rewrite. Essentially, within a quantum circuit, there are sub-circuits of non-<span class="math">\(H\)</span> gates for which you can identify <span class="math">\(RZ\)</span> gates that may or may not act on the same qubits, but if they are combined, produce the same result for the sub-circuit, see (Figure <a href="#fig:rotation-merging" data-reference-type="ref" data-reference="fig:rotation-merging">6</a>).

The fifth optimization is only used in a “Heavy” mode of the optimizer that remained out of scope for our implementation, but we note for the sake of completeness.

<figure id="fig:hadamard-reductions">
<img src="figures/hadamard-reductions.png" style="width:95.0%" />
<figcaption>Hadamard reduction patterns used by the optimizer. (Figure recreated from our implementation notes.)</figcaption>
</figure>

The above mentioned optimizations are done in a strict sequential order. The "Light" sequence of operations is given below
<div class="math" markdown="1">\[1,\;3,\;2,\;3,\;1,\;2,\;4,\;3,\;2.\]</div>

This sequence is repeated until there is no reduction in circuit size observed.

<a id="workload-and-parallelism"></a>

### Workload and Parallelism

The paper provided a sequential algorithm to run a quantum algorithm optimizer, which gave multiple opportunities to parallelize. For optimizations 1 to 3, each gate can independently search its adjacent gates to find the set of gates to commute or cancel with.

For optimization 4, it consists of a labeling and merging phase. The labeling phase cannot easily be done with per-gate parallelism, as the label for later gates on a qubit’s wire depend on that of previous gates. There, there exist significant dependencies between gates affecting ideal parallelism.

Divergence exists even when considering the gate-parallel operations, because in the discovery for optimization rewrites, only some of the gates will start at patterns where we can initiate a rewrite. These such patterns will then have more execution steps to perform the operation while gates not belonging to a rewrite will return early.

Additionally, traversal of gates is determined largely by their next and previous gates on their logical wire which while always a constant number of index hops away, need not be adjacent in physical memory. This means that threads can overlap their accesses of cache lines with each other.

<a id="sec:approach"></a>

## Approach

<a id="technologies-and-target-hardware"></a>

### Technologies and Target Hardware

Our code is mainly written in C++ and CUDA 11.7, to support our compilation on a single NVIDIA RTX 2080 on the GHC machine.

Additionally, our codebase relies on scaffolding for reading in *.qasm* circuits which were originally written in Rust in the POPQC repository [\[2\]](#ref-popqc2025) (source code: <https://github.com/UmutAcarLab/popqc>). These have been transpiled to C++.

<a id="circuit-representation"></a>

### Circuit Representation

The implementation stores gate attributes in contiguous structure-of-arrays storage. A device-side circuit view references the GPU allocation. Angles retain a coefficient of <span class="math">\(\pi\)</span> and a real-valued remainder.

The host parser is adapted from POPQC’s Rust QASM parser, as recorded in the repository’s third-party notices.

<a id="lst:circuit-view"></a>

Circuit view for the structure-of-arrays representation.

``` cpp
struct CircuitView {
    GATE *gate_type;

    // angle = angle_pi[0][g] * pi
    //       + angle_pi[1][g]
    float *angle_pi[2];

    int *qubit_0; // CNOT control
    int *qubit_1; // CNOT target

    // Links for each gate operand.
    int *next_idx[2];
    int *prev_idx[2];

    // Wire boundaries; -1 if empty.
    int *qstart_indices;
    int *qtail_indices;

    // Pending Pauli state per qubit.
    CARRY *xz_carry;
};
```

For gate <span class="math">\(g\)</span>, `qubit_0[g]` and `qubit_1[g]` identify the qubit wires that it operates on. For a double-qubit gate like CNOT, these are the control and target, respectively. For the remaining single-qubit gates, it acts on `qubit_0[g]`. The 2 indices of `next_idx` and `prev_idx` follow the same rules as `qubit_0[g]` and `qubit_1[g]`. These links support traversal along qubit wires without scanning unrelated gates.

The gate-indexed arrays support assigning GPU threads to candidate starting gates, while wire boundary and Pauli-carry arrays are indexed by qubit. Separating attributes allows neighboring threads to access contiguous elements when reading the same field, although following circuit links introduces irregular memory accesses.

Once a qubit is removed as a result of an optimization, it is marked as a tombstone, where tombstone is a gate type. Its logical predecessor and successor on its qubit wire then must logically remove it from their neighbor pointers. Compaction of these tombstones to physically remove them is only done at the end.

<a id="mapping-operations-to-parallel-hardware"></a>

### Mapping Operations to Parallel Hardware

In our final version of our optimizer, all work is performed on the GPU. Initially, there were small sequential passes that were performed on CPU that required to be moved over to CPU, but those have since been optimized to higher parallelized GPU operations.

For the majority of the kernels, there is one thread launched per non-tombstoned gate in the circuit. Meaning that throughout the optimization process, we maintain a count of the number of active gates to then launch kernels. We prefer a 256-thread block size because empirically we observed no speed-up from deviated from such, which contains 8 warps, each of 32 threads.

<a id="lst:fused-passes"></a>

Pseudocode for the fused optimization passes and host-side passes.

``` cpp
do {
  round_changed = false;

  // Fused local routines 1-3, repeated three times
  for (int pass = 0; pass < 3; ++pass) {
    reset_match_state();
    match<<<blocks, threads>>>(num_gates, circuit, ..., FUSED);
    apply<<<blocks, threads>>>(num_gates, circuit, ...);
    relink_per_gate<<<blocks, threads>>>(num_gates, circuit);
    round_changed |= read_changed_flag();
  }

  // Routine 4: group and merge RZ gates
  rz_indices = select_rz_gates();
  label_rz_one_worker_per_gate<<<blocks, threads>>>(...);
  stable_sort_by_parity_label(rz_indices, rz_labels);
  if (has_repeated_labels) {
    rz_merge<<<blocks, threads>>>(...);
    relink_per_gate<<<blocks, threads>>>(num_gates, circuit);
  }

  // Run once, immediately after the first routine 4
  if (!pauli_propagation_done) {
    host_not_propagation(...);
    relink_per_gate<<<blocks, threads>>>(num_gates, circuit);
    pauli_propagation_done = true;
  }

  round_changed |= stage_changed();
} while (round_changed);

// After convergence
host_compact(...);
```

Uneven work is assigned to threads particularly in the `match` kernel where threads that do not start a suitable reduction pattern return immediately while others require multi-index hopping until discovery is terminated.

`relink` also presents significant work-imbalance because this kernel logically removes tombstones, but for gates that are not affected by tombstones, they can simply return immediately without rewriting their neighbor pointers.

<a id="hadamard-reductions"></a>

### Hadamard Reductions

To parallelize this, we split the optimization into a matching phase and an apply phase.

<figure id="fig:match_apply">
<img src="figures/match_apply.png" style="width:95.0%" />
<figcaption>Resolution of contending circuit writes</figcaption>
</figure>

In the match phase, we ran a thread per gate in the circuit. For each thread, it will check if it is an <span class="math">\(H\)</span>-gate, and check for the 3 cases of optimization. Upon a successful scan, the thread will attempt to claim the gates within its optimization span by setting its id value on the gates’ indices in a separate array that tracks the potential owner of each gate. We resolve potential conflicts by having the thread with the smaller id retain control of the gate.

In the apply phase, each thread will find the appropriate starting point and apply the optimization that was identified in the match phase. In general, for operator fusion (like <span class="math">\(R_z\)</span>), the earliest gate is kept, while the rest of the fused gates are converted to tombstones.

<a id="single-and-double-qubit-gate-reductions"></a>

### Single and Double-qubit Gate Reductions

The parallel implementation of these reductions largely follows that of the Hadamard pattern discovery. However, these two require a larger search space because of the necessity to consider commutation rules (see Figure <a href="#fig:commutation-rules" data-reference-type="ref" data-reference="fig:commutation-rules">2</a>).

However, we bound the number of gates we commute over by 64 as a measure to reduce the memory burden of a single thread. This is the single largest explanatory factor for why our implementation observes worse total reduction than others as we do not consider the entire search space of commutations.

Like the Hadamard pattern, only the thread that starts at the pattern will try to write that it owns a possible cancellation pattern in the `match` step. In the fused implementation, this `match` and `apply` behavior is actually done all in parallel across the first three rewrite rules.

<a id="pauli-gate-propagation"></a>

### Pauli Gate Propagation

In the effort to unlock other local optimizations, two Pauli gates, <span class="math">\(X\)</span> and <span class="math">\(RZ(\pi)\)</span> can be “pushed” to the end of the circuit.

<figure id="fig:pauli_propagation">
<img src="figures/pauli_propagation.png" style="width:95.0%" />
<figcaption>Pauli propagation rewrite rules</figcaption>
</figure>

Not listed above is the transformation that <span class="math">\(HX \rightarrow ZH\)</span>. This is why our implementation tracks a carry for <span class="math">\(Z\)</span> as well as <span class="math">\(X\)</span>.

In the original Nam paper [\[1\]](#ref-nam2018), this was done as a part of subroutine 4. However, after empirical consideration, we considered that all of the other rewrites in the subroutines do not generate new <span class="math">\(X\)</span> gates, such that this step only need be performed once.

So it is done once after our first run through of subroutine 4 but not again.

<a id="rotation-merging"></a>

### Rotation Merging

<figure id="fig:rotation-merging">
<img src="figures/rotation-merging.png" style="width:95.0%" />
<figcaption>Rotation merging schematic used by our optimizer.</figcaption>
</figure>

On principle, we merge rotation gates (Rz) if they are acting on the same phase polynomial combination of the input. We have dissected this into the following policy

- In the beginning, represent the state of the first gate in each qubit with a randomly generated 128-bit integer

- Propagate this value to the next <span class="math">\(X\)</span> or <span class="math">\(R_z\)</span> gate

- Upon reaching a <span class="math">\(CNOT\)</span> gate, propagate the original bitstring state in the control qubit, and propagate the XOR of the bitstring of both control and target inputs for the target output

- Upon reaching an <span class="math">\(H\)</span> gate, propagate a new randomly generated 128-bit integer

This strategy splits into separate labeling and merging phases. The labeling phase is responsible for returning a list of list of <span class="math">\(Rz\)</span> gates that are embodied by the same 128-bit integer state. The merging phase merges all <span class="math">\(R_z\)</span> gates under the same phase polynomial into the first <span class="math">\(R_z\)</span> gate in the gates sequence, and converts the rest to tombstones.

Initially, we parallelized the merging phase by running a thread for each group of <span class="math">\(R_z\)</span> gates, since different groups have no contention for data with each other. This is done by flattening the list of lists into a single of <span class="math">\(R_z\)</span> gate indices, and then passing in the group boundaries within the flattened list for the CUDA thread to correspond to.

Next, we made an altered gate-parallel implementation where we launched a thread per-<span class="math">\(RZ\)</span> gate. We first needed to precompute the bit strings for the qubits at the start and after each of the <span class="math">\(H\)</span> gates, but then for every <span class="math">\(RZ\)</span> gate, we retroactively compute its bit string by walking its qubit wire and all of the neighboring wires that feed CNOT into its wires as target. This approach favors broader parallelism with more repeated work but empirically was much faster than the serial approach. It then relies on a thrust CUDA-native stable sorting algorithm to identify like bit strings and then elects the first of each to be the combined <span class="math">\(RZ\)</span> gate [\[9\]](#ref-thrust2022).

<a id="compaction-and-relinking"></a>

### Compaction and Relinking

Relinking and compaction separate the logical and physical removal of tombstoned gates. First, recall that gates are stored in a struct-of-array style and are updated to gate type, tombstone, when they are no longer logically needed in the circuit.

`relink` is performed by a gate-parallel kernel which launches a thread per gate. If and only if the gate has a predecessor or successor that is a tombstone, does it walk its qubit wire to find the next non-tombstone to point to. So large work-imbalance may be introduced here.

We separate this logical relinking as distinct from the `apply` kernel for the following reason. If relinking were to be done in the `apply` phase, then it would need reserve a “lock” or claim an owning pattern over its neighbor to the left and right of all of the gates it acts upon in case it tombstones them. This could introduce the contention of two disjoint but adjacent gate patterns and therefore necessitate more rewrite rounds.

Compaction is deferred to once after the entire optimization run and is largely done for the ease of writing the circuit back to its output. Compaction was originally thought to be a vital step to do frequently to enable greater locality of index hopping in the struct of arrays model. However, its expensive serial runtime strongly outweighed any benefit observed. Therefore, at present it is done once at the end and could be even removed in a future implementation if the script that writes the output is wired to ignore tombstones.

<a id="other-optimizations"></a>

### Other Optimizations

<figure id="fig:fused_flowchart">
<img src="figures/fused_flowchart.png" style="width:95.0%" />
<figcaption>Order of optimization subroutines in fused approach</figcaption>
</figure>

On top of optimizing the separate heuristic checks in the Nam, we also investigated fusing the heuristic check for optimizations 1 to 3 together rather than look for them in separate stages. The motivation was to help reduce the total number of rounds of optimizations and quicker convergence.

<a id="sec:results"></a>

## Results

<a id="experimental-setup"></a>

### Experimental Setup

Table <a href="#tab:current-configuration" data-reference-type="ref" data-reference="tab:current-configuration">1</a> summarizes the verified current machine and build configuration used for the experiments.

We ran our optimizer on the 32 POPQC test cases [\[2\]](#ref-popqc2025), [\[3\]](#ref-popqc-code) (benchmark source: <https://github.com/UmutAcarLab/popqc>), and verified the equivalence (up to a global phase) of our compressed circuit with the original circuit with QCEC [\[7\]](#ref-qcec2021), [\[8\]](#ref-qcec-code) (software: <https://github.com/munich-quantum-toolkit/qcec>).

<div id="tab:current-configuration" markdown="1">

| Parameter | Verified current configuration |
|:---|:---|
| Machine | `ghc38.ghc.andrew.cmu.edu` |
| CPU | Intel Core i7-9700, 3.00 GHz base frequency |
| CPU cores / hardware threads | 8 physical cores / 8 hardware threads; one socket |
| GPU | NVIDIA GeForce RTX 2080; 8 GiB device memory; compute capability 7.5 |
| System RAM | 15.45 GiB reported by the operating system |
| CUDA toolkit | CUDA 11.7, NVCC V11.7.99 |
| NVIDIA driver | 550.67; `nvidia-smi` reports CUDA support up to 12.4 |
| Host compiler | GCC 9.5.0 (`g++-9`) for the verified FP64 build |
| Build flags | `nvcc -ccbin g++-9 -std=c++17`; no explicit optimization-level or GPU-architecture flags in this build command |
| Angle representation | FP64 pi coefficient and radian remainder on CPU/GPU; 17-significant-digit QASM output |
| GPU launch configuration | Default 256 threads per block |
| Fused verification options | `–fused –link-mode per-gate-1234`; three fused local sweeps followed by Routine 4 per round; repeat to convergence; one final compaction |

Verified current hardware and FP64 build configuration, inspected on December 10, 2026. These observations do not establish the build or machine configuration of historical datasets that lack run metadata. The source revision is a base commit plus a modified working tree, not a clean release.

</div>

The benchmark set combines compact arithmetic and Toffoli circuits, QFT, QAOA, VQE, and Hamiltonian-simulation circuits with larger POPQC workloads, including Grover, HHL, Shor, and NWQ circuits.

The default cohort selects the 32 input circuits living in the POPQC repository as the canonical set of circuits. This 32-circuit suite spans 5–60 qubits and 6,000–approximately 5.95 million gates.

<a id="metrics-and-measurement-method"></a>

### Metrics and Measurement Method

We define speedup as
<div class="math" markdown="1">\[S = \frac{T_{\mathrm{baseline}}}{T_{\mathrm{QCOG}}},\]</div>
and gate-count reduction as
<div class="math" markdown="1">\[R = 100
    \frac{G_{\mathrm{in}}-G_{\mathrm{out}}}{G_{\mathrm{in}}}.\]</div>

We largely refer to runtime as total wall clock time from the start of the optimizer; so its first host call of `optimize` to when the circuit’s last call to `compact` is made. We do not count the reading of the circuit from its *.qasm* file, nor its writing back out.

<a id="correctness-and-optimization-quality"></a>

### Correctness and Optimization Quality

<div id="tab:verification-results" markdown="1">

| Verification Result                 | Count |
|:------------------------------------|------:|
| Pass: equivalent                    |     4 |
| Pass: equivalent up to global phase |    20 |
| Timeout                             |     8 |
| Total                               |    32 |

Equivalence verification results for 32 benchmark circuits. Timeouts indicate inconclusive checks exceeding the 600-second limit per circuit.

</div>

To verify the correctness of our optimizer, we used the QCEC benchmark [\[7\]](#ref-qcec2021) to determine the equivalence between two different circuits. It will return "pass" for a pair of circuits that are either completely equivalent, which means they have exactly the same phase, or "equivalent up to a global phase", which means they will collapse to the basis states with same probabilities but both circuits may possess different phases.

Of the 32 benchmark circuits, 24 were verified as equivalent: 4 exactly and 20 up to a global phase. The remaining 8 exceeded the 600-second verification limit per circuit and are therefore reported as inconclusive, and not verification failures. These timeouts occurred in the larger HHL, binary welded-tree, and square-root benchmarks. Their circuit sizes and the sensitivity of decision-diagram-based equivalence checking to gate ordering likely contributed to the verification cost, rather non-equivalence.

<a id="comparison-with-reference-optimizers"></a>

### Comparison with Reference Optimizers

<a id="tab:cpu-comparison"></a>

**QCOG vs. CPU on 12-circuit suite**

| Method | Mean Runtime (s) | Mean Gate Reduction (%) |
|:---|---:|---:|
| QCOG (GPU) | 0.812 | 44.44 |
| VOQC (CPU Nam-only) | 116.431 | 51.51 |
| POPQC (CPU SOTA) | 9.919 | 49.47 |

The two reference optimizers that we compare against are POPQC, which is a recursive cut-and-meld [\[2\]](#ref-popqc2025) algorithm that is highly parallelizable. This approach requires calling an optimizer oracle to locally optimize small series of layers of the circuit. Said POPQC implementation calls a Rust written high performance CPU oracle of VOQC [\[4\]](#ref-voqc2021) which is a largely faithful instantiation of the Rust rewrite rules.

Then the VOQC baseline is simply passing the entire circuit to this VOQC executable.

Notably, we perform significantly faster than both the VOQC and the POPQC optimizers. As noted in above discourse, our gate reduction is slightly worse, but this arises from the capped budget of commutation search space.

Table <a href="#tab:cpu-comparison" data-reference-type="ref" data-reference="tab:cpu-comparison">3</a> looks at only a 12-circuit subset where the serial implementaiton did not time out, because that was the observed behavior on the 20 other circuits in the POPQC benchmark suite.

<a id="performance-across-problem-sizes"></a>

### Performance Across Problem Sizes

<figure id="fig:vs_popqc">
<img src="figures/runtime_comparison.png" style="width:95.0%" />
<figcaption>Runtime comparison to POPQC.</figcaption>
</figure>

Compared to a state-of-the-art parallel optimizer, POPQC, we note that we significantly outperform on all circuit sizes.

Notably, for much of our development, our runtime speed-up on smaller circuits was much worse, even negative to POPQC. This can be largely explained by the overhead of kernel launches.

However, after iterative improvements causing rapid reductions in bottlenecks, we have found that circuits of all tested sizes; between 5 and 60 qubit circuits, and between  5,800 and  6,000,000 total gates; we outperformed the CPU model.

<a id="cpu-versus-serial-gpu-work"></a>

### CPU versus Serial GPU Work

For many of our intermediate implementations before we arrived at our final solution, we had extensive serial implementations of rotation merging, gate compaction, and gate relinking.

<figure id="fig:serial_gpu_vs_cpu">
<img src="figures/serial_gpu_vs_cpu.png" style="width:95.0%" />
<figcaption>Serial work on CPU vs. GPU.</figcaption>
</figure>

Thus we considered whether performing said operations on host code (CPU) would outperform that of a single CUDA thread. Understanding that the given power of a single GPU thread is significantly less than that of the CPU thread, the trade-off then came down to whether the cost of data movement onto CPU was overall worthwhile.

The ablation performed above in (Figure <a href="#fig:serial_gpu_vs_cpu" data-reference-type="ref" data-reference="fig:serial_gpu_vs_cpu">9</a>) demonstrated that large serial work was better off on host code. However, for our final implementation, we were able to make enough of this serial work parallelizable, such that the trade-off made small GPU work the choice.

<a id="compaction-ablation"></a>

### Compaction Ablation

<figure id="fig:compaction_comparison">
<img src="figures/compaction_comparison.png" style="width:95.0%" />
<figcaption>Speed-up from deferred compaction.</figcaption>
</figure>

The starkest and most clear speed-up we found in an ablation study arose from the reduction in our frequency of physical compaction.

Given that compaction exists strictly to remove tombstones physically and not logically, it is not necessary to perform any gate reduction rules. In theory, it would help make the circuit more compaction such that the index hops are closer, however we did not observe that this trade-off was worth it at all.

The choice to compact once after the entire run of the optimizer proved clear.

<a id="connectivity-maintenance-ablation"></a>

### Connectivity Maintenance Ablation

<figure id="fig:linking_comparison">
<img src="figures/linking_comparison.png" style="width:95.0%" />
<figcaption>Speed-up from different relinking strategies.</figcaption>
</figure>

In between fully serial code and per-gate parallelism, we tinkered with per-qubit parallelism for much of our development. The thought was that if you’re logically removing tombstones, this could be accomplished by launching a thread for each qubit and then fixing the neighbor pointers when you encounter a tombstone.

<figure id="fig:relink-profile">
<img src="figures/grovern9-relink-log.png" style="width:95.0%" />
<figcaption>Profiling of <code>grover_n9</code> circuit.</figcaption>
</figure>

However, once we profiled a couple of candidate large circuits, we noted that the bottleneck appeared to be this expensive and frequent relinking.

So the decision was made to ablate faster relinking approaches. An option we considered was fusing relinking into the apply kernel, but this required reserving the predecessor and successor of patterns that we desired to match which caused extra rounds of convergence due to contention.

<figure id="fig:grover-final">
<img src="figures/grover-final.png" style="width:95.0%" />
<figcaption>Profiling of <code>grover_n9</code> circuit; final implementation.</figcaption>
</figure>

The final solution we arrived at was the per-gate launch of relinking, where we only need to patch tombstones if a given gate was the neighbor to one. Notice that the relinking time is almost entirely reduced.

<a id="fused-scheduling-ablation"></a>

### Fused Scheduling Ablation

We ran the POPQC test cases on the optimizer running on Light sequence vis-a-vis the optimizer running with the fused kernel described in section 3.9.

<figure id="fig:stage-by-size">
<img src="figures/stage_by_size.png" style="width:95.0%" />
<figcaption>Stage-wise runtime breakdown as a function of circuit size.</figcaption>
</figure>

Our hypothesis was that the fused kernel might be able to detect more patterns to be matched per round, and thus reduce the number of rounds required to achieve convergence.

However, the data demonstrates a small 1.15x geometric-mean speedup for the fused kernel optimizer, and Figure 12 shows that both optimizers behave similarly with large test cases (circuits containing at least 100,000 gates), while the fused kernel optimizer performs slightly better on medium-sized circuits.

<a id="bottlenecks-and-limits-to-speedup"></a>

### Bottlenecks and Limits to Speedup

| Phase              | Time (ms) | Total (%) |
|:-------------------|----------:|----------:|
| Phases 1–3         |     0.756 |      22.3 |
| Relinking          |     0.292 |       8.6 |
| Phase 4 (RZ merge) |     1.781 |      52.5 |
| Pauli propagation  |     0.239 |       7.0 |
| Compaction         |     0.324 |       9.6 |
| Total              |     3.392 |     100.0 |

Runtime breakdown by optimization phase for the Grover <span class="math">\(n=9\)</span> circuit.

Observing the `grover_n9` circuit (see Figure <a href="#fig:grover-final" data-reference-type="ref" data-reference="fig:grover-final">13</a>), we can see that the longest stretches of time are dedicated to the stage 4 optimization: phase-polynomial reduction. We have successfully reduced the runtime of the relinking and compacting phases such that the largest un-addressed piece is that of the retroactive labeling of bit strings.

Phases 1-3 are entirely made gate-parallel so remaining speed-up would have to be in terms of better cache re-use or access patterns. Pauli propagation is done serially but does not dominate an extensive amount of time.

<a id="discussion-limitations-and-future-work"></a>

### Discussion, Limitations, and Future Work

GPU presented a highly suitable target for this parallelizable work. Not only were the per-gate local rewrites able to be made incredibly fast with kernel launches, but less intuitive and seemingly serial work could be represented as per-gate parallel operations. These including logically removing tombstones as well as circuit compaction.

Limitations including comparing our results against only one state-of-the-art optimizer, POPQC. Additionally, the serial-only Nam et al. CPU run is not maximally optimized for CPU work. It lives as an executable in the POPQC repository designed to be called on local rewrites only. Another limitation is that VOQC itself is only a common instantiation of the Nam et al. rules as opposed to be a completely faithful version of them.

Additionally, extensive profiling on nsight compute remains. The large amount of optimizations were made looking at overall wall-clock. A more thorough understanding of the GPU behavior could unlock more optimizations.

Future works would be determining a largely gate-parallel implementation of the step 4: phase polynomial reduction. Additionally, an implementation of the “Heavy” version of the Nam et al. optimizer. That was initially a stretch goal and remains as such.

The last future work would be an adaptive scheduler which decides to do kernel launches if the circuit is sufficiently large, otherwise does CPU execution on smaller inputs. This arises from the fact that we observed relatively worse performance for our GPU implementation on smaller circuits.

## References

<a id="ref-nam2018"></a>

[1] Y. Nam, N. J. Ross, Y. Su, A. M. Childs, and D. Maslov, “Automated optimization of large quantum circuits with continuous parameters,” *npj Quantum Information*, vol. 4, art. 23, 2018. <https://doi.org/10.1038/s41534-018-0072-4>.

<a id="ref-popqc2025"></a>

[2] P. Liu, J. Arora, M. Xu, and U. A. Acar, “POPQC: Parallel Optimization for Quantum Circuits,” in *Proceedings of the 37th ACM Symposium on Parallelism in Algorithms and Architectures (SPAA ’25)*, 2025, pp. 269–283. <https://doi.org/10.1145/3694906.3743325>.

<a id="ref-popqc-code"></a>

[3] U. A. Acar Lab, “POPQC source code and benchmark circuits.” <https://github.com/UmutAcarLab/popqc>.

<a id="ref-voqc2021"></a>

[4] K. Hietala, R. Rand, S.-H. Hung, X. Wu, and M. Hicks, “A Verified Optimizer for Quantum Circuits,” *Proceedings of the ACM on Programming Languages*, vol. 5, no. POPL, art. 37, 2021. <https://doi.org/10.1145/3434318>.

<a id="ref-qiskit2019"></a>

[5] Qiskit contributors, “Qiskit: An Open-source Framework for Quantum Computing,” Zenodo, version 0.7.2, 2019. <https://doi.org/10.5281/zenodo.2562111>.

<a id="ref-openqasm2017"></a>

[6] A. W. Cross, L. S. Bishop, J. A. Smolin, and J. M. Gambetta, “Open Quantum Assembly Language,” arXiv:1707.03429, 2017. <https://arxiv.org/abs/1707.03429>.

<a id="ref-qcec2021"></a>

[7] L. Burgholzer and R. Wille, “QCEC: A JKQ tool for quantum circuit equivalence checking,” *Software Impacts*, vol. 7, art. 100051, 2021. <https://doi.org/10.1016/j.simpa.2020.100051>.

<a id="ref-qcec-code"></a>

[8] Munich Quantum Toolkit, “MQT QCEC: A Tool for Quantum Circuit Equivalence Checking.” <https://github.com/munich-quantum-toolkit/qcec>.

<a id="ref-thrust2022"></a>

[9] NVIDIA, “Thrust: CUDA C++ Template Library,” CUDA Toolkit 11.7 documentation, 2022. <https://docs.nvidia.com/cuda/archive/11.7.0/thrust/index.html>.



<a id="sec:contributions"></a>

## List of Work by Each Student, and Distribution of Total Credit

<a id="noah-ford"></a>

### Noah Ford

Primary author rewrite rule 1, Pauli gate propagation, compaction and relinking. Designed delayed compaction and per-gate relinking optimizations.

<a id="changxiang-gao"></a>

### Changxiang Gao

Primary author of rewrite rules 2,3,4 as well as circuit equivalence verification. Designed kernel fusion optimization.

<a id="distribution-of-total-credit"></a>

### Distribution of Total Credit

<span class="math">\(50\%\)</span> and <span class="math">\(50\%\)</span>. This was a strong collaborative effort.

[^1]: The serial CPU baseline completed only 12 of the 32 cases; it timed out on the remaining 20. The CPU comparison therefore uses the 12 completed circuits.

[^2]: A phase polynomial represents accumulated circuit phase as a sum of parity functions of the input bits. Rotations associated with the same parity function can be combined by adding their angles; see Nam et al. [\[1\]](#ref-nam2018).

<script async src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-chtml.js"></script>
