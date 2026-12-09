#!/usr/bin/env python3
"""Independently check every candidate against one unchanged input using QCEC.

Accept only fixed-width, fixed-wire-order, numeric, unitary circuits. Each QCEC
check runs in a separate process, with a hard deadline and optional Unix address
space limit. Probabilistic/inconclusive results never count as verified.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

STRONG = {"equivalent", "equivalent_up_to_global_phase"}
EXIT = {"verified_equivalent": 0, "approximately_equivalent": 0,
        "not_equivalent": 1, "inconclusive": 2, "timeout": 2,
        "resource_limit": 2, "unsupported": 3, "error": 3}


def classify(backend, approximate=False):
    """Use the overall criterion, never a successful individual simulation."""
    if backend in STRONG:
        return "approximately_equivalent" if approximate else "verified_equivalent"
    if backend == "not_equivalent":
        return "not_equivalent"
    return "inconclusive"


class Unsupported(ValueError):
    pass


NUMBER = re.compile(r"(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?")
IDENTIFIER = re.compile(r"[^\W\d]\w*", re.UNICODE)


def normalize_spacing(source, target):
    """Only space parameter tokens; preserve values, exponent signs, and comments.

    QCEC 3.12's parser can tokenize `pi-0.125` as a constant followed by a
    signed FloatLiteral, rather than binary subtraction. Spacing tokens makes
    the intended standard-QASM expression unambiguous without evaluating it.
    """
    depth, quoted, escaped, changed = 0, False, False, 0
    with open(source) as original, open(target, "w") as normalized:
        for line in original:
            pieces, i = [], 0
            while i < len(line):
                char = line[i]
                if quoted:
                    pieces.append(char)
                    if char == '"' and not escaped:
                        quoted = False
                    escaped = char == "\\" and not escaped
                    i += 1
                elif line[i:i+2] == "//":
                    pieces.append(line[i:])
                    break
                elif char == '"':
                    quoted, escaped = True, False
                    pieces.append(char)
                    i += 1
                elif char == "(":
                    depth += 1
                    pieces.append(" ( ")
                    i += 1
                elif char == ")":
                    depth -= 1
                    pieces.append(" ) ")
                    i += 1
                elif depth > 0:
                    if char.isspace():
                        i += 1
                        continue
                    token = NUMBER.match(line, i) or IDENTIFIER.match(line, i)
                    if token:
                        pieces.append(token[0] + " ")
                        i = token.end()
                    else:
                        pieces.append(" " + char + " ")
                        i += 1
                else:
                    pieces.append(char)
                    i += 1
            result = "".join(pieces)
            changed += result != line
            normalized.write(result)
    return changed


def worker(job):
    result = {"status": "error"}
    try:
        if job["memory_mib"]:
            import resource
            requested = job["memory_mib"] * 1024 * 1024
            _, hard = resource.getrlimit(resource.RLIMIT_AS)
            applied = requested if hard == resource.RLIM_INFINITY else min(requested, hard)
            resource.setrlimit(resource.RLIMIT_AS, (applied, applied))
            result["applied_address_space_limit_mib"] = applied // (1024 * 1024)

        from importlib.metadata import version
        from mqt import qcec
        from mqt.core import load

        result["versions"] = {name: version(name) for name in ("mqt.qcec", "mqt-core", "numpy")}
        circuits = []
        result["imports"] = []
        for role, path in zip(("reference", "candidate"), (job["reference"], job["candidate"])):
            # File snapshots live in a temporary directory. Only qelib1.inc is
            # supported; do not accidentally change custom-include resolution.
            found_version = False
            with open(path) as source:
                for line in source:
                    code = line.split("//", 1)[0].strip()
                    version_declaration = re.match(r"OPENQASM\s+([^;]+);", code)
                    if version_declaration:
                        found_version = True
                        if version_declaration[1].strip() != "2.0":
                            raise Unsupported("this adapter currently requires OpenQASM 2.0")
                    for include in re.finditer(r'\binclude\s+"([^"]+)"', code):
                        if include[1] != "qelib1.inc":
                            raise Unsupported("only self-contained OpenQASM 2 plus qelib1.inc is supported")
            if not found_version:
                raise Unsupported("an explicit OPENQASM 2.0 header is required")
            imported = Path(path).with_suffix(".import.qasm")
            changes = normalize_spacing(path, imported)
            result["imports"].append({"role": role, "normalization": "parameter-token spacing only",
                                      "changed_lines": changes, "sha256": file_hash(imported)})
            circuit = load(imported)
            if not circuit.is_variable_free():
                raise Unsupported("unbound symbolic parameters require a separate verification contract")
            if circuit.num_ancilla_qubits or circuit.num_garbage_qubits:
                raise Unsupported("ancilla/garbage semantics must be specified explicitly")
            identity = {q: q for q in range(circuit.num_qubits)}
            if dict(circuit.initial_layout.items()) != identity or dict(circuit.output_permutation.items()) != identity:
                raise Unsupported("nonidentity layout metadata requires an explicit wire mapping")
            if any(not operation.is_unitary() for operation in circuit):
                raise Unsupported("measurement/reset/classical or other nonunitary operations are outside this check")
            circuits.append(circuit)
        if circuits[0].num_qubits != circuits[1].num_qubits:
            raise Unsupported("different qubit counts require an explicit ancilla/interface contract")
        result["qubits"] = circuits[0].num_qubits
        options = dict(
            method=job["method"], timeout=max(0.001, job["timeout"] * 0.8),
            parallel=job["threads"] > 1, nthreads=job["threads"],
            numerical_tolerance=job["numerical_tolerance"],
            trace_threshold=job["trace_threshold"], fidelity_threshold=job["trace_threshold"],
            check_partial_equivalence=False, elide_permutations=False,
            reconstruct_swaps=False, backpropagate_output_permutation=False,
            remove_diagonal_gates_before_measure=False, transform_dynamic_circuit=False,
            seed=618,
        )
        if job["max_distance"] is not None:
            options.update(check_approximate_equivalence=True,
                           approximate_checking_threshold=job["max_distance"],
                           run_simulation_checker=False, run_zx_checker=False)
        else:
            options["check_approximate_equivalence"] = False
        backend = qcec.verify(circuits[0], circuits[1], **options).json()
        result.update(status=classify(backend.get("equivalence"), job["max_distance"] is not None),
                      backend_equivalence=backend.get("equivalence"), backend=backend,
                      backend_options=options)
    except Unsupported as error:
        result.update(status="unsupported", error=str(error))
    except Exception as error:
        message = str(error)
        resource_error = isinstance(error, MemoryError) or any(
            text in message.lower() for text in ("bad_alloc", "cannot allocate memory", "out of memory"))
        result.update(status="resource_limit" if resource_error else "error",
                      error=f"{type(error).__name__}: {message}")
    print(json.dumps(result))


def file_hash(source):
    digest = hashlib.sha256()
    with Path(source).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot(source, target):
    shutil.copyfile(source, target)
    return file_hash(target)


def run_worker(job, directory):
    job_path = directory / "job.json"
    job_path.write_text(json.dumps(job))
    environment = os.environ.copy()
    # Leave the available thread budget to QCEC, not a BLAS import-time pool.
    environment.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    started = time.perf_counter()
    try:
        process = subprocess.run(
            [sys.executable, str(Path(__file__).resolve()), "--_worker", str(job_path)],
            capture_output=True, text=True, env=environment, timeout=job["timeout"])
        try:
            result = json.loads(process.stdout)
            if process.returncode or result.get("status") not in EXIT:
                raise ValueError("worker failed or returned an unknown status")
        except (ValueError, TypeError):
            result = {"status": "error", "error": f"worker failed (exit {process.returncode})",
                      "worker_stdout": process.stdout[-4000:]}
        if process.stderr:
            result["worker_stderr"] = process.stderr[-8000:]
    except subprocess.TimeoutExpired:
        result = {"status": "timeout", "error": "hard deadline expired; worker terminated"}
    result["worker_wall_seconds"] = time.perf_counter() - started
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("--candidate", action="append", required=True, metavar="LABEL=FILE")
    parser.add_argument("--json", type=Path, help="save JSON here; otherwise write JSON to stdout")
    parser.add_argument("--timeout", type=float, default=30, help="hard seconds per candidate, including import/load")
    parser.add_argument("--memory-mib", type=int, default=2048, help="Unix worker address-space limit; 0 disables it")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--method", choices=("auto", "alternating", "construction", "zx", "simulation"), default="auto")
    parser.add_argument("--numerical-tolerance", type=float, default=1e-12)
    parser.add_argument("--trace-threshold", type=float, default=1e-8)
    parser.add_argument("--max-distance", type=float, help="explicit approximate projective Hilbert-Schmidt threshold")
    args = parser.parse_args()
    if args.threads < 1 or args.memory_mib < 0 or any(
        not math.isfinite(x) or x <= 0 for x in
        (args.timeout, args.numerical_tolerance, args.trace_threshold)):
        parser.error("threads/time/tolerances must be positive; memory limit must be nonnegative")
    if args.max_distance is not None and (not math.isfinite(args.max_distance) or not 0 <= args.max_distance <= 1):
        parser.error("max-distance must be finite and between 0 and 1")
    if args.max_distance is not None and args.method not in ("auto", "alternating", "construction"):
        parser.error("approximate mode requires auto, alternating, or construction")
    candidates = {}
    for item in args.candidate:
        label, separator, path = item.partition("=")
        if not separator or not label or not path or label in candidates:
            parser.error("each candidate needs a unique LABEL=FILE")
        candidates[label] = Path(path)
    report = {
        "schema_version": 1, "reference": str(args.original),
        "scope": "all inputs, same qubit count/order, full unitary up to one global phase",
        "mode": "approximate" if args.max_distance is not None else "numerical_equivalence",
        "metric": "projective_hilbert_schmidt" if args.max_distance is not None else "qcec_numerical_equivalence",
        "limits": {"hard_timeout_seconds": args.timeout, "address_space_mib": args.memory_mib},
        "tolerances": {"numerical": args.numerical_tolerance, "trace": args.trace_threshold,
                       "max_distance": args.max_distance}, "results": {},
    }
    with tempfile.TemporaryDirectory(prefix="qcog-equivalence-") as temp:
        directory = Path(temp)
        reference = directory / "reference.qasm"
        try:
            report["reference_sha256"] = snapshot(args.original, reference)
        except OSError as error:
            for label, path in candidates.items():
                report["results"][label] = {"status": "error", "candidate": str(path), "error": str(error)}
        else:
            for i, (label, path) in enumerate(candidates.items()):
                copied = directory / f"candidate_{i}.qasm"
                try:
                    digest = snapshot(path, copied)
                    job = dict(reference=str(reference), candidate=str(copied),
                               timeout=args.timeout, memory_mib=args.memory_mib, threads=args.threads,
                               method=args.method, numerical_tolerance=args.numerical_tolerance,
                               trace_threshold=args.trace_threshold, max_distance=args.max_distance)
                    result = run_worker(job, directory)
                    result["candidate_sha256"] = digest
                except OSError as error:
                    result = {"status": "error", "error": str(error)}
                result["candidate"] = str(path)
                report["results"][label] = result
    encoded = json.dumps(report, indent=2) + "\n"
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(encoded)
        for label, result in report["results"].items():
            print(f"{label}: {result['status']} ({result.get('backend_equivalence', result.get('error', ''))})")
        print(f"JSON: {args.json}")
    else:
        print(encoded, end="")
    # Errors > unknown > a definite mismatch > verified under the chosen mode.
    return max(EXIT[result["status"]] for result in report["results"].values())


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--_worker":
        worker(json.loads(Path(sys.argv[2]).read_text()))
    else:
        raise SystemExit(main())
