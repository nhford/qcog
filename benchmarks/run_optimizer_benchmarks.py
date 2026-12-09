#!/usr/bin/env python3
"""Run qcog over the repository's benchmark QASM files and write a CSV."""

from __future__ import annotations

import argparse
import csv
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path


GATES = ("h", "x", "cx", "rz")
GATE_LINE = re.compile(r"^\s*(h|x|cx|rz)\b", re.IGNORECASE)
QREG_LINE = re.compile(r"^\s*qreg\s+[A-Za-z_]\w*\s*\[\s*(\d+)\s*\]", re.IGNORECASE)
ROUNDS_LINE = re.compile(r"Light pass converged after\s+(\d+)\s+rounds\.")
STAGE_TIME = re.compile(r"time=([0-9]+(?:\.[0-9]+)?)\s+ms")


def qasm_counts(path: Path) -> dict[str, int]:
    counts = {gate: 0 for gate in GATES}
    with path.open(encoding="utf-8") as qasm:
        for line in qasm:
            line = line.split("//", 1)[0]
            match = GATE_LINE.match(line)
            if match:
                counts[match.group(1).lower()] += 1
    return counts


def qasm_qubits(path: Path) -> int:
    total = 0
    with path.open(encoding="utf-8") as qasm:
        for line in qasm:
            line = line.split("//", 1)[0]
            match = QREG_LINE.match(line)
            if match:
                total += int(match.group(1))
    return total


def estimated_runtime(path: Path) -> tuple[int, int, str]:
    """Use gate count × qubit count squared as a stable workload estimate."""
    gates = sum(qasm_counts(path).values())
    qubits = qasm_qubits(path)
    return gates * max(qubits, 1) ** 2, gates, path.as_posix()


def resolve_binary(value: str) -> str:
    candidate = Path(value)
    if candidate.exists():
        return str(candidate.resolve())
    found = shutil.which(value)
    if found:
        return found
    raise FileNotFoundError(f"Optimizer executable not found: {value}")


def run_one(
    binary: str,
    input_dir: Path,
    circuit: Path,
    timeout: float,
    save_qasm_dir: Path | None,
) -> dict[str, object]:
    before = qasm_counts(circuit)
    input_gates = sum(before.values())
    row: dict[str, object] = {
        "circuit": circuit.relative_to(input_dir).as_posix(),
        "status": "runner_error",
        "qubits": qasm_qubits(circuit),
        "input_gates": input_gates,
        "output_gates": "",
        "gates_removed": "",
        "reduction_percent": "",
        "rounds": "",
        "optimizer_stage_ms": "",
        "wall_seconds": "",
        "error": "",
    }
    for gate in GATES:
        row[f"input_{gate}"] = before[gate]
        row[f"output_{gate}"] = ""

    start = time.perf_counter()
    try:
        with tempfile.TemporaryDirectory(prefix="qcog-bench-") as temp_dir:
            optimized = Path(temp_dir) / "optimized.qasm"
            with optimized.open("w", encoding="utf-8") as output:
                result = subprocess.run(
                    [binary, "-f", str(circuit.resolve())],
                    stdout=output,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=timeout,
                    check=False,
                )

            row["wall_seconds"] = round(time.perf_counter() - start, 6)
            if result.returncode != 0:
                row["status"] = "optimizer_error"
                row["error"] = " ".join(result.stderr.split())[-2000:]
                return row

            if save_qasm_dir is not None:
                saved_qasm = save_qasm_dir / circuit.relative_to(input_dir)
                saved_qasm.parent.mkdir(parents=True, exist_ok=True)
                saved_qasm.write_text(optimized.read_text(encoding="utf-8"), encoding="utf-8")

            after = qasm_counts(optimized)
            output_gates = sum(after.values())
            row["status"] = "ok"
            row["output_gates"] = output_gates
            row["gates_removed"] = input_gates - output_gates
            row["reduction_percent"] = (
                round(100.0 * (input_gates - output_gates) / input_gates, 4)
                if input_gates
                else 0.0
            )
            for gate in GATES:
                row[f"output_{gate}"] = after[gate]

            rounds_match = ROUNDS_LINE.search(result.stderr)
            if rounds_match:
                row["rounds"] = int(rounds_match.group(1))
            row["optimizer_stage_ms"] = round(
                sum(float(value) for value in STAGE_TIME.findall(result.stderr)), 3
            )
    except subprocess.TimeoutExpired:
        row["status"] = "timeout"
        row["wall_seconds"] = round(time.perf_counter() - start, 6)
        row["error"] = f"Exceeded timeout of {timeout:g} seconds"
    except OSError as error:
        row["wall_seconds"] = round(time.perf_counter() - start, 6)
        row["error"] = str(error)
    return row


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="./qcog", help="qcog executable (default: ./qcog)")
    parser.add_argument("--input-dir", default="benchmarks", help="QASM benchmark root")
    parser.add_argument("--output", default="optimizer_results.csv", help="CSV output path")
    parser.add_argument(
        "--timeout", type=float, default=600,
        help="maximum seconds per circuit (default: 600)",
    )
    parser.add_argument("--save-qasm-dir", help="write optimized circuits under this directory")
    args = parser.parse_args()

    input_dir = Path(args.input_dir).resolve()
    if not input_dir.is_dir():
        parser.error(f"input directory does not exist: {input_dir}")
    try:
        binary = resolve_binary(args.binary)
    except FileNotFoundError as error:
        parser.error(str(error))

    circuits = sorted(
        path for path in input_dir.rglob("*.qasm")
        if "expected" not in path.relative_to(input_dir).parts
        and "hadamard" not in {part.lower() for part in path.relative_to(input_dir).parts}
    )
    circuits.sort(key=estimated_runtime)
    if not circuits:
        parser.error(f"no .qasm circuits found under {input_dir}")

    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_qasm_dir = Path(args.save_qasm_dir).resolve() if args.save_qasm_dir else None
    columns = [
        "circuit", "status", "qubits", "input_gates", "output_gates",
        "gates_removed", "reduction_percent", "rounds", "optimizer_stage_ms",
        "wall_seconds",
        *(f"input_{gate}" for gate in GATES),
        *(f"output_{gate}" for gate in GATES),
        "error",
    ]

    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns)
        writer.writeheader()
        for index, circuit in enumerate(circuits, start=1):
            row = run_one(binary, input_dir, circuit, args.timeout, save_qasm_dir)
            writer.writerow(row)
            print(
                f"[{index}/{len(circuits)}] {row['status']}: {row['circuit']} "
                f"({row['input_gates']} -> {row['output_gates']} gates)",
                flush=True,
            )

    print(f"Wrote {len(circuits)} circuit results to {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
