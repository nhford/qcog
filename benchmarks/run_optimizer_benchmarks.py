#!/usr/bin/env python3
"""Run qcog on benchmark QASM files, optionally verify outputs, and write a CSV."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
import shutil
import subprocess
import sys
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


def resolve_binary(value: str) -> str:
    candidate = Path(value)
    if candidate.exists():
        return str(candidate.resolve())
    found = shutil.which(value)
    if found:
        return found
    raise FileNotFoundError(f"Optimizer executable not found: {value}")


def run_one(binary: str, input_dir: Path, circuit: Path, timeout: float,
            verification_dir: Path | None = None, verification_timeout: float = 60,
            verification_memory_mib: int = 2048) -> dict[str, object]:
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
    artifacts = (verification_dir / circuit.relative_to(input_dir).with_suffix("")
                 if verification_dir is not None else None)
    if artifacts is not None:
        row.update(verification_status="not_run", verification_seconds="",
                   backend_equivalence="", verification_report=str(artifacts / "equivalence.json"),
                   verification_error="")

    start = time.perf_counter()
    try:
        with tempfile.TemporaryDirectory(prefix="qcog-bench-") as temp_dir:
            optimizer_input = circuit.resolve()
            optimized = (artifacts or Path(temp_dir)) / "optimized.qasm"
            if artifacts is not None:
                artifacts.mkdir(parents=True, exist_ok=True)
                (artifacts / "equivalence.json").unlink(missing_ok=True)
                optimizer_input = artifacts / "original.qasm"
                shutil.copyfile(circuit, optimizer_input)
            with optimized.open("w", encoding="utf-8") as output:
                result = subprocess.run(
                    [binary, "-f", str(optimizer_input)],
                    stdout=output,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=timeout,
                    check=False,
                )

            row["wall_seconds"] = round(time.perf_counter() - start, 6)
            if artifacts is not None:
                (artifacts / "optimizer.log").write_text(result.stderr, encoding="utf-8")
            if result.returncode != 0:
                row["status"] = "optimizer_error"
                row["error"] = " ".join(result.stderr.split())[-2000:]
                return row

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
            if artifacts is not None:
                checker = Path(__file__).resolve().parents[1] / "verification/check_circuits.py"
                verify_start = time.perf_counter()
                try:
                    checked = subprocess.run(
                        [sys.executable, str(checker), str(optimizer_input),
                         "--candidate", f"qcog={optimized}",
                         "--timeout", str(verification_timeout),
                         "--memory-mib", str(verification_memory_mib),
                         "--json", str(artifacts / "equivalence.json")],
                        capture_output=True, text=True, timeout=verification_timeout + 30,
                    )
                    (artifacts / "checker.log").write_text(
                        checked.stdout + checked.stderr, encoding="utf-8")
                    report = json.loads((artifacts / "equivalence.json").read_text())
                    verdict = report["results"]["qcog"]
                    row["verification_status"] = verdict["status"]
                    row["backend_equivalence"] = verdict.get("backend_equivalence", "")
                    row["verification_error"] = verdict.get("error", "")
                    if verdict["status"] == "verified_equivalent" and checked.returncode != 0:
                        row["verification_status"] = "error"
                        row["verification_error"] = f"Checker exited {checked.returncode} despite a success verdict"
                except subprocess.TimeoutExpired:
                    row["verification_status"] = "timeout"
                    row["verification_error"] = "Checker process exceeded its outer deadline"
                except (OSError, ValueError, KeyError, TypeError) as error:
                    row["verification_status"] = "error"
                    row["verification_error"] = str(error)
                row["verification_seconds"] = round(time.perf_counter() - verify_start, 6)
                # Keep every report/log, and both QASM files for all non-passes.
                if row["verification_status"] == "verified_equivalent":
                    optimizer_input.unlink()
                    optimized.unlink()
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
    parser.add_argument("--verify", action="store_true", help="check each output against its input using QCEC")
    parser.add_argument("--verification-dir", default="verification-results",
                        help="per-circuit JSON/logs and QASM for non-passes (default: verification-results)")
    parser.add_argument("--verification-timeout", type=float, default=60,
                        help="hard QCEC worker seconds per circuit (default: 60)")
    parser.add_argument("--verification-memory-mib", type=int, default=2048,
                        help="QCEC worker address-space limit; 0 disables it (default: 2048)")
    args = parser.parse_args()
    if any(not math.isfinite(value) or value <= 0 for value in (args.timeout, args.verification_timeout)):
        parser.error("timeouts must be positive and finite")
    if args.verification_memory_mib < 0:
        parser.error("verification memory limit must be nonnegative")

    input_dir = Path(args.input_dir).resolve()
    if not input_dir.is_dir():
        parser.error(f"input directory does not exist: {input_dir}")
    try:
        binary = resolve_binary(args.binary)
    except FileNotFoundError as error:
        parser.error(str(error))

    verification_dir = Path(args.verification_dir).resolve() if args.verify else None
    if verification_dir is not None and input_dir.is_relative_to(verification_dir):
        parser.error("verification directory cannot be the benchmark root or its ancestor")
    if args.verify:
        try:
            from importlib.metadata import version
            version("mqt.qcec")
        except ImportError:
            parser.error("QCEC is required: run this script with .venv-qcec/bin/python")
    circuits = sorted(
        path for path in input_dir.rglob("*.qasm")
        if "expected" not in path.relative_to(input_dir).parts
        and (verification_dir is None or not path.resolve().is_relative_to(verification_dir))
    )
    if not circuits:
        parser.error(f"no .qasm circuits found under {input_dir}")

    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    columns = [
        "circuit", "status", "qubits", "input_gates", "output_gates",
        "gates_removed", "reduction_percent", "rounds", "optimizer_stage_ms",
        "wall_seconds",
        *(f"input_{gate}" for gate in GATES),
        *(f"output_{gate}" for gate in GATES),
        "error",
    ]
    if args.verify:
        columns.extend(("verification_status", "backend_equivalence", "verification_seconds",
                        "verification_report", "verification_error"))

    exit_code = 0
    verdict_counts: dict[str, int] = {}
    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns)
        writer.writeheader()
        for index, circuit in enumerate(circuits, start=1):
            row = run_one(binary, input_dir, circuit, args.timeout, verification_dir,
                          args.verification_timeout, args.verification_memory_mib)
            writer.writerow(row)
            csv_file.flush()
            verification = ""
            if args.verify:
                verdict = str(row["verification_status"])
                verdict_counts[verdict] = verdict_counts.get(verdict, 0) + 1
                verification = f", QCEC={verdict}"
                category = {"verified_equivalent": 0, "not_equivalent": 1,
                            "inconclusive": 2, "timeout": 2, "resource_limit": 2}.get(verdict, 3)
                if row["status"] != "ok":
                    category = 2 if row["status"] == "timeout" else 3
                exit_code = max(exit_code, category)
            print(
                f"[{index}/{len(circuits)}] {row['status']}: {row['circuit']} "
                f"({row['input_gates']} -> {row['output_gates']} gates{verification})",
                flush=True,
            )

    print(f"Wrote {len(circuits)} circuit results to {output_path}")
    if args.verify:
        print("Verification totals: " + ", ".join(f"{key}={value}" for key, value in sorted(verdict_counts.items())))
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
