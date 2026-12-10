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
STAGE_LINE = re.compile(
    r"round\s+(\d+)\s+(NOT propagation|routine\s+(\d+)(?:\s+\(Rz phase merge\))?):"
    r"\s*gates\s+(\d+)\s+->\s+(\d+).*?time=([0-9]+(?:\.[0-9]+)?)\s+ms"
    r"(?:,\s*relink_before=([0-9]+(?:\.[0-9]+)?)\s+ms)?"
    r"(?:,\s*relink_after=([0-9]+(?:\.[0-9]+)?)\s+ms)?"
)
RZ_SUBPHASE_LINE = re.compile(
    r"RZ subphase round=(\d+) name=(.*?) kind=(.*?) work=(\d+) "
    r"time=([0-9]+(?:\.[0-9]+)?) ms"
)
STAGE_NAMES = {
    0: ("Pauli propagation", "P: Pauli"),
    1: ("Hadamard identity rewrites", "H: Hadamard"),
    2: ("H/X cancellation and Rz commuting merge", "S: H/X + Rz"),
    3: ("CNOT commutation search and cancellation", "C: CNOT commute"),
    4: ("Rz parity-group merge", "Z: Rz parity"),
}
COMPACTION_TOTAL = re.compile(r"Compaction total:\s+(\d+) calls,\s+([0-9.]+) ms")
CAPACITY_GROWTH = re.compile(r"Capacity growth:\s+(\d+) calls,\s+([0-9.]+) ms")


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


def write_timeline(
    stderr: str,
    output: Path,
    qubits: int,
    link_mode: str = "per-gate-1234",
) -> None:
    """Write stage, relink, and compaction intervals with their execution width."""
    rows = []
    elapsed = 0.0
    rz_subphases: dict[str, list[tuple[str, str, int, float]]] = {}
    for match in RZ_SUBPHASE_LINE.finditer(stderr):
        round_number, name, kind, work, ms = match.groups()
        rz_subphases.setdefault(round_number, []).append(
            (name, kind, int(work), float(ms) / 1000.0)
        )
    for match in STAGE_LINE.finditer(stderr):
        (
            round_number,
            description,
            routine,
            gates_before,
            gates_after,
            ms,
            relink_before_ms,
            relink_after_ms,
        ) = match.groups()
        routine_num = int(routine) if routine else 0
        stage_name, short_name = STAGE_NAMES[routine_num]
        if link_mode == "inline-123" and routine_num in (1, 2, 3):
            stage_name += " + inline relink"
            short_name += " + relink"
        if routine_num in (1, 2, 3):
            threads, kind = int(gates_before), "gate-parallel"
        elif routine_num == 4:
            threads = max(int(gates_before), 1)
            kind = "gate-parallel"
        else:
            threads = 1
            kind = "host / serial"
        total_duration = float(ms) / 1000.0
        relink_before_duration = float(relink_before_ms or 0.0) / 1000.0
        relink_after_duration = float(relink_after_ms or 0.0) / 1000.0
        measured_parts = relink_before_duration + relink_after_duration
        if measured_parts > total_duration and measured_parts > 0:
            scale = total_duration / measured_parts
            relink_before_duration *= scale
            relink_after_duration *= scale
        phase_duration = max(
            total_duration - relink_before_duration - relink_after_duration,
            0.0,
        )

        def add_row(label, short_label, row_kind, row_threads, start, duration):
            if duration <= 0:
                return
            rows.append(
                {
                    "phase": f"Round {round_number}: {label}",
                    "short_phase": short_label,
                    "kind": row_kind,
                    "start_seconds": f"{start:.9f}",
                    "duration_seconds": f"{duration:.9f}",
                    "threads": row_threads,
                    "gates_before": gates_before,
                    "gates_after": gates_after,
                    "link_mode": link_mode,
                    "rz_label_mode": "gpu-per-rz",
                }
            )

        before_relink_kind = "qubit-parallel"
        before_relink_threads = max(qubits, 1)
        after_relink_kind = "qubit-parallel"
        after_relink_threads = max(qubits, 1)
        if link_mode == "per-gate-1234" and routine_num in (0, 1, 2, 3, 4):
            after_relink_kind = "gate-parallel"
            work_gates = gates_after if routine_num == 0 else gates_before
            after_relink_threads = max(int(work_gates), 1)
        if relink_before_duration:
            add_row(
                "Relink (before)",
                "Relink before",
                before_relink_kind,
                before_relink_threads,
                elapsed,
                relink_before_duration,
            )
        phase_start = elapsed + relink_before_duration
        detailed_rz = rz_subphases.get(round_number, []) if routine_num == 4 else []
        if detailed_rz:
            available = phase_duration
            measured = sum(item[3] for item in detailed_rz)
            scale = min(1.0, available / measured) if measured else 1.0
            cursor = phase_start
            for name, subkind, work_items, duration in detailed_rz:
                duration *= scale
                add_row(name, name, subkind, work_items, cursor, duration)
                cursor += duration
            unaccounted = max(phase_start + available - cursor, 0.0)
            add_row(
                "RZ stage overhead / allocations",
                "RZ overhead",
                "host / serial",
                1,
                cursor,
                unaccounted,
            )
            cursor = phase_start + available
        else:
            add_row(stage_name, short_name, kind, threads, phase_start, phase_duration)
            cursor = phase_start + phase_duration
        if relink_after_duration:
            add_row(
                "Relink (per-gate)" if after_relink_kind == "gate-parallel" else "Relink",
                "Relink (G)" if after_relink_kind == "gate-parallel" else "Relink (Q)",
                after_relink_kind,
                after_relink_threads,
                cursor,
                relink_after_duration,
            )
            cursor += relink_after_duration
        elapsed += total_duration
    compact_match = COMPACTION_TOTAL.search(stderr)
    if compact_match:
        compact_duration = float(compact_match.group(2)) / 1000.0
        rows.append(
            {
                "phase": "Final compaction",
                "short_phase": "Final compact",
                "kind": "host / serial",
                "start_seconds": f"{elapsed:.9f}",
                "duration_seconds": f"{compact_duration:.9f}",
                "threads": 1,
                "gates_before": "",
                "gates_after": "",
                "link_mode": link_mode,
                "rz_label_mode": "gpu-per-rz",
            }
        )
    if not rows:
        raise ValueError("qcog produced no per-phase timing records")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def estimated_runtime(path: Path) -> tuple[int, int, str]:
    """Use gate count × qubit count squared as a stable workload estimate."""
    gates = sum(qasm_counts(path).values())
    qubits = qasm_qubits(path)
    return gates * max(qubits, 1) ** 2, gates, path.as_posix()


def circuit_family(path: Path) -> str:
    """Return a stable benchmark family name for tie-breaking."""
    stem = path.stem.lower()
    prefixes = (
        "nwq_boolean_satisfaction",
        "nwq_binary_welded_tree",
        "nwq_square_root",
        "nwq_statevector",
        "barenco_tof",
        "heisenberg",
        "multiply",
        "muliply",
        "qaoa",
        "tfim",
        "grover",
        "hhl",
        "vqe",
        "shor",
        "qft",
        "qe_qft",
        "xy",
        "tof",
        "rc_adder",
        "adder",
        "mod5",
        "hwb",
    )
    for prefix in prefixes:
        if stem.startswith(prefix):
            return "multiply" if prefix == "muliply" else prefix
    return stem.split("_")[0]


def select_circuits(circuits: list[Path], limit: int | None) -> list[Path]:
    """Select the lowest-workload circuits, diversifying equal-cost ties."""
    if limit is None or len(circuits) <= limit:
        return sorted(circuits, key=estimated_runtime)

    by_workload: dict[int, list[Path]] = {}
    for circuit in circuits:
        workload = estimated_runtime(circuit)[0]
        by_workload.setdefault(workload, []).append(circuit)

    selected: list[Path] = []
    for workload in sorted(by_workload):
        families: dict[str, list[Path]] = {}
        for circuit in by_workload[workload]:
            family = circuit_family(circuit)
            families.setdefault(family, []).append(circuit)
        for family_circuits in families.values():
            family_circuits.sort(key=lambda path: path.as_posix())

        # Round-robin across families so a cutoff through a tied workload
        # group keeps as many different benchmark types as possible.
        tied_in_diverse_order: list[Path] = []
        for index in range(max(map(len, families.values()))):
            for family in sorted(families):
                if index < len(families[family]):
                    tied_in_diverse_order.append(families[family][index])

        remaining = limit - len(selected)
        selected.extend(tied_in_diverse_order[:remaining])
        if len(selected) == limit:
            break
    return selected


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
    timeline_path: Path | None = None,
    link_mode: str = "per-gate-1234",
    not_propagation_mode: str = "each-round",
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
        "compaction_calls": "",
        "compaction_ms": "",
        "capacity_growths": "",
        "capacity_growth_ms": "",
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
            command = [
                binary,
                "--link-mode",
                link_mode,
                "--not-propagation",
                not_propagation_mode,
                "-f",
                str(circuit.resolve()),
            ]
            with optimized.open("w", encoding="utf-8") as output:
                result = subprocess.run(
                    command,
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

            if timeline_path is not None:
                write_timeline(
                    result.stderr,
                    timeline_path,
                    qasm_qubits(circuit),
                    link_mode=link_mode,
                )

            if save_qasm_dir is not None:
                saved_qasm = save_qasm_dir / circuit.relative_to(input_dir)
                saved_qasm.parent.mkdir(parents=True, exist_ok=True)
                saved_qasm.write_text(
                    optimized.read_text(encoding="utf-8"), encoding="utf-8"
                )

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
            compact_match = COMPACTION_TOTAL.search(result.stderr)
            if compact_match:
                row["compaction_calls"] = int(compact_match.group(1))
                row["compaction_ms"] = float(compact_match.group(2))
            growth_match = CAPACITY_GROWTH.search(result.stderr)
            if growth_match:
                row["capacity_growths"] = int(growth_match.group(1))
                row["capacity_growth_ms"] = float(growth_match.group(2))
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
    parser.add_argument(
        "--binary", default="./qcog", help="qcog executable (default: ./qcog)"
    )
    parser.add_argument("--input-dir", default="benchmarks", help="QASM benchmark root")
    parser.add_argument(
        "--output", default="optimizer_results.csv", help="CSV output path"
    )
    parser.add_argument("--circuit", help="run a single QASM circuit")
    parser.add_argument(
        "--timeout",
        type=float,
        default=600,
        help="maximum seconds per circuit (default: 600)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        help="run only the fastest N circuits by gates × qubits²; ties favor family diversity",
    )
    parser.add_argument(
        "--save-qasm-dir", help="write optimized circuits under this directory"
    )
    parser.add_argument(
        "--timeline", help="write per-phase thread timeline CSV (single circuit only)"
    )
    parser.add_argument(
        "--not-propagation",
        choices=("each-round", "once-after-first-routine-4"),
        default="each-round",
        help="run NOT propagation every round or once after the first routine 4",
    )
    link_group = parser.add_mutually_exclusive_group()
    link_group.add_argument(
        "-r",
        "--full-relink",
        dest="link_mode",
        action="store_const",
        const="relink",
        help="use full per-qubit relinking (the baseline)",
    )
    link_group.add_argument(
        "-i",
        "--inline-relink",
        dest="link_mode",
        action="store_const",
        const="inline-123",
        help="use inline unlinking during stages 1–3",
    )
    link_group.add_argument(
        "-g",
        "--per-gate-relink",
        dest="link_mode",
        action="store_const",
        const="per-gate-1234",
        help="use per-gate relinking after stages 1–4 and Pauli propagation",
    )
    parser.set_defaults(link_mode="per-gate-1234")
    args = parser.parse_args()

    circuit_arg = Path(args.circuit).resolve() if args.circuit else None
    input_dir = circuit_arg.parent if circuit_arg else Path(args.input_dir).resolve()
    if circuit_arg and not circuit_arg.is_file():
        parser.error(f"circuit file does not exist: {circuit_arg}")
    if not input_dir.is_dir():
        parser.error(f"input directory does not exist: {input_dir}")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    try:
        binary = resolve_binary(args.binary)
    except FileNotFoundError as error:
        parser.error(str(error))

    circuits = (
        [circuit_arg]
        if circuit_arg
        else [
            path
            for path in input_dir.rglob("*.qasm")
            if "expected" not in path.relative_to(input_dir).parts
            and "hadamard"
            not in {part.lower() for part in path.relative_to(input_dir).parts}
        ]
    )
    circuits = select_circuits(circuits, args.limit)
    if not circuits:
        parser.error(f"no .qasm circuits found under {input_dir}")
    if args.timeline and len(circuits) != 1:
        parser.error(
            "--timeline requires --circuit or an input directory with one QASM circuit"
        )

    output_path = Path(args.output).resolve()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    save_qasm_dir = Path(args.save_qasm_dir).resolve() if args.save_qasm_dir else None
    columns = [
        "circuit",
        "status",
        "qubits",
        "input_gates",
        "output_gates",
        "gates_removed",
        "reduction_percent",
        "rounds",
        "optimizer_stage_ms",
        "compaction_calls",
        "compaction_ms",
        "capacity_growths",
        "capacity_growth_ms",
        "wall_seconds",
        *(f"input_{gate}" for gate in GATES),
        *(f"output_{gate}" for gate in GATES),
        "error",
    ]

    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for index, circuit in enumerate(circuits, start=1):
            row = run_one(
                binary,
                input_dir,
                circuit,
                args.timeout,
                save_qasm_dir,
                Path(args.timeline).resolve() if args.timeline else None,
                link_mode=args.link_mode,
                not_propagation_mode=args.not_propagation,
            )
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
