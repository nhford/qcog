#!/usr/bin/env python3
"""Compare per-round NOT propagation with one-time propagation after routine 4."""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

from run_optimizer_benchmarks import (
    resolve_binary,
    run_one,
    select_circuits,
)

MODES = (
    ("each-round", "each_round"),
    ("once-after-first-routine-4", "once_after_first_routine_4"),
)


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    columns = list(rows[0]) if rows else ["circuit", "status"]
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="./qcog")
    parser.add_argument("--input-dir", default="benchmarks")
    parser.add_argument("--output-dir", default="results/not-propagation-ablation")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument(
        "--link-mode",
        choices=("relink", "inline-123", "per-gate-1234"),
        default="per-gate-1234",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir).resolve()
    if not input_dir.is_dir():
        parser.error(f"input directory does not exist: {input_dir}")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    try:
        binary = resolve_binary(args.binary)
    except FileNotFoundError as error:
        parser.error(str(error))

    circuits = [
        path
        for path in input_dir.rglob("*.qasm")
        if "expected" not in path.relative_to(input_dir).parts
        and "hadamard" not in {part.lower() for part in path.relative_to(input_dir).parts}
    ]
    circuits = select_circuits(circuits, args.limit)
    if not circuits:
        parser.error(f"no .qasm circuits found under {input_dir}")

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, dict[str, dict[str, object]]] = {}
    for mode, label in MODES:
        rows: list[dict[str, object]] = []
        mode_results: dict[str, dict[str, object]] = {}
        for index, circuit in enumerate(circuits, start=1):
            row = run_one(
                binary,
                input_dir,
                circuit,
                args.timeout,
                save_qasm_dir=None,
                link_mode=args.link_mode,
                not_propagation_mode=mode,
            )
            rows.append(row)
            mode_results[row["circuit"]] = row
            print(
                f"[{label} {index}/{len(circuits)}] {row['status']}: "
                f"{row['circuit']} ({row['input_gates']} -> {row['output_gates']} gates)",
                flush=True,
            )
        write_csv(output_dir / f"{label}.csv", rows)
        results[mode] = mode_results

    comparison: list[dict[str, object]] = []
    paired: list[tuple[int, int]] = []
    for circuit in circuits:
        name = circuit.relative_to(input_dir).as_posix()
        baseline = results["each-round"][name]
        ablation = results["once-after-first-routine-4"][name]
        baseline_gates = baseline["output_gates"]
        ablation_gates = ablation["output_gates"]
        valid_pair = baseline["status"] == "ok" and ablation["status"] == "ok"
        delta = int(ablation_gates) - int(baseline_gates) if valid_pair else ""
        delta_percent = (
            round(100.0 * int(delta) / int(baseline_gates), 4)
            if valid_pair and int(baseline_gates)
            else (0.0 if valid_pair else "")
        )
        if valid_pair:
            paired.append((int(baseline_gates), int(ablation_gates)))
        comparison.append(
            {
                "circuit": name,
                "each_round_status": baseline["status"],
                "each_round_output_gates": baseline_gates,
                "once_status": ablation["status"],
                "once_output_gates": ablation_gates,
                "delta_gates_once_minus_each": delta,
                "delta_percent_vs_each": delta_percent,
            }
        )

    write_csv(output_dir / "comparison.csv", comparison)
    if paired:
        baseline_total = sum(before for before, _ in paired)
        ablation_total = sum(after for _, after in paired)
        differences = [after - before for before, after in paired]
        changed = [difference for difference in differences if difference != 0]
        summary = [
            f"Successful paired circuits: {len(paired)} / {len(circuits)}",
            f"Each-round total output gates: {baseline_total}",
            f"Once-after-first-routine-4 total output gates: {ablation_total}",
            f"Total gate difference (once minus each-round): {ablation_total - baseline_total}",
            f"Aggregate percent difference: {100.0 * (ablation_total - baseline_total) / baseline_total:.4f}%"
            if baseline_total
            else "Aggregate percent difference: 0.0000%",
            f"Mean per-circuit gate difference: {statistics.mean(differences):.4f}",
            f"Median per-circuit gate difference: {statistics.median(differences):.4f}",
            f"Circuits with fewer / same / more gates: {sum(d < 0 for d in differences)} / {sum(d == 0 for d in differences)} / {sum(d > 0 for d in differences)}",
            f"Circuits with a nonzero change: {len(changed)}",
        ]
    else:
        summary = ["No circuits completed successfully in both modes."]
    summary_path = output_dir / "summary.txt"
    summary_path.write_text("\n".join(summary) + "\n", encoding="utf-8")
    print(f"Wrote ablation results to {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
