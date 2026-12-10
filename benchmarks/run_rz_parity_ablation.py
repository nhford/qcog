#!/usr/bin/env python3
"""Compare CPU and two GPU implementations of QCOG's RZ parity labeler."""

from __future__ import annotations

import argparse
import csv
import math
import random
import re
import shutil
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

from run_optimizer_benchmarks import qasm_counts, resolve_binary, select_circuits


MODES = ("cpu", "gpu-qubit", "gpu-per-rz")
LABELS = {
    "cpu": "CPU sequential",
    "gpu-qubit": "GPU qubit layers",
    "gpu-per-rz": "GPU one worker per RZ",
}
RZ_TIME = re.compile(
    r"routine 4 \(Rz phase merge\):.*?time=([0-9]+(?:\.[0-9]+)?) ms"
)
ROUNDS = re.compile(r"(?:Light|Fused) pass converged after\s+(\d+)\s+rounds\.")


def benchmark_circuits(input_dir: Path, limit: int) -> list[Path]:
    paths = [
        path
        for path in input_dir.rglob("*.qasm")
        if "expected" not in path.relative_to(input_dir).parts
        and "hadamard" not in {part.lower() for part in path.relative_to(input_dir).parts}
    ]
    return select_circuits(paths, limit)


def run_one(binary: str, circuit: Path, mode: str, timeout: float) -> dict[str, object]:
    row: dict[str, object] = {
        "circuit": circuit.as_posix(),
        "mode": mode,
        "status": "runner_error",
        "wall_seconds": "",
        "rz_phase_ms": "",
        "rounds": "",
        "input_gates": sum(qasm_counts(circuit).values()),
        "output_gates": "",
        "error": "",
    }
    started = time.perf_counter()
    try:
        with tempfile.TemporaryDirectory(prefix="qcog-rz-ablation-") as temp:
            output_path = Path(temp) / "optimized.qasm"
            with output_path.open("w", encoding="utf-8") as output:
                result = subprocess.run(
                    [binary, "--rz-label-mode", mode, "-f", str(circuit.resolve())],
                    stdout=output,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=timeout,
                    check=False,
                )
            row["wall_seconds"] = time.perf_counter() - started
            if result.returncode != 0:
                row["status"] = "optimizer_error"
                row["error"] = " ".join(result.stderr.split())[-2000:]
                return row
            phase_times = [float(value) for value in RZ_TIME.findall(result.stderr)]
            row["rz_phase_ms"] = sum(phase_times)
            rounds_match = ROUNDS.search(result.stderr)
            if rounds_match:
                row["rounds"] = int(rounds_match.group(1))
            row["output_gates"] = sum(qasm_counts(output_path).values())
            row["status"] = "ok"
    except subprocess.TimeoutExpired:
        row["wall_seconds"] = time.perf_counter() - started
        row["status"] = "timeout"
        row["error"] = f"Exceeded timeout of {timeout:g} seconds"
    except OSError as error:
        row["wall_seconds"] = time.perf_counter() - started
        row["error"] = str(error)
    return row


def summarize(rows: list[dict[str, object]], trials: int) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in rows:
        if row["status"] == "ok":
            grouped.setdefault((str(row["circuit"]), str(row["mode"])), []).append(row)

    circuits = sorted({circuit for circuit, _mode in grouped})
    per_circuit: dict[tuple[str, str], dict[str, float]] = {}
    output_counts: dict[tuple[str, str], set[int]] = {}
    for circuit in circuits:
        for mode in MODES:
            samples = grouped.get((circuit, mode), [])
            if len(samples) != trials:
                continue
            per_circuit[circuit, mode] = {
                "wall_seconds": statistics.median(float(r["wall_seconds"]) for r in samples),
                "rz_phase_ms": statistics.median(float(r["rz_phase_ms"]) for r in samples),
            }
            output_counts[circuit, mode] = {int(r["output_gates"]) for r in samples}

    comparable = [
        circuit
        for circuit in circuits
        if all((circuit, mode) in per_circuit for mode in MODES)
    ]
    if not comparable:
        return []

    rows_out: list[dict[str, object]] = []
    for circuit in comparable:
        outputs = [output_counts[circuit, mode] for mode in MODES]
        same_outputs = all(len(counts) == 1 for counts in outputs) and len(
            {next(iter(counts)) for counts in outputs}
        ) == 1
        for mode in MODES:
            for metric in ("rz_phase_ms", "wall_seconds"):
                baseline = per_circuit[circuit, "cpu"][metric]
                value = per_circuit[circuit, mode][metric]
                rows_out.append(
                    {
                        "circuit": circuit,
                        "mode": mode,
                        "metric": metric,
                        "median_value": value,
                        "ratio_to_cpu": value / baseline if baseline else "",
                        "outputs_match": same_outputs,
                    }
                )

    for metric in ("rz_phase_ms", "wall_seconds"):
        for mode in MODES:
            ratios = [
                per_circuit[circuit, mode][metric]
                / per_circuit[circuit, "cpu"][metric]
                for circuit in comparable
                if per_circuit[circuit, "cpu"][metric] > 0
            ]
            values = [per_circuit[circuit, mode][metric] for circuit in comparable]
            rows_out.append(
                {
                    "circuit": "GEOMEAN",
                    "mode": mode,
                    "metric": metric,
                    "median_value": math.exp(sum(math.log(v) for v in values if v > 0) / len([v for v in values if v > 0])),
                    "ratio_to_cpu": math.exp(sum(math.log(v) for v in ratios if v > 0) / len([v for v in ratios if v > 0])),
                    "outputs_match": all(
                        all(len(output_counts[circuit, m]) == 1 for m in MODES)
                        and len({next(iter(output_counts[circuit, m])) for m in MODES}) == 1
                        for circuit in comparable
                    ),
                }
            )
    return rows_out


def write_chart(summary: list[dict[str, object]], path: Path) -> None:
    aggregate = {
        (str(row["metric"]), str(row["mode"])): float(row["ratio_to_cpu"])
        for row in summary
        if row["circuit"] == "GEOMEAN"
    }
    width, height = 960, 540
    left, right = 230, 900
    top, panel_height, gap = 95, 150, 70
    colors = {"cpu": "#66758b", "gpu-qubit": "#2f6fdb", "gpu-per-rz": "#df7b12"}
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<text x="42" y="43" font-family="Arial" font-size="24" font-weight="bold" fill="#17283b">QCOG RZ parity labeling ablation</text>',
        '<text x="42" y="68" font-family="Arial" font-size="13" fill="#5b6877">Geometric mean across paired circuits · relative time (lower is faster) · CPU baseline = 1.0×</text>',
    ]
    for panel, metric, title in (
        (0, "rz_phase_ms", "Routine 4 total time"),
        (1, "wall_seconds", "Full optimizer wall time"),
    ):
        y0 = top + panel * (panel_height + gap)
        svg.append(f'<text x="42" y="{y0 - 16}" font-family="Arial" font-size="16" font-weight="bold" fill="#17283b">{title}</text>')
        for tick in (0.0, 0.5, 1.0, 1.5, 2.0):
            x = left + tick / 2.0 * (right - left)
            svg.append(f'<line x1="{x:.1f}" y1="{y0}" x2="{x:.1f}" y2="{y0 + panel_height}" stroke="#e5eaf0"/>')
            svg.append(f'<text x="{x:.1f}" y="{y0 + panel_height + 19}" text-anchor="middle" font-family="Arial" font-size="11" fill="#687789">{tick:g}×</text>')
        for index, mode in enumerate(MODES):
            y = y0 + 19 + index * 42
            value = aggregate.get((metric, mode), 0.0)
            bar_w = min(value, 2.0) / 2.0 * (right - left)
            svg.append(f'<text x="{left - 12}" y="{y + 15}" text-anchor="end" font-family="Arial" font-size="12" fill="#17283b">{LABELS[mode]}</text>')
            svg.append(f'<rect x="{left}" y="{y}" width="{bar_w:.2f}" height="24" rx="4" fill="{colors[mode]}"/>')
            svg.append(f'<text x="{left + bar_w + 8:.1f}" y="{y + 16}" font-family="Arial" font-size="12" fill="#17283b">{value:.3f}×</text>')
        baseline_x = left + (right - left) / 2
        svg.append(f'<line x1="{baseline_x}" y1="{y0}" x2="{baseline_x}" y2="{y0 + panel_height}" stroke="#344256" stroke-dasharray="5 5"/>')
    svg.append('</svg>')
    path.write_text("\n".join(svg), encoding="utf-8")
    print(f"Wrote {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="./qcog")
    parser.add_argument("--input-dir", type=Path, default=Path("benchmarks"))
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=120.0)
    parser.add_argument("--output-dir", type=Path, default=Path("results/rz-parity-ablation"))
    args = parser.parse_args()
    if args.limit < 1 or args.trials < 1 or args.timeout <= 0:
        parser.error("--limit, --trials, and --timeout must be positive")

    binary = resolve_binary(args.binary)
    circuits = benchmark_circuits(args.input_dir, args.limit)
    if not circuits:
        parser.error(f"No QASM circuits found under {args.input_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    raw_path = args.output_dir / "trials.csv"
    summary_path = args.output_dir / "summary.csv"
    chart_path = args.output_dir / "rz_parity_ablation.svg"
    rows: list[dict[str, object]] = []
    rng = random.Random(618)
    for trial in range(1, args.trials + 1):
        for circuit in circuits:
            modes = list(MODES)
            rng.shuffle(modes)
            for mode in modes:
                row = run_one(binary, circuit, mode, args.timeout)
                row["trial"] = trial
                rows.append(row)
                print(
                    f"[{trial}/{args.trials}] {row['status']}: {circuit.name} / {mode} "
                    f"({row['wall_seconds']} s, RZ={row['rz_phase_ms']} ms)"
                )

    with raw_path.open("w", newline="", encoding="utf-8") as output:
        fields = ["circuit", "trial", "mode", "status", "wall_seconds", "rz_phase_ms", "rounds", "input_gates", "output_gates", "error"]
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows, args.trials)
    with summary_path.open("w", newline="", encoding="utf-8") as output:
        fields = ["circuit", "mode", "metric", "median_value", "ratio_to_cpu", "outputs_match"]
        writer = csv.DictWriter(output, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary)
    if summary:
        write_chart(summary, chart_path)
        print(f"Paired circuits: {len({r['circuit'] for r in summary if r['circuit'] != 'GEOMEAN'})}")
        if shutil.which("rsvg-convert"):
            png_path = chart_path.with_suffix(".png")
            subprocess.run(["rsvg-convert", "-o", str(png_path), str(chart_path)], check=True)
            print(f"Wrote {png_path}")
        else:
            print("PNG not generated: rsvg-convert is unavailable; the SVG chart is ready.")
    else:
        print("No circuits completed all requested trials for all three modes.")


if __name__ == "__main__":
    main()
