#!/usr/bin/env python3
"""Run qcog's baseline and two placement ablations, then plot paired runtimes."""

from __future__ import annotations

import argparse
import csv
import math
import random
import subprocess
import sys
import tempfile
from pathlib import Path


MODES = (
    "baseline",
    "host-to-gpu-serial",
    "gpu-serial-to-host",
)
LABELS = {
    "baseline": "Current qcog",
    "host-to-gpu-serial": "Host labeling → 1 GPU thread",
    "gpu-serial-to-host": "1 GPU thread → host",
}
COLORS = {
    "baseline": "#64748b",
    "host-to-gpu-serial": "#2563eb",
    "gpu-serial-to-host": "#d97706",
}


def geometric_mean(values: list[float]) -> float:
    return math.exp(sum(math.log(value) for value in values) / len(values))


def make_svg(summary: list[tuple[str, float]], circuit_count: int, output: Path) -> None:
    width, height = 1000, 330
    left, right = 330, 900
    max_ratio = max(1.2, max((value for _, value in summary), default=1.0) * 1.12)
    scale = (right - left) / max_ratio
    baseline_x = left + scale
    rows = []
    for i, (mode, ratio) in enumerate(summary):
        y = 126 + i * 58
        bar_width = max(2.0, ratio * scale)
        value_label = f"{ratio:.3f}× baseline"
        rows.append(
            f'<text x="{left - 18}" y="{y + 5}" text-anchor="end" '
            f'font-size="16" fill="#172033">{LABELS[mode]}</text>'
            f'<rect x="{left}" y="{y - 13}" width="{bar_width:.1f}" height="26" '
            f'rx="4" fill="{COLORS[mode]}"/>'
            f'<text x="{left + bar_width + 10:.1f}" y="{y + 5}" '
            f'font-size="15" fill="#172033">{value_label}</text>'
        )
    ticks = []
    tick_count = 5
    for i in range(tick_count + 1):
        value = max_ratio * i / tick_count
        x = left + value * scale
        ticks.append(
            f'<line x1="{x:.1f}" y1="83" x2="{x:.1f}" y2="278" '
            f'stroke="#e2e8f0" stroke-width="1"/>'
            f'<text x="{x:.1f}" y="298" text-anchor="middle" '
            f'font-size="13" fill="#475569">{value:.2f}×</text>'
        )
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<rect width="100%" height="100%" fill="white"/>
<text x="{width/2}" y="34" text-anchor="middle" font-size="22" font-weight="700" fill="#0f172a">qcog ablation performance</text>
<text x="{width/2}" y="60" text-anchor="middle" font-size="14" fill="#475569">Geometric mean of per-circuit median wall time · {circuit_count} circuits with all three modes successful</text>
{''.join(ticks)}
<line x1="{baseline_x:.1f}" y1="78" x2="{baseline_x:.1f}" y2="278" stroke="#0f172a" stroke-dasharray="5 4" stroke-width="2"/>
{''.join(rows)}
<text x="{(left+right)/2}" y="322" text-anchor="middle" font-size="14" fill="#334155">Relative wall time (lower is faster; 1.00× is current qcog)</text>
</svg>'''
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(svg, encoding="utf-8")


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="./qcog")
    parser.add_argument("--input-dir", default="benchmarks")
    parser.add_argument("--output", default="results/ablation_results.csv")
    parser.add_argument("--plot", default="results/ablation_runtime.svg")
    parser.add_argument("--repetitions", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error("--repetitions must be positive")

    binary = Path(args.binary)
    if not binary.is_absolute():
        binary = (repo_root / binary).resolve()
    input_dir = Path(args.input_dir)
    if not input_dir.is_absolute():
        input_dir = (repo_root / input_dir).resolve()
    output = Path(args.output)
    if not output.is_absolute():
        output = (repo_root / output).resolve()
    plot = Path(args.plot)
    if not plot.is_absolute():
        plot = (repo_root / plot).resolve()

    runner = repo_root / "benchmarks" / "run_optimizer_benchmarks.py"
    all_rows: list[dict[str, str]] = []
    with tempfile.TemporaryDirectory(prefix="qcog-ablation-") as temp:
        temp_dir = Path(temp)
        for repetition in range(1, args.repetitions + 1):
            # Rotate execution order to reduce systematic warm-up/order effects.
            modes = list(MODES)
            random.Random(repetition).shuffle(modes)
            for mode in modes:
                temp_csv = temp_dir / f"{repetition}-{mode}.csv"
                command = [
                    sys.executable, str(runner), "--binary", str(binary),
                    "--input-dir", str(input_dir), "--output", str(temp_csv),
                    "--timeout", str(args.timeout), "--ablation", mode,
                ]
                subprocess.run(command, cwd=repo_root, check=True)
                with temp_csv.open(newline="", encoding="utf-8") as file:
                    for row in csv.DictReader(file):
                        row["repetition"] = str(repetition)
                        all_rows.append(row)

    output.parent.mkdir(parents=True, exist_ok=True)
    columns = list(all_rows[0].keys()) if all_rows else []
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        writer.writerows(all_rows)

    by_key: dict[tuple[str, str], list[float]] = {}
    for row in all_rows:
        if row["status"] == "ok" and row["wall_seconds"]:
            by_key.setdefault((row["circuit"], row["ablation"]), []).append(float(row["wall_seconds"]))
    paired: dict[str, list[float]] = {mode: [] for mode in MODES}
    circuits = sorted({circuit for circuit, _ in by_key})
    included = 0
    for circuit in circuits:
        medians = {}
        for mode in MODES:
            values = sorted(by_key.get((circuit, mode), []))
            if not values:
                break
            medians[mode] = values[len(values) // 2] if len(values) % 2 else (values[len(values)//2 - 1] + values[len(values)//2]) / 2
        if len(medians) != len(MODES) or medians["baseline"] <= 0:
            continue
        included += 1
        for mode in MODES:
            paired[mode].append(medians[mode] / medians["baseline"])
    if not included:
        raise SystemExit("No circuits completed successfully in all three modes; no plot written.")
    summary = [(mode, geometric_mean(paired[mode])) for mode in MODES]
    make_svg(summary, included, plot)
    for mode, ratio in summary:
        print(f"{LABELS[mode]}: {ratio:.3f}x relative wall time")
    print(f"Wrote paired results to {output}")
    print(f"Wrote runtime graph to {plot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
