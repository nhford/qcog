#!/usr/bin/env python3
"""Compare per-phase, per-round, and final-only qcog compaction policies."""

from __future__ import annotations

import argparse
import csv
import math
import subprocess
import sys
import tempfile
from pathlib import Path


POLICIES = ("every-stage", "end-of-round", "final-only")
LABELS = {
    "every-stage": "Every phase (current)",
    "end-of-round": "Once per round",
    "final-only": "Only after convergence",
}
COLORS = {"every-stage": "#64748b", "end-of-round": "#2563eb", "final-only": "#d97706"}


def geomean(values: list[float]) -> float:
    return math.exp(sum(math.log(x) for x in values) / len(values))


def write_chart(summary: dict[str, tuple[float, float]], n: int, out: Path) -> None:
    width, height = 1120, 410
    left, right = 335, 1000
    ratios = [x for values in summary.values() for x in values]
    max_ratio = max(1.25, max(ratios) * 1.1)
    scale = (right - left) / max_ratio
    baseline_x = left + scale
    rows = []
    for i, policy in enumerate(POLICIES):
        wall_ratio, compact_ratio = summary[policy]
        y = 128 + i * 82
        for offset, label, value, color in (
            (-13, "Total wall time", wall_ratio, COLORS[policy]),
            (14, "Compaction time", compact_ratio, "#a78bfa"),
        ):
            bar_width = max(2.0, value * scale)
            rows.append(
                f'<rect x="{left}" y="{y+offset-9}" width="{bar_width:.1f}" height="18" '
                f'rx="3" fill="{color}"><title>{label}: {value:.3f}× current</title></rect>'
                f'<text x="{left+bar_width+8:.1f}" y="{y+offset+5}" font-size="13" '
                f'fill="#172033">{value:.3f}×</text>'
            )
        rows.append(
            f'<text x="{left-18}" y="{y+5}" text-anchor="end" font-size="15" '
            f'fill="#172033">{LABELS[policy]}</text>'
        )
    ticks = []
    for i in range(6):
        value = max_ratio * i / 5
        x = left + value * scale
        ticks.append(
            f'<line x1="{x:.1f}" y1="82" x2="{x:.1f}" y2="366" '
            f'stroke="#e2e8f0"/><text x="{x:.1f}" y="384" text-anchor="middle" '
            f'font-size="12" fill="#475569">{value:.2f}×</text>'
        )
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">
<rect width="100%" height="100%" fill="white"/>
<text x="{width/2}" y="30" text-anchor="middle" font-size="22" font-weight="700" fill="#0f172a">qcog compaction policy comparison</text>
<text x="{width/2}" y="55" text-anchor="middle" font-size="14" fill="#475569">Geometric mean of paired per-circuit times · {n} circuits successful in all policies · one run per circuit/policy</text>
{''.join(ticks)}
<line x1="{baseline_x:.1f}" y1="76" x2="{baseline_x:.1f}" y2="366" stroke="#0f172a" stroke-dasharray="5 4" stroke-width="2"/>
{''.join(rows)}
<rect x="356" y="70" width="13" height="13" fill="#64748b"/><text x="375" y="81" font-size="12" fill="#334155">Total wall time</text>
<rect x="485" y="70" width="13" height="13" fill="#a78bfa"/><text x="504" y="81" font-size="12" fill="#334155">Compaction time</text>
<text x="{(left+right)/2}" y="405" text-anchor="middle" font-size="14" fill="#334155">Relative time (lower is faster; 1.00× is compact after every phase)</text>
</svg>'''
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(svg, encoding="utf-8")


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="./qcog")
    parser.add_argument("--input-dir", default="benchmarks")
    parser.add_argument("--output", default="results/compaction_results.csv")
    parser.add_argument("--plot", default="results/compaction_comparison.svg")
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()

    def resolve(value: str) -> Path:
        path = Path(value)
        return path.resolve() if path.is_absolute() else (root / path).resolve()

    binary, input_dir = resolve(args.binary), resolve(args.input_dir)
    output, plot = resolve(args.output), resolve(args.plot)
    runner = root / "benchmarks" / "run_optimizer_benchmarks.py"
    all_rows: list[dict[str, str]] = []
    with tempfile.TemporaryDirectory(prefix="qcog-compaction-") as tmp:
        temp = Path(tmp)
        for policy in POLICIES:
            temp_csv = temp / f"{policy}.csv"
            subprocess.run(
                [sys.executable, str(runner), "--binary", str(binary),
                 "--input-dir", str(input_dir), "--output", str(temp_csv),
                 "--timeout", str(args.timeout), "--compaction", policy],
                cwd=root, check=True,
            )
            with temp_csv.open(newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    row["compaction_policy"] = policy
                    all_rows.append(row)

    if not all_rows:
        raise SystemExit("No benchmark rows were produced")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)

    by_key: dict[tuple[str, str], dict[str, str]] = {
        (row["circuit"], row["compaction_policy"]): row for row in all_rows
    }
    circuits = sorted({circuit for circuit, _ in by_key})
    wall_ratios = {policy: [] for policy in POLICIES}
    compact_ratios = {policy: [] for policy in POLICIES}
    included = 0
    for circuit in circuits:
        rows = [by_key.get((circuit, policy)) for policy in POLICIES]
        if any(row is None or row["status"] != "ok" for row in rows):
            continue
        baseline = rows[0]
        baseline_wall = float(baseline["wall_seconds"])
        baseline_compact = float(baseline["compaction_ms"])
        if baseline_wall <= 0 or baseline_compact <= 0:
            continue
        included += 1
        for policy, row in zip(POLICIES, rows):
            wall_ratios[policy].append(float(row["wall_seconds"]) / baseline_wall)
            compact_ratios[policy].append(float(row["compaction_ms"]) / baseline_compact)
    if not included:
        raise SystemExit("No circuits succeeded in all three policies; no comparison plot written")
    summary = {
        policy: (geomean(wall_ratios[policy]), geomean(compact_ratios[policy]))
        for policy in POLICIES
    }
    write_chart(summary, included, plot)
    for policy, (wall, compact) in summary.items():
        print(f"{LABELS[policy]}: wall={wall:.3f}×, compaction={compact:.3f}× current")
    print(f"Wrote results to {output}")
    print(f"Wrote chart to {plot}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
