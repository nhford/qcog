#!/usr/bin/env python3
"""Compare QCOG and POPQC benchmark runtime and circuit-size reduction.

Run from any directory with:
    python3 final-project/results/vs_popqc/plot_comparison.py \
        final-project/results/popqc/optimizer_results.csv \
        popqc/optimizer_results.csv

The script pairs rows by circuit name, uses successful runs in both CSVs, and
writes SVG sources plus PNG charts beside this file. PNG rendering requires
the `rsvg-convert` command (provided by librsvg).
"""

from __future__ import annotations

import argparse
import csv
import html
import math
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results" / "vs_popqc"
QCOG_CSV = ROOT / "optimizer_results.csv"
POPQC_CSV = ROOT.parent / "popqc" / "optimizer_results.csv"
BLUE = "#2563eb"
ORANGE = "#e4572e"
INK = "#17283b"
MUTED = "#5b6877"
GRID = "#e5eaf0"


def load_rows(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Could not find results CSV: {path}")
    with path.open(newline="", encoding="utf-8") as source:
        return {row["circuit"]: row for row in csv.DictReader(source)}


def svg_text(x: float, y: float, value: str, *, size: int = 13,
             fill: str = INK, anchor: str = "middle", weight: str = "normal",
             rotate: float | None = None) -> str:
    transform = f' transform="rotate({rotate:g} {x:g} {y:g})"' if rotate is not None else ""
    return (f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" '
            f'font-family="Arial, sans-serif" font-size="{size}px" '
            f'font-weight="{weight}" fill="{fill}"{transform}>'
            f'{html.escape(str(value))}</text>')


def svg_header(width: int, height: int, title: str, subtitle: str) -> list[str]:
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        svg_text(52, 46, title, size=25, fill=INK, anchor="start", weight="bold"),
        svg_text(52, 73, subtitle, size=13, fill=MUTED, anchor="start"),
    ]


def write_chart(name: str, svg: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    svg_path = OUT / f"{name}.svg"
    png_path = OUT / f"{name}.png"
    svg_path.write_text("\n".join([*svg, "</svg>"]), encoding="utf-8")
    renderer = shutil.which("rsvg-convert")
    if not renderer:
        raise RuntimeError(
            f"Wrote {svg_path}, but cannot create PNG: install librsvg so "
            "the `rsvg-convert` command is available."
        )
    subprocess.run([renderer, "-o", str(png_path), str(svg_path)], check=True)
    print(f"Wrote {png_path}")


def paired_rows(qcog_csv: Path, popqc_csv: Path) -> tuple[list[dict[str, object]], int, int]:
    popqc = load_rows(popqc_csv)
    qcog = load_rows(qcog_csv)
    common = sorted(popqc.keys() & qcog.keys())
    data: list[dict[str, object]] = []
    for circuit in common:
        p, q = popqc[circuit], qcog[circuit]
        if p.get("status") != "ok" or q.get("status") != "ok":
            continue
        if int(p["input_gates"]) != int(q["input_gates"]):
            raise ValueError(f"Input gate counts differ for {circuit}")
        try:
            pop_time = float(p["wall_seconds"])
            qcog_time = float(q["wall_seconds"])
            pop_reduction = float(p["reduction_percent"])
            qcog_reduction = float(q["reduction_percent"])
        except (KeyError, ValueError) as exc:
            raise ValueError(f"Missing or invalid comparison value for {circuit}") from exc
        if min(pop_time, qcog_time) <= 0:
            continue
        data.append({
            "circuit": circuit,
            "pop_time": pop_time,
            "qcog_time": qcog_time,
            "pop_reduction": pop_reduction,
            "qcog_reduction": qcog_reduction,
        })
    if not data:
        raise ValueError("No successful, positive-runtime circuits are shared by the CSVs")
    return data, len(popqc) - len(common), len(qcog) - len(common)


def runtime_chart(data: list[dict[str, object]]) -> None:
    width, height = 1100, 850
    left, top, right, bottom = 110.0, 130.0, 1000.0, 710.0
    pop = [float(row["pop_time"]) for row in data]
    qcog = [float(row["qcog_time"]) for row in data]
    logs = [math.log10(v) for v in pop + qcog]
    lo, hi = min(logs), max(logs)
    span = max(hi - lo, 1.0)
    lo -= span * 0.06
    hi += span * 0.06

    def sx(value: float) -> float:
        return left + (math.log10(value) - lo) * (right - left) / (hi - lo)

    def sy(value: float) -> float:
        return bottom - (math.log10(value) - lo) * (bottom - top) / (hi - lo)

    log_start, log_end = math.floor(lo), math.ceil(hi)
    svg = svg_header(
        width, height, "Matched wall time by circuit: POPQC vs QCOG",
        f"{len(data)} shared successful circuits · each point is one circuit · seconds on log scales",
    )
    ticks = [10.0 ** power for power in range(log_start, log_end + 1)]
    for tick in ticks:
        if tick < 10**lo or tick > 10**hi:
            continue
        x, y = sx(tick), sy(tick)
        label = f"{tick:g}"
        svg.extend([
            f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{bottom}" stroke="{GRID}"/>',
            f'<line x1="{left}" y1="{y:.2f}" x2="{right}" y2="{y:.2f}" stroke="{GRID}"/>',
            svg_text(x, bottom + 22, label, size=12, fill="#536071"),
            svg_text(left - 12, y + 4, label, size=12, fill="#536071", anchor="end"),
        ])

    svg.append(f'<line x1="{sx(10**lo):.2f}" y1="{sy(10**lo):.2f}" x2="{sx(10**hi):.2f}" y2="{sy(10**hi):.2f}" stroke="#596273" stroke-width="2" stroke-dasharray="7 6"/>')
    for row in data:
        x, y = sx(float(row["pop_time"])), sy(float(row["qcog_time"]))
        label = f'{row["circuit"]}: POPQC {float(row["pop_time"]):.4g}s, QCOG {float(row["qcog_time"]):.4g}s'
        svg.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="4.8" fill="#6f7c91" fill-opacity=".78"><title>{html.escape(label)}</title></circle>')

    ratios = [float(row["qcog_time"]) / float(row["pop_time"]) for row in data]
    geo_ratio = math.exp(sum(math.log(r) for r in ratios) / len(ratios))
    qcog_faster = sum(r < 1 for r in ratios)
    popqc_faster = sum(r > 1 for r in ratios)
    svg.extend([
        f'<rect x="{left}" y="{top}" width="{right-left}" height="{bottom-top}" fill="none" stroke="#aeb9c5"/>',
        svg_text((left + right) / 2, 768, "POPQC wall time (seconds)", size=14, fill="#374151"),
        svg_text(30, (top + bottom) / 2, "QCOG wall time (seconds)", size=14, fill="#374151", rotate=-90),
        svg_text(735, 155, f"Geometric mean QCOG / POPQC: {geo_ratio:.3f}×", size=13, fill=INK, anchor="start", weight="bold"),
        svg_text(735, 178, f"QCOG faster: {qcog_faster} · POPQC faster: {popqc_faster}", size=12, fill=MUTED, anchor="start"),
        svg_text(52, 820, "Above diagonal: QCOG took longer. Below diagonal: QCOG took less time.", size=12, fill="#6b7280", anchor="start"),
    ])
    write_chart("runtime_comparison", svg)


def size_chart(data: list[dict[str, object]]) -> None:
    width, height = 1260, 900
    left, top, plot_w, plot_h = 115.0, 125.0, 790.0, 650.0
    right, bottom = left + plot_w, top + plot_h

    def sx(value: float) -> float:
        return left + value * plot_w / 100

    def sy(value: float) -> float:
        return bottom - value * plot_h / 100

    pop = [float(row["pop_reduction"]) for row in data]
    qcog = [float(row["qcog_reduction"]) for row in data]
    mean_pop = sum(pop) / len(pop)
    mean_qcog = sum(qcog) / len(qcog)
    median_pop = sorted(pop)[len(pop) // 2]
    median_qcog = sorted(qcog)[len(qcog) // 2]
    pop_wins = sum(p > q for p, q in zip(pop, qcog))
    qcog_wins = sum(q > p for p, q in zip(pop, qcog))
    ties = len(data) - pop_wins - qcog_wins
    svg = svg_header(
        width, height, "Gate-count reduction by circuit",
        f"POPQC vs QCOG · {len(data)} shared successful circuits · percent reduction from original gate count",
    )
    for tick in range(0, 101, 20):
        x, y = sx(tick), sy(tick)
        svg.extend([
            f'<line x1="{left}" y1="{y:.2f}" x2="{right}" y2="{y:.2f}" stroke="{GRID}"/>',
            f'<line x1="{x:.2f}" y1="{top}" x2="{x:.2f}" y2="{bottom}" stroke="{GRID}"/>',
            svg_text(left - 17, y + 5, str(tick), size=12, fill="#687789", anchor="end"),
            svg_text(x, bottom + 23, str(tick), size=12, fill="#687789"),
        ])
    svg.append(f'<line x1="{sx(0):.2f}" y1="{sy(0):.2f}" x2="{sx(100):.2f}" y2="{sy(100):.2f}" stroke="#657487" stroke-width="2" stroke-dasharray="8 7"/>')
    for row in data:
        p, q = float(row["pop_reduction"]), float(row["qcog_reduction"])
        cohort_color = ORANGE if str(row["circuit"]).startswith("popqc/") else "#3977b8"
        label = f'{row["circuit"]}: POPQC {p:.2f}%, QCOG {q:.2f}%'
        svg.append(f'<circle cx="{sx(p):.2f}" cy="{sy(q):.2f}" r="5.8" fill="{cohort_color}" fill-opacity=".78" stroke="#ffffff" stroke-width="1"><title>{html.escape(label)}</title></circle>')

    svg.extend([
        f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="none" stroke="#aeb9c5"/>',
        svg_text(left + plot_w / 2, bottom + 58, "POPQC gate-count reduction (%)", size=15, fill="#374151", weight="600"),
        svg_text(29, top + plot_h / 2, "QCOG gate-count reduction (%)", size=15, fill="#374151", weight="600", rotate=-90),
        f'<rect x="945" y="165" width="260" height="260" rx="12" fill="#f6f8fa" stroke="#e1e7ed"/>',
        svg_text(965, 197, "Across matched circuits", size=15, anchor="start", weight="bold"),
        svg_text(965, 238, f"Mean:   {mean_pop:.1f}% / {mean_qcog:.1f}%", size=13, anchor="start"),
        svg_text(965, 261, "             POPQC / QCOG", size=11, fill="#687789", anchor="start"),
        svg_text(965, 304, f"Median: {median_pop:.1f}% / {median_qcog:.1f}%", size=13, anchor="start"),
        svg_text(965, 347, f"POPQC higher: {pop_wins}", size=13, anchor="start"),
        svg_text(965, 372, f"QCOG higher: {qcog_wins}", size=13, anchor="start"),
        svg_text(965, 397, f"Equal: {ties}", size=13, anchor="start"),
        f'<circle cx="962" cy="470" r="6" fill="#3977b8"/>',
        svg_text(978, 475, "Small benchmark circuits", size=12, anchor="start"),
        f'<circle cx="962" cy="497" r="6" fill="{ORANGE}"/>',
        svg_text(978, 502, "POPQC benchmark circuits", size=12, anchor="start"),
        svg_text(52, 865, "Each point is one circuit. Above the dashed line QCOG reduced more gates; below it POPQC reduced more.", size=12, fill="#6b7280", anchor="start"),
    ])
    write_chart("circuit_size_reduction_comparison", svg)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare QCOG and POPQC benchmark CSVs by matched circuit."
    )
    parser.add_argument(
        "qcog_csv", nargs="?", type=Path, default=QCOG_CSV,
        help=f"QCOG results CSV (default: {QCOG_CSV})",
    )
    parser.add_argument(
        "popqc_csv", nargs="?", type=Path, default=POPQC_CSV,
        help=f"POPQC results CSV (default: {POPQC_CSV})",
    )
    args = parser.parse_args()

    data, pop_only, qcog_only = paired_rows(args.qcog_csv, args.popqc_csv)
    if pop_only or qcog_only:
        print(f"Note: skipped unmatched circuits (POPQC only: {pop_only}; QCOG only: {qcog_only}).")
    runtime_chart(data)
    size_chart(data)
    print(f"Compared {len(data)} circuits using {args.popqc_csv} and {args.qcog_csv}")


if __name__ == "__main__":
    main()
