#!/usr/bin/env python3
"""Plot fused QCOG wall time against POPQC's accumulated VOQC oracle time.

Run from the 15-618 folder with:
    python3 final-project/results/vs_popqc/plot_runtime_by_circuit.py

The default inputs are the 32-circuit POPQC subset under final-project/results
and the matching POPQC run under popqc/results. The VOQC value is the summed
time spent in oracle calls during the POPQC run, not a standalone full-circuit
VOQC benchmark.
"""

from __future__ import annotations

import csv
import html
import math
import shutil
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "final-project" / "results" / "vs_popqc"
QCOG_CSV = ROOT / "final-project" / "results" / "popqc" / "optimizer_results.csv"
POPQC_CSV = ROOT / "popqc" / "results" / "popqc" / "optimizer_results.csv"

WIDTH, HEIGHT = 1800, 1080
LEFT, TOP, RIGHT, BOTTOM = 115, 115, 1760, 690
INK, MUTED, GRID = "#17283b", "#58677a", "#e5eaf0"
QCOG_COLOR, VOQC_COLOR = "#2563eb", "#e4572e"


def load_csv(path: Path) -> dict[str, dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(f"Could not find results CSV: {path}")
    with path.open(newline="", encoding="utf-8") as source:
        return {row["circuit"]: row for row in csv.DictReader(source)}


def text(x: float, y: float, value: str, *, size: int = 16,
         fill: str = INK, anchor: str = "middle", weight: str = "normal",
         rotate: float | None = None) -> str:
    transform = f' transform="rotate({rotate:g} {x:g} {y:g})"' if rotate is not None else ""
    return (
        f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{anchor}" '
        f'font-family="Arial, Helvetica, sans-serif" font-size="{size}px" '
        f'font-weight="{weight}" fill="{fill}"{transform}>'
        f'{html.escape(value)}</text>'
    )


def make_svg(data: list[dict[str, object]]) -> str:
    ymin = min(float(row["voqc"]) for row in data + [])
    ymax = max(float(row["voqc"]) for row in data + [])
    ymin = min(ymin, min(float(row["qcog"]) for row in data))
    ymax = max(ymax, max(float(row["qcog"]) for row in data))
    log_min, log_max = math.floor(math.log10(ymin)), math.ceil(math.log10(ymax))
    log_min = min(log_min, -1)
    log_max = max(log_max, 0)
    ylow, yhigh = 10.0**log_min, 10.0**log_max

    def sy(value: float) -> float:
        return BOTTOM - (math.log10(value) - log_min) * (BOTTOM - TOP) / (log_max - log_min)

    n = len(data)
    step = (RIGHT - LEFT) / n
    sx = lambda index: LEFT + (index + 0.5) * step
    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        text(LEFT, 48, "Runtime by benchmark circuit: VOQC oracle vs fused QCOG", size=31,
             anchor="start", weight="bold"),
        text(LEFT, 78,
             f"{n} matched successful circuits · sorted by increasing fused QCOG runtime · log scale",
             size=17, fill=MUTED, anchor="start"),
    ]

    # Major ticks at powers of ten and minor ticks at 2× and 5×.
    for power in range(log_min, log_max + 1):
        for factor in (1, 2, 5):
            tick = factor * 10.0**power
            if not ylow <= tick <= yhigh:
                continue
            y = sy(tick)
            major = factor == 1
            svg.append(
                f'<line x1="{LEFT}" y1="{y:.2f}" x2="{RIGHT}" y2="{y:.2f}" '
                f'stroke="{GRID}" stroke-width="{1.2 if major else 0.7}" '
                f'stroke-dasharray="none"/>'
            )
            if major:
                svg.append(text(LEFT - 15, y + 6, f"{tick:g}", size=15,
                                fill=MUTED, anchor="end"))

    # Paired points; thin connectors emphasize within-circuit differences.
    for index, row in enumerate(data):
        x = sx(index)
        yv, yq = sy(float(row["voqc"])), sy(float(row["qcog"]))
        svg.append(f'<line x1="{x:.2f}" y1="{yv:.2f}" x2="{x:.2f}" y2="{yq:.2f}" stroke="#aeb8c4" stroke-width="2"/>')
        svg.append(f'<circle cx="{x:.2f}" cy="{yv:.2f}" r="6.2" fill="{VOQC_COLOR}" stroke="#ffffff" stroke-width="1.5"><title>{html.escape(str(row["circuit"]))}: VOQC oracle {float(row["voqc"]):.5g} s</title></circle>')
        svg.append(f'<circle cx="{x:.2f}" cy="{yq:.2f}" r="6.2" fill="{QCOG_COLOR}" stroke="#ffffff" stroke-width="1.5"><title>{html.escape(str(row["circuit"]))}: fused QCOG {float(row["qcog"]):.5g} s</title></circle>')

    svg.extend([
        f'<rect x="{LEFT}" y="{TOP}" width="{RIGHT-LEFT}" height="{BOTTOM-TOP}" fill="none" stroke="#aeb9c5" stroke-width="1.2"/>',
        text(38, (TOP + BOTTOM) / 2, "Runtime (seconds, log scale)", size=18,
             fill=INK, rotate=-90),
    ])

    # Long labels are rotated and shortened only by dropping the .qasm suffix.
    for index, row in enumerate(data):
        x = sx(index)
        label = Path(str(row["circuit"])).stem.replace("_from_python", "")
        if label.startswith("nwq_"):
            label = label[4:]
        svg.append(text(x, BOTTOM + 17, label, size=12, fill="#3f4d5e",
                        anchor="end", rotate=-58))

    legend_y = 965
    svg.extend([
        f'<circle cx="{LEFT+8}" cy="{legend_y}" r="7" fill="{VOQC_COLOR}"/>',
        text(LEFT + 25, legend_y + 6, "VOQC oracle time accumulated within POPQC", size=15,
             fill="#344256", anchor="start"),
        f'<circle cx="{LEFT+490}" cy="{legend_y}" r="7" fill="{QCOG_COLOR}"/>',
        text(LEFT + 507, legend_y + 6, "Fused QCOG total wall time", size=15,
             fill="#344256", anchor="start"),
        text(LEFT, 1010,
             "Each vertical pair is one circuit. VOQC is the accumulated oracle-call time reported by POPQC, not a standalone full-circuit VOQC run.",
             size=14, fill=MUTED, anchor="start"),
        "</svg>",
    ])
    return "\n".join(svg)


def main() -> None:
    qcog, popqc = load_csv(QCOG_CSV), load_csv(POPQC_CSV)
    common = sorted(qcog.keys() & popqc.keys())
    data: list[dict[str, object]] = []
    for circuit in common:
        q, p = qcog[circuit], popqc[circuit]
        if q.get("status") != "ok" or p.get("status") != "ok":
            continue
        if int(q["input_gates"]) != int(p["input_gates"]):
            raise ValueError(f"Input gate counts differ for {circuit}")
        try:
            qtime = float(q["wall_seconds"])
            vtime = float(p["voqc_seconds"])
        except (KeyError, ValueError) as exc:
            raise ValueError(f"Missing runtime for {circuit}") from exc
        if qtime <= 0 or vtime <= 0:
            continue
        data.append({"circuit": circuit, "qcog": qtime, "voqc": vtime})
    data.sort(key=lambda row: (float(row["qcog"]), str(row["circuit"])))
    if not data:
        raise ValueError("No matched successful circuits with positive runtimes")

    OUT.mkdir(parents=True, exist_ok=True)
    svg_path = OUT / "runtime_by_circuit.svg"
    png_path = OUT / "runtime_by_circuit.png"
    pdf_path = OUT / "runtime_by_circuit.pdf"
    svg_path.write_text(make_svg(data), encoding="utf-8")
    renderer = shutil.which("rsvg-convert")
    if not renderer:
        raise RuntimeError(f"Wrote {svg_path}, but rsvg-convert is needed for PNG/PDF export")
    subprocess.run([renderer, "-o", str(png_path), "-w", "3600", str(svg_path)], check=True)
    subprocess.run([renderer, "-f", "pdf", "-o", str(pdf_path), str(svg_path)], check=True)
    print(f"Compared {len(data)} circuits")
    print(f"Wrote {png_path}")
    print(f"Wrote {pdf_path}")
    print(f"Wrote {svg_path}")


if __name__ == "__main__":
    main()
