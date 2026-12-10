#!/usr/bin/env python3
"""Plot per-circuit gate-count reduction for POPQC and QCOG."""

from __future__ import annotations

import csv
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
POPQC_CSV = ROOT.parent / "popqc" / "optimizer_results.csv"
QCOG_CSV = ROOT / "optimizer_results.csv"
OUTPUT = ROOT / "results" / "circuit-size" / "circuit_size_reduction_comparison.svg"


def load_rows(path: Path) -> dict[str, dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as source:
        return {row["circuit"]: row for row in csv.DictReader(source)}


def svg_text(x: float, y: float, value: str, *, size: int = 14,
             fill: str = "#263445", anchor: str = "middle",
             weight: str = "normal", rotate: float | None = None) -> str:
    transform = f' transform="rotate({rotate:g} {x:g} {y:g})"' if rotate is not None else ""
    return (f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" '
            f'font-family="Inter, Arial, sans-serif" font-size="{size}px" '
            f'font-weight="{weight}" fill="{fill}"{transform}>{value}</text>')


def main() -> None:
    popqc = load_rows(POPQC_CSV)
    qcog = load_rows(QCOG_CSV)
    if popqc.keys() != qcog.keys():
        raise ValueError("POPQC and QCOG result files do not contain the same circuits")

    data = []
    for circuit in sorted(popqc):
        p, q = popqc[circuit], qcog[circuit]
        if p["status"] != "ok" or q["status"] != "ok":
            continue
        if int(p["input_gates"]) != int(q["input_gates"]):
            raise ValueError(f"Input gate counts differ for {circuit}")
        data.append((circuit, float(p["reduction_percent"]),
                     float(q["reduction_percent"]), int(p["input_gates"])))

    width, height = 1260, 940
    left, top, plot_w, plot_h = 115, 125, 790, 680
    right = left + plot_w
    bottom = top + plot_h
    palette = {"small": "#3977B8", "popqc": "#D07A32"}

    def sx(v: float) -> float:
        return left + v * plot_w / 100

    def sy(v: float) -> float:
        return bottom - v * plot_h / 100

    vals_p = [r[1] for r in data]
    vals_q = [r[2] for r in data]
    mean_p = sum(vals_p) / len(vals_p)
    mean_q = sum(vals_q) / len(vals_q)
    med_p = sorted(vals_p)[len(vals_p) // 2]
    med_q = sorted(vals_q)[len(vals_q) // 2]
    pop_better = sum(p > q for p, q in zip(vals_p, vals_q))
    qcog_better = sum(q > p for p, q in zip(vals_p, vals_q))
    tied = len(data) - pop_better - qcog_better

    elements = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        svg_text(62, 49, "Gate-count reduction by circuit", size=27, anchor="start", weight="700", fill="#17283B"),
        svg_text(62, 79, "POPQC vs. QCOG · 71 shared circuits · percent reduction from each circuit’s original gate count", size=15, anchor="start", fill="#5B6877"),
    ]

    for tick in range(0, 101, 20):
        elements.append(f'<line x1="{left}" y1="{sy(tick):.1f}" x2="{right}" y2="{sy(tick):.1f}" stroke="#E6EBF0" stroke-width="1"/>')
        elements.append(f'<line x1="{sx(tick):.1f}" y1="{top}" x2="{sx(tick):.1f}" y2="{bottom}" stroke="#E6EBF0" stroke-width="1"/>')
        elements.append(svg_text(left - 17, sy(tick) + 5, str(tick), size=12, anchor="end", fill="#687789"))
        elements.append(svg_text(sx(tick), bottom + 24, str(tick), size=12, fill="#687789"))

    # Equality line: markers above it favor QCOG; below it favor POPQC.
    elements.append(f'<line x1="{sx(0):.1f}" y1="{sy(0):.1f}" x2="{sx(100):.1f}" y2="{sy(100):.1f}" stroke="#657487" stroke-width="2" stroke-dasharray="8 7"/>')
    elements.append(svg_text(sx(74), sy(81) - 12, "Equal reduction", size=12, fill="#657487", rotate=-40))

    for circuit, p, q, _ in data:
        cohort = "popqc" if circuit.startswith("popqc/") else "small"
        elements.append(f'<circle cx="{sx(p):.1f}" cy="{sy(q):.1f}" r="6.2" fill="{palette[cohort]}" fill-opacity="0.78" stroke="#fff" stroke-width="1.5"><title>{circuit}: POPQC {p:.2f}%, QCOG {q:.2f}%</title></circle>')

    elements.append(f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="none" stroke="#AEB9C5" stroke-width="1.2"/>')
    elements.append(svg_text(left + plot_w / 2, bottom + 58, "POPQC gate-count reduction (%)", size=15, weight="600"))
    elements.append(svg_text(29, top + plot_h / 2, "QCOG gate-count reduction (%)", size=15, weight="600", rotate=-90))

    # Summary card and cohort legend.
    card_x, card_y, card_w, card_h = 945, 165, 260, 335
    elements.append(f'<rect x="{card_x}" y="{card_y}" width="{card_w}" height="{card_h}" rx="12" fill="#F6F8FA" stroke="#E1E7ED"/>')
    elements.append(svg_text(card_x + 20, card_y + 31, "Across all circuits", size=15, anchor="start", weight="700", fill="#17283B"))
    elements.append(svg_text(card_x + 20, card_y + 70, f"Mean reduction   {mean_p:.1f}%  /  {mean_q:.1f}%", size=14, anchor="start"))
    elements.append(svg_text(card_x + 20, card_y + 98, "POPQC                     QCOG", size=11, anchor="start", fill="#687789"))
    elements.append(svg_text(card_x + 20, card_y + 136, f"Median               {med_p:.1f}%  /  {med_q:.1f}%", size=14, anchor="start"))
    elements.append(svg_text(card_x + 20, card_y + 176, f"POPQC higher: {pop_better}    QCOG higher: {qcog_better}", size=13, anchor="start"))
    elements.append(svg_text(card_x + 20, card_y + 202, f"Same reduction: {tied}", size=13, anchor="start"))

    elements.append(f'<circle cx="{card_x + 17}" cy="{card_y + 266}" r="6" fill="{palette["small"]}"/>')
    elements.append(svg_text(card_x + 33, card_y + 271, "Small benchmark circuits", size=12, anchor="start"))
    elements.append(f'<circle cx="{card_x + 17}" cy="{card_y + 293}" r="6" fill="{palette["popqc"]}"/>')
    elements.append(svg_text(card_x + 33, card_y + 298, "POPQC benchmark circuits", size=12, anchor="start"))

    # Label the five most different pairs so the largest gaps are easy to spot.
    label_offsets = {
        "small/qft_16.qasm": (22, -24),
        "small/XY_step_100_8.qasm": (22, 25),
        "small/heisenberg_step_45_4.qasm": (20, 45),
        "popqc/hhl_n13_from_python.qasm": (22, 1),
        "popqc/nwq_square_root_n60.qasm": (22, -25),
    }
    featured = sorted(data, key=lambda r: abs(r[2] - r[1]), reverse=True)[:5]
    for circuit, p, q, _ in featured:
        dx, dy = label_offsets.get(circuit, (20, -20))
        x, y = sx(p), sy(q)
        lx, ly = x + dx, y + dy
        label = Path(circuit).name.removesuffix(".qasm")
        elements.append(f'<line x1="{x:.1f}" y1="{y:.1f}" x2="{lx - 4:.1f}" y2="{ly - 4:.1f}" stroke="#738195" stroke-width="1"/>')
        elements.append(svg_text(lx, ly, label, size=11, anchor="start", fill="#344256", weight="600"))

    elements.append(svg_text(62, 892, "Each point is one circuit; points below the dashed line indicate a larger POPQC reduction.", size=13, anchor="start", fill="#5B6877"))
    elements.append("</svg>")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text("\n".join(elements), encoding="utf-8")
    print(f"Wrote {OUTPUT} ({len(data)} circuits)")


if __name__ == "__main__":
    main()
