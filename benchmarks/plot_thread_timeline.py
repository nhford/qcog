#!/usr/bin/env python3
"""Render a thread-count timeline from a runner CSV as a standalone SVG."""
from __future__ import annotations

import argparse
import csv
import html
import math
from pathlib import Path


COLORS = {
    "phases_1_3": "#3568a8",
    "relinking": "#e07a2d",
    "phase4": "#7c68a6",
    "compaction": "#68737d",
    "pauli_propagation": "#cf4b5b",
}

LEGEND = (
    ("phases_1_3", "Phases 1-3"),
    ("relinking", "Relinking"),
    ("phase4", "Phase 4"),
    ("pauli_propagation", "Pauli Propagation"),
    ("compaction", "Compaction"),
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timeline_csv", type=Path)
    parser.add_argument("--output", type=Path, help="SVG output (default: beside CSV)")
    parser.add_argument(
        "-l", "--log-scale", type=int, choices=(0, 1), default=0, metavar="0|1",
        help="use a log10(1 + work items) vertical scale (1 enables it)",
    )
    parser.add_argument("--fused", action="store_true", help="label phases 1-3 as fused")
    args = parser.parse_args()
    log_scale = args.log_scale == 1
    with args.timeline_csv.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        parser.error("timeline CSV has no phase rows")

    output = args.output or args.timeline_csv.with_suffix(".svg")
    output.parent.mkdir(parents=True, exist_ok=True)
    width, height = 1280, 700
    left, right, top, bottom = 100, 30, 35, 120
    plot_w, plot_h = width - left - right, height - top - bottom
    xmax = max(float(r["start_seconds"]) + float(r["duration_seconds"]) for r in rows)
    ymax = max(int(r["threads"]) for r in rows)
    xmax = xmax or 1.0
    ymax = ymax or 1
    y_transform = (lambda value: math.log10(value + 1)) if log_scale else (lambda value: value)
    y_max = y_transform(ymax) or 1
    esc = html.escape
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,sans-serif;fill:#18212b}.small{font-size:12px}.axis{stroke:#28323c;stroke-width:1.5}.grid{stroke:#dbe1e7;stroke-width:1}</style>',
    ]
    if log_scale:
        y_ticks = [0]
        value = 1
        while value < ymax:
            y_ticks.append(value)
            value *= 10
        if y_ticks[-1] != ymax:
            y_ticks.append(ymax)
    else:
        y_ticks = [ymax * tick / 5 for tick in range(6)]
    for value in y_ticks:
        fraction = y_transform(value) / y_max
        y = top + plot_h * (1 - fraction)
        parts += [f'<line class="grid" x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}"/>',
                  f'<text class="small" x="{left-10}" y="{y+4:.1f}" text-anchor="end">{value:,.0f}</text>']
    for tick in range(6):
        value = xmax * tick / 5
        x = left + plot_w * tick / 5
        parts += [f'<line class="grid" x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{height-bottom}"/>',
                  f'<text class="small" x="{x:.1f}" y="{height-bottom+22}" text-anchor="middle">{value:.3g}</text>']
    parts += [f'<line class="axis" x1="{left}" y1="{top}" x2="{left}" y2="{height-bottom}"/>',
              f'<line class="axis" x1="{left}" y1="{height-bottom}" x2="{width-right}" y2="{height-bottom}"/>',
              f'<text x="{left+plot_w/2}" y="{height-bottom+54}" text-anchor="middle" font-size="15">Elapsed time (seconds)</text>',
              f'<text x="24" y="{top+plot_h/2}" text-anchor="middle" font-size="15" transform="rotate(-90 24 {top+plot_h/2})">Modeled work items{" (log scale)" if log_scale else ""} (gates / serial)</text>']
    relink_anchors = []
    for row in rows:
        start = float(row["start_seconds"])
        duration = float(row["duration_seconds"])
        count = int(row["threads"])
        x = left + plot_w * start / xmax
        bar_w = max(plot_w * duration / xmax, 1.2)
        bar_h = plot_h * y_transform(count) / y_max
        y = top + plot_h - bar_h
        category = row.get("category", "")
        if not category:
            phase = row.get("phase", "").lower()
            if "relink" in phase:
                category = "relinking"
            elif "compact" in phase:
                category = "compaction"
            elif "pauli" in phase:
                category = "pauli_propagation"
            elif "rz" in phase or "routine 4" in phase:
                category = "phase4"
            else:
                category = "phases_1_3"
        title = f'{row["phase"]}: {count:,} work items, {duration:.6g} s'
        parts.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{bar_w:.2f}" '
            f'height="{bar_h:.2f}" fill="{COLORS.get(category, "#7c68a6")}" '
            f'stroke="white" stroke-width="1"><title>{esc(title)}</title></rect>'
        )
        if category == "relinking":
            relink_anchors.append((duration, x + bar_w / 2))

    if relink_anchors:
        _, anchor_x = max(relink_anchors)
        label_x = min(max(anchor_x + 76, left + 70), width - right - 65)
        label_y = top + 24
        parts += [
            '<defs><marker id="relink-arrow" markerWidth="7" markerHeight="7" '
            'refX="5" refY="3.5" orient="auto"><path d="M0,0 L7,3.5 L0,7 z" '
            f'fill="{COLORS["relinking"]}"/></marker></defs>',
            f'<line x1="{label_x-6:.1f}" y1="{label_y+4:.1f}" '
            f'x2="{anchor_x:.1f}" y2="{top+7:.1f}" stroke="{COLORS["relinking"]}" '
            'stroke-width="1.5" marker-end="url(#relink-arrow)"/>',
            f'<rect x="{label_x-6:.1f}" y="{label_y-14:.1f}" width="68" height="18" '
            'fill="white"/>',
            f'<text class="small" x="{label_x:.1f}" y="{label_y:.1f}" '
            f'fill="{COLORS["relinking"]}" font-weight="bold">Relinking</text>',
        ]

    labels = [(key, f"{label} (Fused)" if key == "phases_1_3" and args.fused
               else f"{label} (Separate)" if key == "phases_1_3" else label)
              for key, label in LEGEND]
    item_widths = [24 + len(label) * 7 for _, label in labels]
    gap = 22
    legend_x = (width - sum(item_widths) - gap * (len(labels) - 1)) / 2
    legend_y = height - bottom + 82
    for (key, label), item_width in zip(labels, item_widths):
        parts += [
            f'<rect x="{legend_x:.1f}" y="{legend_y:.1f}" width="14" height="14" fill="{COLORS[key]}"/>',
            f'<text class="small" x="{legend_x+20:.1f}" y="{legend_y+12:.1f}">{esc(label)}</text>',
        ]
        legend_x += item_width + gap
    parts.append('</svg>')
    output.write_text('\n'.join(parts), encoding="utf-8")
    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
