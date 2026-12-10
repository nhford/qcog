#!/usr/bin/env python3
"""Render a thread-count timeline from a runner CSV as a standalone SVG."""
from __future__ import annotations

import argparse
import csv
import html
import math
from pathlib import Path


COLORS = {
    "gate-parallel": "#3568a8",
    "qubit-parallel": "#e6a23c",
    "host / serial": "#68737d",
    "segment-parallel": "#4d9a78",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("timeline_csv", type=Path)
    parser.add_argument("--output", type=Path, help="SVG output (default: beside CSV)")
    parser.add_argument(
        "-l", "--log-scale", type=int, choices=(0, 1), default=0, metavar="0|1",
        help="use a log10(1 + work items) vertical scale (1 enables it)",
    )
    args = parser.parse_args()
    log_scale = args.log_scale == 1
    with args.timeline_csv.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        parser.error("timeline CSV has no phase rows")

    output = args.output or args.timeline_csv.with_suffix(".svg")
    output.parent.mkdir(parents=True, exist_ok=True)
    width, height = 1280, 760
    left, right, top, bottom = 100, 30, 80, 240
    plot_w, plot_h = width - left - right, height - top - bottom
    xmax = max(float(r["start_seconds"]) + float(r["duration_seconds"]) for r in rows)
    ymax = max(int(r["threads"]) for r in rows)
    xmax = xmax or 1.0
    ymax = ymax or 1
    y_transform = (lambda value: math.log10(value + 1)) if log_scale else (lambda value: value)
    y_max = y_transform(ymax) or 1
    esc = html.escape
    # Older timeline CSVs predate the mode column and were generated with full relinking.
    link_mode = rows[0].get("link_mode", "relink")
    rz_label_mode = rows[0].get("rz_label_mode", "cpu")
    titles = {
        "inline-123": "qcog timeline · inline link updates, stages 1–3",
        "relink": "qcog timeline · full per-qubit relink",
        "per-gate-1234": "qcog timeline · per-gate relink, stages 1–4",
    }
    mode_notes = {
        "inline-123": "Inline unlinking during apply for stages 1–3",
        "relink": "Full per-qubit relink after rewrite stages",
        "per-gate-1234": "Per-gate repair after stages 1–4 and Pauli propagation",
    }
    title = titles.get(link_mode, "qcog timeline · relink")
    mode_note = f"Link mode = {mode_notes.get(link_mode, link_mode)}"
    rz_mode_notes = {
        "cpu": "RZ labeling = CPU sequential baseline",
        "gpu-qubit-recompute": "RZ labeling = one GPU worker per qubit with causal recomputation",
        "gpu-per-rz": "RZ labeling = one GPU worker per RZ gate",
    }
    mode_note += f" · {rz_mode_notes.get(rz_label_mode, rz_label_mode)}"
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        '<style>text{font-family:Arial,sans-serif;fill:#18212b}.small{font-size:12px}.axis{stroke:#28323c;stroke-width:1.5}.grid{stroke:#dbe1e7;stroke-width:1}</style>',
        f'<text x="{width/2}" y="28" text-anchor="middle" font-size="20" font-weight="bold">{esc(title)}</text>',
        f'<text x="{width/2}" y="50" text-anchor="middle" font-size="13">Bar width = measured phase time; bar height = primary parallel work items{" (log y: log10(1 + items))" if log_scale else ""} · {esc(mode_note)}</text>',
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
              f'<text x="24" y="{top+plot_h/2}" text-anchor="middle" font-size="15" transform="rotate(-90 24 {top+plot_h/2})">Modeled work items{" (log scale)" if log_scale else ""} (gates / qubits / serial)</text>']
    for row in rows:
        start = float(row["start_seconds"])
        duration = float(row["duration_seconds"])
        count = int(row["threads"])
        x = left + plot_w * start / xmax
        bar_w = max(plot_w * duration / xmax, 1.2)
        bar_h = plot_h * y_transform(count) / y_max
        y = top + plot_h - bar_h
        kind = row["kind"]
        title = f'{row["phase"]}: {count:,} work items, {duration:.6g} s'
        parts += [f'<rect x="{x:.2f}" y="{y:.2f}" width="{bar_w:.2f}" height="{bar_h:.2f}" fill="{COLORS.get(kind, "#7c68a6")}" stroke="white" stroke-width="1"><title>{esc(title)}</title></rect>']
        if duration / xmax >= 0.055:
            label = esc(row.get("short_phase", row["phase"]))
            parts.append(f'<text class="small" x="{x+bar_w/2:.2f}" y="{max(top+12,y-4):.2f}" text-anchor="middle">{label}</text>')
    kinds = list(dict.fromkeys(row["kind"] for row in rows))
    legend_y = height - bottom + 86
    legend_x = left
    for kind in kinds:
        color = COLORS.get(kind, "#7c68a6")
        parts += [f'<rect x="{legend_x}" y="{legend_y}" width="13" height="13" fill="{color}"/>',
                  f'<text class="small" x="{legend_x+19}" y="{legend_y+11}">{esc(kind)}</text>']
        legend_x += 35 + len(kind) * 7
    rewrite_link_notes = {
        "inline-123": "H/S/C bars include inline link updates during apply; routine 4 still relinks after merging.",
        "relink": "H/S/C bars show gate-parallel rewrites; full relinking is a separate qubit-parallel bar.",
        "per-gate-1234": "H/S/C/Z relinks and Pauli post-pass repair are separate gate-parallel bars.",
    }
    rewrite_link_note = rewrite_link_notes.get(link_mode, "Relinking is shown as separate phase bars.")
    rz_notes = {
        "cpu": "Z is split into circuit D2H, CPU parity labeling, group H2D, GPU merge, and a separate relink bar.",
        "gpu-qubit-recompute": "Z is split into candidate selection, per-qubit causal recomputation, label gather, sort/group, GPU merge, and relink.",
        "gpu-per-rz": "Z is split into candidate selection, per-RZ causal walks, sort/group, GPU merge, and relink.",
    }
    notes = [
        "Phase key: P = X/Z Pauli propagation; H = Hadamard identities (H-P-H, H-P-CNOT-P†-H, H-CNOT-H).",
        "S = H/X cancellation plus Rz commuting merge; C = CNOT commutation search/cancellation; Z = Rz parity-group merge.",
        "Complexity per pass: H matching is O(G) total work. The Rz/CNOT forward-commutation searches are O(G²) worst case if unbounded;",
        "this code caps each start at 64 candidates, making the implemented scan O(64G) = O(G) for a fixed cap, but may miss farther matches. G = gates.",
        ("P is host serial Pauli propagation; existing links are used before it, then repaired per gate afterward. Final compaction is shown separately."
         if link_mode == "per-gate-1234"
         else "P is host serial Pauli propagation; its before/after relinks are separate qubit-parallel bars. Final compaction is also shown separately."),
        rewrite_link_note,
        rz_notes.get(rz_label_mode, "RZ routine phases are detailed where timings are available."),
    ]
    for index, note in enumerate(notes):
        parts.append(f'<text x="{left}" y="{height-bottom+119+index*19}" font-size="12">{esc(note)}</text>')
    parts.append('</svg>')
    output.write_text('\n'.join(parts), encoding="utf-8")
    print(f"Wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
