#!/usr/bin/env python3
"""Compare full relinking with inline unlinking for rewrite stages 1--3."""

from __future__ import annotations

import argparse
import csv
import math
import re
import shutil
import statistics
import subprocess
import tempfile
import time
from collections import Counter
from html import escape
from pathlib import Path

from run_optimizer_benchmarks import (
    qasm_counts,
    resolve_binary,
    select_circuits,
)

ROUNDS = re.compile(r"Light pass converged after\s+(\d+)\s+rounds\.")
LINK_COUNTS = re.compile(
    r"First-round stage ([123]) link matches: candidates=(\d+), rejected=(\d+)"
)
MODES = ("relink", "inline-123", "per-gate-1234")
MODE_LABELS = {
    "relink": "Per-qubit full relink",
    "inline-123": "Inline unlink in stages 1–3",
    "per-gate-1234": "Per-gate relink (stages 1–4 + Pauli)",
}


def input_circuits(root: Path, limit: int) -> list[Path]:
    paths = [
        path
        for path in root.rglob("*.qasm")
        if "expected" not in path.relative_to(root).parts
        and "hadamard" not in {part.lower() for part in path.relative_to(root).parts}
    ]
    return select_circuits(paths, limit)


def run_one(binary: str, circuit: Path, mode: str, timeout: float) -> dict[str, object]:
    started = time.perf_counter()
    row: dict[str, object] = {
        "circuit": str(circuit),
        "mode": mode,
        "status": "runner_error",
        "wall_seconds": "",
        "rounds": "",
        "input_gates": "",
        "output_gates": "",
        "gates_removed": "",
        "reduction_percent": "",
        "first_round_candidates_s1": 0,
        "first_round_rejected_s1": 0,
        "first_round_candidates_s2": 0,
        "first_round_rejected_s2": 0,
        "first_round_candidates_s3": 0,
        "first_round_rejected_s3": 0,
        "error": "",
    }
    try:
        with tempfile.TemporaryDirectory(prefix="qcog-link-bench-") as temp_dir:
            output_path = Path(temp_dir) / "optimized.qasm"
            with output_path.open("w", encoding="utf-8") as output:
                result = subprocess.run(
                    [binary, "--link-mode", mode, "-f", str(circuit.resolve())],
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

            rounds_match = ROUNDS.search(result.stderr)
            if rounds_match:
                row["rounds"] = int(rounds_match.group(1))
            row["output_gates"] = sum(qasm_counts(output_path).values())
            if mode == "inline-123":
                for stage, candidates, rejected in LINK_COUNTS.findall(result.stderr):
                    row[f"first_round_candidates_s{stage}"] = int(candidates)
                    row[f"first_round_rejected_s{stage}"] = int(rejected)
            row["status"] = "ok"
    except subprocess.TimeoutExpired:
        row["wall_seconds"] = time.perf_counter() - started
        row["status"] = "timeout"
        row["error"] = f"Exceeded timeout of {timeout:g} seconds"
    except OSError as error:
        row["wall_seconds"] = time.perf_counter() - started
        row["error"] = str(error)
    return row


def median(values: list[float]) -> float:
    return statistics.median(values)


def summarize(rows: list[dict[str, object]], trials: int) -> list[dict[str, object]]:
    grouped: dict[tuple[str, str], list[dict[str, object]]] = {}
    for row in rows:
        if row["status"] == "ok":
            grouped.setdefault((str(row["circuit"]), str(row["mode"])), []).append(row)

    summary: list[dict[str, object]] = []
    circuits = sorted({circuit for circuit, _mode in grouped})
    for circuit in circuits:
        by_mode = {mode: grouped.get((circuit, mode), []) for mode in MODES}
        if any(len(by_mode[mode]) != trials for mode in MODES):
            continue
        relink = by_mode["relink"]
        inline = by_mode["inline-123"]
        per_gate = by_mode["per-gate-1234"]
        relink_time = median([float(row["wall_seconds"]) for row in relink])
        inline_time = median([float(row["wall_seconds"]) for row in inline])
        per_gate_time = median([float(row["wall_seconds"]) for row in per_gate])
        relink_rounds = median([float(row["rounds"]) for row in relink])
        inline_rounds = median([float(row["rounds"]) for row in inline])
        per_gate_rounds = median([float(row["rounds"]) for row in per_gate])
        relink_gates = median([float(row["output_gates"]) for row in relink])
        inline_gates = median([float(row["output_gates"]) for row in inline])
        per_gate_gates = median([float(row["output_gates"]) for row in per_gate])
        input_gates = median([float(row["input_gates"]) for row in relink])
        out: dict[str, object] = {
            "circuit": circuit,
            "relink_median_seconds": relink_time,
            "inline_median_seconds": inline_time,
            "per_gate_median_seconds": per_gate_time,
            "inline_over_relink": inline_time / relink_time if relink_time else "",
            "per_gate_over_relink": per_gate_time / relink_time if relink_time else "",
            "inline_extra_rounds": inline_rounds - relink_rounds,
            "per_gate_extra_rounds": per_gate_rounds - relink_rounds,
            "input_gates": input_gates,
            "relink_output_gates": relink_gates,
            "inline_output_gates": inline_gates,
            "per_gate_output_gates": per_gate_gates,
            "relink_gates_removed": input_gates - relink_gates,
            "inline_gates_removed": input_gates - inline_gates,
            "per_gate_gates_removed": input_gates - per_gate_gates,
            "inline_output_gate_delta": inline_gates - relink_gates,
            "per_gate_output_gate_delta": per_gate_gates - relink_gates,
        }
        for stage in (1, 2, 3):
            out[f"first_round_candidates_s{stage}"] = median(
                [float(row[f"first_round_candidates_s{stage}"]) for row in inline]
            )
            out[f"first_round_rejected_s{stage}"] = median(
                [float(row[f"first_round_rejected_s{stage}"]) for row in inline]
            )
        summary.append(out)
    return summary


def chart_svg(summary: list[dict[str, object]], trials: int) -> str:
    if not summary:
        raise ValueError("No circuits completed all trials in both link modes")

    width, height = 1500, 1230
    panel_x, panel_w = 70, 1360
    mode_keys = {"relink": "relink", "inline-123": "inline", "per-gate-1234": "per_gate"}
    total_times = {
        mode: sum(float(row[f"{key}_median_seconds"]) for row in summary)
        for mode, key in mode_keys.items()
    }
    inline_ratio = math.exp(sum(math.log(float(row["inline_over_relink"]))
                                for row in summary) / len(summary))
    per_gate_ratio = math.exp(sum(math.log(float(row["per_gate_over_relink"]))
                                  for row in summary) / len(summary))
    mode_colors = {"relink": "#3568a8", "inline-123": "#d97706",
                   "per-gate-1234": "#238636"}

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        '<style>text{font-family:Arial,sans-serif;fill:#18212b}.muted{fill:#64748b}.axis{stroke:#94a3b8;stroke-width:1}.grid{stroke:#e2e8f0;stroke-width:1}</style>',
        f'<text x="{width/2}" y="38" text-anchor="middle" font-size="26" font-weight="700">GPU Relink Strategy Ablation</text>',
        f'<text x="{width/2}" y="65" text-anchor="middle" font-size="15" class="muted">{len(summary)} circuits · {trials} trials per mode · paired geomean vs per-qubit relink: inline {inline_ratio:.3f}×, per-gate {per_gate_ratio:.3f}×</text>',
    ]

    # Panel 1: total runtime over the paired benchmark suite.
    x0, plot_w = panel_x + 300, 960
    parts += [
        '<text x="70" y="108" font-size="20" font-weight="700">1. End-to-end runtime</text>',
        f'<text x="70" y="132" font-size="13" class="muted">Sum of per-circuit medians (seconds)</text>',
    ]
    max_time = max(total_times.values()) * 1.12 or 1.0
    for tick in range(6):
        x = x0 + plot_w * tick / 5
        value = max_time * tick / 5
        parts.append(f'<line class="grid" x1="{x:.1f}" y1="145" x2="{x:.1f}" y2="285"/>')
        parts.append(f'<text x="{x:.1f}" y="306" text-anchor="middle" font-size="12" class="muted">{value:.2f}</text>')
    for i, mode in enumerate(MODES):
        value = total_times[mode]
        y = 164 + i * 46
        bar = value / max_time * plot_w
        parts.append(f'<text x="{x0-18}" y="{y+5}" text-anchor="end" font-size="14">{escape(MODE_LABELS[mode])}</text>')
        parts.append(f'<rect x="{x0}" y="{y-14}" width="{bar:.1f}" height="28" rx="4" fill="{mode_colors[mode]}"/>')
        parts.append(f'<text x="{x0+bar+10:.1f}" y="{y+5}" font-size="14">{value:.2f}s</text>')
    parts.append(f'<text x="{x0+plot_w/2}" y="332" text-anchor="middle" font-size="13" class="muted">Lower is faster · green is the per-gate repair candidate</text>')

    # Panel 2: number of circuits at each change in convergence rounds.
    parts.append('<text x="70" y="386" font-size="20" font-weight="700">2. Extra convergence rounds</text>')
    parts.append('<text x="70" y="410" font-size="13" class="muted">Candidate mode minus per-qubit relink; positive means more rounds</text>')
    delta_counts = {
        "inline-123": Counter(int(round(float(row["inline_extra_rounds"]))) for row in summary),
        "per-gate-1234": Counter(int(round(float(row["per_gate_extra_rounds"]))) for row in summary),
    }
    all_deltas = [delta for counts in delta_counts.values() for delta in counts]
    deltas = list(range(min(all_deltas, default=0), max(all_deltas, default=0) + 1))
    hist_x, hist_y, hist_w, hist_h = panel_x + 90, 445, 1180, 120
    max_count = max((max(counts.values(), default=0) for counts in delta_counts.values()), default=1)
    slot = hist_w / max(len(deltas), 1)
    for i, delta in enumerate(deltas):
        label = f"+{delta}" if delta > 0 else str(delta)
        for j, mode in enumerate(("inline-123", "per-gate-1234")):
            count = delta_counts[mode][delta]
            bar_h = count / max_count * hist_h
            x = hist_x + i * slot + slot * (0.12 + 0.4 * j)
            bar_w = slot * 0.32
            parts.append(f'<rect x="{x:.1f}" y="{hist_y+hist_h-bar_h:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" rx="3" fill="{mode_colors[mode]}"/>')
            if count:
                parts.append(f'<text x="{x+bar_w/2:.1f}" y="{hist_y+hist_h-bar_h-6:.1f}" text-anchor="middle" font-size="11">{count}</text>')
        parts.append(f'<text x="{hist_x+i*slot+slot/2:.1f}" y="{hist_y+hist_h+20}" text-anchor="middle" font-size="12" class="muted">{label}</text>')
    parts.append(f'<rect x="{hist_x+hist_w/2-145}" y="{hist_y+hist_h+40}" width="12" height="12" fill="{mode_colors["inline-123"]}"/><text x="{hist_x+hist_w/2-128}" y="{hist_y+hist_h+51}" font-size="12" class="muted">inline</text><rect x="{hist_x+hist_w/2-40}" y="{hist_y+hist_h+40}" width="12" height="12" fill="{mode_colors["per-gate-1234"]}"/><text x="{hist_x+hist_w/2-23}" y="{hist_y+hist_h+51}" font-size="12" class="muted">per-gate</text>')

    # Panel 3: realized reduction after the optimizer reaches convergence.
    input_gate_total = sum(float(row["input_gates"]) for row in summary)
    removed_by_mode = {
        "relink": sum(float(row["relink_gates_removed"]) for row in summary),
        "inline-123": sum(float(row["inline_gates_removed"]) for row in summary),
        "per-gate-1234": sum(float(row["per_gate_gates_removed"]) for row in summary),
    }
    parts.append('<text x="70" y="662" font-size="20" font-weight="700">3. Realized gate reduction</text>')
    parts.append('<text x="70" y="686" font-size="13" class="muted">Input gates minus final output gates, summed across per-circuit medians</text>')
    reduction_x, reduction_w = panel_x + 300, 960
    reduction_max = max(*removed_by_mode.values(), 1) * 1.12
    for tick in range(6):
        x = reduction_x + reduction_w * tick / 5
        value = reduction_max * tick / 5
        parts.append(f'<line class="grid" x1="{x:.1f}" y1="700" x2="{x:.1f}" y2="842"/>')
        parts.append(f'<text x="{x:.1f}" y="863" text-anchor="middle" font-size="12" class="muted">{value:.0f}</text>')
    for i, mode in enumerate(MODES):
        value = removed_by_mode[mode]
        y = 724 + i * 43
        bar = value / reduction_max * reduction_w
        pct = value / input_gate_total * 100 if input_gate_total else 0.0
        parts.append(f'<text x="{reduction_x-18}" y="{y+5}" text-anchor="end" font-size="14">{escape(MODE_LABELS[mode])}</text>')
        parts.append(f'<rect x="{reduction_x}" y="{y-14}" width="{bar:.1f}" height="28" rx="4" fill="{mode_colors[mode]}"/>')
        parts.append(f'<text x="{reduction_x+bar+10:.1f}" y="{y+5}" font-size="14">{value:.0f} gates ({pct:.1f}%)</text>')
    parts.append(f'<text x="{reduction_x+reduction_w/2}" y="875" text-anchor="middle" font-size="13" class="muted">Total input: {input_gate_total:.0f} gates · higher means more gates removed at convergence</text>')

    # Panel 4: rejected match proposals from the first round, separated by stage.
    parts.append('<text x="70" y="950" font-size="20" font-weight="700">4. First-round pattern conflicts</text>')
    parts.append('<text x="70" y="974" font-size="13" class="muted">Inline mode only · summed across the suite · rejected / candidate matches</text>')
    stages = []
    for stage in (1, 2, 3):
        candidates = sum(float(row[f"first_round_candidates_s{stage}"]) for row in summary)
        rejected = sum(float(row[f"first_round_rejected_s{stage}"]) for row in summary)
        stages.append((stage, candidates, rejected))
    max_rejected = max((rejected for _stage, _candidates, rejected in stages), default=1) or 1
    conflict_x, conflict_y, conflict_w, conflict_h = panel_x + 180, 1008, 1050, 120
    slot = conflict_w / 3
    for i, (stage, candidates, rejected) in enumerate(stages):
        x = conflict_x + i * slot + slot * 0.18
        bar_w = slot * 0.42
        bar_h = rejected / max_rejected * conflict_h
        parts.append(f'<rect x="{x:.1f}" y="{conflict_y+conflict_h-bar_h:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" rx="3" fill="#b91c1c"/>')
        rate = rejected / candidates * 100 if candidates else 0.0
        parts.append(f'<text x="{x+bar_w/2:.1f}" y="{conflict_y+conflict_h-bar_h-7:.1f}" text-anchor="middle" font-size="13">{rejected:.0f} ({rate:.1f}%)</text>')
        parts.append(f'<text x="{x+bar_w/2:.1f}" y="{conflict_y+conflict_h+22}" text-anchor="middle" font-size="13" class="muted">Stage {stage}: {candidates:.0f} candidates</text>')
    parts += [
        '<line class="axis" x1="70" y1="1195" x2="1430" y2="1195"/>',
        '<text x="750" y="1218" text-anchor="middle" font-size="12" class="muted">Inline unlink reserves each affected wire before apply; conflicts are retried in later fixed-point rounds.</text>',
        '</svg>',
    ]
    return "\n".join(parts)


def convert_png(svg_path: Path, png_path: Path) -> None:
    renderer = shutil.which("rsvg-convert")
    if renderer:
        subprocess.run([renderer, "-o", str(png_path), str(svg_path)], check=True)
        return
    renderer = shutil.which("magick")
    if renderer:
        subprocess.run([renderer, str(svg_path), str(png_path)], check=True)
        return
    renderer = shutil.which("convert")
    if renderer:
        subprocess.run([renderer, str(svg_path), str(png_path)], check=True)
        return
    raise RuntimeError(
        f"Saved {svg_path}, but PNG conversion needs rsvg-convert or ImageMagick"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="./qcog")
    parser.add_argument("--input-dir", default="benchmarks")
    parser.add_argument("--output-dir", default="results/link-benchmark")
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--trials", type=int, default=4)
    parser.add_argument("--timeout", type=float, default=600)
    args = parser.parse_args()
    if args.limit < 1 or args.trials < 1:
        parser.error("--limit and --trials must be positive")

    try:
        binary = resolve_binary(args.binary)
    except FileNotFoundError as error:
        parser.error(str(error))
    input_dir = Path(args.input_dir).resolve()
    if not input_dir.is_dir():
        parser.error(f"input directory does not exist: {input_dir}")
    circuits = input_circuits(input_dir, args.limit)
    if not circuits:
        parser.error(f"no QASM circuits found under {input_dir}")

    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    raw_rows: list[dict[str, object]] = []
    total_runs = len(circuits) * args.trials * len(MODES)
    run_index = 0
    for circuit_index, circuit in enumerate(circuits):
        for trial in range(1, args.trials + 1):
            # Rotate mode order to reduce order and thermal bias.
            offset = (circuit_index + trial) % len(MODES)
            modes = MODES[offset:] + MODES[:offset]
            for mode in modes:
                run_index += 1
                row = run_one(binary, circuit, mode, args.timeout)
                input_gates = sum(qasm_counts(circuit).values())
                row["input_gates"] = input_gates
                if row["status"] == "ok":
                    row["gates_removed"] = input_gates - int(row["output_gates"])
                    row["reduction_percent"] = (
                        100 * float(row["gates_removed"]) / input_gates
                        if input_gates else 0.0
                    )
                row["trial"] = trial
                row["circuit"] = circuit.relative_to(input_dir).as_posix()
                raw_rows.append(row)
                print(
                    f"[{run_index}/{total_runs}] {row['status']}: {mode} "
                    f"{row['circuit']} ({row['wall_seconds']} s)",
                    flush=True,
                )

    raw_path = output_dir / "link_benchmark_runs.csv"
    columns = [
        "circuit", "trial", "mode", "status", "wall_seconds", "rounds",
        "input_gates", "output_gates", "gates_removed", "reduction_percent",
        "first_round_candidates_s1", "first_round_rejected_s1",
        "first_round_candidates_s2", "first_round_rejected_s2",
        "first_round_candidates_s3", "first_round_rejected_s3", "error",
    ]
    with raw_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(raw_rows)

    summary = summarize(raw_rows, args.trials)
    summary_path = output_dir / "link_benchmark_summary.csv"
    summary_columns = [
        "circuit", "relink_median_seconds", "inline_median_seconds",
        "per_gate_median_seconds", "inline_over_relink",
        "per_gate_over_relink", "inline_extra_rounds", "per_gate_extra_rounds",
        "input_gates", "relink_output_gates", "inline_output_gates",
        "per_gate_output_gates", "relink_gates_removed", "inline_gates_removed",
        "per_gate_gates_removed", "inline_output_gate_delta",
        "per_gate_output_gate_delta",
        *(f"first_round_{kind}_s{stage}" for stage in (1, 2, 3)
          for kind in ("candidates", "rejected")),
    ]
    with summary_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=summary_columns)
        writer.writeheader()
        writer.writerows(summary)

    svg_path = output_dir / "link_benchmark.svg"
    png_path = output_dir / "link_benchmark.png"
    svg_path.write_text(chart_svg(summary, args.trials), encoding="utf-8")
    convert_png(svg_path, png_path)
    print(f"Wrote {raw_path}, {summary_path}, and {png_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
