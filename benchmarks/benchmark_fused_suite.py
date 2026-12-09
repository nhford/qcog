#!/usr/bin/env python3
"""Benchmark normal/fused qcog sequentially, summarize speedups, and plot runtimes.

Timing includes each fresh process's CUDA startup, parsing, optimization, QASM
generation (discarded), and teardown. No equivalence checking is performed.
"""

import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
import time

from compare_fused import run_once
from run_optimizer_benchmarks import qasm_counts, resolve_binary


RESULT_COLUMNS = [
    "circuit", "input_gates", "normal_status", "fused_status",
    "normal_samples", "fused_samples", "normal_wall_ms", "fused_wall_ms",
    "speedup", "error",
]
SAMPLE_COLUMNS = ["circuit", "phase", "run", "mode", "status", "wall_ms", "error"]


def percentile(values, fraction):
    """Linearly interpolate sorted values at (n - 1) * fraction."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def sample(binary, circuit, fused, timeout):
    started = time.perf_counter()
    try:
        elapsed_ms, log = run_once(binary, circuit, fused, timeout)
        return "ok", elapsed_ms, log, ""
    except subprocess.TimeoutExpired as error:
        log = error.stderr or ""
        if isinstance(log, bytes):
            log = log.decode("utf-8", errors="replace")
        return "timeout", (time.perf_counter() - started) * 1000, log, f"Exceeded {timeout:g}s"
    except (OSError, RuntimeError) as error:
        return "error", (time.perf_counter() - started) * 1000, str(error), str(error)


def summarize_and_plot(rows, output_dir, settings, plt, LogNorm):
    paired = [row for row in rows
              if row["normal_status"] == row["fused_status"] == "ok"]
    speedups = [float(row["speedup"]) for row in paired]
    stats = None
    if speedups:
        stats = {
            "q1": percentile(speedups, 0.25),
            "median": statistics.median(speedups),
            "q3": percentile(speedups, 0.75),
            "mean": statistics.mean(speedups),
        }
    summary = {
        "settings": settings,
        "circuits_total": len(rows),
        "circuits_included": len(paired),
        "circuits_excluded": len(rows) - len(paired),
        "excluded": [{"circuit": row["circuit"],
                      "normal_status": row["normal_status"],
                      "fused_status": row["fused_status"]}
                     for row in rows if row not in paired],
        "speedup_definition": "normal median wall ms / fused median wall ms",
        "quartile_method": "linear interpolation at (n - 1) * percentile",
        "weighting": "one speedup per circuit; mean is arithmetic mean of ratios",
        "speedup": stats,
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    fig, ax = plt.subplots(figsize=(8, 7), constrained_layout=True)
    ax.set_xlabel("Normal qcog median wall time (ms)")
    ax.set_ylabel("Fused qcog median wall time (ms)")
    ax.set_title(f"Normal vs fused qcog: {len(paired)}/{len(rows)} circuits completed")
    if paired:
        normal = [float(row["normal_wall_ms"]) for row in paired]
        fused = [float(row["fused_wall_ms"]) for row in paired]
        gates = [max(1, int(row["input_gates"])) for row in paired]
        points = ax.scatter(normal, fused, c=gates, cmap="viridis",
                            norm=LogNorm(vmin=min(gates), vmax=max(max(gates), min(gates) * 1.01)),
                            s=38, alpha=0.8, edgecolors="black", linewidths=0.3, zorder=3)
        lower, upper = min(normal + fused) / 1.3, max(normal + fused) * 1.3
        ax.plot([lower, upper], [lower, upper], "--", color="black", linewidth=1,
                label="Equal runtime (y = x)")
        ax.set(xscale="log", yscale="log", xlim=(lower, upper), ylim=(lower, upper))
        ax.set_aspect("equal", adjustable="box")
        ax.grid(True, which="both", alpha=0.2)
        ax.legend(loc="upper left")
        ax.text(0.98, 0.02,
                "Below line: fused faster\nAbove line: fused slower\n\n"
                + "\n".join(f"{name}: {value:.3f}x" for name, value in stats.items()),
                transform=ax.transAxes, ha="right", va="bottom",
                bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "0.8"})
        fig.colorbar(points, ax=ax, label="Input gates (log color scale; empty circuits shown as 1)")
    else:
        ax.text(0.5, 0.5, "No successful normal/fused pairs", transform=ax.transAxes,
                ha="center", va="center")
    fig.savefig(output_dir / "runtime_comparison.png", dpi=200)
    fig.savefig(output_dir / "runtime_comparison.pdf")
    plt.close(fig)
    print(f"Included {len(paired)}/{len(rows)} circuits; excluded {len(rows) - len(paired)} failures/timeouts.")
    if stats:
        print("Fused speedup (normal / fused):")
        for name, value in stats.items():
            print(f"  {name}: {value:.3f}x")
    print(f"Results: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("benchmarks"))
    parser.add_argument("--binary", default=str(Path(__file__).resolve().parents[1] / "qcog"))
    parser.add_argument("--output-dir", type=Path, default=Path("fused-benchmark-results"))
    parser.add_argument("--repeat", type=int, default=3, help="measured runs per mode (default: 3)")
    parser.add_argument("--warmup", type=int, default=1, help="unmeasured runs per mode (default: 1)")
    parser.add_argument("--timeout", type=float, default=600, help="seconds per invocation (default: 600)")
    parser.add_argument("--plot-only", action="store_true", help="replot existing results.csv without running qcog")
    args = parser.parse_args()
    if args.repeat < 1 or args.warmup < 0 or not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("repeat must be positive, warmup nonnegative, and timeout positive and finite")
    # Check the plotting dependency before starting a potentially long suite.
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib.colors import LogNorm
    except ImportError:
        parser.error("matplotlib is required: python3 -m pip install -r benchmarks/requirements.txt")

    output_dir = args.output_dir.resolve()
    results_path = output_dir / "results.csv"
    if args.plot_only:
        if not results_path.is_file():
            parser.error(f"No results found: {results_path}")
        with results_path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        settings_path = output_dir / "settings.json"
        settings = json.loads(settings_path.read_text()) if settings_path.exists() else {}
        summarize_and_plot(rows, output_dir, settings, plt, LogNorm)
        return 0

    input_dir = args.input_dir.resolve()
    if not input_dir.is_dir():
        parser.error(f"Input directory not found: {input_dir}")
    if output_dir == input_dir or output_dir in input_dir.parents:
        parser.error("output-dir cannot be the input directory or its ancestor")
    try:
        binary = resolve_binary(args.binary)
    except FileNotFoundError as error:
        parser.error(str(error))
    circuits = sorted(path for path in input_dir.rglob("*.qasm")
                      if "expected" not in path.relative_to(input_dir).parts
                      and output_dir not in path.resolve().parents)
    if not circuits:
        parser.error(f"No benchmark QASM files found under {input_dir}")
    if results_path.exists() or (output_dir / "samples.csv").exists():
        parser.error("Output already contains results; use another --output-dir or --plot-only")
    output_dir.mkdir(parents=True, exist_ok=True)
    settings = {"input_dir": str(input_dir), "binary": binary,
                "repeat": args.repeat, "warmup": args.warmup, "timeout": args.timeout,
                "measurement": "total fresh-process wall time, including CUDA startup and teardown",
                "circuits": [path.relative_to(input_dir).as_posix() for path in circuits]}
    (output_dir / "settings.json").write_text(json.dumps(settings, indent=2) + "\n")
    rows = []
    with results_path.open("w", newline="") as results_file, \
            (output_dir / "samples.csv").open("w", newline="") as samples_file:
        results_writer = csv.DictWriter(results_file, fieldnames=RESULT_COLUMNS)
        samples_writer = csv.DictWriter(samples_file, fieldnames=SAMPLE_COLUMNS)
        results_writer.writeheader()
        samples_writer.writeheader()
        for index, circuit in enumerate(circuits):
            relative = circuit.relative_to(input_dir)
            name = relative.as_posix()
            print(f"[{index + 1}/{len(circuits)}] {name}", flush=True)
            log_dir = output_dir / "logs" / relative.with_suffix("")
            log_dir.mkdir(parents=True, exist_ok=True)
            statuses, times, errors = {False: "ok", True: "ok"}, {False: [], True: []}, []
            with (log_dir / "normal.log").open("w") as normal_log, \
                    (log_dir / "fused.log").open("w") as fused_log:
                logs = {False: normal_log, True: fused_log}
                for run in range(args.warmup + args.repeat):
                    phase = "warmup" if run < args.warmup else "measured"
                    number = run + 1 if phase == "warmup" else run - args.warmup + 1
                    for fused in ((False, True) if (run + index) % 2 == 0 else (True, False)):
                        if statuses[fused] != "ok":
                            continue  # Stop repeating a failing mode, but still try its counterpart.
                        mode = "fused" if fused else "normal"
                        status, elapsed, log, error = sample(binary, circuit, fused, args.timeout)
                        logs[fused].write(f"=== {phase} run {number}: {status} ===\n{log}\n{error}\n")
                        logs[fused].flush()
                        samples_writer.writerow(dict(circuit=name, phase=phase, run=number,
                                                     mode=mode, status=status, wall_ms=elapsed,
                                                     error=" ".join(error.split())[-2000:]))
                        samples_file.flush()
                        statuses[fused] = status
                        if status != "ok":
                            errors.append(f"{mode}: {error}")
                        elif phase == "measured":
                            times[fused].append(elapsed)
            normal_ms = statistics.median(times[False]) if statuses[False] == "ok" else None
            fused_ms = statistics.median(times[True]) if statuses[True] == "ok" else None
            speedup = normal_ms / fused_ms if normal_ms is not None and fused_ms is not None else None
            row = dict(circuit=name, input_gates=sum(qasm_counts(circuit).values()),
                       normal_status=statuses[False], fused_status=statuses[True],
                       normal_samples=len(times[False]), fused_samples=len(times[True]),
                       normal_wall_ms=normal_ms if normal_ms is not None else "",
                       fused_wall_ms=fused_ms if fused_ms is not None else "",
                       speedup=speedup if speedup is not None else "",
                       error=" ".join("; ".join(errors).split())[-2000:])
            rows.append(row)
            results_writer.writerow(row)
            results_file.flush()
            if speedup is not None:
                print(f"  normal={normal_ms:.3f} ms, fused={fused_ms:.3f} ms, speedup={speedup:.3f}x", flush=True)
            else:
                print(f"  excluded: normal={statuses[False]}, fused={statuses[True]}", flush=True)
    summarize_and_plot(rows, output_dir, settings, plt, LogNorm)
    return 1 if any(row["normal_status"] != "ok" or row["fused_status"] != "ok" for row in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
