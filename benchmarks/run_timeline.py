#!/usr/bin/env python3
"""Run and plot a single-circuit qcog thread timeline."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--binary", default="./qcog")
    parser.add_argument("--circuit", required=True)
    parser.add_argument("-r", "--inline-relink", action="store_true",
                        help="use inline unlinking during apply for rewrite stages 1–3")
    parser.add_argument("-l", "--log-scale", type=int, choices=(0, 1), default=0,
                        metavar="0|1", help="use logarithmic y-axis when set to 1")
    parser.add_argument("--timeline-csv", default="results/thread_timeline.csv")
    args = parser.parse_args()

    timeline_csv = Path(args.timeline_csv).resolve()
    output = ROOT / "results" / (
        "thread_timeline_log.svg" if args.log_scale else "thread_timeline.svg"
    )
    run_command = [
        sys.executable,
        str(ROOT / "benchmarks" / "run_optimizer_benchmarks.py"),
        "--binary", args.binary,
        "--circuit", args.circuit,
        "--output", "/tmp/qcog_timeline_results.csv",
        "--timeline", str(timeline_csv),
    ]
    if args.inline_relink:
        run_command.append("-r")
    subprocess.run(run_command, cwd=ROOT, check=True)

    plot_command = [
        sys.executable,
        str(ROOT / "benchmarks" / "plot_thread_timeline.py"),
        str(timeline_csv),
        "--output", str(output),
        "-l", str(args.log_scale),
    ]
    subprocess.run(plot_command, cwd=ROOT, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
