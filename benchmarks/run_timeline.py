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
    link_group = parser.add_mutually_exclusive_group()
    link_group.add_argument("-r", "--full-relink", action="store_true",
                            help="use the full per-qubit relink baseline")
    link_group.add_argument("-g", "--per-gate-relink", action="store_true",
                            help="use per-gate relinking after stages 1–4 and Pauli propagation")
    link_group.add_argument("-i", "--inline-relink", action="store_true",
                            help="use inline unlinking during stages 1–3")
    rz_group = parser.add_mutually_exclusive_group()
    rz_group.add_argument("-a1", dest="rz_label_mode", action="store_const",
                          const="gpu-qubit-recompute",
                          help="use one GPU worker per qubit with recomputation")
    rz_group.add_argument("-a2", dest="rz_label_mode", action="store_const",
                          const="gpu-per-rz",
                          help="use one GPU worker per RZ gate")
    parser.set_defaults(rz_label_mode="cpu")
    parser.add_argument("-l", "--log-scale", type=int, choices=(0, 1), default=0,
                        metavar="0|1", help="use logarithmic y-axis when set to 1")
    parser.add_argument("--timeline-csv")
    args = parser.parse_args()

    rz_suffix = {
        "cpu": "rz_cpu",
        "gpu-qubit-recompute": "rz_gpu_qubit_recompute",
        "gpu-per-rz": "rz_gpu_per_rz",
    }[args.rz_label_mode]
    if args.timeline_csv:
        timeline_csv = Path(args.timeline_csv).resolve()
    elif args.rz_label_mode == "cpu":
        timeline_csv = ROOT / "results" / "thread_timeline.csv"
    else:
        timeline_csv = ROOT / "results" / f"thread_timeline_{rz_suffix}.csv"
    if args.full_relink:
        output_stem = "thread_timeline"
    elif args.inline_relink:
        output_stem = "thread_timeline_inline"
    else:
        output_stem = "thread_timeline_per_gate"
    if args.rz_label_mode != "cpu":
        output_stem += f"_{rz_suffix}"
    output = ROOT / "results" / (
        f"{output_stem}_log.svg" if args.log_scale else f"{output_stem}.svg"
    )
    run_command = [
        sys.executable,
        str(ROOT / "benchmarks" / "run_optimizer_benchmarks.py"),
        "--binary", args.binary,
        "--circuit", args.circuit,
        "--output", "/tmp/qcog_timeline_results.csv",
        "--timeline", str(timeline_csv),
        "--rz-label-mode", args.rz_label_mode,
    ]
    if args.full_relink:
        run_command.append("-r")
    elif args.per_gate_relink:
        run_command.append("-g")
    elif args.inline_relink:
        run_command.append("-i")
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
