#!/usr/bin/env python3
"""Compare normal and fused qcog wall time for one QASM benchmark.

Print two CSV columns on stdout; preserve measured runs' phase logs on stderr.
Each sample launches a fresh process, including CUDA initialization and teardown.
"""

import argparse
import csv
import math
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import time


def run_once(binary, circuit, fused, timeout):
    command = [binary, "-f", str(circuit)]
    if fused:
        command.append("--fused")
    start = time.perf_counter()
    result = subprocess.run(command, stdout=subprocess.DEVNULL,
                            stderr=subprocess.PIPE, text=True, timeout=timeout)
    elapsed_ms = (time.perf_counter() - start) * 1000
    if result.returncode:
        raise RuntimeError(
            f"{'fused' if fused else 'normal'} qcog exited {result.returncode}\n"
            + result.stderr)
    return elapsed_ms, result.stderr


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("circuit", type=Path, help="input benchmark QASM file")
    parser.add_argument("--binary", default=str(Path(__file__).resolve().parents[1] / "qcog"),
                        help="qcog executable (default: repository's qcog)")
    parser.add_argument("--repeat", type=int, default=1,
                        help="measured runs per mode; report median (default: 1)")
    parser.add_argument("--warmup", type=int, default=0,
                        help="unmeasured runs per mode (default: 0)")
    parser.add_argument("--timeout", type=float, default=600,
                        help="maximum seconds per run (default: 600)")
    args = parser.parse_args()
    if args.repeat < 1 or args.warmup < 0:
        parser.error("--repeat must be positive and --warmup must be nonnegative")
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error("--timeout must be finite and positive")
    circuit = args.circuit.resolve()
    if not circuit.is_file():
        parser.error(f"Benchmark not found: {circuit}")
    candidate = Path(args.binary)
    binary = str(candidate.resolve()) if candidate.is_file() else shutil.which(args.binary)
    if binary is None:
        parser.error(f"Optimizer executable not found: {args.binary}; build qcog first")

    samples = {False: [], True: []}
    try:
        for run in range(args.warmup):
            for fused in ((False, True) if run % 2 == 0 else (True, False)):
                run_once(binary, circuit, fused, args.timeout)
        for run in range(args.repeat):
            for fused in ((False, True) if run % 2 == 0 else (True, False)):
                elapsed_ms, log = run_once(binary, circuit, fused, args.timeout)
                samples[fused].append(elapsed_ms)
                label = "fused" if fused else "normal"
                print(f"=== {label} qcog: measured run {run + 1}/{args.repeat} ===",
                      file=sys.stderr)
                print(log, end="" if log.endswith("\n") else "\n", file=sys.stderr)
    except (OSError, RuntimeError, subprocess.TimeoutExpired) as error:
        print(f"Comparison failed: {error}", file=sys.stderr)
        return 1

    writer = csv.writer(sys.stdout)
    writer.writerow(("normal_wall_ms", "fused_wall_ms"))
    writer.writerow(f"{statistics.median(samples[fused]):.3f}" for fused in (False, True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
