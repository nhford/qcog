#!/usr/bin/env python3
"""Run the unchanged VOQC executable bundled in nhford/popqc-local.

Accept qcog's -f INPUT convention. Native progress messages go to stderr;
the binary's -o argument writes directly to the caller's QASM stdout file.
No angle normalization, optimization replacement, or export repair is applied.
"""
import argparse
import os
from pathlib import Path
import resource


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('-f', required=True, type=Path)
    parser.add_argument('--voqc-executable', type=Path,
                        default=Path(os.environ.get('POPQC_LOCAL_ROOT', '/tmp/qcog-popqc-local')) /
                        'resources/voqc/voqc_exec_linux')
    args = parser.parse_args()
    binary = args.voqc_executable.resolve()
    if not binary.is_file():
        parser.error(f'Bundled VOQC executable not found: {binary}')

    # Bound only this optimizer process; QCEC has its own independent bound.
    _, hard = resource.getrlimit(resource.RLIMIT_AS)
    limit = 8192 * 1024 * 1024
    if hard != resource.RLIM_INFINITY:
        limit = min(limit, hard)
    resource.setrlimit(resource.RLIMIT_AS, (limit, hard))
    _, hard = resource.getrlimit(resource.RLIMIT_STACK)
    limit = 256 * 1024 * 1024
    if hard != resource.RLIM_INFINITY:
        limit = min(limit, hard)
    resource.setrlimit(resource.RLIMIT_STACK, (limit, hard))

    qasm = os.dup(1)
    os.set_inheritable(qasm, True)
    os.dup2(2, 1)
    # exec lets the benchmark timeout terminate VOQC itself, with no orphaned
    # child. Linux /proc exposes the original stdout file to native open_out.
    os.execv(str(binary), [str(binary), '-f', str(args.f.resolve()),
                          '-o', f'/proc/self/fd/{qasm}'])


if __name__ == '__main__':
    main()
