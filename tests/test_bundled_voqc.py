"""Exercise the actual VOQC binary supplied by nhford/popqc-local."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
BINARY = Path(os.environ.get('POPQC_LOCAL_ROOT', '/tmp/qcog-popqc-local')) / \
    'resources/voqc/voqc_exec_linux'
HEADER = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\n'
spec = importlib.util.spec_from_file_location('benchmark_runner',
                                            ROOT/'benchmarks/run_optimizer_benchmarks.py')
runner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(runner)


class CountsTests(unittest.TestCase):
    def test_counts_voqc_phase_and_identity_gates(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)/'input.qasm'
            path.write_text(HEADER + 's q[0];\nsdg q[0];\nt q[1];\ntdg q[1];\n'
                            'z q[0];\nid q[1];\nh q[0];\nx q[0];\ncx q[0],q[1];\nrz(pi/4) q[1];\n')
            counts = runner.qasm_counts(path)
            self.assertEqual(sum(counts.values()), 10)
            self.assertTrue(all(value == 1 for value in counts.values()))


@unittest.skipUnless(BINARY.exists(), 'Clone nhford/popqc-local or set POPQC_LOCAL_ROOT')
class BinaryTests(unittest.TestCase):
    def test_launcher_preserves_native_export_and_separates_logs(self):
        with tempfile.TemporaryDirectory() as temporary:
            original, expected = Path(temporary)/'input.qasm', Path(temporary)/'native.qasm'
            original.write_text(HEADER + 'rz(-pi/4) q[0];\ncx q[0],q[1];\nrz(pi/8) q[0];\n')
            direct = subprocess.run([str(BINARY), '-f', str(original), '-o', str(expected)],
                                    capture_output=True, text=True, timeout=20)
            launched = subprocess.run([str(ROOT/'verification/run_bundled_voqc.py'),
                                      '-f', str(original)], capture_output=True, text=True, timeout=20)
            self.assertEqual(direct.returncode, 0, direct.stderr)
            self.assertEqual(launched.returncode, 0, launched.stderr)
            self.assertEqual(launched.stdout, expected.read_text())
            self.assertTrue(launched.stdout.startswith('OPENQASM 2.0;'))
            self.assertIn('After optimization', launched.stderr)

    def test_native_hh_cancellation_passes_real_qcec(self):
        with tempfile.TemporaryDirectory() as temporary:
            original, output, report = (Path(temporary)/name
                                        for name in ('input.qasm', 'output.qasm', 'report.json'))
            original.write_text(HEADER + 'h q[0];\nh q[0];\n')
            optimized = subprocess.run([str(ROOT/'verification/run_bundled_voqc.py'),
                                        '-f', str(original)], capture_output=True, text=True, timeout=20)
            self.assertEqual(optimized.returncode, 0, optimized.stderr)
            output.write_text(optimized.stdout)
            checked = subprocess.run([sys.executable, str(ROOT/'verification/check_circuits.py'),
                                      str(original), '--candidate', f'voqc={output}',
                                      '--timeout', '10', '--json', str(report)],
                                     capture_output=True, text=True, timeout=20)
            self.assertEqual(checked.returncode, 0, checked.stdout + checked.stderr)
            self.assertEqual(json.loads(report.read_text())['results']['voqc']['status'],
                             'verified_equivalent')


if __name__ == '__main__':
    unittest.main()
