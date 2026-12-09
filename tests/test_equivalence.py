"""Integration tests use the real QCEC package, including deliberate errors."""

import importlib.util
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "verification/check_circuits.py"
spec = importlib.util.spec_from_file_location("check_circuits", SCRIPT)
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)


class EquivalenceTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix="qcog-qcec-test-")
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def check_pair(self, original, candidate, qubits=1, extra=(), full=False):
        header = f'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[{qubits}];\n'
        reference, output = self.root / "original.qasm", self.root / "output.qasm"
        reference.write_text(original if full else header + original + "\n")
        output.write_text(candidate if full else header + candidate + "\n")
        result = subprocess.run(
            [sys.executable, str(SCRIPT), str(reference), "--candidate", f"test={output}",
             "--timeout", "5", "--threads", "1", *extra],
            capture_output=True, text=True, timeout=15)
        report = json.loads(result.stdout)
        self.assertEqual(report["reference_sha256"], adapter.snapshot(reference, self.root / "copy.qasm"))
        return result.returncode, report["results"]["test"], report

    def test_double_hadamard(self):
        code, result, _ = self.check_pair("h q[0];\nh q[0];", "")
        self.assertEqual((code, result["status"]), (0, "verified_equivalent"))

    def test_global_phase(self):
        code, result, _ = self.check_pair("rz(2*pi) q[0];", "")
        self.assertEqual((code, result["status"]), (0, "verified_equivalent"))

    def test_wrong_relative_phase(self):
        code, result, _ = self.check_pair("rz(pi) q[0];", "")
        self.assertEqual((code, result["status"]), (1, "not_equivalent"))

    def test_wrong_gate(self):
        code, result, _ = self.check_pair("h q[0];", "x q[0];")
        self.assertEqual((code, result["status"]), (1, "not_equivalent"))

    def test_qubit_order_is_significant(self):
        code, result, _ = self.check_pair("h q[0];", "h q[1];", qubits=2)
        self.assertEqual((code, result["status"]), (1, "not_equivalent"))

    def test_swap_is_not_identity(self):
        code, result, _ = self.check_pair("swap q[0],q[1];", "", qubits=2)
        self.assertEqual((code, result["status"]), (1, "not_equivalent"))

    def test_cnot_direction(self):
        code, result, _ = self.check_pair("cx q[0],q[1];", "cx q[1],q[0];", qubits=2)
        self.assertEqual((code, result["status"]), (1, "not_equivalent"))

    def test_named_registers_and_unused_creg(self):
        original = ('OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg a[1];\nqreg b[1];\n'
                    'creg c[2];\nh a[0];\ncx a[0],b[0];\n')
        candidate = ('OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\n'
                     'h q[0];\ncx q[0],q[1];\n')
        code, result, _ = self.check_pair(original, candidate, full=True)
        self.assertEqual((code, result["status"]), (0, "verified_equivalent"))

    def test_standard_voqc_style_phase_gate(self):
        code, result, _ = self.check_pair("rz(pi/4) q[0];", "t q[0];")
        self.assertEqual((code, result["status"]), (0, "verified_equivalent"))

    def test_rotations_merge(self):
        code, result, _ = self.check_pair("rz(0.1) q[0];\nrz(0.2) q[0];", "rz(0.3) q[0];")
        self.assertEqual((code, result["status"]), (0, "verified_equivalent"))

    def test_compact_subtraction_in_qcog_output(self):
        code, result, _ = self.check_pair("rz(pi/4-0.125) q[0];",
                                         "rz(0.25*pi) q[0];\nrz(-0.125) q[0];")
        self.assertEqual((code, result["status"]), (0, "verified_equivalent"))
        self.assertEqual(len(result["imports"]), 2)

    def test_scientific_notation_keeps_exponent_sign(self):
        code, result, _ = self.check_pair("rz(0*pi-1e-05) q[0];", "rz(-0.00001) q[0];")
        self.assertEqual((code, result["status"]), (0, "verified_equivalent"))

    def test_spacing_preserves_strings_comments_and_registers(self):
        source, target = self.root / "original.qasm", self.root / "import.qasm"
        source.write_text('include "name(with-parentheses).inc"; // (unchanged)\n'
                          'qreg reg[2];\nrz(1e-05*pi-0.125) reg[0]; // reference comment\n')
        adapter.normalize_spacing(source, target)
        normalized = target.read_text()
        self.assertIn('include "name(with-parentheses).inc"; // (unchanged)', normalized)
        self.assertIn('qreg reg[2];', normalized)
        self.assertIn('1e-05', normalized)
        self.assertIn('// reference comment', normalized)

    def test_simulation_only_is_inconclusive(self):
        code, result, _ = self.check_pair("h q[0];", "h q[0];", extra=("--method", "simulation"))
        self.assertEqual((code, result["status"]), (2, "inconclusive"))

    def test_small_numeric_error_is_not_silently_accepted(self):
        code, result, _ = self.check_pair("", "rz(0.000001) q[0];", extra=("--method", "alternating"))
        self.assertEqual((code, result["status"]), (1, "not_equivalent"))
        code, result, report = self.check_pair("", "rz(0.000001) q[0];",
                                              extra=("--method", "alternating", "--max-distance", "0.00002"))
        self.assertEqual((code, result["status"]), (0, "approximately_equivalent"))
        self.assertEqual(report["metric"], "projective_hilbert_schmidt")

    def test_measurement_is_not_discarded(self):
        code, result, _ = self.check_pair("creg c[1];\nmeasure q[0] -> c[0];", "")
        self.assertEqual((code, result["status"]), (3, "unsupported"))

    def test_reset_is_unsupported(self):
        code, result, _ = self.check_pair("reset q[0];", "")
        self.assertEqual((code, result["status"]), (3, "unsupported"))

    def test_different_widths_require_a_contract(self):
        a = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\n'
        b = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[2];\n'
        code, result, _ = self.check_pair(a, b, full=True)
        self.assertEqual((code, result["status"]), (3, "unsupported"))

    def test_invalid_qasm_is_not_verified(self):
        code, result, _ = self.check_pair("invalid_gate q[0];", "")
        self.assertEqual((code, result["status"]), (3, "error"))

    def test_qasm3_needs_a_separate_import_contract(self):
        code, result, _ = self.check_pair("OPENQASM 3.0;\nqubit q;\nh q;\n",
                                         "OPENQASM 3.0;\nqubit q;\nh q;\n", full=True)
        self.assertEqual((code, result["status"]), (3, "unsupported"))

    def test_resource_failure_is_not_verified(self):
        code, result, _ = self.check_pair("h q[0];", "h q[0];", extra=("--memory-mib", "1"))
        self.assertNotEqual(code, 0)
        self.assertIn(result["status"], ("error", "resource_limit"))

    def test_missing_voqc_artifact_is_not_skipped(self):
        original = self.root / "original.qasm"
        original.write_text('OPENQASM 2.0;\nqreg q[1];\n')
        run = subprocess.run([sys.executable, str(SCRIPT), str(original),
                              "--candidate", f"voqc={self.root / 'missing.qasm'}"],
                             capture_output=True, text=True, timeout=5)
        self.assertEqual(run.returncode, 3)
        self.assertEqual(json.loads(run.stdout)["results"]["voqc"]["status"], "error")

    def test_hard_deadline_includes_worker_startup(self):
        code, result, _ = self.check_pair("h q[0];", "h q[0];", extra=("--timeout", "0.000001"))
        self.assertEqual((code, result["status"]), (2, "timeout"))

    def test_each_candidate_is_compared_to_the_original(self):
        header = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\n'
        original, good, wrong = (self.root / name for name in ("original.qasm", "good.qasm", "wrong.qasm"))
        original.write_text(header + "h q[0];\nh q[0];\n")
        good.write_text(header)
        wrong.write_text(header + "x q[0];\n")
        run = subprocess.run([sys.executable, str(SCRIPT), str(original),
                              "--candidate", f"qcog={good}", "--candidate", f"voqc={wrong}",
                              "--timeout", "5", "--threads", "1"],
                             capture_output=True, text=True, timeout=15)
        results = json.loads(run.stdout)["results"]
        self.assertEqual(run.returncode, 1)
        self.assertEqual(results["qcog"]["status"], "verified_equivalent")
        self.assertEqual(results["voqc"]["status"], "not_equivalent")

    def test_unknown_and_probable_statuses_are_not_passes(self):
        for value in ("no_information", "probably_equivalent", "probably_not_equivalent",
                      "equivalent_up_to_phase", "new_unknown_criterion", None):
            self.assertEqual(adapter.classify(value), "inconclusive")

    def run_benchmark_runner(self, output, extra=()):
        inputs = self.root / "inputs"
        inputs.mkdir()
        original = inputs / "hh.qasm"
        header = 'OPENQASM 2.0;\ninclude "qelib1.inc";\nqreg q[1];\n'
        original.write_text(header + "h q[0];\nh q[0];\n")
        # An executable stub lets real QCEC catch a deliberately bad optimizer
        # without making these integration tests depend on CUDA availability.
        binary = self.root / "optimizer"
        binary.write_text(f"#!{sys.executable}\nprint({header + output!r})\n")
        binary.chmod(0o755)
        csv_path = self.root / "results.csv"
        run = subprocess.run(
            [sys.executable, str(ROOT / "benchmarks/run_optimizer_benchmarks.py"),
             "--binary", str(binary), "--input-dir", str(inputs), "--verify",
             "--verification-dir", str(self.root / "artifacts"),
             "--output", str(csv_path), "--verification-timeout", "5", *extra],
            capture_output=True, text=True, timeout=15)
        with csv_path.open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 1)
        return run, rows[0], self.root / "artifacts/hh"

    def test_benchmark_runner_verifies_output_and_records_timings(self):
        run, row, artifacts = self.run_benchmark_runner("")
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        self.assertEqual(row["verification_status"], "verified_equivalent")
        self.assertGreater(float(row["verification_seconds"]), 0)
        self.assertGreater(float(row["wall_seconds"]), 0)
        self.assertTrue((artifacts / "equivalence.json").exists())
        self.assertFalse((artifacts / "optimized.qasm").exists())

    def test_benchmark_runner_retains_mismatch_and_exits_nonzero(self):
        run, row, artifacts = self.run_benchmark_runner("x q[0];\n")
        self.assertEqual(run.returncode, 1, run.stdout + run.stderr)
        self.assertEqual(row["status"], "ok")
        self.assertEqual(row["verification_status"], "not_equivalent")
        self.assertTrue((artifacts / "original.qasm").exists())
        self.assertTrue((artifacts / "optimized.qasm").exists())

    def test_benchmark_runner_labels_parallel_voqc_results(self):
        run, row, artifacts = self.run_benchmark_runner(
            "", ("--label", "voqc", "--jobs", "2", "--order", "size"))
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        report = json.loads((artifacts / "equivalence.json").read_text())
        self.assertEqual(set(report["results"]), {"voqc"})
        self.assertEqual(row["verification_status"], "verified_equivalent")

    def test_benchmark_runner_resume_retains_completed_verification(self):
        run, row, artifacts = self.run_benchmark_runner("", ("--label", "voqc"))
        self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
        report = artifacts / "equivalence.json"
        before = report.stat().st_mtime_ns
        root = artifacts.parent.parent
        resumed = subprocess.run(
            [sys.executable, str(ROOT / "benchmarks/run_optimizer_benchmarks.py"),
             "--binary", str(root / "optimizer"), "--input-dir", str(root / "inputs"),
             "--verify", "--verification-dir", str(root / "artifacts"),
             "--output", str(root / "results.csv"), "--verification-timeout", "5",
             "--label", "voqc", "--resume", "--jobs", "2"],
            capture_output=True, text=True, timeout=15)
        self.assertEqual(resumed.returncode, 0, resumed.stdout + resumed.stderr)
        self.assertEqual(report.stat().st_mtime_ns, before)
        with (root / "results.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["verification_status"], "verified_equivalent")
        self.assertTrue((artifacts / "optimizer.log").exists())


if __name__ == "__main__":
    unittest.main()
