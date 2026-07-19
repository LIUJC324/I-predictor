from __future__ import annotations

import tempfile
import unittest
from pathlib import Path


class ReleasePreflightTests(unittest.TestCase):
    def test_formal_environment_accepts_torch_local_build_suffix(self) -> None:
        from src.preflight import verify_environment

        versions = {
            "numpy": "2.2.6",
            "torch": "2.11.0+cu128",
            "PyYAML": "6.0.3",
            "opencv-python": "4.13.0.92",
            "ultralytics": "8.4.37",
            "lap": "0.5.13",
            "psutil": "7.2.2",
            "tensorboard": "2.20.0",
        }
        report = verify_environment(
            python_version=(3, 11, 7),
            version_reader=versions.__getitem__,
        )
        self.assertEqual(report["status"], "pass")
        self.assertTrue(all(item["status"] == "pass" for item in report["checks"]))
        torch_check = next(item for item in report["checks"] if item["name"] == "torch")
        self.assertEqual(torch_check["installed"], "2.11.0+cu128")

    def test_python_or_dependency_drift_fails_closed(self) -> None:
        from src.preflight import DEFAULT_PINS, verify_environment

        versions = dict(DEFAULT_PINS)
        versions["lap"] = "0.5.12"
        report = verify_environment(
            python_version=(3, 10, 14),
            version_reader=versions.__getitem__,
        )
        self.assertEqual(report["status"], "fail")
        failed = {item["name"] for item in report["checks"] if item["status"] == "fail"}
        self.assertEqual(failed, {"python", "lap"})

    def test_tracked_constraint_file_matches_embedded_release_contract(self) -> None:
        from src.preflight import DEFAULT_PINS, load_exact_constraints

        path = Path(__file__).resolve().parents[1] / "constraints/research_prototype_py311.txt"
        self.assertEqual(load_exact_constraints(path), DEFAULT_PINS)

    def test_constraints_reject_non_exact_or_duplicate_entries(self) -> None:
        from src.preflight import load_exact_constraints

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "constraints.txt"
            path.write_text("numpy>=2\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exact"):
                load_exact_constraints(path)
            path.write_text("numpy==2.2.6\nnumpy==2.2.6\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                load_exact_constraints(path)


if __name__ == "__main__":
    unittest.main()
