from __future__ import annotations

import importlib.util
from pathlib import Path
import unittest
from unittest.mock import patch


def load_health_check_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "health_check.py"
    spec = importlib.util.spec_from_file_location("health_check", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load health_check from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class HealthCheckTest(unittest.TestCase):
    def test_compile_python_includes_unit_tests(self) -> None:
        health_check = load_health_check_module()
        with patch.object(health_check.compileall, "compile_dir", return_value=True) as compile_dir:
            result = health_check.compile_python()

        compiled_dirs = [Path(call.args[0]).name for call in compile_dir.call_args_list]
        self.assertEqual(result["status"], "ok")
        self.assertIn("src", compiled_dirs)
        self.assertIn("scripts", compiled_dirs)
        self.assertIn("tests", compiled_dirs)

    def test_unit_test_check_runs_unittest_discovery(self) -> None:
        health_check = load_health_check_module()
        with patch.object(health_check, "run_subprocess", return_value={"name": "unit_tests", "status": "ok"}) as run:
            result = health_check.unit_test_check()

        self.assertEqual(result["status"], "ok")
        command = run.call_args.args[1]
        self.assertEqual(command[1:4], ["-m", "unittest", "discover"])
        self.assertEqual(command[4], "tests")


if __name__ == "__main__":
    unittest.main()
