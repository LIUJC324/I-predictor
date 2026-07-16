from __future__ import annotations

import importlib.util
import hashlib
from argparse import Namespace
from contextlib import ExitStack
import json
from pathlib import Path
import tempfile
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
    def test_formal_smoke_command_and_report_are_bound_to_health_run(self) -> None:
        health_check = load_health_check_module()
        with tempfile.TemporaryDirectory() as tmp:
            output_root = Path(tmp) / "runs"
            report = output_root / "release-001/smoke/smoke_test_summary.json"
            report.parent.mkdir(parents=True)
            artifact = report.parent / "frames.jsonl"
            artifact.write_text("{}\n", encoding="utf-8")
            report.write_text(
                json.dumps(
                    {
                        "status": "pass",
                        "run_id": "release-001",
                        "artifacts": {"frames": str(artifact)},
                    }
                ),
                encoding="utf-8",
            )
            with patch.object(
                health_check,
                "run_subprocess",
                return_value={"name": "smoke_test_pipeline", "status": "ok", "returncode": 0},
            ) as run:
                result = health_check.formal_smoke_test_check(
                    run_id="release-001", output_root=output_root
                )
            command = run.call_args.args[1]
            self.assertIn("--run-id", command)
            self.assertIn("release-001", command)
            self.assertIn("--no-publish-latest", command)
            self.assertEqual(result["status"], "ok")
            self.assertEqual(result["report_sha256"], hashlib.sha256(report.read_bytes()).hexdigest())

            escaped = Path(tmp) / "escaped.jsonl"
            escaped.write_text("{}\n", encoding="utf-8")
            payload = json.loads(report.read_text(encoding="utf-8"))
            payload["artifacts"]["frames"] = str(escaped)
            report.write_text(json.dumps(payload), encoding="utf-8")
            with patch.object(
                health_check,
                "run_subprocess",
                return_value={"name": "smoke_test_pipeline", "status": "ok", "returncode": 0},
            ):
                result = health_check.formal_smoke_test_check(
                    run_id="release-001", output_root=output_root
                )
            self.assertEqual(result["status"], "failed")
            self.assertIn("outside_run_root", result["json_report_failures"])

    def test_formal_output_is_scoped_to_one_run(self) -> None:
        health_check = load_health_check_module()
        output = health_check.resolve_output_path(
            run_id="release-001",
            output_root=Path("formal-root"),
            output_json=None,
        )
        self.assertEqual(
            output,
            (Path("formal-root") / "release-001" / "health" / "health_check.json").resolve(),
        )
        with self.assertRaisesRegex(ValueError, "paired"):
            health_check.resolve_output_path(
                run_id="release-001", output_root=None, output_json=None
            )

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

    def test_json_report_failure_overrides_successful_subprocess(self) -> None:
        health_check = load_health_check_module()
        with tempfile.TemporaryDirectory() as tmp:
            report_path = Path(tmp) / "baseline.json"
            report_path.write_text(
                json.dumps({"runs": [{"label": "target", "status": "failed"}]}),
                encoding="utf-8",
            )
            result = health_check.apply_json_report_status(
                {"name": "baseline_comparison", "status": "ok", "returncode": 0},
                report_path,
            )

        self.assertEqual(result["status"], "failed")
        self.assertIn("target", result["json_report_failures"])

    def test_json_report_checkpoint_unreadable_is_failure(self) -> None:
        health_check = load_health_check_module()
        with tempfile.TemporaryDirectory() as tmp:
            report_path = Path(tmp) / "artifact_audit.json"
            report_path.write_text(
                json.dumps({"checkpoints": [{"label": "ckpt", "checkpoint": {"status": "unreadable"}}]}),
                encoding="utf-8",
            )
            result = health_check.apply_json_report_status(
                {"name": "artifact_audit", "status": "ok", "returncode": 0},
                report_path,
            )

        self.assertEqual(result["status"], "failed")
        self.assertIn("ckpt", result["json_report_failures"])

    def test_serving_regression_check_runs_fixed_bytetrack_suite(self) -> None:
        health_check = load_health_check_module()
        with patch.object(
            health_check,
            "run_subprocess",
            return_value={"name": "serving_regression", "status": "ok", "returncode": 0},
        ) as run:
            result = health_check.serving_regression_check("cuda")

        self.assertEqual(result["status"], "ok")
        command = run.call_args.args[1]
        self.assertIn("run_serving_regression_suite.py", command[1])
        self.assertIn("serving_regression_public_v2_bytetrack.yaml", command[3])
        self.assertEqual(command[-1], "cuda")

    def test_serving_regression_assets_include_versioned_data_and_checkpoint(self) -> None:
        health_check = load_health_check_module()

        paths = [str(path) for path in health_check.required_paths_for_serving_regression()]

        self.assertTrue(any("public_video_v2_bytetrack" in path for path in paths))
        self.assertTrue(any("run_20260710_201437" in path for path in paths))

    def test_stream_stability_check_runs_fixed_repeated_session_gate(self) -> None:
        health_check = load_health_check_module()
        with patch.object(
            health_check,
            "run_subprocess",
            return_value={"name": "stream_stability", "status": "ok", "returncode": 0},
        ) as run:
            result = health_check.stream_stability_check("cuda")

        self.assertEqual(result["status"], "ok")
        command = run.call_args.args[1]
        self.assertIn("run_stream_stability_test.py", command[1])
        self.assertIn("stream_stability_public_v2_bytetrack.yaml", command[3])
        self.assertEqual(command[-1], "cuda")

    def test_stream_stability_assets_include_config_frames_and_checkpoint(self) -> None:
        health_check = load_health_check_module()

        paths = [str(path) for path in health_check.required_paths_for_stream_stability()]

        self.assertTrue(any("stream_stability_public_v2_bytetrack.yaml" in path for path in paths))
        self.assertTrue(any("mixkit_4401_crosswalk_crowd" in path for path in paths))
        self.assertTrue(any("run_20260710_201437" in path for path in paths))

    def test_checkpoint_registry_assets_include_registry_and_all_published_checkpoints(self) -> None:
        health_check = load_health_check_module()

        paths = [str(path) for path in health_check.required_paths_for_checkpoint_registry()]

        self.assertTrue(any("checkpoint_registry.yaml" in path for path in paths))
        self.assertTrue(any("run_20260710_201437" in path for path in paths))

    def test_historical_full_assets_do_not_depend_on_bytetrack_candidate(self) -> None:
        health_check = load_health_check_module()

        paths = [str(path) for path in health_check.required_paths_for_full()]

        self.assertFalse(any("checkpoint_registry.yaml" in path for path in paths))
        self.assertFalse(any("run_20260710_201437" in path for path in paths))

    def test_checkpoint_registry_check_runs_versioned_audit(self) -> None:
        health_check = load_health_check_module()
        check = getattr(health_check, "checkpoint_registry_check", None)
        self.assertIsNotNone(check)
        with patch.object(
            health_check,
            "run_subprocess",
            return_value={"name": "checkpoint_registry", "status": "ok", "returncode": 0},
        ) as run:
            result = check()

        self.assertEqual(result["status"], "ok")
        command = run.call_args.args[1]
        self.assertIn("audit_checkpoint_registry.py", command[1])
        self.assertIn("checkpoint_registry.yaml", command[3])

    def test_multistream_stability_check_runs_fixed_three_stream_gate(self) -> None:
        health_check = load_health_check_module()
        check = getattr(health_check, "multistream_stability_check", None)
        self.assertIsNotNone(check)
        if check is None:
            return
        with patch.object(
            health_check,
            "run_subprocess",
            return_value={"name": "multistream_stability", "status": "ok", "returncode": 0},
        ) as run:
            result = check("cuda")

        self.assertEqual(result["status"], "ok")
        command = run.call_args.args[1]
        self.assertIn("run_multistream_stability_test.py", command[1])
        self.assertIn("multistream_stability_public_v2_bytetrack.yaml", command[3])
        self.assertEqual(command[-1], "cuda")

    def test_multistream_assets_include_three_clips_registry_and_candidate(self) -> None:
        health_check = load_health_check_module()
        required_paths = getattr(health_check, "required_paths_for_multistream_stability", None)
        self.assertIsNotNone(required_paths)
        if required_paths is None:
            return

        paths = [str(path) for path in required_paths()]

        self.assertTrue(any("checkpoint_registry.yaml" in path for path in paths))
        self.assertTrue(any("run_20260710_201437" in path for path in paths))
        self.assertTrue(any("mixkit_4401_crosswalk_crowd" in path for path in paths))
        self.assertTrue(any("mixkit_2026_dark_tunnel" in path for path in paths))
        self.assertTrue(any("mixkit_4442_times_square_sunny" in path for path in paths))

    def test_full_profile_skips_missing_multistream_assets_when_not_strict(self) -> None:
        report, exit_code = self._run_full_profile_with_missing_assets(strict=False)

        check = next(
            item
            for item in report["checks"]
            if item["name"] == "multistream_stability_assets"
        )
        self.assertEqual(report["status"], "ok")
        self.assertIsNone(exit_code)
        self.assertEqual(check["status"], "skipped")
        self.assertTrue(check["missing"])

    def test_strict_full_profile_fails_when_multistream_assets_are_missing(self) -> None:
        report, exit_code = self._run_full_profile_with_missing_assets(strict=True)

        self.assertEqual(exit_code, 1)
        check = next(
            item
            for item in report["checks"]
            if item["name"] == "multistream_stability_assets"
        )
        self.assertEqual(report["status"], "failed")
        self.assertEqual(check["status"], "failed")
        self.assertTrue(check["missing"])

    def _run_full_profile_with_missing_assets(
        self,
        *,
        strict: bool,
    ) -> tuple[dict, int | None]:
        health_check = load_health_check_module()
        with tempfile.TemporaryDirectory() as tmp:
            output_path = Path(tmp) / "health.json"
            args = Namespace(
                profile="full",
                device="auto",
                strict=strict,
                output_json=output_path,
            )
            ok_checks = {
                "compile_python": {"name": "py_compile", "status": "ok"},
                "unit_test_check": {"name": "unit_tests", "status": "ok"},
            }
            availability = {
                "checkpoint_registry_assets_available": (False, ["registry"]),
                "full_assets_available": (False, ["baseline"]),
                "serving_regression_assets_available": (False, ["serving"]),
                "stream_stability_assets_available": (False, ["stream"]),
                "multistream_stability_assets_available": (False, ["multistream"]),
            }
            exit_code = None
            with ExitStack() as stack:
                stack.enter_context(
                    patch.object(health_check, "parse_args", return_value=args)
                )
                stack.enter_context(patch("builtins.print"))
                stack.enter_context(
                    patch.object(
                        health_check,
                        "run_subprocess",
                        side_effect=lambda name, _command: {
                            "name": name,
                            "status": "ok",
                            "returncode": 0,
                        },
                    )
                )
                for name, value in {**ok_checks, **availability}.items():
                    stack.enter_context(
                        patch.object(health_check, name, return_value=value)
                    )
                try:
                    health_check.main()
                except SystemExit as exc:
                    exit_code = int(exc.code)
                finally:
                    report = json.loads(output_path.read_text(encoding="utf-8"))
        return report, exit_code


if __name__ == "__main__":
    unittest.main()
