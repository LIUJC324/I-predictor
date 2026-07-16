from __future__ import annotations

import unittest
from pathlib import Path

import scripts.run_serving_regression_suite as serving_suite
from scripts.run_serving_regression_suite import evaluate_scenario


def _row(status: str, *, future_steps: int = 5, include_tracker_flag: bool = True):
    quality = {
        "track_age": 8.0,
        "miss_streak": 0.0,
        "bbox_area_ratio": 0.01,
        "velocity_jump": 0.0,
    }
    if include_tracker_flag:
        quality["tracker_is_byte_track"] = 1.0
    return {
        "coordinate_frame": "pixel",
        "prediction_status": status,
        "future_points": [[float(index), 0.0] for index in range(future_steps)] if status == "ok" else [],
        "quality_diagnostics": quality,
        "metadata": {"tracker_type": "byte_track"},
    }


def _summary(num_predictions: int) -> dict:
    return {
        "num_predictions": num_predictions,
        "num_frames": num_predictions,
        "ok_ratio": 1.0,
        "no_predict_ratio": 0.0,
        "coordinate_frame": "pixel",
        "tracker_type": "byte_track",
        "processing_fps": 30.0,
        "runtime_stats": {
            "frames_received": num_predictions,
            "frames_processed": num_predictions,
            "frames_rejected": 0,
            "processing_failures": 0,
            "session_resets": 0,
            "order_resets": 0,
            "max_active_tracks": num_predictions,
        },
    }


class ServingRegressionSuiteTest(unittest.TestCase):
    def test_formal_outputs_are_scoped_to_one_run(self) -> None:
        root = Path("formal-root")
        output_json, output_md = serving_suite.resolve_output_paths(
            run_id="release-001",
            output_root=root,
            output_json=None,
            output_md=None,
            default_dir=Path("legacy"),
        )
        expected = (root / "release-001" / "serving_regression").resolve()
        self.assertEqual(output_json, expected / "serving_regression_report.json")
        self.assertEqual(output_md, expected / "serving_regression_report.md")
        with self.assertRaisesRegex(ValueError, "paired"):
            serving_suite.resolve_output_paths(
                run_id="release-001",
                output_root=None,
                output_json=None,
                output_md=None,
                default_dir=Path("legacy"),
            )

    def test_profile_command_uses_registry_without_direct_checkpoint(self) -> None:
        builder = getattr(serving_suite, "build_checkpoint_cli_args", None)
        self.assertIsNotNone(builder)

        args = builder(
            {
                "checkpoint_profile": "bytetrack_public_v2",
                "checkpoint_registry": "configs/checkpoint_registry.yaml",
            }
        )

        self.assertIn("--checkpoint-profile", args)
        self.assertIn("bytetrack_public_v2", args)
        self.assertIn("--checkpoint-registry", args)
        self.assertNotIn("--checkpoint", args)

    def test_accepts_schema_complete_scenario_with_ratios_inside_gate(self) -> None:
        rows = [_row("ok"), _row("ok"), _row("history_too_short")]
        summary = {
            "num_predictions": 3,
            "num_frames": 3,
            "ok_ratio": 2.0 / 3.0,
            "no_predict_ratio": 1.0 / 3.0,
            "coordinate_frame": "pixel",
            "tracker_type": "byte_track",
            "processing_fps": 30.0,
            "runtime_stats": {
                "frames_received": 3,
                "frames_processed": 3,
                "frames_rejected": 0,
                "processing_failures": 0,
                "session_resets": 0,
                "order_resets": 0,
                "max_active_tracks": 2,
            },
        }
        scenario = {
            "id": "crowded",
            "min_predictions": 3,
            "min_ok_ratio": 0.5,
            "max_no_predict_ratio": 0.5,
            "min_processing_fps": 20.0,
            "max_active_tracks": 10,
        }

        result = evaluate_scenario(
            scenario=scenario,
            summary=summary,
            rows=rows,
            required_quality_fields=["track_age", "tracker_is_byte_track"],
            future_steps=5,
            coordinate_frame="pixel",
            tracker_type="byte_track",
        )

        self.assertEqual(result["status"], "pass")
        self.assertEqual(result["failures"], [])

    def test_rejects_missing_quality_fields_and_invalid_future_semantics(self) -> None:
        bad_non_ok = _row("history_too_short", include_tracker_flag=False)
        bad_non_ok["future_points"] = [[1.0, 1.0]]
        rows = [_row("ok", future_steps=4), bad_non_ok]
        summary = {
            "num_predictions": 2,
            "num_frames": 2,
            "ok_ratio": 0.5,
            "no_predict_ratio": 0.5,
            "coordinate_frame": "pixel",
            "tracker_type": "byte_track",
            "processing_fps": 10.0,
            "runtime_stats": {
                "frames_received": 2,
                "frames_processed": 1,
                "frames_rejected": 1,
                "processing_failures": 1,
                "session_resets": 0,
                "order_resets": 1,
                "max_active_tracks": 20,
            },
        }
        scenario = {
            "id": "low_light",
            "min_predictions": 3,
            "min_ok_ratio": 0.6,
            "max_no_predict_ratio": 0.4,
            "min_processing_fps": 20.0,
            "max_active_tracks": 10,
        }

        result = evaluate_scenario(
            scenario=scenario,
            summary=summary,
            rows=rows,
            required_quality_fields=["track_age", "tracker_is_byte_track"],
            future_steps=5,
            coordinate_frame="pixel",
            tracker_type="byte_track",
        )

        self.assertEqual(result["status"], "fail")
        self.assertTrue(any("min_predictions" in item for item in result["failures"]))
        self.assertTrue(any("future_steps" in item for item in result["failures"]))
        self.assertTrue(any("non-ok" in item for item in result["failures"]))
        self.assertTrue(any("tracker_is_byte_track" in item for item in result["failures"]))
        self.assertTrue(any("min_processing_fps" in item for item in result["failures"]))
        self.assertTrue(any("frames_rejected" in item for item in result["failures"]))
        self.assertTrue(any("processing_failures" in item for item in result["failures"]))
        self.assertTrue(any("max_active_tracks" in item for item in result["failures"]))

    def test_required_quality_values_fail_closed_for_missing_zero_nonfinite_and_invalid_values(
        self,
    ) -> None:
        scenario = {
            "id": "quality_contract",
            "min_predictions": 1,
            "min_ok_ratio": 1.0,
            "max_no_predict_ratio": 0.0,
            "min_processing_fps": 10.0,
            "max_active_tracks": 10,
        }
        expected = {
            "tracker_is_byte_track": 1.0,
            "byte_track_instance_scoped_ids": 1.0,
        }

        valid = _row("ok")
        valid["quality_diagnostics"]["byte_track_instance_scoped_ids"] = 1.0
        cases = {
            "missing": _row("ok"),
            "zero": _row("ok"),
            "bool": _row("ok"),
            "nan": _row("ok"),
            "positive_infinity": _row("ok"),
            "negative_infinity": _row("ok"),
            "invalid_type": _row("ok"),
        }
        cases["zero"]["quality_diagnostics"]["byte_track_instance_scoped_ids"] = 0.0
        cases["bool"]["quality_diagnostics"]["byte_track_instance_scoped_ids"] = True
        cases["nan"]["quality_diagnostics"]["byte_track_instance_scoped_ids"] = float("nan")
        cases["positive_infinity"]["quality_diagnostics"][
            "byte_track_instance_scoped_ids"
        ] = float("inf")
        cases["negative_infinity"]["quality_diagnostics"][
            "byte_track_instance_scoped_ids"
        ] = float("-inf")
        cases["invalid_type"]["quality_diagnostics"]["byte_track_instance_scoped_ids"] = "1.0"

        passed = evaluate_scenario(
            scenario=scenario,
            summary=_summary(1),
            rows=[valid],
            required_quality_fields=[],
            required_quality_values=expected,
            future_steps=5,
            coordinate_frame="pixel",
            tracker_type="byte_track",
        )
        results = {
            name: evaluate_scenario(
                scenario=scenario,
                summary=_summary(1),
                rows=[row],
                required_quality_fields=[],
                required_quality_values=expected,
                future_steps=5,
                coordinate_frame="pixel",
                tracker_type="byte_track",
            )
            for name, row in cases.items()
        }

        self.assertEqual(passed["status"], "pass")
        for name, result in results.items():
            with self.subTest(name=name):
                self.assertEqual(result["status"], "fail")
                self.assertTrue(
                    any("byte_track_instance_scoped_ids" in item for item in result["failures"])
                )

    def test_rejects_unexpected_checkpoint_fallback_in_formal_profile(self) -> None:
        rows = [_row("ok")]
        summary = {
            "num_predictions": 1,
            "num_frames": 1,
            "ok_ratio": 1.0,
            "no_predict_ratio": 0.0,
            "coordinate_frame": "pixel",
            "tracker_type": "byte_track",
            "processing_fps": 30.0,
            "checkpoint_resolution": {
                "mode": "registry_profile",
                "profile_id": "bytetrack_public_v2",
                "checkpoint_id": "target_domain_v1_20260624",
                "fallback_used": True,
            },
            "runtime_stats": {
                "frames_received": 1,
                "frames_processed": 1,
                "frames_rejected": 0,
                "processing_failures": 0,
                "session_resets": 0,
                "order_resets": 0,
                "max_active_tracks": 1,
            },
        }
        scenario = {
            "id": "formal_gate",
            "min_predictions": 1,
            "min_ok_ratio": 1.0,
            "max_no_predict_ratio": 0.0,
            "min_processing_fps": 10.0,
            "max_active_tracks": 10,
            "expected_checkpoint_profile": "bytetrack_public_v2",
            "expected_checkpoint_id": "public_v2_bytetrack_20260710",
            "allow_checkpoint_fallback": False,
        }

        result = evaluate_scenario(
            scenario=scenario,
            summary=summary,
            rows=rows,
            required_quality_fields=["track_age", "tracker_is_byte_track"],
            future_steps=5,
            coordinate_frame="pixel",
            tracker_type="byte_track",
        )

        self.assertEqual(result["status"], "fail")
        self.assertTrue(any("checkpoint_id" in item for item in result["failures"]))
        self.assertTrue(any("fallback" in item for item in result["failures"]))


if __name__ == "__main__":
    unittest.main()
